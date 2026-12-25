#![expect(
    clippy::expect_used,
    clippy::too_many_lines,
    reason = "Criterion benchmark harness uses expect on local UniRef30 and ColabFold EnvDB vault data"
)]

mod common;

use common::MeasurementTier;
use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use pvault_core::search::{CompositionBiasMode, HomologSearchPassMode, ScoringMode};
use pvault_core::types::{Residue, SeqId};
use pvault_query::colabfold::{ColabFoldEnvMode, ColabFoldSearchMode, ParalogPairingStrategy};
use pvault_query::dsl::{
    FilterClusterSortOrder, FilterHistogramPolicy, FilterPageRequest, FilterSortOrder,
};
use pvault_query::reader::{HomologSearchParams, LookupQuery, MsaSubsamplingMode, PrositeScanMode};
use pvault_query::service::{
    ChainCachePolicy, ColabFoldChainCache, ColabFoldChainCacheConfig, ColabFoldSynthesisOptions,
    FederatedClusterFilterPageRequest, FederatedDedupMode, LookupEnrichment, MetadataFilterSpec,
};
use std::hint::black_box;
use std::num::NonZeroU32;
use std::sync::{Arc, OnceLock};

struct VaultGroupBenchFixture {
    u30_acc: String,
    env_acc: String,
    u30_prefix: String,
    env_prefix: String,
    u30_seq_residues: Vec<Residue>,
    query_seq_ascii: String,
    query_fasta: String,
    u30_num_seqs: u64,
    env_num_seqs: u64,
    u30_num_clusters: u64,
    env_num_clusters: u64,
}

fn vg_fixture() -> &'static VaultGroupBenchFixture {
    static FIXTURE: OnceLock<VaultGroupBenchFixture> = OnceLock::new();
    FIXTURE.get_or_init(|| {
        let u30 = common::uniref30_reader();
        let env = common::envdb_reader();
        let seq0 = SeqId::new(0).expect("SeqId(0)");

        let u30_acc = u30
            .metadata()
            .get_accession(seq0)
            .expect("u30 seq0 accession");
        let env_acc = env
            .metadata()
            .get_accession(seq0)
            .expect("envdb seq0 accession");

        let u30_prefix: String = u30_acc.chars().take(12.min(u30_acc.len())).collect();
        let env_prefix: String = env_acc.chars().take(8.min(env_acc.len())).collect();

        // Pick a representative ~150..250 AA centroid sequence from UniRef30 for homology & ColabFold queries
        let u30_clusters = u30.index_view().clusters();
        let query_seq_id = u30_clusters
            .iter()
            .find(|c| (140..=220).contains(&c.centroid_len) && (80..=300).contains(&c.member_count))
            .and_then(|c| SeqId::new(c.first_seq_id))
            .unwrap_or(seq0);
        let u30_seq_residues = u30
            .decode_sequence(query_seq_id)
            .expect("decode representative query sequence");
        let _ = pvault_core::biophysics::BiophysicsSummaryDto::from_polypeptide(
            pvault_core::types::PolypeptideSlice::full_length(&u30_seq_residues),
        );
        let query_seq_ascii: String = u30_seq_residues
            .iter()
            .map(|r| char::from(r.to_ascii_upper()))
            .collect();
        let query_fasta = format!(">101\n{query_seq_ascii}\n");

        let u30_hdr = u30.index_view().header();
        let env_hdr = env.index_view().header();

        VaultGroupBenchFixture {
            u30_acc,
            env_acc,
            u30_prefix,
            env_prefix,
            u30_seq_residues,
            query_seq_ascii,
            query_fasta,
            u30_num_seqs: u30_hdr.num_seqs,
            env_num_seqs: env_hdr.num_seqs,
            u30_num_clusters: u30_hdr.num_clusters,
            env_num_clusters: env_hdr.num_clusters,
        }
    })
}

fn warm_reader_metadata_caches(
    reader: &pvault_query::reader::VaultReader<pvault_storage::backend::LocalMmapStorage>,
    warm_taxonomy: bool,
) {
    let meta = reader.metadata();
    for bucket in pvault_core::types::LengthBucket::ALL {
        let _ = meta.bitmap_for_length_bucket(bucket);
    }
    if warm_taxonomy {
        let mut full_bm = roaring::RoaringBitmap::new();
        let n_seqs = u32::try_from(reader.index_view().header().num_seqs).unwrap_or(u32::MAX);
        full_bm.insert_range(0..n_seqs);
        let _ = meta.tax_and_superkingdom_summary_for_bitmap(&full_bm, 5, 4);
    }
}

fn warm_u30_metadata_caches() {
    static WARMED_U30: OnceLock<()> = OnceLock::new();
    WARMED_U30.get_or_init(|| warm_reader_metadata_caches(common::uniref30_reader(), true));
}

fn warm_env_metadata_caches() {
    static WARMED_ENV: OnceLock<()> = OnceLock::new();
    WARMED_ENV.get_or_init(|| warm_reader_metadata_caches(common::envdb_reader(), false));
}

fn warm_vg_metadata_caches() {
    warm_u30_metadata_caches();
    warm_env_metadata_caches();
}

fn bench_vault_group_lookup(c: &mut Criterion) {
    if !common::uniref30_vault_path().exists() || !common::envdb_vault_path().exists() {
        return;
    }
    common::ensure_rayon_pool();
    let fx = vg_fixture();

    let mut exact_grp = c.benchmark_group("vg_lookup_exact_accession");
    MeasurementTier::Micro.configure_group(&mut exact_grp, None);
    exact_grp.bench_function("u30_only", |b| {
        let grp = common::uniref30_single_group();
        let q = LookupQuery::ExactAccession(&fx.u30_acc);
        let _ = grp
            .lookup(
                q,
                FederatedDedupMode::DeduplicateByAccessionAndLength,
                LookupEnrichment::FastSoa,
            )
            .expect("warm u30_only exact lookup");
        b.iter(|| {
            let recs = grp
                .lookup(
                    black_box(q),
                    FederatedDedupMode::DeduplicateByAccessionAndLength,
                    LookupEnrichment::FastSoa,
                )
                .expect("u30_only exact lookup");
            black_box(recs.len())
        });
    });
    exact_grp.bench_function("envdb_only", |b| {
        let grp = common::envdb_single_group();
        let q = LookupQuery::ExactAccession(&fx.env_acc);
        let _ = grp
            .lookup(
                q,
                FederatedDedupMode::DeduplicateByAccessionAndLength,
                LookupEnrichment::FastSoa,
            )
            .expect("warm envdb_only exact lookup");
        b.iter(|| {
            let recs = grp
                .lookup(
                    black_box(q),
                    FederatedDedupMode::DeduplicateByAccessionAndLength,
                    LookupEnrichment::FastSoa,
                )
                .expect("envdb_only exact lookup");
            black_box(recs.len())
        });
    });
    exact_grp.bench_function("group_u30_envdb", |b| {
        let grp = common::u30_envdb_group();
        let q = LookupQuery::ExactAccession(&fx.env_acc);
        let _ = grp
            .lookup(
                q,
                FederatedDedupMode::DeduplicateByAccessionAndLength,
                LookupEnrichment::FastSoa,
            )
            .expect("warm group_u30_envdb exact lookup");
        b.iter(|| {
            let recs = grp
                .lookup(
                    black_box(q),
                    FederatedDedupMode::DeduplicateByAccessionAndLength,
                    LookupEnrichment::FastSoa,
                )
                .expect("group_u30_envdb exact lookup");
            black_box(recs.len())
        });
    });
    exact_grp.finish();

    let lim10 = NonZeroU32::new(10).expect("10");
    let mut prefix_grp = c.benchmark_group("vg_lookup_prefix_top10");
    MeasurementTier::Micro.configure_group(&mut prefix_grp, None);
    prefix_grp.bench_function("u30_only", |b| {
        let grp = common::uniref30_single_group();
        let q = LookupQuery::AccessionPrefix {
            prefix: &fx.u30_prefix,
            limit: lim10,
        };
        let _ = grp
            .lookup(
                q,
                FederatedDedupMode::DeduplicateByAccessionAndLength,
                LookupEnrichment::FastSoa,
            )
            .expect("warm u30_only prefix lookup");
        b.iter(|| {
            let recs = grp
                .lookup(
                    black_box(q),
                    FederatedDedupMode::DeduplicateByAccessionAndLength,
                    LookupEnrichment::FastSoa,
                )
                .expect("u30_only prefix lookup");
            black_box(recs.len())
        });
    });
    prefix_grp.bench_function("envdb_only", |b| {
        let grp = common::envdb_single_group();
        let q = LookupQuery::AccessionPrefix {
            prefix: &fx.env_prefix,
            limit: lim10,
        };
        let _ = grp
            .lookup(
                q,
                FederatedDedupMode::DeduplicateByAccessionAndLength,
                LookupEnrichment::FastSoa,
            )
            .expect("warm envdb_only prefix lookup");
        b.iter(|| {
            let recs = grp
                .lookup(
                    black_box(q),
                    FederatedDedupMode::DeduplicateByAccessionAndLength,
                    LookupEnrichment::FastSoa,
                )
                .expect("envdb_only prefix lookup");
            black_box(recs.len())
        });
    });
    prefix_grp.bench_function("group_u30_envdb", |b| {
        let grp = common::u30_envdb_group();
        let q = LookupQuery::AccessionPrefix {
            prefix: &fx.env_prefix,
            limit: lim10,
        };
        let _ = grp
            .lookup(
                q,
                FederatedDedupMode::DeduplicateByAccessionAndLength,
                LookupEnrichment::FastSoa,
            )
            .expect("warm group_u30_envdb prefix lookup");
        b.iter(|| {
            let recs = grp
                .lookup(
                    black_box(q),
                    FederatedDedupMode::DeduplicateByAccessionAndLength,
                    LookupEnrichment::FastSoa,
                )
                .expect("group_u30_envdb prefix lookup");
            black_box(recs.len())
        });
    });
    prefix_grp.finish();

    let mut hash_grp = c.benchmark_group("vg_lookup_seq_hash64");
    MeasurementTier::Micro.configure_group(&mut hash_grp, None);
    hash_grp.bench_function("u30_only", |b| {
        let grp = common::uniref30_single_group();
        let q = LookupQuery::BySequenceHash {
            residues: &fx.u30_seq_residues,
            limit: lim10,
        };
        b.iter(|| {
            let recs = grp
                .lookup(
                    black_box(q),
                    FederatedDedupMode::DeduplicateByAccessionAndLength,
                    LookupEnrichment::FastSoa,
                )
                .expect("u30_only seq_hash lookup");
            black_box(recs.len())
        });
    });
    hash_grp.bench_function("envdb_only", |b| {
        let grp = common::envdb_single_group();
        let q = LookupQuery::BySequenceHash {
            residues: &fx.u30_seq_residues,
            limit: lim10,
        };
        b.iter(|| {
            let recs = grp
                .lookup(
                    black_box(q),
                    FederatedDedupMode::DeduplicateByAccessionAndLength,
                    LookupEnrichment::FastSoa,
                )
                .expect("envdb_only seq_hash lookup");
            black_box(recs.len())
        });
    });
    hash_grp.bench_function("group_u30_envdb", |b| {
        let grp = common::u30_envdb_group();
        let q = LookupQuery::BySequenceHash {
            residues: &fx.u30_seq_residues,
            limit: lim10,
        };
        b.iter(|| {
            let recs = grp
                .lookup(
                    black_box(q),
                    FederatedDedupMode::DeduplicateByAccessionAndLength,
                    LookupEnrichment::FastSoa,
                )
                .expect("group_u30_envdb seq_hash lookup");
            black_box(recs.len())
        });
    });
    hash_grp.finish();
}

fn bench_vault_group_where_and_export(c: &mut Criterion) {
    if !common::uniref30_vault_path().exists() || !common::envdb_vault_path().exists() {
        return;
    }
    common::ensure_rayon_pool();
    let fx = vg_fixture();
    let combined_clusters = fx.u30_num_clusters + fx.env_num_clusters;
    let combined_seqs = fx.u30_num_seqs + fx.env_num_seqs;

    let centroid_spec = MetadataFilterSpec::parse_where(Some(
        "is_centroid = true AND len = 100..300 AND cys = 0 AND gravy < -0.2 AND pi = 5.5..7.5 AND seq_entropy >= 3.2",
    ))
    .expect("centroid_spec")
    .with_page(
        FilterPageRequest::new_interactive(0, Some(50))
            .with_sort(FilterSortOrder::SeqLenDesc)
            .with_histograms(FilterHistogramPolicy::IncludeHistograms),
    );

    let mut centroid_grp = c.benchmark_group("vg_where_centroid_biophys_page50");
    MeasurementTier::LargeCorpus.configure_group(
        &mut centroid_grp,
        Some(Throughput::Elements(combined_clusters)),
    );
    centroid_grp.bench_function("u30_only", |b| {
        warm_u30_metadata_caches();
        let grp = common::uniref30_single_group();
        b.iter(|| {
            let sum = grp
                .filter_metadata_with_summary(black_box(&centroid_spec))
                .expect("u30_only centroid_spec");
            black_box((sum.matched_seq_count, sum.records.len()))
        });
    });
    centroid_grp.bench_function("envdb_only", |b| {
        warm_env_metadata_caches();
        let grp = common::envdb_single_group();
        b.iter(|| {
            let sum = grp
                .filter_metadata_with_summary(black_box(&centroid_spec))
                .expect("envdb_only centroid_spec");
            black_box((sum.matched_seq_count, sum.records.len()))
        });
    });
    centroid_grp.bench_function("group_u30_envdb", |b| {
        warm_vg_metadata_caches();
        let grp = common::u30_envdb_group();
        b.iter(|| {
            let sum = grp
                .filter_metadata_with_summary(black_box(&centroid_spec))
                .expect("group_u30_envdb centroid_spec");
            black_box((sum.matched_seq_count, sum.records.len()))
        });
    });
    centroid_grp.finish();

    let exact_spec = MetadataFilterSpec::parse_where(Some(
        "len = 100..250 AND cys = 0 AND gravy < -0.3 AND pi = 5.5..6.5 AND seq_entropy >= 3.3",
    ))
    .expect("exact_spec")
    .with_page(
        FilterPageRequest::new_interactive(0, Some(50))
            .with_histograms(FilterHistogramPolicy::IncludeHistograms),
    );

    let mut exact_grp = c.benchmark_group("vg_where_exact_biophys_page50");
    MeasurementTier::LargeCorpus
        .configure_group(&mut exact_grp, Some(Throughput::Elements(combined_seqs)));
    exact_grp.bench_function("u30_only", |b| {
        warm_u30_metadata_caches();
        let grp = common::uniref30_single_group();
        b.iter(|| {
            let sum = grp
                .filter_metadata_with_summary(black_box(&exact_spec))
                .expect("u30_only exact_spec");
            black_box((
                sum.matched_seq_count,
                sum.matched_cluster_count,
                sum.records.len(),
            ))
        });
    });
    exact_grp.bench_function("envdb_only", |b| {
        warm_env_metadata_caches();
        let grp = common::envdb_single_group();
        b.iter(|| {
            let sum = grp
                .filter_metadata_with_summary(black_box(&exact_spec))
                .expect("envdb_only exact_spec");
            black_box((
                sum.matched_seq_count,
                sum.matched_cluster_count,
                sum.records.len(),
            ))
        });
    });
    exact_grp.bench_function("group_u30_envdb", |b| {
        warm_vg_metadata_caches();
        let grp = common::u30_envdb_group();
        b.iter(|| {
            let sum = grp
                .filter_metadata_with_summary(black_box(&exact_spec))
                .expect("group_u30_envdb exact_spec");
            black_box((
                sum.matched_seq_count,
                sum.matched_cluster_count,
                sum.records.len(),
            ))
        });
    });
    exact_grp.finish();

    let acidic_spec =
        MetadataFilterSpec::parse_where(Some("pi <= 5.5 AND charge < -1.0 AND gravy < -0.2"))
            .expect("acidic_spec")
            .with_page(
                FilterPageRequest::new_interactive(0, Some(50))
                    .with_histograms(FilterHistogramPolicy::IncludeHistograms),
            );

    let mut acidic_grp = c.benchmark_group("vg_where_acidic_3col_page50");
    MeasurementTier::LargeCorpus
        .configure_group(&mut acidic_grp, Some(Throughput::Elements(combined_seqs)));
    acidic_grp.bench_function("u30_only", |b| {
        let grp = common::uniref30_single_group();
        let _ = grp
            .filter_metadata_with_summary(&acidic_spec)
            .expect("warmup");
        b.iter(|| {
            let sum = grp
                .filter_metadata_with_summary(black_box(&acidic_spec))
                .expect("u30_only acidic_spec");
            black_box((
                sum.matched_seq_count,
                sum.matched_cluster_count,
                sum.records.len(),
            ))
        });
    });
    acidic_grp.bench_function("envdb_only", |b| {
        let grp = common::envdb_single_group();
        let _ = grp
            .filter_metadata_with_summary(&acidic_spec)
            .expect("warmup");
        b.iter(|| {
            let sum = grp
                .filter_metadata_with_summary(black_box(&acidic_spec))
                .expect("envdb_only acidic_spec");
            black_box((
                sum.matched_seq_count,
                sum.matched_cluster_count,
                sum.records.len(),
            ))
        });
    });
    acidic_grp.bench_function("group_u30_envdb", |b| {
        let grp = common::u30_envdb_group();
        let _ = grp
            .filter_metadata_with_summary(&acidic_spec)
            .expect("warmup");
        b.iter(|| {
            let sum = grp
                .filter_metadata_with_summary(black_box(&acidic_spec))
                .expect("group_u30_envdb acidic_spec");
            black_box((
                sum.matched_seq_count,
                sum.matched_cluster_count,
                sum.records.len(),
            ))
        });
    });
    acidic_grp.finish();

    let new4_spec = MetadataFilterSpec::parse_where(Some(
        "pro >= 1 AND a280_01pct = 0.8..2.5 AND fcr = 0.15..0.35 AND max_hydro_19 <= 1.6",
    ))
    .expect("new4_spec")
    .with_page(
        FilterPageRequest::new_interactive(0, Some(50))
            .with_histograms(FilterHistogramPolicy::IncludeHistograms),
    );

    let mut new4_grp = c.benchmark_group("vg_where_new4_biophys_page50");
    MeasurementTier::LargeCorpus
        .configure_group(&mut new4_grp, Some(Throughput::Elements(combined_seqs)));
    new4_grp.bench_function("u30_only", |b| {
        let grp = common::uniref30_single_group();
        let _ = grp
            .filter_metadata_with_summary(&new4_spec)
            .expect("warmup");
        b.iter(|| {
            let sum = grp
                .filter_metadata_with_summary(black_box(&new4_spec))
                .expect("u30_only new4_spec");
            black_box((
                sum.matched_seq_count,
                sum.matched_cluster_count,
                sum.records.len(),
            ))
        });
    });
    new4_grp.bench_function("envdb_only", |b| {
        let grp = common::envdb_single_group();
        let _ = grp
            .filter_metadata_with_summary(&new4_spec)
            .expect("warmup");
        b.iter(|| {
            let sum = grp
                .filter_metadata_with_summary(black_box(&new4_spec))
                .expect("envdb_only new4_spec");
            black_box((
                sum.matched_seq_count,
                sum.matched_cluster_count,
                sum.records.len(),
            ))
        });
    });
    new4_grp.bench_function("group_u30_envdb", |b| {
        let grp = common::u30_envdb_group();
        let _ = grp
            .filter_metadata_with_summary(&new4_spec)
            .expect("warmup");
        b.iter(|| {
            let sum = grp
                .filter_metadata_with_summary(black_box(&new4_spec))
                .expect("group_u30_envdb new4_spec");
            black_box((
                sum.matched_seq_count,
                sum.matched_cluster_count,
                sum.records.len(),
            ))
        });
    });
    new4_grp.finish();

    let cge5_spec = MetadataFilterSpec::parse_where(Some("cluster_size >= 5"))
        .expect("cge5_spec")
        .with_page(
            FilterPageRequest::new_interactive(0, Some(50))
                .with_histograms(FilterHistogramPolicy::IncludeHistograms),
        );

    let mut cge5_grp = c.benchmark_group("vg_where_cluster_size_ge_5_page50");
    MeasurementTier::LargeCorpus
        .configure_group(&mut cge5_grp, Some(Throughput::Elements(combined_seqs)));
    cge5_grp.bench_function("u30_only", |b| {
        let grp = common::uniref30_single_group();
        let _ = grp
            .filter_metadata_with_summary(&cge5_spec)
            .expect("warmup");
        b.iter(|| {
            let sum = grp
                .filter_metadata_with_summary(black_box(&cge5_spec))
                .expect("u30_only cge5_spec");
            black_box((
                sum.matched_seq_count,
                sum.matched_cluster_count,
                sum.records.len(),
            ))
        });
    });
    cge5_grp.bench_function("envdb_only", |b| {
        let grp = common::envdb_single_group();
        let _ = grp
            .filter_metadata_with_summary(&cge5_spec)
            .expect("warmup");
        b.iter(|| {
            let sum = grp
                .filter_metadata_with_summary(black_box(&cge5_spec))
                .expect("envdb_only cge5_spec");
            black_box((
                sum.matched_seq_count,
                sum.matched_cluster_count,
                sum.records.len(),
            ))
        });
    });
    cge5_grp.bench_function("group_u30_envdb", |b| {
        let grp = common::u30_envdb_group();
        let _ = grp
            .filter_metadata_with_summary(&cge5_spec)
            .expect("warmup");
        b.iter(|| {
            let sum = grp
                .filter_metadata_with_summary(black_box(&cge5_spec))
                .expect("group_u30_envdb cge5_spec");
            black_box((
                sum.matched_seq_count,
                sum.matched_cluster_count,
                sum.records.len(),
            ))
        });
    });
    cge5_grp.finish();

    let cluster_spec =
        MetadataFilterSpec::parse_where(Some("cluster_size >= 50 AND len = 100..400"))
            .expect("cluster_spec")
            .with_page(
                FilterPageRequest::new_interactive(0, Some(50))
                    .with_histograms(FilterHistogramPolicy::IncludeHistograms),
            );
    let cluster_page =
        FederatedClusterFilterPageRequest::new(0, 50, FilterClusterSortOrder::MembersDesc);

    let mut cluster_grp = c.benchmark_group("vg_where_clusters_members_desc_page50");
    MeasurementTier::LargeCorpus.configure_group(
        &mut cluster_grp,
        Some(Throughput::Elements(combined_clusters)),
    );
    cluster_grp.bench_function("u30_only", |b| {
        warm_u30_metadata_caches();
        let grp = common::uniref30_single_group();
        b.iter(|| {
            let (sum, clusters) = grp
                .filter_clusters_with_summary(black_box(&cluster_spec), black_box(cluster_page))
                .expect("u30_only cluster_spec");
            black_box((sum.matched_cluster_count, clusters.len()))
        });
    });
    cluster_grp.bench_function("envdb_only", |b| {
        warm_env_metadata_caches();
        let grp = common::envdb_single_group();
        b.iter(|| {
            let (sum, clusters) = grp
                .filter_clusters_with_summary(black_box(&cluster_spec), black_box(cluster_page))
                .expect("envdb_only cluster_spec");
            black_box((sum.matched_cluster_count, clusters.len()))
        });
    });
    cluster_grp.bench_function("group_u30_envdb", |b| {
        warm_vg_metadata_caches();
        let grp = common::u30_envdb_group();
        b.iter(|| {
            let (sum, clusters) = grp
                .filter_clusters_with_summary(black_box(&cluster_spec), black_box(cluster_page))
                .expect("group_u30_envdb cluster_spec");
            black_box((sum.matched_cluster_count, clusters.len()))
        });
    });
    cluster_grp.finish();

    let fasta_spec = MetadataFilterSpec::parse_where(Some(
        "is_centroid = true AND cluster_size >= 20 AND len = 100..300 AND cys = 0",
    ))
    .expect("fasta_spec")
    .with_page(FilterPageRequest::new_interactive(0, Some(50)));
    let fasta_page =
        FilterPageRequest::new_interactive(0, Some(50)).with_sort(FilterSortOrder::SeqLenDesc);

    let mut fasta_grp = c.benchmark_group("vg_export_filtered_fasta_page50");
    MeasurementTier::LargeCorpus.configure_group(&mut fasta_grp, None);
    fasta_grp.bench_function("u30_only", |b| {
        warm_u30_metadata_caches();
        let grp = common::uniref30_single_group();
        b.iter(|| {
            let bytes = grp
                .export_filtered_fasta(black_box(&fasta_spec), black_box(fasta_page))
                .expect("u30_only export_filtered_fasta");
            black_box(bytes.len())
        });
    });
    fasta_grp.bench_function("envdb_only", |b| {
        warm_env_metadata_caches();
        let grp = common::envdb_single_group();
        b.iter(|| {
            let bytes = grp
                .export_filtered_fasta(black_box(&fasta_spec), black_box(fasta_page))
                .expect("envdb_only export_filtered_fasta");
            black_box(bytes.len())
        });
    });
    fasta_grp.bench_function("group_u30_envdb", |b| {
        warm_vg_metadata_caches();
        let grp = common::u30_envdb_group();
        b.iter(|| {
            let bytes = grp
                .export_filtered_fasta(black_box(&fasta_spec), black_box(fasta_page))
                .expect("group_u30_envdb export_filtered_fasta");
            black_box(bytes.len())
        });
    });
    fasta_grp.finish();
}

fn bench_vault_group_search_and_colabfold(c: &mut Criterion) {
    if !common::uniref30_vault_path().exists() || !common::envdb_vault_path().exists() {
        return;
    }
    common::ensure_rayon_pool();
    let fx = vg_fixture();
    let combined_clusters = fx.u30_num_clusters + fx.env_num_clusters;

    let all_filter = MetadataFilterSpec::parse_where(None).expect("all_filter");
    let lim25 = NonZeroU32::new(25).expect("25");
    let lim50 = NonZeroU32::new(50).expect("50");

    let mut prosite_grp = c.benchmark_group("vg_prosite_syncmer_anchored");
    MeasurementTier::LargeCorpus.configure_group(
        &mut prosite_grp,
        Some(Throughput::Elements(combined_clusters)),
    );
    let pattern = "G-K-S-T-L-L-K-L-I-M";
    prosite_grp.bench_function("u30_only", |b| {
        let grp = common::uniref30_single_group();
        b.iter(|| {
            let dto = grp
                .search_prosite(
                    black_box(pattern),
                    black_box(&all_filter),
                    lim25,
                    PrositeScanMode::CentroidFast,
                    FederatedDedupMode::DeduplicateByAccessionAndLength,
                )
                .expect("u30_only search_prosite");
            black_box((dto.matched_seq_count, dto.sample_hits.len()))
        });
    });
    prosite_grp.bench_function("envdb_only", |b| {
        let grp = common::envdb_single_group();
        b.iter(|| {
            let dto = grp
                .search_prosite(
                    black_box(pattern),
                    black_box(&all_filter),
                    lim25,
                    PrositeScanMode::CentroidFast,
                    FederatedDedupMode::DeduplicateByAccessionAndLength,
                )
                .expect("envdb_only search_prosite");
            black_box((dto.matched_seq_count, dto.sample_hits.len()))
        });
    });
    prosite_grp.bench_function("group_u30_envdb", |b| {
        let grp = common::u30_envdb_group();
        b.iter(|| {
            let dto = grp
                .search_prosite(
                    black_box(pattern),
                    black_box(&all_filter),
                    lim25,
                    PrositeScanMode::CentroidFast,
                    FederatedDedupMode::DeduplicateByAccessionAndLength,
                )
                .expect("group_u30_envdb search_prosite");
            black_box((dto.matched_seq_count, dto.sample_hits.len()))
        });
    });
    prosite_grp.finish();

    let homolog_params = HomologSearchParams {
        min_pct_id: 50,
        min_cov: 50,
        max_e_value: None,
        comp_bias: CompositionBiasMode::LocalSlidingWindow20,
        scoring_mode: ScoringMode::StandardBlosum62,
        pass_mode: HomologSearchPassMode::TwoPassForced,
        candidate_seqs: None,
        external_seed_centroids: &[],
        centroid_len_policy:
            pvault_query::reader::CentroidLengthPolicy::AdaptiveExcisedHostContainment(
                pvault_query::reader::ExcisedHostContainmentConfig::DISCOVERY_AND_AUDIT_DEFAULT,
            ),
    };

    let mut homolog_grp = c.benchmark_group("vg_homolog_search_syncmer_dp");
    MeasurementTier::LargeCorpus.configure_group(
        &mut homolog_grp,
        Some(Throughput::Elements(combined_clusters)),
    );
    homolog_grp.bench_function("u30_only", |b| {
        let grp = common::uniref30_single_group();
        b.iter(|| {
            let dto = grp
                .search_homologs(
                    black_box(&fx.query_seq_ascii),
                    black_box(&homolog_params),
                    black_box(&all_filter),
                    lim50,
                    FederatedDedupMode::DeduplicateByAccessionAndLength,
                )
                .expect("u30_only search_homologs");
            black_box((dto.matched_cluster_count, dto.clusters.len()))
        });
    });
    homolog_grp.bench_function("envdb_only", |b| {
        let grp = common::envdb_single_group();
        b.iter(|| {
            let dto = grp
                .search_homologs(
                    black_box(&fx.query_seq_ascii),
                    black_box(&homolog_params),
                    black_box(&all_filter),
                    lim50,
                    FederatedDedupMode::DeduplicateByAccessionAndLength,
                )
                .expect("envdb_only search_homologs");
            black_box((dto.matched_cluster_count, dto.clusters.len()))
        });
    });
    homolog_grp.bench_function("group_u30_envdb", |b| {
        let grp = common::u30_envdb_group();
        b.iter(|| {
            let dto = grp
                .search_homologs(
                    black_box(&fx.query_seq_ascii),
                    black_box(&homolog_params),
                    black_box(&all_filter),
                    lim50,
                    FederatedDedupMode::DeduplicateByAccessionAndLength,
                )
                .expect("group_u30_envdb search_homologs");
            black_box((dto.matched_cluster_count, dto.clusters.len()))
        });
    });
    homolog_grp.finish();

    let cf_max_seqs = NonZeroU32::new(512).expect("512");
    let cf_opts_primary = ColabFoldSynthesisOptions {
        mode: ColabFoldSearchMode::UnpairedOnly,
        env_mode: ColabFoldEnvMode::PrimaryOnly,
        template_mode: pvault_query::colabfold::ColabFoldTemplateMode::Disabled,
        max_seqs: cf_max_seqs,
        pairing_strategy: ParalogPairingStrategy::BestIdentity,
        pair_coverage: pvault_query::colabfold::MultimerPairCoverage::default(),
        filter_mode: pvault_query::colabfold::ColabFoldFilterMode::default(),
        subsampling: MsaSubsamplingMode::default(),
        pass_mode: HomologSearchPassMode::TwoPassForced,
        template_seed_policy: pvault_query::TemplateSeedPolicy::AllowProjected3DiSeed,
    };
    let cf_opts_with_env = ColabFoldSynthesisOptions {
        env_mode: ColabFoldEnvMode::IncludeEnvDb,
        ..cf_opts_primary
    };
    let cf_opts_with_templates = ColabFoldSynthesisOptions {
        template_mode: pvault_query::colabfold::ColabFoldTemplateMode::M8Only,
        ..cf_opts_primary
    };

    let mut cf_grp = c.benchmark_group("vg_colabfold_msa_synthesis");
    MeasurementTier::LargeCorpus.configure_group(&mut cf_grp, None);
    cf_grp.bench_function("u30_only", |b| {
        let grp = common::uniref30_single_group();
        b.iter(|| {
            let bundle = grp
                .synthesize_colabfold_with_options(
                    black_box(&fx.query_fasta),
                    black_box(cf_opts_primary),
                )
                .expect("u30_only synthesize_colabfold");
            black_box((bundle.uniref_a3m.len(), bundle.tarball_gz.len()))
        });
    });
    if common::swissprot_p3d_path().exists() {
        cf_grp.bench_function("u30_only_with_templates", |b| {
            let svc = common::uniref30_service_with_3d();
            b.iter(|| {
                let bundle = svc
                    .synthesize_colabfold_with_options(
                        black_box(&fx.query_fasta),
                        black_box(cf_opts_with_templates),
                    )
                    .expect("u30_only_with_templates synthesize_colabfold");
                black_box((
                    bundle.uniref_a3m.len(),
                    bundle.pdb70_m8.len(),
                    bundle.tarball_gz.len(),
                ))
            });
        });
    }
    cf_grp.bench_function("envdb_only", |b| {
        let grp = common::envdb_single_group();
        b.iter(|| {
            let bundle = grp
                .synthesize_colabfold_with_options(
                    black_box(&fx.query_fasta),
                    black_box(cf_opts_primary),
                )
                .expect("envdb_only synthesize_colabfold");
            black_box((bundle.uniref_a3m.len(), bundle.tarball_gz.len()))
        });
    });
    cf_grp.bench_function("group_u30_envdb", |b| {
        let grp = common::u30_envdb_group();
        b.iter(|| {
            let bundle = grp
                .synthesize_colabfold_with_options(
                    black_box(&fx.query_fasta),
                    black_box(cf_opts_with_env),
                )
                .expect("group_u30_envdb synthesize_colabfold");
            black_box((
                bundle.uniref_a3m.len(),
                bundle.env_a3m.as_ref().map_or(0, Vec::len),
                bundle.tarball_gz.len(),
            ))
        });
    });
    cf_grp.finish();

    // RM-198: Real-corpus cold vs warm Layer-1 (`/ticket/pair` -> `/ticket/msa`) and Layer-2
    // (multi-binder `A+C` after `A+B` and repeat `A+B`) benchmark group.
    let u30_reader = common::uniref30_reader();
    let mut picked_seqs: Vec<String> = Vec::with_capacity(3);
    for c in u30_reader.index_view().clusters().iter() {
        if (140..=220).contains(&c.centroid_len)
            && (80..=300).contains(&c.member_count)
            && let Some(sid) = SeqId::new(c.first_seq_id)
            && let Ok(res) = u30_reader.decode_sequence(sid)
        {
            let ascii: String = res.iter().map(|r| char::from(r.to_ascii_upper())).collect();
            if !picked_seqs.contains(&ascii) {
                picked_seqs.push(ascii);
                if picked_seqs.len() == 3 {
                    break;
                }
            }
        }
    }
    if picked_seqs.len() == 3 {
        let fasta_ab = format!(">101\n{}\n>102\n{}\n", picked_seqs[0], picked_seqs[1]);
        let fasta_ac = format!(">101\n{}\n>102\n{}\n", picked_seqs[0], picked_seqs[2]);
        let base_svc = if common::swissprot_p3d_path().exists() {
            common::uniref30_service_with_3d().clone()
        } else {
            common::uniref30_service_plain().clone()
        };
        let pair_opts = ColabFoldSynthesisOptions {
            mode: ColabFoldSearchMode::PairedOnly,
            env_mode: ColabFoldEnvMode::PrimaryOnly,
            template_mode: pvault_query::colabfold::ColabFoldTemplateMode::Disabled,
            ..cf_opts_primary
        };
        let msa_opts = if common::swissprot_p3d_path().exists() {
            cf_opts_with_templates
        } else {
            cf_opts_primary
        };
        let scope = [0x42u8; 32];

        let mut cc_grp = c.benchmark_group("vg_colabfold_chain_cache");
        MeasurementTier::LargeCorpus.configure_group(&mut cc_grp, None);

        cc_grp.bench_function("cold_unpaired_ab", |b| {
            b.iter(|| {
                let bundle = base_svc
                    .synthesize_colabfold_with_options(black_box(&fasta_ab), black_box(msa_opts))
                    .expect("cold_unpaired_ab");
                black_box((bundle.uniref_a3m.len(), bundle.tarball_gz.len()))
            });
        });

        cc_grp.bench_function("warm_l1_unpaired_ab_after_pair", |b| {
            b.iter_batched(
                || {
                    let cache = Arc::new(ColabFoldChainCache::new(
                        ColabFoldChainCacheConfig::default(),
                    ));
                    let svc = base_svc
                        .clone()
                        .with_colabfold_chain_cache(cache)
                        .with_colabfold_chain_cache_scope(scope, ChainCachePolicy::Enabled);
                    let _ = svc
                        .synthesize_colabfold_with_options(&fasta_ab, pair_opts)
                        .expect("prewarm pair");
                    svc
                },
                |svc| {
                    let bundle = svc
                        .synthesize_colabfold_with_options(
                            black_box(&fasta_ab),
                            black_box(msa_opts),
                        )
                        .expect("warm_l1_unpaired_ab");
                    black_box((bundle.uniref_a3m.len(), bundle.tarball_gz.len()))
                },
                criterion::BatchSize::LargeInput,
            );
        });

        cc_grp.bench_function("warm_l2_multibinder_ac_after_ab", |b| {
            b.iter_batched(
                || {
                    let cache = Arc::new(ColabFoldChainCache::new(
                        ColabFoldChainCacheConfig::default(),
                    ));
                    let svc = base_svc
                        .clone()
                        .with_colabfold_chain_cache(cache)
                        .with_colabfold_chain_cache_scope(scope, ChainCachePolicy::Enabled);
                    let _ = svc
                        .synthesize_colabfold_with_options(&fasta_ab, msa_opts)
                        .expect("prewarm ab");
                    svc
                },
                |svc| {
                    let bundle = svc
                        .synthesize_colabfold_with_options(
                            black_box(&fasta_ac),
                            black_box(msa_opts),
                        )
                        .expect("warm_l2_multibinder_ac");
                    black_box((bundle.uniref_a3m.len(), bundle.tarball_gz.len()))
                },
                criterion::BatchSize::LargeInput,
            );
        });

        cc_grp.bench_function("warm_l2_repeat_ab", |b| {
            let cache = Arc::new(ColabFoldChainCache::new(
                ColabFoldChainCacheConfig::default(),
            ));
            let svc = base_svc
                .clone()
                .with_colabfold_chain_cache(cache)
                .with_colabfold_chain_cache_scope(scope, ChainCachePolicy::Enabled);
            let _ = svc
                .synthesize_colabfold_with_options(&fasta_ab, msa_opts)
                .expect("prewarm repeat ab");
            b.iter(|| {
                let bundle = svc
                    .synthesize_colabfold_with_options(black_box(&fasta_ab), black_box(msa_opts))
                    .expect("warm_l2_repeat_ab");
                black_box((bundle.uniref_a3m.len(), bundle.tarball_gz.len()))
            });
        });

        cc_grp.finish();
    }
}

/// Lazily-initialized benchmark vault group accessor (`u30_only`, `envdb_only`, or the combined group).
type VaultGroupFactory =
    fn() -> &'static pvault_query::service::VaultGroup<pvault_storage::backend::LocalMmapStorage>;

/// Benchmarks one `WHERE` spec (page 50) across the requested vault targets.
fn bench_where_spec_targets(
    c: &mut Criterion,
    group_name: &str,
    spec: &MetadataFilterSpec,
    targets: &[(&str, VaultGroupFactory)],
) {
    let mut grp = c.benchmark_group(group_name);
    MeasurementTier::LargeCorpus.configure_group(&mut grp, None);
    for &(label, make_group) in targets {
        grp.bench_function(label, |b| {
            let vg = make_group();
            let _ = vg.filter_metadata_with_summary(spec).expect("warmup");
            b.iter(|| {
                let sum = vg
                    .filter_metadata_with_summary(black_box(spec))
                    .expect("where spec");
                black_box((
                    sum.matched_seq_count,
                    sum.matched_cluster_count,
                    sum.records.len(),
                ))
            });
        });
    }
    grp.finish();
}

/// `RM-95` planner scenarios absent from the centred-distribution `WHERE` suite: a broad Tier-0
/// taxonomy bitmap paired with a rare biophysical tail (broad Pass-0 deferral,
/// `INV-HIST-CROSSOVER-4`) and a skewed-tail conjunction whose static bin-width order disagrees with
/// the empirical survival order (`INV-HIST-PRED-ORDER-2`).
fn bench_vault_group_rm95_planner(c: &mut Criterion) {
    if !common::uniref30_vault_path().exists() || !common::envdb_vault_path().exists() {
        return;
    }
    common::ensure_rayon_pool();

    let broad_clade_spec =
        MetadataFilterSpec::parse_where(Some("clade = 'Bacteria' AND cys >= 12 AND pi >= 10.0"))
            .expect("broad_clade_spec")
            .with_page(
                FilterPageRequest::new_interactive(0, Some(50))
                    .with_histograms(FilterHistogramPolicy::IncludeHistograms),
            );
    bench_where_spec_targets(
        c,
        "vg_where_broad_clade_rare_tail_page50",
        &broad_clade_spec,
        &[("u30_only", common::uniref30_single_group)],
    );

    // One-time `VaultColumnStats` construction cost at `VaultReader::open` (warm page cache).
    let mut stats_grp = c.benchmark_group("vg_column_stats_build");
    MeasurementTier::LargeCorpus.configure_group(&mut stats_grp, None);
    stats_grp.bench_function("u30_only", |b| {
        let reader = common::uniref30_reader();
        b.iter(|| {
            black_box(pvault_storage::reader::build_vault_column_stats(
                &reader.index_view(),
            ))
        });
    });
    stats_grp.bench_function("envdb_only", |b| {
        let reader = common::envdb_reader();
        b.iter(|| {
            black_box(pvault_storage::reader::build_vault_column_stats(
                &reader.index_view(),
            ))
        });
    });
    stats_grp.finish();

    let skewed_spec = MetadataFilterSpec::parse_where(Some(
        "gravy < 0.5 AND charge >= -20.0 AND cys >= 8 AND aromatic_pct >= 14.0",
    ))
    .expect("skewed_spec")
    .with_page(
        FilterPageRequest::new_interactive(0, Some(50))
            .with_histograms(FilterHistogramPolicy::IncludeHistograms),
    );
    bench_where_spec_targets(
        c,
        "vg_where_skewed_tail_4col_page50",
        &skewed_spec,
        &[
            ("u30_only", common::uniref30_single_group),
            ("envdb_only", common::envdb_single_group),
            ("group_u30_envdb", common::u30_envdb_group),
        ],
    );

    let metric_sort_offset_spec = MetadataFilterSpec::parse_where(Some(
        "is_centroid = true AND len = 100..300 AND gravy > 0.0",
    ))
    .expect("metric_sort_offset_spec")
    .with_page(
        FilterPageRequest::new(5000, 50, FilterSortOrder::GravyAsc)
            .with_histograms(FilterHistogramPolicy::IncludeHistograms),
    );
    bench_where_spec_targets(
        c,
        "vg_where_metric_sort_gravy_asc_offset5000_page50",
        &metric_sort_offset_spec,
        &[("group_u30_envdb", common::u30_envdb_group)],
    );

    let not_pushdown_spec = MetadataFilterSpec::parse_where(Some(
        "NOT (gravy < -0.5 AND cys = 0) AND tax_id = 9606 AND len = 100..300",
    ))
    .expect("not_pushdown_spec")
    .with_page(
        FilterPageRequest::new_interactive(0, Some(50))
            .with_histograms(FilterHistogramPolicy::IncludeHistograms),
    );
    bench_where_spec_targets(
        c,
        "vg_where_not_candidate_pushdown_page50",
        &not_pushdown_spec,
        &[("u30_only", common::uniref30_single_group)],
    );
}

criterion_group!(
    benches,
    bench_vault_group_lookup,
    bench_vault_group_where_and_export,
    bench_vault_group_search_and_colabfold,
    bench_vault_group_rm95_planner
);
criterion_main!(benches);
