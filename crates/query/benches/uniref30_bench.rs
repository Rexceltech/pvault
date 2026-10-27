#![expect(
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    reason = "Criterion benchmark harness uses expect on local UniRef30 and SwissProt 3D vault data"
)]

mod common;

use bytes::Bytes;
use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use pvault_codec::delta_codec::{
    DeltaDecodeContext, decode_record_to_a3m_sliced_with_lut_into,
    decode_record_to_a3m_with_lut_into,
};
use pvault_core::search::PrositePattern;
use pvault_core::types::{
    CentroidPos, ClusterId, ClusterMemberRole, ColumnWindow, LengthBucket, Residue, SeqId,
};
use pvault_query::dsl::{FilterExpr, FilterPageRequest};
use pvault_query::reader::lookup::ColumnConstraint;
use pvault_query::reader::tree::{
    AsrSubstitutionModel, PhylogeneticTree, TreeBuildQuery, TreeNodeId, TreeNodeKind,
};
use pvault_query::reader::{
    CentroidProfile, CladeConservationProfile, VaultConservationExt, VaultEpistasisExt,
    VaultLookupExt, VaultSearchExt, VaultTreeExt,
};
use pvault_query::service::MetadataFilterSpec;
use pvault_storage::backend::VaultStorage;
use roaring::RoaringBitmap;
use std::hint::black_box;
use std::num::NonZeroU32;
use std::sync::OnceLock;
use std::time::Duration;

struct UniRef30SampleClusters {
    m150: ClusterId,
    m2000: ClusterId,
    m6000: ClusterId,
}

fn sample_clusters() -> &'static UniRef30SampleClusters {
    static SAMPLES: OnceLock<UniRef30SampleClusters> = OnceLock::new();
    SAMPLES.get_or_init(|| {
        let reader = common::uniref30_reader();
        let clusters = reader.index_view().clusters();
        let cid0 = ClusterId::new(0).expect("ClusterId(0)");
        let m150 = clusters
            .iter()
            .position(|c| (145..=160).contains(&c.member_count))
            .and_then(|i| ClusterId::new(i as u32))
            .unwrap_or(cid0);
        let m2000 = clusters
            .iter()
            .position(|c| (1900..=2100).contains(&c.member_count))
            .and_then(|i| ClusterId::new(i as u32))
            .unwrap_or(cid0);
        let m6000 = clusters
            .iter()
            .position(|c| c.member_count >= 5500)
            .and_then(|i| ClusterId::new(i as u32))
            .unwrap_or(cid0);
        UniRef30SampleClusters { m150, m2000, m6000 }
    })
}

struct UniRef30Cluster150Fixture {
    cid: ClusterId,
    first_seq_id: u32,
    member_count: u32,
    profile: CentroidProfile,
    block_bytes: Bytes,
    slice_win: ColumnWindow,
    phylo_tree: PhylogeneticTree,
    root_nid: TreeNodeId,
    desc_nid: TreeNodeId,
    clade_prof: CladeConservationProfile,
    unaligned_construct: Vec<Residue>,
    all_cands: RoaringBitmap,
    active_rules: Vec<ColumnConstraint>,
}

fn cluster_150_fixture() -> &'static UniRef30Cluster150Fixture {
    static FIXTURE: OnceLock<UniRef30Cluster150Fixture> = OnceLock::new();
    FIXTURE.get_or_init(|| {
        let reader = common::uniref30_reader();
        let cid = sample_clusters().m150;
        let meta = &reader.index_view().clusters()[cid.get() as usize];
        let profile = reader
            .unpack_centroid_profile(cid)
            .expect("unpack_centroid_profile cid_150");
        let extent = meta.delta_extent().expect("cid_150 delta_extent");
        let block_bytes = reader
            .storage()
            .fetch_extent(extent)
            .expect("fetch cid_150 delta_extent");
        let slice_win =
            ColumnWindow::from_raw(CentroidPos(20), 80).expect("valid 80-col viewport window");

        let tree_query = TreeBuildQuery::new(cid);
        let phylo_tree = reader
            .compute_cluster_phylogeny(&tree_query)
            .expect("compute_cluster_phylogeny cid_150");
        let root_nid = phylo_tree.root.expect("tree root");
        let mut desc_nid = root_nid;
        for _ in 0..4 {
            if let Some(lc) = phylo_tree.nodes[desc_nid.as_usize()].left_child
                && matches!(
                    phylo_tree.nodes[lc.as_usize()].kind,
                    TreeNodeKind::Internal { .. }
                )
            {
                desc_nid = lc;
            }
        }

        let clade_prof = reader
            .compute_filtered_column_profile(cid, None)
            .expect("compute_filtered_column_profile cid_150");
        let mut mutated_construct = profile.residues.clone();
        let mut mut_applied = 0usize;
        for (i, slot) in mutated_construct.iter_mut().enumerate() {
            if i % 5 == 0 && mut_applied < 16 {
                *slot = if *slot == Residue::A {
                    Residue::V
                } else {
                    Residue::A
                };
                mut_applied += 1;
            }
        }
        let mut unaligned_construct = vec![Residue::M];
        unaligned_construct.extend_from_slice(&mutated_construct);

        let mut all_cands = RoaringBitmap::new();
        all_cands.insert_range(meta.first_seq_id..(meta.first_seq_id + meta.member_count));
        let col1 = profile.residues[0].to_char();
        let col5 = profile.residues[4.min(profile.residues.len() - 1)].to_char();
        let rule_spec = format!("1{col1}, 5{col5}");
        let active_rules =
            ColumnConstraint::parse_rule_list(&rule_spec).expect("parse_rule_list cid_150");

        UniRef30Cluster150Fixture {
            cid,
            first_seq_id: meta.first_seq_id,
            member_count: meta.member_count,
            profile,
            block_bytes,
            slice_win,
            phylo_tree,
            root_nid,
            desc_nid,
            clade_prof,
            unaligned_construct,
            all_cands,
            active_rules,
        }
    })
}

struct UniRef30Rm42Fixture {
    lb0: RoaringBitmap,
    lb1: RoaringBitmap,
    lb2: RoaringBitmap,
    cluster_seeds: RoaringBitmap,
}

fn rm42_fixture() -> &'static UniRef30Rm42Fixture {
    static FIXTURE: OnceLock<UniRef30Rm42Fixture> = OnceLock::new();
    FIXTURE.get_or_init(|| {
        let reader = common::uniref30_reader();
        let meta = reader.metadata();
        let clusters = reader.index_view().clusters();
        let lb0 = meta.bitmap_for_length_bucket(LengthBucket::ALL[0]).clone();
        let lb1 = meta.bitmap_for_length_bucket(LengthBucket::ALL[1]).clone();
        let lb2 = meta.bitmap_for_length_bucket(LengthBucket::ALL[2]).clone();
        let mut cluster_seeds = RoaringBitmap::new();
        for c_meta in clusters.iter().step_by(36_294) {
            cluster_seeds.insert(c_meta.first_seq_id);
        }
        UniRef30Rm42Fixture {
            lb0,
            lb1,
            lb2,
            cluster_seeds,
        }
    })
}

fn bench_uniref30_single_thread(c: &mut Criterion) {
    if !common::uniref30_vault_path().exists() {
        return;
    }

    let seq0 = SeqId::new(0).expect("SeqId(0)");

    c.bench_function("uniref30_metadata_accession_lookup", |b| {
        let meta = common::uniref30_reader().metadata();
        let acc = "UniRef100_A0A952HFR0";
        b.iter(|| {
            let hit = meta.lookup_accession(black_box(acc));
            black_box(hit)
        });
    });

    c.bench_function("uniref30_metadata_prefix_lookup_top10", |b| {
        let meta = common::uniref30_reader().metadata();
        let lim = NonZeroU32::new(10).expect("non-zero");
        b.iter(|| {
            let hits = meta.scan_accession_prefix(black_box("UniRef100_A0A952"), lim);
            black_box(hits.len())
        });
    });

    c.bench_function("uniref30_description_page_decode", |b| {
        let meta = common::uniref30_reader().metadata();
        b.iter(|| {
            let desc = meta
                .get_description(black_box(seq0))
                .expect("get_description(seq0)");
            black_box(desc.len())
        });
    });

    c.bench_function("uniref30_header_page_cold_lz4_decode", |b| {
        let meta = common::uniref30_reader().metadata();
        let ring_seqs = (64 * 128).min(meta.num_seqs().max(1));
        for s in (0..ring_seqs).step_by(128) {
            let _ = meta.get_header(SeqId::new(s).expect("valid SeqId"));
        }
        let mut cursor = 0u32;
        b.iter(|| {
            let sid = SeqId::new(cursor).expect("valid SeqId");
            cursor = (cursor + 128) % ring_seqs;
            let hdr = meta.get_header(black_box(sid)).expect("get_header(sid)");
            black_box(hdr.0.len() + hdr.1.len())
        });
    });

    c.bench_function("uniref30_seq_tax_u32_o1_rank_lookup", |b| {
        let meta = common::uniref30_reader().metadata();
        b.iter(|| {
            let tid = meta.seq_tax_id(black_box(seq0)).expect("seq_tax_id");
            let label = meta.taxon_display_label(tid);
            black_box((tid.get(), label.len()))
        });
    });

    c.bench_function("uniref30_rm42_boolean_algebra_345m", |b| {
        let reader = common::uniref30_reader();
        let fx = rm42_fixture();
        b.iter(|| {
            let mut bm = black_box(&fx.lb1) - black_box(&fx.lb2);
            reader.remove_clusters_containing(&mut bm, black_box(&fx.cluster_seeds));
            bm |= black_box(&fx.lb0);
            black_box(bm.len())
        });
    });

    c.bench_function("uniref30_single_seq_rans_decode", |b| {
        let reader = common::uniref30_reader();
        let cid_150 = sample_clusters().m150;
        let clusters = reader.index_view().clusters();
        let member_seq =
            SeqId::new(clusters[cid_150.get() as usize].first_seq_id + 1).expect("member SeqId");
        b.iter(|| {
            let seq = reader
                .decode_sequence(black_box(member_seq))
                .expect("decode_sequence");
            black_box(seq.len())
        });
    });

    c.bench_function("uniref30_cluster_150_a3m_single_thread", |b| {
        let reader = common::uniref30_reader();
        let fx = cluster_150_fixture();
        let view = reader.index_view();
        let meta = &view.clusters()[fx.cid.get() as usize];
        let tables = &view.header().global_rans_cdfs;
        let luts = reader.decode_luts();
        let mut a3m_scratch = Vec::with_capacity(fx.profile.residues.len() + 32);
        b.iter(|| {
            let mut total_bytes = 0usize;
            for m_idx in 0..fx.member_count {
                let raw_id = fx.first_seq_id + m_idx;
                let sid = SeqId::new(raw_id).expect("valid SeqId");
                let (entry, role) = view.resolve_cluster_member(meta, sid).expect("member");
                a3m_scratch.clear();
                if let ClusterMemberRole::DeltaRecord { .. } = role {
                    let rec = role.slice_from_block(&fx.block_bytes).expect("slice");
                    let ctx = DeltaDecodeContext {
                        tables,
                        luts,
                        centroid: &fx.profile.residues,
                        col_entropy_bins: &fx.profile.entropy_bins,
                        pct_id_to_centroid: entry.pct_id_to_centroid,
                    };
                    decode_record_to_a3m_with_lut_into(&ctx, rec, &mut a3m_scratch)
                        .expect("decode a3m");
                } else {
                    pvault_core::simd::extend_residues_ascii_upper(
                        &mut a3m_scratch,
                        &fx.profile.residues,
                    );
                }
                total_bytes += a3m_scratch.len();
            }
            black_box(total_bytes)
        });
    });

    c.bench_function("uniref30_cluster_150_viewport_sliced_single_thread", |b| {
        let reader = common::uniref30_reader();
        let fx = cluster_150_fixture();
        let view = reader.index_view();
        let meta = &view.clusters()[fx.cid.get() as usize];
        let tables = &view.header().global_rans_cdfs;
        let luts = reader.decode_luts();
        let mut a3m_scratch = Vec::with_capacity(128);
        b.iter(|| {
            let mut total_bytes = 0usize;
            for m_idx in 0..fx.member_count {
                let raw_id = fx.first_seq_id + m_idx;
                let sid = SeqId::new(raw_id).expect("valid SeqId");
                let (entry, role) = view.resolve_cluster_member(meta, sid).expect("member");
                a3m_scratch.clear();
                if let ClusterMemberRole::DeltaRecord { .. } = role {
                    let rec = role.slice_from_block(&fx.block_bytes).expect("slice");
                    let ctx = DeltaDecodeContext {
                        tables,
                        luts,
                        centroid: &fx.profile.residues,
                        col_entropy_bins: &fx.profile.entropy_bins,
                        pct_id_to_centroid: entry.pct_id_to_centroid,
                    };
                    decode_record_to_a3m_sliced_with_lut_into(
                        &ctx,
                        rec,
                        fx.slice_win,
                        &mut a3m_scratch,
                    )
                    .expect("decode sliced a3m");
                } else {
                    let rng = fx.slice_win.clamp_to_centroid(fx.profile.residues.len());
                    pvault_core::simd::extend_residues_ascii_upper(
                        &mut a3m_scratch,
                        &fx.profile.residues[rng],
                    );
                }
                total_bytes += a3m_scratch.len();
            }
            black_box(total_bytes)
        });
    });
}

fn bench_uniref30_multi_thread(c: &mut Criterion) {
    if !common::uniref30_vault_path().exists() {
        return;
    }

    c.bench_function("uniref30_cluster_150_msa_a3m", |b| {
        common::ensure_rayon_pool();
        let reader = common::uniref30_reader();
        let cid_150 = sample_clusters().m150;
        b.iter(|| {
            let rows = reader
                .reconstruct_cluster_a3m(black_box(cid_150), 0, 0)
                .expect("reconstruct_cluster_a3m 150");
            black_box(rows.len())
        });
    });

    c.bench_function("uniref30_cluster_2000_msa_a3m", |b| {
        common::ensure_rayon_pool();
        let reader = common::uniref30_reader();
        let cid_2000 = sample_clusters().m2000;
        b.iter(|| {
            let rows = reader
                .reconstruct_cluster_a3m(black_box(cid_2000), 0, 0)
                .expect("reconstruct_cluster_a3m 2000");
            black_box(rows.len())
        });
    });

    c.bench_function("uniref30_cluster_6000_msa_a3m", |b| {
        common::ensure_rayon_pool();
        let reader = common::uniref30_reader();
        let cid_6000 = sample_clusters().m6000;
        b.iter(|| {
            let rows = reader
                .reconstruct_cluster_a3m(black_box(cid_6000), 0, 0)
                .expect("reconstruct_cluster_a3m 6000");
            black_box(rows.len())
        });
    });

    c.bench_function("uniref30_cluster_150_phylogeny_nj", |b| {
        common::ensure_rayon_pool();
        let reader = common::uniref30_reader();
        let fx = cluster_150_fixture();
        let tree_query = TreeBuildQuery::new(fx.cid);
        b.iter(|| {
            let t = reader
                .compute_cluster_phylogeny(black_box(&tree_query))
                .expect("compute_cluster_phylogeny cid_150");
            black_box(t.nodes.len())
        });
    });

    c.bench_function("uniref30_cluster_150_asr_reconstruct_root_blosum62", |b| {
        common::ensure_rayon_pool();
        let fx = cluster_150_fixture();
        b.iter(|| {
            let asr = fx
                .phylo_tree
                .reconstruct_ancestral_node(
                    black_box(fx.root_nid),
                    black_box(AsrSubstitutionModel::Blosum62Empirical),
                )
                .expect("reconstruct_ancestral_node root");
            black_box(asr.mean_posterior_prob)
        });
    });

    c.bench_function(
        "uniref30_cluster_150_asr_reconstruct_descendant_blosum62",
        |b| {
            common::ensure_rayon_pool();
            let fx = cluster_150_fixture();
            b.iter(|| {
                let asr = fx
                    .phylo_tree
                    .reconstruct_ancestral_node(
                        black_box(fx.desc_nid),
                        black_box(AsrSubstitutionModel::Blosum62Empirical),
                    )
                    .expect("reconstruct_ancestral_node descendant");
                black_box(asr.mean_posterior_prob)
            });
        },
    );

    c.bench_function(
        "uniref30_cluster_150_epistasis_evaluate_construct_16mut",
        |b| {
            common::ensure_rayon_pool();
            let reader = common::uniref30_reader();
            let fx = cluster_150_fixture();
            b.iter(|| {
                let fit = reader
                    .evaluate_construct_fitness(
                        black_box(fx.cid),
                        black_box(&fx.clade_prof),
                        black_box(&fx.unaligned_construct),
                    )
                    .expect("evaluate_construct_fitness cid_150");
                black_box(fit.delta_e_total)
            });
        },
    );

    c.bench_function("uniref30_cluster_150_filter_by_column_constraints", |b| {
        common::ensure_rayon_pool();
        let reader = common::uniref30_reader();
        let fx = cluster_150_fixture();
        b.iter(|| {
            let bm = reader
                .filter_cluster_by_column_constraints(
                    black_box(fx.cid),
                    black_box(&fx.all_cands),
                    black_box(&fx.active_rules),
                )
                .expect("filter_cluster_by_column_constraints cid_150");
            black_box(bm.len())
        });
    });

    // Large-Corpus Tier (10 samples) for full 36.29M-cluster / 345.24M-sequence scans
    let mut scan_group = c.benchmark_group("uniref30_corpus_scans_36m");
    scan_group.sample_size(10);
    scan_group.warm_up_time(Duration::from_secs(1));
    scan_group.measurement_time(Duration::from_secs(5));
    scan_group.throughput(Throughput::Elements(36_293_491));

    scan_group.bench_function("motif_scan_cx2c", |b| {
        common::ensure_rayon_pool();
        let reader = common::uniref30_reader();
        let pattern = PrositePattern::compile("C-x(2)-C").expect("compile PROSITE pattern");
        let _ = reader.scan_centroids_prosite(black_box(&pattern), None);
        b.iter(|| {
            let hits = reader.scan_centroids_prosite(black_box(&pattern), None);
            black_box(hits.len())
        });
    });

    scan_group.bench_function("motif_scan_syncmer_anchored", |b| {
        common::ensure_rayon_pool();
        let reader = common::uniref30_reader();
        let anchored_pattern = PrositePattern::compile("G-K-S-T-L-L-K-L-I-M")
            .expect("compile anchored PROSITE pattern");
        let _ = reader.scan_centroids_prosite(black_box(&anchored_pattern), None);
        b.iter(|| {
            let hits = reader.scan_centroids_prosite(black_box(&anchored_pattern), None);
            black_box(hits.len())
        });
    });

    scan_group.bench_function("homology_two_stage_search", |b| {
        common::ensure_rayon_pool();
        let reader = common::uniref30_reader();
        let seq0 = SeqId::new(0).expect("SeqId(0)");
        let q_seq = reader.decode_sequence(seq0).expect("u30 decode seq0");
        b.iter(|| {
            let hits = reader.search_homologous_clusters(black_box(&q_seq), 60, None);
            black_box(hits.len())
        });
    });
    scan_group.finish();

    let mut u30_bio_group = c.benchmark_group("uniref30_where_exact_biophysics_345m");
    u30_bio_group.sample_size(10);
    u30_bio_group.throughput(Throughput::Elements(345_238_555));
    u30_bio_group.bench_function("eval_only", |b| {
        common::ensure_rayon_pool();
        let svc = common::uniref30_service_plain();
        let spec = MetadataFilterSpec::parse_where(Some(
            "cys = 0 AND gravy < 0.0 AND pi = 5.5..7.5 AND seq_entropy >= 3.0",
        ))
        .expect("u30_exact_spec")
        .with_page(FilterPageRequest::new_interactive(0, Some(50)));
        let _ = svc
            .evaluate_filter_expr(&spec.expr)
            .expect("warm u30 ExactMember evaluate_filter_expr");
        b.iter(|| {
            let hits = svc
                .evaluate_filter_expr(black_box(&spec.expr))
                .expect("u30 evaluate_filter_expr biophysics");
            black_box(hits.len())
        });
    });
    u30_bio_group.bench_function("page50_with_summary", |b| {
        common::ensure_rayon_pool();
        let svc = common::uniref30_service_plain();
        let spec = MetadataFilterSpec::parse_where(Some(
            "cys = 0 AND gravy < 0.0 AND pi = 5.5..7.5 AND seq_entropy >= 3.0",
        ))
        .expect("u30_exact_spec")
        .with_page(FilterPageRequest::new_interactive(0, Some(50)));
        let _ = svc
            .filter_metadata_with_summary(&spec)
            .expect("warm u30 filter_metadata_with_summary");
        b.iter(|| {
            let rep = svc
                .filter_metadata_with_summary(black_box(&spec))
                .expect("u30 filter_metadata_with_summary biophysics");
            black_box((rep.summary.matched_seq_count, rep.summary.records.len()))
        });
    });
    u30_bio_group.finish();

    let mut u30_new4_group = c.benchmark_group("uniref30_where_new4_biophysics_345m");
    u30_new4_group.sample_size(10);
    u30_new4_group.throughput(Throughput::Elements(345_238_555));
    u30_new4_group.bench_function("eval_only", |b| {
        common::ensure_rayon_pool();
        let svc = common::uniref30_service_plain();
        let spec = MetadataFilterSpec::parse_where(Some(
            "pro >= 1 AND a280 = 0.8..2.5 AND fcr = 0.15..0.35 AND max_hydro_19 <= 1.6",
        ))
        .expect("u30_new4_spec")
        .with_page(FilterPageRequest::new_interactive(0, Some(50)));
        let _ = svc
            .evaluate_filter_expr(&spec.expr)
            .expect("warm u30 new4 evaluate_filter_expr");
        b.iter(|| {
            let hits = svc
                .evaluate_filter_expr(black_box(&spec.expr))
                .expect("u30 new4 evaluate_filter_expr");
            black_box(hits.len())
        });
    });
    u30_new4_group.bench_function("page50_with_summary", |b| {
        common::ensure_rayon_pool();
        let svc = common::uniref30_service_plain();
        let spec = MetadataFilterSpec::parse_where(Some(
            "pro >= 1 AND a280 = 0.8..2.5 AND fcr = 0.15..0.35 AND max_hydro_19 <= 1.6",
        ))
        .expect("u30_new4_spec")
        .with_page(FilterPageRequest::new_interactive(0, Some(50)));
        let _ = svc
            .filter_metadata_with_summary(&spec)
            .expect("warm u30 new4 filter_metadata_with_summary");
        b.iter(|| {
            let rep = svc
                .filter_metadata_with_summary(black_box(&spec))
                .expect("u30 new4 filter_metadata_with_summary");
            black_box((rep.summary.matched_seq_count, rep.summary.records.len()))
        });
    });
    u30_new4_group.finish();

    // Cross-vault join benchmarks (`uniref30_2302.pvault` × `afdb_swissprot.p3d`)
    if common::swissprot_p3d_path().exists() {
        c.bench_function("p3d_swissprot_high_conf_3d_plddt85_uniref30", |b| {
            common::ensure_rayon_pool();
            let svc = common::uniref30_service_with_3d();
            let high_conf_3d_spec =
                MetadataFilterSpec::parse_where(Some("has_3d = true AND plddt >= 85"))
                    .expect("high_conf_3d spec")
                    .with_page(FilterPageRequest::new_interactive(0, Some(10)));
            // Warm cross-vault join cache once before timing
            let _ = svc
                .filter_metadata_with_summary(&high_conf_3d_spec)
                .expect("warm high_conf_3d_spec");
            b.iter(|| {
                let rep = svc
                    .filter_metadata_with_summary(black_box(&high_conf_3d_spec))
                    .expect("uniref30 filter_metadata_with_summary high_conf_3d");
                black_box((rep.summary.matched_seq_count, rep.summary.records.len()))
            });
        });

        c.bench_function("p3d_swissprot_c2h2_zinc_finger_3d_biophys_uniref30", |b| {
            common::ensure_rayon_pool();
            let svc = common::uniref30_service_with_3d();
            let c2h2_3d_biophys_u30_spec = MetadataFilterSpec::parse_where(Some(
                "has_3d = true AND plddt >= 80 AND len BETWEEN 150 AND 350 AND pi BETWEEN 5.5 AND 8.5 AND motif = 'C-x(2,4)-C-x(12)-H-x(3,5)-H'",
            ))
            .expect("c2h2_3d_biophys_u30_spec")
            .with_page(FilterPageRequest::new_interactive(0, Some(10)));
            let _ = svc
                .filter_metadata_with_summary(&c2h2_3d_biophys_u30_spec)
                .expect("warm c2h2_3d_biophys_u30_spec");
            b.iter(|| {
                let rep = svc
                    .filter_metadata_with_summary(black_box(&c2h2_3d_biophys_u30_spec))
                    .expect("c2h2_3d_biophys_u30");
                black_box((rep.summary.matched_seq_count, rep.summary.records.len()))
            });
        });

        let mut u30_exact_bio_group =
            c.benchmark_group("p3d_swissprot_exact_biophysics_3d_uniref30");
        u30_exact_bio_group.sample_size(10);
        u30_exact_bio_group.bench_function("page10_with_summary", |b| {
            common::ensure_rayon_pool();
            let svc = common::uniref30_service_with_3d();
            let exact_3d_biophys_u30_spec = MetadataFilterSpec::parse_where(Some(
                "has_3d = true AND plddt >= 85 AND len = 100..250 AND cys = 0 AND gravy < 0.0 AND pi = 5.5..7.5 AND seq_entropy >= 3.0",
            ))
            .expect("exact_3d_biophys_u30_spec")
            .with_page(FilterPageRequest::new_interactive(0, Some(10)));
            let _ = svc
                .filter_metadata_with_summary(&exact_3d_biophys_u30_spec)
                .expect("warm exact_3d_biophys_u30_spec");
            b.iter(|| {
                let rep = svc
                    .filter_metadata_with_summary(black_box(&exact_3d_biophys_u30_spec))
                    .expect("exact_3d_biophys_u30");
                black_box((rep.summary.matched_seq_count, rep.summary.records.len()))
            });
        });
        u30_exact_bio_group.finish();
    }

    let _ = FilterExpr::All;
}

criterion_group!(
    benches,
    bench_uniref30_single_thread,
    bench_uniref30_multi_thread
);
criterion_main!(benches);
