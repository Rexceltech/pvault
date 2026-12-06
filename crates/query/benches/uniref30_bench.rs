#![expect(
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    reason = "Criterion benchmark harness uses expect on local UniRef30 and SwissProt 3D vault data"
)]

mod common;

use bytes::Bytes;
use common::MeasurementTier;
use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use pvault_codec::delta_codec::{
    DeltaDecodeContext, decode_record_to_a3m_sliced_with_lut_into,
    decode_record_to_a3m_with_lut_into,
};
use pvault_core::types::{
    CentroidColSpan0, ClusterId, ClusterMemberRole, LengthBucket, Residue, SeqId,
};
use pvault_query::dsl::FilterPageRequest;
use pvault_query::prosite::PrositePattern;
use pvault_query::reader::lookup::ColumnConstraint;
use pvault_query::reader::tree::{
    AsrSubstitutionModel, PhylogeneticTree, TreeBuildQuery, TreeNodeId, TreeNodeKind,
};
use pvault_query::reader::{
    CentroidProfile, CladeConservationProfile, MsaExportQuery, VaultConservationExt,
    VaultEpistasisExt, VaultExportExt, VaultLookupExt, VaultSearchExt, VaultTreeExt,
};
use pvault_query::service::MetadataFilterSpec;
use pvault_storage::backend::VaultStorage;
use roaring::RoaringBitmap;
use std::hint::black_box;
use std::num::NonZeroU32;
use std::sync::OnceLock;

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

/// Strictly single-threaded cluster fixture (`INV-BENCH-THREAD-ISOLATION`):
/// Performs zero Rayon calls (`compute_cluster_phylogeny` and `compute_filtered_column_profile`
/// are isolated to `UniRef30MultiThreadPhyloFixture`).
struct UniRef30SingleThreadClusterFixture {
    cid: ClusterId,
    first_seq_id: u32,
    member_count: u32,
    profile: CentroidProfile,
    block_bytes: Bytes,
    slice_win: CentroidColSpan0,
    all_cands: RoaringBitmap,
    active_rules: Vec<ColumnConstraint>,
}

impl UniRef30SingleThreadClusterFixture {
    fn build(cid: ClusterId) -> Self {
        let reader = common::uniref30_reader();
        let meta = reader
            .index_view()
            .clusters()
            .get(cid.get() as usize)
            .expect("meta");
        let profile = reader
            .unpack_centroid_profile(cid)
            .expect("unpack_centroid_profile");
        let extent = meta.delta_extent().expect("delta_extent");
        let block_bytes = reader
            .storage()
            .fetch_extent(extent)
            .expect("fetch delta_extent");
        let slice_win = CentroidColSpan0::from_raw(20, 80).expect("valid 80-col viewport window");
        let mut all_cands = RoaringBitmap::new();
        all_cands.insert_range(meta.first_seq_id..(meta.first_seq_id + meta.member_count));
        let col1 = profile.residues[0].to_char();
        let col5 = profile.residues[4.min(profile.residues.len() - 1)].to_char();
        let rule_spec = format!("1{col1}, 5{col5}");
        let active_rules =
            ColumnConstraint::parse_rule_list(&rule_spec).expect("parse_rule_list single_thread");
        Self {
            cid,
            first_seq_id: meta.first_seq_id,
            member_count: meta.member_count,
            profile,
            block_bytes,
            slice_win,
            all_cands,
            active_rules,
        }
    }
}

fn cluster_6000_single_thread_fixture() -> &'static UniRef30SingleThreadClusterFixture {
    static FIXTURE: OnceLock<UniRef30SingleThreadClusterFixture> = OnceLock::new();
    FIXTURE.get_or_init(|| UniRef30SingleThreadClusterFixture::build(sample_clusters().m6000))
}

fn cluster_150_single_thread_fixture() -> &'static UniRef30SingleThreadClusterFixture {
    static FIXTURE: OnceLock<UniRef30SingleThreadClusterFixture> = OnceLock::new();
    FIXTURE.get_or_init(|| UniRef30SingleThreadClusterFixture::build(sample_clusters().m150))
}

struct UniRef30MultiThreadPhyloFixture {
    cid: ClusterId,
    phylo_tree: PhylogeneticTree,
    root_nid: TreeNodeId,
    desc_nid: TreeNodeId,
    clade_prof: CladeConservationProfile,
    unaligned_construct: Vec<Residue>,
}

fn cluster_150_phylo_fixture() -> &'static UniRef30MultiThreadPhyloFixture {
    static FIXTURE: OnceLock<UniRef30MultiThreadPhyloFixture> = OnceLock::new();
    FIXTURE.get_or_init(|| {
        common::ensure_rayon_pool();
        let reader = common::uniref30_reader();
        let st = cluster_150_single_thread_fixture();
        let cid = st.cid;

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
        let mut mutated_construct = st.profile.residues.clone();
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

        UniRef30MultiThreadPhyloFixture {
            cid,
            phylo_tree,
            root_nid,
            desc_nid,
            clade_prof,
            unaligned_construct,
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

    c.bench_function("uniref30_column_stats_persisted_o1", |b| {
        let reader = common::uniref30_reader();
        b.iter(|| {
            let stats = reader.column_stats();
            black_box(stats)
        });
    });

    c.bench_function("uniref30_seq_species_id_lut_o1", |b| {
        let meta = common::uniref30_reader().metadata();
        b.iter(|| {
            let sp = meta.species_tax_id_for_seq(black_box(seq0));
            black_box(sp)
        });
    });

    if common::uniref30_reader().metadata().taxonomy().is_some() {
        c.bench_function("uniref30_clade_enterobacterales_euler_bitmap", |b| {
            let meta = common::uniref30_reader().metadata();
            let sel = pvault_storage::taxonomy::CladeSelector::parse("Enterobacterales");
            b.iter(|| {
                let bm = meta
                    .eval_clade_bitmap(black_box(&sel))
                    .expect("eval_clade_bitmap");
                black_box(bm.len())
            });
        });

        c.bench_function("uniref30_clade_bacteria_dfs_rank_range_bitmap", |b| {
            let meta = common::uniref30_reader().metadata();
            let sel = pvault_storage::taxonomy::CladeSelector::parse("Bacteria");
            b.iter(|| {
                let bm = meta
                    .eval_clade_bitmap(black_box(&sel))
                    .expect("eval_clade_bitmap Bacteria");
                black_box(bm.len())
            });
        });

        c.bench_function("uniref30_taxon_lineage_path_lookup", |b| {
            let pvtax = common::uniref30_reader()
                .metadata()
                .taxonomy()
                .expect("tax.pvtax")
                .clone();
            let tid = pvault_core::types::TaxId::new(9606).expect("TaxId(9606)");
            b.iter(|| {
                let mut cur = Some(black_box(tid));
                let mut depth = 0usize;
                while let Some(t) = cur {
                    let Some(node) = pvtax.resolve_tax_id(t) else {
                        break;
                    };
                    depth += node.scientific_name.len();
                    cur = node.parent_tax_id;
                }
                black_box(depth)
            });
        });
    }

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
        let member_seq = SeqId::new(
            clusters
                .get(cid_150.get() as usize)
                .expect("meta")
                .first_seq_id
                + 1,
        )
        .expect("member SeqId");
        b.iter(|| {
            let seq = reader
                .decode_sequence(black_box(member_seq))
                .expect("decode_sequence");
            black_box(seq.len())
        });
    });

    c.bench_function("uniref30_cluster_6000_a3m_single_thread", |b| {
        let reader = common::uniref30_reader();
        let fx = cluster_6000_single_thread_fixture();
        let view = reader.index_view();
        let meta = view.clusters().get(fx.cid.get() as usize).expect("meta");
        let tables = &view.header().global_rans_cdfs;
        let luts = reader.decode_luts();
        let mut a3m_scratch = Vec::with_capacity(fx.profile.residues.len() + 32);
        b.iter(|| {
            let mut total_bytes = 0usize;
            for m_idx in 0..fx.member_count {
                let raw_id = fx.first_seq_id + m_idx;
                let sid = SeqId::new(raw_id).expect("valid SeqId");
                let (entry, role) = view
                    .resolve_cluster_member(fx.cid, &meta, sid)
                    .expect("member");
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
                    decode_record_to_a3m_with_lut_into(&ctx, rec, entry.seq_len, &mut a3m_scratch)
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

    c.bench_function("uniref30_cluster_6000_viewport_sliced_single_thread", |b| {
        let reader = common::uniref30_reader();
        let fx = cluster_6000_single_thread_fixture();
        let view = reader.index_view();
        let meta = view.clusters().get(fx.cid.get() as usize).expect("meta");
        let tables = &view.header().global_rans_cdfs;
        let luts = reader.decode_luts();
        let mut a3m_scratch = Vec::with_capacity(128);
        b.iter(|| {
            let mut total_bytes = 0usize;
            for m_idx in 0..fx.member_count {
                let raw_id = fx.first_seq_id + m_idx;
                let sid = SeqId::new(raw_id).expect("valid SeqId");
                let (entry, role) = view
                    .resolve_cluster_member(fx.cid, &meta, sid)
                    .expect("member");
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
                        entry.seq_len,
                        fx.slice_win,
                        &mut a3m_scratch,
                    )
                    .expect("decode sliced a3m");
                } else {
                    let rng = fx.slice_win.clamp_to_len(fx.profile.residues.len());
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

    c.bench_function("uniref30_filter_cluster_by_column_constraints", |b| {
        let reader = common::uniref30_reader();
        let fx = cluster_6000_single_thread_fixture();
        b.iter(|| {
            let bm = reader
                .filter_cluster_by_column_constraints(
                    black_box(fx.cid),
                    black_box(&fx.all_cands),
                    black_box(&fx.active_rules),
                )
                .expect("filter_cluster_by_column_constraints cid_6000");
            black_box(bm.len())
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
        let q = MsaExportQuery {
            cluster_id: sample_clusters().m150,
            ..Default::default()
        };
        b.iter(|| {
            let rows = reader
                .export_cluster_a3m(black_box(&q))
                .expect("export_cluster_a3m 150");
            black_box(rows.len())
        });
    });

    c.bench_function("uniref30_cluster_2000_msa_a3m", |b| {
        common::ensure_rayon_pool();
        let reader = common::uniref30_reader();
        let q = MsaExportQuery {
            cluster_id: sample_clusters().m2000,
            ..Default::default()
        };
        b.iter(|| {
            let rows = reader
                .export_cluster_a3m(black_box(&q))
                .expect("export_cluster_a3m 2000");
            black_box(rows.len())
        });
    });

    c.bench_function("uniref30_cluster_6000_msa_a3m", |b| {
        common::ensure_rayon_pool();
        let reader = common::uniref30_reader();
        let q = MsaExportQuery {
            cluster_id: sample_clusters().m6000,
            ..Default::default()
        };
        b.iter(|| {
            let rows = reader
                .export_cluster_a3m(black_box(&q))
                .expect("export_cluster_a3m 6000");
            black_box(rows.len())
        });
    });

    c.bench_function("uniref30_cluster_6000_msa_a3m_slab", |b| {
        common::ensure_rayon_pool();
        let reader = common::uniref30_reader();
        let q = MsaExportQuery {
            cluster_id: sample_clusters().m6000,
            ..Default::default()
        };
        b.iter(|| {
            let slab = reader
                .export_cluster_a3m_slab(black_box(&q))
                .expect("export_cluster_a3m_slab 6000");
            black_box(slab.len())
        });
    });

    c.bench_function("uniref30_compute_cluster_phylogeny_nj", |b| {
        common::ensure_rayon_pool();
        let reader = common::uniref30_reader();
        let fx = cluster_150_phylo_fixture();
        let tree_query = TreeBuildQuery::new(fx.cid);
        b.iter(|| {
            let t = reader
                .compute_cluster_phylogeny(black_box(&tree_query))
                .expect("compute_cluster_phylogeny cid_150");
            black_box(t.nodes.len())
        });
    });

    c.bench_function("uniref30_asr_reconstruct_root_lg", |b| {
        common::ensure_rayon_pool();
        let fx = cluster_150_phylo_fixture();
        b.iter(|| {
            let asr = fx
                .phylo_tree
                .reconstruct_ancestral_node(
                    black_box(fx.root_nid),
                    black_box(AsrSubstitutionModel::LgEmpirical),
                )
                .expect("reconstruct_ancestral_node root");
            black_box(asr.mean_posterior_prob)
        });
    });

    c.bench_function("uniref30_asr_reconstruct_descendant_lg", |b| {
        common::ensure_rayon_pool();
        let fx = cluster_150_phylo_fixture();
        b.iter(|| {
            let asr = fx
                .phylo_tree
                .reconstruct_ancestral_node(
                    black_box(fx.desc_nid),
                    black_box(AsrSubstitutionModel::LgEmpirical),
                )
                .expect("reconstruct_ancestral_node descendant");
            black_box(asr.mean_posterior_prob)
        });
    });

    c.bench_function("uniref30_epistasis_evaluate_construct_fitness_16mut", |b| {
        common::ensure_rayon_pool();
        let reader = common::uniref30_reader();
        let fx = cluster_150_phylo_fixture();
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
    });

    let mut u30_scans = c.benchmark_group("uniref30_large_scans");
    MeasurementTier::LargeCorpus.configure_group(&mut u30_scans, None);
    u30_scans.bench_function("uniref30_motif_scan_cx2c", |b| {
        common::ensure_rayon_pool();
        let reader = common::uniref30_reader();
        let pattern = PrositePattern::compile("C-x(2)-C").expect("compile PROSITE pattern");
        let _ = reader.scan_centroids_prosite(black_box(&pattern), None);
        b.iter(|| {
            let hits = reader.scan_centroids_prosite(black_box(&pattern), None);
            black_box(hits.len())
        });
    });
    u30_scans.bench_function("uniref30_motif_scan_syncmer_anchored", |b| {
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
    u30_scans.bench_function("uniref30_motif_scan_murphy_class_p53", |b| {
        common::ensure_rayon_pool();
        let reader = common::uniref30_reader();
        let p53_pattern = PrositePattern::compile("M-C-N-S-S-C-[MV]-G-G-M-N-R-R")
            .expect("compile ExPASy PS00348 p53 pattern");
        let _ = reader.scan_centroids_prosite(black_box(&p53_pattern), None);
        b.iter(|| {
            let hits = reader.scan_centroids_prosite(black_box(&p53_pattern), None);
            black_box(hits.len())
        });
    });
    u30_scans.bench_function("uniref30_motif_scan_tier1b_disjunctive", |b| {
        common::ensure_rayon_pool();
        let reader = common::uniref30_reader();
        let pattern = PrositePattern::compile("[FY]-E-[LIVM]-G-S-[LIVMG]-[SA]-K")
            .expect("compile Tier 1B disjunctive PROSITE pattern");
        let _ = reader.scan_centroids_prosite(black_box(&pattern), None);
        b.iter(|| {
            let hits = reader.scan_centroids_prosite(black_box(&pattern), None);
            black_box(hits.len())
        });
    });
    u30_scans.bench_function("uniref30_motif_scan_tier2_general_class_teddy", |b| {
        common::ensure_rayon_pool();
        let reader = common::uniref30_reader();
        let pattern = PrositePattern::compile("[FWYHC]-[FWYHC]-x(2)-[DENQK]")
            .expect("compile Tier 2 general-class Teddy pattern");
        let _ = reader.scan_centroids_prosite(black_box(&pattern), None);
        b.iter(|| {
            let hits = reader.scan_centroids_prosite(black_box(&pattern), None);
            black_box(hits.len())
        });
    });
    u30_scans.bench_function("uniref30_motif_scan_tier2_small_class_teddy", |b| {
        common::ensure_rayon_pool();
        let reader = common::uniref30_reader();
        let pattern = PrositePattern::compile("[FYW]-x(2)-[DENQ]-x(3)-[KRH]")
            .expect("compile Tier 2 small-class Teddy pattern");
        let _ = reader.scan_centroids_prosite(black_box(&pattern), None);
        b.iter(|| {
            let hits = reader.scan_centroids_prosite(black_box(&pattern), None);
            black_box(hits.len())
        });
    });
    u30_scans.bench_function("uniref30_motif_scan_terminal_kdel", |b| {
        common::ensure_rayon_pool();
        let reader = common::uniref30_reader();
        let kdel_pattern = PrositePattern::compile("[KRHQSAP][DENQT]EL$")
            .expect("compile ELM TRG_ER_KDEL_1 pattern");
        let _ = reader.scan_centroids_prosite(black_box(&kdel_pattern), None);
        b.iter(|| {
            let hits = reader.scan_centroids_prosite(black_box(&kdel_pattern), None);
            black_box(hits.len())
        });
    });
    u30_scans.bench_function("uniref30_motif_scan_terminal_nterm_met", |b| {
        common::ensure_rayon_pool();
        let reader = common::uniref30_reader();
        let nterm_pattern =
            PrositePattern::compile("^M[ST]P.[KR]").expect("compile ELM N-terminal pattern");
        let _ = reader.scan_centroids_prosite(black_box(&nterm_pattern), None);
        b.iter(|| {
            let hits = reader.scan_centroids_prosite(black_box(&nterm_pattern), None);
            black_box(hits.len())
        });
    });
    u30_scans.bench_function("uniref30_homology_search_syncmer_dp", |b| {
        common::ensure_rayon_pool();
        let reader = common::uniref30_reader();
        let seq0 = SeqId::new(0).expect("SeqId(0)");
        let q_seq = reader.decode_sequence(seq0).expect("u30 decode seq0");
        b.iter(|| {
            let hits = reader.search_homologous_clusters(black_box(&q_seq), 60, None);
            black_box(hits.len())
        });
    });
    u30_scans.bench_function("uniref30_homology_search_tax9606_syncmer_dp", |b| {
        common::ensure_rayon_pool();
        let reader = common::uniref30_reader();
        let seq0 = SeqId::new(0).expect("SeqId(0)");
        let q_seq = reader.decode_sequence(seq0).expect("u30 decode seq0");
        let tax9606 = pvault_core::types::TaxId::new(9606).expect("TaxId(9606)");
        let tax_bm = reader
            .metadata()
            .bitmap_for_tax(tax9606)
            .expect("tax 9606 bitmap");
        b.iter(|| {
            let hits =
                reader.search_homologous_clusters(black_box(&q_seq), 60, Some(black_box(&tax_bm)));
            black_box(hits.len())
        });
    });
    u30_scans.bench_function("uniref30_motif_scan_tax9606_syncmer_anchored", |b| {
        common::ensure_rayon_pool();
        let reader = common::uniref30_reader();
        let anchored_pattern = PrositePattern::compile("G-K-S-T-L-L-K-L-I-M")
            .expect("compile anchored PROSITE pattern");
        let tax9606 = pvault_core::types::TaxId::new(9606).expect("TaxId(9606)");
        let tax_bm = reader
            .metadata()
            .bitmap_for_tax(tax9606)
            .expect("tax 9606 bitmap");
        b.iter(|| {
            let hits = reader
                .scan_centroids_prosite(black_box(&anchored_pattern), Some(black_box(&tax_bm)));
            black_box(hits.len())
        });
    });
    u30_scans.bench_function("uniref30_where_tax9606_disulfide_poor_eval", |b| {
        common::ensure_rayon_pool();
        let svc = common::uniref30_service_plain();
        let spec =
            MetadataFilterSpec::parse_where(Some("tax_id = 9606 AND len = 100..600 AND cys <= 2"))
                .expect("u30_tax9606_disulfide_poor_spec")
                .with_page(FilterPageRequest::new_interactive(0, Some(50)));
        let _ = svc
            .evaluate_filter_expr(&spec.expr)
            .expect("warm u30 tax9606 evaluate_filter_expr");
        b.iter(|| {
            let hits = svc
                .evaluate_filter_expr(black_box(&spec.expr))
                .expect("u30 tax9606 evaluate_filter_expr");
            black_box(hits.len())
        });
    });
    u30_scans.bench_function("uniref30_where_gene_tp53_dnak_page50", |b| {
        common::ensure_rayon_pool();
        let svc = common::uniref30_service_plain();
        let spec = MetadataFilterSpec::parse_where(Some(
            "gene IN ('P53', 'DNAK', 'GROL', 'RECA') AND len = 100..600",
        ))
        .expect("u30_gene_spec")
        .with_page(FilterPageRequest::new_interactive(0, Some(50)));
        let _ = svc
            .filter_metadata_with_summary(&spec)
            .expect("warm u30 gene filter_metadata_with_summary");
        b.iter(|| {
            let rep = svc
                .filter_metadata_with_summary(black_box(&spec))
                .expect("u30 gene filter_metadata_with_summary");
            black_box((rep.summary.matched_seq_count, rep.summary.records.len()))
        });
    });
    u30_scans.finish();

    let mut u30_centroid_bio_group = c.benchmark_group("uniref30_where_centroid_biophysics_345m");
    MeasurementTier::LargeCorpus.configure_group(
        &mut u30_centroid_bio_group,
        Some(Throughput::Elements(36_293_491)),
    );
    u30_centroid_bio_group.bench_function("eval_only", |b| {
        common::ensure_rayon_pool();
        let svc = common::uniref30_service_plain();
        let spec = MetadataFilterSpec::parse_where(Some(
            "is_centroid = true AND cys = 0 AND gravy < 0.0 AND pi = 5.5..7.5 AND seq_entropy >= 3.0",
        ))
        .expect("u30_centroid_spec")
        .with_page(FilterPageRequest::new_interactive(0, Some(50)));
        let _ = svc
            .evaluate_filter_expr(&spec.expr)
            .expect("warm u30 centroid evaluate_filter_expr");
        b.iter(|| {
            let hits = svc
                .evaluate_filter_expr(black_box(&spec.expr))
                .expect("u30 centroid evaluate_filter_expr biophysics");
            black_box(hits.len())
        });
    });
    u30_centroid_bio_group.bench_function("page50_with_summary", |b| {
        common::ensure_rayon_pool();
        let svc = common::uniref30_service_plain();
        let spec = MetadataFilterSpec::parse_where(Some(
            "is_centroid = true AND cys = 0 AND gravy < 0.0 AND pi = 5.5..7.5 AND seq_entropy >= 3.0",
        ))
        .expect("u30_centroid_spec")
        .with_page(
            FilterPageRequest::new_interactive(0, Some(50))
                .with_histograms(pvault_query::dsl::FilterHistogramPolicy::IncludeHistograms),
        );
        let _ = svc
            .filter_metadata_with_summary(&spec)
            .expect("warm u30 centroid filter_metadata_with_summary");
        b.iter(|| {
            let rep = svc
                .filter_metadata_with_summary(black_box(&spec))
                .expect("u30 centroid filter_metadata_with_summary biophysics");
            black_box((rep.summary.matched_seq_count, rep.summary.records.len()))
        });
    });
    u30_centroid_bio_group.finish();

    let mut u30_bio_group = c.benchmark_group("uniref30_where_exact_biophysics_345m");
    MeasurementTier::LargeCorpus
        .configure_group(&mut u30_bio_group, Some(Throughput::Elements(345_238_555)));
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
        .with_page(
            FilterPageRequest::new_interactive(0, Some(50))
                .with_histograms(pvault_query::dsl::FilterHistogramPolicy::IncludeHistograms),
        );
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

    let mut u30_acidic_group = c.benchmark_group("uniref30_where_acidic_3col_345m");
    MeasurementTier::LargeCorpus.configure_group(
        &mut u30_acidic_group,
        Some(Throughput::Elements(345_238_555)),
    );
    u30_acidic_group.bench_function("eval_only", |b| {
        common::ensure_rayon_pool();
        let svc = common::uniref30_service_plain();
        let spec =
            MetadataFilterSpec::parse_where(Some("pi <= 5.5 AND charge < -1.0 AND gravy < -0.2"))
                .expect("u30_acidic_spec")
                .with_page(FilterPageRequest::new_interactive(0, Some(50)));
        let _ = svc
            .evaluate_filter_expr(&spec.expr)
            .expect("warm u30 acidic evaluate_filter_expr");
        b.iter(|| {
            let hits = svc
                .evaluate_filter_expr(black_box(&spec.expr))
                .expect("u30 acidic evaluate_filter_expr");
            black_box(hits.len())
        });
    });
    u30_acidic_group.bench_function("page50_with_summary", |b| {
        common::ensure_rayon_pool();
        let svc = common::uniref30_service_plain();
        let spec =
            MetadataFilterSpec::parse_where(Some("pi <= 5.5 AND charge < -1.0 AND gravy < -0.2"))
                .expect("u30_acidic_spec")
                .with_page(FilterPageRequest::new_interactive(0, Some(50)));
        let _ = svc
            .filter_metadata_with_summary(&spec)
            .expect("warm u30 acidic filter_metadata_with_summary");
        b.iter(|| {
            let rep = svc
                .filter_metadata_with_summary(black_box(&spec))
                .expect("u30 acidic filter_metadata_with_summary");
            black_box((rep.summary.matched_seq_count, rep.summary.records.len()))
        });
    });
    u30_acidic_group.finish();

    let mut u30_new4_group = c.benchmark_group("uniref30_where_new4_biophysics_345m");
    MeasurementTier::LargeCorpus
        .configure_group(&mut u30_new4_group, Some(Throughput::Elements(345_238_555)));
    u30_new4_group.bench_function("eval_only", |b| {
        common::ensure_rayon_pool();
        let svc = common::uniref30_service_plain();
        let spec = MetadataFilterSpec::parse_where(Some(
            "pro >= 1 AND a280_01pct = 0.8..2.5 AND fcr = 0.15..0.35 AND max_hydro_19 <= 1.6",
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
            "pro >= 1 AND a280_01pct = 0.8..2.5 AND fcr = 0.15..0.35 AND max_hydro_19 <= 1.6",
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

    let mut u30_cluster_ge5_group = c.benchmark_group("uniref30_where_cluster_size_ge_5_345m");
    MeasurementTier::LargeCorpus.configure_group(
        &mut u30_cluster_ge5_group,
        Some(Throughput::Elements(345_238_555)),
    );
    u30_cluster_ge5_group.bench_function("eval_only", |b| {
        common::ensure_rayon_pool();
        let svc = common::uniref30_service_plain();
        let spec = MetadataFilterSpec::parse_where(Some("cluster_size >= 5"))
            .expect("u30_cluster_size_ge_5_spec")
            .with_page(FilterPageRequest::new_interactive(0, Some(50)));
        let _ = svc
            .evaluate_filter_expr(&spec.expr)
            .expect("warm u30 cluster_size >= 5 evaluate_filter_expr");
        b.iter(|| {
            let hits = svc
                .evaluate_filter_expr(black_box(&spec.expr))
                .expect("u30 cluster_size >= 5 evaluate_filter_expr");
            black_box(hits.len())
        });
    });
    u30_cluster_ge5_group.bench_function("page50_with_summary", |b| {
        common::ensure_rayon_pool();
        let svc = common::uniref30_service_plain();
        let spec = MetadataFilterSpec::parse_where(Some("cluster_size >= 5"))
            .expect("u30_cluster_size_ge_5_spec")
            .with_page(FilterPageRequest::new_interactive(0, Some(50)));
        let _ = svc
            .filter_metadata_with_summary(&spec)
            .expect("warm u30 cluster_size >= 5 filter_metadata_with_summary");
        b.iter(|| {
            let rep = svc
                .filter_metadata_with_summary(black_box(&spec))
                .expect("u30 cluster_size >= 5 filter_metadata_with_summary");
            black_box((
                rep.summary.matched_seq_count,
                rep.summary.matched_cluster_count,
                rep.summary.records.len(),
            ))
        });
    });
    u30_cluster_ge5_group.finish();

    // Cross-vault join benchmarks (`uniref30_2302.pvault` × `afdb_swissprot.p3d`)
    if common::swissprot_p3d_path().exists() {
        c.bench_function("p3d_swissprot_high_conf_3d_plddt85_uniref30", |b| {
            common::ensure_rayon_pool();
            let svc = common::uniref30_service_with_3d();
            let high_conf_3d_spec =
                MetadataFilterSpec::parse_where(Some("has_3d = true AND plddt >= 85"))
                    .expect("high_conf_3d spec")
                    .with_page(FilterPageRequest::new_interactive(0, Some(10)));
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

        c.bench_function("p3d_swissprot_helix_pct_soa_filter_uniref30", |b| {
            common::ensure_rayon_pool();
            let svc = common::uniref30_service_with_3d();
            let helix_3d_spec = MetadataFilterSpec::parse_where(Some(
                "has_3d = true AND plddt >= 85 AND helix_pct >= 40.0",
            ))
            .expect("helix_3d_spec")
            .with_page(FilterPageRequest::new_interactive(0, Some(10)));
            let _ = svc
                .filter_metadata_with_summary(&helix_3d_spec)
                .expect("warm helix_3d_spec");
            b.iter(|| {
                let rep = svc
                    .filter_metadata_with_summary(black_box(&helix_3d_spec))
                    .expect("uniref30 filter_metadata_with_summary helix_3d");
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

        c.bench_function(
            "p3d_swissprot_c2h2_zinc_finger_3d_unconstrained_uniref30",
            |b| {
                common::ensure_rayon_pool();
                let svc = common::uniref30_service_with_3d();
                let c2h2_3d_unconstrained_spec = MetadataFilterSpec::parse_where(Some(
                    "motif = 'C-x(2,4)-C-x(12)-H-x(3,5)-H' AND has_3d = true AND plddt >= 80",
                ))
                .expect("c2h2_3d_unconstrained_spec")
                .with_page(FilterPageRequest::new_interactive(0, Some(10)));
                let _ = svc
                    .filter_metadata_with_summary(&c2h2_3d_unconstrained_spec)
                    .expect("warm c2h2_3d_unconstrained_spec");
                b.iter(|| {
                    let rep = svc
                        .filter_metadata_with_summary(black_box(&c2h2_3d_unconstrained_spec))
                        .expect("c2h2_3d_unconstrained_u30");
                    black_box((rep.summary.matched_seq_count, rep.summary.records.len()))
                });
            },
        );

        c.bench_function("p3djoin_sidecar_load_uniref30", |b| {
            common::ensure_rayon_pool();
            let u30 = common::uniref30_reader();
            let p3d = common::swissprot_p3d_reader();
            // Ensure sidecar exists on disk
            let warm_svc = common::uniref30_service_with_3d();
            warm_svc.prewarm_p3d_join_index();
            b.iter(|| {
                let fresh_svc =
                    pvault_query::service::VaultService::new(std::sync::Arc::clone(u30))
                        .with_structure_vault(std::sync::Arc::clone(p3d));
                fresh_svc.prewarm_p3d_join_index();
                black_box(fresh_svc)
            });
        });

        let mut u30_gene_pe_group = c.benchmark_group("uniref30_where_gene_pe_345m");
        MeasurementTier::LargeCorpus.configure_group(
            &mut u30_gene_pe_group,
            Some(Throughput::Elements(345_238_555)),
        );
        u30_gene_pe_group.bench_function("page50_with_summary", |b| {
            common::ensure_rayon_pool();
            let svc = common::uniref30_service_plain();
            let gene_pe_spec = MetadataFilterSpec::parse_where(Some(
                "gene IN ('DNAK', 'GROL', 'TUFA', 'RPB1', 'ATPA') AND pe <= 2 AND len = 100..800",
            ))
            .expect("u30_gene_pe_spec")
            .with_page(
                FilterPageRequest::new_interactive(0, Some(50))
                    .with_histograms(pvault_query::dsl::FilterHistogramPolicy::IncludeHistograms),
            );
            let _ = svc
                .filter_metadata_with_summary(&gene_pe_spec)
                .expect("warm u30_gene_pe_spec");
            b.iter(|| {
                let rep = svc
                    .filter_metadata_with_summary(black_box(&gene_pe_spec))
                    .expect("u30_gene_pe_spec");
                black_box((rep.summary.matched_seq_count, rep.summary.records.len()))
            });
        });
        u30_gene_pe_group.finish();

        let mut u30_exact_bio_group =
            c.benchmark_group("p3d_swissprot_exact_biophysics_3d_uniref30");
        MeasurementTier::LargeCorpus.configure_group(
            &mut u30_exact_bio_group,
            Some(Throughput::Elements(345_238_555)),
        );
        u30_exact_bio_group.bench_function("page10_with_summary", |b| {
            common::ensure_rayon_pool();
            let svc = common::uniref30_service_with_3d();
            let exact_3d_biophys_u30_spec = MetadataFilterSpec::parse_where(Some(
                "has_3d = true AND plddt >= 85 AND len = 100..250 AND cys = 0 AND gravy < 0.0 AND pi = 5.5..7.5 AND seq_entropy >= 3.0",
            ))
            .expect("exact_3d_biophys_u30_spec")
            .with_page(
                FilterPageRequest::new_interactive(0, Some(10))
                    .with_histograms(pvault_query::dsl::FilterHistogramPolicy::IncludeHistograms),
            );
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

        c.bench_function("uniref30_clusters_of_where_has_3d", |b| {
            common::ensure_rayon_pool();
            let svc = common::uniref30_service_with_3d();
            let spec =
                MetadataFilterSpec::parse_where(Some("clusters_of(has_3d = true)"))
                    .expect("parse clusters_of(has_3d = true)")
                    .with_page(FilterPageRequest::summary_only().with_histograms(
                        pvault_query::dsl::FilterHistogramPolicy::IncludeHistograms,
                    ));
            let _ = svc
                .filter_metadata_with_summary(&spec)
                .expect("warm clusters_of(has_3d = true)");
            b.iter(|| {
                let rep = svc
                    .filter_metadata_with_summary(black_box(&spec))
                    .expect("clusters_of(has_3d = true)");
                black_box((
                    rep.summary.matched_seq_count,
                    rep.summary.matched_cluster_count,
                ))
            });
        });

        let mut u30_acc_bloom_group =
            c.benchmark_group("uniref30_where_accession_contains_bloom_357m");
        MeasurementTier::LargeCorpus.configure_group(
            &mut u30_acc_bloom_group,
            Some(Throughput::Elements(356_522_251)),
        );
        u30_acc_bloom_group.bench_function("page50_with_summary", |b| {
            common::ensure_rayon_pool();
            let svc = common::uniref30_service_plain();
            let spec =
                MetadataFilterSpec::parse_where(Some("tax_id = 9606 AND accession ~= 'P04637'"))
                    .expect("u30_acc_contains_spec")
                    .with_page(
                        FilterPageRequest::new_interactive(0, Some(50)).with_histograms(
                            pvault_query::dsl::FilterHistogramPolicy::IncludeHistograms,
                        ),
                    );
            let _ = svc
                .filter_metadata_with_summary(&spec)
                .expect("warm u30_acc_contains_spec");
            b.iter(|| {
                let rep = svc
                    .filter_metadata_with_summary(black_box(&spec))
                    .expect("u30_acc_contains_spec");
                black_box((rep.summary.matched_seq_count, rep.summary.records.len()))
            });
        });
        u30_acc_bloom_group.finish();

        let mut u30_desc_bloom_group =
            c.benchmark_group("uniref30_where_description_contains_fused_bloom_357m");
        MeasurementTier::LargeCorpus.configure_group(
            &mut u30_desc_bloom_group,
            Some(Throughput::Elements(356_522_251)),
        );
        u30_desc_bloom_group.bench_function("page50_with_summary", |b| {
            common::ensure_rayon_pool();
            let svc = common::uniref30_service_plain();
            let spec = MetadataFilterSpec::parse_where(Some(
                "tax_id = 9606 AND description ~= 'kinase' AND description ~= 'transferase'",
            ))
            .expect("u30_desc_contains_spec")
            .with_page(
                FilterPageRequest::new_interactive(0, Some(50))
                    .with_histograms(pvault_query::dsl::FilterHistogramPolicy::IncludeHistograms),
            );
            let _ = svc
                .filter_metadata_with_summary(&spec)
                .expect("warm u30_desc_contains_spec");
            b.iter(|| {
                let rep = svc
                    .filter_metadata_with_summary(black_box(&spec))
                    .expect("u30_desc_contains_spec");
                black_box((rep.summary.matched_seq_count, rep.summary.records.len()))
            });
        });
        u30_desc_bloom_group.finish();

        c.bench_function("uniref30_clusters_of_pruned_by_gene", |b| {
            common::ensure_rayon_pool();
            let svc = common::uniref30_service_plain();
            let spec = MetadataFilterSpec::parse_where(Some(
                "gene = 'DNAK' AND clusters_of(description ~= 'chaperone')",
            ))
            .expect("parse u30 pruned clusters_of")
            .with_page(
                FilterPageRequest::summary_only()
                    .with_histograms(pvault_query::dsl::FilterHistogramPolicy::IncludeHistograms),
            );
            let _ = svc
                .filter_metadata_with_summary(&spec)
                .expect("warm u30 pruned clusters_of");
            b.iter(|| {
                let rep = svc
                    .filter_metadata_with_summary(black_box(&spec))
                    .expect("eval u30 pruned clusters_of");
                black_box(rep.summary.matched_seq_count)
            });
        });

        c.bench_function("uniref30_or_singleton_plus_centroid_motif", |b| {
            common::ensure_rayon_pool();
            let svc = common::uniref30_service_plain();
            let spec = MetadataFilterSpec::parse_where(Some(
                "accession = 'P04637' OR (is_centroid = true AND motif = 'C-x(2)-C-x(12)-H-x(3)-C')",
            ))
            .expect("parse u30_or_singleton_plus_centroid_motif")
            .with_page(
                FilterPageRequest::summary_only()
                    .with_histograms(pvault_query::dsl::FilterHistogramPolicy::IncludeHistograms),
            );
            let _ = svc
                .filter_metadata_with_summary(&spec)
                .expect("warm u30_or_singleton_plus_centroid_motif");
            b.iter(|| {
                let rep = svc
                    .filter_metadata_with_summary(black_box(&spec))
                    .expect("eval u30_or_singleton_plus_centroid_motif");
                black_box(rep.summary.matched_seq_count)
            });
        });

        c.bench_function("uniref30_or_singleton_plus_biophys", |b| {
            common::ensure_rayon_pool();
            let svc = common::uniref30_service_plain();
            let spec = MetadataFilterSpec::parse_where(Some(
                "accession = 'P04637' OR (len >= 400 AND cys >= 12)",
            ))
            .expect("parse u30_or_singleton_plus_biophys")
            .with_page(
                FilterPageRequest::summary_only()
                    .with_histograms(pvault_query::dsl::FilterHistogramPolicy::IncludeHistograms),
            );
            let _ = svc
                .filter_metadata_with_summary(&spec)
                .expect("warm u30_or_singleton_plus_biophys");
            b.iter(|| {
                let rep = svc
                    .filter_metadata_with_summary(black_box(&spec))
                    .expect("eval u30_or_singleton_plus_biophys");
                black_box(rep.summary.matched_seq_count)
            });
        });

        c.bench_function("uniref30_family_id_in_set", |b| {
            common::ensure_rayon_pool();
            let svc = common::uniref30_service_plain();
            let spec =
                MetadataFilterSpec::parse_where(Some("family_id IN (1, 2)"))
                    .expect("parse u30_family_id_in_set")
                    .with_page(FilterPageRequest::summary_only().with_histograms(
                        pvault_query::dsl::FilterHistogramPolicy::IncludeHistograms,
                    ));
            let _ = svc
                .filter_metadata_with_summary(&spec)
                .expect("warm u30_family_id_in_set");
            b.iter(|| {
                let rep = svc
                    .filter_metadata_with_summary(black_box(&spec))
                    .expect("eval u30_family_id_in_set");
                black_box(rep.summary.matched_seq_count)
            });
        });

        c.bench_function("uniref30_family_id_range_le5", |b| {
            common::ensure_rayon_pool();
            let svc = common::uniref30_service_plain();
            let spec =
                MetadataFilterSpec::parse_where(Some("family_id <= 5"))
                    .expect("parse u30_family_id_range_le5")
                    .with_page(FilterPageRequest::summary_only().with_histograms(
                        pvault_query::dsl::FilterHistogramPolicy::IncludeHistograms,
                    ));
            let _ = svc
                .filter_metadata_with_summary(&spec)
                .expect("warm u30_family_id_range_le5");
            b.iter(|| {
                let rep = svc
                    .filter_metadata_with_summary(black_box(&spec))
                    .expect("eval u30_family_id_range_le5");
                black_box(rep.summary.matched_seq_count)
            });
        });

        if common::uniref30_reader().metadata().taxonomy().is_some() {
            c.bench_function("uniref30_clade_and_clusters_of_selective", |b| {
                common::ensure_rayon_pool();
                let svc = common::uniref30_service_plain();
                let spec = MetadataFilterSpec::parse_where(Some(
                    "clade = 'Eukaryota' AND clusters_of(accession = 'P04637')",
                ))
                .expect("parse u30_clade_and_clusters_of_selective")
                .with_page(
                    FilterPageRequest::summary_only().with_histograms(
                        pvault_query::dsl::FilterHistogramPolicy::IncludeHistograms,
                    ),
                );
                let _ = svc
                    .filter_metadata_with_summary(&spec)
                    .expect("warm u30_clade_and_clusters_of_selective");
                b.iter(|| {
                    let rep = svc
                        .filter_metadata_with_summary(black_box(&spec))
                        .expect("eval u30_clade_and_clusters_of_selective");
                    black_box(rep.summary.matched_seq_count)
                });
            });
        }

        c.bench_function("uniref30_not_reviewed_and_selective_tax_biophys", |b| {
            common::ensure_rayon_pool();
            let svc = common::uniref30_service_plain();
            let spec = MetadataFilterSpec::parse_where(Some(
                "reviewed = false AND tax_id = 9606 AND cys >= 10",
            ))
            .expect("parse u30_not_reviewed_and_selective_tax_biophys")
            .with_page(
                FilterPageRequest::summary_only()
                    .with_histograms(pvault_query::dsl::FilterHistogramPolicy::IncludeHistograms),
            );
            let _ = svc
                .filter_metadata_with_summary(&spec)
                .expect("warm u30_not_reviewed_and_selective_tax_biophys");
            b.iter(|| {
                let rep = svc
                    .filter_metadata_with_summary(black_box(&spec))
                    .expect("eval u30_not_reviewed_and_selective_tax_biophys");
                black_box(rep.summary.matched_seq_count)
            });
        });

        c.bench_function("uniref30_tax9606_accession_contains_tp53", |b| {
            common::ensure_rayon_pool();
            let svc = common::uniref30_service_plain();
            let spec = MetadataFilterSpec::parse_where(Some(
                "tax_id = 9606 AND cys >= 10 AND accession ~= 'P04637'",
            ))
            .expect("parse u30_tax9606_accession_contains_tp53")
            .with_page(
                FilterPageRequest::summary_only()
                    .with_histograms(pvault_query::dsl::FilterHistogramPolicy::IncludeHistograms),
            );
            let _ = svc
                .filter_metadata_with_summary(&spec)
                .expect("warm u30_tax9606_accession_contains_tp53");
            b.iter(|| {
                let rep = svc
                    .filter_metadata_with_summary(black_box(&spec))
                    .expect("eval u30_tax9606_accession_contains_tp53");
                black_box(rep.summary.matched_seq_count)
            });
        });

        {
            let mut g = c.benchmark_group("uniref30_fix1_or_topk_materialize_page50");
            MeasurementTier::LargeCorpus.configure_group(&mut g, None);
            g.bench_function("page50", |b| {
                common::ensure_rayon_pool();
                let targets = pvault_query::service::ResolvedVaultTargets::single(
                    "uniref30_2601",
                    common::uniref30_service_plain().clone(),
                );
                let page = FilterPageRequest::new_interactive(0, Some(50))
                    .with_sort(pvault_query::dsl::FilterSortOrder::GravyDesc);
                let spec = MetadataFilterSpec::parse_where(Some(
                    "(gravy >= 2.0 AND cys = 0) OR (gravy <= 0.5 AND len >= 50)",
                ))
                .expect("parse u30 fix1")
                .with_page(page);
                let _ = targets
                    .materialize_filtered_seq_page(&spec, page)
                    .expect("warm u30 fix1");
                b.iter(|| {
                    let recs = targets
                        .materialize_filtered_seq_page(black_box(&spec), page)
                        .expect("eval u30 fix1");
                    black_box(recs.len())
                });
            });
            g.finish();
        }

        c.bench_function("uniref30_fix2a_skewed_tier0_conjunction", |b| {
            common::ensure_rayon_pool();
            let svc = common::uniref30_service_plain();
            let spec = MetadataFilterSpec::parse_where(Some(
                "tax_id = 9606 AND gene = 'NONEXISTENT_GENE_XYZ' AND len >= 100",
            ))
            .expect("parse u30 fix2a")
            .with_page(FilterPageRequest::summary_only());
            let _ = svc.filter_metadata(&spec).expect("warm u30 fix2a");
            b.iter(|| {
                let bm = svc
                    .filter_metadata(black_box(&spec))
                    .expect("eval u30 fix2a");
                black_box(bm.len())
            });
        });

        if common::uniref30_reader().metadata().taxonomy().is_some() {
            let mut g = c.benchmark_group("uniref30_fix2b_clade_chordata_and_homo");
            MeasurementTier::LargeCorpus.configure_group(&mut g, None);
            g.bench_function("eval", |b| {
                common::ensure_rayon_pool();
                let svc = common::uniref30_service_plain();
                let spec = MetadataFilterSpec::parse_where(Some(
                    "clade = 'Chordata' AND clade = 'Homo' AND len >= 100",
                ))
                .expect("parse u30 fix2b")
                .with_page(FilterPageRequest::summary_only());
                let _ = svc.filter_metadata(&spec).expect("warm u30 fix2b");
                b.iter(|| {
                    let bm = svc
                        .filter_metadata(black_box(&spec))
                        .expect("eval u30 fix2b");
                    black_box(bm.len())
                });
            });
            g.finish();
        }

        {
            let mut g = c.benchmark_group("uniref30_fix3a_mixed_selectivity_or_union");
            MeasurementTier::LargeCorpus.configure_group(&mut g, None);
            g.bench_function("eval", |b| {
                common::ensure_rayon_pool();
                let svc = common::uniref30_service_plain();
                let spec = MetadataFilterSpec::parse_where(Some(
                    "(gravy >= 2.5 AND cys = 0) OR (gravy >= -0.5 AND len >= 50)",
                ))
                .expect("parse u30 fix3a")
                .with_page(FilterPageRequest::summary_only());
                let _ = svc.filter_metadata(&spec).expect("warm u30 fix3a");
                b.iter(|| {
                    let bm = svc
                        .filter_metadata(black_box(&spec))
                        .expect("eval u30 fix3a");
                    black_box(bm.len())
                });
            });
            g.finish();
        }

        {
            let mut g = c.benchmark_group("uniref30_fix3b_broad_1d_plus_cold_desc_or");
            MeasurementTier::LargeCorpus.configure_group(&mut g, None);
            g.bench_function("eval", |b| {
                common::ensure_rayon_pool();
                let svc = common::uniref30_service_plain();
                let spec = MetadataFilterSpec::parse_where(Some(
                    "(gravy >= 1.5 AND description ~= 'kinase') OR (gravy >= -0.5 AND len >= 50)",
                ))
                .expect("parse u30 fix3b")
                .with_page(FilterPageRequest::summary_only());
                let _ = svc.filter_metadata(&spec).expect("warm u30 fix3b");
                b.iter(|| {
                    let bm = svc
                        .filter_metadata(black_box(&spec))
                        .expect("eval u30 fix3b");
                    black_box(bm.len())
                });
            });
            g.finish();
        }

        if common::swissprot_p3d_path().exists() {
            let mut g = c.benchmark_group("uniref30_fix4_broad_1d_sharp_cofactor_3d");
            MeasurementTier::LargeCorpus.configure_group(&mut g, None);
            g.bench_function("eval", |b| {
                common::ensure_rayon_pool();
                let svc = common::uniref30_service_with_3d();
                let spec = MetadataFilterSpec::parse_where(Some(
                    "len >= 80 AND gravy < 0.5 AND cofactor = 'ZN' AND plddt >= 85",
                ))
                .expect("parse u30 fix4")
                .with_page(FilterPageRequest::summary_only());
                let _ = svc.filter_metadata(&spec).expect("warm u30 fix4");
                b.iter(|| {
                    let bm = svc
                        .filter_metadata(black_box(&spec))
                        .expect("eval u30 fix4");
                    black_box(bm.len())
                });
            });
            g.finish();
        }
    }
}

criterion_group!(
    benches,
    bench_uniref30_single_thread,
    bench_uniref30_multi_thread
);
criterion_main!(benches);
