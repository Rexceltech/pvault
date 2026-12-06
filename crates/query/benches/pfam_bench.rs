#![expect(
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    reason = "Criterion benchmark harness uses expect on local Pfam vault test data"
)]

mod common;

use bytes::Bytes;
use criterion::{Criterion, criterion_group, criterion_main};
use pvault_codec::delta_codec::{
    DeltaDecodeContext, decode_record_to_a3m_sliced_with_lut_into,
    decode_record_to_a3m_with_lut_into,
};
use pvault_core::packed::packed_5bit_byte_len;
use pvault_core::search::{QueryKmerScorer, align_query_to_centroid};
use pvault_core::types::{
    CentroidColSpan0, ClusterId, ClusterMemberRole, LengthBucket, Residue, SeqId, SequenceDelta,
};
use pvault_query::colabfold::{
    MultimerChainTaxInput, ParalogPairingStrategy, count_paired_species_and_operons_from_hits,
};
use pvault_query::dsl::{FilterExpr, FilterPageRequest};
use pvault_query::prosite::PrositePattern;
use pvault_query::reader::lookup::ColumnConstraint;
use pvault_query::reader::tree::{
    AsrSubstitutionModel, PhylogeneticTree, TreeBuildQuery, TreeNodeId, TreeNodeKind,
};
use pvault_query::reader::{
    CentroidProfile, CladeConservationProfile, HomologSearchParams, MsaExportQuery,
    VaultConservationExt, VaultEpistasisExt, VaultExportExt, VaultLookupExt, VaultSearchExt,
    VaultTreeExt,
};
use pvault_query::service::MetadataFilterSpec;
use pvault_storage::backend::VaultStorage;
use rayon::prelude::*;
use roaring::RoaringBitmap;
use std::hint::black_box;
use std::sync::OnceLock;

/// Strictly single-threaded cluster fixture (`INV-BENCH-THREAD-ISOLATION`):
/// Performs zero Rayon calls (`compute_cluster_phylogeny` and `compute_filtered_column_profile`
/// are isolated to `PfamSeedMultiThreadPhyloFixture`).
struct PfamSeedSingleThreadClusterFixture {
    cid: ClusterId,
    first_seq_id: u32,
    member_count: u32,
    profile: CentroidProfile,
    block_bytes: Bytes,
    slice_win: CentroidColSpan0,
    unaligned_construct: Vec<Residue>,
    q_to_c: SequenceDelta,
    c_to_m: SequenceDelta,
    all_cands: RoaringBitmap,
    active_rules: Vec<ColumnConstraint>,
}

fn seed_single_thread_cluster_fixture() -> &'static PfamSeedSingleThreadClusterFixture {
    static FIXTURE: OnceLock<PfamSeedSingleThreadClusterFixture> = OnceLock::new();
    FIXTURE.get_or_init(|| {
        let seed_reader = common::pfam_seed_reader();
        let (large_cid_idx, large_meta) = seed_reader
            .index_view()
            .clusters()
            .iter()
            .enumerate()
            .filter(|&(_, m)| m.member_count <= 2_000)
            .max_by_key(|&(_, m)| m.member_count)
            .expect("largest seed-sized cluster");
        let cid = ClusterId::new(large_cid_idx as u32).expect("valid ClusterId");
        let profile = seed_reader
            .unpack_centroid_profile(cid)
            .expect("unpack_centroid_profile");
        let large_extent = large_meta.delta_extent().expect("large_cid delta_extent");
        let block_bytes = seed_reader
            .storage()
            .fetch_extent(large_extent)
            .expect("fetch large_cid delta_extent");
        let slice_win = CentroidColSpan0::from_raw(20, 80).expect("valid 80-col viewport window");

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

        let q_to_c =
            align_query_to_centroid(&unaligned_construct, &profile.residues).query_to_centroid;
        let second_seq_id = SeqId::new(large_meta.first_seq_id + 1).expect("second seq_id");
        let second_seq = seed_reader
            .decode_sequence(second_seq_id)
            .expect("decode second_seq");
        let c_to_m = align_query_to_centroid(&profile.residues, &second_seq).query_to_centroid;

        let mut all_cands = RoaringBitmap::new();
        all_cands.insert_range(
            large_meta.first_seq_id..(large_meta.first_seq_id + large_meta.member_count),
        );
        let col1 = profile.residues[0].to_char();
        let col5 = profile.residues[4.min(profile.residues.len() - 1)].to_char();
        let rule_spec = format!("1{col1}, 5{col5}");
        let active_rules = ColumnConstraint::parse_rule_list(&rule_spec).expect("parse_rule_list");

        PfamSeedSingleThreadClusterFixture {
            cid,
            first_seq_id: large_meta.first_seq_id,
            member_count: large_meta.member_count,
            profile,
            block_bytes,
            slice_win,
            unaligned_construct,
            q_to_c,
            c_to_m,
            all_cands,
            active_rules,
        }
    })
}

struct PfamSeedMultiThreadPhyloFixture {
    cid: ClusterId,
    phylo_tree: PhylogeneticTree,
    root_nid: TreeNodeId,
    desc_nid: TreeNodeId,
    clade_prof: CladeConservationProfile,
}

fn seed_multi_thread_phylo_fixture() -> &'static PfamSeedMultiThreadPhyloFixture {
    static FIXTURE: OnceLock<PfamSeedMultiThreadPhyloFixture> = OnceLock::new();
    FIXTURE.get_or_init(|| {
        common::ensure_rayon_pool();
        let seed_reader = common::pfam_seed_reader();
        let st = seed_single_thread_cluster_fixture();
        let cid = st.cid;

        let tree_query = TreeBuildQuery::new(cid);
        let phylo_tree = seed_reader
            .compute_cluster_phylogeny(&tree_query)
            .expect("compute_cluster_phylogeny");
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

        let clade_prof = seed_reader
            .compute_filtered_column_profile(cid, None)
            .expect("compute_filtered_column_profile");

        PfamSeedMultiThreadPhyloFixture {
            cid,
            phylo_tree,
            root_nid,
            desc_nid,
            clade_prof,
        }
    })
}

struct PfamSeedRm42Fixture {
    base_bm: RoaringBitmap,
    cluster_hits: RoaringBitmap,
    bool_spec: MetadataFilterSpec,
}

fn seed_rm42_fixture() -> &'static PfamSeedRm42Fixture {
    static FIXTURE: OnceLock<PfamSeedRm42Fixture> = OnceLock::new();
    FIXTURE.get_or_init(|| {
        let seed_arc = common::pfam_seed_reader();
        let tier_mask = seed_arc.pfam_tier_bitmap(pvault_core::types::PfamTier::Seed);
        let mut base_bm = seed_arc
            .metadata()
            .bitmap_for_length_bucket(LengthBucket::ALL[1])
            .clone();
        if let Some(ref tm) = tier_mask {
            base_bm &= tm.as_ref();
        }
        let mut excl_bm = RoaringBitmap::new();
        for s in base_bm.iter().step_by(4) {
            excl_bm.insert(s);
        }
        let mut union_bm = seed_arc
            .metadata()
            .bitmap_for_length_bucket(LengthBucket::ALL[0])
            .clone();
        if let Some(ref tm) = tier_mask {
            union_bm &= tm.as_ref();
        }
        let mut cluster_hits = RoaringBitmap::new();
        for c_meta in seed_arc.index_view().clusters().iter().step_by(24) {
            cluster_hits.insert(c_meta.first_seq_id);
        }
        let bool_expr = FilterExpr::Or(vec![
            FilterExpr::And(vec![
                FilterExpr::Bitmap(pvault_query::dsl::ScopedBitmap::vault_seqs(
                    None,
                    base_bm.clone(),
                )),
                FilterExpr::Not(Box::new(FilterExpr::Bitmap(
                    pvault_query::dsl::ScopedBitmap::vault_seqs(None, excl_bm),
                ))),
            ]),
            FilterExpr::Bitmap(pvault_query::dsl::ScopedBitmap::vault_seqs(None, union_bm)),
        ]);
        let bool_spec = MetadataFilterSpec::new(bool_expr).with_page(
            FilterPageRequest::summary_only()
                .with_histograms(pvault_query::dsl::FilterHistogramPolicy::IncludeHistograms),
        );
        PfamSeedRm42Fixture {
            base_bm,
            cluster_hits,
            bool_spec,
        }
    })
}

fn bench_pfam_single_thread(c: &mut Criterion) {
    let seq0 = SeqId::new(0).expect("SeqId(0)");

    if common::pfam_seed_vault_path().exists() {
        c.bench_function("pfam_seed_metadata_accession_lookup", |b| {
            let seed_meta = common::pfam_seed_reader().metadata();
            let (sample_acc, _) = seed_meta.get_header(seq0).expect("get_header(0)");
            b.iter(|| {
                let hit = seed_meta.lookup_accession(black_box(&sample_acc));
                black_box(hit)
            });
        });

        c.bench_function("pfam_seed_header_page_decode", |b| {
            let seed_meta = common::pfam_seed_reader().metadata();
            b.iter(|| {
                let hdr = seed_meta
                    .get_header(black_box(seq0))
                    .expect("get_header(seq0)");
                black_box(hdr.0.len() + hdr.1.len())
            });
        });

        c.bench_function("pfam_seed_header_page_cold_lz4_decode", |b| {
            let seed_meta = common::pfam_seed_reader().metadata();
            let ring_seqs = (64 * 128).min(seed_meta.num_seqs().max(1));
            for s in (0..ring_seqs).step_by(128) {
                let _ = seed_meta.get_header(SeqId::new(s).expect("valid SeqId"));
            }
            let mut cursor = 0u32;
            b.iter(|| {
                let sid = SeqId::new(cursor).expect("valid SeqId");
                cursor = (cursor + 128) % ring_seqs;
                let hdr = seed_meta
                    .get_header(black_box(sid))
                    .expect("get_header(sid)");
                black_box(hdr.0.len() + hdr.1.len())
            });
        });

        c.bench_function("pfam_seed_large_cluster_a3m_single_thread", |b| {
            let seed_reader = common::pfam_seed_reader();
            let fx = seed_single_thread_cluster_fixture();
            let view = seed_reader.index_view();
            let large_meta = view
                .clusters()
                .get(fx.cid.get() as usize)
                .expect("large_meta");
            let tables = &view.header().global_rans_cdfs;
            let luts = seed_reader.decode_luts();
            let mut a3m_scratch = Vec::with_capacity(fx.profile.residues.len() + 32);
            b.iter(|| {
                let mut total_bytes = 0usize;
                for m_idx in 0..fx.member_count {
                    let raw_id = fx.first_seq_id + m_idx;
                    let sid = SeqId::new(raw_id).expect("valid SeqId");
                    let (entry, role) = view
                        .resolve_cluster_member(fx.cid, &large_meta, sid)
                        .expect("resolve member");
                    a3m_scratch.clear();
                    if let ClusterMemberRole::DeltaRecord { .. } = role {
                        let rec = role
                            .slice_from_block(&fx.block_bytes)
                            .expect("member slice");
                        let ctx = DeltaDecodeContext {
                            tables,
                            luts,
                            centroid: &fx.profile.residues,
                            col_entropy_bins: &fx.profile.entropy_bins,
                            pct_id_to_centroid: entry.pct_id_to_centroid,
                        };
                        decode_record_to_a3m_with_lut_into(
                            &ctx,
                            rec,
                            entry.seq_len,
                            &mut a3m_scratch,
                        )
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

        c.bench_function(
            "pfam_seed_large_cluster_viewport_sliced_single_thread",
            |b| {
                let seed_reader = common::pfam_seed_reader();
                let fx = seed_single_thread_cluster_fixture();
                let view = seed_reader.index_view();
                let large_meta = view
                    .clusters()
                    .get(fx.cid.get() as usize)
                    .expect("large_meta");
                let tables = &view.header().global_rans_cdfs;
                let luts = seed_reader.decode_luts();
                let mut a3m_scratch = Vec::with_capacity(128);
                b.iter(|| {
                    let mut total_bytes = 0usize;
                    for m_idx in 0..fx.member_count {
                        let raw_id = fx.first_seq_id + m_idx;
                        let sid = SeqId::new(raw_id).expect("valid SeqId");
                        let (entry, role) = view
                            .resolve_cluster_member(fx.cid, &large_meta, sid)
                            .expect("resolve member");
                        a3m_scratch.clear();
                        if let ClusterMemberRole::DeltaRecord { .. } = role {
                            let rec = role
                                .slice_from_block(&fx.block_bytes)
                                .expect("member slice");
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
            },
        );

        c.bench_function("compose_delta_single_member", |b| {
            let fx = seed_single_thread_cluster_fixture();
            b.iter(|| {
                let d = pvault_core::delta::compose_delta(
                    black_box(&fx.unaligned_construct),
                    black_box(&fx.profile.residues),
                    black_box(&fx.q_to_c),
                    black_box(&fx.c_to_m),
                )
                .expect("compose_delta");
                black_box(d.ops.len())
            });
        });

        c.bench_function("filter_cluster_by_column_constraints", |b| {
            let seed_reader = common::pfam_seed_reader();
            let fx = seed_single_thread_cluster_fixture();
            b.iter(|| {
                let bm = seed_reader
                    .filter_cluster_by_column_constraints(
                        black_box(fx.cid),
                        black_box(&fx.all_cands),
                        black_box(&fx.active_rules),
                    )
                    .expect("filter_cluster_by_column_constraints");
                black_box(bm.len())
            });
        });

        c.bench_function("pfam_seed_rm42_exclude_clusters_of_bitmap", |b| {
            let seed_svc = common::pfam_seed_service_plain();
            let fx = seed_rm42_fixture();
            b.iter(|| {
                let mut target = fx.base_bm.clone();
                seed_svc.remove_clusters_containing(&mut target, black_box(&fx.cluster_hits));
                black_box(target.len())
            });
        });

        c.bench_function("pfam_seed_open_syncmer_extract", |b| {
            let fx = seed_single_thread_cluster_fixture();
            let mut out = Vec::with_capacity(fx.profile.residues.len());
            b.iter(|| {
                pvault_core::search::extract_open_syncmers_residues(
                    black_box(&fx.profile.residues),
                    &mut out,
                );
                black_box(out.len())
            });
        });

        c.bench_function("pfam_seed_4tier_where_biophys_and_pct_id", |b| {
            let seed_svc = common::pfam_seed_service_plain();
            let spec = MetadataFilterSpec::parse_where(Some(
                "pi IN 5.5..8.5 AND gravy IN -0.5..1.0 AND pct_id >= 60 AND cov >= 70",
            ))
            .expect("parse biophys and pct_id where")
            .with_page(
                FilterPageRequest::summary_only()
                    .with_histograms(pvault_query::dsl::FilterHistogramPolicy::IncludeHistograms),
            );
            b.iter(|| {
                let rep = seed_svc
                    .filter_metadata_with_summary(black_box(&spec))
                    .expect("4-tier biophys and pct_id where filter");
                black_box(rep.summary.matched_seq_count)
            });
        });
    }
}

fn bench_pfam_multi_thread(c: &mut Criterion) {
    let cid0 = ClusterId::new(0).expect("ClusterId(0)");
    let seq0 = SeqId::new(0).expect("SeqId(0)");

    if common::pfam_seed_vault_path().exists() {
        c.bench_function("pfam_seed_motif_scan_cx2c", |b| {
            common::ensure_rayon_pool();
            let seed_reader = common::pfam_seed_reader();
            let pattern = PrositePattern::compile("C-x(2)-C").expect("compile PROSITE pattern");
            b.iter(|| {
                let hits = seed_reader.scan_centroids_prosite(black_box(&pattern), None);
                black_box(hits.len())
            });
        });

        c.bench_function("pfam_seed_motif_scan_char_class", |b| {
            common::ensure_rayon_pool();
            let seed_reader = common::pfam_seed_reader();
            let pattern = PrositePattern::compile("[LIVM]-x(2)-[DE]-x(3)-[RK]")
                .expect("compile char-class PROSITE pattern");
            b.iter(|| {
                let hits = seed_reader.scan_centroids_prosite(black_box(&pattern), None);
                black_box(hits.len())
            });
        });

        c.bench_function("pfam_seed_motif_scan_murphy_class_p53", |b| {
            common::ensure_rayon_pool();
            let seed_reader = common::pfam_seed_reader();
            let pattern = PrositePattern::compile("M-C-N-S-S-C-[MV]-G-G-M-N-R-R")
                .expect("compile ExPASy PS00348 p53 pattern");
            b.iter(|| {
                let hits = seed_reader.scan_centroids_prosite(black_box(&pattern), None);
                black_box(hits.len())
            });
        });

        c.bench_function("pfam_seed_motif_scan_tier1b_disjunctive", |b| {
            common::ensure_rayon_pool();
            let seed_reader = common::pfam_seed_reader();
            let pattern = PrositePattern::compile("[FY]-E-[LIVM]-G-S-[LIVMG]-[SA]-K")
                .expect("compile Tier 1B disjunctive PROSITE pattern");
            b.iter(|| {
                let hits = seed_reader.scan_centroids_prosite(black_box(&pattern), None);
                black_box(hits.len())
            });
        });

        c.bench_function("pfam_seed_motif_scan_tier2_general_class_teddy", |b| {
            common::ensure_rayon_pool();
            let seed_reader = common::pfam_seed_reader();
            let pattern = PrositePattern::compile("[FWYHC]-[FWYHC]-x(2)-[DENQK]")
                .expect("compile Tier 2 general-class Teddy pattern");
            b.iter(|| {
                let hits = seed_reader.scan_centroids_prosite(black_box(&pattern), None);
                black_box(hits.len())
            });
        });

        c.bench_function("pfam_seed_motif_scan_tier2_small_class_teddy", |b| {
            common::ensure_rayon_pool();
            let seed_reader = common::pfam_seed_reader();
            let pattern = PrositePattern::compile("[FYW]-x(2)-[DENQ]-x(3)-[KRH]")
                .expect("compile Tier 2 small-class Teddy pattern");
            b.iter(|| {
                let hits = seed_reader.scan_centroids_prosite(black_box(&pattern), None);
                black_box(hits.len())
            });
        });

        c.bench_function("pfam_seed_4tier_where_motif_hydrophobic_tm_page50", |b| {
            common::ensure_rayon_pool();
            let seed_svc = common::pfam_seed_service_plain();
            let tm_motif_spec = MetadataFilterSpec::parse_where(Some(
                "motif = '[LIVMFW](4)-[AVIL](3)-[LIVMFW](5)-[AVIL](3)-[LIVMFW](4)'",
            ))
            .expect("parse hydrophobic tm motif where")
            .with_page(
                FilterPageRequest::new_interactive(0, Some(50))
                    .with_histograms(pvault_query::dsl::FilterHistogramPolicy::IncludeHistograms),
            );
            b.iter(|| {
                let rep = seed_svc
                    .filter_metadata_with_summary(black_box(&tm_motif_spec))
                    .expect("4-tier hydrophobic tm motif where filter");
                black_box((rep.summary.matched_seq_count, rep.summary.records.len()))
            });
        });

        c.bench_function("pfam_seed_cluster0_msa_a3m", |b| {
            common::ensure_rayon_pool();
            let seed_reader = common::pfam_seed_reader();
            let q = MsaExportQuery {
                cluster_id: cid0,
                ..Default::default()
            };
            b.iter(|| {
                let rows = seed_reader
                    .export_cluster_a3m(black_box(&q))
                    .expect("export_cluster_a3m");
                black_box(rows.len())
            });
        });

        c.bench_function("pfam_seed_kmer_prefilter_only", |b| {
            common::ensure_rayon_pool();
            let seed_reader = common::pfam_seed_reader();
            let seed_q_seq = seed_reader.decode_sequence(seq0).expect("decode seq0");
            let scorer = QueryKmerScorer::new(&seed_q_seq);
            let view = seed_reader.index_view();
            let num_clusters = view.header().num_clusters as usize;
            let clusters = view.clusters();
            let arena = view.centroid_arena();
            b.iter(|| {
                let count: usize = (0..num_clusters)
                    .into_par_iter()
                    .filter(|&c_idx| {
                        let Some((len, off)) = clusters
                            .get(c_idx)
                            .map(|m| (m.centroid_len, m.centroid_data_offset as usize))
                            .or_else(|| {
                                let cid = ClusterId::new(c_idx as u32)?;
                                Some((
                                    view.cluster_centroid_len(cid)?,
                                    view.canonical_seq_offset(cid)? as usize,
                                ))
                            })
                        else {
                            return false;
                        };
                        let aa_bytes = packed_5bit_byte_len(len as usize);
                        arena.get(off..off + aa_bytes).is_some_and(|slice| {
                            scorer
                                .evaluate_packed_centroid(slice, len, 60)
                                .is_candidate()
                        })
                    })
                    .count();
                black_box(count)
            });
        });

        c.bench_function("pfam_seed_homology_kmer_filtered_dp", |b| {
            common::ensure_rayon_pool();
            let seed_reader = common::pfam_seed_reader();
            let seed_q_seq = seed_reader.decode_sequence(seq0).expect("decode seq0");
            b.iter(|| {
                let (cands, hits) = common::search_homologs_kmer_prefiltered(
                    seed_reader,
                    black_box(&seed_q_seq),
                    60,
                    128,
                );
                black_box((cands, hits.len()))
            });
        });

        c.bench_function("pfam_seed_homology_unfiltered_dp", |b| {
            common::ensure_rayon_pool();
            let seed_reader = common::pfam_seed_reader();
            let seed_q_seq = seed_reader.decode_sequence(seq0).expect("decode seq0");
            b.iter(|| {
                let hits = seed_reader.search_homologous_clusters(black_box(&seed_q_seq), 60, None);
                black_box(hits.len())
            });
        });

        c.bench_function("compute_cluster_phylogeny_nj", |b| {
            common::ensure_rayon_pool();
            let seed_reader = common::pfam_seed_reader();
            let fx = seed_multi_thread_phylo_fixture();
            let tree_query = TreeBuildQuery::new(fx.cid);
            b.iter(|| {
                let t = seed_reader
                    .compute_cluster_phylogeny(black_box(&tree_query))
                    .expect("compute_cluster_phylogeny");
                black_box(t.nodes.len())
            });
        });

        c.bench_function("asr_reconstruct_root_lg", |b| {
            common::ensure_rayon_pool();
            let fx = seed_multi_thread_phylo_fixture();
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

        c.bench_function("asr_reconstruct_descendant_lg", |b| {
            common::ensure_rayon_pool();
            let fx = seed_multi_thread_phylo_fixture();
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

        c.bench_function("epistasis_compute_column_epistasis", |b| {
            common::ensure_rayon_pool();
            let seed_reader = common::pfam_seed_reader();
            let fx = seed_multi_thread_phylo_fixture();
            b.iter(|| {
                let report = seed_reader
                    .compute_column_epistasis(black_box(fx.cid), None, 32, 16)
                    .expect("compute_column_epistasis");
                black_box((report.evaluated_seqs, report.top_couplings.len()))
            });
        });

        c.bench_function("colabfold_multimer_best_identity_count_paired", |b| {
            common::ensure_rayon_pool();
            let seed_reader = common::pfam_seed_reader();
            let clusters = seed_reader.index_view().clusters();
            let mut large_cids: Vec<(ClusterId, Vec<Residue>)> = Vec::new();
            for (idx, meta) in clusters.iter().enumerate() {
                if meta.member_count >= 150 && (100..=300).contains(&meta.centroid_len) {
                    let cid = ClusterId::new(idx as u32).expect("cid");
                    let prof = seed_reader.unpack_centroid_profile(cid).expect("centroid");
                    large_cids.push((cid, prof.residues));
                    if large_cids.len() == 2 {
                        break;
                    }
                }
            }
            assert_eq!(large_cids.len(), 2, "two large Pfam Seed clusters");
            let params = HomologSearchParams {
                min_pct_id: 20,
                min_cov: 0,
                max_e_value: None,
                comp_bias: pvault_core::search::CompositionBiasMode::LocalSlidingWindow20,
                scoring_mode: pvault_core::search::ScoringMode::StandardBlosum62,
                pass_mode: pvault_core::search::HomologSearchPassMode::TwoPassForced,
                candidate_seqs: None,
                external_seed_centroids: &[],
                centroid_len_policy: pvault_query::reader::CentroidLengthPolicy::StrictNativeBounds,
            };
            let hits_a =
                seed_reader.search_homologous_clusters_with_params(&large_cids[0].1, &params);
            let hits_b =
                seed_reader.search_homologous_clusters_with_params(&large_cids[1].1, &params);
            let inputs = [
                MultimerChainTaxInput {
                    header: "101",
                    query_len: large_cids[0].1.len() as u16,
                    hits: &hits_a,
                },
                MultimerChainTaxInput {
                    header: "102",
                    query_len: large_cids[1].1.len() as u16,
                    hits: &hits_b,
                },
            ];
            b.iter(|| {
                let sum = count_paired_species_and_operons_from_hits(
                    seed_reader,
                    black_box(&inputs),
                    ParalogPairingStrategy::BestIdentity,
                );
                black_box((sum.paired_species_count, sum.operon_pair_count))
            });
        });

        c.bench_function("epistasis_evaluate_construct_fitness_16mut", |b| {
            common::ensure_rayon_pool();
            let seed_reader = common::pfam_seed_reader();
            let st = seed_single_thread_cluster_fixture();
            let fx = seed_multi_thread_phylo_fixture();
            b.iter(|| {
                let fit = seed_reader
                    .evaluate_construct_fitness(
                        black_box(fx.cid),
                        black_box(&fx.clade_prof),
                        black_box(&st.unaligned_construct),
                    )
                    .expect("evaluate_construct_fitness");
                black_box(fit.delta_e_total)
            });
        });

        c.bench_function("epistasis_rm43_unhoisted_100_constructs", |b| {
            common::ensure_rayon_pool();
            let seed_reader = common::pfam_seed_reader();
            let st = seed_single_thread_cluster_fixture();
            let fx = seed_multi_thread_phylo_fixture();
            let batch_residues: Vec<Vec<Residue>> = (0..100usize)
                .map(|idx| {
                    let mut seq = st.profile.residues.clone();
                    let col_a = idx % seq.len();
                    let col_b = (idx * 7 + 3) % seq.len();
                    seq[col_a] = Residue::ALL[(idx + 1) % 20];
                    seq[col_b] = Residue::ALL[(idx + 5) % 20];
                    seq
                })
                .collect();
            b.iter(|| {
                let mut sum = 0.0f32;
                for seq in black_box(&batch_residues) {
                    let fit = seed_reader
                        .evaluate_construct_fitness(
                            black_box(fx.cid),
                            black_box(&fx.clade_prof),
                            seq,
                        )
                        .expect("evaluate_construct_fitness");
                    sum += fit.delta_e_total;
                }
                black_box(sum)
            });
        });

        c.bench_function("epistasis_rm43_hoisted_batch_100_constructs", |b| {
            common::ensure_rayon_pool();
            let seed_reader = common::pfam_seed_reader();
            let st = seed_single_thread_cluster_fixture();
            let fx = seed_multi_thread_phylo_fixture();
            let batch_strings: Vec<String> = (0..100usize)
                .map(|idx| {
                    let mut seq = st.profile.residues.clone();
                    let col_a = idx % seq.len();
                    let col_b = (idx * 7 + 3) % seq.len();
                    seq[col_a] = Residue::ALL[(idx + 1) % 20];
                    seq[col_b] = Residue::ALL[(idx + 5) % 20];
                    let ascii: String = seq.iter().map(|r| r.to_char()).collect();
                    format!("cand_{idx}:{ascii}")
                })
                .collect();
            b.iter(|| {
                let hoisted = seed_reader
                    .build_hoisted_epistasis_table(
                        black_box(fx.cid),
                        black_box(&fx.clade_prof),
                        None,
                        None,
                    )
                    .expect("build_hoisted_epistasis_table");
                let ranked = hoisted
                    .evaluate_construct_batch(black_box(&batch_strings))
                    .expect("evaluate_construct_batch");
                black_box(ranked.entries[0].composite_score)
            });
        });

        c.bench_function("epistasis_rm43_windowed_dms_64cols", |b| {
            common::ensure_rayon_pool();
            let seed_reader = common::pfam_seed_reader();
            let fx = seed_multi_thread_phylo_fixture();
            let hoisted = seed_reader
                .build_hoisted_epistasis_table(fx.cid, &fx.clade_prof, None, None)
                .expect("build_hoisted_epistasis_table");
            let col_end = (hoisted.centroid_residues.len().min(64)) as u16;
            b.iter(|| {
                let dms = hoisted
                    .scan_windowed_dms(None, black_box(1), black_box(col_end), black_box(16))
                    .expect("scan_windowed_dms");
                black_box((dms.evaluated_single_mutants, dms.evaluated_double_mutants))
            });
        });

        c.bench_function("pfam_seed_rm42_boolean_and_or_not_filter", |b| {
            common::ensure_rayon_pool();
            let seed_svc = common::pfam_seed_service_plain();
            let fx = seed_rm42_fixture();
            b.iter(|| {
                let rep = seed_svc
                    .filter_metadata_with_summary(black_box(&fx.bool_spec))
                    .expect("rm42 boolean and/or/not filter");
                black_box(rep.summary.matched_seq_count)
            });
        });

        c.bench_function("pfam_seed_opt_or_to_in_16_taxids", |b| {
            common::ensure_rayon_pool();
            let seed_svc = common::pfam_seed_service_plain();
            let q = (1..=16)
                .map(|i| format!("tax_id = {}", 9600 + i))
                .collect::<Vec<_>>()
                .join(" OR ");
            let spec = MetadataFilterSpec::parse_where(Some(&q)).expect("parse 16-branch OR");
            b.iter(|| {
                let bm = seed_svc
                    .filter_metadata(black_box(&spec))
                    .expect("or_to_in");
                black_box(bm.len())
            });
        });

        c.bench_function("pfam_seed_opt_tiny_probe_and", |b| {
            common::ensure_rayon_pool();
            let seed_svc = common::pfam_seed_service_plain();
            let spec = MetadataFilterSpec::parse_where(Some(
                "cluster_id = 1..2 AND len >= 50 AND gravy >= -0.5",
            ))
            .expect("parse tiny probe");
            b.iter(|| {
                let bm = seed_svc
                    .filter_metadata(black_box(&spec))
                    .expect("tiny_probe");
                black_box(bm.len())
            });
        });

        c.bench_function("pfam_seed_opt_or_topk_pushdown", |b| {
            common::ensure_rayon_pool();
            let seed_svc = common::pfam_seed_service_plain();
            let expr = pvault_query::dsl::FilterExpr::parse(
                "(gravy >= 2.0 AND cys = 0) OR (gravy <= 0.5 AND len >= 50)",
            )
            .expect("parse or topk");
            let page = FilterPageRequest::new_interactive(0, Some(20))
                .with_sort(pvault_query::dsl::FilterSortOrder::GravyDesc);
            b.iter(|| {
                let ids = seed_svc
                    .select_sorted_page_raw_ids_for_expr(black_box(&expr), None, page)
                    .expect("or_topk_pushdown");
                black_box(ids.len())
            });
        });

        c.bench_function("pfam_seed_opt_or_topk_full_union", |b| {
            common::ensure_rayon_pool();
            let seed_svc = common::pfam_seed_service_plain();
            let expr = pvault_query::dsl::FilterExpr::parse(
                "(gravy >= 2.0 AND cys = 0) OR (gravy <= 0.5 AND len >= 50)",
            )
            .expect("parse or topk");
            let page = FilterPageRequest::new_interactive(0, Some(20))
                .with_sort(pvault_query::dsl::FilterSortOrder::GravyDesc);
            b.iter(|| {
                let bm = seed_svc
                    .evaluate_filter_expr(black_box(&expr))
                    .expect("or_topk_union");
                let ids = seed_svc
                    .select_sorted_page_raw_ids_with_expr(&bm, page, Some(&expr))
                    .expect("or_topk_sort");
                black_box(ids.len())
            });
        });

        c.bench_function("pfam_seed_4tier_where_centroid_biophysics_page50", |b| {
            common::ensure_rayon_pool();
            let seed_svc = common::pfam_seed_service_plain();
            let tier_where_spec = MetadataFilterSpec::parse_where(Some(
                "len IN 100..250 AND conserved_pct >= 20 AND cys <= 2 AND pi BETWEEN 5.0 AND 9.0",
            ))
            .expect("parse 4-tier where")
            .with_page(
                FilterPageRequest::new_interactive(0, Some(50))
                    .with_histograms(pvault_query::dsl::FilterHistogramPolicy::IncludeHistograms),
            );
            b.iter(|| {
                let rep = seed_svc
                    .filter_metadata_with_summary(black_box(&tier_where_spec))
                    .expect("4-tier where filter");
                black_box((rep.summary.matched_seq_count, rep.summary.records.len()))
            });
        });

        c.bench_function("pfam_seed_4tier_where_exact_biophysics_page50", |b| {
            common::ensure_rayon_pool();
            let seed_svc = common::pfam_seed_service_plain();
            let tier_exact_spec = MetadataFilterSpec::parse_where(Some(
                "len IN 100..120 AND conserved_pct >= 60 AND pct_id >= 90 AND cys <= 2 AND pi BETWEEN 5.0 AND 9.0",
            ))
            .expect("parse 4-tier exact where")
            .with_page(
                FilterPageRequest::new_interactive(0, Some(50))
                    .with_histograms(pvault_query::dsl::FilterHistogramPolicy::IncludeHistograms),
            );
            b.iter(|| {
                let rep = seed_svc
                    .filter_metadata_with_summary(black_box(&tier_exact_spec))
                    .expect("4-tier exact where filter");
                black_box((rep.summary.matched_seq_count, rep.summary.records.len()))
            });
        });

        c.bench_function("pfam_seed_where_acidic_eval_only", |b| {
            common::ensure_rayon_pool();
            let seed_svc = common::pfam_seed_service_plain();
            let acidic_spec = MetadataFilterSpec::parse_where(Some(
                "pi <= 5.5 AND charge < -1.0 AND gravy < -0.2",
            ))
            .expect("parse acidic where")
            .with_page(FilterPageRequest::new_interactive(0, Some(50)));
            let _ = seed_svc
                .evaluate_filter_expr(&acidic_spec.expr)
                .expect("warm acidic evaluate_filter_expr");
            b.iter(|| {
                let bm = seed_svc
                    .evaluate_filter_expr(black_box(&acidic_spec.expr))
                    .expect("acidic evaluate_filter_expr");
                black_box(bm.len())
            });
        });

        c.bench_function("pfam_seed_where_acidic_page50_with_summary", |b| {
            common::ensure_rayon_pool();
            let seed_svc = common::pfam_seed_service_plain();
            let acidic_spec = MetadataFilterSpec::parse_where(Some(
                "pi <= 5.5 AND charge < -1.0 AND gravy < -0.2",
            ))
            .expect("parse acidic where")
            .with_page(
                FilterPageRequest::new_interactive(0, Some(50))
                    .with_histograms(pvault_query::dsl::FilterHistogramPolicy::IncludeHistograms),
            );
            let _ = seed_svc
                .filter_metadata_with_summary(&acidic_spec)
                .expect("warm acidic filter_metadata_with_summary");
            b.iter(|| {
                let rep = seed_svc
                    .filter_metadata_with_summary(black_box(&acidic_spec))
                    .expect("acidic filter_metadata_with_summary");
                black_box((rep.summary.matched_seq_count, rep.summary.records.len()))
            });
        });

        c.bench_function(
            "pfam_seed_where_cluster_size_ge_5_page50_with_summary",
            |b| {
                common::ensure_rayon_pool();
                let seed_svc = common::pfam_seed_service_plain();
                let cluster_ge5_spec = MetadataFilterSpec::parse_where(Some("cluster_size >= 5"))
                    .expect("parse cluster_size >= 5 where")
                    .with_page(
                        FilterPageRequest::new_interactive(0, Some(50)).with_histograms(
                            pvault_query::dsl::FilterHistogramPolicy::IncludeHistograms,
                        ),
                    );
                let _ = seed_svc
                    .filter_metadata_with_summary(&cluster_ge5_spec)
                    .expect("warm cluster_size >= 5 filter_metadata_with_summary");
                b.iter(|| {
                    let rep = seed_svc
                        .filter_metadata_with_summary(black_box(&cluster_ge5_spec))
                        .expect("cluster_size >= 5 filter_metadata_with_summary");
                    black_box((
                        rep.summary.matched_seq_count,
                        rep.summary.matched_cluster_count,
                        rep.summary.records.len(),
                    ))
                });
            },
        );

        c.bench_function(
            "pfam_seed_4tier_where_motif_deglyco_biophysics_page50",
            |b| {
                common::ensure_rayon_pool();
                let seed_svc = common::pfam_seed_service_plain();
                let tier_motif_biophys_spec = MetadataFilterSpec::parse_where(Some(
                    "len IN 80..350 AND cys = 0 AND gravy < 0.0 AND mw = 10000..40000 AND aliphatic_index >= 75.0 AND motif != 'N-x-[ST]'",
                ))
                .expect("parse motif + biophysics where")
                .with_page(
                    FilterPageRequest::new_interactive(0, Some(50)).with_histograms(
                        pvault_query::dsl::FilterHistogramPolicy::IncludeHistograms,
                    ),
                );
                b.iter(|| {
                    let rep = seed_svc
                        .filter_metadata_with_summary(black_box(&tier_motif_biophys_spec))
                        .expect("4-tier motif + biophysics where filter");
                    black_box((rep.summary.matched_seq_count, rep.summary.records.len()))
                });
            },
        );

        c.bench_function("pfam_seed_optimizer_contradiction_short_circuit", |b| {
            common::ensure_rayon_pool();
            let seed_svc = common::pfam_seed_service_plain();
            let contradiction_spec = MetadataFilterSpec::parse_where(Some(
                "len >= 300 AND len <= 200 AND motif = 'C-x(2,4)-C-x(12)-H-x(3,5)-H' AND pi BETWEEN 5.5 AND 8.5",
            ))
            .expect("parse contradiction where")
            .with_page(
                FilterPageRequest::new_interactive(0, Some(50))
                    .with_histograms(pvault_query::dsl::FilterHistogramPolicy::IncludeHistograms),
            );
            b.iter(|| {
                let rep = seed_svc
                    .filter_metadata_with_summary(black_box(&contradiction_spec))
                    .expect("contradiction short-circuit");
                black_box(rep.summary.matched_seq_count)
            });
        });

        c.bench_function("pfam_seed_or_common_conjunct_factoring_page50", |b| {
            common::ensure_rayon_pool();
            let seed_svc = common::pfam_seed_service_plain();
            let factored_or_spec = MetadataFilterSpec::parse_where(Some(
                "(len IN 100..200 AND cys = 0 AND motif = 'G-x(2)-G-x-G-K-[ST]') OR (len IN 100..200 AND cys = 0 AND pi BETWEEN 6.0 AND 7.5)",
            ))
            .expect("parse factored OR where")
            .with_page(
                FilterPageRequest::new_interactive(0, Some(50))
                    .with_histograms(pvault_query::dsl::FilterHistogramPolicy::IncludeHistograms),
            );
            b.iter(|| {
                let rep = seed_svc
                    .filter_metadata_with_summary(black_box(&factored_or_spec))
                    .expect("factored OR filter");
                black_box((rep.summary.matched_seq_count, rep.summary.records.len()))
            });
        });

        c.bench_function("pfam_where_gene_pe_reviewed_page50", |b| {
            common::ensure_rayon_pool();
            let seed_svc = common::pfam_seed_service_plain();
            let gene_spec = MetadataFilterSpec::parse_where(Some(
                "gene IN ('P53', 'BRCA1', 'EGFR', 'DNAK', 'CH60') AND len = 50..800",
            ))
            .expect("parse gene where")
            .with_page(
                FilterPageRequest::new_interactive(0, Some(50))
                    .with_histograms(pvault_query::dsl::FilterHistogramPolicy::IncludeHistograms),
            );
            let _ = seed_svc
                .filter_metadata_with_summary(&gene_spec)
                .expect("warm gene_spec");
            b.iter(|| {
                let rep = seed_svc
                    .filter_metadata_with_summary(black_box(&gene_spec))
                    .expect("gene filter");
                black_box((rep.summary.matched_seq_count, rep.summary.records.len()))
            });
        });

        if common::pfam_seed_reader().metadata().taxonomy().is_some() {
            c.bench_function("pfam_where_clade_mammalia_page50", |b| {
                common::ensure_rayon_pool();
                let seed_svc = common::pfam_seed_service_plain();
                let clade_spec =
                    MetadataFilterSpec::parse_where(Some("clade = 'Mammalia' AND len = 100..400"))
                        .expect("parse clade where")
                        .with_page(
                            FilterPageRequest::new_interactive(0, Some(50)).with_histograms(
                                pvault_query::dsl::FilterHistogramPolicy::IncludeHistograms,
                            ),
                        );
                let _ = seed_svc
                    .filter_metadata_with_summary(&clade_spec)
                    .expect("warm clade_spec");
                b.iter(|| {
                    let rep = seed_svc
                        .filter_metadata_with_summary(black_box(&clade_spec))
                        .expect("clade filter");
                    black_box((rep.summary.matched_seq_count, rep.summary.records.len()))
                });
            });

            c.bench_function("pfam_clade_enterobacterales_euler_bitmap", |b| {
                let seed_meta = common::pfam_seed_reader().metadata();
                let sel = pvault_storage::taxonomy::CladeSelector::parse("Enterobacterales");
                b.iter(|| {
                    let bm = seed_meta
                        .eval_clade_bitmap(black_box(&sel))
                        .expect("eval_clade_bitmap");
                    black_box(bm.len())
                });
            });
        }

        if common::swissprot_p3d_path().exists() {
            c.bench_function("p3d_swissprot_cached_join_filter_pfam_seed", |b| {
                common::ensure_rayon_pool();
                let seed_svc = common::pfam_seed_service_with_3d();
                let has_3d_spec = MetadataFilterSpec::parse_where(Some("has_3d = true"))
                    .expect("has_3d spec")
                    .with_page(FilterPageRequest::summary_only().with_histograms(
                        pvault_query::dsl::FilterHistogramPolicy::IncludeHistograms,
                    ));
                let _ = seed_svc
                    .filter_metadata_with_summary(&has_3d_spec)
                    .expect("warm has_3d_spec");
                b.iter(|| {
                    let rep = seed_svc
                        .filter_metadata_with_summary(black_box(&has_3d_spec))
                        .expect("filter_metadata_with_summary warm");
                    black_box(rep.summary.matched_seq_count)
                });
            });

            c.bench_function("p3d_swissprot_high_conf_3d_plddt85_pfam_seed", |b| {
                common::ensure_rayon_pool();
                let seed_svc = common::pfam_seed_service_with_3d();
                let high_conf_3d_spec =
                    MetadataFilterSpec::parse_where(Some("has_3d = true AND plddt >= 85"))
                        .expect("high_conf_3d spec")
                        .with_page(
                            FilterPageRequest::new_interactive(0, Some(10)).with_histograms(
                                pvault_query::dsl::FilterHistogramPolicy::IncludeHistograms,
                            ),
                        );
                let _ = seed_svc
                    .filter_metadata_with_summary(&high_conf_3d_spec)
                    .expect("warm high_conf_3d_spec");
                b.iter(|| {
                    let rep = seed_svc
                        .filter_metadata_with_summary(black_box(&high_conf_3d_spec))
                        .expect("filter_metadata_with_summary high_conf_3d");
                    black_box((rep.summary.matched_seq_count, rep.summary.records.len()))
                });
            });

            c.bench_function("p3d_swissprot_helix_pct_soa_filter_pfam_seed", |b| {
                common::ensure_rayon_pool();
                let seed_svc = common::pfam_seed_service_with_3d();
                let helix_3d_spec = MetadataFilterSpec::parse_where(Some(
                    "has_3d = true AND plddt >= 85 AND helix_pct >= 40.0",
                ))
                .expect("helix_3d_spec")
                .with_page(
                    FilterPageRequest::new_interactive(0, Some(10)).with_histograms(
                        pvault_query::dsl::FilterHistogramPolicy::IncludeHistograms,
                    ),
                );
                let _ = seed_svc
                    .filter_metadata_with_summary(&helix_3d_spec)
                    .expect("warm helix_3d_spec");
                b.iter(|| {
                    let rep = seed_svc
                        .filter_metadata_with_summary(black_box(&helix_3d_spec))
                        .expect("filter_metadata_with_summary helix_3d");
                    black_box((rep.summary.matched_seq_count, rep.summary.records.len()))
                });
            });

            c.bench_function("p3d_swissprot_3di_motif_and_hinge_pfam_seed", |b| {
                common::ensure_rayon_pool();
                let seed_svc = common::pfam_seed_service_with_3d();
                let motif_3di_hinge_spec = MetadataFilterSpec::parse_where(Some(
                    "has_3d = true AND plddt >= 85 AND motif_3di = 'D-P-x(2)-T' AND hinge_residues = 0",
                ))
                .expect("motif_3di + hinge spec")
                .with_page(
                    FilterPageRequest::new_interactive(0, Some(10)).with_histograms(
                        pvault_query::dsl::FilterHistogramPolicy::IncludeHistograms,
                    ),
                );
                let _ = seed_svc
                    .filter_metadata_with_summary(&motif_3di_hinge_spec)
                    .expect("warm motif_3di_hinge_spec");
                b.iter(|| {
                    let rep = seed_svc
                        .filter_metadata_with_summary(black_box(&motif_3di_hinge_spec))
                        .expect("filter_metadata_with_summary 3di_motif_and_hinge");
                    black_box((rep.summary.matched_seq_count, rep.summary.records.len()))
                });
            });

            c.bench_function(
                "p3d_swissprot_c2h2_zinc_finger_3d_biophys_pfam_seed",
                |b| {
                    common::ensure_rayon_pool();
                    let seed_svc = common::pfam_seed_service_with_3d();
                    let c2h2_3d_biophys_seed_spec = MetadataFilterSpec::parse_where(Some(
                        "has_3d = true AND plddt >= 80 AND len BETWEEN 150 AND 350 AND pi BETWEEN 5.5 AND 8.5 AND motif = 'C-x(2,4)-C-x(12)-H-x(3,5)-H'",
                    ))
                    .expect("c2h2_3d_biophys_seed_spec")
                    .with_page(
                        FilterPageRequest::new_interactive(0, Some(10)).with_histograms(
                            pvault_query::dsl::FilterHistogramPolicy::IncludeHistograms,
                        ),
                    );
                    let _ = seed_svc
                        .filter_metadata_with_summary(&c2h2_3d_biophys_seed_spec)
                        .expect("warm c2h2_3d_biophys_seed_spec");
                    b.iter(|| {
                        let rep = seed_svc
                            .filter_metadata_with_summary(black_box(&c2h2_3d_biophys_seed_spec))
                            .expect("c2h2_3d_biophys_seed");
                        black_box((rep.summary.matched_seq_count, rep.summary.records.len()))
                    });
                },
            );
        }

        c.bench_function("pfam_seed_filter_domain_arch", |b| {
            let seed_svc = common::pfam_seed_service_plain();
            let expr = FilterExpr::parse("arch = 'PF00017~PF00018'").expect("parse arch expr");
            b.iter(|| {
                let bm = seed_svc
                    .evaluate_filter_expr(black_box(&expr))
                    .expect("evaluate arch expr");
                black_box(bm.len())
            });
        });

        c.bench_function("pfam_a_full_filter_domain_arch_3term_csr", |b| {
            let full_svc = pvault_query::service::VaultService::new(std::sync::Arc::clone(
                common::pfam_seed_reader(),
            ));
            let expr =
                FilterExpr::parse("arch = 'SH2~SH3_1~Pkinase'").expect("parse 3-term arch expr");
            b.iter(|| {
                let bm = full_svc
                    .evaluate_filter_expr(black_box(&expr))
                    .expect("evaluate 3-term arch expr");
                black_box(bm.len())
            });
        });

        c.bench_function("pfam_seed_column_stats_persisted_o1", |b| {
            let seed_reader = common::pfam_seed_reader();
            b.iter(|| {
                let stats = seed_reader.column_stats();
                black_box(stats)
            });
        });

        c.bench_function("pfam_seed_seq_species_id_lut_o1", |b| {
            let seed_meta = common::pfam_seed_reader().metadata();
            let seq0 = SeqId::new(0).expect("SeqId(0)");
            b.iter(|| {
                let sp = seed_meta.species_tax_id_for_seq(black_box(seq0));
                black_box(sp)
            });
        });

        {
            let mut acc_group = c.benchmark_group("pfam_where_accession_contains_bloom_page50");
            common::MeasurementTier::StandardVault.configure_group(&mut acc_group, None);
            acc_group.bench_function("page50_with_summary", |b| {
                common::ensure_rayon_pool();
                let seed_svc = common::pfam_seed_service_plain();
                let spec = MetadataFilterSpec::parse_where(Some("accession ~= 'P53_HUMAN'"))
                    .expect("parse accession contains")
                    .with_page(
                        FilterPageRequest::new_interactive(0, Some(50)).with_histograms(
                            pvault_query::dsl::FilterHistogramPolicy::IncludeHistograms,
                        ),
                    );
                let _ = seed_svc
                    .filter_metadata_with_summary(&spec)
                    .expect("warm accession contains");
                b.iter(|| {
                    let rep = seed_svc
                        .filter_metadata_with_summary(black_box(&spec))
                        .expect("accession contains filter");
                    black_box((rep.summary.matched_seq_count, rep.summary.records.len()))
                });
            });
            acc_group.finish();
        }

        c.bench_function("pfam_where_description_contains_fused_bloom_page50", |b| {
            common::ensure_rayon_pool();
            let seed_svc = common::pfam_seed_service_plain();
            let spec = MetadataFilterSpec::parse_where(Some(
                "description ~= 'kinase' AND description ~= 'transferase'",
            ))
            .expect("parse fused description contains")
            .with_page(
                FilterPageRequest::new_interactive(0, Some(50))
                    .with_histograms(pvault_query::dsl::FilterHistogramPolicy::IncludeHistograms),
            );
            let _ = seed_svc
                .filter_metadata_with_summary(&spec)
                .expect("warm fused description contains");
            b.iter(|| {
                let rep = seed_svc
                    .filter_metadata_with_summary(black_box(&spec))
                    .expect("fused description contains filter");
                black_box((rep.summary.matched_seq_count, rep.summary.records.len()))
            });
        });

        if common::pfam_seed_reader().metadata().taxonomy().is_some() {
            c.bench_function("pfam_clade_bacteria_dfs_rank_range_bitmap", |b| {
                let seed_meta = common::pfam_seed_reader().metadata();
                let sel = pvault_storage::taxonomy::CladeSelector::parse("Bacteria");
                b.iter(|| {
                    let bm = seed_meta
                        .eval_clade_bitmap(black_box(&sel))
                        .expect("eval_clade_bitmap Bacteria");
                    black_box(bm.len())
                });
            });
        }

        {
            use pvault_core::roaring_view::RoaringView;
            use roaring::RoaringBitmap;

            let mut dense_a = RoaringBitmap::new();
            let mut dense_b = RoaringBitmap::new();
            for chunk in 0..20u32 {
                let base = chunk * 65_536;
                for i in 0..10_000u32 {
                    dense_a.insert(base + i * 2);
                    dense_b.insert(base + i * 3);
                }
            }
            let mut dense_a_bytes = Vec::new();
            let mut dense_b_bytes = Vec::new();
            dense_a
                .serialize_into(&mut dense_a_bytes)
                .expect("serialize dense_a");
            dense_b
                .serialize_into(&mut dense_b_bytes)
                .expect("serialize dense_b");

            let mut small_arr = RoaringBitmap::new();
            for c in 0..4u32 {
                for k in 0..8u32 {
                    small_arr.insert((c * 50) * 65_536 + k * 97);
                }
            }
            let mut large_bm = RoaringBitmap::new();
            for c in 0..200u32 {
                let base = c * 65_536;
                for i in 0..8_000u32 {
                    large_bm.insert(base + i * 5);
                }
            }
            let mut small_arr_bytes = Vec::new();
            let mut large_bm_bytes = Vec::new();
            small_arr
                .serialize_into(&mut small_arr_bytes)
                .expect("serialize small_arr");
            large_bm
                .serialize_into(&mut large_bm_bytes)
                .expect("serialize large_bm");

            let mut rv_group = c.benchmark_group("roaring_view_vs_deserialize_intersect");
            rv_group.bench_function("dense_bitset/roaring_deserialize_intersect", |b| {
                b.iter(|| {
                    let a = RoaringBitmap::deserialize_unchecked_from(black_box(
                        dense_a_bytes.as_slice(),
                    ))
                    .expect("decode a");
                    black_box(a.intersection_len(black_box(&dense_b)))
                });
            });
            rv_group.bench_function("dense_bitset/roaring_view_intersect", |b| {
                b.iter(|| {
                    let va =
                        RoaringView::parse(black_box(dense_a_bytes.as_slice())).expect("parse va");
                    let vb =
                        RoaringView::parse(black_box(dense_b_bytes.as_slice())).expect("parse vb");
                    black_box(va.intersection_len(&vb))
                });
            });
            rv_group.bench_function(
                "skewed_array_vs_bitset/roaring_deserialize_intersect",
                |b| {
                    b.iter(|| {
                        let large = RoaringBitmap::deserialize_unchecked_from(black_box(
                            large_bm_bytes.as_slice(),
                        ))
                        .expect("decode large");
                        black_box(large.intersection_len(black_box(&small_arr)))
                    });
                },
            );
            rv_group.bench_function("skewed_array_vs_bitset/roaring_view_intersect", |b| {
                b.iter(|| {
                    let v_large = RoaringView::parse(black_box(large_bm_bytes.as_slice()))
                        .expect("parse large");
                    let v_small = RoaringView::parse(black_box(small_arr_bytes.as_slice()))
                        .expect("parse small");
                    black_box(v_large.intersection_len(&v_small))
                });
            });
            rv_group.finish();
        }

        if common::swissprot_p3d_path().exists() {
            c.bench_function("pfam_clusters_of_where_has_3d", |b| {
                common::ensure_rayon_pool();
                let seed_svc = common::pfam_seed_service_with_3d();
                let spec = MetadataFilterSpec::parse_where(Some("clusters_of(has_3d = true)"))
                    .expect("parse clusters_of(has_3d = true)")
                    .with_page(FilterPageRequest::summary_only().with_histograms(
                        pvault_query::dsl::FilterHistogramPolicy::IncludeHistograms,
                    ));
                let _ = seed_svc
                    .filter_metadata_with_summary(&spec)
                    .expect("warm clusters_of(has_3d = true)");
                b.iter(|| {
                    let rep = seed_svc
                        .filter_metadata_with_summary(black_box(&spec))
                        .expect("clusters_of(has_3d = true)");
                    black_box((
                        rep.summary.matched_seq_count,
                        rep.summary.matched_cluster_count,
                    ))
                });
            });
        }

        c.bench_function("pfam_seed_filter_domain_arch_csr_5000_proteins", |b| {
            static CSR_SVC: OnceLock<(
                tempfile::TempDir,
                pvault_query::service::VaultService<pvault_storage::backend::LocalMmapStorage>,
            )> = OnceLock::new();
            let (_, svc) = CSR_SVC.get_or_init(|| {
                let dir = tempfile::tempdir().expect("tempdir");
                let mut sto = String::with_capacity(512 * 1024);
                sto.push_str("# STOCKHOLM 1.0\n#=GF ID SH2\n#=GF AC PF00017.24\n");
                for i in 0..1000 {
                    use std::fmt::Write;
                    let _ = writeln!(sto, "P{i:05}_HUMAN/10-90 ACDEFGHIKLMNPQRSTVWY");
                }
                sto.push_str("//\n# STOCKHOLM 1.0\n#=GF ID SH3_1\n#=GF AC PF00018.28\n");
                for i in 0..1000 {
                    use std::fmt::Write;
                    let _ = writeln!(sto, "P{i:05}_HUMAN/110-170 ACDEFGHIKLMNPQRSTVWY");
                }
                sto.push_str("//\n# STOCKHOLM 1.0\n#=GF ID Pkinase\n#=GF AC PF00069.25\n");
                for i in 0..5000 {
                    use std::fmt::Write;
                    let _ = writeln!(sto, "P{i:05}_HUMAN/200-450 ACDEFGHIKLMNPQRSTVWY");
                }
                sto.push_str("//\n");
                let vault_path = dir.path().join("csr_bench.pvault");
                let mut writer = pvault_storage::writer::VaultWriter::new(
                    pvault_core::types::TopologyMode::Monolithic,
                );
                let _ = pvault_ingest::stockholm::parse_stockholm_stream(
                    std::io::Cursor::new(sto.as_bytes()),
                    |cl| writer.add_cluster(cl),
                )
                .expect("ingest sto");
                writer.finish(&vault_path).expect("finish vault");
                let reader = std::sync::Arc::new(
                    pvault_query::reader::VaultReader::open(
                        pvault_storage::backend::LocalMmapStorage::open(&vault_path)
                            .expect("open mmap"),
                    )
                    .expect("open reader"),
                );
                assert!(reader.domain_sidecar().expect("pdom").has_protein_csr());
                (dir, pvault_query::service::VaultService::new(reader))
            });
            let expr =
                FilterExpr::parse("arch = 'SH2~SH3_1~Pkinase'").expect("parse arch csr expr");
            b.iter(|| {
                let bm = svc
                    .evaluate_filter_expr(black_box(&expr))
                    .expect("evaluate arch csr expr");
                black_box(bm.len())
            });
        });

        c.bench_function("pfam_seed_filter_domain_arch_wildcard_anchor", |b| {
            let seed_svc = common::pfam_seed_service_plain();
            let expr = FilterExpr::parse("arch = 'PF00017~*'").expect("parse wildcard arch expr");
            b.iter(|| {
                let bm = seed_svc
                    .evaluate_filter_expr(black_box(&expr))
                    .expect("evaluate wildcard arch expr");
                black_box(bm.len())
            });
        });

        c.bench_function("pfam_seed_filter_domain_arch_repeat_dp_csr", |b| {
            let full_svc = pvault_query::service::VaultService::new(std::sync::Arc::clone(
                common::pfam_seed_reader(),
            ));
            let expr = FilterExpr::parse("arch = 'SH2~*{0,8}~*{0,8}~*{0,8}~Pkinase'")
                .expect("parse repeat dp arch expr");
            b.iter(|| {
                let bm = full_svc
                    .evaluate_filter_expr(black_box(&expr))
                    .expect("evaluate repeat dp arch expr");
                black_box(bm.len())
            });
        });

        c.bench_function("pfam_clusters_of_pruned_by_gene", |b| {
            common::ensure_rayon_pool();
            let seed_svc = common::pfam_seed_service_plain();
            let spec = MetadataFilterSpec::parse_where(Some(
                "gene = 'P53' AND clusters_of(description ~= 'kinase')",
            ))
            .expect("parse pruned clusters_of")
            .with_page(
                FilterPageRequest::summary_only()
                    .with_histograms(pvault_query::dsl::FilterHistogramPolicy::IncludeHistograms),
            );
            let _ = seed_svc
                .filter_metadata_with_summary(&spec)
                .expect("warm pruned clusters_of");
            b.iter(|| {
                let rep = seed_svc
                    .filter_metadata_with_summary(black_box(&spec))
                    .expect("eval pruned clusters_of");
                black_box(rep.summary.matched_seq_count)
            });
        });

        c.bench_function("pfam_or_singleton_plus_centroid_motif", |b| {
            common::ensure_rayon_pool();
            let seed_svc = common::pfam_seed_service_plain();
            let spec = MetadataFilterSpec::parse_where(Some(
                "accession = 'P53_HUMAN' OR (is_centroid = true AND motif = 'C-x(2)-C-x(12)-H-x(4)-C')",
            ))
            .expect("parse pfam_or_singleton_plus_centroid_motif")
            .with_page(
                FilterPageRequest::summary_only()
                    .with_histograms(pvault_query::dsl::FilterHistogramPolicy::IncludeHistograms),
            );
            let _ = seed_svc
                .filter_metadata_with_summary(&spec)
                .expect("warm pfam_or_singleton_plus_centroid_motif");
            b.iter(|| {
                let rep = seed_svc
                    .filter_metadata_with_summary(black_box(&spec))
                    .expect("eval pfam_or_singleton_plus_centroid_motif");
                black_box(rep.summary.matched_seq_count)
            });
        });

        c.bench_function("pfam_or_singleton_plus_biophys", |b| {
            common::ensure_rayon_pool();
            let seed_svc = common::pfam_seed_service_plain();
            let spec = MetadataFilterSpec::parse_where(Some(
                "accession = 'P53_HUMAN' OR (len >= 400 AND cys >= 12)",
            ))
            .expect("parse pfam_or_singleton_plus_biophys")
            .with_page(
                FilterPageRequest::summary_only()
                    .with_histograms(pvault_query::dsl::FilterHistogramPolicy::IncludeHistograms),
            );
            let _ = seed_svc
                .filter_metadata_with_summary(&spec)
                .expect("warm pfam_or_singleton_plus_biophys");
            b.iter(|| {
                let rep = seed_svc
                    .filter_metadata_with_summary(black_box(&spec))
                    .expect("eval pfam_or_singleton_plus_biophys");
                black_box(rep.summary.matched_seq_count)
            });
        });

        c.bench_function("pfam_family_id_in_set", |b| {
            common::ensure_rayon_pool();
            let seed_svc = common::pfam_seed_service_plain();
            let spec =
                MetadataFilterSpec::parse_where(Some("family_id IN (1, 2)"))
                    .expect("parse pfam_family_id_in_set")
                    .with_page(FilterPageRequest::summary_only().with_histograms(
                        pvault_query::dsl::FilterHistogramPolicy::IncludeHistograms,
                    ));
            let _ = seed_svc
                .filter_metadata_with_summary(&spec)
                .expect("warm pfam_family_id_in_set");
            b.iter(|| {
                let rep = seed_svc
                    .filter_metadata_with_summary(black_box(&spec))
                    .expect("eval pfam_family_id_in_set");
                black_box(rep.summary.matched_seq_count)
            });
        });

        if common::pfam_seed_reader().metadata().taxonomy().is_some() {
            c.bench_function("pfam_clade_and_clusters_of_selective", |b| {
                common::ensure_rayon_pool();
                let seed_svc = common::pfam_seed_service_plain();
                let spec = MetadataFilterSpec::parse_where(Some(
                    "clade = 'Mammalia' AND clusters_of(gene = 'P53')",
                ))
                .expect("parse pfam_clade_and_clusters_of_selective")
                .with_page(
                    FilterPageRequest::summary_only().with_histograms(
                        pvault_query::dsl::FilterHistogramPolicy::IncludeHistograms,
                    ),
                );
                let _ = seed_svc
                    .filter_metadata_with_summary(&spec)
                    .expect("warm pfam_clade_and_clusters_of_selective");
                b.iter(|| {
                    let rep = seed_svc
                        .filter_metadata_with_summary(black_box(&spec))
                        .expect("eval pfam_clade_and_clusters_of_selective");
                    black_box(rep.summary.matched_seq_count)
                });
            });
        }

        c.bench_function("pfam_not_reviewed_and_selective_tax_biophys", |b| {
            common::ensure_rayon_pool();
            let seed_svc = common::pfam_seed_service_plain();
            let spec = MetadataFilterSpec::parse_where(Some(
                "reviewed = false AND tax_id = 9606 AND cys >= 10",
            ))
            .expect("parse pfam_not_reviewed_and_selective_tax_biophys")
            .with_page(
                FilterPageRequest::summary_only()
                    .with_histograms(pvault_query::dsl::FilterHistogramPolicy::IncludeHistograms),
            );
            let _ = seed_svc
                .filter_metadata_with_summary(&spec)
                .expect("warm pfam_not_reviewed_and_selective_tax_biophys");
            b.iter(|| {
                let rep = seed_svc
                    .filter_metadata_with_summary(black_box(&spec))
                    .expect("eval pfam_not_reviewed_and_selective_tax_biophys");
                black_box(rep.summary.matched_seq_count)
            });
        });

        c.bench_function("pfam_gene_p53_accession_contains_human", |b| {
            common::ensure_rayon_pool();
            let seed_svc = common::pfam_seed_service_plain();
            let spec =
                MetadataFilterSpec::parse_where(Some("gene = 'P53' AND accession ~= 'HUMAN'"))
                    .expect("parse pfam_gene_p53_accession_contains_human")
                    .with_page(FilterPageRequest::summary_only().with_histograms(
                        pvault_query::dsl::FilterHistogramPolicy::IncludeHistograms,
                    ));
            let _ = seed_svc
                .filter_metadata_with_summary(&spec)
                .expect("warm pfam_gene_p53_accession_contains_human");
            b.iter(|| {
                let rep = seed_svc
                    .filter_metadata_with_summary(black_box(&spec))
                    .expect("eval pfam_gene_p53_accession_contains_human");
                black_box(rep.summary.matched_seq_count)
            });
        });

        // Fix 1: Disjunctive sorted page materialization via OR Top-K pushdown (`INV-OR-TOPK-SURFACE-PARITY`)
        c.bench_function("pfam_seed_fix1_or_topk_materialize_page50", |b| {
            common::ensure_rayon_pool();
            let targets = pvault_query::service::ResolvedVaultTargets::single(
                "pfam_a_seed",
                common::pfam_seed_service_plain().clone(),
            );
            let page = FilterPageRequest::new_interactive(0, Some(50))
                .with_sort(pvault_query::dsl::FilterSortOrder::GravyDesc);
            let spec = MetadataFilterSpec::parse_where(Some(
                "(gravy >= 2.0 AND cys = 0) OR (gravy <= 0.5 AND len >= 50)",
            ))
            .expect("parse fix1 or topk")
            .with_page(page);
            let _ = targets
                .materialize_filtered_seq_page(&spec, page)
                .expect("warm fix1");
            b.iter(|| {
                let recs = targets
                    .materialize_filtered_seq_page(black_box(&spec), page)
                    .expect("eval fix1");
                black_box(recs.len())
            });
        });

        // Fix 2a: Multi-Tier-0 skewed positive conjunction ordered by O(1) directory cardinality (`INV-TIER0-DIR-CARDINALITY-O1`)
        c.bench_function("pfam_seed_fix2_skewed_tier0_conjunction", |b| {
            common::ensure_rayon_pool();
            let seed_svc = common::pfam_seed_service_plain();
            let spec = MetadataFilterSpec::parse_where(Some(
                "tax_id = 9606 AND gene = 'NONEXISTENT_GENE_XYZ' AND len >= 100",
            ))
            .expect("parse fix2a")
            .with_page(FilterPageRequest::summary_only());
            let _ = seed_svc.filter_metadata(&spec).expect("warm fix2a");
            b.iter(|| {
                let bm = seed_svc
                    .filter_metadata(black_box(&spec))
                    .expect("eval fix2a");
                black_box(bm.len())
            });
        });

        if common::pfam_seed_reader().metadata().taxonomy().is_some() {
            // Fix 2b: Same-cost-band clade conjunction ordering narrow clade ahead of broad superkingdom
            c.bench_function("pfam_seed_fix2_clade_eukaryota_and_homo", |b| {
                common::ensure_rayon_pool();
                let seed_svc = common::pfam_seed_service_plain();
                let spec = MetadataFilterSpec::parse_where(Some(
                    "clade = 'Eukaryota' AND clade = 'Homo' AND len >= 100",
                ))
                .expect("parse fix2b")
                .with_page(FilterPageRequest::summary_only());
                let _ = seed_svc.filter_metadata(&spec).expect("warm fix2b");
                b.iter(|| {
                    let bm = seed_svc
                        .filter_metadata(black_box(&spec))
                        .expect("eval fix2b");
                    black_box(bm.len())
                });
            });
        }

        // Fix 3a: Mixed-selectivity same-tier OR union ordered broadest-first (`INV-OR-BROADEST-FIRST-COMPLEMENT`)
        c.bench_function("pfam_seed_fix3_mixed_selectivity_or_union", |b| {
            common::ensure_rayon_pool();
            let seed_svc = common::pfam_seed_service_plain();
            let spec = MetadataFilterSpec::parse_where(Some(
                "(gravy >= 2.5 AND cys = 0) OR (gravy >= -0.5 AND len >= 50)",
            ))
            .expect("parse fix3a")
            .with_page(FilterPageRequest::summary_only());
            let _ = seed_svc.filter_metadata(&spec).expect("warm fix3a");
            b.iter(|| {
                let bm = seed_svc
                    .filter_metadata(black_box(&spec))
                    .expect("eval fix3a");
                black_box(bm.len())
            });
        });

        // Fix 3b: Same-tier OR with cold LZ4 description scan pruned by broadest-first 1D complement
        c.bench_function("pfam_seed_fix3_broad_1d_plus_cold_desc_or", |b| {
            common::ensure_rayon_pool();
            let seed_svc = common::pfam_seed_service_plain();
            let spec = MetadataFilterSpec::parse_where(Some(
                "(gravy >= 1.5 AND description ~= 'kinase') OR (gravy >= -1.0 AND len >= 50)",
            ))
            .expect("parse fix3b")
            .with_page(FilterPageRequest::summary_only());
            let _ = seed_svc.filter_metadata(&spec).expect("warm fix3b");
            b.iter(|| {
                let bm = seed_svc
                    .filter_metadata(black_box(&spec))
                    .expect("eval fix3b");
                black_box(bm.len())
            });
        });

        if common::swissprot_p3d_path().exists() {
            // Fix 4: Broad-1D + sharp-3D cofactor conjunction hoisted before Pass 1/2 (`INV-P3D-BIDIRECTIONAL-CROSSOVER`)
            c.bench_function(
                "p3d_swissprot_fix4_broad_1d_sharp_cofactor_pfam_seed",
                |b| {
                    common::ensure_rayon_pool();
                    let seed_svc = common::pfam_seed_service_with_3d();
                    let spec = MetadataFilterSpec::parse_where(Some(
                        "len >= 80 AND gravy < 0.5 AND cofactor = 'ZN' AND plddt >= 85",
                    ))
                    .expect("parse fix4")
                    .with_page(FilterPageRequest::summary_only());
                    let _ = seed_svc.filter_metadata(&spec).expect("warm fix4");
                    b.iter(|| {
                        let bm = seed_svc
                            .filter_metadata(black_box(&spec))
                            .expect("eval fix4");
                        black_box(bm.len())
                    });
                },
            );
        }
    }
}

criterion_group!(benches, bench_pfam_single_thread, bench_pfam_multi_thread);
criterion_main!(benches);
