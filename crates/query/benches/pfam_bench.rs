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
use pvault_core::search::{PrositePattern, QueryKmerScorer, align_query_to_centroid};
use pvault_core::types::{
    CentroidPos, ClusterId, ClusterMemberRole, ColumnWindow, LengthBucket, Residue, SeqId,
    SequenceDelta,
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
    slice_win: ColumnWindow,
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
            .max_by_key(|&(_, m)| m.member_count)
            .expect("largest cluster");
        let cid = ClusterId::new(large_cid_idx as u32).expect("valid ClusterId");
        let profile = seed_reader
            .unpack_centroid_profile(cid)
            .expect("unpack_centroid_profile");
        let large_extent = large_meta.delta_extent().expect("large_cid delta_extent");
        let block_bytes = seed_reader
            .storage()
            .fetch_extent(large_extent)
            .expect("fetch large_cid delta_extent");
        let slice_win =
            ColumnWindow::from_raw(CentroidPos(20), 80).expect("valid 80-col viewport window");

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
        let base_bm = seed_arc
            .metadata()
            .bitmap_for_length_bucket(LengthBucket::ALL[1])
            .clone();
        let mut excl_bm = RoaringBitmap::new();
        for s in base_bm.iter().step_by(4) {
            excl_bm.insert(s);
        }
        let union_bm = seed_arc
            .metadata()
            .bitmap_for_length_bucket(LengthBucket::ALL[0])
            .clone();
        let mut cluster_hits = RoaringBitmap::new();
        for c_meta in seed_arc.index_view().clusters().iter().step_by(24) {
            cluster_hits.insert(c_meta.first_seq_id);
        }
        let bool_expr = FilterExpr::Or(vec![
            FilterExpr::And(vec![
                FilterExpr::Bitmap(base_bm.clone()),
                FilterExpr::Not(Box::new(FilterExpr::Bitmap(excl_bm))),
            ]),
            FilterExpr::Bitmap(union_bm),
        ]);
        let bool_spec =
            MetadataFilterSpec::new(bool_expr).with_page(FilterPageRequest::summary_only());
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
            let large_meta = &view.clusters()[fx.cid.get() as usize];
            let tables = &view.header().global_rans_cdfs;
            let luts = seed_reader.decode_luts();
            let mut a3m_scratch = Vec::with_capacity(fx.profile.residues.len() + 32);
            b.iter(|| {
                let mut total_bytes = 0usize;
                for m_idx in 0..fx.member_count {
                    let raw_id = fx.first_seq_id + m_idx;
                    let sid = SeqId::new(raw_id).expect("valid SeqId");
                    let (entry, role) = view
                        .resolve_cluster_member(large_meta, sid)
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

        c.bench_function(
            "pfam_seed_large_cluster_viewport_sliced_single_thread",
            |b| {
                let seed_reader = common::pfam_seed_reader();
                let fx = seed_single_thread_cluster_fixture();
                let view = seed_reader.index_view();
                let large_meta = &view.clusters()[fx.cid.get() as usize];
                let tables = &view.header().global_rans_cdfs;
                let luts = seed_reader.decode_luts();
                let mut a3m_scratch = Vec::with_capacity(128);
                b.iter(|| {
                    let mut total_bytes = 0usize;
                    for m_idx in 0..fx.member_count {
                        let raw_id = fx.first_seq_id + m_idx;
                        let sid = SeqId::new(raw_id).expect("valid SeqId");
                        let (entry, role) = view
                            .resolve_cluster_member(large_meta, sid)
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

        c.bench_function("pfam_seed_list_species_counts_top25", |b| {
            let seed_meta = common::pfam_seed_reader().metadata();
            b.iter(|| {
                let counts = seed_meta.list_species_counts(black_box(25));
                black_box(counts.len())
            });
        });
    }

    if common::pfam_rp15_vault_path().exists() {
        c.bench_function("pfam_rp15_metadata_accession_lookup", |b| {
            let rp15_meta = common::pfam_rp15_reader().metadata();
            let (rp15_acc, _) = rp15_meta.get_header(seq0).expect("rp15 get_header(0)");
            b.iter(|| {
                let hit = rp15_meta.lookup_accession(black_box(&rp15_acc));
                black_box(hit)
            });
        });
    }

    if common::pfam_rp35_vault_path().exists() {
        c.bench_function("pfam_rp35_metadata_accession_lookup", |b| {
            let rp35_meta = common::pfam_rp35_reader().metadata();
            let (rp35_acc, _) = rp35_meta.get_header(seq0).expect("rp35 get_header(0)");
            b.iter(|| {
                let hit = rp35_meta.lookup_accession(black_box(&rp35_acc));
                black_box(hit)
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

        c.bench_function("pfam_seed_cluster0_msa_a3m", |b| {
            common::ensure_rayon_pool();
            let seed_reader = common::pfam_seed_reader();
            b.iter(|| {
                let rows = seed_reader
                    .reconstruct_cluster_a3m(black_box(cid0), 0, 0)
                    .expect("reconstruct_cluster_a3m");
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

        c.bench_function("asr_reconstruct_root_blosum62", |b| {
            common::ensure_rayon_pool();
            let fx = seed_multi_thread_phylo_fixture();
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

        c.bench_function("asr_reconstruct_descendant_blosum62", |b| {
            common::ensure_rayon_pool();
            let fx = seed_multi_thread_phylo_fixture();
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

        c.bench_function("pfam_seed_4tier_where_centroid_biophysics_page50", |b| {
            common::ensure_rayon_pool();
            let seed_svc = common::pfam_seed_service_plain();
            let tier_where_spec = MetadataFilterSpec::parse_where(Some(
                "len IN 100..250 AND conserved_pct >= 20 AND cys <= 2 AND pi BETWEEN 5.0 AND 9.0",
            ))
            .expect("parse 4-tier where")
            .with_page(FilterPageRequest::new_interactive(0, Some(50)));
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
            .with_page(FilterPageRequest::new_interactive(0, Some(50)));
            b.iter(|| {
                let rep = seed_svc
                    .filter_metadata_with_summary(black_box(&tier_exact_spec))
                    .expect("4-tier exact where filter");
                black_box((rep.summary.matched_seq_count, rep.summary.records.len()))
            });
        });

        c.bench_function(
            "pfam_seed_4tier_where_motif_deglyco_biophysics_page50",
            |b| {
                common::ensure_rayon_pool();
                let seed_svc = common::pfam_seed_service_plain();
                let tier_motif_biophys_spec = MetadataFilterSpec::parse_where(Some(
                    "len IN 80..350 AND cys = 0 AND gravy < 0.0 AND mw = 10000..40000 AND ai >= 75.0 AND motif != 'N-x-[ST]'",
                ))
                .expect("parse motif + biophysics where")
                .with_page(FilterPageRequest::new_interactive(0, Some(50)));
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
            .with_page(FilterPageRequest::new_interactive(0, Some(50)));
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
            .with_page(FilterPageRequest::new_interactive(0, Some(50)));
            b.iter(|| {
                let rep = seed_svc
                    .filter_metadata_with_summary(black_box(&factored_or_spec))
                    .expect("factored OR filter");
                black_box((rep.summary.matched_seq_count, rep.summary.records.len()))
            });
        });

        if common::swissprot_p3d_path().exists() {
            c.bench_function("p3d_swissprot_cached_join_filter_pfam_seed", |b| {
                common::ensure_rayon_pool();
                let seed_svc = common::pfam_seed_service_with_3d();
                let has_3d_spec = MetadataFilterSpec::parse_where(Some("has_3d = true"))
                    .expect("has_3d spec")
                    .with_page(FilterPageRequest::summary_only());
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
                        .with_page(FilterPageRequest::new_interactive(0, Some(10)));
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

            c.bench_function("p3d_swissprot_3di_motif_and_hinge_pfam_seed", |b| {
                common::ensure_rayon_pool();
                let seed_svc = common::pfam_seed_service_with_3d();
                let motif_3di_hinge_spec = MetadataFilterSpec::parse_where(Some(
                    "has_3d = true AND plddt >= 85 AND 3di = 'D-P-x(2)-T' AND hinge_residues = 0",
                ))
                .expect("motif_3di + hinge spec")
                .with_page(FilterPageRequest::new_interactive(0, Some(10)));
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
                    .with_page(FilterPageRequest::new_interactive(0, Some(10)));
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
    }

    if common::pfam_rp15_vault_path().exists() {
        c.bench_function("pfam_rp15_motif_scan_cx2c", |b| {
            common::ensure_rayon_pool();
            let rp15_reader = common::pfam_rp15_reader();
            let pattern = PrositePattern::compile("C-x(2)-C").expect("compile PROSITE pattern");
            b.iter(|| {
                let hits = rp15_reader.scan_centroids_prosite(black_box(&pattern), None);
                black_box(hits.len())
            });
        });

        c.bench_function("pfam_rp15_cluster0_msa_a3m", |b| {
            common::ensure_rayon_pool();
            let rp15_reader = common::pfam_rp15_reader();
            b.iter(|| {
                let rows = rp15_reader
                    .reconstruct_cluster_a3m(black_box(cid0), 0, 0)
                    .expect("rp15 reconstruct_cluster_a3m");
                black_box(rows.len())
            });
        });

        c.bench_function("pfam_rp15_kmer_prefilter_only", |b| {
            common::ensure_rayon_pool();
            let rp15_reader = common::pfam_rp15_reader();
            let rp15_q_seq = rp15_reader.decode_sequence(seq0).expect("rp15 decode seq0");
            let scorer = QueryKmerScorer::new(&rp15_q_seq);
            let view = rp15_reader.index_view();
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

        c.bench_function("pfam_rp15_homology_kmer_filtered_dp", |b| {
            common::ensure_rayon_pool();
            let rp15_reader = common::pfam_rp15_reader();
            let rp15_q_seq = rp15_reader.decode_sequence(seq0).expect("rp15 decode seq0");
            b.iter(|| {
                let (cands, hits) = common::search_homologs_kmer_prefiltered(
                    rp15_reader,
                    black_box(&rp15_q_seq),
                    60,
                    128,
                );
                black_box((cands, hits.len()))
            });
        });

        c.bench_function("pfam_rp15_homology_unfiltered_dp", |b| {
            common::ensure_rayon_pool();
            let rp15_reader = common::pfam_rp15_reader();
            let rp15_q_seq = rp15_reader.decode_sequence(seq0).expect("rp15 decode seq0");
            b.iter(|| {
                let hits = rp15_reader.search_homologous_clusters(black_box(&rp15_q_seq), 60, None);
                black_box(hits.len())
            });
        });
    }

    if common::pfam_rp35_vault_path().exists() {
        c.bench_function("pfam_rp35_motif_scan_cx2c", |b| {
            common::ensure_rayon_pool();
            let rp35_reader = common::pfam_rp35_reader();
            let pattern = PrositePattern::compile("C-x(2)-C").expect("compile PROSITE pattern");
            b.iter(|| {
                let hits = rp35_reader.scan_centroids_prosite(black_box(&pattern), None);
                black_box(hits.len())
            });
        });

        c.bench_function("pfam_rp35_cluster0_msa_a3m", |b| {
            common::ensure_rayon_pool();
            let rp35_reader = common::pfam_rp35_reader();
            b.iter(|| {
                let rows = rp35_reader
                    .reconstruct_cluster_a3m(black_box(cid0), 0, 0)
                    .expect("rp35 reconstruct_cluster_a3m");
                black_box(rows.len())
            });
        });

        c.bench_function("pfam_rp35_kmer_prefilter_only", |b| {
            common::ensure_rayon_pool();
            let rp35_reader = common::pfam_rp35_reader();
            let rp35_q_seq = rp35_reader.decode_sequence(seq0).expect("rp35 decode seq0");
            let scorer = QueryKmerScorer::new(&rp35_q_seq);
            let view = rp35_reader.index_view();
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

        c.bench_function("pfam_rp35_homology_kmer_filtered_dp", |b| {
            common::ensure_rayon_pool();
            let rp35_reader = common::pfam_rp35_reader();
            let rp35_q_seq = rp35_reader.decode_sequence(seq0).expect("rp35 decode seq0");
            b.iter(|| {
                let (cands, hits) = common::search_homologs_kmer_prefiltered(
                    rp35_reader,
                    black_box(&rp35_q_seq),
                    60,
                    128,
                );
                black_box((cands, hits.len()))
            });
        });

        c.bench_function("pfam_rp35_homology_unfiltered_dp", |b| {
            common::ensure_rayon_pool();
            let rp35_reader = common::pfam_rp35_reader();
            let rp35_q_seq = rp35_reader.decode_sequence(seq0).expect("rp35 decode seq0");
            b.iter(|| {
                let hits = rp35_reader.search_homologous_clusters(black_box(&rp35_q_seq), 60, None);
                black_box(hits.len())
            });
        });
    }
}

criterion_group!(benches, bench_pfam_single_thread, bench_pfam_multi_thread);
criterion_main!(benches);
