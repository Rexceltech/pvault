#![expect(
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    reason = "Criterion benchmark harness uses synthetic sizes and expect on local test data"
)]

use criterion::{Criterion, criterion_group, criterion_main};
use flate2::read::MultiGzDecoder;
use pvault_3d::nerf::{AnchoredTorsionFrame, dist_sq, synthesize_ideal_backbone};
use pvault_3d::picking::{SpatialContactRadius, find_spatial_contacts_angstroms};
use pvault_3d::ribbon::{
    RibbonColorMode, build_cartoon_ribbon_mesh_with_target,
    recolor_ribbon_mesh_with_target_in_place,
};
use pvault_3d::state3di::extract_3di_sequence;
use pvault_codec::delta_codec::{
    DeltaDecodeContext, decode_record_to_a3m_sliced_with_lut_into,
    decode_record_to_a3m_with_lut_into,
};
use pvault_core::packed::{packed_5bit_byte_len, unpack_residues_5bit};
use pvault_core::search::{
    AlignerScratch, PrositePattern, QueryKmerScorer, align_query_to_centroid_with_threshold,
};
use pvault_core::types::{
    CentroidPos, ClusterId, ClusterMemberRole, ColumnWindow, MemberPos, Residue,
    SecondaryStructure, SeqHash64, SeqId, TopologyMode,
};
use pvault_query::reader::{
    TransitiveClusterHit, VaultConservationExt, VaultEpistasisExt, VaultLookupExt, VaultReader,
    VaultSearchExt, VaultTreeExt,
};
use pvault_query::service::{MetadataFilterSpec, ResidueContactQuery, VaultService};
use pvault_storage::backend::{LocalMmapStorage, VaultStorage};
use pvault_storage::metadata::HeaderPageCodec;
use pvault_storage::p3d::{
    ChainLookupQuery, CrossTableJoinKey, LocalP3dMmapStorage, P3dChainSelector,
    StructureVaultReader,
};
use pvault_storage::runtime::init_rayon_pool;
use pvault_storage::stockholm::parse_stockholm_stream;
use pvault_storage::writer::VaultWriter;
use rayon::prelude::*;
use std::fs::File;
use std::hint::black_box;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

fn workspace_data_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("PVAULT_DATA_DIR") {
        return PathBuf::from(dir);
    }
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root");
    let local_data = root.join("data");
    if local_data.join("pfam_a_seed.pvault").exists() || local_data.join("Pfam-A.seed.gz").exists()
    {
        return local_data;
    }
    if let Some(parent) = root.parent() {
        let parent_data = parent.join("data");
        if parent_data.exists() {
            return parent_data;
        }
    }
    local_data
}

fn read_proc_status_mib(field_prefix: &str) -> f64 {
    let Ok(status) = std::fs::read_to_string("/proc/self/status") else {
        return 0.0;
    };
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix(field_prefix)
            && let Some(kb_str) = rest.split_whitespace().next()
            && let Ok(kb) = kb_str.parse::<u64>()
        {
            return (kb as f64) / 1024.0;
        }
    }
    0.0
}

fn ingest_stockholm_benchmark(label: &str, input: &Path, output: &Path, threads: usize) {
    let t0 = Instant::now();
    let spool_dir = output.parent().unwrap_or_else(|| Path::new("."));
    let mut writer = VaultWriter::new(TopologyMode::Monolithic)
        .with_header_codec(HeaderPageCodec::Lz4)
        .with_spool_dir(spool_dir);

    let file = File::open(input).expect("open stockholm input");
    let reader: Box<dyn BufRead> = Box::new(BufReader::with_capacity(
        256 * 1024,
        MultiGzDecoder::new(BufReader::with_capacity(256 * 1024, file)),
    ));

    let mut total_seqs = 0usize;
    let mut total_residues = 0usize;
    let clusters = parse_stockholm_stream(reader, |cluster| {
        for m in &cluster.members {
            total_seqs += 1;
            total_residues += usize::from(m.seq_len);
        }
        writer.add_cluster(cluster)
    })
    .expect("parse_stockholm_stream");

    let parse_elapsed = t0.elapsed();
    let rss_after_parse = read_proc_status_mib("VmRSS:");
    let t_write = Instant::now();
    writer.finish(output).expect("writer.finish");
    let write_elapsed = t_write.elapsed();
    let total_elapsed = t0.elapsed();
    let peak_rss = read_proc_status_mib("VmHWM:");
    let hot_bytes = std::fs::metadata(output).map_or(0, |m| m.len());
    let pack_bytes = std::fs::metadata(pvault_storage::format::pvpack_companion_path(output))
        .map_or(0, |m| m.len());
    let file_bytes = hot_bytes + pack_bytes;
    let total_bpr = if total_residues > 0 {
        (file_bytes as f64 * 8.0) / (total_residues as f64)
    } else {
        0.0
    };

    println!(
        "\n=== {label} Ingest Report [threads={threads}] ===\n  Clusters:              {clusters}\n  Sequences:             {total_seqs}\n  Residues:              {total_residues}\n  Parse + Delta Extract: {parse_elapsed:.2?} (RSS: {rss_after_parse:.1} MiB)\n  rANS + Index Write:    {write_elapsed:.2?} (Peak RSS: {peak_rss:.1} MiB)\n  Total Time:            {total_elapsed:.2?}\n  Vault Size:            {:.2} MiB ({total_bpr:.2} bits/residue total)",
        (file_bytes as f64) / (1024.0 * 1024.0)
    );
}

fn print_vault_section_report(label: &str, reader: &VaultReader<LocalMmapStorage>) {
    let view = reader.index_view();
    let header = view.header();
    let total_res: u64 = header.total_residues;
    let names = [
        "Section 0 (Header + rANS CDFs)",
        "Section 1 (Cluster Directory) ",
        "Section 2 (Sequence Directory)",
        "Section 3 (Centroid Arena)    ",
        "Section 4 (Metadata + Bitmaps)",
        "Section 5 (Syncmer Index)     ",
        "Section 6 (Biophysics Index)  ",
        "Section 7 (rANS Delta Arena)  ",
    ];
    println!(
        "\n=== {label} Section Breakdown ({} clusters, {} seqs, {} residues) ===",
        header.num_clusters, header.num_seqs, total_res
    );
    for (i, desc) in header.section_descriptors.iter().enumerate() {
        let mb = (desc.byte_len as f64) / (1024.0 * 1024.0);
        let bpr = if total_res > 0 {
            (desc.byte_len as f64 * 8.0) / (total_res as f64)
        } else {
            0.0
        };
        println!(
            "  {}: {:>10} bytes ({:>6.2} MiB, {:>5.2} bits/residue)",
            names[i], desc.byte_len, mb, bpr
        );
    }
}

fn search_homologs_kmer_prefiltered(
    reader: &VaultReader<LocalMmapStorage>,
    query: &[Residue],
    min_pct_id: u8,
    top_k: usize,
) -> (usize, Vec<TransitiveClusterHit>) {
    let scorer = QueryKmerScorer::new(query);
    let view = reader.index_view();
    let clusters = view.clusters();
    let arena = view.centroid_arena();

    // Stage 1: Zero-allocation O(L_C) k-mer prefilter over 5-bit packed centroids
    let mut candidates: Vec<(pvault_core::PrefilterScore, usize)> = clusters
        .par_iter()
        .enumerate()
        .filter_map(|(c_idx, meta)| {
            let len = meta.centroid_len;
            let off = meta.centroid_data_offset as usize;
            let aa_bytes = packed_5bit_byte_len(len as usize);
            let slice = arena.get(off..off + aa_bytes)?;
            let outcome = scorer.evaluate_packed_centroid(slice, len, min_pct_id);
            outcome.is_candidate().then_some((outcome.score(), c_idx))
        })
        .collect();

    if candidates.len() > top_k {
        candidates.select_nth_unstable_by(top_k, |a, b| b.0.cmp(&a.0));
        candidates.truncate(top_k);
    }
    let candidate_count = candidates.len();

    // Stage 2: Two-pass thresholded affine-gap DP alignment on top-K shortlisted candidates
    // using per-task reusable `AlignerScratch` (zero `trace` allocations for rejected candidates).
    let mut hits: Vec<TransitiveClusterHit> = candidates
        .par_iter()
        .map_init(AlignerScratch::new, |scratch, &(_, c_idx)| {
            let meta = &clusters[c_idx];
            let len = meta.centroid_len as usize;
            let off = meta.centroid_data_offset as usize;
            let aa_bytes = packed_5bit_byte_len(len);
            let slice = arena.get(off..off + aa_bytes)?;
            let centroid = unpack_residues_5bit(slice, len)?;
            let aln =
                align_query_to_centroid_with_threshold(query, &centroid, min_pct_id, scratch)?;
            let (query_start, query_end, centroid_start, centroid_end) =
                aln.alignment_span_1based();
            Some(TransitiveClusterHit {
                cluster_id: ClusterId::new(c_idx as u32)?,
                centroid_seq_id: SeqId::new(meta.first_seq_id)?,
                alignment_score: aln.score,
                bit_score: 0.0,
                e_value: 0.0,
                pct_id_to_query: aln.pct_id,
                pct_id_aligned: aln.pct_id_aligned,
                core_pct_id: aln.core_pct_id,
                cov_query: aln.cov_query,
                cov_target: aln.cov_target,
                query_start,
                query_end,
                centroid_start,
                centroid_end,
                centroid_len: meta.centroid_len,
                member_count: meta.member_count,
                cigar: String::new(),
            })
        })
        .flatten()
        .collect();

    hits.sort_unstable_by_key(|b| std::cmp::Reverse(b.alignment_score));
    (candidate_count, hits)
}

fn bench_pfam(c: &mut Criterion) {
    let threads = init_rayon_pool(None);
    let data_dir = workspace_data_dir();
    let seed_gz = data_dir.join("Pfam-A.seed.gz");
    let seed_vault = data_dir.join("pfam_a_seed.pvault");

    let pattern = PrositePattern::compile("C-x(2)-C").expect("compile PROSITE pattern");
    let cid0 = ClusterId::new(0).expect("ClusterId(0)");
    let seq0 = SeqId::new(0).expect("SeqId(0)");

    let skip_ingest = std::env::var("PVAULT_BENCH_SKIP_INGEST").is_ok_and(|v| v == "1");
    let seed_needs_rebuild = !seed_vault.exists()
        || LocalMmapStorage::open(&seed_vault)
            .ok()
            .and_then(|s| VaultReader::open(s).ok())
            .is_none();
    if seed_gz.exists() && (!skip_ingest || seed_needs_rebuild) {
        ingest_stockholm_benchmark("Pfam-A.seed.gz", &seed_gz, &seed_vault, threads);
    }

    if seed_vault.exists()
        && let Ok(seed_reader) = LocalMmapStorage::open(&seed_vault).and_then(VaultReader::open)
    {
        print_vault_section_report("Pfam-A.seed.pvault", &seed_reader);

        let seed_meta = seed_reader.metadata();
        let (sample_acc, _) = seed_meta.get_header(seq0).expect("get_header(0)");

        c.bench_function("pfam_seed_motif_scan_cx2c", |b| {
            b.iter(|| {
                let hits = seed_reader.scan_centroids_prosite(black_box(&pattern), None);
                black_box(hits.len())
            });
        });

        c.bench_function("pfam_seed_cluster0_msa_a3m", |b| {
            b.iter(|| {
                let rows = seed_reader
                    .reconstruct_cluster_a3m(black_box(cid0), 0, 0)
                    .expect("reconstruct_cluster_a3m");
                black_box(rows.len())
            });
        });

        c.bench_function("pfam_seed_metadata_accession_lookup", |b| {
            b.iter(|| {
                let hit = seed_meta.lookup_accession(black_box(&sample_acc));
                black_box(hit)
            });
        });

        c.bench_function("pfam_seed_header_page_decode", |b| {
            b.iter(|| {
                let hdr = seed_meta
                    .get_header(black_box(seq0))
                    .expect("get_header(seq0)");
                black_box(hdr.0.len() + hdr.1.len())
            });
        });

        c.bench_function("pfam_seed_header_page_cold_lz4_decode", |b| {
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

        let seed_q_seq = seed_reader.decode_sequence(seq0).expect("decode seq0");
        let (seed_cand_count, seed_pref_hits) =
            search_homologs_kmer_prefiltered(&seed_reader, &seed_q_seq, 60, 128);
        let seed_unfiltered_hits = seed_reader.search_homologous_clusters(&seed_q_seq, 60, None);
        let seed_total_clusters = seed_reader.index_view().clusters().len();
        println!(
            "  [Seed Prefilter] Shortlisted: {seed_cand_count} / {seed_total_clusters} ({:.2}% pruned), Top hit matches: {}",
            (1.0 - (seed_cand_count as f64 / seed_total_clusters as f64)) * 100.0,
            seed_pref_hits.first().map(|h| h.cluster_id)
                == seed_unfiltered_hits.first().map(|h| h.cluster_id)
        );

        c.bench_function("pfam_seed_kmer_prefilter_only", |b| {
            let scorer = QueryKmerScorer::new(&seed_q_seq);
            let view = seed_reader.index_view();
            let clusters = view.clusters();
            let arena = view.centroid_arena();
            b.iter(|| {
                let count: usize = clusters
                    .par_iter()
                    .filter(|meta| {
                        let len = meta.centroid_len;
                        let off = meta.centroid_data_offset as usize;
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
            b.iter(|| {
                let (cands, hits) =
                    search_homologs_kmer_prefiltered(&seed_reader, black_box(&seed_q_seq), 60, 128);
                black_box((cands, hits.len()))
            });
        });

        c.bench_function("pfam_seed_homology_unfiltered_dp", |b| {
            b.iter(|| {
                let hits = seed_reader.search_homologous_clusters(black_box(&seed_q_seq), 60, None);
                black_box(hits.len())
            });
        });

        // Phylogeny, ASR, and Epistasis benchmarks on largest cluster in Pfam-A.seed
        let (large_cid_idx, large_meta) = seed_reader
            .index_view()
            .clusters()
            .iter()
            .enumerate()
            .max_by_key(|&(_, m)| m.member_count)
            .expect("largest cluster");
        let large_cid = ClusterId::new(large_cid_idx as u32).expect("valid ClusterId");
        let large_profile = seed_reader
            .unpack_centroid_profile(large_cid)
            .expect("unpack_centroid_profile");
        println!(
            "  [Phylogeny & Epistasis Benchmark Cluster] cid={} members={} centroid_len={}",
            large_cid.get(),
            large_meta.member_count,
            large_profile.residues.len()
        );

        let large_extent = large_meta.delta_extent().expect("large_cid delta_extent");
        let large_block_bytes = seed_reader
            .storage()
            .fetch_extent(large_extent)
            .expect("fetch large_cid delta_extent");
        let large_slice_win =
            ColumnWindow::from_raw(CentroidPos(20), 80).expect("valid 80-col window");

        c.bench_function("pfam_seed_large_cluster_a3m_single_thread", |b| {
            let view = seed_reader.index_view();
            let tables = &view.header().global_rans_cdfs;
            let luts = seed_reader.decode_luts();
            let mut a3m_scratch = Vec::with_capacity(large_profile.residues.len() + 32);
            b.iter(|| {
                let mut total_bytes = 0usize;
                for m_idx in 0..large_meta.member_count {
                    let raw_id = large_meta.first_seq_id + m_idx;
                    let sid = SeqId::new(raw_id).expect("valid SeqId");
                    let (entry, role) = view
                        .resolve_cluster_member(large_meta, sid)
                        .expect("resolve member");
                    a3m_scratch.clear();
                    if let ClusterMemberRole::DeltaRecord { .. } = role {
                        let rec = role
                            .slice_from_block(&large_block_bytes)
                            .expect("member slice");
                        let ctx = DeltaDecodeContext {
                            tables,
                            luts,
                            centroid: &large_profile.residues,
                            col_entropy_bins: &large_profile.entropy_bins,
                            pct_id_to_centroid: entry.pct_id_to_centroid,
                        };
                        decode_record_to_a3m_with_lut_into(&ctx, rec, &mut a3m_scratch)
                            .expect("decode a3m");
                    } else {
                        pvault_core::simd::extend_residues_ascii_upper(
                            &mut a3m_scratch,
                            &large_profile.residues,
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
                let view = seed_reader.index_view();
                let tables = &view.header().global_rans_cdfs;
                let luts = seed_reader.decode_luts();
                let mut a3m_scratch = Vec::with_capacity(128);
                b.iter(|| {
                    let mut total_bytes = 0usize;
                    for m_idx in 0..large_meta.member_count {
                        let raw_id = large_meta.first_seq_id + m_idx;
                        let sid = SeqId::new(raw_id).expect("valid SeqId");
                        let (entry, role) = view
                            .resolve_cluster_member(large_meta, sid)
                            .expect("resolve member");
                        a3m_scratch.clear();
                        if let ClusterMemberRole::DeltaRecord { .. } = role {
                            let rec = role
                                .slice_from_block(&large_block_bytes)
                                .expect("member slice");
                            let ctx = DeltaDecodeContext {
                                tables,
                                luts,
                                centroid: &large_profile.residues,
                                col_entropy_bins: &large_profile.entropy_bins,
                                pct_id_to_centroid: entry.pct_id_to_centroid,
                            };
                            decode_record_to_a3m_sliced_with_lut_into(
                                &ctx,
                                rec,
                                large_slice_win,
                                &mut a3m_scratch,
                            )
                            .expect("decode sliced a3m");
                        } else {
                            let rng =
                                large_slice_win.clamp_to_centroid(large_profile.residues.len());
                            pvault_core::simd::extend_residues_ascii_upper(
                                &mut a3m_scratch,
                                &large_profile.residues[rng],
                            );
                        }
                        total_bytes += a3m_scratch.len();
                    }
                    black_box(total_bytes)
                });
            },
        );

        let tree_query = pvault_query::reader::tree::TreeBuildQuery::new(large_cid);
        let phylo_tree = seed_reader
            .compute_cluster_phylogeny(&tree_query)
            .expect("compute_cluster_phylogeny");
        let root_nid = phylo_tree.root.expect("tree root");
        // Pick a deep internal descendant clade (4 hops down from root if available)
        let mut desc_nid = root_nid;
        for _ in 0..4 {
            if let Some(lc) = phylo_tree.nodes[desc_nid.as_usize()].left_child
                && matches!(
                    phylo_tree.nodes[lc.as_usize()].kind,
                    pvault_query::reader::tree::TreeNodeKind::Internal { .. }
                )
            {
                desc_nid = lc;
            }
        }

        c.bench_function("compute_cluster_phylogeny_nj", |b| {
            b.iter(|| {
                let t = seed_reader
                    .compute_cluster_phylogeny(black_box(&tree_query))
                    .expect("compute_cluster_phylogeny");
                black_box(t.nodes.len())
            });
        });

        c.bench_function("asr_reconstruct_root_blosum62", |b| {
            b.iter(|| {
                let asr = phylo_tree
                    .reconstruct_ancestral_node(
                        black_box(root_nid),
                        black_box(
                            pvault_query::reader::tree::AsrSubstitutionModel::Blosum62Empirical,
                        ),
                    )
                    .expect("reconstruct_ancestral_node root");
                black_box(asr.mean_posterior_prob)
            });
        });

        c.bench_function("asr_reconstruct_descendant_blosum62", |b| {
            b.iter(|| {
                let asr = phylo_tree
                    .reconstruct_ancestral_node(
                        black_box(desc_nid),
                        black_box(
                            pvault_query::reader::tree::AsrSubstitutionModel::Blosum62Empirical,
                        ),
                    )
                    .expect("reconstruct_ancestral_node descendant");
                black_box(asr.mean_posterior_prob)
            });
        });

        let clade_prof = seed_reader
            .compute_filtered_column_profile(large_cid, None)
            .expect("compute_filtered_column_profile");
        let mut mutated_construct = large_profile.residues.clone();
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
        // Also create an unaligned construct (insert 1 residue at N-term so evaluate_construct_fitness runs align_query_to_centroid)
        let mut unaligned_construct = vec![Residue::M];
        unaligned_construct.extend_from_slice(&mutated_construct);

        c.bench_function("epistasis_evaluate_construct_fitness_16mut", |b| {
            b.iter(|| {
                let fit = seed_reader
                    .evaluate_construct_fitness(
                        black_box(large_cid),
                        black_box(&clade_prof),
                        black_box(&unaligned_construct),
                    )
                    .expect("evaluate_construct_fitness");
                black_box(fit.delta_e_total)
            });
        });

        let q_to_c = pvault_core::search::align_query_to_centroid(
            &unaligned_construct,
            &large_profile.residues,
        )
        .query_to_centroid;
        let second_seq_id = SeqId::new(large_meta.first_seq_id + 1).expect("second seq_id");
        let second_seq = seed_reader
            .decode_sequence(second_seq_id)
            .expect("decode second_seq");
        let c_to_m =
            pvault_core::search::align_query_to_centroid(&large_profile.residues, &second_seq)
                .query_to_centroid;

        c.bench_function("compose_delta_single_member", |b| {
            b.iter(|| {
                let d = pvault_core::delta::compose_delta(
                    black_box(&unaligned_construct),
                    black_box(&large_profile.residues),
                    black_box(&q_to_c),
                    black_box(&c_to_m),
                )
                .expect("compose_delta");
                black_box(d.ops.len())
            });
        });

        let mut all_cands = roaring::RoaringBitmap::new();
        all_cands.insert_range(
            large_meta.first_seq_id..(large_meta.first_seq_id + large_meta.member_count),
        );
        let col1 = large_profile.residues[0].to_char();
        let col5 = large_profile.residues[4.min(large_profile.residues.len() - 1)].to_char();
        let rule_spec = format!("1{col1}, 5{col5}");
        let active_rules =
            pvault_query::reader::lookup::ColumnConstraint::parse_rule_list(&rule_spec)
                .expect("parse_rule_list");

        c.bench_function("filter_cluster_by_column_constraints", |b| {
            b.iter(|| {
                let bm = seed_reader
                    .filter_cluster_by_column_constraints(
                        black_box(large_cid),
                        black_box(&all_cands),
                        black_box(&active_rules),
                    )
                    .expect("filter_cluster_by_column_constraints");
                black_box(bm.len())
            });
        });

        // RM-42 Boolean Set Algebra (`AND`, `OR`, `NOT`, and `exclude_clusters_of_bitmap`) benchmarks on Pfam-A.seed
        let seed_arc = Arc::new(seed_reader);
        let seed_svc_plain = VaultService::new(Arc::clone(&seed_arc));
        let seed_base_bm = seed_arc
            .metadata()
            .bitmap_for_length_bucket(pvault_core::types::LengthBucket::ALL[1])
            .clone();
        let mut seed_excl_bm = roaring::RoaringBitmap::new();
        for s in seed_base_bm.iter().step_by(4) {
            seed_excl_bm.insert(s);
        }
        let seed_union_bm = seed_arc
            .metadata()
            .bitmap_for_length_bucket(pvault_core::types::LengthBucket::ALL[0])
            .clone();
        let mut seed_cluster_hits = roaring::RoaringBitmap::new();
        for c_meta in seed_arc.index_view().clusters().iter().step_by(24) {
            seed_cluster_hits.insert(c_meta.first_seq_id);
        }

        let bool_expr = pvault_query::dsl::FilterExpr::Or(vec![
            pvault_query::dsl::FilterExpr::And(vec![
                pvault_query::dsl::FilterExpr::Bitmap(seed_base_bm.clone()),
                pvault_query::dsl::FilterExpr::Not(Box::new(
                    pvault_query::dsl::FilterExpr::Bitmap(seed_excl_bm.clone()),
                )),
            ]),
            pvault_query::dsl::FilterExpr::Bitmap(seed_union_bm.clone()),
        ]);
        let bool_spec = MetadataFilterSpec::new(bool_expr)
            .with_page(pvault_query::dsl::FilterPageRequest::summary_only());

        c.bench_function("pfam_seed_rm42_boolean_and_or_not_filter", |b| {
            b.iter(|| {
                let rep = seed_svc_plain
                    .filter_metadata_with_summary(black_box(&bool_spec))
                    .expect("rm42 boolean and/or/not filter");
                black_box(rep.summary.matched_seq_count)
            });
        });

        let tier_where_spec = MetadataFilterSpec::parse_where(
            Some("len IN 100..250 AND conserved_pct >= 20 AND cys <= 2 AND pi BETWEEN 5.0 AND 9.0"),
            pvault_query::dsl::BiophysicsEvalMode::CentroidFast,
        )
        .expect("parse 4-tier where")
        .with_page(pvault_query::dsl::FilterPageRequest::new_interactive(
            0,
            Some(50),
        ));

        c.bench_function("pfam_seed_4tier_where_centroid_biophysics_page50", |b| {
            b.iter(|| {
                let rep = seed_svc_plain
                    .filter_metadata_with_summary(black_box(&tier_where_spec))
                    .expect("4-tier where filter");
                black_box((rep.summary.matched_seq_count, rep.summary.records.len()))
            });
        });

        let tier_exact_spec = MetadataFilterSpec::parse_where(
            Some("len IN 100..120 AND conserved_pct >= 60 AND pct_id >= 90 AND cys <= 2 AND pi BETWEEN 5.0 AND 9.0"),
            pvault_query::dsl::BiophysicsEvalMode::ExactMember,
        )
        .expect("parse 4-tier exact where")
        .with_page(pvault_query::dsl::FilterPageRequest::new_interactive(
            0,
            Some(50),
        ));

        c.bench_function("pfam_seed_4tier_where_exact_biophysics_page50", |b| {
            b.iter(|| {
                let rep = seed_svc_plain
                    .filter_metadata_with_summary(black_box(&tier_exact_spec))
                    .expect("4-tier exact where filter");
                black_box((rep.summary.matched_seq_count, rep.summary.records.len()))
            });
        });

        let tier_motif_biophys_spec = MetadataFilterSpec::parse_where(
            Some("len IN 80..350 AND cys = 0 AND gravy < 0.0 AND mw = 10000..40000 AND ai >= 75.0 AND motif != 'N-x-[ST]'"),
            pvault_query::dsl::BiophysicsEvalMode::CentroidFast,
        )
        .expect("parse motif + biophysics where")
        .with_page(pvault_query::dsl::FilterPageRequest::new_interactive(
            0,
            Some(50),
        ));

        c.bench_function(
            "pfam_seed_4tier_where_motif_deglyco_biophysics_page50",
            |b| {
                b.iter(|| {
                    let rep = seed_svc_plain
                        .filter_metadata_with_summary(black_box(&tier_motif_biophys_spec))
                        .expect("4-tier motif + biophysics where filter");
                    black_box((rep.summary.matched_seq_count, rep.summary.records.len()))
                });
            },
        );

        let contradiction_spec = MetadataFilterSpec::parse_where(
            Some("len >= 300 AND len <= 200 AND motif = 'C-x(2,4)-C-x(12)-H-x(3,5)-H' AND pi BETWEEN 5.5 AND 8.5"),
            pvault_query::dsl::BiophysicsEvalMode::ExactMember,
        )
        .expect("parse contradiction where")
        .with_page(pvault_query::dsl::FilterPageRequest::new_interactive(
            0,
            Some(50),
        ));

        c.bench_function("pfam_seed_optimizer_contradiction_short_circuit", |b| {
            b.iter(|| {
                let rep = seed_svc_plain
                    .filter_metadata_with_summary(black_box(&contradiction_spec))
                    .expect("contradiction short-circuit");
                black_box(rep.summary.matched_seq_count)
            });
        });

        let factored_or_spec = MetadataFilterSpec::parse_where(
            Some("(len IN 100..200 AND cys = 0 AND motif = 'G-x(2)-G-x-G-K-[ST]') OR (len IN 100..200 AND cys = 0 AND pi BETWEEN 6.0 AND 7.5)"),
            pvault_query::dsl::BiophysicsEvalMode::CentroidFast,
        )
        .expect("parse factored OR where")
        .with_page(pvault_query::dsl::FilterPageRequest::new_interactive(
            0,
            Some(50),
        ));

        c.bench_function("pfam_seed_or_common_conjunct_factoring_page50", |b| {
            b.iter(|| {
                let rep = seed_svc_plain
                    .filter_metadata_with_summary(black_box(&factored_or_spec))
                    .expect("factored OR filter");
                black_box((rep.summary.matched_seq_count, rep.summary.records.len()))
            });
        });

        c.bench_function("pfam_seed_rm42_exclude_clusters_of_bitmap", |b| {
            b.iter(|| {
                let mut target = seed_base_bm.clone();
                seed_svc_plain
                    .remove_clusters_containing(&mut target, black_box(&seed_cluster_hits));
                black_box(target.len())
            });
        });
    }

    // 3D NeRF Forward Kinematics benchmark (250-residue protein chain)
    let nerf_seq: Vec<Residue> = (0..250).map(|i| Residue::ALL[i % 20]).collect();
    let nerf_angles: Vec<(f32, f32, f32)> = (0..250)
        .map(|i| {
            let phi = -1.05 + (i as f32 * 0.01).sin() * 0.15;
            let psi = -0.78 + (i as f32 * 0.01).cos() * 0.15;
            (phi, psi, std::f32::consts::PI)
        })
        .collect();
    let ideal_atoms = synthesize_ideal_backbone(&nerf_seq, &nerf_angles);
    let nerf_frame = AnchoredTorsionFrame::from_cartesian(&nerf_seq, &ideal_atoms, None)
        .expect("from_cartesian");

    c.bench_function("nerf_reconstruct_250aa", |b| {
        b.iter(|| {
            let atoms = nerf_frame
                .reconstruct_full(black_box(&nerf_seq))
                .expect("reconstruct_full");
            black_box(atoms.len())
        });
    });

    let rp15_gz = data_dir.join("Pfam-A.rp15.gz");
    let rp15_vault = data_dir.join("pfam_a_rp15.pvault");
    let run_rp15_ingest = std::env::var("PVAULT_BENCH_RP15_INGEST").is_ok_and(|v| v == "1");
    if run_rp15_ingest && rp15_gz.exists() {
        ingest_stockholm_benchmark("Pfam-A.rp15.gz", &rp15_gz, &rp15_vault, threads);
    }

    if rp15_vault.exists() {
        if let Ok(rp15_reader) = LocalMmapStorage::open(&rp15_vault).and_then(VaultReader::open) {
            print_vault_section_report("Pfam-A.rp15.pvault", &rp15_reader);

            let rp15_meta = rp15_reader.metadata();
            let (rp15_acc, _) = rp15_meta.get_header(seq0).expect("rp15 get_header(0)");

            c.bench_function("pfam_rp15_motif_scan_cx2c", |b| {
                b.iter(|| {
                    let hits = rp15_reader.scan_centroids_prosite(black_box(&pattern), None);
                    black_box(hits.len())
                });
            });

            c.bench_function("pfam_rp15_cluster0_msa_a3m", |b| {
                b.iter(|| {
                    let rows = rp15_reader
                        .reconstruct_cluster_a3m(black_box(cid0), 0, 0)
                        .expect("rp15 reconstruct_cluster_a3m");
                    black_box(rows.len())
                });
            });

            c.bench_function("pfam_rp15_metadata_accession_lookup", |b| {
                b.iter(|| {
                    let hit = rp15_meta.lookup_accession(black_box(&rp15_acc));
                    black_box(hit)
                });
            });

            let rp15_q_seq = rp15_reader.decode_sequence(seq0).expect("rp15 decode seq0");
            let (rp15_cand_count, rp15_pref_hits) =
                search_homologs_kmer_prefiltered(&rp15_reader, &rp15_q_seq, 60, 128);
            let rp15_unfiltered_hits =
                rp15_reader.search_homologous_clusters(&rp15_q_seq, 60, None);
            let rp15_total_clusters = rp15_reader.index_view().clusters().len();
            println!(
                "  [RP15 Prefilter] Shortlisted: {rp15_cand_count} / {rp15_total_clusters} ({:.2}% pruned), Top hit matches: {}",
                (1.0 - (rp15_cand_count as f64 / rp15_total_clusters as f64)) * 100.0,
                rp15_pref_hits.first().map(|h| h.cluster_id)
                    == rp15_unfiltered_hits.first().map(|h| h.cluster_id)
            );

            c.bench_function("pfam_rp15_kmer_prefilter_only", |b| {
                let scorer = QueryKmerScorer::new(&rp15_q_seq);
                let view = rp15_reader.index_view();
                let clusters = view.clusters();
                let arena = view.centroid_arena();
                b.iter(|| {
                    let count: usize = clusters
                        .par_iter()
                        .filter(|meta| {
                            let len = meta.centroid_len;
                            let off = meta.centroid_data_offset as usize;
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
                b.iter(|| {
                    let (cands, hits) = search_homologs_kmer_prefiltered(
                        &rp15_reader,
                        black_box(&rp15_q_seq),
                        60,
                        128,
                    );
                    black_box((cands, hits.len()))
                });
            });

            c.bench_function("pfam_rp15_homology_unfiltered_dp", |b| {
                b.iter(|| {
                    let hits =
                        rp15_reader.search_homologous_clusters(black_box(&rp15_q_seq), 60, None);
                    black_box(hits.len())
                });
            });
        } else {
            eprintln!("Skipping pfam_a_rp15.pvault: re-ingest with PVAULT_BENCH_RP15_INGEST=1");
        }
    }

    let rp35_vault = data_dir.join("pfam_a_rp35.pvault");
    if rp35_vault.exists() {
        if let Ok(rp35_reader) = LocalMmapStorage::open(&rp35_vault).and_then(VaultReader::open) {
            print_vault_section_report("Pfam-A.rp35.pvault", &rp35_reader);

            let rp35_meta = rp35_reader.metadata();
            let (rp35_acc, _) = rp35_meta.get_header(seq0).expect("rp35 get_header(0)");

            c.bench_function("pfam_rp35_motif_scan_cx2c", |b| {
                b.iter(|| {
                    let hits = rp35_reader.scan_centroids_prosite(black_box(&pattern), None);
                    black_box(hits.len())
                });
            });

            c.bench_function("pfam_rp35_cluster0_msa_a3m", |b| {
                b.iter(|| {
                    let rows = rp35_reader
                        .reconstruct_cluster_a3m(black_box(cid0), 0, 0)
                        .expect("rp35 reconstruct_cluster_a3m");
                    black_box(rows.len())
                });
            });

            c.bench_function("pfam_rp35_metadata_accession_lookup", |b| {
                b.iter(|| {
                    let hit = rp35_meta.lookup_accession(black_box(&rp35_acc));
                    black_box(hit)
                });
            });

            let rp35_q_seq = rp35_reader.decode_sequence(seq0).expect("rp35 decode seq0");
            let (rp35_cand_count, rp35_pref_hits) =
                search_homologs_kmer_prefiltered(&rp35_reader, &rp35_q_seq, 60, 128);
            let rp35_unfiltered_hits =
                rp35_reader.search_homologous_clusters(&rp35_q_seq, 60, None);
            let rp35_total_clusters = rp35_reader.index_view().clusters().len();
            println!(
                "  [RP35 Prefilter] Shortlisted: {rp35_cand_count} / {rp35_total_clusters} ({:.2}% pruned), Top hit matches: {}",
                (1.0 - (rp35_cand_count as f64 / rp35_total_clusters as f64)) * 100.0,
                rp35_pref_hits.first().map(|h| h.cluster_id)
                    == rp35_unfiltered_hits.first().map(|h| h.cluster_id)
            );

            c.bench_function("pfam_rp35_kmer_prefilter_only", |b| {
                let scorer = QueryKmerScorer::new(&rp35_q_seq);
                let view = rp35_reader.index_view();
                let clusters = view.clusters();
                let arena = view.centroid_arena();
                b.iter(|| {
                    let count: usize = clusters
                        .par_iter()
                        .filter(|meta| {
                            let len = meta.centroid_len;
                            let off = meta.centroid_data_offset as usize;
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
                b.iter(|| {
                    let (cands, hits) = search_homologs_kmer_prefiltered(
                        &rp35_reader,
                        black_box(&rp35_q_seq),
                        60,
                        128,
                    );
                    black_box((cands, hits.len()))
                });
            });

            c.bench_function("pfam_rp35_homology_unfiltered_dp", |b| {
                b.iter(|| {
                    let hits =
                        rp35_reader.search_homologous_clusters(black_box(&rp35_q_seq), 60, None);
                    black_box(hits.len())
                });
            });
        } else {
            eprintln!("Skipping pfam_a_rp35.pvault: requires re-ingestion for current layout");
        }
    }

    let uniref30_vault = std::env::var("PVAULT_BENCH_UNIREF30_PATH")
        .map_or_else(|_| data_dir.join("uniref30_2302.pvault"), PathBuf::from);
    if uniref30_vault.exists()
        && let Ok(u30_reader) = LocalMmapStorage::open(&uniref30_vault).and_then(VaultReader::open)
    {
        let u30_reader = Arc::new(u30_reader);
        print_vault_section_report("uniref30_2302.pvault", &u30_reader);

        let t_meta = Instant::now();
        let u30_meta = u30_reader.metadata();
        println!("  [UniRef30 MetadataIndex::open] {:.2?}", t_meta.elapsed());

        let u30_acc = "UniRef100_A0A952HFR0";
        let view = u30_reader.index_view();
        let clusters = view.clusters();

        // Find representative clusters matching seed (~151 members), rp15 (~1984 members), and rp35 (~6051 members)
        let cid_150 = clusters
            .iter()
            .position(|c| (145..=160).contains(&c.member_count))
            .and_then(|i| ClusterId::new(i as u32))
            .unwrap_or(cid0);
        let cid_2000 = clusters
            .iter()
            .position(|c| (1900..=2100).contains(&c.member_count))
            .and_then(|i| ClusterId::new(i as u32))
            .unwrap_or(cid0);
        let cid_6000 = clusters
            .iter()
            .position(|c| c.member_count >= 5500)
            .and_then(|i| ClusterId::new(i as u32))
            .unwrap_or(cid0);
        println!(
            "  [UniRef30 Sample Clusters] cid_150={} ({} members), cid_2000={} ({} members), cid_6000={} ({} members)",
            cid_150.get(),
            clusters[cid_150.get() as usize].member_count,
            cid_2000.get(),
            clusters[cid_2000.get() as usize].member_count,
            cid_6000.get(),
            clusters[cid_6000.get() as usize].member_count,
        );

        c.bench_function("uniref30_metadata_accession_lookup", |b| {
            b.iter(|| {
                let hit = u30_meta.lookup_accession(black_box(u30_acc));
                black_box(hit)
            });
        });

        c.bench_function("uniref30_metadata_prefix_lookup_top10", |b| {
            let lim = std::num::NonZeroU32::new(10).expect("non-zero");
            b.iter(|| {
                let hits = u30_meta.scan_accession_prefix(black_box("UniRef100_A0A952"), lim);
                black_box(hits.len())
            });
        });

        c.bench_function("uniref30_description_page_decode", |b| {
            b.iter(|| {
                let desc = u30_meta
                    .get_description(black_box(seq0))
                    .expect("get_description(seq0)");
                black_box(desc.len())
            });
        });

        c.bench_function("uniref30_seq_tax_u32_o1_rank_lookup", |b| {
            b.iter(|| {
                let tid = u30_meta.seq_tax_id(black_box(seq0)).expect("seq_tax_id");
                let label = u30_meta.taxon_display_label(tid);
                black_box((tid.get(), label.len()))
            });
        });

        // RM-42 Boolean Set Algebra & Cluster-Level Novelty Exclusion across 345.24M sequences in uniref30_2302
        let u30_lb1 = u30_meta
            .bitmap_for_length_bucket(pvault_core::types::LengthBucket::ALL[1])
            .clone();
        let u30_lb2 = u30_meta
            .bitmap_for_length_bucket(pvault_core::types::LengthBucket::ALL[2])
            .clone();
        let u30_lb0 = u30_meta
            .bitmap_for_length_bucket(pvault_core::types::LengthBucket::ALL[0])
            .clone();
        let mut u30_cluster_seeds = roaring::RoaringBitmap::new();
        for c_meta in clusters.iter().step_by(36_294) {
            u30_cluster_seeds.insert(c_meta.first_seq_id);
        }

        c.bench_function("uniref30_rm42_boolean_algebra_345m", |b| {
            b.iter(|| {
                let mut bm = black_box(&u30_lb1) - black_box(&u30_lb2);
                u30_reader.remove_clusters_containing(&mut bm, black_box(&u30_cluster_seeds));
                bm |= black_box(&u30_lb0);
                black_box(bm.len())
            });
        });

        c.bench_function("uniref30_single_seq_rans_decode", |b| {
            let member_seq = SeqId::new(clusters[cid_150.get() as usize].first_seq_id + 1)
                .expect("member SeqId");
            b.iter(|| {
                let seq = u30_reader
                    .decode_sequence(black_box(member_seq))
                    .expect("decode_sequence");
                black_box(seq.len())
            });
        });

        c.bench_function("uniref30_cluster_150_msa_a3m", |b| {
            b.iter(|| {
                let rows = u30_reader
                    .reconstruct_cluster_a3m(black_box(cid_150), 0, 0)
                    .expect("reconstruct_cluster_a3m 150");
                black_box(rows.len())
            });
        });

        c.bench_function("uniref30_cluster_2000_msa_a3m", |b| {
            b.iter(|| {
                let rows = u30_reader
                    .reconstruct_cluster_a3m(black_box(cid_2000), 0, 0)
                    .expect("reconstruct_cluster_a3m 2000");
                black_box(rows.len())
            });
        });

        c.bench_function("uniref30_cluster_6000_msa_a3m", |b| {
            b.iter(|| {
                let rows = u30_reader
                    .reconstruct_cluster_a3m(black_box(cid_6000), 0, 0)
                    .expect("reconstruct_cluster_a3m 6000");
                black_box(rows.len())
            });
        });

        let u30_q_seq = u30_reader.decode_sequence(seq0).expect("u30 decode seq0");
        // Warm page cache across Section 3 CentroidArena before timing warm in-memory scan
        let _ = u30_reader.scan_centroids_prosite(black_box(&pattern), None);
        let t_prosite = Instant::now();
        let prosite_hits = u30_reader.scan_centroids_prosite(black_box(&pattern), None);
        println!(
            "  [UniRef30 Full 36.29M-Centroid PROSITE Scan (C-x(2)-C)] {:.2?} ({} matching sequences)",
            t_prosite.elapsed(),
            prosite_hits.len()
        );

        let anchored_pattern = PrositePattern::compile("G-K-S-T-L-L-K-L-I-M")
            .expect("compile anchored PROSITE pattern");
        let _ = u30_reader.scan_centroids_prosite(black_box(&anchored_pattern), None);
        let t_anchored = Instant::now();
        let anchored_hits = u30_reader.scan_centroids_prosite(black_box(&anchored_pattern), None);
        println!(
            "  [UniRef30 Syncmer-Anchored PROSITE Scan (G-K-S-T-L-L-K-L-I-M, anchors={})] {:.2?} ({} matching sequences)",
            anchored_pattern.strict_syncmer_anchors().len(),
            t_anchored.elapsed(),
            anchored_hits.len()
        );

        let t_hom = Instant::now();
        let u30_hom_hits = u30_reader.search_homologous_clusters(black_box(&u30_q_seq), 60, None);
        println!(
            "  [UniRef30 Full 36.29M-Centroid Two-Stage Homology Search] {:.2?} ({} homologous clusters)",
            t_hom.elapsed(),
            u30_hom_hits.len()
        );

        let u30_svc_plain = VaultService::new(Arc::clone(&u30_reader));
        let u30_biophys_spec = MetadataFilterSpec::parse_where(
            Some("cys = 0 AND gravy < 0.0 AND pi = 5.5..7.5 AND seq_entropy >= 3.0"),
            pvault_query::dsl::BiophysicsEvalMode::CentroidFast,
        )
        .expect("u30_biophys_spec")
        .with_page(pvault_query::dsl::FilterPageRequest::new_interactive(
            0,
            Some(50),
        ));
        let _ = u30_svc_plain
            .evaluate_filter_expr(
                &u30_biophys_spec.expr,
                pvault_query::dsl::BiophysicsEvalMode::CentroidFast,
            )
            .expect("warm u30 evaluate_filter_expr biophysics");
        let t_eval = Instant::now();
        let bm = u30_svc_plain
            .evaluate_filter_expr(
                &u30_biophys_spec.expr,
                pvault_query::dsl::BiophysicsEvalMode::CentroidFast,
            )
            .expect("u30 evaluate_filter_expr biophysics");
        println!(
            "  [UniRef30 Full 36.29M-Centroid 4-Predicate Biophysics Eval Only (cys=0 & gravy<0 & pi=5.5..7.5 & entropy>=3.0)] {:.2?} ({} matching sequences)",
            t_eval.elapsed(),
            bm.len()
        );
        let t_u30_biophys = Instant::now();
        let u30_bio_rep = u30_svc_plain
            .filter_metadata_with_summary(&u30_biophys_spec)
            .expect("u30 filter_metadata_with_summary biophysics");
        println!(
            "  [UniRef30 Full 36.29M-Centroid 4-Predicate Biophysics + Summary (cys=0 & gravy<0 & pi=5.5..7.5 & entropy>=3.0)] {:.2?} ({} matched sequences, {} clusters)",
            t_u30_biophys.elapsed(),
            u30_bio_rep.summary.matched_seq_count,
            u30_bio_rep.summary.matched_cluster_count
        );

        let mut u30_bio_group = c.benchmark_group("uniref30_where_centroid_biophysics_345m");
        u30_bio_group.sample_size(10);
        u30_bio_group.bench_function("eval_only", |b| {
            b.iter(|| {
                let hits = u30_svc_plain
                    .evaluate_filter_expr(
                        black_box(&u30_biophys_spec.expr),
                        pvault_query::dsl::BiophysicsEvalMode::CentroidFast,
                    )
                    .expect("u30 evaluate_filter_expr biophysics");
                black_box(hits.len())
            });
        });
        u30_bio_group.bench_function("page50_with_summary", |b| {
            b.iter(|| {
                let rep = u30_svc_plain
                    .filter_metadata_with_summary(black_box(&u30_biophys_spec))
                    .expect("u30 filter_metadata_with_summary biophysics");
                black_box((rep.summary.matched_seq_count, rep.summary.records.len()))
            });
        });
        u30_bio_group.finish();

        let u30_exact_spec = MetadataFilterSpec::parse_where(
            Some("cys = 0 AND gravy < 0.0 AND pi = 5.5..7.5 AND seq_entropy >= 3.0"),
            pvault_query::dsl::BiophysicsEvalMode::ExactMember,
        )
        .expect("u30_exact_spec")
        .with_page(pvault_query::dsl::FilterPageRequest::new_interactive(
            0,
            Some(50),
        ));
        let _ = u30_svc_plain
            .evaluate_filter_expr(
                &u30_exact_spec.expr,
                pvault_query::dsl::BiophysicsEvalMode::ExactMember,
            )
            .expect("warm u30 ExactMember evaluate_filter_expr");
        let t_exact_eval = Instant::now();
        let exact_bm = u30_svc_plain
            .evaluate_filter_expr(
                &u30_exact_spec.expr,
                pvault_query::dsl::BiophysicsEvalMode::ExactMember,
            )
            .expect("u30 ExactMember evaluate_filter_expr");
        println!(
            "  [UniRef30 Full 345.24M-Member Exact Biophysics Zone+Member Eval Only (cys=0 & gravy<0 & pi=5.5..7.5 & entropy>=3.0)] {:.2?} ({} matching sequences)",
            t_exact_eval.elapsed(),
            exact_bm.len()
        );
        let t_exact_full = Instant::now();
        let u30_exact_rep = u30_svc_plain
            .filter_metadata_with_summary(&u30_exact_spec)
            .expect("u30 ExactMember filter_metadata_with_summary");
        println!(
            "  [UniRef30 Full 345.24M-Member Exact Biophysics Zone+Member + Summary (cys=0 & gravy<0 & pi=5.5..7.5 & entropy>=3.0)] {:.2?} ({} matched sequences, {} clusters)",
            t_exact_full.elapsed(),
            u30_exact_rep.summary.matched_seq_count,
            u30_exact_rep.summary.matched_cluster_count
        );

        let u30_new4_spec = MetadataFilterSpec::parse_where(
            Some("pro >= 1 AND a280 = 0.8..2.5 AND fcr = 0.15..0.35 AND max_hydro_19 <= 1.6"),
            pvault_query::dsl::BiophysicsEvalMode::ExactMember,
        )
        .expect("u30_new4_spec")
        .with_page(pvault_query::dsl::FilterPageRequest::new_interactive(
            0,
            Some(50),
        ));
        let t_new4_eval = Instant::now();
        let new4_bm = u30_svc_plain
            .evaluate_filter_expr(
                &u30_new4_spec.expr,
                pvault_query::dsl::BiophysicsEvalMode::ExactMember,
            )
            .expect("u30 ExactMember new4 evaluate_filter_expr");
        println!(
            "  [UniRef30 Full 345.24M-Member New 4 Biophysics Eval Only (pro>=1 & a280=0.8..2.5 & fcr=0.15..0.35 & max_hydro_19<=1.6)] {:.2?} ({} matching sequences)",
            t_new4_eval.elapsed(),
            new4_bm.len()
        );
        let t_new4_full = Instant::now();
        let u30_new4_rep = u30_svc_plain
            .filter_metadata_with_summary(&u30_new4_spec)
            .expect("u30 ExactMember new4 filter_metadata_with_summary");
        println!(
            "  [UniRef30 Full 345.24M-Member New 4 Biophysics + Summary] {:.2?} ({} matched sequences, {} clusters)",
            t_new4_full.elapsed(),
            u30_new4_rep.summary.matched_seq_count,
            u30_new4_rep.summary.matched_cluster_count
        );
    }

    let swissprot_p3d = std::env::var("PVAULT_BENCH_P3D_PATH")
        .map_or_else(|_| data_dir.join("afdb_swissprot.p3d"), PathBuf::from);
    if swissprot_p3d.exists() {
        let t_open = Instant::now();
        if let Ok(p3d_reader) =
            LocalP3dMmapStorage::open(&swissprot_p3d).and_then(StructureVaultReader::open)
        {
            println!(
                "  [afdb_swissprot.p3d StructureVaultReader::open ({} chains)] {:.2?}",
                p3d_reader.index_view().header().num_chains,
                t_open.elapsed()
            );

            let p3d_arc = Arc::new(p3d_reader);
            // Human TP53 (P04637 / P53_HUMAN, 393 aa)
            let p53_chains = p3d_arc.resolve_join(CrossTableJoinKey::ByAccession("P04637"));
            let p53_cid = p53_chains
                .first()
                .copied()
                .expect("P04637 chain_id in afdb_swissprot.p3d");
            let p53_residues = p3d_arc
                .unpack_chain_residues(p53_cid)
                .expect("unpack_chain_residues");
            let p53_hash = SeqHash64::compute(&p53_residues);
            let p53_resolved = p3d_arc.load_chain(p53_cid).expect("load_chain");
            let p53_ens = p53_resolved.ensemble;

            c.bench_function("p3d_swissprot_lookup_primary_accession", |b| {
                b.iter(|| {
                    let hits =
                        p3d_arc.resolve_join(CrossTableJoinKey::ByAccession(black_box("P04637")));
                    black_box(hits.len())
                });
            });

            c.bench_function("p3d_swissprot_lookup_secondary_entry_code", |b| {
                b.iter(|| {
                    let hits = p3d_arc
                        .resolve_join(CrossTableJoinKey::ByAccession(black_box("P53_HUMAN")));
                    black_box(hits.len())
                });
            });

            c.bench_function("p3d_swissprot_lookup_seq_hash64", |b| {
                b.iter(|| {
                    let hits =
                        p3d_arc.resolve_join(CrossTableJoinKey::BySeqHash(black_box(p53_hash)));
                    black_box(hits.len())
                });
            });

            c.bench_function("p3d_swissprot_decode_packed_residues_393aa", |b| {
                b.iter(|| {
                    let res = p3d_arc
                        .unpack_chain_residues(black_box(p53_cid))
                        .expect("unpack_chain_residues");
                    black_box(res.len())
                });
            });

            c.bench_function("p3d_swissprot_decode_state3di_393aa", |b| {
                b.iter(|| {
                    let s3di = p3d_arc
                        .unpack_chain_3di(black_box(p53_cid))
                        .expect("unpack_chain_3di");
                    black_box(s3di.len())
                });
            });

            c.bench_function("p3d_swissprot_local_nerf_pair_distance", |b| {
                b.iter(|| {
                    let seg1 = p53_ens
                        .state0
                        .reconstruct_segment(black_box(&p53_residues), 45..46)
                        .expect("seg1");
                    let seg2 = p53_ens
                        .state0
                        .reconstruct_segment(black_box(&p53_residues), 280..281)
                        .expect("seg2");
                    let d = dist_sq(seg1[0].ca, seg2[0].ca).sqrt();
                    black_box(d)
                });
            });

            c.bench_function("p3d_swissprot_full_nerf_reconstruct_393aa", |b| {
                b.iter(|| {
                    let atoms = p53_ens
                        .state0
                        .reconstruct_full(black_box(&p53_residues))
                        .expect("reconstruct_full");
                    black_box(atoms.len())
                });
            });

            let p53_atoms = p53_ens
                .state0
                .reconstruct_full(&p53_residues)
                .expect("reconstruct_full p53");
            let p53_ss: Vec<SecondaryStructure> = p53_ens
                .state0
                .torsions
                .iter()
                .map(pvault_3d::nerf::QuantizedResidueTorsion::secondary_structure)
                .collect();
            let p53_violated = vec![CentroidPos(45), CentroidPos(175), CentroidPos(248)];
            let p53_target_ascii: Vec<u8> =
                p53_residues.iter().map(|r| r.to_ascii_upper()).collect();

            c.bench_function("p3d_swissprot_extract_3di_393aa", |b| {
                b.iter(|| {
                    let s3di = extract_3di_sequence(black_box(&p53_atoms));
                    black_box(s3di.len())
                });
            });

            c.bench_function("p3d_swissprot_nerf_from_cartesian_393aa", |b| {
                b.iter(|| {
                    let frame = AnchoredTorsionFrame::from_cartesian(
                        black_box(&p53_residues),
                        black_box(&p53_atoms),
                        None,
                    )
                    .expect("from_cartesian");
                    black_box(frame.len())
                });
            });

            let contact_pairs = [
                ResidueContactQuery::new(MemberPos(45), MemberPos(280)),
                ResidueContactQuery::new(MemberPos(100), MemberPos(200)),
            ];
            c.bench_function("p3d_swissprot_measure_chain_geometry_393aa", |b| {
                b.iter(|| {
                    let rep = p3d_arc
                        .measure_chain_geometry_by_selector(
                            black_box(P3dChainSelector::ByChainId(p53_cid)),
                            black_box(&contact_pairs),
                            0.25,
                        )
                        .expect("measure_chain_geometry_by_selector");
                    black_box(rep.pair_distances.len())
                });
            });

            c.bench_function("p3d_swissprot_spatial_contacts_5a_393aa", |b| {
                b.iter(|| {
                    let hits = find_spatial_contacts_angstroms(
                        black_box(&p53_atoms),
                        black_box(CentroidPos(175)),
                        black_box(SpatialContactRadius::DEFAULT_5A),
                    );
                    black_box(hits.len())
                });
            });

            c.bench_function("p3d_swissprot_build_ribbon_mesh_393aa", |b| {
                b.iter(|| {
                    let mesh = build_cartoon_ribbon_mesh_with_target(
                        black_box(&p53_residues),
                        black_box(&p53_atoms),
                        black_box(&p53_ss),
                        None,
                        black_box(&p53_violated),
                        Some(black_box(&p53_target_ascii)),
                    );
                    black_box(mesh.vertices.len())
                });
            });

            let mut p53_mesh = build_cartoon_ribbon_mesh_with_target(
                &p53_residues,
                &p53_atoms,
                &p53_ss,
                None,
                &p53_violated,
                Some(&p53_target_ascii),
            );
            c.bench_function("p3d_swissprot_recolor_ribbon_mesh_393aa", |b| {
                b.iter(|| {
                    recolor_ribbon_mesh_with_target_in_place(
                        black_box(&mut p53_mesh),
                        black_box(&p53_residues),
                        p53_residues.len(),
                        black_box(RibbonColorMode::TargetSequenceMatch),
                        None,
                        black_box(&p53_violated),
                        Some(black_box(&p53_target_ascii)),
                    );
                    black_box(p53_mesh.vertices[0].flags)
                });
            });

            // Cross-vault domain slicing benchmark on P53_HUMAN DNA-binding domain (residues 95..=288, 194 aa)
            let p53_dbd_residues = p53_residues[94..288].to_vec();
            let p53_dbd_hash = SeqHash64::compute(&p53_dbd_residues);
            c.bench_function("p3d_swissprot_cross_vault_domain_slice_194aa", |b| {
                b.iter(|| {
                    let resolved = p3d_arc
                        .resolve_and_load_matching_chain(ChainLookupQuery {
                            seq_hash: p53_dbd_hash,
                            accession: Some(black_box("P53_HUMAN/95-288")),
                            target_residues: black_box(&p53_dbd_residues),
                        })
                        .expect("resolve_and_load_matching_chain")
                        .expect("matched domain slice");
                    black_box(resolved.states_3di.len())
                });
            });

            if seed_vault.exists()
                && let Ok(seed_r) = LocalMmapStorage::open(&seed_vault).and_then(VaultReader::open)
            {
                let seed_svc =
                    VaultService::new(Arc::new(seed_r)).with_structure_vault(Arc::clone(&p3d_arc));
                let ecoli_seq_id = SeqId::new(86852).expect("seq 86852");
                c.bench_function("p3d_swissprot_export_pdb_domain_with_provenance", |b| {
                    b.iter(|| {
                        let pdb = seed_svc
                            .export_sequence_pdb(black_box(ecoli_seq_id), 0)
                            .expect("export_sequence_pdb");
                        black_box(pdb.len())
                    });
                });

                let has_3d_spec = MetadataFilterSpec::parse_where(
                    Some("has_3d = true"),
                    pvault_query::dsl::BiophysicsEvalMode::ExactMember,
                )
                .expect("has_3d spec")
                .with_page(pvault_query::dsl::FilterPageRequest::summary_only());

                let t_join_cold = Instant::now();
                let join_report = seed_svc
                    .filter_metadata_with_summary(&has_3d_spec)
                    .expect("filter_metadata_with_summary has_3d");
                println!(
                    "  [Cross-Vault Join Cold: Pfam-A.seed (1.65M seqs) x afdb_swissprot.p3d (550k chains)] {:.2?} ({} matched domain slices)",
                    t_join_cold.elapsed(),
                    join_report.summary.matched_seq_count
                );

                c.bench_function("p3d_swissprot_cached_join_filter_pfam_seed", |b| {
                    b.iter(|| {
                        let rep = seed_svc
                            .filter_metadata_with_summary(black_box(&has_3d_spec))
                            .expect("filter_metadata_with_summary warm");
                        black_box(rep.summary.matched_seq_count)
                    });
                });

                let high_conf_3d_spec = MetadataFilterSpec::parse_where(
                    Some("has_3d = true AND plddt >= 85"),
                    pvault_query::dsl::BiophysicsEvalMode::ExactMember,
                )
                .expect("high_conf_3d spec")
                .with_page(pvault_query::dsl::FilterPageRequest::new_interactive(
                    0,
                    Some(10),
                ));

                c.bench_function("p3d_swissprot_high_conf_3d_plddt85_pfam_seed", |b| {
                    b.iter(|| {
                        let rep = seed_svc
                            .filter_metadata_with_summary(black_box(&high_conf_3d_spec))
                            .expect("filter_metadata_with_summary high_conf_3d");
                        black_box((rep.summary.matched_seq_count, rep.summary.records.len()))
                    });
                });

                let motif_3di_hinge_spec = MetadataFilterSpec::parse_where(
                    Some("has_3d = true AND plddt >= 85 AND 3di = 'D-P-x(2)-T' AND hinge_residues = 0"),
                    pvault_query::dsl::BiophysicsEvalMode::CentroidFast,
                )
                .expect("motif_3di + hinge spec")
                .with_page(pvault_query::dsl::FilterPageRequest::new_interactive(
                    0,
                    Some(10),
                ));

                c.bench_function("p3d_swissprot_3di_motif_and_hinge_pfam_seed", |b| {
                    b.iter(|| {
                        let rep = seed_svc
                            .filter_metadata_with_summary(black_box(&motif_3di_hinge_spec))
                            .expect("filter_metadata_with_summary 3di_motif_and_hinge");
                        black_box((rep.summary.matched_seq_count, rep.summary.records.len()))
                    });
                });

                let c2h2_3d_biophys_seed_spec = MetadataFilterSpec::parse_where(
                    Some("has_3d = true AND plddt >= 80 AND len BETWEEN 150 AND 350 AND pi BETWEEN 5.5 AND 8.5 AND motif = 'C-x(2,4)-C-x(12)-H-x(3,5)-H'"),
                    pvault_query::dsl::BiophysicsEvalMode::CentroidFast,
                )
                .expect("c2h2_3d_biophys_seed_spec")
                .with_page(pvault_query::dsl::FilterPageRequest::new_interactive(
                    0,
                    Some(10),
                ));

                c.bench_function("p3d_swissprot_c2h2_zinc_finger_3d_biophys_pfam_seed", |b| {
                    b.iter(|| {
                        let rep = seed_svc
                            .filter_metadata_with_summary(black_box(&c2h2_3d_biophys_seed_spec))
                            .expect("c2h2_3d_biophys_seed");
                        black_box((rep.summary.matched_seq_count, rep.summary.records.len()))
                    });
                });
            }

            if rp15_vault.exists()
                && let Ok(rp15_r) = LocalMmapStorage::open(&rp15_vault).and_then(VaultReader::open)
            {
                let rp15_svc =
                    VaultService::new(Arc::new(rp15_r)).with_structure_vault(Arc::clone(&p3d_arc));
                let has_3d_spec = MetadataFilterSpec::parse_where(
                    Some("has_3d = true"),
                    pvault_query::dsl::BiophysicsEvalMode::ExactMember,
                )
                .expect("has_3d spec")
                .with_page(pvault_query::dsl::FilterPageRequest::summary_only());
                let t_rp15_join = Instant::now();
                let rp15_rep = rp15_svc
                    .filter_metadata_with_summary(&has_3d_spec)
                    .expect("rp15 filter_metadata_with_summary");
                println!(
                    "  [Cross-Vault Join Cold: Pfam-A.rp15 (12.21M seqs) x afdb_swissprot.p3d (550k chains)] {:.2?} ({} matched domain slices)",
                    t_rp15_join.elapsed(),
                    rp15_rep.summary.matched_seq_count
                );
            }

            if rp35_vault.exists()
                && let Ok(rp35_r) = LocalMmapStorage::open(&rp35_vault).and_then(VaultReader::open)
            {
                let rp35_svc =
                    VaultService::new(Arc::new(rp35_r)).with_structure_vault(Arc::clone(&p3d_arc));
                let has_3d_spec = MetadataFilterSpec::parse_where(
                    Some("has_3d = true"),
                    pvault_query::dsl::BiophysicsEvalMode::ExactMember,
                )
                .expect("has_3d spec")
                .with_page(pvault_query::dsl::FilterPageRequest::summary_only());
                let t_rp35_join = Instant::now();
                let rp35_rep = rp35_svc
                    .filter_metadata_with_summary(&has_3d_spec)
                    .expect("rp35 filter_metadata_with_summary");
                println!(
                    "  [Cross-Vault Join Cold: Pfam-A.rp35 (35.24M seqs) x afdb_swissprot.p3d (550k chains)] {:.2?} ({} matched domain slices)",
                    t_rp35_join.elapsed(),
                    rp35_rep.summary.matched_seq_count
                );
            }

            if uniref30_vault.exists()
                && let Ok(u30_r) =
                    LocalMmapStorage::open(&uniref30_vault).and_then(VaultReader::open)
            {
                let u30_svc =
                    VaultService::new(Arc::new(u30_r)).with_structure_vault(Arc::clone(&p3d_arc));
                let has_3d_spec = MetadataFilterSpec::parse_where(
                    Some("has_3d = true"),
                    pvault_query::dsl::BiophysicsEvalMode::ExactMember,
                )
                .expect("has_3d spec")
                .with_page(pvault_query::dsl::FilterPageRequest::summary_only());

                let t_u30_join = Instant::now();
                let u30_rep = u30_svc
                    .filter_metadata_with_summary(&has_3d_spec)
                    .expect("uniref30 filter_metadata_with_summary");
                println!(
                    "  [Cross-Vault Join Cold: uniref30_2302 (345.24M seqs) x afdb_swissprot.p3d (550k chains)] {:.2?} ({} matched sequences, {} clusters)",
                    t_u30_join.elapsed(),
                    u30_rep.summary.matched_seq_count,
                    u30_rep.summary.matched_cluster_count
                );

                let high_conf_3d_spec = MetadataFilterSpec::parse_where(
                    Some("has_3d = true AND plddt >= 85"),
                    pvault_query::dsl::BiophysicsEvalMode::ExactMember,
                )
                .expect("high_conf_3d spec")
                .with_page(pvault_query::dsl::FilterPageRequest::new_interactive(
                    0,
                    Some(10),
                ));

                c.bench_function("p3d_swissprot_high_conf_3d_plddt85_uniref30", |b| {
                    b.iter(|| {
                        let rep = u30_svc
                            .filter_metadata_with_summary(black_box(&high_conf_3d_spec))
                            .expect("uniref30 filter_metadata_with_summary high_conf_3d");
                        black_box((rep.summary.matched_seq_count, rep.summary.records.len()))
                    });
                });

                let c2h2_3d_biophys_u30_spec = MetadataFilterSpec::parse_where(
                    Some("has_3d = true AND plddt >= 80 AND len BETWEEN 150 AND 350 AND pi BETWEEN 5.5 AND 8.5 AND motif = 'C-x(2,4)-C-x(12)-H-x(3,5)-H'"),
                    pvault_query::dsl::BiophysicsEvalMode::CentroidFast,
                )
                .expect("c2h2_3d_biophys_u30_spec")
                .with_page(pvault_query::dsl::FilterPageRequest::new_interactive(
                    0,
                    Some(10),
                ));

                c.bench_function("p3d_swissprot_c2h2_zinc_finger_3d_biophys_uniref30", |b| {
                    b.iter(|| {
                        let rep = u30_svc
                            .filter_metadata_with_summary(black_box(&c2h2_3d_biophys_u30_spec))
                            .expect("c2h2_3d_biophys_u30");
                        black_box((rep.summary.matched_seq_count, rep.summary.records.len()))
                    });
                });

                let exact_3d_biophys_u30_spec = MetadataFilterSpec::parse_where(
                    Some("has_3d = true AND plddt >= 85 AND len = 100..250 AND cys = 0 AND gravy < 0.0 AND pi = 5.5..7.5 AND seq_entropy >= 3.0"),
                    pvault_query::dsl::BiophysicsEvalMode::ExactMember,
                )
                .expect("exact_3d_biophys_u30_spec")
                .with_page(pvault_query::dsl::FilterPageRequest::new_interactive(
                    0,
                    Some(10),
                ));

                let mut u30_exact_bio_group =
                    c.benchmark_group("p3d_swissprot_exact_biophysics_3d_uniref30");
                u30_exact_bio_group.sample_size(10);
                u30_exact_bio_group.bench_function("page10_with_summary", |b| {
                    b.iter(|| {
                        let rep = u30_svc
                            .filter_metadata_with_summary(black_box(&exact_3d_biophys_u30_spec))
                            .expect("exact_3d_biophys_u30");
                        black_box((rep.summary.matched_seq_count, rep.summary.records.len()))
                    });
                });
                u30_exact_bio_group.finish();

                if std::env::var("PVAULT_BENCH_PRESETS").as_deref() == Ok("1") {
                    print_uniref30_preset_suite(&u30_svc);
                }
            }
        }
    }
}

fn print_uniref30_preset_suite(u30_svc: &VaultService<LocalMmapStorage>) {
    use pvault_query::dsl::{BiophysicsEvalMode, FilterPageRequest};
    let presets: &[(&str, &str, BiophysicsEvalMode)] = &[
        (
            "1. Zinc-Finger 3D (ExactMember)",
            "cys >= 4 AND motif = \"C-x(2)-C-x(12)-H-x(3)-H\" AND plddt >= 75.0",
            BiophysicsEvalMode::ExactMember,
        ),
        (
            "1b. Zinc-Finger 3D (CentroidFast)",
            "cys >= 4 AND motif = \"C-x(2)-C-x(12)-H-x(3)-H\" AND plddt >= 75.0",
            BiophysicsEvalMode::CentroidFast,
        ),
        (
            "2. De-glycosylated (CentroidFast)",
            "motif != \"N-x-[ST]\" AND cys = 0 AND gravy < 0.0 AND len = 80..350",
            BiophysicsEvalMode::CentroidFast,
        ),
        (
            "3a. Acidic Soluble (ExactMember 345.24M)",
            "pi <= 5.5 AND charge < -1.0 AND gravy < -0.2",
            BiophysicsEvalMode::ExactMember,
        ),
        (
            "3b. Acidic Soluble (CentroidFast)",
            "pi <= 5.5 AND charge < -1.0 AND gravy < -0.2",
            BiophysicsEvalMode::CentroidFast,
        ),
        (
            "4. Rigid Compact 3D",
            "plddt >= 85.0 AND helix_pct >= 35.0 AND hinge_residues <= 15",
            BiophysicsEvalMode::ExactMember,
        ),
        (
            "5a. Conserved Deep (ExactMember 345.24M)",
            "cluster_size >= 5 AND pct_id >= 50 AND seq_entropy >= 3.2",
            BiophysicsEvalMode::ExactMember,
        ),
        (
            "5b. Conserved Deep (CentroidFast)",
            "cluster_size >= 5 AND pct_id >= 50 AND seq_entropy >= 3.2",
            BiophysicsEvalMode::CentroidFast,
        ),
        (
            "6a. Human Disulfide-Poor (CentroidFast)",
            "tax_id = 9606 AND len = 100..600 AND cys <= 2",
            BiophysicsEvalMode::CentroidFast,
        ),
        (
            "6b. Human Disulfide-Poor (ExactMember)",
            "tax_id = 9606 AND len = 100..600 AND cys <= 2",
            BiophysicsEvalMode::ExactMember,
        ),
        (
            "7a. 4-Predicate Biophysics (ExactMember 345.24M)",
            "cys = 0 AND gravy < 0.0 AND pi = 5.5..7.5 AND seq_entropy >= 3.0",
            BiophysicsEvalMode::ExactMember,
        ),
        (
            "7b. 4-Predicate Biophysics (CentroidFast)",
            "cys = 0 AND gravy < 0.0 AND pi = 5.5..7.5 AND seq_entropy >= 3.0",
            BiophysicsEvalMode::CentroidFast,
        ),
        (
            "8. 3D + Exact 4-Predicate Biophysics",
            "has_3d = true AND plddt >= 85 AND len = 100..250 AND cys = 0 AND gravy < 0.0 AND pi = 5.5..7.5 AND seq_entropy >= 3.0",
            BiophysicsEvalMode::ExactMember,
        ),
        (
            "9. New 4 Biophysics (pro, a280, fcr, max_hydro_19 — ExactMember 345.24M)",
            "pro >= 1 AND a280 = 0.8..2.5 AND fcr = 0.15..0.35 AND max_hydro_19 <= 1.6",
            BiophysicsEvalMode::ExactMember,
        ),
        (
            "10. Transmembrane Helices (max_hydro_19 >= 1.6 AND len = 150..600 — ExactMember 345.24M)",
            "max_hydro_19 >= 1.6 AND len = 150..600 AND fcr <= 0.25",
            BiophysicsEvalMode::ExactMember,
        ),
    ];
    println!("\n=== UniRef30 (345.24M Seqs) x SwissProt 3D (550K Chains) Preset Suite ===");
    for &(label, dsl, mode) in presets {
        let spec = MetadataFilterSpec::parse_where(Some(dsl), mode)
            .expect("parse preset")
            .with_page(FilterPageRequest::new_interactive(0, Some(50)));
        // Warm cache
        let _ = u30_svc
            .evaluate_filter_expr(&spec.expr, mode)
            .expect("warm preset eval");
        let t_eval = Instant::now();
        let bm = u30_svc
            .evaluate_filter_expr(&spec.expr, mode)
            .expect("preset eval");
        let eval_el = t_eval.elapsed();
        let t_full = Instant::now();
        let rep = u30_svc
            .filter_metadata_with_summary(&spec)
            .expect("preset full");
        let full_el = t_full.elapsed();
        println!(
            "  [{label}] eval={eval_el:.2?} | full_page50={full_el:.2?} | seqs={} | clusters={}",
            bm.len(),
            rep.summary.matched_cluster_count
        );
    }
}

criterion_group!(benches, bench_pfam);
criterion_main!(benches);
