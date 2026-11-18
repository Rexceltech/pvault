#![allow(
    dead_code,
    clippy::expect_used,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "Shared Criterion benchmark harness utilities across uniref30_bench, p3d_swissprot_bench, and pfam_bench"
)]

use criterion::measurement::Measurement;
use criterion::{BenchmarkGroup, Throughput};
use pvault_core::packed::{packed_5bit_byte_len, unpack_residues_5bit};
use pvault_core::search::{
    AlignerScratch, QueryKmerScorer, align_query_to_centroid_with_threshold,
};
use pvault_core::types::{ClusterId, Residue, SeqId};
use pvault_query::reader::{TransitiveClusterHit, VaultReader};
use pvault_query::service::{VaultGroup, VaultService};
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::{LocalP3dMmapStorage, StructureVaultReader};
use pvault_storage::runtime::init_rayon_pool;
use rayon::prelude::*;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

/// Tiered Criterion sampling and measurement profile (`INV-BENCH-THROUGHPUT-PROFILES`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum MeasurementTier {
    /// Sub-millisecond primitives (`200` samples, `2s` warm-up, `4s` measurement).
    Micro,
    /// Multi-millisecond vault operations (`50` samples, `2s` warm-up, `5s` measurement).
    StandardVault,
    /// Full `uniref30_2302` (`36.29M`-cluster / `345.24M`-sequence) scans (`10` samples, `3s` warm-up, `8s` measurement).
    LargeCorpus,
}

impl MeasurementTier {
    pub(crate) fn configure_group<M: Measurement>(
        self,
        group: &mut BenchmarkGroup<'_, M>,
        throughput: Option<Throughput>,
    ) {
        match self {
            Self::Micro => {
                group.sample_size(200);
                group.warm_up_time(Duration::from_secs(2));
                group.measurement_time(Duration::from_secs(4));
            }
            Self::StandardVault => {
                group.sample_size(50);
                group.warm_up_time(Duration::from_secs(2));
                group.measurement_time(Duration::from_secs(5));
            }
            Self::LargeCorpus => {
                group.sample_size(10);
                group.warm_up_time(Duration::from_secs(3));
                group.measurement_time(Duration::from_secs(8));
            }
        }
        if let Some(tp) = throughput {
            group.throughput(tp);
        }
    }
}

/// Resolves the benchmark dataset directory without touching or opening any files.
/// Checks:
/// 1. `PVAULT_DATA_DIR` environment variable
/// 2. `<workspace_root>/data`
/// 3. `<superproject_root>/data`
/// 4. Sibling `<projects_dir>/rexceltech_db/data` (for isolated git worktrees)
pub(crate) fn workspace_data_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("PVAULT_DATA_DIR") {
        return PathBuf::from(dir);
    }
    if let Ok(cwd) = std::env::current_dir() {
        for cand in [
            cwd.join("data"),
            cwd.parent().map(|p| p.join("data")).unwrap_or_default(),
        ] {
            if cand.join("uniref30_2601.pvault").exists()
                || cand.join("uniref30_2302.pvault").exists()
                || cand.join("pfam_a.pvault").exists()
                || cand.join("pfam_a_seed.pvault").exists()
            {
                return cand;
            }
        }
    }
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root");
    let local_data = root.join("data");
    if local_data.join("uniref30_2601.pvault").exists()
        || local_data.join("uniref30_2302.pvault").exists()
        || local_data.join("pfam_a.pvault").exists()
        || local_data.join("pfam_a_seed.pvault").exists()
    {
        return local_data;
    }
    if let Some(parent) = root.parent() {
        let parent_data = parent.join("data");
        if parent_data.join("uniref30_2601.pvault").exists()
            || parent_data.join("uniref30_2302.pvault").exists()
            || parent_data.join("pfam_a.pvault").exists()
            || parent_data.join("pfam_a_seed.pvault").exists()
        {
            return parent_data;
        }
        if let Some(projects_dir) = parent.parent() {
            let main_repo_data = projects_dir.join("rexceltech_db").join("data");
            if main_repo_data.exists() {
                return main_repo_data;
            }
        }
    }
    local_data
}

pub(crate) fn uniref30_vault_path() -> PathBuf {
    std::env::var("PVAULT_BENCH_UNIREF30_PATH").map_or_else(
        |_| {
            let dir = workspace_data_dir();
            let u2601 = dir.join("uniref30_2601.pvault");
            if u2601.exists() {
                u2601
            } else {
                dir.join("uniref30_2302.pvault")
            }
        },
        PathBuf::from,
    )
}

pub(crate) fn envdb_vault_path() -> PathBuf {
    std::env::var("PVAULT_BENCH_ENVDB_PATH").map_or_else(
        |_| {
            let dir = workspace_data_dir();
            let env2023 = dir.join("colabfold_envdb_2023.pvault");
            if env2023.exists() {
                return env2023;
            }
            let env2021 = dir.join("colabfold_envdb_202108.pvault");
            if env2021.exists() {
                return env2021;
            }
            dir.join("sprot2503.pvault")
        },
        PathBuf::from,
    )
}

pub(crate) fn swissprot_p3d_path() -> PathBuf {
    std::env::var("PVAULT_BENCH_P3D_PATH").map_or_else(
        |_| {
            let dir = workspace_data_dir();
            let structures = dir.join("structures.p3d");
            if structures.exists() {
                structures
            } else {
                dir.join("afdb_swissprot.p3d")
            }
        },
        PathBuf::from,
    )
}

pub(crate) fn pfam_a_vault_path() -> PathBuf {
    std::env::var("PVAULT_BENCH_PFAM_PATH").map_or_else(
        |_| workspace_data_dir().join("pfam_a.pvault"),
        PathBuf::from,
    )
}

pub(crate) fn pfam_seed_vault_path() -> PathBuf {
    let unified = pfam_a_vault_path();
    if unified.exists() {
        unified
    } else {
        workspace_data_dir().join("pfam_a_seed.pvault")
    }
}

/// Lazily initializes the global Rayon worker pool on first multi-threaded benchmark execution.
/// Single-threaded benchmarks never call this function so their OS process remains free of
/// background Rayon worker threads.
pub(crate) fn ensure_rayon_pool() -> usize {
    static RAYON_THREADS: OnceLock<usize> = OnceLock::new();
    *RAYON_THREADS.get_or_init(|| init_rayon_pool(None))
}

pub(crate) fn uniref30_reader() -> &'static Arc<VaultReader<LocalMmapStorage>> {
    static READER: OnceLock<Arc<VaultReader<LocalMmapStorage>>> = OnceLock::new();
    READER.get_or_init(|| {
        let path = uniref30_vault_path();
        let storage = LocalMmapStorage::open(&path)
            .unwrap_or_else(|e| panic!("failed to mmap {}: {e}", path.display()));
        let reader = VaultReader::open(storage)
            .unwrap_or_else(|e| panic!("failed to open VaultReader on {}: {e}", path.display()));
        if std::env::var("PVAULT_BENCH_REPORT").as_deref() == Ok("1") {
            print_vault_section_report("uniref30_2302.pvault", &reader);
        }
        Arc::new(reader)
    })
}

pub(crate) fn swissprot_p3d_reader() -> &'static Arc<StructureVaultReader<LocalP3dMmapStorage>> {
    static READER: OnceLock<Arc<StructureVaultReader<LocalP3dMmapStorage>>> = OnceLock::new();
    READER.get_or_init(|| {
        let path = swissprot_p3d_path();
        let storage = LocalP3dMmapStorage::open(&path)
            .unwrap_or_else(|e| panic!("failed to mmap {}: {e}", path.display()));
        let reader = StructureVaultReader::open(storage).unwrap_or_else(|e| {
            panic!(
                "failed to open StructureVaultReader on {}: {e}",
                path.display()
            )
        });
        Arc::new(reader)
    })
}

pub(crate) fn uniref30_service_plain() -> &'static VaultService<LocalMmapStorage> {
    static SVC: OnceLock<VaultService<LocalMmapStorage>> = OnceLock::new();
    SVC.get_or_init(|| VaultService::new(Arc::clone(uniref30_reader())))
}

pub(crate) fn uniref30_service_with_3d() -> &'static VaultService<LocalMmapStorage> {
    static SVC: OnceLock<VaultService<LocalMmapStorage>> = OnceLock::new();
    SVC.get_or_init(|| {
        VaultService::new(Arc::clone(uniref30_reader()))
            .with_structure_vault(Arc::clone(swissprot_p3d_reader()))
    })
}

pub(crate) fn envdb_reader() -> &'static Arc<VaultReader<LocalMmapStorage>> {
    static READER: OnceLock<Arc<VaultReader<LocalMmapStorage>>> = OnceLock::new();
    READER.get_or_init(|| {
        let path = envdb_vault_path();
        let storage = LocalMmapStorage::open(&path)
            .unwrap_or_else(|e| panic!("failed to mmap {}: {e}", path.display()));
        let reader = VaultReader::open(storage)
            .unwrap_or_else(|e| panic!("failed to open VaultReader on {}: {e}", path.display()));
        if std::env::var("PVAULT_BENCH_REPORT").as_deref() == Ok("1") {
            print_vault_section_report("colabfold_envdb_2023.pvault", &reader);
        }
        Arc::new(reader)
    })
}

pub(crate) fn envdb_service_plain() -> &'static VaultService<LocalMmapStorage> {
    static SVC: OnceLock<VaultService<LocalMmapStorage>> = OnceLock::new();
    SVC.get_or_init(|| VaultService::new(Arc::clone(envdb_reader())))
}

pub(crate) fn uniref30_single_group() -> &'static VaultGroup<LocalMmapStorage> {
    static GRP: OnceLock<VaultGroup<LocalMmapStorage>> = OnceLock::new();
    GRP.get_or_init(|| VaultGroup::single("uniref30_2601.pvault", uniref30_service_plain().clone()))
}

pub(crate) fn envdb_single_group() -> &'static VaultGroup<LocalMmapStorage> {
    static GRP: OnceLock<VaultGroup<LocalMmapStorage>> = OnceLock::new();
    GRP.get_or_init(|| {
        VaultGroup::single("colabfold_envdb_2023.pvault", envdb_service_plain().clone())
    })
}

pub(crate) fn u30_envdb_group() -> &'static VaultGroup<LocalMmapStorage> {
    static GRP: OnceLock<VaultGroup<LocalMmapStorage>> = OnceLock::new();
    GRP.get_or_init(|| {
        VaultGroup::new(
            "colabfold",
            vec![
                (
                    "uniref30_2601.pvault".to_owned(),
                    uniref30_service_plain().clone(),
                ),
                (
                    "colabfold_envdb_2023.pvault".to_owned(),
                    envdb_service_plain().clone(),
                ),
            ],
        )
    })
}

pub(crate) fn u30_envdb_group_with_3d() -> &'static VaultGroup<LocalMmapStorage> {
    static GRP: OnceLock<VaultGroup<LocalMmapStorage>> = OnceLock::new();
    GRP.get_or_init(|| {
        VaultGroup::new(
            "colabfold",
            vec![
                (
                    "uniref30_2601.pvault".to_owned(),
                    uniref30_service_with_3d().clone(),
                ),
                (
                    "colabfold_envdb_2023.pvault".to_owned(),
                    envdb_service_plain().clone(),
                ),
            ],
        )
    })
}

pub(crate) fn pfam_seed_reader() -> &'static Arc<VaultReader<LocalMmapStorage>> {
    static READER: OnceLock<Arc<VaultReader<LocalMmapStorage>>> = OnceLock::new();
    READER.get_or_init(|| {
        let path = pfam_seed_vault_path();
        let storage = LocalMmapStorage::open(&path)
            .unwrap_or_else(|e| panic!("failed to mmap {}: {e}", path.display()));
        let reader = VaultReader::open(storage)
            .unwrap_or_else(|e| panic!("failed to open VaultReader on {}: {e}", path.display()));
        if std::env::var("PVAULT_BENCH_REPORT").as_deref() == Ok("1") {
            let label = path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("pfam_a.pvault");
            print_vault_section_report(label, &reader);
        }
        Arc::new(reader)
    })
}

pub(crate) fn pfam_seed_service_plain() -> &'static VaultService<LocalMmapStorage> {
    static SVC: OnceLock<VaultService<LocalMmapStorage>> = OnceLock::new();
    SVC.get_or_init(|| {
        let reader = Arc::clone(pfam_seed_reader());
        let svc = VaultService::new(Arc::clone(&reader));
        if reader.domain_sidecar().is_some() {
            svc.with_pfam_tier(pvault_core::types::PfamTier::Seed)
                .expect("PfamTier::Seed on unified pfam_a.pvault")
        } else {
            svc
        }
    })
}

pub(crate) fn pfam_seed_service_with_3d() -> &'static VaultService<LocalMmapStorage> {
    static SVC: OnceLock<VaultService<LocalMmapStorage>> = OnceLock::new();
    SVC.get_or_init(|| {
        pfam_seed_service_plain()
            .clone()
            .with_structure_vault(Arc::clone(swissprot_p3d_reader()))
    })
}

pub(crate) fn print_vault_section_report(label: &str, reader: &VaultReader<LocalMmapStorage>) {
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

pub(crate) fn search_homologs_kmer_prefiltered(
    reader: &VaultReader<LocalMmapStorage>,
    query: &[Residue],
    min_pct_id: u8,
    top_k: usize,
) -> (usize, Vec<TransitiveClusterHit>) {
    let scorer = QueryKmerScorer::new(query);
    let view = reader.index_view();
    let num_clusters = view.header().num_clusters as usize;
    let clusters = view.clusters();
    let arena = view.centroid_arena();

    // Stage 1: Zero-allocation O(L_C) k-mer prefilter over 5-bit packed centroids
    let mut candidates: Vec<(pvault_core::PrefilterScore, usize)> = (0..num_clusters)
        .into_par_iter()
        .filter_map(|c_idx| {
            let (len, off) = if let Some(meta) = clusters.get(c_idx) {
                (meta.centroid_len, meta.centroid_data_offset as usize)
            } else {
                let cid = ClusterId::new(c_idx as u32)?;
                (
                    view.cluster_centroid_len(cid)?,
                    view.canonical_seq_offset(cid)? as usize,
                )
            };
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
            let cid = ClusterId::new(c_idx as u32)?;
            let meta = view.cluster_meta(cid)?;
            let len = meta.centroid_len as usize;
            let off = meta.centroid_data_offset as usize;
            let aa_bytes = packed_5bit_byte_len(len);
            let slice = arena.get(off..off + aa_bytes)?;
            let centroid = unpack_residues_5bit(slice, len)?;
            let aln =
                align_query_to_centroid_with_threshold(query, &centroid, min_pct_id, scratch)?;
            let lca = aln.alignment?;
            Some(TransitiveClusterHit {
                cluster_id: cid,
                centroid_seq_id: SeqId::new(meta.first_seq_id)?,
                alignment_score: aln.score,
                bit_score: 0.0,
                e_value: 0.0,
                pct_id_to_query: aln.pct_id,
                pct_id_aligned: aln.pct_id_aligned,
                core_pct_id: aln.core_pct_id,
                cov_query: aln.cov_query,
                cov_target: aln.cov_target,
                query_start: lca.query_span.start_1based(),
                query_end: lca.query_span.end_1based(),
                centroid_start: lca.target_span.start_1based(),
                centroid_end: lca.target_span.end_1based(),
                centroid_len: meta.centroid_len,
                member_count: meta.member_count,
                aln_len: lca.aln_len.get(),
                matches_1d: lca.matches_1d,
                mismatches_1d: lca.mismatches_1d,
                gap_opens: lca.gap_opens,
                cigar: lca.cigar,
                query_to_centroid: aln.query_to_centroid,
            })
        })
        .flatten()
        .collect();

    hits.sort_unstable_by_key(|b| std::cmp::Reverse(b.alignment_score));
    (candidate_count, hits)
}
