//! Hardware-Physics Resource Sizing & 4-Layer Configuration Resolution (`pvault_storage::config`).
//!
//! Hardware Resource Formulas & Configuration Precedence:
//! 1. **Layer 1 (`HardwareDefault`):** Introspects Linux `cgroup v2` (`/sys/fs/cgroup/memory.max`,
//!    `/sys/fs/cgroup/cpu.max`), `/proc/meminfo` (`MemAvailable`, `MemTotal`), physical core
//!    topology (`/proc/cpuinfo`), and L3 cache size to compute principled default byte budgets.
//! 2. **Layer 2 (`ConfigFile`):** Zero-dependency parser for `pvault.toml` (`[ingest]`, `[query]`,
//!    `[server]` tables) supporting human-readable byte strings (`"64MiB"`, `"2GiB"`) and integers.
//! 3. **Layer 3 (`EnvVar`):** `PVAULT_*` environment variable overrides.
//! 4. **Layer 4 (`CliFlag`):** Explicit CLI flag overrides (`--threads`, `--encode-batch-bytes`, `--config`).

mod parser;

use core::fmt;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use pvault_core::types::{
    ByteBudget, DualBatchTrigger, ItemCountCeiling, SourcedValue, ThreadCount, VaultGroupSpec,
    VaultIdentifier,
};
use serde::{Deserialize, Serialize};

use crate::runtime::physical_core_count;
use parser::{
    read_cgroup_cpu_quota, read_cgroup_memory_max, read_l3_cache_bytes, read_proc_meminfo,
};

static GLOBAL_RESOURCE_CONFIG: OnceLock<PvaultResourceConfig> = OnceLock::new();

/// Errors raised when loading or validating `pvault.toml` or `PVAULT_*` environment overrides.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResourceConfigError {
    Io {
        path: PathBuf,
        reason: String,
    },
    TomlSyntax {
        path: PathBuf,
        line: usize,
        reason: String,
    },
    UnknownKey {
        origin: String,
        key: String,
    },
    InvalidValue {
        origin: String,
        key: String,
        reason: String,
    },
}

impl fmt::Display for ResourceConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, reason } => {
                write!(
                    f,
                    "failed to read configuration file {}: {reason}",
                    path.display()
                )
            }
            Self::TomlSyntax { path, line, reason } => {
                write!(
                    f,
                    "invalid syntax in {} at line {line}: {reason}",
                    path.display()
                )
            }
            Self::UnknownKey { origin, key } => {
                write!(f, "unknown configuration key `{key}` in {origin}")
            }
            Self::InvalidValue {
                origin,
                key,
                reason,
            } => {
                write!(f, "invalid value for `{key}` in {origin}: {reason}")
            }
        }
    }
}

impl std::error::Error for ResourceConfigError {}

/// Introspected host and container hardware limits.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HardwareTopology {
    /// Physical CPU core count bounded by cgroup v2 CPU quota and `available_parallelism()`.
    pub physical_cores: ThreadCount,
    /// Logical hardware thread count reported by OS affinity / `available_parallelism()`.
    pub logical_threads: ThreadCount,
    /// Total host physical memory (`MemTotal` from `/proc/meminfo`).
    pub host_total_memory: ByteBudget,
    /// Currently available host memory (`MemAvailable` from `/proc/meminfo`).
    pub host_available_memory: ByteBudget,
    /// Optional container `cgroup v2` memory ceiling (`/sys/fs/cgroup/memory.max`).
    pub cgroup_memory_max: Option<ByteBudget>,
    /// Effective usable memory budget $M_{\text{eff}} = \min(\text{cgroup\_memory\_max}, \text{MemAvailable})$.
    pub effective_memory: ByteBudget,
    /// Detected L3 cache size across socket (defaults to `16 MiB` if sysfs is unavailable).
    pub l3_cache_bytes: ByteBudget,
}

impl HardwareTopology {
    /// Detects the active host and container (`cgroup v2`) hardware topology.
    #[must_use]
    pub fn detect() -> Self {
        let logical_raw = std::thread::available_parallelism()
            .map_or(4, std::num::NonZero::get)
            .clamp(1, 1024);
        let cgroup_cpus = read_cgroup_cpu_quota();
        let phys_raw = physical_core_count()
            .unwrap_or(logical_raw)
            .min(logical_raw);
        let effective_cores = cgroup_cpus
            .map_or(phys_raw, |cg| phys_raw.min(cg))
            .clamp(1, 256);

        let (mem_total, mem_avail) = read_proc_meminfo();
        let cgroup_mem = read_cgroup_memory_max();
        let host_80pct = (mem_total.as_u64().saturating_mul(4)) / 5;
        let raw_eff = match cgroup_mem {
            Some(cg) => cg.as_u64().min(host_80pct),
            None => host_80pct,
        };
        let effective_memory = ByteBudget::new(raw_eff)
            .unwrap_or_else(|| ByteBudget::from_gib(8))
            .clamp_budget(ByteBudget::from_mib(512), ByteBudget::from_gib(1024));

        let l3_cache_bytes = read_l3_cache_bytes().unwrap_or_else(|| ByteBudget::from_mib(16));

        Self {
            physical_cores: ThreadCount::new_const(effective_cores),
            logical_threads: ThreadCount::new_const(logical_raw),
            host_total_memory: mem_total,
            host_available_memory: mem_avail,
            cgroup_memory_max: cgroup_mem,
            effective_memory,
            l3_cache_bytes,
        }
    }
}

/// Ingest pipeline byte budgets and item count ceilings (`[ingest]` section in `pvault.toml`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct IngestResourceConfig {
    /// Rayon worker threads (`compute_threads`, `PVAULT_THREADS`).
    pub compute_threads: SourcedValue<ThreadCount>,
    /// Background reader lookahead buffer budget (`stream_lookahead_bytes`, `PVAULT_STREAM_LOOKAHEAD_BYTES`).
    pub stream_lookahead_bytes: SourcedValue<ByteBudget>,
    /// Orphan header background stream batch byte budget (`orphan_header_batch_bytes`, `PVAULT_ORPHAN_HEADER_BATCH_BYTES`).
    pub orphan_header_batch_bytes: SourcedValue<ByteBudget>,
    /// Orphan header background stream max entries per batch (`orphan_header_batch_max_entries`).
    pub orphan_header_batch_max_entries: SourcedValue<ItemCountCeiling>,
    /// Threshold below which A3M/FASTA+TSV quartet corpora bypass disk spooling (`in_memory_fastpath_bytes`, `PVAULT_IN_MEMORY_FASTPATH_BYTES`).
    pub in_memory_fastpath_bytes: SourcedValue<ByteBudget>,
    /// Pass 2 parallel quartet parse + scatter batch byte budget (`pass2_spool_batch_bytes`, `PVAULT_PASS2_SPOOL_BATCH_BYTES`).
    pub pass2_spool_batch_bytes: SourcedValue<ByteBudget>,
    /// Pass 2 parallel quartet parse + scatter max rows per batch (`pass2_spool_batch_max_rows`).
    pub pass2_spool_batch_max_rows: SourcedValue<ItemCountCeiling>,
    /// Pass 3 per-bucket `BucketRecordArena` soft ceiling (`pass3_bucket_arena_max_bytes`, `PVAULT_PASS3_BUCKET_ARENA_MAX_BYTES`).
    pub pass3_bucket_arena_max_bytes: SourcedValue<ByteBudget>,
    /// `VaultWriter` + format parser cluster encode batch byte budget (`writer_encode_batch_bytes`, `PVAULT_ENCODE_BATCH_BYTES`).
    pub writer_encode_batch_bytes: SourcedValue<ByteBudget>,
    /// `VaultWriter` cluster encode batch max clusters (`writer_encode_batch_max_clusters`).
    pub writer_encode_batch_max_clusters: SourcedValue<ItemCountCeiling>,
    /// `VaultWriter` cluster encode batch max member sequences (`writer_encode_batch_max_seqs`).
    pub writer_encode_batch_max_seqs: SourcedValue<ItemCountCeiling>,
    /// Section 3 `HeaderPageSpooler` uncompressed wave byte budget (`header_page_batch_bytes`, `PVAULT_HEADER_PAGE_BATCH_BYTES`).
    pub header_page_batch_bytes: SourcedValue<ByteBudget>,
    /// Section 4 `StreamingMetadataBuilder` accession sort run byte budget (`accession_run_sort_bytes`, `PVAULT_ACCESSION_RUN_SORT_BYTES`).
    pub accession_run_sort_bytes: SourcedValue<ByteBudget>,
    /// Section 4 `StreamingMetadataBuilder` accession sort run max entries (`accession_run_max_entries`).
    pub accession_run_max_entries: SourcedValue<ItemCountCeiling>,
    /// Section 5 `SyncmerIndexSink` Pass 4 parallel transpose wave byte budget (`syncmer_transpose_bytes`, `PVAULT_SYNCMER_TRANSPOSE_BYTES`).
    pub syncmer_transpose_bytes: SourcedValue<ByteBudget>,
}

impl IngestResourceConfig {
    /// Returns the `DualBatchTrigger` for `VaultWriter` and format cluster accumulators.
    #[inline]
    #[must_use]
    pub const fn writer_encode_trigger(&self) -> DualBatchTrigger {
        DualBatchTrigger::new(
            self.writer_encode_batch_bytes.value,
            self.writer_encode_batch_max_clusters.value,
        )
    }

    /// Returns the `DualBatchTrigger` for Pass 2 quartet spooling.
    #[inline]
    #[must_use]
    pub const fn pass2_spool_trigger(&self) -> DualBatchTrigger {
        DualBatchTrigger::new(
            self.pass2_spool_batch_bytes.value,
            self.pass2_spool_batch_max_rows.value,
        )
    }

    /// Returns the `DualBatchTrigger` for orphan header streaming.
    #[inline]
    #[must_use]
    pub const fn orphan_header_trigger(&self) -> DualBatchTrigger {
        DualBatchTrigger::new(
            self.orphan_header_batch_bytes.value,
            self.orphan_header_batch_max_entries.value,
        )
    }

    /// Returns the `DualBatchTrigger` for Section 4 accession sort runs.
    #[inline]
    #[must_use]
    pub const fn accession_run_trigger(&self) -> DualBatchTrigger {
        DualBatchTrigger::new(
            self.accession_run_sort_bytes.value,
            self.accession_run_max_entries.value,
        )
    }

    /// Returns the maximum number of `32 KiB` raw header pages per parallel compression wave.
    #[inline]
    #[must_use]
    pub const fn header_page_wave_limit(&self) -> usize {
        let pages = self.header_page_batch_bytes.value.as_usize() / 32_768;
        if pages < 16 {
            16
        } else if pages > 4096 {
            4096
        } else {
            pages
        }
    }

    pub(super) fn clamp_guardrails(&mut self) {
        self.compute_threads.value = self
            .compute_threads
            .value
            .clamp_threads(ThreadCount::new_const(1), ThreadCount::new_const(256));
        self.stream_lookahead_bytes.value = self
            .stream_lookahead_bytes
            .value
            .clamp_budget(ByteBudget::from_mib(2), ByteBudget::from_mib(512));
        self.orphan_header_batch_bytes.value = self
            .orphan_header_batch_bytes
            .value
            .clamp_budget(ByteBudget::from_kib(256), ByteBudget::from_mib(64));
        self.orphan_header_batch_max_entries.value =
            self.orphan_header_batch_max_entries.value.clamp_items(
                ItemCountCeiling::new_const(256),
                ItemCountCeiling::new_const(1_048_576),
            );
        self.in_memory_fastpath_bytes.value = self
            .in_memory_fastpath_bytes
            .value
            .clamp_budget(ByteBudget::from_mib(16), ByteBudget::from_gib(16));
        self.pass2_spool_batch_bytes.value = self
            .pass2_spool_batch_bytes
            .value
            .clamp_budget(ByteBudget::from_mib(2), ByteBudget::from_mib(512));
        self.pass2_spool_batch_max_rows.value = self.pass2_spool_batch_max_rows.value.clamp_items(
            ItemCountCeiling::new_const(1024),
            ItemCountCeiling::new_const(4_194_304),
        );
        self.pass3_bucket_arena_max_bytes.value = self
            .pass3_bucket_arena_max_bytes
            .value
            .clamp_budget(ByteBudget::from_mib(64), ByteBudget::from_gib(16));
        self.writer_encode_batch_bytes.value = self
            .writer_encode_batch_bytes
            .value
            .clamp_budget(ByteBudget::from_mib(1), ByteBudget::from_gib(1));
        self.writer_encode_batch_max_clusters.value =
            self.writer_encode_batch_max_clusters.value.clamp_items(
                ItemCountCeiling::new_const(64),
                ItemCountCeiling::new_const(262_144),
            );
        self.writer_encode_batch_max_seqs.value =
            self.writer_encode_batch_max_seqs.value.clamp_items(
                ItemCountCeiling::new_const(256),
                ItemCountCeiling::new_const(4_194_304),
            );
        self.header_page_batch_bytes.value = self
            .header_page_batch_bytes
            .value
            .clamp_budget(ByteBudget::from_mib(1), ByteBudget::from_mib(128));
        self.accession_run_sort_bytes.value = self
            .accession_run_sort_bytes
            .value
            .clamp_budget(ByteBudget::from_mib(16), ByteBudget::from_gib(4));
        self.accession_run_max_entries.value = self.accession_run_max_entries.value.clamp_items(
            ItemCountCeiling::new_const(65_536),
            ItemCountCeiling::new_const(134_217_728),
        );
        self.syncmer_transpose_bytes.value = self
            .syncmer_transpose_bytes
            .value
            .clamp_budget(ByteBudget::from_mib(64), ByteBudget::from_gib(4));
    }
}

const DEFAULT_MAX_EXACT_SCAN_CANDIDATES_USIZE: usize = 67_108_864;
const DEFAULT_MAX_EXACT_DELTA_CANDIDATES_USIZE: usize = 2_097_152;

/// Canonical default total candidate sequence ceiling for interactive Pass 3A exact `.pvpack`
/// motif, continuous-float, or tie-band evaluation (`67,108,864`).
pub const DEFAULT_MAX_EXACT_SCAN_CANDIDATES: u64 = DEFAULT_MAX_EXACT_SCAN_CANDIDATES_USIZE as u64;

/// Canonical default multi-member delta candidate sequence ceiling for interactive Pass 3A exact
/// `.pvpack` evaluation (`2,097,152`).
pub const DEFAULT_MAX_EXACT_DELTA_CANDIDATES: u64 = DEFAULT_MAX_EXACT_DELTA_CANDIDATES_USIZE as u64;

/// Query and export pipeline resource parameters (`[query]` section in `pvault.toml`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct QueryResourceConfig {
    /// Target residue work per Rayon task (`query_task_target_residues`, `PVAULT_QUERY_TASK_TARGET_RESIDUES`).
    pub query_task_target_residues: SourcedValue<ItemCountCeiling>,
    /// Minimum Rayon grain size for multimer paired row decode (`multimer_decode_min_grain`).
    pub multimer_decode_min_grain: SourcedValue<ItemCountCeiling>,
    /// Maximum total candidate sequences for interactive Pass 3A exact `.pvpack` motif, continuous-float, or tie-band evaluation (`max_exact_scan_candidates`, `PVAULT_MAX_EXACT_SCAN_CANDIDATES`).
    pub max_exact_scan_candidates: SourcedValue<ItemCountCeiling>,
    /// Maximum multi-member delta candidate sequences for interactive Pass 3A exact `.pvpack` motif, continuous-float, or tie-band evaluation (`max_exact_delta_candidates`, `PVAULT_MAX_EXACT_DELTA_CANDIDATES`).
    pub max_exact_delta_candidates: SourcedValue<ItemCountCeiling>,
    /// Maximum surviving 128-sequence `HeaderPage`s to decompress during interactive description scans (`max_description_scan_pages`, `PVAULT_MAX_DESCRIPTION_SCAN_PAGES`).
    pub max_description_scan_pages: SourcedValue<ItemCountCeiling>,
    /// Maximum surviving 128-entry accession buckets to decompress during interactive `accession ~=` / `family ~=` substring scans (`max_accession_scan_buckets`, `PVAULT_MAX_ACCESSION_SCAN_BUCKETS`).
    pub max_accession_scan_buckets: SourcedValue<ItemCountCeiling>,
}

impl QueryResourceConfig {
    /// Computes the residue-weighted Rayon `.with_min_len(...)` grain for a cluster of `centroid_len` columns.
    #[inline]
    #[must_use]
    pub const fn rayon_grain_for_centroid_len(&self, centroid_len: usize) -> usize {
        let denom = if centroid_len == 0 { 1 } else { centroid_len };
        let grain = self.query_task_target_residues.value.get() / denom;
        if grain < 1 {
            1
        } else if grain > 128 {
            128
        } else {
            grain
        }
    }

    pub(super) fn clamp_guardrails(&mut self) {
        self.query_task_target_residues.value = self.query_task_target_residues.value.clamp_items(
            ItemCountCeiling::new_const(512),
            ItemCountCeiling::new_const(1_048_576),
        );
        self.multimer_decode_min_grain.value = self.multimer_decode_min_grain.value.clamp_items(
            ItemCountCeiling::new_const(1),
            ItemCountCeiling::new_const(512),
        );
        self.max_exact_scan_candidates.value = self.max_exact_scan_candidates.value.clamp_items(
            ItemCountCeiling::new_const(1_024),
            ItemCountCeiling::new_const(1_073_741_824),
        );
        self.max_exact_delta_candidates.value = self.max_exact_delta_candidates.value.clamp_items(
            ItemCountCeiling::new_const(256),
            ItemCountCeiling::new_const(268_435_456),
        );
        self.max_description_scan_pages.value = self.max_description_scan_pages.value.clamp_items(
            ItemCountCeiling::new_const(64),
            ItemCountCeiling::new_const(67_108_864),
        );
        self.max_accession_scan_buckets.value = self.max_accession_scan_buckets.value.clamp_items(
            ItemCountCeiling::new_const(64),
            ItemCountCeiling::new_const(67_108_864),
        );
    }
}

/// Server & MCP in-memory cache ceilings, compute admission guards, and dataset routing (`[server]` section in `pvault.toml`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ServerResourceConfig {
    /// Maximum concurrent blocking/Rayon server tasks in flight (`compute_max_in_flight`, `PVAULT_COMPUTE_MAX_IN_FLIGHT`).
    pub compute_max_in_flight: SourcedValue<ThreadCount>,
    /// Maximum requests waiting in the compute admission queue (`compute_max_queued_requests`, `PVAULT_COMPUTE_MAX_QUEUED_REQUESTS`).
    pub compute_max_queued_requests: SourcedValue<ItemCountCeiling>,
    /// Maximum cumulative request body bytes waiting in the compute admission queue (`compute_max_queued_body_bytes`, `PVAULT_COMPUTE_MAX_QUEUED_BODY_BYTES`).
    pub compute_max_queued_body_bytes: SourcedValue<ByteBudget>,
    /// Maximum queue wait timeout in milliseconds before returning HTTP 503 (`compute_queue_timeout_ms`, `PVAULT_COMPUTE_QUEUE_TIMEOUT_MS`).
    pub compute_queue_timeout_ms: SourcedValue<ItemCountCeiling>,
    /// `ColabFold` ticket cache byte ceiling (`ticket_cache_max_bytes`, `PVAULT_TICKET_CACHE_MAX_BYTES`).
    pub ticket_cache_max_bytes: SourcedValue<ByteBudget>,
    /// `ColabFold` ticket cache item count ceiling (`ticket_cache_max_entries`, `PVAULT_TICKET_CACHE_MAX_ENTRIES`).
    pub ticket_cache_max_entries: SourcedValue<ItemCountCeiling>,
    /// MCP `RoaringBitmap` handle cache byte ceiling (`mcp_result_cache_max_bytes`, `PVAULT_MCP_RESULT_CACHE_MAX_BYTES`).
    pub mcp_result_cache_max_bytes: SourcedValue<ByteBudget>,
    /// MCP `RoaringBitmap` handle cache item count ceiling (`mcp_result_cache_max_entries`, `PVAULT_MCP_RESULT_CACHE_MAX_ENTRIES`).
    pub mcp_result_cache_max_entries: SourcedValue<ItemCountCeiling>,
    /// Optional default vault or group identifier (`default_vault`, `PVAULT_DEFAULT_VAULT`).
    /// When `None` (`HardwareDefault`), `VaultRegistry` deterministically selects the smallest
    /// loaded `.pvault` by `(total_residues, lexicographical_name)` with zero hardcoded dataset filenames.
    pub default_vault: SourcedValue<Option<VaultIdentifier>>,
    /// Configured named vault groupings (`vault_groups`, `PVAULT_VAULT_GROUPS`), defaulting to `["all=*"]`.
    pub vault_groups: SourcedValue<Vec<VaultGroupSpec>>,
}

impl ServerResourceConfig {
    #[must_use]
    pub(super) fn from_hardware(topology: HardwareTopology) -> Self {
        let eff_mem = topology.effective_memory.as_u64();
        let mib = 1024 * 1024;

        let mem_threads = usize::try_from(eff_mem / (256 * mib)).unwrap_or(256).max(2);
        let max_in_flight_raw = topology.physical_cores.get().min(mem_threads).clamp(2, 256);
        let compute_max_in_flight = ThreadCount::new_const(max_in_flight_raw);
        let compute_max_queued_requests =
            ItemCountCeiling::new_const(max_in_flight_raw.saturating_mul(16).clamp(64, 512));
        let compute_max_queued_body_bytes =
            ByteBudget::new_const((eff_mem / 64).clamp(64 * mib, 256 * mib));
        let compute_queue_timeout_ms = ItemCountCeiling::new_const(15_000);

        let ticket_cache_bytes = ByteBudget::new_const((eff_mem / 32).clamp(32 * mib, 512 * mib));
        let mcp_cache_bytes = ByteBudget::new_const((eff_mem / 64).clamp(16 * mib, 256 * mib));

        Self {
            compute_max_in_flight: SourcedValue::hardware_default(compute_max_in_flight),
            compute_max_queued_requests: SourcedValue::hardware_default(
                compute_max_queued_requests,
            ),
            compute_max_queued_body_bytes: SourcedValue::hardware_default(
                compute_max_queued_body_bytes,
            ),
            compute_queue_timeout_ms: SourcedValue::hardware_default(compute_queue_timeout_ms),
            ticket_cache_max_bytes: SourcedValue::hardware_default(ticket_cache_bytes),
            ticket_cache_max_entries: SourcedValue::hardware_default(ItemCountCeiling::new_const(
                128,
            )),
            mcp_result_cache_max_bytes: SourcedValue::hardware_default(mcp_cache_bytes),
            mcp_result_cache_max_entries: SourcedValue::hardware_default(
                ItemCountCeiling::new_const(256),
            ),
            default_vault: SourcedValue::hardware_default(None),
            vault_groups: SourcedValue::hardware_default(vec![VaultGroupSpec::default_all()]),
        }
    }

    pub(super) fn clamp_guardrails(&mut self) {
        self.compute_max_in_flight.value = self
            .compute_max_in_flight
            .value
            .clamp_threads(ThreadCount::new_const(2), ThreadCount::new_const(256));
        self.compute_max_queued_requests.value =
            self.compute_max_queued_requests.value.clamp_items(
                ItemCountCeiling::new_const(16),
                ItemCountCeiling::new_const(16_384),
            );
        self.compute_max_queued_body_bytes.value = self
            .compute_max_queued_body_bytes
            .value
            .clamp_budget(ByteBudget::from_mib(8), ByteBudget::from_gib(2));
        self.compute_queue_timeout_ms.value = self.compute_queue_timeout_ms.value.clamp_items(
            ItemCountCeiling::new_const(1_000),
            ItemCountCeiling::new_const(120_000),
        );
        self.ticket_cache_max_bytes.value = self
            .ticket_cache_max_bytes
            .value
            .clamp_budget(ByteBudget::from_mib(8), ByteBudget::from_gib(8));
        self.ticket_cache_max_entries.value = self.ticket_cache_max_entries.value.clamp_items(
            ItemCountCeiling::new_const(4),
            ItemCountCeiling::new_const(16_384),
        );
        self.mcp_result_cache_max_bytes.value = self
            .mcp_result_cache_max_bytes
            .value
            .clamp_budget(ByteBudget::from_mib(4), ByteBudget::from_gib(4));
        self.mcp_result_cache_max_entries.value =
            self.mcp_result_cache_max_entries.value.clamp_items(
                ItemCountCeiling::new_const(8),
                ItemCountCeiling::new_const(65_536),
            );
    }
}

/// Explicit CLI overrides (`Layer 4: CliFlag`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CliResourceOverrides {
    pub config_path: Option<PathBuf>,
    pub compute_threads: Option<ThreadCount>,
    pub writer_encode_batch_bytes: Option<ByteBudget>,
}

/// Top-level resolved resource governance configuration.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PvaultResourceConfig {
    pub topology: HardwareTopology,
    pub config_file_path: Option<PathBuf>,
    pub ingest: IngestResourceConfig,
    pub query: QueryResourceConfig,
    pub server: ServerResourceConfig,
}

impl Default for PvaultResourceConfig {
    fn default() -> Self {
        Self::from_hardware(HardwareTopology::detect())
    }
}

impl PvaultResourceConfig {
    /// Derives all default budgets from hardware physics formulas.
    #[must_use]
    pub fn from_hardware(topology: HardwareTopology) -> Self {
        let cores = topology.physical_cores.get() as u64;
        let eff_mem = topology.effective_memory.as_u64();
        let l3_bytes = topology.l3_cache_bytes.as_u64();
        let mib = 1024 * 1024;
        let gib = 1024 * mib;

        let stream_lookahead = ByteBudget::new_const(
            (cores * 8 * mib)
                .clamp(32 * mib, 128 * mib)
                .min((eff_mem / 8).max(16 * mib)),
        );
        let orphan_batch_bytes =
            ByteBudget::new_const((16 * mib).min((eff_mem / 32).max(4 * mib)).max(4 * mib));
        let orphan_batch_entries = ItemCountCeiling::new_const(65_536);
        let in_mem_fastpath = ByteBudget::new_const((eff_mem / 16).clamp(128 * mib, 2 * gib));
        let pass2_batch_bytes = ByteBudget::new_const((cores * 4 * mib).clamp(16 * mib, 64 * mib));
        let pass2_batch_rows = ItemCountCeiling::new_const(262_144);
        let pass3_arena_max = ByteBudget::new_const((eff_mem / 8).clamp(256 * mib, 4 * gib));
        let writer_encode_bytes = ByteBudget::new_const(
            l3_bytes
                .saturating_mul(2)
                .clamp(24 * mib, 64 * mib)
                .min((eff_mem / 8).max(24 * mib)),
        );
        let writer_encode_clusters = ItemCountCeiling::new_const(16_384);
        let writer_encode_seqs = ItemCountCeiling::new_const(262_144);
        let header_page_bytes = ByteBudget::new_const((cores * 2 * mib).clamp(8 * mib, 32 * mib));
        let accession_run_bytes = ByteBudget::new_const((eff_mem / 32).clamp(64 * mib, 1024 * mib));
        let accession_run_entries = ItemCountCeiling::new_const(16_777_216);
        let syncmer_transpose_bytes =
            ByteBudget::new_const((eff_mem / 16).clamp(128 * mib, 1024 * mib));

        Self {
            topology,
            config_file_path: None,
            ingest: IngestResourceConfig {
                compute_threads: SourcedValue::hardware_default(topology.physical_cores),
                stream_lookahead_bytes: SourcedValue::hardware_default(stream_lookahead),
                orphan_header_batch_bytes: SourcedValue::hardware_default(orphan_batch_bytes),
                orphan_header_batch_max_entries: SourcedValue::hardware_default(
                    orphan_batch_entries,
                ),
                in_memory_fastpath_bytes: SourcedValue::hardware_default(in_mem_fastpath),
                pass2_spool_batch_bytes: SourcedValue::hardware_default(pass2_batch_bytes),
                pass2_spool_batch_max_rows: SourcedValue::hardware_default(pass2_batch_rows),
                pass3_bucket_arena_max_bytes: SourcedValue::hardware_default(pass3_arena_max),
                writer_encode_batch_bytes: SourcedValue::hardware_default(writer_encode_bytes),
                writer_encode_batch_max_clusters: SourcedValue::hardware_default(
                    writer_encode_clusters,
                ),
                writer_encode_batch_max_seqs: SourcedValue::hardware_default(writer_encode_seqs),
                header_page_batch_bytes: SourcedValue::hardware_default(header_page_bytes),
                accession_run_sort_bytes: SourcedValue::hardware_default(accession_run_bytes),
                accession_run_max_entries: SourcedValue::hardware_default(accession_run_entries),
                syncmer_transpose_bytes: SourcedValue::hardware_default(syncmer_transpose_bytes),
            },
            query: QueryResourceConfig {
                query_task_target_residues: SourcedValue::hardware_default(
                    ItemCountCeiling::new_const(16_384),
                ),
                multimer_decode_min_grain: SourcedValue::hardware_default(
                    ItemCountCeiling::new_const(8),
                ),
                max_exact_scan_candidates: SourcedValue::hardware_default(
                    ItemCountCeiling::new_const(DEFAULT_MAX_EXACT_SCAN_CANDIDATES_USIZE),
                ),
                max_exact_delta_candidates: SourcedValue::hardware_default(
                    ItemCountCeiling::new_const(DEFAULT_MAX_EXACT_DELTA_CANDIDATES_USIZE),
                ),
                max_description_scan_pages: SourcedValue::hardware_default(
                    ItemCountCeiling::new_const(1_048_576),
                ),
                max_accession_scan_buckets: SourcedValue::hardware_default(
                    ItemCountCeiling::new_const(524_288),
                ),
            },
            server: ServerResourceConfig::from_hardware(topology),
        }
    }

    /// Resolves the complete 4-layer configuration (`CLI > ENV > pvault.toml > HardwareDefault`).
    ///
    /// # Errors
    /// Returns [`ResourceConfigError`] if an explicitly specified config file or environment
    /// variable is malformed.
    pub fn load(cli: &CliResourceOverrides) -> Result<Self, ResourceConfigError> {
        let mut cfg = Self::from_hardware(HardwareTopology::detect());

        // Layer 2: ConfigFile (`--config <PATH>` > `PVAULT_CONFIG` > implicit `./pvault.toml`).
        let explicit_path = cli.config_path.clone().or_else(|| {
            std::env::var("PVAULT_CONFIG")
                .ok()
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty())
                .map(PathBuf::from)
        });

        if let Some(path) = explicit_path {
            let content = std::fs::read_to_string(&path).map_err(|e| ResourceConfigError::Io {
                path: path.clone(),
                reason: e.to_string(),
            })?;
            cfg.apply_toml_str(&content, &path)?;
            cfg.config_file_path = Some(path);
        } else {
            let implicit = Path::new("pvault.toml");
            if implicit.is_file() {
                let content =
                    std::fs::read_to_string(implicit).map_err(|e| ResourceConfigError::Io {
                        path: implicit.to_path_buf(),
                        reason: e.to_string(),
                    })?;
                cfg.apply_toml_str(&content, implicit)?;
                cfg.config_file_path = Some(implicit.to_path_buf());
            }
        }

        // Layer 3: Environment Variables (`PVAULT_*` / `RAYON_NUM_THREADS`).
        cfg.apply_env_vars()?;

        // Layer 4: Explicit CLI Flags.
        cfg.apply_cli_overrides(cli);
        cfg.clamp_all_guardrails();
        Ok(cfg)
    }

    /// Returns the process-wide resolved [`PvaultResourceConfig`], initializing it on first access.
    #[must_use]
    pub fn global() -> &'static Self {
        GLOBAL_RESOURCE_CONFIG
            .get_or_init(|| Self::load(&CliResourceOverrides::default()).unwrap_or_default())
    }

    /// Initializes the process-wide [`PvaultResourceConfig`] with explicit CLI overrides if not yet set.
    ///
    /// # Errors
    /// Returns [`ResourceConfigError`] if config file or environment parsing fails.
    pub fn init_global(cli: &CliResourceOverrides) -> Result<&'static Self, ResourceConfigError> {
        let loaded = Self::load(cli)?;
        let _ = GLOBAL_RESOURCE_CONFIG.set(loaded);
        Ok(Self::global())
    }

    /// Clamps every configured budget to safe architectural `[MIN, MAX]` bounds (`Axis 2`).
    pub fn clamp_all_guardrails(&mut self) {
        self.ingest.clamp_guardrails();
        self.query.clamp_guardrails();
        self.server.clamp_guardrails();
    }
}

#[derive(Copy, Clone, Debug, Default)]
struct ThreadQueryBudgetState {
    depth: u32,
    description_pages: u64,
    accession_buckets: u64,
    exact_scan_candidates: u64,
    exact_delta_candidates: u64,
}

std::thread_local! {
    static THREAD_QUERY_BUDGET: std::cell::Cell<ThreadQueryBudgetState> = const {
        std::cell::Cell::new(ThreadQueryBudgetState {
            depth: 0,
            description_pages: 0,
            accession_buckets: 0,
            exact_scan_candidates: 0,
            exact_delta_candidates: 0,
        })
    };
}

/// Thread-scoped cumulative query budget tracker (`INV-QUERY-BUDGET-ACCUMULATOR`).
///
/// Prevents a single query with multiple `OR` / `AND` clauses from multiplying per-call
/// scan budgets (`max_description_scan_pages`, `max_accession_scan_buckets`,
/// `max_exact_scan_candidates`, `max_exact_delta_candidates`) across branches.
#[derive(Debug)]
pub struct QueryBudgetScope;

/// RAII guard that resets the thread-local cumulative query budget counters when the
/// outermost `QueryBudgetScope::enter()` scope exits.
#[derive(Debug)]
pub struct QueryBudgetScopeGuard {
    _private: (),
}

impl Drop for QueryBudgetScopeGuard {
    #[inline]
    fn drop(&mut self) {
        THREAD_QUERY_BUDGET.with(|cell| {
            let mut st = cell.get();
            st.depth = st.depth.saturating_sub(1);
            if st.depth == 0 {
                st = ThreadQueryBudgetState::default();
            }
            cell.set(st);
        });
    }
}

impl QueryBudgetScope {
    /// Enters a query budget scope on the current thread, resetting cumulative counters
    /// when entering the outermost scope (`depth == 0`).
    #[inline]
    #[must_use]
    pub fn enter() -> QueryBudgetScopeGuard {
        THREAD_QUERY_BUDGET.with(|cell| {
            let mut st = cell.get();
            if st.depth == 0 {
                st = ThreadQueryBudgetState::default();
            }
            st.depth = st.depth.saturating_add(1);
            cell.set(st);
        });
        QueryBudgetScopeGuard { _private: () }
    }

    /// Accumulates `pages` into the active thread-local scope (if any) and returns the
    /// effective page count (`cumulative_pages` when inside a scope, or `pages` standalone).
    #[inline]
    #[must_use]
    pub fn accumulate_description_pages(pages: usize) -> usize {
        let add = pages as u64;
        THREAD_QUERY_BUDGET.with(|cell| {
            let mut st = cell.get();
            if st.depth == 0 {
                return pages;
            }
            st.description_pages = st.description_pages.saturating_add(add);
            cell.set(st);
            usize::try_from(st.description_pages).unwrap_or(usize::MAX)
        })
    }

    /// Accumulates `buckets` into the active thread-local scope (if any) and returns the
    /// effective bucket count (`cumulative_buckets` when inside a scope, or `buckets` standalone).
    #[inline]
    #[must_use]
    pub fn accumulate_accession_buckets(buckets: usize) -> usize {
        let add = buckets as u64;
        THREAD_QUERY_BUDGET.with(|cell| {
            let mut st = cell.get();
            if st.depth == 0 {
                return buckets;
            }
            st.accession_buckets = st.accession_buckets.saturating_add(add);
            cell.set(st);
            usize::try_from(st.accession_buckets).unwrap_or(usize::MAX)
        })
    }

    /// Accumulates `(total_cands, delta_cands)` into the active thread-local scope (if any)
    /// and returns `(effective_total_cands, effective_delta_cands)`.
    #[inline]
    #[must_use]
    pub fn accumulate_exact_scan_candidates(total_cands: u64, delta_cands: u64) -> (u64, u64) {
        THREAD_QUERY_BUDGET.with(|cell| {
            let mut st = cell.get();
            if st.depth == 0 {
                return (total_cands, delta_cands);
            }
            st.exact_scan_candidates = st.exact_scan_candidates.saturating_add(total_cands);
            st.exact_delta_candidates = st.exact_delta_candidates.saturating_add(delta_cands);
            cell.set(st);
            (st.exact_scan_candidates, st.exact_delta_candidates)
        })
    }
}
