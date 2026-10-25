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

use core::fmt;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use pvault_core::types::{
    ByteBudget, ConfigSource, DualBatchTrigger, ItemCountCeiling, SourcedValue, ThreadCount,
    VaultGroupSpec, VaultIdentifier,
};
use serde::{Deserialize, Serialize};

use crate::runtime::physical_core_count;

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
}

/// Query and export pipeline resource parameters (`[query]` section in `pvault.toml`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct QueryResourceConfig {
    /// Target residue work per Rayon task (`query_task_target_residues`, `PVAULT_QUERY_TASK_TARGET_RESIDUES`).
    pub query_task_target_residues: SourcedValue<ItemCountCeiling>,
    /// Minimum Rayon grain size for multimer paired row decode (`multimer_decode_min_grain`).
    pub multimer_decode_min_grain: SourcedValue<ItemCountCeiling>,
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
}

/// Server & MCP in-memory cache ceilings and dataset routing (`[server]` section in `pvault.toml`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ServerResourceConfig {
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
        let accession_run_bytes = ByteBudget::new_const((eff_mem / 32).clamp(64 * mib, 512 * mib));
        let accession_run_entries = ItemCountCeiling::new_const(16_777_216);
        let syncmer_transpose_bytes =
            ByteBudget::new_const((eff_mem / 16).clamp(128 * mib, 1024 * mib));

        let ticket_cache_bytes = ByteBudget::new_const((eff_mem / 32).clamp(32 * mib, 512 * mib));
        let mcp_cache_bytes = ByteBudget::new_const((eff_mem / 64).clamp(16 * mib, 256 * mib));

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
            },
            server: ServerResourceConfig {
                ticket_cache_max_bytes: SourcedValue::hardware_default(ticket_cache_bytes),
                ticket_cache_max_entries: SourcedValue::hardware_default(
                    ItemCountCeiling::new_const(128),
                ),
                mcp_result_cache_max_bytes: SourcedValue::hardware_default(mcp_cache_bytes),
                mcp_result_cache_max_entries: SourcedValue::hardware_default(
                    ItemCountCeiling::new_const(256),
                ),
                default_vault: SourcedValue::hardware_default(None),
                vault_groups: SourcedValue::hardware_default(vec![VaultGroupSpec::default_all()]),
            },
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

    /// Parses and applies a `pvault.toml` document (`Layer 2: ConfigFile`).
    ///
    /// # Errors
    /// Returns [`ResourceConfigError`] if syntax, keys, or values are invalid.
    pub fn apply_toml_str(
        &mut self,
        content: &str,
        path: &Path,
    ) -> Result<(), ResourceConfigError> {
        let mut current_section = String::new();
        let origin = path.display().to_string();

        for (idx, raw_line) in content.lines().enumerate() {
            let line_no = idx + 1;
            let without_comment = strip_toml_comment(raw_line);
            let line = without_comment.trim();
            if line.is_empty() {
                continue;
            }
            if line.starts_with('[') && line.ends_with(']') {
                current_section = line[1..line.len() - 1].trim().to_ascii_lowercase();
                if !matches!(current_section.as_str(), "ingest" | "query" | "server") {
                    return Err(ResourceConfigError::TomlSyntax {
                        path: path.to_path_buf(),
                        line: line_no,
                        reason: format!(
                            "unknown section `[{current_section}]` (expected [ingest], [query], or [server])"
                        ),
                    });
                }
                continue;
            }
            let Some((raw_key, raw_val)) = line.split_once('=') else {
                return Err(ResourceConfigError::TomlSyntax {
                    path: path.to_path_buf(),
                    line: line_no,
                    reason: "expected `key = value` assignment".to_owned(),
                });
            };
            let key = raw_key.trim().to_ascii_lowercase();
            let val = unquote_toml_value(raw_val.trim());
            let qualified = if current_section.is_empty() {
                key
            } else {
                format!("{current_section}.{key}")
            };
            self.apply_key_value(&qualified, val, ConfigSource::ConfigFile, &origin)?;
        }
        self.clamp_all_guardrails();
        Ok(())
    }

    /// Applies `PVAULT_*` environment variable overrides (`Layer 3: EnvVar`).
    ///
    /// # Errors
    /// Returns [`ResourceConfigError`] if any set `PVAULT_*` variable has an invalid value.
    pub fn apply_env_vars(&mut self) -> Result<(), ResourceConfigError> {
        for &(env_name, canonical_key) in ENV_KEY_MAPPINGS {
            if let Ok(raw_val) = std::env::var(env_name) {
                let trimmed = raw_val.trim();
                if !trimmed.is_empty() {
                    self.apply_key_value(
                        canonical_key,
                        trimmed,
                        ConfigSource::EnvVar,
                        &format!("env:{env_name}"),
                    )?;
                }
            }
        }
        self.clamp_all_guardrails();
        Ok(())
    }

    /// Applies explicit CLI flag overrides (`Layer 4: CliFlag`).
    pub fn apply_cli_overrides(&mut self, cli: &CliResourceOverrides) {
        if let Some(threads) = cli.compute_threads {
            self.ingest
                .compute_threads
                .apply_override(threads, ConfigSource::CliFlag);
        }
        if let Some(encode_bytes) = cli.writer_encode_batch_bytes {
            self.ingest
                .writer_encode_batch_bytes
                .apply_override(encode_bytes, ConfigSource::CliFlag);
        }
        self.clamp_all_guardrails();
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Exhaustive flat dispatch table across all [ingest], [query], and [server] config keys"
    )]
    fn apply_key_value(
        &mut self,
        key: &str,
        raw_val: &str,
        source: ConfigSource,
        origin: &str,
    ) -> Result<(), ResourceConfigError> {
        let parse_bytes = |v: &str| -> Result<ByteBudget, ResourceConfigError> {
            v.parse::<ByteBudget>()
                .map_err(|e| ResourceConfigError::InvalidValue {
                    origin: origin.to_owned(),
                    key: key.to_owned(),
                    reason: e.reason.to_owned(),
                })
        };
        let parse_items = |v: &str| -> Result<ItemCountCeiling, ResourceConfigError> {
            v.parse::<ItemCountCeiling>()
                .map_err(|e| ResourceConfigError::InvalidValue {
                    origin: origin.to_owned(),
                    key: key.to_owned(),
                    reason: e.reason.to_owned(),
                })
        };
        let parse_threads = |v: &str| -> Result<ThreadCount, ResourceConfigError> {
            v.parse::<ThreadCount>()
                .map_err(|e| ResourceConfigError::InvalidValue {
                    origin: origin.to_owned(),
                    key: key.to_owned(),
                    reason: e.reason.to_owned(),
                })
        };

        match key {
            "compute_threads" | "ingest.compute_threads" | "threads" | "ingest.threads" => {
                self.ingest
                    .compute_threads
                    .apply_override(parse_threads(raw_val)?, source);
            }
            "stream_lookahead_bytes" | "ingest.stream_lookahead_bytes" => {
                self.ingest
                    .stream_lookahead_bytes
                    .apply_override(parse_bytes(raw_val)?, source);
            }
            "orphan_header_batch_bytes" | "ingest.orphan_header_batch_bytes" => {
                self.ingest
                    .orphan_header_batch_bytes
                    .apply_override(parse_bytes(raw_val)?, source);
            }
            "orphan_header_batch_max_entries" | "ingest.orphan_header_batch_max_entries" => {
                self.ingest
                    .orphan_header_batch_max_entries
                    .apply_override(parse_items(raw_val)?, source);
            }
            "in_memory_fastpath_bytes" | "ingest.in_memory_fastpath_bytes" => {
                self.ingest
                    .in_memory_fastpath_bytes
                    .apply_override(parse_bytes(raw_val)?, source);
            }
            "pass2_spool_batch_bytes" | "ingest.pass2_spool_batch_bytes" => {
                self.ingest
                    .pass2_spool_batch_bytes
                    .apply_override(parse_bytes(raw_val)?, source);
            }
            "pass2_spool_batch_max_rows" | "ingest.pass2_spool_batch_max_rows" => {
                self.ingest
                    .pass2_spool_batch_max_rows
                    .apply_override(parse_items(raw_val)?, source);
            }
            "pass3_bucket_arena_max_bytes" | "ingest.pass3_bucket_arena_max_bytes" => {
                self.ingest
                    .pass3_bucket_arena_max_bytes
                    .apply_override(parse_bytes(raw_val)?, source);
            }
            "writer_encode_batch_bytes"
            | "ingest.writer_encode_batch_bytes"
            | "encode_batch_bytes"
            | "ingest.encode_batch_bytes" => {
                self.ingest
                    .writer_encode_batch_bytes
                    .apply_override(parse_bytes(raw_val)?, source);
            }
            "writer_encode_batch_max_clusters" | "ingest.writer_encode_batch_max_clusters" => {
                self.ingest
                    .writer_encode_batch_max_clusters
                    .apply_override(parse_items(raw_val)?, source);
            }
            "writer_encode_batch_max_seqs" | "ingest.writer_encode_batch_max_seqs" => {
                self.ingest
                    .writer_encode_batch_max_seqs
                    .apply_override(parse_items(raw_val)?, source);
            }
            "header_page_batch_bytes" | "ingest.header_page_batch_bytes" => {
                self.ingest
                    .header_page_batch_bytes
                    .apply_override(parse_bytes(raw_val)?, source);
            }
            "accession_run_sort_bytes" | "ingest.accession_run_sort_bytes" => {
                self.ingest
                    .accession_run_sort_bytes
                    .apply_override(parse_bytes(raw_val)?, source);
            }
            "accession_run_max_entries" | "ingest.accession_run_max_entries" => {
                self.ingest
                    .accession_run_max_entries
                    .apply_override(parse_items(raw_val)?, source);
            }
            "syncmer_transpose_bytes" | "ingest.syncmer_transpose_bytes" => {
                self.ingest
                    .syncmer_transpose_bytes
                    .apply_override(parse_bytes(raw_val)?, source);
            }
            "query_task_target_residues" | "query.query_task_target_residues" => {
                self.query
                    .query_task_target_residues
                    .apply_override(parse_items(raw_val)?, source);
            }
            "multimer_decode_min_grain" | "query.multimer_decode_min_grain" => {
                self.query
                    .multimer_decode_min_grain
                    .apply_override(parse_items(raw_val)?, source);
            }
            "ticket_cache_max_bytes" | "server.ticket_cache_max_bytes" => {
                self.server
                    .ticket_cache_max_bytes
                    .apply_override(parse_bytes(raw_val)?, source);
            }
            "ticket_cache_max_entries" | "server.ticket_cache_max_entries" => {
                self.server
                    .ticket_cache_max_entries
                    .apply_override(parse_items(raw_val)?, source);
            }
            "mcp_result_cache_max_bytes" | "server.mcp_result_cache_max_bytes" => {
                self.server
                    .mcp_result_cache_max_bytes
                    .apply_override(parse_bytes(raw_val)?, source);
            }
            "mcp_result_cache_max_entries" | "server.mcp_result_cache_max_entries" => {
                self.server
                    .mcp_result_cache_max_entries
                    .apply_override(parse_items(raw_val)?, source);
            }
            "default_vault" | "server.default_vault" => {
                let parsed = VaultIdentifier::new(raw_val).map_err(|e| {
                    ResourceConfigError::InvalidValue {
                        origin: origin.to_owned(),
                        key: key.to_owned(),
                        reason: e.reason.to_owned(),
                    }
                })?;
                self.server
                    .default_vault
                    .apply_override(Some(parsed), source);
            }
            "vault_groups" | "server.vault_groups" => {
                let parsed = VaultGroupSpec::parse_list(raw_val).map_err(|e| {
                    ResourceConfigError::InvalidValue {
                        origin: origin.to_owned(),
                        key: key.to_owned(),
                        reason: e.reason.to_owned(),
                    }
                })?;
                self.server.vault_groups.apply_override(parsed, source);
            }
            _ => {
                return Err(ResourceConfigError::UnknownKey {
                    origin: origin.to_owned(),
                    key: key.to_owned(),
                });
            }
        }
        Ok(())
    }

    /// Clamps every configured budget to safe architectural `[MIN, MAX]` bounds (`Axis 2`).
    #[expect(
        clippy::too_many_lines,
        reason = "Flat per-field [MIN, MAX] guardrail clamping across ingest, query, and server budgets"
    )]
    pub fn clamp_all_guardrails(&mut self) {
        self.ingest.compute_threads.value = self
            .ingest
            .compute_threads
            .value
            .clamp_threads(ThreadCount::new_const(1), ThreadCount::new_const(256));
        self.ingest.stream_lookahead_bytes.value = self
            .ingest
            .stream_lookahead_bytes
            .value
            .clamp_budget(ByteBudget::from_mib(2), ByteBudget::from_mib(512));
        self.ingest.orphan_header_batch_bytes.value = self
            .ingest
            .orphan_header_batch_bytes
            .value
            .clamp_budget(ByteBudget::from_kib(256), ByteBudget::from_mib(64));
        self.ingest.orphan_header_batch_max_entries.value = self
            .ingest
            .orphan_header_batch_max_entries
            .value
            .clamp_items(
                ItemCountCeiling::new_const(256),
                ItemCountCeiling::new_const(1_048_576),
            );
        self.ingest.in_memory_fastpath_bytes.value = self
            .ingest
            .in_memory_fastpath_bytes
            .value
            .clamp_budget(ByteBudget::from_mib(16), ByteBudget::from_gib(16));
        self.ingest.pass2_spool_batch_bytes.value = self
            .ingest
            .pass2_spool_batch_bytes
            .value
            .clamp_budget(ByteBudget::from_mib(2), ByteBudget::from_mib(512));
        self.ingest.pass2_spool_batch_max_rows.value =
            self.ingest.pass2_spool_batch_max_rows.value.clamp_items(
                ItemCountCeiling::new_const(1024),
                ItemCountCeiling::new_const(4_194_304),
            );
        self.ingest.pass3_bucket_arena_max_bytes.value = self
            .ingest
            .pass3_bucket_arena_max_bytes
            .value
            .clamp_budget(ByteBudget::from_mib(64), ByteBudget::from_gib(16));
        self.ingest.writer_encode_batch_bytes.value = self
            .ingest
            .writer_encode_batch_bytes
            .value
            .clamp_budget(ByteBudget::from_mib(1), ByteBudget::from_gib(1));
        self.ingest.writer_encode_batch_max_clusters.value = self
            .ingest
            .writer_encode_batch_max_clusters
            .value
            .clamp_items(
                ItemCountCeiling::new_const(64),
                ItemCountCeiling::new_const(262_144),
            );
        self.ingest.writer_encode_batch_max_seqs.value =
            self.ingest.writer_encode_batch_max_seqs.value.clamp_items(
                ItemCountCeiling::new_const(256),
                ItemCountCeiling::new_const(4_194_304),
            );
        self.ingest.header_page_batch_bytes.value = self
            .ingest
            .header_page_batch_bytes
            .value
            .clamp_budget(ByteBudget::from_mib(1), ByteBudget::from_mib(128));
        self.ingest.accession_run_sort_bytes.value = self
            .ingest
            .accession_run_sort_bytes
            .value
            .clamp_budget(ByteBudget::from_mib(16), ByteBudget::from_gib(4));
        self.ingest.accession_run_max_entries.value =
            self.ingest.accession_run_max_entries.value.clamp_items(
                ItemCountCeiling::new_const(65_536),
                ItemCountCeiling::new_const(134_217_728),
            );
        self.ingest.syncmer_transpose_bytes.value = self
            .ingest
            .syncmer_transpose_bytes
            .value
            .clamp_budget(ByteBudget::from_mib(64), ByteBudget::from_gib(4));

        self.query.query_task_target_residues.value =
            self.query.query_task_target_residues.value.clamp_items(
                ItemCountCeiling::new_const(512),
                ItemCountCeiling::new_const(1_048_576),
            );
        self.query.multimer_decode_min_grain.value =
            self.query.multimer_decode_min_grain.value.clamp_items(
                ItemCountCeiling::new_const(1),
                ItemCountCeiling::new_const(512),
            );

        self.server.ticket_cache_max_bytes.value = self
            .server
            .ticket_cache_max_bytes
            .value
            .clamp_budget(ByteBudget::from_mib(8), ByteBudget::from_gib(8));
        self.server.ticket_cache_max_entries.value =
            self.server.ticket_cache_max_entries.value.clamp_items(
                ItemCountCeiling::new_const(4),
                ItemCountCeiling::new_const(16_384),
            );
        self.server.mcp_result_cache_max_bytes.value = self
            .server
            .mcp_result_cache_max_bytes
            .value
            .clamp_budget(ByteBudget::from_mib(4), ByteBudget::from_gib(4));
        self.server.mcp_result_cache_max_entries.value =
            self.server.mcp_result_cache_max_entries.value.clamp_items(
                ItemCountCeiling::new_const(8),
                ItemCountCeiling::new_const(65_536),
            );
    }
}

const ENV_KEY_MAPPINGS: &[(&str, &str)] = &[
    ("RAYON_NUM_THREADS", "ingest.compute_threads"),
    ("PVAULT_THREADS", "ingest.compute_threads"),
    (
        "PVAULT_STREAM_LOOKAHEAD_BYTES",
        "ingest.stream_lookahead_bytes",
    ),
    (
        "PVAULT_ORPHAN_HEADER_BATCH_BYTES",
        "ingest.orphan_header_batch_bytes",
    ),
    (
        "PVAULT_ORPHAN_HEADER_BATCH_MAX_ENTRIES",
        "ingest.orphan_header_batch_max_entries",
    ),
    (
        "PVAULT_IN_MEMORY_FASTPATH_BYTES",
        "ingest.in_memory_fastpath_bytes",
    ),
    (
        "PVAULT_PASS2_SPOOL_BATCH_BYTES",
        "ingest.pass2_spool_batch_bytes",
    ),
    (
        "PVAULT_PASS2_SPOOL_BATCH_MAX_ROWS",
        "ingest.pass2_spool_batch_max_rows",
    ),
    (
        "PVAULT_PASS3_BUCKET_ARENA_MAX_BYTES",
        "ingest.pass3_bucket_arena_max_bytes",
    ),
    (
        "PVAULT_ENCODE_BATCH_BYTES",
        "ingest.writer_encode_batch_bytes",
    ),
    (
        "PVAULT_WRITER_ENCODE_BATCH_BYTES",
        "ingest.writer_encode_batch_bytes",
    ),
    (
        "PVAULT_ENCODE_BATCH_MAX_CLUSTERS",
        "ingest.writer_encode_batch_max_clusters",
    ),
    (
        "PVAULT_ENCODE_BATCH_MAX_SEQS",
        "ingest.writer_encode_batch_max_seqs",
    ),
    (
        "PVAULT_HEADER_PAGE_BATCH_BYTES",
        "ingest.header_page_batch_bytes",
    ),
    (
        "PVAULT_ACCESSION_RUN_SORT_BYTES",
        "ingest.accession_run_sort_bytes",
    ),
    (
        "PVAULT_ACCESSION_RUN_MAX_ENTRIES",
        "ingest.accession_run_max_entries",
    ),
    (
        "PVAULT_SYNCMER_TRANSPOSE_BYTES",
        "ingest.syncmer_transpose_bytes",
    ),
    (
        "PVAULT_QUERY_TASK_TARGET_RESIDUES",
        "query.query_task_target_residues",
    ),
    (
        "PVAULT_MULTIMER_DECODE_MIN_GRAIN",
        "query.multimer_decode_min_grain",
    ),
    (
        "PVAULT_TICKET_CACHE_MAX_BYTES",
        "server.ticket_cache_max_bytes",
    ),
    (
        "PVAULT_TICKET_CACHE_MAX_ENTRIES",
        "server.ticket_cache_max_entries",
    ),
    (
        "PVAULT_MCP_RESULT_CACHE_MAX_BYTES",
        "server.mcp_result_cache_max_bytes",
    ),
    (
        "PVAULT_MCP_RESULT_CACHE_MAX_ENTRIES",
        "server.mcp_result_cache_max_entries",
    ),
    ("PVAULT_DEFAULT_VAULT", "server.default_vault"),
    ("PVAULT_VAULT_GROUPS", "server.vault_groups"),
];

fn strip_toml_comment(line: &str) -> &str {
    let mut in_quotes = false;
    for (idx, ch) in line.char_indices() {
        if ch == '"' || ch == '\'' {
            in_quotes = !in_quotes;
        } else if ch == '#' && !in_quotes {
            return &line[..idx];
        }
    }
    line
}

fn unquote_toml_value(raw: &str) -> &str {
    if raw.len() >= 2
        && ((raw.starts_with('"') && raw.ends_with('"'))
            || (raw.starts_with('\'') && raw.ends_with('\'')))
    {
        &raw[1..raw.len() - 1]
    } else {
        raw
    }
}

fn read_cgroup_memory_max() -> Option<ByteBudget> {
    let raw = std::fs::read_to_string("/sys/fs/cgroup/memory.max").ok()?;
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == "max" {
        return None;
    }
    let bytes = trimmed.parse::<u64>().ok()?;
    // Ignore sentinel values near u64::MAX
    if bytes == 0 || bytes >= (1_u64 << 60) {
        return None;
    }
    ByteBudget::new(bytes)
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "Cgroup CPU quota ratio is clamped to small positive core counts"
)]
fn read_cgroup_cpu_quota() -> Option<usize> {
    let raw = std::fs::read_to_string("/sys/fs/cgroup/cpu.max").ok()?;
    let mut parts = raw.split_whitespace();
    let quota_str = parts.next()?;
    let period_str = parts.next().unwrap_or("100000");
    if quota_str == "max" {
        return None;
    }
    let quota = quota_str.parse::<u64>().ok()?;
    let period = period_str.parse::<u64>().ok()?.max(1);
    let cpus = quota.div_ceil(period).max(1) as usize;
    Some(cpus)
}

fn read_proc_meminfo() -> (ByteBudget, ByteBudget) {
    let fallback_total = ByteBudget::from_gib(8);
    let fallback_avail = ByteBudget::from_gib(6);
    let Ok(content) = std::fs::read_to_string("/proc/meminfo") else {
        return (fallback_total, fallback_avail);
    };
    let mut total_kib: Option<u64> = None;
    let mut avail_kib: Option<u64> = None;
    for line in content.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            total_kib = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse::<u64>().ok());
        } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
            avail_kib = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse::<u64>().ok());
        }
        if total_kib.is_some() && avail_kib.is_some() {
            break;
        }
    }
    let total = total_kib
        .and_then(|k| ByteBudget::new(k.saturating_mul(1024)))
        .unwrap_or(fallback_total);
    let avail = avail_kib
        .and_then(|k| ByteBudget::new(k.saturating_mul(1024)))
        .unwrap_or_else(|| ByteBudget::new_const((total.as_u64() * 3) / 4));
    (total, avail)
}

fn read_l3_cache_bytes() -> Option<ByteBudget> {
    for index in [3, 2] {
        let path = format!("/sys/devices/system/cpu/cpu0/cache/index{index}/size");
        if let Ok(raw) = std::fs::read_to_string(path)
            && let Ok(budget) = raw.trim().parse::<ByteBudget>()
        {
            return Some(budget);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hardware_formulas_scale_deterministically() {
        let topo = HardwareTopology {
            physical_cores: ThreadCount::new_const(8),
            logical_threads: ThreadCount::new_const(16),
            host_total_memory: ByteBudget::from_gib(32),
            host_available_memory: ByteBudget::from_gib(28),
            cgroup_memory_max: None,
            effective_memory: ByteBudget::from_gib(28),
            l3_cache_bytes: ByteBudget::from_mib(16),
        };
        let cfg = PvaultResourceConfig::from_hardware(topo);
        assert_eq!(cfg.ingest.compute_threads.get().get(), 8);
        assert_eq!(
            cfg.ingest.stream_lookahead_bytes.get(),
            ByteBudget::from_mib(64)
        );
        assert_eq!(
            cfg.ingest.orphan_header_batch_bytes.get(),
            ByteBudget::from_mib(16)
        );
        assert_eq!(
            cfg.ingest.orphan_header_batch_max_entries.get().get(),
            65_536
        );
        assert_eq!(
            cfg.ingest.writer_encode_batch_bytes.get(),
            ByteBudget::from_mib(32)
        );
        assert_eq!(
            cfg.ingest.pass2_spool_batch_bytes.get(),
            ByteBudget::from_mib(32)
        );
        assert_eq!(
            cfg.ingest.header_page_batch_bytes.get(),
            ByteBudget::from_mib(16)
        );
        assert_eq!(cfg.ingest.header_page_wave_limit(), 512);
        assert_eq!(
            cfg.ingest.syncmer_transpose_bytes.get(),
            ByteBudget::from_mib(1024)
        );
    }

    #[test]
    fn toml_and_cli_precedence_and_guardrails() {
        let mut cfg = PvaultResourceConfig::default();
        let toml_doc = r#"
            # Sample pvault.toml
            [ingest]
            compute_threads = 12
            writer_encode_batch_bytes = "96MiB"
            syncmer_transpose_bytes = "768MiB"

            [query]
            query_task_target_residues = 32768

            [server]
            ticket_cache_max_bytes = "128MiB"
            ticket_cache_max_entries = 64
        "#;
        cfg.apply_toml_str(toml_doc, Path::new("pvault.toml"))
            .unwrap();
        assert_eq!(cfg.ingest.compute_threads.get().get(), 12);
        assert_eq!(cfg.ingest.compute_threads.source, ConfigSource::ConfigFile);
        assert_eq!(
            cfg.ingest.writer_encode_batch_bytes.get(),
            ByteBudget::from_mib(96)
        );
        assert_eq!(
            cfg.ingest.syncmer_transpose_bytes.get(),
            ByteBudget::from_mib(768)
        );
        assert_eq!(cfg.query.query_task_target_residues.get().get(), 32_768);
        assert_eq!(
            cfg.server.ticket_cache_max_bytes.get(),
            ByteBudget::from_mib(128)
        );

        // CLI overrides must win over ConfigFile.
        let cli = CliResourceOverrides {
            config_path: None,
            compute_threads: Some(ThreadCount::new_const(6)),
            writer_encode_batch_bytes: Some(ByteBudget::from_mib(48)),
        };
        cfg.apply_cli_overrides(&cli);
        assert_eq!(cfg.ingest.compute_threads.get().get(), 6);
        assert_eq!(cfg.ingest.compute_threads.source, ConfigSource::CliFlag);
        assert_eq!(
            cfg.ingest.writer_encode_batch_bytes.get(),
            ByteBudget::from_mib(48)
        );
        assert_eq!(
            cfg.ingest.writer_encode_batch_bytes.source,
            ConfigSource::CliFlag
        );
    }

    #[test]
    fn default_vault_and_vault_groups_parsing() {
        let mut cfg = PvaultResourceConfig::default();
        assert_eq!(cfg.server.default_vault.as_ref(), &None);
        assert_eq!(
            cfg.server.default_vault.source,
            ConfigSource::HardwareDefault
        );
        assert_eq!(
            cfg.server.vault_groups.as_ref(),
            &vec![VaultGroupSpec::default_all()]
        );

        let toml_doc = r#"
            [server]
            default_vault = "colabfold"
            vault_groups = "all=*;colabfold=uniref30_2302.pvault,colabfold_envdb_202108.pvault;curated=pfam_a_seed.pvault"
        "#;
        cfg.apply_toml_str(toml_doc, Path::new("pvault.toml"))
            .unwrap();
        assert_eq!(
            cfg.server
                .default_vault
                .as_ref()
                .as_ref()
                .map(VaultIdentifier::as_str),
            Some("colabfold")
        );
        assert_eq!(cfg.server.default_vault.source, ConfigSource::ConfigFile);
        assert_eq!(cfg.server.vault_groups.as_ref().len(), 3);
        assert_eq!(cfg.server.vault_groups.as_ref()[0].name.as_str(), "all");
        assert_eq!(
            cfg.server.vault_groups.as_ref()[1].name.as_str(),
            "colabfold"
        );
        assert_eq!(cfg.server.vault_groups.as_ref()[2].name.as_str(), "curated");
    }
}
