//! Layer 2 (`pvault.toml`), Layer 3 (`PVAULT_*` ENV), Layer 4 (CLI) Parsing & Linux Hardware Probes (`pvault_storage::config::parser`).

use std::path::Path;

use pvault_core::types::{
    ByteBudget, ConfigSource, ItemCountCeiling, ThreadCount, VaultGroupSpec, VaultIdentifier,
};

use super::{
    CliResourceOverrides, IngestResourceConfig, PvaultResourceConfig, QueryResourceConfig,
    ResourceConfigError, ServerResourceConfig,
};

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
        "PVAULT_MAX_EXACT_MOTIF_CANDIDATES",
        "query.max_exact_motif_candidates",
    ),
    (
        "PVAULT_MAX_EXACT_MOTIF_DELTA_CANDIDATES",
        "query.max_exact_motif_delta_candidates",
    ),
    (
        "PVAULT_MAX_DESCRIPTION_SCAN_PAGES",
        "query.max_description_scan_pages",
    ),
    (
        "PVAULT_MAX_ACCESSION_SCAN_BUCKETS",
        "query.max_accession_scan_buckets",
    ),
    (
        "PVAULT_COMPUTE_MAX_IN_FLIGHT",
        "server.compute_max_in_flight",
    ),
    (
        "PVAULT_COMPUTE_MAX_QUEUED_REQUESTS",
        "server.compute_max_queued_requests",
    ),
    (
        "PVAULT_COMPUTE_MAX_QUEUED_BODY_BYTES",
        "server.compute_max_queued_body_bytes",
    ),
    (
        "PVAULT_COMPUTE_QUEUE_TIMEOUT_MS",
        "server.compute_queue_timeout_ms",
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

#[inline]
fn parse_byte_budget(
    key: &str,
    raw_val: &str,
    origin: &str,
) -> Result<ByteBudget, ResourceConfigError> {
    raw_val
        .parse::<ByteBudget>()
        .map_err(|e| ResourceConfigError::InvalidValue {
            origin: origin.to_owned(),
            key: key.to_owned(),
            reason: e.reason.to_owned(),
        })
}

#[inline]
fn parse_item_ceiling(
    key: &str,
    raw_val: &str,
    origin: &str,
) -> Result<ItemCountCeiling, ResourceConfigError> {
    raw_val
        .parse::<ItemCountCeiling>()
        .map_err(|e| ResourceConfigError::InvalidValue {
            origin: origin.to_owned(),
            key: key.to_owned(),
            reason: e.reason.to_owned(),
        })
}

#[inline]
fn parse_thread_count(
    key: &str,
    raw_val: &str,
    origin: &str,
) -> Result<ThreadCount, ResourceConfigError> {
    raw_val
        .parse::<ThreadCount>()
        .map_err(|e| ResourceConfigError::InvalidValue {
            origin: origin.to_owned(),
            key: key.to_owned(),
            reason: e.reason.to_owned(),
        })
}

impl IngestResourceConfig {
    fn try_apply_key(
        &mut self,
        key: &str,
        raw_val: &str,
        source: ConfigSource,
        origin: &str,
    ) -> Result<bool, ResourceConfigError> {
        match key {
            "compute_threads" | "ingest.compute_threads" | "threads" | "ingest.threads" => {
                self.compute_threads
                    .apply_override(parse_thread_count(key, raw_val, origin)?, source);
            }
            "stream_lookahead_bytes" | "ingest.stream_lookahead_bytes" => {
                self.stream_lookahead_bytes
                    .apply_override(parse_byte_budget(key, raw_val, origin)?, source);
            }
            "orphan_header_batch_bytes" | "ingest.orphan_header_batch_bytes" => {
                self.orphan_header_batch_bytes
                    .apply_override(parse_byte_budget(key, raw_val, origin)?, source);
            }
            "orphan_header_batch_max_entries" | "ingest.orphan_header_batch_max_entries" => {
                self.orphan_header_batch_max_entries
                    .apply_override(parse_item_ceiling(key, raw_val, origin)?, source);
            }
            "in_memory_fastpath_bytes" | "ingest.in_memory_fastpath_bytes" => {
                self.in_memory_fastpath_bytes
                    .apply_override(parse_byte_budget(key, raw_val, origin)?, source);
            }
            "pass2_spool_batch_bytes" | "ingest.pass2_spool_batch_bytes" => {
                self.pass2_spool_batch_bytes
                    .apply_override(parse_byte_budget(key, raw_val, origin)?, source);
            }
            "pass2_spool_batch_max_rows" | "ingest.pass2_spool_batch_max_rows" => {
                self.pass2_spool_batch_max_rows
                    .apply_override(parse_item_ceiling(key, raw_val, origin)?, source);
            }
            "pass3_bucket_arena_max_bytes" | "ingest.pass3_bucket_arena_max_bytes" => {
                self.pass3_bucket_arena_max_bytes
                    .apply_override(parse_byte_budget(key, raw_val, origin)?, source);
            }
            "writer_encode_batch_bytes"
            | "ingest.writer_encode_batch_bytes"
            | "encode_batch_bytes"
            | "ingest.encode_batch_bytes" => {
                self.writer_encode_batch_bytes
                    .apply_override(parse_byte_budget(key, raw_val, origin)?, source);
            }
            "writer_encode_batch_max_clusters" | "ingest.writer_encode_batch_max_clusters" => {
                self.writer_encode_batch_max_clusters
                    .apply_override(parse_item_ceiling(key, raw_val, origin)?, source);
            }
            "writer_encode_batch_max_seqs" | "ingest.writer_encode_batch_max_seqs" => {
                self.writer_encode_batch_max_seqs
                    .apply_override(parse_item_ceiling(key, raw_val, origin)?, source);
            }
            "header_page_batch_bytes" | "ingest.header_page_batch_bytes" => {
                self.header_page_batch_bytes
                    .apply_override(parse_byte_budget(key, raw_val, origin)?, source);
            }
            "accession_run_sort_bytes" | "ingest.accession_run_sort_bytes" => {
                self.accession_run_sort_bytes
                    .apply_override(parse_byte_budget(key, raw_val, origin)?, source);
            }
            "accession_run_max_entries" | "ingest.accession_run_max_entries" => {
                self.accession_run_max_entries
                    .apply_override(parse_item_ceiling(key, raw_val, origin)?, source);
            }
            "syncmer_transpose_bytes" | "ingest.syncmer_transpose_bytes" => {
                self.syncmer_transpose_bytes
                    .apply_override(parse_byte_budget(key, raw_val, origin)?, source);
            }
            _ => return Ok(false),
        }
        Ok(true)
    }
}

impl QueryResourceConfig {
    fn try_apply_key(
        &mut self,
        key: &str,
        raw_val: &str,
        source: ConfigSource,
        origin: &str,
    ) -> Result<bool, ResourceConfigError> {
        match key {
            "query_task_target_residues" | "query.query_task_target_residues" => {
                self.query_task_target_residues
                    .apply_override(parse_item_ceiling(key, raw_val, origin)?, source);
            }
            "multimer_decode_min_grain" | "query.multimer_decode_min_grain" => {
                self.multimer_decode_min_grain
                    .apply_override(parse_item_ceiling(key, raw_val, origin)?, source);
            }
            "max_exact_motif_candidates" | "query.max_exact_motif_candidates" => {
                self.max_exact_motif_candidates
                    .apply_override(parse_item_ceiling(key, raw_val, origin)?, source);
            }
            "max_exact_motif_delta_candidates" | "query.max_exact_motif_delta_candidates" => {
                self.max_exact_motif_delta_candidates
                    .apply_override(parse_item_ceiling(key, raw_val, origin)?, source);
            }
            "max_description_scan_pages" | "query.max_description_scan_pages" => {
                self.max_description_scan_pages
                    .apply_override(parse_item_ceiling(key, raw_val, origin)?, source);
            }
            "max_accession_scan_buckets" | "query.max_accession_scan_buckets" => {
                self.max_accession_scan_buckets
                    .apply_override(parse_item_ceiling(key, raw_val, origin)?, source);
            }
            _ => return Ok(false),
        }
        Ok(true)
    }
}

impl ServerResourceConfig {
    fn try_apply_key(
        &mut self,
        key: &str,
        raw_val: &str,
        source: ConfigSource,
        origin: &str,
    ) -> Result<bool, ResourceConfigError> {
        match key {
            "compute_max_in_flight" | "server.compute_max_in_flight" => {
                self.compute_max_in_flight
                    .apply_override(parse_thread_count(key, raw_val, origin)?, source);
            }
            "compute_max_queued_requests" | "server.compute_max_queued_requests" => {
                self.compute_max_queued_requests
                    .apply_override(parse_item_ceiling(key, raw_val, origin)?, source);
            }
            "compute_max_queued_body_bytes" | "server.compute_max_queued_body_bytes" => {
                self.compute_max_queued_body_bytes
                    .apply_override(parse_byte_budget(key, raw_val, origin)?, source);
            }
            "compute_queue_timeout_ms" | "server.compute_queue_timeout_ms" => {
                self.compute_queue_timeout_ms
                    .apply_override(parse_item_ceiling(key, raw_val, origin)?, source);
            }
            "ticket_cache_max_bytes" | "server.ticket_cache_max_bytes" => {
                self.ticket_cache_max_bytes
                    .apply_override(parse_byte_budget(key, raw_val, origin)?, source);
            }
            "ticket_cache_max_entries" | "server.ticket_cache_max_entries" => {
                self.ticket_cache_max_entries
                    .apply_override(parse_item_ceiling(key, raw_val, origin)?, source);
            }
            "mcp_result_cache_max_bytes" | "server.mcp_result_cache_max_bytes" => {
                self.mcp_result_cache_max_bytes
                    .apply_override(parse_byte_budget(key, raw_val, origin)?, source);
            }
            "mcp_result_cache_max_entries" | "server.mcp_result_cache_max_entries" => {
                self.mcp_result_cache_max_entries
                    .apply_override(parse_item_ceiling(key, raw_val, origin)?, source);
            }
            "default_vault" | "server.default_vault" => {
                let parsed = VaultIdentifier::new(raw_val).map_err(|e| {
                    ResourceConfigError::InvalidValue {
                        origin: origin.to_owned(),
                        key: key.to_owned(),
                        reason: e.reason.to_owned(),
                    }
                })?;
                self.default_vault.apply_override(Some(parsed), source);
            }
            "vault_groups" | "server.vault_groups" => {
                let parsed = VaultGroupSpec::parse_list(raw_val).map_err(|e| {
                    ResourceConfigError::InvalidValue {
                        origin: origin.to_owned(),
                        key: key.to_owned(),
                        reason: e.reason.to_owned(),
                    }
                })?;
                self.vault_groups.apply_override(parsed, source);
            }
            _ => return Ok(false),
        }
        Ok(true)
    }
}

impl PvaultResourceConfig {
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

    fn apply_key_value(
        &mut self,
        key: &str,
        raw_val: &str,
        source: ConfigSource,
        origin: &str,
    ) -> Result<(), ResourceConfigError> {
        if self.ingest.try_apply_key(key, raw_val, source, origin)?
            || self.query.try_apply_key(key, raw_val, source, origin)?
            || self.server.try_apply_key(key, raw_val, source, origin)?
        {
            return Ok(());
        }
        Err(ResourceConfigError::UnknownKey {
            origin: origin.to_owned(),
            key: key.to_owned(),
        })
    }
}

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

pub(super) fn read_cgroup_memory_max() -> Option<ByteBudget> {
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
pub(super) fn read_cgroup_cpu_quota() -> Option<usize> {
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

pub(super) fn read_proc_meminfo() -> (ByteBudget, ByteBudget) {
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

pub(super) fn read_l3_cache_bytes() -> Option<ByteBudget> {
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
    use super::super::*;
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
        assert_eq!(cfg.server.compute_max_in_flight.get().get(), 8);
        assert_eq!(cfg.server.compute_max_queued_requests.get().get(), 128);
        assert_eq!(
            cfg.server.compute_max_queued_body_bytes.get(),
            ByteBudget::from_mib(256)
        );
        assert_eq!(cfg.server.compute_queue_timeout_ms.get().get(), 15_000);

        // Cgroup memory-constrained 16-core container (1 GiB RAM -> 4 max in flight, 64 queued, 64 MiB body budget)
        let constrained_topo = HardwareTopology {
            physical_cores: ThreadCount::new_const(16),
            logical_threads: ThreadCount::new_const(32),
            host_total_memory: ByteBudget::from_gib(64),
            host_available_memory: ByteBudget::from_gib(60),
            cgroup_memory_max: Some(ByteBudget::from_gib(1)),
            effective_memory: ByteBudget::from_gib(1),
            l3_cache_bytes: ByteBudget::from_mib(32),
        };
        let constrained_cfg = PvaultResourceConfig::from_hardware(constrained_topo);
        assert_eq!(constrained_cfg.server.compute_max_in_flight.get().get(), 4);
        assert_eq!(
            constrained_cfg
                .server
                .compute_max_queued_requests
                .get()
                .get(),
            64
        );
        assert_eq!(
            constrained_cfg.server.compute_max_queued_body_bytes.get(),
            ByteBudget::from_mib(64)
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
            max_exact_motif_candidates = 16777216
            max_exact_motif_delta_candidates = 524288
            max_description_scan_pages = 262144
            max_accession_scan_buckets = 131072

            [server]
            compute_max_in_flight = 10
            compute_max_queued_requests = 256
            compute_max_queued_body_bytes = "192MiB"
            compute_queue_timeout_ms = 25000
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
        assert_eq!(cfg.query.max_exact_motif_candidates.get().get(), 16_777_216);
        assert_eq!(
            cfg.query.max_exact_motif_delta_candidates.get().get(),
            524_288
        );
        assert_eq!(cfg.query.max_description_scan_pages.get().get(), 262_144);
        assert_eq!(cfg.query.max_accession_scan_buckets.get().get(), 131_072);
        assert_eq!(cfg.server.compute_max_in_flight.get().get(), 10);
        assert_eq!(cfg.server.compute_max_queued_requests.get().get(), 256);
        assert_eq!(
            cfg.server.compute_max_queued_body_bytes.get(),
            ByteBudget::from_mib(192)
        );
        assert_eq!(cfg.server.compute_queue_timeout_ms.get().get(), 25_000);
        assert_eq!(
            cfg.server.ticket_cache_max_bytes.get(),
            ByteBudget::from_mib(128)
        );

        // Guardrail clamping on out-of-range [query] and [server] compute values
        let clamp_doc = r#"
            [query]
            max_exact_motif_candidates = 100
            max_exact_motif_delta_candidates = 10
            max_description_scan_pages = 8
            max_accession_scan_buckets = 4

            [server]
            compute_max_in_flight = 1
            compute_max_queued_requests = 4
            compute_max_queued_body_bytes = "1MiB"
            compute_queue_timeout_ms = 100
        "#;
        cfg.apply_toml_str(clamp_doc, Path::new("pvault.toml"))
            .unwrap();
        assert_eq!(cfg.query.max_exact_motif_candidates.get().get(), 1_024);
        assert_eq!(cfg.query.max_exact_motif_delta_candidates.get().get(), 256);
        assert_eq!(cfg.query.max_description_scan_pages.get().get(), 64);
        assert_eq!(cfg.query.max_accession_scan_buckets.get().get(), 64);
        assert_eq!(cfg.server.compute_max_in_flight.get().get(), 2);
        assert_eq!(cfg.server.compute_max_queued_requests.get().get(), 16);
        assert_eq!(
            cfg.server.compute_max_queued_body_bytes.get(),
            ByteBudget::from_mib(8)
        );
        assert_eq!(cfg.server.compute_queue_timeout_ms.get().get(), 1_000);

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
