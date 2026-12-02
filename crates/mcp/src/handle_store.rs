//! Bounded `ResultSetHandle` Store (`pvault_mcp::handle_store`).
//!
//! Architecture & Invariants://! - Uses a stack-allocated niche-optimized `ResultSetHandleId(NonZeroU64)` instead of heap-allocated
//!   `String` keys in the FIFO eviction ring and lookup table.
//! - Retains at most `MAX_ACTIVE_HANDLES = 256` active handles, evicting the oldest handle in $O(1)$ time.

use pvault_core::types::{ByteBudget, ItemCountCeiling};
use pvault_storage::backend::VaultStorage;
use pvault_storage::config::PvaultResourceConfig;
use pvault_storage::reader::VaultReader;
use roaring::RoaringBitmap;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::collections::{HashMap, VecDeque};
use std::fmt;
use std::num::NonZeroU64;
use std::str::FromStr;
use std::sync::Arc;

/// Maximum active `ResultSetHandle`s retained in memory before evicting the oldest handle.
pub const MAX_ACTIVE_HANDLES: usize = 256;

/// Default cumulative byte budget for `ResultSetStore` (`64 MiB`).
pub const MAX_TOTAL_HANDLE_BYTES: u64 = 64 * 1024 * 1024;

/// Default maximum active Construct Audit drill-down handles (`@a_xxxx`) per `stdio` session.
pub const MAX_ACTIVE_AUDIT_HANDLES: usize = 16;

/// Default cumulative byte budget for `AuditReportStore` (`4 MiB`) per `stdio` session.
pub const MAX_TOTAL_AUDIT_HANDLE_BYTES: u64 = 4 * 1024 * 1024;

/// Closed 1-byte session policy gating whether `pvault_evaluate_construct` may register and
/// resolve `@a_*` drill-down handles (`INV-MCP-AUDIT-HANDLE-ISOLATION-5`,
/// `INV-MCP-STATELESS-CAPABILITY-HANDLE-4`).
///
/// - `Enabled`: sequential `@a_0001` handles (local `stdio` and explicit stateful HTTP sessions).
/// - `RandomCapability`: 64-bit CSPRNG `@a_<16-hex>` capability handles stored in the caller's
///   tenant-scoped `StatelessDefault` HTTP session (rejecting sequential handle probes fail-closed).
/// - `Disabled`: forbidden (e.g., unknown/ghost explicit session lookup failing closed with `-32602`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum AuditHandlePolicy {
    #[default]
    Enabled = 1,
    RandomCapability = 2,
    Disabled = 3,
}

const _: () = assert!(core::mem::size_of::<AuditHandlePolicy>() == 1);
const _: () = assert!(core::mem::size_of::<Option<AuditHandlePolicy>>() == 1);

impl AuditHandlePolicy {
    /// Returns `true` iff this policy permits registering and resolving audit drill-down handles.
    #[inline]
    #[must_use]
    pub const fn permits_handles(self) -> bool {
        !matches!(self, Self::Disabled)
    }

    /// Returns a fixed-width dummy handle matching the serialized wire width of this policy for
    /// leak-free pre-insert MCP budget probing (`INV-MCP-AUDIT-8K-COMPACT-3`), or `None` when
    /// `Disabled`.
    #[inline]
    #[must_use]
    pub const fn placeholder_handle(self) -> Option<AuditReportHandleId> {
        match self {
            Self::Enabled => Some(AuditReportHandleId::Sequential(
                match NonZeroU64::new(99_999_999) {
                    Some(nz) => nz,
                    None => NonZeroU64::MIN,
                },
            )),
            Self::RandomCapability => Some(AuditReportHandleId::RandomCapability(NonZeroU64::MIN)),
            Self::Disabled => None,
        }
    }

    /// Returns `true` iff `id` is permitted to be resolved under `self`.
    #[inline]
    #[must_use]
    pub const fn allows_read(self, id: AuditReportHandleId) -> bool {
        match self {
            Self::Enabled => true,
            Self::RandomCapability => matches!(id, AuditReportHandleId::RandomCapability(_)),
            Self::Disabled => false,
        }
    }
}

/// Stack-allocated identifier for a cached Construct Audit report handle supporting both
/// sequential session handles (`"a_0001"`, 1..=15 decimal digits) and 64-bit CSPRNG capability
/// handles (`"a_<16-hex>"`, strictly 16 lowercase hex digits) (`AUDIT-KI-12`,
/// `INV-MCP-STATELESS-CAPABILITY-HANDLE-4`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AuditReportHandleId {
    /// Sequential session-local handle (`a_0001`).
    Sequential(NonZeroU64),
    /// Cryptographically random 64-bit capability handle (`a_<16-hex>`).
    RandomCapability(NonZeroU64),
}

const _: () = assert!(core::mem::size_of::<AuditReportHandleId>() == 16);
const _: () = assert!(core::mem::size_of::<Option<AuditReportHandleId>>() == 16);

impl AuditReportHandleId {
    /// Constructs a sequential handle (`a_0001`).
    #[inline]
    #[must_use]
    pub const fn new(raw: u64) -> Option<Self> {
        match NonZeroU64::new(raw) {
            Some(nz) => Some(Self::Sequential(nz)),
            None => None,
        }
    }

    /// Constructs a 64-bit capability handle from an explicit non-zero `u64` (`a_<16-hex>`).
    #[inline]
    #[must_use]
    pub const fn new_random_from_u64(raw: u64) -> Option<Self> {
        match NonZeroU64::new(raw) {
            Some(nz) => Some(Self::RandomCapability(nz)),
            None => None,
        }
    }

    /// Mints a cryptographically random 64-bit capability handle via `getrandom::fill`, retrying
    /// up to 8 times if zero is drawn (fails closed to `None` on CSPRNG error).
    #[must_use]
    pub fn mint_random() -> Option<Self> {
        let mut buf = [0u8; 8];
        for _ in 0..8 {
            if getrandom::fill(&mut buf).is_err() {
                return None;
            }
            if let Some(nz) = NonZeroU64::new(u64::from_le_bytes(buf)) {
                return Some(Self::RandomCapability(nz));
            }
        }
        None
    }

    #[inline]
    #[must_use]
    pub const fn get(self) -> u64 {
        match self {
            Self::Sequential(nz) | Self::RandomCapability(nz) => nz.get(),
        }
    }

    #[inline]
    #[must_use]
    pub const fn is_random_capability(self) -> bool {
        matches!(self, Self::RandomCapability(_))
    }
}

impl fmt::Display for AuditReportHandleId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Sequential(nz) => write!(f, "a_{:04}", nz.get()),
            Self::RandomCapability(nz) => write!(f, "a_{:016x}", nz.get()),
        }
    }
}

impl FromStr for AuditReportHandleId {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let trimmed = s.trim();
        let without_at = trimmed.strip_prefix('@').unwrap_or(trimmed);
        let body = without_at
            .strip_prefix("a_")
            .ok_or_else(|| anyhow::anyhow!("Invalid AuditReportHandleId format: {s}"))?;
        if body.len() == 16 && body.bytes().all(|b| b.is_ascii_hexdigit()) {
            let raw = u64::from_str_radix(body, 16)
                .map_err(|_| anyhow::anyhow!("Invalid hex AuditReportHandleId: {s}"))?;
            return Self::new_random_from_u64(raw)
                .ok_or_else(|| anyhow::anyhow!("AuditReportHandleId cannot be zero: {s}"));
        }
        if !body.is_empty() && body.len() < 16 && body.bytes().all(|b| b.is_ascii_digit()) {
            let raw: u64 = body
                .parse()
                .map_err(|_| anyhow::anyhow!("Invalid AuditReportHandleId number: {s}"))?;
            return Self::new(raw)
                .ok_or_else(|| anyhow::anyhow!("AuditReportHandleId cannot be zero: {s}"));
        }
        anyhow::bail!("Invalid AuditReportHandleId format (expected a_0001 or a_<16-hex>): {s}")
    }
}

impl Serialize for AuditReportHandleId {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(self)
    }
}

impl<'de> Deserialize<'de> for AuditReportHandleId {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let s = String::deserialize(deserializer)?;
        s.parse().map_err(serde::de::Error::custom)
    }
}

/// Single-representation cached Construct Audit report entry (`INV-MCP-AUDIT-HANDLE-ISOLATION-5`).
///
/// Stores strictly `raw_json: Arc<str>` plus tiny scalar metadata (zero duplicate AST cache) so
/// `estimated_bytes` tracks actual heap RSS 1:1 with zero undercounting.
#[derive(Clone, Debug)]
pub struct StoredAuditReport {
    pub handle_id: AuditReportHandleId,
    pub vault: Option<String>,
    pub cluster_id: Option<u32>,
    pub chain_count: usize,
    pub status: String,
    pub raw_json: Arc<str>,
}

impl StoredAuditReport {
    /// Exact in-memory byte estimate matching the single `raw_json` buffer + scalar header.
    #[inline]
    #[must_use]
    pub fn estimated_bytes(&self) -> u64 {
        128u64
            .saturating_add(self.raw_json.len() as u64)
            .saturating_add(self.vault.as_deref().map_or(0, str::len) as u64)
            .saturating_add(self.status.len() as u64)
    }
}

/// Bounded LRU store for spilled Construct Audit reports (`@a_xxxx`) served via
/// `pvault://audit/{handle}/*` `resources/read` (`INV-MCP-AUDIT-HANDLE-ISOLATION-5`).
#[derive(Debug)]
pub struct AuditReportStore {
    entries: HashMap<AuditReportHandleId, StoredAuditReport>,
    lru_order: VecDeque<AuditReportHandleId>,
    next_seq: NonZeroU64,
    total_bytes: u64,
    max_handles: ItemCountCeiling,
    max_bytes: ByteBudget,
}

impl Default for AuditReportStore {
    fn default() -> Self {
        Self::new()
    }
}

impl AuditReportStore {
    #[must_use]
    pub fn new() -> Self {
        Self::with_limits(
            ItemCountCeiling::new_const(MAX_ACTIVE_AUDIT_HANDLES),
            ByteBudget::new_const(MAX_TOTAL_AUDIT_HANDLE_BYTES),
        )
    }

    #[must_use]
    pub fn with_limits(max_handles: ItemCountCeiling, max_bytes: ByteBudget) -> Self {
        Self {
            entries: HashMap::new(),
            lru_order: VecDeque::new(),
            next_seq: NonZeroU64::MIN,
            total_bytes: 0,
            max_handles,
            max_bytes,
        }
    }

    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline]
    #[must_use]
    pub const fn total_bytes(&self) -> u64 {
        self.total_bytes
    }

    #[inline]
    #[must_use]
    pub fn stats(&self) -> HandleStoreStats {
        HandleStoreStats {
            active_handles: self.entries.len(),
            total_bytes: self.total_bytes,
        }
    }

    /// Inserts a serialized Construct Audit report under a new sequential `@a_xxxx` handle,
    /// evicting least recently used handles to stay within `(max_handles, max_bytes)`.
    ///
    /// Returns `None` gracefully (without evicting existing handles) if the single entry itself
    /// exceeds `max_bytes`.
    pub fn insert(
        &mut self,
        vault: Option<String>,
        cluster_id: Option<u32>,
        chain_count: usize,
        status: String,
        raw_json: Arc<str>,
    ) -> Option<AuditReportHandleId> {
        self.insert_with_policy(
            AuditHandlePolicy::Enabled,
            vault,
            cluster_id,
            chain_count,
            status,
            raw_json,
        )
    }

    /// Inserts a serialized Construct Audit report according to `policy` (`Sequential` under
    /// `Enabled`, 64-bit CSPRNG `RandomCapability` under `RandomCapability`, `None` under
    /// `Disabled`), enforcing `entry_bytes <= max_bytes` strictly BEFORE CSPRNG minting or LRU
    /// eviction (`INV-MCP-STATELESS-CAPABILITY-HANDLE-4`).
    pub fn insert_with_policy(
        &mut self,
        policy: AuditHandlePolicy,
        vault: Option<String>,
        cluster_id: Option<u32>,
        chain_count: usize,
        status: String,
        raw_json: Arc<str>,
    ) -> Option<AuditReportHandleId> {
        if !policy.permits_handles() {
            return None;
        }
        let entry_bytes = 128u64
            .saturating_add(raw_json.len() as u64)
            .saturating_add(vault.as_deref().map_or(0, str::len) as u64)
            .saturating_add(status.len() as u64);
        if entry_bytes > self.max_bytes.as_u64() {
            return None;
        }

        let handle_id = match policy {
            AuditHandlePolicy::Enabled => {
                let id = AuditReportHandleId::Sequential(self.next_seq);
                self.next_seq = self.next_seq.saturating_add(1);
                id
            }
            AuditHandlePolicy::RandomCapability => {
                let mut minted = None;
                for _ in 0..8 {
                    let cand = AuditReportHandleId::mint_random()?;
                    if !self.entries.contains_key(&cand) {
                        minted = Some(cand);
                        break;
                    }
                }
                minted?
            }
            AuditHandlePolicy::Disabled => return None,
        };

        let entry = StoredAuditReport {
            handle_id,
            vault,
            cluster_id,
            chain_count,
            status,
            raw_json,
        };

        while !self.entries.is_empty()
            && (self.entries.len() >= self.max_handles.get()
                || self.total_bytes.saturating_add(entry_bytes) > self.max_bytes.as_u64())
        {
            let Some(oldest) = self.lru_order.pop_front() else {
                break;
            };
            if let Some(evicted) = self.entries.remove(&oldest) {
                self.total_bytes = self.total_bytes.saturating_sub(evicted.estimated_bytes());
            }
        }

        self.total_bytes = self.total_bytes.saturating_add(entry_bytes);
        self.lru_order.push_back(handle_id);
        self.entries.insert(handle_id, entry);
        Some(handle_id)
    }

    /// Looks up `id` and promotes it to most-recently-used.
    #[must_use]
    pub fn get(&mut self, id: AuditReportHandleId) -> Option<&StoredAuditReport> {
        self.get_with_policy(AuditHandlePolicy::Enabled, id)
    }

    /// Looks up `id` enforcing `policy.allows_read(id)` (rejecting sequential probes on
    /// `RandomCapability` sessions fail-closed) and promotes hit entries to MRU.
    #[must_use]
    pub fn get_with_policy(
        &mut self,
        policy: AuditHandlePolicy,
        id: AuditReportHandleId,
    ) -> Option<&StoredAuditReport> {
        if !policy.allows_read(id) || !self.entries.contains_key(&id) {
            return None;
        }
        if let Some(pos) = self.lru_order.iter().position(|&k| k == id) {
            let _ = self.lru_order.remove(pos);
            self.lru_order.push_back(id);
        }
        self.entries.get(&id)
    }
}

/// Niche-optimized, stack-allocated identifier for an MCP result set handle (serialized on the wire as `"h_0001"`).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ResultSetHandleId(pub NonZeroU64);

const _: () = assert!(core::mem::size_of::<Option<ResultSetHandleId>>() == 8);

impl ResultSetHandleId {
    #[inline]
    #[must_use]
    pub const fn new(raw: u64) -> Option<Self> {
        match NonZeroU64::new(raw) {
            Some(nz) => Some(Self(nz)),
            None => None,
        }
    }

    #[inline]
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0.get()
    }
}

impl fmt::Display for ResultSetHandleId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "h_{:04}", self.0.get())
    }
}

impl FromStr for ResultSetHandleId {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let digits = s
            .strip_prefix("h_")
            .ok_or_else(|| anyhow::anyhow!("Invalid ResultSetHandleId format: {s}"))?;
        let raw: u64 = digits
            .parse()
            .map_err(|_| anyhow::anyhow!("Invalid ResultSetHandleId number: {s}"))?;
        Self::new(raw).ok_or_else(|| anyhow::anyhow!("ResultSetHandleId cannot be zero: {s}"))
    }
}

impl Serialize for ResultSetHandleId {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(self)
    }
}

impl<'de> Deserialize<'de> for ResultSetHandleId {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let s = String::deserialize(deserializer)?;
        s.parse().map_err(serde::de::Error::custom)
    }
}

/// Distinguishes full-vault handles from virtual Pfam tier-masked handles sharing the same
/// underlying `Arc<VaultReader<S>>` pointer (`INV-MCP-HANDLE-TIER-ISOLATION-2`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum HandleUniverseScope {
    /// Handle was evaluated against the full unmasked vault (`universe_mask.is_none()`).
    #[default]
    Unmasked = 1,
    /// Handle was evaluated against a virtual tier-masked vault (`pfam_a_seed`, `pfam_a_full`).
    TierMasked = 2,
}

const _: () = assert!(core::mem::size_of::<Option<HandleUniverseScope>>() == 1);

/// In-memory handle representing a filtered set of sequences and their parent clusters.
#[derive(Clone, Debug)]
pub struct ResultSetEntry {
    pub handle_id: ResultSetHandleId,
    pub vault_name: String,
    pub vault_ptr: usize,
    pub universe_scope: HandleUniverseScope,
    pub seq_bitmap: RoaringBitmap,
    pub cluster_bitmap: RoaringBitmap,
}

impl ResultSetEntry {
    /// Estimates the in-memory byte footprint of this handle's `RoaringBitmaps` and metadata.
    #[inline]
    #[must_use]
    pub fn estimated_bytes(&self) -> u64 {
        64u64
            .saturating_add(self.vault_name.len() as u64)
            .saturating_add(self.seq_bitmap.serialized_size() as u64)
            .saturating_add(self.cluster_bitmap.serialized_size() as u64)
    }
}

/// Snapshot of active handle count and total byte footprint in a [`ResultSetStore`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct HandleStoreStats {
    pub active_handles: usize,
    pub total_bytes: u64,
}

/// Bounded FIFO store for active `ResultSetEntry` handles (`MAX_ACTIVE_HANDLES = 256`, `MAX_TOTAL_HANDLE_BYTES`).
#[derive(Debug)]
pub struct ResultSetStore {
    handles: HashMap<ResultSetHandleId, ResultSetEntry>,
    order: VecDeque<ResultSetHandleId>,
    next_seq: NonZeroU64,
    total_bytes: u64,
    max_handles: ItemCountCeiling,
    max_bytes: ByteBudget,
}

impl Default for ResultSetStore {
    fn default() -> Self {
        Self::new()
    }
}

impl ResultSetStore {
    #[must_use]
    pub fn new() -> Self {
        let server_cfg = &PvaultResourceConfig::global().server;
        Self::with_limits(
            server_cfg.mcp_result_cache_max_entries.get(),
            server_cfg.mcp_result_cache_max_bytes.get(),
        )
    }

    #[must_use]
    pub fn with_limits(max_handles: ItemCountCeiling, max_bytes: ByteBudget) -> Self {
        Self {
            handles: HashMap::new(),
            order: VecDeque::new(),
            next_seq: NonZeroU64::MIN,
            total_bytes: 0,
            max_handles,
            max_bytes,
        }
    }

    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.handles.len()
    }

    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.handles.is_empty()
    }

    #[inline]
    #[must_use]
    pub const fn total_bytes(&self) -> u64 {
        self.total_bytes
    }

    #[inline]
    #[must_use]
    pub fn stats(&self) -> HandleStoreStats {
        HandleStoreStats {
            active_handles: self.handles.len(),
            total_bytes: self.total_bytes,
        }
    }

    /// Allocates and stores a bounded `ResultSetEntry` tagged with its owning `vault_name` (`Unmasked`).
    pub fn insert_from_sequences_for_vault<S: VaultStorage>(
        &mut self,
        vault_name: &str,
        reader: &VaultReader<S>,
        seq_bitmap: RoaringBitmap,
    ) -> ResultSetEntry {
        self.insert_from_sequences_for_vault_with_scope(
            vault_name,
            reader,
            HandleUniverseScope::Unmasked,
            seq_bitmap,
        )
    }

    /// Allocates and stores a bounded `ResultSetEntry` tagged with its owning `vault_name` and
    /// [`HandleUniverseScope`] (`INV-MCP-HANDLE-TIER-ISOLATION-2`).
    pub fn insert_from_sequences_for_vault_with_scope<S: VaultStorage>(
        &mut self,
        vault_name: &str,
        reader: &VaultReader<S>,
        universe_scope: HandleUniverseScope,
        seq_bitmap: RoaringBitmap,
    ) -> ResultSetEntry {
        let cluster_bitmap = reader.clusters_for_bitmap(&seq_bitmap);

        let handle_id = ResultSetHandleId(self.next_seq);
        self.next_seq = self.next_seq.saturating_add(1);

        let entry = ResultSetEntry {
            handle_id,
            vault_name: vault_name.to_owned(),
            vault_ptr: std::ptr::from_ref(reader) as usize,
            universe_scope,
            seq_bitmap,
            cluster_bitmap,
        };
        let entry_bytes = entry.estimated_bytes();

        while !self.handles.is_empty()
            && (self.handles.len() >= self.max_handles.get()
                || self.total_bytes.saturating_add(entry_bytes) > self.max_bytes.as_u64())
        {
            let Some(oldest) = self.order.pop_front() else {
                break;
            };
            if let Some(evicted) = self.handles.remove(&oldest) {
                self.total_bytes = self.total_bytes.saturating_sub(evicted.estimated_bytes());
            }
        }

        self.total_bytes = self.total_bytes.saturating_add(entry_bytes);
        self.order.push_back(handle_id);
        self.handles.insert(handle_id, entry.clone());
        entry
    }

    #[must_use]
    pub fn get(&self, id: ResultSetHandleId) -> Option<&ResultSetEntry> {
        self.handles.get(&id)
    }

    /// Resolves `id` and enforces cross-vault isolation.
    pub fn get_for_vault<S: VaultStorage>(
        &self,
        id: ResultSetHandleId,
        reader: &VaultReader<S>,
        target_vault_name: Option<&str>,
    ) -> anyhow::Result<&ResultSetEntry> {
        let entry = self
            .handles
            .get(&id)
            .ok_or_else(|| anyhow::anyhow!("Unknown ResultSetHandleId: {id}"))?;
        let expected_ptr = std::ptr::from_ref(reader) as usize;
        if entry.vault_ptr != expected_ptr {
            let target_label = target_vault_name.unwrap_or("default");
            anyhow::bail!(
                "Cross-vault handle mismatch: handle {id} belongs to vault '{}' and cannot be applied to vault '{target_label}'",
                entry.vault_name
            );
        }
        Ok(entry)
    }

    #[must_use]
    pub fn get_by_str(&self, raw: &str) -> Option<&ResultSetEntry> {
        let id: ResultSetHandleId = raw.parse().ok()?;
        self.get(id)
    }

    /// Resolves `raw` if it parses as a [`ResultSetHandleId`], enforcing cross-vault isolation.
    pub fn get_by_str_for_vault<S: VaultStorage>(
        &self,
        raw: &str,
        reader: &VaultReader<S>,
        target_vault_name: Option<&str>,
    ) -> anyhow::Result<Option<&ResultSetEntry>> {
        let Ok(id) = raw.parse::<ResultSetHandleId>() else {
            return Ok(None);
        };
        let entry = self.get_for_vault(id, reader, target_vault_name)?;
        Ok(Some(entry))
    }
}
