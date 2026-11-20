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

/// Maximum active `ResultSetHandle`s retained in memory before evicting the oldest handle.
pub const MAX_ACTIVE_HANDLES: usize = 256;

/// Default cumulative byte budget for `ResultSetStore` (`64 MiB`).
pub const MAX_TOTAL_HANDLE_BYTES: u64 = 64 * 1024 * 1024;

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
    /// Handle was evaluated against a virtual tier-masked vault (`pfam_a_seed`, `pfam_a_rp15`, `pfam_a_rp35`).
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
