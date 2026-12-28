//! Bounded `ResultSetHandle` Store (`pvault_mcp::handle_store`).
//!
//! Architecture & Invariants://! - Uses a stack-allocated niche-optimized `ResultSetHandleId(NonZeroU64)` instead of heap-allocated
//!   `String` keys in the FIFO eviction ring and lookup table.
//! - Retains at most `MAX_ACTIVE_HANDLES = 256` active handles, evicting the oldest handle in $O(1)$ time.

use pvault_core::types::{
    ByteBudget, CentroidColSpan1, ClusterId, ConstructSpan1, DeltaOp, ItemCountCeiling, P3dChainId,
    Residue, SeqId, SequenceDelta, State3Di,
};
use pvault_query::reader::TransitiveClusterHit;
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

/// Maximum query sequence length retained in [`HandleQueryProvenance`] (`4,096` residues).
pub const MAX_HANDLE_PROVENANCE_QUERY_LEN: usize = 4_096;

/// Maximum column-balanced clusters cached in [`HandleQueryProvenance`] (`256`).
pub const MAX_HANDLE_PROVENANCE_CLUSTERS: usize = 256;

/// Hard cumulative byte ceiling per [`HandleQueryProvenance`] (`256 KiB`).
pub const MAX_HANDLE_PROVENANCE_BYTES: u64 = 256 * 1024;

/// Default maximum active Construct Audit drill-down handles (`@a_xxxx`) per `stdio` session.
pub const MAX_ACTIVE_AUDIT_HANDLES: usize = 64;

/// Default cumulative byte budget for `AuditReportStore` (`16 MiB`) per `stdio` session.
pub const MAX_TOTAL_AUDIT_HANDLE_BYTES: u64 = 16 * 1024 * 1024;

/// Default maximum active paged text artifact handles (`r_xxxx`) per `stdio` session.
pub const MAX_ACTIVE_ARTIFACT_HANDLES: usize = 64;

/// Default cumulative byte budget for `TextArtifactStore` (`32 MiB`) per `stdio` session.
pub const MAX_TOTAL_ARTIFACT_HANDLE_BYTES: u64 = 32 * 1024 * 1024;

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

    /// Returns `true` iff result-set handle `id` is permitted to be resolved under `self`.
    #[inline]
    #[must_use]
    pub const fn allows_result_set_read(self, id: ResultSetHandleId) -> bool {
        match self {
            Self::Enabled => true,
            Self::RandomCapability => matches!(id, ResultSetHandleId::RandomCapability(_)),
            Self::Disabled => false,
        }
    }

    /// Returns `true` iff text artifact handle `id` is permitted to be resolved under `self`.
    #[inline]
    #[must_use]
    pub const fn allows_artifact_read(self, id: TextArtifactHandleId) -> bool {
        match self {
            Self::Enabled => true,
            Self::RandomCapability => matches!(id, TextArtifactHandleId::RandomCapability(_)),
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
/// Stores strictly `raw_json: Arc<str>`, optional full-spectrum evaluated DMS single mutants
/// (`dms_all_single_mutants`, `#[serde(skip)]` on the wire DTO so inline payloads stay lean while
/// `pvault://audit/@a_xxxx/dms` pages all evaluated neutral/deleterious/stabilizing variants,
/// `A11`), plus tiny scalar metadata so `estimated_bytes` tracks actual heap RSS 1:1 with zero
/// undercounting.
#[derive(Clone, Debug)]
pub struct StoredAuditReport {
    pub handle_id: AuditReportHandleId,
    pub vault: Option<String>,
    pub cluster_id: Option<u32>,
    pub chain_count: usize,
    pub raw_json: Arc<str>,
    pub dms_all_single_mutants: Option<Arc<[pvault_core::epistasis::DmsSingleMutantEntry]>>,
}

impl StoredAuditReport {
    #[inline]
    fn estimate_bytes_for(
        raw_json: &str,
        vault: Option<&str>,
        dms_all_single_mutants: Option<&[pvault_core::epistasis::DmsSingleMutantEntry]>,
    ) -> u64 {
        let dms_bytes = dms_all_single_mutants.map_or(0u64, |entries| {
            entries.len().saturating_mul(core::mem::size_of::<
                pvault_core::epistasis::DmsSingleMutantEntry,
            >()) as u64
        });
        128u64
            .saturating_add(raw_json.len() as u64)
            .saturating_add(vault.map_or(0, str::len) as u64)
            .saturating_add(dms_bytes)
    }

    /// Exact in-memory byte estimate matching the `raw_json` buffer, optional DMS spectrum slice,
    /// and scalar header.
    #[inline]
    #[must_use]
    pub fn estimated_bytes(&self) -> u64 {
        Self::estimate_bytes_for(
            &self.raw_json,
            self.vault.as_deref(),
            self.dms_all_single_mutants.as_deref(),
        )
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
        raw_json: Arc<str>,
    ) -> Option<AuditReportHandleId> {
        self.insert_with_policy(
            AuditHandlePolicy::Enabled,
            vault,
            cluster_id,
            chain_count,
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
        raw_json: Arc<str>,
    ) -> Option<AuditReportHandleId> {
        self.insert_with_policy_and_dms(policy, vault, cluster_id, chain_count, raw_json, None)
    }

    /// Inserts a serialized Construct Audit report alongside an optional full-spectrum evaluated
    /// DMS single-mutant slice (`A11`) for `pvault://audit/{handle}/dms` drill-down paging.
    pub fn insert_with_policy_and_dms(
        &mut self,
        policy: AuditHandlePolicy,
        vault: Option<String>,
        cluster_id: Option<u32>,
        chain_count: usize,
        raw_json: Arc<str>,
        dms_all_single_mutants: Option<Arc<[pvault_core::epistasis::DmsSingleMutantEntry]>>,
    ) -> Option<AuditReportHandleId> {
        if !policy.permits_handles() {
            return None;
        }
        let entry_bytes = StoredAuditReport::estimate_bytes_for(
            &raw_json,
            vault.as_deref(),
            dms_all_single_mutants.as_deref(),
        );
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
            raw_json,
            dms_all_single_mutants,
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

/// Stack-allocated identifier for a cached paged pure-MCP text artifact (`"r_0001"` on stateful/
/// `stdio` sessions vs. `"r_<16-hex>"` 64-bit CSPRNG capability ID on stateless HTTP sessions,
/// `INV-MCP-ARTIFACT-RESOURCE-2`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TextArtifactHandleId {
    /// Sequential session-local artifact handle (`r_0001`).
    Sequential(NonZeroU64),
    /// Cryptographically random 64-bit capability handle (`r_<16-hex>`).
    RandomCapability(NonZeroU64),
}

const _: () = assert!(core::mem::size_of::<TextArtifactHandleId>() == 16);
const _: () = assert!(core::mem::size_of::<Option<TextArtifactHandleId>>() == 16);

impl TextArtifactHandleId {
    /// Constructs a sequential artifact handle (`r_0001`).
    #[inline]
    #[must_use]
    pub const fn new(raw: u64) -> Option<Self> {
        match NonZeroU64::new(raw) {
            Some(nz) => Some(Self::Sequential(nz)),
            None => None,
        }
    }

    /// Constructs a 64-bit capability handle from an explicit non-zero `u64` (`r_<16-hex>`).
    #[inline]
    #[must_use]
    pub const fn new_random_from_u64(raw: u64) -> Option<Self> {
        match NonZeroU64::new(raw) {
            Some(nz) => Some(Self::RandomCapability(nz)),
            None => None,
        }
    }

    /// Mints a cryptographically random 64-bit capability handle via `getrandom::fill`.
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

impl fmt::Display for TextArtifactHandleId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Sequential(nz) => write!(f, "r_{:04}", nz.get()),
            Self::RandomCapability(nz) => write!(f, "r_{:016x}", nz.get()),
        }
    }
}

impl FromStr for TextArtifactHandleId {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let trimmed = s.trim();
        let without_at = trimmed.strip_prefix('@').unwrap_or(trimmed);
        let body = without_at
            .strip_prefix("r_")
            .ok_or_else(|| anyhow::anyhow!("Invalid TextArtifactHandleId format: {s}"))?;
        if body.len() == 16 && body.bytes().all(|b| b.is_ascii_hexdigit()) {
            let raw = u64::from_str_radix(body, 16)
                .map_err(|_| anyhow::anyhow!("Invalid hex TextArtifactHandleId: {s}"))?;
            return Self::new_random_from_u64(raw)
                .ok_or_else(|| anyhow::anyhow!("TextArtifactHandleId cannot be zero: {s}"));
        }
        if !body.is_empty() && body.len() < 16 && body.bytes().all(|b| b.is_ascii_digit()) {
            let raw: u64 = body
                .parse()
                .map_err(|_| anyhow::anyhow!("Invalid TextArtifactHandleId number: {s}"))?;
            return Self::new(raw)
                .ok_or_else(|| anyhow::anyhow!("TextArtifactHandleId cannot be zero: {s}"));
        }
        anyhow::bail!("Invalid TextArtifactHandleId format (expected r_0001 or r_<16-hex>): {s}")
    }
}

/// Single-representation cached UTF-8 text artifact (`.a3m`, subclade Newick/ASR bundle) served
/// via `pvault://artifact/<id>?offset=0&limit=12000` (`INV-MCP-ARTIFACT-RESOURCE-2`).
#[derive(Clone, Debug)]
pub struct StoredTextArtifact {
    pub handle_id: TextArtifactHandleId,
    pub kind: &'static str,
    pub mime_type: &'static str,
    pub text: Arc<str>,
}

impl StoredTextArtifact {
    /// Exact in-memory byte estimate matching the single `text` buffer + scalar header.
    #[inline]
    #[must_use]
    pub fn estimated_bytes(&self) -> u64 {
        96u64.saturating_add(self.text.len() as u64)
    }
}

/// Bounded LRU store for paged pure-MCP text artifacts (`INV-MCP-ARTIFACT-RESOURCE-2`).
#[derive(Debug)]
pub struct TextArtifactStore {
    entries: HashMap<TextArtifactHandleId, StoredTextArtifact>,
    lru_order: VecDeque<TextArtifactHandleId>,
    next_seq: NonZeroU64,
    total_bytes: u64,
    max_handles: ItemCountCeiling,
    max_bytes: ByteBudget,
}

impl Default for TextArtifactStore {
    fn default() -> Self {
        Self::new()
    }
}

impl TextArtifactStore {
    #[must_use]
    pub fn new() -> Self {
        Self::with_limits(
            ItemCountCeiling::new_const(MAX_ACTIVE_ARTIFACT_HANDLES),
            ByteBudget::new_const(MAX_TOTAL_ARTIFACT_HANDLE_BYTES),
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

    /// Inserts a UTF-8 text artifact according to `policy` (`Sequential` under `Enabled`,
    /// 64-bit CSPRNG `RandomCapability` under `RandomCapability`, `None` under `Disabled`),
    /// enforcing `entry_bytes <= max_bytes` strictly BEFORE minting or LRU eviction.
    pub fn insert_with_policy(
        &mut self,
        policy: AuditHandlePolicy,
        kind: &'static str,
        mime_type: &'static str,
        text: Arc<str>,
    ) -> Option<TextArtifactHandleId> {
        if !policy.permits_handles() {
            return None;
        }
        let entry_bytes = 96u64.saturating_add(text.len() as u64);
        if entry_bytes > self.max_bytes.as_u64() {
            return None;
        }

        let handle_id = match policy {
            AuditHandlePolicy::Enabled => {
                let id = TextArtifactHandleId::Sequential(self.next_seq);
                self.next_seq = self.next_seq.saturating_add(1);
                id
            }
            AuditHandlePolicy::RandomCapability => {
                let mut minted = None;
                for _ in 0..8 {
                    let cand = TextArtifactHandleId::mint_random()?;
                    if !self.entries.contains_key(&cand) {
                        minted = Some(cand);
                        break;
                    }
                }
                minted?
            }
            AuditHandlePolicy::Disabled => return None,
        };

        let entry = StoredTextArtifact {
            handle_id,
            kind,
            mime_type,
            text,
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

    /// Looks up `id` enforcing `policy.allows_artifact_read(id)` and promotes hits to MRU.
    #[must_use]
    pub fn get_with_policy(
        &mut self,
        policy: AuditHandlePolicy,
        id: TextArtifactHandleId,
    ) -> Option<&StoredTextArtifact> {
        if !policy.allows_artifact_read(id) || !self.entries.contains_key(&id) {
            return None;
        }
        if let Some(pos) = self.lru_order.iter().position(|&k| k == id) {
            let _ = self.lru_order.remove(pos);
            self.lru_order.push_back(id);
        }
        self.entries.get(&id)
    }
}

/// Stack-allocated identifier for an MCP result-set handle supporting both sequential session
/// handles (wire `"@h_0001"`, 1..=15 decimal digits) and 64-bit CSPRNG capability handles
/// (wire `"@h_<16-hex>"`, strictly 16 lowercase hex digits) (`INV-MCP-CROSS-TOOL-HANDLE-1`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ResultSetHandleId {
    /// Sequential session-local handle (`@h_0001`).
    Sequential(NonZeroU64),
    /// Cryptographically random 64-bit capability handle (`@h_<16-hex>`).
    RandomCapability(NonZeroU64),
}

const _: () = assert!(core::mem::size_of::<ResultSetHandleId>() == 16);
const _: () = assert!(core::mem::size_of::<Option<ResultSetHandleId>>() == 16);

impl ResultSetHandleId {
    /// Constructs a sequential handle (`@h_0001`).
    #[inline]
    #[must_use]
    pub const fn new(raw: u64) -> Option<Self> {
        match NonZeroU64::new(raw) {
            Some(nz) => Some(Self::Sequential(nz)),
            None => None,
        }
    }

    /// Constructs a 64-bit capability handle from an explicit non-zero `u64` (`@h_<16-hex>`).
    #[inline]
    #[must_use]
    pub const fn new_random_from_u64(raw: u64) -> Option<Self> {
        match NonZeroU64::new(raw) {
            Some(nz) => Some(Self::RandomCapability(nz)),
            None => None,
        }
    }

    /// Mints a cryptographically random 64-bit capability handle via `getrandom::fill`.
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

    /// Returns `true` iff `raw` is syntactically shaped like a result-set handle token
    /// (`@h_...`, `@H_...`, or bare `h_<non-empty ASCII hex>`), ensuring handle targets never
    /// fall through to Pfam family/cluster resolution (`INV-MCP-CROSS-TOOL-HANDLE-1`).
    #[inline]
    #[must_use]
    pub fn looks_like_handle_token(raw: &str) -> bool {
        let trimmed = raw.trim();
        if let Some(after_at) = trimmed.strip_prefix('@') {
            return after_at.starts_with("h_") || after_at.starts_with("H_");
        }
        trimmed
            .strip_prefix("h_")
            .is_some_and(|body| !body.is_empty() && body.bytes().all(|b| b.is_ascii_hexdigit()))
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

impl fmt::Display for ResultSetHandleId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Sequential(nz) => write!(f, "@h_{:04}", nz.get()),
            Self::RandomCapability(nz) => write!(f, "@h_{:016x}", nz.get()),
        }
    }
}

impl FromStr for ResultSetHandleId {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let trimmed = s.trim();
        let without_at = trimmed.strip_prefix('@').unwrap_or(trimmed);
        let body = without_at
            .strip_prefix("h_")
            .ok_or_else(|| anyhow::anyhow!("Invalid ResultSetHandleId format: {s}"))?;
        if body.len() == 16 && body.bytes().all(|b| b.is_ascii_hexdigit()) {
            let raw = u64::from_str_radix(body, 16)
                .map_err(|_| anyhow::anyhow!("Invalid hex ResultSetHandleId: {s}"))?;
            return Self::new_random_from_u64(raw)
                .ok_or_else(|| anyhow::anyhow!("ResultSetHandleId cannot be zero: {s}"));
        }
        if !body.is_empty() && body.len() < 16 && body.bytes().all(|b| b.is_ascii_digit()) {
            let raw: u64 = body
                .parse()
                .map_err(|_| anyhow::anyhow!("Invalid ResultSetHandleId number: {s}"))?;
            return Self::new(raw)
                .ok_or_else(|| anyhow::anyhow!("ResultSetHandleId cannot be zero: {s}"));
        }
        anyhow::bail!("Invalid ResultSetHandleId format (expected @h_0001 or @h_<16-hex>): {s}")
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

/// Compact per-cluster query alignment metadata retained on a [`ResultSetEntry`] for
/// cross-cluster projection (omits redundant heap `cigar: String`; `INV-E59-HANDLE-PROVENANCE-3`).
#[derive(Clone, Debug, PartialEq)]
pub struct HandleClusterHitSummary {
    pub cluster_id: ClusterId,
    pub centroid_seq_id: SeqId,
    pub alignment_score: i32,
    pub bit_score: f32,
    pub e_value: f64,
    pub pct_id_to_query: u8,
    pub pct_id_aligned: u8,
    pub core_pct_id: u8,
    pub cov_query: u8,
    pub cov_target: u8,
    pub query_span: ConstructSpan1,
    pub centroid_span: CentroidColSpan1,
    pub centroid_len: u16,
    pub member_count: u32,
    pub aln_len: u32,
    pub matches_1d: u16,
    pub mismatches_1d: u16,
    pub gap_opens: u16,
    pub query_to_centroid: SequenceDelta,
}

impl HandleClusterHitSummary {
    #[must_use]
    pub fn from_transitive_hit(hit: &TransitiveClusterHit) -> Self {
        Self {
            cluster_id: hit.cluster_id,
            centroid_seq_id: hit.centroid_seq_id,
            alignment_score: hit.alignment_score,
            bit_score: hit.bit_score,
            e_value: hit.e_value,
            pct_id_to_query: hit.pct_id_to_query,
            pct_id_aligned: hit.pct_id_aligned,
            core_pct_id: hit.core_pct_id,
            cov_query: hit.cov_query,
            cov_target: hit.cov_target,
            query_span: hit.query_span,
            centroid_span: hit.centroid_span,
            centroid_len: hit.centroid_len,
            member_count: hit.member_count,
            aln_len: hit.aln_len,
            matches_1d: hit.matches_1d,
            mismatches_1d: hit.mismatches_1d,
            gap_opens: hit.gap_opens,
            query_to_centroid: hit.query_to_centroid.clone(),
        }
    }

    #[must_use]
    pub fn to_transitive_hit(&self) -> TransitiveClusterHit {
        TransitiveClusterHit {
            cluster_id: self.cluster_id,
            centroid_seq_id: self.centroid_seq_id,
            alignment_score: self.alignment_score,
            bit_score: self.bit_score,
            e_value: self.e_value,
            pct_id_to_query: self.pct_id_to_query,
            pct_id_aligned: self.pct_id_aligned,
            core_pct_id: self.core_pct_id,
            cov_query: self.cov_query,
            cov_target: self.cov_target,
            query_span: self.query_span,
            centroid_span: self.centroid_span,
            centroid_len: self.centroid_len,
            member_count: self.member_count,
            aln_len: self.aln_len,
            matches_1d: self.matches_1d,
            mismatches_1d: self.mismatches_1d,
            gap_opens: self.gap_opens,
            cigar: String::new(),
            query_to_centroid: self.query_to_centroid.clone(),
        }
    }

    #[inline]
    #[must_use]
    pub fn estimated_bytes(&self) -> u64 {
        let base = core::mem::size_of::<Self>() as u64;
        let ops_bytes = self
            .query_to_centroid
            .ops
            .len()
            .saturating_mul(core::mem::size_of::<DeltaOp>()) as u64;
        let payload_bytes: u64 = self
            .query_to_centroid
            .ops
            .iter()
            .map(|op| match op {
                DeltaOp::Substitute { ranks } => ranks.len() as u64,
                DeltaOp::Insert { residues } => residues.len() as u64,
                DeltaOp::Match { .. } | DeltaOp::Delete { .. } => 0,
            })
            .sum();
        base.saturating_add(ops_bytes).saturating_add(payload_bytes)
    }
}

/// Cohesive borrowed + finite-checked `Cα` view built from [`HandleQueryProvenance`] for
/// zero-duplication 3Di cross-cluster anchoring (`INV-E64-STRUCTURAL-3DI-PROVENANCE-5`).
#[derive(Clone, Debug)]
pub struct ProvenanceAnchor3d<'a> {
    pub states_3di: &'a [State3Di],
    pub ca_coords: Vec<Option<[f32; 3]>>,
}

impl ProvenanceAnchor3d<'_> {
    #[inline]
    #[must_use]
    pub fn as_anchor_3d(&self) -> pvault_query::service::CrossClusterAnchor3d<'_> {
        pvault_query::service::CrossClusterAnchor3d {
            states_3di: self.states_3di,
            ca_coords: &self.ca_coords,
        }
    }
}

/// Bounded originating-query provenance carried across `pvault_search_homologs`
/// (`homolog_align` & `structural_3di` `Dual` handles) -> `pvault_query` ->
/// `pvault_inspect_cluster` -> `pvault_materialize_msa` (`INV-E59-HANDLE-PROVENANCE-3`,
/// `INV-E64-STRUCTURAL-3DI-PROVENANCE-5`).
#[derive(Clone, Debug, PartialEq)]
pub struct HandleQueryProvenance {
    pub query_residues: Arc<[Residue]>,
    pub query_accession: Option<Arc<str>>,
    pub query_states_3di: Option<Arc<[State3Di]>>,
    pub query_ca_coords: Option<Arc<[[f32; 3]]>>,
    pub query_p3d_chain_id: Option<P3dChainId>,
    pub matched_clusters: Arc<[HandleClusterHitSummary]>,
}

impl HandleQueryProvenance {
    /// Constructs a bounded 1D [`HandleQueryProvenance`], returning `None` if `query_residues` is
    /// empty or exceeds [`MAX_HANDLE_PROVENANCE_QUERY_LEN`], and capping cached cluster alignments
    /// to [`MAX_HANDLE_PROVENANCE_CLUSTERS`] and [`MAX_HANDLE_PROVENANCE_BYTES`].
    #[must_use]
    pub fn try_new(
        query_residues: Vec<Residue>,
        query_accession: Option<&str>,
        hits: &[TransitiveClusterHit],
    ) -> Option<Self> {
        Self::try_new_with_3d(query_residues, query_accession, None, None, None, hits)
    }

    /// Constructs a bounded [`HandleQueryProvenance`] optionally carrying 3D `State3Di-v2` and
    /// compact `12 B/res` `Cα` coordinates (`INV-E64-STRUCTURAL-3DI-PROVENANCE-5`), enforcing
    /// `MAX_HANDLE_PROVENANCE_QUERY_LEN`, `MAX_HANDLE_PROVENANCE_CLUSTERS`, and
    /// `MAX_HANDLE_PROVENANCE_BYTES` (`256 KiB`) strictly before returning `Some`.
    #[must_use]
    pub fn try_new_with_3d(
        query_residues: Vec<Residue>,
        query_accession: Option<&str>,
        query_states_3di: Option<Vec<State3Di>>,
        query_ca_coords: Option<Vec<[f32; 3]>>,
        query_p3d_chain_id: Option<P3dChainId>,
        hits: &[TransitiveClusterHit],
    ) -> Option<Self> {
        let q_len = query_residues.len();
        if q_len == 0 || q_len > MAX_HANDLE_PROVENANCE_QUERY_LEN {
            return None;
        }
        let acc_arc = query_accession
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(Arc::<str>::from);
        let (states_arc, ca_arc) = match (query_states_3di, query_ca_coords) {
            (Some(st), Some(ca)) if st.len() == q_len && ca.len() == q_len => (
                Some(Arc::<[State3Di]>::from(st)),
                Some(Arc::<[[f32; 3]]>::from(ca)),
            ),
            _ => (None, None),
        };
        let states_bytes = states_arc.as_ref().map_or(0u64, |s| s.len() as u64);
        let ca_bytes = ca_arc
            .as_ref()
            .map_or(0u64, |c| (c.len() as u64).saturating_mul(12));
        let mut budget_used = 96u64
            .saturating_add(q_len as u64)
            .saturating_add(acc_arc.as_deref().map_or(0, |s| s.len() as u64))
            .saturating_add(states_bytes)
            .saturating_add(ca_bytes);
        if budget_used > MAX_HANDLE_PROVENANCE_BYTES {
            return None;
        }
        let mut kept = Vec::with_capacity(hits.len().min(MAX_HANDLE_PROVENANCE_CLUSTERS));
        for hit in hits.iter().take(MAX_HANDLE_PROVENANCE_CLUSTERS) {
            let summary = HandleClusterHitSummary::from_transitive_hit(hit);
            let h_bytes = summary.estimated_bytes();
            if budget_used.saturating_add(h_bytes) > MAX_HANDLE_PROVENANCE_BYTES {
                break;
            }
            budget_used = budget_used.saturating_add(h_bytes);
            kept.push(summary);
        }
        Some(Self {
            query_residues: Arc::from(query_residues),
            query_accession: acc_arc,
            query_states_3di: states_arc,
            query_ca_coords: ca_arc,
            query_p3d_chain_id: if states_bytes > 0 {
                query_p3d_chain_id
            } else {
                None
            },
            matched_clusters: Arc::from(kept),
        })
    }

    /// Returns a cohesive 3D query anchor view when this provenance carries a valid 3D
    /// structural query anchor (`INV-E64-STRUCTURAL-3DI-PROVENANCE-5`).
    #[must_use]
    pub fn build_anchor_3d(&self) -> Option<ProvenanceAnchor3d<'_>> {
        let states = self.query_states_3di.as_deref()?;
        let ca = self.query_ca_coords.as_deref()?;
        if states.len() != self.query_residues.len() || ca.len() != self.query_residues.len() {
            return None;
        }
        let ca_coords: Vec<Option<[f32; 3]>> = ca
            .iter()
            .map(|&xyz| {
                (xyz[0].is_finite() && xyz[1].is_finite() && xyz[2].is_finite()).then_some(xyz)
            })
            .collect();
        Some(ProvenanceAnchor3d {
            states_3di: states,
            ca_coords,
        })
    }

    #[must_use]
    pub fn to_transitive_hits(&self) -> Vec<TransitiveClusterHit> {
        self.matched_clusters
            .iter()
            .map(HandleClusterHitSummary::to_transitive_hit)
            .collect()
    }

    #[inline]
    #[must_use]
    pub fn query_label(&self) -> &str {
        self.query_accession.as_deref().unwrap_or("query")
    }

    #[inline]
    #[must_use]
    pub fn estimated_bytes(&self) -> u64 {
        let states_bytes = self
            .query_states_3di
            .as_ref()
            .map_or(0u64, |s| s.len() as u64);
        let ca_bytes = self
            .query_ca_coords
            .as_ref()
            .map_or(0u64, |c| (c.len() as u64).saturating_mul(12));
        let mut bytes = 96u64
            .saturating_add(self.query_residues.len() as u64)
            .saturating_add(
                self.query_accession
                    .as_deref()
                    .map_or(0, |s| s.len() as u64),
            )
            .saturating_add(states_bytes)
            .saturating_add(ca_bytes);
        for hit in self.matched_clusters.iter() {
            bytes = bytes.saturating_add(hit.estimated_bytes());
        }
        bytes
    }
}

/// Pointer-scoped binding to a specific `.pvault` sequence vault (`INV-MCP-HANDLE-TIER-ISOLATION-2`).
///
/// Invariant: `seq_bitmap` is strictly non-empty (`INV-G5-HANDLE-NONEMPTY-HYGIENE`).
#[derive(Clone, Debug)]
pub struct VaultSeqHandleBinding {
    pub vault_name: String,
    pub vault_ptr: usize,
    pub universe_scope: HandleUniverseScope,
    pub seq_bitmap: RoaringBitmap,
    pub cluster_bitmap: RoaringBitmap,
    pub query_provenance: Option<Arc<HandleQueryProvenance>>,
}

impl VaultSeqHandleBinding {
    /// Estimates the in-memory byte footprint of this sequence-vault binding.
    #[inline]
    #[must_use]
    pub fn estimated_bytes(&self) -> u64 {
        64u64
            .saturating_add(self.vault_name.len() as u64)
            .saturating_add(self.seq_bitmap.serialized_size() as u64)
            .saturating_add(self.cluster_bitmap.serialized_size() as u64)
            .saturating_add(
                self.query_provenance
                    .as_deref()
                    .map_or(0, HandleQueryProvenance::estimated_bytes),
            )
    }
}

/// Pointer-scoped binding to an attached `.p3d` structure vault (`INV-W2A-DUAL-HANDLE-1`).
///
/// Invariant: `chain_bitmap` is strictly non-empty (`INV-G5-HANDLE-NONEMPTY-HYGIENE`).
#[derive(Clone, Debug)]
pub struct StructureHandleBinding {
    pub p3d_ptr: usize,
    pub chain_bitmap: RoaringBitmap,
}

impl StructureHandleBinding {
    /// Estimates the in-memory byte footprint of this `.p3d` chain binding.
    #[inline]
    #[must_use]
    pub fn estimated_bytes(&self) -> u64 {
        24u64.saturating_add(self.chain_bitmap.serialized_size() as u64)
    }
}

/// Closed 3-variant domain ADT eliminating empty handles and `Some(empty)` split-brain states
/// (`INV-G5-HANDLE-NONEMPTY-HYGIENE`, `INV-W2A-DUAL-HANDLE-1`).
#[derive(Clone, Debug)]
pub enum ResultSetBinding {
    /// Sequence-vault handle (`FROM <vault>`, `homolog_align`, `lookup_accession`, subclade slice).
    SeqOnly(VaultSeqHandleBinding),
    /// Structure-vault handle (`FROM structures`, unjoined `structural_3di`, single-`.p3d` federated `structural_3di`).
    StructureOnly(StructureHandleBinding),
    /// Dual handle minted by single-vault `structural_3di` when both sequence and `.p3d` chain bitmaps are non-empty.
    Dual {
        seq: VaultSeqHandleBinding,
        structure: StructureHandleBinding,
    },
}

impl ResultSetBinding {
    /// Returns the sequence-vault binding if present (`SeqOnly` or `Dual`).
    #[inline]
    #[must_use]
    pub const fn seq_binding(&self) -> Option<&VaultSeqHandleBinding> {
        match self {
            Self::SeqOnly(seq) | Self::Dual { seq, .. } => Some(seq),
            Self::StructureOnly(_) => None,
        }
    }

    /// Returns the `.p3d` structure-chain binding if present (`StructureOnly` or `Dual`).
    #[inline]
    #[must_use]
    pub const fn structure_binding(&self) -> Option<&StructureHandleBinding> {
        match self {
            Self::StructureOnly(structure) | Self::Dual { structure, .. } => Some(structure),
            Self::SeqOnly(_) => None,
        }
    }

    /// Estimates total heap footprint across all active bindings (`INV-W2A-HANDLE-MEM-ACCOUNTING-2`).
    #[inline]
    #[must_use]
    pub fn estimated_bytes(&self) -> u64 {
        let seq_bytes = self
            .seq_binding()
            .map_or(0, VaultSeqHandleBinding::estimated_bytes);
        let struct_bytes = self
            .structure_binding()
            .map_or(0, StructureHandleBinding::estimated_bytes);
        seq_bytes.saturating_add(struct_bytes)
    }
}

/// Cohesive input parameters for inserting a sequence-bound, structure-bound, or dual handle
/// into [`ResultSetStore`] without parameter bloat (`INV-W2A-DUAL-HANDLE-1`).
pub struct DualHandleInsert<'a, S: VaultStorage> {
    pub vault_name: &'a str,
    pub reader: &'a VaultReader<S>,
    pub universe_scope: HandleUniverseScope,
    pub seq_bitmap: RoaringBitmap,
    pub query_provenance: Option<Arc<HandleQueryProvenance>>,
    pub p3d_ptr: Option<usize>,
    pub structure_chain_bitmap: Option<RoaringBitmap>,
}

/// In-memory handle representing a non-empty filtered set of sequences and/or `.p3d` structure chains.
#[derive(Clone, Debug)]
pub struct ResultSetEntry {
    pub handle_id: ResultSetHandleId,
    pub binding: ResultSetBinding,
}

impl ResultSetEntry {
    /// Returns the sequence-vault binding if present (`SeqOnly` or `Dual`).
    #[inline]
    #[must_use]
    pub const fn seq_binding(&self) -> Option<&VaultSeqHandleBinding> {
        self.binding.seq_binding()
    }

    /// Returns the `.p3d` structure-chain binding if present (`StructureOnly` or `Dual`).
    #[inline]
    #[must_use]
    pub const fn structure_binding(&self) -> Option<&StructureHandleBinding> {
        self.binding.structure_binding()
    }

    /// Estimates the in-memory byte footprint of this handle's `RoaringBitmaps`, provenance, and metadata.
    #[inline]
    #[must_use]
    pub fn estimated_bytes(&self) -> u64 {
        self.binding.estimated_bytes()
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

    fn mint_handle_id(&mut self, policy: AuditHandlePolicy) -> Option<ResultSetHandleId> {
        match policy {
            AuditHandlePolicy::Enabled => {
                let id = ResultSetHandleId::Sequential(self.next_seq);
                self.next_seq = self.next_seq.saturating_add(1);
                Some(id)
            }
            AuditHandlePolicy::RandomCapability => {
                for _ in 0..8 {
                    let cand = ResultSetHandleId::mint_random()?;
                    if !self.handles.contains_key(&cand) {
                        return Some(cand);
                    }
                }
                None
            }
            AuditHandlePolicy::Disabled => None,
        }
    }

    fn insert_binding_with_policy(
        &mut self,
        policy: AuditHandlePolicy,
        binding: ResultSetBinding,
    ) -> Option<ResultSetEntry> {
        if !policy.permits_handles() {
            return None;
        }
        if binding.estimated_bytes() > self.max_bytes.as_u64() {
            return None;
        }
        let handle_id = self.mint_handle_id(policy)?;
        let entry = ResultSetEntry { handle_id, binding };
        self.insert_entry_evicting(entry.clone());
        Some(entry)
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
        let handle_id = ResultSetHandleId::Sequential(self.next_seq);
        self.next_seq = self.next_seq.saturating_add(1);
        let entry = ResultSetEntry {
            handle_id,
            binding: ResultSetBinding::SeqOnly(VaultSeqHandleBinding {
                vault_name: vault_name.to_owned(),
                vault_ptr: std::ptr::from_ref(reader) as usize,
                universe_scope,
                seq_bitmap,
                cluster_bitmap,
                query_provenance: None,
            }),
        };
        self.insert_entry_evicting(entry.clone());
        entry
    }

    /// Allocates and stores a bounded `ResultSetEntry` governed by `policy` (`Sequential` under
    /// `Enabled`, 64-bit CSPRNG `RandomCapability` under `RandomCapability`, `None` under
    /// `Disabled`), enforcing `entry_bytes <= max_bytes` strictly BEFORE minting or FIFO eviction
    /// (`INV-MCP-CROSS-TOOL-HANDLE-1`).
    pub fn insert_from_sequences_for_vault_with_policy<S: VaultStorage>(
        &mut self,
        policy: AuditHandlePolicy,
        vault_name: &str,
        reader: &VaultReader<S>,
        universe_scope: HandleUniverseScope,
        seq_bitmap: RoaringBitmap,
    ) -> Option<ResultSetEntry> {
        self.insert_from_sequences_for_vault_with_policy_and_provenance(
            policy,
            vault_name,
            reader,
            universe_scope,
            seq_bitmap,
            None,
        )
    }

    /// Allocates and stores a bounded `SeqOnly` [`ResultSetEntry`] with optional originating-query
    /// provenance, enforcing non-emptiness and byte accounting strictly before minting or eviction
    /// (`INV-E59-HANDLE-PROVENANCE-3`, `INV-G5-HANDLE-NONEMPTY-HYGIENE`).
    pub fn insert_from_sequences_for_vault_with_policy_and_provenance<S: VaultStorage>(
        &mut self,
        policy: AuditHandlePolicy,
        vault_name: &str,
        reader: &VaultReader<S>,
        universe_scope: HandleUniverseScope,
        seq_bitmap: RoaringBitmap,
        query_provenance: Option<Arc<HandleQueryProvenance>>,
    ) -> Option<ResultSetEntry> {
        if seq_bitmap.is_empty() || !policy.permits_handles() {
            return None;
        }
        let cluster_bitmap = reader.clusters_for_bitmap(&seq_bitmap);
        let binding = ResultSetBinding::SeqOnly(VaultSeqHandleBinding {
            vault_name: vault_name.to_owned(),
            vault_ptr: std::ptr::from_ref(reader) as usize,
            universe_scope,
            seq_bitmap,
            cluster_bitmap,
            query_provenance,
        });
        self.insert_binding_with_policy(policy, binding)
    }

    /// Allocates and stores a bounded `StructureOnly` [`ResultSetEntry`] scoped to `p3d_ptr`,
    /// rejecting empty bitmaps and oversized entries strictly before minting or FIFO eviction
    /// (`INV-W2A-DUAL-HANDLE-1`, `INV-W2A-HANDLE-MEM-ACCOUNTING-2`).
    pub fn insert_from_structures_with_policy(
        &mut self,
        policy: AuditHandlePolicy,
        p3d_ptr: usize,
        chain_bitmap: RoaringBitmap,
    ) -> Option<ResultSetEntry> {
        if chain_bitmap.is_empty() || !policy.permits_handles() {
            return None;
        }
        let binding = ResultSetBinding::StructureOnly(StructureHandleBinding {
            p3d_ptr,
            chain_bitmap,
        });
        self.insert_binding_with_policy(policy, binding)
    }

    /// Allocates and stores a bounded `Dual`, `SeqOnly`, or `StructureOnly` [`ResultSetEntry`]
    /// depending on which bitmaps are non-empty, guaranteeing empty and `Some(empty)` states are
    /// unrepresentable (`INV-W2A-DUAL-HANDLE-1`, `INV-W2A-HANDLE-MEM-ACCOUNTING-2`).
    pub fn insert_dual_with_policy<S: VaultStorage>(
        &mut self,
        policy: AuditHandlePolicy,
        req: DualHandleInsert<'_, S>,
    ) -> Option<ResultSetEntry> {
        if !policy.permits_handles() {
            return None;
        }
        let seq_binding = (!req.seq_bitmap.is_empty()).then(|| {
            let cluster_bitmap = req.reader.clusters_for_bitmap(&req.seq_bitmap);
            VaultSeqHandleBinding {
                vault_name: req.vault_name.to_owned(),
                vault_ptr: std::ptr::from_ref(req.reader) as usize,
                universe_scope: req.universe_scope,
                seq_bitmap: req.seq_bitmap,
                cluster_bitmap,
                query_provenance: req.query_provenance,
            }
        });
        let structure_binding = req
            .p3d_ptr
            .zip(req.structure_chain_bitmap)
            .filter(|(_, bm)| !bm.is_empty())
            .map(|(p3d_ptr, chain_bitmap)| StructureHandleBinding {
                p3d_ptr,
                chain_bitmap,
            });
        let binding = match (seq_binding, structure_binding) {
            (Some(seq), Some(structure)) => ResultSetBinding::Dual { seq, structure },
            (Some(seq), None) => ResultSetBinding::SeqOnly(seq),
            (None, Some(structure)) => ResultSetBinding::StructureOnly(structure),
            (None, None) => return None,
        };
        self.insert_binding_with_policy(policy, binding)
    }

    fn insert_entry_evicting(&mut self, entry: ResultSetEntry) {
        let entry_bytes = entry.estimated_bytes();
        let handle_id = entry.handle_id;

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
        self.handles.insert(handle_id, entry);
    }

    #[must_use]
    pub fn get(&self, id: ResultSetHandleId) -> Option<&ResultSetEntry> {
        self.get_with_policy(AuditHandlePolicy::Enabled, id)
    }

    /// Resolves `id` enforcing `policy.allows_result_set_read(id)` (`INV-MCP-CROSS-TOOL-HANDLE-1`).
    #[must_use]
    pub fn get_with_policy(
        &self,
        policy: AuditHandlePolicy,
        id: ResultSetHandleId,
    ) -> Option<&ResultSetEntry> {
        if !policy.allows_result_set_read(id) {
            return None;
        }
        self.handles.get(&id)
    }

    /// Resolves `id` and enforces cross-vault isolation.
    pub fn get_for_vault<S: VaultStorage>(
        &self,
        id: ResultSetHandleId,
        reader: &VaultReader<S>,
        target_vault_name: Option<&str>,
    ) -> anyhow::Result<&VaultSeqHandleBinding> {
        self.get_for_vault_with_policy(AuditHandlePolicy::Enabled, id, reader, target_vault_name)
    }

    /// Resolves `id` enforcing both `policy.allows_result_set_read(id)` and cross-vault isolation,
    /// returning the owning [`VaultSeqHandleBinding`] and failing closed on `StructureOnly` handles.
    pub fn get_for_vault_with_policy<S: VaultStorage>(
        &self,
        policy: AuditHandlePolicy,
        id: ResultSetHandleId,
        reader: &VaultReader<S>,
        target_vault_name: Option<&str>,
    ) -> anyhow::Result<&VaultSeqHandleBinding> {
        let entry = self
            .get_with_policy(policy, id)
            .ok_or_else(|| anyhow::anyhow!("Unknown or expired ResultSetHandleId: {id}"))?;
        let target_label = target_vault_name.unwrap_or("default");
        let Some(seq) = entry.seq_binding() else {
            anyhow::bail!(
                "Handle {id} is structure-only (no sequence-vault bitmap) and cannot be used on sequence vault '{target_label}'; query it with 'FROM structures WHERE {id} ...'"
            );
        };
        let expected_ptr = std::ptr::from_ref(reader) as usize;
        if seq.vault_ptr != expected_ptr {
            anyhow::bail!(
                "Cross-vault handle mismatch: handle {id} belongs to vault '{}' and cannot be applied to vault '{target_label}'",
                seq.vault_name
            );
        }
        Ok(seq)
    }

    /// Resolves `id` enforcing `policy.allows_result_set_read(id)` and `.p3d` pointer identity,
    /// returning an actionable hint when given a sequence-only handle (`INV-W2A-DUAL-HANDLE-1`).
    pub fn get_for_structure_vault_with_policy(
        &self,
        policy: AuditHandlePolicy,
        id: ResultSetHandleId,
        expected_p3d_ptr: usize,
    ) -> anyhow::Result<&StructureHandleBinding> {
        let entry = self.get_with_policy(policy, id).ok_or_else(|| {
            anyhow::anyhow!("Unknown, expired, or unauthorized ResultSetHandleId: {id}")
        })?;
        let Some(structure) = entry.structure_binding() else {
            let vname = entry
                .seq_binding()
                .map_or("default", |s| s.vault_name.as_str());
            anyhow::bail!(
                "Handle {id} (from sequence vault '{vname}') has no .p3d structure chain bitmap and cannot be used in FROM structures; use 'FROM {vname} WHERE {id} AND has_3d = true' or run pvault_search_homologs(mode='structural_3di', ..., where=...) to mint a structure-scoped handle"
            );
        };
        if structure.p3d_ptr != expected_p3d_ptr {
            anyhow::bail!(
                "Cross-structure-vault handle mismatch: handle {id} belongs to a different .p3d structure vault and cannot be applied to the active FROM structures target"
            );
        }
        Ok(structure)
    }

    #[must_use]
    pub fn get_by_str(&self, raw: &str) -> Option<&ResultSetEntry> {
        self.get_by_str_with_policy(AuditHandlePolicy::Enabled, raw)
    }

    /// Resolves `raw` enforcing `policy.allows_result_set_read(id)`.
    #[must_use]
    pub fn get_by_str_with_policy(
        &self,
        policy: AuditHandlePolicy,
        raw: &str,
    ) -> Option<&ResultSetEntry> {
        let id: ResultSetHandleId = raw.parse().ok()?;
        self.get_with_policy(policy, id)
    }

    /// Resolves `raw` if it parses as a [`ResultSetHandleId`], enforcing cross-vault isolation.
    pub fn get_by_str_for_vault<S: VaultStorage>(
        &self,
        raw: &str,
        reader: &VaultReader<S>,
        target_vault_name: Option<&str>,
    ) -> anyhow::Result<Option<&VaultSeqHandleBinding>> {
        self.get_by_str_for_vault_with_policy(
            AuditHandlePolicy::Enabled,
            raw,
            reader,
            target_vault_name,
        )
    }

    /// Resolves `raw` if it parses as a [`ResultSetHandleId`], enforcing both `policy` and
    /// cross-vault isolation.
    pub fn get_by_str_for_vault_with_policy<S: VaultStorage>(
        &self,
        policy: AuditHandlePolicy,
        raw: &str,
        reader: &VaultReader<S>,
        target_vault_name: Option<&str>,
    ) -> anyhow::Result<Option<&VaultSeqHandleBinding>> {
        let Ok(id) = raw.parse::<ResultSetHandleId>() else {
            return Ok(None);
        };
        let seq = self.get_for_vault_with_policy(policy, id, reader, target_vault_name)?;
        Ok(Some(seq))
    }
}

#[cfg(test)]
mod stdio_cap_tests {
    use super::*;

    #[test]
    fn stdio_handle_store_defaults_retain_64_handles() {
        assert_eq!(MAX_ACTIVE_AUDIT_HANDLES, 64);
        assert_eq!(MAX_ACTIVE_ARTIFACT_HANDLES, 64);

        let mut artifacts = TextArtifactStore::new();
        let first_id = artifacts
            .insert_with_policy(
                AuditHandlePolicy::Enabled,
                "a0",
                "text/plain",
                Arc::<str>::from("payload_0"),
            )
            .expect("first artifact id");
        let second_id = artifacts
            .insert_with_policy(
                AuditHandlePolicy::Enabled,
                "a1",
                "text/plain",
                Arc::<str>::from("payload_1"),
            )
            .expect("second artifact id");
        for _ in 2..64 {
            let _ = artifacts.insert_with_policy(
                AuditHandlePolicy::Enabled,
                "artifact",
                "text/plain",
                Arc::<str>::from("payload"),
            );
        }
        // Reading `first_id` proves 64 handles fit simultaneously and refreshes `first_id`
        // to MRU so `second_id` becomes the LRU eviction candidate on the 65th insert.
        assert!(
            artifacts
                .get_with_policy(AuditHandlePolicy::Enabled, first_id)
                .is_some(),
            "64th handle must not evict the 1st handle in local stdio TextArtifactStore"
        );
        let _ = artifacts.insert_with_policy(
            AuditHandlePolicy::Enabled,
            "a64",
            "text/plain",
            Arc::<str>::from("payload_64"),
        );
        assert!(
            artifacts
                .get_with_policy(AuditHandlePolicy::Enabled, second_id)
                .is_none(),
            "65th handle must evict least-recently-used handle under LRU cap of 64"
        );
        assert!(
            artifacts
                .get_with_policy(AuditHandlePolicy::Enabled, first_id)
                .is_some(),
            "recently accessed handle must survive 65th-handle LRU eviction"
        );
    }

    #[test]
    fn test_e59_handle_query_provenance_bounds_and_byte_accounting() {
        use pvault_core::types::Residue;

        // 1. Oversized query (> 4,096 aa) and empty query return None
        assert!(HandleQueryProvenance::try_new(Vec::new(), None, &[]).is_none());
        let giant = vec![Residue::A; MAX_HANDLE_PROVENANCE_QUERY_LEN + 1];
        assert!(HandleQueryProvenance::try_new(giant, Some("GIANT"), &[]).is_none());

        // 2. Valid provenance is byte-accounted in ResultSetStore
        let prov = HandleQueryProvenance::try_new(vec![Residue::A; 128], Some("P12345"), &[])
            .expect("valid provenance");
        assert!(prov.estimated_bytes() <= MAX_HANDLE_PROVENANCE_BYTES);
        let mut store_plain = ResultSetStore::new();
        let mut store_prov = ResultSetStore::new();
        let mut bm = RoaringBitmap::new();
        bm.insert(0);
        bm.insert(1);
        let mut cbm = RoaringBitmap::new();
        cbm.insert(0);
        let h_id = ResultSetHandleId::Sequential(NonZeroU64::MIN);
        store_plain.insert_entry_evicting(ResultSetEntry {
            handle_id: h_id,
            binding: ResultSetBinding::SeqOnly(VaultSeqHandleBinding {
                vault_name: "default".to_owned(),
                vault_ptr: 0x1234,
                universe_scope: HandleUniverseScope::Unmasked,
                seq_bitmap: bm.clone(),
                cluster_bitmap: cbm.clone(),
                query_provenance: None,
            }),
        });
        store_prov.insert_entry_evicting(ResultSetEntry {
            handle_id: h_id,
            binding: ResultSetBinding::SeqOnly(VaultSeqHandleBinding {
                vault_name: "default".to_owned(),
                vault_ptr: 0x1234,
                universe_scope: HandleUniverseScope::Unmasked,
                seq_bitmap: bm,
                cluster_bitmap: cbm,
                query_provenance: Some(Arc::new(prov)),
            }),
        });
        assert!(
            store_prov.total_bytes() > store_plain.total_bytes(),
            "ResultSetStore must account for HandleQueryProvenance heap bytes"
        );
        let entry = store_prov.handles.get(&h_id).expect("entry");
        assert!(
            entry
                .seq_binding()
                .is_some_and(|s| s.query_provenance.is_some())
        );
    }
}
