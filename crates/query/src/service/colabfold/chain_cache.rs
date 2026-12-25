//! Bounded, Byte-Capped, Short-TTL 2-Layer Per-Chain `ColabFold` MSA & Template LRU Cache
//! (`pvault_query::service::colabfold::chain_cache`, `RM-198`, `INV-COLABFOLD-CHAIN-CACHE-1`).
//!
//! Designed cleanly inside OSS `pvault-query` and keyed strictly by an opaque `[u8; 32]` tenant
//! scope digest so both multi-tenant HTTP servers and OSS `pvault serve` can reuse it with zero
//! upward dependencies (`INV-SPLIT-DAG-1`).
//!
//! # 2-Layer Key Separation
//! * **Layer 1 (`Layer1SearchKey`)**: Keyed strictly by `(scope_digest, primary_vault_fp,
//!   seq_sha256, pass_mode)` — shared across `/ticket/pair` (`PairedOnly`), `/ticket/msa`
//!   (`UnpairedOnly`), `UnpairedAndPaired`, and multi-binder campaigns despite differing
//!   `env_mode`, `template_mode`, `max_seqs`, `filter_mode`, `clone_prune_ceiling`, and
//!   `subsampling`. Stores `matched_clusters`, `query_pssm`, and lazily populated
//!   `seed_centroids`.
//! * **Layer 2**: Separate exact-knob-keyed entries for:
//!   - Primary `Arc<SynthesizedMsaBundle>` (`Layer2PrimaryMsaKey`),
//!   - Env-vault `Arc<SynthesizedMsaBundle>` (`Layer2EnvMsaKey`, including `primary_vault_fp`
//!     because `external_seed_centroids` originate from the primary vault),
//!   - Pre-boost per-chain `Arc<[P3dStructuralSearchHitDto]>` (`Layer2TemplateKey`, strictly
//!     before `boost_shared_quaternary_template_hits` and `q_id`/`.m8`/`.cif` emission).

use crate::colabfold::{ClonePruneCeiling, ColabFoldFilterMode, SynthesizedMsaBundle};
use crate::p3d_join::P3dJoinLoadPolicy;
use crate::reader::search::{SeedCentroidEntry, TransitiveClusterHit};
use crate::reader::{ExportedA3mRowSpan, MsaSubsamplingMode, VaultReader};
use crate::service::colabfold::TemplateSeedPolicy;
use pvault_core::search::{HomologSearchPassMode, QueryPssmProfile};
use pvault_core::sha256::Sha256Hasher;
use pvault_core::types::{DeltaOp, Residue, SequenceDelta};
use pvault_storage::backend::VaultStorage;
use pvault_storage::p3d::{LocalP3dMmapStorage, P3dStructuralSearchHitDto, StructureVaultReader};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::num::{NonZeroU32, NonZeroUsize};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Default hard memory ceiling for the in-process 2-layer per-chain cache (`192 MiB`).
pub const DEFAULT_CHAIN_CACHE_MAX_BYTES: NonZeroUsize = match NonZeroUsize::new(192 * 1024 * 1024) {
    Some(v) => v,
    None => unreachable!(),
};

/// Default maximum resident entry count across Layer 1 and Layer 2 (`4,096`).
pub const DEFAULT_CHAIN_CACHE_MAX_ENTRIES: NonZeroUsize = match NonZeroUsize::new(4_096) {
    Some(v) => v,
    None => unreachable!(),
};

/// Default hard TTL (`240 s`, within the `180–300 s` short-retention window).
pub const DEFAULT_CHAIN_CACHE_TTL: Duration = Duration::from_secs(240);

/// Conservative fixed per-entry accounting overhead (`HashMap` bucket + intrusive LRU node + key).
const ENTRY_OVERHEAD_BYTES: usize = 256;

/// Conservative per-residue heap allowance for `QueryPssmProfile` (covers `rows`, `col_gaps`,
/// `local_comp_bias`, `simd_rows_{unbiased,local_bias}`, and lazy striped SIMD profiles).
const PSSM_BYTES_PER_RESIDUE: usize = 512;

/// Closed 1-byte per-request cache policy (`INV-ZERO-RETENTION-SEQUENCE-IP`).
///
/// Exposed cleanly on `VaultService` and `ValidatedColabFoldRequest` so future `RM-124`
/// `CapabilityFlags::ZERO_RETENTION_IP` can bypass all chain caching with a single predicate.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChainCachePolicy {
    /// Permit reading from and populating the tenant-scoped per-chain cache.
    #[default]
    Enabled = 1,
    /// Strictly bypass the per-chain cache: zero reads, zero insertions, unchanged counters.
    Bypass = 2,
}

const _: () = assert!(core::mem::size_of::<ChainCachePolicy>() == 1);
const _: () = assert!(core::mem::size_of::<Option<ChainCachePolicy>>() == 1);

/// Fail-closed request-level chain cache authorization context attached to [`crate::service::VaultService`].
///
/// Defaults to [`Self::Disabled`] so unscoped callers never accidentally share entries under a
/// default all-zero scope digest.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum ChainCacheRequestContext {
    /// Caching disabled (fail-closed default on unscoped `VaultService::new`).
    #[default]
    Disabled,
    /// Tenant-scoped caching with explicit [`ChainCachePolicy`].
    Scoped {
        scope_digest: [u8; 32],
        policy: ChainCachePolicy,
    },
}

impl ChainCacheRequestContext {
    /// Returns the active 32-byte tenant scope digest iff caching is scoped and `Enabled`.
    #[inline]
    #[must_use]
    pub const fn active_scope_digest(self) -> Option<[u8; 32]> {
        match self {
            Self::Scoped {
                scope_digest,
                policy: ChainCachePolicy::Enabled,
            } => Some(scope_digest),
            Self::Disabled
            | Self::Scoped {
                policy: ChainCachePolicy::Bypass,
                ..
            } => None,
        }
    }
}

/// Closed 1-byte chain arity discriminator for Layer-2 template caching.
///
/// `resolve_p3d_template_hits_for_chain` branches on `parsed_chains.len() >= 2` (multimer PSSM
/// search config, per-protein deduplication, and template dedup policy).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum TemplateChainArity {
    Monomer = 1,
    Multimer = 2,
}

const _: () = assert!(core::mem::size_of::<TemplateChainArity>() == 1);
const _: () = assert!(core::mem::size_of::<Option<TemplateChainArity>>() == 1);

impl TemplateChainArity {
    #[inline]
    #[must_use]
    pub(crate) const fn from_chain_count(num_chains: usize) -> Self {
        if num_chains >= 2 {
            Self::Multimer
        } else {
            Self::Monomer
        }
    }
}

/// Canonical hashable mirror of [`MsaSubsamplingMode`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum SubsamplingKey {
    TopIdentity,
    MaxDiversityHhfilter {
        max_seq_identity: u8,
        target_depth: u16,
    },
    SubCladeAfCluster {
        num_subclades: u8,
        target_clade_idx: u8,
    },
}

impl From<MsaSubsamplingMode> for SubsamplingKey {
    #[inline]
    fn from(mode: MsaSubsamplingMode) -> Self {
        match mode {
            MsaSubsamplingMode::TopIdentity => Self::TopIdentity,
            MsaSubsamplingMode::MaxDiversityHhfilter {
                max_seq_identity,
                target_depth,
            } => Self::MaxDiversityHhfilter {
                max_seq_identity: max_seq_identity.get(),
                target_depth: target_depth.get(),
            },
            MsaSubsamplingMode::SubCladeAfCluster {
                num_subclades,
                target_clade_idx,
            } => Self::SubCladeAfCluster {
                num_subclades: num_subclades.get(),
                target_clade_idx,
            },
        }
    }
}

/// Cohesive Layer-2 synthesis knobs shared across primary MSA, env MSA, and pre-boost template keys.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Layer2SynthKnobs {
    pub(crate) pass_mode: HomologSearchPassMode,
    pub(crate) capped_max_seqs: NonZeroU32,
    pub(crate) filter_mode: ColabFoldFilterMode,
    pub(crate) effective_clone_prune: ClonePruneCeiling,
    pub(crate) subsampling: SubsamplingKey,
}

/// Request-scoped active cache view holding precomputed primary vault & per-unique-chain digests.
pub(crate) struct ActiveChainCache<'a> {
    pub(crate) cache: &'a ColabFoldChainCache,
    pub(crate) scope_digest: [u8; 32],
    pub(crate) primary_vault_fp: [u8; 32],
    pub(crate) unique_seq_hashes: Vec<[u8; 32]>,
}

impl<'a> ActiveChainCache<'a> {
    #[must_use]
    pub(crate) fn new<S: VaultStorage>(
        cache: &'a ColabFoldChainCache,
        scope_digest: [u8; 32],
        reader: &VaultReader<S>,
        parsed_chains: &[crate::colabfold::ParsedFastaChain],
        unique_reps: &[usize],
    ) -> Self {
        let primary_vault_fp = vault_reader_fingerprint(reader);
        let unique_seq_hashes = unique_reps
            .iter()
            .map(|&rep_idx| sequence_sha256(&parsed_chains[rep_idx].residues))
            .collect();
        Self {
            cache,
            scope_digest,
            primary_vault_fp,
            unique_seq_hashes,
        }
    }

    #[inline]
    #[must_use]
    pub(crate) fn layer1_key(
        &self,
        u_idx: usize,
        pass_mode: HomologSearchPassMode,
    ) -> Layer1SearchKey {
        Layer1SearchKey {
            scope_digest: self.scope_digest,
            primary_vault_fp: self.primary_vault_fp,
            seq_sha256: self.unique_seq_hashes[u_idx],
            pass_mode,
        }
    }

    #[inline]
    #[must_use]
    pub(crate) fn layer2_primary_key(
        &self,
        u_idx: usize,
        knobs: Layer2SynthKnobs,
    ) -> Layer2PrimaryMsaKey {
        Layer2PrimaryMsaKey {
            scope_digest: self.scope_digest,
            primary_vault_fp: self.primary_vault_fp,
            seq_sha256: self.unique_seq_hashes[u_idx],
            pass_mode: knobs.pass_mode,
            capped_max_seqs: knobs.capped_max_seqs,
            filter_mode: knobs.filter_mode,
            effective_clone_prune: knobs.effective_clone_prune,
            subsampling: knobs.subsampling,
        }
    }

    #[inline]
    #[must_use]
    pub(crate) fn layer2_env_key(
        &self,
        u_idx: usize,
        env_vaults_fp: [u8; 32],
        knobs: Layer2SynthKnobs,
    ) -> Layer2EnvMsaKey {
        Layer2EnvMsaKey {
            scope_digest: self.scope_digest,
            primary_vault_fp: self.primary_vault_fp,
            env_vaults_fp,
            seq_sha256: self.unique_seq_hashes[u_idx],
            pass_mode: knobs.pass_mode,
            capped_max_seqs: knobs.capped_max_seqs,
            filter_mode: knobs.filter_mode,
            effective_clone_prune: knobs.effective_clone_prune,
            subsampling: knobs.subsampling,
        }
    }

    #[inline]
    #[must_use]
    pub(crate) fn layer2_template_key(
        &self,
        u_idx: usize,
        p3d_fp: [u8; 32],
        knobs: Layer2SynthKnobs,
        template_seed_policy: TemplateSeedPolicy,
        chain_arity: TemplateChainArity,
        header_acc_hint_fp: [u8; 32],
    ) -> Layer2TemplateKey {
        Layer2TemplateKey {
            scope_digest: self.scope_digest,
            primary_vault_fp: self.primary_vault_fp,
            p3d_fp,
            seq_sha256: self.unique_seq_hashes[u_idx],
            pass_mode: knobs.pass_mode,
            capped_max_seqs: knobs.capped_max_seqs,
            filter_mode: knobs.filter_mode,
            effective_clone_prune: knobs.effective_clone_prune,
            subsampling: knobs.subsampling,
            template_seed_policy,
            chain_arity,
            header_acc_hint_fp,
        }
    }
}

/// Layer-1 key shared across `/ticket/pair` (`PairedOnly`), `/ticket/msa` (`UnpairedOnly`),
/// `UnpairedAndPaired`, and multi-binder campaigns.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Layer1SearchKey {
    pub(crate) scope_digest: [u8; 32],
    pub(crate) primary_vault_fp: [u8; 32],
    pub(crate) seq_sha256: [u8; 32],
    pub(crate) pass_mode: HomologSearchPassMode,
}

/// Layer-2 key for primary vault [`SynthesizedMsaBundle`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Layer2PrimaryMsaKey {
    pub(crate) scope_digest: [u8; 32],
    pub(crate) primary_vault_fp: [u8; 32],
    pub(crate) seq_sha256: [u8; 32],
    pub(crate) pass_mode: HomologSearchPassMode,
    pub(crate) capped_max_seqs: NonZeroU32,
    pub(crate) filter_mode: ColabFoldFilterMode,
    pub(crate) effective_clone_prune: ClonePruneCeiling,
    pub(crate) subsampling: SubsamplingKey,
}

/// Layer-2 key for merged environmental vault [`SynthesizedMsaBundle`].
///
/// Includes `primary_vault_fp` because `external_seed_centroids` originate from the primary vault.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Layer2EnvMsaKey {
    pub(crate) scope_digest: [u8; 32],
    pub(crate) primary_vault_fp: [u8; 32],
    pub(crate) env_vaults_fp: [u8; 32],
    pub(crate) seq_sha256: [u8; 32],
    pub(crate) pass_mode: HomologSearchPassMode,
    pub(crate) capped_max_seqs: NonZeroU32,
    pub(crate) filter_mode: ColabFoldFilterMode,
    pub(crate) effective_clone_prune: ClonePruneCeiling,
    pub(crate) subsampling: SubsamplingKey,
}

/// Layer-2 key for pre-boost per-chain `.p3d` structural template hits.
///
/// Strictly omits `template_mode` (`M8Only` vs `M8AndCif` share identical pre-boost hits), partner
/// chains (quaternary boost runs post-cache), and `q_id` (`.m8`/`.cif` emission runs post-cache).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Layer2TemplateKey {
    pub(crate) scope_digest: [u8; 32],
    pub(crate) primary_vault_fp: [u8; 32],
    pub(crate) p3d_fp: [u8; 32],
    pub(crate) seq_sha256: [u8; 32],
    pub(crate) pass_mode: HomologSearchPassMode,
    pub(crate) capped_max_seqs: NonZeroU32,
    pub(crate) filter_mode: ColabFoldFilterMode,
    pub(crate) effective_clone_prune: ClonePruneCeiling,
    pub(crate) subsampling: SubsamplingKey,
    pub(crate) template_seed_policy: TemplateSeedPolicy,
    pub(crate) chain_arity: TemplateChainArity,
    pub(crate) header_acc_hint_fp: [u8; 32],
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
enum ChainCacheKey {
    Layer1PrimarySearch(Layer1SearchKey),
    Layer2PrimaryMsa(Layer2PrimaryMsaKey),
    Layer2EnvMsa(Layer2EnvMsaKey),
    Layer2Templates(Layer2TemplateKey),
}

/// Cached Layer-1 primary homology search, cluster-expansion PSSM, and optional env seed centroids.
#[derive(Clone, Debug)]
pub(crate) struct Layer1PrimarySearchValue {
    pub(crate) matched_clusters: Arc<[TransitiveClusterHit]>,
    pub(crate) query_pssm: Option<Arc<QueryPssmProfile>>,
    pub(crate) seed_centroids: Option<Arc<[SeedCentroidEntry]>>,
}

#[derive(Clone, Debug)]
enum ChainCacheValue {
    Layer1PrimarySearch(Layer1PrimarySearchValue),
    Layer2PrimaryMsa(Arc<SynthesizedMsaBundle>),
    Layer2EnvMsa(Arc<SynthesizedMsaBundle>),
    Layer2Templates(Arc<[P3dStructuralSearchHitDto]>),
}

/// Configuration for [`ColabFoldChainCache`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ColabFoldChainCacheConfig {
    pub max_bytes: NonZeroUsize,
    pub max_entries: NonZeroUsize,
    pub ttl: Duration,
}

impl Default for ColabFoldChainCacheConfig {
    fn default() -> Self {
        Self {
            max_bytes: DEFAULT_CHAIN_CACHE_MAX_BYTES,
            max_entries: DEFAULT_CHAIN_CACHE_MAX_ENTRIES,
            ttl: DEFAULT_CHAIN_CACHE_TTL,
        }
    }
}

/// Safe aggregate-only telemetry summary of [`ColabFoldChainCache`] (zero sequence or tenant leakage).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChainCacheSummaryDto {
    pub active_entries: usize,
    pub max_entries: usize,
    pub total_bytes: usize,
    pub max_bytes: usize,
    pub ttl_secs: u64,
    pub layer1_hits: u64,
    pub layer1_misses: u64,
    pub layer2_primary_hits: u64,
    pub layer2_primary_misses: u64,
    pub layer2_env_hits: u64,
    pub layer2_env_misses: u64,
    pub layer2_template_hits: u64,
    pub layer2_template_misses: u64,
    pub evictions: u64,
    pub expirations: u64,
    pub oversize_rejections: u64,
}

#[derive(Clone, Debug)]
enum CacheClock {
    Monotonic { anchor: Instant },
    Manual(Arc<AtomicU64>),
}

impl CacheClock {
    #[inline]
    fn now_ms(&self) -> u64 {
        match self {
            Self::Monotonic { anchor } => {
                u64::try_from(anchor.elapsed().as_millis()).unwrap_or(u64::MAX)
            }
            Self::Manual(ms) => ms.load(Ordering::Acquire),
        }
    }
}

struct CacheSlot {
    key: ChainCacheKey,
    value: ChainCacheValue,
    byte_size: usize,
    expires_at_ms: u64,
    prev: Option<u32>,
    next: Option<u32>,
}

struct ChainCacheInner {
    slots: Vec<Option<CacheSlot>>,
    free_slots: Vec<u32>,
    head: Option<u32>,
    tail: Option<u32>,
    index: HashMap<ChainCacheKey, u32>,
    total_bytes: usize,
    active_entries: usize,
    layer1_hits: u64,
    layer1_misses: u64,
    layer2_primary_hits: u64,
    layer2_primary_misses: u64,
    layer2_env_hits: u64,
    layer2_env_misses: u64,
    layer2_template_hits: u64,
    layer2_template_misses: u64,
    evictions: u64,
    expirations: u64,
    oversize_rejections: u64,
}

#[derive(Copy, Clone)]
struct CacheBudgetPolicy {
    now_ms: u64,
    ttl_ms: u64,
    max_bytes: usize,
    max_entries: usize,
}

impl ChainCacheInner {
    fn new() -> Self {
        Self {
            slots: Vec::new(),
            free_slots: Vec::new(),
            head: None,
            tail: None,
            index: HashMap::new(),
            total_bytes: 0,
            active_entries: 0,
            layer1_hits: 0,
            layer1_misses: 0,
            layer2_primary_hits: 0,
            layer2_primary_misses: 0,
            layer2_env_hits: 0,
            layer2_env_misses: 0,
            layer2_template_hits: 0,
            layer2_template_misses: 0,
            evictions: 0,
            expirations: 0,
            oversize_rejections: 0,
        }
    }

    fn clear_after_poison(&mut self) {
        self.slots.clear();
        self.free_slots.clear();
        self.head = None;
        self.tail = None;
        self.index.clear();
        self.total_bytes = 0;
        self.active_entries = 0;
    }

    fn unlink_slot(&mut self, slot_idx: u32) {
        let Some((prev, next)) = self
            .slots
            .get(slot_idx as usize)
            .and_then(Option::as_ref)
            .map(|s| (s.prev, s.next))
        else {
            return;
        };
        if let Some(p) = prev {
            if let Some(Some(p_slot)) = self.slots.get_mut(p as usize) {
                p_slot.next = next;
            }
        } else {
            self.head = next;
        }
        if let Some(n) = next {
            if let Some(Some(n_slot)) = self.slots.get_mut(n as usize) {
                n_slot.prev = prev;
            }
        } else {
            self.tail = prev;
        }
        if let Some(Some(cur)) = self.slots.get_mut(slot_idx as usize) {
            cur.prev = None;
            cur.next = None;
        }
    }

    fn push_tail(&mut self, slot_idx: u32) {
        let prev_tail = self.tail;
        if let Some(Some(cur)) = self.slots.get_mut(slot_idx as usize) {
            cur.prev = prev_tail;
            cur.next = None;
        }
        if let Some(pt) = prev_tail {
            if let Some(Some(pt_slot)) = self.slots.get_mut(pt as usize) {
                pt_slot.next = Some(slot_idx);
            }
        } else {
            self.head = Some(slot_idx);
        }
        self.tail = Some(slot_idx);
    }

    fn move_to_tail(&mut self, slot_idx: u32) {
        if self.tail == Some(slot_idx) {
            return;
        }
        self.unlink_slot(slot_idx);
        self.push_tail(slot_idx);
    }

    fn remove_slot(&mut self, slot_idx: u32) {
        self.unlink_slot(slot_idx);
        if let Some(slot_cell) = self.slots.get_mut(slot_idx as usize)
            && let Some(removed) = slot_cell.take()
        {
            self.index.remove(&removed.key);
            self.total_bytes = self.total_bytes.saturating_sub(removed.byte_size);
            self.active_entries = self.active_entries.saturating_sub(1);
            self.free_slots.push(slot_idx);
        }
    }

    fn sweep_expired_from_head(&mut self, now_ms: u64, skip_slot: Option<u32>) {
        let mut cursor = self.head;
        while let Some(slot_idx) = cursor {
            let Some((next, expired)) = self
                .slots
                .get(slot_idx as usize)
                .and_then(Option::as_ref)
                .map(|s| (s.next, now_ms >= s.expires_at_ms))
            else {
                break;
            };
            if !expired {
                break;
            }
            if skip_slot == Some(slot_idx) {
                cursor = next;
                continue;
            }
            self.remove_slot(slot_idx);
            self.expirations = self.expirations.saturating_add(1);
            cursor = next;
        }
    }

    fn evict_for_budget(
        &mut self,
        incoming_bytes: usize,
        incoming_entries: usize,
        max_bytes: usize,
        max_entries: usize,
        now_ms: u64,
        skip_slot: Option<u32>,
    ) {
        self.sweep_expired_from_head(now_ms, skip_slot);
        while self.total_bytes.saturating_add(incoming_bytes) > max_bytes
            || self.active_entries.saturating_add(incoming_entries) > max_entries
        {
            let victim = match self.head {
                Some(h) if skip_slot == Some(h) => self
                    .slots
                    .get(h as usize)
                    .and_then(Option::as_ref)
                    .and_then(|s| s.next),
                other => other,
            };
            let Some(victim_idx) = victim else {
                break;
            };
            let is_expired = self
                .slots
                .get(victim_idx as usize)
                .and_then(Option::as_ref)
                .is_some_and(|s| now_ms >= s.expires_at_ms);
            self.remove_slot(victim_idx);
            if is_expired {
                self.expirations = self.expirations.saturating_add(1);
            } else {
                self.evictions = self.evictions.saturating_add(1);
            }
        }
    }

    fn get_live(&mut self, key: &ChainCacheKey, now_ms: u64) -> Option<ChainCacheValue> {
        let slot_idx = *self.index.get(key)?;
        let is_expired = self
            .slots
            .get(slot_idx as usize)
            .and_then(Option::as_ref)
            .is_some_and(|s| now_ms >= s.expires_at_ms);
        if is_expired {
            self.remove_slot(slot_idx);
            self.expirations = self.expirations.saturating_add(1);
            return None;
        }
        self.move_to_tail(slot_idx);
        self.slots
            .get(slot_idx as usize)
            .and_then(Option::as_ref)
            .map(|s| s.value.clone())
    }

    fn insert_entry(
        &mut self,
        key: ChainCacheKey,
        value: ChainCacheValue,
        byte_size: usize,
        budget: CacheBudgetPolicy,
    ) {
        if budget.ttl_ms == 0 {
            return;
        }
        if byte_size > budget.max_bytes {
            self.oversize_rejections = self.oversize_rejections.saturating_add(1);
            return;
        }
        let expires_at_ms = budget.now_ms.saturating_add(budget.ttl_ms);

        // Overwrite existing key atomically in-place without leaking old bytes or duplicating slots.
        if let Some(&existing_idx) = self.index.get(&key) {
            let old_bytes = self
                .slots
                .get(existing_idx as usize)
                .and_then(Option::as_ref)
                .map_or(0, |s| s.byte_size);
            if byte_size > old_bytes {
                self.evict_for_budget(
                    byte_size - old_bytes,
                    0,
                    budget.max_bytes,
                    budget.max_entries,
                    budget.now_ms,
                    Some(existing_idx),
                );
            }
            if let Some(Some(slot)) = self.slots.get_mut(existing_idx as usize) {
                self.total_bytes = self
                    .total_bytes
                    .saturating_sub(old_bytes)
                    .saturating_add(byte_size);
                slot.value = value;
                slot.byte_size = byte_size;
                slot.expires_at_ms = expires_at_ms;
            }
            self.move_to_tail(existing_idx);
            return;
        }

        self.evict_for_budget(
            byte_size,
            1,
            budget.max_bytes,
            budget.max_entries,
            budget.now_ms,
            None,
        );
        if self.total_bytes.saturating_add(byte_size) > budget.max_bytes
            || self.active_entries.saturating_add(1) > budget.max_entries
        {
            self.oversize_rejections = self.oversize_rejections.saturating_add(1);
            return;
        }

        let new_slot = CacheSlot {
            key,
            value,
            byte_size,
            expires_at_ms,
            prev: None,
            next: None,
        };
        let slot_idx = if let Some(reused) = self.free_slots.pop() {
            self.slots[reused as usize] = Some(new_slot);
            reused
        } else {
            let Ok(idx) = u32::try_from(self.slots.len()) else {
                self.oversize_rejections = self.oversize_rejections.saturating_add(1);
                return;
            };
            self.slots.push(Some(new_slot));
            idx
        };
        self.index.insert(key, slot_idx);
        self.push_tail(slot_idx);
        self.total_bytes = self.total_bytes.saturating_add(byte_size);
        self.active_entries = self.active_entries.saturating_add(1);
    }

    fn upgrade_layer1_seeds(
        &mut self,
        key: Layer1SearchKey,
        seeds: Arc<[SeedCentroidEntry]>,
        now_ms: u64,
        max_bytes: usize,
        max_entries: usize,
    ) {
        let cache_key = ChainCacheKey::Layer1PrimarySearch(key);
        let Some(&slot_idx) = self.index.get(&cache_key) else {
            return;
        };
        let is_expired = self
            .slots
            .get(slot_idx as usize)
            .and_then(Option::as_ref)
            .is_some_and(|s| now_ms >= s.expires_at_ms);
        if is_expired {
            self.remove_slot(slot_idx);
            self.expirations = self.expirations.saturating_add(1);
            return;
        }

        let Some((old_bytes, already_has_seeds)) = self
            .slots
            .get(slot_idx as usize)
            .and_then(Option::as_ref)
            .and_then(|s| match &s.value {
                ChainCacheValue::Layer1PrimarySearch(v) => {
                    Some((s.byte_size, v.seed_centroids.is_some()))
                }
                _ => None,
            })
        else {
            return;
        };
        if already_has_seeds {
            return;
        }

        let delta_bytes = estimate_seed_centroids_bytes(&seeds);
        let new_bytes = old_bytes.saturating_add(delta_bytes);
        if new_bytes > max_bytes {
            self.oversize_rejections = self.oversize_rejections.saturating_add(1);
            return;
        }
        self.evict_for_budget(
            delta_bytes,
            0,
            max_bytes,
            max_entries,
            now_ms,
            Some(slot_idx),
        );
        if self.total_bytes.saturating_add(delta_bytes) > max_bytes {
            self.oversize_rejections = self.oversize_rejections.saturating_add(1);
            return;
        }
        if let Some(Some(slot)) = self.slots.get_mut(slot_idx as usize)
            && let ChainCacheValue::Layer1PrimarySearch(ref mut val) = slot.value
        {
            val.seed_centroids = Some(seeds);
            slot.byte_size = new_bytes;
            self.total_bytes = self.total_bytes.saturating_add(delta_bytes);
        }
        self.move_to_tail(slot_idx);
    }
}

/// Thread-safe, bounded, byte-capped, short-TTL 2-layer per-chain LRU cache for `ColabFold`
/// homology search, MSA synthesis, and pre-boost structural templates (`INV-COLABFOLD-CHAIN-CACHE-1`).
pub struct ColabFoldChainCache {
    config: ColabFoldChainCacheConfig,
    ttl_ms: u64,
    clock: CacheClock,
    inner: Mutex<ChainCacheInner>,
}

impl std::fmt::Debug for ColabFoldChainCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ColabFoldChainCache")
            .field("config", &self.config)
            .field("summary", &self.summary_snapshot())
            .finish_non_exhaustive()
    }
}

impl Default for ColabFoldChainCache {
    fn default() -> Self {
        Self::new(ColabFoldChainCacheConfig::default())
    }
}

impl ColabFoldChainCache {
    /// Creates a new [`ColabFoldChainCache`] with the provided byte ceiling, entry cap, and TTL.
    #[must_use]
    pub fn new(config: ColabFoldChainCacheConfig) -> Self {
        let ttl_ms = u64::try_from(config.ttl.as_millis()).unwrap_or(u64::MAX);
        Self {
            config,
            ttl_ms,
            clock: CacheClock::Monotonic {
                anchor: Instant::now(),
            },
            inner: Mutex::new(ChainCacheInner::new()),
        }
    }

    /// Creates a new [`ColabFoldChainCache`] driven by an explicit manual millisecond clock for
    /// deterministic TTL expiration testing without `std::thread::sleep`.
    #[must_use]
    pub fn with_manual_clock(config: ColabFoldChainCacheConfig, clock_ms: Arc<AtomicU64>) -> Self {
        let ttl_ms = u64::try_from(config.ttl.as_millis()).unwrap_or(u64::MAX);
        Self {
            config,
            ttl_ms,
            clock: CacheClock::Manual(clock_ms),
            inner: Mutex::new(ChainCacheInner::new()),
        }
    }

    /// Returns a bounded $O(1)$ aggregate-only telemetry snapshot with zero sequence/tenant data.
    #[must_use]
    pub fn summary_snapshot(&self) -> ChainCacheSummaryDto {
        let guard = self.lock_inner();
        ChainCacheSummaryDto {
            active_entries: guard.active_entries,
            max_entries: self.config.max_entries.get(),
            total_bytes: guard.total_bytes,
            max_bytes: self.config.max_bytes.get(),
            ttl_secs: self.config.ttl.as_secs(),
            layer1_hits: guard.layer1_hits,
            layer1_misses: guard.layer1_misses,
            layer2_primary_hits: guard.layer2_primary_hits,
            layer2_primary_misses: guard.layer2_primary_misses,
            layer2_env_hits: guard.layer2_env_hits,
            layer2_env_misses: guard.layer2_env_misses,
            layer2_template_hits: guard.layer2_template_hits,
            layer2_template_misses: guard.layer2_template_misses,
            evictions: guard.evictions,
            expirations: guard.expirations,
            oversize_rejections: guard.oversize_rejections,
        }
    }

    fn lock_inner(&self) -> std::sync::MutexGuard<'_, ChainCacheInner> {
        self.inner.lock().unwrap_or_else(|poisoned| {
            let mut g = poisoned.into_inner();
            g.clear_after_poison();
            g
        })
    }

    #[inline]
    fn budget_now(&self) -> CacheBudgetPolicy {
        CacheBudgetPolicy {
            now_ms: self.clock.now_ms(),
            ttl_ms: self.ttl_ms,
            max_bytes: self.config.max_bytes.get(),
            max_entries: self.config.max_entries.get(),
        }
    }

    pub(crate) fn get_layer1(&self, key: Layer1SearchKey) -> Option<Layer1PrimarySearchValue> {
        let now_ms = self.clock.now_ms();
        let mut guard = self.lock_inner();
        if let Some(ChainCacheValue::Layer1PrimarySearch(val)) =
            guard.get_live(&ChainCacheKey::Layer1PrimarySearch(key), now_ms)
        {
            guard.layer1_hits = guard.layer1_hits.saturating_add(1);
            Some(val)
        } else {
            guard.layer1_misses = guard.layer1_misses.saturating_add(1);
            None
        }
    }

    pub(crate) fn insert_layer1(&self, key: Layer1SearchKey, val: Layer1PrimarySearchValue) {
        let byte_size = estimate_layer1_bytes(&val);
        let budget = self.budget_now();
        let mut guard = self.lock_inner();
        guard.insert_entry(
            ChainCacheKey::Layer1PrimarySearch(key),
            ChainCacheValue::Layer1PrimarySearch(val),
            byte_size,
            budget,
        );
    }

    pub(crate) fn upgrade_layer1_seeds(
        &self,
        key: Layer1SearchKey,
        seeds: Arc<[SeedCentroidEntry]>,
    ) {
        let now_ms = self.clock.now_ms();
        let mut guard = self.lock_inner();
        guard.upgrade_layer1_seeds(
            key,
            seeds,
            now_ms,
            self.config.max_bytes.get(),
            self.config.max_entries.get(),
        );
    }

    pub(crate) fn get_layer2_primary(
        &self,
        key: Layer2PrimaryMsaKey,
    ) -> Option<Arc<SynthesizedMsaBundle>> {
        let now_ms = self.clock.now_ms();
        let mut guard = self.lock_inner();
        if let Some(ChainCacheValue::Layer2PrimaryMsa(bundle)) =
            guard.get_live(&ChainCacheKey::Layer2PrimaryMsa(key), now_ms)
        {
            guard.layer2_primary_hits = guard.layer2_primary_hits.saturating_add(1);
            Some(bundle)
        } else {
            guard.layer2_primary_misses = guard.layer2_primary_misses.saturating_add(1);
            None
        }
    }

    pub(crate) fn insert_layer2_primary(
        &self,
        key: Layer2PrimaryMsaKey,
        bundle: Arc<SynthesizedMsaBundle>,
    ) {
        let byte_size = estimate_msa_bundle_bytes(&bundle);
        let budget = self.budget_now();
        let mut guard = self.lock_inner();
        guard.insert_entry(
            ChainCacheKey::Layer2PrimaryMsa(key),
            ChainCacheValue::Layer2PrimaryMsa(bundle),
            byte_size,
            budget,
        );
    }

    pub(crate) fn get_layer2_env(&self, key: Layer2EnvMsaKey) -> Option<Arc<SynthesizedMsaBundle>> {
        let now_ms = self.clock.now_ms();
        let mut guard = self.lock_inner();
        if let Some(ChainCacheValue::Layer2EnvMsa(bundle)) =
            guard.get_live(&ChainCacheKey::Layer2EnvMsa(key), now_ms)
        {
            guard.layer2_env_hits = guard.layer2_env_hits.saturating_add(1);
            Some(bundle)
        } else {
            guard.layer2_env_misses = guard.layer2_env_misses.saturating_add(1);
            None
        }
    }

    pub(crate) fn insert_layer2_env(
        &self,
        key: Layer2EnvMsaKey,
        bundle: Arc<SynthesizedMsaBundle>,
    ) {
        let byte_size = estimate_msa_bundle_bytes(&bundle);
        let budget = self.budget_now();
        let mut guard = self.lock_inner();
        guard.insert_entry(
            ChainCacheKey::Layer2EnvMsa(key),
            ChainCacheValue::Layer2EnvMsa(bundle),
            byte_size,
            budget,
        );
    }

    pub(crate) fn get_layer2_templates(
        &self,
        key: Layer2TemplateKey,
    ) -> Option<Arc<[P3dStructuralSearchHitDto]>> {
        let now_ms = self.clock.now_ms();
        let mut guard = self.lock_inner();
        if let Some(ChainCacheValue::Layer2Templates(hits)) =
            guard.get_live(&ChainCacheKey::Layer2Templates(key), now_ms)
        {
            guard.layer2_template_hits = guard.layer2_template_hits.saturating_add(1);
            Some(hits)
        } else {
            guard.layer2_template_misses = guard.layer2_template_misses.saturating_add(1);
            None
        }
    }

    pub(crate) fn insert_layer2_templates(
        &self,
        key: Layer2TemplateKey,
        hits: Arc<[P3dStructuralSearchHitDto]>,
    ) {
        let byte_size = estimate_template_hits_bytes(&hits);
        let budget = self.budget_now();
        let mut guard = self.lock_inner();
        guard.insert_entry(
            ChainCacheKey::Layer2Templates(key),
            ChainCacheValue::Layer2Templates(hits),
            byte_size,
            budget,
        );
    }
}

// ---------------------------------------------------------------------------
// Deterministic Fingerprinting Helpers
// ---------------------------------------------------------------------------

/// Computes a collision-free SHA-256 digest of a canonical [`Residue`] sequence.
#[must_use]
pub(crate) fn sequence_sha256(residues: &[Residue]) -> [u8; 32] {
    let mut hasher = Sha256Hasher::new();
    hasher.update(b"pvault-cf-seq-v1\0");
    let mut buf = [0u8; 256];
    for chunk in residues.chunks(buf.len()) {
        for (dst, &r) in buf.iter_mut().zip(chunk.iter()) {
            *dst = r.to_ascii_upper();
        }
        hasher.update(&buf[..chunk.len()]);
    }
    hasher.finalize_raw()
}

/// Computes an $O(1)$ cryptographic fingerprint of a `.pvault` [`VaultReader`]'s immutable header.
#[must_use]
pub(crate) fn vault_reader_fingerprint<S: VaultStorage>(reader: &VaultReader<S>) -> [u8; 32] {
    let mut hasher = Sha256Hasher::new();
    hasher.update(b"pvault-cf-vault-v1\0");
    hasher.update(bytemuck::bytes_of(reader.index_view().header()));
    hasher.finalize_raw()
}

/// Computes an ordered cryptographic fingerprint across attached environmental `.pvault` readers.
#[must_use]
pub(crate) fn env_vaults_fingerprint<S: VaultStorage>(
    env_vaults: &[Arc<VaultReader<S>>],
) -> [u8; 32] {
    let mut hasher = Sha256Hasher::new();
    hasher.update(b"pvault-cf-env-v1\0");
    hasher.update(&(env_vaults.len() as u64).to_le_bytes());
    for reader in env_vaults {
        let fp = vault_reader_fingerprint(reader);
        hasher.update(&fp);
    }
    hasher.finalize_raw()
}

/// Computes an $O(1)$ cryptographic fingerprint of a `.p3d` structure vault and `.p3djoin` load policy.
#[must_use]
pub(crate) fn structure_vault_fingerprint(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    join_policy: P3dJoinLoadPolicy,
) -> [u8; 32] {
    let mut hasher = Sha256Hasher::new();
    hasher.update(b"pvault-cf-p3d-v1\0");
    hasher.update(bytemuck::bytes_of(p3d.index_view().header()));
    hasher.update(&p3d.companion_p1d().index_view().header().dataset_uuid);
    hasher.update(&[join_policy as u8]);
    hasher.finalize_raw()
}

/// Computes the canonical Layer-2 template header accession hint fingerprint.
///
/// Mirrors the exact two `.p3d` accession probes performed on `spec.q_id` inside
/// `resolve_p3d_template_hits_for_chain`:
/// 1. `seed_direct_p3d_candidate_buf` (`q_min_len = if acc_hint.contains('/') { query_len_u16 } else { (query_len_u16 / 5).max(1) }`),
/// 2. `resolve_query_3di_seed` (`min_seed_len = ((query_len_u16 * 7) / 10).max(1)` when `AllowProjected3DiSeed`).
///
/// Evaluates to `[0u8; 32]` whenever both probes return empty (true for numeric/generic FASTA
/// headers such as `101`, `102`, `receptor_A`), allowing arbitrary non-accession headers to share
/// the exact same Layer-2 template entry while preserving 100% bit-identical parity when a real
/// `.p3d` accession header is supplied.
#[must_use]
pub(crate) fn template_header_hint_fingerprint(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    acc_hint: &str,
    query_len_u16: u16,
    seed_policy: TemplateSeedPolicy,
) -> [u8; 32] {
    let min_template_len = (query_len_u16 / 5).max(1);
    let q_min_len = if acc_hint.contains('/') {
        query_len_u16
    } else {
        min_template_len
    };
    let direct_matches = p3d.resolve_matching_chain_ids_for_accession(acc_hint, q_min_len);
    let seed_matches = if seed_policy == TemplateSeedPolicy::AllowProjected3DiSeed {
        let min_seed_len = ((query_len_u16.saturating_mul(7)) / 10).max(1);
        p3d.resolve_matching_chain_ids_for_accession(acc_hint, min_seed_len)
    } else {
        Vec::new()
    };
    if direct_matches.is_empty() && seed_matches.is_empty() {
        return [0u8; 32];
    }
    let mut hasher = Sha256Hasher::new();
    hasher.update(b"pvault-cf-hdr-hint-v1\0");
    hasher.update(&(direct_matches.len() as u64).to_le_bytes());
    for cid in &direct_matches {
        hasher.update(&cid.get().to_le_bytes());
    }
    hasher.update(&(seed_matches.len() as u64).to_le_bytes());
    for cid in &seed_matches {
        hasher.update(&cid.get().to_le_bytes());
    }
    hasher.finalize_raw()
}

// ---------------------------------------------------------------------------
// Exact Heap Byte Accounting Helpers
// ---------------------------------------------------------------------------

fn estimate_sequence_delta_bytes(delta: &SequenceDelta) -> usize {
    let ops_vec = delta
        .ops
        .len()
        .saturating_mul(core::mem::size_of::<DeltaOp>());
    let inner: usize = delta
        .ops
        .iter()
        .map(|op| match op {
            DeltaOp::Match { .. } | DeltaOp::Delete { .. } => 0,
            DeltaOp::Substitute { ranks } => ranks.len(),
            DeltaOp::Insert { residues } => residues.len(),
        })
        .sum();
    ops_vec.saturating_add(inner)
}

fn estimate_cluster_hits_bytes(hits: &[TransitiveClusterHit]) -> usize {
    let base = core::mem::size_of_val(hits);
    let heap: usize = hits
        .iter()
        .map(|h| {
            h.cigar
                .len()
                .saturating_add(estimate_sequence_delta_bytes(&h.query_to_centroid))
        })
        .sum();
    base.saturating_add(heap)
}

fn estimate_pssm_bytes(pssm: Option<&Arc<QueryPssmProfile>>) -> usize {
    pssm.map_or(0, |p| {
        core::mem::size_of::<QueryPssmProfile>()
            .saturating_add(p.len().saturating_mul(PSSM_BYTES_PER_RESIDUE))
    })
}

fn estimate_seed_centroids_bytes(seeds: &[SeedCentroidEntry]) -> usize {
    let base = core::mem::size_of_val(seeds);
    let heap: usize = seeds
        .iter()
        .map(|s| {
            s.residues
                .len()
                .saturating_add(estimate_sequence_delta_bytes(&s.query_to_centroid))
        })
        .sum();
    base.saturating_add(heap)
}

fn estimate_layer1_bytes(val: &Layer1PrimarySearchValue) -> usize {
    ENTRY_OVERHEAD_BYTES
        .saturating_add(estimate_cluster_hits_bytes(&val.matched_clusters))
        .saturating_add(estimate_pssm_bytes(val.query_pssm.as_ref()))
        .saturating_add(
            val.seed_centroids
                .as_deref()
                .map_or(0, estimate_seed_centroids_bytes),
        )
}

fn estimate_msa_bundle_bytes(bundle: &SynthesizedMsaBundle) -> usize {
    let slab_bytes: usize = bundle
        .member_slab
        .chunks
        .iter()
        .map(|chunk| {
            chunk
                .rows
                .len()
                .saturating_mul(core::mem::size_of::<ExportedA3mRowSpan>())
                .saturating_add(chunk.buf.len())
        })
        .sum();
    ENTRY_OVERHEAD_BYTES
        .saturating_add(core::mem::size_of::<SynthesizedMsaBundle>())
        .saturating_add(bundle.cardinality_header.len())
        .saturating_add(bundle.query_header.len())
        .saturating_add(bundle.query_ascii.len())
        .saturating_add(slab_bytes)
        .saturating_add(estimate_cluster_hits_bytes(&bundle.matched_clusters))
        .saturating_add(estimate_pssm_bytes(bundle.query_pssm.as_ref()))
}

fn estimate_template_hits_bytes(hits: &[P3dStructuralSearchHitDto]) -> usize {
    let base = core::mem::size_of_val(hits);
    let heap: usize = hits
        .iter()
        .map(|h| {
            h.accession
                .len()
                .saturating_add(h.secondary_accession.as_ref().map_or(0, String::len))
                .saturating_add(h.description.len())
                .saturating_add(h.source.len())
                .saturating_add(h.license.len())
                .saturating_add(h.cigar.len())
        })
        .sum();
    ENTRY_OVERHEAD_BYTES
        .saturating_add(base)
        .saturating_add(heap)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reader::ExportedA3mSlab;

    fn dummy_layer1_key(scope: u8, seq: u8) -> Layer1SearchKey {
        Layer1SearchKey {
            scope_digest: [scope; 32],
            primary_vault_fp: [1; 32],
            seq_sha256: [seq; 32],
            pass_mode: HomologSearchPassMode::TwoPassForced,
        }
    }

    fn dummy_bundle(payload_len: usize) -> Arc<SynthesizedMsaBundle> {
        Arc::new(SynthesizedMsaBundle {
            cardinality_header: format!("#{payload_len}\t1"),
            query_header: "101".to_owned(),
            query_ascii: vec![b'A'; payload_len],
            member_slab: ExportedA3mSlab::default(),
            matched_clusters: Vec::new(),
            total_candidate_seqs: 0,
            query_pssm: None,
        })
    }

    fn dummy_l2_key(scope: u8, seq: u8) -> Layer2PrimaryMsaKey {
        Layer2PrimaryMsaKey {
            scope_digest: [scope; 32],
            primary_vault_fp: [1; 32],
            seq_sha256: [seq; 32],
            pass_mode: HomologSearchPassMode::TwoPassForced,
            capped_max_seqs: NonZeroU32::new(10_000).unwrap(),
            filter_mode: ColabFoldFilterMode::Filtered,
            effective_clone_prune: ClonePruneCeiling::default(),
            subsampling: SubsamplingKey::TopIdentity,
        }
    }

    #[test]
    fn manual_clock_ttl_expiry_and_head_sweep() {
        let clock = Arc::new(AtomicU64::new(1_000));
        let cache = ColabFoldChainCache::with_manual_clock(
            ColabFoldChainCacheConfig {
                max_bytes: NonZeroUsize::new(64 * 1024).unwrap(),
                max_entries: NonZeroUsize::new(16).unwrap(),
                ttl: Duration::from_millis(500),
            },
            Arc::clone(&clock),
        );

        let k1 = dummy_layer1_key(1, 1);
        cache.insert_layer1(
            k1,
            Layer1PrimarySearchValue {
                matched_clusters: Arc::from([]),
                query_pssm: None,
                seed_centroids: None,
            },
        );
        assert!(cache.get_layer1(k1).is_some());
        assert_eq!(cache.summary_snapshot().layer1_hits, 1);

        // Still valid at t = 1499 ms (< 1500 ms)
        clock.store(1_499, Ordering::Release);
        assert!(cache.get_layer1(k1).is_some());
        assert_eq!(cache.summary_snapshot().layer1_hits, 2);

        // Hard non-sliding TTL expires at t = 1500 ms
        clock.store(1_500, Ordering::Release);
        assert!(cache.get_layer1(k1).is_none());
        let snap = cache.summary_snapshot();
        assert_eq!(snap.active_entries, 0);
        assert_eq!(snap.total_bytes, 0);
        assert_eq!(snap.expirations, 1);
        assert_eq!(snap.layer1_misses, 1);
    }

    #[test]
    fn byte_budget_lru_eviction_and_non_poisoning_oversize_rejection() {
        let clock = Arc::new(AtomicU64::new(0));
        // Each dummy_bundle(512) is roughly ~900 B; budget of 2_200 B holds 2 entries, not 3.
        let cache = ColabFoldChainCache::with_manual_clock(
            ColabFoldChainCacheConfig {
                max_bytes: NonZeroUsize::new(2_200).unwrap(),
                max_entries: NonZeroUsize::new(16).unwrap(),
                ttl: Duration::from_secs(60),
            },
            Arc::clone(&clock),
        );

        let k1 = dummy_l2_key(1, 1);
        let k2 = dummy_l2_key(1, 2);
        let k3 = dummy_l2_key(1, 3);
        let k_big = dummy_l2_key(1, 9);

        cache.insert_layer2_primary(k1, dummy_bundle(512));
        cache.insert_layer2_primary(k2, dummy_bundle(512));
        // Touch k1 so k2 becomes LRU victim
        assert!(cache.get_layer2_primary(k1).is_some());

        // Oversize entry (> 2_200 B) must NOT evict k1 or k2
        cache.insert_layer2_primary(k_big, dummy_bundle(4_096));
        let snap_after_oversize = cache.summary_snapshot();
        assert_eq!(snap_after_oversize.oversize_rejections, 1);
        assert_eq!(snap_after_oversize.active_entries, 2);
        assert!(snap_after_oversize.total_bytes <= 2_200);
        assert!(cache.get_layer2_primary(k1).is_some());
        assert!(cache.get_layer2_primary(k2).is_some());

        // Touch k1 again -> k2 is oldest, inserting k3 evicts k2 and retains k1 + k3
        assert!(cache.get_layer2_primary(k1).is_some());
        cache.insert_layer2_primary(k3, dummy_bundle(512));
        let snap = cache.summary_snapshot();
        assert_eq!(snap.evictions, 1);
        assert_eq!(snap.active_entries, 2);
        assert!(snap.total_bytes <= 2_200);
        assert!(cache.get_layer2_primary(k2).is_none());
        assert!(cache.get_layer2_primary(k1).is_some());
        assert!(cache.get_layer2_primary(k3).is_some());
    }

    #[test]
    fn layer1_seed_upgrade_updates_bytes_without_extending_ttl() {
        let clock = Arc::new(AtomicU64::new(100));
        let cache = ColabFoldChainCache::with_manual_clock(
            ColabFoldChainCacheConfig {
                max_bytes: NonZeroUsize::new(64 * 1024).unwrap(),
                max_entries: NonZeroUsize::new(8).unwrap(),
                ttl: Duration::from_millis(500),
            },
            Arc::clone(&clock),
        );
        let k = dummy_layer1_key(7, 3);
        cache.insert_layer1(
            k,
            Layer1PrimarySearchValue {
                matched_clusters: Arc::from([]),
                query_pssm: None,
                seed_centroids: None,
            },
        );
        let bytes_before = cache.summary_snapshot().total_bytes;

        clock.store(400, Ordering::Release);
        let seeds: Arc<[SeedCentroidEntry]> = Arc::from([SeedCentroidEntry {
            residues: vec![Residue::A; 64],
            query_to_centroid: SequenceDelta {
                start_pos: 0,
                ops: Vec::new(),
            },
            pct_id_aligned: 95,
            member_count: 10,
        }]);
        cache.upgrade_layer1_seeds(k, seeds);
        let bytes_after = cache.summary_snapshot().total_bytes;
        assert!(bytes_after > bytes_before);
        let hit = cache.get_layer1(k).expect("still live at 400ms");
        assert!(hit.seed_centroids.is_some());

        // Must expire at original 100 + 500 = 600ms (not 400 + 500 = 900ms)
        clock.store(600, Ordering::Release);
        assert!(cache.get_layer1(k).is_none());
        assert_eq!(cache.summary_snapshot().total_bytes, 0);
    }

    #[test]
    fn zero_ttl_retains_nothing() {
        let cache = ColabFoldChainCache::new(ColabFoldChainCacheConfig {
            max_bytes: NonZeroUsize::new(64 * 1024).unwrap(),
            max_entries: NonZeroUsize::new(8).unwrap(),
            ttl: Duration::ZERO,
        });
        let k = dummy_layer1_key(1, 1);
        cache.insert_layer1(
            k,
            Layer1PrimarySearchValue {
                matched_clusters: Arc::from([]),
                query_pssm: None,
                seed_centroids: None,
            },
        );
        assert_eq!(cache.summary_snapshot().active_entries, 0);
        assert!(cache.get_layer1(k).is_none());
    }
}
