//! Canonical `.p3d` Experimental & Homolog Template Candidate Resolver (`INV-TEMPLATE-UNIFIED-RESOLVER-1`).
//!
//! Provides a single source of truth shared across single-chain ColabFold/Audit template
//! discovery (`colabfold/templates.rs`, `audit/chain_eval/spine/templates.rs`) and multimer
//! co-complex discovery (`audit/multimer/templates.rs`):
//! - Raw + SP-stripped mature `BySeqHash` exact-sequence probing (`SeqHashProbePolicy`),
//! - $O(1)$ resolution-preferring `(seq_hash64, span_len)` deduplication (`UniqueSeqCandidateBuffer`),
//! - Bounded `.p3d.p1d` sequence-homology candidate search (`search_p1d_homolog_cids`) and
//!   `INV-P1D-COALIGNED-DEDUP-3` `BySeqHash` sibling expansion (`for_each_p1d_hit_with_seq_hash_siblings`).

use crate::reader::VaultSearchExt;
use pvault_core::types::{
    P3dChainId, PolypeptideSlice, RawP3dChainEntry, Residue, SeqHash64, SoaStructure3dView,
};
use pvault_storage::p3d::{
    CrossTableJoinKey, LocalP3dMmapStorage, P3dSourceFilter, StructureVaultReader,
};
use std::collections::{HashMap, HashSet};

/// Minimum mature polypeptide length (`16 aa`) required after N-terminal signal-peptide stripping
/// before issuing a secondary mature `BySeqHash` `.p3d` probe.
pub const MIN_SP_MATURE_PROBE_LEN: usize = 16;

/// Policy governing exact `BySeqHash` `.p3d` candidate probing (`INV-TEMPLATE-UNIFIED-RESOLVER-1`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SeqHashProbePolicy {
    /// Probe only the full input slice `residues`.
    RawOnly,
    /// Probe the full input slice `residues` AND, when an N-terminal signal peptide cleavage
    /// position `cut` leaves `>= MIN_SP_MATURE_PROBE_LEN` mature residues, also probe
    /// `&residues[cut..]` (skipping the second `.p3d` lookup if both hashes collide).
    RawAndSpMature {
        /// Optional pre-resolved 0-based post-SP start index (e.g., cassette-aware SP cleavage
        /// from `spine/templates.rs`); falls back to `signal_peptide_cleavage_pos` when `None`.
        sp_cleavage_override: Option<usize>,
    },
}

impl SeqHashProbePolicy {
    /// Resolves the validated 0-based post-signal-peptide cut index (`cut > 0` with
    /// `cut + MIN_SP_MATURE_PROBE_LEN <= residues.len()`) when mature probing is enabled.
    #[must_use]
    pub fn resolve_sp_mature_cut(self, residues: &[Residue]) -> Option<usize> {
        let Self::RawAndSpMature {
            sp_cleavage_override,
        } = self
        else {
            return None;
        };
        let cut = match sp_cleavage_override {
            Some(explicit) => explicit,
            None => usize::from(pvault_core::biophysics::signal_peptide_cleavage_pos(
                PolypeptideSlice::full_length(residues),
            )?),
        };
        (cut > 0 && cut.saturating_add(MIN_SP_MATURE_PROBE_LEN) <= residues.len()).then_some(cut)
    }
}

/// Visits every `.p3d` chain matching `residues` under `policy` via $O(1)$ `BySeqHash` lookups
/// (`INV-TEMPLATE-UNIFIED-RESOLVER-1`), deduplicating identical raw/mature hashes automatically.
pub fn for_each_seq_hash_p3d_candidate(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    residues: &[Residue],
    policy: SeqHashProbePolicy,
    mut f: impl FnMut(P3dChainId),
) {
    if residues.is_empty() {
        return;
    }
    let raw_hash = SeqHash64::compute(residues);
    for cid in p3d.resolve_join(CrossTableJoinKey::BySeqHash(raw_hash)) {
        f(cid);
    }
    if let Some(cut) = policy.resolve_sp_mature_cut(residues) {
        let mature_hash = SeqHash64::compute(&residues[cut..]);
        if mature_hash != raw_hash {
            for cid in p3d.resolve_join(CrossTableJoinKey::BySeqHash(mature_hash)) {
                f(cid);
            }
        }
    }
}

/// Extends `buf` with exact raw (and optional SP-stripped mature) `BySeqHash` `.p3d` candidates.
pub fn extend_buf_with_seq_hash_candidates(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    residues: &[Residue],
    policy: SeqHashProbePolicy,
    buf: &mut UniqueSeqCandidateBuffer<'_>,
) {
    for_each_seq_hash_p3d_candidate(p3d, residues, policy, |cid| buf.push(cid));
}

/// $O(1)$ resolution-preferring `.p3d` candidate deduplication buffer keyed by
/// `(seq_hash64, span_len)` (`INV-TEMPLATE-UNIFIED-RESOLVER-1`).
///
/// Higher-resolution identical-sequence structures (lowest `resolution_hundredths`, `None` last,
/// tie-broken deterministically by ascending `P3dChainId::get()`) displace lower-resolution
/// duplicates into bounded `overflow` in $O(1)$ without redundant alignment work.
pub struct UniqueSeqCandidateBuffer<'a> {
    chains: &'a [RawP3dChainEntry],
    chain_soa: Option<&'a SoaStructure3dView<'a>>,
    source_filter: P3dSourceFilter,
    capacity: usize,
    primary: Vec<P3dChainId>,
    seen_cids: HashSet<P3dChainId>,
    seen_seq_slots: HashMap<(u64, u16), (usize, u16)>,
    overflow: Vec<P3dChainId>,
}

impl<'a> UniqueSeqCandidateBuffer<'a> {
    #[must_use]
    pub fn new(
        chains: &'a [RawP3dChainEntry],
        chain_soa: Option<&'a SoaStructure3dView<'a>>,
        source_filter: P3dSourceFilter,
        capacity: usize,
    ) -> Self {
        Self {
            chains,
            chain_soa,
            source_filter,
            capacity,
            primary: Vec::with_capacity(capacity),
            seen_cids: HashSet::with_capacity(capacity.saturating_mul(2)),
            seen_seq_slots: HashMap::with_capacity(capacity),
            overflow: Vec::new(),
        }
    }

    #[inline]
    #[must_use]
    pub fn primary_len(&self) -> usize {
        self.primary.len()
    }

    #[inline]
    #[must_use]
    pub fn accepts_chain_index(&self, c_idx: usize) -> bool {
        self.chain_soa
            .is_none_or(|soa| self.source_filter.accepts(soa.source(c_idx)))
    }

    #[inline]
    #[must_use]
    pub fn chain_entry(&self, c_idx: usize) -> Option<&RawP3dChainEntry> {
        self.chains.get(c_idx)
    }

    #[inline]
    #[must_use]
    pub fn contains_seq_key(&self, key: (u64, u16)) -> bool {
        self.seen_seq_slots.contains_key(&key)
    }

    pub fn push(&mut self, cid: P3dChainId) {
        let c_idx = cid.get() as usize;
        if !self.accepts_chain_index(c_idx) {
            return;
        }
        if !self.seen_cids.insert(cid) {
            return;
        }
        let res_h = self.chain_soa.and_then(|soa| soa.resolution(c_idx)).map_or(
            u16::MAX,
            pvault_core::types::ExperimentalResolution::hundredths,
        );
        if let Some(entry) = self.chains.get(c_idx) {
            let key = (entry.seq_hash64, entry.span_len);
            if let Some((slot_idx, best_res_h)) = self.seen_seq_slots.get_mut(&key) {
                if res_h < *best_res_h
                    || (res_h == *best_res_h && cid.get() < self.primary[*slot_idx].get())
                {
                    let displaced = core::mem::replace(&mut self.primary[*slot_idx], cid);
                    *best_res_h = res_h;
                    if self.overflow.len() < self.capacity {
                        self.overflow.push(displaced);
                    }
                } else if self.overflow.len() < self.capacity {
                    self.overflow.push(cid);
                }
                return;
            }
            self.seen_seq_slots.insert(key, (self.primary.len(), res_h));
        }
        self.primary.push(cid);
    }

    pub fn extend(&mut self, cids: impl IntoIterator<Item = P3dChainId>) {
        for cid in cids {
            self.push(cid);
        }
    }

    #[must_use]
    pub fn finalize(mut self, max_candidates: usize) -> Vec<P3dChainId> {
        for cid in self.overflow {
            if self.primary.len() >= max_candidates {
                break;
            }
            self.primary.push(cid);
        }
        self.primary.truncate(max_candidates);
        self.primary
    }
}

/// Cohesive parameter descriptor for bounded `.p3d.p1d` sequence-homology fallback queries
/// (`INV-TEMPLATE-UNIFIED-RESOLVER-1`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct P1dFallbackSpec {
    pub min_pct_id: u8,
    pub min_cov_query: u8,
}

impl Default for P1dFallbackSpec {
    #[inline]
    fn default() -> Self {
        Self {
            min_pct_id: 40,
            min_cov_query: 40,
        }
    }
}

/// Runs a bounded, deterministically sorted `.p3d.p1d` homology search for `residues`, returning
/// valid [`P3dChainId`]s ordered by `(pct_id_desc, cov_query_desc, score_desc, centroid_seq_id_asc)`.
#[must_use]
pub fn search_p1d_homolog_cids(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    residues: &[Residue],
    spec: P1dFallbackSpec,
) -> Vec<P3dChainId> {
    let p1d = p3d.companion_p1d();
    if p1d.index_view().syncmer_index().is_none() || residues.is_empty() {
        return Vec::new();
    }
    let mut hits: Vec<_> = p1d
        .search_homologous_clusters(residues, spec.min_pct_id, None)
        .into_iter()
        .filter(|h| h.pct_id_to_query >= spec.min_pct_id && h.cov_query >= spec.min_cov_query)
        .collect();
    hits.sort_unstable_by(|a, b| {
        b.pct_id_to_query
            .cmp(&a.pct_id_to_query)
            .then_with(|| b.cov_query.cmp(&a.cov_query))
            .then_with(|| b.alignment_score.cmp(&a.alignment_score))
            .then_with(|| a.centroid_seq_id.cmp(&b.centroid_seq_id))
    });
    hits.into_iter()
        .filter_map(|h| P3dChainId::new(h.centroid_seq_id.get()))
        .collect()
}

/// Visits `hit_cid` followed by all identical-sequence `BySeqHash` siblings in `p3d`
/// (`INV-P1D-COALIGNED-DEDUP-3`, `INV-TEMPLATE-UNIFIED-RESOLVER-1`).
pub fn for_each_p1d_hit_with_seq_hash_siblings(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    hit_cid: P3dChainId,
    mut f: impl FnMut(P3dChainId),
) {
    f(hit_cid);
    if let Some(entry) = p3d.index_view().chain_entry(hit_cid)
        && let Some(seq_hash) = SeqHash64::from_raw(entry.seq_hash64)
    {
        for sib_cid in p3d.resolve_join(CrossTableJoinKey::BySeqHash(seq_hash)) {
            if sib_cid != hit_cid {
                f(sib_cid);
            }
        }
    }
}
