//! Canonical `.p3d` Experimental & Homolog Template Candidate Resolver (`INV-TEMPLATE-UNIFIED-RESOLVER-1`).
//!
//! Provides a single source of truth shared across single-chain ColabFold/Audit template
//! discovery (`colabfold/templates.rs`, `audit/chain_eval/spine/templates.rs`) and multimer
//! co-complex discovery (`audit/multimer/templates.rs`):
//! - Raw + SP-stripped mature `BySeqHash` exact-sequence probing (`SeqHashProbePolicy`),
//! - $O(1)$ resolution-preferring `(seq_hash64, span_len)` deduplication (`UniqueSeqCandidateBuffer`),
//! - Bounded `.p3d.p1d` sequence-homology candidate search (`search_p1d_homolog_cids`) and
//!   `INV-P1D-COALIGNED-DEDUP-3` `BySeqHash` sibling expansion (`for_each_p1d_hit_with_seq_hash_siblings`).

use super::RenderedCifEntry;
use super::hhsearch_db::{
    CooperativeByteBudget, EmittedTemplateChain, MAX_TIER1_CENTROID_DP_CELLS,
    MAX_TIER2_SYNCMER_PROBES_PER_BATCH, Pdb70SynthesisBounds, TemplateProfileContext,
    TemplateProfileTierCounts, synthesize_pdb70_ffindex_bundle,
};
use crate::colabfold::{TarArchiveEntry, build_colabfold_tar_gz};
use crate::reader::VaultSearchExt;
use crate::service::VaultService;
use bytes::Bytes;
use core::cmp::{Ordering, Reverse};
use core::fmt;
use core::num::NonZeroU32;
use pvault_3d::export::{
    ExportTempFactorTrack, MmcifChainSliceSpec, MmcifTemplateMetadata,
    format_multichain_mmcif_template_with_metadata,
};
use pvault_core::types::{
    ExperimentalResolution, P3dChainId, PolypeptideSlice, RawP3dChainEntry, Residue, SeqHash64,
    SoaStructure3dView, StructureReleaseDate,
};
use pvault_storage::backend::VaultStorage;
use pvault_storage::p3d::{
    CrossTableJoinKey, LocalP3dMmapStorage, P3dSourceFilter, ResolvedP3dChain, StructureVaultReader,
};
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};

/// Minimum mature polypeptide length (`16 aa`) required after N-terminal signal-peptide stripping
/// before issuing a secondary mature `BySeqHash` `.p3d` probe.
pub const MIN_SP_MATURE_PROBE_LEN: usize = 16;

/// Closed 1-byte policy controlling whether exact `BySeqHash` `.p3d` lookup also probes
/// `&residues[1..]` to bypass a 1-aa N-terminal protease `P1'` scar (e.g. `ENLYFQ↓R` or blocked `P`)
/// without altering physical construct coordinates (`INV-CORE-UNIFIED-PIPELINE-7`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum NeoNTermTrimProbe {
    #[default]
    None = 1,
    TrimLeading1Aa = 2,
}

const _: () = assert!(core::mem::size_of::<NeoNTermTrimProbe>() == 1);
const _: () = assert!(core::mem::size_of::<Option<NeoNTermTrimProbe>>() == 1);

/// Policy governing exact `BySeqHash` `.p3d` candidate probing (`INV-TEMPLATE-UNIFIED-RESOLVER-1`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SeqHashProbePolicy {
    /// Probe only the full input slice `residues`.
    RawOnly,
    /// Probe the full input slice `residues`, optional `&residues[1..]` under `leading_trim`,
    /// AND when an N-terminal signal peptide cleavage position `cut` leaves
    /// `>= MIN_SP_MATURE_PROBE_LEN` mature residues, also probe `&residues[cut..]` and 1-aa
    /// neo-N-term trimmed `&residues[cut + 1..]` (e.g. `D21` scar in `IgK-TEM-1`).
    RawAndSpMature {
        /// Optional pre-resolved 0-based post-SP start index (e.g., cassette-aware SP cleavage
        /// from `spine/templates.rs`); falls back to `signal_peptide_cleavage_pos` when `None`.
        sp_cleavage_override: Option<usize>,
        /// Optional 1-aa N-terminal protease `P1'` scar probe (`&residues[1..]`).
        leading_trim: NeoNTermTrimProbe,
    },
}

impl SeqHashProbePolicy {
    /// Convenience constructor for `RawAndSpMature` with no leading 1-aa protease scar trim.
    #[inline]
    #[must_use]
    pub const fn raw_and_sp_mature(sp_cleavage_override: Option<usize>) -> Self {
        Self::RawAndSpMature {
            sp_cleavage_override,
            leading_trim: NeoNTermTrimProbe::None,
        }
    }

    /// Resolves the validated 0-based post-signal-peptide cut index (`cut > 0` with
    /// `cut + MIN_SP_MATURE_PROBE_LEN <= residues.len()`) when mature probing is enabled.
    #[must_use]
    pub fn resolve_sp_mature_cut(self, residues: &[Residue]) -> Option<usize> {
        let Self::RawAndSpMature {
            sp_cleavage_override,
            ..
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
/// (`INV-TEMPLATE-UNIFIED-RESOLVER-1`), deduplicating identical raw/scar/mature hashes automatically.
pub fn for_each_seq_hash_p3d_candidate(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    residues: &[Residue],
    policy: SeqHashProbePolicy,
    mut f: impl FnMut(P3dChainId),
) {
    if residues.is_empty() {
        return;
    }
    let mut seen_hashes = [None::<SeqHash64>; 4];
    let mut seen_len = 0usize;
    let mut probe_slice = |slice: &[Residue]| {
        if slice.is_empty() {
            return;
        }
        let h = SeqHash64::compute(slice);
        if seen_hashes[..seen_len].contains(&Some(h)) {
            return;
        }
        if seen_len < seen_hashes.len() {
            seen_hashes[seen_len] = Some(h);
            seen_len += 1;
        }
        for cid in p3d.resolve_join(CrossTableJoinKey::BySeqHash(h)) {
            f(cid);
        }
    };
    probe_slice(residues);
    if let SeqHashProbePolicy::RawAndSpMature { leading_trim, .. } = policy
        && residues.len() > MIN_SP_MATURE_PROBE_LEN
        && (leading_trim == NeoNTermTrimProbe::TrimLeading1Aa
            || residues.first() == Some(&Residue::M))
    {
        probe_slice(&residues[1..]);
    }
    if let Some(cut) = policy.resolve_sp_mature_cut(residues) {
        probe_slice(&residues[cut..]);
        let trimmed_cut = cut.saturating_add(1);
        if trimmed_cut.saturating_add(MIN_SP_MATURE_PROBE_LEN) <= residues.len() {
            probe_slice(&residues[trimmed_cut..]);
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
/// Canonical deduplication key pairing a `.p3d` chain's 64-bit sequence hash with its span length.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct UniqueSeqKey {
    pub(crate) seq_hash64: Option<SeqHash64>,
    pub(crate) span_len: u16,
}

impl UniqueSeqKey {
    #[inline]
    #[must_use]
    pub(crate) const fn from_chain_entry(entry: &RawP3dChainEntry) -> Self {
        Self {
            seq_hash64: SeqHash64::from_raw(entry.seq_hash64),
            span_len: entry.span_len,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct UniqueSeqSlot {
    primary_idx: usize,
    best_resolution: Option<ExperimentalResolution>,
}

/// Orders annotated experimental resolutions (`Some(res)` ascending) strictly ahead of
/// unannotated/NMR/predicted chains (`None`).
#[inline]
const fn resolution_sort_hundredths(res: Option<ExperimentalResolution>) -> u16 {
    match res {
        Some(r) => r.hundredths(),
        None => u16::MAX,
    }
}

/// Bounded candidate collector that deduplicates identical `(seq_hash64, span_len)` `.p3d`
/// chains in-place (retaining the sharpest-resolution experimental structure in `primary` and
/// duplicates into bounded `overflow` in $O(1)$ without redundant alignment work).
pub struct UniqueSeqCandidateBuffer<'a> {
    chains: &'a [RawP3dChainEntry],
    chain_soa: Option<&'a SoaStructure3dView<'a>>,
    source_filter: P3dSourceFilter,
    capacity: usize,
    primary: Vec<P3dChainId>,
    seen_cids: HashSet<P3dChainId>,
    seen_seq_slots: HashMap<UniqueSeqKey, UniqueSeqSlot>,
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
    pub(crate) fn contains_seq_key(&self, key: UniqueSeqKey) -> bool {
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
        let resolution = self.chain_soa.and_then(|soa| soa.resolution(c_idx));
        let res_h = resolution_sort_hundredths(resolution);
        if let Some(entry) = self.chains.get(c_idx) {
            let key = UniqueSeqKey::from_chain_entry(entry);
            if let Some(slot) = self.seen_seq_slots.get_mut(&key) {
                let best_res_h = resolution_sort_hundredths(slot.best_resolution);
                if res_h < best_res_h
                    || (res_h == best_res_h && cid.get() < self.primary[slot.primary_idx].get())
                {
                    let displaced = core::mem::replace(&mut self.primary[slot.primary_idx], cid);
                    slot.best_resolution = resolution;
                    if self.overflow.len() < self.capacity {
                        self.overflow.push(displaced);
                    }
                } else if self.overflow.len() < self.capacity {
                    self.overflow.push(cid);
                }
                return;
            }
            self.seen_seq_slots.insert(
                key,
                UniqueSeqSlot {
                    primary_idx: self.primary.len(),
                    best_resolution: resolution,
                },
            );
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

/// Maximum raw wire template IDs accepted in a single `/template/{ids}` batch request
/// (`INV-CF-TEMPLATE-BATCH-DEDUP-4`).
pub const MAX_COLABFOLD_TEMPLATE_BATCH_IDS: usize = 64;

/// Maximum chains admitted per bare 4-character PDB prefix scan (`INV-CF-TEMPLATE-BATCH-DEDUP-4`).
pub const MAX_CHAINS_PER_TEMPLATE_PDB: u32 = 64;

/// Hard batch-wide ceiling on total resolved `.p3d` chains across all PDB groups in a single
/// `/template/{ids}` request (`INV-CF-TEMPLATE-BATCH-DEDUP-4`).
pub const MAX_COLABFOLD_TEMPLATE_TOTAL_CHAINS: usize = 256;

/// Hard batch-wide ceiling (`64 MiB`) on cumulative uncompressed `.cif` payload bytes materialized
/// across a single `/template/{ids}` request (`INV-CF-TEMPLATE-BATCH-DEDUP-4`).
pub const MAX_COLABFOLD_TEMPLATE_UNCOMPRESSED_BYTES: usize = 64 * 1024 * 1024;

/// Compact, stack-allocated, validated 4-character PDB template identifier with optional chain
/// suffix (`1..=4` ASCII alphanumeric characters, e.g. `"1ubq"` or `"1ubq_A"`).
///
/// Normalizes the 4-character PDB code to lowercase ASCII while preserving exact chain-ID case so
/// distinct mmCIF chains (e.g. `A` vs `a` in large complexes) never alias, and structurally makes
/// path traversal (`..`, `/`, `\`), control/whitespace injection, and USTAR filename overflow
/// unrepresentable (`INV-CF-TEMPLATE-ID-SAFE-3`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PdbTemplateId {
    pdb_code: [u8; 4],
    chain_buf: [u8; 4],
    chain_len: u8,
}

const _: () = assert!(core::mem::size_of::<PdbTemplateId>() <= 12);

impl PdbTemplateId {
    /// Parses and validates a single wire template identifier (`<pdb4>` or `<pdb4>_<chain>`).
    ///
    /// Strictly rejects whitespace, control characters, path separators/traversal (`..`, `/`, `\`),
    /// non-ASCII bytes, extra underscores, empty chain suffixes, or out-of-range lengths.
    #[must_use]
    pub fn parse_wire_id(raw: &str) -> Option<Self> {
        let bytes = raw.as_bytes();
        if bytes.len() < 4 || bytes.len() > 9 {
            return None;
        }
        let mut pdb_code = [0u8; 4];
        for (dst, &b) in pdb_code.iter_mut().zip(&bytes[..4]) {
            if !b.is_ascii_alphanumeric() {
                return None;
            }
            *dst = b.to_ascii_lowercase();
        }

        if bytes.len() == 4 {
            return Some(Self {
                pdb_code,
                chain_buf: [0u8; 4],
                chain_len: 0,
            });
        }

        if bytes[4] != b'_' {
            return None;
        }
        let chain_bytes = &bytes[5..];
        if chain_bytes.is_empty() || chain_bytes.len() > 4 {
            return None;
        }
        let mut chain_buf = [0u8; 4];
        for (dst, &b) in chain_buf.iter_mut().zip(chain_bytes) {
            if !b.is_ascii_alphanumeric() {
                return None;
            }
            *dst = b;
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "chain_bytes.len() is checked to be in 1..=4 which fits in u8"
        )]
        let chain_len = chain_bytes.len() as u8;
        Some(Self {
            pdb_code,
            chain_buf,
            chain_len,
        })
    }

    /// Parses a comma-separated `/template/{ids}` wire list, enforcing
    /// [`MAX_COLABFOLD_TEMPLATE_BATCH_IDS`] eagerly and rejecting empty or malformed tokens.
    pub fn parse_comma_separated(raw: &str) -> anyhow::Result<Vec<Self>> {
        if raw.is_empty() {
            return Ok(Vec::new());
        }
        let mut out = Vec::new();
        for token in raw.split(',') {
            if out.len() >= MAX_COLABFOLD_TEMPLATE_BATCH_IDS {
                anyhow::bail!(
                    "ColabFold template batch exceeds maximum of {MAX_COLABFOLD_TEMPLATE_BATCH_IDS} IDs"
                );
            }
            let parsed = Self::parse_wire_id(token)
                .ok_or_else(|| anyhow::anyhow!("Invalid ColabFold template ID '{token}'"))?;
            out.push(parsed);
        }
        Ok(out)
    }

    /// Lowercase 4-character PDB code (e.g. `"1ubq"`).
    #[inline]
    #[must_use]
    pub fn pdb_code(&self) -> &str {
        core::str::from_utf8(&self.pdb_code).unwrap_or("")
    }

    /// Raw 4-byte lowercase PDB code key.
    #[inline]
    #[must_use]
    pub const fn pdb_code_bytes(&self) -> [u8; 4] {
        self.pdb_code
    }

    /// Validated case-preserved chain identifier (e.g. `Some("A")`), or `None` for bare `<pdb4>`.
    #[inline]
    #[must_use]
    pub fn chain_id(&self) -> Option<&str> {
        let len = usize::from(self.chain_len);
        if len == 0 || len > self.chain_buf.len() {
            return None;
        }
        core::str::from_utf8(&self.chain_buf[..len]).ok()
    }

    /// Canonical `colabfold_batch` / `AlphaFold2` archive entry filename (`"<pdb4_lower>.cif"`).
    #[cfg(test)]
    #[must_use]
    pub fn cif_filename(&self) -> String {
        format!("{}.cif", self.pdb_code())
    }

    /// Normalized wire identifier (`"<pdb4_lower>"` or `"<pdb4_lower>_<chain>"`).
    #[must_use]
    pub fn wire_id(&self) -> String {
        self.to_string()
    }
}

impl fmt::Display for PdbTemplateId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.pdb_code())?;
        if let Some(chain) = self.chain_id() {
            f.write_str("_")?;
            f.write_str(chain)?;
        }
        Ok(())
    }
}

/// Typed result returned by [`VaultService::export_colabfold_templates_tar_gz`].
#[derive(Clone, Debug)]
pub struct ColabFoldTemplateArchive {
    /// In-memory POSIX USTAR `.tar.gz` archive containing `<pdb4_lower>.cif` entries plus
    /// on-the-fly `pdb70_{a3m,hhm}.ff{data,index}` `HHsearch` 1.5 profile database files
    /// whenever `matched_count >= 1`.
    pub tarball_gz: Bytes,
    /// Number of deduplicated requested template IDs (`requested_count == matched_count + missing_ids.len()`).
    pub requested_count: usize,
    /// Number of deduplicated requested template IDs whose chain(s) were emitted into `tarball_gz`.
    pub matched_count: usize,
    /// Deterministic first-seen wire IDs for deduplicated requests with no chain emitted into `tarball_gz`.
    pub missing_ids: Vec<String>,
    /// Per-tier provenance counts across all emitted template chains (`p3djoin` / Syncmer / orphan).
    pub profile_tier_counts: TemplateProfileTierCounts,
}

#[derive(Copy, Clone, Debug)]
struct TemplateBatchLimits {
    batch_ids: usize,
    chains_per_pdb: u32,
    total_chains: usize,
    uncompressed_bytes: usize,
}

impl Default for TemplateBatchLimits {
    fn default() -> Self {
        Self {
            batch_ids: MAX_COLABFOLD_TEMPLATE_BATCH_IDS,
            chains_per_pdb: MAX_CHAINS_PER_TEMPLATE_PDB,
            total_chains: MAX_COLABFOLD_TEMPLATE_TOTAL_CHAINS,
            uncompressed_bytes: MAX_COLABFOLD_TEMPLATE_UNCOMPRESSED_BYTES,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct ChainCandidateRankKey {
    is_predicted: bool,
    resolution: Option<ExperimentalResolution>,
    neg_span_len: Reverse<u16>,
    chain_id: u32,
}

impl ChainCandidateRankKey {
    #[inline]
    const fn sort_tuple(self) -> (bool, u16, Reverse<u16>, u32) {
        (
            self.is_predicted,
            resolution_sort_hundredths(self.resolution),
            self.neg_span_len,
            self.chain_id,
        )
    }
}

impl Ord for ChainCandidateRankKey {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.sort_tuple().cmp(&other.sort_tuple())
    }
}

impl PartialOrd for ChainCandidateRankKey {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[inline]
fn chain_candidate_rank_key(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    cid: P3dChainId,
) -> ChainCandidateRankKey {
    let view = p3d.index_view();
    let soa = view.soa_3d();
    let c_idx = cid.get() as usize;
    let is_exp = soa
        .source(c_idx)
        .is_some_and(pvault_core::types::StructureSource::is_experimental);
    let resolution = soa.resolution(c_idx);
    let span_len = view.chain_entry(cid).map_or(0, |e| e.span_len);
    ChainCandidateRankKey {
        is_predicted: !is_exp,
        resolution,
        neg_span_len: Reverse(span_len),
        chain_id: cid.get(),
    }
}

fn format_pdb_upper_bytes(pdb_lower: [u8; 4]) -> [u8; 4] {
    [
        pdb_lower[0].to_ascii_uppercase(),
        pdb_lower[1].to_ascii_uppercase(),
        pdb_lower[2].to_ascii_uppercase(),
        pdb_lower[3].to_ascii_uppercase(),
    ]
}

fn resolve_explicit_pdb_chain(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    id: PdbTemplateId,
    chain: &str,
) -> Option<P3dChainId> {
    let pdb_lower = id.pdb_code();
    let upper_bytes = format_pdb_upper_bytes(id.pdb_code_bytes());
    let pdb_upper = core::str::from_utf8(&upper_bytes).unwrap_or("");
    let probes = [
        format!("{pdb_upper}_{chain}"),
        format!("{pdb_lower}_{chain}"),
        format!("{pdb_upper}:{chain}"),
        format!("{pdb_lower}:{chain}"),
    ];

    let mut best: Option<(ChainCandidateRankKey, P3dChainId)> = None;
    let mut consider = |cid: P3dChainId| {
        let rank = chain_candidate_rank_key(p3d, cid);
        if best.is_none_or(|(b_rank, _)| rank < b_rank) {
            best = Some((rank, cid));
        }
    };

    for probe in &probes {
        p3d.metadata()
            .for_each_exact_accession_seq_id(probe, |seq_id| {
                if let Some(cid) = P3dChainId::new(seq_id.get()) {
                    consider(cid);
                }
            });
    }
    best.map(|(_, cid)| cid)
}

fn extract_bare_pdb_chain_label(acc: &str, pdb_lower: &str) -> Option<String> {
    let bytes = acc.as_bytes();
    if bytes.len() < 4 || !acc.is_ascii() || !acc[..4].eq_ignore_ascii_case(pdb_lower) {
        return None;
    }
    if bytes.len() == 4 {
        return Some("A".to_owned());
    }
    if !matches!(bytes[4], b'_' | b':') {
        return None;
    }
    let suffix = &acc[5..];
    if suffix.is_empty() || suffix.len() > 4 || !suffix.bytes().all(|b| b.is_ascii_alphanumeric()) {
        return None;
    }
    Some(suffix.to_owned())
}

fn resolve_bare_pdb_chains(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    id: PdbTemplateId,
    max_chains_per_pdb: u32,
) -> Vec<(String, P3dChainId)> {
    let Some(scan_limit) = NonZeroU32::new(max_chains_per_pdb.max(1)) else {
        return Vec::new();
    };
    let pdb_lower = id.pdb_code();
    let upper_bytes = format_pdb_upper_bytes(id.pdb_code_bytes());
    let pdb_upper = core::str::from_utf8(&upper_bytes).unwrap_or("");

    let mut by_chain: HashMap<String, (ChainCandidateRankKey, P3dChainId)> = HashMap::new();
    let mut record = |label: String, cid: P3dChainId| {
        let rank = chain_candidate_rank_key(p3d, cid);
        match by_chain.get_mut(&label) {
            Some(existing) if rank < existing.0 => *existing = (rank, cid),
            Some(_) => {}
            None => {
                by_chain.insert(label, (rank, cid));
            }
        }
    };

    for prefix in [
        format!("{pdb_upper}_"),
        format!("{pdb_lower}_"),
        format!("{pdb_upper}:"),
        format!("{pdb_lower}:"),
    ] {
        for (seq_id, acc) in p3d.metadata().scan_accession_prefix(&prefix, scan_limit) {
            if let Some(cid) = P3dChainId::new(seq_id.get())
                && let Some(label) = extract_bare_pdb_chain_label(&acc, pdb_lower)
            {
                record(label, cid);
            }
        }
    }

    for exact in [pdb_upper, pdb_lower] {
        p3d.metadata()
            .for_each_exact_accession_seq_id(exact, |seq_id| {
                if let Some(cid) = P3dChainId::new(seq_id.get()) {
                    record("A".to_owned(), cid);
                }
            });
    }

    let mut out: Vec<(String, P3dChainId)> = by_chain
        .into_iter()
        .map(|(label, (_, cid))| (label, cid))
        .collect();
    out.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    out.truncate(max_chains_per_pdb as usize);
    out
}

struct PendingPdbGroup {
    pdb_code: [u8; 4],
    chains: Vec<(String, P3dChainId)>,
}

fn collect_pending_pdb_groups(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    unique_ids: &[PdbTemplateId],
    limits: TemplateBatchLimits,
) -> anyhow::Result<Vec<PendingPdbGroup>> {
    let mut groups: Vec<PendingPdbGroup> = Vec::new();
    let mut group_idx_by_pdb: HashMap<[u8; 4], usize> = HashMap::new();
    let mut total_unique_chains = 0usize;

    for &id in unique_ids {
        let resolved: Vec<(String, P3dChainId)> = match id.chain_id() {
            Some(chain) => resolve_explicit_pdb_chain(p3d, id, chain)
                .into_iter()
                .map(|cid| (chain.to_owned(), cid))
                .collect(),
            None => resolve_bare_pdb_chains(p3d, id, limits.chains_per_pdb),
        };
        if resolved.is_empty() {
            continue;
        }
        let g_idx = *group_idx_by_pdb
            .entry(id.pdb_code_bytes())
            .or_insert_with(|| {
                let idx = groups.len();
                groups.push(PendingPdbGroup {
                    pdb_code: id.pdb_code_bytes(),
                    chains: Vec::new(),
                });
                idx
            });
        let group = &mut groups[g_idx];
        for (chain_label, cid) in resolved {
            if let Some((_, existing_cid)) = group
                .chains
                .iter_mut()
                .find(|(existing_label, _)| *existing_label == chain_label)
            {
                if chain_candidate_rank_key(p3d, cid) < chain_candidate_rank_key(p3d, *existing_cid)
                {
                    *existing_cid = cid;
                }
            } else {
                total_unique_chains = total_unique_chains.saturating_add(1);
                if total_unique_chains > limits.total_chains {
                    anyhow::bail!(
                        "ColabFold template batch resolved more than {} total chains across requested PDBs",
                        limits.total_chains
                    );
                }
                group.chains.push((chain_label, cid));
            }
        }
    }

    Ok(groups)
}

/// Shared multi-chain mmCIF template formatter assembling ISO revision-date and resolution
/// metadata (`INV-CF-QUATERNARY-EXP-5`, `INV-CF-CIF-FULL-POLYMER-SEQ-1`,
/// `INV-CF-TEMPLATE-DATE-PARITY-4`).
pub(super) fn render_multichain_mmcif_with_metadata(
    entry_id: &str,
    chain_specs: &[MmcifChainSliceSpec<'_>],
    best_resolution: Option<ExperimentalResolution>,
    earliest_release_date: Option<StructureReleaseDate>,
) -> anyhow::Result<String> {
    let earliest_date_bytes = earliest_release_date.map(StructureReleaseDate::format_iso_bytes);
    let revision_date = earliest_date_bytes
        .as_ref()
        .and_then(|b| core::str::from_utf8(b).ok());
    format_multichain_mmcif_template_with_metadata(
        entry_id,
        chain_specs,
        MmcifTemplateMetadata {
            resolution: best_resolution,
            revision_date,
        },
    )
}

fn build_mmcif_for_loaded_group(
    pdb_code: &str,
    loaded: &[(String, ResolvedP3dChain)],
) -> anyhow::Result<String> {
    let best_resolution = loaded.iter().filter_map(|(_, c)| c.resolution).min();
    let earliest_release_date = loaded.iter().filter_map(|(_, c)| c.release_date).min();
    let chain_specs: Vec<MmcifChainSliceSpec<'_>> = loaded
        .iter()
        .map(|(chain_label, chain)| MmcifChainSliceSpec {
            chain_id: chain_label.as_str(),
            accession: chain.accession.as_str(),
            description: chain.description.as_str(),
            residues: chain.residues.as_slice(),
            frame: &chain.ensemble.state0,
            span_start_1based: chain.span.start_1based(),
            temp_factors: ExportTempFactorTrack::from_frame_and_scalars(
                &chain.ensemble.state0,
                chain.source.is_experimental(),
                chain.mean_plddt,
                chain.mean_b_factor,
            ),
            active_ranges: &[],
        })
        .collect();
    render_multichain_mmcif_with_metadata(
        pdb_code,
        &chain_specs,
        best_resolution,
        earliest_release_date,
    )
}

struct IsolatedLoadedGroup {
    healthy: Vec<(String, ResolvedP3dChain)>,
    cif_bytes: Vec<u8>,
}

/// Formats `loaded` chains for a single `<pdb4>.cif` with per-chain fault isolation:
/// happy path performs one `NeRF` reconstruction pass; if any chain fails reconstruction or
/// formatting, corrupt chains are isolated individually so healthy siblings still emit cleanly.
/// Returns the retained healthy `(chain_label, ResolvedP3dChain)` pairs alongside `.cif` bytes
/// so downstream `pdb70` profile synthesis incurs zero duplicate `.p3d.pack` decoding.
fn format_loaded_group_isolated(
    pdb_code: &str,
    loaded: Vec<(String, ResolvedP3dChain)>,
) -> Option<IsolatedLoadedGroup> {
    let mut healthy: Vec<(String, ResolvedP3dChain)> = loaded
        .into_iter()
        .filter(|(_, c)| !c.residues.is_empty() && c.residues.len() == c.ensemble.state0.len())
        .collect();
    if healthy.is_empty() {
        return None;
    }

    if let Ok(cif) = build_mmcif_for_loaded_group(pdb_code, &healthy) {
        return Some(IsolatedLoadedGroup {
            healthy,
            cif_bytes: cif.into_bytes(),
        });
    }

    // Rare fault path: isolate per chain so one unreconstructable chain never poisons siblings.
    healthy
        .retain(|item| build_mmcif_for_loaded_group(pdb_code, core::slice::from_ref(item)).is_ok());
    if healthy.is_empty() {
        return None;
    }
    let cif = build_mmcif_for_loaded_group(pdb_code, &healthy).ok()?;
    Some(IsolatedLoadedGroup {
        healthy,
        cif_bytes: cif.into_bytes(),
    })
}

struct RenderedCifBatch {
    rendered_cifs: Vec<RenderedCifEntry>,
    emitted_template_chains: Vec<EmittedTemplateChain>,
    emitted_chains: HashSet<([u8; 4], String)>,
    emitted_pdbs: HashSet<[u8; 4]>,
    cumulative_bytes: usize,
}

fn render_single_pending_pdb_group(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    mut group: PendingPdbGroup,
    budget: &CooperativeByteBudget,
) -> Option<([u8; 4], String, IsolatedLoadedGroup)> {
    if budget.is_exceeded() {
        return None;
    }
    group.chains.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    let pdb_code_str = core::str::from_utf8(&group.pdb_code).unwrap_or("tmpl");
    let loaded: Vec<(String, ResolvedP3dChain)> = group
        .chains
        .into_iter()
        .filter_map(|(label, cid)| {
            if budget.is_exceeded() {
                return None;
            }
            p3d.load_chain(cid).ok().map(|chain| (label, chain))
        })
        .collect();
    if budget.is_exceeded() {
        return None;
    }
    let isolated = format_loaded_group_isolated(pdb_code_str, loaded)?;
    if !budget.try_reserve(isolated.cif_bytes.len()) {
        return None;
    }
    Some((group.pdb_code, format!("{pdb_code_str}.cif"), isolated))
}

fn render_pending_pdb_groups(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    pending_groups: Vec<PendingPdbGroup>,
    max_uncompressed_bytes: usize,
) -> anyhow::Result<RenderedCifBatch> {
    let budget = CooperativeByteBudget::new(max_uncompressed_bytes);
    let rendered_groups: Vec<Option<([u8; 4], String, IsolatedLoadedGroup)>> =
        if pending_groups.len() > 1 {
            pending_groups
                .into_par_iter()
                .map(|group| render_single_pending_pdb_group(p3d, group, &budget))
                .collect()
        } else {
            pending_groups
                .into_iter()
                .map(|group| render_single_pending_pdb_group(p3d, group, &budget))
                .collect()
        };

    if budget.is_exceeded() {
        anyhow::bail!(
            "ColabFold template batch uncompressed payload (>{} bytes) exceeds maximum of {max_uncompressed_bytes} bytes",
            budget.used_bytes()
        );
    }

    let mut rendered_cifs: Vec<RenderedCifEntry> = Vec::with_capacity(rendered_groups.len());
    let mut emitted_template_chains: Vec<EmittedTemplateChain> = Vec::new();
    let mut emitted_chains: HashSet<([u8; 4], String)> = HashSet::new();
    let mut emitted_pdbs: HashSet<[u8; 4]> = HashSet::new();
    let mut cumulative_bytes = 0usize;

    for rendered in rendered_groups.into_iter().flatten() {
        let (pdb_code, cif_name, isolated) = rendered;
        cumulative_bytes = cumulative_bytes.saturating_add(isolated.cif_bytes.len());
        if cumulative_bytes > max_uncompressed_bytes {
            anyhow::bail!(
                "ColabFold template batch uncompressed payload ({cumulative_bytes} bytes) exceeds maximum of {max_uncompressed_bytes} bytes"
            );
        }
        emitted_pdbs.insert(pdb_code);
        for (label, chain) in isolated.healthy {
            emitted_chains.insert((pdb_code, label.clone()));
            emitted_template_chains.push(EmittedTemplateChain {
                pdb_code,
                chain_label: label,
                chain,
            });
        }
        rendered_cifs.push(RenderedCifEntry {
            filename: cif_name,
            bytes: isolated.cif_bytes,
        });
    }

    Ok(RenderedCifBatch {
        rendered_cifs,
        emitted_template_chains,
        emitted_chains,
        emitted_pdbs,
        cumulative_bytes,
    })
}

fn export_p3d_templates_tar_gz_with_limits<S: VaultStorage>(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    ids: &[PdbTemplateId],
    limits: TemplateBatchLimits,
    profile_ctx: TemplateProfileContext<'_, S>,
) -> anyhow::Result<ColabFoldTemplateArchive> {
    if ids.len() > limits.batch_ids {
        anyhow::bail!(
            "ColabFold template batch size {} exceeds maximum of {}",
            ids.len(),
            limits.batch_ids
        );
    }

    let mut unique_ids = Vec::with_capacity(ids.len());
    let mut seen_ids = HashSet::with_capacity(ids.len());
    for &id in ids {
        if seen_ids.insert(id) {
            unique_ids.push(id);
        }
    }
    if unique_ids.is_empty() {
        return Ok(ColabFoldTemplateArchive {
            tarball_gz: build_colabfold_tar_gz(&[])?,
            requested_count: 0,
            matched_count: 0,
            missing_ids: Vec::new(),
            profile_tier_counts: TemplateProfileTierCounts::default(),
        });
    }

    // Stage 1: Lightweight metadata-only resolution & total-chain cap enforcement (zero .p3d.pack I/O).
    let pending_groups = collect_pending_pdb_groups(p3d, &unique_ids, limits)?;

    // Stage 2: Parallel chain loading, per-chain fault isolation, and cooperative byte-capped formatting.
    let cif_batch = render_pending_pdb_groups(p3d, pending_groups, limits.uncompressed_bytes)?;
    let mut cumulative_bytes = cif_batch.cumulative_bytes;

    // Stage 3: Synthesize on-the-fly pdb70_{a3m,hhm}.ff{data,index} enforcing remaining byte cap
    // (omitting pdb70_cs219.ff* because stock colabfold.py symlinks pdb70_cs219.ffindex itself).
    let pdb70_bundle = if cif_batch.emitted_template_chains.is_empty() {
        None
    } else {
        let remaining_bytes = limits.uncompressed_bytes.saturating_sub(cumulative_bytes);
        let bundle = synthesize_pdb70_ffindex_bundle(
            &cif_batch.emitted_template_chains,
            profile_ctx,
            Pdb70SynthesisBounds {
                max_tier2_probes: MAX_TIER2_SYNCMER_PROBES_PER_BATCH,
                max_tier1_dp_cells: MAX_TIER1_CENTROID_DP_CELLS,
                max_remaining_bytes: remaining_bytes,
                total_cap_bytes: limits.uncompressed_bytes,
            },
        )?;
        cumulative_bytes = cumulative_bytes.saturating_add(bundle.total_bytes());
        if cumulative_bytes > limits.uncompressed_bytes {
            anyhow::bail!(
                "ColabFold template batch uncompressed payload ({cumulative_bytes} bytes) exceeds maximum of {} bytes",
                limits.uncompressed_bytes
            );
        }
        Some(bundle)
    };

    // Stage 4: Finalize counts strictly against actually-emitted chains and pack USTAR .tar.gz.
    let mut matched_count = 0usize;
    let mut missing_ids = Vec::new();
    for &id in &unique_ids {
        let is_matched = match id.chain_id() {
            Some(chain) => cif_batch
                .emitted_chains
                .contains(&(id.pdb_code_bytes(), chain.to_owned())),
            None => cif_batch.emitted_pdbs.contains(&id.pdb_code_bytes()),
        };
        if is_matched {
            matched_count += 1;
        } else {
            missing_ids.push(id.wire_id());
        }
    }

    let mut tar_entries: Vec<TarArchiveEntry<'_>> =
        Vec::with_capacity(cif_batch.rendered_cifs.len().saturating_add(4));
    for cif in &cif_batch.rendered_cifs {
        tar_entries.push(TarArchiveEntry {
            filename: cif.filename.as_str(),
            payload: cif.bytes.as_slice(),
        });
    }
    let profile_tier_counts = if let Some(ref bundle) = pdb70_bundle {
        tar_entries.extend(bundle.tar_entries());
        bundle.tier_counts
    } else {
        TemplateProfileTierCounts::default()
    };
    let tarball_gz = build_colabfold_tar_gz(&tar_entries)?;

    Ok(ColabFoldTemplateArchive {
        tarball_gz,
        requested_count: unique_ids.len(),
        matched_count,
        missing_ids,
        profile_tier_counts,
    })
}

/// Resolves a validated batch of [`PdbTemplateId`]s against `p3d` (`structures.p3d`), merges
/// multiple chains sharing the same 4-character PDB code into a single `AlphaFold2`-compliant
/// multi-chain `<pdb4_lower>.cif`, synthesizes on-the-fly Tier-3 `pdb70_{a3m,hhm}.ff{data,index}`
/// profiles with real 3D DSSP, and packs all entries into an in-memory POSIX USTAR `.tar.gz`
/// (`INV-CF-TEMPLATE-ID-SAFE-3`, `INV-CF-TEMPLATE-BATCH-DEDUP-4`, `INV-CF-PDB70-HHSEARCH-1`).
#[cfg(test)]
pub fn export_p3d_templates_tar_gz(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    ids: &[PdbTemplateId],
) -> anyhow::Result<ColabFoldTemplateArchive> {
    export_p3d_templates_tar_gz_with_limits(
        p3d,
        ids,
        TemplateBatchLimits::default(),
        TemplateProfileContext::<pvault_storage::backend::LocalMmapStorage>::empty(),
    )
}

impl<S: VaultStorage> VaultService<S> {
    /// Exports a validated batch of `ColabFold` `/template/{ids}` structural templates from the
    /// attached `.p3d` vault as an in-memory POSIX USTAR `.tar.gz` archive containing both
    /// `<pdb4_lower>.cif` files and 3-tier on-the-fly `pdb70_{a3m,hhm}.ff{data,index}`
    /// `HHsearch` 1.5 profiles (`INV-CF-TEMPLATE-ID-SAFE-3`, `INV-CF-TEMPLATE-BATCH-DEDUP-4`,
    /// `INV-CF-PDB70-HHSEARCH-1`).
    pub fn export_colabfold_templates_tar_gz(
        &self,
        ids: &[PdbTemplateId],
    ) -> anyhow::Result<ColabFoldTemplateArchive> {
        let Some(p3d) = self.structure_vault.as_deref() else {
            anyhow::bail!("No .p3d structure vault attached for ColabFold template export");
        };
        let profile_ctx = TemplateProfileContext {
            reader: Some(self.reader.as_ref()),
            p3d_join: self.prebuilt_p3d_join_bitmaps(),
            universe_mask: self.universe_mask.as_deref(),
        };
        export_p3d_templates_tar_gz_with_limits(
            p3d,
            ids,
            TemplateBatchLimits::default(),
            profile_ctx,
        )
    }
}

#[cfg(test)]
mod template_archive_tests {
    use super::*;
    use flate2::read::GzDecoder;
    use pvault_3d::nerf::{AnchoredTorsionFrame, synthesize_ideal_backbone};
    use pvault_3d::state3di::extract_3di_sequence;
    use pvault_core::types::{CanonicalSpan0, StructureSource, TaxId};
    use pvault_storage::p3d::format::P3dChainInput;
    use pvault_storage::p3d::writer::StructureVaultWriter;
    use std::io::Read as _;
    use std::sync::Arc;

    const PDB70_FFINDEX_FILENAMES: [&str; 4] = [
        "pdb70_a3m.ffdata",
        "pdb70_a3m.ffindex",
        "pdb70_hhm.ffdata",
        "pdb70_hhm.ffindex",
    ];

    fn extract_ustar_gz_bytes(gz: &[u8]) -> Vec<(String, Vec<u8>)> {
        let mut decoder = GzDecoder::new(gz);
        let mut tar_bytes = Vec::new();
        decoder
            .read_to_end(&mut tar_bytes)
            .expect("valid gzip stream");
        let mut out = Vec::new();
        let mut offset = 0usize;
        while offset + 512 <= tar_bytes.len() {
            let hdr = &tar_bytes[offset..offset + 512];
            if hdr.iter().all(|&b| b == 0) {
                break;
            }
            let name_end = hdr[..100].iter().position(|&b| b == 0).unwrap_or(100);
            let name = String::from_utf8(hdr[..name_end].to_vec()).expect("utf8 filename");
            let size_end = hdr[124..136].iter().position(|&b| b == 0).unwrap_or(12);
            let size_str = core::str::from_utf8(&hdr[124..124 + size_end])
                .expect("octal size")
                .trim();
            let size = usize::from_str_radix(size_str, 8).expect("valid octal");
            let payload_start = offset + 512;
            let payload_end = payload_start + size;
            out.push((name, tar_bytes[payload_start..payload_end].to_vec()));
            let padded = size.div_ceil(512) * 512;
            offset = payload_start + padded;
        }
        out
    }

    fn is_cif_filename(name: &str) -> bool {
        std::path::Path::new(name)
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("cif"))
    }

    fn extract_ustar_gz_cifs(gz: &[u8]) -> Vec<(String, String)> {
        extract_ustar_gz_bytes(gz)
            .into_iter()
            .filter(|(n, _)| is_cif_filename(n))
            .map(|(n, b)| (n, String::from_utf8(b).expect("utf8 cif")))
            .collect()
    }

    fn make_synthetic_chain(
        accession: &str,
        len: usize,
        source: StructureSource,
        resolution_hundredths: Option<u16>,
    ) -> P3dChainInput {
        let residues: Vec<Residue> = b"ACDEFGHIKLMNPQRSTVWY"
            .iter()
            .cycle()
            .take(len)
            .filter_map(|&b| Residue::from_ascii(b))
            .collect();
        let angles = vec![(-1.05f32, -0.78f32, core::f32::consts::PI); len];
        let atoms = synthesize_ideal_backbone(&residues, &angles);
        let state0 = AnchoredTorsionFrame::from_cartesian(&residues, &atoms, None).expect("frame");
        let states_3di = extract_3di_sequence(&atoms);
        let resolution = resolution_hundredths.and_then(ExperimentalResolution::from_hundredths);
        P3dChainInput {
            accession: accession.to_owned(),
            secondary_accession: None,
            description: format!("Synthetic template {accession}"),
            tax_id: TaxId::new(9606),
            span: CanonicalSpan0::from_raw(0, u16::try_from(len).expect("u16")).expect("span"),
            resolution,
            source,
            col0_quality_q: if source.is_experimental() { 37 } else { 92 },
            col1_worst_quality_q: 80,
            residues,
            states_3di,
            state0_frame: state0,
            variants: Vec::new(),
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
        }
    }

    fn build_test_template_p3d(dir: &std::path::Path) -> StructureVaultReader<LocalP3dMmapStorage> {
        use pvault_core::types::StructureReleaseDate;

        let mut writer = StructureVaultWriter::new();
        for (chain, date_opt) in [
            (
                make_synthetic_chain("1UBQ_A", 24, StructureSource::WwPdb, Some(180)),
                StructureReleaseDate::parse_iso_ymd("1987-01-02"),
            ),
            (
                make_synthetic_chain("1GLA_A", 20, StructureSource::WwPdb, Some(220)),
                StructureReleaseDate::parse_iso_ymd("1997-04-15"),
            ),
            (
                make_synthetic_chain("1GLA_B", 18, StructureSource::WwPdb, Some(195)),
                StructureReleaseDate::parse_iso_ymd("1996-03-08"),
            ),
            (
                make_synthetic_chain("1RIB_A", 16, StructureSource::WwPdb, Some(250)),
                None,
            ),
            (
                make_synthetic_chain("1RIB_a", 22, StructureSource::WwPdb, Some(250)),
                None,
            ),
            (
                make_synthetic_chain("2PRD_A", 20, StructureSource::AfdbSwissProt, None),
                None,
            ),
            (
                make_synthetic_chain("3BAR", 15, StructureSource::WwPdb, Some(150)),
                StructureReleaseDate::parse_iso_ymd("2012-11-28"),
            ),
        ] {
            writer
                .add_chain_with_release_date(chain, date_opt)
                .expect("add chain");
        }
        let path = dir.join("templates_test.p3d");
        writer.finish(&path).expect("finish p3d");
        StructureVaultReader::open_path(&path).expect("open p3d")
    }

    #[test]
    fn pdb_template_id_parse_validates_strictly_and_blocks_traversal() {
        let id1 = PdbTemplateId::parse_wire_id("1UBQ_A").expect("1UBQ_A");
        assert_eq!(id1.pdb_code(), "1ubq");
        assert_eq!(id1.chain_id(), Some("A"));
        assert_eq!(id1.cif_filename(), "1ubq.cif");
        assert_eq!(id1.wire_id(), "1ubq_A");

        let id_lower_chain = PdbTemplateId::parse_wire_id("1Rib_a").expect("1Rib_a");
        assert_eq!(id_lower_chain.pdb_code(), "1rib");
        assert_eq!(id_lower_chain.chain_id(), Some("a"));
        assert_ne!(
            id_lower_chain,
            PdbTemplateId::parse_wire_id("1Rib_A").expect("1Rib_A")
        );

        let id_bare = PdbTemplateId::parse_wire_id("2ABC").expect("2ABC");
        assert_eq!(id_bare.pdb_code(), "2abc");
        assert_eq!(id_bare.chain_id(), None);
        assert_eq!(id_bare.wire_id(), "2abc");

        let id_4ch = PdbTemplateId::parse_wire_id("9xyz_A1b2").expect("4-char chain");
        assert_eq!(id_4ch.chain_id(), Some("A1b2"));

        for bad in [
            "",
            "1ub",
            "1ubqx",
            "1ubq_",
            "1ubq_ABCDE",
            "1ubq_A_B",
            "1ubq:A",
            "../1ubq",
            "1ubq/A",
            "1ubq\\A",
            "1ubq_..",
            " 1ubq_A",
            "1ubq_A ",
            "1ubq_A\n",
            "1ubq\0",
            "1ubq_A!",
            "1üpq_A",
        ] {
            assert!(
                PdbTemplateId::parse_wire_id(bad).is_none(),
                "must reject malformed wire ID '{bad}'"
            );
        }

        let parsed_list =
            PdbTemplateId::parse_comma_separated("1UBQ_A,2abc,1gla_B").expect("csv list");
        assert_eq!(parsed_list.len(), 3);
        assert!(
            PdbTemplateId::parse_comma_separated("")
                .expect("empty")
                .is_empty()
        );
        assert!(PdbTemplateId::parse_comma_separated("1ubq_A,,2abc").is_err());
        assert!(PdbTemplateId::parse_comma_separated("1ubq_A,").is_err());
        let over_cap = (0..=MAX_COLABFOLD_TEMPLATE_BATCH_IDS)
            .map(|i| format!("{i:04x}_A"))
            .collect::<Vec<_>>()
            .join(",");
        assert!(PdbTemplateId::parse_comma_separated(&over_cap).is_err());
    }

    #[test]
    fn export_p3d_templates_merges_multichain_dedups_preserves_order_and_af2_metadata() {
        let dir = tempfile::tempdir().expect("tempdir");
        let p3d = build_test_template_p3d(dir.path());

        let ids = PdbTemplateId::parse_comma_separated(
            "1GLA_B,1UBQ_A,1gla_A,1gla_B,9ZZZ_A,2prd_A,1rib_a,3BAR",
        )
        .expect("parse batch");
        let archive = export_p3d_templates_tar_gz(&p3d, &ids).expect("export archive");

        // 7 unique requested IDs (1GLA_B deduplicated): 6 matched + 1 missing (9zzz_A)
        assert_eq!(archive.requested_count, 7);
        assert_eq!(archive.matched_count, 6);
        assert_eq!(archive.missing_ids, vec!["9zzz_A".to_owned()]);
        assert_eq!(
            archive.requested_count,
            archive.matched_count + archive.missing_ids.len()
        );

        let all_entries = extract_ustar_gz_bytes(&archive.tarball_gz);
        let all_names: Vec<&str> = all_entries.iter().map(|(n, _)| n.as_str()).collect();
        // First-seen PDB order with 1gla_B + 1gla_A merged into ONE 1gla.cif, plus the 4 pdb70 ffindex files
        // (pdb70_cs219.ff* MUST be omitted so stock colabfold.py can create its own symlink cleanly).
        assert_eq!(
            all_names,
            vec![
                "1gla.cif",
                "1ubq.cif",
                "2prd.cif",
                "1rib.cif",
                "3bar.cif",
                "pdb70_a3m.ffdata",
                "pdb70_a3m.ffindex",
                "pdb70_hhm.ffdata",
                "pdb70_hhm.ffindex",
            ]
        );
        assert!(
            !all_names.contains(&"pdb70_cs219.ffindex")
                && !all_names.contains(&"pdb70_cs219.ffdata"),
            "pdb70_cs219.ff* must be omitted to avoid FileExistsError in stock colabfold.py"
        );
        let entries = extract_ustar_gz_cifs(&archive.tarball_gz);
        // Verify exact 1:1 ASCII-sorted keys in pdb70_hhm.ffindex matching all 6 emitted chains
        let hhm_idx_bytes = &all_entries
            .iter()
            .find(|(n, _)| n == "pdb70_hhm.ffindex")
            .expect("hhm ffindex")
            .1;
        let hhm_keys: Vec<&str> = core::str::from_utf8(hhm_idx_bytes)
            .expect("utf8")
            .lines()
            .map(|l| l.split('\t').next().expect("key"))
            .collect();
        assert_eq!(
            hhm_keys,
            vec!["1gla_A", "1gla_B", "1rib_a", "1ubq_A", "2prd_A", "3bar_A"]
        );

        // 1gla.cif contains both A and B sorted lexicographically with best resolution 1.95 Å
        // and earliest authentic release date (1996-03-08 < 1997-04-15, NOT 1970-01-01)
        let cif_1gla = &entries[0].1;
        assert!(cif_1gla.contains("_pdbx_audit_revision_history.revision_date 1996-03-08\n"));
        assert!(!cif_1gla.contains("1970-01-01"));
        assert!(cif_1gla.contains("_refine.ls_d_res_high 1.95\n"));
        assert!(cif_1gla.contains("_chem_comp.id\n_chem_comp.type\n"));
        assert!(cif_1gla.contains("_struct_asym.id\n_struct_asym.entity_id\nA 1\nB 2\n"));
        assert!(cif_1gla.contains("1 'polypeptide(L)' A "));
        assert!(cif_1gla.contains("2 'polypeptide(L)' B "));

        // 1ubq.cif carries real 1.80 Å resolution and 1987-01-02 release date
        let cif_1ubq = &entries[1].1;
        assert!(cif_1ubq.contains("_refine.ls_d_res_high 1.80\n"));
        assert!(cif_1ubq.contains("_pdbx_audit_revision_history.revision_date 1987-01-02\n"));

        // 2prd.cif (predicted / no resolution / unknown date) emits `?` and `1970-01-01` fallback
        let cif_2prd = &entries[2].1;
        assert!(cif_2prd.contains("_refine.ls_d_res_high ?\n"));
        assert!(cif_2prd.contains("_pdbx_audit_revision_history.revision_date 1970-01-01\n"));

        // 1rib.cif matched lowercase chain `a` (22 residues) without aliasing uppercase `A` (16 residues)
        let cif_1rib = &entries[3].1;
        assert!(cif_1rib.contains("_struct_asym.id\n_struct_asym.entity_id\na 1\n"));
        assert!(cif_1rib.contains("1 22 "));
        assert!(!cif_1rib.contains("_struct_asym.id\n_struct_asym.entity_id\nA 1\n"));

        // Bare PDB lookup `1gla` resolves both A & B and deduplicates overlap with `1gla_B`
        let bare_ids = PdbTemplateId::parse_comma_separated("1gla,1gla_B").expect("bare+explicit");
        let bare_archive = export_p3d_templates_tar_gz(&p3d, &bare_ids).expect("bare export");
        assert_eq!(bare_archive.requested_count, 2);
        assert_eq!(bare_archive.matched_count, 2);
        assert!(bare_archive.missing_ids.is_empty());
        let bare_all = extract_ustar_gz_bytes(&bare_archive.tarball_gz);
        assert_eq!(bare_all.len(), 1 + PDB70_FFINDEX_FILENAMES.len());
        let bare_entries = extract_ustar_gz_cifs(&bare_archive.tarball_gz);
        assert_eq!(bare_entries.len(), 1);
        assert_eq!(bare_entries[0].0, "1gla.cif");
        assert!(bare_entries[0].1.contains("A 1\nB 2\n"));
    }

    #[test]
    fn export_p3d_templates_handles_empty_overcap_limits_fault_isolation_and_missing_vault() {
        let dir = tempfile::tempdir().expect("tempdir");
        let p3d = build_test_template_p3d(dir.path());
        let empty_ctx =
            TemplateProfileContext::<pvault_storage::backend::LocalMmapStorage>::empty();

        // 1. Empty input -> valid empty .tar.gz
        let empty = export_p3d_templates_tar_gz(&p3d, &[]).expect("empty batch");
        assert_eq!(empty.requested_count, 0);
        assert_eq!(empty.matched_count, 0);
        assert!(empty.missing_ids.is_empty());
        assert!(extract_ustar_gz_bytes(&empty.tarball_gz).is_empty());

        // 2. Over-cap batch ID count (> 64) -> fails closed even if all IDs are duplicates
        let dup_65 = vec![PdbTemplateId::parse_wire_id("1ubq_A").expect("id"); 65];
        assert!(export_p3d_templates_tar_gz(&p3d, &dup_65).is_err());

        // 3. Batch-wide total-chain ceiling enforced pre-I/O
        let multi_ids = PdbTemplateId::parse_comma_separated("1gla,1ubq_A").expect("3 chains");
        assert!(
            export_p3d_templates_tar_gz_with_limits(
                &p3d,
                &multi_ids,
                TemplateBatchLimits {
                    total_chains: 2,
                    ..TemplateBatchLimits::default()
                },
                empty_ctx,
            )
            .is_err()
        );

        // 4. Uncompressed byte ceiling enforced incrementally across .cif AND pdb70_*.ff*
        assert!(
            export_p3d_templates_tar_gz_with_limits(
                &p3d,
                &multi_ids,
                TemplateBatchLimits {
                    uncompressed_bytes: 256,
                    ..TemplateBatchLimits::default()
                },
                empty_ctx,
            )
            .is_err()
        );
        // Tight ceiling where .cif alone fits, but .cif + pdb70_*.ff* exceeds cap -> fails closed!
        let single_id = PdbTemplateId::parse_comma_separated("1ubq_A").expect("1ubq_A");
        let baseline_one = export_p3d_templates_tar_gz(&p3d, &single_id).expect("baseline");
        let one_entries = extract_ustar_gz_bytes(&baseline_one.tarball_gz);
        let cif_only_len = one_entries
            .iter()
            .find(|(n, _)| n == "1ubq.cif")
            .expect("cif")
            .1
            .len();
        let total_uncomp_len: usize = one_entries.iter().map(|(_, b)| b.len()).sum();
        assert!(total_uncomp_len > cif_only_len);
        assert!(
            export_p3d_templates_tar_gz_with_limits(
                &p3d,
                &single_id,
                TemplateBatchLimits {
                    uncompressed_bytes: cif_only_len + 16,
                    ..TemplateBatchLimits::default()
                },
                empty_ctx,
            )
            .is_err(),
            "cap must enforce cumulative .cif + pdb70_*.ff* bytes"
        );

        // 5. Per-chain fault isolation: corrupt chain `1gla_B` (cleared anchors)
        // must NOT poison healthy sibling `1gla_A` inside `1gla.cif`
        let cid_a = resolve_explicit_pdb_chain(
            &p3d,
            PdbTemplateId::parse_wire_id("1gla_A").expect("id"),
            "A",
        )
        .expect("1gla_A");
        let cid_b = resolve_explicit_pdb_chain(
            &p3d,
            PdbTemplateId::parse_wire_id("1gla_B").expect("id"),
            "B",
        )
        .expect("1gla_B");
        let healthy_a = p3d.load_chain(cid_a).expect("load A");
        let mut corrupt_b = p3d.load_chain(cid_b).expect("load B");
        corrupt_b.ensemble.state0.anchors.clear();
        let isolated = format_loaded_group_isolated(
            "1gla",
            vec![("A".to_owned(), healthy_a), ("B".to_owned(), corrupt_b)],
        )
        .expect("healthy sibling A must survive corrupt sibling B");
        let emitted_labels: Vec<String> = isolated.healthy.into_iter().map(|(l, _)| l).collect();
        assert_eq!(emitted_labels, vec!["A".to_owned()]);
        let cif_text = core::str::from_utf8(&isolated.cif_bytes).expect("utf8");
        assert!(cif_text.contains("_struct_asym.id\n_struct_asym.entity_id\nA 1\n"));
        assert!(!cif_text.contains("B 2"));
    }

    #[test]
    fn vault_service_export_colabfold_templates_requires_structure_vault() {
        let dir = tempfile::tempdir().expect("tempdir");
        let p3d = build_test_template_p3d(dir.path());
        let pv_path = dir.path().join("dummy.pvault");
        let sto = "# STOCKHOLM 1.0\n#=GF AC PF99999\nP00001/1-20 ACDEFGHIKLMNPQRSTVWY\n//\n";
        let mut writer =
            pvault_storage::writer::VaultWriter::new(pvault_core::types::TopologyMode::Monolithic);
        pvault_ingest::stockholm::parse_stockholm_stream(
            std::io::Cursor::new(sto.as_bytes()),
            |c| writer.add_cluster(c),
        )
        .expect("parse stockholm");
        writer.finish(&pv_path).expect("finish vault");
        let storage = pvault_storage::backend::LocalMmapStorage::open(&pv_path).expect("open mmap");
        let reader = Arc::new(crate::reader::VaultReader::open(storage).expect("open dummy vault"));

        let svc_no_p3d = VaultService::new(Arc::clone(&reader));
        let req_one = vec![PdbTemplateId::parse_wire_id("1ubq_A").expect("id")];
        let err = svc_no_p3d
            .export_colabfold_templates_tar_gz(&req_one)
            .expect_err("missing structure_vault must fail closed");
        assert!(err.to_string().contains("structure vault"));

        let svc_with_p3d = VaultService::new(reader).with_structure_vault(Arc::new(p3d));
        let svc_archive = svc_with_p3d
            .export_colabfold_templates_tar_gz(&req_one)
            .expect("VaultService export succeeds");
        assert_eq!(svc_archive.requested_count, 1);
        assert_eq!(svc_archive.matched_count, 1);
        assert!(svc_archive.missing_ids.is_empty());
        let svc_all = extract_ustar_gz_bytes(&svc_archive.tarball_gz);
        assert_eq!(svc_all.len(), 1 + PDB70_FFINDEX_FILENAMES.len());
        let svc_entries = extract_ustar_gz_cifs(&svc_archive.tarball_gz);
        assert_eq!(svc_entries.len(), 1);
        assert_eq!(svc_entries[0].0, "1ubq.cif");
    }

    #[test]
    fn export_p3d_templates_tar_gz_emits_modeled_sidechains_without_hallucinating_unmodeled() {
        let dir = tempfile::tempdir().expect("tempdir");
        let p3d_path = dir.path().join("sidechain_templates.p3d");
        let seq = [Residue::K, Residue::W, Residue::C, Residue::G];
        let deg = core::f32::consts::PI / 180.0;
        let angles = vec![(-60.0 * deg, -45.0 * deg, core::f32::consts::PI); seq.len()];
        let atoms = synthesize_ideal_backbone(&seq, &angles);
        let state3di = extract_3di_sequence(&atoms);

        let modeled_chis = [
            [60.0 * deg, -90.0 * deg, 120.0 * deg, -140.0 * deg],
            [60.0 * deg, f32::NAN, f32::NAN, f32::NAN], // W truncated at CG
            [60.0 * deg, f32::NAN, f32::NAN, f32::NAN], // C full SG
            [f32::NAN; 4],
        ];
        let frame_modeled = AnchoredTorsionFrame::from_cartesian(&seq, &atoms, Some(&modeled_chis))
            .expect("modeled frame");
        let frame_unmodeled =
            AnchoredTorsionFrame::from_cartesian(&seq, &atoms, None).expect("unmodeled frame");

        let mut writer = StructureVaultWriter::new();
        for (acc, desc, frame0) in [
            ("9MOD_A", "Modeled sidechain chain", frame_modeled),
            ("9UNM_A", "Unmodeled sidechain chain", frame_unmodeled),
        ] {
            writer
                .add_chain(P3dChainInput {
                    accession: acc.to_owned(),
                    secondary_accession: None,
                    description: desc.to_owned(),
                    tax_id: TaxId::new(9606),
                    span: CanonicalSpan0::from_raw(0, u16::try_from(seq.len()).expect("u16"))
                        .expect("span"),
                    resolution: ExperimentalResolution::from_hundredths(180),
                    source: StructureSource::WwPdb,
                    col0_quality_q: 40,
                    col1_worst_quality_q: 60,
                    residues: seq.to_vec(),
                    states_3di: state3di.clone(),
                    state0_frame: frame0,
                    variants: Vec::new(),
                    bound_cofactors: Vec::new(),
                    cofactor_contact_positions: Vec::new(),
                })
                .expect("add chain");
        }
        writer.finish(&p3d_path).expect("finish p3d");

        let p3d = StructureVaultReader::open_path(&p3d_path).expect("open p3d");
        let ids = vec![
            PdbTemplateId::parse_wire_id("9mod_A").expect("9mod_A"),
            PdbTemplateId::parse_wire_id("9unm_A").expect("9unm_A"),
        ];
        let archive = export_p3d_templates_tar_gz(&p3d, &ids).expect("export archive");
        let entries = extract_ustar_gz_cifs(&archive.tarball_gz);
        assert_eq!(entries.len(), 2);

        let mod_cif = &entries.iter().find(|e| e.0 == "9mod.cif").expect("9mod").1;
        let unm_cif = &entries.iter().find(|e| e.0 == "9unm.cif").expect("9unm").1;
        // 9mod: K(9) + W(6, CG only) + C(6) + G(4) = 25 atoms
        assert_eq!(
            mod_cif.lines().filter(|l| l.starts_with("ATOM ")).count(),
            25
        );
        assert!(mod_cif.contains(" N NZ . LYS A 1 1 ?"));
        assert!(mod_cif.contains(" C CG . TRP A 1 2 ?"));
        assert!(!mod_cif.contains(" C CD1 . TRP A 1 2 ?"));
        assert!(mod_cif.contains(" S SG . CYS A 1 3 ?"));
        // 9unm: K(5) + W(5) + C(5) + G(4) = 19 atoms (zero Dunbrack hallucination)
        assert_eq!(
            unm_cif.lines().filter(|l| l.starts_with("ATOM ")).count(),
            19
        );
        assert!(!unm_cif.contains(" NZ "));
        assert!(!unm_cif.contains(" SG "));
    }

    #[test]
    fn parallel_multi_pdb_cooperative_byte_cap_enforced_deterministically() {
        let dir = tempfile::tempdir().expect("tempdir");
        let p3d_path = dir.path().join("multi_cap.p3d");
        let mut writer = StructureVaultWriter::new().with_spool_dir(dir.path());
        let accessions = ["1aa1_A", "2bb2_A", "3cc3_A", "4dd4_A", "5ee5_A"];
        for (idx, acc) in accessions.iter().enumerate() {
            writer
                .add_chain(make_synthetic_chain(
                    acc,
                    40 + idx * 2,
                    StructureSource::WwPdb,
                    Some(180),
                ))
                .expect("add chain");
        }
        writer.finish(&p3d_path).expect("finish p3d");
        let p3d = StructureVaultReader::<LocalP3dMmapStorage>::open_path(&p3d_path).expect("open");
        let ids: Vec<PdbTemplateId> = accessions
            .iter()
            .map(|id| PdbTemplateId::parse_wire_id(id).expect("valid id"))
            .collect();

        // Measure exact full 5-PDB archive uncompressed breakdown (.cif + pdb70_*.ff*)
        let full = export_p3d_templates_tar_gz(&p3d, &ids).expect("full 5-PDB export");
        let entries = extract_ustar_gz_bytes(&full.tarball_gz);
        let cif_total: usize = entries
            .iter()
            .filter(|(n, _)| is_cif_filename(n))
            .map(|(_, b)| b.len())
            .sum();
        let total_uncomp: usize = entries.iter().map(|(_, b)| b.len()).sum();
        assert!(cif_total > 0 && total_uncomp > cif_total);

        // 1. Tight cap bisecting Stage 2 parallel .cif rendering -> deterministic Err("exceeds maximum")
        let err_stage2 =
            export_p3d_templates_tar_gz_with_limits::<pvault_storage::backend::LocalMmapStorage>(
                &p3d,
                &ids,
                TemplateBatchLimits {
                    uncompressed_bytes: cif_total / 2,
                    ..TemplateBatchLimits::default()
                },
                TemplateProfileContext::empty(),
            )
            .expect_err("Stage 2 cooperative parallel byte cap must fail closed");
        assert!(
            err_stage2.to_string().contains("exceeds maximum"),
            "unexpected Stage 2 cap error: {err_stage2}"
        );

        // 2. Cap allowing all 5 .cif files but bisecting Stage 3 Phase C parallel pdb70 formatting
        let mid_stage3 = cif_total + (total_uncomp - cif_total) / 2;
        let err_stage3 =
            export_p3d_templates_tar_gz_with_limits::<pvault_storage::backend::LocalMmapStorage>(
                &p3d,
                &ids,
                TemplateBatchLimits {
                    uncompressed_bytes: mid_stage3,
                    ..TemplateBatchLimits::default()
                },
                TemplateProfileContext::empty(),
            )
            .expect_err("Stage 3 Phase C cooperative parallel byte cap must fail closed");
        assert!(
            err_stage3.to_string().contains("exceeds maximum"),
            "unexpected Stage 3 cap error: {err_stage3}"
        );

        // 3. Exact total_uncomp cap -> succeeds deterministically with exact first-seen .cif order
        let exact =
            export_p3d_templates_tar_gz_with_limits::<pvault_storage::backend::LocalMmapStorage>(
                &p3d,
                &ids,
                TemplateBatchLimits {
                    uncompressed_bytes: total_uncomp,
                    ..TemplateBatchLimits::default()
                },
                TemplateProfileContext::empty(),
            )
            .expect("exact total_uncomp cap must succeed");
        let exact_cifs: Vec<String> = extract_ustar_gz_cifs(&exact.tarball_gz)
            .into_iter()
            .map(|(n, _)| n)
            .collect();
        assert_eq!(
            exact_cifs,
            vec!["1aa1.cif", "2bb2.cif", "3cc3.cif", "4dd4.cif", "5ee5.cif"]
        );
    }

    fn verify_and_log_production_p3d_chain(
        p3d: &StructureVaultReader<LocalP3dMmapStorage>,
        raw_id: &str,
    ) {
        let pid = PdbTemplateId::parse_wire_id(raw_id).expect("valid wire id");
        let archive = export_p3d_templates_tar_gz(p3d, &[pid]).expect("export template");
        let entries = extract_ustar_gz_cifs(&archive.tarball_gz);
        assert_eq!(entries.len(), 1, "expected 1 cif for {raw_id}");
        let (fname, cif) = &entries[0];
        assert!(cif.len() < MAX_COLABFOLD_TEMPLATE_UNCOMPRESSED_BYTES);

        let parsed = pvault_3d::pdb_ingest::parse_mmcif_bytes(cif.as_bytes(), Some(fname.as_str()))
            .expect("clean parse_mmcif_bytes roundtrip");
        assert_eq!(parsed.len(), 1);
        let total_res = parsed[0].models[0].residues.len();
        let mut per_res_atoms = vec![0usize; total_res];
        for line in cif.lines().filter(|l| l.starts_with("ATOM ")) {
            let cols: Vec<&str> = line.split_whitespace().collect();
            let seq_id: usize = cols[8].parse().expect("label_seq_id");
            if seq_id >= 1 && seq_id <= total_res {
                per_res_atoms[seq_id - 1] += 1;
            }
        }
        let total_atoms: usize = per_res_atoms.iter().sum();
        let with_sc = per_res_atoms.iter().filter(|&&n| n > 5).count();
        let bb_only = total_res.saturating_sub(with_sc);
        let mut gz_encoder =
            flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        std::io::Write::write_all(&mut gz_encoder, cif.as_bytes()).expect("gz write");
        let gz_bytes = gz_encoder.finish().expect("gz finish").len();

        let cid = resolve_explicit_pdb_chain(p3d, pid, pid.chain_id().unwrap_or("A"))
            .expect("resolve chain");
        let loaded = p3d.load_chain(cid).expect("load chain");
        let spec = pvault_3d::export::MmcifTemplateExportSpec {
            template_id: pid.pdb_code(),
            chain_id: pid.chain_id().unwrap_or("A"),
            accession: loaded.accession.as_str(),
            description: loaded.description.as_str(),
            residues: loaded.residues.as_slice(),
            frame: &loaded.ensemble.state0,
            span_start_1based: loaded.span.start_1based(),
            temp_factors: ExportTempFactorTrack::from_frame_and_scalars(
                &loaded.ensemble.state0,
                loaded.source.is_experimental(),
                loaded.mean_plddt,
                loaded.mean_b_factor,
            ),
        };
        let mut durs_us = Vec::with_capacity(20);
        for _ in 0..20 {
            let t0 = std::time::Instant::now();
            let out = pvault_3d::export::format_mmcif_template(&spec).expect("format");
            std::hint::black_box(out.len());
            durs_us.push(t0.elapsed().as_micros());
        }
        durs_us.sort_unstable();
        let med_us = durs_us[durs_us.len() / 2];

        let mut chi_capable = 0usize;
        let mut genuine_unmodeled_bb = 0usize;
        for (idx, &r) in loaded.residues.iter().enumerate() {
            if pvault_3d::nerf::ChiMask::for_residue(r).count() > 0 {
                chi_capable += 1;
                if loaded.ensemble.state0.chi_model_state(idx, 0)
                    == pvault_3d::nerf::ChiModelState::Unmodeled
                {
                    assert!(
                        per_res_atoms[idx] <= 5,
                        "{raw_id} idx0={idx} ({r:?}) unmodeled chi1 must stay backbone+CB only"
                    );
                    genuine_unmodeled_bb += 1;
                }
            }
        }
        let atoms_per_res = f64::from(u32::try_from(total_atoms).unwrap_or(u32::MAX))
            / f64::from(u32::try_from(total_res.max(1)).unwrap_or(1));
        let cap_pct = f64::from(u32::try_from(cif.len()).unwrap_or(u32::MAX)) * 100.0
            / f64::from(
                u32::try_from(MAX_COLABFOLD_TEMPLATE_UNCOMPRESSED_BYTES).unwrap_or(u32::MAX),
            );
        eprintln!(
            "SMOKE {raw_id} ({fname}): res={total_res} chi_capable={chi_capable} modeled_sc={with_sc} bb_only={bb_only} genuine_unmodeled_sc={genuine_unmodeled_bb} atoms={total_atoms} ({atoms_per_res:.2} atoms/res) raw={} B gz={gz_bytes} B cap_pct={cap_pct:.4}% median_us={med_us}",
            cif.len()
        );
    }

    #[test]
    #[ignore = "requires local structures.p3d corpus (set PVAULT_TEST_P3D or mount ../data/structures.p3d)"]
    fn smoke_production_p3d_template_sidechain_export_and_latency() {
        let p3d_path = std::env::var("PVAULT_TEST_P3D")
            .unwrap_or_else(|_| "../data/structures.p3d".to_owned());
        let p3d = StructureVaultReader::open_path(std::path::Path::new(&p3d_path))
            .expect("open production structures.p3d");
        let mut checked = 0usize;
        for raw_id in ["1ubq_A", "2lzm_A", "1m17_A", "2rh1_A", "1a3n_A", "1crn_A"] {
            let pid = PdbTemplateId::parse_wire_id(raw_id).expect("valid wire id");
            if resolve_explicit_pdb_chain(&p3d, pid, pid.chain_id().unwrap_or("A")).is_some() {
                verify_and_log_production_p3d_chain(&p3d, raw_id);
                checked += 1;
            }
        }

        // Auto-discover real wwPDB chains: (1) a 300..=400 aa chain, and (2) a chain with mixed
        // modeled + genuinely unmodeled sidechains (low-res X-ray/cryo-EM).
        let mut found_300_400 = false;
        let mut found_mixed_unmodeled = false;
        let view = p3d.index_view();
        for raw_cid in 0..view.chains().len().min(50_000) {
            if found_300_400 && found_mixed_unmodeled {
                break;
            }
            let Some(cid) = P3dChainId::new(u32::try_from(raw_cid).expect("u32")) else {
                continue;
            };
            let Some(entry) = view.chain_entry(cid) else {
                continue;
            };
            let n = usize::from(entry.span_len);
            if !(100..=450).contains(&n) {
                continue;
            }
            let Ok(loaded) = p3d.load_chain(cid) else {
                continue;
            };
            if !loaded.source.is_experimental() {
                continue;
            }
            let Some(pid) = PdbTemplateId::parse_wire_id(&loaded.accession) else {
                continue;
            };
            if pid.chain_id().is_none() {
                continue;
            }
            let mut unmodeled_chi_res = 0usize;
            let mut modeled_chi_res = 0usize;
            for (idx, &r) in loaded.residues.iter().enumerate() {
                if pvault_3d::nerf::ChiMask::for_residue(r).count() > 0 {
                    if loaded.ensemble.state0.chi_model_state(idx, 0)
                        == pvault_3d::nerf::ChiModelState::Unmodeled
                    {
                        unmodeled_chi_res += 1;
                    } else {
                        modeled_chi_res += 1;
                    }
                }
            }
            if !found_300_400 && (300..=400).contains(&n) && modeled_chi_res > 200 {
                verify_and_log_production_p3d_chain(&p3d, &loaded.accession);
                found_300_400 = true;
                checked += 1;
            } else if !found_mixed_unmodeled
                && (100..=450).contains(&n)
                && modeled_chi_res >= 50
                && unmodeled_chi_res >= 5
            {
                verify_and_log_production_p3d_chain(&p3d, &loaded.accession);
                found_mixed_unmodeled = true;
                checked += 1;
            }
        }
        assert!(checked >= 3, "expected >= 3 real wwPDB chains verified");
        assert!(found_300_400, "expected a real 300..=400 aa wwPDB chain");
        assert!(
            found_mixed_unmodeled,
            "expected a real wwPDB chain with mixed modeled + unmodeled sidechains"
        );
    }

    fn collect_live_20_template_batch(
        p3d: &StructureVaultReader<LocalP3dMmapStorage>,
        join_idx: &crate::p3d_join::P3dJoinIndex,
        target_misses: usize,
    ) -> Vec<PdbTemplateId> {
        let mut batch_ids: Vec<PdbTemplateId> = Vec::with_capacity(20);
        let mut seen_ids: HashSet<PdbTemplateId> = HashSet::new();
        for seed in [
            "1ubq_A", "2lzm_A", "1m17_A", "2rh1_A", "1a3n_A", "1crn_A", "1ema_A", "1mbn_A",
            "4hhb_A", "1aki_A", "1tim_A", "1gfl_A",
        ] {
            if let Some(pid) = PdbTemplateId::parse_wire_id(seed)
                && resolve_explicit_pdb_chain(p3d, pid, pid.chain_id().unwrap_or("A")).is_some()
                && seen_ids.insert(pid)
            {
                batch_ids.push(pid);
            }
        }
        let view = p3d.index_view();
        let mut missed_added = 0usize;
        for raw_cid in 0..view.chains().len().min(200_000) {
            if batch_ids.len() >= 20 {
                break;
            }
            let Some(cid) = P3dChainId::new(u32::try_from(raw_cid).expect("u32")) else {
                continue;
            };
            let Some(entry) = view.chain_entry(cid) else {
                continue;
            };
            if !(50..=400).contains(&usize::from(entry.span_len)) {
                continue;
            }
            let is_miss = join_idx.seq_id_for_chain(cid).is_none();
            if missed_added < target_misses && !is_miss {
                continue;
            }
            if missed_added >= target_misses && is_miss {
                continue;
            }
            let Ok(loaded) = p3d.load_chain(cid) else {
                continue;
            };
            if !loaded.source.is_experimental() {
                continue;
            }
            let Some(pid) = PdbTemplateId::parse_wire_id(&loaded.accession) else {
                continue;
            };
            if pid.chain_id().is_none() || !seen_ids.insert(pid) {
                continue;
            }
            if is_miss {
                missed_added += 1;
            }
            batch_ids.push(pid);
        }
        batch_ids
    }

    fn assert_and_report_live_archive(
        label: &str,
        archive: &ColabFoldTemplateArchive,
        cold_ms: Option<f64>,
        warm_ms: f64,
    ) {
        let all_entries = extract_ustar_gz_bytes(&archive.tarball_gz);
        let uncomp_bytes: usize = all_entries.iter().map(|(_, b)| b.len()).sum();
        let cif_bytes: usize = all_entries
            .iter()
            .filter(|(n, _)| is_cif_filename(n))
            .map(|(_, b)| b.len())
            .sum();
        let ff_bytes = uncomp_bytes.saturating_sub(cif_bytes);
        let gz_bytes = archive.tarball_gz.len();

        assert_eq!(archive.matched_count, 20);
        assert!(uncomp_bytes < MAX_COLABFOLD_TEMPLATE_UNCOMPRESSED_BYTES);
        for req_name in PDB70_FFINDEX_FILENAMES {
            assert!(
                all_entries.iter().any(|(n, _)| n == req_name),
                "missing {req_name} in live archive"
            );
        }

        let cap_pct = f64::from(u32::try_from(uncomp_bytes).unwrap_or(u32::MAX)) * 100.0
            / f64::from(
                u32::try_from(MAX_COLABFOLD_TEMPLATE_UNCOMPRESSED_BYTES).unwrap_or(u32::MAX),
            );
        let timing = match cold_ms {
            Some(c) => format!("cold_ms={c:.2} warm_ms={warm_ms:.2}"),
            None => format!("warm_ms={warm_ms:.2}"),
        };
        eprintln!(
            "{label}: matched={} {timing} tier1_p3djoin={} tier2_syncmer={} tier3_orphan={} uncomp_bytes={uncomp_bytes} (cif={cif_bytes} pdb70_ff={ff_bytes}, {cap_pct:.2}% of 64MiB) gz_bytes={gz_bytes}",
            archive.matched_count,
            archive.profile_tier_counts.tier1_p3djoin,
            archive.profile_tier_counts.tier2_syncmer,
            archive.profile_tier_counts.tier3_orphan,
        );
    }

    #[test]
    #[ignore = "requires local structures.p3d + uniref30_2601.pvault + uniref30_2601.p3djoin (set PVAULT_DATA_DIR or mount ../data)"]
    fn smoke_production_20_template_pdb70_latency_and_size() {
        let data_dir = std::env::var("PVAULT_DATA_DIR").unwrap_or_else(|_| "../data".to_owned());
        let p3d_path = std::env::var("PVAULT_TEST_P3D")
            .unwrap_or_else(|_| format!("{data_dir}/structures.p3d"));
        let uniref_path = std::env::var("PVAULT_TEST_UNIREF")
            .unwrap_or_else(|_| format!("{data_dir}/uniref30_2601.pvault"));

        let p3d = Arc::new(
            StructureVaultReader::<LocalP3dMmapStorage>::open_path(std::path::Path::new(&p3d_path))
                .expect("open structures.p3d"),
        );
        let uniref_storage =
            pvault_storage::backend::LocalMmapStorage::open(std::path::Path::new(&uniref_path))
                .expect("open uniref30_2601.pvault");
        let uniref_reader =
            Arc::new(crate::reader::VaultReader::open(uniref_storage).expect("open uniref reader"));
        let svc = VaultService::new(uniref_reader)
            .with_structure_vault(Arc::clone(&p3d))
            .with_p3d_join_policy(crate::p3d_join::P3dJoinLoadPolicy::PrebuiltSidecarOnly);
        svc.load_prebuilt_p3d_join_sidecar()
            .expect("load prebuilt uniref30_2601.p3djoin");

        let join_idx = svc.prebuilt_p3d_join_bitmaps().expect("prebuilt join");
        let pure_p3djoin_ids = collect_live_20_template_batch(&p3d, join_idx, 0);
        let mixed_ids = collect_live_20_template_batch(&p3d, join_idx, 3);
        assert_eq!(pure_p3djoin_ids.len(), 20);
        assert_eq!(mixed_ids.len(), 20);

        let _ = svc
            .export_colabfold_templates_tar_gz(&pure_p3djoin_ids)
            .expect("warmup pure");
        let t_p0 = std::time::Instant::now();
        let pure_archive = svc
            .export_colabfold_templates_tar_gz(&pure_p3djoin_ids)
            .expect("export 20 pure p3djoin templates");
        assert_and_report_live_archive(
            "LIVE_20_PURE_P3DJOIN_TELEMETRY",
            &pure_archive,
            None,
            t_p0.elapsed().as_secs_f64() * 1000.0,
        );

        let t_m_cold = std::time::Instant::now();
        let _ = svc
            .export_colabfold_templates_tar_gz(&mixed_ids)
            .expect("export 20 mixed templates cold");
        let mixed_cold_ms = t_m_cold.elapsed().as_secs_f64() * 1000.0;

        let t_m_warm = std::time::Instant::now();
        let archive = svc
            .export_colabfold_templates_tar_gz(&mixed_ids)
            .expect("export 20 mixed templates warm");
        assert_and_report_live_archive(
            "LIVE_20_MIXED_TELEMETRY",
            &archive,
            Some(mixed_cold_ms),
            t_m_warm.elapsed().as_secs_f64() * 1000.0,
        );
        eprintln!(
            "LIVE_20_TEMPLATE_IDS: {}",
            mixed_ids
                .iter()
                .map(PdbTemplateId::wire_id)
                .collect::<Vec<_>>()
                .join(",")
        );

        if let Ok(dump_path) = std::env::var("PVAULT_DUMP_TEMPLATE_TAR_GZ")
            && !dump_path.is_empty()
        {
            std::fs::write(&dump_path, &archive.tarball_gz).expect("write dumped tar.gz");
            eprintln!("LIVE_20_TEMPLATE_DUMPED: {dump_path}");
        }
    }

    #[test]
    fn chain_candidate_rank_key_places_annotated_resolution_ahead_of_none() {
        let sharp = ChainCandidateRankKey {
            is_predicted: false,
            resolution: ExperimentalResolution::from_hundredths(150),
            neg_span_len: Reverse(100),
            chain_id: 5,
        };
        let medium = ChainCandidateRankKey {
            is_predicted: false,
            resolution: ExperimentalResolution::from_hundredths(280),
            neg_span_len: Reverse(200),
            chain_id: 1,
        };
        let nmr_unannotated = ChainCandidateRankKey {
            is_predicted: false,
            resolution: None,
            neg_span_len: Reverse(300),
            chain_id: 0,
        };
        let predicted = ChainCandidateRankKey {
            is_predicted: true,
            resolution: None,
            neg_span_len: Reverse(400),
            chain_id: 0,
        };
        assert!(sharp < medium);
        assert!(medium < nmr_unannotated);
        assert!(nmr_unannotated < predicted);
    }
}
