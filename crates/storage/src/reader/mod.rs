//! Zero-Copy Storage Reader & Cluster Delta Reconstruction Engine (`pvault_storage::reader`).

mod cluster_ops;
pub mod column_stats;
mod scan_kernels;
mod sequence_decode;

pub use cluster_ops::RangeAClusterScanStrategy;
pub use column_stats::{build_p3d_column_stats, build_vault_column_stats};
pub use scan_kernels::{
    CLUSTER_SUPERBLOCK_STEP, ClusterFilterOutcome, ClusterMetaBounds, ClusterPass1ScanConfig,
    ClusterSuperblockSummary, MemberSimilarityBounds, SingletonScanPolicy, SoaBiophysScanConfig,
    SoaScanFlags, TerminiScanFilter, TerminusBound, merge_disjoint_roaring_pair,
};
pub use sequence_decode::{
    AlignedA3mRow, CentroidProfile, ResolvedMemberDecodeTarget, TransitiveQueryContext,
};

use crate::backend::VaultStorage;
use crate::format::{
    BiophysSchemaPolicy, ClusterDirView, DomainSidecarView, IntegrityPolicy, PinnedIndexView,
    RawHeader,
};
use crate::metadata::{FamilyMappingMode, MetadataIndex};
use pvault_codec::tables::StaticDecodeLutTables;
use pvault_core::biophysics::SoaBiophysView;
use pvault_core::column_stats::VaultColumnStats;
use pvault_core::types::{
    ClusterBiophysZone, ClusterId, DatasetProvenance, FamilyId, LengthBucket, PfamTier,
    ProvenanceView, RawClusterMeta, RawSeqBiophys, RawSeqEntry, SeqId, SequenceTermini, TaxId,
    VaultEntityKind,
};
use roaring::RoaringBitmap;
use std::borrow::Cow;
use std::num::NonZeroU32;
use std::sync::{Arc, OnceLock};

/// Closed selector addressing a cluster either by its 0-based `ClusterId` or its family accession.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ClusterSelector<'a> {
    ById(ClusterId),
    ByFamily(&'a str),
}

/// High-density query & decode engine generic over any `VaultStorage` (`LocalMmapStorage` or `ObjectStoreCachedStorage`).
pub struct VaultReader<S: VaultStorage> {
    storage: S,
    metadata: MetadataIndex,
    decode_luts: Box<StaticDecodeLutTables>,
    column_stats: OnceLock<Box<VaultColumnStats>>,
    cluster_to_family: OnceLock<Box<[Option<FamilyId>]>>,
    cluster_stride_first_seq: OnceLock<Box<[u32]>>,
    cluster_superblocks: OnceLock<Box<[ClusterSuperblockSummary]>>,
    dom_tier_bitmaps: [OnceLock<Arc<RoaringBitmap>>; 2],
}

/// Stride step (`16` clusters = `384 B` of `RawClusterMeta`) for the L3-resident `first_seq_id` stride index.
pub const CLUSTER_STRIDE_STEP: usize = 16;

impl<S: VaultStorage> VaultReader<S> {
    /// Initializes a `VaultReader` over `storage`, validating the pinned index header and Section 4
    /// `MetadataIndex` header spans in $O(1)$ time and building the L2-resident
    /// 12-bit rANS decode LUTs.
    pub fn open(storage: S) -> anyhow::Result<Self> {
        Self::open_with_biophys_policy(storage, BiophysSchemaPolicy::Strict)
    }

    /// Opens an input `.p3d.p1d` (or `.pvault`) for zero-redecode `merge-3d` schema migration,
    /// tolerating a stale `Section 6 (SoaBiophysIndex)` layout (`BiophysIndexView { soa: None }`)
    /// while keeping all other header, metadata, and sidecar validations strict.
    pub fn open_for_merge(storage: S) -> anyhow::Result<Self> {
        Self::open_with_biophys_policy(storage, BiophysSchemaPolicy::IgnoreMismatchForMerge)
    }

    fn open_with_biophys_policy(
        storage: S,
        biophys_policy: BiophysSchemaPolicy,
    ) -> anyhow::Result<Self> {
        let view = PinnedIndexView::parse_and_validate_with_biophys_policy(
            storage.index_bytes(),
            IntegrityPolicy::HeaderOnlyFastOpen,
            biophys_policy,
        )?;
        let expected_seqs = view.header().num_seqs;
        let decode_luts = view.header().global_rans_cdfs.build_decode_luts();
        let meta_bytes = storage.metadata_arena_bytes();
        if meta_bytes.is_empty() && expected_seqs > 0 {
            anyhow::bail!(
                "Corrupt .pvault container: MetadataArena (Section 4) is empty for non-empty vault with {expected_seqs} sequences"
            );
        }
        let mut metadata = MetadataIndex::from_owned_bytes(meta_bytes)?
            .with_cold_payload_source(storage.cold_payload_source());
        if let Some(index_path) = storage.local_index_path()
            && let Some(pvtax) =
                crate::taxonomy::TaxPvtaxView::auto_discover_for_vault_path(index_path)
        {
            metadata.set_taxonomy(pvtax);
        }
        if u64::from(metadata.num_seqs()) != expected_seqs {
            anyhow::bail!(
                "Corrupt .pvault container: MetadataIndex num_seqs ({}) does not match header.num_seqs ({expected_seqs})",
                metadata.num_seqs()
            );
        }
        if let Some(dom_bytes) = storage.dom_sidecar_bytes()
            && !dom_bytes.is_empty()
        {
            let _dom = DomainSidecarView::parse_and_validate(
                dom_bytes,
                view.header(),
                IntegrityPolicy::HeaderOnlyFastOpen,
            )?;
        }
        Ok(Self {
            storage,
            metadata,
            decode_luts,
            column_stats: OnceLock::new(),
            cluster_to_family: OnceLock::new(),
            cluster_stride_first_seq: OnceLock::new(),
            cluster_superblocks: OnceLock::new(),
            dom_tier_bitmaps: core::array::from_fn(|_| OnceLock::new()),
        })
    }

    /// Returns the zero-copy persisted universal column selectivity histograms (`CDF`) for this vault
    /// (`INV-EXACT-INGEST-COLUMN-STATS`, falling back to `INV-HIST-BLOCK64-STRATIFIED-SAMPLE-1` only
    /// for legacy vaults without persisted `RawVaultColumnStats`).
    #[inline]
    #[must_use]
    pub fn column_stats(&self) -> &VaultColumnStats {
        if let Some(soa) = self.index_view().soa_biophys()
            && let Some(stats) = soa.column_stats()
        {
            return stats;
        }
        self.column_stats
            .get_or_init(|| Box::new(build_vault_column_stats(&self.index_view())))
    }

    /// Returns the lazily cached 1,024-cluster superblock summary directory (`max_member_count`,
    /// `min_centroid_len`, `max_centroid_len` per 1,024-cluster block, `8 B/superblock` = `256.8 KiB`
    /// for 32.87M clusters) when `clusters.len() >= 4_096`, or `&[]` for smaller vaults (`INV-CLUSTER-SUPERBLOCK-1024`).
    #[inline]
    pub fn cluster_superblocks<'a>(
        &'a self,
        clusters: ClusterDirView<'_>,
    ) -> &'a [ClusterSuperblockSummary] {
        if clusters.len() < 4_096 {
            return &[];
        }
        self.cluster_superblocks.get_or_init(|| {
            use rayon::prelude::*;
            let sb_len = clusters.len().div_ceil(CLUSTER_SUPERBLOCK_STEP);
            if sb_len >= 64 {
                (0..sb_len)
                    .into_par_iter()
                    .map(|sb_idx| {
                        let start = sb_idx * CLUSTER_SUPERBLOCK_STEP;
                        let end = (start + CLUSTER_SUPERBLOCK_STEP).min(clusters.len());
                        ClusterSuperblockSummary::from_cluster_view(clusters.subslice(start..end))
                    })
                    .collect::<Vec<_>>()
                    .into_boxed_slice()
            } else {
                (0..sb_len)
                    .map(|sb_idx| {
                        let start = sb_idx * CLUSTER_SUPERBLOCK_STEP;
                        let end = (start + CLUSTER_SUPERBLOCK_STEP).min(clusters.len());
                        ClusterSuperblockSummary::from_cluster_view(clusters.subslice(start..end))
                    })
                    .collect::<Vec<_>>()
                    .into_boxed_slice()
            }
        })
    }

    /// Returns the lazily cached 16-cluster stride table (`stride_first_seq[s] = clusters.seq_offsets()[s * 16]`)
    /// when `clusters.len() > 65_536` (`2 MiB` L2 cache), or `&[]` for smaller vaults (`INV-SORT-CLUSTER-STRIDE-GALLOP-15`).
    #[inline]
    pub fn cluster_stride_first_seq<'a>(&'a self, clusters: ClusterDirView<'_>) -> &'a [u32] {
        // Only build the 16-cluster stride table when ClusterDir exceeds 65,536 clusters (2 MiB L2 cache).
        if clusters.len() <= 65_536 {
            return &[];
        }
        self.cluster_stride_first_seq.get_or_init(|| {
            use rayon::prelude::*;
            let seq_offsets = clusters.seq_offsets();
            let stride_len = clusters.len().div_ceil(CLUSTER_STRIDE_STEP);
            if stride_len >= 65_536 {
                (0..stride_len)
                    .into_par_iter()
                    .map(|s| seq_offsets[s * CLUSTER_STRIDE_STEP])
                    .collect::<Vec<_>>()
                    .into_boxed_slice()
            } else {
                let mut v = Vec::with_capacity(stride_len);
                let mut idx = 0usize;
                while idx < clusters.len() {
                    v.push(seq_offsets[idx]);
                    idx += CLUSTER_STRIDE_STEP;
                }
                v.into_boxed_slice()
            }
        })
    }

    /// Returns the cached 16-cluster stride table if already initialized, or `&[]` without
    /// triggering cold `OnceLock` initialization (`INV-SORT-CLUSTER-STRIDE-GALLOP-15`).
    #[inline]
    pub fn cached_cluster_stride_first_seq(&self) -> &[u32] {
        self.cluster_stride_first_seq.get().map_or(&[], Box::as_ref)
    }

    /// Returns the 16-cluster stride index for Range A candidate galloping (`INV-ENVDB-SPARSE-CLUSTER-SCAN-3`):
    /// - If already initialized in `OnceLock`, returns the cached slice in $O(1)$.
    /// - Otherwise, returns `&[]` so `advance_cluster_gallop` gallops directly over the
    ///   `mmap`'d `clusters.seq_offsets()[s * CLUSTER_STRIDE_STEP]` slice without allocating
    ///   or scanning $N_{\text{clusters}}$ cold cache lines up-front.
    #[inline]
    pub fn cluster_stride_for_strategy<'a>(
        &'a self,
        _clusters: ClusterDirView<'_>,
        _strategy: RangeAClusterScanStrategy,
    ) -> &'a [u32] {
        self.cluster_stride_first_seq.get().map_or(&[], Box::as_ref)
    }

    /// Explicitly verifies all section CRC32C checksums across the pinned index and optional `.pdom` sidecar.
    pub fn verify_checksums(&self) -> anyhow::Result<()> {
        let view = PinnedIndexView::parse_and_validate(
            self.storage.index_bytes(),
            IntegrityPolicy::VerifyAllCrc32c,
        )?;
        if let Some(dom_bytes) = self.storage.dom_sidecar_bytes()
            && !dom_bytes.is_empty()
        {
            let _dom = DomainSidecarView::parse_and_validate(
                dom_bytes,
                view.header(),
                IntegrityPolicy::VerifyAllCrc32c,
            )?;
        }
        Ok(())
    }

    /// Returns a zero-copy [`DomainSidecarView`] over the companion `.pdom` sidecar if present.
    #[inline]
    #[must_use]
    pub fn domain_sidecar(&self) -> Option<DomainSidecarView<'_>> {
        let dom_bytes = self.storage.dom_sidecar_bytes()?;
        if dom_bytes.is_empty() {
            return None;
        }
        DomainSidecarView::parse_and_validate(
            dom_bytes,
            self.header(),
            IntegrityPolicy::HeaderOnlyFastOpen,
        )
        .ok()
    }

    /// Returns the cached precomputed `Arc<RoaringBitmap>` for `tier` from the companion `.pdom` sidecar in $O(1)$ (`INV-P2-PFAM-TIERS`).
    #[inline]
    #[must_use]
    pub fn pfam_tier_bitmap(&self, tier: PfamTier) -> Option<Arc<RoaringBitmap>> {
        let dom = self.domain_sidecar()?;
        let slot_idx = match tier {
            PfamTier::Seed => 0,
            PfamTier::Full => 1,
        };
        Some(Arc::clone(
            self.dom_tier_bitmaps[slot_idx].get_or_init(|| Arc::new(dom.tier_bitmap(tier))),
        ))
    }

    /// Filters `candidates` against `tiers` using zero-copy [`pvault_core::roaring_view::RoaringView`]
    /// without deserializing or warming `dom_tier_bitmaps`.
    #[inline]
    #[must_use]
    pub fn filter_pfam_tiers_by_view(
        &self,
        tiers: &[PfamTier],
        candidates: &RoaringBitmap,
        negate: bool,
    ) -> Option<RoaringBitmap> {
        let dom = self.domain_sidecar()?;
        let views: Vec<_> = tiers
            .iter()
            .filter_map(|&t| dom.tier_bitmap_view(t))
            .collect();
        Some(if negate {
            crate::metadata::index::filter_bitmap_excluding_all_views(candidates, &views)
        } else {
            crate::metadata::index::filter_bitmap_by_any_view(candidates, &views)
        })
    }

    #[inline]
    pub const fn storage(&self) -> &S {
        &self.storage
    }

    #[inline]
    pub const fn metadata(&self) -> &MetadataIndex {
        &self.metadata
    }

    /// Attaches a companion [`crate::taxonomy::TaxPvtaxView`] side-table to this reader's [`MetadataIndex`] (`RM-89`).
    #[inline]
    pub fn set_taxonomy(&mut self, pvtax: Arc<crate::taxonomy::TaxPvtaxView>) {
        self.metadata.set_taxonomy(pvtax);
    }

    /// Builder-style attachment for a companion [`crate::taxonomy::TaxPvtaxView`] side-table (`RM-89`).
    #[inline]
    #[must_use]
    pub fn with_taxonomy(mut self, pvtax: Arc<crate::taxonomy::TaxPvtaxView>) -> Self {
        self.metadata.set_taxonomy(pvtax);
        self
    }

    /// Builder-style detachment of any auto-discovered [`crate::taxonomy::TaxPvtaxView`] side-table.
    #[inline]
    #[must_use]
    pub fn without_taxonomy(mut self) -> Self {
        self.metadata.clear_taxonomy();
        self
    }

    #[inline]
    pub const fn decode_luts(&self) -> &StaticDecodeLutTables {
        &self.decode_luts
    }

    /// Returns a zero-copy reference to the validated 32 KiB [`RawHeader`] (Section 0) in $O(1)$ time
    /// without re-parsing section descriptors or `SoaBiophysView` columns.
    #[inline]
    #[must_use]
    pub fn header(&self) -> &RawHeader {
        bytemuck::from_bytes(&self.storage.index_bytes()[..core::mem::size_of::<RawHeader>()])
    }

    /// Returns a zero-copy `PinnedIndexView` over the pinned index bytes (`O(1)`, zero allocation).
    #[inline]
    pub fn index_view(&self) -> PinnedIndexView<'_> {
        PinnedIndexView::from_validated(self.storage.index_bytes())
    }

    /// Returns the zero-copy [`ProvenanceView`] decoded from Section 0 (`31,744..32,768`),
    /// or `None` if the vault is unstamped (`magic == [0u8; 8]`).
    #[inline]
    #[must_use]
    pub fn provenance_view(&self) -> Option<ProvenanceView<'_>> {
        self.index_view().provenance_view()
    }

    /// Returns the embedded [`DatasetProvenance`] from Section 0 if present, or [`DatasetProvenance::default`].
    #[must_use]
    pub fn provenance(&self) -> DatasetProvenance {
        self.provenance_view().map_or_else(
            DatasetProvenance::default,
            ProvenanceView::to_owned_provenance,
        )
    }

    /// O(1) zero-allocation lookup `SeqId -> RawSeqEntry`.
    #[inline]
    pub fn seq_entry(&self, seq_id: SeqId) -> Option<RawSeqEntry> {
        self.index_view().seq_entry(seq_id)
    }

    /// O(1) zero-allocation lookup `ClusterId -> RawClusterMeta`.
    #[inline]
    pub fn cluster_meta(&self, cluster_id: ClusterId) -> Option<RawClusterMeta> {
        self.index_view().cluster_meta(cluster_id)
    }

    /// Returns the validated [`VaultEntityKind`] (`FullLengthProtein` vs `DomainSlice`) from Section 0 `RawHeader` in $O(1)$.
    #[inline]
    #[must_use]
    pub fn entity_kind(&self) -> VaultEntityKind {
        self.index_view().entity_kind()
    }

    /// Returns `true` iff this vault's Section 0 header carries [`crate::format::VAULT_FLAG_CURATED_SIGNAL_PEPTIDE`],
    /// meaning Section 6 `has_signal_peptide` bits reflect curated `UniProt` Swiss-Prot `FT SIGNAL`
    /// annotations (`INV-SP-CURATED-HYDRATION-PARITY`).
    #[inline]
    #[must_use]
    pub fn has_curated_signal_peptide(&self) -> bool {
        (self.header().flags & crate::format::VAULT_FLAG_CURATED_SIGNAL_PEPTIDE) != 0
    }

    /// Returns the zero-copy planar `SoaBiophysView` from Section 6 (`BiophysIndex`).
    #[inline]
    pub fn soa_biophys(&self) -> Option<SoaBiophysView<'_>> {
        self.index_view().soa_biophys()
    }

    /// Returns the [`SequenceTermini`] (`has_intact_n_term`, `has_intact_c_term`) for `seq_id` from
    /// Section 6 `PVSOA21` bit-planes in $O(1)$ (`SequenceTermini::NONE` if out of bounds or `soa` absent).
    #[inline]
    #[must_use]
    pub fn seq_termini_at(&self, seq_id: SeqId) -> SequenceTermini {
        self.soa_biophys().map_or(SequenceTermini::NONE, |soa| {
            soa.seq_termini(seq_id.get() as usize)
        })
    }

    /// Returns `true` in $O(1)$ iff `seq_id` has `has_intact_n_term == true` in Section 6 `PVSOA21`.
    #[inline]
    #[must_use]
    pub fn has_intact_n_term_at(&self, seq_id: SeqId) -> bool {
        self.seq_termini_at(seq_id).has_intact_n_term()
    }

    /// Returns `true` in $O(1)$ iff `seq_id` has `has_intact_c_term == true` in Section 6 `PVSOA21`.
    #[inline]
    #[must_use]
    pub fn has_intact_c_term_at(&self, seq_id: SeqId) -> bool {
        self.seq_termini_at(seq_id).has_intact_c_term()
    }

    /// Returns the [`SequenceTermini`] of the centroid (`first_seq_id`) of `cluster_id` in $O(1)$.
    #[inline]
    #[must_use]
    pub fn cluster_centroid_termini(&self, cluster_id: ClusterId) -> SequenceTermini {
        self.index_view()
            .cluster_seq_id_range(cluster_id)
            .next()
            .and_then(SeqId::new)
            .map_or(SequenceTermini::NONE, |sid| self.seq_termini_at(sid))
    }

    /// Counts `(intact_n_term_count, intact_c_term_count)` across all members of `cluster_id` in $O(1 + \lceil M / 64 \rceil)$
    /// via `u64::count_ones` over Section 6 `PVSOA21` bit-planes (`0` cold `.pvpack` I/O).
    #[inline]
    #[must_use]
    pub fn count_intact_termini_in_cluster(&self, cluster_id: ClusterId) -> (u32, u32) {
        let Some(meta) = self.cluster_meta(cluster_id) else {
            return (0, 0);
        };
        let Some(soa) = self.soa_biophys() else {
            return (0, 0);
        };
        let range = meta.seq_id_range();
        let usize_range = (range.start as usize)..(range.end as usize);
        (
            soa.count_intact_n_in_range(usize_range.clone()),
            soa.count_intact_c_in_range(usize_range),
        )
    }

    /// Reconstructs `RawSeqBiophys` for `seq_id` from the planar `SoaBiophysView` in $O(1)$.
    #[inline]
    pub fn seq_biophys_at(&self, seq_id: SeqId) -> Option<RawSeqBiophys> {
        self.index_view().seq_biophys_at(seq_id.get() as usize)
    }

    /// Reconstructs `ClusterBiophysZone` for `cluster_id` from the planar `SoaBiophysView` in $O(1)$.
    #[inline]
    #[must_use]
    pub fn cluster_biophys_zone_at(&self, cluster_id: ClusterId) -> Option<ClusterBiophysZone> {
        self.index_view().cluster_biophys_zone(cluster_id)
    }

    /// Resolves a family name or stem (e.g. `"PF00001"`, `"PF00001.25"`, or a centroid accession in
    /// `IdentityClusterCentroid` mode) to its `FamilyId` in $O(\log N)$ time.
    #[must_use]
    pub fn resolve_family_name(&self, name: &str) -> Option<FamilyId> {
        match self.metadata.family_mapping_mode() {
            FamilyMappingMode::IdentityClusterCentroid => {
                let seq_id = self.metadata.lookup_accession(name).or_else(|| {
                    let prefix = format!("{name}.");
                    self.metadata
                        .scan_accession_prefix(&prefix, NonZeroU32::MIN)
                        .first()
                        .map(|(sid, _)| *sid)
                })?;
                let cid = self.index_view().cluster_id_for_seq(seq_id)?;
                FamilyId::new(cid.get())
            }
            FamilyMappingMode::ExplicitFamilyNames | FamilyMappingMode::GeneralDisjointBitmaps => {
                self.metadata.resolve_family_name(name)
            }
        }
    }

    /// Returns the `RoaringBitmap` of `SeqId`s belonging to `family_id`, synthesizing the contiguous
    /// cluster member range `[first_seq_id..first_seq_id + member_count)` in $O(1)$ time when
    /// `family_dir` is elided (`IdentityClusterCentroid` and `ExplicitFamilyNames` modes).
    #[must_use]
    pub fn bitmap_for_family(&self, family_id: FamilyId) -> Option<RoaringBitmap> {
        match self.metadata.family_mapping_mode() {
            FamilyMappingMode::IdentityClusterCentroid | FamilyMappingMode::ExplicitFamilyNames => {
                let cid = ClusterId::new(family_id.get())?;
                let meta = self.cluster_meta(cid)?;
                let range = meta.seq_id_range();
                let mut bm = RoaringBitmap::new();
                crate::metadata::insert_range_non_run(&mut bm, range.start, range.end);
                Some(bm)
            }
            FamilyMappingMode::GeneralDisjointBitmaps => self.metadata.bitmap_for_family(family_id),
        }
    }

    /// Returns a shared `Arc<RoaringBitmap>` of `SeqId`s belonging to `family_id`, avoiding deep
    /// container clones on cache hits in `GeneralDisjointBitmaps` mode.
    #[must_use]
    pub fn bitmap_for_family_arc(
        &self,
        family_id: FamilyId,
    ) -> Option<std::sync::Arc<RoaringBitmap>> {
        match self.metadata.family_mapping_mode() {
            FamilyMappingMode::IdentityClusterCentroid | FamilyMappingMode::ExplicitFamilyNames => {
                self.bitmap_for_family(family_id).map(std::sync::Arc::new)
            }
            FamilyMappingMode::GeneralDisjointBitmaps => {
                self.metadata.bitmap_for_family_arc(family_id)
            }
        }
    }

    /// Resolves `(FamilyId, family_name)` for `cluster_id` in $O(1)$ time, including synthetic
    /// centroid-accession mappings on `IdentityClusterCentroid` vaults (strictly for internal DSL
    /// `WHERE family = ...` evaluation). User-facing DTOs MUST call [`Self::explicit_family_for_cluster`]
    /// (`INV-FAMILY-NAME-EXPLICIT-ONLY-1`).
    #[must_use]
    pub fn family_for_cluster(&self, cluster_id: ClusterId) -> Option<(FamilyId, Cow<'_, str>)> {
        let meta = self.cluster_meta(cluster_id)?;
        match self.metadata.family_mapping_mode() {
            FamilyMappingMode::IdentityClusterCentroid => {
                let fid = FamilyId::new(cluster_id.get())?;
                let centroid_seq_id = SeqId::new(meta.first_seq_id)?;
                let acc = self.metadata.get_accession(centroid_seq_id).ok()?;
                (!acc.is_empty()).then_some((fid, Cow::Owned(acc)))
            }
            FamilyMappingMode::ExplicitFamilyNames => {
                let fid = FamilyId::new(cluster_id.get())?;
                let name = self.metadata.family_name(fid)?;
                (!name.is_empty()).then_some((fid, Cow::Borrowed(name)))
            }
            FamilyMappingMode::GeneralDisjointBitmaps => {
                if self.metadata.family_count() == 0 {
                    return None;
                }
                if let Some(cand) = FamilyId::new(cluster_id.get())
                    && self
                        .metadata
                        .bitmap_for_family_arc(cand)
                        .is_some_and(|bm| bm.contains(meta.first_seq_id))
                    && let Some(name) = self.metadata.family_name(cand)
                {
                    return Some((cand, Cow::Borrowed(name)));
                }

                let table = self.cluster_to_family.get_or_init(|| {
                    let view = self.index_view();
                    let num_clusters = view.num_clusters();
                    let mut map = vec![None; num_clusters].into_boxed_slice();
                    for rank_idx in 0..self.metadata.family_dir_count() {
                        if let Some((fid, bm)) = self.metadata.bitmap_for_family_rank(rank_idx)
                            && let Some(first_raw) = bm.min()
                            && let Some(seq_id) = SeqId::new(first_raw)
                            && let Some(cid) = view.cluster_id_for_seq(seq_id)
                            && let Some(slot) = map.get_mut(cid.get() as usize)
                        {
                            *slot = Some(fid);
                        }
                    }
                    map
                });

                let fid = (*table.get(cluster_id.get() as usize)?)?;
                let name = self.metadata.family_name(fid)?;
                Some((fid, Cow::Borrowed(name)))
            }
        }
    }

    /// Resolves explicit family metadata `(FamilyId, family_name)` for user-facing DTOs in $O(1)$
    /// time (`INV-FAMILY-NAME-EXPLICIT-ONLY-1`).
    ///
    /// Returns `None` on [`FamilyMappingMode::IdentityClusterCentroid`] vaults (`sprot2503`,
    /// `uniref30_2601`) so individual cluster centroid accessions are never overloaded into
    /// `family_name` / `family_id`.
    #[inline]
    #[must_use]
    pub fn explicit_family_for_cluster(
        &self,
        cluster_id: ClusterId,
    ) -> Option<(FamilyId, Cow<'_, str>)> {
        match self.metadata.family_mapping_mode() {
            FamilyMappingMode::IdentityClusterCentroid => None,
            FamilyMappingMode::ExplicitFamilyNames | FamilyMappingMode::GeneralDisjointBitmaps => {
                self.family_for_cluster(cluster_id)
            }
        }
    }

    /// Resolves a [`ClusterSelector`] (`ById` or `ByFamily`) to a validated `ClusterId`.
    pub fn resolve_cluster(&self, selector: ClusterSelector<'_>) -> anyhow::Result<ClusterId> {
        match selector {
            ClusterSelector::ById(cid) => {
                if self.cluster_meta(cid).is_none() {
                    anyhow::bail!("ClusterId {} out of bounds", cid.get());
                }
                Ok(cid)
            }
            ClusterSelector::ByFamily(family_name) => {
                let fam_id = self
                    .resolve_family_name(family_name)
                    .ok_or_else(|| anyhow::anyhow!("Unknown family accession '{family_name}'"))?;
                match self.metadata.family_mapping_mode() {
                    FamilyMappingMode::IdentityClusterCentroid
                    | FamilyMappingMode::ExplicitFamilyNames => {
                        let cid = ClusterId::new(fam_id.get()).ok_or_else(|| {
                            anyhow::anyhow!("Invalid ClusterId for family '{family_name}'")
                        })?;
                        if self.cluster_meta(cid).is_none() {
                            anyhow::bail!("ClusterId {} out of bounds", cid.get());
                        }
                        Ok(cid)
                    }
                    FamilyMappingMode::GeneralDisjointBitmaps => {
                        let bm = self.metadata.bitmap_for_family_arc(fam_id).ok_or_else(|| {
                            anyhow::anyhow!("Empty family bitmap for '{family_name}'")
                        })?;
                        let first_raw = bm.min().ok_or_else(|| {
                            anyhow::anyhow!("No sequences in family '{family_name}'")
                        })?;
                        let first_seq_id = SeqId::new(first_raw)
                            .ok_or_else(|| anyhow::anyhow!("Invalid SeqId {first_raw}"))?;
                        self.index_view()
                            .cluster_id_for_seq(first_seq_id)
                            .ok_or_else(|| {
                                anyhow::anyhow!(
                                    "Failed to resolve cluster for family '{family_name}'"
                                )
                            })
                    }
                }
            }
        }
    }

    /// Hybrid Metadata Filter:
    /// Evaluates a combination of optional `TaxId`, `FamilyId`, and `LengthBucket` filters using
    /// `RoaringBitmap` intersections in $O(1)$ index memory.
    pub fn filter_metadata(
        &self,
        tax_id: Option<TaxId>,
        family_id: Option<FamilyId>,
        length_bucket: Option<LengthBucket>,
    ) -> RoaringBitmap {
        let view = self.index_view();
        let total_seqs = u32::try_from(view.header().num_seqs).unwrap_or(u32::MAX);
        let mut current: Option<RoaringBitmap> = None;

        let mut intersect = |bm: &RoaringBitmap| {
            if let Some(ref mut acc) = current {
                *acc &= bm;
            } else {
                current = Some(bm.clone());
            }
        };

        if let Some(t) = tax_id {
            if let Some(bm) = self.metadata.bitmap_for_tax_arc(t) {
                intersect(&bm);
            } else {
                return RoaringBitmap::new();
            }
        }

        if let Some(f) = family_id {
            if let Some(bm) = self.bitmap_for_family(f) {
                intersect(&bm);
            } else {
                return RoaringBitmap::new();
            }
        }

        if let Some(lb) = length_bucket {
            intersect(self.metadata.bitmap_for_length_bucket(lb));
        }

        current.unwrap_or_else(|| {
            let mut all = RoaringBitmap::new();
            crate::metadata::insert_range_non_run(&mut all, 0, total_seqs);
            all
        })
    }
}

/// Discovers sibling `.pvault` containers in `vault_path`'s parent directory that carry an
/// attached `.pdom` domain sidecar (`INV-AUDIT-CROSS-VAULT-PDOM-6`, `INV-PVAULT-DEPLOY-3`).
///
/// Returns an empty `Vec` if `primary_reader` already carries its own `.pdom` sidecar, skips
/// `vault_path` itself (by canonical path identity), and strictly ignores hidden/staging dotfiles
/// (`name.starts_with('.')`, such as `.tmp_pfam_a.pvault` staged during atomic PVC swaps).
#[must_use]
pub fn discover_sibling_domain_vaults(
    vault_path: &std::path::Path,
    primary_reader: &Arc<VaultReader<crate::backend::LocalMmapStorage>>,
) -> Vec<Arc<VaultReader<crate::backend::LocalMmapStorage>>> {
    if primary_reader.domain_sidecar().is_some() {
        return Vec::new();
    }
    let parent_dir = vault_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| std::path::Path::new("."));
    let canonical_self = std::fs::canonicalize(vault_path).ok();
    let candidate_paths = collect_sibling_domain_candidate_paths(parent_dir);
    let mut out = Vec::new();
    for cand in candidate_paths {
        if let (Some(self_canon), Ok(cand_canon)) = (&canonical_self, std::fs::canonicalize(&cand))
            && self_canon == &cand_canon
        {
            continue;
        }
        if let Ok(reader) =
            crate::backend::LocalMmapStorage::open(&cand).and_then(VaultReader::open)
            && reader.domain_sidecar().is_some()
        {
            out.push(Arc::new(reader));
        }
    }
    out
}

fn collect_sibling_domain_candidate_paths(parent_dir: &std::path::Path) -> Vec<std::path::PathBuf> {
    let mut candidate_paths = Vec::new();
    let pfam_path = parent_dir.join("pfam_a.pvault");
    if pfam_path.is_file() && crate::format::dom_sidecar_companion_path(&pfam_path).is_file() {
        candidate_paths.push(pfam_path);
    }
    if let Ok(entries) = std::fs::read_dir(parent_dir) {
        let mut sibling_paths: Vec<std::path::PathBuf> = entries
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| is_non_hidden_domain_pvault_file(p))
            .collect();
        sibling_paths.sort();
        for p in sibling_paths {
            if !candidate_paths.contains(&p) {
                candidate_paths.push(p);
            }
        }
    }
    candidate_paths
}

fn is_non_hidden_domain_pvault_file(p: &std::path::Path) -> bool {
    p.file_name()
        .and_then(|s| s.to_str())
        .is_some_and(|name| !name.starts_with('.'))
        && p.extension()
            .and_then(|s| s.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("pvault"))
        && p.is_file()
        && crate::format::dom_sidecar_companion_path(p).is_file()
}

#[cfg(test)]
mod sibling_domain_discovery_tests {
    use super::collect_sibling_domain_candidate_paths;

    #[test]
    fn collect_sibling_domain_candidate_paths_ignores_tmp_and_hidden_dotfiles() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let dir = tmp.path();

        // Staged atomic-swap dotfiles (.tmp_pfam_a.pvault + .tmp_pfam_a.pdom) must NEVER be selected
        std::fs::write(dir.join(".tmp_pfam_a.pvault"), b"staging").expect("write .tmp pvault");
        std::fs::write(dir.join(".tmp_pfam_a.pdom"), b"staging").expect("write .tmp pdom");
        std::fs::write(dir.join(".hidden_dom.pvault"), b"hidden").expect("write hidden pvault");
        std::fs::write(dir.join(".hidden_dom.pdom"), b"hidden").expect("write hidden pdom");

        // Non-hidden companion with .pdom is selected cleanly in deterministic order
        std::fs::write(dir.join("pfam_a.pvault"), b"stub").expect("write pfam pvault");
        std::fs::write(dir.join("pfam_a.pdom"), b"stub").expect("write pfam pdom");
        std::fs::write(dir.join("custom_dom.pvault"), b"stub").expect("write custom pvault");
        std::fs::write(dir.join("custom_dom.pdom"), b"stub").expect("write custom pdom");

        let found = collect_sibling_domain_candidate_paths(dir);
        assert_eq!(
            found,
            vec![dir.join("pfam_a.pvault"), dir.join("custom_dom.pvault")]
        );
    }
}
