//! Zero-Copy Storage Reader & Cluster Delta Reconstruction Engine (`pvault_storage::reader`).

use crate::backend::{ScopedSequentialGuard, VaultStorage};
use crate::format::{DomainSidecarView, IntegrityPolicy, PinnedIndexView};
use crate::metadata::{FamilyMappingMode, MetadataIndex};
use pvault_codec::delta_codec::{
    DeltaDecodeContext, MemberMotifDecodeOutcome, decode_record_to_a3m_with_lut_into,
    decode_record_to_aa_composition_with_lut,
    decode_record_to_sequence_or_preserve_span_with_lut_into,
    decode_record_to_sequence_with_lut_into,
    decode_record_to_transitive_query_a3m_sliced_with_lut_into,
    decode_record_to_transitive_query_a3m_with_lut_into,
};
use pvault_codec::tables::StaticDecodeLutTables;
use pvault_core::biophysics::{
    AaComposition, CompiledBiophysPredicate, SoaBiophysView, eval_u16_range_mask64,
    eval_u16_range_mask64_exact,
};
use pvault_core::delta::{transcode_to_a3m, transcode_to_a3m_into};
use pvault_core::packed::{packed_5bit_byte_len, unpack_residues_5bit_into};
use pvault_core::search::align_query_to_centroid;
use pvault_core::types::{
    BiophysColumnMask, ByteExtent, ClusterId, ClusterMemberRole, ColumnWindow, DatasetProvenance,
    EntropyBin, FamilyId, LengthBucket, PfamTier, ProvenanceView, RawClusterBiophysZone,
    RawClusterMeta, RawSeqBiophys, RawSeqEntry, Residue, SeqId, SequenceDelta, TaxId, ZoneMatch,
};
use rayon::prelude::*;
use roaring::{MultiOps, RoaringBitmap};
use std::borrow::Cow;
use std::num::NonZeroU32;
use std::sync::{Arc, OnceLock};

/// Closed selector addressing a cluster either by its 0-based `ClusterId` or its family accession.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ClusterSelector<'a> {
    ById(ClusterId),
    ByFamily(&'a str),
}

/// Packed 6-bit planner flags configuring a fused two-level [`SoaBiophysView`] + `SeqDir` scan.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct SoaScanFlags(u8);

impl SoaScanFlags {
    /// `cluster_pred` must be evaluated on Range A multi-member clusters.
    pub const HAS_CLUSTER_PRED: Self = Self(1 << 0);
    /// `seq_pred` must be evaluated on sequences.
    pub const HAS_SEQ_PRED: Self = Self(1 << 1);
    /// `seq_pred` requires reading `member_deltas` (`pct_id`, `cov`, or `is_centroid`).
    pub const NEEDS_MEMBER_DELTAS: Self = Self(1 << 2);
    /// The conjunction restricts strictly to cluster centroids (`is_centroid = true`).
    pub const ONLY_CENTROIDS: Self = Self(1 << 3);
    /// Range B singletons (`multi_member_seq_end..num_seqs`) can possibly satisfy the query.
    pub const INCLUDE_SINGLETONS: Self = Self(1 << 4);
    /// Range B singletons require per-sequence `cluster_pred` / `seq_pred` evaluation (`centroid_len` / `seq_len`).
    pub const SINGLETON_NEEDS_PRED: Self = Self(1 << 5);

    #[inline]
    #[must_use]
    pub const fn empty() -> Self {
        Self(0)
    }

    #[inline]
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[inline]
    #[must_use]
    pub const fn with_flag_if(self, flag: Self, cond: bool) -> Self {
        if cond { Self(self.0 | flag.0) } else { self }
    }

    #[inline]
    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }
}

/// Configuration for two-level [`SoaBiophysView`] + cluster zone-map + `SeqDir` scans (`INV-P2-SOA-SIMD`).
#[derive(Copy, Clone, Debug)]
pub struct SoaBiophysScanConfig<'a> {
    /// Compiled quantized biophysical predicates evaluated via planar `SoaBiophysView`.
    pub compiled_biophys: &'a [CompiledBiophysPredicate],
    /// Optional fused positive `[min_len, max_len]` sequence length bounds (`INV-SOA-LEN-FUSION`).
    pub seq_len_bounds: Option<(u16, u16)>,
    /// Packed planner flags (`SoaScanFlags`, 1 byte).
    pub flags: SoaScanFlags,
}

impl SoaBiophysScanConfig<'_> {
    #[inline]
    #[must_use]
    pub const fn has_cluster_pred(&self) -> bool {
        self.flags.contains(SoaScanFlags::HAS_CLUSTER_PRED)
    }

    #[inline]
    #[must_use]
    pub const fn has_seq_pred(&self) -> bool {
        self.flags.contains(SoaScanFlags::HAS_SEQ_PRED)
    }

    #[inline]
    #[must_use]
    pub const fn needs_member_deltas(&self) -> bool {
        self.flags.contains(SoaScanFlags::NEEDS_MEMBER_DELTAS)
    }

    #[inline]
    #[must_use]
    pub const fn only_centroids(&self) -> bool {
        self.flags.contains(SoaScanFlags::ONLY_CENTROIDS)
    }

    #[inline]
    #[must_use]
    pub const fn include_singletons(&self) -> bool {
        self.flags.contains(SoaScanFlags::INCLUDE_SINGLETONS)
    }

    #[inline]
    #[must_use]
    pub const fn singleton_needs_pred(&self) -> bool {
        self.flags.contains(SoaScanFlags::SINGLETON_NEEDS_PRED)
    }

    #[inline]
    #[must_use]
    pub const fn matches_seq_len(&self, seq_len: u16) -> bool {
        match self.seq_len_bounds {
            Some((lo, hi)) => seq_len >= lo && seq_len <= hi,
            None => true,
        }
    }
}

/// Unpacked 1D centroid profile from Section 3 (`CentroidArena`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CentroidProfile {
    pub residues: Vec<Residue>,
    pub entropy_bins: Vec<EntropyBin>,
}

/// Reconstructed `.a3m` Multiple Sequence Alignment row for a cluster member.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AlignedA3mRow {
    pub seq_id: SeqId,
    pub a3m_ascii: Vec<u8>,
}

impl AlignedA3mRow {
    #[inline]
    #[must_use]
    pub fn as_str(&self) -> &str {
        std::str::from_utf8(&self.a3m_ascii).unwrap_or("")
    }
}

/// Borrowed cluster and query alignment context for zero-intermediate-allocation transitive `.a3m` projection.
#[derive(Copy, Clone, Debug)]
pub struct TransitiveQueryContext<'a> {
    pub meta: &'a RawClusterMeta,
    pub profile: &'a CentroidProfile,
    pub query: &'a [Residue],
    pub q_to_c: &'a SequenceDelta,
    pub block_bytes: &'a [u8],
}

/// High-density query & decode engine generic over any `VaultStorage` (`LocalMmapStorage` or `ObjectStoreCachedStorage`).
pub struct VaultReader<S: VaultStorage> {
    storage: S,
    metadata: MetadataIndex,
    decode_luts: Box<StaticDecodeLutTables>,
    cluster_to_family: OnceLock<Box<[Option<FamilyId>]>>,
    cluster_stride_first_seq: OnceLock<Box<[u32]>>,
    dom_tier_bitmaps: [OnceLock<Arc<RoaringBitmap>>; 3],
}

/// Stride step (`16` clusters = `384 B` of `RawClusterMeta`) for the L3-resident `first_seq_id` stride index.
pub const CLUSTER_STRIDE_STEP: usize = 16;

impl<S: VaultStorage> VaultReader<S> {
    /// Initializes a `VaultReader` over `storage`, validating the pinned index header and Section 4
    /// `MetadataIndex` header spans in $O(1)$ time and building the L2-resident
    /// 12-bit rANS decode LUTs.
    pub fn open(storage: S) -> anyhow::Result<Self> {
        let view = PinnedIndexView::parse_and_validate(
            storage.index_bytes(),
            IntegrityPolicy::HeaderOnlyFastOpen,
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
            cluster_to_family: OnceLock::new(),
            cluster_stride_first_seq: OnceLock::new(),
            dom_tier_bitmaps: core::array::from_fn(|_| OnceLock::new()),
        })
    }

    /// Returns the lazily cached 16-cluster stride table (`stride_first_seq[s] = clusters[s * 16].first_seq_id`)
    /// when `clusters.len() > 65_536` (`2 MiB` L2 cache), or `&[]` for smaller vaults (`INV-SORT-CLUSTER-STRIDE-GALLOP-15`).
    #[inline]
    pub fn cluster_stride_first_seq<'a>(&'a self, clusters: &[RawClusterMeta]) -> &'a [u32] {
        // Only build the 16-cluster stride table when ClusterDir exceeds 65,536 clusters (2 MiB L2 cache).
        if clusters.len() <= 65_536 {
            return &[];
        }
        self.cluster_stride_first_seq.get_or_init(|| {
            let stride_len = clusters.len().div_ceil(CLUSTER_STRIDE_STEP);
            let mut v = Vec::with_capacity(stride_len);
            let mut idx = 0usize;
            while idx < clusters.len() {
                v.push(clusters[idx].first_seq_id);
                idx += CLUSTER_STRIDE_STEP;
            }
            v.into_boxed_slice()
        })
    }

    /// Returns the cached 16-cluster stride table if already initialized, or `&[]` without
    /// triggering cold `OnceLock` initialization (`INV-SORT-CLUSTER-STRIDE-GALLOP-15`).
    #[inline]
    pub fn cached_cluster_stride_first_seq(&self) -> &[u32] {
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
            self.index_view().header(),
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
            PfamTier::Rp15 => 1,
            PfamTier::Rp35 => 2,
        };
        Some(Arc::clone(
            self.dom_tier_bitmaps[slot_idx].get_or_init(|| Arc::new(dom.tier_bitmap(tier))),
        ))
    }

    #[inline]
    pub const fn storage(&self) -> &S {
        &self.storage
    }

    /// Acquires an RAII guard that promotes Section 3 `centroid_aa_arena` to `MADV_SEQUENTIAL`
    /// and restores `MADV_RANDOM` on drop (`INV-MADVISE-RAII-DROP-2`).
    #[inline]
    pub fn scoped_sequential_centroids(&self) -> ScopedSequentialGuard<'_> {
        ScopedSequentialGuard::centroids(&self.storage)
    }

    /// Acquires an RAII guard that promotes Section 3 `centroid_entropy_arena` to `MADV_SEQUENTIAL`
    /// and restores `MADV_RANDOM` on drop (`INV-MADVISE-RAII-DROP-2`).
    #[inline]
    pub fn scoped_sequential_centroid_entropy(&self) -> ScopedSequentialGuard<'_> {
        ScopedSequentialGuard::centroid_entropy(&self.storage)
    }

    /// Acquires an RAII guard that promotes Section 2 `member_deltas` to `MADV_SEQUENTIAL`
    /// and restores `MADV_RANDOM` on drop (`INV-MADVISE-RAII-DROP-2`).
    #[inline]
    pub fn scoped_sequential_member_deltas(&self) -> ScopedSequentialGuard<'_> {
        ScopedSequentialGuard::member_deltas(&self.storage)
    }

    /// Acquires an RAII guard that promotes the selected Section 7 `BiophysIndex` columns in `mask`
    /// to `MADV_SEQUENTIAL` and restores `MADV_RANDOM` on drop (`INV-MADVISE-BIOPHYS-MASK-4`).
    #[inline]
    pub fn scoped_sequential_biophys_columns(
        &self,
        mask: BiophysColumnMask,
    ) -> ScopedSequentialGuard<'_> {
        ScopedSequentialGuard::biophys_columns(&self.storage, mask)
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

    #[inline]
    pub const fn decode_luts(&self) -> &StaticDecodeLutTables {
        &self.decode_luts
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

    /// Returns the zero-copy planar `SoaBiophysView` from Section 6 (`BiophysIndex`).
    #[inline]
    pub fn soa_biophys(&self) -> Option<SoaBiophysView<'_>> {
        self.index_view().soa_biophys()
    }

    /// Reconstructs `RawSeqBiophys` for `seq_id` from the planar `SoaBiophysView` in $O(1)$.
    #[inline]
    pub fn seq_biophys_at(&self, seq_id: SeqId) -> Option<RawSeqBiophys> {
        self.index_view().seq_biophys_at(seq_id.get() as usize)
    }

    /// Returns the zero-copy `ClusterId -> RawClusterBiophysZone` table from Section 6 (`BiophysIndex`).
    #[inline]
    pub fn cluster_biophys_zones(&self) -> &[RawClusterBiophysZone] {
        self.index_view().cluster_biophys_zones()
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
                let mut bm = RoaringBitmap::new();
                bm.insert_range(meta.seq_id_range());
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

    /// Resolves `(FamilyId, family_name)` for `cluster_id` in $O(1)$ time.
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
            all.insert_range(0..total_seqs);
            all
        })
    }

    /// Counts the number of unique clusters containing at least one sequence from `seed_members`
    /// without allocating an intermediate `RoaringBitmap`.
    ///
    /// Exploits `RoaringBitmap::iter().advance_to(...)` container leapfrogging and an L1-cache
    /// exponential (galloping) cursor (`O(K_unique_clusters log(Δc))`), parallelizing across
    /// disjoint `ClusterDir` shards when both `seed_members` and `ClusterDir` are large.
    #[must_use]
    pub fn count_clusters_for_bitmap(&self, seed_members: &RoaringBitmap) -> u64 {
        if seed_members.is_empty() {
            return 0;
        }
        let view = self.index_view();
        let clusters = view.clusters();
        let multi_end = view.header().multi_member_seq_end;
        let num_seqs = view.header().num_seqs;
        let singleton_count = if multi_end < num_seqs
            && let (Ok(start), Ok(end)) = (u32::try_from(multi_end), u32::try_from(num_seqs))
        {
            seed_members.range_cardinality(start..end)
        } else {
            0
        };
        if clusters.is_empty() {
            return singleton_count;
        }
        let stride = self.cluster_stride_first_seq(clusters);
        if seed_members.len() >= PARALLEL_CANDIDATE_GALLOP_MIN_SEQS && clusters.len() >= 4_096 {
            let target_chunks = (rayon::current_num_threads() * 4).clamp(8, 64);
            let chunk_len = clusters
                .len()
                .div_ceil(target_chunks)
                .max(1_024)
                .next_multiple_of(CLUSTER_STRIDE_STEP);
            let multi_count: u64 = clusters
                .par_chunks(chunk_len)
                .enumerate()
                .map(|(chunk_idx, cluster_chunk)| {
                    let (Some(first_meta), Some(last_meta)) =
                        (cluster_chunk.first(), cluster_chunk.last())
                    else {
                        return 0u64;
                    };
                    let chunk_start_seq = first_meta.first_seq_id;
                    let chunk_end_seq =
                        u64::from(last_meta.first_seq_id) + u64::from(last_meta.member_count);
                    if !chunk_has_candidates(seed_members, chunk_start_seq, chunk_end_seq) {
                        return 0u64;
                    }
                    let base_c = chunk_idx * chunk_len;
                    let stride_start = base_c / CLUSTER_STRIDE_STEP;
                    let stride_end = (stride_start
                        + cluster_chunk.len().div_ceil(CLUSTER_STRIDE_STEP))
                    .min(stride.len());
                    let chunk_stride = stride.get(stride_start..stride_end).unwrap_or(&[]);
                    let mut count = 0u64;
                    let mut cur_rel_c = 0usize;
                    let mut iter = seed_members.iter();
                    iter.advance_to(chunk_start_seq);
                    let mut pending_seq = iter.next();
                    while let Some(raw_seq_id) = pending_seq {
                        if u64::from(raw_seq_id) >= chunk_end_seq {
                            break;
                        }
                        if let Some((_, meta)) = advance_cluster_gallop(
                            cluster_chunk,
                            chunk_stride,
                            &mut cur_rel_c,
                            raw_seq_id,
                        ) {
                            count += 1;
                            let next_seq =
                                u64::from(meta.first_seq_id) + u64::from(meta.member_count);
                            pending_seq =
                                advance_iter_past_cluster_from(&mut iter, raw_seq_id, next_seq);
                        } else {
                            break;
                        }
                    }
                    count
                })
                .sum();
            return multi_count + singleton_count;
        }

        let mut count = 0u64;
        let mut cur_c = 0usize;
        let mut iter = seed_members.iter();
        let mut pending_seq = iter.next();
        while let Some(raw_seq_id) = pending_seq {
            if u64::from(raw_seq_id) >= multi_end {
                break;
            }
            if let Some((_, meta)) =
                advance_cluster_gallop(clusters, stride, &mut cur_c, raw_seq_id)
            {
                count += 1;
                let next_seq = u64::from(meta.first_seq_id) + u64::from(meta.member_count);
                pending_seq = advance_iter_past_cluster_from(&mut iter, raw_seq_id, next_seq);
            } else {
                break;
            }
        }
        count + singleton_count
    }

    /// Visits each matched Range A multi-member cluster (`0..num_multi_clusters`) containing at least
    /// one sequence from `seed_members` in ascending `ClusterId` order, passing `(raw_cid, meta)` to `f`.
    ///
    /// Stops early if `f` returns `core::ops::ControlFlow::Break(())`.
    pub fn try_for_each_matched_multi_cluster<F>(&self, seed_members: &RoaringBitmap, mut f: F)
    where
        F: FnMut(u32, RawClusterMeta) -> core::ops::ControlFlow<()>,
    {
        if seed_members.is_empty() {
            return;
        }
        let view = self.index_view();
        let clusters = view.clusters();
        let multi_end = view.header().multi_member_seq_end;
        let stride = self.cluster_stride_first_seq(clusters);
        let mut cur_c = 0usize;
        let mut iter = seed_members.iter();
        let mut pending_seq = iter.next();
        while let Some(raw_seq_id) = pending_seq {
            if u64::from(raw_seq_id) >= multi_end {
                break;
            }
            if let Some((c, meta)) =
                advance_cluster_gallop(clusters, stride, &mut cur_c, raw_seq_id)
            {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "ClusterDir count is bounded by u32::MAX"
                )]
                let raw_cid = c as u32;
                if f(raw_cid, *meta).is_break() {
                    break;
                }
                let next_seq = u64::from(meta.first_seq_id) + u64::from(meta.member_count);
                pending_seq = advance_iter_past_cluster_from(&mut iter, raw_seq_id, next_seq);
            } else {
                break;
            }
        }
    }

    /// Resolves the set of unique `ClusterId`s (as a `RoaringBitmap` of 0-based cluster indices)
    /// containing at least one sequence from `seed_members`.
    ///
    /// Exploits `RoaringBitmap::iter().advance_to(...)` container leapfrogging and an L1-cache
    /// exponential (galloping) cursor (`O(K_unique_clusters log(Δc))`).
    #[must_use]
    pub fn clusters_for_bitmap(&self, seed_members: &RoaringBitmap) -> RoaringBitmap {
        if seed_members.is_empty() {
            return RoaringBitmap::new();
        }
        let view = self.index_view();
        let clusters = view.clusters();
        let multi_end = view.header().multi_member_seq_end;
        let num_multi = view.header().num_multi_clusters;
        let num_seqs = view.header().num_seqs;
        let stride = self.cluster_stride_first_seq(clusters);
        let mut cluster_bitmap = RoaringBitmap::new();
        let mut cur_c = 0usize;
        let mut iter = seed_members.iter();
        let mut pending_seq = iter.next();
        let mut run_start = 0u32;
        let mut run_end = 0u32;
        while let Some(raw_seq_id) = pending_seq {
            if u64::from(raw_seq_id) >= multi_end {
                break;
            }
            if let Some((c, meta)) =
                advance_cluster_gallop(clusters, stride, &mut cur_c, raw_seq_id)
            {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "ClusterDir count is bounded by u32::MAX"
                )]
                let cid = c as u32;
                extend_or_flush_run(
                    &mut cluster_bitmap,
                    &mut run_start,
                    &mut run_end,
                    cid,
                    cid.saturating_add(1),
                );
                let next_seq = u64::from(meta.first_seq_id) + u64::from(meta.member_count);
                pending_seq = advance_iter_past_cluster(&mut iter, next_seq);
            } else {
                break;
            }
        }
        if multi_end < num_seqs {
            let mut s_iter = seed_members.iter();
            if let Ok(start_u32) = u32::try_from(multi_end) {
                s_iter.advance_to(start_u32);
                for raw_seq_id in s_iter {
                    if u64::from(raw_seq_id) >= num_seqs {
                        break;
                    }
                    let Ok(cid) = u32::try_from(num_multi + (u64::from(raw_seq_id) - multi_end))
                    else {
                        break;
                    };
                    extend_or_flush_run(
                        &mut cluster_bitmap,
                        &mut run_start,
                        &mut run_end,
                        cid,
                        cid.saturating_add(1),
                    );
                }
            }
        }
        if run_start < run_end {
            cluster_bitmap.insert_range(run_start..run_end);
        }
        cluster_bitmap
    }

    /// Expands `seed_members` to the union of all complete cluster member ranges
    /// `[first_seq_id .. first_seq_id + member_count)` for every cluster represented in `seed_members`.
    ///
    /// Exploits `RoaringBitmap::iter().advance_to(...)` container leapfrogging and an
    /// L1-cache exponential (galloping) cursor (`O(K_unique_clusters log(Δc))`).
    #[must_use]
    pub fn expand_bitmap_to_clusters(&self, seed_members: &RoaringBitmap) -> RoaringBitmap {
        if seed_members.is_empty() {
            return RoaringBitmap::new();
        }
        let view = self.index_view();
        let clusters = view.clusters();
        let multi_end = view.header().multi_member_seq_end;
        let num_seqs = view.header().num_seqs;
        let stride = self.cluster_stride_first_seq(clusters);
        let mut expanded = RoaringBitmap::new();
        let mut cur_c = 0usize;
        let mut iter = seed_members.iter();
        let mut pending_seq = iter.next();
        let mut run_start = 0u32;
        let mut run_end = 0u32;
        while let Some(raw_seq_id) = pending_seq {
            if u64::from(raw_seq_id) >= multi_end {
                break;
            }
            if let Some((_, meta)) =
                advance_cluster_gallop(clusters, stride, &mut cur_c, raw_seq_id)
            {
                let range = meta.seq_id_range();
                extend_or_flush_run(
                    &mut expanded,
                    &mut run_start,
                    &mut run_end,
                    range.start,
                    range.end,
                );
                let next_seq = u64::from(meta.first_seq_id) + u64::from(meta.member_count);
                pending_seq = advance_iter_past_cluster(&mut iter, next_seq);
            } else {
                break;
            }
        }
        if multi_end < num_seqs
            && let Ok(start_u32) = u32::try_from(multi_end)
        {
            let mut s_iter = seed_members.iter();
            s_iter.advance_to(start_u32);
            for raw_seq_id in s_iter {
                if u64::from(raw_seq_id) >= num_seqs {
                    break;
                }
                extend_or_flush_run(
                    &mut expanded,
                    &mut run_start,
                    &mut run_end,
                    raw_seq_id,
                    raw_seq_id.saturating_add(1),
                );
            }
        }
        if run_start < run_end {
            expanded.insert_range(run_start..run_end);
        }
        expanded
    }

    /// Subtracts the complete member range `[first_seq_id .. first_seq_id + member_count)` of every
    /// cluster represented in `seed_members` from `target` in place (`RM-42` cluster-level `NOT`).
    ///
    /// Exploits `RoaringBitmap::iter().advance_to(...)` container leapfrogging, an
    /// L1-cache exponential (galloping) cursor (`O(K_unique_clusters log(Δc))`), coalesced
    /// `[run_start..run_end)` range insertion, and a single linear container-level batch
    /// subtraction (`*target -= excluded`).
    pub fn remove_clusters_containing(
        &self,
        target: &mut RoaringBitmap,
        seed_members: &RoaringBitmap,
    ) {
        if target.is_empty() || seed_members.is_empty() {
            return;
        }
        let view = self.index_view();
        let clusters = view.clusters();
        let multi_end = view.header().multi_member_seq_end;
        let num_seqs = view.header().num_seqs;
        let stride = self.cluster_stride_first_seq(clusters);
        let mut cur_c = 0usize;
        let mut iter = seed_members.iter();
        let mut excluded = RoaringBitmap::new();
        let mut run_start = 0u32;
        let mut run_end = 0u32;

        let mut pending_seq = iter.next();
        while let Some(raw_seq_id) = pending_seq {
            if u64::from(raw_seq_id) >= multi_end {
                break;
            }
            if let Some((_, meta)) =
                advance_cluster_gallop(clusters, stride, &mut cur_c, raw_seq_id)
            {
                let range = meta.seq_id_range();
                extend_or_flush_run(
                    &mut excluded,
                    &mut run_start,
                    &mut run_end,
                    range.start,
                    range.end,
                );
                let next_seq = u64::from(meta.first_seq_id) + u64::from(meta.member_count);
                pending_seq = advance_iter_past_cluster_from(&mut iter, raw_seq_id, next_seq);
            } else {
                break;
            }
        }
        if multi_end < num_seqs
            && let Ok(start_u32) = u32::try_from(multi_end)
        {
            let mut s_iter = seed_members.iter();
            s_iter.advance_to(start_u32);
            for raw_seq_id in s_iter {
                if u64::from(raw_seq_id) >= num_seqs {
                    break;
                }
                extend_or_flush_run(
                    &mut excluded,
                    &mut run_start,
                    &mut run_end,
                    raw_seq_id,
                    raw_seq_id.saturating_add(1),
                );
            }
        }
        if run_start < run_end {
            excluded.insert_range(run_start..run_end);
        }
        *target -= excluded;
    }

    /// Filters `base` by a cluster-level predicate `pred(cluster_id, cluster_meta)` in a single
    /// monotonic pass using `RoaringBitmap::iter().advance_to(...)` and an L1-cache galloping cursor
    /// (`O(K_active_clusters log(Δc))`).
    ///
    /// When `base` spans the full vault universe (`base.len() == num_seqs`), walks `ClusterDir`
    /// linearly with zero bitmap iteration or binary search, parallelizing across `rayon` shards
    /// when `clusters.len() >= 4_096`.
    pub fn filter_by_cluster_predicate<F>(&self, base: &RoaringBitmap, pred: F) -> RoaringBitmap
    where
        F: Fn(ClusterId, &RawClusterMeta) -> bool + Sync,
    {
        self.filter_by_cluster_predicate_opt(Some(base), pred)
    }

    /// Filters an optional candidate bitmap `base` (`None` = full vault universe) by a cluster-level
    /// predicate `pred(cluster_id, cluster_meta)`, coalescing contiguous `[run_start..run_end)`
    /// intervals across adjacent matching clusters (`INV-CLUSTER-RUN-COALESCE`) and merging parallel
    /// shards via balanced binary tree reduction (`INV-SHARD-TREE-REDUCE`).
    #[expect(
        clippy::cast_possible_truncation,
        reason = "64-bit host usize can represent all sequence and cluster indices"
    )]
    pub fn filter_by_cluster_predicate_opt<F>(
        &self,
        base: Option<&RoaringBitmap>,
        pred: F,
    ) -> RoaringBitmap
    where
        F: Fn(ClusterId, &RawClusterMeta) -> bool + Sync,
    {
        if base.is_some_and(RoaringBitmap::is_empty) {
            return RoaringBitmap::new();
        }
        let view = self.index_view();
        let clusters = view.clusters();
        let num_seqs = u64::from(self.metadata.num_seqs());
        if num_seqs == 0 {
            return RoaringBitmap::new();
        }
        let multi_end = view.header().multi_member_seq_end;
        let num_multi = view.header().num_multi_clusters as usize;
        let seq_lens = view.seq_dir().seq_lens();

        let Some(base_bm) = base.filter(|b| b.len() < num_seqs) else {
            let mut bm = if clusters.len() >= 4_096 {
                let target_chunks = (rayon::current_num_threads() * 4).clamp(8, 64);
                let chunk_len = clusters.len().div_ceil(target_chunks).max(1_024);
                clusters
                    .par_chunks(chunk_len)
                    .enumerate()
                    .map(|(chunk_idx, cluster_chunk)| {
                        filter_cluster_slice_full(cluster_chunk, chunk_idx * chunk_len, &pred)
                    })
                    .reduce(RoaringBitmap::new, merge_disjoint_roaring_pair)
            } else {
                filter_cluster_slice_full(clusters, 0, &pred)
            };
            if multi_end < num_seqs {
                bm = merge_disjoint_roaring_pair(
                    bm,
                    filter_singletons_cluster_full(
                        seq_lens,
                        multi_end as usize,
                        num_seqs as usize,
                        num_multi,
                        &pred,
                    ),
                );
            }
            return bm;
        };

        let stride = self.cluster_stride_first_seq(clusters);
        let mut matching =
            if base_bm.len() >= PARALLEL_CANDIDATE_GALLOP_MIN_SEQS && clusters.len() >= 4_096 {
                let target_chunks = (rayon::current_num_threads() * 4).clamp(8, 64);
                let chunk_len = clusters
                    .len()
                    .div_ceil(target_chunks)
                    .max(1_024)
                    .next_multiple_of(CLUSTER_STRIDE_STEP);
                clusters
                    .par_chunks(chunk_len)
                    .enumerate()
                    .map(|(chunk_idx, cluster_chunk)| {
                        let (Some(first_meta), Some(last_meta)) =
                            (cluster_chunk.first(), cluster_chunk.last())
                        else {
                            return RoaringBitmap::new();
                        };
                        let chunk_start_seq = first_meta.first_seq_id;
                        let chunk_end_seq =
                            u64::from(last_meta.first_seq_id) + u64::from(last_meta.member_count);
                        if !chunk_has_candidates(base_bm, chunk_start_seq, chunk_end_seq) {
                            return RoaringBitmap::new();
                        }
                        let base_c = chunk_idx * chunk_len;
                        let stride_start = base_c / CLUSTER_STRIDE_STEP;
                        let stride_end = (stride_start
                            + cluster_chunk.len().div_ceil(CLUSTER_STRIDE_STEP))
                        .min(stride.len());
                        let chunk_stride = stride.get(stride_start..stride_end).unwrap_or(&[]);
                        filter_cluster_slice_gallop(
                            cluster_chunk,
                            base_c,
                            chunk_stride,
                            base_bm,
                            chunk_start_seq,
                            chunk_end_seq,
                            &pred,
                        )
                    })
                    .reduce(RoaringBitmap::new, merge_disjoint_roaring_pair)
            } else {
                filter_cluster_slice_gallop(clusters, 0, stride, base_bm, 0, multi_end, &pred)
            };
        if multi_end < num_seqs {
            matching = merge_disjoint_roaring_pair(
                matching,
                filter_singletons_cluster_candidates(
                    seq_lens, base_bm, multi_end, num_seqs, num_multi, &pred,
                ),
            );
        }
        base_bm & &matching
    }

    /// Pipelined operator fusion (`INV-FUSED-CLUSTER-SEQ-SCAN`) combining a cluster-level Pass 1B
    /// predicate `cluster_pred(cluster_id, cluster_meta)` with a sequence-level Pass 2 `SeqDir`
    /// predicate `seq_pred(seq_id, raw_seq_entry)` in a single streaming pass without materializing
    /// an intermediate Pass 1B `RoaringBitmap`.
    pub fn filter_by_cluster_and_seq_predicate_opt<FC, FS>(
        &self,
        base: Option<&RoaringBitmap>,
        cluster_pred: FC,
        seq_pred: FS,
    ) -> RoaringBitmap
    where
        FC: Fn(ClusterId, &RawClusterMeta) -> bool + Sync,
        FS: Fn(SeqId, &RawSeqEntry) -> bool + Sync,
    {
        if base.is_some_and(RoaringBitmap::is_empty) {
            return RoaringBitmap::new();
        }
        let view = self.index_view();
        let seq_lens = view.seq_dir().seq_lens();
        if seq_lens.is_empty() {
            return RoaringBitmap::new();
        }
        let num_seqs = seq_lens.len() as u64;
        let Some(base_bm) = base.filter(|b| b.len() < num_seqs) else {
            return self.filter_cluster_and_seq_full_vault(&view, &cluster_pred, &seq_pred);
        };
        self.filter_cluster_and_seq_candidates_vault(&view, base_bm, &cluster_pred, &seq_pred)
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "64-bit host usize can represent all sequence and cluster indices"
    )]
    fn filter_cluster_and_seq_full_vault<FC, FS>(
        &self,
        view: &PinnedIndexView<'_>,
        cluster_pred: &FC,
        seq_pred: &FS,
    ) -> RoaringBitmap
    where
        FC: Fn(ClusterId, &RawClusterMeta) -> bool + Sync,
        FS: Fn(SeqId, &RawSeqEntry) -> bool + Sync,
    {
        let _deltas_guard = self.scoped_sequential_member_deltas();
        let clusters = view.clusters();
        let seq_lens = view.seq_dir().seq_lens();
        let num_seqs = seq_lens.len() as u64;
        let multi_end = view.header().multi_member_seq_end;
        let num_multi = view.header().num_multi_clusters as usize;
        let mut bm = if clusters.len() >= 4_096 {
            let target_chunks = (rayon::current_num_threads() * 4).clamp(8, 64);
            let chunk_len = clusters.len().div_ceil(target_chunks).max(1_024);
            clusters
                .par_chunks(chunk_len)
                .enumerate()
                .map(|(chunk_idx, cluster_chunk)| {
                    filter_cluster_and_seq_slice_full(
                        cluster_chunk,
                        chunk_idx * chunk_len,
                        view,
                        cluster_pred,
                        seq_pred,
                    )
                })
                .reduce(RoaringBitmap::new, merge_disjoint_roaring_pair)
        } else {
            filter_cluster_and_seq_slice_full(clusters, 0, view, cluster_pred, seq_pred)
        };
        if multi_end < num_seqs {
            bm = merge_disjoint_roaring_pair(
                bm,
                filter_singletons_cluster_and_seq_full(
                    seq_lens,
                    multi_end as usize,
                    num_seqs as usize,
                    num_multi,
                    cluster_pred,
                    seq_pred,
                ),
            );
        }
        bm
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "64-bit host usize can represent all sequence and cluster indices"
    )]
    fn filter_cluster_and_seq_candidates_vault<FC, FS>(
        &self,
        view: &PinnedIndexView<'_>,
        base_bm: &RoaringBitmap,
        cluster_pred: &FC,
        seq_pred: &FS,
    ) -> RoaringBitmap
    where
        FC: Fn(ClusterId, &RawClusterMeta) -> bool + Sync,
        FS: Fn(SeqId, &RawSeqEntry) -> bool + Sync,
    {
        let clusters = view.clusters();
        let seq_lens = view.seq_dir().seq_lens();
        let num_seqs = seq_lens.len() as u64;
        let multi_end = view.header().multi_member_seq_end;
        let num_multi = view.header().num_multi_clusters as usize;
        let stride = self.cluster_stride_first_seq(clusters);
        let mut bm =
            if base_bm.len() >= PARALLEL_CANDIDATE_GALLOP_MIN_SEQS && clusters.len() >= 4_096 {
                let target_chunks = (rayon::current_num_threads() * 4).clamp(8, 64);
                let chunk_len = clusters
                    .len()
                    .div_ceil(target_chunks)
                    .max(1_024)
                    .next_multiple_of(CLUSTER_STRIDE_STEP);
                clusters
                    .par_chunks(chunk_len)
                    .enumerate()
                    .map(|(chunk_idx, cluster_chunk)| {
                        let (Some(first_meta), Some(last_meta)) =
                            (cluster_chunk.first(), cluster_chunk.last())
                        else {
                            return RoaringBitmap::new();
                        };
                        let chunk_start_seq = first_meta.first_seq_id;
                        let chunk_end_seq =
                            u64::from(last_meta.first_seq_id) + u64::from(last_meta.member_count);
                        if !chunk_has_candidates(base_bm, chunk_start_seq, chunk_end_seq) {
                            return RoaringBitmap::new();
                        }
                        let base_c = chunk_idx * chunk_len;
                        let stride_start = base_c / CLUSTER_STRIDE_STEP;
                        let stride_end = (stride_start
                            + cluster_chunk.len().div_ceil(CLUSTER_STRIDE_STEP))
                        .min(stride.len());
                        let chunk_stride = stride.get(stride_start..stride_end).unwrap_or(&[]);
                        filter_cluster_and_seq_slice_gallop(
                            ClusterOnlyGallopSlice {
                                cluster_slice: cluster_chunk,
                                base_c,
                                stride: chunk_stride,
                                chunk_start_seq,
                                chunk_end_seq,
                            },
                            view,
                            base_bm,
                            cluster_pred,
                            seq_pred,
                        )
                    })
                    .reduce(RoaringBitmap::new, merge_disjoint_roaring_pair)
            } else {
                filter_cluster_and_seq_slice_gallop(
                    ClusterOnlyGallopSlice {
                        cluster_slice: clusters,
                        base_c: 0,
                        stride,
                        chunk_start_seq: 0,
                        chunk_end_seq: multi_end,
                    },
                    view,
                    base_bm,
                    cluster_pred,
                    seq_pred,
                )
            };
        if multi_end < num_seqs {
            bm = merge_disjoint_roaring_pair(
                bm,
                filter_singletons_cluster_and_seq_candidates(
                    seq_lens,
                    base_bm,
                    multi_end,
                    num_seqs,
                    num_multi,
                    cluster_pred,
                    seq_pred,
                ),
            );
        }
        bm
    }

    /// Two-level cluster zone-map + planar [`SoaBiophysView`] AVX2 + `SeqDir` scan
    /// (`INV-BIOPHYS-ZONE-PRUNING`, `INV-FUSED-CLUSTER-SEQ-SCAN`, & `INV-P2-SOA-SIMD`).
    pub fn filter_by_cluster_zone_and_seq_predicate_opt<FC, FS>(
        &self,
        base: Option<&RoaringBitmap>,
        cfg: SoaBiophysScanConfig<'_>,
        cluster_pred: FC,
        seq_pred: FS,
    ) -> RoaringBitmap
    where
        FC: Fn(ClusterId, &RawClusterMeta) -> bool + Sync,
        FS: Fn(SeqId, &RawSeqEntry) -> bool + Sync,
    {
        if base.is_some_and(RoaringBitmap::is_empty) {
            return RoaringBitmap::new();
        }
        let view = self.index_view();
        let Some(soa) = view.soa_biophys() else {
            return RoaringBitmap::new();
        };
        let seq_lens = view.seq_dir().seq_lens();
        if seq_lens.is_empty() {
            return RoaringBitmap::new();
        }
        let num_seqs = seq_lens.len() as u64;
        let ctx = ClusterZoneScanCtx {
            view: &view,
            soa: &soa,
            seq_lens,
            cfg,
        };
        let Some(base_bm) = base.filter(|b| b.len() < num_seqs) else {
            return self.filter_cluster_zone_full_vault(ctx, &cluster_pred, &seq_pred);
        };
        self.filter_cluster_zone_candidates_vault(ctx, base_bm, &cluster_pred, &seq_pred)
    }

    fn filter_cluster_zone_full_vault<FC, FS>(
        &self,
        ctx: ClusterZoneScanCtx<'_>,
        cluster_pred: &FC,
        seq_pred: &FS,
    ) -> RoaringBitmap
    where
        FC: Fn(ClusterId, &RawClusterMeta) -> bool + Sync,
        FS: Fn(SeqId, &RawSeqEntry) -> bool + Sync,
    {
        let cfg = ctx.cfg;
        let _biophys_guard =
            (!cfg.only_centroids() && !cfg.compiled_biophys.is_empty()).then(|| {
                self.scoped_sequential_biophys_columns(CompiledBiophysPredicate::column_mask(
                    cfg.compiled_biophys,
                ))
            });
        let _deltas_guard = (!cfg.only_centroids() && cfg.needs_member_deltas())
            .then(|| self.scoped_sequential_member_deltas());
        let clusters = ctx.view.clusters();
        let zones = ctx.soa.zones();
        let num_seqs = ctx.seq_lens.len() as u64;
        let multi_end = ctx.view.header().multi_member_seq_end;
        let mut bm = if clusters.len() >= 4_096 {
            let target_chunks = (rayon::current_num_threads() * 4).clamp(8, 64);
            let chunk_len = clusters.len().div_ceil(target_chunks).max(1_024);
            clusters
                .par_chunks(chunk_len)
                .zip(zones.par_chunks(chunk_len))
                .enumerate()
                .map(|(chunk_idx, (cluster_chunk, zone_chunk))| {
                    filter_cluster_zone_and_seq_slice_full(
                        cluster_chunk,
                        zone_chunk,
                        chunk_idx * chunk_len,
                        ctx,
                        cluster_pred,
                        seq_pred,
                    )
                })
                .reduce(RoaringBitmap::new, merge_disjoint_roaring_pair)
        } else {
            filter_cluster_zone_and_seq_slice_full(clusters, zones, 0, ctx, cluster_pred, seq_pred)
        };
        if cfg.include_singletons() && multi_end < num_seqs {
            bm = merge_disjoint_roaring_pair(
                bm,
                filter_singletons_zone_and_seq_full(ctx, cluster_pred, seq_pred),
            );
        }
        bm
    }

    fn filter_cluster_zone_candidates_vault<FC, FS>(
        &self,
        ctx: ClusterZoneScanCtx<'_>,
        base_bm: &RoaringBitmap,
        cluster_pred: &FC,
        seq_pred: &FS,
    ) -> RoaringBitmap
    where
        FC: Fn(ClusterId, &RawClusterMeta) -> bool + Sync,
        FS: Fn(SeqId, &RawSeqEntry) -> bool + Sync,
    {
        let cfg = ctx.cfg;
        let num_seqs = ctx.seq_lens.len() as u64;
        let multi_end = ctx.view.header().multi_member_seq_end;
        // Promote active 1 B/seq BiophysIndex columns to MADV_SEQUENTIAL when candidate density
        // averages at least 16 candidates per 4 KB OS page (`base_bm.len() * 256 >= num_seqs`).
        let _biophys_guard = (!cfg.compiled_biophys.is_empty()
            && base_bm.len().saturating_mul(256) >= num_seqs)
            .then(|| {
                self.scoped_sequential_biophys_columns(CompiledBiophysPredicate::column_mask(
                    cfg.compiled_biophys,
                ))
            });
        let clusters = ctx.view.clusters();
        let zones = ctx.soa.zones();
        let stride = self.cluster_stride_first_seq(clusters);
        let mut bm = if base_bm.len() >= PARALLEL_CANDIDATE_GALLOP_MIN_SEQS
            && clusters.len() >= 4_096
        {
            let target_chunks = (rayon::current_num_threads() * 4).clamp(8, 64);
            let chunk_len = clusters
                .len()
                .div_ceil(target_chunks)
                .max(1_024)
                .next_multiple_of(CLUSTER_STRIDE_STEP);
            clusters
                .par_chunks(chunk_len)
                .zip(zones.par_chunks(chunk_len))
                .enumerate()
                .map(|(chunk_idx, (cluster_chunk, zone_chunk))| {
                    let (Some(first_meta), Some(last_meta)) =
                        (cluster_chunk.first(), cluster_chunk.last())
                    else {
                        return RoaringBitmap::new();
                    };
                    let chunk_start_seq = first_meta.first_seq_id;
                    let chunk_end_seq =
                        u64::from(last_meta.first_seq_id) + u64::from(last_meta.member_count);
                    if !chunk_has_candidates(base_bm, chunk_start_seq, chunk_end_seq) {
                        return RoaringBitmap::new();
                    }
                    let base_c = chunk_idx * chunk_len;
                    let stride_start = base_c / CLUSTER_STRIDE_STEP;
                    let stride_end = (stride_start
                        + cluster_chunk.len().div_ceil(CLUSTER_STRIDE_STEP))
                    .min(stride.len());
                    let chunk_stride = stride.get(stride_start..stride_end).unwrap_or(&[]);
                    let slice = ClusterGallopSlice {
                        cluster_slice: cluster_chunk,
                        zone_slice: zone_chunk,
                        base_c,
                        stride: chunk_stride,
                        chunk_start_seq,
                        chunk_end_seq,
                    };
                    filter_cluster_zone_and_seq_slice_gallop(
                        slice,
                        ctx,
                        base_bm,
                        cluster_pred,
                        seq_pred,
                    )
                })
                .reduce(RoaringBitmap::new, merge_disjoint_roaring_pair)
        } else {
            let slice = ClusterGallopSlice {
                cluster_slice: clusters,
                zone_slice: zones,
                base_c: 0,
                stride,
                chunk_start_seq: 0,
                chunk_end_seq: multi_end,
            };
            filter_cluster_zone_and_seq_slice_gallop(slice, ctx, base_bm, cluster_pred, seq_pred)
        };
        if cfg.include_singletons() && multi_end < num_seqs {
            bm = merge_disjoint_roaring_pair(
                bm,
                filter_singletons_zone_and_seq_candidates(ctx, base_bm, cluster_pred, seq_pred),
            );
        }
        bm
    }

    /// Filters an optional candidate bitmap `base` (`None` = full vault universe) by a sequence-level
    /// `SeqDir` predicate `pred(seq_id, raw_seq_entry)`.
    pub fn filter_by_seq_entry_predicate<F>(
        &self,
        base: Option<&RoaringBitmap>,
        pred: F,
    ) -> RoaringBitmap
    where
        F: Fn(SeqId, &RawSeqEntry) -> bool + Sync,
    {
        self.filter_by_cluster_and_seq_predicate_opt(base, |_, _| true, pred)
    }

    /// Unpacks the 5-bit `CentroidArena` sequence and 2-bit column `EntropyBin` profile for
    /// `cluster_id` into reusable `profile` buffers (`0` heap allocations after warmup).
    pub fn unpack_centroid_profile_into(
        &self,
        cluster_id: ClusterId,
        profile: &mut CentroidProfile,
    ) -> anyhow::Result<()> {
        let view = self.index_view();
        let meta = view
            .cluster_meta(cluster_id)
            .ok_or_else(|| anyhow::anyhow!("Invalid ClusterId {}", cluster_id.get()))?;
        let len = meta.centroid_len as usize;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "64-bit centroid_data_offset maps directly into 64-bit CentroidArena slice"
        )]
        let offset = meta.centroid_data_offset as usize;
        let aa_bytes = packed_5bit_byte_len(len);

        let arena = view.centroid_aa_arena();
        let aa_slice = arena
            .get(offset..offset + aa_bytes)
            .ok_or_else(|| anyhow::anyhow!("Centroid AA slice out of bounds"))?;
        if !unpack_residues_5bit_into(aa_slice, len, &mut profile.residues) {
            anyhow::bail!("Invalid 5-bit AA in CentroidArena");
        }
        if !view.unpack_centroid_entropy_into(cluster_id, &mut profile.entropy_bins) {
            anyhow::bail!("Centroid entropy slice out of bounds");
        }
        Ok(())
    }

    /// `cluster_id` directly from the pinned Section 3 `CentroidArena` (zero I/O).
    pub fn unpack_centroid_profile(
        &self,
        cluster_id: ClusterId,
    ) -> anyhow::Result<CentroidProfile> {
        let mut profile = CentroidProfile {
            residues: Vec::new(),
            entropy_bins: Vec::new(),
        };
        self.unpack_centroid_profile_into(cluster_id, &mut profile)?;
        Ok(profile)
    }

    /// Decodes a single sequence `SeqId` using the 3-stage `Plan -> Fetch -> Decode` pipeline.
    pub fn decode_sequence(&self, seq_id: SeqId) -> anyhow::Result<Vec<Residue>> {
        let view = self.index_view();
        let cluster_id = view
            .cluster_id_for_seq(seq_id)
            .ok_or_else(|| anyhow::anyhow!("SeqId {} out of bounds", seq_id.get()))?;
        let cluster_meta = view
            .cluster_meta(cluster_id)
            .ok_or_else(|| anyhow::anyhow!("ClusterMeta missing"))?;
        let (entry, role) = view
            .resolve_cluster_member_with_id(cluster_id, &cluster_meta, seq_id)
            .ok_or_else(|| anyhow::anyhow!("Member {} resolution failed", seq_id.get()))?;
        let profile = self.unpack_centroid_profile(cluster_id)?;

        let ClusterMemberRole::DeltaRecord { offset, byte_len } = role else {
            return Ok(profile.residues);
        };

        let shard = cluster_meta
            .delta_shard_id()
            .ok_or_else(|| anyhow::anyhow!("Invalid ShardId"))?;
        let extent = ByteExtent::new(
            shard,
            cluster_meta.delta_block_offset + offset.as_u64(),
            u32::from(byte_len),
        );

        let ctx = DeltaDecodeContext {
            tables: &view.header().global_rans_cdfs,
            luts: &self.decode_luts,
            centroid: &profile.residues,
            col_entropy_bins: &profile.entropy_bins,
            pct_id_to_centroid: entry.pct_id_to_centroid,
        };
        let mut out = Vec::with_capacity(entry.seq_len as usize);
        if let Some(record_slice) = self.storage.borrow_extent(extent)? {
            decode_record_to_sequence_with_lut_into(&ctx, record_slice, &mut out)?;
        } else {
            let record_bytes = self.storage.fetch_extent(extent)?;
            decode_record_to_sequence_with_lut_into(&ctx, &record_bytes, &mut out)?;
        }
        Ok(out)
    }

    #[inline]
    fn ensure_cluster_profile_cached<'a>(
        &self,
        cluster_id: ClusterId,
        current_cluster: &'a mut Option<(ClusterId, CentroidProfile, bytes::Bytes)>,
    ) -> anyhow::Result<&'a mut (ClusterId, CentroidProfile, bytes::Bytes)> {
        if let Some((cid, profile, block_bytes)) = current_cluster {
            if *cid != cluster_id {
                self.unpack_centroid_profile_into(cluster_id, profile)?;
                *cid = cluster_id;
                *block_bytes = bytes::Bytes::new();
            }
        } else {
            let profile = self.unpack_centroid_profile(cluster_id)?;
            *current_cluster = Some((cluster_id, profile, bytes::Bytes::new()));
        }
        current_cluster
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("Cluster cache unexpectedly empty"))
    }

    #[inline]
    fn decode_record_slice_with_optional_span(
        ctx: &DeltaDecodeContext<'_>,
        rec: &[u8],
        centroid_span_0based: Option<(usize, usize)>,
        out_residues: &mut Vec<Residue>,
    ) -> anyhow::Result<MemberMotifDecodeOutcome> {
        if let Some(span) = centroid_span_0based {
            decode_record_to_sequence_or_preserve_span_with_lut_into(ctx, rec, span, out_residues)
        } else {
            decode_record_to_sequence_with_lut_into(ctx, rec, out_residues)?;
            Ok(MemberMotifDecodeOutcome::DecodedFullSequence)
        }
    }

    fn decode_resolved_member_inner(
        &self,
        target: ResolvedMemberDecodeTarget<'_>,
        current_cluster: &mut Option<(ClusterId, CentroidProfile, bytes::Bytes)>,
        centroid_span_0based: Option<(usize, usize)>,
        out_residues: &mut Vec<Residue>,
    ) -> anyhow::Result<MemberMotifDecodeOutcome> {
        let cluster_meta = target.cluster_meta;
        let entry = target.entry;
        let role = target.role;
        let has_more_in_cluster = target.has_more_in_cluster;
        let view = self.index_view();
        let (_, profile, block_bytes) = current_cluster
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("Cluster cache unexpectedly empty"))?;

        out_residues.clear();
        match role {
            ClusterMemberRole::Centroid => {
                if centroid_span_0based.is_some() {
                    Ok(MemberMotifDecodeOutcome::PreservedCentroidMatch)
                } else {
                    out_residues.extend_from_slice(&profile.residues);
                    Ok(MemberMotifDecodeOutcome::DecodedFullSequence)
                }
            }
            ClusterMemberRole::DeltaRecord { offset, byte_len } => {
                out_residues.reserve(entry.seq_len as usize);
                let ctx = DeltaDecodeContext {
                    tables: &view.header().global_rans_cdfs,
                    luts: &self.decode_luts,
                    centroid: &profile.residues,
                    col_entropy_bins: &profile.entropy_bins,
                    pct_id_to_centroid: entry.pct_id_to_centroid,
                };
                let shard = cluster_meta
                    .delta_shard_id()
                    .ok_or_else(|| anyhow::anyhow!("Invalid ShardId"))?;
                let record_extent = ByteExtent::new(
                    shard,
                    cluster_meta.delta_block_offset + offset.as_u64(),
                    u32::from(byte_len),
                );
                if let Some(record_slice) = self.storage.borrow_extent(record_extent)? {
                    Self::decode_record_slice_with_optional_span(
                        &ctx,
                        record_slice,
                        centroid_span_0based,
                        out_residues,
                    )
                } else if block_bytes.is_empty() && !has_more_in_cluster {
                    let record_bytes = self.storage.fetch_extent(record_extent)?;
                    Self::decode_record_slice_with_optional_span(
                        &ctx,
                        &record_bytes,
                        centroid_span_0based,
                        out_residues,
                    )
                } else {
                    if block_bytes.is_empty() {
                        let extent = cluster_meta
                            .delta_extent()
                            .ok_or_else(|| anyhow::anyhow!("Invalid cluster delta extent"))?;
                        *block_bytes = self.storage.fetch_extent(extent)?;
                    }
                    let rec = role
                        .slice_from_block(block_bytes)
                        .ok_or_else(|| anyhow::anyhow!("Member delta slice out of bounds"))?;
                    Self::decode_record_slice_with_optional_span(
                        &ctx,
                        rec,
                        centroid_span_0based,
                        out_residues,
                    )
                }
            }
        }
    }

    /// Decodes a pre-resolved cluster member `(cluster_id, cluster_meta, entry, role)` into reusable
    /// `out_residues`, reusing `CentroidProfile` allocations in place across cluster transitions.
    ///
    /// When `target.has_more_in_cluster` is `false` and the cluster's delta block is not yet cached, fetches
    /// only the single member's record extent rather than the full cluster delta block.
    pub fn decode_resolved_member_with_cluster_cache(
        &self,
        target: ResolvedMemberDecodeTarget<'_>,
        current_cluster: &mut Option<(ClusterId, CentroidProfile, bytes::Bytes)>,
        out_residues: &mut Vec<Residue>,
    ) -> anyhow::Result<()> {
        let _ = self.ensure_cluster_profile_cached(target.cluster_id, current_cluster)?;
        let _ = self.decode_resolved_member_inner(target, current_cluster, None, out_residues)?;
        Ok(())
    }

    /// Single-pass centroid-span-aware variant of [`Self::decode_resolved_member_with_cluster_cache`] (`B4`).
    ///
    /// Lazily resolves and caches `resolve_centroid_span(&profile.residues)` once per `cluster_id`
    /// in `centroid_span_cache`, and short-circuits rANS decoding with [`MemberMotifDecodeOutcome::PreservedCentroidMatch`]
    /// whenever the member preserves the centroid's positive unanchored match interval verbatim.
    pub fn decode_resolved_member_or_preserve_span_with_cluster_cache(
        &self,
        target: ResolvedMemberDecodeTarget<'_>,
        current_cluster: &mut Option<(ClusterId, CentroidProfile, bytes::Bytes)>,
        centroid_span_cache: &mut Option<(ClusterId, Option<(usize, usize)>)>,
        resolve_centroid_span: impl FnOnce(&[Residue]) -> Option<(usize, usize)>,
        out_residues: &mut Vec<Residue>,
    ) -> anyhow::Result<MemberMotifDecodeOutcome> {
        let cluster_id = target.cluster_id;
        let (_, profile, _) = self.ensure_cluster_profile_cached(cluster_id, current_cluster)?;
        let span = match *centroid_span_cache {
            Some((cid, cached_span)) if cid == cluster_id => cached_span,
            _ => {
                let s = resolve_centroid_span(&profile.residues);
                *centroid_span_cache = Some((cluster_id, s));
                s
            }
        };
        self.decode_resolved_member_inner(target, current_cluster, span, out_residues)
    }

    /// Decodes a sequence `SeqId` into reusable `out_residues` while caching the active cluster's
    /// [`CentroidProfile`] and coalesced Section 5 delta block across contiguous ascending `SeqId`s.
    pub fn decode_sequence_with_cluster_cache(
        &self,
        seq_id: SeqId,
        current_cluster: &mut Option<(ClusterId, CentroidProfile, bytes::Bytes)>,
        out_residues: &mut Vec<Residue>,
    ) -> anyhow::Result<()> {
        let view = self.index_view();
        let start_idx = current_cluster
            .as_ref()
            .map_or(0, |(cid, _, _)| cid.get() as usize);
        let (cluster_id, cluster_meta) = view
            .cluster_id_for_seq_from(seq_id, start_idx)
            .ok_or_else(|| anyhow::anyhow!("SeqId {} out of bounds", seq_id.get()))?;
        let (entry, role) = view
            .resolve_cluster_member_with_id(cluster_id, &cluster_meta, seq_id)
            .ok_or_else(|| anyhow::anyhow!("Member {} resolution failed", seq_id.get()))?;
        self.decode_resolved_member_with_cluster_cache(
            ResolvedMemberDecodeTarget {
                cluster_id,
                cluster_meta: &cluster_meta,
                entry: &entry,
                role,
                has_more_in_cluster: true,
            },
            current_cluster,
            out_residues,
        )
    }

    /// Computes the 20-amino-acid composition [`AaComposition`] of `cluster_id`'s centroid directly
    /// from the pinned Section 3 `CentroidArena` (zero I/O), reusing `scratch` to avoid heap allocation.
    pub fn unpack_centroid_aa_composition_into(
        &self,
        cluster_id: ClusterId,
        scratch: &mut Vec<Residue>,
    ) -> anyhow::Result<AaComposition> {
        let view = self.index_view();
        let meta = view
            .cluster_meta(cluster_id)
            .ok_or_else(|| anyhow::anyhow!("Invalid ClusterId {}", cluster_id.get()))?;
        let len = meta.centroid_len as usize;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "64-bit centroid_data_offset maps directly into 64-bit CentroidArena slice"
        )]
        let offset = meta.centroid_data_offset as usize;
        let aa_bytes = packed_5bit_byte_len(len);
        let aa_slice = view
            .centroid_aa_arena()
            .get(offset..offset + aa_bytes)
            .ok_or_else(|| anyhow::anyhow!("Centroid AA slice out of bounds"))?;
        if !unpack_residues_5bit_into(aa_slice, len, scratch) {
            anyhow::bail!("Invalid 5-bit AA in CentroidArena");
        }
        Ok(AaComposition::from_residues(scratch))
    }

    /// Decodes a sequence `SeqId`'s 20-amino-acid composition [`AaComposition`] in $O(\Delta)$ time
    /// without materializing the member `Vec<Residue>`, caching the active cluster's
    /// [`CentroidProfile`], centroid [`AaComposition`], and coalesced Section 5 delta block across
    /// contiguous ascending `SeqId`s.
    pub fn decode_aa_composition_with_cluster_cache(
        &self,
        seq_id: SeqId,
        current_cluster: &mut Option<(ClusterId, CentroidProfile, AaComposition, bytes::Bytes)>,
    ) -> anyhow::Result<AaComposition> {
        let view = self.index_view();
        let cluster_id = view
            .cluster_id_for_seq(seq_id)
            .ok_or_else(|| anyhow::anyhow!("SeqId {} out of bounds", seq_id.get()))?;
        let cluster_meta = view
            .cluster_meta(cluster_id)
            .ok_or_else(|| anyhow::anyhow!("ClusterMeta missing"))?;
        let (entry, role) = view
            .resolve_cluster_member_with_id(cluster_id, &cluster_meta, seq_id)
            .ok_or_else(|| anyhow::anyhow!("Member {} resolution failed", seq_id.get()))?;

        if current_cluster
            .as_ref()
            .is_none_or(|(cid, _, _, _)| *cid != cluster_id)
        {
            let profile = self.unpack_centroid_profile(cluster_id)?;
            let centroid_comp = AaComposition::from_residues(&profile.residues);
            *current_cluster = Some((cluster_id, profile, centroid_comp, bytes::Bytes::new()));
        }
        let (_, profile, centroid_comp, block_bytes) = current_cluster
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("Cluster cache unexpectedly empty"))?;

        match role {
            ClusterMemberRole::Centroid => Ok(*centroid_comp),
            ClusterMemberRole::DeltaRecord { .. } => {
                if block_bytes.is_empty() {
                    let extent = cluster_meta
                        .delta_extent()
                        .ok_or_else(|| anyhow::anyhow!("Invalid cluster delta extent"))?;
                    *block_bytes = self.storage.fetch_extent(extent)?;
                }
                let rec = role
                    .slice_from_block(block_bytes)
                    .ok_or_else(|| anyhow::anyhow!("Member delta slice out of bounds"))?;
                let ctx = DeltaDecodeContext {
                    tables: &view.header().global_rans_cdfs,
                    luts: &self.decode_luts,
                    centroid: &profile.residues,
                    col_entropy_bins: &profile.entropy_bins,
                    pct_id_to_centroid: entry.pct_id_to_centroid,
                };
                decode_record_to_aa_composition_with_lut(&ctx, *centroid_comp, rec)
            }
        }
    }

    /// Reconstructs all member sequences in `cluster_id` in **at most 1 contiguous byte-range read**,
    /// decoding members in parallel via `rayon`.
    pub fn reconstruct_cluster_sequences(
        &self,
        cluster_id: ClusterId,
    ) -> anyhow::Result<Vec<(SeqId, Vec<Residue>)>> {
        let view = self.index_view();
        let meta = view
            .cluster_meta(cluster_id)
            .ok_or_else(|| anyhow::anyhow!("ClusterId {} out of bounds", cluster_id.get()))?;
        let profile = self.unpack_centroid_profile(cluster_id)?;
        let extent = meta
            .delta_extent()
            .ok_or_else(|| anyhow::anyhow!("Invalid cluster delta extent"))?;
        let owned_block;
        let block_bytes: &[u8] = if let Some(slice) = self.storage.borrow_extent(extent)? {
            slice
        } else {
            owned_block = self.storage.fetch_extent(extent)?;
            &owned_block
        };

        let first_id = meta.first_seq_id;
        let count = meta.member_count;
        let tables = &view.header().global_rans_cdfs;
        let luts = &*self.decode_luts;

        (0..count)
            .into_par_iter()
            .with_min_len(64)
            .map(|m_idx| {
                let raw_id = first_id + m_idx;
                let seq_id =
                    SeqId::new(raw_id).ok_or_else(|| anyhow::anyhow!("Invalid SeqId {raw_id}"))?;
                let (entry, role) = view
                    .resolve_cluster_member_with_id(cluster_id, &meta, seq_id)
                    .ok_or_else(|| anyhow::anyhow!("SeqId {raw_id} out of bounds"))?;
                let Some(rec) = role.slice_from_block(block_bytes) else {
                    return Ok((seq_id, profile.residues.clone()));
                };
                let ctx = DeltaDecodeContext {
                    tables,
                    luts,
                    centroid: &profile.residues,
                    col_entropy_bins: &profile.entropy_bins,
                    pct_id_to_centroid: entry.pct_id_to_centroid,
                };
                let mut seq = Vec::with_capacity(entry.seq_len as usize);
                decode_record_to_sequence_with_lut_into(&ctx, rec, &mut seq)?;
                Ok((seq_id, seq))
            })
            .collect()
    }

    /// Reconstructs the complete intra-cluster `.a3m` MSA for `cluster_id` in **1 contiguous byte-range read**
    /// and zero dynamic programming, with optional zero-I/O `min_pct_id` and `min_cov`
    /// diversity filtering via `RawSeqEntry`.
    pub fn reconstruct_cluster_a3m(
        &self,
        cluster_id: ClusterId,
        min_pct_id: u8,
        min_cov: u8,
    ) -> anyhow::Result<Vec<AlignedA3mRow>> {
        let view = self.index_view();
        let meta = view
            .cluster_meta(cluster_id)
            .ok_or_else(|| anyhow::anyhow!("ClusterId {} out of bounds", cluster_id.get()))?;
        let profile = self.unpack_centroid_profile(cluster_id)?;
        let extent = meta
            .delta_extent()
            .ok_or_else(|| anyhow::anyhow!("Invalid cluster delta extent"))?;
        let owned_block;
        let block_bytes: &[u8] = if let Some(slice) = self.storage.borrow_extent(extent)? {
            slice
        } else {
            owned_block = self.storage.fetch_extent(extent)?;
            &owned_block
        };

        let first_id = meta.first_seq_id;
        let count = meta.member_count;
        let tables = &view.header().global_rans_cdfs;
        let luts = &*self.decode_luts;

        (0..count)
            .into_par_iter()
            .with_min_len(64)
            .filter_map(|m_idx| {
                let raw_id = first_id + m_idx;
                let seq_id = SeqId::new(raw_id)?;
                let entry = view.seq_entry_in_cluster(cluster_id, first_id, seq_id)?;
                if m_idx > 0
                    && (entry.pct_id_to_centroid < min_pct_id || entry.cov_to_centroid < min_cov)
                {
                    return None;
                }
                Some(raw_id)
            })
            .map(|raw_id| {
                let seq_id =
                    SeqId::new(raw_id).ok_or_else(|| anyhow::anyhow!("Invalid SeqId {raw_id}"))?;
                let (entry, role) = view
                    .resolve_cluster_member_with_id(cluster_id, &meta, seq_id)
                    .ok_or_else(|| anyhow::anyhow!("SeqId {raw_id} out of bounds"))?;
                let Some(rec) = role.slice_from_block(block_bytes) else {
                    let mut a3m_ascii = Vec::with_capacity(profile.residues.len());
                    pvault_core::simd::extend_residues_ascii_upper(
                        &mut a3m_ascii,
                        &profile.residues,
                    );
                    return Ok(AlignedA3mRow { seq_id, a3m_ascii });
                };
                let ctx = DeltaDecodeContext {
                    tables,
                    luts,
                    centroid: &profile.residues,
                    col_entropy_bins: &profile.entropy_bins,
                    pct_id_to_centroid: entry.pct_id_to_centroid,
                };
                let mut a3m_ascii = Vec::with_capacity(profile.residues.len() + 8);
                decode_record_to_a3m_with_lut_into(&ctx, rec, &mut a3m_ascii)?;
                Ok(AlignedA3mRow { seq_id, a3m_ascii })
            })
            .collect()
    }

    /// Single-member transitive MSA projection into a caller-supplied `out` buffer:
    /// Resolves `seq_id` inside `tctx.meta`, streams `Delta(C_k -> S_i)` from `tctx.block_bytes`
    /// (or reuses `tctx.q_to_c` when `seq_id` is the centroid), and fuses
    /// `Delta(Q -> C_k) o Delta(C_k -> S_i)` directly into `.a3m` ASCII bytes (optionally sliced to
    /// `cols`) in a single pass with zero intermediate `SequenceDelta` or `Vec<u8>` allocations.
    pub fn project_member_to_query_a3m_into(
        &self,
        tctx: &TransitiveQueryContext<'_>,
        seq_id: SeqId,
        cols: Option<ColumnWindow>,
        out: &mut Vec<u8>,
    ) -> anyhow::Result<()> {
        let view = self.index_view();
        let (entry, role) = view
            .resolve_cluster_member(tctx.meta, seq_id)
            .ok_or_else(|| anyhow::anyhow!("SeqId {} out of bounds", seq_id.get()))?;
        let Some(rec) = role.slice_from_block(tctx.block_bytes) else {
            return match cols {
                None => transcode_to_a3m_into(tctx.query, tctx.q_to_c, out),
                Some(win) => {
                    let full = transcode_to_a3m(tctx.query, tctx.q_to_c)?;
                    slice_a3m_window_into(&full, win, out);
                    Ok(())
                }
            };
        };
        let ctx = DeltaDecodeContext::new(
            &view.header().global_rans_cdfs,
            &self.decode_luts,
            &tctx.profile.residues,
            &tctx.profile.entropy_bins,
            entry.pct_id_to_centroid,
        );
        match cols {
            Some(win) => decode_record_to_transitive_query_a3m_sliced_with_lut_into(
                &ctx,
                rec,
                tctx.query.len(),
                tctx.q_to_c,
                win,
                out,
            ),
            None => decode_record_to_transitive_query_a3m_with_lut_into(
                &ctx,
                rec,
                tctx.query.len(),
                tctx.q_to_c,
                out,
            ),
        }
    }

    /// Single-member transitive MSA projection:
    /// Resolves `seq_id` inside `meta`, streams `Delta(C_k -> S_i)` from `block_bytes` (or reuses
    /// `q_to_c` when `seq_id` is the centroid), and fuses `Delta(Q -> C_k) o Delta(C_k -> S_i)`
    /// directly into `.a3m` ASCII bytes in a single pass with zero intermediate `SequenceDelta` allocations.
    pub fn project_member_to_query_a3m(
        &self,
        meta: &RawClusterMeta,
        seq_id: SeqId,
        profile: &CentroidProfile,
        query: &[Residue],
        q_to_c: &SequenceDelta,
        block_bytes: &[u8],
    ) -> anyhow::Result<Vec<u8>> {
        let tctx = TransitiveQueryContext {
            meta,
            profile,
            query,
            q_to_c,
            block_bytes,
        };
        let mut out = Vec::with_capacity(query.len() + 16);
        self.project_member_to_query_a3m_into(&tctx, seq_id, None, &mut out)?;
        Ok(out)
    }

    /// Transitive MSA Projection:
    /// Aligns `query` (`Q`) once against `cluster_id`'s Centroid (`C_k`) to obtain `Delta(Q -> C_k)`,
    /// fetches the cluster delta block in 1 I/O operation, and composes `Delta(Q -> C_k) o Delta(C_k -> S_i)`
    /// across all members in parallel in `O(L_Q + L_C + |Delta|)` time without running DP on members!
    pub fn project_transitive_cluster_a3m(
        &self,
        query: &[Residue],
        cluster_id: ClusterId,
    ) -> anyhow::Result<Vec<AlignedA3mRow>> {
        let view = self.index_view();
        let meta = view
            .cluster_meta(cluster_id)
            .ok_or_else(|| anyhow::anyhow!("ClusterId {} out of bounds", cluster_id.get()))?;
        let profile = self.unpack_centroid_profile(cluster_id)?;

        let aln = align_query_to_centroid(query, &profile.residues);
        let q_to_c = &aln.query_to_centroid;

        let extent = meta
            .delta_extent()
            .ok_or_else(|| anyhow::anyhow!("Invalid cluster delta extent"))?;
        let owned_block;
        let block_bytes: &[u8] = if let Some(slice) = self.storage.borrow_extent(extent)? {
            slice
        } else {
            owned_block = self.storage.fetch_extent(extent)?;
            &owned_block
        };

        let first_id = meta.first_seq_id;
        let count = meta.member_count;

        (0..count)
            .into_par_iter()
            .with_min_len(64)
            .map(|m_idx| {
                let raw_id = first_id + m_idx;
                let seq_id =
                    SeqId::new(raw_id).ok_or_else(|| anyhow::anyhow!("Invalid SeqId {raw_id}"))?;
                let a3m_ascii = self.project_member_to_query_a3m(
                    &meta,
                    seq_id,
                    &profile,
                    query,
                    q_to_c,
                    block_bytes,
                )?;
                Ok(AlignedA3mRow { seq_id, a3m_ascii })
            })
            .collect()
    }
}

#[inline]
const fn singleton_cluster_meta(raw_seq_id: u32, seq_len: u16) -> RawClusterMeta {
    RawClusterMeta {
        first_seq_id: raw_seq_id,
        member_count: 1,
        centroid_len: seq_len,
        delta_shard_id: pvault_core::types::ShardId::MONOLITHIC.get(),
        delta_block_len: 0,
        delta_block_offset: 0,
        centroid_data_offset: 0,
    }
}

#[inline]
const fn singleton_seq_entry(seq_len: u16) -> RawSeqEntry {
    RawSeqEntry {
        local_delta_len: 0,
        seq_len,
        pct_id_to_centroid: 100,
        cov_to_centroid: 100,
    }
}

#[inline]
fn filter_singletons_cluster_shard<F>(
    seq_lens: &[u16],
    shard_start: usize,
    shard_end: usize,
    multi_end: usize,
    num_multi_clusters: usize,
    pred: &F,
) -> RoaringBitmap
where
    F: Fn(ClusterId, &RawClusterMeta) -> bool,
{
    let mut local_bm = RoaringBitmap::new();
    let mut run_start = 0u32;
    let mut run_end = 0u32;
    for (rel, &seq_len) in seq_lens[shard_start..shard_end].iter().enumerate() {
        let abs_idx = shard_start + rel;
        let rank = abs_idx - multi_end;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "SeqDir and ClusterDir counts are bounded by u32::MAX"
        )]
        let raw_seq_id = abs_idx as u32;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "ClusterDir count is bounded by u32::MAX"
        )]
        let Some(cluster_id) = ClusterId::new((num_multi_clusters + rank) as u32) else {
            continue;
        };
        let cmeta = singleton_cluster_meta(raw_seq_id, seq_len);
        if pred(cluster_id, &cmeta) {
            extend_or_flush_run(
                &mut local_bm,
                &mut run_start,
                &mut run_end,
                raw_seq_id,
                raw_seq_id.saturating_add(1),
            );
        }
    }
    if run_start < run_end {
        local_bm.insert_range(run_start..run_end);
    }
    local_bm
}

#[inline]
fn filter_singletons_cluster_full<F>(
    seq_lens: &[u16],
    multi_end: usize,
    num_seqs: usize,
    num_multi_clusters: usize,
    pred: &F,
) -> RoaringBitmap
where
    F: Fn(ClusterId, &RawClusterMeta) -> bool + Sync,
{
    let num_singletons = num_seqs.saturating_sub(multi_end);
    if num_singletons >= 65_536 {
        let target_chunks = (rayon::current_num_threads() * 4).clamp(8, 64);
        let base_aligned = multi_end & !0xFFFF;
        let total_span = num_seqs - base_aligned;
        let chunk_len = total_span
            .div_ceil(target_chunks)
            .max(65_536)
            .next_multiple_of(65_536);
        (0..total_span.div_ceil(chunk_len))
            .into_par_iter()
            .map(|c_idx| {
                let s = (base_aligned + c_idx * chunk_len).max(multi_end);
                let e = (base_aligned + (c_idx + 1) * chunk_len).min(num_seqs);
                filter_singletons_cluster_shard(seq_lens, s, e, multi_end, num_multi_clusters, pred)
            })
            .reduce(RoaringBitmap::new, merge_disjoint_roaring_pair)
    } else {
        filter_singletons_cluster_shard(
            seq_lens,
            multi_end,
            num_seqs,
            multi_end,
            num_multi_clusters,
            pred,
        )
    }
}

#[inline]
fn filter_singletons_cluster_candidates<F>(
    seq_lens: &[u16],
    base: &RoaringBitmap,
    multi_end: u64,
    num_seqs: u64,
    num_multi_clusters: usize,
    pred: &F,
) -> RoaringBitmap
where
    F: Fn(ClusterId, &RawClusterMeta) -> bool,
{
    let mut local_bm = RoaringBitmap::new();
    let Ok(start_u32) = u32::try_from(multi_end) else {
        return local_bm;
    };
    let mut iter = base.iter();
    iter.advance_to(start_u32);
    let mut run_start = 0u32;
    let mut run_end = 0u32;
    for raw_seq_id in iter {
        if u64::from(raw_seq_id) >= num_seqs {
            break;
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "64-bit host usize can represent all sequence ranks"
        )]
        let rank = (u64::from(raw_seq_id) - multi_end) as usize;
        let Some(&seq_len) = seq_lens.get(raw_seq_id as usize) else {
            continue;
        };
        #[expect(
            clippy::cast_possible_truncation,
            reason = "ClusterDir count is bounded by u32::MAX"
        )]
        let Some(cluster_id) = ClusterId::new((num_multi_clusters + rank) as u32) else {
            continue;
        };
        let cmeta = singleton_cluster_meta(raw_seq_id, seq_len);
        if pred(cluster_id, &cmeta) {
            extend_or_flush_run(
                &mut local_bm,
                &mut run_start,
                &mut run_end,
                raw_seq_id,
                raw_seq_id.saturating_add(1),
            );
        }
    }
    if run_start < run_end {
        local_bm.insert_range(run_start..run_end);
    }
    local_bm
}

#[inline]
fn filter_singletons_cluster_and_seq_shard<FC, FS>(
    seq_lens: &[u16],
    shard_start: usize,
    shard_end: usize,
    multi_end: usize,
    num_multi_clusters: usize,
    cluster_pred: &FC,
    seq_pred: &FS,
) -> RoaringBitmap
where
    FC: Fn(ClusterId, &RawClusterMeta) -> bool,
    FS: Fn(SeqId, &RawSeqEntry) -> bool,
{
    let mut local_bm = RoaringBitmap::new();
    let mut run_start = 0u32;
    let mut run_end = 0u32;
    for (rel, &seq_len) in seq_lens[shard_start..shard_end].iter().enumerate() {
        let abs_idx = shard_start + rel;
        let rank = abs_idx - multi_end;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "SeqDir and ClusterDir counts are bounded by u32::MAX"
        )]
        let raw_seq_id = abs_idx as u32;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "ClusterDir count is bounded by u32::MAX"
        )]
        let (Some(cluster_id), Some(seq_id)) = (
            ClusterId::new((num_multi_clusters + rank) as u32),
            SeqId::new(raw_seq_id),
        ) else {
            continue;
        };
        let cmeta = singleton_cluster_meta(raw_seq_id, seq_len);
        if !cluster_pred(cluster_id, &cmeta) {
            continue;
        }
        let entry = singleton_seq_entry(seq_len);
        if seq_pred(seq_id, &entry) {
            extend_or_flush_run(
                &mut local_bm,
                &mut run_start,
                &mut run_end,
                raw_seq_id,
                raw_seq_id.saturating_add(1),
            );
        }
    }
    if run_start < run_end {
        local_bm.insert_range(run_start..run_end);
    }
    local_bm
}

#[inline]
fn filter_singletons_cluster_and_seq_full<FC, FS>(
    seq_lens: &[u16],
    multi_end: usize,
    num_seqs: usize,
    num_multi_clusters: usize,
    cluster_pred: &FC,
    seq_pred: &FS,
) -> RoaringBitmap
where
    FC: Fn(ClusterId, &RawClusterMeta) -> bool + Sync,
    FS: Fn(SeqId, &RawSeqEntry) -> bool + Sync,
{
    let num_singletons = num_seqs.saturating_sub(multi_end);
    if num_singletons >= 65_536 {
        let target_chunks = (rayon::current_num_threads() * 4).clamp(8, 64);
        let base_aligned = multi_end & !0xFFFF;
        let total_span = num_seqs - base_aligned;
        let chunk_len = total_span
            .div_ceil(target_chunks)
            .max(65_536)
            .next_multiple_of(65_536);
        (0..total_span.div_ceil(chunk_len))
            .into_par_iter()
            .map(|c_idx| {
                let s = (base_aligned + c_idx * chunk_len).max(multi_end);
                let e = (base_aligned + (c_idx + 1) * chunk_len).min(num_seqs);
                filter_singletons_cluster_and_seq_shard(
                    seq_lens,
                    s,
                    e,
                    multi_end,
                    num_multi_clusters,
                    cluster_pred,
                    seq_pred,
                )
            })
            .reduce(RoaringBitmap::new, merge_disjoint_roaring_pair)
    } else {
        filter_singletons_cluster_and_seq_shard(
            seq_lens,
            multi_end,
            num_seqs,
            multi_end,
            num_multi_clusters,
            cluster_pred,
            seq_pred,
        )
    }
}

#[inline]
fn filter_singletons_cluster_and_seq_candidates<FC, FS>(
    seq_lens: &[u16],
    base: &RoaringBitmap,
    multi_end: u64,
    num_seqs: u64,
    num_multi_clusters: usize,
    cluster_pred: &FC,
    seq_pred: &FS,
) -> RoaringBitmap
where
    FC: Fn(ClusterId, &RawClusterMeta) -> bool,
    FS: Fn(SeqId, &RawSeqEntry) -> bool,
{
    let mut local_bm = RoaringBitmap::new();
    let Ok(start_u32) = u32::try_from(multi_end) else {
        return local_bm;
    };
    let mut iter = base.iter();
    iter.advance_to(start_u32);
    let mut run_start = 0u32;
    let mut run_end = 0u32;
    for raw_seq_id in iter {
        if u64::from(raw_seq_id) >= num_seqs {
            break;
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "64-bit host usize can represent all sequence ranks"
        )]
        let rank = (u64::from(raw_seq_id) - multi_end) as usize;
        let Some(&seq_len) = seq_lens.get(raw_seq_id as usize) else {
            continue;
        };
        #[expect(
            clippy::cast_possible_truncation,
            reason = "ClusterDir count is bounded by u32::MAX"
        )]
        let (Some(cluster_id), Some(seq_id)) = (
            ClusterId::new((num_multi_clusters + rank) as u32),
            SeqId::new(raw_seq_id),
        ) else {
            continue;
        };
        let cmeta = singleton_cluster_meta(raw_seq_id, seq_len);
        if !cluster_pred(cluster_id, &cmeta) {
            continue;
        }
        let entry = singleton_seq_entry(seq_len);
        if seq_pred(seq_id, &entry) {
            extend_or_flush_run(
                &mut local_bm,
                &mut run_start,
                &mut run_end,
                raw_seq_id,
                raw_seq_id.saturating_add(1),
            );
        }
    }
    if run_start < run_end {
        local_bm.insert_range(run_start..run_end);
    }
    local_bm
}

/// Reduces a vector of pairwise-disjoint `RoaringBitmap` shards ordered by ascending `SeqId`
/// into a single `RoaringBitmap` via `roaring::MultiOps::symmetric_difference` (`INV-MONOTONIC-SHARD-REDUCE`).
///
/// Because the shards cover mutually disjoint sequence ID intervals (`S_i \cap S_j = \emptyset`),
/// their symmetric difference is mathematically identical to their union while preserving iterator
/// order and appending containers at the tail in amortized $O(1)$ without $O(C)$ cardinality scans
/// or $O(K \cdot M)$ front-insertion container shifts.
#[cfg(test)]
#[inline]
fn reduce_disjoint_roaring_shards(shards: Vec<RoaringBitmap>) -> RoaringBitmap {
    shards
        .into_iter()
        .fold(RoaringBitmap::new(), merge_disjoint_roaring_pair)
}

/// Merges two disjoint `RoaringBitmap` shards (`lhs` and `rhs` with strictly non-overlapping
/// value ranges or disjoint sets) while avoiding quadratic `Vec::insert` shifts on non-overlapping
/// container keys (`INV-DISJOINT-SHARD-MERGE-2`).
#[inline]
#[must_use]
pub fn merge_disjoint_roaring_pair(mut lhs: RoaringBitmap, rhs: RoaringBitmap) -> RoaringBitmap {
    if lhs.is_empty() {
        return rhs;
    }
    if rhs.is_empty() {
        return lhs;
    }
    let has_boundary_overlap = lhs
        .max()
        .zip(rhs.min())
        .is_some_and(|(max_a, min_b)| (max_a >> 16) == (min_b >> 16));
    let lhs_containers = lhs
        .max()
        .zip(lhs.min())
        .map_or(1, |(hi, lo)| u64::from((hi >> 16) - (lo >> 16)) + 1);
    if !has_boundary_overlap || lhs.len() > lhs_containers * 4_096 {
        [lhs, rhs].symmetric_difference()
    } else if lhs.len() >= rhs.len() {
        lhs |= rhs;
        lhs
    } else {
        lhs |= &rhs;
        lhs
    }
}

/// Coalesces contiguous `SeqId` intervals (`[run_start..run_end)`) and 64-sequence SIMD bitmasks
/// into an L1-resident `65,536`-bit (`[u64; 1024]` = `8 KiB`) 16-bit Roaring container buffer
/// flushed via `RoaringBitmap::from_lsb0_bytes` (`INV-ROARING-LSB0-BLOCK-FLUSH`,
/// `INV-ROARING-INTRA-BLOCK-COALESCE`, & `INV-ROARING-DIRTY-WORD-BOUNDS`).
///
/// Guarantees that each `65,536`-sequence container key `(seq_id >> 16) as u16` is flushed at most
/// once in strictly ascending container-key order, scanning and zeroing only the active dirty word
/// slice `block_words[dirty_word_min..=dirty_word_max]`.
struct RoaringRunAccumulator {
    fragments: Vec<RoaringBitmap>,
    run_bm: RoaringBitmap,
    run_start: u32,
    run_end: u32,
    block_key: u16,
    block_dirty: bool,
    dirty_word_min: usize,
    dirty_word_max: usize,
    block_words: [u64; 1024],
}

impl RoaringRunAccumulator {
    #[inline]
    fn new() -> Self {
        Self {
            fragments: Vec::new(),
            run_bm: RoaringBitmap::new(),
            run_start: 0,
            run_end: 0,
            block_key: 0,
            block_dirty: false,
            dirty_word_min: 1024,
            dirty_word_max: 0,
            block_words: [0u64; 1024],
        }
    }

    #[inline]
    fn mark_dirty_range(&mut self, first_word: usize, last_word: usize) {
        if self.block_dirty {
            self.dirty_word_min = self.dirty_word_min.min(first_word);
            self.dirty_word_max = self.dirty_word_max.max(last_word);
        } else {
            self.dirty_word_min = first_word;
            self.dirty_word_max = last_word;
            self.block_dirty = true;
        }
    }

    #[inline]
    fn or_block_word(&mut self, word_idx: usize, bits: u64) {
        self.block_words[word_idx] |= bits;
        self.mark_dirty_range(word_idx, word_idx);
    }

    #[inline]
    fn set_block_bit_range(&mut self, bit_start: usize, bit_end: usize) {
        if bit_start >= bit_end || bit_end > 65_536 {
            return;
        }
        let first_word = bit_start >> 6;
        let last_word = (bit_end - 1) >> 6;
        self.mark_dirty_range(first_word, last_word);
        let start_bit = bit_start & 63;
        let end_bit = bit_end & 63;
        let first_mask = u64::MAX << start_bit;
        let last_mask = if end_bit == 0 {
            u64::MAX
        } else {
            (1u64 << end_bit) - 1
        };
        if first_word == last_word {
            self.block_words[first_word] |= first_mask & last_mask;
        } else {
            self.block_words[first_word] |= first_mask;
            self.block_words[first_word + 1..last_word].fill(u64::MAX);
            self.block_words[last_word] |= last_mask;
        }
    }

    #[inline]
    fn flush_pending_run(&mut self) {
        if self.run_start < self.run_end {
            flush_monotonic_run(&mut self.run_bm, self.run_start, self.run_end);
            self.run_start = 0;
            self.run_end = 0;
        }
    }

    #[inline]
    fn flush_active_block(&mut self) {
        if !self.block_dirty {
            return;
        }
        let min_w = self.dirty_word_min;
        let max_w = self.dirty_word_max;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "min_w < 1024 fits in u32 without truncation"
        )]
        let base_seq = (u32::from(self.block_key) << 16) + (min_w as u32) * 64;
        let dirty_words = &mut self.block_words[min_w..=max_w];
        let bytes: &[u8] = bytemuck::cast_slice(dirty_words);
        let block_bm = RoaringBitmap::from_lsb0_bytes(base_seq, bytes);
        if !block_bm.is_empty() {
            self.fragments.push(block_bm);
        }
        dirty_words.fill(0);
        self.block_dirty = false;
        self.dirty_word_min = 1024;
        self.dirty_word_max = 0;
    }

    #[inline]
    fn prepare_block_for_key(&mut self, key: u16) {
        let key_base_seq = u32::from(key) << 16;
        let mut fold_range: Option<(usize, usize)> = None;
        if self.run_start < self.run_end {
            if self.run_start < key_base_seq {
                let prefix_end = self.run_end.min(key_base_seq);
                flush_monotonic_run(&mut self.run_bm, self.run_start, prefix_end);
            }
            if self.run_end > key_base_seq {
                let in_key_start = self.run_start.max(key_base_seq);
                let bit_start = (in_key_start - key_base_seq) as usize;
                let bit_end = ((self.run_end - key_base_seq) as usize).min(65_536);
                if bit_start < bit_end {
                    fold_range = Some((bit_start, bit_end));
                }
            }
            self.run_start = 0;
            self.run_end = 0;
        }
        if self.block_dirty && self.block_key != key {
            self.flush_active_block();
        }
        if !self.block_dirty {
            self.block_key = key;
        }
        if let Some((bit_start, bit_end)) = fold_range {
            self.set_block_bit_range(bit_start, bit_end);
        }
    }

    #[inline]
    fn push_id(&mut self, raw_id: u32) {
        self.push_range(raw_id, raw_id.saturating_add(1));
    }

    #[inline]
    fn push_range(&mut self, mut start: u32, end: u32) {
        if start >= end {
            return;
        }
        if self.block_dirty {
            let block_start_seq = u32::from(self.block_key) << 16;
            let block_end_seq = (u32::from(self.block_key) + 1) << 16;
            if start >= block_start_seq && start < block_end_seq {
                let in_block_end = end.min(block_end_seq);
                self.set_block_bit_range(
                    (start - block_start_seq) as usize,
                    (in_block_end - block_start_seq) as usize,
                );
                if end <= block_end_seq {
                    return;
                }
                start = block_end_seq;
            }
            self.flush_active_block();
        }
        if self.run_start < self.run_end {
            if start == self.run_end {
                self.run_end = end;
                return;
            }
            let start_key = (start >> 16) as u16;
            let prev_end_key = ((self.run_end - 1) >> 16) as u16;
            if start_key == prev_end_key {
                self.prepare_block_for_key(start_key);
                let block_start_seq = u32::from(start_key) << 16;
                let block_end_seq = (u32::from(start_key) + 1) << 16;
                let in_block_end = end.min(block_end_seq);
                self.set_block_bit_range(
                    (start - block_start_seq) as usize,
                    (in_block_end - block_start_seq) as usize,
                );
                if end <= block_end_seq {
                    return;
                }
                start = block_end_seq;
                self.flush_active_block();
            } else {
                flush_monotonic_run(&mut self.run_bm, self.run_start, self.run_end);
            }
        }
        self.run_start = start;
        self.run_end = end;
    }

    #[inline]
    fn push_chunk64_mask(&mut self, cur: usize, mask: u64) {
        if mask == 0 {
            return;
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "SeqDir count is bounded by u32::MAX, so (cur >> 16) fits in u16"
        )]
        let key = (cur >> 16) as u16;
        self.prepare_block_for_key(key);
        let bit_in_container = cur & 0xFFFF;
        let word_idx = bit_in_container >> 6;
        let bit_shift = bit_in_container & 63;

        if bit_shift == 0 {
            self.or_block_word(word_idx, mask);
        } else {
            self.or_block_word(word_idx, mask << bit_shift);
            let hi_bits = mask >> (64 - bit_shift);
            if hi_bits != 0 {
                if word_idx + 1 < 1024 {
                    self.or_block_word(word_idx + 1, hi_bits);
                } else {
                    self.flush_active_block();
                    self.block_key = key.wrapping_add(1);
                    self.or_block_word(0, hi_bits);
                }
            }
        }
    }

    #[inline]
    fn flush_seq_len_bounds_span(
        &mut self,
        seq_lens: &[u16],
        lo: u16,
        hi: u16,
        span_start: usize,
        span_end: usize,
    ) {
        if lo > hi {
            return;
        }
        let mut cur = span_start;
        while cur < span_end {
            let max_to_align = (64 - (cur & 63)) & 63;
            let step_limit = if max_to_align == 0 { 64 } else { max_to_align };
            let n = (span_end - cur).min(step_limit);
            let valid_mask = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
            let mask = if let Some(chunk) = seq_lens.get(cur..).and_then(|s| s.first_chunk::<64>())
            {
                eval_u16_range_mask64_exact(chunk, lo, hi) & valid_mask
            } else {
                eval_u16_range_mask64(&seq_lens[cur..cur + n], lo, hi)
            };
            if mask != 0 {
                self.push_chunk64_mask(cur, mask);
            }
            cur += n;
        }
    }

    #[inline]
    fn flush_soa_biophys_span(
        &mut self,
        soa: &SoaBiophysView<'_>,
        seq_lens: &[u16],
        cfg: SoaBiophysScanConfig<'_>,
        span_start: usize,
        span_end: usize,
    ) {
        let preds = cfg.compiled_biophys;
        let len_bounds = cfg.seq_len_bounds;
        let mut cur = span_start;
        while cur < span_end {
            let max_to_align = (64 - (cur & 63)) & 63;
            let step_limit = if max_to_align == 0 { 64 } else { max_to_align };
            let n = (span_end - cur).min(step_limit);
            let mut mask = soa.evaluate_chunk64(preds, seq_lens, cur, n);
            if mask != 0 {
                if let Some((lo, hi)) = len_bounds {
                    mask &= if lo > hi {
                        0
                    } else if let Some(chunk) =
                        seq_lens.get(cur..).and_then(|s| s.first_chunk::<64>())
                    {
                        eval_u16_range_mask64_exact(chunk, lo, hi)
                    } else {
                        eval_u16_range_mask64(&seq_lens[cur..cur + n], lo, hi)
                    };
                }
                if mask != 0 {
                    self.push_chunk64_mask(cur, mask);
                }
            }
            cur += n;
        }
    }

    #[inline]
    fn finish(mut self) -> RoaringBitmap {
        self.flush_pending_run();
        self.flush_active_block();
        if self.fragments.is_empty() {
            return self.run_bm;
        }
        let mut bm = match self.fragments.len() {
            1 => self.fragments.pop().unwrap_or_default(),
            _ => self.fragments.symmetric_difference(),
        };
        if !self.run_bm.is_empty() {
            bm |= self.run_bm;
        }
        bm
    }
}

#[inline]
fn flush_monotonic_run(bm: &mut RoaringBitmap, start: u32, end: u32) {
    if start.saturating_add(1) == end {
        if bm.try_push(start).is_err() {
            bm.insert(start);
        }
    } else if start < end {
        bm.insert_range(start..end);
    }
}

/// Shared read-only index and planar [`SoaBiophysView`] context for two-level cluster zone + `SeqDir` scans.
#[derive(Copy, Clone)]
struct ClusterZoneScanCtx<'a> {
    view: &'a PinnedIndexView<'a>,
    soa: &'a SoaBiophysView<'a>,
    seq_lens: &'a [u16],
    cfg: SoaBiophysScanConfig<'a>,
}

/// Cluster slice and stride parameters for candidate-restricted galloping scans.
#[derive(Copy, Clone)]
struct ClusterGallopSlice<'a> {
    cluster_slice: &'a [RawClusterMeta],
    zone_slice: &'a [RawClusterBiophysZone],
    base_c: usize,
    stride: &'a [u32],
    chunk_start_seq: u32,
    chunk_end_seq: u64,
}

/// Pre-resolved cluster member metadata and lookahead hint for [`VaultReader::decode_resolved_member_with_cluster_cache`].
#[derive(Copy, Clone, Debug)]
pub struct ResolvedMemberDecodeTarget<'a> {
    pub cluster_id: ClusterId,
    pub cluster_meta: &'a RawClusterMeta,
    pub entry: &'a RawSeqEntry,
    pub role: ClusterMemberRole,
    pub has_more_in_cluster: bool,
}

/// Cluster slice and stride parameters for non-zone candidate-restricted galloping scans.
#[derive(Copy, Clone)]
struct ClusterOnlyGallopSlice<'a> {
    cluster_slice: &'a [RawClusterMeta],
    base_c: usize,
    stride: &'a [u32],
    chunk_start_seq: u32,
    chunk_end_seq: u64,
}

#[inline]
#[expect(
    clippy::cast_possible_truncation,
    reason = "SeqDir and ClusterDir counts are bounded by u32::MAX on 64-bit host"
)]
fn filter_singletons_zone_and_seq_shard<FC, FS>(
    ctx: ClusterZoneScanCtx<'_>,
    shard_start: usize,
    shard_end: usize,
    cluster_pred: &FC,
    seq_pred: &FS,
) -> RoaringBitmap
where
    FC: Fn(ClusterId, &RawClusterMeta) -> bool,
    FS: Fn(SeqId, &RawSeqEntry) -> bool,
{
    let seq_lens = ctx.seq_lens;
    let soa = ctx.soa;
    let cfg = ctx.cfg;
    let multi_end = ctx.view.header().multi_member_seq_end as usize;
    let num_multi_clusters = ctx.view.header().num_multi_clusters as usize;
    let mut acc = RoaringRunAccumulator::new();
    if cfg.singleton_needs_pred() {
        let mut cur = shard_start;
        while cur < shard_end {
            let n = (shard_end - cur).min(64);
            let mut mask = soa.evaluate_chunk64(cfg.compiled_biophys, seq_lens, cur, n);
            if mask != 0
                && let Some((lo, hi)) = cfg.seq_len_bounds
            {
                mask &= eval_u16_range_mask64(&seq_lens[cur..cur + n], lo, hi);
            }
            while mask != 0 {
                let bit = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let abs_idx = cur + bit;
                let rank = abs_idx - multi_end;
                let seq_len = seq_lens[abs_idx];
                let raw_seq_id = abs_idx as u32;
                let (Some(cluster_id), Some(seq_id)) = (
                    ClusterId::new((num_multi_clusters + rank) as u32),
                    SeqId::new(raw_seq_id),
                ) else {
                    continue;
                };
                if cfg.has_cluster_pred()
                    && !cluster_pred(cluster_id, &singleton_cluster_meta(raw_seq_id, seq_len))
                {
                    continue;
                }
                if cfg.has_seq_pred() && !seq_pred(seq_id, &singleton_seq_entry(seq_len)) {
                    continue;
                }
                acc.push_id(raw_seq_id);
            }
            cur += n;
        }
    } else {
        acc.flush_soa_biophys_span(soa, seq_lens, cfg, shard_start, shard_end);
    }
    acc.finish()
}

#[inline]
#[expect(
    clippy::cast_possible_truncation,
    reason = "multi_member_seq_end fits in usize on 64-bit host"
)]
fn filter_singletons_zone_and_seq_full<FC, FS>(
    ctx: ClusterZoneScanCtx<'_>,
    cluster_pred: &FC,
    seq_pred: &FS,
) -> RoaringBitmap
where
    FC: Fn(ClusterId, &RawClusterMeta) -> bool + Sync,
    FS: Fn(SeqId, &RawSeqEntry) -> bool + Sync,
{
    let multi_end = ctx.view.header().multi_member_seq_end as usize;
    let num_seqs = ctx.seq_lens.len();
    let num_singletons = num_seqs.saturating_sub(multi_end);
    if num_singletons >= 65_536 {
        let target_chunks = (rayon::current_num_threads() * 4).clamp(8, 64);
        let base_aligned = multi_end & !0xFFFF;
        let total_span = num_seqs - base_aligned;
        let chunk_len = total_span
            .div_ceil(target_chunks)
            .max(65_536)
            .next_multiple_of(65_536);
        (0..total_span.div_ceil(chunk_len))
            .into_par_iter()
            .map(|c_idx| {
                let s = (base_aligned + c_idx * chunk_len).max(multi_end);
                let e = (base_aligned + (c_idx + 1) * chunk_len).min(num_seqs);
                filter_singletons_zone_and_seq_shard(ctx, s, e, cluster_pred, seq_pred)
            })
            .reduce(RoaringBitmap::new, merge_disjoint_roaring_pair)
    } else {
        filter_singletons_zone_and_seq_shard(ctx, multi_end, num_seqs, cluster_pred, seq_pred)
    }
}

#[inline]
#[expect(
    clippy::cast_possible_truncation,
    reason = "ClusterDir count and 64-bit host sequence ranks fit in u32/usize"
)]
fn filter_singletons_zone_and_seq_candidates<FC, FS>(
    ctx: ClusterZoneScanCtx<'_>,
    base: &RoaringBitmap,
    cluster_pred: &FC,
    seq_pred: &FS,
) -> RoaringBitmap
where
    FC: Fn(ClusterId, &RawClusterMeta) -> bool,
    FS: Fn(SeqId, &RawSeqEntry) -> bool,
{
    let seq_lens = ctx.seq_lens;
    let soa = ctx.soa;
    let cfg = ctx.cfg;
    let multi_end = ctx.view.header().multi_member_seq_end;
    let num_seqs = seq_lens.len() as u64;
    let num_multi_clusters = ctx.view.header().num_multi_clusters as usize;
    let mut local_bm = RoaringBitmap::new();
    let Ok(start_u32) = u32::try_from(multi_end) else {
        return local_bm;
    };
    let mut iter = base.iter();
    iter.advance_to(start_u32);
    let mut run_start = 0u32;
    let mut run_end = 0u32;
    for raw_seq_id in iter {
        if u64::from(raw_seq_id) >= num_seqs {
            break;
        }
        let abs_idx = raw_seq_id as usize;
        let Some(&seq_len) = seq_lens.get(abs_idx) else {
            continue;
        };
        if !cfg.matches_seq_len(seq_len) {
            continue;
        }
        if cfg.singleton_needs_pred() {
            let rank = (u64::from(raw_seq_id) - multi_end) as usize;
            let (Some(cluster_id), Some(seq_id)) = (
                ClusterId::new((num_multi_clusters + rank) as u32),
                SeqId::new(raw_seq_id),
            ) else {
                continue;
            };
            if cfg.has_cluster_pred()
                && !cluster_pred(cluster_id, &singleton_cluster_meta(raw_seq_id, seq_len))
            {
                continue;
            }
            if cfg.has_seq_pred() && !seq_pred(seq_id, &singleton_seq_entry(seq_len)) {
                continue;
            }
        }
        if soa.evaluate_member(cfg.compiled_biophys, abs_idx, seq_len) {
            extend_or_flush_run(
                &mut local_bm,
                &mut run_start,
                &mut run_end,
                raw_seq_id,
                raw_seq_id.saturating_add(1),
            );
        }
    }
    if run_start < run_end {
        local_bm.insert_range(run_start..run_end);
    }
    local_bm
}

#[inline]
fn filter_cluster_slice_full<F>(
    cluster_slice: &[RawClusterMeta],
    base_c: usize,
    pred: &F,
) -> RoaringBitmap
where
    F: Fn(ClusterId, &RawClusterMeta) -> bool,
{
    let mut local_bm = RoaringBitmap::new();
    let mut run_start = 0u32;
    let mut run_end = 0u32;
    for (rel_idx, cmeta) in cluster_slice.iter().enumerate() {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "ClusterDir count is bounded by u32::MAX"
        )]
        if let Some(cluster_id) = ClusterId::new((base_c + rel_idx) as u32)
            && pred(cluster_id, cmeta)
        {
            let range = cmeta.seq_id_range();
            if range.start < range.end {
                if run_start < run_end && range.start == run_end {
                    run_end = range.end;
                } else {
                    if run_start < run_end {
                        local_bm.insert_range(run_start..run_end);
                    }
                    run_start = range.start;
                    run_end = range.end;
                }
            }
        }
    }
    if run_start < run_end {
        local_bm.insert_range(run_start..run_end);
    }
    local_bm
}

#[inline]
fn filter_cluster_and_seq_slice_full<FC, FS>(
    cluster_slice: &[RawClusterMeta],
    base_c: usize,
    view: &PinnedIndexView<'_>,
    cluster_pred: &FC,
    seq_pred: &FS,
) -> RoaringBitmap
where
    FC: Fn(ClusterId, &RawClusterMeta) -> bool,
    FS: Fn(SeqId, &RawSeqEntry) -> bool,
{
    let mut local_bm = RoaringBitmap::new();
    let mut run_start = 0u32;
    let mut run_end = 0u32;
    for (rel_idx, cmeta) in cluster_slice.iter().enumerate() {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "ClusterDir count is bounded by u32::MAX"
        )]
        if let Some(cluster_id) = ClusterId::new((base_c + rel_idx) as u32)
            && cluster_pred(cluster_id, cmeta)
        {
            let range = cmeta.seq_id_range();
            for raw_id in range {
                if let Some(seq_id) = SeqId::new(raw_id)
                    && let Some(entry) =
                        view.seq_entry_in_cluster(cluster_id, cmeta.first_seq_id, seq_id)
                    && seq_pred(seq_id, &entry)
                {
                    if run_start < run_end && raw_id == run_end {
                        run_end = raw_id.saturating_add(1);
                    } else {
                        if run_start < run_end {
                            local_bm.insert_range(run_start..run_end);
                        }
                        run_start = raw_id;
                        run_end = raw_id.saturating_add(1);
                    }
                }
            }
        }
    }
    if run_start < run_end {
        local_bm.insert_range(run_start..run_end);
    }
    local_bm
}

#[inline]
fn filter_cluster_and_seq_slice_gallop<FC, FS>(
    slice: ClusterOnlyGallopSlice<'_>,
    view: &PinnedIndexView<'_>,
    base: &RoaringBitmap,
    cluster_pred: &FC,
    seq_pred: &FS,
) -> RoaringBitmap
where
    FC: Fn(ClusterId, &RawClusterMeta) -> bool,
    FS: Fn(SeqId, &RawSeqEntry) -> bool,
{
    let cluster_slice = slice.cluster_slice;
    let base_c = slice.base_c;
    let stride = slice.stride;
    let chunk_start_seq = slice.chunk_start_seq;
    let chunk_end_seq = slice.chunk_end_seq;
    let mut local_bm = RoaringBitmap::new();
    let mut run_start = 0u32;
    let mut run_end = 0u32;
    let mut cur_rel_c = 0usize;
    let mut iter = base.iter();
    if chunk_start_seq > 0 {
        iter.advance_to(chunk_start_seq);
    }
    let mut pending_seq = iter.next();
    while let Some(raw_seq_id) = pending_seq {
        if u64::from(raw_seq_id) >= chunk_end_seq {
            break;
        }
        let Some((rel_c, cmeta)) =
            advance_cluster_gallop(cluster_slice, stride, &mut cur_rel_c, raw_seq_id)
        else {
            break;
        };
        let next_seq = u64::from(cmeta.first_seq_id) + u64::from(cmeta.member_count);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "ClusterDir count is bounded by u32::MAX"
        )]
        let Some(cluster_id) = ClusterId::new((base_c + rel_c) as u32) else {
            break;
        };
        let cluster_matches = cluster_pred(cluster_id, cmeta);

        if cluster_matches {
            let member_limit = next_seq.min(chunk_end_seq);
            let mut cur_seq = raw_seq_id;
            loop {
                if let Some(seq_id) = SeqId::new(cur_seq)
                    && let Some(entry) =
                        view.seq_entry_in_cluster(cluster_id, cmeta.first_seq_id, seq_id)
                    && seq_pred(seq_id, &entry)
                {
                    if run_start < run_end && cur_seq == run_end {
                        run_end = cur_seq.saturating_add(1);
                    } else {
                        if run_start < run_end {
                            local_bm.insert_range(run_start..run_end);
                        }
                        run_start = cur_seq;
                        run_end = cur_seq.saturating_add(1);
                    }
                }
                match iter.next() {
                    Some(next_cand) if u64::from(next_cand) < member_limit => {
                        cur_seq = next_cand;
                    }
                    other => {
                        pending_seq = other;
                        break;
                    }
                }
            }
        } else {
            pending_seq = advance_iter_past_cluster(&mut iter, next_seq);
        }
    }
    if run_start < run_end {
        local_bm.insert_range(run_start..run_end);
    }
    local_bm
}

const PARALLEL_CANDIDATE_GALLOP_MIN_SEQS: u64 = 4_096;

const MAX_LINEAR_CLUSTER_SKIP_SEQS: u64 = 64;

#[inline]
fn advance_iter_past_cluster(iter: &mut roaring::bitmap::Iter<'_>, next_seq: u64) -> Option<u32> {
    let first_cand = iter.next()?;
    if u64::from(first_cand) >= next_seq {
        return Some(first_cand);
    }
    advance_iter_past_cluster_from(iter, first_cand, next_seq)
}

#[inline]
fn advance_iter_past_cluster_from(
    iter: &mut roaring::bitmap::Iter<'_>,
    cur_seq: u32,
    next_seq: u64,
) -> Option<u32> {
    let remaining = next_seq.saturating_sub(u64::from(cur_seq));
    if remaining <= MAX_LINEAR_CLUSTER_SKIP_SEQS {
        loop {
            let next_cand = iter.next()?;
            if u64::from(next_cand) >= next_seq {
                return Some(next_cand);
            }
        }
    }
    for _ in 0..8 {
        let next_cand = iter.next()?;
        if u64::from(next_cand) >= next_seq {
            return Some(next_cand);
        }
    }
    let next_u32 = u32::try_from(next_seq).ok()?;
    iter.advance_to(next_u32);
    iter.next()
}

#[inline]
fn chunk_has_candidates(base_bm: &RoaringBitmap, chunk_start_seq: u32, chunk_end_seq: u64) -> bool {
    let end_u32 = u32::try_from(chunk_end_seq).unwrap_or(u32::MAX);
    chunk_start_seq < end_u32 && base_bm.range_cardinality(chunk_start_seq..end_u32) > 0
}

const DUMMY_SEQ_ENTRY: RawSeqEntry = RawSeqEntry {
    local_delta_len: 0,
    seq_len: 0,
    pct_id_to_centroid: 100,
    cov_to_centroid: 100,
};

#[inline]
fn extend_or_flush_run(
    bm: &mut RoaringBitmap,
    run_start: &mut u32,
    run_end: &mut u32,
    start: u32,
    end: u32,
) {
    if start < end {
        if *run_start < *run_end && start == *run_end {
            *run_end = end;
        } else {
            if *run_start < *run_end {
                flush_monotonic_run(bm, *run_start, *run_end);
            }
            *run_start = start;
            *run_end = end;
        }
    }
}

#[inline]
fn scan_cluster_zone_centroids_only<FC, FS>(
    cluster_slice: &[RawClusterMeta],
    base_c: usize,
    ctx: ClusterZoneScanCtx<'_>,
    cluster_pred: &FC,
    seq_pred: &FS,
) -> RoaringBitmap
where
    FC: Fn(ClusterId, &RawClusterMeta) -> bool,
    FS: Fn(SeqId, &RawSeqEntry) -> bool,
{
    let mut acc = RoaringRunAccumulator::new();
    let cfg = ctx.cfg;
    for (rel_idx, cmeta) in cluster_slice.iter().enumerate() {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "ClusterDir count is bounded by u32::MAX"
        )]
        let Some(cluster_id) = ClusterId::new((base_c + rel_idx) as u32) else {
            continue;
        };
        if cfg.has_cluster_pred() && !cluster_pred(cluster_id, cmeta) {
            continue;
        }
        if !cfg.matches_seq_len(cmeta.centroid_len) {
            continue;
        }
        let raw_id = cmeta.first_seq_id;
        let abs_idx = raw_id as usize;
        let Some(seq_id) = SeqId::new(raw_id) else {
            continue;
        };
        if cfg.has_seq_pred() && !seq_pred(seq_id, &singleton_seq_entry(cmeta.centroid_len)) {
            continue;
        }
        if cfg.compiled_biophys.is_empty()
            || ctx
                .soa
                .evaluate_member(cfg.compiled_biophys, abs_idx, cmeta.centroid_len)
        {
            acc.push_id(raw_id);
        }
    }
    acc.finish()
}

#[inline]
fn scan_cluster_zone_member_chunks64<FS>(
    cluster_id: ClusterId,
    cmeta: &RawClusterMeta,
    zone_all_match: bool,
    ctx: ClusterZoneScanCtx<'_>,
    seq_pred: &FS,
    acc: &mut RoaringRunAccumulator,
) where
    FS: Fn(SeqId, &RawSeqEntry) -> bool,
{
    let range = cmeta.seq_id_range();
    let start_idx = range.start as usize;
    let end_idx = (range.end as usize).min(ctx.seq_lens.len());
    let needs_deltas = ctx.cfg.needs_member_deltas();
    let len_bounds = ctx.cfg.seq_len_bounds;
    let mut cur = start_idx;
    while cur < end_idx {
        let n = (end_idx - cur).min(64);
        let mut mask = if zone_all_match {
            if n == 64 { u64::MAX } else { (1u64 << n) - 1 }
        } else {
            ctx.soa
                .evaluate_chunk64(ctx.cfg.compiled_biophys, ctx.seq_lens, cur, n)
        };
        if mask != 0
            && let Some((lo, hi)) = len_bounds
        {
            mask &= eval_u16_range_mask64(&ctx.seq_lens[cur..cur + n], lo, hi);
        }
        while mask != 0 {
            let bit = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let abs_idx = cur + bit;
            #[expect(
                clippy::cast_possible_truncation,
                reason = "SeqDir count is bounded by u32::MAX"
            )]
            let raw_id = abs_idx as u32;
            let Some(seq_id) = SeqId::new(raw_id) else {
                continue;
            };
            let entry = if needs_deltas {
                ctx.view
                    .seq_entry_in_cluster(cluster_id, cmeta.first_seq_id, seq_id)
                    .unwrap_or(DUMMY_SEQ_ENTRY)
            } else {
                RawSeqEntry {
                    seq_len: ctx.seq_lens[abs_idx],
                    ..DUMMY_SEQ_ENTRY
                }
            };
            if seq_pred(seq_id, &entry) {
                acc.push_id(raw_id);
            }
        }
        cur += n;
    }
}

#[inline]
fn filter_cluster_zone_and_seq_slice_full<FC, FS>(
    cluster_slice: &[RawClusterMeta],
    zone_slice: &[RawClusterBiophysZone],
    base_c: usize,
    ctx: ClusterZoneScanCtx<'_>,
    cluster_pred: &FC,
    seq_pred: &FS,
) -> RoaringBitmap
where
    FC: Fn(ClusterId, &RawClusterMeta) -> bool,
    FS: Fn(SeqId, &RawSeqEntry) -> bool,
{
    let cfg = ctx.cfg;
    if cfg.only_centroids() {
        return scan_cluster_zone_centroids_only(
            cluster_slice,
            base_c,
            ctx,
            cluster_pred,
            seq_pred,
        );
    }

    let mut acc = RoaringRunAccumulator::new();
    let mut some_start = 0usize;
    let mut some_end = 0usize;
    let flush_pending_some = |acc: &mut RoaringRunAccumulator, s: &mut usize, e: &mut usize| {
        if *s < *e {
            acc.flush_soa_biophys_span(ctx.soa, ctx.seq_lens, cfg, *s, *e);
            *s = 0;
            *e = 0;
        }
    };

    for (rel_idx, (cmeta, zone)) in cluster_slice.iter().zip(zone_slice.iter()).enumerate() {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "ClusterDir count is bounded by u32::MAX"
        )]
        let Some(cluster_id) = ClusterId::new((base_c + rel_idx) as u32) else {
            continue;
        };
        if cfg.has_cluster_pred() && !cluster_pred(cluster_id, cmeta) {
            flush_pending_some(&mut acc, &mut some_start, &mut some_end);
            continue;
        }
        let zmatch = SoaBiophysView::evaluate_zone_conjunction(cfg.compiled_biophys, zone);
        match zmatch {
            ZoneMatch::NoneMatch => {
                flush_pending_some(&mut acc, &mut some_start, &mut some_end);
            }
            ZoneMatch::AllMatch if !cfg.has_seq_pred() => {
                flush_pending_some(&mut acc, &mut some_start, &mut some_end);
                let range = cmeta.seq_id_range();
                if let Some((lo, hi)) = cfg.seq_len_bounds {
                    let start_idx = range.start as usize;
                    let end_idx = (range.end as usize).min(ctx.seq_lens.len());
                    if start_idx < end_idx {
                        acc.flush_seq_len_bounds_span(ctx.seq_lens, lo, hi, start_idx, end_idx);
                    }
                } else {
                    acc.push_range(range.start, range.end);
                }
            }
            ZoneMatch::SomeMayMatch if !cfg.has_seq_pred() => {
                let range = cmeta.seq_id_range();
                let start_idx = range.start as usize;
                let end_idx = (range.end as usize).min(ctx.seq_lens.len());
                if start_idx < end_idx {
                    if some_start < some_end && start_idx == some_end {
                        some_end = end_idx;
                    } else {
                        flush_pending_some(&mut acc, &mut some_start, &mut some_end);
                        some_start = start_idx;
                        some_end = end_idx;
                    }
                }
            }
            ZoneMatch::AllMatch | ZoneMatch::SomeMayMatch => {
                flush_pending_some(&mut acc, &mut some_start, &mut some_end);
                scan_cluster_zone_member_chunks64(
                    cluster_id,
                    cmeta,
                    zmatch == ZoneMatch::AllMatch,
                    ctx,
                    seq_pred,
                    &mut acc,
                );
            }
        }
    }
    flush_pending_some(&mut acc, &mut some_start, &mut some_end);
    acc.finish()
}

#[derive(Copy, Clone)]
struct GallopClusterMatchParams {
    cluster_id: ClusterId,
    zone_all_match: bool,
    member_limit: u64,
    first_cand: u32,
}

/// Lazily-populated 64-sequence aligned SIMD evaluation cache for [`evaluate_gallop_cluster_candidates`]
/// (`INV-GALLOP-CHUNK64-WINDOW-CACHE`).
///
/// Avoids computing a 64-sequence SIMD bitmask on sparse 64-sequence blocks (`< 8` candidates),
/// while amortizing `SoaBiophysView::evaluate_chunk64` and `eval_u16_range_mask64` across all
/// remaining candidates whenever a 64-sequence window contains a dense candidate cluster (`>= 8` hits).
#[derive(Copy, Clone)]
struct GallopChunk64Cache {
    seen_block_base: usize,
    seen_hits: u8,
    cached_block_base: usize,
    cached_mask: u64,
}

const GALLOP_CHUNK64_MIN_HITS: u8 = 8;
const GALLOP_CHUNK64_MIN_CLUSTER_MEMBERS: u32 = 32;

impl GallopChunk64Cache {
    #[inline]
    const fn new() -> Self {
        Self {
            seen_block_base: usize::MAX,
            seen_hits: 0,
            cached_block_base: usize::MAX,
            cached_mask: 0,
        }
    }

    #[inline]
    fn matches_biophys(
        &mut self,
        ctx: ClusterZoneScanCtx<'_>,
        abs_idx: usize,
        seq_len: u16,
    ) -> bool {
        let cfg = ctx.cfg;
        let block_base = abs_idx & !63;
        let bit = 1u64 << (abs_idx & 63);
        if self.cached_block_base == block_base {
            return (self.cached_mask & bit) != 0;
        }
        if self.seen_block_base == block_base {
            self.seen_hits = self.seen_hits.saturating_add(1);
            if self.seen_hits >= GALLOP_CHUNK64_MIN_HITS {
                let n = ctx.seq_lens.len().saturating_sub(block_base).min(64);
                let mask =
                    ctx.soa
                        .evaluate_chunk64(cfg.compiled_biophys, ctx.seq_lens, block_base, n);
                self.cached_block_base = block_base;
                self.cached_mask = mask;
                return (mask & bit) != 0;
            }
        } else {
            self.seen_block_base = block_base;
            self.seen_hits = 1;
        }
        ctx.soa
            .evaluate_member(cfg.compiled_biophys, abs_idx, seq_len)
    }
}

struct GallopScanState {
    acc: RoaringRunAccumulator,
    chunk_cache: GallopChunk64Cache,
}

#[inline]
fn evaluate_gallop_cluster_candidates<FS>(
    params: GallopClusterMatchParams,
    cmeta: &RawClusterMeta,
    iter: &mut roaring::bitmap::Iter<'_>,
    ctx: ClusterZoneScanCtx<'_>,
    seq_pred: &FS,
    state: &mut GallopScanState,
) -> Option<u32>
where
    FS: Fn(SeqId, &RawSeqEntry) -> bool,
{
    let cfg = ctx.cfg;
    if cfg.only_centroids() {
        if params.first_cand == cmeta.first_seq_id {
            let abs_idx = params.first_cand as usize;
            if let Some(seq_id) = SeqId::new(params.first_cand)
                && cfg.matches_seq_len(cmeta.centroid_len)
                && (!cfg.has_seq_pred()
                    || seq_pred(seq_id, &singleton_seq_entry(cmeta.centroid_len)))
                && (params.zone_all_match
                    || ctx
                        .soa
                        .evaluate_member(cfg.compiled_biophys, abs_idx, cmeta.centroid_len))
            {
                state.acc.push_id(params.first_cand);
            }
        }
        return advance_iter_past_cluster_from(iter, params.first_cand, params.member_limit);
    }

    let has_seq_pred = cfg.has_seq_pred();
    let needs_deltas = cfg.needs_member_deltas();
    let use_chunk64_cache =
        !params.zone_all_match && cmeta.member_count >= GALLOP_CHUNK64_MIN_CLUSTER_MEMBERS;
    let mut cur_seq = params.first_cand;
    loop {
        let abs_idx = cur_seq as usize;
        if let Some(&seq_len) = ctx.seq_lens.get(abs_idx)
            && cfg.matches_seq_len(seq_len)
            && (params.zone_all_match
                || if use_chunk64_cache {
                    state.chunk_cache.matches_biophys(ctx, abs_idx, seq_len)
                } else {
                    ctx.soa
                        .evaluate_member(cfg.compiled_biophys, abs_idx, seq_len)
                })
            && let Some(seq_id) = SeqId::new(cur_seq)
        {
            let pass_seq = if has_seq_pred {
                let entry = if needs_deltas {
                    ctx.view
                        .seq_entry_in_cluster(params.cluster_id, cmeta.first_seq_id, seq_id)
                        .unwrap_or(DUMMY_SEQ_ENTRY)
                } else {
                    RawSeqEntry {
                        seq_len,
                        ..DUMMY_SEQ_ENTRY
                    }
                };
                seq_pred(seq_id, &entry)
            } else {
                true
            };
            if pass_seq {
                state.acc.push_id(cur_seq);
            }
        }
        match iter.next() {
            Some(next_cand) if u64::from(next_cand) < params.member_limit => {
                cur_seq = next_cand;
            }
            other => return other,
        }
    }
}

#[inline]
fn filter_cluster_zone_and_seq_slice_gallop<FC, FS>(
    slice: ClusterGallopSlice<'_>,
    ctx: ClusterZoneScanCtx<'_>,
    base: &RoaringBitmap,
    cluster_pred: &FC,
    seq_pred: &FS,
) -> RoaringBitmap
where
    FC: Fn(ClusterId, &RawClusterMeta) -> bool,
    FS: Fn(SeqId, &RawSeqEntry) -> bool,
{
    let cfg = ctx.cfg;
    let mut state = GallopScanState {
        acc: RoaringRunAccumulator::new(),
        chunk_cache: GallopChunk64Cache::new(),
    };
    let mut cur_rel_c = 0usize;
    let mut iter = base.iter();
    if slice.chunk_start_seq > 0 {
        iter.advance_to(slice.chunk_start_seq);
    }
    let mut pending_seq = iter.next();
    while let Some(raw_seq_id) = pending_seq {
        if u64::from(raw_seq_id) >= slice.chunk_end_seq {
            break;
        }
        let Some((rel_c, cmeta)) = advance_cluster_gallop(
            slice.cluster_slice,
            slice.stride,
            &mut cur_rel_c,
            raw_seq_id,
        ) else {
            break;
        };
        let Some(zone) = slice.zone_slice.get(rel_c) else {
            break;
        };
        let next_seq = u64::from(cmeta.first_seq_id) + u64::from(cmeta.member_count);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "ClusterDir count is bounded by u32::MAX"
        )]
        let Some(cluster_id) = ClusterId::new((slice.base_c + rel_c) as u32) else {
            break;
        };
        let zmatch = if cfg.has_cluster_pred() && !cluster_pred(cluster_id, cmeta) {
            ZoneMatch::NoneMatch
        } else {
            SoaBiophysView::evaluate_zone_conjunction(cfg.compiled_biophys, zone)
        };

        match zmatch {
            ZoneMatch::NoneMatch => {
                pending_seq = advance_iter_past_cluster(&mut iter, next_seq);
            }
            ZoneMatch::AllMatch
                if !cfg.has_seq_pred() && !cfg.only_centroids() && cfg.seq_len_bounds.is_none() =>
            {
                let member_limit = next_seq.min(slice.chunk_end_seq);
                let mut cur_seq = raw_seq_id;
                loop {
                    state.acc.push_id(cur_seq);
                    match iter.next() {
                        Some(next_cand) if u64::from(next_cand) < member_limit => {
                            cur_seq = next_cand;
                        }
                        other => {
                            pending_seq = other;
                            break;
                        }
                    }
                }
            }
            ZoneMatch::AllMatch | ZoneMatch::SomeMayMatch => {
                pending_seq = evaluate_gallop_cluster_candidates(
                    GallopClusterMatchParams {
                        cluster_id,
                        zone_all_match: zmatch == ZoneMatch::AllMatch,
                        member_limit: next_seq.min(slice.chunk_end_seq),
                        first_cand: raw_seq_id,
                    },
                    cmeta,
                    &mut iter,
                    ctx,
                    seq_pred,
                    &mut state,
                );
            }
        }
    }
    state.acc.finish()
}

#[inline]
fn filter_cluster_slice_gallop<F>(
    cluster_slice: &[RawClusterMeta],
    base_c: usize,
    stride: &[u32],
    base: &RoaringBitmap,
    chunk_start_seq: u32,
    chunk_end_seq: u64,
    pred: &F,
) -> RoaringBitmap
where
    F: Fn(ClusterId, &RawClusterMeta) -> bool,
{
    let mut local_bm = RoaringBitmap::new();
    let mut run_start = 0u32;
    let mut run_end = 0u32;
    let mut cur_rel_c = 0usize;
    let mut iter = base.iter();
    if chunk_start_seq > 0 {
        iter.advance_to(chunk_start_seq);
    }
    let mut pending_seq = iter.next();
    while let Some(raw_seq_id) = pending_seq {
        if u64::from(raw_seq_id) >= chunk_end_seq {
            break;
        }
        if let Some((rel_c, cmeta)) =
            advance_cluster_gallop(cluster_slice, stride, &mut cur_rel_c, raw_seq_id)
        {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "ClusterDir count is bounded by u32::MAX"
            )]
            if let Some(cluster_id) = ClusterId::new((base_c + rel_c) as u32)
                && pred(cluster_id, cmeta)
            {
                let range = cmeta.seq_id_range();
                if range.start < range.end {
                    if run_start < run_end && range.start == run_end {
                        run_end = range.end;
                    } else {
                        if run_start < run_end {
                            local_bm.insert_range(run_start..run_end);
                        }
                        run_start = range.start;
                        run_end = range.end;
                    }
                }
            }
            let next_seq = u64::from(cmeta.first_seq_id) + u64::from(cmeta.member_count);
            pending_seq = advance_iter_past_cluster(&mut iter, next_seq);
        } else {
            break;
        }
    }
    if run_start < run_end {
        local_bm.insert_range(run_start..run_end);
    }
    local_bm
}

/// Resolves the cluster containing `raw_seq_id` starting from the monotonic cursor `*cur_c`
/// using L1-cache exponential (galloping) search (`O(log(Δc))`).
///
/// Advances `*cur_c` to `c + 1` upon match so subsequent unskipped `raw_seq_id`s in the
/// immediately adjacent cluster `c + 1` resolve on the very first comparison (`O(1)`).
#[inline]
fn advance_cluster_gallop<'a>(
    clusters: &'a [RawClusterMeta],
    stride_first_seq: &[u32],
    cur_c: &mut usize,
    raw_seq_id: u32,
) -> Option<(usize, &'a RawClusterMeta)> {
    if *cur_c >= clusters.len() {
        return None;
    }
    let first_meta = &clusters[*cur_c];
    if raw_seq_id < first_meta.first_seq_id {
        let idx = clusters.partition_point(|m| m.first_seq_id <= raw_seq_id);
        let c = idx.checked_sub(1)?;
        let meta = &clusters[c];
        let end = u64::from(meta.first_seq_id) + u64::from(meta.member_count);
        if u64::from(raw_seq_id) < end {
            *cur_c = c + 1;
            return Some((c, meta));
        }
        return None;
    }
    let first_end = u64::from(first_meta.first_seq_id) + u64::from(first_meta.member_count);
    if u64::from(raw_seq_id) < first_end {
        let c = *cur_c;
        *cur_c = c + 1;
        return Some((c, first_meta));
    }
    let next_c = *cur_c + 1;
    if let Some(second_meta) = clusters.get(next_c) {
        let second_end = u64::from(second_meta.first_seq_id) + u64::from(second_meta.member_count);
        if u64::from(raw_seq_id) < second_end {
            *cur_c = next_c + 1;
            return Some((next_c, second_meta));
        }
    }

    let c = if stride_first_seq.is_empty() {
        let mut lo = *cur_c;
        let mut step = 1usize;
        let mut hi = (lo + step).min(clusters.len());
        while hi < clusters.len() && clusters[hi].first_seq_id <= raw_seq_id {
            lo = hi;
            step <<= 1;
            hi = (lo + step).min(clusters.len());
        }
        let rel = clusters[lo + 1..hi].partition_point(|m| m.first_seq_id <= raw_seq_id);
        lo + rel
    } else {
        let next_stride_idx = (*cur_c / CLUSTER_STRIDE_STEP) + 1;
        if next_stride_idx < stride_first_seq.len()
            && stride_first_seq[next_stride_idx] <= raw_seq_id
        {
            let mut s_lo = next_stride_idx;
            let mut s_step = 1usize;
            let mut s_hi = (s_lo + s_step).min(stride_first_seq.len());
            while s_hi < stride_first_seq.len() && stride_first_seq[s_hi] <= raw_seq_id {
                s_lo = s_hi;
                s_step <<= 1;
                s_hi = (s_lo + s_step).min(stride_first_seq.len());
            }
            let s_rel = stride_first_seq[s_lo + 1..s_hi]
                .partition_point(|&first_id| first_id <= raw_seq_id);
            let target_stride = s_lo + s_rel;
            let c_lo = target_stride * CLUSTER_STRIDE_STEP;
            let c_hi = (c_lo + CLUSTER_STRIDE_STEP).min(clusters.len());
            let rel = clusters[c_lo + 1..c_hi].partition_point(|m| m.first_seq_id <= raw_seq_id);
            c_lo + rel
        } else {
            let mut lo = *cur_c;
            let bound = (next_stride_idx * CLUSTER_STRIDE_STEP).min(clusters.len());
            let mut step = 1usize;
            let mut hi = (lo + step).min(bound);
            while hi < bound && clusters[hi].first_seq_id <= raw_seq_id {
                lo = hi;
                step <<= 1;
                hi = (lo + step).min(bound);
            }
            let rel = clusters[lo + 1..hi].partition_point(|m| m.first_seq_id <= raw_seq_id);
            lo + rel
        }
    };

    let meta = &clusters[c];
    let end = u64::from(meta.first_seq_id) + u64::from(meta.member_count);
    if u64::from(raw_seq_id) < end {
        *cur_c = c + 1;
        Some((c, meta))
    } else {
        *cur_c = clusters.len();
        None
    }
}

fn slice_a3m_window_into(a3m_ascii: &[u8], cols: ColumnWindow, out: &mut Vec<u8>) {
    let start = cols.start.0 as usize;
    let end = usize::from(cols.end_exclusive());
    let mut ref_col = 0usize;
    for &b in a3m_ascii {
        if b.is_ascii_lowercase() {
            if ref_col > start && ref_col <= end {
                out.push(b);
            }
        } else {
            if ref_col >= start && ref_col < end {
                out.push(b);
            }
            ref_col += 1;
            if ref_col > end {
                break;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roaring_run_accumulator_matches_scalar_insert_across_container_boundaries() {
        let mut acc = RoaringRunAccumulator::new();
        let mut expected = RoaringBitmap::new();
        let mut seq_lens = vec![0u16; 140_000];
        for (i, slot) in seq_lens.iter_mut().enumerate() {
            *slot = if i % 3 == 0 || (65_500..65_600).contains(&i) {
                120
            } else {
                20
            };
            if *slot >= 80 && *slot <= 350 {
                expected.insert(u32::try_from(i).expect("fits in u32"));
            }
        }
        // Exercise unaligned spans and container boundary crossings (0..70_000 and 70_000..140_000).
        acc.flush_seq_len_bounds_span(&seq_lens, 80, 350, 0, 17);
        acc.flush_seq_len_bounds_span(&seq_lens, 80, 350, 17, 65_539);
        acc.flush_seq_len_bounds_span(&seq_lens, 80, 350, 65_539, 140_000);
        let actual = acc.finish();
        assert_eq!(actual, expected);
    }

    #[test]
    fn roaring_run_accumulator_interleaved_runs_and_blocks_preserve_bits() {
        let mut acc = RoaringRunAccumulator::new();
        let mut expected = RoaringBitmap::new();

        acc.push_range(10, 25);
        expected.insert_range(10..25);

        acc.push_chunk64_mask(64, 0xAA55_AA55_AA55_AA55);
        for bit in 0..64u32 {
            if (0xAA55_AA55_AA55_AA55u64 >> bit) & 1 != 0 {
                expected.insert(64 + bit);
            }
        }

        acc.push_id(65_535);
        expected.insert(65_535);
        acc.push_chunk64_mask(65_536, 0xF0F0_0F0F);
        for bit in 0..64u32 {
            if (0xF0F0_0F0Fu64 >> bit) & 1 != 0 {
                expected.insert(65_536 + bit);
            }
        }

        let actual = acc.finish();
        assert_eq!(actual, expected);
    }

    #[test]
    fn advance_iter_past_cluster_skips_small_and_large_clusters_identically() {
        let mut bm = RoaringBitmap::new();
        for id in [5u32, 6, 7, 19, 42, 60, 68, 200, 205, 500] {
            bm.insert(id);
        }

        // Small cluster [5..65) (remaining = 60 <= 64, linear drain path).
        let mut iter_small = bm.iter();
        let first = iter_small.next().expect("has first");
        assert_eq!(first, 5);
        let next_after_small = advance_iter_past_cluster_from(&mut iter_small, first, 65);
        assert_eq!(next_after_small, Some(68));

        // Large cluster [68..300) (remaining = 232 > 64, advance_to path).
        let next_after_large = advance_iter_past_cluster_from(&mut iter_small, 68, 300);
        assert_eq!(next_after_large, Some(500));
    }

    #[test]
    fn roaring_run_accumulator_intra_container_alternation_and_dirty_bounds_preserve_bits() {
        let mut acc = RoaringRunAccumulator::new();
        let mut expected = RoaringBitmap::new();

        // Within container 0 (0..65_536), alternate disjoint AllMatch ranges and SomeMayMatch masks.
        acc.push_range(3, 19);
        expected.insert_range(3..19);

        acc.push_range(70, 210);
        expected.insert_range(70..210);

        acc.push_chunk64_mask(256, 0x8000_0000_0000_0001);
        expected.insert(256);
        expected.insert(256 + 63);

        acc.push_range(310, 420);
        expected.insert_range(310..420);

        // Straddle container 0 -> container 1 -> container 2 with a multi-container range,
        // then follow with a chunk64 mask and another range inside container 2.
        acc.push_range(65_500, 131_100);
        expected.insert_range(65_500..131_100);

        acc.push_chunk64_mask(131_200, 0x5555_AAAA_5555_AAAA);
        for bit in 0..64u32 {
            if (0x5555_AAAA_5555_AAAAu64 >> bit) & 1 != 0 {
                expected.insert(131_200 + bit);
            }
        }

        acc.push_range(131_300, 131_900);
        expected.insert_range(131_300..131_900);

        let actual = acc.finish();
        assert_eq!(actual, expected);
    }

    #[test]
    fn reduce_disjoint_roaring_shards_matches_bitor_even_with_increasing_cardinality() {
        let mut s0 = RoaringBitmap::new();
        s0.insert(12);

        let mut s1 = RoaringBitmap::new();
        s1.insert_range(65_536..65_600);

        let mut s2 = RoaringBitmap::new();
        s2.insert_range(131_072..140_000);

        let mut s3 = RoaringBitmap::new();
        for id in (200_000..260_000).step_by(3) {
            s3.insert(id);
        }

        let mut expected = RoaringBitmap::new();
        for bm in [&s0, &s1, &s2, &s3] {
            expected |= bm;
        }

        let actual = reduce_disjoint_roaring_shards(vec![
            s0.clone(),
            RoaringBitmap::new(),
            s1.clone(),
            s2.clone(),
            s3.clone(),
        ]);
        assert_eq!(actual, expected);

        let pair_ab = merge_disjoint_roaring_pair(
            s0,
            merge_disjoint_roaring_pair(s1, merge_disjoint_roaring_pair(s2, s3)),
        );
        assert_eq!(pair_ab, expected);
    }
}
