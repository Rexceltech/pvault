//! Zero-Copy Storage Reader & Cluster Delta Reconstruction Engine (`pvault_storage::reader`).

use crate::backend::VaultStorage;
use crate::format::{IntegrityPolicy, PinnedIndexView};
use crate::metadata::{FamilyMappingMode, MetadataIndex};
use pvault_codec::delta_codec::{
    DeltaDecodeContext, decode_delta_record_with_lut, decode_record_to_a3m_with_lut_into,
    decode_record_to_aa_composition_with_lut, decode_record_to_sequence_with_lut_into,
};
use pvault_codec::tables::StaticDecodeLutTables;
use pvault_core::biophysics::AaComposition;
use pvault_core::delta::{compose_delta, transcode_to_a3m};
use pvault_core::packed::{packed_5bit_byte_len, unpack_residues_5bit_into};
use pvault_core::search::align_query_to_centroid;
use pvault_core::types::{
    ByteExtent, ClusterId, ClusterMemberRole, DatasetProvenance, EntropyBin, FamilyId,
    LengthBucket, ProvenanceView, RawClusterBiophysZone, RawClusterMeta, RawSeqBiophys,
    RawSeqEntry, Residue, SeqId, SequenceDelta, TaxId, ZoneMatch,
};
use rayon::prelude::*;
use roaring::RoaringBitmap;
use std::borrow::Cow;
use std::num::NonZeroU32;
use std::sync::OnceLock;

/// Closed selector addressing a cluster either by its 0-based `ClusterId` or its family accession.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ClusterSelector<'a> {
    ById(ClusterId),
    ByFamily(&'a str),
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

/// High-density query & decode engine generic over any `VaultStorage` (`LocalMmapStorage` or `ObjectStoreCachedStorage`).
pub struct VaultReader<S: VaultStorage> {
    storage: S,
    metadata: MetadataIndex,
    decode_luts: Box<StaticDecodeLutTables>,
    cluster_to_family: OnceLock<Box<[Option<FamilyId>]>>,
    cluster_stride_first_seq: OnceLock<Box<[u32]>>,
}

const CLUSTER_STRIDE_STEP: usize = 16;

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
        let metadata = MetadataIndex::from_owned_bytes(meta_bytes)?
            .with_cold_payload_source(storage.cold_payload_source());
        if u64::from(metadata.num_seqs()) != expected_seqs {
            anyhow::bail!(
                "Corrupt .pvault container: MetadataIndex num_seqs ({}) does not match header.num_seqs ({expected_seqs})",
                metadata.num_seqs()
            );
        }
        Ok(Self {
            storage,
            metadata,
            decode_luts,
            cluster_to_family: OnceLock::new(),
            cluster_stride_first_seq: OnceLock::new(),
        })
    }

    #[inline]
    fn cluster_stride_first_seq<'a>(&'a self, clusters: &[RawClusterMeta]) -> &'a [u32] {
        // Only build the 64-cluster stride table when ClusterDir exceeds 65,536 clusters (2 MiB L2 cache).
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

    /// Explicitly verifies all section CRC32C checksums across the pinned index.
    pub fn verify_checksums(&self) -> anyhow::Result<()> {
        let _view = PinnedIndexView::parse_and_validate(
            self.storage.index_bytes(),
            IntegrityPolicy::VerifyAllCrc32c,
        )?;
        Ok(())
    }

    #[inline]
    pub const fn storage(&self) -> &S {
        &self.storage
    }

    #[inline]
    pub const fn metadata(&self) -> &MetadataIndex {
        &self.metadata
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

    /// O(1) zero-allocation lookup `SeqId -> &RawSeqEntry`.
    #[inline]
    pub fn seq_entry(&self, seq_id: SeqId) -> Option<&RawSeqEntry> {
        self.index_view().seq_entry(seq_id)
    }

    /// O(1) zero-allocation lookup `ClusterId -> &RawClusterMeta`.
    #[inline]
    pub fn cluster_meta(&self, cluster_id: ClusterId) -> Option<&RawClusterMeta> {
        self.index_view().cluster_meta(cluster_id)
    }

    /// Returns the zero-copy `SeqId -> RawSeqBiophys` table from Section 6 (`BiophysIndex`).
    #[inline]
    pub fn seq_biophys(&self) -> &[RawSeqBiophys] {
        self.index_view().seq_biophys()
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
                    let num_clusters = view.clusters().len();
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
        let clusters = self.index_view().clusters();
        let stride = self.cluster_stride_first_seq(clusters);
        if seed_members.len() >= PARALLEL_CANDIDATE_GALLOP_MIN_SEQS && clusters.len() >= 4_096 {
            let target_chunks = (rayon::current_num_threads() * 4).clamp(8, 64);
            let chunk_len = clusters
                .len()
                .div_ceil(target_chunks)
                .max(1_024)
                .next_multiple_of(CLUSTER_STRIDE_STEP);
            return clusters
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
                    while let Some(raw_seq_id) = iter.next() {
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
                            let Ok(next_u32) = u32::try_from(next_seq) else {
                                break;
                            };
                            iter.advance_to(next_u32);
                        }
                    }
                    count
                })
                .sum();
        }

        let mut count = 0u64;
        let mut cur_c = 0usize;
        let mut iter = seed_members.iter();
        while let Some(raw_seq_id) = iter.next() {
            if let Some((_, meta)) =
                advance_cluster_gallop(clusters, stride, &mut cur_c, raw_seq_id)
            {
                count += 1;
                let next_seq = u64::from(meta.first_seq_id) + u64::from(meta.member_count);
                let Ok(next_u32) = u32::try_from(next_seq) else {
                    break;
                };
                iter.advance_to(next_u32);
            }
        }
        count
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
        let clusters = self.index_view().clusters();
        let stride = self.cluster_stride_first_seq(clusters);
        let mut cluster_bitmap = RoaringBitmap::new();
        let mut cur_c = 0usize;
        let mut iter = seed_members.iter();
        while let Some(raw_seq_id) = iter.next() {
            if let Some((c, meta)) =
                advance_cluster_gallop(clusters, stride, &mut cur_c, raw_seq_id)
            {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "ClusterDir count is bounded by u32::MAX"
                )]
                cluster_bitmap.insert(c as u32);
                let next_seq = u64::from(meta.first_seq_id) + u64::from(meta.member_count);
                let Ok(next_u32) = u32::try_from(next_seq) else {
                    break;
                };
                iter.advance_to(next_u32);
            }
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
        let clusters = self.index_view().clusters();
        let stride = self.cluster_stride_first_seq(clusters);
        let mut expanded = RoaringBitmap::new();
        let mut cur_c = 0usize;
        let mut iter = seed_members.iter();
        while let Some(raw_seq_id) = iter.next() {
            if let Some((_, meta)) =
                advance_cluster_gallop(clusters, stride, &mut cur_c, raw_seq_id)
            {
                expanded.insert_range(meta.seq_id_range());
                let next_seq = u64::from(meta.first_seq_id) + u64::from(meta.member_count);
                let Ok(next_u32) = u32::try_from(next_seq) else {
                    break;
                };
                iter.advance_to(next_u32);
            }
        }
        expanded
    }

    /// Subtracts the complete member range `[first_seq_id .. first_seq_id + member_count)` of every
    /// cluster represented in `seed_members` from `target` in place (`RM-42` cluster-level `NOT`).
    ///
    /// Exploits `RoaringBitmap::iter().advance_to(...)` container leapfrogging, an
    /// L1-cache exponential (galloping) cursor (`O(K_unique_clusters log(Δc))`), and batch
    /// monotonic range subtraction (`*target -= excluded`).
    pub fn remove_clusters_containing(
        &self,
        target: &mut RoaringBitmap,
        seed_members: &RoaringBitmap,
    ) {
        if target.is_empty() || seed_members.is_empty() {
            return;
        }
        let clusters = self.index_view().clusters();
        let stride = self.cluster_stride_first_seq(clusters);
        let mut cur_c = 0usize;
        let mut iter = seed_members.iter();

        if clusters.len() <= 65_536 || seed_members.len() <= 256 {
            while let Some(raw_seq_id) = iter.next() {
                if let Some((_, meta)) =
                    advance_cluster_gallop(clusters, stride, &mut cur_c, raw_seq_id)
                {
                    target.remove_range(meta.seq_id_range());
                    if target.is_empty() {
                        break;
                    }
                    let next_seq = u64::from(meta.first_seq_id) + u64::from(meta.member_count);
                    let Ok(next_u32) = u32::try_from(next_seq) else {
                        break;
                    };
                    iter.advance_to(next_u32);
                }
            }
        } else {
            let mut excluded = RoaringBitmap::new();
            while let Some(raw_seq_id) = iter.next() {
                if let Some((_, meta)) =
                    advance_cluster_gallop(clusters, stride, &mut cur_c, raw_seq_id)
                {
                    excluded.insert_range(meta.seq_id_range());
                    let next_seq = u64::from(meta.first_seq_id) + u64::from(meta.member_count);
                    let Ok(next_u32) = u32::try_from(next_seq) else {
                        break;
                    };
                    iter.advance_to(next_u32);
                }
            }
            *target -= excluded;
        }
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
        if clusters.is_empty() {
            return RoaringBitmap::new();
        }
        let num_seqs = u64::from(self.metadata.num_seqs());

        let Some(base_bm) = base.filter(|b| b.len() < num_seqs) else {
            if clusters.len() >= 4_096 {
                let target_chunks = (rayon::current_num_threads() * 4).clamp(8, 64);
                let chunk_len = clusters.len().div_ceil(target_chunks).max(1_024);
                return clusters
                    .par_chunks(chunk_len)
                    .enumerate()
                    .map(|(chunk_idx, cluster_chunk)| {
                        filter_cluster_slice_full(cluster_chunk, chunk_idx * chunk_len, &pred)
                    })
                    .reduce(RoaringBitmap::new, |mut a, b| {
                        a |= b;
                        a
                    });
            }
            return filter_cluster_slice_full(clusters, 0, &pred);
        };

        let stride = self.cluster_stride_first_seq(clusters);
        if base_bm.len() >= PARALLEL_CANDIDATE_GALLOP_MIN_SEQS && clusters.len() >= 4_096 {
            let target_chunks = (rayon::current_num_threads() * 4).clamp(8, 64);
            let chunk_len = clusters
                .len()
                .div_ceil(target_chunks)
                .max(1_024)
                .next_multiple_of(CLUSTER_STRIDE_STEP);
            let matching = clusters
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
                .reduce(RoaringBitmap::new, |mut a, b| {
                    a |= b;
                    a
                });
            return base_bm & &matching;
        }

        let matching =
            filter_cluster_slice_gallop(clusters, 0, stride, base_bm, 0, u64::MAX, &pred);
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
        let clusters = view.clusters();
        let entries = view.seq_entries();
        if clusters.is_empty() || entries.is_empty() {
            return RoaringBitmap::new();
        }
        let num_seqs = entries.len() as u64;

        let Some(base_bm) = base.filter(|b| b.len() < num_seqs) else {
            if clusters.len() >= 4_096 {
                let target_chunks = (rayon::current_num_threads() * 4).clamp(8, 64);
                let chunk_len = clusters.len().div_ceil(target_chunks).max(1_024);
                return clusters
                    .par_chunks(chunk_len)
                    .enumerate()
                    .map(|(chunk_idx, cluster_chunk)| {
                        filter_cluster_and_seq_slice_full(
                            cluster_chunk,
                            chunk_idx * chunk_len,
                            entries,
                            &cluster_pred,
                            &seq_pred,
                        )
                    })
                    .reduce(RoaringBitmap::new, |mut a, b| {
                        a |= b;
                        a
                    });
            }
            return filter_cluster_and_seq_slice_full(
                clusters,
                0,
                entries,
                &cluster_pred,
                &seq_pred,
            );
        };

        let stride = self.cluster_stride_first_seq(clusters);
        if base_bm.len() >= PARALLEL_CANDIDATE_GALLOP_MIN_SEQS && clusters.len() >= 4_096 {
            let target_chunks = (rayon::current_num_threads() * 4).clamp(8, 64);
            let chunk_len = clusters
                .len()
                .div_ceil(target_chunks)
                .max(1_024)
                .next_multiple_of(CLUSTER_STRIDE_STEP);
            return clusters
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
                        cluster_chunk,
                        base_c,
                        chunk_stride,
                        entries,
                        base_bm,
                        chunk_start_seq,
                        chunk_end_seq,
                        &cluster_pred,
                        &seq_pred,
                    )
                })
                .reduce(RoaringBitmap::new, |mut a, b| {
                    a |= b;
                    a
                });
        }

        filter_cluster_and_seq_slice_gallop(
            clusters,
            0,
            stride,
            entries,
            base_bm,
            0,
            u64::MAX,
            &cluster_pred,
            &seq_pred,
        )
    }

    /// Two-level cluster zone-map + member biophysics + `SeqDir` scan (`INV-BIOPHYS-ZONE-PRUNING`
    /// & `INV-FUSED-CLUSTER-SEQ-SCAN`):
    /// - `cluster_zone_pred(cluster_id, cluster_meta, cluster_zone)` returns [`ZoneMatch`]:
    ///   - [`ZoneMatch::NoneMatch`]: skips the entire cluster in $O(1)$.
    ///   - [`ZoneMatch::AllMatch`]: if `!has_seq_pred`, inserts `[first_seq_id..first_seq_id + member_count)`
    ///     directly without touching `SeqDir` or `seq_biophys`; otherwise evaluates `seq_pred` with
    ///     `zone_all_match = true`.
    ///   - [`ZoneMatch::SomeMayMatch`]: evaluates `seq_pred` per member with `zone_all_match = false`.
    #[expect(
        clippy::too_many_lines,
        reason = "dispatches full-vault vs candidate-restricted parallel and sequential two-level zone + member scans"
    )]
    pub fn filter_by_cluster_zone_and_seq_predicate_opt<FC, FS>(
        &self,
        base: Option<&RoaringBitmap>,
        has_seq_pred: bool,
        needs_entries: bool,
        cluster_zone_pred: FC,
        seq_pred: FS,
    ) -> RoaringBitmap
    where
        FC: Fn(ClusterId, &RawClusterMeta, &RawClusterBiophysZone) -> ZoneMatch + Sync,
        FS: Fn(SeqId, &RawSeqEntry, &RawSeqBiophys, &RawClusterBiophysZone, bool) -> bool + Sync,
    {
        if base.is_some_and(RoaringBitmap::is_empty) {
            return RoaringBitmap::new();
        }
        let view = self.index_view();
        let clusters = view.clusters();
        let zones = view.cluster_biophys_zones();
        let entries = view.seq_entries();
        let seq_biophys = view.seq_biophys();
        if clusters.is_empty() || zones.is_empty() || entries.is_empty() || seq_biophys.is_empty() {
            return RoaringBitmap::new();
        }
        let num_seqs = entries.len() as u64;

        let Some(base_bm) = base.filter(|b| b.len() < num_seqs) else {
            if clusters.len() >= 4_096 {
                let target_chunks = (rayon::current_num_threads() * 4).clamp(8, 64);
                let chunk_len = clusters.len().div_ceil(target_chunks).max(1_024);
                return clusters
                    .par_chunks(chunk_len)
                    .zip(zones.par_chunks(chunk_len))
                    .enumerate()
                    .map(|(chunk_idx, (cluster_chunk, zone_chunk))| {
                        filter_cluster_zone_and_seq_slice_full(
                            cluster_chunk,
                            zone_chunk,
                            chunk_idx * chunk_len,
                            entries,
                            seq_biophys,
                            has_seq_pred,
                            needs_entries,
                            &cluster_zone_pred,
                            &seq_pred,
                        )
                    })
                    .reduce(RoaringBitmap::new, |mut a, b| {
                        a |= b;
                        a
                    });
            }
            return filter_cluster_zone_and_seq_slice_full(
                clusters,
                zones,
                0,
                entries,
                seq_biophys,
                has_seq_pred,
                needs_entries,
                &cluster_zone_pred,
                &seq_pred,
            );
        };

        let stride = self.cluster_stride_first_seq(clusters);
        if base_bm.len() >= PARALLEL_CANDIDATE_GALLOP_MIN_SEQS && clusters.len() >= 4_096 {
            let target_chunks = (rayon::current_num_threads() * 4).clamp(8, 64);
            let chunk_len = clusters
                .len()
                .div_ceil(target_chunks)
                .max(1_024)
                .next_multiple_of(CLUSTER_STRIDE_STEP);
            return clusters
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
                    filter_cluster_zone_and_seq_slice_gallop(
                        cluster_chunk,
                        zone_chunk,
                        base_c,
                        chunk_stride,
                        entries,
                        seq_biophys,
                        base_bm,
                        chunk_start_seq,
                        chunk_end_seq,
                        has_seq_pred,
                        needs_entries,
                        &cluster_zone_pred,
                        &seq_pred,
                    )
                })
                .reduce(RoaringBitmap::new, |mut a, b| {
                    a |= b;
                    a
                });
        }

        filter_cluster_zone_and_seq_slice_gallop(
            clusters,
            zones,
            0,
            stride,
            entries,
            seq_biophys,
            base_bm,
            0,
            u64::MAX,
            has_seq_pred,
            needs_entries,
            &cluster_zone_pred,
            &seq_pred,
        )
    }

    /// Filters an optional candidate bitmap `base` (`None` = full vault universe) by a sequence-level
    /// `SeqDir` predicate `pred(seq_id, raw_seq_entry)` using `65,536`-aligned (`RoaringBitmap`
    /// container-boundary) parallel shards, contiguous `[run_start..run_end)` interval coalescing,
    /// and balanced binary tree reduction (`INV-SHARD-TREE-REDUCE`).
    pub fn filter_by_seq_entry_predicate<F>(
        &self,
        base: Option<&RoaringBitmap>,
        pred: F,
    ) -> RoaringBitmap
    where
        F: Fn(SeqId, &RawSeqEntry) -> bool + Sync,
    {
        if base.is_some_and(RoaringBitmap::is_empty) {
            return RoaringBitmap::new();
        }
        let entries = self.index_view().seq_entries();
        let num_seqs = entries.len();
        if num_seqs == 0 {
            return RoaringBitmap::new();
        }

        let Some(base_bm) = base.filter(|b| b.len() < num_seqs as u64) else {
            if num_seqs >= 65_536 {
                let target_chunks = (rayon::current_num_threads() * 4).clamp(8, 64);
                let blocks_per_chunk = num_seqs.div_ceil(65_536).div_ceil(target_chunks).max(1);
                let chunk_len = blocks_per_chunk * 65_536;
                return entries
                    .par_chunks(chunk_len)
                    .enumerate()
                    .map(|(chunk_idx, entry_chunk)| {
                        filter_seq_slice_full(entry_chunk, chunk_idx * chunk_len, &pred)
                    })
                    .reduce(RoaringBitmap::new, |mut a, b| {
                        a |= b;
                        a
                    });
            }
            return filter_seq_slice_full(entries, 0, &pred);
        };

        if base_bm.len() >= PARALLEL_CANDIDATE_GALLOP_MIN_SEQS && num_seqs >= 65_536 {
            let target_chunks = (rayon::current_num_threads() * 4).clamp(8, 64);
            let blocks_per_chunk = num_seqs.div_ceil(65_536).div_ceil(target_chunks).max(1);
            let chunk_len = blocks_per_chunk * 65_536;
            let num_chunks = num_seqs.div_ceil(chunk_len);
            return (0..num_chunks)
                .into_par_iter()
                .map(|chunk_idx| {
                    let start_idx = chunk_idx * chunk_len;
                    let end_idx = (start_idx + chunk_len).min(num_seqs);
                    let Ok(chunk_start_seq) = u32::try_from(start_idx) else {
                        return RoaringBitmap::new();
                    };
                    let chunk_end_seq = end_idx as u64;
                    if !chunk_has_candidates(base_bm, chunk_start_seq, chunk_end_seq) {
                        return RoaringBitmap::new();
                    }
                    filter_seq_slice_candidates(
                        entries,
                        base_bm,
                        chunk_start_seq,
                        chunk_end_seq,
                        &pred,
                    )
                })
                .reduce(RoaringBitmap::new, |mut a, b| {
                    a |= b;
                    a
                });
        }

        filter_seq_slice_candidates(entries, base_bm, 0, num_seqs as u64, &pred)
    }

    /// Unpacks the 5-bit packed Centroid sequence `C_k` and 2-bit column entropy profile for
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
            .resolve_cluster_member(cluster_meta, seq_id)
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

    /// Decodes a pre-resolved cluster member `(cluster_id, cluster_meta, entry, role)` into reusable
    /// `out_residues`, reusing `CentroidProfile` allocations in place across cluster transitions.
    ///
    /// When `has_more_in_cluster` is `false` and the cluster's delta block is not yet cached, fetches
    /// only the single member's record extent rather than the full cluster delta block.
    #[expect(
        clippy::too_many_arguments,
        reason = "Pre-resolved cluster member decode avoids duplicate ClusterDir binary searches and reuses caller scratch buffers"
    )]
    pub fn decode_resolved_member_with_cluster_cache(
        &self,
        cluster_id: ClusterId,
        cluster_meta: &RawClusterMeta,
        entry: &RawSeqEntry,
        role: ClusterMemberRole,
        has_more_in_cluster: bool,
        current_cluster: &mut Option<(ClusterId, CentroidProfile, bytes::Bytes)>,
        out_residues: &mut Vec<Residue>,
    ) -> anyhow::Result<()> {
        let view = self.index_view();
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
        let (_, profile, block_bytes) = current_cluster
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("Cluster cache unexpectedly empty"))?;

        out_residues.clear();
        match role {
            ClusterMemberRole::Centroid => {
                out_residues.extend_from_slice(&profile.residues);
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
                    decode_record_to_sequence_with_lut_into(&ctx, record_slice, out_residues)?;
                } else if block_bytes.is_empty() && !has_more_in_cluster {
                    let record_bytes = self.storage.fetch_extent(record_extent)?;
                    decode_record_to_sequence_with_lut_into(&ctx, &record_bytes, out_residues)?;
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
                    decode_record_to_sequence_with_lut_into(&ctx, rec, out_residues)?;
                }
            }
        }
        Ok(())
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
            .resolve_cluster_member(cluster_meta, seq_id)
            .ok_or_else(|| anyhow::anyhow!("Member {} resolution failed", seq_id.get()))?;
        self.decode_resolved_member_with_cluster_cache(
            cluster_id,
            cluster_meta,
            entry,
            role,
            true,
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
        unpack_residues_5bit_into(aa_slice, len, scratch)
            .ok_or_else(|| anyhow::anyhow!("Invalid 5-bit AA in CentroidArena"))?;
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
            .resolve_cluster_member(cluster_meta, seq_id)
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
                    .resolve_cluster_member(meta, seq_id)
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
        let seq_dir = view.seqs();

        (0..count)
            .into_par_iter()
            .with_min_len(64)
            .filter_map(|m_idx| {
                let raw_id = first_id + m_idx;
                let entry = &seq_dir[raw_id as usize];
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
                    .resolve_cluster_member(meta, seq_id)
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

    /// Single-member transitive MSA projection:
    /// Resolves `seq_id` inside `meta`, decodes `Delta(C_k -> S_i)` from `block_bytes` (or reuses
    /// `q_to_c` when `seq_id` is the centroid), composes `Delta(Q -> C_k) o Delta(C_k -> S_i)`,
    /// and transcodes the resulting `Delta(Q -> S_i)` into `.a3m` ASCII bytes.
    pub fn project_member_to_query_a3m(
        &self,
        meta: &RawClusterMeta,
        seq_id: SeqId,
        profile: &CentroidProfile,
        query: &[Residue],
        q_to_c: &SequenceDelta,
        block_bytes: &[u8],
    ) -> anyhow::Result<Vec<u8>> {
        let view = self.index_view();
        let (entry, role) = view
            .resolve_cluster_member(meta, seq_id)
            .ok_or_else(|| anyhow::anyhow!("SeqId {} out of bounds", seq_id.get()))?;
        let Some(rec) = role.slice_from_block(block_bytes) else {
            return transcode_to_a3m(query, q_to_c);
        };
        let ctx = DeltaDecodeContext::new(
            &view.header().global_rans_cdfs,
            &self.decode_luts,
            &profile.residues,
            &profile.entropy_bins,
            entry.pct_id_to_centroid,
        );
        let c_to_m = decode_delta_record_with_lut(&ctx, rec)?;
        let q_to_m = compose_delta(query, &profile.residues, q_to_c, &c_to_m)?;
        transcode_to_a3m(query, &q_to_m)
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
                    meta,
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
    entries: &[RawSeqEntry],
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
            let start_idx = range.start as usize;
            let end_idx = (range.end as usize).min(entries.len());
            if start_idx < end_idx {
                for (seq_rel, entry) in entries[start_idx..end_idx].iter().enumerate() {
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "SeqDir count is bounded by u32::MAX"
                    )]
                    let raw_id = (start_idx + seq_rel) as u32;
                    if let Some(seq_id) = SeqId::new(raw_id)
                        && seq_pred(seq_id, entry)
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
    }
    if run_start < run_end {
        local_bm.insert_range(run_start..run_end);
    }
    local_bm
}

#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "internal shard kernel passes cluster slice, stride slice, seq_entries, and both predicates without wrapper allocation"
)]
fn filter_cluster_and_seq_slice_gallop<FC, FS>(
    cluster_slice: &[RawClusterMeta],
    base_c: usize,
    stride: &[u32],
    entries: &[RawSeqEntry],
    base: &RoaringBitmap,
    chunk_start_seq: u32,
    chunk_end_seq: u64,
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
        let cluster_matches = ClusterId::new((base_c + rel_c) as u32)
            .is_some_and(|cluster_id| cluster_pred(cluster_id, cmeta));

        if cluster_matches {
            let member_limit = next_seq.min(chunk_end_seq);
            let mut cur_seq = raw_seq_id;
            loop {
                if let Some(seq_id) = SeqId::new(cur_seq)
                    && let Some(entry) = entries.get(cur_seq as usize)
                    && seq_pred(seq_id, entry)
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

#[inline]
fn advance_iter_past_cluster(iter: &mut roaring::bitmap::Iter<'_>, next_seq: u64) -> Option<u32> {
    let next_cand = iter.next()?;
    if u64::from(next_cand) >= next_seq {
        return Some(next_cand);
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

const DUMMY_SEQ_BIOPHYS: RawSeqBiophys = RawSeqBiophys {
    pi_q: 0,
    gravy_q: 0,
    charge_q: 0,
    entropy_q: 0,
    ai_q: 0,
    cys: 0,
    pro: 0,
    trp_tyr: 0,
    aromatic_pct_q: 0,
    fcr_q: 0,
    a280_q: 0,
    max_hydro_19_q: 0,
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
                bm.insert_range(*run_start..*run_end);
            }
            *run_start = start;
            *run_end = end;
        }
    }
}

#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "internal shard kernel passes cluster, zone, seq_dir, and seq_biophys slices without wrapper allocation"
)]
fn filter_cluster_zone_and_seq_slice_full<FC, FS>(
    cluster_slice: &[RawClusterMeta],
    zone_slice: &[RawClusterBiophysZone],
    base_c: usize,
    entries: &[RawSeqEntry],
    seq_biophys: &[RawSeqBiophys],
    has_seq_pred: bool,
    needs_entries: bool,
    cluster_zone_pred: &FC,
    seq_pred: &FS,
) -> RoaringBitmap
where
    FC: Fn(ClusterId, &RawClusterMeta, &RawClusterBiophysZone) -> ZoneMatch,
    FS: Fn(SeqId, &RawSeqEntry, &RawSeqBiophys, &RawClusterBiophysZone, bool) -> bool,
{
    let mut local_bm = RoaringBitmap::new();
    let mut run_start = 0u32;
    let mut run_end = 0u32;
    for (rel_idx, (cmeta, zone)) in cluster_slice.iter().zip(zone_slice.iter()).enumerate() {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "ClusterDir count is bounded by u32::MAX"
        )]
        let Some(cluster_id) = ClusterId::new((base_c + rel_idx) as u32) else {
            continue;
        };
        let zmatch = cluster_zone_pred(cluster_id, cmeta, zone);
        match zmatch {
            ZoneMatch::NoneMatch => {}
            ZoneMatch::AllMatch if !has_seq_pred => {
                let range = cmeta.seq_id_range();
                extend_or_flush_run(
                    &mut local_bm,
                    &mut run_start,
                    &mut run_end,
                    range.start,
                    range.end,
                );
            }
            ZoneMatch::AllMatch => {
                let range = cmeta.seq_id_range();
                let start_idx = range.start as usize;
                let end_idx = (range.end as usize).min(entries.len());
                if start_idx < end_idx {
                    for (seq_rel, entry) in entries[start_idx..end_idx].iter().enumerate() {
                        let abs_idx = start_idx + seq_rel;
                        #[expect(
                            clippy::cast_possible_truncation,
                            reason = "SeqDir count is bounded by u32::MAX"
                        )]
                        let raw_id = abs_idx as u32;
                        if let Some(seq_id) = SeqId::new(raw_id)
                            && seq_pred(seq_id, entry, &DUMMY_SEQ_BIOPHYS, zone, true)
                        {
                            extend_or_flush_run(
                                &mut local_bm,
                                &mut run_start,
                                &mut run_end,
                                raw_id,
                                raw_id.saturating_add(1),
                            );
                        }
                    }
                }
            }
            ZoneMatch::SomeMayMatch => {
                let range = cmeta.seq_id_range();
                let start_idx = range.start as usize;
                let end_idx = (range.end as usize).min(seq_biophys.len());
                if start_idx < end_idx {
                    for (seq_rel, bio) in seq_biophys[start_idx..end_idx].iter().enumerate() {
                        let abs_idx = start_idx + seq_rel;
                        #[expect(
                            clippy::cast_possible_truncation,
                            reason = "SeqDir count is bounded by u32::MAX"
                        )]
                        let raw_id = abs_idx as u32;
                        let entry = if needs_entries {
                            entries.get(abs_idx).unwrap_or(&DUMMY_SEQ_ENTRY)
                        } else {
                            &DUMMY_SEQ_ENTRY
                        };
                        if let Some(seq_id) = SeqId::new(raw_id)
                            && seq_pred(seq_id, entry, bio, zone, false)
                        {
                            extend_or_flush_run(
                                &mut local_bm,
                                &mut run_start,
                                &mut run_end,
                                raw_id,
                                raw_id.saturating_add(1),
                            );
                        }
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
#[expect(
    clippy::too_many_arguments,
    reason = "internal shard kernel passes cluster, zone, stride, seq_dir, and seq_biophys slices without wrapper allocation"
)]
fn filter_cluster_zone_and_seq_slice_gallop<FC, FS>(
    cluster_slice: &[RawClusterMeta],
    zone_slice: &[RawClusterBiophysZone],
    base_c: usize,
    stride: &[u32],
    entries: &[RawSeqEntry],
    seq_biophys: &[RawSeqBiophys],
    base: &RoaringBitmap,
    chunk_start_seq: u32,
    chunk_end_seq: u64,
    has_seq_pred: bool,
    needs_entries: bool,
    cluster_zone_pred: &FC,
    seq_pred: &FS,
) -> RoaringBitmap
where
    FC: Fn(ClusterId, &RawClusterMeta, &RawClusterBiophysZone) -> ZoneMatch,
    FS: Fn(SeqId, &RawSeqEntry, &RawSeqBiophys, &RawClusterBiophysZone, bool) -> bool,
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
        let Some((rel_c, cmeta)) =
            advance_cluster_gallop(cluster_slice, stride, &mut cur_rel_c, raw_seq_id)
        else {
            break;
        };
        let Some(zone) = zone_slice.get(rel_c) else {
            break;
        };
        let next_seq = u64::from(cmeta.first_seq_id) + u64::from(cmeta.member_count);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "ClusterDir count is bounded by u32::MAX"
        )]
        let zmatch = ClusterId::new((base_c + rel_c) as u32).map_or(ZoneMatch::NoneMatch, |cid| {
            cluster_zone_pred(cid, cmeta, zone)
        });

        match zmatch {
            ZoneMatch::NoneMatch => {
                pending_seq = advance_iter_past_cluster(&mut iter, next_seq);
            }
            ZoneMatch::AllMatch | ZoneMatch::SomeMayMatch => {
                let zone_all_match = zmatch == ZoneMatch::AllMatch;
                let member_limit = next_seq.min(chunk_end_seq);
                let mut cur_seq = raw_seq_id;
                loop {
                    let matched = if zone_all_match && !has_seq_pred {
                        true
                    } else {
                        let abs_idx = cur_seq as usize;
                        let maybe_bio = if zone_all_match {
                            Some(&DUMMY_SEQ_BIOPHYS)
                        } else {
                            seq_biophys.get(abs_idx)
                        };
                        if let Some(seq_id) = SeqId::new(cur_seq)
                            && let Some(bio) = maybe_bio
                        {
                            let entry = if needs_entries {
                                entries.get(abs_idx).unwrap_or(&DUMMY_SEQ_ENTRY)
                            } else {
                                &DUMMY_SEQ_ENTRY
                            };
                            seq_pred(seq_id, entry, bio, zone, zone_all_match)
                        } else {
                            false
                        }
                    };
                    if matched {
                        extend_or_flush_run(
                            &mut local_bm,
                            &mut run_start,
                            &mut run_end,
                            cur_seq,
                            cur_seq.saturating_add(1),
                        );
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
            }
        }
    }
    if run_start < run_end {
        local_bm.insert_range(run_start..run_end);
    }
    local_bm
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
    while let Some(raw_seq_id) = iter.next() {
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
            let Ok(next_u32) = u32::try_from(next_seq) else {
                break;
            };
            iter.advance_to(next_u32);
        }
    }
    if run_start < run_end {
        local_bm.insert_range(run_start..run_end);
    }
    local_bm
}

#[inline]
fn filter_seq_slice_full<F>(
    entry_slice: &[RawSeqEntry],
    base_seq_idx: usize,
    pred: &F,
) -> RoaringBitmap
where
    F: Fn(SeqId, &RawSeqEntry) -> bool,
{
    let mut local_bm = RoaringBitmap::new();
    let mut run_start = 0u32;
    let mut run_end = 0u32;
    for (rel_idx, entry) in entry_slice.iter().enumerate() {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "SeqDir count is bounded by u32::MAX"
        )]
        let raw_id = (base_seq_idx + rel_idx) as u32;
        if let Some(seq_id) = SeqId::new(raw_id)
            && pred(seq_id, entry)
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
    if run_start < run_end {
        local_bm.insert_range(run_start..run_end);
    }
    local_bm
}

#[inline]
fn filter_seq_slice_candidates<F>(
    entries: &[RawSeqEntry],
    base: &RoaringBitmap,
    chunk_start_seq: u32,
    chunk_end_seq: u64,
    pred: &F,
) -> RoaringBitmap
where
    F: Fn(SeqId, &RawSeqEntry) -> bool,
{
    let mut local_bm = RoaringBitmap::new();
    let mut run_start = 0u32;
    let mut run_end = 0u32;
    let mut iter = base.iter();
    if chunk_start_seq > 0 {
        iter.advance_to(chunk_start_seq);
    }
    for raw_id in iter {
        if u64::from(raw_id) >= chunk_end_seq {
            break;
        }
        if let Some(seq_id) = SeqId::new(raw_id)
            && let Some(entry) = entries.get(raw_id as usize)
            && pred(seq_id, entry)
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
