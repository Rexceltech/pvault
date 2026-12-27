//! Zero-Copy `.p3d` Query & Cross-Table Biological Identity Join Engine (`pvault_storage::p3d::reader`).

mod join;
mod search;

pub use join::{
    ResolvedP3dParent, slice_chain_by_canonical_range, slice_chain_by_canonical_range_for_target,
};
pub use search::P3dChainMetadataSearchSpec;

pub use super::geometry::{evaluate_3d_geometry_report, evaluate_3d_geometry_report_with_entropy};

use super::backend::LocalP3dMmapStorage;
use super::format::{
    ChainPriorityRankKey, P3D_FLAG_HAS_PACKED_RESIDUES, P3dPinnedIndexView, ResolvedP3dChain,
    StoredEnsemble3D,
};
use crate::backend::{LocalMmapStorage, VaultStorage};
use crate::format::{
    BiophysSchemaPolicy, IntegrityPolicy, PinnedIndexView, p3d_p1d_companion_path,
};
use crate::metadata::MetadataIndex;
use crate::reader::VaultReader;
use crate::syncmer_index::SyncmerIndexView;
use pvault_3d::conf_delta::ConformationDelta;
use pvault_3d::nerf::AnchoredTorsionFrame;
use pvault_codec::tables::StaticDecodeLutTables;
use pvault_core::packed::{
    packed_5bit_byte_len, unpack_3di_5bit, unpack_residues_5bit, unpack_residues_5bit_into,
};
use pvault_core::types::{
    ByteExtent, ChainLigandEntriesIter, ClusterId, CofactorCode, ConformationStateRole,
    DatasetProvenance, DisulfideSubArenaView, LigandContactEntry, P3dChainId,
    P3dLigandContactInput, ProvenanceView, RawAssemblyOp, RawChainAssemblyMeta,
    RawConformationEntry, RawDisulfidePair, RawP3dChainEntry, RawRefSeqSegment, RefSegmentTarget,
    Residue, SectionKind, SeqId, State3Di, StructureSource, StructureSourceSummaryDto,
    decode_modality_scalar_quality,
};
use roaring::RoaringBitmap;
use std::num::NonZeroU16;
use std::path::Path;
use std::sync::Arc;

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum ChainDescriptionPolicy {
    IncludeProse = 1,
    SkipProseWhenBiophysPresent = 2,
}

struct DecodedChainConfs<'a> {
    state0_conf: &'a RawConformationEntry,
    state_roles: Vec<ConformationStateRole>,
    ensemble: StoredEnsemble3D,
    desc_policy: ChainDescriptionPolicy,
}

/// Maximum `.p3d` chain entries scanned linearly during substring search (`16,384`).
pub const MAX_P3D_SEARCH_SCAN: usize = 16_384;

/// Closed domain ADT representing an anchored 1D `Residue` slice within `.p3d` Section 3 (`State3DiArena`, `INV-P1-ADT`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum P3dResidueSlice<'a> {
    /// Byte-aligned at bit offset 0 of the chain's packed residue region, eligible for direct
    /// 5-byte SWAR `is_match_packed` and `unpack_residues_5bit_into`.
    FullChainPacked { packed_5bit: &'a [u8], len: u16 },
    /// Sub-domain slice within `0..chain_len`, evaluated directly in 5-bit packed form via
    /// 5-byte block alignment (`is_match_packed_subwindow`) or unpacked into a pre-allocated
    /// `&mut Vec<Residue>` scratch buffer in `O(slice_len)` SWAR blocks without heap allocation.
    SubChainWindow {
        packed_5bit: &'a [u8],
        chain_len: u16,
        start_0based: u16,
        slice_len: u16,
    },
}

impl P3dResidueSlice<'_> {
    /// Unpacks this residue slice into caller scratch buffer `out` with zero heap allocations after warmup.
    #[inline]
    pub fn unpack_into(self, out: &mut Vec<Residue>) -> bool {
        match self {
            Self::FullChainPacked { packed_5bit, len } => {
                unpack_residues_5bit_into(packed_5bit, len as usize, out)
            }
            Self::SubChainWindow {
                packed_5bit,
                chain_len,
                start_0based,
                slice_len,
            } => {
                let end_0based = u32::from(start_0based).saturating_add(u32::from(slice_len));
                if slice_len == 0 || end_0based > u32::from(chain_len) {
                    return false;
                }
                pvault_core::simd::unpack_packed_residue_window_5bit(
                    packed_5bit,
                    start_0based,
                    slice_len,
                    out,
                )
            }
        }
    }
}

/// Pre-validated zero-copy accessor for `.p3d.p1d` 5-bit packed chain sequences (`INV-P3-UNIFIED-PK`).
///
/// Constructed once outside hot loops to avoid repeating `P3dPinnedIndexView` and `PinnedIndexView`
/// section-header slicing on every chain lookup.
#[derive(Copy, Clone)]
pub struct P3dPackedResidueTable<'a> {
    chains: &'a [RawP3dChainEntry],
    p1d_view: PinnedIndexView<'a>,
    centroid_aa_arena: &'a [u8],
}

impl<'a> P3dPackedResidueTable<'a> {
    /// Returns the zero-copy 5-bit packed `Residue` byte slice and residue length (`span_len`) for `chain_id`.
    #[inline]
    pub fn chain_residues_packed(self, chain_id: P3dChainId) -> anyhow::Result<(&'a [u8], u16)> {
        let entry = self
            .chains
            .get(chain_id.get() as usize)
            .ok_or_else(|| anyhow::anyhow!("Invalid P3dChainId {}", chain_id.get()))?;
        let span_len = entry.span_len;
        if span_len == 0 {
            return Ok((&[], 0));
        }
        let cid = ClusterId::new(chain_id.get()).ok_or_else(|| {
            anyhow::anyhow!("Invalid ClusterId for P3dChainId {}", chain_id.get())
        })?;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "64-bit canonical_seq_offset maps directly into 64-bit CentroidAaArena slice"
        )]
        let start = self.p1d_view.canonical_seq_offset(cid).ok_or_else(|| {
            anyhow::anyhow!(
                "Missing canonical_seq_offset in companion .p1d for chain {}",
                chain_id.get()
            )
        })? as usize;
        let res_byte_len = packed_5bit_byte_len(span_len as usize);
        let slice = self
            .centroid_aa_arena
            .get(start..start + res_byte_len)
            .ok_or_else(|| anyhow::anyhow!("Companion .p1d packed Residue slice out of bounds"))?;
        Ok((slice, span_len))
    }

    /// Resolves a validated [`P3dResidueSlice`] (`FullChainPacked` or `SubChainWindow`) for `[start_0based .. start_0based + slice_len)`.
    #[inline]
    #[must_use]
    pub fn resolve_residue_slice(
        self,
        chain_id: P3dChainId,
        start_0based: u16,
        slice_len: u16,
    ) -> Option<P3dResidueSlice<'a>> {
        let (packed_5bit, chain_len) = self.chain_residues_packed(chain_id).ok()?;
        let end_0based = u32::from(start_0based).saturating_add(u32::from(slice_len));
        if slice_len == 0 || end_0based > u32::from(chain_len) {
            return None;
        }
        if start_0based == 0 && slice_len == chain_len {
            Some(P3dResidueSlice::FullChainPacked {
                packed_5bit,
                len: chain_len,
            })
        } else {
            Some(P3dResidueSlice::SubChainWindow {
                packed_5bit,
                chain_len,
                start_0based,
                slice_len,
            })
        }
    }
}

#[inline]
fn decode_validated_seqres_metrics(
    state0_conf: &RawConformationEntry,
    polymer_span_len: usize,
) -> (u16, u16, u16) {
    let raw_seqres_full = state0_conf.seqres_full_len();
    let raw_seqres_n_lead = state0_conf.seqres_n_lead();
    if raw_seqres_full > 0
        && usize::from(raw_seqres_n_lead).saturating_add(polymer_span_len)
            <= usize::from(raw_seqres_full)
    {
        let tail = usize::from(raw_seqres_full) - usize::from(raw_seqres_n_lead) - polymer_span_len;
        (
            raw_seqres_full,
            raw_seqres_n_lead,
            u16::try_from(tail).unwrap_or(u16::MAX),
        )
    } else {
        (0, 0, 0)
    }
}

pub(super) use pvault_core::ascii::contains_ascii_case_insensitive;

/// Zero-copy query and cross-table join engine over an orthogonal `.p3d` Structural Vault.
pub struct StructureVaultReader<S: VaultStorage = LocalP3dMmapStorage> {
    pub(super) storage: S,
    pub(super) companion_p1d: Arc<VaultReader<LocalMmapStorage>>,
    pub(super) decode_luts: Box<StaticDecodeLutTables>,
    source_breakdown: std::sync::OnceLock<Vec<StructureSourceSummaryDto>>,
    column_stats: std::sync::OnceLock<Box<pvault_core::column_stats::P3dColumnStats>>,
    pub(super) pipe_presence: crate::metadata::UniProtPipePrefixPresence,
}

impl StructureVaultReader<LocalP3dMmapStorage> {
    /// Convenience constructor opening a local `.p3d` file via `LocalP3dMmapStorage`.
    pub fn open_path(path: &Path) -> anyhow::Result<Self> {
        let storage = LocalP3dMmapStorage::open(path)?;
        Self::open(storage)
    }

    /// Opens an input `.p3d` + `.p3d.p1d` vault exclusively for zero-redecode `merge-3d` upgrades,
    /// tolerating a stale `Section 6 (SoaBiophysIndex)` layout and legacy `PVAULT30` / `PVPACK10`
    /// envelopes across the singleton `.p3d` 4-file quartet while keeping all header, footer,
    /// CRC32C, and Sections 1–5 checks strict (`INV-MERGE3D-SINGLETON-MIGRATION-1`).
    pub fn open_path_for_merge(path: &Path) -> anyhow::Result<Self> {
        let storage = LocalP3dMmapStorage::open_for_merge(path)?;
        Self::open_for_merge(storage)
    }
}

impl<S: VaultStorage> StructureVaultReader<S> {
    /// Initializes a `StructureVaultReader` over `storage`, validating the pinned `.p3d` header,
    /// section bounds, Section 4 (`SoaStructure3dArena`), and the companion `.p3d.p1d` 1D core (`INV-P3-UNIFIED-PK`),
    /// and building L2-resident 12-bit rANS decode LUTs.
    pub fn open(storage: S) -> anyhow::Result<Self> {
        Self::open_with_biophys_policy(storage, BiophysSchemaPolicy::Strict)
    }

    /// Initializes a `StructureVaultReader` over `storage` for `merge-3d` schema migration.
    pub fn open_for_merge(storage: S) -> anyhow::Result<Self> {
        Self::open_with_biophys_policy(storage, BiophysSchemaPolicy::IgnoreMismatchForMerge)
    }

    fn open_with_biophys_policy(
        storage: S,
        biophys_policy: BiophysSchemaPolicy,
    ) -> anyhow::Result<Self> {
        let view = P3dPinnedIndexView::parse_and_validate(
            storage.index_bytes(),
            IntegrityPolicy::HeaderOnlyFastOpen,
        )?;
        let expected_chains = view.header().num_chains;
        let decode_luts = view.header().global_rans_cdfs.build_decode_luts();
        let local_path = storage.local_index_path().ok_or_else(|| {
            anyhow::anyhow!(
                "StructureVaultReader requires local_index_path for companion .p3d.p1d core"
            )
        })?;
        let p1d_path = p3d_p1d_companion_path(local_path);
        let companion_p1d = match biophys_policy {
            BiophysSchemaPolicy::Strict => {
                let p1d_storage = LocalMmapStorage::open(&p1d_path).map_err(|e| {
                    anyhow::anyhow!(
                        "Failed to open companion 1D core {} for {}: {e}",
                        p1d_path.display(),
                        local_path.display()
                    )
                })?;
                Arc::new(VaultReader::open(p1d_storage)?)
            }
            BiophysSchemaPolicy::IgnoreMismatchForMerge => {
                let p1d_storage = LocalMmapStorage::open_for_merge(&p1d_path).map_err(|e| {
                    anyhow::anyhow!(
                        "Failed to open companion 1D core {} for {}: {e}",
                        p1d_path.display(),
                        local_path.display()
                    )
                })?;
                Arc::new(VaultReader::open_for_merge(p1d_storage)?)
            }
        };

        let sidecar_hdr = view.sidecar_header();
        let p1d_hdr = companion_p1d.index_view().header();
        let expected_p1d_crc = p1d_hdr.descriptor(SectionKind::Header).crc32c;
        if sidecar_hdr.parent_p1d_crc32c != expected_p1d_crc {
            anyhow::bail!(
                "P3D sidecar parent_p1d_crc32c ({:#010x}) does not match companion .p1d Header CRC32C ({expected_p1d_crc:#010x})",
                sidecar_hdr.parent_p1d_crc32c
            );
        }
        if sidecar_hdr.parent_dataset_uuid != p1d_hdr.dataset_uuid {
            anyhow::bail!(
                "P3D sidecar parent_dataset_uuid does not match companion .p1d dataset_uuid"
            );
        }
        if u64::from(sidecar_hdr.expected_num_seqs) != p1d_hdr.num_seqs
            || p1d_hdr.num_seqs != expected_chains
        {
            anyhow::bail!(
                "P3D sidecar chain count ({expected_chains}) does not match companion .p1d num_seqs ({})",
                p1d_hdr.num_seqs
            );
        }

        let pipe_presence = companion_p1d.metadata().uniprot_pipe_prefix_presence();
        Ok(Self {
            storage,
            companion_p1d,
            decode_luts,
            source_breakdown: std::sync::OnceLock::new(),
            column_stats: std::sync::OnceLock::new(),
            pipe_presence,
        })
    }

    /// Returns the zero-copy persisted `.p3d` column selectivity histograms (`CDF`)
    /// (`INV-EXACT-INGEST-COLUMN-STATS`, falling back to `INV-HIST-BLOCK64-STRATIFIED-SAMPLE-1` only
    /// for legacy vaults without persisted `RawP3dColumnStats`).
    #[inline]
    #[must_use]
    pub fn column_stats(&self) -> &pvault_core::column_stats::P3dColumnStats {
        if let Some(stats) = self.index_view().soa_3d().column_stats() {
            return stats;
        }
        self.column_stats
            .get_or_init(|| Box::new(crate::reader::build_p3d_column_stats(&self.index_view())))
    }

    /// Returns the cached constituent 3D dataset provenance breakdown (`INV-P3D-SOURCE-BREAKDOWN-O1`,
    /// `INV-P3D-LAZY-SOURCE-BREAKDOWN-1`).
    #[inline]
    #[must_use]
    pub fn source_breakdown(&self) -> &[StructureSourceSummaryDto] {
        self.source_breakdown
            .get_or_init(|| self.index_view().soa_3d().summarize_sources())
    }

    /// Returns `true` if this `.p3d` vault contains at least one experimental (`pdb100` / `wwpdb`) chain.
    #[inline]
    #[must_use]
    pub fn has_experimental_structures(&self) -> bool {
        self.source_breakdown()
            .iter()
            .any(|s| s.chain_count > 0 && matches!(s.source_id.as_str(), "pdb100" | "wwpdb"))
    }

    /// Returns `P3dSourceFilter::ExperimentalOnly` when this `.p3d` vault contains experimental structures,
    /// or `P3dSourceFilter::AllSources` for synthetic predicted-only test fixtures (`INV-CF-EXP-TEMPLATES-3`).
    #[inline]
    #[must_use]
    pub fn default_template_source_filter(&self) -> super::format::P3dSourceFilter {
        if self.has_experimental_structures() {
            super::format::P3dSourceFilter::ExperimentalOnly
        } else {
            super::format::P3dSourceFilter::AllSources
        }
    }

    /// Returns the `O(1)` biological [`SequenceTermini`] for `chain_id` from `companion_p1d`
    /// `Section 6`, or `None` when `companion_p1d` was opened under `IgnoreMismatchForMerge`
    /// against a legacy `PVAULT30` / `PVSOA20` index (`INV-TERMINUS-PROVENANCE-1`).
    #[inline]
    #[must_use]
    pub fn chain_termini(
        &self,
        chain_id: P3dChainId,
    ) -> Option<pvault_core::types::SequenceTermini> {
        self.companion_p1d
            .index_view()
            .soa_biophys()
            .map(|s| s.seq_termini(chain_id.get() as usize))
    }

    /// Explicitly verifies all `.p3d` and companion `.p3d.p1d` section CRC32C checksums.
    pub fn verify_checksums(&self) -> anyhow::Result<()> {
        let _view = P3dPinnedIndexView::parse_and_validate(
            self.storage.index_bytes(),
            IntegrityPolicy::VerifyAllCrc32c,
        )?;
        self.companion_p1d.verify_checksums()?;
        Ok(())
    }

    #[inline]
    pub const fn storage(&self) -> &S {
        &self.storage
    }

    /// Returns the companion 1D protein core (`<p3d_path>.p1d`) backing 1D sequence and metadata operations.
    #[inline]
    pub const fn companion_p1d(&self) -> &Arc<VaultReader<LocalMmapStorage>> {
        &self.companion_p1d
    }

    #[inline]
    pub fn index_view(&self) -> P3dPinnedIndexView<'_> {
        P3dPinnedIndexView::from_validated(self.storage.index_bytes())
    }

    #[inline]
    pub fn metadata(&self) -> &MetadataIndex {
        self.companion_p1d.metadata()
    }

    #[inline]
    pub(super) fn decode_luts(&self) -> &StaticDecodeLutTables {
        &self.decode_luts
    }

    /// Returns the zero-copy [`ProvenanceView`] decoded from Section 0 (`31,744..32,768`),
    /// or `None` if the `.p3d` vault is unstamped (`magic == [0u8; 8]`).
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

    /// Returns the optional Section 6 (`Syncmer3DiIndex`) view over 5-bit `State3Di` Open Syncmers (`INV-P3D-3DI-SYNCMER-SHORTLIST-1`).
    #[inline]
    #[must_use]
    pub fn syncmer_3di_index(&self) -> Option<SyncmerIndexView<'_>> {
        self.index_view().syncmer_3di_index()
    }

    /// Returns the sorted dictionary of bound [`CofactorCode`]s present in Section 4 (`PV3DCOF1`, `INV-P3D-COFACTOR-CONTACT-INDEX-4`).
    #[inline]
    #[must_use]
    pub fn cofactor_codes(&self) -> &[CofactorCode] {
        self.index_view().soa_3d().cofactor_codes()
    }

    /// Deserializes the inverted `RoaringBitmap` of `P3dChainId` ordinals binding `code` in $O(\log C)$ dictionary lookup.
    #[inline]
    #[must_use]
    pub fn cofactor_bitmap(&self, code: CofactorCode) -> Option<RoaringBitmap> {
        let bytes = self.index_view().soa_3d().cofactor_bitmap_bytes(code)?;
        let mut bm = RoaringBitmap::deserialize_from(bytes).ok()?;
        bm.remove_run_compression();
        Some(bm)
    }

    /// Materializes the non-run `RoaringBitmap` of all `P3dChainId` ordinals with at least one bound cofactor (`cofactor = '*'`).
    #[inline]
    #[must_use]
    pub fn any_cofactor_bitmap(&self) -> RoaringBitmap {
        let mut bm = RoaringBitmap::from_sorted_iter(
            self.index_view()
                .soa_3d()
                .contact_chain_ids()
                .iter()
                .copied(),
        )
        .unwrap_or_default();
        bm.remove_run_compression();
        bm
    }

    /// Returns a zero-allocation iterator over all per-ligand [`LigandContactEntry`] records
    /// bound by `chain_id` in Section 4 (`PV3DCOF2`, $O(\log N_{\text{contact}})$ lookup).
    #[inline]
    #[must_use]
    pub fn chain_ligand_entries_iter(&self, chain_id: P3dChainId) -> ChainLigandEntriesIter<'_> {
        self.index_view()
            .soa_3d()
            .chain_ligand_entries_iter(chain_id.get() as usize)
    }

    /// Returns all per-ligand [`LigandContactEntry`] records bound by `chain_id` in Section 4
    /// (`PV3DCOF2`, $O(\log N_{\text{contact}})$ lookup).
    #[inline]
    #[must_use]
    pub fn chain_ligand_entries(&self, chain_id: P3dChainId) -> Vec<LigandContactEntry<'_>> {
        self.index_view()
            .soa_3d()
            .chain_ligand_entries(chain_id.get() as usize)
    }

    /// Returns the sorted list of [`CofactorCode`]s bound by `chain_id` within `<= 4.5 Å` in $O(\log N_{\text{contact}})$ time.
    #[inline]
    #[must_use]
    pub fn chain_cofactors(&self, chain_id: P3dChainId) -> Vec<CofactorCode> {
        self.index_view()
            .soa_3d()
            .chain_cofactors(chain_id.get() as usize)
    }

    /// Returns the zero-copy slice of 0-based `ModelAtomIdx0` residue positions in `chain_id`
    /// within `<= 4.5 Å` of bound cofactors (concatenated per-ligand slices).
    #[inline]
    #[must_use]
    pub fn chain_cofactor_contact_positions(&self, chain_id: P3dChainId) -> &[u16] {
        self.index_view()
            .soa_3d()
            .chain_cofactor_contact_positions(chain_id.get() as usize)
    }

    /// Returns the number of shared assembly entries stored in Section 4 `PV3DASM2` (`0` when absent).
    #[inline]
    #[must_use]
    pub fn assembly_entry_count(&self) -> usize {
        self.index_view().assembly_entry_count()
    }

    /// Returns the $O(1)$ per-chain [`RawChainAssemblyMeta`] from Section 4 `PV3DASM2` (`None` when absent).
    #[inline]
    #[must_use]
    pub fn chain_assembly_meta(&self, chain_id: P3dChainId) -> Option<RawChainAssemblyMeta> {
        self.index_view().chain_assembly_meta(chain_id)
    }

    /// Returns the $O(1)$ shared `PV3DASM2` entry ordinal for `chain_id` (`None` when absent/monomer).
    #[inline]
    #[must_use]
    pub fn assembly_entry_id(&self, chain_id: P3dChainId) -> Option<u32> {
        self.index_view().assembly_entry_id(chain_id)
    }

    /// Returns the $O(1)$ zero-copy slice of [`RawAssemblyOp`]s for shared `entry_id` (`&[]` when invalid).
    #[inline]
    #[must_use]
    pub fn assembly_ops_for_entry(&self, entry_id: u32) -> &[RawAssemblyOp] {
        P3dPinnedIndexView::from_validated(self.storage.index_bytes())
            .assembly_ops_for_entry(entry_id)
    }

    /// Returns the $O(1)$ zero-copy slice of [`RawAssemblyOp`]s for `chain_id` from Section 4 `PV3DASM2` (`&[]` when absent).
    #[inline]
    #[must_use]
    pub fn assembly_ops_for_chain(&self, chain_id: P3dChainId) -> &[RawAssemblyOp] {
        P3dPinnedIndexView::from_validated(self.storage.index_bytes())
            .assembly_ops_for_chain(chain_id)
    }

    /// Returns `true` when Section 4 contains a `PV3DREF1` Segment-Aware Reference Sequence Sub-Arena.
    #[inline]
    #[must_use]
    pub fn has_ref_seq_sub_arena(&self) -> bool {
        self.index_view().has_ref_seq_sub_arena()
    }

    /// Returns the zero-copy `PV3DREF1` [`RawRefSeqSegment`] slice for `chain_id` (`&[]` on linear chains).
    #[inline]
    #[must_use]
    pub fn chain_ref_segments(&self, chain_id: P3dChainId) -> &[RawRefSeqSegment] {
        P3dPinnedIndexView::from_validated(self.storage.index_bytes()).chain_ref_segments(chain_id)
    }

    /// Returns `true` when Section 4 contains a `PV3DSSB1` Authoritative Disulfide Sub-Arena.
    #[inline]
    #[must_use]
    pub fn has_disulfide_sub_arena(&self) -> bool {
        self.index_view().has_disulfide_sub_arena()
    }

    /// Returns the zero-copy `PV3DSSB1` sub-arena view when present.
    #[inline]
    #[must_use]
    pub fn disulfide_sub_arena(&self) -> Option<DisulfideSubArenaView<'_>> {
        P3dPinnedIndexView::from_validated(self.storage.index_bytes()).disulfide_sub_arena()
    }

    /// Returns `(intra_chain_pairs, inter_chain_positions)` from `PV3DSSB1` for `chain_id`
    /// (`(&[], &[])` when absent).
    #[inline]
    #[must_use]
    pub fn chain_disulfides(&self, chain_id: P3dChainId) -> (&[RawDisulfidePair], &[u16]) {
        P3dPinnedIndexView::from_validated(self.storage.index_bytes()).chain_disulfides(chain_id)
    }

    /// Returns authoritative intra-chain disulfide pairs from `PV3DSSB1` for `chain_id` (`&[]` when absent).
    #[inline]
    #[must_use]
    pub fn chain_intra_disulfide_pairs(&self, chain_id: P3dChainId) -> &[RawDisulfidePair] {
        P3dPinnedIndexView::from_validated(self.storage.index_bytes())
            .chain_intra_disulfide_pairs(chain_id)
    }

    /// Returns authoritative inter-chain disulfide Cys positions from `PV3DSSB1` for `chain_id` (`&[]` when absent).
    #[inline]
    #[must_use]
    pub fn chain_interchain_disulfide_positions(&self, chain_id: P3dChainId) -> &[u16] {
        P3dPinnedIndexView::from_validated(self.storage.index_bytes())
            .chain_interchain_disulfide_positions(chain_id)
    }

    /// Computes the $O(1)$ zero-copy [`ChainPriorityRankKey`] for `cid` using Section 1 (`ChainJoinDir`)
    /// and Section 4 (`SoaStructure3dView`) (`INV-P3D-COVERAGE-TIER-PRIORITY`).
    ///
    /// Partitions candidates by [`ChainCoverageTier`] (`FullOrNearFull >= 80%`, `FoldedDomain 33.3%..80% && >= 40 aa`,
    /// `PeptideFragment < 33.3% || < 40 aa`) before ordering experimental chains (`WwPdb` with lowest resolution)
    /// ahead of predicted chains (`AfdbSwissProt`, `AfdbProteome`, ..., sorted by highest `mean_plddt`).
    #[inline]
    #[must_use]
    pub fn chain_priority_key(
        &self,
        cid: P3dChainId,
        target_seq_len: Option<u16>,
    ) -> ChainPriorityRankKey {
        self.index_view().chain_priority_key(cid, target_seq_len)
    }

    /// Target-accession-aware sibling of [`Self::chain_priority_key`].
    #[inline]
    #[must_use]
    pub fn chain_priority_key_for_target(
        &self,
        cid: P3dChainId,
        target_seq_len: Option<u16>,
        target: RefSegmentTarget<'_>,
    ) -> ChainPriorityRankKey {
        self.index_view()
            .chain_priority_key_for_target(cid, target_seq_len, target)
    }
}

#[inline]
pub(super) fn format_pipe_prefix_stack<'a>(
    buf: &'a mut [u8; 64],
    tag: [u8; 2],
    token: &str,
    trailing_pipe: bool,
) -> Option<&'a str> {
    if !token.is_ascii() {
        return None;
    }
    let needed = 3usize
        .saturating_add(token.len())
        .saturating_add(usize::from(trailing_pipe));
    if needed > buf.len() {
        return None;
    }
    buf[0] = tag[0];
    buf[1] = tag[1];
    buf[2] = b'|';
    for (dst, src) in buf[3..3 + token.len()].iter_mut().zip(token.bytes()) {
        *dst = src.to_ascii_uppercase();
    }
    if trailing_pipe {
        buf[3 + token.len()] = b'|';
    }
    core::str::from_utf8(&buf[..needed]).ok()
}

#[inline]
pub(super) fn for_each_unique_nonempty_probe<'a, F>(probes: &[&'a str], mut visitor: F)
where
    F: FnMut(&'a str),
{
    for (idx, &probe) in probes.iter().enumerate() {
        if !probe.is_empty() && !probes[..idx].contains(&probe) {
            visitor(probe);
        }
    }
}

impl<S: VaultStorage> StructureVaultReader<S> {
    /// Returns the zero-copy 5-bit packed `State3Di` byte slice and residue length for `chain_id`
    /// directly from Section 3 (`State3DiArena`, zero I/O, zero heap allocation).
    #[inline]
    pub fn chain_3di_packed(&self, chain_id: P3dChainId) -> anyhow::Result<(&[u8], usize)> {
        P3dPinnedIndexView::from_validated(self.storage.index_bytes()).chain_3di_packed(chain_id)
    }

    /// Unpacks the 5-bit `State3Di` structural alphabet profile for `chain_id` from Section 3 (`State3DiArena`, zero I/O).
    #[inline]
    pub fn unpack_chain_3di(&self, chain_id: P3dChainId) -> anyhow::Result<Vec<State3Di>> {
        let (slice, len) = self.chain_3di_packed(chain_id)?;
        if len == 0 {
            return Ok(Vec::new());
        }
        let states = unpack_3di_5bit(slice, len)
            .ok_or_else(|| anyhow::anyhow!("Invalid 5-bit State3Di token in P3D State3DiArena"))?;
        if states.iter().all(|&s| s == State3Di::Unknown) {
            return Ok(Vec::new());
        }
        Ok(states)
    }

    /// Returns `true` if the companion `.p3d.p1d` core stores mandatory 5-bit packed `Residue` sequences
    /// (`P3D_FLAG_HAS_PACKED_RESIDUES`).
    #[inline]
    #[must_use]
    pub fn has_packed_residues(&self) -> bool {
        let view = P3dPinnedIndexView::from_validated(self.storage.index_bytes());
        (view.header().flags & P3D_FLAG_HAS_PACKED_RESIDUES) != 0
    }

    /// Returns a pre-validated [`P3dPackedResidueTable`] for zero-overhead batch chain residue resolution
    /// inside hot loops without repeating section-header validation per lookup.
    #[inline]
    #[must_use]
    pub fn packed_residue_table(&self) -> Option<P3dPackedResidueTable<'_>> {
        let view = P3dPinnedIndexView::from_validated(self.storage.index_bytes());
        if (view.header().flags & P3D_FLAG_HAS_PACKED_RESIDUES) == 0 {
            return None;
        }
        let p1d_view = self.companion_p1d.index_view();
        let centroid_aa_arena = p1d_view.centroid_aa_arena();
        Some(P3dPackedResidueTable {
            chains: view.chains(),
            p1d_view,
            centroid_aa_arena,
        })
    }

    /// Returns the zero-copy 5-bit packed `Residue` byte slice and residue length (`span_len`) for `chain_id`
    /// directly from the companion `.p3d.p1d` `CentroidAaArena` (zero I/O, zero heap allocation, `INV-P3-UNIFIED-PK`).
    #[inline]
    pub fn chain_residues_packed(&self, chain_id: P3dChainId) -> anyhow::Result<(&[u8], u16)> {
        let table = self.packed_residue_table().ok_or_else(|| {
            anyhow::anyhow!("P3D vault missing mandatory P3D_FLAG_HAS_PACKED_RESIDUES")
        })?;
        table.chain_residues_packed(chain_id)
    }

    /// Resolves a validated [`P3dResidueSlice`] (`FullChainPacked` or `SubChainWindow`) for `[start_0based .. start_0based + slice_len)`.
    #[inline]
    #[must_use]
    pub fn resolve_residue_slice(
        &self,
        chain_id: P3dChainId,
        start_0based: u16,
        slice_len: u16,
    ) -> Option<P3dResidueSlice<'_>> {
        self.packed_residue_table()?
            .resolve_residue_slice(chain_id, start_0based, slice_len)
    }

    /// Unpacks a `[start_0based .. start_0based + slice_len)` sub-domain window of the 5-bit `Residue`
    /// sequence for `chain_id` from Section 3 (`State3DiArena`, zero I/O) directly into caller buffer `out`
    /// with zero heap allocations after warmup.
    #[inline]
    pub fn unpack_chain_residues_window(
        &self,
        chain_id: P3dChainId,
        start_0based: u16,
        slice_len: u16,
        out: &mut Vec<Residue>,
    ) -> anyhow::Result<bool> {
        let _ = self.chain_residues_packed(chain_id)?;
        let Some(slice) = self.resolve_residue_slice(chain_id, start_0based, slice_len) else {
            return Ok(false);
        };
        Ok(slice.unpack_into(out))
    }

    /// Unpacks the mandatory 5-bit `Residue` sequence for `chain_id` from Section 3 (`State3DiArena`, zero I/O,
    /// mandatory packed residue validation).
    #[inline]
    pub fn unpack_chain_residues(&self, chain_id: P3dChainId) -> anyhow::Result<Vec<Residue>> {
        let (slice, span_len) = self.chain_residues_packed(chain_id)?;
        if span_len == 0 {
            return Ok(Vec::new());
        }
        unpack_residues_5bit(slice, span_len as usize)
            .ok_or_else(|| anyhow::anyhow!("Invalid 5-bit Residue token in P3D State3DiArena"))
    }

    fn decode_chain_conformations<'a>(
        &self,
        view: &'a P3dPinnedIndexView<'a>,
        entry: &RawP3dChainEntry,
        c_idx: usize,
        chain_id: P3dChainId,
    ) -> anyhow::Result<(
        &'a RawConformationEntry,
        Vec<ConformationStateRole>,
        StoredEnsemble3D,
    )> {
        let soa = view.soa_3d();
        let conf_range = entry.conf_id_range(soa.conf_count(c_idx));
        let conf_slice = view
            .confs()
            .get(conf_range.start as usize..conf_range.end as usize)
            .ok_or_else(|| anyhow::anyhow!("P3D ConformationDir range out of bounds"))?;
        let state0_conf = conf_slice
            .first()
            .ok_or_else(|| anyhow::anyhow!("P3D chain has 0 conformations"))?;
        if !state0_conf.is_reference_state() {
            anyhow::bail!(
                "First conformation of P3dChainId {} is not ReferenceState0",
                chain_id.get()
            );
        }

        // Coalesce all conformation extents for this chain into 1 fetch
        let first_extent = state0_conf
            .frame_extent()
            .ok_or_else(|| anyhow::anyhow!("Invalid ShardId on State 0 RawConformationEntry"))?;
        let last_conf = conf_slice.last().unwrap_or(state0_conf);
        let last_extent = last_conf
            .frame_extent()
            .ok_or_else(|| anyhow::anyhow!("Invalid ShardId on tail RawConformationEntry"))?;
        let total_span_bytes = u32::try_from(
            (last_extent.offset + u64::from(last_extent.len)).saturating_sub(first_extent.offset),
        )?;
        let coalesced_extent =
            ByteExtent::new(first_extent.shard, first_extent.offset, total_span_bytes);
        let arena_bytes = self.storage.fetch_extent(coalesced_extent)?;

        let rel0_end = state0_conf.total_frame_byte_len() as usize;
        let state0_slice = arena_bytes
            .get(0..rel0_end)
            .ok_or_else(|| anyhow::anyhow!("State 0 frame slice out of bounds"))?;
        let state0 = AnchoredTorsionFrame::from_bytes(state0_slice)?;
        let residue_len = NonZeroU16::new(u16::try_from(state0.len())?)
            .ok_or_else(|| anyhow::anyhow!("State 0 AnchoredTorsionFrame has 0 residues"))?;

        let mut state_roles = Vec::with_capacity(conf_slice.len());
        state_roles.push(ConformationStateRole::ReferenceState0 { residue_len });

        let mut variant_deltas = Vec::with_capacity(conf_slice.len().saturating_sub(1));
        let tables = &view.header().global_rans_cdfs;
        for var_conf in &conf_slice[1..] {
            let parent_conf_id = var_conf
                .parent_conf_id()
                .ok_or_else(|| anyhow::anyhow!("Variant conformation missing parent_conf_id"))?;
            state_roles.push(ConformationStateRole::DeltaVariant {
                parent_conf_id,
                condition_dict_id: var_conf.condition_dict_id,
            });
            let rel_start = usize::try_from(var_conf.frame_offset - first_extent.offset)?;
            let rel_end = rel_start + (var_conf.total_frame_byte_len() as usize);
            let var_slice = arena_bytes
                .get(rel_start..rel_end)
                .ok_or_else(|| anyhow::anyhow!("Variant conformation slice out of bounds"))?;
            let delta = ConformationDelta::decode_rans_with_lut(
                tables,
                &self.decode_luts,
                &state0,
                var_slice,
            )?;
            variant_deltas.push(delta);
        }
        Ok((
            state0_conf,
            state_roles,
            StoredEnsemble3D {
                state0,
                variant_deltas,
            },
        ))
    }

    fn resolve_loaded_chain_termini(
        &self,
        c_idx: usize,
        input: crate::metadata::P3dChainTerminiInput<'_>,
    ) -> pvault_core::types::SequenceTermini {
        self.companion_p1d.index_view().soa_biophys().map_or_else(
            || {
                crate::metadata::resolve_p3d_chain_termini(
                    input,
                    crate::metadata::global_uniprot_reference().as_deref(),
                )
            },
            |s| s.seq_termini(c_idx),
        )
    }

    /// Prefetches `State 0` conformation frame extents in `.p3d.pack` for `chain_ids` via
    /// coalesced batched `MADV_WILLNEED` without allocating throwaway `Vec<Bytes>`
    /// (`INV-P3D-STATE0-HINGE-6`).
    pub fn prefetch_state0_frames(&self, chain_ids: &[P3dChainId]) {
        if chain_ids.is_empty() {
            return;
        }
        let view = self.index_view();
        let chains = view.chains();
        let confs = view.confs();
        let mut extents: Vec<ByteExtent> = Vec::with_capacity(chain_ids.len());
        for &cid in chain_ids {
            if let Some(ext) = chains
                .get(cid.get() as usize)
                .and_then(|e| confs.get(e.first_conf_id as usize))
                .and_then(RawConformationEntry::frame_extent)
            {
                extents.push(ext);
            }
        }
        if !extents.is_empty() {
            self.storage.advise_willneed_extents(&extents);
        }
    }

    fn decode_chain_state0_only<'a>(
        &self,
        view: &'a P3dPinnedIndexView<'a>,
        entry: &RawP3dChainEntry,
        chain_id: P3dChainId,
    ) -> anyhow::Result<DecodedChainConfs<'a>> {
        let state0_conf = view
            .confs()
            .get(entry.first_conf_id as usize)
            .ok_or_else(|| anyhow::anyhow!("P3D State 0 conformation out of bounds"))?;
        if !state0_conf.is_reference_state() {
            anyhow::bail!(
                "First conformation of P3dChainId {} is not ReferenceState0",
                chain_id.get()
            );
        }
        let extent = state0_conf
            .frame_extent()
            .ok_or_else(|| anyhow::anyhow!("Invalid ShardId on State 0 RawConformationEntry"))?;
        let bytes = self.storage.fetch_extent(extent)?;
        let state0 = AnchoredTorsionFrame::from_bytes(&bytes)?;
        let residue_len = NonZeroU16::new(u16::try_from(state0.len())?)
            .ok_or_else(|| anyhow::anyhow!("State 0 AnchoredTorsionFrame has 0 residues"))?;
        Ok(DecodedChainConfs {
            state0_conf,
            state_roles: vec![ConformationStateRole::ReferenceState0 { residue_len }],
            ensemble: StoredEnsemble3D {
                state0,
                variant_deltas: Vec::new(),
            },
            desc_policy: ChainDescriptionPolicy::SkipProseWhenBiophysPresent,
        })
    }

    fn resolve_chain_header_for_policy(
        &self,
        chain_id: P3dChainId,
        raw_seq_id: SeqId,
        desc_policy: ChainDescriptionPolicy,
    ) -> (String, String) {
        let need_desc = matches!(desc_policy, ChainDescriptionPolicy::IncludeProse)
            || self.companion_p1d.index_view().soa_biophys().is_none();
        if need_desc {
            self.metadata()
                .get_header(raw_seq_id)
                .unwrap_or_else(|_| (format!("chain_{}", chain_id.get()), String::new()))
        } else {
            let acc = self
                .metadata()
                .get_accession(raw_seq_id)
                .unwrap_or_else(|_| format!("chain_{}", chain_id.get()));
            (acc, String::new())
        }
    }

    fn assemble_resolved_chain(
        &self,
        view: &P3dPinnedIndexView<'_>,
        chain_id: P3dChainId,
        entry: &RawP3dChainEntry,
        decoded: DecodedChainConfs<'_>,
    ) -> anyhow::Result<ResolvedP3dChain> {
        let DecodedChainConfs {
            state0_conf,
            state_roles,
            ensemble,
            desc_policy,
        } = decoded;
        let c_idx = chain_id.get() as usize;
        let seq_hash = entry
            .seq_hash()
            .ok_or_else(|| anyhow::anyhow!("Invalid SeqHash64 in RawP3dChainEntry"))?;
        let span = entry
            .residue_span()
            .ok_or_else(|| anyhow::anyhow!("Invalid canonical span in RawP3dChainEntry"))?;
        let soa = view.soa_3d();
        let resolution = soa.resolution(c_idx);
        let release_date = soa.release_date(c_idx);

        let states_3di = self.unpack_chain_3di(chain_id)?;
        let residues = self.unpack_chain_residues(chain_id)?;
        let raw_seq_id = SeqId::new(chain_id.get())
            .ok_or_else(|| anyhow::anyhow!("Invalid SeqId for P3dChainId"))?;
        let (accession, description) =
            self.resolve_chain_header_for_policy(chain_id, raw_seq_id, desc_policy);
        let secondary_accession = self.secondary_accession(chain_id).map(str::to_owned);
        let tax_id = self.metadata().seq_tax_id(raw_seq_id);
        let source = soa
            .source(c_idx)
            .or_else(|| state0_conf.source())
            .unwrap_or(StructureSource::AfdbSwissProt);
        let license = soa
            .license_kind(c_idx)
            .or_else(|| state0_conf.license_kind())
            .unwrap_or_else(|| source.default_license_kind());
        let col0_quality_q = soa.mean_plddt_q(c_idx);
        let col1_worst_quality_q = soa.min_plddt_q(c_idx);
        let (mean_plddt, mean_b_factor) = decode_modality_scalar_quality(source, col0_quality_q);

        let bound_cofactors = soa.chain_cofactors(c_idx);
        let cofactor_contact_positions = soa.chain_cofactor_contact_positions_union(c_idx);
        let ligand_contacts: Vec<P3dLigandContactInput> = soa
            .chain_ligand_entries_iter(c_idx)
            .map(P3dLigandContactInput::from_entry)
            .collect();

        let polymer_span_len = ensemble.state0.polymer_span_len();
        let (seqres_full_len, seqres_n_lead, seqres_c_tail) =
            decode_validated_seqres_metrics(state0_conf, polymer_span_len);
        let full_chain_len = u16::try_from(
            span.start()
                .as_usize()
                .saturating_add(polymer_span_len)
                .saturating_add(usize::from(seqres_c_tail))
                .max(usize::from(seqres_full_len)),
        )
        .unwrap_or(u16::MAX);
        let termini = self.resolve_loaded_chain_termini(
            c_idx,
            crate::metadata::P3dChainTerminiInput {
                span,
                gap_runs: &ensemble.state0.gap_runs,
                full_chain_len: 0,
                source,
                accession: &accession,
                secondary_accession: secondary_accession.as_deref(),
                description: &description,
            },
        );

        Ok(ResolvedP3dChain {
            chain_id,
            accession,
            secondary_accession,
            description,
            tax_id,
            seq_hash,
            span,
            full_chain_len,
            seqres_full_len,
            seqres_n_lead,
            seqres_c_tail,
            termini,
            mean_plddt,
            mean_b_factor,
            col0_quality_q,
            col1_worst_quality_q,
            resolution,
            release_date,
            source,
            license,
            residues,
            state_roles,
            states_3di,
            ensemble,
            bound_cofactors,
            cofactor_contact_positions,
            ligand_contacts,
            disulfide_pairs: soa.chain_intra_disulfide_pairs(c_idx).to_vec(),
            interchain_disulfide_positions: soa
                .chain_interchain_disulfide_positions(c_idx)
                .to_vec(),
            ref_segments: soa.chain_ref_segments(c_idx).to_vec(),
        })
    }

    /// Decodes the complete [`ResolvedP3dChain`] (`State 0` `AnchoredTorsionFrame`, `States 1..M`
    /// `ConformationDelta`s, `State3Di` tokens, `Residue` sequence, and `ConformationStateRole`s) for `chain_id`.
    pub fn load_chain(&self, chain_id: P3dChainId) -> anyhow::Result<ResolvedP3dChain> {
        let view = self.index_view();
        let c_idx = chain_id.get() as usize;
        let entry = view
            .chain_entry(chain_id)
            .ok_or_else(|| anyhow::anyhow!("Invalid P3dChainId {}", chain_id.get()))?;
        let (state0_conf, state_roles, ensemble) =
            self.decode_chain_conformations(&view, entry, c_idx, chain_id)?;
        self.assemble_resolved_chain(
            &view,
            chain_id,
            entry,
            DecodedChainConfs {
                state0_conf,
                state_roles,
                ensemble,
                desc_policy: ChainDescriptionPolicy::IncludeProse,
            },
        )
    }

    /// Loads a `State 0`-only [`ResolvedP3dChain`] for geometry-only callers without fetching or
    /// rANS-decoding variant conformations `1..M`, and skips cold `.p1d.pvpack` `HeaderPage`
    /// decompression whenever `companion_p1d` has `soa_biophys()` (`INV-P3D-STATE0-HINGE-6`).
    pub fn load_chain_state0(&self, chain_id: P3dChainId) -> anyhow::Result<ResolvedP3dChain> {
        let view = self.index_view();
        let entry = view
            .chain_entry(chain_id)
            .ok_or_else(|| anyhow::anyhow!("Invalid P3dChainId {}", chain_id.get()))?;
        let decoded = self.decode_chain_state0_only(&view, entry, chain_id)?;
        self.assemble_resolved_chain(&view, chain_id, entry, decoded)
    }

    /// Loads only the `State 0` reference `AnchoredTorsionFrame`, modality-tagged `mean_quality_q`,
    /// and `StructureSource` for `chain_id` without decoding variant conformations `1..M`.
    pub fn load_state0_frame(
        &self,
        chain_id: P3dChainId,
    ) -> anyhow::Result<(AnchoredTorsionFrame, u8, StructureSource)> {
        let view = self.index_view();
        let entry = view
            .chain_entry(chain_id)
            .ok_or_else(|| anyhow::anyhow!("Invalid P3dChainId {}", chain_id.get()))?;
        let state0_conf = view
            .confs()
            .get(entry.first_conf_id as usize)
            .ok_or_else(|| anyhow::anyhow!("P3D State 0 conformation out of bounds"))?;
        let extent = state0_conf
            .frame_extent()
            .ok_or_else(|| anyhow::anyhow!("Invalid ShardId on State 0 RawConformationEntry"))?;
        let bytes = self.storage.fetch_extent(extent)?;
        let frame = AnchoredTorsionFrame::from_bytes(&bytes)?;
        let src = state0_conf
            .source()
            .unwrap_or(StructureSource::AfdbSwissProt);
        Ok((frame, state0_conf.mean_quality_q, src))
    }
}

#[cfg(test)]
mod tests;
