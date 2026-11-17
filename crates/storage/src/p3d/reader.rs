//! Zero-Copy `.p3d` Query & Cross-Table Biological Identity Join Engine (`pvault_storage::p3d::reader`).

pub use super::geometry::{evaluate_3d_geometry_report, evaluate_3d_geometry_report_with_entropy};

use super::backend::LocalP3dMmapStorage;
use super::format::{
    AccessionDomainQuery, AfdbModelSelector, ChainHomologyMatchInput, ChainLookupQuery,
    ChainPriorityRankKey, CrossTableJoinKey, MAX_LINKED_P3D_CHAINS, P3D_FLAG_HAS_PACKED_RESIDUES,
    P3dCanonicalSpan, P3dChainSearchHitDto, P3dChainSelector, P3dPinnedIndexView, ResolvedP3dChain,
    StoredEnsemble3D, certify_homologous_chain_window,
};
use crate::backend::{LocalMmapStorage, VaultStorage};
use crate::format::{
    BiophysSchemaPolicy, IntegrityPolicy, PinnedIndexView, p3d_p1d_companion_path,
};
use crate::metadata::MetadataIndex;
use crate::reader::VaultReader;
use crate::syncmer_index::SyncmerIndexView;
use core::num::NonZeroU32;
use pvault_3d::conf_delta::ConformationDelta;
use pvault_3d::nerf::AnchoredTorsionFrame;
use pvault_codec::tables::StaticDecodeLutTables;
use pvault_core::packed::{
    packed_5bit_byte_len, unpack_3di_5bit, unpack_residues_5bit, unpack_residues_5bit_into,
};
use pvault_core::types::{
    ByteExtent, ClusterId, CofactorCode, ConformationStateRole, DatasetProvenance, LicenseKind,
    P3dChainId, ProvenanceView, RawConformationEntry, RawP3dChainEntry, Residue, SectionKind,
    SeqId, SoaStructure3dView, State3Di, StructureSource, StructureSourceSummaryDto, TaxId,
    decode_modality_scalar_quality,
};
use roaring::RoaringBitmap;
use std::num::NonZeroU16;
use std::path::Path;
use std::sync::Arc;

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
fn contains_ascii_case_insensitive(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return true;
    }
    if needle.len() > haystack.len() {
        return false;
    }
    haystack
        .as_bytes()
        .windows(needle.len())
        .any(|w| w.eq_ignore_ascii_case(needle.as_bytes()))
}

/// Zero-copy query and cross-table join engine over an orthogonal `.p3d` Structural Vault.
pub struct StructureVaultReader<S: VaultStorage = LocalP3dMmapStorage> {
    storage: S,
    companion_p1d: Arc<VaultReader<LocalMmapStorage>>,
    decode_luts: Box<StaticDecodeLutTables>,
    source_breakdown: std::sync::OnceLock<Vec<StructureSourceSummaryDto>>,
    column_stats: std::sync::OnceLock<Box<pvault_core::column_stats::P3dColumnStats>>,
    pipe_presence: std::sync::OnceLock<crate::metadata::UniProtPipePrefixPresence>,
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

        Ok(Self {
            storage,
            companion_p1d,
            decode_luts,
            source_breakdown: std::sync::OnceLock::new(),
            column_stats: std::sync::OnceLock::new(),
            pipe_presence: std::sync::OnceLock::new(),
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

    /// Returns `true` if this `.p3d` vault contains at least one experimental (`pdb100` / `wwpdb` / `scope40`) chain.
    #[inline]
    #[must_use]
    pub fn has_experimental_structures(&self) -> bool {
        self.source_breakdown().iter().any(|s| {
            s.chain_count > 0 && matches!(s.source_id.as_str(), "pdb100" | "wwpdb" | "scope40")
        })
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

    /// Returns the sorted list of [`CofactorCode`]s bound by `chain_id` within `<= 4.5 Å` in $O(\log N_{\text{contact}})$ time.
    #[inline]
    #[must_use]
    pub fn chain_cofactors(&self, chain_id: P3dChainId) -> Vec<CofactorCode> {
        self.index_view()
            .soa_3d()
            .chain_cofactors(chain_id.get() as usize)
    }

    /// Returns the zero-copy slice of 0-based residue positions in `chain_id` within `<= 4.5 Å` of any bound cofactor.
    #[inline]
    #[must_use]
    pub fn chain_cofactor_contact_positions(&self, chain_id: P3dChainId) -> &[u16] {
        self.index_view()
            .soa_3d()
            .chain_cofactor_contact_positions(chain_id.get() as usize)
    }

    /// Computes the $O(1)$ zero-copy [`ChainPriorityRankKey`] for `cid` using Section 1 (`ChainJoinDir`)
    /// and Section 4 (`SoaStructure3dView`) (`INV-P3D-COVERAGE-TIER-PRIORITY`).
    ///
    /// Partitions candidates by [`ChainCoverageTier`] (`FullOrNearFull >= 80%`, `FoldedDomain 33.3%..80% && >= 40 aa`,
    /// `PeptideFragment < 33.3% || < 40 aa`) before ordering experimental chains (`WwPdb` with lowest resolution,
    /// then `Scope40`) ahead of predicted chains (`AfdbSwissProt`, `AfdbProteome`, ..., sorted by highest `mean_plddt`).
    #[inline]
    #[must_use]
    pub fn chain_priority_key(
        &self,
        cid: P3dChainId,
        target_seq_len: Option<u16>,
    ) -> ChainPriorityRankKey {
        self.index_view().chain_priority_key(cid, target_seq_len)
    }

    /// Ranks candidate `P3dChainId`s in $O(1)$ zero-copy time per candidate using [`P3dPinnedIndexView::chain_priority_key`]
    /// (`INV-P3D-COVERAGE-TIER-PRIORITY`, `INV-P3D-VALIDATED-VIEW-O1`, `INV-3DI-QUERY-CERTIFIED-FIRST-1`).
    ///
    /// When `target_seq_len` is `None`, derives `effective_target_len` in $O(M)$ metadata time from
    /// canonical `!source.is_experimental()` reference chains (`max(span_start + span_len)` across
    /// `<AC>` + `<AC>-F2..FN` sibling tiles), falling back to `max(span_len)` across `candidates`
    /// only when no non-experimental canonical reference chain exists.
    fn sort_p3d_candidates_by_priority(
        &self,
        candidates: &mut [P3dChainId],
        target_seq_len: Option<u16>,
    ) {
        if candidates.len() <= 1 {
            return;
        }
        let view = self.index_view();
        let effective_target_len = target_seq_len
            .or_else(|| self.derive_canonical_non_exp_target_len(&view, candidates))
            .or_else(|| {
                let chains = view.chains();
                candidates
                    .iter()
                    .filter_map(|&cid| chains.get(cid.get() as usize).map(|e| e.span_len))
                    .max()
            });
        candidates.sort_by_key(|&cid| view.chain_priority_key(cid, effective_target_len));
    }

    fn derive_canonical_non_exp_target_len(
        &self,
        view: &P3dPinnedIndexView<'_>,
        candidates: &[P3dChainId],
    ) -> Option<u16> {
        let chains = view.chains();
        let soa = view.soa_3d();
        let mut tiles = Vec::new();
        for &cid in candidates {
            let c_idx = cid.get() as usize;
            if soa
                .source(c_idx)
                .is_some_and(StructureSource::is_experimental)
            {
                continue;
            }
            if !tiles.contains(&cid) {
                tiles.push(cid);
            }
            if let Some(sid) = SeqId::new(cid.get())
                && let Ok(prim) = self.metadata().get_accession(sid)
            {
                let base_ac = extract_canonical_tile_base_ac(&prim);
                if !base_ac.is_empty() {
                    self.collect_non_exp_tiles_for_base_ac(view, base_ac, &mut tiles);
                }
            }
        }
        tiles
            .into_iter()
            .filter_map(|cid| {
                chains
                    .get(cid.get() as usize)
                    .map(|e| e.span_start.saturating_add(e.span_len))
            })
            .max()
    }

    fn collect_non_exp_tiles_for_base_ac(
        &self,
        view: &P3dPinnedIndexView<'_>,
        base_ac: &str,
        out: &mut Vec<P3dChainId>,
    ) {
        if base_ac.is_empty() || base_ac.len() > 24 || !base_ac.is_ascii() {
            return;
        }
        let soa = view.soa_3d();
        let mut push_non_exp = |raw_id: u32| {
            if !soa
                .source(raw_id as usize)
                .is_some_and(StructureSource::is_experimental)
                && let Some(cid) = P3dChainId::new(raw_id)
                && !out.contains(&cid)
            {
                out.push(cid);
            }
        };

        let mut ac_buf = [0u8; 32];
        for (dst, src) in ac_buf[..base_ac.len()].iter_mut().zip(base_ac.bytes()) {
            *dst = src.to_ascii_uppercase();
        }
        if let Ok(ac_up) = core::str::from_utf8(&ac_buf[..base_ac.len()]) {
            self.metadata()
                .for_each_exact_accession_seq_id(ac_up, |sid| push_non_exp(sid.get()));
            let mut pipe_hits = Vec::new();
            self.append_pipe_prefixed_accession_matches(ac_up, &mut pipe_hits);
            for cid in pipe_hits {
                push_non_exp(cid.get());
            }
        }

        let cap = NonZeroU32::new(64).unwrap_or(NonZeroU32::MIN);
        if base_ac.len() + 2 <= ac_buf.len() {
            ac_buf[base_ac.len()] = b'-';
            ac_buf[base_ac.len() + 1] = b'F';
            if let Ok(tile_prefix) = core::str::from_utf8(&ac_buf[..base_ac.len() + 2]) {
                self.scan_non_af_tile_prefix(tile_prefix, base_ac, cap, &mut push_non_exp);
                let pipe = self.pipe_presence();
                let mut pipe_buf = [0u8; 64];
                for (enabled, tag) in [(pipe.has_sp_pipe, b"sp"), (pipe.has_tr_pipe, b"tr")] {
                    if enabled
                        && let Some(pipe_prefix) =
                            format_pipe_prefix_stack(&mut pipe_buf, *tag, tile_prefix, false)
                    {
                        self.scan_non_af_tile_prefix(pipe_prefix, base_ac, cap, &mut push_non_exp);
                    }
                }
            }
        }

        let mut af_buf = [0u8; 32];
        if 3 + base_ac.len() + 2 <= af_buf.len() {
            af_buf[0] = b'A';
            af_buf[1] = b'F';
            af_buf[2] = b'-';
            for (dst, src) in af_buf[3..3 + base_ac.len()].iter_mut().zip(base_ac.bytes()) {
                *dst = src.to_ascii_uppercase();
            }
            af_buf[3 + base_ac.len()] = b'-';
            af_buf[4 + base_ac.len()] = b'F';
            if let Ok(af_prefix) = core::str::from_utf8(&af_buf[..5 + base_ac.len()]) {
                self.metadata()
                    .for_each_accession_prefix_seq_id(af_prefix, cap, |sid| {
                        if let Ok(acc) = self.metadata().get_accession(sid)
                            && AfdbModelSelector::parse(&acc)
                                .is_some_and(|af| af.ac.eq_ignore_ascii_case(base_ac))
                        {
                            push_non_exp(sid.get());
                        }
                    });
            }
        }

        let chains = view.chains();
        out.sort_by_key(|&cid| {
            let start = chains
                .get(cid.get() as usize)
                .map_or(u16::MAX, |e| e.span_start);
            (start, cid.get())
        });
    }

    fn scan_non_af_tile_prefix(
        &self,
        prefix: &str,
        base_ac: &str,
        cap: NonZeroU32,
        mut on_hit: impl FnMut(u32),
    ) {
        self.metadata()
            .for_each_accession_prefix_seq_id(prefix, cap, |sid| {
                if let Ok(acc) = self.metadata().get_accession(sid)
                    && is_matching_non_af_tile_accession(&acc, base_ac)
                {
                    on_hit(sid.get());
                }
            });
    }

    fn resolve_canonical_non_exp_tiles_for_query(
        &self,
        view: &P3dPinnedIndexView<'_>,
        query_or_ac: &str,
        raw_candidates: &[P3dChainId],
    ) -> Vec<P3dChainId> {
        let soa = view.soa_3d();
        let mut tiles = Vec::new();
        for &cid in raw_candidates {
            if soa
                .source(cid.get() as usize)
                .is_some_and(StructureSource::is_experimental)
            {
                continue;
            }
            if !tiles.contains(&cid) {
                tiles.push(cid);
            }
            if let Some(sid) = SeqId::new(cid.get())
                && let Ok(prim) = self.metadata().get_accession(sid)
            {
                let base_ac = extract_canonical_tile_base_ac(&prim);
                self.collect_non_exp_tiles_for_base_ac(view, base_ac, &mut tiles);
            }
        }
        if tiles.is_empty() {
            let base = extract_canonical_tile_base_ac(query_or_ac);
            self.collect_non_exp_tiles_for_base_ac(view, base, &mut tiles);
        }
        tiles
    }

    fn stitch_canonical_tiles(&self, tile_cids: &[P3dChainId]) -> Option<Vec<Residue>> {
        if tile_cids.is_empty() {
            return None;
        }
        let view = self.index_view();
        let chains = view.chains();
        let packed_table = self.packed_residue_table();
        let mut sorted_tiles = tile_cids.to_vec();
        sorted_tiles.sort_by_key(|&cid| {
            let start = chains
                .get(cid.get() as usize)
                .map_or(u16::MAX, |e| e.span_start);
            (start, cid.get())
        });
        sorted_tiles.dedup();

        let first_entry = chains.get(sorted_tiles[0].get() as usize)?;
        if first_entry.span_start != 0 || first_entry.span_len == 0 {
            return None;
        }
        let total_cap = sorted_tiles
            .iter()
            .filter_map(|&cid| {
                chains
                    .get(cid.get() as usize)
                    .map(|e| usize::from(e.span_start) + usize::from(e.span_len))
            })
            .max()?;
        let mut stitched = Vec::with_capacity(total_cap);
        let mut tile_scratch = Vec::new();

        for cid in sorted_tiles {
            let entry = chains.get(cid.get() as usize)?;
            if entry.span_len == 0 {
                continue;
            }
            let unpacked = packed_table
                .as_ref()
                .and_then(|tbl| {
                    let (packed, len) = tbl.chain_residues_packed(cid).ok()?;
                    unpack_residues_5bit_into(packed, len as usize, &mut tile_scratch).then_some(())
                })
                .is_some();
            if !unpacked {
                tile_scratch = self.unpack_chain_residues(cid).ok()?;
            }
            if tile_scratch.len() != usize::from(entry.span_len) {
                return None;
            }
            let tile_start = usize::from(entry.span_start);
            if tile_start > stitched.len() {
                return None;
            }
            let overlap = stitched.len() - tile_start;
            let cmp_len = overlap.min(tile_scratch.len());
            if stitched[tile_start..tile_start + cmp_len] != tile_scratch[..cmp_len] {
                return None;
            }
            if tile_scratch.len() > overlap {
                stitched.extend_from_slice(&tile_scratch[overlap..]);
            }
        }
        (!stitched.is_empty()).then_some(stitched)
    }

    /// Stitches the full-length (`origin = 0`) canonical `<AC> + <AC>-F2..FN` 5-bit reference
    /// amino-acid sequence for `query_or_ac` from [`P3dPackedResidueTable`] with zero `.p3d.pack`
    /// I/O (`INV-3DI-QUERY-CERTIFIED-FIRST-1`, `INV-AUDIT-CROSS-VAULT-PDOM-6`).
    #[must_use]
    pub fn stitch_canonical_reference_residues(&self, query_or_ac: &str) -> Option<Vec<Residue>> {
        let trimmed = query_or_ac.trim();
        if trimmed.is_empty() {
            return None;
        }
        let view = self.index_view();
        let pa = AccessionDomainQuery::parse(trimmed);
        let mut raw_cands = Vec::new();
        for_each_unique_nonempty_probe(&pa.join_probes(), |probe| {
            for cid in self.resolve_join(CrossTableJoinKey::ByAccession(probe)) {
                if !raw_cands.contains(&cid) {
                    raw_cands.push(cid);
                }
            }
        });
        let tiles = self.resolve_canonical_non_exp_tiles_for_query(&view, trimmed, &raw_cands);
        self.stitch_canonical_tiles(&tiles)
    }

    /// Returns `true` iff `.p3d` contains an experimental (`source.is_experimental()`) chain whose
    /// **primary accession** equals `stem_without_range` (case-insensitive, zero heap allocation;
    /// `INV-3DI-QUERY-CERTIFIED-FIRST-1`).
    #[must_use]
    pub fn has_experimental_primary_accession(&self, stem_without_range: &str) -> bool {
        let trimmed = stem_without_range.trim();
        if trimmed.is_empty() || trimmed.len() > 64 || !trimmed.is_ascii() {
            return false;
        }
        let view = self.index_view();
        let soa = view.soa_3d();
        let mut found = false;
        self.metadata()
            .for_each_exact_accession_seq_id(trimmed, |sid| {
                if soa
                    .source(sid.get() as usize)
                    .is_some_and(StructureSource::is_experimental)
                {
                    found = true;
                }
            });
        if found {
            return true;
        }
        if trimmed.bytes().any(|b| b.is_ascii_lowercase()) {
            let mut up_buf = [0u8; 64];
            for (dst, src) in up_buf[..trimmed.len()].iter_mut().zip(trimmed.bytes()) {
                *dst = src.to_ascii_uppercase();
            }
            if let Ok(up_str) = core::str::from_utf8(&up_buf[..trimmed.len()]) {
                self.metadata()
                    .for_each_exact_accession_seq_id(up_str, |sid| {
                        if soa
                            .source(sid.get() as usize)
                            .is_some_and(StructureSource::is_experimental)
                        {
                            found = true;
                        }
                    });
            }
        }
        found
    }

    /// Returns `true` iff `.p3d` contains at least one non-experimental (`!source.is_experimental()`)
    /// `AlphaFold` or canonical reference chain for `ac` (`<AC>`, `<AC>-F<N>`, or `AF-<AC>-F<N>`,
    /// zero `.p3d.pack` I/O; `INV-3DI-QUERY-NO-SILENT-ID-FALLBACK-2`).
    #[must_use]
    pub fn has_non_experimental_afdb_chain_for_ac(&self, ac: &str) -> bool {
        let trimmed = ac.trim();
        if trimmed.is_empty() {
            return false;
        }
        let view = self.index_view();
        let base_ac = extract_canonical_tile_base_ac(trimmed);
        let mut tiles = Vec::new();
        self.collect_non_exp_tiles_for_base_ac(&view, base_ac, &mut tiles);
        !tiles.is_empty()
    }

    fn collect_non_exp_exact_and_pipe_cids(
        &self,
        soa: &SoaStructure3dView<'_>,
        key: &str,
        include_pipe_prefixes: bool,
        exclude: &[P3dChainId],
    ) -> Vec<P3dChainId> {
        let mut tier = Vec::new();
        let mut push_non_exp = |raw_id: u32| {
            if !soa
                .source(raw_id as usize)
                .is_some_and(StructureSource::is_experimental)
                && let Some(cid) = P3dChainId::new(raw_id)
                && !exclude.contains(&cid)
                && !tier.contains(&cid)
            {
                tier.push(cid);
            }
        };
        self.metadata()
            .for_each_exact_accession_seq_id(key, |sid| push_non_exp(sid.get()));
        if include_pipe_prefixes {
            let mut pipe_cids = Vec::new();
            self.append_pipe_prefixed_accession_matches(key, &mut pipe_cids);
            for cid in pipe_cids {
                push_non_exp(cid.get());
            }
        }
        tier
    }

    fn collect_afdb_model_candidates(&self, af: AfdbModelSelector<'_>) -> Vec<P3dChainId> {
        let view = self.index_view();
        let soa = view.soa_3d();
        let target_dom_len = af
            .domain_range_1based
            .map(|(s1, e1)| e1.get().saturating_sub(s1.get()).saturating_add(1));
        let mut out = Vec::new();
        let mut buf = [0u8; 32];

        // Modality tier 1: literal "AF-<AC>-F<N>" primary accession
        if let Some(lit_key) = af.format_literal_afdb_key(&mut buf) {
            let mut tier1 = self.collect_non_exp_exact_and_pipe_cids(&soa, lit_key, false, &out);
            tier1.sort_by_key(|&cid| view.chain_priority_key(cid, target_dom_len));
            out.extend(tier1);
        }

        // Modality tier 2: bare or pipe-prefixed tile key "<AC>-F<N>" / "sp|<AC>-F<N>|*" primary accession
        if let Some(tile_key) = af.format_bare_afdb_key(&mut buf) {
            let mut tier2 = self.collect_non_exp_exact_and_pipe_cids(&soa, tile_key, true, &out);
            tier2.sort_by_key(|&cid| view.chain_priority_key(cid, target_dom_len));
            out.extend(tier2);
        }

        // Modality tier 3: canonical "<AC>" or "sp|<AC>|*" / "tr|<AC>|*" when N == 1, strictly non-experimental
        if af.fragment_num == 1
            && let Some(canon_ac) = af.format_canonical_ac(&mut buf)
        {
            let mut tier3 = self.collect_non_exp_exact_and_pipe_cids(&soa, canon_ac, true, &out);
            tier3.sort_by_key(|&cid| view.chain_priority_key(cid, target_dom_len));
            out.extend(tier3);
        }

        out
    }

    fn is_direct_primary_accession_match(
        &self,
        cid: P3dChainId,
        pa: &AccessionDomainQuery<'_>,
    ) -> bool {
        let Some(sid) = SeqId::new(cid.get()) else {
            return false;
        };
        let Ok(prim_acc) = self.metadata().get_accession(sid) else {
            return false;
        };
        let prim_pa = AccessionDomainQuery::parse(&prim_acc);
        pa.stem_without_range.eq_ignore_ascii_case(&prim_acc)
            || pa
                .stem_without_range
                .eq_ignore_ascii_case(prim_pa.stem_without_range)
            || (!pa.bare_accession.is_empty() && pa.bare_accession.eq_ignore_ascii_case(&prim_acc))
    }

    #[inline]
    fn apply_certified_window_to_chain(
        mut resolved: ResolvedP3dChain,
        win: super::format::CertifiedChainJoinWindow,
        dom_start0: u16,
    ) -> Option<ResolvedP3dChain> {
        let full_len = resolved.span.len();
        let c_start = usize::from(win.chain_start_0based);
        let c_end = c_start + usize::from(win.chain_atom_len);
        if (c_start..c_end) != (0..full_len) && !resolved.slice_to_range(c_start..c_end) {
            return None;
        }
        if (dom_start0 > 0 || resolved.source.is_experimental() || win.seq_start_0based > 0)
            && !resolved.set_canonical_origin_0based(win.canonical_origin_0based(dom_start0))
        {
            return None;
        }
        Some(resolved)
    }

    fn certify_candidate_chain_window(
        &self,
        chain_id: P3dChainId,
        view: &P3dPinnedIndexView<'_>,
        packed_table: Option<&P3dPackedResidueTable<'_>>,
        query: (&[Residue], Option<(NonZeroU16, NonZeroU16)>),
        chain_res_scratch: &mut Vec<Residue>,
    ) -> anyhow::Result<Option<super::format::CertifiedChainJoinWindow>> {
        let Some(entry) = view.chain_entry(chain_id) else {
            return Ok(None);
        };
        let (target_seq, explicit_domain) = query;
        let soa = view.soa_3d();
        let c_idx = chain_id.get() as usize;
        if let Some(tbl) = packed_table
            && let Ok((packed_5bit, chain_len)) = tbl.chain_residues_packed(chain_id)
            && unpack_residues_5bit_into(packed_5bit, chain_len as usize, chain_res_scratch)
        {
            return Ok(certify_homologous_chain_window(ChainHomologyMatchInput {
                target_seq,
                explicit_domain_1based: explicit_domain,
                chain_residues: chain_res_scratch,
                chain_span_start_0based: entry.span_start,
                chain_gap_runs: soa.chain_gap_runs(c_idx),
                is_experimental: soa
                    .source(c_idx)
                    .is_some_and(StructureSource::is_experimental),
            }));
        }
        let resolved = self.load_chain(chain_id)?;
        Ok(certify_homologous_chain_window(ChainHomologyMatchInput {
            target_seq,
            explicit_domain_1based: explicit_domain,
            chain_residues: &resolved.residues,
            chain_span_start_0based: entry.span_start,
            chain_gap_runs: &resolved.ensemble.state0.gap_runs,
            is_experimental: resolved.source.is_experimental(),
        }))
    }

    /// Resolves a [`ChainLookupQuery`] (`seq_hash`, optional `.pvault` `accession`, and `target_residues`)
    /// to its homology-certified, expression-tag-trimmed, canonical-origin-rebased [`ResolvedP3dChain`]
    /// (`INV-P3DJOIN-BIJECTIVE-WINDOW-8`, `INV-GEOM-COORD-PROJECTION-1`).
    pub fn resolve_and_load_matching_chain(
        &self,
        query: ChainLookupQuery<'_>,
    ) -> anyhow::Result<Option<ResolvedP3dChain>> {
        let seq_len = query.target_residues.len();
        if seq_len == 0 {
            return Ok(None);
        }

        let mut candidates = self.resolve_join(CrossTableJoinKey::BySeqHash(query.seq_hash));
        let mut acc_cids = Vec::new();
        let parsed_acc = query.accession.map(AccessionDomainQuery::parse);

        if let Some(ref pa) = parsed_acc {
            for_each_unique_nonempty_probe(&pa.join_probes(), |probe| {
                for cid in self.resolve_join(CrossTableJoinKey::ByAccession(probe)) {
                    if !acc_cids.contains(&cid) {
                        acc_cids.push(cid);
                    }
                    if !candidates.contains(&cid) {
                        candidates.push(cid);
                    }
                }
            });
        }
        if candidates.is_empty() {
            return Ok(None);
        }

        self.sort_p3d_candidates_by_priority(&mut candidates, u16::try_from(seq_len).ok());
        let view = self.index_view();
        let explicit_domain = parsed_acc.and_then(|pa| pa.domain_range_1based);
        let dom_start0 = explicit_domain.map_or(0, |(s1, _)| s1.get() - 1);
        let packed_table = self.packed_residue_table();
        let mut chain_res_scratch = Vec::new();
        let mut fallback_partial: Option<(P3dChainId, super::format::CertifiedChainJoinWindow)> =
            None;

        for chain_id in candidates {
            let is_hash_only = query.accession.is_some() && !acc_cids.contains(&chain_id);
            let Some(win) = self.certify_candidate_chain_window(
                chain_id,
                &view,
                packed_table.as_ref(),
                (query.target_residues, explicit_domain),
                &mut chain_res_scratch,
            )?
            else {
                continue;
            };
            if is_hash_only && win.flags.is_partial_seq_subspan() {
                continue;
            }
            if !win.flags.is_partial_seq_subspan() {
                let resolved = self.load_chain(chain_id)?;
                if let Some(out) = Self::apply_certified_window_to_chain(resolved, win, dom_start0)
                {
                    return Ok(Some(out));
                }
                continue;
            }
            if fallback_partial.is_none() {
                fallback_partial = Some((chain_id, win));
            }
        }
        if let Some((chain_id, win)) = fallback_partial {
            let resolved = self.load_chain(chain_id)?;
            return Ok(Self::apply_certified_window_to_chain(
                resolved, win, dom_start0,
            ));
        }
        Ok(None)
    }

    /// Returns the secondary `UniProt` entry name (e.g. `"DAG1_HUMAN"`, `"CH60_ECOLI"`) indexed via
    /// `ExplicitFamilyNames` for `chain_id`, if present.
    #[inline]
    #[must_use]
    pub fn secondary_accession(&self, chain_id: P3dChainId) -> Option<&str> {
        self.metadata()
            .family_name_by_index(chain_id.get() as usize)
            .filter(|s| !s.is_empty())
    }

    fn collect_initial_accession_probe_candidates(
        &self,
        pa: &AccessionDomainQuery<'_>,
    ) -> Vec<P3dChainId> {
        let mut candidates = Vec::new();
        for_each_unique_nonempty_probe(&pa.join_probes(), |probe| {
            for cid in self.resolve_join(CrossTableJoinKey::ByAccession(probe)) {
                if !candidates.contains(&cid) {
                    candidates.push(cid);
                }
            }
        });
        if candidates.is_empty()
            && pa
                .stem_without_range
                .bytes()
                .any(|b| b.is_ascii_lowercase())
        {
            let upper = pa.stem_without_range.to_ascii_uppercase();
            for cid in self.resolve_join(CrossTableJoinKey::ByAccession(&upper)) {
                if !candidates.contains(&cid) {
                    candidates.push(cid);
                }
            }
        }
        if candidates.is_empty() && !pa.stem_without_range.is_empty() {
            self.metadata().for_each_accession_prefix_seq_id(
                pa.stem_without_range,
                NonZeroU32::MIN,
                |sid| {
                    if let Some(cid) = P3dChainId::new(sid.get())
                        && !candidates.contains(&cid)
                    {
                        candidates.push(cid);
                    }
                },
            );
        }
        candidates
    }

    fn collect_sorted_candidates_for_accession_query(
        &self,
        pa: &AccessionDomainQuery<'_>,
        fallback_canon_len: Option<u16>,
    ) -> (Vec<P3dChainId>, Vec<P3dChainId>) {
        let mut candidates = self.collect_initial_accession_probe_candidates(pa);
        let view = self.index_view();
        let soa = view.soa_3d();
        let tiles =
            self.resolve_canonical_non_exp_tiles_for_query(&view, pa.raw_query, &candidates);
        if let Some(&first_tile) = tiles.first()
            && let Some(sid) = SeqId::new(first_tile.get())
            && let Ok(prim) = self.metadata().get_accession(sid)
        {
            let base_ac = extract_canonical_tile_base_ac(&prim);
            if crate::pdom::is_canonical_uniprot_accession(base_ac) {
                for cid in self.resolve_join(CrossTableJoinKey::ByAccession(base_ac)) {
                    if !candidates.contains(&cid) {
                        candidates.push(cid);
                    }
                }
            }
        }
        let has_non_exp_candidate = candidates.iter().any(|&cid| {
            !soa.source(cid.get() as usize)
                .is_some_and(StructureSource::is_experimental)
        });
        if pa.domain_range_1based.is_some() || !has_non_exp_candidate {
            for &tile_cid in &tiles {
                if !candidates.contains(&tile_cid) {
                    candidates.push(tile_cid);
                }
            }
        }
        let chains = view.chains();
        let target_dom_len = pa
            .domain_range_1based
            .map(|(s1, e1)| e1.get().saturating_sub(s1.get()).saturating_add(1));
        let canonical_tile_len = tiles
            .iter()
            .filter_map(|&cid| {
                chains
                    .get(cid.get() as usize)
                    .map(|e| e.span_start.saturating_add(e.span_len))
            })
            .max();
        let effective_target_len = target_dom_len
            .or(canonical_tile_len)
            .or(fallback_canon_len)
            .or_else(|| {
                candidates
                    .iter()
                    .filter_map(|&cid| chains.get(cid.get() as usize).map(|e| e.span_len))
                    .max()
            });
        candidates.sort_by_key(|&cid| view.chain_priority_key(cid, effective_target_len));
        (candidates, tiles)
    }

    /// Resolves the highest-priority homology-certified [`P3dChainId`] for a selector (`"chain_0"`,
    /// `"6S9Z_A"`, `"AF-P04637-F1-model_v4"`, `"1M17_A/21-50"`, `"P00533"`) with zero `.p3d.pack` I/O
    /// (`INV-3DI-QUERY-CERTIFIED-FIRST-1`, `INV-3DI-QUERY-NO-SILENT-ID-FALLBACK-2`).
    #[must_use]
    pub fn resolve_primary_chain_id_for_selector(&self, selector: &str) -> Option<P3dChainId> {
        match P3dChainSelector::parse(selector)? {
            P3dChainSelector::ByChainId(cid) => self.index_view().chain_entry(cid).map(|_| cid),
            P3dChainSelector::ByAccession(trimmed) => {
                if let Some(af) = AfdbModelSelector::parse(trimmed) {
                    let candidates = self.collect_afdb_model_candidates(af);
                    let Some((s1, e1)) = af.domain_range_1based else {
                        return candidates.into_iter().next();
                    };
                    let view = self.index_view();
                    return candidates.into_iter().find(|&cid| {
                        view.chain_entry(cid).is_some_and(|entry| {
                            raw_span_covers_1based_range(
                                entry.span_start,
                                entry.span_len,
                                view.soa_3d().chain_gap_runs(cid.get() as usize),
                                s1,
                                e1,
                            )
                        })
                    });
                }
                let pa = AccessionDomainQuery::parse(trimmed);
                let (candidates, tiles) =
                    self.collect_sorted_candidates_for_accession_query(&pa, None);
                let view = self.index_view();
                let soa = view.soa_3d();
                let packed_table = self.packed_residue_table();
                let mut lazy_canon_ref: Option<Option<Vec<Residue>>> = None;
                let mut chain_res_scratch = Vec::new();

                for cid in candidates {
                    let Some(entry) = view.chain_entry(cid) else {
                        continue;
                    };
                    let c_idx = cid.get() as usize;
                    let is_exp = soa
                        .source(c_idx)
                        .is_some_and(StructureSource::is_experimental);
                    let mut eff_start = entry.span_start;
                    let mut eff_len = entry.span_len;
                    let raw_gaps = soa.chain_gap_runs(c_idx);
                    let mut sliced_gaps = Vec::new();
                    let mut eff_gaps = raw_gaps;

                    if is_exp && !self.is_direct_primary_accession_match(cid, &pa) {
                        let canon_opt = lazy_canon_ref
                            .get_or_insert_with(|| self.stitch_canonical_tiles(&tiles));
                        if let Some(target_seq) = canon_opt.as_deref() {
                            let Ok(Some(win)) = self.certify_candidate_chain_window(
                                cid,
                                &view,
                                packed_table.as_ref(),
                                (target_seq, None),
                                &mut chain_res_scratch,
                            ) else {
                                continue;
                            };
                            eff_start = win.seq_start_0based;
                            eff_len = win.chain_atom_len;
                            if (win.chain_start_0based, win.chain_atom_len) != (0, entry.span_len) {
                                slice_gap_runs_into(
                                    raw_gaps,
                                    win.chain_start_0based,
                                    win.chain_atom_len,
                                    &mut sliced_gaps,
                                );
                                eff_gaps = &sliced_gaps;
                            }
                        }
                    }

                    if let Some((s1, e1)) = pa.domain_range_1based
                        && !raw_span_covers_1based_range(eff_start, eff_len, eff_gaps, s1, e1)
                    {
                        continue;
                    }
                    return Some(cid);
                }
                None
            }
        }
    }

    /// Walks priority-ordered `.p3d` accession candidates with `AfdbModelSelector` modality probing
    /// and lazy SIFTS homology certification + `CertifiedChainJoinWindow` tag-trimming/rebasing,
    /// returning the first candidate accepted by `accept(chain, sifts_rebased, domain_range_1based)`
    /// (`INV-3DI-QUERY-CERTIFIED-FIRST-1`, `INV-3DI-QUERY-NO-SILENT-ID-FALLBACK-2`).
    pub fn try_resolve_accession_candidates_with<F>(
        &self,
        trimmed: &str,
        fallback_canon_ref: Option<&[Residue]>,
        mut accept: F,
    ) -> anyhow::Result<ResolvedP3dChain>
    where
        F: FnMut(
            ResolvedP3dChain,
            bool,
            Option<(NonZeroU16, NonZeroU16)>,
        ) -> Option<ResolvedP3dChain>,
    {
        if let Some(af) = AfdbModelSelector::parse(trimmed) {
            let candidates = self.collect_afdb_model_candidates(af);
            for cid in candidates {
                let Ok(raw) = self.load_chain(cid) else {
                    continue;
                };
                if let Some(accepted) = accept(raw, false, af.domain_range_1based) {
                    return Ok(accepted);
                }
            }
            anyhow::bail!("No .p3d AlphaFold chain found matching selector '{trimmed}'");
        }

        let pa = AccessionDomainQuery::parse(trimmed);
        let fallback_canon_len = fallback_canon_ref.and_then(|s| u16::try_from(s.len()).ok());
        let (candidates, tiles) =
            self.collect_sorted_candidates_for_accession_query(&pa, fallback_canon_len);
        let view = self.index_view();
        let soa = view.soa_3d();
        let packed_table = self.packed_residue_table();
        let mut lazy_stitched_ref: Option<Option<Vec<Residue>>> = None;
        let mut chain_res_scratch = Vec::new();

        for cid in candidates {
            let c_idx = cid.get() as usize;
            let is_exp = soa
                .source(c_idx)
                .is_some_and(StructureSource::is_experimental);
            let is_sifts_secondary = is_exp && !self.is_direct_primary_accession_match(cid, &pa);

            if is_sifts_secondary {
                let stitched_opt =
                    lazy_stitched_ref.get_or_insert_with(|| self.stitch_canonical_tiles(&tiles));
                if let Some(target_seq) = stitched_opt.as_deref().or(fallback_canon_ref) {
                    let Some(win) = self.certify_candidate_chain_window(
                        cid,
                        &view,
                        packed_table.as_ref(),
                        (target_seq, None),
                        &mut chain_res_scratch,
                    )?
                    else {
                        continue;
                    };
                    let Ok(raw) = self.load_chain(cid) else {
                        continue;
                    };
                    let Some(rebased) = Self::apply_certified_window_to_chain(raw, win, 0) else {
                        continue;
                    };
                    if let Some(accepted) = accept(rebased, true, pa.domain_range_1based) {
                        return Ok(accepted);
                    }
                    continue;
                }
            }

            let Ok(raw) = self.load_chain(cid) else {
                continue;
            };
            if let Some(accepted) = accept(raw, false, pa.domain_range_1based) {
                return Ok(accepted);
            }
        }

        anyhow::bail!("No .p3d chain found matching selector '{trimmed}'")
    }

    /// Resolves and loads a `.p3d` chain from a strongly-typed [`P3dChainSelector`].
    pub fn resolve_and_load_chain_by_p3d_selector(
        &self,
        selector: P3dChainSelector<'_>,
    ) -> anyhow::Result<ResolvedP3dChain> {
        match selector {
            P3dChainSelector::ByChainId(cid) => {
                if self.index_view().chain_entry(cid).is_some() {
                    return self.load_chain(cid);
                }
                anyhow::bail!("No .p3d chain found for chain_id {}", cid.get());
            }
            P3dChainSelector::ByAccession(trimmed) => self.try_resolve_accession_candidates_with(
                trimmed,
                None,
                |mut chain, _sifts_rebased, dom_range| {
                    if let Some((s1, e1)) = dom_range {
                        slice_chain_by_canonical_range(&mut chain, s1, e1).then_some(chain)
                    } else {
                        Some(chain)
                    }
                },
            ),
        }
    }

    /// Resolves and loads a `.p3d` chain by numeric `P3dChainId` (`"0"`, `"chain_0"`), primary/secondary
    /// accession (`"Q14118"`, `"DAG1_HUMAN"`), `AlphaFold` model ID (`"AF-P04637-F1-model_v4"`),
    /// or Pfam domain slice (`"DAG1_HUMAN/493-596"`, `"Q14118/493-596"`).
    pub fn resolve_and_load_chain_by_selector(
        &self,
        selector: &str,
    ) -> anyhow::Result<ResolvedP3dChain> {
        let parsed = P3dChainSelector::parse(selector)
            .ok_or_else(|| anyhow::anyhow!("Invalid or empty .p3d chain selector '{selector}'"))?;
        self.resolve_and_load_chain_by_p3d_selector(parsed)
    }
}

/// Slices `chain` to the 1-based inclusive canonical span `s1..=e1` using `chain.span` and
/// `chain.ensemble.state0.gap_runs`, returning `true` on success.
#[inline]
pub fn slice_chain_by_canonical_range(
    chain: &mut ResolvedP3dChain,
    s1: NonZeroU16,
    e1: NonZeroU16,
) -> bool {
    let full_len = chain.span.len();
    let span = P3dCanonicalSpan::from(chain.span);
    let gap_runs = chain.ensemble.state0.gap_runs.as_slice();
    let Some(local_range) = span
        .translate_1based_inclusive_with_gaps(gap_runs, s1, e1)
        .or_else(|| span.translate_1based_modeled_subspan_with_gaps(gap_runs, s1, e1))
    else {
        return false;
    };
    local_range == (0..full_len) || chain.slice_to_range(local_range)
}

#[inline]
fn raw_span_covers_1based_range(
    span_start: u16,
    span_len: u16,
    gap_runs: &[pvault_core::types::PolymerGapRun],
    s1: NonZeroU16,
    e1: NonZeroU16,
) -> bool {
    P3dCanonicalSpan::from_raw(span_start, span_len).is_some_and(|cs| {
        cs.translate_1based_inclusive_with_gaps(gap_runs, s1, e1)
            .is_some()
            || cs
                .translate_1based_modeled_subspan_with_gaps(gap_runs, s1, e1)
                .is_some()
    })
}

fn slice_gap_runs_into(
    raw_gaps: &[pvault_core::types::PolymerGapRun],
    start_0based: u16,
    atom_len: u16,
    out: &mut Vec<pvault_core::types::PolymerGapRun>,
) {
    out.clear();
    let s0 = usize::from(start_0based);
    let e0 = s0.saturating_add(usize::from(atom_len));
    for g in raw_gaps {
        let a = usize::from(g.atom_idx);
        if a > s0
            && a < e0
            && let Ok(rel) = u16::try_from(a - s0)
        {
            out.push(pvault_core::types::PolymerGapRun {
                atom_idx: rel,
                missing_residues: g.missing_residues,
            });
        }
    }
}

#[inline]
fn extract_canonical_tile_base_ac(raw_acc: &str) -> &str {
    if let Some(af) = AfdbModelSelector::parse(raw_acc) {
        return af.ac;
    }
    let trimmed = raw_acc.trim();
    let before_slash = trimmed.split('/').next().unwrap_or(trimmed);
    let parsed_bare = AccessionDomainQuery::parse(before_slash).bare_accession;
    let core = if parsed_bare.is_empty() {
        before_slash
    } else {
        parsed_bare
    };
    if let Some((lhs, rhs)) = core.rsplit_once('-')
        && !lhs.is_empty()
        && rhs.len() >= 2
        && matches!(rhs.as_bytes()[0], b'F' | b'f')
        && rhs.as_bytes()[1..].iter().all(u8::is_ascii_digit)
    {
        return lhs;
    }
    core
}

#[inline]
fn is_matching_non_af_tile_accession(acc: &str, base_ac: &str) -> bool {
    let trimmed = acc.trim();
    let before_slash = trimmed.split('/').next().unwrap_or(trimmed);
    let parsed_bare = AccessionDomainQuery::parse(before_slash).bare_accession;
    let core = if parsed_bare.is_empty() {
        before_slash
    } else {
        parsed_bare
    };
    let without_model = match core.rsplit_once('-') {
        Some((lhs, rhs))
            if rhs.len() > 7
                && rhs.as_bytes()[..7].eq_ignore_ascii_case(b"model_v")
                && rhs.as_bytes()[7..].iter().all(u8::is_ascii_digit) =>
        {
            lhs
        }
        _ => core,
    };
    let Some((lhs, rhs)) = without_model.rsplit_once('-') else {
        return false;
    };
    lhs.eq_ignore_ascii_case(base_ac)
        && rhs.len() >= 2
        && matches!(rhs.as_bytes()[0], b'F' | b'f')
        && rhs.as_bytes()[1..].iter().all(u8::is_ascii_digit)
}

/// Cohesive query descriptor for [`StructureVaultReader::search_chains_filtered_with_mask`].
#[derive(Copy, Clone, Debug)]
pub struct P3dChainMetadataSearchSpec<'a> {
    pub query: &'a str,
    pub min_plddt: Option<u8>,
    pub max_b_factor: Option<f32>,
    pub candidate_chains: Option<&'a roaring::RoaringBitmap>,
    pub limit: usize,
}

#[derive(Copy, Clone, Default)]
struct ChainSearchQualityFilter {
    min_plddt: Option<u8>,
    max_b_factor: Option<f32>,
}

#[derive(Copy, Clone)]
struct ChainSearchIndexedQuery<'a> {
    q_trim: &'a str,
    q_upper: &'a str,
    filter: ChainSearchQualityFilter,
    cap: usize,
}

#[inline]
fn format_pipe_prefix_stack<'a>(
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
fn for_each_unique_nonempty_probe<'a, F>(probes: &[&'a str], mut visitor: F)
where
    F: FnMut(&'a str),
{
    for (idx, &probe) in probes.iter().enumerate() {
        if !probe.is_empty() && !probes[..idx].contains(&probe) {
            visitor(probe);
        }
    }
}

impl ChainSearchQualityFilter {
    #[inline]
    fn is_unfiltered(self) -> bool {
        self.min_plddt.is_none_or(|p| p == 0) && self.max_b_factor.is_none()
    }

    #[inline]
    fn decode_and_match(
        self,
        soa: &SoaStructure3dView<'_>,
        c_idx: usize,
    ) -> Option<(Option<u8>, Option<f32>)> {
        let src_enum = soa.source(c_idx);
        let is_exp = src_enum.is_some_and(StructureSource::is_experimental);
        let (mean_plddt, mean_b_factor) = match src_enum {
            Some(src) => decode_modality_scalar_quality(src, soa.mean_plddt_q(c_idx)),
            None => (None, None),
        };
        if let Some(min_p) = self.min_plddt
            && min_p > 0
            && (is_exp || mean_plddt.is_none_or(|p| p < min_p))
        {
            return None;
        }
        if let Some(max_b) = self.max_b_factor {
            if !max_b.is_finite() || max_b <= 0.0 {
                return None;
            }
            if !is_exp || mean_b_factor.is_none_or(|b| b > max_b) {
                return None;
            }
        }
        Some((mean_plddt, mean_b_factor))
    }
}

impl<S: VaultStorage> StructureVaultReader<S> {
    fn build_chain_search_hit(
        &self,
        cid: P3dChainId,
        filter: ChainSearchQualityFilter,
    ) -> Option<P3dChainSearchHitDto> {
        self.build_chain_search_hit_with_header(cid, filter, None)
    }

    fn build_chain_search_hit_with_header(
        &self,
        cid: P3dChainId,
        filter: ChainSearchQualityFilter,
        pre_header: Option<(String, String)>,
    ) -> Option<P3dChainSearchHitDto> {
        let view = self.index_view();
        let c_idx = cid.get() as usize;
        let entry = view.chain_entry(cid)?;
        let soa = view.soa_3d();
        let (mean_plddt, mean_b_factor) = filter.decode_and_match(&soa, c_idx)?;
        let sid = SeqId::new(cid.get())?;
        let (accession, description) = pre_header.unwrap_or_else(|| {
            self.metadata()
                .get_header(sid)
                .unwrap_or_else(|_| (format!("chain_{}", cid.get()), String::new()))
        });
        let secondary_accession = self.secondary_accession(cid).map(str::to_owned);
        let tax_id = self.metadata().seq_tax_id(sid).map(TaxId::get);
        let src_enum = soa.source(c_idx);
        let source = src_enum
            .map_or("unknown", StructureSource::as_str)
            .to_owned();
        let license = soa
            .license_kind(c_idx)
            .or_else(|| src_enum.map(StructureSource::default_license_kind))
            .map_or("unknown", LicenseKind::default_spdx_id)
            .to_owned();
        let resolution_angstroms = soa
            .resolution(c_idx)
            .map(pvault_core::types::ExperimentalResolution::angstroms);
        Some(P3dChainSearchHitDto {
            chain_id: cid.get(),
            accession,
            secondary_accession,
            description,
            tax_id,
            span_len: entry.span_len,
            conf_count: soa.conf_count(c_idx),
            mean_plddt,
            mean_b_factor,
            resolution_angstroms,
            source,
            license,
        })
    }

    /// Resolves up to [`MAX_LINKED_P3D_CHAINS`] (`32`) sibling `.p3d` chains sharing biological
    /// identity with `resolved` (and optional `query_selector`), ranked by [`Self::chain_priority_key`]
    /// (`INV-P3D-LINKED-CHAINS-BOUNDED`).
    #[must_use]
    pub fn resolve_linked_chains(
        &self,
        resolved: &ResolvedP3dChain,
        query_selector: Option<&str>,
    ) -> Vec<P3dChainSearchHitDto> {
        let mut candidates = vec![resolved.chain_id];
        for raw_acc in [
            Some(resolved.accession.as_str()),
            resolved.secondary_accession.as_deref(),
            query_selector,
        ]
        .into_iter()
        .flatten()
        {
            let trimmed = raw_acc.trim();
            if trimmed.is_empty()
                || trimmed
                    .strip_prefix("chain_")
                    .is_some_and(|r| r.bytes().all(|b| b.is_ascii_digit()))
                || trimmed.bytes().all(|b| b.is_ascii_digit())
            {
                continue;
            }
            let pa = AccessionDomainQuery::parse(trimmed);
            for_each_unique_nonempty_probe(&pa.join_probes(), |probe| {
                for cid in self.resolve_join(CrossTableJoinKey::ByAccession(probe)) {
                    if !candidates.contains(&cid) {
                        candidates.push(cid);
                    }
                }
            });
        }
        self.sort_p3d_candidates_by_priority(&mut candidates, None);
        let no_filter = ChainSearchQualityFilter::default();
        let mut out: Vec<P3dChainSearchHitDto> = candidates
            .into_iter()
            .filter_map(|cid| self.build_chain_search_hit(cid, no_filter))
            .take(MAX_LINKED_P3D_CHAINS)
            .collect();
        if out.len() == MAX_LINKED_P3D_CHAINS
            && !out.iter().any(|h| h.chain_id == resolved.chain_id.get())
            && let Some(active_hit) = self.build_chain_search_hit(resolved.chain_id, no_filter)
            && let Some(last_slot) = out.last_mut()
        {
            *last_slot = active_hit;
        }
        out
    }

    /// Searches chains in the `.p3d` vault by primary accession, secondary `UniProt` mnemonic, or description
    /// with optional `min_plddt` filtering (`0` / `None` = modality-neutral no-op; `> 0` = predicted-only)
    /// and bounded `MAX_P3D_SEARCH_SCAN` (`16,384`) fallback scan.
    #[must_use]
    pub fn search_chains(
        &self,
        query: &str,
        min_plddt: Option<u8>,
        limit: usize,
    ) -> Vec<P3dChainSearchHitDto> {
        self.search_chains_filtered(query, min_plddt, None, limit)
    }

    /// Searches chains in the `.p3d` vault with modality-pure `min_plddt` (`> 0` predicted-only)
    /// and optional `max_b_factor` (experimental-only $\text{\AA}^2$ ceiling) filtering.
    #[must_use]
    pub fn search_chains_filtered(
        &self,
        query: &str,
        min_plddt: Option<u8>,
        max_b_factor: Option<f32>,
        limit: usize,
    ) -> Vec<P3dChainSearchHitDto> {
        self.search_chains_filtered_with_mask(&P3dChainMetadataSearchSpec {
            query,
            min_plddt,
            max_b_factor,
            candidate_chains: None,
            limit,
        })
        .1
    }

    /// Searches chains in the `.p3d` vault with optional pre-evaluated `candidate_chains`
    /// `RoaringBitmap` pushdown (`O(|bm|)` without `MAX_P3D_SEARCH_SCAN` or `limit` pre-truncation),
    /// returning `(matched_count, capped_hits)` where `capped_hits.len() <= limit.clamp(1, 100)`.
    #[must_use]
    pub fn search_chains_filtered_with_mask(
        &self,
        spec: &P3dChainMetadataSearchSpec<'_>,
    ) -> (usize, Vec<P3dChainSearchHitDto>) {
        let filter = ChainSearchQualityFilter {
            min_plddt: spec.min_plddt,
            max_b_factor: spec.max_b_factor,
        };
        let cap = spec.limit.clamp(1, 100);
        let q_trim = spec.query.trim();
        if let Some(bm) = spec.candidate_chains {
            return self.search_masked_candidate_chains(bm, q_trim, filter, cap);
        }

        let view = self.index_view();
        let chains = view.chains();
        if q_trim.is_empty() && filter.is_unfiltered() {
            let mut out = Vec::with_capacity(cap.min(chains.len()));
            for idx in 0..chains.len() {
                if out.len() >= cap {
                    break;
                }
                if let Some(cid) = u32::try_from(idx).ok().and_then(P3dChainId::new)
                    && let Some(hit) = self.build_chain_search_hit(cid, filter)
                {
                    out.push(hit);
                }
            }
            return (chains.len(), out);
        }

        let q_upper = q_trim.to_ascii_uppercase();
        let mut out = Vec::with_capacity(cap.min(chains.len()));
        let mut seen = std::collections::HashSet::with_capacity(cap);
        if !q_trim.is_empty() {
            let indexed_matched = self.collect_indexed_search_hits(
                ChainSearchIndexedQuery {
                    q_trim,
                    q_upper: &q_upper,
                    filter,
                    cap,
                },
                &mut seen,
                &mut out,
            );
            if indexed_matched > 0 {
                return (indexed_matched, out);
            }
        }

        let bare_acc = if q_trim.is_empty() {
            ""
        } else {
            AccessionDomainQuery::parse(q_trim).bare_accession
        };
        let soa = view.soa_3d();
        let scan_end = chains.len().min(MAX_P3D_SEARCH_SCAN);
        let mut matched_count = out.len();
        for idx in 0..scan_end {
            let Some(cid) = u32::try_from(idx).ok().and_then(P3dChainId::new) else {
                continue;
            };
            if seen.contains(&cid) || filter.decode_and_match(&soa, idx).is_none() {
                continue;
            }
            let cached_header = match self.match_chain_text_query(cid, q_trim, bare_acc) {
                ChainTextQueryOutcome::Rejected => continue,
                ChainTextQueryOutcome::MatchedUnloaded => None,
                ChainTextQueryOutcome::MatchedHeader(acc, desc) => Some((acc, desc)),
            };
            if out.len() < cap {
                if let Some(hit) =
                    self.build_chain_search_hit_with_header(cid, filter, cached_header)
                {
                    seen.insert(cid);
                    out.push(hit);
                    matched_count += 1;
                }
            } else {
                matched_count += 1;
            }
        }
        (matched_count, out)
    }

    fn search_masked_candidate_chains(
        &self,
        bm: &roaring::RoaringBitmap,
        q_trim: &str,
        filter: ChainSearchQualityFilter,
        cap: usize,
    ) -> (usize, Vec<P3dChainSearchHitDto>) {
        if bm.is_empty() {
            return (0, Vec::new());
        }
        let view = self.index_view();
        let chains_len = view.chains().len();
        let soa = view.soa_3d();
        let bare_acc = if q_trim.is_empty() {
            ""
        } else {
            AccessionDomainQuery::parse(q_trim).bare_accession
        };
        let init_cap = usize::try_from(bm.len()).unwrap_or(cap).min(cap);
        let mut out = Vec::with_capacity(init_cap);
        let mut matched_count = 0usize;
        for raw_cid in bm {
            let idx = raw_cid as usize;
            if idx >= chains_len {
                continue;
            }
            let Some(cid) = P3dChainId::new(raw_cid) else {
                continue;
            };
            if filter.decode_and_match(&soa, idx).is_none() {
                continue;
            }
            let cached_header = match self.match_chain_text_query(cid, q_trim, bare_acc) {
                ChainTextQueryOutcome::Rejected => continue,
                ChainTextQueryOutcome::MatchedUnloaded => None,
                ChainTextQueryOutcome::MatchedHeader(acc, desc) => Some((acc, desc)),
            };
            if out.len() < cap {
                if let Some(hit) =
                    self.build_chain_search_hit_with_header(cid, filter, cached_header)
                {
                    out.push(hit);
                    matched_count += 1;
                }
            } else {
                matched_count += 1;
            }
        }
        (matched_count, out)
    }

    fn match_chain_text_query(
        &self,
        cid: P3dChainId,
        q_trim: &str,
        bare_acc: &str,
    ) -> ChainTextQueryOutcome {
        if q_trim.is_empty() {
            return ChainTextQueryOutcome::MatchedUnloaded;
        }
        let sec_match = self.secondary_accession(cid).is_some_and(|s| {
            contains_ascii_case_insensitive(s, q_trim)
                || (!bare_acc.is_empty() && contains_ascii_case_insensitive(s, bare_acc))
        });
        let Some(sid) = SeqId::new(cid.get()) else {
            return ChainTextQueryOutcome::Rejected;
        };
        if sec_match {
            return ChainTextQueryOutcome::MatchedUnloaded;
        }
        let Ok((acc, desc)) = self.metadata().get_header(sid) else {
            return ChainTextQueryOutcome::Rejected;
        };
        let matches = contains_ascii_case_insensitive(&acc, q_trim)
            || contains_ascii_case_insensitive(&desc, q_trim)
            || (!bare_acc.is_empty()
                && (contains_ascii_case_insensitive(&acc, bare_acc)
                    || contains_ascii_case_insensitive(&desc, bare_acc)));
        if matches {
            ChainTextQueryOutcome::MatchedHeader(acc, desc)
        } else {
            ChainTextQueryOutcome::Rejected
        }
    }

    /// Resolves a [`CrossTableJoinKey`] to all matching `P3dChainId` ordinals in $O(\log N_{\text{chains}})$ time
    /// with zero heap allocation on the binary search path.
    #[inline]
    #[must_use]
    pub fn resolve_join(&self, key: CrossTableJoinKey<'_>) -> Vec<P3dChainId> {
        let view = self.index_view();
        let chains = view.chains();
        match key {
            CrossTableJoinKey::BySeqHash(hash) => {
                let raw_hash = hash.get();
                let start = chains.partition_point(|c| c.seq_hash64 < raw_hash);
                let mut out = Vec::new();
                for (offset, entry) in chains[start..].iter().enumerate() {
                    if entry.seq_hash64 != raw_hash {
                        break;
                    }
                    if let Ok(idx_u32) = u32::try_from(start + offset)
                        && let Some(cid) = P3dChainId::new(idx_u32)
                    {
                        out.push(cid);
                    }
                }
                out
            }
            CrossTableJoinKey::BySeqHashAndSpan { hash, span } => {
                let raw_hash = hash.get();
                let start = chains.partition_point(|c| c.seq_hash64 < raw_hash);
                let mut out = Vec::new();
                for (offset, entry) in chains[start..].iter().enumerate() {
                    if entry.seq_hash64 != raw_hash {
                        break;
                    }
                    if let Some(entry_span) = entry.residue_span()
                        && entry_span.overlaps(span)
                        && let Ok(idx_u32) = u32::try_from(start + offset)
                        && let Some(cid) = P3dChainId::new(idx_u32)
                    {
                        out.push(cid);
                    }
                }
                out
            }
            CrossTableJoinKey::ByAccession(acc) => {
                let mut out = Vec::new();
                self.metadata()
                    .for_each_exact_accession_seq_id(acc, |seq_id| {
                        if let Some(cid) = P3dChainId::new(seq_id.get())
                            && !out.contains(&cid)
                        {
                            out.push(cid);
                        }
                    });
                self.append_pipe_prefixed_accession_matches(acc, &mut out);
                // Also check all secondary UniProt entry codes (`CH60_ECOLI`) indexed via `ExplicitFamilyNames` (`O(log N)`)
                for fam_id in self.metadata().resolve_all_family_names(acc) {
                    if let Some(cid) = P3dChainId::new(fam_id.get())
                        && !out.contains(&cid)
                    {
                        out.push(cid);
                    }
                }
                out
            }
        }
    }

    /// Fast boolean check (`O(log N)`) testing whether `seq_hash` or `accession` has a linked 3D chain in `.p3d`.
    #[inline]
    #[must_use]
    pub fn contains_join(&self, key: CrossTableJoinKey<'_>) -> bool {
        let view = self.index_view();
        let chains = view.chains();
        match key {
            CrossTableJoinKey::BySeqHash(hash) => {
                let raw_hash = hash.get();
                let idx = chains.partition_point(|c| c.seq_hash64 < raw_hash);
                chains.get(idx).is_some_and(|c| c.seq_hash64 == raw_hash)
            }
            CrossTableJoinKey::BySeqHashAndSpan { hash, span } => {
                let raw_hash = hash.get();
                let start = chains.partition_point(|c| c.seq_hash64 < raw_hash);
                for entry in &chains[start..] {
                    if entry.seq_hash64 != raw_hash {
                        break;
                    }
                    if entry.residue_span().is_some_and(|s| s.overlaps(span)) {
                        return true;
                    }
                }
                false
            }
            CrossTableJoinKey::ByAccession(acc) => {
                self.metadata().lookup_accession(acc).is_some()
                    || self.metadata().resolve_family_name(acc).is_some()
                    || self.has_pipe_prefixed_accession_match(acc)
            }
        }
    }

    #[inline]
    fn pipe_presence(&self) -> crate::metadata::UniProtPipePrefixPresence {
        *self
            .pipe_presence
            .get_or_init(|| self.metadata().uniprot_pipe_prefix_presence())
    }

    fn append_pipe_prefixed_accession_matches(&self, acc: &str, out: &mut Vec<P3dChainId>) {
        if acc.is_empty() || acc.len() > 56 || acc.contains('|') || acc.contains('/') {
            return;
        }
        let pipe = self.pipe_presence();
        if !pipe.has_sp_pipe && !pipe.has_tr_pipe {
            return;
        }
        let cap = NonZeroU32::new(64).unwrap_or(NonZeroU32::MIN);
        let mut prefix_buf = [0u8; 64];
        for (enabled, tag) in [(pipe.has_sp_pipe, b"sp"), (pipe.has_tr_pipe, b"tr")] {
            if !enabled {
                continue;
            }
            let Some(prefix) = format_pipe_prefix_stack(&mut prefix_buf, *tag, acc, true) else {
                continue;
            };
            self.metadata()
                .for_each_accession_prefix_seq_id(prefix, cap, |seq_id| {
                    if let Some(cid) = P3dChainId::new(seq_id.get())
                        && !out.contains(&cid)
                    {
                        out.push(cid);
                    }
                });
        }
    }

    fn has_pipe_prefixed_accession_match(&self, acc: &str) -> bool {
        if acc.is_empty() || acc.len() > 56 || acc.contains('|') || acc.contains('/') {
            return false;
        }
        let pipe = self.pipe_presence();
        if !pipe.has_sp_pipe && !pipe.has_tr_pipe {
            return false;
        }
        let mut prefix_buf = [0u8; 64];
        for (enabled, tag) in [(pipe.has_sp_pipe, b"sp"), (pipe.has_tr_pipe, b"tr")] {
            if !enabled {
                continue;
            }
            if let Some(prefix) = format_pipe_prefix_stack(&mut prefix_buf, *tag, acc, true)
                && self.metadata().has_accession_prefix(prefix)
            {
                return true;
            }
        }
        false
    }

    fn collect_indexed_search_hits(
        &self,
        q: ChainSearchIndexedQuery<'_>,
        seen: &mut std::collections::HashSet<P3dChainId>,
        out: &mut Vec<P3dChainSearchHitDto>,
    ) -> usize {
        let view = self.index_view();
        let chains_len = view.chains().len();
        let soa = view.soa_3d();
        let mut matched_count = 0usize;
        let pa = AccessionDomainQuery::parse(q.q_trim);
        let mut join_cids = Vec::new();
        for_each_unique_nonempty_probe(
            &[
                q.q_trim,
                q.q_upper,
                pa.stem_without_range,
                pa.bare_accession,
            ],
            |probe| {
                for cid in self.resolve_join(CrossTableJoinKey::ByAccession(probe)) {
                    if seen.insert(cid) {
                        join_cids.push(cid);
                    }
                }
            },
        );
        self.sort_p3d_candidates_by_priority(&mut join_cids, None);
        for cid in join_cids {
            let idx = cid.get() as usize;
            if idx >= chains_len || q.filter.decode_and_match(&soa, idx).is_none() {
                continue;
            }
            if out.len() < q.cap {
                if let Some(hit) = self.build_chain_search_hit(cid, q.filter) {
                    out.push(hit);
                    matched_count += 1;
                }
            } else {
                matched_count += 1;
            }
        }
        let prefix_cap = u32::try_from(MAX_P3D_SEARCH_SCAN).unwrap_or(16_384);
        let Some(lim) = NonZeroU32::new(prefix_cap) else {
            return matched_count;
        };
        self.metadata()
            .for_each_accession_prefix_seq_id(q.q_upper, lim, |sid| {
                let idx = sid.get() as usize;
                if idx < chains_len
                    && let Some(cid) = P3dChainId::new(sid.get())
                    && seen.insert(cid)
                    && q.filter.decode_and_match(&soa, idx).is_some()
                {
                    if out.len() < q.cap {
                        if let Some(hit) = self.build_chain_search_hit(cid, q.filter) {
                            out.push(hit);
                            matched_count += 1;
                        }
                    } else {
                        matched_count += 1;
                    }
                }
            });
        if !q.q_upper.contains('|') && q.q_upper.len() <= 56 {
            let pipe = self.pipe_presence();
            let mut prefix_buf = [0u8; 64];
            for (enabled, tag) in [(pipe.has_sp_pipe, b"sp"), (pipe.has_tr_pipe, b"tr")] {
                if !enabled {
                    continue;
                }
                let Some(pipe_prefix) =
                    format_pipe_prefix_stack(&mut prefix_buf, *tag, q.q_upper, false)
                else {
                    continue;
                };
                self.metadata()
                    .for_each_accession_prefix_seq_id(pipe_prefix, lim, |sid| {
                        let idx = sid.get() as usize;
                        if idx < chains_len
                            && let Some(cid) = P3dChainId::new(sid.get())
                            && seen.insert(cid)
                            && q.filter.decode_and_match(&soa, idx).is_some()
                        {
                            if out.len() < q.cap {
                                if let Some(hit) = self.build_chain_search_hit(cid, q.filter) {
                                    out.push(hit);
                                    matched_count += 1;
                                }
                            } else {
                                matched_count += 1;
                            }
                        }
                    });
            }
        }
        matched_count
    }

    /// Resolves all `.p3d` `P3dChainId`s matching a `.pvault` accession (exact accession,
    /// `UniProt` entry code `CH60_ECOLI`, bare accession `P0A6F5`, or Pfam domain slice `CH60_ECOLI/19-524`)
    /// verified against `seq_len` in $O(\log N)$ time without decoding the 1D sequence.
    #[inline]
    #[must_use]
    pub fn resolve_matching_chain_ids_for_accession(
        &self,
        pvault_acc: &str,
        seq_len: u16,
    ) -> Vec<P3dChainId> {
        let pa = AccessionDomainQuery::parse(pvault_acc);
        let view = self.index_view();
        let mut out = Vec::new();
        for_each_unique_nonempty_probe(&pa.join_probes(), |probe| {
            for cid in self.resolve_join(CrossTableJoinKey::ByAccession(probe)) {
                if out.contains(&cid) {
                    continue;
                }
                let Some(entry) = view.chain_entry(cid) else {
                    continue;
                };
                let Some(chain_span) = P3dCanonicalSpan::from_raw(entry.span_start, entry.span_len)
                else {
                    continue;
                };
                if let Some((s1, e1)) = pa.domain_range_1based {
                    let gap_runs = view.soa_3d().chain_gap_runs(cid.get() as usize);
                    let req_len = usize::from(seq_len);
                    let valid_domain = chain_span
                        .translate_1based_inclusive_with_gaps(gap_runs, s1, e1)
                        .is_some_and(|r| r.len() == req_len)
                        || chain_span
                            .translate_1based_modeled_subspan_with_gaps(gap_runs, s1, e1)
                            .is_some_and(|r| !r.is_empty() && r.len() <= req_len);
                    if !valid_domain {
                        continue;
                    }
                }
                out.push(cid);
            }
        });
        out
    }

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

    /// Decodes the complete [`ResolvedP3dChain`] (`State 0` `AnchoredTorsionFrame`, `States 1..M`
    /// `ConformationDelta`s, `State3Di` tokens, `Residue` sequence, and `ConformationStateRole`s) for `chain_id`.
    pub fn load_chain(&self, chain_id: P3dChainId) -> anyhow::Result<ResolvedP3dChain> {
        let view = self.index_view();
        let c_idx = chain_id.get() as usize;
        let entry = view
            .chain_entry(chain_id)
            .ok_or_else(|| anyhow::anyhow!("Invalid P3dChainId {}", chain_id.get()))?;
        let seq_hash = entry
            .seq_hash()
            .ok_or_else(|| anyhow::anyhow!("Invalid SeqHash64 in RawP3dChainEntry"))?;
        let span = entry
            .residue_span()
            .ok_or_else(|| anyhow::anyhow!("Invalid canonical span in RawP3dChainEntry"))?;
        let soa = view.soa_3d();
        let resolution = soa.resolution(c_idx);
        let (state0_conf, state_roles, ensemble) =
            self.decode_chain_conformations(&view, entry, c_idx, chain_id)?;

        let states_3di = self.unpack_chain_3di(chain_id)?;
        let residues = self.unpack_chain_residues(chain_id)?;
        let raw_seq_id = SeqId::new(chain_id.get())
            .ok_or_else(|| anyhow::anyhow!("Invalid SeqId for P3dChainId"))?;
        let (accession, description) = self
            .metadata()
            .get_header(raw_seq_id)
            .unwrap_or_else(|_| (format!("chain_{}", chain_id.get()), String::new()));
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
        let cofactor_contact_positions = soa.chain_cofactor_contact_positions(c_idx).to_vec();

        let full_chain_len = u16::try_from(
            span.start()
                .as_usize()
                .saturating_add(ensemble.state0.polymer_span_len()),
        )
        .unwrap_or(u16::MAX);
        let termini = self.companion_p1d.index_view().soa_biophys().map_or_else(
            || {
                crate::metadata::resolve_p3d_chain_termini(
                    crate::metadata::P3dChainTerminiInput {
                        span,
                        gap_runs: &ensemble.state0.gap_runs,
                        full_chain_len: 0,
                        source,
                        accession: &accession,
                        secondary_accession: secondary_accession.as_deref(),
                        description: &description,
                    },
                    crate::metadata::global_uniprot_reference().as_deref(),
                )
            },
            |s| s.seq_termini(c_idx),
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
            termini,
            mean_plddt,
            mean_b_factor,
            col0_quality_q,
            col1_worst_quality_q,
            resolution,
            source,
            license,
            residues,
            state_roles,
            states_3di,
            ensemble,
            bound_cofactors,
            cofactor_contact_positions,
        })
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

enum ChainTextQueryOutcome {
    Rejected,
    MatchedUnloaded,
    MatchedHeader(String, String),
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::p3d::format::P3dChainInput;
    use crate::p3d::writer::StructureVaultWriter;
    use pvault_3d::nerf::synthesize_ideal_backbone;
    use pvault_3d::state3di::extract_3di_sequence;
    use pvault_core::types::{CanonicalSpan0, ExperimentalResolution};

    #[test]
    fn test_structure_vault_reader_lazy_source_breakdown() {
        let dir = tempfile::tempdir().expect("tempdir");
        let p3d_path = dir.path().join("lazy_sources.p3d");
        let mut writer = StructureVaultWriter::new().with_spool_dir(dir.path());

        let residues: Vec<Residue> = b"ACDEF"
            .iter()
            .filter_map(|&b| Residue::from_ascii(b))
            .collect();
        let angles = vec![(-1.0f32, -0.8f32, core::f32::consts::PI); residues.len()];
        let atoms = synthesize_ideal_backbone(&residues, &angles);
        let states_3di = extract_3di_sequence(&atoms);
        let state0_frame =
            AnchoredTorsionFrame::from_cartesian(&residues, &atoms, None).expect("frame");
        let span = CanonicalSpan0::from_raw(0, 5).expect("non-zero");

        writer
            .add_chain(P3dChainInput {
                accession: "1ABC_A".to_owned(),
                secondary_accession: Some("TEST_HUMAN".to_owned()),
                description: "Experimental structure".to_owned(),
                tax_id: TaxId::new(9606),
                span,
                resolution: ExperimentalResolution::from_angstroms(1.8),
                source: StructureSource::WwPdb,
                col0_quality_q: 36,
                col1_worst_quality_q: 44,
                residues,
                states_3di,
                state0_frame,
                variants: Vec::new(),
                bound_cofactors: Vec::new(),
                cofactor_contact_positions: Vec::new(),
            })
            .expect("add_chain");
        writer.finish(&p3d_path).expect("finish");

        let reader = StructureVaultReader::open_path(&p3d_path).expect("open_path");
        assert!(
            reader.source_breakdown.get().is_none(),
            "source_breakdown must remain uninitialized immediately after open"
        );
        assert!(reader.has_experimental_structures());
        assert!(
            reader.source_breakdown.get().is_some(),
            "source_breakdown must be initialized after querying has_experimental_structures"
        );
        let breakdown = reader.source_breakdown();
        assert_eq!(breakdown.len(), 1);
        assert_eq!(breakdown[0].source_id, StructureSource::WwPdb.as_str());
        assert_eq!(breakdown[0].chain_count, 1);
    }

    fn build_mixed_modality_123_reader() -> (tempfile::TempDir, StructureVaultReader) {
        let dir = tempfile::tempdir().expect("tempdir");
        let p3d_path = dir.path().join("mixed_modality_123.p3d");
        let mut writer = StructureVaultWriter::new().with_spool_dir(dir.path());

        let residues: Vec<Residue> = b"ACDEFG"
            .iter()
            .filter_map(|&b| Residue::from_ascii(b))
            .collect();
        let angles = vec![(-1.0f32, -0.8f32, core::f32::consts::PI); residues.len()];
        let atoms = synthesize_ideal_backbone(&residues, &angles);
        let states_3di = extract_3di_sequence(&atoms);
        let state0_frame =
            AnchoredTorsionFrame::from_cartesian(&residues, &atoms, None).expect("frame");

        for idx in 0..123u16 {
            let (acc, src, col0_q, col1_q, res) = match idx {
                0..=119 => (
                    format!("SHARED_{idx:03}"),
                    StructureSource::AfdbSwissProt,
                    92,
                    85,
                    None,
                ),
                120 => (
                    "SHARED_NMR_1".to_owned(),
                    StructureSource::WwPdb,
                    0,
                    0,
                    None,
                ),
                121 => (
                    "SHARED_HIGHB_1".to_owned(),
                    StructureSource::WwPdb,
                    90,
                    110,
                    ExperimentalResolution::from_angstroms(2.6),
                ),
                _ => (
                    "SHARED_EXP_1".to_owned(),
                    StructureSource::WwPdb,
                    36,
                    44,
                    ExperimentalResolution::from_angstroms(1.8),
                ),
            };
            writer
                .add_chain(P3dChainInput {
                    accession: acc,
                    secondary_accession: None,
                    description: "Shared family test construct".to_owned(),
                    tax_id: TaxId::new(9606),
                    span: CanonicalSpan0::from_raw(idx, 6).expect("span"),
                    resolution: res,
                    source: src,
                    col0_quality_q: col0_q,
                    col1_worst_quality_q: col1_q,
                    residues: residues.clone(),
                    states_3di: states_3di.clone(),
                    state0_frame: state0_frame.clone(),
                    variants: Vec::new(),
                    bound_cofactors: Vec::new(),
                    cofactor_contact_positions: Vec::new(),
                })
                .expect("add_chain");
        }
        writer.finish(&p3d_path).expect("finish");
        let reader = StructureVaultReader::open_path(&p3d_path).expect("open_path");
        (dir, reader)
    }

    #[test]
    fn test_search_chains_filtered_scans_past_100_predicted_and_prefix_gate() {
        let (_dir, reader) = build_mixed_modality_123_reader();
        // Empty-query scan must look past the 120 leading predicted chains to find chain_id == 122
        let hits_empty = reader.search_chains_filtered("", None, Some(25.0), 10);
        assert_eq!(hits_empty.len(), 1);
        assert_eq!(hits_empty[0].accession, "SHARED_EXP_1");
        assert_eq!(hits_empty[0].chain_id, 122);
        assert_eq!(hits_empty[0].mean_b_factor, Some(18.0));
        assert_eq!(hits_empty[0].mean_plddt, None);

        // Prefix scan must also look past >100 leading "SHARED_" predicted chains when gated
        let hits_prefix = reader.search_chains_filtered("SHARED_", None, Some(25.0), 10);
        assert_eq!(hits_prefix.len(), 1);
        assert_eq!(hits_prefix[0].accession, "SHARED_EXP_1");
        assert_eq!(hits_prefix[0].chain_id, 122);
    }

    #[test]
    fn test_search_chains_filtered_with_mask_scans_past_100_and_reports_exact_count() {
        let (_dir, reader) = build_mixed_modality_123_reader();
        let mut bm = roaring::RoaringBitmap::new();
        bm.insert(108);
        bm.insert(121);
        bm.insert(122);
        let (matched_all, hits_capped) =
            reader.search_chains_filtered_with_mask(&P3dChainMetadataSearchSpec {
                query: "",
                min_plddt: None,
                max_b_factor: None,
                candidate_chains: Some(&bm),
                limit: 2,
            });
        assert_eq!(matched_all, 3);
        assert_eq!(hits_capped.len(), 2);
        assert_eq!(hits_capped[0].chain_id, 108);
        assert_eq!(hits_capped[1].chain_id, 121);

        let (matched_exp, hits_exp) =
            reader.search_chains_filtered_with_mask(&P3dChainMetadataSearchSpec {
                query: "",
                min_plddt: None,
                max_b_factor: Some(25.0),
                candidate_chains: Some(&bm),
                limit: 10,
            });
        assert_eq!(matched_exp, 1);
        assert_eq!(hits_exp.len(), 1);
        assert_eq!(hits_exp[0].chain_id, 122);
    }

    fn make_ideal_test_chain(
        accession: &str,
        secondary: Option<&str>,
        span_start: u16,
        residues: Vec<Residue>,
        res_angstroms: f32,
    ) -> P3dChainInput {
        let angles = vec![(-1.0f32, -0.8f32, core::f32::consts::PI); residues.len()];
        let atoms = synthesize_ideal_backbone(&residues, &angles);
        let states_3di = extract_3di_sequence(&atoms);
        let state0_frame =
            AnchoredTorsionFrame::from_cartesian(&residues, &atoms, None).expect("frame");
        let len_u16 = u16::try_from(residues.len()).expect("len u16");
        P3dChainInput {
            accession: accession.to_owned(),
            secondary_accession: secondary.map(str::to_owned),
            description: format!("Synthetic construct {accession}"),
            tax_id: TaxId::new(9606),
            span: CanonicalSpan0::from_raw(span_start, len_u16).expect("span"),
            resolution: ExperimentalResolution::from_angstroms(res_angstroms),
            source: StructureSource::WwPdb,
            col0_quality_q: 30,
            col1_worst_quality_q: 40,
            residues,
            states_3di,
            state0_frame,
            variants: Vec::new(),
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
        }
    }

    #[test]
    fn test_partial_chain_span_start_domain_slicing() {
        let dir = tempfile::tempdir().expect("tempdir");
        let p3d_path = dir.path().join("partial_span_domains.p3d");
        let mut writer = StructureVaultWriter::new().with_spool_dir(dir.path());

        let res_201: Vec<Residue> = (0..201usize)
            .map(|idx| Residue::ALL[(idx * 7 + 3) % 20])
            .collect();
        let res_100 = res_201[..100].to_vec();
        writer
            .add_chain(make_ideal_test_chain(
                "P12345",
                Some("TEST_HUMAN"),
                99,
                res_201.clone(),
                1.5,
            ))
            .expect("add chain 0");
        writer
            .add_chain(make_ideal_test_chain(
                "Q99999",
                None,
                99,
                res_100.clone(),
                1.8,
            ))
            .expect("add chain 1");
        writer.finish(&p3d_path).expect("finish");

        let reader = StructureVaultReader::open_path(&p3d_path).expect("open_path");
        assert_eq!(
            reader.resolve_matching_chain_ids_for_accession("P12345/120-219", 100),
            vec![P3dChainId::new(0).expect("cid")]
        );
        assert_eq!(
            reader.resolve_matching_chain_ids_for_accession("TEST_HUMAN/201-300", 100),
            vec![P3dChainId::new(0).expect("cid")]
        );
        assert!(
            reader
                .resolve_matching_chain_ids_for_accession("P12345/50-149", 100)
                .is_empty()
        );
        assert!(
            reader
                .resolve_matching_chain_ids_for_accession("P12345/250-349", 100)
                .is_empty()
        );

        let dom_120_219 = &res_201[20..120];
        let resolved_dom = reader
            .resolve_and_load_matching_chain(ChainLookupQuery {
                seq_hash: pvault_core::types::SeqHash64::compute(dom_120_219),
                accession: Some("P12345/120-219"),
                target_residues: dom_120_219,
            })
            .expect("lookup")
            .expect("matched domain");
        assert_eq!(resolved_dom.span.start().get(), 119);
        assert_eq!(resolved_dom.span.len_u16(), 100);
        assert_eq!(resolved_dom.residues, dom_120_219);

        let rejected_eq_len = reader
            .resolve_and_load_matching_chain(ChainLookupQuery {
                seq_hash: pvault_core::types::SeqHash64::compute(&res_100),
                accession: Some("Q99999/50-149"),
                target_residues: &res_100,
            })
            .expect("lookup");
        assert!(rejected_eq_len.is_none());

        let exact_eq_len = reader
            .resolve_and_load_matching_chain(ChainLookupQuery {
                seq_hash: pvault_core::types::SeqHash64::compute(&res_100),
                accession: Some("Q99999/100-199"),
                target_residues: &res_100,
            })
            .expect("lookup")
            .expect("in-bounds equal-length domain");
        assert_eq!(exact_eq_len.span.start().get(), 99);
        assert_eq!(exact_eq_len.span.len_u16(), 100);

        let sel_ok = reader
            .resolve_and_load_chain_by_selector("P12345/120-219")
            .expect("selector 120-219");
        assert_eq!(sel_ok.span.start().get(), 119);
        assert_eq!(sel_ok.residues, dom_120_219);
        assert!(
            reader
                .resolve_and_load_chain_by_selector("P12345/50-149")
                .is_err()
        );
        assert!(
            reader
                .resolve_and_load_chain_by_selector("P12345/250-349")
                .is_err()
        );
    }

    #[test]
    fn test_tandem_repeat_explicit_domain_confinement() {
        let dir = tempfile::tempdir().expect("tempdir");
        let p3d_path = dir.path().join("tandem_repeat.p3d");
        let mut writer = StructureVaultWriter::new().with_spool_dir(dir.path());

        let mut wt_repeat = Vec::with_capacity(76);
        wt_repeat.push(Residue::M);
        for idx in 1..76usize {
            wt_repeat.push(Residue::ALL[(idx * 5 + 1) % 20]);
        }
        let mut tandem_152 = wt_repeat.clone();
        tandem_152[0] = Residue::W;
        tandem_152.extend_from_slice(&wt_repeat);
        writer
            .add_chain(make_ideal_test_chain(
                "P0CG48",
                Some("UBC_HUMAN"),
                0,
                tandem_152,
                1.4,
            ))
            .expect("add chain");
        writer.finish(&p3d_path).expect("finish");

        let reader = StructureVaultReader::open_path(&p3d_path).expect("open_path");
        let repeat_resolved = reader
            .resolve_and_load_matching_chain(ChainLookupQuery {
                seq_hash: pvault_core::types::SeqHash64::compute(&wt_repeat),
                accession: Some("UBC_HUMAN/1-76"),
                target_residues: &wt_repeat,
            })
            .expect("repeat lookup")
            .expect("repeat 1 resolved");
        assert_eq!(repeat_resolved.span.start().get(), 0);
        assert_eq!(repeat_resolved.residues[0], Residue::W);
    }

    #[test]
    fn test_resolve_and_load_matching_chain_strips_expression_tags_and_rejects_collisions() {
        let dir = tempfile::tempdir().expect("tempdir");
        let p3d_path = dir.path().join("tag_and_collision.p3d");
        let mut writer = StructureVaultWriter::new().with_spool_dir(dir.path());

        let tag_gspef: Vec<Residue> = b"GSPEF"
            .iter()
            .filter_map(|&b| Residue::from_ascii(b))
            .collect();
        let cah2_wt: Vec<Residue> = (0..60usize)
            .map(|i| Residue::ALL[(i * 7 + 2) % 20])
            .collect();
        let mut chain_6s9z = tag_gspef.clone();
        chain_6s9z.extend_from_slice(&cah2_wt);
        writer
            .add_chain(make_ideal_test_chain(
                "6S9Z_A",
                Some("P00918"),
                0,
                chain_6s9z,
                1.3,
            ))
            .expect("add 6S9Z_A");

        let egfr_wt: Vec<Residue> = (0..120usize)
            .map(|i| Residue::ALL[(i * 11 + (i / 17) * 3 + 3) % 20])
            .collect();
        let mut chain_1m17 = b"GSHMA"
            .iter()
            .filter_map(|&b| Residue::from_ascii(b))
            .collect::<Vec<_>>();
        chain_1m17.extend_from_slice(&egfr_wt[40..90]);
        writer
            .add_chain(make_ideal_test_chain(
                "1M17_A",
                Some("P00533"),
                35,
                chain_1m17,
                1.6,
            ))
            .expect("add 1M17_A");

        let rpb1_unrelated: Vec<Residue> = (0..90usize)
            .map(|i| Residue::ALL[(i * 3 + 9) % 20])
            .collect();
        writer
            .add_chain(make_ideal_test_chain(
                "7OBR_A",
                Some("O15514"),
                0,
                rpb1_unrelated,
                2.8,
            ))
            .expect("add 7OBR_A");
        writer.finish(&p3d_path).expect("finish");

        let reader = StructureVaultReader::open_path(&p3d_path).expect("open_path");

        // 1. `6S9Z_A` (`GSPEF` + `CAH2[1..=60]`) -> strips 5-aa tag and keeps canonical `origin_0based == 0`!
        let cah2_res = reader
            .resolve_and_load_matching_chain(ChainLookupQuery {
                seq_hash: pvault_core::types::SeqHash64::compute(&cah2_wt),
                accession: Some("sp|P00918|CAH2_HUMAN"),
                target_residues: &cah2_wt,
            })
            .expect("lookup P00918")
            .expect("6S9Z_A certified");
        assert_eq!(cah2_res.span.start().get(), 0);
        assert_eq!(cah2_res.span.len_u16(), 60);
        assert_eq!(cah2_res.residues, cah2_wt);

        // 2. `1M17_A` (`GSHMA` + `EGFR[41..=90]`) -> strips 5-aa tag and rebases `origin_0based == 40`!
        let egfr_res = reader
            .resolve_and_load_matching_chain(ChainLookupQuery {
                seq_hash: pvault_core::types::SeqHash64::compute(&egfr_wt),
                accession: Some("sp|P00533|EGFR_HUMAN"),
                target_residues: &egfr_wt,
            })
            .expect("lookup P00533")
            .expect("1M17_A certified");
        assert_eq!(egfr_res.span.start().get(), 40);
        assert_eq!(egfr_res.span.len_u16(), 50);
        assert_eq!(egfr_res.residues, &egfr_wt[40..90]);

        // 3. `RPAB4_HUMAN` (`O15514`) colliding on multi-subunit cryo-EM `7OBR_A` (`full_len > target_len` or `< target_len`) -> rejected (`None`)!
        let rpab4_wt: Vec<Residue> = (0..45usize)
            .map(|i| Residue::ALL[(i * 13 + 1) % 20])
            .collect();
        let collided = reader
            .resolve_and_load_matching_chain(ChainLookupQuery {
                seq_hash: pvault_core::types::SeqHash64::compute(&rpab4_wt),
                accession: Some("sp|O15514|RPAB4_HUMAN"),
                target_residues: &rpab4_wt,
            })
            .expect("lookup O15514");
        assert!(collided.is_none());
    }
}
