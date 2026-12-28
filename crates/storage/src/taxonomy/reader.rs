//! Zero-Copy `PVTAX10\0` `mmap` View & Euler-Tour Lineage Queries
//! (`pvault_storage::taxonomy::reader`).

use super::format::{
    CladeNodeIdx, CladeSelector, DfsRank, EulerInterval, PVTAX_HEADER_CRC_BYTES, PVTAX_MAGIC,
    PVTAX_SECTION0_BYTES, PVTAX_VERSION, RawCladeNode, RawPvtaxHeader, RawPvtaxSkBitmapEntry,
    RawPvtaxVaultSkDirEntry, RawTaxNodeEntry, TaxNodeView, TaxRankKind,
    cmp_ascii_case_insensitive_bytes, map_readonly_file,
};
use std::fs::File;
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use crc32c::crc32c;
use memmap2::Mmap;
use pvault_core::types::TaxId;
use pvault_core::types::provenance::{DatasetProvenance, ProvenanceView, RawProvenanceBlock};

use crate::format::IntegrityPolicy;
use crate::metadata::ZeroCopyStringTable;
use roaring::RoaringBitmap;

#[derive(Debug)]
pub(super) enum PvtaxBacking {
    Mmap(Mmap),
    Owned(Arc<[u8]>),
}

impl PvtaxBacking {
    #[inline]
    pub(super) fn as_bytes(&self) -> &[u8] {
        match self {
            Self::Mmap(m) => m,
            Self::Owned(b) => b,
        }
    }
}

/// Zero-copy read-only view over a `PVTAX10\0` taxonomy side-table (`RM-89`).
#[derive(Debug)]
pub struct TaxPvtaxView {
    pub(super) backing: Arc<PvtaxBacking>,
    pub(super) header: RawPvtaxHeader,
    sec1_range: std::ops::Range<usize>,
    sec2_range: std::ops::Range<usize>,
    sec3_range: std::ops::Range<usize>,
    sci_names: ZeroCopyStringTable,
    name_order_range: std::ops::Range<usize>,
    sec5_range: std::ops::Range<usize>,
}

impl TaxPvtaxView {
    /// Opens and validates a `.pvtax` file from disk.
    ///
    /// # Errors
    /// Returns an error if the file cannot be mapped or fails magic/alignment/CRC32C verification.
    pub fn open(path: impl AsRef<Path>, integrity: IntegrityPolicy) -> Result<Self> {
        let p = path.as_ref();
        let file = File::open(p)
            .with_context(|| format!("Failed to open taxonomy sidecar {}", p.display()))?;
        let mmap = map_readonly_file(&file)?;
        Self::from_backing(Arc::new(PvtaxBacking::Mmap(mmap)), integrity)
    }

    /// Opens and validates a `.pvtax` container from an in-memory buffer.
    ///
    /// # Errors
    /// Returns an error if the buffer fails magic/alignment/CRC32C verification.
    pub fn from_bytes(bytes: Arc<[u8]>, integrity: IntegrityPolicy) -> Result<Self> {
        Self::from_backing(Arc::new(PvtaxBacking::Owned(bytes)), integrity)
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) fn backing_bytes(&self) -> &[u8] {
        self.backing.as_bytes()
    }

    fn from_backing(backing: Arc<PvtaxBacking>, integrity: IntegrityPolicy) -> Result<Self> {
        let bytes = backing.as_bytes();
        let header = Self::validate_section0_header(bytes)?;

        let sec1_range = Self::validate_section_range(
            bytes,
            header.sec1_clades_offset,
            header.sec1_clades_len,
            header.sec1_clades_crc32c,
            "Section 1 (Clades)",
            integrity,
        )?;
        let sec2_range = Self::validate_section_range(
            bytes,
            header.sec2_nodes_offset,
            header.sec2_nodes_len,
            header.sec2_nodes_crc32c,
            "Section 2 (Nodes)",
            integrity,
        )?;
        let sec3_range = Self::validate_section_range(
            bytes,
            header.sec3_lookup_offset,
            header.sec3_lookup_len,
            header.sec3_lookup_crc32c,
            "Section 3 (Lookup)",
            integrity,
        )?;
        let sec4_range = Self::validate_section_range(
            bytes,
            header.sec4_names_offset,
            header.sec4_names_len,
            header.sec4_names_crc32c,
            "Section 4 (Names)",
            integrity,
        )?;

        let sec5_len = u32::from_le(header.sec5_vault_sk_len);
        let sec5_range = if sec5_len == 0 {
            0..0
        } else {
            let off_u64 = u64::from(u32::from_le(header.sec5_vault_sk_offset_div64))
                .checked_mul(64)
                .context(".pvtax Section 5 offset overflow")?;
            Self::validate_section_range(
                bytes,
                off_u64.to_le(),
                u64::from(sec5_len).to_le(),
                header.sec5_vault_sk_crc32c,
                "Section 5 (VaultSuperkingdomBitmaps)",
                integrity,
            )?
        };

        let num_nodes = u32::from_le(header.num_nodes) as usize;
        let num_clades = u32::from_le(header.num_internal_clades) as usize;
        let max_tax_id = u32::from_le(header.max_tax_id) as usize;
        ensure!(
            sec1_range.len() == num_clades * std::mem::size_of::<RawCladeNode>(),
            ".pvtax Section 1 size mismatch"
        );
        ensure!(
            sec2_range.len() == num_nodes * std::mem::size_of::<RawTaxNodeEntry>(),
            ".pvtax Section 2 size mismatch"
        );
        ensure!(
            sec3_range.len() == (max_tax_id + 1) * std::mem::size_of::<u32>(),
            ".pvtax Section 3 size mismatch"
        );

        let (sci_names, name_order_range) = Self::parse_sec4_names(bytes, &sec4_range, num_nodes)?;

        Ok(Self {
            backing,
            header,
            sec1_range,
            sec2_range,
            sec3_range,
            sci_names,
            name_order_range,
            sec5_range,
        })
    }

    fn validate_section0_header(bytes: &[u8]) -> Result<RawPvtaxHeader> {
        ensure!(
            bytes.len() >= PVTAX_SECTION0_BYTES,
            "Invalid .pvtax container: length {} < {PVTAX_SECTION0_BYTES}",
            bytes.len()
        );
        let header: RawPvtaxHeader = *bytemuck::from_bytes(&bytes[..128]);
        ensure!(
            header.magic == PVTAX_MAGIC,
            "Invalid .pvtax magic {:?} (expected PVTAX10\\0)",
            header.magic
        );
        let version = u32::from_le(header.version);
        ensure!(
            version == PVTAX_VERSION,
            "Unsupported .pvtax version {version} (expected {PVTAX_VERSION})"
        );
        let expected_hdr_crc = u32::from_le(header.header_crc32c);
        let actual_hdr_crc = crc32c(&bytes[..PVTAX_HEADER_CRC_BYTES]);
        ensure!(
            expected_hdr_crc == actual_hdr_crc,
            ".pvtax Section 0 header CRC32C mismatch (expected {expected_hdr_crc:#010x}, got {actual_hdr_crc:#010x})"
        );
        let raw_prov: &RawProvenanceBlock = bytemuck::from_bytes(&bytes[128..PVTAX_SECTION0_BYTES]);
        let _ = ProvenanceView::parse_and_validate(raw_prov)
            .context(".pvtax Section 0 RawProvenanceBlock validation failed")?;
        Ok(header)
    }

    fn validate_section_range(
        bytes: &[u8],
        off_le: u64,
        len_le: u64,
        crc_le: u32,
        name: &str,
        integrity: IntegrityPolicy,
    ) -> Result<std::ops::Range<usize>> {
        let off = usize::try_from(u64::from_le(off_le))?;
        let len = usize::try_from(u64::from_le(len_le))?;
        ensure!(
            off.is_multiple_of(64),
            ".pvtax {name} offset {off} is not 64-byte aligned"
        );
        let end = off
            .checked_add(len)
            .context(".pvtax section end overflow")?;
        ensure!(
            end <= bytes.len(),
            ".pvtax {name} range {off}..{end} exceeds file length {}",
            bytes.len()
        );
        if integrity.should_verify_all() {
            let expected = u32::from_le(crc_le);
            let actual = crc32c(&bytes[off..end]);
            ensure!(
                expected == actual,
                ".pvtax {name} CRC32C mismatch (expected {expected:#010x}, got {actual:#010x})"
            );
        }
        Ok(off..end)
    }

    fn parse_sec4_names(
        bytes: &[u8],
        sec4_range: &std::ops::Range<usize>,
        num_nodes: usize,
    ) -> Result<(ZeroCopyStringTable, std::ops::Range<usize>)> {
        let mut cursor = sec4_range.start;
        ensure!(
            cursor + 8 <= sec4_range.end,
            ".pvtax Section 4 truncated at count"
        );
        let str_count = usize::try_from(u64::from_le_bytes(
            bytes[cursor..cursor + 8].try_into().unwrap_or([0; 8]),
        ))?;
        ensure!(
            str_count == num_nodes,
            ".pvtax Section 4 string count {str_count} != num_nodes {num_nodes}"
        );
        cursor += 8;
        let offsets_bytes = (str_count + 1) * 8;
        let offsets_start = cursor;
        let offsets_end = offsets_start + offsets_bytes;
        ensure!(
            offsets_end <= sec4_range.end,
            ".pvtax Section 4 truncated at offsets"
        );
        let last_off_pos = offsets_end - 8;
        let data_len = usize::try_from(u64::from_le_bytes(
            bytes[last_off_pos..offsets_end]
                .try_into()
                .unwrap_or([0; 8]),
        ))?;
        let data_start = offsets_end;
        let data_end = data_start + data_len;
        ensure!(
            data_end <= sec4_range.end,
            ".pvtax Section 4 truncated at string data"
        );
        let sci_names = ZeroCopyStringTable::Csr64 {
            count: str_count,
            offsets_span: offsets_start..offsets_end,
            bytes_span: data_start..data_end,
        };
        let mut order_start = data_end;
        while !(order_start - sec4_range.start).is_multiple_of(4) {
            order_start += 1;
        }
        let order_end = order_start + num_nodes * 4;
        ensure!(
            order_end <= sec4_range.end,
            ".pvtax Section 4 truncated at sorted name index"
        );
        Ok((sci_names, order_start..order_end))
    }

    /// Decodes the embedded Section 0 [`DatasetProvenance`] (`ProvenancePreset::NcbiTaxonomy`).
    ///
    /// # Errors
    /// Returns an error if the provenance block is corrupted.
    pub fn provenance(&self) -> Result<Option<DatasetProvenance>> {
        let bytes = self.backing.as_bytes();
        let raw_prov: &RawProvenanceBlock = bytemuck::from_bytes(&bytes[128..PVTAX_SECTION0_BYTES]);
        Ok(ProvenanceView::parse_and_validate(raw_prov)?.map(ProvenanceView::to_owned_provenance))
    }

    /// Total number of taxonomy tree nodes (`2,852,889` on NCBI `2026_01`).
    #[inline]
    #[must_use]
    pub const fn num_nodes(&self) -> u32 {
        u32::from_le(self.header.num_nodes)
    }

    /// Number of internal (non-leaf) clade nodes in Section 1.
    #[inline]
    #[must_use]
    pub const fn num_internal_clades(&self) -> u32 {
        u32::from_le(self.header.num_internal_clades)
    }

    /// Maximum `TaxId` supported by the $O(1)$ Section 3 lookup table.
    #[inline]
    #[must_use]
    pub const fn max_tax_id(&self) -> u32 {
        u32::from_le(self.header.max_tax_id)
    }

    /// Number of embedded vault superkingdom bitmap tables in Section 5 (`0` if none).
    #[inline]
    #[must_use]
    pub const fn num_vault_superkingdom_tables(&self) -> u32 {
        u32::from_le(self.header.num_vault_sk_tables)
    }

    /// Looks up the pre-materialized Section 5 superkingdom bitmaps for a `.pvault` matching
    /// `(num_seqs, tax_dir_count, tax_dir_crc32c)` in $O(V)$ block header hops (`INV-PVTAX-V2-SUPERKINGDOM-BITMAPS-1`).
    #[must_use]
    pub fn lookup_vault_superkingdom_bitmaps(
        &self,
        num_seqs: u32,
        tax_dir_count: u32,
        tax_dir_crc32c: u32,
    ) -> Option<Vec<(TaxId, Arc<RoaringBitmap>)>> {
        if self.sec5_range.is_empty() {
            return None;
        }
        let sec5 = self.backing.as_bytes().get(self.sec5_range.clone())?;
        let mut cursor = 0usize;
        while cursor + 24 <= sec5.len() {
            let dir: RawPvtaxVaultSkDirEntry = *bytemuck::from_bytes(&sec5[cursor..cursor + 24]);
            let block_len = u32::from_le(dir.vault_block_byte_len_le) as usize;
            if block_len < 24
                || !block_len.is_multiple_of(64)
                || cursor.checked_add(block_len)? > sec5.len()
            {
                break;
            }
            if u32::from_le(dir.num_seqs_le) == num_seqs
                && u32::from_le(dir.tax_dir_count_le) == tax_dir_count
                && u32::from_le(dir.tax_dir_crc32c_le) == tax_dir_crc32c
            {
                let block = &sec5[cursor..cursor + block_len];
                if crc32c(&block[24..]) != u32::from_le(dir.block_crc32c_le) {
                    return None;
                }
                let num_slots = u32::from_le(dir.num_slots_le) as usize;
                let slots_end = 24usize.checked_add(num_slots.checked_mul(16)?)?;
                if slots_end > block.len() {
                    return None;
                }
                let slots: &[RawPvtaxSkBitmapEntry] = bytemuck::cast_slice(&block[24..slots_end]);
                let mut out = Vec::with_capacity(num_slots);
                for slot in slots {
                    let sk_id = TaxId::new(u32::from_le(slot.superkingdom_tax_id_le))?;
                    let rel_off = u32::from_le(slot.bitmap_rel_offset_le) as usize;
                    let byte_len = u32::from_le(slot.bitmap_byte_len_le) as usize;
                    let end = rel_off.checked_add(byte_len)?;
                    let bm_slice = block.get(rel_off..end)?;
                    if crc32c(bm_slice) != u32::from_le(slot.bitmap_crc32c_le) {
                        return None;
                    }
                    let mut bm = RoaringBitmap::deserialize_unchecked_from(bm_slice).ok()?;
                    bm.remove_run_compression();
                    out.push((sk_id, Arc::new(bm)));
                }
                return Some(out);
            }
            cursor += block_len;
        }
        None
    }

    #[inline]
    fn raw_clades(&self) -> &[RawCladeNode] {
        bytemuck::cast_slice(&self.backing.as_bytes()[self.sec1_range.clone()])
    }

    #[inline]
    pub(super) fn raw_nodes(&self) -> &[RawTaxNodeEntry] {
        bytemuck::cast_slice(&self.backing.as_bytes()[self.sec2_range.clone()])
    }

    #[inline]
    pub(super) fn raw_lookup(&self) -> &[u32] {
        bytemuck::cast_slice(&self.backing.as_bytes()[self.sec3_range.clone()])
    }

    #[inline]
    fn raw_name_order(&self) -> &[u32] {
        bytemuck::cast_slice(&self.backing.as_bytes()[self.name_order_range.clone()])
    }

    /// Resolves any active or merged `TaxId` in $O(1)$ time to its 0-based `node_idx`.
    #[inline]
    #[must_use]
    pub fn resolve_node_idx(&self, tax_id: TaxId) -> Option<usize> {
        let slot = *self.raw_lookup().get(tax_id.get() as usize)?;
        let nz = NonZeroU32::new(u32::from_le(slot))?;
        Some((nz.get() - 1) as usize)
    }

    /// Decodes a [`TaxNodeView`] at 0-based `node_idx`.
    #[inline]
    #[must_use]
    pub fn node_by_idx(&self, node_idx: usize) -> Option<TaxNodeView<'_>> {
        let raw = *self.raw_nodes().get(node_idx)?;
        let tax_id = TaxId::new(u32::from_le(raw.tax_id_le))?;
        let parent_raw = u32::from_le(raw.parent_tax_id_le);
        let parent_tax_id = if parent_raw == tax_id.get() {
            None
        } else {
            TaxId::new(parent_raw)
        };
        let euler = EulerInterval {
            start: DfsRank::new(u32::from_le(raw.dfs_start_le))?,
            end: DfsRank::new(u32::from_le(raw.dfs_end_le))?,
        };
        let species_tax_id =
            TaxId::new(u32::from_le(raw.species_tax_id_le)).filter(|t| t.get() > 0);
        let genus_tax_id = TaxId::new(u32::from_le(raw.genus_tax_id_le)).filter(|t| t.get() > 0);
        let superkingdom_tax_id =
            TaxId::new(u32::from_le(raw.superkingdom_tax_id_le)).filter(|t| t.get() > 0);
        let packed = u32::from_le(raw.clade_u24_and_rank_u8);
        let clade_idx = CladeNodeIdx::new(packed & 0x00FF_FFFF);
        let rank = TaxRankKind::from_raw_u8((packed >> 24) as u8);
        let scientific_name = self.sci_names.get(self.backing.as_bytes(), node_idx)?;
        Some(TaxNodeView {
            node_idx,
            tax_id,
            parent_tax_id,
            euler,
            species_tax_id,
            genus_tax_id,
            superkingdom_tax_id,
            clade_idx,
            rank,
            scientific_name,
        })
    }

    /// Resolves any active or merged `TaxId` in $O(1)$ time to its [`TaxNodeView`].
    #[inline]
    #[must_use]
    pub fn resolve_tax_id(&self, tax_id: TaxId) -> Option<TaxNodeView<'_>> {
        self.node_by_idx(self.resolve_node_idx(tax_id)?)
    }

    /// Returns the canonical scientific name for `tax_id` in $O(1)$ time.
    #[inline]
    #[must_use]
    pub fn scientific_name(&self, tax_id: TaxId) -> Option<&str> {
        let idx = self.resolve_node_idx(tax_id)?;
        self.sci_names.get(self.backing.as_bytes(), idx)
    }

    /// Returns the 1-based pre-order [`DfsRank`] of `tax_id` in $O(1)$ time.
    #[inline]
    #[must_use]
    pub fn dfs_rank(&self, tax_id: TaxId) -> Option<DfsRank> {
        let idx = self.resolve_node_idx(tax_id)?;
        let raw = self.raw_nodes().get(idx)?;
        DfsRank::new(u32::from_le(raw.dfs_start_le))
    }

    /// Returns the raw 1-based `DfsRank` (`u32`) for `raw_tax_id` in $O(1)$ time (`INV-PVTAX-DFS-RANK-JOIN`).
    #[inline]
    #[must_use]
    pub fn dfs_rank_by_raw(&self, raw_tax_id: u32) -> Option<u32> {
        self.dfs_rank(TaxId::new(raw_tax_id)?).map(DfsRank::get)
    }

    /// Returns the [`EulerInterval`] of `tax_id` in $O(1)$ time.
    #[inline]
    #[must_use]
    pub fn euler_interval(&self, tax_id: TaxId) -> Option<EulerInterval> {
        let idx = self.resolve_node_idx(tax_id)?;
        let raw = self.raw_nodes().get(idx)?;
        Some(EulerInterval {
            start: DfsRank::new(u32::from_le(raw.dfs_start_le))?,
            end: DfsRank::new(u32::from_le(raw.dfs_end_le))?,
        })
    }

    /// Normalizes a strain/subspecies/isolate `TaxId` to its canonical species `TaxId` in $O(1)$ time (`RM-89`).
    #[inline]
    #[must_use]
    pub fn normalize_to_species(&self, tax_id: TaxId) -> Option<TaxId> {
        let idx = self.resolve_node_idx(tax_id)?;
        let raw = self.raw_nodes().get(idx)?;
        TaxId::new(u32::from_le(raw.species_tax_id_le)).filter(|t| t.get() > 0)
    }

    /// Returns the 1-based pre-order [`DfsRank`] of the canonical species ancestor of `tax_id` in $O(1)$ time (`INV-MULTIMER-SPECIES-LUT`).
    #[inline]
    #[must_use]
    pub fn species_dfs_rank(&self, tax_id: TaxId) -> Option<DfsRank> {
        let species_tid = self.normalize_to_species(tax_id)?;
        self.dfs_rank(species_tid)
    }

    /// Normalizes `raw_tax_id` to its canonical species `u32` `TaxId` in $O(1)$ time, or returns `raw_tax_id`
    /// unchanged when `raw_tax_id` is above species rank or absent from `tax.pvtax` (`INV-MULTIMER-SPECIES-LUT`).
    #[inline]
    #[must_use]
    pub fn normalize_raw_to_species_or_self(&self, raw_tax_id: u32) -> u32 {
        TaxId::new(raw_tax_id)
            .and_then(|t| self.normalize_to_species(t))
            .map_or(raw_tax_id, TaxId::get)
    }

    /// Returns the superkingdom/domain `TaxId` (`2` Bacteria, `2157` Archaea, `2759` Eukaryota, `10239` Viruses) for `tax_id`.
    #[inline]
    #[must_use]
    pub fn superkingdom_tax_id(&self, tax_id: TaxId) -> Option<TaxId> {
        let idx = self.resolve_node_idx(tax_id)?;
        let raw = self.raw_nodes().get(idx)?;
        TaxId::new(u32::from_le(raw.superkingdom_tax_id_le)).filter(|t| t.get() > 0)
    }

    /// Resolves the canonical dominant high-level clade ancestor for `tax_id` in bounded $O(1)$
    /// zero-heap time (`INV-CLUSTER-TAX-DOMINANCE-1`):
    /// 1. Prefers the nearest `Kingdom` ancestor (e.g., `Viridiplantae`, `Metazoa`, `Fungi`),
    /// 2. Falls back to `Phylum` (for Bacteria/Archaea/Viruses lacking Kingdom, e.g. `Pseudomonadota`),
    /// 3. Falls back to `Superkingdom | Domain | Realm` (NCBI 2025/2026 rank parity),
    /// 4. Falls back to precomputed [`Self::superkingdom_tax_id`] when no clade rank is reached.
    ///
    /// Leaf taxa (whose Section 2 `clade_idx` is `None`) step up through `parent_tax_id` (`<= 4`
    /// bounded hops) to enter Section 1 (`RawCladeNode`) before ascending `parent_clade_idx`
    /// (`<= 64` bounded hops, cycle-safe).
    #[must_use]
    pub fn ancestor_at_dominant_clade_rank(&self, tax_id: TaxId) -> Option<TaxId> {
        let mut best_phylum: Option<TaxId> = None;
        let mut best_domain: Option<TaxId> = None;

        // Step 1: Enter Section 1 (`RawCladeNode`) from Section 2 (`RawTaxNodeEntry`), stepping
        // across up to 4 leaf->parent hops if `tax_id` is a leaf species/strain (`clade_idx == None`).
        let mut cur_tid = tax_id;
        let mut start_clade_idx: Option<CladeNodeIdx> = None;
        for _ in 0..4 {
            let Some(node) = self.resolve_tax_id(cur_tid) else {
                break;
            };
            match node.rank {
                Some(TaxRankKind::Kingdom) => return Some(node.tax_id),
                Some(TaxRankKind::Phylum) if best_phylum.is_none() => {
                    best_phylum = Some(node.tax_id);
                }
                Some(TaxRankKind::Superkingdom | TaxRankKind::Domain | TaxRankKind::Realm)
                    if best_domain.is_none() =>
                {
                    best_domain = Some(node.tax_id);
                }
                _ => {}
            }
            if let Some(cidx) = node.clade_idx {
                start_clade_idx = Some(cidx);
                break;
            }
            let Some(parent_tid) = node.parent_tax_id else {
                break;
            };
            if parent_tid == cur_tid {
                break;
            }
            cur_tid = parent_tid;
        }

        // Step 2: Ascend Section 1 (`RawCladeNode::parent_clade_idx`) for at most 64 hops.
        let clades = self.raw_clades();
        let mut cur_cidx = start_clade_idx;
        for _ in 0..64 {
            let Some(cidx) = cur_cidx else {
                break;
            };
            let Some(&raw_clade) = clades.get(cidx.zero_based()) else {
                break;
            };
            if let Some(ctid) = TaxId::new(u32::from_le(raw_clade.tax_id_le)) {
                match raw_clade.rank() {
                    Some(TaxRankKind::Kingdom) => return Some(ctid),
                    Some(TaxRankKind::Phylum) if best_phylum.is_none() => {
                        best_phylum = Some(ctid);
                    }
                    Some(TaxRankKind::Superkingdom | TaxRankKind::Domain | TaxRankKind::Realm)
                        if best_domain.is_none() =>
                    {
                        best_domain = Some(ctid);
                    }
                    _ => {}
                }
            }
            let next = raw_clade.parent_clade_idx();
            if next == Some(cidx) {
                break;
            }
            cur_cidx = next;
        }

        best_phylum
            .or(best_domain)
            .or_else(|| self.superkingdom_tax_id(tax_id))
    }

    /// Returns a zero-copy slice of Section 1 internal clades.
    #[inline]
    #[must_use]
    pub fn internal_clades(&self) -> &[RawCladeNode] {
        self.raw_clades()
    }

    #[inline]
    fn resolve_name_to_node_idx(&self, query_name: &str) -> Option<usize> {
        let target = query_name.trim().as_bytes();
        if target.is_empty() {
            return None;
        }
        let backing = self.backing.as_bytes();
        let order = self.raw_name_order();
        let (mut left, mut right) = (0usize, order.len());
        while left < right {
            let mid = left + (right - left) / 2;
            let node_idx = u32::from_le(order[mid]) as usize;
            let cand = self.sci_names.get_bytes(backing, node_idx).unwrap_or(&[]);
            if cmp_ascii_case_insensitive_bytes(cand, target) == std::cmp::Ordering::Less {
                left = mid + 1;
            } else {
                right = mid;
            }
        }
        let &raw_idx = order.get(left)?;
        let node_idx = u32::from_le(raw_idx) as usize;
        let cand = self.sci_names.get_bytes(backing, node_idx)?;
        if cmp_ascii_case_insensitive_bytes(cand, target) != std::cmp::Ordering::Equal {
            return None;
        }
        Some(node_idx)
    }

    /// Resolves a case-insensitive scientific name (`"Mammalia"`, `"Homo sapiens"`) to its canonical `TaxId` in $O(\log N)$ time.
    ///
    /// When NCBI homonyms share the same scientific name (e.g., `"Bacteria"` for superkingdom `TaxId(2)`
    /// vs. walking-stick genus `TaxId(629395)`), the lower-bound entry in `name_order` is returned,
    /// which deterministically selects the largest clade subtree.
    #[must_use]
    pub fn resolve_name_to_tax_id(&self, query_name: &str) -> Option<TaxId> {
        let node_idx = self.resolve_name_to_node_idx(query_name)?;
        let raw = self.raw_nodes().get(node_idx)?;
        TaxId::new(u32::from_le(raw.tax_id_le))
    }

    /// Resolves a [`CladeSelector`] (`ByTaxId` or `ByName`) into `(canonical_tax_id, EulerInterval, scientific_name)`.
    #[must_use]
    pub fn resolve_clade(&self, selector: &CladeSelector) -> Option<(TaxId, EulerInterval, &str)> {
        let node_idx = match selector {
            CladeSelector::ByTaxId(id) => self.resolve_node_idx(*id)?,
            CladeSelector::ByName(name) => self.resolve_name_to_node_idx(name)?,
        };
        let node = self.node_by_idx(node_idx)?;
        Some((node.tax_id, node.euler, node.scientific_name))
    }

    /// Auto-discovers and memory-maps a companion `tax.pvtax` file located in the same directory
    /// (or parent bundle directory) as `index_path`, sharing the `Arc<TaxPvtaxView>` across all
    /// readers in the process (`RM-89`).
    #[must_use]
    pub fn auto_discover_for_vault_path(index_path: &Path) -> Option<Arc<Self>> {
        type PvtaxCacheKey = (PathBuf, u64, Option<std::time::SystemTime>);
        static PVTAX_CACHE: std::sync::OnceLock<
            parking_lot::Mutex<
                std::collections::HashMap<PvtaxCacheKey, std::sync::Weak<TaxPvtaxView>>,
            >,
        > = std::sync::OnceLock::new();

        let parent = index_path.parent()?;
        let candidate = if parent.join("tax.pvtax").is_file() {
            parent.join("tax.pvtax")
        } else {
            let grand = parent.parent()?;
            let gp_cand = grand.join("tax.pvtax");
            if gp_cand.is_file() {
                gp_cand
            } else {
                return None;
            }
        };

        let meta = std::fs::metadata(&candidate).ok()?;
        let key = (candidate.clone(), meta.len(), meta.modified().ok());
        let cache =
            PVTAX_CACHE.get_or_init(|| parking_lot::Mutex::new(std::collections::HashMap::new()));
        if let Some(weak) = cache.lock().get(&key)
            && let Some(strong) = weak.upgrade()
        {
            return Some(strong);
        }

        let opened = Arc::new(Self::open(&candidate, IntegrityPolicy::HeaderOnlyFastOpen).ok()?);
        {
            let mut guard = cache.lock();
            guard.retain(|_, v| v.strong_count() > 0);
            guard.insert(key, Arc::downgrade(&opened));
        }
        Some(opened)
    }
}
