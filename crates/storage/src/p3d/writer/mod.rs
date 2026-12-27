//! Atomic `.p3d` Container Builder & Torsion rANS Calibrator
//! (`pvault_storage::p3d::writer`).

use super::format::{
    P3D_FLAG_HAS_PACKED_RESIDUES, P3D_HEADER_OFFSET, P3D_MAGIC, P3D_VERSION, P3dChainInput,
    P3dVariantInput, RAW_P3D_FOOTER_CRC_BYTES, RawP3dFooter, RawP3dHeader,
    compute_p3d_header_crc32c,
};
use crate::format::{
    CACHE_LINE_ALIGN, HEADER_PAGE_BYTES, PAGE_ALIGN, RawHeader, align_up,
    compute_sidecar_header_crc32c, p3d_p1d_companion_path, p3d_pack_companion_path,
};
use crate::metadata::{
    HeaderPageCodec, P3dChainTerminiInput, UniProtReferenceTable, global_uniprot_reference,
    resolve_p3d_chain_termini,
};
use crate::spool::{
    BufTempFile, ColdPackSink, SectionPayload, StagingTargetGuard, preallocate_file, staging_path,
    sync_parent_dir, write_zero_padding,
};
use crate::syncmer_index::SyncmerIndexSink;
use crate::writer::{IngestCluster, IngestMember, VaultWriter};
use bytes::Bytes;
use pvault_3d::nerf::AnchoredTorsionFrame;
use pvault_codec::tables::{CorpusTrainer, FrozenStaticCdfTables};
use pvault_core::column_stats::{
    ColumnCdf256, P3dColumnStats, p3d_joint_quality_histogram_bins, quantize_resolution_bin,
    quantize_seq_len_bin,
};
use pvault_core::packed::pack_3di_5bit;
use pvault_core::search::extract_open_syncmers_packed_3di_5bit;
use pvault_core::types::{
    BiologicalContentAccumulator, BiologicalContentDigest, CanonicalSpan0, CofactorCode,
    DatasetProvenance, ExperimentalResolution, LicenseKind, MAX_ASSEMBLY1_OPS_PER_ENTRY,
    P3D_NO_ASSEMBLY_ENTRY, P3D_SELF_SOURCE_CHAIN_ID, P3dLigandContactInput, P3dSectionKind,
    PROVENANCE_BLOCK_OFFSET, PV3D_ASSEMBLY_MAGIC, PV3D_COFACTOR_MAGIC, PV3D_DISULFIDE_MAGIC,
    PV3D_GAP_MAGIC, PV3D_REF_SEG_MAGIC, PV3D_SIDECAR_MAGIC, PolymerGapRun, REF_SEG_FLAG_ALL_KNOWN,
    RawAssemblyOp, RawAssemblyOpSubArenaHeader, RawChainAssemblyMeta, RawCofactorSubArenaHeader,
    RawConformationEntry, RawDisulfidePair, RawDisulfideSubArenaHeader, RawLigandChemistryDesc,
    RawP3dChainEntry, RawP3dColumnStats, RawPolymerGapSubArenaHeader, RawProvenanceBlock,
    RawRefAccessionEntry, RawRefSeqSegment, RawRefSeqSegmentSubArenaHeader, RawSectionDescriptor,
    RawSeqBiophys, RawSoaStructure3dHeader, Residue, STATE3DI_CHECKPOINT_STRIDE, SectionKind,
    SeqHash64, SequenceTermini, ShardId, SidecarHeader, SidecarKind, State3Di, Structure3dColumnId,
    StructureReleaseDate, StructureSource, TaxId, TopologyMode, VaultEntityKind,
    aligned_p3d_u8_col_byte_len, elect_primary_ref_accession_flags,
    expected_assembly_sub_arena_layout, expected_cofactor_sub_arena_layout,
    expected_disulfide_sub_arena_layout, expected_polymer_gap_sub_arena_layout,
    expected_ref_seq_sub_arena_layout, validate_chain_ref_segments_bijection,
};
use rayon::prelude::*;
use roaring::RoaringBitmap;
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

#[inline]
#[must_use]
pub const fn align_up_u64(val: u64, align: u64) -> u64 {
    debug_assert!(align.is_power_of_two());
    (val + align - 1) & !(align - 1)
}

/// Quantizes `(helix_pct, sheet_pct, coil_pct)` in `[0.0, 100.0]` into canonical `0.5%`-step
/// `u8` values (`0..=200`) stored in `.p3d` Section 4 and `.p3djoin` `RawSlice3dSummary`
/// (`INV-P3D-INGEST-KABSCH-SANDER-DSSP-1`).
#[inline]
#[must_use]
pub fn quantize_secondary_structure_pcts((h_pct, s_pct, c_pct): (f32, f32, f32)) -> (u8, u8, u8) {
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "quantized secondary structure pct clamped to [0.0, 200.0] fits exactly in u8"
    )]
    (
        (h_pct * 2.0).round().clamp(0.0, 200.0) as u8,
        (s_pct * 2.0).round().clamp(0.0, 200.0) as u8,
        (c_pct * 2.0).round().clamp(0.0, 200.0) as u8,
    )
}

struct AssembledP3dSections {
    raw_chains: Vec<RawP3dChainEntry>,
    raw_confs: Vec<RawConformationEntry>,
    state3di_arena: Vec<u8>,
    soa_3d_arena: Vec<u8>,
    syncmer_3di_sink: SyncmerIndexSink,
    total_residues: u64,
}

/// Pre-encoded conformation frame metadata and payload bytes (`State 0` or rANS variant delta)
/// used for zero-redecode `.p3d` vault merging (`INV-P3D-SEQUENTIAL-PACK-IO`).
#[derive(Clone, Debug)]
pub struct PreEncodedConformationFrame {
    pub condition_dict_id: u16,
    pub source: StructureSource,
    pub mean_quality_q: u8,
    pub bytes: Bytes,
}

enum StagedState0Frame {
    PreSortSpooled {
        spool_offset: u64,
        byte_len: u32,
    },
    PreEncodedConfs(Vec<PreEncodedConformationFrame>),
    WithVariants {
        state0_frame: AnchoredTorsionFrame,
        variants: Vec<P3dVariantInput>,
    },
}

const PRE_SORT_SPOOL_SPILL_BYTES: usize = 8 * 1024 * 1024;

#[derive(Default)]
enum PreSortState0Spool {
    #[default]
    Empty,
    InMemory(Vec<u8>),
    Disk(BufTempFile),
}

impl PreSortState0Spool {
    fn append(&mut self, bytes: &[u8], spool_dir: Option<&Path>) -> anyhow::Result<(u64, u32)> {
        let byte_len = u32::try_from(bytes.len())?;
        if matches!(self, Self::Empty) {
            *self = Self::InMemory(Vec::new());
        }
        if let Self::InMemory(buf) = self
            && let Some(dir) = spool_dir
            && buf.len().saturating_add(bytes.len()) >= PRE_SORT_SPOOL_SPILL_BYTES
        {
            let existing = std::mem::take(buf);
            let mut disk = BufTempFile::create(dir)?;
            if !existing.is_empty() {
                disk.writer.write_all(&existing)?;
            }
            *self = Self::Disk(disk);
        }
        match self {
            Self::Empty => unreachable!(),
            Self::InMemory(buf) => {
                let offset = buf.len() as u64;
                buf.extend_from_slice(bytes);
                Ok((offset, byte_len))
            }
            Self::Disk(disk) => {
                let offset = disk.writer.get_ref().byte_len() + (disk.writer.buffer().len() as u64);
                disk.writer.write_all(bytes)?;
                Ok((offset, byte_len))
            }
        }
    }

    fn flush_for_random_read(&mut self) -> anyhow::Result<()> {
        if let Self::Disk(disk) = self {
            disk.writer.flush()?;
        }
        Ok(())
    }

    fn read_frame_into(
        &self,
        offset: u64,
        byte_len: u32,
        scratch: &mut Vec<u8>,
    ) -> anyhow::Result<()> {
        let len = byte_len as usize;
        scratch.resize(len, 0);
        match self {
            Self::Empty => anyhow::bail!("PreSortState0Spool is empty"),
            Self::InMemory(buf) => {
                let start = usize::try_from(offset)?;
                let slice = buf.get(start..start.saturating_add(len)).ok_or_else(|| {
                    anyhow::anyhow!("PreSortState0Spool in-memory slice out of bounds")
                })?;
                scratch.copy_from_slice(slice);
                Ok(())
            }
            Self::Disk(disk) => {
                disk.writer
                    .get_ref()
                    .get_ref()
                    .read_exact_at(scratch, offset)?;
                Ok(())
            }
        }
    }
}

struct DirectMonotonicPackSplice {
    src_pack_path: PathBuf,
    payload_bytes: u64,
    payload_crc32c: u32,
}

/// Shared chain metadata, sequence, and cofactor payload common to [`PreparedP3dChain`] and
/// [`StagedP3dChain`].
pub struct P3dChainCommon {
    pub accession: String,
    pub secondary_accession: Option<String>,
    pub description: String,
    pub tax_id: Option<TaxId>,
    pub seq_hash: SeqHash64,
    pub span: CanonicalSpan0,
    pub full_chain_len: u32,
    /// Crystallized construct `SEQRES` full polymer length (`0` when unannotated or predicted).
    pub seqres_full_len: u16,
    /// Crystallized construct N-terminal unmodeled `SEQRES` overhang (`0` when unannotated or predicted).
    pub seqres_n_lead: u16,
    pub termini: SequenceTermini,
    pub resolution: Option<ExperimentalResolution>,
    pub release_date: Option<StructureReleaseDate>,
    pub source: StructureSource,
    pub license: LicenseKind,
    pub col0_quality_q: u8,
    pub col1_worst_quality_q: u8,
    pub helix_pct_q: u8,
    pub sheet_pct_q: u8,
    pub coil_pct_q: u8,
    pub packed_3di: Vec<u8>,
    pub residues: Vec<Residue>,
    pub bound_cofactors: Vec<CofactorCode>,
    pub cofactor_contact_positions: Vec<u16>,
    /// Per-ligand contact & donor chemistry entries (`PV3DCOF2`; when empty on legacy test
    /// inputs, `build_cofactor_sub_arena` synthesizes entries from `bound_cofactors` +
    /// `cofactor_contact_positions` with `RawLigandChemistryDesc::UNKNOWN`).
    pub ligand_contacts: Vec<P3dLigandContactInput>,
    /// Authoritative intra-chain covalent disulfide pairs (`PV3DSSB1`, `ModelAtomIdx0`, `res_i < res_j`).
    pub disulfide_pairs: Vec<RawDisulfidePair>,
    /// Authoritative inter-chain (including symmetry-mate homodimer) disulfide Cys positions (`PV3DSSB1`).
    pub interchain_disulfide_positions: Vec<u16>,
    pub gap_runs: Vec<PolymerGapRun>,
    pub assembly_meta: RawChainAssemblyMeta,
    pub assembly_entry_id: u32,
    /// Optional piecewise-affine `PV3DREF1` canonical reference segments for chimeric chains.
    pub ref_segments: Vec<RawRefSeqSegment>,
}

impl P3dChainCommon {
    /// Recomputes `self.termini` from `(span, gap_runs, full_chain_len, source, accession, secondary_accession, description)`
    /// against `ref_table` (`INV-TERMINUS-PROVENANCE-1`).
    pub fn resolve_termini_with_ref(&mut self, ref_table: Option<&UniProtReferenceTable>) {
        self.termini = resolve_p3d_chain_termini(
            P3dChainTerminiInput {
                span: self.span,
                gap_runs: &self.gap_runs,
                full_chain_len: self.full_chain_len,
                source: self.source,
                accession: &self.accession,
                secondary_accession: self.secondary_accession.as_deref(),
                description: &self.description,
            },
            ref_table,
        );
    }
}

/// Mutually exclusive state-0 conformation payload representation on [`PreparedP3dChain`].
pub enum PreparedState0Payload {
    /// Pre-serialized state-0 torsion frame bytes when the chain has no conformation variants.
    RawBytes(Vec<u8>),
    /// Pre-encoded conformation frames carried over during `.p3d` merge operations.
    PreEncodedConfs(Vec<PreEncodedConformationFrame>),
    /// Unencoded state-0 torsion frame plus variant deltas requiring global rANS calibration.
    WithVariants {
        state0: AnchoredTorsionFrame,
        variants: Vec<P3dVariantInput>,
    },
}

struct StagedP3dChain {
    input_ordinal: u32,
    common: P3dChainCommon,
    state0: StagedState0Frame,
}

impl core::ops::Deref for StagedP3dChain {
    type Target = P3dChainCommon;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.common
    }
}

impl core::ops::DerefMut for StagedP3dChain {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.common
    }
}

/// Pre-encoded 3D chain payload produced on Rayon worker threads during batch ingestion.
pub struct PreparedP3dChain {
    pub common: P3dChainCommon,
    pub state0: PreparedState0Payload,
    pub num_conformations: u64,
}

impl PreparedP3dChain {
    /// Sets the authentic initial public release date on this prepared chain (`None` when unknown).
    #[inline]
    #[must_use]
    pub const fn with_release_date(mut self, release_date: Option<StructureReleaseDate>) -> Self {
        self.common.release_date = release_date;
        self
    }

    /// Sets `full_chain_len` on this prepared chain (`0` when canonical polymer length is unknown).
    #[inline]
    #[must_use]
    pub const fn with_full_chain_len(mut self, full_chain_len: u32) -> Self {
        self.common.full_chain_len = full_chain_len;
        self
    }

    /// Sets crystallized construct `SEQRES` metrics (`seqres_full_len`, `seqres_n_lead`) on this
    /// prepared chain (`0, 0` when unannotated or predicted).
    #[inline]
    #[must_use]
    pub const fn with_seqres_metrics(mut self, seqres_full_len: u16, seqres_n_lead: u16) -> Self {
        self.common.seqres_full_len = seqres_full_len;
        self.common.seqres_n_lead = seqres_n_lead;
        self
    }

    /// Overrides the resolved [`SequenceTermini`] on this prepared chain.
    #[inline]
    #[must_use]
    pub const fn with_termini(mut self, termini: SequenceTermini) -> Self {
        self.common.termini = termini;
        self
    }

    /// Attaches Biological Assembly 1 stoichiometry metadata and a writer-registered `PV3DASM2`
    /// shared entry ID (`P3D_NO_ASSEMBLY_ENTRY` when absent/monomer).
    #[inline]
    #[must_use]
    pub const fn with_assembly_entry(mut self, meta: RawChainAssemblyMeta, entry_id: u32) -> Self {
        self.common.assembly_meta = meta;
        self.common.assembly_entry_id = entry_id;
        self
    }

    /// Attaches piecewise-affine `PV3DREF1` reference sequence segments for a chimeric chain.
    #[inline]
    #[must_use]
    pub fn with_ref_segments(mut self, ref_segments: Vec<RawRefSeqSegment>) -> Self {
        self.common.ref_segments = ref_segments;
        self
    }

    /// Attaches per-ligand contact & donor chemistry entries (`PV3DCOF2`).
    #[inline]
    #[must_use]
    pub fn with_ligand_contacts(mut self, ligand_contacts: Vec<P3dLigandContactInput>) -> Self {
        self.common.ligand_contacts = ligand_contacts;
        self
    }

    /// Attaches authoritative mmCIF `_struct_conn` / PDB `SSBOND` disulfide pairs and inter-chain
    /// Cys positions (`PV3DSSB1`, `INV-P3D-MMCIF-SSBOND-1`).
    #[inline]
    #[must_use]
    pub fn with_disulfides(
        mut self,
        disulfide_pairs: Vec<RawDisulfidePair>,
        interchain_disulfide_positions: Vec<u16>,
    ) -> Self {
        self.common.disulfide_pairs = disulfide_pairs;
        self.common.interchain_disulfide_positions = interchain_disulfide_positions;
        self
    }

    /// Overrides the quantized `0.5%`-step secondary structure percentages (`0..=200`) persisted in
    /// `.p3d` Section 4 and `RawP3dColumnStats` (`INV-P3D-INGEST-KABSCH-SANDER-DSSP-1`).
    #[inline]
    #[must_use]
    pub const fn with_secondary_structure_pcts_q(
        mut self,
        helix_pct_q: u8,
        sheet_pct_q: u8,
        coil_pct_q: u8,
    ) -> Self {
        self.common.helix_pct_q = helix_pct_q;
        self.common.sheet_pct_q = sheet_pct_q;
        self.common.coil_pct_q = coil_pct_q;
        self
    }
}

impl core::ops::Deref for PreparedP3dChain {
    type Target = P3dChainCommon;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.common
    }
}

impl core::ops::DerefMut for PreparedP3dChain {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.common
    }
}

/// Flat 1D staging arena for shared entry-level `PV3DASM2` `RawAssemblyOp` slices (`INV-ASM-ENTRY-3`).
#[derive(Default)]
struct FlatAssemblyEntryArena {
    entry_offsets: Vec<u32>,
    ops: Vec<RawAssemblyOp>,
}

impl FlatAssemblyEntryArena {
    #[inline]
    fn entry_count(&self) -> usize {
        self.entry_offsets.len().saturating_sub(1)
    }

    fn push_entry(&mut self, ops: &[RawAssemblyOp]) -> anyhow::Result<u32> {
        if ops.is_empty() {
            return Ok(P3D_NO_ASSEMBLY_ENTRY);
        }
        anyhow::ensure!(
            ops.len() <= MAX_ASSEMBLY1_OPS_PER_ENTRY,
            "Assembly entry ops len ({}) exceeds MAX_ASSEMBLY1_OPS_PER_ENTRY ({MAX_ASSEMBLY1_OPS_PER_ENTRY})",
            ops.len()
        );
        if self.entry_offsets.is_empty() {
            self.entry_offsets.push(0);
        }
        let entry_id = u32::try_from(self.entry_offsets.len() - 1)?;
        anyhow::ensure!(
            entry_id != P3D_NO_ASSEMBLY_ENTRY,
            "Assembly entry_id overflow (reached P3D_NO_ASSEMBLY_ENTRY sentinel)"
        );
        self.ops.extend_from_slice(ops);
        self.entry_offsets.push(u32::try_from(self.ops.len())?);
        Ok(entry_id)
    }

    #[inline]
    fn ops_for_entry(&self, entry_id: u32) -> Option<&[RawAssemblyOp]> {
        let e = entry_id as usize;
        let &start = self.entry_offsets.get(e)?;
        let &end = self.entry_offsets.get(e + 1)?;
        self.ops.get(start as usize..end as usize)
    }
}

/// Atomic builder/writer for `.p3d` Orthogonal 3D Structural Vault containers.
#[derive(Default)]
pub struct StructureVaultWriter {
    chains: Vec<StagedP3dChain>,
    assembly_arena: FlatAssemblyEntryArena,
    pre_sort_spool: PreSortState0Spool,
    cold_pack: ColdPackSink,
    spool_dir: Option<PathBuf>,
    header_codec: HeaderPageCodec,
    provenance: Option<DatasetProvenance>,
    preserved_rans_tables: Option<FrozenStaticCdfTables>,
    direct_pack_splice: Option<DirectMonotonicPackSplice>,
}

struct P3dColumnStatsAccumulator {
    u8_col: [[u64; 256]; Structure3dColumnId::COUNT],
    mean_bfactor: [u64; 256],
    max_bfactor: [u64; 256],
    resolution: [u64; 256],
    conf_count: [u64; 256],
    chain_len: [u64; 256],
}

impl P3dColumnStatsAccumulator {
    fn new_boxed() -> Box<Self> {
        Box::new(Self {
            u8_col: [[0u64; 256]; Structure3dColumnId::COUNT],
            mean_bfactor: [0u64; 256],
            max_bfactor: [0u64; 256],
            resolution: [0u64; 256],
            conf_count: [0u64; 256],
            chain_len: [0u64; 256],
        })
    }

    #[inline]
    fn record_chain(&mut self, chain: &StagedP3dChain, res_hundredths: u16, conf_count: u16) {
        let (mp, mnp, mb, mxb) = p3d_joint_quality_histogram_bins(
            chain.source.is_experimental(),
            chain.col0_quality_q,
            chain.col1_worst_quality_q,
        );
        self.u8_col[Structure3dColumnId::MeanPlddt.as_usize()][usize::from(mp)] += 1;
        self.u8_col[Structure3dColumnId::MinPlddt.as_usize()][usize::from(mnp)] += 1;
        self.mean_bfactor[usize::from(mb)] += 1;
        self.max_bfactor[usize::from(mxb)] += 1;
        self.u8_col[Structure3dColumnId::SourceKind.as_usize()][chain.source.as_u8() as usize] += 1;
        self.u8_col[Structure3dColumnId::HelixPct.as_usize()][chain.helix_pct_q as usize] += 1;
        self.u8_col[Structure3dColumnId::SheetPct.as_usize()][chain.sheet_pct_q as usize] += 1;
        self.u8_col[Structure3dColumnId::CoilPct.as_usize()][chain.coil_pct_q as usize] += 1;
        self.u8_col[Structure3dColumnId::LicenseKind.as_usize()][chain.license.as_u8() as usize] +=
            1;
        self.resolution[quantize_resolution_bin(res_hundredths) as usize] += 1;
        self.conf_count[conf_count.min(255) as usize] += 1;
        self.chain_len[quantize_seq_len_bin(chain.span.len_u16()) as usize] += 1;
    }

    fn build_raw_stats(&self) -> RawP3dColumnStats {
        let mut stats = P3dColumnStats::EMPTY;
        for col_idx in 0..Structure3dColumnId::COUNT {
            stats.u8_col_cdf[col_idx] = ColumnCdf256::from_u64_histogram(&self.u8_col[col_idx]);
        }
        stats.mean_bfactor_cdf = ColumnCdf256::from_u64_histogram(&self.mean_bfactor);
        stats.max_bfactor_cdf = ColumnCdf256::from_u64_histogram(&self.max_bfactor);
        stats.resolution_cdf = ColumnCdf256::from_u64_histogram(&self.resolution);
        stats.conf_count_cdf = ColumnCdf256::from_u64_histogram(&self.conf_count);
        stats.chain_len_cdf = ColumnCdf256::from_u64_histogram(&self.chain_len);
        RawP3dColumnStats::from_stats(stats)
    }
}

struct Soa3dArenaBuilder {
    buf: Vec<u8>,
    u8_col_offsets: [usize; Structure3dColumnId::BASE_U8_COL_COUNT],
    resolution_offset: usize,
    conf_count_offset: usize,
    release_date_offset: usize,
    license_col_offset: usize,
    stats_acc: Box<P3dColumnStatsAccumulator>,
}

impl Soa3dArenaBuilder {
    fn write_chain_row(
        &mut self,
        chain_idx: usize,
        chain: &StagedP3dChain,
        res_hundredths: u16,
        conf_count: u16,
    ) {
        self.stats_acc
            .record_chain(chain, res_hundredths, conf_count);
        self.buf[self.u8_col_offsets[Structure3dColumnId::MeanPlddt.as_usize()] + chain_idx] =
            chain.col0_quality_q;
        self.buf[self.u8_col_offsets[Structure3dColumnId::MinPlddt.as_usize()] + chain_idx] =
            chain.col1_worst_quality_q;
        self.buf[self.u8_col_offsets[Structure3dColumnId::SourceKind.as_usize()] + chain_idx] =
            chain.source.as_u8();
        self.buf[self.u8_col_offsets[Structure3dColumnId::HelixPct.as_usize()] + chain_idx] =
            chain.helix_pct_q;
        self.buf[self.u8_col_offsets[Structure3dColumnId::SheetPct.as_usize()] + chain_idx] =
            chain.sheet_pct_q;
        self.buf[self.u8_col_offsets[Structure3dColumnId::CoilPct.as_usize()] + chain_idx] =
            chain.coil_pct_q;
        self.buf[self.license_col_offset + chain_idx] = chain.license.as_u8();

        let res_pos = self.resolution_offset + chain_idx * 2;
        self.buf[res_pos..res_pos + 2].copy_from_slice(&res_hundredths.to_le_bytes());

        let conf_pos = self.conf_count_offset + chain_idx * 2;
        self.buf[conf_pos..conf_pos + 2].copy_from_slice(&conf_count.to_le_bytes());

        let rel_days = chain
            .release_date
            .map_or(0u16, StructureReleaseDate::days_since_epoch);
        let rel_pos = self.release_date_offset + chain_idx * 2;
        self.buf[rel_pos..rel_pos + 2].copy_from_slice(&rel_days.to_le_bytes());
    }

    fn finish(mut self) -> Vec<u8> {
        let raw_stats = self.stats_acc.build_raw_stats();
        self.buf.extend_from_slice(bytemuck::bytes_of(&raw_stats));
        self.buf
    }
}

struct ConformationAppendCtx<'a> {
    cold_pack: &'a mut ColdPackSink,
    pre_sort_spool: &'a PreSortState0Spool,
    pre_sort_scratch: &'a mut Vec<u8>,
    spool_dir: Option<&'a Path>,
    tables: &'a FrozenStaticCdfTables,
    direct_splice_cursor: &'a mut Option<u64>,
    raw_confs: &'a mut Vec<RawConformationEntry>,
}

impl ConformationAppendCtx<'_> {
    fn append_chain(
        &mut self,
        chain_ord: u32,
        first_conf_id: u32,
        chain: &StagedP3dChain,
    ) -> anyhow::Result<u16> {
        match &chain.state0 {
            StagedState0Frame::PreSortSpooled {
                spool_offset,
                byte_len,
            } => {
                self.pre_sort_spool.read_frame_into(
                    *spool_offset,
                    *byte_len,
                    self.pre_sort_scratch,
                )?;
                let (pack_offset, written_len) =
                    self.cold_pack
                        .append_aligned(self.pre_sort_scratch, 1, self.spool_dir)?;
                let (state0_len_lo, state0_reserved) =
                    RawConformationEntry::encode_frame_byte_len_license_and_seqres(
                        written_len,
                        chain.license,
                        chain.seqres_full_len,
                        chain.seqres_n_lead,
                    );
                self.raw_confs.push(RawConformationEntry {
                    seq_id: chain_ord,
                    parent_conf_id: u32::MAX,
                    condition_dict_id: 0,
                    source_kind: chain.source.as_u8(),
                    mean_quality_q: chain.col0_quality_q,
                    frame_shard_id: ShardId::MONOLITHIC.get(),
                    frame_byte_len: state0_len_lo,
                    frame_offset: pack_offset,
                    reserved: state0_reserved,
                });
                Ok(1u16)
            }
            StagedState0Frame::PreEncodedConfs(confs) => {
                for (c_idx, conf) in confs.iter().enumerate() {
                    let frame_len_u32 = u32::try_from(conf.bytes.len())?;
                    let frame_offset = if let Some(cursor) = self.direct_splice_cursor.as_mut() {
                        let off = *cursor;
                        *cursor = off
                            .checked_add(u64::from(frame_len_u32))
                            .ok_or_else(|| anyhow::anyhow!("Direct pack splice offset overflow"))?;
                        off
                    } else {
                        let (off, _) =
                            self.cold_pack
                                .append_aligned(&conf.bytes, 1, self.spool_dir)?;
                        off
                    };
                    let (len_lo, reserved) = if c_idx == 0 {
                        RawConformationEntry::encode_frame_byte_len_license_and_seqres(
                            frame_len_u32,
                            chain.license,
                            chain.seqres_full_len,
                            chain.seqres_n_lead,
                        )
                    } else {
                        RawConformationEntry::encode_frame_byte_len_and_license(
                            frame_len_u32,
                            chain.license,
                        )
                    };
                    self.raw_confs.push(RawConformationEntry {
                        seq_id: chain_ord,
                        parent_conf_id: if c_idx == 0 { u32::MAX } else { first_conf_id },
                        condition_dict_id: if c_idx == 0 {
                            0
                        } else {
                            conf.condition_dict_id
                        },
                        source_kind: if c_idx == 0 {
                            chain.source.as_u8()
                        } else {
                            conf.source.as_u8()
                        },
                        mean_quality_q: if c_idx == 0 {
                            chain.col0_quality_q
                        } else {
                            conf.mean_quality_q
                        },
                        frame_shard_id: ShardId::MONOLITHIC.get(),
                        frame_byte_len: len_lo,
                        frame_offset,
                        reserved,
                    });
                }
                Ok(u16::try_from(confs.len())?)
            }
            StagedState0Frame::WithVariants {
                state0_frame,
                variants,
            } => self.append_with_variants(chain_ord, first_conf_id, chain, state0_frame, variants),
        }
    }

    fn append_with_variants(
        &mut self,
        chain_ord: u32,
        first_conf_id: u32,
        chain: &StagedP3dChain,
        state0_frame: &AnchoredTorsionFrame,
        variants: &[P3dVariantInput],
    ) -> anyhow::Result<u16> {
        let state0_bytes = state0_frame.to_bytes();
        let (state0_offset, state0_len_u32) =
            self.cold_pack
                .append_aligned(&state0_bytes, 1, self.spool_dir)?;
        let (state0_len_lo, state0_reserved) =
            RawConformationEntry::encode_frame_byte_len_license_and_seqres(
                state0_len_u32,
                chain.license,
                chain.seqres_full_len,
                chain.seqres_n_lead,
            );
        self.raw_confs.push(RawConformationEntry {
            seq_id: chain_ord,
            parent_conf_id: u32::MAX,
            condition_dict_id: 0,
            source_kind: chain.source.as_u8(),
            mean_quality_q: chain.col0_quality_q,
            frame_shard_id: ShardId::MONOLITHIC.get(),
            frame_byte_len: state0_len_lo,
            frame_offset: state0_offset,
            reserved: state0_reserved,
        });
        for var in variants {
            let var_bytes = var.delta.encode_rans(self.tables, state0_frame);
            let (var_offset, var_len_u32) =
                self.cold_pack
                    .append_aligned(&var_bytes, 1, self.spool_dir)?;
            let (var_len_lo, var_reserved) =
                RawConformationEntry::encode_frame_byte_len_and_license(var_len_u32, chain.license);
            self.raw_confs.push(RawConformationEntry {
                seq_id: chain_ord,
                parent_conf_id: first_conf_id,
                condition_dict_id: var.condition_dict_id,
                source_kind: var.source.as_u8(),
                mean_quality_q: var.mean_quality_q,
                frame_shard_id: ShardId::MONOLITHIC.get(),
                frame_byte_len: var_len_lo,
                frame_offset: var_offset,
                reserved: var_reserved,
            });
        }
        Ok(u16::try_from(1 + variants.len())?)
    }
}

impl StructureVaultWriter {
    #[must_use]
    pub fn new() -> Self {
        Self {
            chains: Vec::new(),
            assembly_arena: FlatAssemblyEntryArena::default(),
            pre_sort_spool: PreSortState0Spool::Empty,
            cold_pack: ColdPackSink::new(),
            spool_dir: None,
            header_codec: HeaderPageCodec::Lz4,
            provenance: None,
            preserved_rans_tables: None,
            direct_pack_splice: None,
        }
    }

    #[must_use]
    pub fn with_spool_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.spool_dir = Some(dir.into());
        self
    }

    #[must_use]
    pub const fn with_header_codec(mut self, codec: HeaderPageCodec) -> Self {
        self.header_codec = codec;
        self
    }

    #[must_use]
    pub fn with_provenance(mut self, provenance: DatasetProvenance) -> Self {
        self.provenance = Some(provenance);
        self
    }

    pub fn set_provenance(&mut self, provenance: DatasetProvenance) {
        self.provenance = Some(provenance);
    }

    /// Preserves an existing `FrozenStaticCdfTables` rANS calibration table across a zero-redecode
    /// `.p3d` merge so pre-encoded variant deltas (`PreEncodedConformationFrame`) do not require
    /// decoding or re-encoding (`INV-P3D-SEQUENTIAL-PACK-IO`).
    pub fn set_preserved_rans_tables(&mut self, tables: FrozenStaticCdfTables) {
        self.preserved_rans_tables = Some(tables);
    }

    /// Registers an existing monotonic `.p3d.pack` file for zero-copy kernel `copy_file_range(2)`
    /// payload splicing when chain sort order is unchanged (`INV-P3D-SEQUENTIAL-PACK-IO`).
    pub fn enable_direct_pack_splice(
        &mut self,
        src_pack_path: PathBuf,
        payload_bytes: u64,
        payload_crc32c: u32,
    ) {
        self.direct_pack_splice = Some(DirectMonotonicPackSplice {
            src_pack_path,
            payload_bytes,
            payload_crc32c,
        });
    }

    #[inline]
    #[must_use]
    pub fn num_chains(&self) -> usize {
        self.chains.len()
    }

    #[inline]
    #[must_use]
    pub fn first_chain_source(&self) -> Option<StructureSource> {
        self.chains.first().map(|c| c.source)
    }

    #[must_use]
    pub fn compute_biological_content_digest(&self) -> Option<BiologicalContentDigest> {
        let mut acc = BiologicalContentAccumulator::new();
        for chain in &self.chains {
            acc.record_sequence_with_termini(
                chain.seq_hash,
                chain.tax_id,
                &chain.accession,
                chain.span.len_u16(),
                chain.termini,
            );
        }
        acc.finalize()
    }

    fn validate_chain_input(chain: &P3dChainInput) -> anyhow::Result<()> {
        if chain.residues.is_empty() {
            anyhow::bail!(
                "Cannot add empty chain '{}' to StructureVaultWriter",
                chain.accession
            );
        }
        if chain.state0_frame.len() != chain.residues.len() {
            anyhow::bail!(
                "Chain '{}' state0_frame len ({}) != residues len ({})",
                chain.accession,
                chain.state0_frame.len(),
                chain.residues.len()
            );
        }
        if chain.span.len() != chain.residues.len() {
            anyhow::bail!(
                "Chain '{}' span len ({}) != residues len ({})",
                chain.accession,
                chain.span.len_u16(),
                chain.residues.len()
            );
        }
        if !chain.states_3di.is_empty() && chain.states_3di.len() != chain.residues.len() {
            anyhow::bail!(
                "Chain '{}' states_3di len ({}) != residues len ({})",
                chain.accession,
                chain.states_3di.len(),
                chain.residues.len()
            );
        }
        chain.state0_frame.validate_invariants()?;
        let expected_mask_bytes = chain.residues.len().div_ceil(8);
        let expected_anchors = chain.state0_frame.anchors.len();
        for (v_idx, var) in chain.variants.iter().enumerate() {
            if var.delta.active_residue_mask.len() != expected_mask_bytes {
                anyhow::bail!(
                    "Chain '{}' variant {v_idx} active_residue_mask len ({}) != expected ({expected_mask_bytes})",
                    chain.accession,
                    var.delta.active_residue_mask.len()
                );
            }
            let active_bits: usize = (0..chain.residues.len())
                .filter(|&r| (var.delta.active_residue_mask[r >> 3] & (1u8 << (r & 7))) != 0)
                .count();
            if active_bits != var.delta.folded_backbone_deltas.len() {
                anyhow::bail!(
                    "Chain '{}' variant {v_idx} active bit count ({active_bits}) != folded_backbone_deltas len ({})",
                    chain.accession,
                    var.delta.folded_backbone_deltas.len()
                );
            }
            let expected_var_anchors = var
                .delta
                .variant_anchor_residues
                .as_ref()
                .map_or(expected_anchors, Vec::len);
            if var.delta.variant_anchors.len() != expected_var_anchors {
                anyhow::bail!(
                    "Chain '{}' variant {v_idx} variant_anchors len ({}) != expected anchors len ({expected_var_anchors})",
                    chain.accession,
                    var.delta.variant_anchors.len()
                );
            }
        }
        Ok(())
    }

    pub fn prepare_chain_input(chain: P3dChainInput) -> anyhow::Result<PreparedP3dChain> {
        Self::prepare_chain_input_with_license(chain, None)
    }

    pub fn prepare_chain_input_with_license(
        chain: P3dChainInput,
        license_override: Option<LicenseKind>,
    ) -> anyhow::Result<PreparedP3dChain> {
        Self::validate_chain_input(&chain)?;

        let seq_hash = chain.seq_hash();
        let license = license_override.unwrap_or_else(|| chain.source.default_license_kind());
        let packed_3di = if chain.states_3di.is_empty() {
            let unknown_3di = vec![State3Di::Unknown; chain.residues.len()];
            pack_3di_5bit(&unknown_3di)
        } else {
            pack_3di_5bit(&chain.states_3di)
        };

        let (helix_pct_q, sheet_pct_q, coil_pct_q) =
            quantize_secondary_structure_pcts(chain.state0_frame.secondary_structure_pcts());

        let num_conformations = 1 + (chain.variants.len() as u64);
        let gap_runs = chain.state0_frame.gap_runs.clone();
        let termini = resolve_p3d_chain_termini(
            P3dChainTerminiInput {
                span: chain.span,
                gap_runs: &gap_runs,
                full_chain_len: 0,
                source: chain.source,
                accession: &chain.accession,
                secondary_accession: chain.secondary_accession.as_deref(),
                description: &chain.description,
            },
            global_uniprot_reference().as_deref(),
        );
        let state0 = if chain.variants.is_empty() {
            PreparedState0Payload::RawBytes(chain.state0_frame.to_bytes())
        } else {
            PreparedState0Payload::WithVariants {
                state0: chain.state0_frame,
                variants: chain.variants,
            }
        };

        Ok(PreparedP3dChain {
            common: P3dChainCommon {
                accession: chain.accession,
                secondary_accession: chain.secondary_accession,
                description: chain.description,
                tax_id: chain.tax_id,
                seq_hash,
                span: chain.span,
                full_chain_len: 0,
                seqres_full_len: 0,
                seqres_n_lead: 0,
                termini,
                resolution: chain.resolution,
                release_date: None,
                source: chain.source,
                license,
                col0_quality_q: chain.col0_quality_q,
                col1_worst_quality_q: chain.col1_worst_quality_q,
                helix_pct_q,
                sheet_pct_q,
                coil_pct_q,
                packed_3di,
                residues: chain.residues,
                bound_cofactors: chain.bound_cofactors,
                cofactor_contact_positions: chain.cofactor_contact_positions,
                ligand_contacts: Vec::new(),
                disulfide_pairs: Vec::new(),
                interchain_disulfide_positions: Vec::new(),
                gap_runs,
                assembly_meta: RawChainAssemblyMeta::EMPTY,
                assembly_entry_id: P3D_NO_ASSEMBLY_ENTRY,
                ref_segments: Vec::new(),
            },
            state0,
            num_conformations,
        })
    }

    /// Registers a shared entry-level slice of [`RawAssemblyOp`]s in the flat writer arena
    /// (`PV3DASM2`, `INV-ASM-ENTRY-3`), returning the assigned `entry_id` (or
    /// [`P3D_NO_ASSEMBLY_ENTRY`] when `ops` is empty).
    pub fn register_assembly_entry(&mut self, ops: &[RawAssemblyOp]) -> anyhow::Result<u32> {
        self.assembly_arena.push_entry(ops)
    }

    /// Re-resolves `termini` across all currently staged chains against `ref_table`
    /// (`INV-TERMINUS-PROVENANCE-1`), used when `--uniprot-ref` or SIFTS enrichment is applied
    /// prior to [`Self::compute_biological_content_digest`].
    pub fn resolve_staged_chain_termini(&mut self, ref_table: Option<&UniProtReferenceTable>) {
        for chain in &mut self.chains {
            chain.common.resolve_termini_with_ref(ref_table);
        }
    }

    pub fn add_prepared_chain(&mut self, prepared: PreparedP3dChain) -> anyhow::Result<()> {
        let input_ordinal = u32::try_from(self.chains.len())?;
        let state0 = match prepared.state0 {
            PreparedState0Payload::PreEncodedConfs(pre_confs) => {
                anyhow::ensure!(
                    !pre_confs.is_empty(),
                    "PreparedP3dChain '{}' has empty pre_encoded_confs",
                    prepared.common.accession
                );
                StagedState0Frame::PreEncodedConfs(pre_confs)
            }
            PreparedState0Payload::RawBytes(ref state0_bytes) => {
                let (spool_offset, byte_len) = self
                    .pre_sort_spool
                    .append(state0_bytes, self.spool_dir.as_deref())?;
                StagedState0Frame::PreSortSpooled {
                    spool_offset,
                    byte_len,
                }
            }
            PreparedState0Payload::WithVariants {
                state0: state0_frame,
                variants,
            } => StagedState0Frame::WithVariants {
                state0_frame,
                variants,
            },
        };

        self.chains.push(StagedP3dChain {
            input_ordinal,
            common: prepared.common,
            state0,
        });
        Ok(())
    }

    pub fn add_chain(&mut self, chain: P3dChainInput) -> anyhow::Result<()> {
        let prepared = Self::prepare_chain_input(chain)?;
        self.add_prepared_chain(prepared)
    }

    pub fn add_chain_with_release_date(
        &mut self,
        chain: P3dChainInput,
        release_date: Option<StructureReleaseDate>,
    ) -> anyhow::Result<()> {
        let prepared = Self::prepare_chain_input(chain)?.with_release_date(release_date);
        self.add_prepared_chain(prepared)
    }

    pub fn add_chain_with_assembly(
        &mut self,
        chain: P3dChainInput,
        meta: RawChainAssemblyMeta,
        mut ops: Vec<RawAssemblyOp>,
    ) -> anyhow::Result<()> {
        let input_ordinal = u32::try_from(self.chains.len())?;
        for op in &mut ops {
            if op.source_chain_id == P3D_SELF_SOURCE_CHAIN_ID {
                op.source_chain_id = input_ordinal;
            }
        }
        let entry_id = self.register_assembly_entry(&ops)?;
        let prepared = Self::prepare_chain_input(chain)?.with_assembly_entry(meta, entry_id);
        self.add_prepared_chain(prepared)
    }

    pub fn add_chain_with_license(
        &mut self,
        chain: P3dChainInput,
        license: LicenseKind,
    ) -> anyhow::Result<()> {
        let prepared = Self::prepare_chain_input_with_license(chain, Some(license))?;
        self.add_prepared_chain(prepared)
    }

    pub fn add_chain_with_termini(
        &mut self,
        chain: P3dChainInput,
        full_chain_len: u32,
        termini: SequenceTermini,
    ) -> anyhow::Result<()> {
        let prepared = Self::prepare_chain_input(chain)?
            .with_full_chain_len(full_chain_len)
            .with_termini(termini);
        self.add_prepared_chain(prepared)
    }

    pub fn add_chain_with_ligand_contacts(
        &mut self,
        chain: P3dChainInput,
        ligand_contacts: Vec<P3dLigandContactInput>,
    ) -> anyhow::Result<()> {
        let prepared = Self::prepare_chain_input(chain)?.with_ligand_contacts(ligand_contacts);
        self.add_prepared_chain(prepared)
    }

    pub fn add_chain_with_disulfides(
        &mut self,
        chain: P3dChainInput,
        disulfide_pairs: Vec<RawDisulfidePair>,
        interchain_disulfide_positions: Vec<u16>,
    ) -> anyhow::Result<()> {
        let prepared = Self::prepare_chain_input(chain)?
            .with_disulfides(disulfide_pairs, interchain_disulfide_positions);
        self.add_prepared_chain(prepared)
    }

    /// Normalizes a staged chain's per-ligand contact list into strictly ascending unique
    /// `CofactorCode` order with sanitized `RawLigandChemistryDesc`, strictly ascending unique
    /// 0-based `ModelAtomIdx0` contact positions (`< span_len`), and strictly ascending unique
    /// `direct_metal_contact_positions` guaranteed to be a subset of `contact_positions`
    /// (`INV-COF2-ALIGN-1`, `INV-COF2-COORD-FRAME-3`, `INV-COF2-DIRECT-METAL-1`).
    fn normalize_chain_ligand_contacts(chain: &StagedP3dChain) -> Vec<P3dLigandContactInput> {
        let span_len = chain.span.len_u16();
        if !chain.ligand_contacts.is_empty() {
            let mut entries = chain.ligand_contacts.clone();
            entries.sort_unstable_by_key(|e| e.code);
            let mut collapsed: Vec<P3dLigandContactInput> = Vec::with_capacity(entries.len());
            let mut start = 0usize;
            while start < entries.len() {
                let code = entries[start].code;
                let mut end = start + 1;
                while end < entries.len() && entries[end].code == code {
                    end += 1;
                }
                let best_idx = (start..end)
                    .max_by_key(|&i| entries[i].collapse_rank_key())
                    .unwrap_or(start);
                let mut best = entries[best_idx].clone();
                best.chemistry = best.chemistry.sanitized();
                best.contact_positions.retain(|&p| p < span_len);
                best.contact_positions.sort_unstable();
                best.contact_positions.dedup();
                best.direct_metal_contact_positions
                    .retain(|p| best.contact_positions.binary_search(p).is_ok());
                best.direct_metal_contact_positions.sort_unstable();
                best.direct_metal_contact_positions.dedup();
                collapsed.push(best);
                start = end;
            }
            return collapsed;
        }
        if chain.bound_cofactors.is_empty() {
            return Vec::new();
        }
        let mut dedup_codes = chain.bound_cofactors.clone();
        dedup_codes.sort_unstable();
        dedup_codes.dedup();
        let mut dedup_pos = chain.cofactor_contact_positions.clone();
        dedup_pos.retain(|&p| p < span_len);
        dedup_pos.sort_unstable();
        dedup_pos.dedup();
        dedup_codes
            .into_iter()
            .map(|code| P3dLigandContactInput {
                code,
                chemistry: RawLigandChemistryDesc::UNKNOWN,
                contact_positions: dedup_pos.clone(),
                direct_metal_contact_positions: Vec::new(),
            })
            .collect()
    }

    fn build_cofactor_sub_arena(chains: &[StagedP3dChain]) -> anyhow::Result<Option<Vec<u8>>> {
        let has_any = chains
            .iter()
            .any(|c| !c.ligand_contacts.is_empty() || !c.bound_cofactors.is_empty());
        if !has_any {
            return Ok(None);
        }

        let mut cofactor_map: BTreeMap<CofactorCode, RoaringBitmap> = BTreeMap::new();
        let mut contact_chain_ids: Vec<u32> = Vec::new();
        let mut chain_cofactor_offsets: Vec<u32> = vec![0];
        let mut ligand_pos_offsets: Vec<u32> = vec![0];
        let mut direct_metal_pos_offsets: Vec<u32> = vec![0];
        let mut chain_cofactor_codes_temp: Vec<CofactorCode> = Vec::new();
        let mut ligand_chemistry_descs: Vec<RawLigandChemistryDesc> = Vec::new();
        let mut ligand_contact_positions: Vec<u16> = Vec::new();
        let mut direct_metal_contact_positions: Vec<u16> = Vec::new();

        for (c_idx, chain) in chains.iter().enumerate() {
            let normalized = Self::normalize_chain_ligand_contacts(chain);
            if normalized.is_empty() {
                continue;
            }
            let c_u32 = u32::try_from(c_idx)?;
            contact_chain_ids.push(c_u32);
            for entry in normalized {
                cofactor_map.entry(entry.code).or_default().insert(c_u32);
                chain_cofactor_codes_temp.push(entry.code);
                ligand_chemistry_descs.push(entry.chemistry);
                ligand_contact_positions.extend_from_slice(&entry.contact_positions);
                ligand_pos_offsets.push(u32::try_from(ligand_contact_positions.len())?);
                direct_metal_contact_positions
                    .extend_from_slice(&entry.direct_metal_contact_positions);
                direct_metal_pos_offsets.push(u32::try_from(direct_metal_contact_positions.len())?);
            }
            chain_cofactor_offsets.push(u32::try_from(chain_cofactor_codes_temp.len())?);
        }

        if cofactor_map.is_empty() || contact_chain_ids.is_empty() {
            return Ok(None);
        }

        let cofactor_codes: Vec<CofactorCode> = cofactor_map.keys().copied().collect();
        anyhow::ensure!(
            cofactor_codes.len() <= usize::from(u16::MAX) + 1,
            "PV3DCOF2 cofactor dictionary size ({}) exceeds u16 index limit (65536)",
            cofactor_codes.len()
        );
        let mut chain_cofactor_ids: Vec<u16> = Vec::with_capacity(chain_cofactor_codes_temp.len());
        for code in &chain_cofactor_codes_temp {
            let idx = cofactor_codes
                .binary_search(code)
                .map_err(|_| anyhow::anyhow!("Missing CofactorCode in sorted dictionary"))?;
            chain_cofactor_ids.push(u16::try_from(idx)?);
        }

        let mut cofactor_bitmap_offsets: Vec<u32> = Vec::with_capacity(cofactor_codes.len() + 1);
        cofactor_bitmap_offsets.push(0);
        let mut bitmap_arena: Vec<u8> = Vec::new();
        for bm in cofactor_map.values() {
            bm.serialize_into(&mut bitmap_arena)?;
            cofactor_bitmap_offsets.push(u32::try_from(bitmap_arena.len())?);
        }

        let mut hdr = RawCofactorSubArenaHeader {
            magic: PV3D_COFACTOR_MAGIC,
            num_cofactors: u32::try_from(cofactor_codes.len())?,
            num_contact_chains: u32::try_from(contact_chain_ids.len())?,
            total_chain_cofactors: u32::try_from(chain_cofactor_ids.len())?,
            total_contact_positions: u32::try_from(ligand_contact_positions.len())?,
            bitmap_arena_byte_len: u32::try_from(bitmap_arena.len())?,
            flags: 0,
            padded_byte_len: 0,
            total_direct_metal_positions: u32::try_from(direct_metal_contact_positions.len())?,
            reserved_u32: 0,
            reserved: [0; 2],
        };
        let layout = expected_cofactor_sub_arena_layout(&hdr)
            .ok_or_else(|| anyhow::anyhow!("PV3DCOF2 sub-arena byte length overflow"))?;
        hdr.padded_byte_len = u64::try_from(layout.padded_byte_len)?;

        let mut buf = vec![0u8; layout.padded_byte_len];
        buf[..core::mem::size_of::<RawCofactorSubArenaHeader>()]
            .copy_from_slice(bytemuck::bytes_of(&hdr));
        buf[layout.codes.0..layout.codes.1].copy_from_slice(bytemuck::cast_slice(&cofactor_codes));
        buf[layout.chemistry_descs.0..layout.chemistry_descs.1]
            .copy_from_slice(bytemuck::cast_slice(&ligand_chemistry_descs));
        buf[layout.bitmap_offsets.0..layout.bitmap_offsets.1]
            .copy_from_slice(bytemuck::cast_slice(&cofactor_bitmap_offsets));
        buf[layout.contact_chain_ids.0..layout.contact_chain_ids.1]
            .copy_from_slice(bytemuck::cast_slice(&contact_chain_ids));
        buf[layout.chain_cofactor_offsets.0..layout.chain_cofactor_offsets.1]
            .copy_from_slice(bytemuck::cast_slice(&chain_cofactor_offsets));
        buf[layout.ligand_pos_offsets.0..layout.ligand_pos_offsets.1]
            .copy_from_slice(bytemuck::cast_slice(&ligand_pos_offsets));
        buf[layout.chain_cofactor_ids.0..layout.chain_cofactor_ids.1]
            .copy_from_slice(bytemuck::cast_slice(&chain_cofactor_ids));
        buf[layout.ligand_contact_positions.0..layout.ligand_contact_positions.1]
            .copy_from_slice(bytemuck::cast_slice(&ligand_contact_positions));
        buf[layout.direct_metal_pos_offsets.0..layout.direct_metal_pos_offsets.1]
            .copy_from_slice(bytemuck::cast_slice(&direct_metal_pos_offsets));
        buf[layout.direct_metal_contact_positions.0..layout.direct_metal_contact_positions.1]
            .copy_from_slice(bytemuck::cast_slice(&direct_metal_contact_positions));
        buf[layout.bitmap_arena.0..layout.bitmap_arena.1].copy_from_slice(&bitmap_arena);
        Ok(Some(buf))
    }

    fn build_gap_sub_arena(chains: &[StagedP3dChain]) -> anyhow::Result<Option<Vec<u8>>> {
        let mut gap_chain_ids: Vec<u32> = Vec::new();
        let mut gap_run_offsets: Vec<u32> = vec![0];
        let mut gap_runs_flat: Vec<PolymerGapRun> = Vec::new();

        for (c_idx, chain) in chains.iter().enumerate() {
            if chain.gap_runs.is_empty() {
                continue;
            }
            let max_atom = usize::from(chain.span.len_u16());
            let coalesced =
                pvault_core::types::canonicalize_polymer_gap_runs(&chain.gap_runs, max_atom);
            if coalesced.is_empty() {
                continue;
            }
            gap_chain_ids.push(u32::try_from(c_idx)?);
            gap_runs_flat.extend_from_slice(&coalesced);
            gap_run_offsets.push(u32::try_from(gap_runs_flat.len())?);
        }

        if gap_chain_ids.is_empty() {
            return Ok(None);
        }

        let mut hdr = RawPolymerGapSubArenaHeader {
            magic: PV3D_GAP_MAGIC,
            num_gapped_chains: u32::try_from(gap_chain_ids.len())?,
            total_gap_runs: u32::try_from(gap_runs_flat.len())?,
            flags: 0,
            reserved_u32: 0,
            padded_byte_len: 0,
            reserved: [0; 4],
        };
        let layout = expected_polymer_gap_sub_arena_layout(&hdr)
            .ok_or_else(|| anyhow::anyhow!("PV3DGAP1 sub-arena layout overflow"))?;
        hdr.padded_byte_len = u64::try_from(layout.padded_byte_len)?;

        let mut buf = vec![0u8; layout.padded_byte_len];
        buf[..core::mem::size_of::<RawPolymerGapSubArenaHeader>()]
            .copy_from_slice(bytemuck::bytes_of(&hdr));
        buf[layout.chain_ids.0..layout.chain_ids.1]
            .copy_from_slice(bytemuck::cast_slice(&gap_chain_ids));
        buf[layout.run_offsets.0..layout.run_offsets.1]
            .copy_from_slice(bytemuck::cast_slice(&gap_run_offsets));
        buf[layout.gap_runs.0..layout.gap_runs.1]
            .copy_from_slice(bytemuck::cast_slice(&gap_runs_flat));
        Ok(Some(buf))
    }

    fn build_disulfide_sub_arena(chains: &[StagedP3dChain]) -> anyhow::Result<Option<Vec<u8>>> {
        let mut chain_ids: Vec<u32> = Vec::new();
        let mut intra_pair_offsets: Vec<u32> = vec![0];
        let mut inter_pos_offsets: Vec<u32> = vec![0];
        let mut intra_pairs_flat: Vec<RawDisulfidePair> = Vec::new();
        let mut inter_positions_flat: Vec<u16> = Vec::new();

        for (c_idx, chain) in chains.iter().enumerate() {
            if chain.disulfide_pairs.is_empty() && chain.interchain_disulfide_positions.is_empty() {
                continue;
            }
            let span_len = chain.span.len_u16();
            let mut intra: Vec<RawDisulfidePair> = chain
                .disulfide_pairs
                .iter()
                .filter_map(|p| RawDisulfidePair::try_new(p.res_i, p.res_j))
                .filter(|p| p.res_j < span_len)
                .collect();
            intra.sort_unstable();
            intra.dedup();

            let mut inter: Vec<u16> = chain
                .interchain_disulfide_positions
                .iter()
                .copied()
                .filter(|&pos| pos < span_len)
                .collect();
            inter.sort_unstable();
            inter.dedup();

            if intra.is_empty() && inter.is_empty() {
                continue;
            }
            chain_ids.push(u32::try_from(c_idx)?);
            intra_pairs_flat.extend_from_slice(&intra);
            inter_positions_flat.extend_from_slice(&inter);
            intra_pair_offsets.push(u32::try_from(intra_pairs_flat.len())?);
            inter_pos_offsets.push(u32::try_from(inter_positions_flat.len())?);
        }

        if chain_ids.is_empty() {
            return Ok(None);
        }

        let mut hdr = RawDisulfideSubArenaHeader {
            magic: PV3D_DISULFIDE_MAGIC,
            num_disulfide_chains: u32::try_from(chain_ids.len())?,
            total_intra_pairs: u32::try_from(intra_pairs_flat.len())?,
            total_inter_positions: u32::try_from(inter_positions_flat.len())?,
            flags: 0,
            padded_byte_len: 0,
            reserved: [0; 4],
        };
        let layout = expected_disulfide_sub_arena_layout(&hdr)
            .ok_or_else(|| anyhow::anyhow!("PV3DSSB1 sub-arena layout overflow"))?;
        hdr.padded_byte_len = u64::try_from(layout.padded_byte_len)?;

        let mut buf = vec![0u8; layout.padded_byte_len];
        buf[..core::mem::size_of::<RawDisulfideSubArenaHeader>()]
            .copy_from_slice(bytemuck::bytes_of(&hdr));
        buf[layout.chain_ids.0..layout.chain_ids.1]
            .copy_from_slice(bytemuck::cast_slice(&chain_ids));
        buf[layout.intra_pair_offsets.0..layout.intra_pair_offsets.1]
            .copy_from_slice(bytemuck::cast_slice(&intra_pair_offsets));
        buf[layout.inter_pos_offsets.0..layout.inter_pos_offsets.1]
            .copy_from_slice(bytemuck::cast_slice(&inter_pos_offsets));
        buf[layout.intra_pairs.0..layout.intra_pairs.1]
            .copy_from_slice(bytemuck::cast_slice(&intra_pairs_flat));
        buf[layout.inter_positions.0..layout.inter_positions.1]
            .copy_from_slice(bytemuck::cast_slice(&inter_positions_flat));
        Ok(Some(buf))
    }

    fn remap_and_validate_entry_ops(
        old_eid: u32,
        chain_accession: &str,
        final_idx: usize,
        src_ops: &[RawAssemblyOp],
        input_to_final: &[u32],
        out_ops: &mut Vec<RawAssemblyOp>,
    ) -> anyhow::Result<()> {
        let num_chains = input_to_final.len();
        let num_chains_u32 = u32::try_from(num_chains)?;
        anyhow::ensure!(
            !src_ops.is_empty() && src_ops.len() <= MAX_ASSEMBLY1_OPS_PER_ENTRY,
            "Assembly entry {old_eid} ops len ({}) outside 1..={MAX_ASSEMBLY1_OPS_PER_ENTRY}",
            src_ops.len()
        );
        for &raw_op in src_ops {
            let remapped_src = input_to_final
                .get(raw_op.source_chain_id as usize)
                .copied()
                .filter(|&id| id < num_chains_u32)
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "Assembly entry {old_eid} (chain {final_idx} '{chain_accession}') RawAssemblyOp source_chain_id ({}) out of bounds for {num_chains} chains",
                        raw_op.source_chain_id
                    )
                })?;
            let mut op = raw_op;
            op.source_chain_id = remapped_src;
            anyhow::ensure!(
                op.is_valid_for_chain_count(num_chains_u32),
                "Assembly entry {old_eid} (chain {final_idx} '{chain_accession}') has invalid RawAssemblyOp (non-proper SE(3), non-finite, or bad flags/reserved)"
            );
            out_ops.push(op);
        }
        Ok(())
    }

    fn build_assembly_sub_arena(
        chains: &[StagedP3dChain],
        assembly_arena: &FlatAssemblyEntryArena,
    ) -> anyhow::Result<Option<Vec<u8>>> {
        let has_any = chains.iter().any(|c| {
            c.assembly_meta != RawChainAssemblyMeta::EMPTY
                || c.assembly_entry_id != P3D_NO_ASSEMBLY_ENTRY
        });
        if !has_any {
            return Ok(None);
        }

        let num_chains = chains.len();
        let num_chains_u32 = u32::try_from(num_chains)?;
        let mut input_to_final = vec![u32::MAX; num_chains];
        for (final_idx, chain) in chains.iter().enumerate() {
            let orig = chain.input_ordinal as usize;
            anyhow::ensure!(
                orig < num_chains && input_to_final[orig] == u32::MAX,
                "Invalid duplicate/out-of-range input_ordinal {orig} in StructureVaultWriter"
            );
            input_to_final[orig] = u32::try_from(final_idx)?;
        }

        let mut old_to_new_entry = vec![P3D_NO_ASSEMBLY_ENTRY; assembly_arena.entry_count()];
        let mut chain_meta: Vec<RawChainAssemblyMeta> = Vec::with_capacity(num_chains);
        let mut chain_to_entry: Vec<u32> = Vec::with_capacity(num_chains);
        let mut entry_op_offsets: Vec<u32> = vec![0];
        let mut ops: Vec<RawAssemblyOp> = Vec::new();

        for (final_idx, chain) in chains.iter().enumerate() {
            anyhow::ensure!(
                chain.assembly_meta.is_valid(),
                "Chain {final_idx} ('{}') has invalid RawChainAssemblyMeta flags/reserved bytes",
                chain.accession
            );
            chain_meta.push(chain.assembly_meta);
            let old_eid = chain.assembly_entry_id;
            if old_eid == P3D_NO_ASSEMBLY_ENTRY {
                chain_to_entry.push(P3D_NO_ASSEMBLY_ENTRY);
                continue;
            }
            let Some(&mapped_eid) = old_to_new_entry.get(old_eid as usize) else {
                anyhow::bail!(
                    "Chain {final_idx} ('{}') assembly_entry_id ({old_eid}) out of bounds for {} registered entries",
                    chain.accession,
                    old_to_new_entry.len()
                );
            };
            let new_eid = if mapped_eid == P3D_NO_ASSEMBLY_ENTRY {
                let src_ops = assembly_arena.ops_for_entry(old_eid).ok_or_else(|| {
                    anyhow::anyhow!("Missing ops slice for assembly entry {old_eid}")
                })?;
                Self::remap_and_validate_entry_ops(
                    old_eid,
                    &chain.accession,
                    final_idx,
                    src_ops,
                    &input_to_final,
                    &mut ops,
                )?;
                let assigned = u32::try_from(entry_op_offsets.len() - 1)?;
                entry_op_offsets.push(u32::try_from(ops.len())?);
                old_to_new_entry[old_eid as usize] = assigned;
                assigned
            } else {
                mapped_eid
            };
            chain_to_entry.push(new_eid);
        }

        let num_entries = entry_op_offsets.len() - 1;
        let layout = expected_assembly_sub_arena_layout(num_chains, num_entries, ops.len())
            .ok_or_else(|| anyhow::anyhow!("PV3DASM2 sub-arena layout overflow"))?;
        let hdr = RawAssemblyOpSubArenaHeader {
            magic: PV3D_ASSEMBLY_MAGIC,
            num_chains: num_chains_u32,
            num_entries: u32::try_from(num_entries)?,
            total_ops: u32::try_from(ops.len())?,
            flags: 0,
            padded_byte_len: layout.padded_byte_len as u64,
            reserved: [0; 4],
        };
        let mut buf = vec![0u8; layout.padded_byte_len];
        buf[..core::mem::size_of::<RawAssemblyOpSubArenaHeader>()]
            .copy_from_slice(bytemuck::bytes_of(&hdr));
        buf[layout.meta_start..layout.meta_end].copy_from_slice(bytemuck::cast_slice(&chain_meta));
        buf[layout.chain_to_entry_start..layout.chain_to_entry_end]
            .copy_from_slice(bytemuck::cast_slice(&chain_to_entry));
        buf[layout.offsets_start..layout.offsets_end]
            .copy_from_slice(bytemuck::cast_slice(&entry_op_offsets));
        buf[layout.ops_start..layout.ops_end].copy_from_slice(bytemuck::cast_slice(&ops));
        Ok(Some(buf))
    }

    fn build_ref_seq_sub_arena(chains: &[StagedP3dChain]) -> anyhow::Result<Option<Vec<u8>>> {
        let mut ref_chain_ids: Vec<u32> = Vec::new();
        let mut ref_seg_offsets: Vec<u32> = vec![0];
        let mut segments_flat: Vec<RawRefSeqSegment> = Vec::new();
        let mut acc_index: Vec<RawRefAccessionEntry> = Vec::new();

        for (c_idx, chain) in chains.iter().enumerate() {
            if chain.ref_segments.is_empty() {
                continue;
            }
            let max_atom = usize::from(chain.span.len_u16());
            let canon_gaps =
                pvault_core::types::canonicalize_polymer_gap_runs(&chain.gap_runs, max_atom);
            let mut segs = chain.ref_segments.clone();
            for seg in &segs {
                anyhow::ensure!(
                    (seg.flags & !REF_SEG_FLAG_ALL_KNOWN) == 0 && seg.reserved == [0; 7],
                    "Chain {c_idx} ('{}') has unknown PV3DREF1 segment flags or non-zero reserved bytes",
                    chain.accession
                );
            }
            if !segs.iter().any(RawRefSeqSegment::is_primary_accession) {
                elect_primary_ref_accession_flags(&mut segs);
            }
            anyhow::ensure!(
                validate_chain_ref_segments_bijection(&segs, max_atom, canon_gaps.as_ref()),
                "Chain {c_idx} ('{}') failed PV3DREF1 segment bijection validation for span_len {max_atom}",
                chain.accession
            );
            let c_u32 = u32::try_from(c_idx)?;
            ref_chain_ids.push(c_u32);
            for (i, seg) in segs.iter().enumerate() {
                if !segs[..i]
                    .iter()
                    .any(|prev| prev.ref_accession == seg.ref_accession)
                {
                    acc_index.push(RawRefAccessionEntry {
                        ref_accession: seg.ref_accession,
                        chain_id: c_u32,
                        reserved: 0,
                    });
                }
            }
            segments_flat.extend_from_slice(&segs);
            ref_seg_offsets.push(u32::try_from(segments_flat.len())?);
        }

        if ref_chain_ids.is_empty() {
            return Ok(None);
        }

        acc_index.sort_unstable();
        acc_index.dedup();

        let layout = expected_ref_seq_sub_arena_layout(
            ref_chain_ids.len(),
            segments_flat.len(),
            acc_index.len(),
        )
        .ok_or_else(|| anyhow::anyhow!("PV3DREF1 sub-arena layout overflow"))?;
        let hdr = RawRefSeqSegmentSubArenaHeader {
            magic: PV3D_REF_SEG_MAGIC,
            num_chains: u32::try_from(chains.len())?,
            num_ref_chains: u32::try_from(ref_chain_ids.len())?,
            total_segments: u32::try_from(segments_flat.len())?,
            num_acc_entries: u32::try_from(acc_index.len())?,
            padded_byte_len: layout.padded_byte_len as u64,
            flags: 0,
            reserved: [0; 7],
        };

        let mut buf = vec![0u8; layout.padded_byte_len];
        buf[..core::mem::size_of::<RawRefSeqSegmentSubArenaHeader>()]
            .copy_from_slice(bytemuck::bytes_of(&hdr));
        buf[layout.chain_ids_start..layout.chain_ids_end]
            .copy_from_slice(bytemuck::cast_slice(&ref_chain_ids));
        buf[layout.offsets_start..layout.offsets_end]
            .copy_from_slice(bytemuck::cast_slice(&ref_seg_offsets));
        buf[layout.segments_start..layout.segments_end]
            .copy_from_slice(bytemuck::cast_slice(&segments_flat));
        buf[layout.acc_index_start..layout.acc_index_end]
            .copy_from_slice(bytemuck::cast_slice(&acc_index));
        Ok(Some(buf))
    }

    fn init_soa_3d_arena(
        num_chains: usize,
        cofactor_sub_arena: Option<&[u8]>,
        gap_sub_arena: Option<&[u8]>,
        assembly_sub_arena: Option<&[u8]>,
        ref_seq_sub_arena: Option<&[u8]>,
        disulfide_sub_arena: Option<&[u8]>,
    ) -> anyhow::Result<Soa3dArenaBuilder> {
        let cof_len = cofactor_sub_arena.map_or(0, <[u8]>::len);
        let gap_len = gap_sub_arena.map_or(0, <[u8]>::len);
        let asm_len = assembly_sub_arena.map_or(0, <[u8]>::len);
        let ref_len = ref_seq_sub_arena.map_or(0, <[u8]>::len);
        let ssb_len = disulfide_sub_arena.map_or(0, <[u8]>::len);
        let (soa_hdr, total_soa_u64) = RawSoaStructure3dHeader::build_checked(
            num_chains as u64,
            cof_len as u64,
            gap_len as u64,
            asm_len as u64,
            ref_len as u64,
            ssb_len as u64,
        )
        .ok_or_else(|| anyhow::anyhow!("PV3DSOA4 Section 4 offset arithmetic overflow"))?;
        let total_soa_len = usize::try_from(total_soa_u64)?;
        let base_off = core::mem::size_of::<RawSoaStructure3dHeader>();
        let mut buf = vec![0u8; total_soa_len];
        buf[..base_off].copy_from_slice(bytemuck::bytes_of(&soa_hdr));
        if let Some(cof_bytes) = cofactor_sub_arena {
            let start = usize::try_from(soa_hdr.cofactor_arena_offset)?;
            buf[start..start + cof_len].copy_from_slice(cof_bytes);
        }
        if let Some(gap_bytes) = gap_sub_arena {
            let start = usize::try_from(soa_hdr.gap_arena_offset)?;
            buf[start..start + gap_len].copy_from_slice(gap_bytes);
        }
        if let Some(asm_bytes) = assembly_sub_arena {
            let start = usize::try_from(soa_hdr.assembly_arena_offset)?;
            buf[start..start + asm_len].copy_from_slice(asm_bytes);
        }
        if let Some(ref_bytes) = ref_seq_sub_arena {
            let start = usize::try_from(soa_hdr.ref_arena_offset)?;
            buf[start..start + ref_len].copy_from_slice(ref_bytes);
        }
        if let Some(ssb_bytes) = disulfide_sub_arena {
            let start = usize::try_from(soa_hdr.disulfide_arena_offset)?;
            buf[start..start + ssb_len].copy_from_slice(ssb_bytes);
        }
        let u8_base = usize::try_from(soa_hdr.u8_cols_offset)?;
        let u8_stride = aligned_p3d_u8_col_byte_len(num_chains);
        let mut u8_col_offsets = [0usize; Structure3dColumnId::BASE_U8_COL_COUNT];
        for (i, dst) in u8_col_offsets.iter_mut().enumerate() {
            *dst = u8_base
                .checked_add(
                    i.checked_mul(u8_stride)
                        .ok_or_else(|| anyhow::anyhow!("PV3DSOA4 u8 column stride overflow"))?,
                )
                .ok_or_else(|| anyhow::anyhow!("PV3DSOA4 u8 column offset overflow"))?;
        }
        Ok(Soa3dArenaBuilder {
            buf,
            u8_col_offsets,
            resolution_offset: usize::try_from(soa_hdr.resolution_offset)?,
            conf_count_offset: usize::try_from(soa_hdr.conf_count_offset)?,
            release_date_offset: usize::try_from(soa_hdr.release_date_offset)?,
            license_col_offset: usize::try_from(soa_hdr.license_col_offset)?,
            stats_acc: P3dColumnStatsAccumulator::new_boxed(),
        })
    }

    fn finalize_state3di_arena(
        num_chains: usize,
        cp_aligned_len: usize,
        state3di_checkpoints: &[u64],
        state3di_data: &[u8],
    ) -> Vec<u8> {
        let mut state3di_arena = if num_chains == 0 {
            Vec::new()
        } else {
            let mut buf = Vec::with_capacity(cp_aligned_len + state3di_data.len() + 64);
            buf.extend_from_slice(bytemuck::cast_slice(state3di_checkpoints));
            buf.resize(cp_aligned_len, 0);
            buf.extend_from_slice(state3di_data);
            buf
        };
        let aligned_3di_len = align_up(state3di_arena.len(), CACHE_LINE_ALIGN);
        state3di_arena.resize(aligned_3di_len, 0);
        state3di_arena
    }

    fn assemble_p3d_sections(
        &mut self,
        tables: &FrozenStaticCdfTables,
    ) -> anyhow::Result<AssembledP3dSections> {
        let num_chains = self.chains.len();
        let total_residues: u64 = self
            .chains
            .iter()
            .map(|c| u64::from(c.span.len_u16()))
            .sum();
        let mut raw_chains = Vec::with_capacity(num_chains);
        let mut raw_confs = Vec::with_capacity(num_chains);

        let num_cps = num_chains.div_ceil(STATE3DI_CHECKPOINT_STRIDE);
        let cp_aligned_len = (num_cps * core::mem::size_of::<u64>() + 63) & !63;
        let mut state3di_checkpoints = Vec::with_capacity(num_cps);
        let mut state3di_data = Vec::with_capacity(num_chains * 128);

        let cofactor_sub_arena = Self::build_cofactor_sub_arena(&self.chains)?;
        let gap_sub_arena = Self::build_gap_sub_arena(&self.chains)?;
        let assembly_sub_arena =
            Self::build_assembly_sub_arena(&self.chains, &self.assembly_arena)?;
        let ref_seq_sub_arena = Self::build_ref_seq_sub_arena(&self.chains)?;
        let disulfide_sub_arena = Self::build_disulfide_sub_arena(&self.chains)?;
        let mut soa_builder = Self::init_soa_3d_arena(
            num_chains,
            cofactor_sub_arena.as_deref(),
            gap_sub_arena.as_deref(),
            assembly_sub_arena.as_deref(),
            ref_seq_sub_arena.as_deref(),
            disulfide_sub_arena.as_deref(),
        )?;

        self.pre_sort_spool.flush_for_random_read()?;
        let mut direct_splice_cursor = self.prepare_direct_pack_splice()?;
        let spool_dir = self.spool_dir.as_deref();
        let mut pre_sort_scratch = Vec::new();

        let mut syncmer_3di_sink = SyncmerIndexSink::new();
        let mut syncmer_buckets_scratch = Vec::new();
        let mut conf_ctx = ConformationAppendCtx {
            cold_pack: &mut self.cold_pack,
            pre_sort_spool: &self.pre_sort_spool,
            pre_sort_scratch: &mut pre_sort_scratch,
            spool_dir,
            tables,
            direct_splice_cursor: &mut direct_splice_cursor,
            raw_confs: &mut raw_confs,
        };

        for (chain_idx, chain) in self.chains.iter().enumerate() {
            let chain_ord = u32::try_from(chain_idx)?;
            let first_conf_id = u32::try_from(conf_ctx.raw_confs.len())?;

            if chain_idx % STATE3DI_CHECKPOINT_STRIDE == 0 {
                state3di_checkpoints.push(state3di_data.len() as u64);
            }
            state3di_data.extend_from_slice(&chain.packed_3di);

            extract_open_syncmers_packed_3di_5bit(
                &chain.packed_3di,
                chain.span.len_u16(),
                &mut syncmer_buckets_scratch,
            );
            syncmer_3di_sink.append_cluster(
                chain_ord,
                chain.span.len_u16(),
                &syncmer_buckets_scratch,
                spool_dir,
            )?;

            let res_hundredths = chain
                .resolution
                .map_or(0u16, ExperimentalResolution::hundredths);
            let conf_count = conf_ctx.append_chain(chain_ord, first_conf_id, chain)?;

            raw_chains.push(RawP3dChainEntry {
                seq_hash64: chain.seq_hash.get(),
                first_conf_id,
                span_start: chain.span.start().get(),
                span_len: chain.span.len_u16(),
            });

            soa_builder.write_chain_row(chain_idx, chain, res_hundredths, conf_count);
        }

        if let (Some(cursor), Some(spec)) = (direct_splice_cursor, self.direct_pack_splice.as_ref())
        {
            anyhow::ensure!(
                cursor == 64 + spec.payload_bytes,
                "Direct pack splice payload length mismatch: cursor={} vs expected={}",
                cursor - 64,
                spec.payload_bytes
            );
        }
        self.pre_sort_spool = PreSortState0Spool::Empty;

        let soa_3d_arena = soa_builder.finish();
        syncmer_3di_sink.finalize_section(spool_dir)?;
        let state3di_arena = Self::finalize_state3di_arena(
            num_chains,
            cp_aligned_len,
            &state3di_checkpoints,
            &state3di_data,
        );

        Ok(AssembledP3dSections {
            raw_chains,
            raw_confs,
            state3di_arena,
            soa_3d_arena,
            syncmer_3di_sink,
            total_residues,
        })
    }

    fn prepare_direct_pack_splice(&mut self) -> anyhow::Result<Option<u64>> {
        let can_direct_splice = self.direct_pack_splice.is_some()
            && self.chains.iter().enumerate().all(|(idx, c)| {
                (c.input_ordinal as usize) == idx
                    && matches!(c.state0, StagedState0Frame::PreEncodedConfs(_))
            });
        if can_direct_splice && let Some(ref spec) = self.direct_pack_splice {
            self.cold_pack.splice_existing_pack_payload(
                &spec.src_pack_path,
                spec.payload_bytes,
                spec.payload_crc32c,
                self.spool_dir.as_deref(),
            )?;
            return Ok(Some(64u64));
        }
        Ok(None)
    }
}

struct StagedCompanionP1d {
    header: RawHeader,
    tmp_p1d: PathBuf,
    final_p1d: PathBuf,
    tmp_pvpack: PathBuf,
    final_pvpack: PathBuf,
    guard_p1d: StagingTargetGuard,
    guard_pvpack: StagingTargetGuard,
}

impl StagedCompanionP1d {
    fn commit(self) -> anyhow::Result<()> {
        if self.tmp_pvpack.exists() {
            fs::rename(&self.tmp_pvpack, &self.final_pvpack)?;
        }
        fs::rename(&self.tmp_p1d, &self.final_p1d)?;
        self.guard_pvpack.disarm();
        self.guard_p1d.disarm();
        Ok(())
    }
}

struct P3dAtomicWritePlan<'a> {
    sidecar_hdr: &'a SidecarHeader,
    header: &'a RawP3dHeader,
    prov_block: &'a RawProvenanceBlock,
    pinned_sections: &'a [(P3dSectionKind, SectionPayload<'a>); 5],
    index_total_bytes: u64,
    total_residues: u64,
}

impl StructureVaultWriter {
    fn stage_companion_p1d(&mut self, target_path: &Path) -> anyhow::Result<StagedCompanionP1d> {
        let final_p1d = p3d_p1d_companion_path(target_path);
        let final_pvpack = crate::format::pvpack_companion_path(&final_p1d);
        let tmp_p1d = staging_path(&final_p1d);
        let tmp_pvpack = crate::format::pvpack_companion_path(&tmp_p1d);
        let guard_p1d = StagingTargetGuard::new_file(tmp_p1d.clone());
        let guard_pvpack = StagingTargetGuard::new_file(tmp_pvpack.clone());

        let mut p1d_writer = VaultWriter::new(TopologyMode::Monolithic)
            .with_entity_kind(VaultEntityKind::DomainSlice)
            .with_header_codec(self.header_codec)
            .with_per_seq_explicit_family_names(true)
            .with_dedup_identical_singleton_syncmers(true);
        if let Some(ref dir) = self.spool_dir {
            p1d_writer = p1d_writer.with_spool_dir(dir.clone());
        }
        if let Some(ref prov) = self.provenance {
            p1d_writer = p1d_writer.with_provenance(prov.clone());
        }
        for (chain_idx, chain) in self.chains.iter_mut().enumerate() {
            let seq_len = chain.span.len_u16();
            let residues = std::mem::take(&mut chain.residues);
            if residues.len() != usize::from(seq_len) {
                anyhow::bail!(
                    "Staged residues len ({}) != span len ({seq_len}) for chain {chain_idx}",
                    residues.len()
                );
            }
            let (bio, ovf) = RawSeqBiophys::from_polypeptide_with_overflow(
                pvault_core::types::PolypeptideSlice::with_termini(&residues, chain.termini),
            );
            let family_accession = chain.secondary_accession.clone().unwrap_or_default();
            let mut member = IngestMember::centroid(
                chain.accession.clone(),
                chain.description.clone(),
                chain.tax_id,
                seq_len,
            )
            .with_termini(chain.termini);
            member.pre_biophys = Some(bio);
            member.pre_biophys_overflow = ovf;
            p1d_writer.add_cluster(IngestCluster {
                family_accession,
                family_id_name: String::new(),
                centroid: residues,
                col_entropy_bins: Vec::new(),
                members: vec![member],
            })?;
        }
        let header = p1d_writer.finish_returning_header(&tmp_p1d)?;
        Ok(StagedCompanionP1d {
            header,
            tmp_p1d,
            final_p1d,
            tmp_pvpack,
            final_pvpack,
            guard_p1d,
            guard_pvpack,
        })
    }

    fn write_p3d_atomic(
        target_path: &Path,
        staged_p1d: StagedCompanionP1d,
        plan: &P3dAtomicWritePlan<'_>,
        cold_pack: &mut ColdPackSink,
    ) -> anyhow::Result<()> {
        let header_size = core::mem::size_of::<RawP3dHeader>();
        let total_file_bytes =
            plan.index_total_bytes + (core::mem::size_of::<RawP3dFooter>() as u64);
        let header_crc = plan.header.descriptor(P3dSectionKind::Header).crc32c;

        let tmp_path = staging_path(target_path);
        let guard = StagingTargetGuard::new_file(tmp_path.clone());
        {
            let file = File::create(&tmp_path)?;
            preallocate_file(&file, total_file_bytes);
            let mut writer = BufWriter::with_capacity(512 * 1024, file);

            writer.write_all(bytemuck::bytes_of(plan.sidecar_hdr))?;
            writer.write_all(bytemuck::bytes_of(plan.header))?;
            write_zero_padding(
                &mut writer,
                PROVENANCE_BLOCK_OFFSET - (P3D_HEADER_OFFSET + header_size),
            )?;
            writer.write_all(bytemuck::bytes_of(plan.prov_block))?;

            let mut written = HEADER_PAGE_BYTES as u64;
            for (_kind, payload) in plan.pinned_sections {
                let offset = align_up_u64(written, PAGE_ALIGN as u64);
                write_zero_padding(&mut writer, usize::try_from(offset - written)?)?;
                payload.write_to(&mut writer)?;
                written = offset + (payload.byte_len() as u64);
            }
            write_zero_padding(
                &mut writer,
                usize::try_from(plan.index_total_bytes - written)?,
            )?;

            let mut footer = RawP3dFooter {
                magic: P3D_MAGIC,
                index_total_bytes: plan.index_total_bytes,
                num_chains: plan.header.num_chains,
                num_conformations: plan.header.num_conformations,
                header_crc32c: header_crc,
                footer_crc32c: 0,
                reserved: [0; 24],
            };
            footer.footer_crc32c =
                crc32c::crc32c(&bytemuck::bytes_of(&footer)[..RAW_P3D_FOOTER_CRC_BYTES]);
            writer.write_all(bytemuck::bytes_of(&footer))?;
            writer.flush()?;
            writer.get_ref().sync_data()?;
        }

        let pack_path = p3d_pack_companion_path(target_path);
        cold_pack.finalize_to_path(
            &pack_path,
            plan.header.num_chains,
            plan.header.num_conformations,
            plan.total_residues,
            header_crc,
            plan.prov_block.biological_content_digest,
        )?;

        staged_p1d.commit()?;
        fs::rename(&tmp_path, target_path)?;
        sync_parent_dir(target_path);
        guard.disarm();
        Ok(())
    }

    fn build_provenance_block(&self) -> anyhow::Result<RawProvenanceBlock> {
        let Some(mut prov) = self.provenance.clone() else {
            return Ok(RawProvenanceBlock::default());
        };
        if prov.biological_content_digest.is_none() {
            prov.biological_content_digest = self.compute_biological_content_digest();
        }
        RawProvenanceBlock::encode(&prov)
    }

    fn build_p3d_header(
        num_chains: u64,
        num_conformations: u64,
        pinned_sections: &[(P3dSectionKind, SectionPayload<'_>); 5],
        conf_payload_bytes: u64,
        conf_payload_crc: u32,
        tables: &FrozenStaticCdfTables,
    ) -> RawP3dHeader {
        let mut descriptors = [RawSectionDescriptor {
            shard_id: ShardId::MONOLITHIC.get(),
            pad: 0,
            crc32c: 0,
            offset: 0,
            byte_len: 0,
        }; P3dSectionKind::PRIMARY_DESCRIPTOR_COUNT];
        let mut syncmer_3di_descriptor = RawSectionDescriptor {
            shard_id: ShardId::MONOLITHIC.get(),
            pad: 0,
            crc32c: 0,
            offset: 0,
            byte_len: 0,
        };

        let mut offset_cursor = HEADER_PAGE_BYTES as u64;
        for (kind, payload) in pinned_sections {
            let offset = align_up_u64(offset_cursor, PAGE_ALIGN as u64);
            let len = payload.byte_len() as u64;
            offset_cursor = offset + len;
            let desc = RawSectionDescriptor {
                shard_id: ShardId::MONOLITHIC.get(),
                pad: 0,
                crc32c: payload.crc32c(),
                offset,
                byte_len: len,
            };
            if *kind == P3dSectionKind::Syncmer3DiIndex {
                syncmer_3di_descriptor = desc;
            } else {
                descriptors[kind.as_usize()] = desc;
            }
        }

        descriptors[P3dSectionKind::ConformationArena.as_usize()] = RawSectionDescriptor {
            shard_id: ShardId::MONOLITHIC.get(),
            pad: 0,
            crc32c: conf_payload_crc,
            offset: 64,
            byte_len: conf_payload_bytes,
        };

        let header_size = core::mem::size_of::<RawP3dHeader>();
        let mut header = RawP3dHeader {
            magic: P3D_MAGIC,
            version: P3D_VERSION,
            pad: [0; 7],
            flags: P3D_FLAG_HAS_PACKED_RESIDUES,
            num_chains,
            num_conformations,
            section_descriptors: descriptors,
            global_rans_cdfs: *tables,
            syncmer_3di_descriptor,
        };
        *header.descriptor_mut(P3dSectionKind::Header) = RawSectionDescriptor {
            shard_id: ShardId::MONOLITHIC.get(),
            pad: 0,
            crc32c: 0,
            offset: P3D_HEADER_OFFSET as u64,
            byte_len: header_size as u64,
        };
        let header_crc = compute_p3d_header_crc32c(&header);
        header.descriptor_mut(P3dSectionKind::Header).crc32c = header_crc;
        header
    }

    /// Calibrates torsion rANS CDF tables, sorts chains deterministically by `(seq_hash64, span_start, span_len)`
    /// for $O(\log N)$ binary search, writes the companion `<target_path>.p1d` + `.p1d.pvpack` 1D core,
    /// and writes the `.p3d` + `.p3d.pack` containers atomically.
    pub fn finish(&mut self, target_path: &Path) -> anyhow::Result<()> {
        if self.spool_dir.is_none()
            && let Some(parent) = target_path.parent()
            && !parent.as_os_str().is_empty()
        {
            self.spool_dir = Some(parent.to_path_buf());
        }
        self.chains.par_sort_by_cached_key(|c| {
            (
                c.seq_hash.get(),
                c.span.start().get(),
                c.span.len_u16(),
                c.source.priority_rank(),
                c.accession.clone(),
            )
        });

        let staged_p1d = self.stage_companion_p1d(target_path)?;
        let p1d_header = staged_p1d.header;

        let has_unencoded_variants = self
            .chains
            .iter()
            .any(|c| matches!(c.state0, StagedState0Frame::WithVariants { .. }));
        let tables = if let Some(preserved) = self.preserved_rans_tables
            && !has_unencoded_variants
        {
            preserved
        } else {
            Self::calibrate_torsion_tables(&self.chains)
        };
        let assembled = self.assemble_p3d_sections(&tables)?;

        let chain_dir_bytes: &[u8] = bytemuck::cast_slice(&assembled.raw_chains);
        let conf_dir_bytes: &[u8] = bytemuck::cast_slice(&assembled.raw_confs);
        let syncmer_payload = assembled.syncmer_3di_sink.as_payload();

        let mut cur_len = HEADER_PAGE_BYTES as u64;
        for sec_len in [
            chain_dir_bytes.len() as u64,
            conf_dir_bytes.len() as u64,
            assembled.state3di_arena.len() as u64,
            assembled.soa_3d_arena.len() as u64,
            syncmer_payload.byte_len() as u64,
        ] {
            cur_len = align_up_u64(cur_len, PAGE_ALIGN as u64) + sec_len;
        }
        let index_total_bytes = align_up_u64(cur_len, PAGE_ALIGN as u64);

        let pinned_sections: [(P3dSectionKind, SectionPayload<'_>); 5] = [
            (
                P3dSectionKind::ChainJoinDir,
                SectionPayload::Slice(chain_dir_bytes),
            ),
            (
                P3dSectionKind::ConformationDir,
                SectionPayload::Slice(conf_dir_bytes),
            ),
            (
                P3dSectionKind::State3DiArena,
                SectionPayload::Slice(&assembled.state3di_arena),
            ),
            (
                P3dSectionKind::ChainMetadataArena,
                SectionPayload::Slice(&assembled.soa_3d_arena),
            ),
            (P3dSectionKind::Syncmer3DiIndex, syncmer_payload),
        ];

        let (conf_payload_bytes, conf_payload_crc) = self.cold_pack.flush_payload_stats()?;
        let header = Self::build_p3d_header(
            assembled.raw_chains.len() as u64,
            assembled.raw_confs.len() as u64,
            &pinned_sections,
            conf_payload_bytes,
            conf_payload_crc,
            &tables,
        );
        let header_crc = header.descriptor(P3dSectionKind::Header).crc32c;
        let mut sidecar_hdr = SidecarHeader {
            sidecar_magic: PV3D_SIDECAR_MAGIC,
            sidecar_kind: SidecarKind::Structure3d.as_u16(),
            section_count: u16::try_from(P3dSectionKind::COUNT)?,
            parent_p1d_crc32c: p1d_header.descriptor(SectionKind::Header).crc32c,
            parent_dataset_uuid: p1d_header.dataset_uuid,
            expected_num_seqs: u32::try_from(header.num_chains)?,
            flags: 0,
            payload_crc32c: header_crc,
            header_crc32c: 0,
            reserved: [0; 16],
        };
        sidecar_hdr.header_crc32c = compute_sidecar_header_crc32c(&sidecar_hdr);

        let prov_block = self.build_provenance_block()?;

        Self::write_p3d_atomic(
            target_path,
            staged_p1d,
            &P3dAtomicWritePlan {
                sidecar_hdr: &sidecar_hdr,
                header: &header,
                prov_block: &prov_block,
                pinned_sections: &pinned_sections,
                index_total_bytes,
                total_residues: assembled.total_residues,
            },
            &mut self.cold_pack,
        )
    }

    fn calibrate_torsion_tables(chains: &[StagedP3dChain]) -> FrozenStaticCdfTables {
        let mut trainer = CorpusTrainer::from_default_biological_priors(1);

        for chain in chains {
            if let StagedState0Frame::WithVariants {
                state0_frame,
                variants,
            } = &chain.state0
            {
                for var in variants {
                    let mut bb_idx = 0usize;
                    for r in 0..state0_frame.len() {
                        let is_active =
                            (var.delta.active_residue_mask[r >> 3] & (1u8 << (r & 7))) != 0;
                        if is_active && let Some(bb) = var.delta.folded_backbone_deltas.get(bb_idx)
                        {
                            bb_idx += 1;
                            let ss =
                                (state0_frame.torsions[r].secondary_structure() as usize).min(3);
                            for z in *bb {
                                let sym = usize::from(z.0).min(63);
                                trainer.torsion_delta[ss][sym] += 1;
                            }
                        }
                    }
                }
            }
        }

        trainer.build()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metadata::{CsrStringSpool, StreamingMetadataBuilder};
    use crate::p3d::format::CrossTableJoinKey;
    use crate::p3d::reader::StructureVaultReader;
    use pvault_3d::conf_delta::ConformationDelta;
    use pvault_3d::nerf::synthesize_ideal_backbone;
    use pvault_3d::state3di::extract_3di_sequence;
    use pvault_core::types::{FamilyId, Residue, SeqId};

    #[test]
    fn p3d_multi_batch_header_pages_preserve_all_accessions_in_cold_pack() {
        let dir = tempfile::tempdir().unwrap();
        let p3d_path = dir.path().join("multi_batch.p3d");
        let mut writer = StructureVaultWriter::new().with_spool_dir(dir.path());

        let residues: Vec<Residue> = b"ACDEF"
            .iter()
            .filter_map(|&b| Residue::from_ascii(b))
            .collect();
        let angles = vec![(-1.0f32, -0.8f32, core::f32::consts::PI); residues.len()];
        let atoms = synthesize_ideal_backbone(&residues, &angles);
        let states_3di = extract_3di_sequence(&atoms);
        let state0_frame = AnchoredTorsionFrame::from_cartesian(&residues, &atoms, None).unwrap();
        let span = CanonicalSpan0::from_raw(0, 5).unwrap();

        // 8,250 chains > 8,192 (PARALLEL_PAGE_BATCH_LIMIT = 64 pages * 128 chains/page)
        let total_chains = 8_250usize;
        for idx in 0..total_chains {
            let accession = format!("AF-P{idx:05}-F1");
            let secondary = format!("GENE{idx:05}_HUMAN");
            let description = format!("Synthetic multi-batch structure {idx}");
            writer
                .add_chain(P3dChainInput {
                    accession,
                    secondary_accession: Some(secondary),
                    description,
                    tax_id: TaxId::new(9606),
                    span,
                    resolution: None,
                    source: StructureSource::AfdbSwissProt,
                    col0_quality_q: 92,
                    col1_worst_quality_q: 85,
                    residues: residues.clone(),
                    states_3di: states_3di.clone(),
                    state0_frame: state0_frame.clone(),
                    variants: Vec::new(),
                    bound_cofactors: Vec::new(),
                    cofactor_contact_positions: Vec::new(),
                })
                .unwrap();
        }
        writer.finish(&p3d_path).unwrap();

        let reader = StructureVaultReader::open_path(&p3d_path).unwrap();
        assert_eq!(reader.index_view().header().num_chains, total_chains as u64);

        for probe_idx in [0usize, 127, 128, 4096, 8191, 8192, 8249] {
            let expected_acc = format!("AF-P{probe_idx:05}-F1");
            let expected_sec = format!("GENE{probe_idx:05}_HUMAN");
            let expected_desc = format!("Synthetic multi-batch structure {probe_idx}");
            let hits = reader.resolve_join(CrossTableJoinKey::ByAccession(&expected_acc));
            assert_eq!(hits.len(), 1, "Failed to resolve {expected_acc}");
            let loaded = reader.load_chain(hits[0]).unwrap();
            assert_eq!(loaded.accession, expected_acc);
            assert_eq!(
                loaded.secondary_accession.as_deref(),
                Some(expected_sec.as_str())
            );
            assert_eq!(loaded.description, expected_desc);
        }

        // Verify HeaderPageSpooler fails closed if >= 8,192 sequences are pushed with
        // `cold_pack = None` (flushing intermediate batch to internal page_arena) and then finalized
        // with `Some(&mut cold_pack)`.
        let mut mixed_builder = StreamingMetadataBuilder::new(HeaderPageCodec::Lz4);
        let mut mixed_fams = CsrStringSpool::new();
        for idx in 0..total_chains {
            let acc = format!("AF-M{idx:05}-F1");
            let fam_idx = mixed_fams.push("", None).unwrap();
            mixed_builder
                .push_sequence(&acc, "Mixed sink test", None, FamilyId::new(fam_idx), 5)
                .unwrap();
        }
        let mut mixed_pack = ColdPackSink::new();
        let mixed_res = mixed_builder.finish_spooled_with_pack(mixed_fams, Some(&mut mixed_pack));
        assert!(
            mixed_res.is_err(),
            "Expected HeaderPageSpooler to reject mixed non-pack and cold_pack flushes"
        );
    }

    #[test]
    fn direct_singleton_fast_path_rejects_multi_member_clusters_and_extracts_gene_symbol() {
        let residues: Vec<Residue> = b"ACDEF"
            .iter()
            .filter_map(|&b| Residue::from_ascii(b))
            .collect();
        let mut writer =
            VaultWriter::new(TopologyMode::Monolithic).with_per_seq_explicit_family_names(true);

        // Multi-member cluster must be rejected on the direct singleton fast path.
        let multi_res = writer.add_cluster(IngestCluster {
            family_accession: "FAM_MULTI".to_owned(),
            family_id_name: String::new(),
            centroid: residues.clone(),
            col_entropy_bins: Vec::new(),
            members: vec![
                IngestMember::centroid("SEQ_1".to_owned(), "first".to_owned(), TaxId::new(9606), 5),
                IngestMember::centroid(
                    "SEQ_2".to_owned(),
                    "second".to_owned(),
                    TaxId::new(9606),
                    5,
                ),
            ],
        });
        assert!(
            multi_res.is_err(),
            "Expected direct singleton fast path to reject multi-member cluster"
        );
    }

    #[test]
    fn companion_p1d_dedups_consecutive_singleton_syncmers_and_preserves_coaligned_offsets() {
        let dir = tempfile::tempdir().unwrap();
        let p3d_path = dir.path().join("dedup_test.p3d");
        let mut writer = StructureVaultWriter::new().with_spool_dir(dir.path());

        let seq_bytes = b"ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY";
        let residues: Vec<Residue> = seq_bytes
            .iter()
            .filter_map(|&b| Residue::from_ascii(b))
            .collect();
        let angles = vec![(-1.0f32, -0.8f32, core::f32::consts::PI); residues.len()];
        let atoms = synthesize_ideal_backbone(&residues, &angles);
        let states_3di = extract_3di_sequence(&atoms);
        let state0_frame = AnchoredTorsionFrame::from_cartesian(&residues, &atoms, None).unwrap();
        let span = CanonicalSpan0::from_raw(0, u16::try_from(residues.len()).unwrap()).unwrap();

        // Add 16 identical chains (e.g. a homo-16-mer biological assembly sharing "P04637").
        for chain_idx in 0..16u32 {
            writer
                .add_chain(P3dChainInput {
                    accession: format!("1TUP_C{chain_idx:02}"),
                    secondary_accession: Some("P04637".to_owned()),
                    description: "Cellular tumor antigen p53".to_owned(),
                    tax_id: TaxId::new(9606),
                    span,
                    resolution: None,
                    source: StructureSource::WwPdb,
                    col0_quality_q: 40,
                    col1_worst_quality_q: 50,
                    residues: residues.clone(),
                    states_3di: states_3di.clone(),
                    state0_frame: state0_frame.clone(),
                    variants: Vec::new(),
                    bound_cofactors: Vec::new(),
                    cofactor_contact_positions: Vec::new(),
                })
                .unwrap();
        }
        writer.finish(&p3d_path).unwrap();

        let reader = StructureVaultReader::open_path(&p3d_path).unwrap();
        let p1d_reader = reader.companion_p1d();
        let p1d_view = p1d_reader.index_view();

        // CentroidArena must retain all 16 chains co-aligned 1:1 with .p3d state3di_data.
        assert_eq!(p1d_view.header().num_seqs, 16);
        let packed_len_per_chain = (residues.len() * 5).div_ceil(8);
        assert_eq!(
            usize::try_from(p1d_view.header().centroid_aa_bytes).unwrap(),
            16 * packed_len_per_chain
        );

        // Secondary accession lookup must resolve all 16 chains via DedupCsr32 family_names.
        let p04637_hits = reader.resolve_join(CrossTableJoinKey::ByAccession("P04637"));
        assert_eq!(p04637_hits.len(), 16);

        // Section 5 SyncmerIndex postings for any extracted syncmer bucket must contain only
        // cluster 0 (the first of the 16 identical consecutive singletons: 1 header word + 1 local_id word).
        let syncmer_view = p1d_view.syncmer_index().expect("SyncmerIndex present");
        let mut buckets = Vec::new();
        pvault_core::search::extract_open_syncmers_residues(&residues, &mut buckets);
        buckets.sort_unstable();
        buckets.dedup();
        assert!(!buckets.is_empty());
        for &b in &buckets {
            let words = syncmer_view.bucket_words(b);
            assert_eq!(
                words.len(),
                2,
                "Duplicate consecutive singleton syncmer postings must be elided for bucket {b:?}, got words={words:?}"
            );
            assert_eq!(words[1], 0);
        }
    }

    #[test]
    fn test_p3d_writer_monotonic_frame_offsets_and_header_page_cursor_parity() {
        let dir = tempfile::tempdir().unwrap();
        let p3d_path = dir.path().join("monotonic_test.p3d");
        let mut writer = StructureVaultWriter::new().with_spool_dir(dir.path());

        let base_seqs: [&[u8]; 4] = [
            b"ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY",
            b"MKTIIALSYIFCLVFADYKDDDDKACDEFGHIKLMNPQRS",
            b"GSHMASMTGGQQMGRGSACDEFGHIKLMNPQRSTVWYACD",
            b"WVTSRQPNMLKIHGFEDCAYWVTSRQPNMLKIHGFEDCAY",
        ];

        for idx in 0..160usize {
            let seq_bytes = base_seqs[idx % base_seqs.len()];
            let residues: Vec<Residue> = seq_bytes
                .iter()
                .filter_map(|&b| Residue::from_ascii(b))
                .collect();
            let angles = vec![(-1.0f32, -0.8f32, core::f32::consts::PI); residues.len()];
            let atoms = synthesize_ideal_backbone(&residues, &angles);
            let states_3di = extract_3di_sequence(&atoms);
            let state0_frame =
                AnchoredTorsionFrame::from_cartesian(&residues, &atoms, None).unwrap();
            let span = CanonicalSpan0::from_raw(0, u16::try_from(residues.len()).unwrap()).unwrap();
            let variants = if idx % 5 == 0 {
                let mut alt_angles = angles.clone();
                alt_angles[2].0 += 0.25;
                let alt_atoms = synthesize_ideal_backbone(&residues, &alt_angles);
                let alt_frame =
                    AnchoredTorsionFrame::from_cartesian(&residues, &alt_atoms, None).unwrap();
                let delta = ConformationDelta::extract(&state0_frame, &alt_frame, 64).unwrap();
                vec![P3dVariantInput {
                    delta,
                    condition_dict_id: 1,
                    source: StructureSource::WwPdb,
                    mean_quality_q: 42,
                }]
            } else {
                Vec::new()
            };

            let is_exp = idx % 2 == 0;
            writer
                .add_chain(P3dChainInput {
                    accession: format!("CHN_{idx:04}"),
                    secondary_accession: Some(format!("P{idx:05}")),
                    description: format!("Chain {idx} [OS=Homo sapiens]"),
                    tax_id: TaxId::new(9606),
                    span,
                    resolution: None,
                    source: if is_exp {
                        StructureSource::WwPdb
                    } else {
                        StructureSource::AfdbSwissProt
                    },
                    col0_quality_q: if is_exp { 40 } else { 90 },
                    col1_worst_quality_q: if is_exp { 55 } else { 82 },
                    residues,
                    states_3di,
                    state0_frame,
                    variants,
                    bound_cofactors: Vec::new(),
                    cofactor_contact_positions: Vec::new(),
                })
                .unwrap();
        }
        writer.finish(&p3d_path).unwrap();

        let reader = StructureVaultReader::open_path(&p3d_path).unwrap();
        let view = reader.index_view();
        let confs = view.confs();
        assert_eq!(view.header().num_chains, 160);
        assert_eq!(confs.len(), 192);

        let mut expected_offset = 64u64;
        for (c_idx, conf) in confs.iter().enumerate() {
            assert_eq!(
                conf.frame_offset, expected_offset,
                "Conformation {c_idx} frame_offset is not strictly monotonic"
            );
            expected_offset += u64::from(conf.total_frame_byte_len());
        }

        // Verify sequential, reverse, and random header lookups produce identical results via TLS cursor.
        let meta = reader.metadata();
        let mut forward_headers = Vec::with_capacity(160);
        for raw_id in 0..160u32 {
            let sid = SeqId::new(raw_id).unwrap();
            forward_headers.push(meta.get_header(sid).unwrap());
        }
        for raw_id in (0..160u32).rev() {
            let sid = SeqId::new(raw_id).unwrap();
            assert_eq!(
                meta.get_header(sid).unwrap(),
                forward_headers[raw_id as usize]
            );
        }
        for &raw_id in &[159u32, 0, 127, 128, 64, 63, 65, 1, 2, 3, 140] {
            let sid = SeqId::new(raw_id).unwrap();
            assert_eq!(
                meta.get_header(sid).unwrap(),
                forward_headers[raw_id as usize]
            );
        }
    }
}
