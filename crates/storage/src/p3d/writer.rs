//! Atomic `.p3d` Container Builder, Parallel Archive Ingestor & Torsion rANS Calibrator
//! (`pvault_storage::p3d::writer`).

use super::format::{
    P3D_FLAG_HAS_PACKED_RESIDUES, P3D_MAGIC, P3dChainInput, P3dVariantInput, RawP3dFooter,
    RawP3dHeader, compute_p3d_header_crc32c,
};
use crate::config::PvaultResourceConfig;
use crate::format::{
    CACHE_LINE_ALIGN, HEADER_PAGE_BYTES, PAGE_ALIGN, align_up, p3d_pack_companion_path,
};
use crate::metadata::{
    CsrStringSpool, FamilyMappingMode, HeaderPageCodec, MetadataSectionOutput,
    StreamingMetadataBuilder,
};
use crate::spool::{
    BufferedFileStream, ColdPackSink, SectionPayload, StagingTargetGuard,
    lookup_or_hash_input_artifact, preallocate_file, record_in_memory_input_artifact, staging_path,
    sync_parent_dir, write_zero_padding,
};
use core::num::NonZeroU16;
use flate2::read::MultiGzDecoder;
use pvault_3d::conf_delta::ConformationDelta;
use pvault_3d::nerf::{AnchoredTorsionFrame, compute_backbone_rmsd};
use pvault_3d::pdb_ingest::{CompressionWrapping, ParsedStructureChain, parse_structure_bytes};
use pvault_3d::state3di::extract_3di_sequence;
use pvault_codec::tables::{CorpusTrainer, FrozenStaticCdfTables};
use pvault_core::packed::{pack_3di_5bit, pack_residues_5bit};
use pvault_core::types::{
    BiologicalContentAccumulator, DatasetProvenance, ExperimentalResolution, FamilyId, MemberPos,
    OwnedInputLineageTopology, P3dSectionKind, PROVENANCE_BLOCK_OFFSET, ProvenancePreset,
    RawConformationEntry, RawP3dChainEntry, RawProvenanceBlock, RawSectionDescriptor, ResidueSpan,
    SeqHash64, ShardId, StructureSource, TaxId,
};
use rayon::prelude::*;
use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

#[inline]
const fn align_up_u64(val: u64, align: u64) -> u64 {
    debug_assert!(align.is_power_of_two());
    (val + align - 1) & !(align - 1)
}

struct AssembledP3dSections {
    raw_chains: Vec<RawP3dChainEntry>,
    raw_confs: Vec<RawConformationEntry>,
    state3di_arena: Vec<u8>,
    metadata_section: MetadataSectionOutput,
    total_residues: u64,
}

enum StagedState0Frame {
    PreSpooled {
        pack_offset: u64,
        byte_len: u32,
    },
    WithVariants {
        state0_frame: AnchoredTorsionFrame,
        variants: Vec<P3dVariantInput>,
    },
}

struct StagedP3dChain {
    accession: String,
    secondary_accession: Option<String>,
    description: String,
    tax_id: Option<TaxId>,
    seq_hash: SeqHash64,
    span: ResidueSpan,
    resolution: Option<ExperimentalResolution>,
    source: StructureSource,
    mean_plddt: u8,
    state3di_len: u16,
    packed_3di: Vec<u8>,
    packed_residues: Vec<u8>,
    state0: StagedState0Frame,
}

/// Closed error policy for malformed structure entries during batch/archive ingestion.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum P3dIngestErrorPolicy {
    /// Skip malformed or non-protein entries and record `skipped_entries` telemetry.
    #[default]
    SkipMalformedEntries = 0,
    /// Abort immediately on the first malformed structure entry.
    FailFastStrict = 1,
}

/// Configuration options for [`ingest_3d_path`].
#[derive(Clone, Debug)]
pub struct P3dIngestOptions {
    pub preset: Option<ProvenancePreset>,
    pub release_version: Option<String>,
    pub provenance_override: Option<DatasetProvenance>,
    pub source_override: Option<StructureSource>,
    pub chain_filter: Option<char>,
    pub header_codec: HeaderPageCodec,
    pub error_policy: P3dIngestErrorPolicy,
}

impl Default for P3dIngestOptions {
    fn default() -> Self {
        Self {
            preset: None,
            release_version: None,
            provenance_override: None,
            source_override: None,
            chain_filter: None,
            header_codec: HeaderPageCodec::Lz4,
            error_policy: P3dIngestErrorPolicy::SkipMalformedEntries,
        }
    }
}

/// Telemetry and verification receipt returned by [`ingest_3d_path`].
#[derive(Clone, Debug)]
pub struct P3dIngestReport {
    pub files_processed: u64,
    pub num_chains: u64,
    pub num_conformations: u64,
    pub total_residues: u64,
    pub skipped_entries: u64,
    pub deduplicated_pdb_entries: u64,
    pub input_bytes: u64,
    pub output_p3d_bytes: u64,
    pub elapsed_secs: f64,
    pub sampled_rmsd_count: u64,
    pub mean_backbone_rmsd_angstroms: f32,
    pub max_backbone_rmsd_angstroms: f32,
    pub provenance: DatasetProvenance,
}

/// Atomic builder/writer for `.p3d` Orthogonal 3D Structural Vault containers.
#[derive(Default)]
pub struct StructureVaultWriter {
    chains: Vec<StagedP3dChain>,
    cold_pack: ColdPackSink,
    spool_dir: Option<PathBuf>,
    header_codec: HeaderPageCodec,
    provenance: Option<DatasetProvenance>,
}

impl StructureVaultWriter {
    #[must_use]
    pub fn new() -> Self {
        Self {
            chains: Vec::new(),
            cold_pack: ColdPackSink::new(),
            spool_dir: None,
            header_codec: HeaderPageCodec::Lz4,
            provenance: None,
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

    #[inline]
    #[must_use]
    pub fn num_chains(&self) -> usize {
        self.chains.len()
    }

    pub fn add_chain(&mut self, chain: P3dChainInput) -> anyhow::Result<()> {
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
        if usize::from(chain.span.len.get()) != chain.residues.len() {
            anyhow::bail!(
                "Chain '{}' ResidueSpan len ({}) != residues len ({})",
                chain.accession,
                chain.span.len.get(),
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
            if var.delta.variant_anchors.len() != expected_anchors {
                anyhow::bail!(
                    "Chain '{}' variant {v_idx} variant_anchors len ({}) != state0 anchors len ({expected_anchors})",
                    chain.accession,
                    var.delta.variant_anchors.len()
                );
            }
        }

        let seq_hash = chain.seq_hash();
        let state3di_len = u16::try_from(chain.states_3di.len())?;
        let packed_3di = pack_3di_5bit(&chain.states_3di);
        let packed_residues = pack_residues_5bit(&chain.residues);

        let state0 = if chain.variants.is_empty() {
            let state0_bytes = chain.state0_frame.to_bytes();
            let (pack_offset, byte_len) =
                self.cold_pack
                    .append_aligned(&state0_bytes, 1, self.spool_dir.as_deref())?;
            StagedState0Frame::PreSpooled {
                pack_offset,
                byte_len,
            }
        } else {
            StagedState0Frame::WithVariants {
                state0_frame: chain.state0_frame,
                variants: chain.variants,
            }
        };

        self.chains.push(StagedP3dChain {
            accession: chain.accession,
            secondary_accession: chain.secondary_accession,
            description: chain.description,
            tax_id: chain.tax_id,
            seq_hash,
            span: chain.span,
            resolution: chain.resolution,
            source: chain.source,
            mean_plddt: chain.mean_plddt,
            state3di_len,
            packed_3di,
            packed_residues,
            state0,
        });
        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Sequential assembly of Sections 1..=4 and companion ColdPackSink with dual accession + entry-code metadata indexing"
    )]
    fn assemble_p3d_sections(
        &mut self,
        tables: &FrozenStaticCdfTables,
    ) -> anyhow::Result<AssembledP3dSections> {
        let total_residues: u64 = self
            .chains
            .iter()
            .map(|c| u64::from(c.span.len.get()))
            .sum();
        let mut raw_chains = Vec::with_capacity(self.chains.len());
        let mut raw_confs = Vec::with_capacity(self.chains.len());
        let mut state3di_arena = Vec::with_capacity(self.chains.len() * 256);
        let mut meta_builder = StreamingMetadataBuilder::new(self.header_codec);
        meta_builder.set_family_mapping_mode(FamilyMappingMode::ExplicitFamilyNames);
        let mut secondary_codes = CsrStringSpool::new();
        let spool_dir = self.spool_dir.as_deref();

        for (chain_idx, chain) in self.chains.iter().enumerate() {
            let chain_ord = u32::try_from(chain_idx)?;
            let first_conf_id = u32::try_from(raw_confs.len())?;

            let state3di_offset = state3di_arena.len() as u64;
            state3di_arena.extend_from_slice(&chain.packed_3di);
            state3di_arena.extend_from_slice(&chain.packed_residues);

            let res_hundredths = chain
                .resolution
                .map_or(0u16, ExperimentalResolution::hundredths);

            let conf_count = match &chain.state0 {
                StagedState0Frame::PreSpooled {
                    pack_offset,
                    byte_len,
                } => {
                    let (state0_len_lo, state0_reserved) =
                        RawConformationEntry::encode_frame_byte_len(*byte_len);
                    raw_confs.push(RawConformationEntry {
                        seq_id: chain_ord,
                        parent_conf_id: u32::MAX,
                        condition_dict_id: 0,
                        source_kind: chain.source.as_u8(),
                        mean_plddt: chain.mean_plddt,
                        frame_shard_id: ShardId::MONOLITHIC.get(),
                        frame_byte_len: state0_len_lo,
                        frame_offset: *pack_offset,
                        reserved: state0_reserved,
                    });
                    1u16
                }
                StagedState0Frame::WithVariants {
                    state0_frame,
                    variants,
                } => {
                    let state0_bytes = state0_frame.to_bytes();
                    let (state0_offset, state0_len_u32) =
                        self.cold_pack.append_aligned(&state0_bytes, 1, spool_dir)?;
                    let (state0_len_lo, state0_reserved) =
                        RawConformationEntry::encode_frame_byte_len(state0_len_u32);
                    raw_confs.push(RawConformationEntry {
                        seq_id: chain_ord,
                        parent_conf_id: u32::MAX,
                        condition_dict_id: 0,
                        source_kind: chain.source.as_u8(),
                        mean_plddt: chain.mean_plddt,
                        frame_shard_id: ShardId::MONOLITHIC.get(),
                        frame_byte_len: state0_len_lo,
                        frame_offset: state0_offset,
                        reserved: state0_reserved,
                    });
                    for var in variants {
                        let var_bytes = var.delta.encode_rans(tables, state0_frame);
                        let (var_offset, var_len_u32) =
                            self.cold_pack.append_aligned(&var_bytes, 1, spool_dir)?;
                        let (var_len_lo, var_reserved) =
                            RawConformationEntry::encode_frame_byte_len(var_len_u32);
                        raw_confs.push(RawConformationEntry {
                            seq_id: chain_ord,
                            parent_conf_id: first_conf_id,
                            condition_dict_id: var.condition_dict_id,
                            source_kind: var.source.as_u8(),
                            mean_plddt: var.mean_plddt,
                            frame_shard_id: ShardId::MONOLITHIC.get(),
                            frame_byte_len: var_len_lo,
                            frame_offset: var_offset,
                            reserved: var_reserved,
                        });
                    }
                    u16::try_from(1 + variants.len())?
                }
            };

            raw_chains.push(RawP3dChainEntry {
                seq_hash64: chain.seq_hash.get(),
                first_conf_id,
                conf_count,
                span_start: chain.span.start.0,
                span_len: chain.span.len.get(),
                resolution_hundredths: res_hundredths,
                state3di_len: chain.state3di_len,
                pad: 0,
                state3di_offset,
            });

            let sec_code = chain.secondary_accession.as_deref().unwrap_or("");
            let fam_idx = secondary_codes.push(sec_code, None)?;
            let fam_id = FamilyId::new(fam_idx);

            meta_builder.push_sequence_with_pack(
                &chain.accession,
                &chain.description,
                chain.tax_id,
                fam_id,
                chain.span.len.get(),
                Some(&mut self.cold_pack),
            )?;
        }
        let aligned_3di_len = align_up(state3di_arena.len(), CACHE_LINE_ALIGN);
        state3di_arena.resize(aligned_3di_len, 0);

        let metadata_section =
            meta_builder.finish_spooled_with_pack(secondary_codes, Some(&mut self.cold_pack))?;
        Ok(AssembledP3dSections {
            raw_chains,
            raw_confs,
            state3di_arena,
            metadata_section,
            total_residues,
        })
    }

    fn write_p3d_atomic(
        target_path: &Path,
        header: &RawP3dHeader,
        prov_block: &RawProvenanceBlock,
        pinned_sections: &[(P3dSectionKind, SectionPayload<'_>); 4],
        index_total_bytes: u64,
        total_residues: u64,
        cold_pack: &mut ColdPackSink,
    ) -> anyhow::Result<()> {
        let header_size = core::mem::size_of::<RawP3dHeader>();
        let total_file_bytes = index_total_bytes + (core::mem::size_of::<RawP3dFooter>() as u64);
        let header_crc = header.descriptor(P3dSectionKind::Header).crc32c;

        let tmp_path = staging_path(target_path);
        let guard = StagingTargetGuard::new_file(tmp_path.clone());
        {
            let file = File::create(&tmp_path)?;
            preallocate_file(&file, total_file_bytes);
            let mut writer = BufWriter::with_capacity(512 * 1024, file);

            writer.write_all(bytemuck::bytes_of(header))?;
            write_zero_padding(&mut writer, PROVENANCE_BLOCK_OFFSET - header_size)?;
            writer.write_all(bytemuck::bytes_of(prov_block))?;

            let mut written = HEADER_PAGE_BYTES as u64;
            for (_kind, payload) in pinned_sections {
                let offset = align_up_u64(written, PAGE_ALIGN as u64);
                write_zero_padding(&mut writer, usize::try_from(offset - written)?)?;
                payload.write_to(&mut writer)?;
                written = offset + (payload.byte_len() as u64);
            }
            write_zero_padding(&mut writer, usize::try_from(index_total_bytes - written)?)?;

            let mut footer = RawP3dFooter {
                magic: P3D_MAGIC,
                index_total_bytes,
                num_chains: header.num_chains,
                num_conformations: header.num_conformations,
                header_crc32c: header_crc,
                footer_crc32c: 0,
                reserved: [0; 24],
            };
            footer.footer_crc32c = crc32c::crc32c(&bytemuck::bytes_of(&footer)[..36]);
            writer.write_all(bytemuck::bytes_of(&footer))?;
            writer.flush()?;
            writer.get_ref().sync_data()?;
        }

        let pack_path = p3d_pack_companion_path(target_path);
        cold_pack.finalize_to_path(
            &pack_path,
            header.num_chains,
            header.num_conformations,
            total_residues,
            header_crc,
            prov_block.biological_content_digest,
        )?;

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
            let mut acc = BiologicalContentAccumulator::new();
            for chain in &self.chains {
                acc.record_sequence(
                    chain.seq_hash,
                    chain.tax_id,
                    &chain.accession,
                    chain.span.len.get(),
                );
            }
            prov.biological_content_digest = acc.finalize();
        }
        RawProvenanceBlock::encode(&prov)
    }

    /// Calibrates torsion rANS CDF tables, sorts chains deterministically by `(seq_hash64, span_start, span_len)`
    /// for $O(\log N)$ binary search, and writes the `.p3d` + `.p3d.pack` containers atomically.
    #[expect(
        clippy::too_many_lines,
        reason = "Sequential calibration, section layout, CRC32C descriptor population, and atomic .p3d+.p3d.pack write"
    )]
    pub fn finish(&mut self, target_path: &Path) -> anyhow::Result<()> {
        if self.spool_dir.is_none()
            && let Some(parent) = target_path.parent()
        {
            self.spool_dir = Some(parent.to_path_buf());
        }
        self.chains.par_sort_by_cached_key(|c| {
            (
                c.seq_hash.get(),
                c.span.start.0,
                c.span.len.get(),
                c.accession.clone(),
            )
        });

        let tables = Self::calibrate_torsion_tables(&self.chains);
        let assembled = self.assemble_p3d_sections(&tables)?;

        // Compute page-aligned section offsets
        let chain_dir_bytes: &[u8] = bytemuck::cast_slice(&assembled.raw_chains);
        let conf_dir_bytes: &[u8] = bytemuck::cast_slice(&assembled.raw_confs);
        let metadata_payload = match &assembled.metadata_section {
            MetadataSectionOutput::Bytes(bytes) => SectionPayload::Slice(bytes),
            MetadataSectionOutput::Spooled {
                file,
                byte_len,
                crc32c,
            } => SectionPayload::Spool {
                file,
                byte_len: *byte_len,
                crc32c: *crc32c,
            },
        };

        let mut cur_len = HEADER_PAGE_BYTES as u64;
        for sec_len in [
            chain_dir_bytes.len() as u64,
            conf_dir_bytes.len() as u64,
            assembled.state3di_arena.len() as u64,
            metadata_payload.byte_len() as u64,
        ] {
            cur_len = align_up_u64(cur_len, PAGE_ALIGN as u64) + sec_len;
        }
        let index_total_bytes = align_up_u64(cur_len, PAGE_ALIGN as u64);

        let mut descriptors = [RawSectionDescriptor {
            shard_id: ShardId::MONOLITHIC.get(),
            pad: 0,
            crc32c: 0,
            offset: 0,
            byte_len: 0,
        }; P3dSectionKind::COUNT];

        let pinned_sections: [(P3dSectionKind, SectionPayload<'_>); 4] = [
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
            (P3dSectionKind::ChainMetadataArena, metadata_payload),
        ];

        let mut offset_cursor = HEADER_PAGE_BYTES as u64;
        for (kind, payload) in pinned_sections {
            let offset = align_up_u64(offset_cursor, PAGE_ALIGN as u64);
            let len = payload.byte_len() as u64;
            offset_cursor = offset + len;
            descriptors[kind.as_usize()] = RawSectionDescriptor {
                shard_id: ShardId::MONOLITHIC.get(),
                pad: 0,
                crc32c: payload.crc32c(),
                offset,
                byte_len: len,
            };
        }

        let (conf_payload_bytes, conf_payload_crc) = self.cold_pack.flush_payload_stats()?;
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
            version: 1,
            pad: [0; 7],
            flags: P3D_FLAG_HAS_PACKED_RESIDUES,
            num_chains: assembled.raw_chains.len() as u64,
            num_conformations: assembled.raw_confs.len() as u64,
            section_descriptors: descriptors,
            global_rans_cdfs: tables,
        };
        *header.descriptor_mut(P3dSectionKind::Header) = RawSectionDescriptor {
            shard_id: ShardId::MONOLITHIC.get(),
            pad: 0,
            crc32c: 0,
            offset: 0,
            byte_len: header_size as u64,
        };
        let header_crc = compute_p3d_header_crc32c(&header);
        header.descriptor_mut(P3dSectionKind::Header).crc32c = header_crc;
        let prov_block = self.build_provenance_block()?;

        Self::write_p3d_atomic(
            target_path,
            &header,
            &prov_block,
            &pinned_sections,
            index_total_bytes,
            assembled.total_residues,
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

#[derive(Clone, Debug)]
struct RawArchiveEntry {
    name: String,
    payload: Vec<u8>,
}

#[derive(Clone, Debug)]
struct DecodedBatchItem {
    chains: Vec<P3dChainInput>,
    sampled_rmsd_sum: f64,
    sampled_rmsd_max: f32,
    sampled_rmsd_count: u64,
}

#[inline]
fn strip_structure_extensions(name: &str) -> Option<(&str, bool)> {
    let base = name.rsplit('/').next().unwrap_or(name);
    if base.starts_with('.') || base.starts_with("._") {
        return None;
    }
    let without_gz = base
        .strip_suffix(".gz")
        .or_else(|| base.strip_suffix(".GZ"))
        .unwrap_or(base);
    if let Some(stem) = without_gz
        .strip_suffix(".cif")
        .or_else(|| without_gz.strip_suffix(".CIF"))
        .or_else(|| without_gz.strip_suffix(".mmcif"))
        .or_else(|| without_gz.strip_suffix(".MMCIF"))
    {
        return Some((stem, true));
    }
    if let Some(stem) = without_gz
        .strip_suffix(".pdb")
        .or_else(|| without_gz.strip_suffix(".PDB"))
        .or_else(|| without_gz.strip_suffix(".ent"))
        .or_else(|| without_gz.strip_suffix(".ENT"))
    {
        return Some((stem, false));
    }
    if !without_gz.is_empty() && !without_gz.contains('.') {
        return Some((without_gz, false));
    }
    None
}

fn decode_structure_entry(
    entry: &RawArchiveEntry,
    measure_rmsd: bool,
    source_override: Option<StructureSource>,
    chain_filter: Option<char>,
) -> anyhow::Result<DecodedBatchItem> {
    let mut decompressed_buf = Vec::new();
    let uncompressed: &[u8] = match CompressionWrapping::detect(Some(&entry.name), &entry.payload) {
        CompressionWrapping::Gzip => {
            let mut dec = MultiGzDecoder::new(&entry.payload[..]);
            decompressed_buf.reserve(entry.payload.len() * 4);
            dec.read_to_end(&mut decompressed_buf)?;
            &decompressed_buf
        }
        CompressionWrapping::Uncompressed => &entry.payload,
    };

    let parsed_chains = parse_structure_bytes(uncompressed, Some(&entry.name))?;
    if parsed_chains.is_empty() {
        anyhow::bail!("No valid polypeptide backbone chains in '{}'", entry.name);
    }

    let mut out_chains = Vec::with_capacity(parsed_chains.len());
    let mut sampled_rmsd_sum = 0.0f64;
    let mut sampled_rmsd_max = 0.0f32;
    let mut sampled_rmsd_count = 0u64;

    for mut parsed in parsed_chains {
        if let Some(ch_filter) = chain_filter
            && !parsed
                .chain_label
                .chars()
                .next()
                .is_some_and(|c| c.eq_ignore_ascii_case(&ch_filter))
        {
            continue;
        }
        if let Some(src) = source_override {
            parsed.source = src;
        }
        if let Some(chain_input) = convert_parsed_chain_to_p3d_input(
            parsed,
            measure_rmsd,
            &mut sampled_rmsd_sum,
            &mut sampled_rmsd_max,
            &mut sampled_rmsd_count,
        )? {
            out_chains.push(chain_input);
        }
    }

    if out_chains.is_empty() {
        anyhow::bail!(
            "No chains within valid 16-bit residue span in '{}'",
            entry.name
        );
    }

    Ok(DecodedBatchItem {
        chains: out_chains,
        sampled_rmsd_sum,
        sampled_rmsd_max,
        sampled_rmsd_count,
    })
}

fn convert_parsed_chain_to_p3d_input(
    parsed: ParsedStructureChain,
    measure_rmsd: bool,
    sampled_rmsd_sum: &mut f64,
    sampled_rmsd_max: &mut f32,
    sampled_rmsd_count: &mut u64,
) -> anyhow::Result<Option<P3dChainInput>> {
    let Some(model0) = parsed.models.first() else {
        return Ok(None);
    };
    let Ok(len_u16) = u16::try_from(model0.residues.len()) else {
        return Ok(None);
    };
    let Some(len_nz) = NonZeroU16::new(len_u16) else {
        return Ok(None);
    };
    let span_start_0based = model0.span_start_1based.saturating_sub(1);
    let span = ResidueSpan {
        start: MemberPos(span_start_0based),
        len: len_nz,
    };

    let state0_frame = AnchoredTorsionFrame::from_cartesian(&model0.residues, &model0.atoms, None)?;
    if measure_rmsd {
        let recon = state0_frame.reconstruct_full(&model0.residues)?;
        let rmsd = compute_backbone_rmsd(&model0.atoms, &recon);
        *sampled_rmsd_sum += f64::from(rmsd);
        if rmsd > *sampled_rmsd_max {
            *sampled_rmsd_max = rmsd;
        }
        *sampled_rmsd_count += 1;
    }

    let states_3di = extract_3di_sequence(&model0.atoms);
    let mut variants = Vec::with_capacity(parsed.models.len().saturating_sub(1));
    for (v_idx, var_model) in parsed.models.iter().skip(1).enumerate() {
        if var_model.residues.len() != model0.residues.len() {
            continue;
        }
        let var_frame =
            AnchoredTorsionFrame::from_cartesian(&var_model.residues, &var_model.atoms, None)?;
        let delta = ConformationDelta::extract(&state0_frame, &var_frame, 0)?;
        let cond_id = u16::try_from(v_idx + 1).unwrap_or(u16::MAX);
        variants.push(P3dVariantInput {
            delta,
            condition_dict_id: cond_id,
            source: parsed.source,
            mean_plddt: var_model.mean_plddt,
        });
    }

    Ok(Some(P3dChainInput {
        accession: parsed.primary_accession,
        secondary_accession: parsed.secondary_entry_code,
        description: parsed.description,
        tax_id: parsed.tax_id,
        residues: model0.residues.clone(),
        span,
        resolution: parsed.resolution,
        source: parsed.source,
        mean_plddt: model0.mean_plddt,
        states_3di,
        state0_frame,
        variants,
    }))
}

#[derive(Default)]
struct BatchMetricsAccumulator {
    files_processed: u64,
    total_residues: u64,
    num_conformations: u64,
    skipped_entries: u64,
    deduplicated_pdb_entries: u64,
    sampled_rmsd_sum: f64,
    sampled_rmsd_max: f32,
    sampled_rmsd_count: u64,
}

fn process_entry_batch(
    batch: &[RawArchiveEntry],
    options: &P3dIngestOptions,
    writer: &mut StructureVaultWriter,
    acc: &mut BatchMetricsAccumulator,
) -> anyhow::Result<()> {
    if batch.is_empty() {
        return Ok(());
    }
    acc.files_processed += batch.len() as u64;
    let sample_stride = if batch.len() <= 512 { 1 } else { 32 };
    let results: Vec<(usize, anyhow::Result<DecodedBatchItem>)> = batch
        .par_iter()
        .enumerate()
        .map(|(idx, entry)| {
            let measure_rmsd = (idx % sample_stride) == 0;
            (
                idx,
                decode_structure_entry(
                    entry,
                    measure_rmsd,
                    options.source_override,
                    options.chain_filter,
                ),
            )
        })
        .collect();

    for (_idx, res) in results {
        match res {
            Ok(item) => {
                acc.sampled_rmsd_sum += item.sampled_rmsd_sum;
                if item.sampled_rmsd_max > acc.sampled_rmsd_max {
                    acc.sampled_rmsd_max = item.sampled_rmsd_max;
                }
                acc.sampled_rmsd_count += item.sampled_rmsd_count;
                for chain in item.chains {
                    acc.total_residues += u64::from(chain.span.len.get());
                    acc.num_conformations += 1 + (chain.variants.len() as u64);
                    writer.add_chain(chain)?;
                }
            }
            Err(err) => {
                if options.error_policy == P3dIngestErrorPolicy::FailFastStrict {
                    return Err(err);
                }
                acc.skipped_entries += 1;
            }
        }
    }
    Ok(())
}

fn parse_tar_octal_u64(field: &[u8]) -> Option<u64> {
    if field.first().copied() == Some(0x80) {
        // GNU base-256 binary length extension
        let mut val = 0u64;
        for &b in &field[1..] {
            val = (val << 8) | u64::from(b);
        }
        return Some(val);
    }
    let trimmed_end = field.iter().position(|&b| b == 0).unwrap_or(field.len());
    let s = std::str::from_utf8(&field[..trimmed_end]).ok()?.trim();
    if s.is_empty() {
        return Some(0);
    }
    u64::from_str_radix(s, 8).ok()
}

fn read_exact_or_eof<R: Read>(reader: &mut R, mut buf: &mut [u8]) -> std::io::Result<bool> {
    let mut total = 0usize;
    while !buf.is_empty() {
        match reader.read(buf) {
            Ok(0) => {
                if total == 0 {
                    return Ok(false);
                }
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "Truncated tar block",
                ));
            }
            Ok(n) => {
                total += n;
                buf = &mut buf[n..];
            }
            Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(true)
}

fn skip_bytes<R: Read>(reader: &mut R, mut to_skip: u64) -> std::io::Result<()> {
    let mut scratch = [0u8; 8 * 1024];
    while to_skip > 0 {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "Min with 8 KiB scratch buffer length fits in usize"
        )]
        let chunk = (to_skip.min(scratch.len() as u64)) as usize;
        let n = reader.read(&mut scratch[..chunk])?;
        if n == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "Unexpected EOF while skipping tar member payload",
            ));
        }
        to_skip -= n as u64;
    }
    Ok(())
}

fn stream_tar_archive<R: Read>(
    reader: &mut R,
    options: &P3dIngestOptions,
    writer: &mut StructureVaultWriter,
    acc: &mut BatchMetricsAccumulator,
) -> anyhow::Result<()> {
    let trigger = PvaultResourceConfig::global()
        .ingest
        .writer_encode_trigger();
    let mut batch: Vec<RawArchiveEntry> = Vec::with_capacity(1024);
    let mut batch_bytes: u64 = 0;
    let mut seen_cif_stems: HashSet<String> = HashSet::new();
    let mut next_long_name: Option<String> = None;
    let mut header = [0u8; 512];

    while read_exact_or_eof(reader, &mut header)? {
        if header.iter().all(|&b| b == 0) {
            break;
        }
        let Some(entry_size) = parse_tar_octal_u64(&header[124..136]) else {
            anyhow::bail!("Invalid octal size in tar header");
        };
        let aligned_size = align_up_u64(entry_size, 512);
        let typeflag = header[156];

        if typeflag == b'L' {
            // GNU LongLink filename block
            let sz = usize::try_from(entry_size)?;
            let mut name_buf = vec![0u8; sz];
            reader.read_exact(&mut name_buf)?;
            skip_bytes(reader, aligned_size - entry_size)?;
            let end = name_buf
                .iter()
                .position(|&b| b == 0)
                .unwrap_or(name_buf.len());
            next_long_name = Some(String::from_utf8_lossy(&name_buf[..end]).into_owned());
            continue;
        }

        let name = if let Some(long_name) = next_long_name.take() {
            long_name
        } else {
            let name_end = header[0..100].iter().position(|&b| b == 0).unwrap_or(100);
            let base_name = std::str::from_utf8(&header[0..name_end]).unwrap_or("");
            let prefix_end = header[345..500].iter().position(|&b| b == 0).unwrap_or(155);
            let prefix = std::str::from_utf8(&header[345..345 + prefix_end]).unwrap_or("");
            if prefix.is_empty() {
                base_name.to_owned()
            } else {
                format!("{prefix}/{base_name}")
            }
        };

        let is_regular_file = matches!(typeflag, 0 | b'0');
        if !is_regular_file || entry_size == 0 {
            skip_bytes(reader, aligned_size)?;
            continue;
        }

        let Some((stem, is_cif)) = strip_structure_extensions(&name) else {
            skip_bytes(reader, aligned_size)?;
            continue;
        };

        if is_cif {
            seen_cif_stems.insert(stem.to_owned());
        } else if seen_cif_stems.contains(stem) {
            // Prefer .cif.gz over duplicate .pdb.gz in EBI AlphaFold proteome tarballs
            acc.deduplicated_pdb_entries += 1;
            skip_bytes(reader, aligned_size)?;
            continue;
        }

        let payload_len = usize::try_from(entry_size)?;
        let mut payload = vec![0u8; payload_len];
        reader.read_exact(&mut payload)?;
        skip_bytes(reader, aligned_size - entry_size)?;

        batch_bytes += payload.len() as u64;
        batch.push(RawArchiveEntry { name, payload });

        if trigger.should_flush(batch_bytes, batch.len()) {
            process_entry_batch(&batch, options, writer, acc)?;
            batch.clear();
            batch_bytes = 0;
        }
    }

    if !batch.is_empty() {
        process_entry_batch(&batch, options, writer, acc)?;
    }
    Ok(())
}

fn collect_directory_structure_files(dir: &Path) -> anyhow::Result<(Vec<PathBuf>, u64)> {
    let mut entries: Vec<PathBuf> = Vec::new();
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        let is_file = match entry.file_type() {
            Ok(ft) => ft.is_file() || (ft.is_symlink() && path.is_file()),
            Err(_) => path.is_file(),
        };
        if is_file {
            entries.push(path);
        }
    }
    entries.sort();

    let mut cif_stems: HashSet<String> = HashSet::new();
    for path in &entries {
        if let Some(fname) = path.file_name().and_then(|s| s.to_str())
            && let Some((stem, true)) = strip_structure_extensions(fname)
        {
            cif_stems.insert(stem.to_owned());
        }
    }

    let mut filtered = Vec::with_capacity(entries.len());
    let mut deduped = 0u64;
    for path in entries {
        let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        let Some((stem, is_cif)) = strip_structure_extensions(fname) else {
            continue;
        };
        if !is_cif && cif_stems.contains(stem) {
            deduped += 1;
            continue;
        }
        filtered.push(path);
    }
    Ok((filtered, deduped))
}

/// High-throughput parallel 3D structure ingestion from a single `.cif`/`.pdb`/`.gz` file,
/// directory of structure files, or `.tar`/`.tar.gz` proteome archive (e.g. `UP000000625_83333_ECOLI_v4.tar`)
/// into an atomic `.p3d` Orthogonal Structural Vault.
#[expect(
    clippy::too_many_lines,
    reason = "Orchestrates directory/tar/file ingestion, provenance stamping, biological digest, and atomic finish"
)]
pub fn ingest_3d_path(
    input_path: &Path,
    output_path: &Path,
    options: &P3dIngestOptions,
) -> anyhow::Result<P3dIngestReport> {
    let t0 = Instant::now();
    let spool_dir = output_path
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .to_path_buf();
    let mut writer = StructureVaultWriter::new()
        .with_header_codec(options.header_codec)
        .with_spool_dir(spool_dir);
    let mut acc = BatchMetricsAccumulator::default();
    let mut input_bytes = 0u64;

    let file_name_str = input_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("structures");
    let lower_name = file_name_str.to_ascii_lowercase();
    let ext = input_path.extension().and_then(|s| s.to_str());
    let is_tar = ext
        .is_some_and(|e| e.eq_ignore_ascii_case("tar") || e.eq_ignore_ascii_case("tgz"))
        || lower_name.ends_with(".tar.gz");

    let primary_artifact = if input_path.is_dir() {
        let (files, deduped) = collect_directory_structure_files(input_path)?;
        acc.deduplicated_pdb_entries += deduped;
        let trigger = PvaultResourceConfig::global()
            .ingest
            .writer_encode_trigger();
        let mut batch = Vec::with_capacity(512);
        let mut batch_bytes = 0u64;
        for path_chunk in files.chunks(256) {
            let loaded: anyhow::Result<Vec<RawArchiveEntry>> = path_chunk
                .par_iter()
                .map(|fpath| {
                    let payload = fs::read(fpath)?;
                    let name = fpath
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("structure.cif")
                        .to_owned();
                    Ok(RawArchiveEntry { name, payload })
                })
                .collect();
            for entry in loaded? {
                input_bytes += entry.payload.len() as u64;
                batch_bytes += entry.payload.len() as u64;
                batch.push(entry);
                if trigger.should_flush(batch_bytes, batch.len()) {
                    process_entry_batch(&batch, options, &mut writer, &mut acc)?;
                    batch.clear();
                    batch_bytes = 0;
                }
            }
        }
        if !batch.is_empty() {
            process_entry_batch(&batch, options, &mut writer, &mut acc)?;
        }
        None
    } else if is_tar {
        input_bytes = fs::metadata(input_path).map_or(0, |m| m.len());
        {
            let mut stream = BufferedFileStream::open(input_path)?;
            stream_tar_archive(&mut stream, options, &mut writer, &mut acc)?;
        }
        Some(lookup_or_hash_input_artifact(input_path))
    } else {
        let payload = fs::read(input_path)?;
        input_bytes = payload.len() as u64;
        let artifact = record_in_memory_input_artifact(input_path, &payload);
        let batch = vec![RawArchiveEntry {
            name: file_name_str.to_owned(),
            payload,
        }];
        process_entry_batch(&batch, options, &mut writer, &mut acc)?;
        Some(artifact)
    };

    if writer.num_chains() == 0 {
        anyhow::bail!(
            "No valid 3D polypeptide chains found in '{}'",
            input_path.display()
        );
    }

    let mut prov = if let Some(ref custom_prov) = options.provenance_override {
        custom_prov.clone()
    } else {
        let inferred_preset = options.preset.unwrap_or_else(|| {
            if lower_name.contains("up000")
                || lower_name.contains("afdb")
                || lower_name.contains("alphafold")
                || lower_name.starts_with("af-")
                || writer
                    .chains
                    .first()
                    .is_some_and(|c| c.source == StructureSource::Af3OrBoltz2)
            {
                ProvenancePreset::AlphaFoldDbV4
            } else {
                ProvenancePreset::WwPdb
            }
        });
        let release = options
            .release_version
            .clone()
            .unwrap_or_else(|| match inferred_preset {
                ProvenancePreset::AlphaFoldDbV4 => "v4".to_owned(),
                ProvenancePreset::WwPdb => "wwpdb".to_owned(),
                _ => "1.0".to_owned(),
            });
        DatasetProvenance::from_preset(inferred_preset, release)
    };
    prov.ingested_at_unix_secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    if let Some(art) = primary_artifact {
        let topology = OwnedInputLineageTopology::SingleStream(art);
        prov.merkle_root_sha256 = topology.compute_merkle_root();
        prov.topology = Some(topology);
    }

    let mut bio_acc = BiologicalContentAccumulator::new();
    for chain in &writer.chains {
        bio_acc.record_sequence(
            chain.seq_hash,
            chain.tax_id,
            &chain.accession,
            chain.span.len.get(),
        );
    }
    prov.biological_content_digest = bio_acc.finalize();

    writer.set_provenance(prov.clone());
    writer.finish(output_path)?;

    let hot_p3d_bytes = fs::metadata(output_path).map_or(0, |m| m.len());
    let pack_p3d_bytes = fs::metadata(p3d_pack_companion_path(output_path)).map_or(0, |m| m.len());
    let output_p3d_bytes = hot_p3d_bytes + pack_p3d_bytes;
    let num_chains = writer.num_chains() as u64;
    #[expect(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        reason = "Mean RMSD in Angstroms fits in f32"
    )]
    let mean_rmsd = if acc.sampled_rmsd_count > 0 {
        (acc.sampled_rmsd_sum / (acc.sampled_rmsd_count as f64)) as f32
    } else {
        0.0
    };

    Ok(P3dIngestReport {
        files_processed: acc.files_processed,
        num_chains,
        num_conformations: acc.num_conformations,
        total_residues: acc.total_residues,
        skipped_entries: acc.skipped_entries,
        deduplicated_pdb_entries: acc.deduplicated_pdb_entries,
        input_bytes,
        output_p3d_bytes,
        elapsed_secs: t0.elapsed().as_secs_f64(),
        sampled_rmsd_count: acc.sampled_rmsd_count,
        mean_backbone_rmsd_angstroms: mean_rmsd,
        max_backbone_rmsd_angstroms: acc.sampled_rmsd_max,
        provenance: prov,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::p3d::format::CrossTableJoinKey;
    use crate::p3d::reader::StructureVaultReader;
    use pvault_3d::nerf::synthesize_ideal_backbone;
    use pvault_core::types::Residue;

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
        let span = ResidueSpan {
            start: MemberPos(0),
            len: NonZeroU16::new(5).unwrap(),
        };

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
                    source: StructureSource::Af3OrBoltz2,
                    mean_plddt: 92,
                    residues: residues.clone(),
                    states_3di: states_3di.clone(),
                    state0_frame: state0_frame.clone(),
                    variants: Vec::new(),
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
}
