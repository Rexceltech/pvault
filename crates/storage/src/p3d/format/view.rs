//! Zero-Copy Verified `.p3d` Pinned Index View (`pvault_storage::p3d::format::view`).

use super::{
    ChainCoverageTier, ChainPriorityRankKey, P3D_HEADER_OFFSET, P3D_MAGIC, P3D_VERSION,
    RawP3dColumnStats, RawP3dHeader, StructuralAccuracyTier, compute_p3d_header_crc32c,
};
use crate::format::{
    HEADER_PAGE_BYTES, IntegrityPolicy, cast_validated_pod_section, compute_sidecar_header_crc32c,
    slice_validated_section, validate_section0_provenance_block,
};
use crate::syncmer_index::SyncmerIndexView;
use pvault_core::packed::packed_5bit_byte_len;
use pvault_core::types::{
    DisulfideSubArenaView, P3dChainId, P3dSectionKind, PV3D_SIDECAR_MAGIC, ProvenanceView,
    RawAssemblyOp, RawChainAssemblyMeta, RawConformationEntry, RawDisulfidePair, RawP3dChainEntry,
    RawRefSeqSegment, RefSegmentTarget, STATE3DI_CHECKPOINT_STRIDE, SidecarHeader, SidecarKind,
    SoaStructure3dView, StructureSource, expected_soa_structure3d_byte_len,
    is_valid_soa_section4_tail_len, validate_chain_ref_segments_bijection,
};

/// Maximum number of `.p3d` chains validated via full $O(N_{\text{chains}})$ relational scan
/// under [`IntegrityPolicy::HeaderOnlyFastOpen`] (`INV-P3D-FAST-OPEN-BOUNDARY`).
///
/// Vaults exceeding this threshold execute $O(1)$ boundary validation (`idx = 0` and `idx = last`)
/// on fast open, reserving the full $O(N_{\text{chains}})$ relational walk for
/// [`IntegrityPolicy::VerifyAllCrc32c`] (`StructureVaultReader::verify_checksums`).
pub const MAX_FAST_OPEN_FULL_VALIDATE_CHAINS: usize = 1_024;

/// Zero-copy, bounds-and-CRC32C-verified view over the pinned index region (`Sections 0..=4` + optional `Section 6`)
/// of a `.p3d` container (`PVAULT32`).
#[derive(Copy, Clone)]
pub struct P3dPinnedIndexView<'a> {
    raw: &'a [u8],
    sidecar_header: &'a SidecarHeader,
    header: &'a RawP3dHeader,
    chains: &'a [RawP3dChainEntry],
    confs: &'a [RawConformationEntry],
    state3di_arena: &'a [u8],
    state3di_checkpoints: &'a [u64],
    state3di_data: &'a [u8],
    metadata_arena: &'a [u8],
    soa_3d: SoaStructure3dView<'a>,
    syncmer_3di_index: Option<SyncmerIndexView<'a>>,
}

impl<'a> P3dPinnedIndexView<'a> {
    /// Validates `.p3d` `SidecarHeader`, `PVAULT32` magic, section alignment/bounds, sort order of `ChainJoinDir`,
    /// `State3DiArena` checkpoints, `SoaStructure3dView`, optional `Syncmer3DiIndex` (Section 6), and CRC32C checksums.
    pub fn parse_and_validate(raw: &'a [u8], policy: IntegrityPolicy) -> anyhow::Result<Self> {
        let (sidecar_header, header) = Self::validate_p3d_headers(raw)?;

        let chains: &'a [RawP3dChainEntry] = Self::cast_pod_section(
            raw,
            header,
            P3dSectionKind::ChainJoinDir,
            header.num_chains,
            policy,
        )?;
        let confs: &'a [RawConformationEntry] = Self::cast_pod_section(
            raw,
            header,
            P3dSectionKind::ConformationDir,
            header.num_conformations,
            policy,
        )?;
        let state3di_arena =
            Self::slice_section(raw, header, P3dSectionKind::State3DiArena, policy)?;
        let metadata_arena =
            Self::slice_section(raw, header, P3dSectionKind::ChainMetadataArena, policy)?;

        let num_chains = usize::try_from(header.num_chains)?;
        let (state3di_checkpoints, state3di_data) =
            Self::split_state3di_arena(state3di_arena, num_chains)?;
        let soa_3d = Self::parse_soa_3d_section(metadata_arena, num_chains)?;

        let syncmer_3di_index = if usize::from(sidecar_header.section_count)
            >= P3dSectionKind::COUNT
            && header.syncmer_3di_descriptor.byte_len > 0
        {
            let syncmer_raw =
                Self::slice_section(raw, header, P3dSectionKind::Syncmer3DiIndex, policy)?;
            SyncmerIndexView::parse_and_validate(syncmer_raw, header.num_chains)?
        } else {
            None
        };

        if policy.should_verify_all() || chains.len() <= MAX_FAST_OPEN_FULL_VALIDATE_CHAINS {
            Self::validate_relational_invariants(
                header,
                chains,
                confs,
                state3di_checkpoints,
                state3di_data,
                &soa_3d,
            )?;
        } else {
            Self::validate_fast_open_boundary_invariants(
                header,
                chains,
                confs,
                state3di_checkpoints,
                state3di_data,
                &soa_3d,
            )?;
        }

        Ok(Self {
            raw,
            sidecar_header,
            header,
            chains,
            confs,
            state3di_arena,
            state3di_checkpoints,
            state3di_data,
            metadata_arena,
            soa_3d,
            syncmer_3di_index,
        })
    }

    fn parse_soa_3d_section(
        metadata_arena: &'a [u8],
        num_chains: usize,
    ) -> anyhow::Result<SoaStructure3dView<'a>> {
        let expected_soa_len = expected_soa_structure3d_byte_len(num_chains);
        let stats_size = core::mem::size_of::<RawP3dColumnStats>();
        let soa_3d =
            SoaStructure3dView::from_bytes(metadata_arena, num_chains).ok_or_else(|| {
                if SoaStructure3dView::detect_legacy_soa_v3_magic(metadata_arena) {
                    anyhow::anyhow!(
                        "Unsupported legacy .p3d v6 Section 4 SoA magic \"PV3DSOA3\" \
                         (expected \"PV3DSOA4\" / P3D_VERSION = {P3D_VERSION} with 64-bit offsets, \
                         PV3DSSB1 disulfides, and PV3DCOF2 direct-metal contacts; rebuild .p3d via \
                         `pvault ingest-3d` or `--raw-p3d`)"
                    )
                } else if SoaStructure3dView::detect_legacy_soa_v2_magic(metadata_arena) {
                    anyhow::anyhow!(
                        "Unsupported legacy .p3d Section 4 SoA magic \"PV3DSOA2\" \
                         (expected \"PV3DSOA4\" / P3D_VERSION = {P3D_VERSION}; rebuild .p3d via \
                         `pvault ingest-3d` or `--raw-p3d`)"
                    )
                } else if SoaStructure3dView::detect_legacy_cofactor_v1_magic(metadata_arena) {
                    anyhow::anyhow!(
                        "Unsupported legacy .p3d Section 4 cofactor sub-arena magic \"PV3DCOF1\" \
                         (expected \"PV3DCOF2\" per-ligand chemistry format; rebuild .p3d via \
                         `pvault ingest-3d` or `--raw-p3d`)"
                    )
                } else {
                    anyhow::anyhow!(
                        "Invalid P3D Section 4 (SoaStructure3dView) header, column offsets, or trailing stats length"
                    )
                }
            })?;
        if !soa_3d.has_cofactor_sub_arena()
            && !soa_3d.has_polymer_gap_sub_arena()
            && !soa_3d.has_assembly_sub_arena()
            && !soa_3d.has_ref_seq_sub_arena()
            && !soa_3d.has_disulfide_sub_arena()
        {
            let valid_tail = metadata_arena
                .len()
                .checked_sub(expected_soa_len)
                .is_some_and(is_valid_soa_section4_tail_len);
            if !valid_tail {
                anyhow::bail!(
                    "P3D Section 4 (SoaStructure3dArena) byte length {} != expected {expected_soa_len} (+{stats_size} or legacy 5184 stats) for {num_chains} chains",
                    metadata_arena.len()
                );
            }
        }
        Ok(soa_3d)
    }

    fn validate_p3d_headers(
        raw: &'a [u8],
    ) -> anyhow::Result<(&'a SidecarHeader, &'a RawP3dHeader)> {
        let header_size = core::mem::size_of::<RawP3dHeader>();
        if raw.len() < HEADER_PAGE_BYTES {
            anyhow::bail!(
                "P3D index buffer too small ({} bytes < {} bytes)",
                raw.len(),
                HEADER_PAGE_BYTES
            );
        }

        let sidecar_header: &'a SidecarHeader = bytemuck::try_from_bytes(&raw[..P3D_HEADER_OFFSET])
            .map_err(|e| anyhow::anyhow!("Unaligned or invalid P3D SidecarHeader: {e}"))?;
        if sidecar_header.sidecar_magic != PV3D_SIDECAR_MAGIC {
            anyhow::bail!(
                "Invalid .p3d SidecarHeader magic: {:?}",
                sidecar_header.sidecar_magic
            );
        }
        if sidecar_header.sidecar_kind != SidecarKind::Structure3d.as_u16() {
            anyhow::bail!(
                "Invalid .p3d SidecarHeader kind: {} (expected {})",
                sidecar_header.sidecar_kind,
                SidecarKind::Structure3d.as_u16()
            );
        }
        let expected_sidecar_crc = compute_sidecar_header_crc32c(sidecar_header);
        if sidecar_header.header_crc32c != expected_sidecar_crc {
            anyhow::bail!(
                "P3D SidecarHeader CRC32C mismatch: expected 0x{expected_sidecar_crc:08x}, got 0x{:08x}",
                sidecar_header.header_crc32c
            );
        }

        let header: &'a RawP3dHeader =
            bytemuck::try_from_bytes(&raw[P3D_HEADER_OFFSET..P3D_HEADER_OFFSET + header_size])
                .map_err(|e| anyhow::anyhow!("Unaligned or invalid RawP3dHeader: {e}"))?;

        if header.magic != P3D_MAGIC || header.version != P3D_VERSION {
            anyhow::bail!(
                "Invalid or outdated .p3d magic/version: magic={:?}, version={} (expected {:?} P3D_VERSION = {P3D_VERSION} / PV3DSOA4; rebuild .p3d via `pvault ingest-3d` or `--raw-p3d`)",
                header.magic,
                header.version,
                P3D_MAGIC
            );
        }
        if u64::from(sidecar_header.expected_num_seqs) != header.num_chains {
            anyhow::bail!(
                "P3D SidecarHeader expected_num_seqs ({}) != RawP3dHeader num_chains ({})",
                sidecar_header.expected_num_seqs,
                header.num_chains
            );
        }

        let sec0 = header.descriptor(P3dSectionKind::Header);
        if sec0.byte_len > 0 {
            let actual_crc = compute_p3d_header_crc32c(header);
            if actual_crc != sec0.crc32c {
                anyhow::bail!(
                    "P3D Section 0 Header CRC32C mismatch: expected 0x{:08x}, got 0x{actual_crc:08x}",
                    sec0.crc32c
                );
            }
            if sidecar_header.payload_crc32c != actual_crc {
                anyhow::bail!(
                    "P3D SidecarHeader payload_crc32c (0x{:08x}) != RawP3dHeader crc32c (0x{actual_crc:08x})",
                    sidecar_header.payload_crc32c
                );
            }
        }
        let _ = validate_section0_provenance_block(raw)?;
        Ok((sidecar_header, header))
    }

    fn split_state3di_arena(
        state3di_arena: &'a [u8],
        num_chains: usize,
    ) -> anyhow::Result<(&'a [u64], &'a [u8])> {
        if num_chains == 0 {
            return Ok((&[], &[]));
        }
        let num_cps = num_chains.div_ceil(STATE3DI_CHECKPOINT_STRIDE);
        let cp_byte_len = num_cps
            .checked_mul(core::mem::size_of::<u64>())
            .ok_or_else(|| anyhow::anyhow!("State3Di checkpoint byte length overflow"))?;
        let cp_aligned_len = (cp_byte_len + 63) & !63;
        if state3di_arena.len() < cp_aligned_len {
            anyhow::bail!(
                "State3DiArena length ({}) < checkpoint table aligned length ({cp_aligned_len})",
                state3di_arena.len()
            );
        }
        let checkpoints: &'a [u64] = bytemuck::try_cast_slice(&state3di_arena[..cp_byte_len])
            .map_err(|e| anyhow::anyhow!("Unaligned State3Di checkpoint table: {e}"))?;
        let data = &state3di_arena[cp_aligned_len..];
        Ok((checkpoints, data))
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "64-bit section offsets and chain ordinals fit in 64-bit host slice indices and u32 chain_ord"
    )]
    fn validate_single_chain_invariants(
        idx: usize,
        chain: &RawP3dChainEntry,
        num_conformations: u64,
        confs: &[RawConformationEntry],
        soa_3d: &SoaStructure3dView<'_>,
    ) -> anyhow::Result<()> {
        if chain.seq_hash().is_none() {
            anyhow::bail!("Chain {idx} has zero SeqHash64");
        }
        if chain.residue_span().is_none() {
            anyhow::bail!("Chain {idx} has invalid canonical span");
        }
        let conf_count = soa_3d.conf_count(idx);
        let conf_start = chain.first_conf_id as usize;
        let conf_end = u64::from(chain.first_conf_id) + u64::from(conf_count);
        if conf_count == 0 || conf_end > num_conformations {
            anyhow::bail!(
                "Chain {idx} conformation range {}..{conf_end} invalid for num_conformations {num_conformations}",
                chain.first_conf_id
            );
        }
        let chain_ord = idx as u32;
        let state0_conf = &confs[conf_start];
        if state0_conf.seq_id != chain_ord || !state0_conf.is_reference_state() {
            anyhow::bail!(
                "Chain {idx} first conformation {} is not a valid ReferenceState0 for chain {chain_ord}",
                chain.first_conf_id
            );
        }
        for var_conf in &confs[conf_start + 1..conf_end as usize] {
            if var_conf.seq_id != chain_ord || var_conf.parent_conf_id != chain.first_conf_id {
                anyhow::bail!(
                    "Chain {idx} variant conformation has invalid seq_id ({}) or parent_conf_id ({})",
                    var_conf.seq_id,
                    var_conf.parent_conf_id
                );
            }
        }
        let ref_segs = soa_3d.chain_ref_segments(idx);
        if !ref_segs.is_empty()
            && !validate_chain_ref_segments_bijection(
                ref_segs,
                usize::from(chain.span_len),
                soa_3d.chain_gap_runs(idx),
            )
        {
            anyhow::bail!(
                "Chain {idx} has invalid PV3DREF1 segment bijection for span_len {}",
                chain.span_len
            );
        }
        let span_len = chain.span_len;
        for pair in soa_3d.chain_intra_disulfide_pairs(idx) {
            if pair.res_i >= pair.res_j || pair.res_j >= span_len {
                anyhow::bail!(
                    "Chain {idx} has out-of-bounds PV3DSSB1 intra-chain pair ({}, {}) for span_len {span_len}",
                    pair.res_i,
                    pair.res_j
                );
            }
        }
        for &pos in soa_3d.chain_interchain_disulfide_positions(idx) {
            if pos >= span_len {
                anyhow::bail!(
                    "Chain {idx} has out-of-bounds PV3DSSB1 inter-chain position {pos} for span_len {span_len}"
                );
            }
        }
        for lig in soa_3d.chain_ligand_entries_iter(idx) {
            if lig.contact_positions.last().is_some_and(|&p| p >= span_len) {
                anyhow::bail!(
                    "Chain {idx} has out-of-bounds PV3DCOF2 contact position for span_len {span_len}"
                );
            }
            if lig
                .direct_metal_contact_positions
                .last()
                .is_some_and(|&p| p >= span_len)
            {
                anyhow::bail!(
                    "Chain {idx} has out-of-bounds PV3DCOF2 direct_metal_contact_position for span_len {span_len}"
                );
            }
        }
        Ok(())
    }

    /// Validates $O(1)$ boundary relational invariants (`idx = 0`, `idx = chains.len() - 1`,
    /// first/last `state3di_checkpoints`, and global sort order) under `IntegrityPolicy::HeaderOnlyFastOpen`
    /// when `chains.len() > MAX_FAST_OPEN_FULL_VALIDATE_CHAINS` (`INV-P3D-FAST-OPEN-BOUNDARY`).
    #[expect(
        clippy::cast_possible_truncation,
        reason = "64-bit checkpoint offsets fit in 64-bit host slice indices"
    )]
    fn validate_fast_open_boundary_invariants(
        header: &RawP3dHeader,
        chains: &[RawP3dChainEntry],
        confs: &[RawConformationEntry],
        state3di_checkpoints: &[u64],
        state3di_data: &[u8],
        soa_3d: &SoaStructure3dView<'_>,
    ) -> anyhow::Result<()> {
        let Some((first_chain, last_chain)) = chains.first().zip(chains.last()) else {
            return Ok(());
        };
        let last_idx = chains.len() - 1;
        Self::validate_single_chain_invariants(
            0,
            first_chain,
            header.num_conformations,
            confs,
            soa_3d,
        )?;
        let first_cp = state3di_checkpoints
            .first()
            .copied()
            .ok_or_else(|| anyhow::anyhow!("Missing State3Di checkpoint 0 for chain 0"))?
            as usize;
        if first_cp != 0 {
            anyhow::bail!("State3Di checkpoint 0 mismatch: expected 0, got {first_cp}");
        }
        let first_s3di_bytes = packed_5bit_byte_len(first_chain.span_len as usize);
        if first_s3di_bytes > state3di_data.len() {
            anyhow::bail!(
                "Chain 0 State3Di slice end ({first_s3di_bytes}) exceeds State3Di data len {}",
                state3di_data.len()
            );
        }

        if last_idx > 0 {
            Self::validate_single_chain_invariants(
                last_idx,
                last_chain,
                header.num_conformations,
                confs,
                soa_3d,
            )?;
            let last_cp_idx = last_idx / STATE3DI_CHECKPOINT_STRIDE;
            let last_cp_base = last_cp_idx * STATE3DI_CHECKPOINT_STRIDE;
            let mut tail_offset =
                state3di_checkpoints
                    .get(last_cp_idx)
                    .copied()
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "Missing State3Di checkpoint {last_cp_idx} for chain {last_idx}"
                        )
                    })? as usize;
            for c in &chains[last_cp_base..=last_idx] {
                tail_offset = tail_offset.saturating_add(packed_5bit_byte_len(c.span_len as usize));
            }
            if tail_offset > state3di_data.len() {
                anyhow::bail!(
                    "Chain {last_idx} State3Di slice end ({tail_offset}) exceeds State3Di data len {}",
                    state3di_data.len()
                );
            }
            let first_key = (
                first_chain.seq_hash64,
                first_chain.span_start,
                first_chain.span_len,
            );
            let last_key = (
                last_chain.seq_hash64,
                last_chain.span_start,
                last_chain.span_len,
            );
            if last_key < first_key {
                anyhow::bail!(
                    "ChainJoinDir is not sorted between index 0 and {last_idx}: {last_key:?} < {first_key:?}"
                );
            }
        }
        Ok(())
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "64-bit section offsets and chain ordinals fit in 64-bit host slice indices and u32 chain_ord"
    )]
    fn validate_relational_invariants(
        header: &RawP3dHeader,
        chains: &[RawP3dChainEntry],
        confs: &[RawConformationEntry],
        state3di_checkpoints: &[u64],
        state3di_data: &[u8],
        soa_3d: &SoaStructure3dView<'_>,
    ) -> anyhow::Result<()> {
        let mut expected_3di_offset = 0usize;
        for (idx, chain) in chains.iter().enumerate() {
            if idx % STATE3DI_CHECKPOINT_STRIDE == 0 {
                let cp_idx = idx / STATE3DI_CHECKPOINT_STRIDE;
                let cp_val = state3di_checkpoints.get(cp_idx).copied().ok_or_else(|| {
                    anyhow::anyhow!("Missing State3Di checkpoint {cp_idx} for chain {idx}")
                })? as usize;
                if cp_val != expected_3di_offset {
                    anyhow::bail!(
                        "State3Di checkpoint {cp_idx} mismatch: expected {expected_3di_offset}, got {cp_val}"
                    );
                }
            }
            let s3di_bytes = packed_5bit_byte_len(chain.span_len as usize);
            expected_3di_offset = expected_3di_offset.saturating_add(s3di_bytes);
            if expected_3di_offset > state3di_data.len() {
                anyhow::bail!(
                    "Chain {idx} State3Di slice end ({expected_3di_offset}) exceeds State3Di data len {}",
                    state3di_data.len()
                );
            }
            Self::validate_single_chain_invariants(
                idx,
                chain,
                header.num_conformations,
                confs,
                soa_3d,
            )?;
            if idx > 0 {
                let prev = &chains[idx - 1];
                let prev_key = (prev.seq_hash64, prev.span_start, prev.span_len);
                let curr_key = (chain.seq_hash64, chain.span_start, chain.span_len);
                if curr_key < prev_key {
                    anyhow::bail!(
                        "ChainJoinDir is not sorted at index {idx}: {curr_key:?} < {prev_key:?}"
                    );
                }
            }
        }
        Ok(())
    }

    /// Reconstructs a `P3dPinnedIndexView` in $O(1)$ without re-hashing CRC32C from validated index bytes.
    #[must_use]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "64-bit section offsets and SoaStructure3dView header were already verified at open time"
    )]
    pub fn from_validated(raw: &'a [u8]) -> Self {
        let header_size = core::mem::size_of::<RawP3dHeader>();
        let sidecar_header: &'a SidecarHeader = bytemuck::from_bytes(&raw[..P3D_HEADER_OFFSET]);
        let header: &'a RawP3dHeader =
            bytemuck::from_bytes(&raw[P3D_HEADER_OFFSET..P3D_HEADER_OFFSET + header_size]);
        let slice_fast = |kind: P3dSectionKind| -> &'a [u8] {
            let desc = header.descriptor(kind);
            let start = desc.offset as usize;
            let len = desc.byte_len as usize;
            if len == 0 {
                &[]
            } else {
                &raw[start..start + len]
            }
        };

        let chain_bytes = slice_fast(P3dSectionKind::ChainJoinDir);
        let chains: &'a [RawP3dChainEntry] = if chain_bytes.is_empty() {
            &[]
        } else {
            bytemuck::cast_slice(chain_bytes)
        };

        let conf_bytes = slice_fast(P3dSectionKind::ConformationDir);
        let confs: &'a [RawConformationEntry] = if conf_bytes.is_empty() {
            &[]
        } else {
            bytemuck::cast_slice(conf_bytes)
        };

        let state3di_arena = slice_fast(P3dSectionKind::State3DiArena);
        let num_chains = header.num_chains as usize;
        let (state3di_checkpoints, state3di_data) = if num_chains == 0 {
            (&[][..], &[][..])
        } else {
            let num_cps = num_chains.div_ceil(STATE3DI_CHECKPOINT_STRIDE);
            let cp_byte_len = num_cps * core::mem::size_of::<u64>();
            let cp_aligned_len = (cp_byte_len + 63) & !63;
            (
                bytemuck::cast_slice(&state3di_arena[..cp_byte_len]),
                &state3di_arena[cp_aligned_len..],
            )
        };
        let metadata_arena = slice_fast(P3dSectionKind::ChainMetadataArena);
        let soa_3d = SoaStructure3dView::from_validated_bytes(metadata_arena, num_chains)
            .unwrap_or_else(SoaStructure3dView::empty);
        let syncmer_3di_index = if usize::from(sidecar_header.section_count)
            >= P3dSectionKind::COUNT
            && header.syncmer_3di_descriptor.byte_len > 0
        {
            let syncmer_raw = slice_fast(P3dSectionKind::Syncmer3DiIndex);
            SyncmerIndexView::from_validated(syncmer_raw)
        } else {
            None
        };

        Self {
            raw,
            sidecar_header,
            header,
            chains,
            confs,
            state3di_arena,
            state3di_checkpoints,
            state3di_data,
            metadata_arena,
            soa_3d,
            syncmer_3di_index,
        }
    }

    fn slice_section(
        raw: &'a [u8],
        header: &RawP3dHeader,
        kind: P3dSectionKind,
        policy: IntegrityPolicy,
    ) -> anyhow::Result<&'a [u8]> {
        slice_validated_section(
            raw,
            header.descriptor(kind),
            kind.as_usize(),
            kind.name(),
            policy,
        )
    }

    fn cast_pod_section<T: bytemuck::Pod>(
        raw: &'a [u8],
        header: &RawP3dHeader,
        kind: P3dSectionKind,
        expected_count: u64,
        policy: IntegrityPolicy,
    ) -> anyhow::Result<&'a [T]> {
        cast_validated_pod_section(
            raw,
            header.descriptor(kind),
            kind.as_usize(),
            kind.name(),
            expected_count,
            policy,
        )
    }

    #[inline]
    #[must_use]
    pub const fn raw_bytes(&self) -> &'a [u8] {
        self.raw
    }

    #[inline]
    #[must_use]
    pub const fn sidecar_header(&self) -> &'a SidecarHeader {
        self.sidecar_header
    }

    #[inline]
    #[must_use]
    pub const fn header(&self) -> &'a RawP3dHeader {
        self.header
    }

    #[inline]
    #[must_use]
    pub const fn chains(&self) -> &'a [RawP3dChainEntry] {
        self.chains
    }

    #[inline]
    #[must_use]
    pub const fn confs(&self) -> &'a [RawConformationEntry] {
        self.confs
    }

    #[inline]
    #[must_use]
    pub const fn state3di_arena(&self) -> &'a [u8] {
        self.state3di_arena
    }

    #[inline]
    #[must_use]
    pub const fn state3di_checkpoints(&self) -> &'a [u64] {
        self.state3di_checkpoints
    }

    #[inline]
    #[must_use]
    pub const fn state3di_data(&self) -> &'a [u8] {
        self.state3di_data
    }

    /// Returns the relative byte spans (`checkpoints_span`, `state3di_data_span`) inside
    /// `P3dSectionKind::State3DiArena` (`INV-MADVISE-STARTUP-BUDGET-3`).
    #[inline]
    #[must_use]
    pub fn state3di_arena_relative_spans(
        &self,
    ) -> (core::ops::Range<usize>, core::ops::Range<usize>) {
        let sec_len = self.state3di_arena.len();
        let num_chains = usize::try_from(self.header.num_chains).unwrap_or(0);
        if sec_len == 0 || num_chains == 0 {
            return (0..0, 0..0);
        }
        let num_cps = num_chains.div_ceil(STATE3DI_CHECKPOINT_STRIDE);
        let cp_byte_len = num_cps.saturating_mul(core::mem::size_of::<u64>());
        let cp_aligned_len = ((cp_byte_len + 63) & !63).min(sec_len);
        (0..cp_aligned_len, cp_aligned_len..sec_len)
    }

    #[inline]
    #[must_use]
    pub const fn metadata_arena(&self) -> &'a [u8] {
        self.metadata_arena
    }

    #[inline]
    #[must_use]
    pub const fn soa_3d(&self) -> SoaStructure3dView<'a> {
        self.soa_3d
    }

    #[inline]
    #[must_use]
    pub const fn syncmer_3di_index(&self) -> Option<SyncmerIndexView<'a>> {
        self.syncmer_3di_index
    }

    #[inline]
    #[must_use]
    pub fn chain_entry(&self, chain_id: P3dChainId) -> Option<&'a RawP3dChainEntry> {
        self.chains.get(chain_id.get() as usize)
    }

    /// Returns the number of shared assembly entries stored in Section 4 `PV3DASM2` (`0` when absent).
    #[inline]
    #[must_use]
    pub const fn assembly_entry_count(&self) -> usize {
        self.soa_3d.assembly_entry_count()
    }

    /// Returns the $O(1)$ per-chain [`RawChainAssemblyMeta`] from `PV3DASM2` (`None` when absent).
    #[inline]
    #[must_use]
    pub fn chain_assembly_meta(&self, chain_id: P3dChainId) -> Option<RawChainAssemblyMeta> {
        self.soa_3d.chain_assembly_meta(chain_id.get() as usize)
    }

    /// Returns the $O(1)$ shared `PV3DASM2` entry ordinal for `chain_id` (`None` when absent/monomer).
    #[inline]
    #[must_use]
    pub fn assembly_entry_id(&self, chain_id: P3dChainId) -> Option<u32> {
        self.soa_3d.assembly_entry_id(chain_id.get() as usize)
    }

    /// Returns the $O(1)$ zero-copy slice of [`RawAssemblyOp`]s for shared `entry_id` (`&[]` when invalid).
    #[inline]
    #[must_use]
    pub fn assembly_ops_for_entry(&self, entry_id: u32) -> &'a [RawAssemblyOp] {
        self.soa_3d.assembly_ops_for_entry(entry_id)
    }

    /// Returns the $O(1)$ zero-copy slice of [`RawAssemblyOp`]s for `chain_id` from `PV3DASM2` (`&[]` when absent).
    #[inline]
    #[must_use]
    pub fn assembly_ops_for_chain(&self, chain_id: P3dChainId) -> &'a [RawAssemblyOp] {
        self.soa_3d.assembly_ops_for_chain(chain_id.get() as usize)
    }

    /// Resolves `chain_idx`'s 5-bit packed `State3Di` byte offset in `state3di_data` in $O(1)$ time
    /// via `state3di_checkpoints` (`64`-chain stride, `INV-P3-3DI-ARENA`).
    #[inline]
    #[must_use]
    pub fn state3di_offset(&self, chain_idx: usize) -> Option<usize> {
        if chain_idx >= self.chains.len() {
            return None;
        }
        let cp_idx = chain_idx / STATE3DI_CHECKPOINT_STRIDE;
        let base_idx = cp_idx * STATE3DI_CHECKPOINT_STRIDE;
        let mut off = usize::try_from(*self.state3di_checkpoints.get(cp_idx)?).ok()?;
        for c in &self.chains[base_idx..chain_idx] {
            off = off.saturating_add(packed_5bit_byte_len(c.span_len as usize));
        }
        Some(off)
    }

    /// Returns the zero-copy 5-bit packed `State3Di` byte slice for `chain_idx` in $O(1)$ time (`INV-P3-3DI-ARENA`).
    #[inline]
    #[must_use]
    pub fn state3di_slice_for_chain(&self, chain_idx: usize) -> Option<&'a [u8]> {
        let chain = self.chains.get(chain_idx)?;
        let byte_len = packed_5bit_byte_len(chain.span_len as usize);
        let off = self.state3di_offset(chain_idx)?;
        self.state3di_data.get(off..off.checked_add(byte_len)?)
    }

    /// Returns the zero-copy 5-bit packed `State3Di` byte slice and residue length for `chain_id`
    /// directly from this pre-validated view in $O(1)$ time (`INV-P3D-VALIDATED-VIEW-O1`).
    #[inline]
    pub fn chain_3di_packed(&self, chain_id: P3dChainId) -> anyhow::Result<(&'a [u8], usize)> {
        let c_idx = chain_id.get() as usize;
        let entry = self
            .chain_entry(chain_id)
            .ok_or_else(|| anyhow::anyhow!("Invalid P3dChainId {}", chain_id.get()))?;
        let len = entry.span_len as usize;
        if len == 0 {
            return Ok((&[], 0));
        }
        let slice = self
            .state3di_slice_for_chain(c_idx)
            .ok_or_else(|| anyhow::anyhow!("P3D State3Di slice out of bounds"))?;
        Ok((slice, len))
    }

    /// Returns `true` when Section 4 contains a `PV3DREF1` Segment-Aware Reference Sequence Sub-Arena.
    #[inline]
    #[must_use]
    pub const fn has_ref_seq_sub_arena(&self) -> bool {
        self.soa_3d.has_ref_seq_sub_arena()
    }

    /// Returns `true` when Section 4 contains a `PV3DSSB1` Authoritative Disulfide Sub-Arena.
    #[inline]
    #[must_use]
    pub const fn has_disulfide_sub_arena(&self) -> bool {
        self.soa_3d.has_disulfide_sub_arena()
    }

    /// Returns the zero-copy `PV3DSSB1` sub-arena view when present.
    #[inline]
    #[must_use]
    pub const fn disulfide_sub_arena(&self) -> Option<DisulfideSubArenaView<'a>> {
        if self.soa_3d.has_disulfide_sub_arena() {
            Some(self.soa_3d.disulfide_sub_arena())
        } else {
            None
        }
    }

    /// Returns `(intra_chain_pairs, inter_chain_positions)` from `PV3DSSB1` for `chain_id`
    /// (`(&[], &[])` when absent).
    #[inline]
    #[must_use]
    pub fn chain_disulfides(&self, chain_id: P3dChainId) -> (&'a [RawDisulfidePair], &'a [u16]) {
        self.soa_3d.chain_disulfides(chain_id.get() as usize)
    }

    /// Returns authoritative intra-chain disulfide pairs from `PV3DSSB1` for `chain_id` (`&[]` when absent).
    #[inline]
    #[must_use]
    pub fn chain_intra_disulfide_pairs(&self, chain_id: P3dChainId) -> &'a [RawDisulfidePair] {
        self.soa_3d
            .chain_intra_disulfide_pairs(chain_id.get() as usize)
    }

    /// Returns authoritative inter-chain disulfide Cys positions from `PV3DSSB1` for `chain_id` (`&[]` when absent).
    #[inline]
    #[must_use]
    pub fn chain_interchain_disulfide_positions(&self, chain_id: P3dChainId) -> &'a [u16] {
        self.soa_3d
            .chain_interchain_disulfide_positions(chain_id.get() as usize)
    }

    /// Returns the zero-copy `PV3DREF1` [`RawRefSeqSegment`] slice for `chain_id` (`&[]` on linear chains).
    #[inline]
    #[must_use]
    pub fn chain_ref_segments(&self, chain_id: P3dChainId) -> &'a [RawRefSeqSegment] {
        self.soa_3d.chain_ref_segments(chain_id.get() as usize)
    }

    /// Returns a zero-allocation iterator of sorted `P3dChainId` (`u32`) ordinals referencing `acc`
    /// in `PV3DREF1`'s reverse accession index ($O(\log M)$).
    #[inline]
    pub fn chain_ids_for_ref_accession(&self, acc: &str) -> impl Iterator<Item = u32> + 'a {
        self.soa_3d.chain_ids_for_ref_accession(acc)
    }

    /// Returns `true` iff `acc` appears in `PV3DREF1`'s reverse accession index ($O(\log M)$).
    #[inline]
    #[must_use]
    pub fn contains_ref_accession(&self, acc: &str) -> bool {
        self.soa_3d.contains_ref_accession(acc)
    }

    /// Returns the target-accession modeled atom count for `chain_id` (`span_len` on linear chains,
    /// or summed `PV3DREF1` segment lengths matching `target` on chimeric chains).
    #[inline]
    #[must_use]
    pub fn effective_target_atom_len(
        &self,
        chain_id: P3dChainId,
        target: RefSegmentTarget<'_>,
    ) -> u16 {
        let c_idx = chain_id.get() as usize;
        let raw_span_len = self.chains.get(c_idx).map_or(0, |e| e.span_len);
        self.soa_3d
            .effective_target_atom_len(c_idx, raw_span_len, target)
    }

    /// Computes the $O(1)$ zero-copy [`ChainPriorityRankKey`] for `cid` directly from this
    /// pre-validated [`P3dPinnedIndexView`] (`INV-P3D-COVERAGE-TIER-PRIORITY`, `INV-P3D-VALIDATED-VIEW-O1`).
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
        self.chain_priority_key_for_target(cid, target_seq_len, RefSegmentTarget::PrimaryAccession)
    }

    /// Target-accession-aware sibling of [`Self::chain_priority_key`]: evaluates chimeric `PV3DREF1`
    /// chains by their target-accession modeled atom count (`effective_target_atom_len`) instead of
    /// total chimeric polymer length (preventing fused partners like T4L from inflating coverage).
    #[inline]
    #[must_use]
    pub fn chain_priority_key_for_target(
        &self,
        cid: P3dChainId,
        target_seq_len: Option<u16>,
        target: RefSegmentTarget<'_>,
    ) -> ChainPriorityRankKey {
        let c_idx = cid.get() as usize;
        let src = self
            .soa_3d
            .source(c_idx)
            .unwrap_or(StructureSource::AfdbSwissProt);
        let span_len = self.effective_target_atom_len(cid, target);
        let coverage_tier = ChainCoverageTier::from_lengths(span_len, target_seq_len);
        let exact_len_mismatch = u8::from(target_seq_len.is_some_and(|tl| span_len != tl));
        let (accuracy_tier, quality_key, secondary_quality_penalty): (
            StructuralAccuracyTier,
            u16,
            u8,
        ) = if src.is_experimental() {
            let r = self.soa_3d.resolution_hundredths_at(c_idx);
            let (acc, qk) = StructuralAccuracyTier::from_modality_quality(true, r, None);
            let mean_b_h = self.soa_3d.mean_plddt_q(c_idx);
            let sec = if mean_b_h == 0 {
                255
            } else {
                mean_b_h.min(254)
            };
            (acc, qk, sec)
        } else {
            let mean_p = self.soa_3d.mean_plddt_q(c_idx);
            let (acc, _) = StructuralAccuracyTier::from_modality_quality(
                false,
                0,
                (mean_p <= 100).then_some(mean_p),
            );
            let qk = if mean_p <= 100 {
                u16::from(100 - mean_p)
            } else {
                u16::MAX
            };
            let min_p = self.soa_3d.min_plddt_q(c_idx);
            let sec = if min_p <= 100 { 100 - min_p } else { 255 };
            (acc, qk, sec)
        };
        ChainPriorityRankKey {
            coverage_tier,
            accuracy_tier,
            source_rank: src.priority_rank(),
            exact_len_mismatch,
            quality_key,
            secondary_quality_penalty,
            neg_span_len: std::cmp::Reverse(span_len),
            chain_id: cid.get(),
        }
    }

    /// Returns the zero-copy [`ProvenanceView`] decoded from Section 0 (`31,744..32,768`),
    /// or `None` if the `.p3d` vault is unstamped (`magic == [0u8; 8]`).
    #[inline]
    #[must_use]
    pub fn provenance_view(&self) -> Option<ProvenanceView<'a>> {
        validate_section0_provenance_block(self.raw).ok().flatten()
    }
}
