//! Zero-Redecode `.p3d` Vault Merge Pipeline (`pvault_ingest::p3d_ingest::merge`).

use super::chain_assembly::{
    P3dIngestOptions, P3dIngestReport, ensure_output_does_not_alias_inputs,
    infer_source_from_path_hint, resolve_ingest_provenance,
};
use super::sifts::SiftsCrossRefTable;
use pvault_3d::dssp::compute_dssp_secondary_structure_with_gaps;
use pvault_3d::nerf::AnchoredTorsionFrame;
use pvault_3d::state3di::extract_3di_sequence_with_gaps;
use pvault_core::packed::pack_3di_5bit;
use pvault_core::types::{
    ASM_OP_BIOMT_ASSEMBLY1, CanonicalSpan0, DatasetProvenance, LicenseKind, P3D_NO_ASSEMBLY_ENTRY,
    P3dChainId, P3dSectionKind, RawAssemblyOp, RawChainAssemblyMeta, SeqId, State3Di,
    StructureSource,
};
use pvault_storage::backend::{AccessPatternHint, VaultStorage};
use pvault_storage::format::{p3d_companion_quartet_paths, p3d_pack_companion_path};
use pvault_storage::p3d::format::{P3dChainInput, P3dVariantInput};
use pvault_storage::p3d::reader::StructureVaultReader;
use pvault_storage::p3d::writer::{
    PreEncodedConformationFrame, PreparedP3dChain, StructureVaultWriter,
    quantize_secondary_structure_pcts,
};
use pvault_storage::spool::lookup_or_hash_input_artifact;
use rayon::prelude::*;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

const MERGE_DSSP_BATCH_SIZE: usize = 4_096;

struct ScopedP3dMergeSequentialGuard {
    reader: StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
}

impl ScopedP3dMergeSequentialGuard {
    fn new(reader: StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>) -> Self {
        reader
            .storage()
            .advise_pack_access(AccessPatternHint::Sequential);
        reader
            .metadata()
            .advise_cold_pack_access(AccessPatternHint::Sequential);
        Self { reader }
    }

    #[inline]
    const fn reader(&self) -> &StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage> {
        &self.reader
    }
}

impl Drop for ScopedP3dMergeSequentialGuard {
    fn drop(&mut self) {
        self.reader.storage().advise_pack_dontneed(0, usize::MAX);
        self.reader
            .storage()
            .advise_pack_access(AccessPatternHint::RestoreRandom);
        self.reader
            .metadata()
            .advise_cold_pack_access(AccessPatternHint::RestoreRandom);
    }
}

pub(super) fn is_conformation_dir_strictly_monotonic(
    confs: &[pvault_core::types::RawConformationEntry],
    expected_payload_bytes: u64,
) -> bool {
    let mut cursor = 64u64;
    for conf in confs {
        if conf.frame_offset != cursor {
            return false;
        }
        let len = u64::from(conf.total_frame_byte_len());
        if len == 0 {
            return false;
        }
        let Some(next) = cursor.checked_add(len) else {
            return false;
        };
        cursor = next;
    }
    cursor == 64u64.saturating_add(expected_payload_bytes)
}

fn build_pre_encoded_chain_confs(
    reader: &StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
    entry: &pvault_core::types::RawP3dChainEntry,
    conf_count: u16,
    confs: &[pvault_core::types::RawConformationEntry],
    chain_source: StructureSource,
) -> anyhow::Result<Vec<PreEncodedConformationFrame>> {
    let conf_range = entry.conf_id_range(conf_count);
    let start = conf_range.start as usize;
    let end = conf_range.end as usize;
    let slice = confs
        .get(start..end)
        .ok_or_else(|| anyhow::anyhow!("Conformation range {start}..{end} out of bounds"))?;
    let mut out = Vec::with_capacity(slice.len());
    for (idx, vc) in slice.iter().enumerate() {
        let extent = vc
            .frame_extent()
            .ok_or_else(|| anyhow::anyhow!("Invalid conformation frame_extent at index {idx}"))?;
        let bytes = reader.storage().fetch_extent(extent)?;
        out.push(PreEncodedConformationFrame {
            condition_dict_id: if idx == 0 { 0 } else { vc.condition_dict_id },
            source: if idx == 0 {
                chain_source
            } else {
                vc.source().unwrap_or(chain_source)
            },
            mean_quality_q: vc.mean_quality_q,
            bytes,
        });
    }
    Ok(out)
}

fn prepare_multi_conf_merged_chain(
    reader: &StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
    cid: P3dChainId,
    entry: &pvault_core::types::RawP3dChainEntry,
    conf_count: u16,
    confs: &[pvault_core::types::RawConformationEntry],
    source: StructureSource,
    license: LicenseKind,
) -> anyhow::Result<PreparedP3dChain> {
    let resolved = reader.load_chain(cid)?;
    let conf_range = entry.conf_id_range(conf_count);
    let var_confs = &confs[(conf_range.start as usize) + 1..conf_range.end as usize];
    let variants = resolved
        .ensemble
        .variant_deltas
        .into_iter()
        .zip(var_confs)
        .map(|(delta, vc)| P3dVariantInput {
            delta,
            condition_dict_id: vc.condition_dict_id,
            source: vc.source().unwrap_or(source),
            mean_quality_q: vc.mean_quality_q,
        })
        .collect();

    let seqres_full_len = resolved.seqres_full_len;
    let seqres_n_lead = resolved.seqres_n_lead;
    let release_date = resolved.release_date;
    let ref_segments = resolved.ref_segments;
    let ligand_contacts = resolved.ligand_contacts;
    let disulfide_pairs = resolved.disulfide_pairs;
    let interchain_disulfide_positions = resolved.interchain_disulfide_positions;
    Ok(StructureVaultWriter::prepare_chain_input_with_license(
        P3dChainInput {
            accession: resolved.accession,
            secondary_accession: resolved.secondary_accession,
            description: resolved.description,
            tax_id: resolved.tax_id,
            residues: resolved.residues,
            span: resolved.span,
            resolution: resolved.resolution,
            source,
            col0_quality_q: resolved.col0_quality_q,
            col1_worst_quality_q: resolved.col1_worst_quality_q,
            states_3di: resolved.states_3di,
            state0_frame: resolved.ensemble.state0,
            variants,
            bound_cofactors: resolved.bound_cofactors,
            cofactor_contact_positions: resolved.cofactor_contact_positions,
        },
        Some(license),
    )?
    .with_release_date(release_date)
    .with_seqres_metrics(seqres_full_len, seqres_n_lead)
    .with_ref_segments(ref_segments)
    .with_ligand_contacts(ligand_contacts)
    .with_disulfides(disulfide_pairs, interchain_disulfide_positions))
}

struct PreMergeChainState<'a> {
    orig_termini: Option<pvault_core::types::SequenceTermini>,
    raw_source: StructureSource,
    pre_sifts_span: CanonicalSpan0,
    pre_sifts_sec: Option<&'a str>,
    pre_sifts_desc: &'a str,
}

fn resolve_merged_chain_termini(
    prepared: &mut PreparedP3dChain,
    pre: &PreMergeChainState<'_>,
    ref_table: Option<&pvault_storage::metadata::UniProtReferenceTable>,
) {
    let sifts_changed = prepared.span != pre.pre_sifts_span
        || prepared.secondary_accession.as_deref() != pre.pre_sifts_sec
        || prepared.description != pre.pre_sifts_desc;
    let ref_matches = ref_table.is_some_and(|rt| {
        rt.lookup_p3d_chain(
            &prepared.accession,
            prepared.secondary_accession.as_deref(),
            &prepared.description,
        )
        .is_some()
    });
    if let Some(prev) = pre.orig_termini
        && !sifts_changed
        && prepared.source == pre.raw_source
        && !ref_matches
    {
        prepared.common.termini = prev;
    } else {
        prepared.common.resolve_termini_with_ref(ref_table);
    }
}

struct ZeroRedecodeChainCtx {
    cid: P3dChainId,
    c_idx: usize,
    seq_hash: pvault_core::types::SeqHash64,
    span: CanonicalSpan0,
    source: StructureSource,
    license: LicenseKind,
    orig_termini: Option<pvault_core::types::SequenceTermini>,
}

fn build_zero_redecode_merged_chain(
    reader: &StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
    entry: &pvault_core::types::RawP3dChainEntry,
    ctx: &ZeroRedecodeChainCtx,
) -> anyhow::Result<PreparedP3dChain> {
    let view = reader.index_view();
    let soa = view.soa_3d();
    let conf_count = soa.conf_count(ctx.c_idx);
    let pre_encoded_confs =
        build_pre_encoded_chain_confs(reader, entry, conf_count, view.confs(), ctx.source)?;
    let (packed_3di_slice, _) = reader.chain_3di_packed(ctx.cid)?;
    let residues = reader.unpack_chain_residues(ctx.cid)?;
    let cid_u32 = ctx.cid.get();
    let sid =
        SeqId::new(cid_u32).ok_or_else(|| anyhow::anyhow!("Invalid SeqId for chain {cid_u32}"))?;
    let (accession, description) = reader
        .metadata()
        .get_header(sid)
        .unwrap_or_else(|_| (format!("chain_{cid_u32}"), String::new()));

    let (seqres_full_len, seqres_n_lead) = view
        .confs()
        .get(entry.first_conf_id as usize)
        .map_or((0, 0), |c0| (c0.seqres_full_len(), c0.seqres_n_lead()));

    Ok(PreparedP3dChain {
        common: pvault_storage::p3d::P3dChainCommon {
            accession,
            secondary_accession: reader.secondary_accession(ctx.cid).map(str::to_owned),
            description,
            tax_id: reader.metadata().seq_tax_id(sid),
            seq_hash: ctx.seq_hash,
            span: ctx.span,
            full_chain_len: 0,
            seqres_full_len,
            seqres_n_lead,
            termini: ctx
                .orig_termini
                .unwrap_or(pvault_core::types::SequenceTermini::NONE),
            resolution: soa.resolution(ctx.c_idx),
            release_date: soa.release_date(ctx.c_idx),
            source: ctx.source,
            license: ctx.license,
            col0_quality_q: soa.mean_plddt_q(ctx.c_idx),
            col1_worst_quality_q: soa.min_plddt_q(ctx.c_idx),
            helix_pct_q: soa.helix_pct_q(ctx.c_idx),
            sheet_pct_q: soa.sheet_pct_q(ctx.c_idx),
            coil_pct_q: soa.coil_pct_q(ctx.c_idx),
            packed_3di: packed_3di_slice.to_vec(),
            residues,
            bound_cofactors: soa.chain_cofactors(ctx.c_idx),
            cofactor_contact_positions: soa.chain_cofactor_contact_positions_union(ctx.c_idx),
            ligand_contacts: soa
                .chain_ligand_entries_iter(ctx.c_idx)
                .map(pvault_core::types::P3dLigandContactInput::from_entry)
                .collect(),
            disulfide_pairs: soa.chain_intra_disulfide_pairs(ctx.c_idx).to_vec(),
            interchain_disulfide_positions: soa
                .chain_interchain_disulfide_positions(ctx.c_idx)
                .to_vec(),
            gap_runs: soa.chain_gap_runs(ctx.c_idx).to_vec(),
            assembly_meta: RawChainAssemblyMeta::EMPTY,
            assembly_entry_id: P3D_NO_ASSEMBLY_ENTRY,
            ref_segments: soa.chain_ref_segments(ctx.c_idx).to_vec(),
        },
        state0: pvault_storage::p3d::PreparedState0Payload::PreEncodedConfs(pre_encoded_confs),
        num_conformations: u64::from(conf_count),
    })
}

struct MergeVaultChainSink<'a> {
    writer: &'a mut StructureVaultWriter,
    sifts: &'a SiftsCrossRefTable,
    total_residues: &'a mut u64,
    num_conformations: &'a mut u64,
    preserve_multi_conf_bytes: bool,
    recompute_3di: bool,
}

fn resolve_merge_chain_source(
    soa: &pvault_core::types::SoaStructure3dView<'_>,
    c_idx: usize,
    path_source_hint: Option<StructureSource>,
    options: &P3dIngestOptions,
) -> (StructureSource, StructureSource) {
    let raw_source = soa.source(c_idx).unwrap_or(StructureSource::AfdbSwissProt);
    let source = if let Some(over) = options.source_override {
        over
    } else if !soa.has_explicit_license_column()
        && let Some(hint) = path_source_hint
    {
        hint
    } else {
        raw_source
    };
    (raw_source, source)
}

fn build_shard_old_to_input_ordinal_map(
    chains: &[pvault_core::types::RawP3dChainEntry],
    soa: &pvault_core::types::SoaStructure3dView<'_>,
    path_source_hint: Option<StructureSource>,
    options: &P3dIngestOptions,
    base_ordinal: u32,
) -> anyhow::Result<Vec<Option<u32>>> {
    let mut old_to_input: Vec<Option<u32>> = vec![None; chains.len()];
    let mut next_ord = base_ordinal;
    for (c_idx, entry) in chains.iter().enumerate() {
        let cid_u32 = u32::try_from(c_idx)?;
        if P3dChainId::new(cid_u32).is_none()
            || entry.seq_hash().is_none()
            || entry.residue_span().is_none()
        {
            continue;
        }
        let (_, source) = resolve_merge_chain_source(soa, c_idx, path_source_hint, options);
        if options.exclude_source == Some(source) {
            continue;
        }
        old_to_input[c_idx] = Some(next_ord);
        next_ord = next_ord
            .checked_add(1)
            .ok_or_else(|| anyhow::anyhow!("Merged .p3d chain ordinal overflow"))?;
    }
    Ok(old_to_input)
}

fn remap_shard_assembly_entries(
    soa: &pvault_core::types::SoaStructure3dView<'_>,
    old_to_input: &[Option<u32>],
    writer: &mut StructureVaultWriter,
) -> anyhow::Result<Vec<u32>> {
    let entry_count = soa.assembly_entry_count();
    let mut old_entry_to_new = vec![P3D_NO_ASSEMBLY_ENTRY; entry_count];
    let mut remapped_ops: Vec<RawAssemblyOp> = Vec::new();
    for (old_eid, slot) in old_entry_to_new.iter_mut().enumerate() {
        let src_ops = soa.assembly_ops_for_entry(u32::try_from(old_eid)?);
        let is_biomt = src_ops
            .iter()
            .any(|op| (op.flags & ASM_OP_BIOMT_ASSEMBLY1) != 0);
        remapped_ops.clear();
        for &op in src_ops {
            if let Some(Some(new_src)) = old_to_input.get(op.source_chain_id as usize) {
                let mut copy = op;
                copy.source_chain_id = *new_src;
                remapped_ops.push(copy);
            }
        }
        if remapped_ops.is_empty() || (is_biomt && remapped_ops.len() <= 1) {
            continue;
        }
        *slot = writer.register_assembly_entry(&remapped_ops)?;
    }
    Ok(old_entry_to_new)
}

fn attach_remapped_shard_assembly(
    prepared: &mut PreparedP3dChain,
    soa: &pvault_core::types::SoaStructure3dView<'_>,
    c_idx: usize,
    old_entry_to_new: &[u32],
) {
    if !soa.has_assembly_sub_arena() {
        return;
    }
    prepared.common.assembly_meta = soa
        .chain_assembly_meta(c_idx)
        .unwrap_or(RawChainAssemblyMeta::EMPTY);
    prepared.common.assembly_entry_id = soa
        .assembly_entry_id(c_idx)
        .and_then(|old_eid| old_entry_to_new.get(old_eid as usize).copied())
        .unwrap_or(P3D_NO_ASSEMBLY_ENTRY);
}

struct BackboneDerivedFields {
    helix_pct_q: u8,
    sheet_pct_q: u8,
    coil_pct_q: u8,
    packed_3di: Option<Vec<u8>>,
}

fn compute_backbone_derived_fields(
    frame: &AnchoredTorsionFrame,
    residues: &[pvault_core::types::Residue],
    recompute_3di: bool,
) -> anyhow::Result<BackboneDerivedFields> {
    anyhow::ensure!(
        frame.torsions.len() == residues.len(),
        "State 0 torsion frame length ({}) != residue count ({})",
        frame.torsions.len(),
        residues.len()
    );
    let atoms = frame
        .reconstruct_full(residues)
        .map_err(|e| anyhow::anyhow!("State 0 backbone reconstruction failed: {e}"))?;
    anyhow::ensure!(
        atoms.len() == residues.len(),
        "Reconstructed atom count ({}) != residue count ({})",
        atoms.len(),
        residues.len()
    );
    let dssp = compute_dssp_secondary_structure_with_gaps(&atoms, Some(residues), &frame.gap_runs);
    let (helix_pct_q, sheet_pct_q, coil_pct_q) =
        quantize_secondary_structure_pcts(dssp.secondary_structure_pcts());
    let packed_3di = if recompute_3di {
        let states = extract_3di_sequence_with_gaps(&atoms, &frame.gap_runs);
        Some(pack_3di_5bit(&states))
    } else {
        None
    };
    Ok(BackboneDerivedFields {
        helix_pct_q,
        sheet_pct_q,
        coil_pct_q,
        packed_3di,
    })
}

fn decode_state0_frame_for_refresh(
    state0: &pvault_storage::p3d::PreparedState0Payload,
) -> anyhow::Result<std::borrow::Cow<'_, AnchoredTorsionFrame>> {
    match state0 {
        pvault_storage::p3d::PreparedState0Payload::PreEncodedConfs(confs) => {
            let c0 = confs
                .first()
                .ok_or_else(|| anyhow::anyhow!("Prepared chain has 0 conformations"))?;
            let frame = AnchoredTorsionFrame::from_bytes(&c0.bytes)
                .map_err(|e| anyhow::anyhow!("Failed to decode State 0 frame bytes: {e}"))?;
            Ok(std::borrow::Cow::Owned(frame))
        }
        pvault_storage::p3d::PreparedState0Payload::RawBytes(bytes) => {
            let frame = AnchoredTorsionFrame::from_bytes(bytes)
                .map_err(|e| anyhow::anyhow!("Failed to decode raw State 0 frame bytes: {e}"))?;
            Ok(std::borrow::Cow::Owned(frame))
        }
        pvault_storage::p3d::PreparedState0Payload::WithVariants { state0, .. } => {
            Ok(std::borrow::Cow::Borrowed(state0))
        }
    }
}

fn refresh_prepared_chain_backbone_derived_fields(
    prepared: &mut PreparedP3dChain,
    recompute_3di: bool,
) -> anyhow::Result<()> {
    let n = prepared.common.residues.len();
    if n < 3 {
        if recompute_3di {
            let states = vec![State3Di::Unknown; n];
            prepared.common.packed_3di = pack_3di_5bit(&states);
        }
        if n == 0 {
            return Ok(());
        }
    }
    let decoded = decode_state0_frame_for_refresh(&prepared.state0);
    let computed = decoded.and_then(|frame| {
        compute_backbone_derived_fields(frame.as_ref(), &prepared.common.residues, recompute_3di)
    });
    match computed {
        Ok(fields) => {
            prepared.common.helix_pct_q = fields.helix_pct_q;
            prepared.common.sheet_pct_q = fields.sheet_pct_q;
            prepared.common.coil_pct_q = fields.coil_pct_q;
            if let Some(packed) = fields.packed_3di {
                prepared.common.packed_3di = packed;
            }
            Ok(())
        }
        Err(err) if recompute_3di => Err(anyhow::anyhow!(
            "Failed to recompute State3Di for chain '{}': {err}",
            prepared.common.accession
        )),
        Err(_) => Ok(()),
    }
}

struct BatchedMergedChain {
    prepared: PreparedP3dChain,
    orig_termini: Option<pvault_core::types::SequenceTermini>,
    raw_source: StructureSource,
}

fn flush_merged_chain_batch(
    batch: &mut Vec<BatchedMergedChain>,
    sink: &mut MergeVaultChainSink<'_>,
    ref_table: Option<&pvault_storage::metadata::UniProtReferenceTable>,
) -> anyhow::Result<()> {
    if batch.is_empty() {
        return Ok(());
    }
    let recompute_3di = sink.recompute_3di;
    batch.par_iter_mut().try_for_each(|item| {
        refresh_prepared_chain_backbone_derived_fields(&mut item.prepared, recompute_3di)
    })?;

    for mut item in batch.drain(..) {
        let pre_sifts_span = item.prepared.span;
        let pre_sifts_sec = item.prepared.secondary_accession.clone();
        let pre_sifts_desc = item.prepared.description.clone();
        sink.sifts.enrich_prepared_chain(&mut item.prepared, None);
        resolve_merged_chain_termini(
            &mut item.prepared,
            &PreMergeChainState {
                orig_termini: item.orig_termini,
                raw_source: item.raw_source,
                pre_sifts_span,
                pre_sifts_sec: pre_sifts_sec.as_deref(),
                pre_sifts_desc: &pre_sifts_desc,
            },
            ref_table,
        );
        *sink.total_residues += u64::from(item.prepared.span.len_u16());
        *sink.num_conformations += item.prepared.num_conformations;
        sink.writer.add_prepared_chain(item.prepared)?;
    }
    Ok(())
}

fn append_vault_chains_to_writer(
    reader: &StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
    path_source_hint: Option<StructureSource>,
    options: &P3dIngestOptions,
    sink: &mut MergeVaultChainSink<'_>,
) -> anyhow::Result<()> {
    let view = reader.index_view();
    let chains = view.chains();
    let confs = view.confs();
    let soa = view.soa_3d();
    let ref_table = pvault_storage::metadata::global_uniprot_reference();
    let base_ordinal = u32::try_from(sink.writer.num_chains())?;
    let old_entry_to_new = if soa.has_assembly_sub_arena() {
        let old_to_input = build_shard_old_to_input_ordinal_map(
            chains,
            &soa,
            path_source_hint,
            options,
            base_ordinal,
        )?;
        remap_shard_assembly_entries(&soa, &old_to_input, sink.writer)?
    } else {
        Vec::new()
    };

    let mut batch: Vec<BatchedMergedChain> =
        Vec::with_capacity(MERGE_DSSP_BATCH_SIZE.min(chains.len()));
    for (c_idx, entry) in chains.iter().enumerate() {
        let cid_u32 = u32::try_from(c_idx)?;
        let (Some(cid), Some(seq_hash), Some(span)) = (
            P3dChainId::new(cid_u32),
            entry.seq_hash(),
            entry.residue_span(),
        ) else {
            continue;
        };

        let (raw_source, source) =
            resolve_merge_chain_source(&soa, c_idx, path_source_hint, options);
        if options.exclude_source == Some(source) {
            continue;
        }
        let license = options.license_override.unwrap_or_else(|| {
            if soa.has_explicit_license_column() {
                soa.license_kind(c_idx)
                    .unwrap_or_else(|| source.default_license_kind())
            } else {
                source.default_license_kind()
            }
        });

        let orig_termini = reader.chain_termini(cid);
        let conf_count = soa.conf_count(c_idx);
        let mut prepared = if conf_count == 1 || sink.preserve_multi_conf_bytes {
            build_zero_redecode_merged_chain(
                reader,
                entry,
                &ZeroRedecodeChainCtx {
                    cid,
                    c_idx,
                    seq_hash,
                    span,
                    source,
                    license,
                    orig_termini,
                },
            )?
        } else {
            prepare_multi_conf_merged_chain(reader, cid, entry, conf_count, confs, source, license)?
        };
        attach_remapped_shard_assembly(&mut prepared, &soa, c_idx, &old_entry_to_new);
        batch.push(BatchedMergedChain {
            prepared,
            orig_termini,
            raw_source,
        });
        if batch.len() >= MERGE_DSSP_BATCH_SIZE {
            flush_merged_chain_batch(&mut batch, sink, ref_table.as_deref())?;
        }
    }
    flush_merged_chain_batch(&mut batch, sink, ref_table.as_deref())?;
    Ok(())
}

fn configure_merge_writer_fast_paths(
    guards: &[ScopedP3dMergeSequentialGuard],
    options: &P3dIngestOptions,
    writer: &mut StructureVaultWriter,
) -> bool {
    let mut canonical_rans_tables = None;
    let mut preserve_multi_conf_bytes = true;
    for guard in guards {
        let hdr = guard.reader().index_view().header();
        let tables = hdr.global_rans_cdfs;
        if hdr.num_conformations > hdr.num_chains {
            if let Some(ref existing) = canonical_rans_tables {
                if bytemuck::bytes_of(existing) != bytemuck::bytes_of(&tables) {
                    preserve_multi_conf_bytes = false;
                }
            } else {
                canonical_rans_tables = Some(tables);
            }
        }
    }
    if canonical_rans_tables.is_none()
        && let Some(first) = guards.first()
    {
        canonical_rans_tables = Some(first.reader().index_view().header().global_rans_cdfs);
    }
    if preserve_multi_conf_bytes && let Some(tables) = canonical_rans_tables {
        writer.set_preserved_rans_tables(tables);
    }

    if guards.len() == 1 && options.exclude_source.is_none() {
        let reader = guards[0].reader();
        let view = reader.index_view();
        let conf_desc = view.header().descriptor(P3dSectionKind::ConformationArena);
        if is_conformation_dir_strictly_monotonic(view.confs(), conf_desc.byte_len) {
            writer.enable_direct_pack_splice(
                reader.storage().pack_file_path(),
                conf_desc.byte_len,
                conf_desc.crc32c,
            );
        }
    }
    preserve_multi_conf_bytes
}

/// Zero-redecode merge of multiple existing `.p3d` Structural Vaults into a single unified `.p3d`
/// container (`INV-MERGE-3D-ZERO-REDECODE`, `INV-P3D-SEQUENTIAL-PACK-IO`).
///
/// Copies pre-encoded `AnchoredTorsionFrame` (`State 0`) and compatible rANS `ConformationDelta`
/// frames directly from each source `.p3d.pack` and 5-bit `packed_3di` slices from Section 3 without
/// re-running `NeRF` coordinate reconstruction or `3Di` extraction.
pub fn merge_p3d_vaults(
    input_vaults: &[PathBuf],
    output_path: &Path,
    options: &P3dIngestOptions,
) -> anyhow::Result<P3dIngestReport> {
    if input_vaults.is_empty() {
        anyhow::bail!("At least one --input .p3d vault is required for merge_p3d_vaults");
    }
    ensure_output_does_not_alias_inputs(input_vaults, output_path)?;

    let t0 = Instant::now();
    let sifts = SiftsCrossRefTable::load_from_options(options)?;
    let spool_dir = output_path
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .to_path_buf();
    let mut writer = StructureVaultWriter::new()
        .with_header_codec(options.header_codec)
        .with_spool_dir(spool_dir);

    let mut total_input_bytes = 0u64;
    let mut total_residues = 0u64;
    let mut num_conformations = 0u64;
    let mut artifacts = Vec::with_capacity(input_vaults.len());
    let mut first_vault_prov: Option<DatasetProvenance> = None;

    let mut guards = Vec::with_capacity(input_vaults.len());
    for vault_path in input_vaults {
        for qpath in p3d_companion_quartet_paths(vault_path) {
            total_input_bytes =
                total_input_bytes.saturating_add(fs::metadata(&qpath).map_or(0, |m| m.len()));
        }
        let reader = StructureVaultReader::open_path_for_merge(vault_path)?;
        guards.push(ScopedP3dMergeSequentialGuard::new(reader));
    }

    let preserve_multi_conf_bytes =
        configure_merge_writer_fast_paths(&guards, options, &mut writer);

    for (vault_idx, (vault_path, guard)) in input_vaults.iter().zip(guards.iter()).enumerate() {
        let reader = guard.reader();
        let vault_prov = reader.provenance();
        let preserve_single_topology = input_vaults.len() == 1 && vault_prov.topology.is_some();
        if !preserve_single_topology {
            artifacts.push(lookup_or_hash_input_artifact(vault_path));
        }
        if first_vault_prov.is_none() {
            first_vault_prov = Some(vault_prov);
        }
        let mut vault_opts = options.clone();
        if vault_idx > 0 && input_vaults.len() > 1 {
            vault_opts.exclude_source = None;
        }
        let mut sink = MergeVaultChainSink {
            writer: &mut writer,
            sifts: &sifts,
            total_residues: &mut total_residues,
            num_conformations: &mut num_conformations,
            preserve_multi_conf_bytes,
            recompute_3di: options.recompute_3di,
        };
        append_vault_chains_to_writer(
            reader,
            infer_source_from_path_hint(vault_path),
            &vault_opts,
            &mut sink,
        )?;
    }

    if writer.num_chains() == 0 {
        anyhow::bail!("No chains found in input .p3d vault(s)");
    }

    let first_lower = input_vaults[0]
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("structures")
        .to_ascii_lowercase();
    let mut effective_opts = options.clone();
    if input_vaults.len() == 1 && effective_opts.provenance_override.is_none() {
        effective_opts.provenance_override = first_vault_prov;
    }
    let prov = resolve_ingest_provenance(
        &first_lower,
        input_vaults.len() > 1,
        &effective_opts,
        &writer,
        &artifacts,
    );
    writer.set_provenance(prov.clone());
    writer.finish(output_path)?;
    drop(guards);

    let hot_p3d_bytes = fs::metadata(output_path).map_or(0, |m| m.len());
    let pack_p3d_bytes = fs::metadata(p3d_pack_companion_path(output_path)).map_or(0, |m| m.len());
    let output_p3d_bytes = hot_p3d_bytes + pack_p3d_bytes;

    Ok(P3dIngestReport {
        files_processed: input_vaults.len() as u64,
        num_chains: writer.num_chains() as u64,
        num_conformations,
        total_residues,
        skipped_entries: 0,
        deduplicated_pdb_entries: 0,
        input_bytes: total_input_bytes,
        output_p3d_bytes,
        elapsed_secs: t0.elapsed().as_secs_f64(),
        sampled_rmsd_count: 0,
        mean_backbone_rmsd_angstroms: 0.0,
        max_backbone_rmsd_angstroms: 0.0,
        provenance: prov,
    })
}
