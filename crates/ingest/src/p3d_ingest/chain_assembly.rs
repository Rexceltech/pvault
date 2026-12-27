//! 3D Structure Chain Decoding, Assembly, Provenance & Write Entrypoints
//! (`pvault_ingest::p3d_ingest::chain_assembly`).

use super::archive_decompress::{
    RawArchiveEntry, scan_directory_structure_files, stream_tar_archive,
    with_decompressed_entry_bytes,
};
use super::sifts::{SiftsChainProvenance, SiftsCrossRefTable};
use crate::pdb_ingest::{
    ParsedStructureChain, Se3Transform, compute_ca_bounding_sphere, fit_rigid_se3_kabsch,
    parse_structure_bytes,
};
use core::num::{NonZeroU32, NonZeroU64};
use pvault_3d::conf_delta::ConformationDelta;
use pvault_3d::dssp::compute_dssp_secondary_structure_with_gaps;
use pvault_3d::nerf::compute_backbone_rmsd;
use pvault_3d::state3di::extract_3di_sequence_with_gaps;
use pvault_core::sha256::Sha256Hasher;
use pvault_core::types::{
    ASM_OP_ASU_IDENTICAL, ASM_OP_BIOMT_ASSEMBLY1, ASM_OP_CONFORMER_RMSD_OK,
    CHAIN_ASM_FLAG_HAS_ASSEMBLY1_META, CHAIN_ASM_FLAG_IN_ASSEMBLY1, CHAIN_ASM_FLAG_OPS_TRUNCATED,
    CanonicalSpan0, DatasetProvenance, LicenseKind, MAX_ASSEMBLY1_OPS_PER_ENTRY,
    OwnedInputArtifact, OwnedInputLineageTopology, P3D_NO_ASSEMBLY_ENTRY, ProvenancePreset,
    RawAssemblyOp, RawChainAssemblyMeta, SeqHash64, StructureSource,
};
use pvault_storage::config::PvaultResourceConfig;
use pvault_storage::format::p3d_pack_companion_path;
use pvault_storage::metadata::HeaderPageCodec;
use pvault_storage::p3d::format::{P3dChainInput, P3dVariantInput};
use pvault_storage::p3d::writer::{PreparedP3dChain, StructureVaultWriter};
use pvault_storage::spool::{
    BufferedFileStream, lookup_or_hash_input_artifact, record_in_memory_input_artifact,
};
use rayon::prelude::*;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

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

/// Configuration options for [`ingest_3d_path`], [`ingest_3d_paths`], and [`merge_p3d_vaults`].
#[derive(Clone, Debug)]
pub struct P3dIngestOptions {
    pub preset: Option<ProvenancePreset>,
    pub release_version: Option<String>,
    pub provenance_override: Option<DatasetProvenance>,
    pub source_override: Option<StructureSource>,
    pub license_override: Option<LicenseKind>,
    pub chain_filter: Option<char>,
    pub exclude_source: Option<StructureSource>,
    pub sifts_uniprot_tsv: Option<PathBuf>,
    pub sifts_taxonomy_tsv: Option<PathBuf>,
    pub header_codec: HeaderPageCodec,
    pub error_policy: P3dIngestErrorPolicy,
    /// When `true` during `merge_p3d_vaults`, recomputes each chain's `State3Di` sequence from its
    /// reconstructed `State 0` backbone (`extract_3di_sequence_with_gaps`) and rebuilds Section 3
    /// `State3DiArena` + Section 6 `Syncmer3DiIndex` without raw mmCIF re-ingestion.
    pub recompute_3di: bool,
}

impl Default for P3dIngestOptions {
    fn default() -> Self {
        Self {
            preset: None,
            release_version: None,
            provenance_override: None,
            source_override: None,
            license_override: None,
            chain_filter: None,
            exclude_source: None,
            sifts_uniprot_tsv: None,
            sifts_taxonomy_tsv: None,
            header_codec: HeaderPageCodec::Lz4,
            error_policy: P3dIngestErrorPolicy::SkipMalformedEntries,
            recompute_3di: false,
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

pub(super) struct DecodedBatchItem {
    pub(super) chains: Vec<(PreparedP3dChain, SiftsChainProvenance)>,
    pub(super) entry_assemblies: Vec<Vec<RawAssemblyOp>>,
    sampled_rmsd_sum: f64,
    sampled_rmsd_max: f32,
    sampled_rmsd_count: u64,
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
    sifts: SiftsCrossRefTable,
}

#[inline]
pub(super) fn infer_source_from_path_hint(path: &Path) -> Option<StructureSource> {
    let fname = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if fname.contains("swissprot") {
        Some(StructureSource::AfdbSwissProt)
    } else if fname.contains("up000")
        || fname.contains("proteome")
        || fname.contains("ecoli")
        || (fname.contains("afdb") && !fname.contains("swissprot"))
    {
        Some(StructureSource::AfdbProteome)
    } else if fname.contains("esm") {
        Some(StructureSource::EsmFold)
    } else if fname.contains("boltz") || fname.contains("openfold") {
        Some(StructureSource::BoltzOpenFold)
    } else if fname.contains("af3") || fname.contains("alphafold3") {
        Some(StructureSource::AlphaFold3)
    } else if fname.contains("pdb") || fname.contains("wwpdb") {
        Some(StructureSource::WwPdb)
    } else {
        None
    }
}

/// Maximum global $C_\alpha$ Kabsch RMSD ($\text{\AA}$) allowed for deduplicating an identical-sequence
/// ASU homomer copy into a `64 B` `SE(3)` `RawAssemblyOp` (`> 1.5 Å` retains the copy as a full `NeRF` chain, `INV-ASM-5`).
const MAX_ASU_DEDUP_KABSCH_RMSD_ANGSTROM: f32 = 1.5;

#[derive(Copy, Clone, Debug)]
struct ChainBoundingSphere {
    centroid: [f64; 3],
    radius: f64,
}

struct DedupAsuMate {
    chain_label: String,
    kabsch_tf: Se3Transform,
    in_assembly1: bool,
    biomt_ops: Vec<(String, Se3Transform)>,
    ops_truncated: bool,
}

struct RetainedEntryChain {
    parsed: ParsedStructureChain,
    seq_key: (u64, usize),
    sphere: ChainBoundingSphere,
    dedup_mates: Vec<DedupAsuMate>,
}

struct GlobalAssemblyInstance {
    src_retained_idx: usize,
    mate_label: [u8; 4],
    oper_id: String,
    transform: Se3Transform,
    flags: u8,
    assembly_id: u8,
}

struct RankedMateCandidate {
    is_anchor: bool,
    d_lb: f64,
    centroid_dist: f64,
    mate_label: [u8; 4],
    oper_id: String,
    raw_op: RawAssemblyOp,
}

struct DeduplicatedInstance {
    src_retained_idx: usize,
    mate_label: [u8; 4],
    oper_id: String,
    transform: Se3Transform,
    raw_op: RawAssemblyOp,
}

struct EntryAssemblyPlan {
    chain_metas: Vec<RawChainAssemblyMeta>,
    chain_entry_ids: Vec<u32>,
    entry_ops: Vec<Vec<RawAssemblyOp>>,
}

fn format_mate_label(chain_label: &str, oper_id: &str, is_identity_biomt: bool) -> [u8; 4] {
    if is_identity_biomt || oper_id.is_empty() {
        RawAssemblyOp::encode_mate_chain_label(chain_label)
    } else {
        let combined = format!("{chain_label}#{oper_id}");
        RawAssemblyOp::encode_mate_chain_label(&combined)
    }
}

fn deduplicate_entry_chains(
    mut parsed_chains: Vec<ParsedStructureChain>,
    chain_filter: Option<char>,
) -> Vec<RetainedEntryChain> {
    if let Some(ch_filter) = chain_filter {
        parsed_chains.retain(|p| {
            p.chain_label
                .chars()
                .next()
                .is_some_and(|c| c.eq_ignore_ascii_case(&ch_filter))
        });
    } else {
        // Prefer Assembly 1 participants as canonical representatives (`INV-ASM-6`), preserving parsed order within each tier.
        parsed_chains.sort_by_key(|p| !p.assembly1.in_assembly1);
    }

    let mut retained: Vec<RetainedEntryChain> = Vec::with_capacity(parsed_chains.len());
    for parsed in parsed_chains {
        let Some(model0) = parsed.models.first() else {
            continue;
        };
        let seq_key = (
            SeqHash64::compute(&model0.residues).get(),
            model0.residues.len(),
        );
        if chain_filter.is_none() {
            let mut best_match: Option<(usize, Se3Transform, f32)> = None;
            for (r_idx, canon) in retained.iter().enumerate() {
                if canon.seq_key != seq_key {
                    continue;
                }
                let Some(canon_m0) = canon.parsed.models.first() else {
                    continue;
                };
                if let Some((tf, rmsd)) = fit_rigid_se3_kabsch(&canon_m0.atoms, &model0.atoms)
                    && rmsd <= MAX_ASU_DEDUP_KABSCH_RMSD_ANGSTROM
                    && best_match.is_none_or(|(_, _, prev_rmsd)| rmsd < prev_rmsd)
                {
                    best_match = Some((r_idx, tf, rmsd));
                }
            }
            if let Some((canon_idx, kabsch_tf, _)) = best_match {
                retained[canon_idx].dedup_mates.push(DedupAsuMate {
                    chain_label: parsed.chain_label,
                    kabsch_tf,
                    in_assembly1: parsed.assembly1.in_assembly1,
                    biomt_ops: parsed.assembly1.assembly1_biomt_ops,
                    ops_truncated: parsed.assembly1.ops_truncated,
                });
                continue;
            }
        }
        let (centroid, radius) = compute_ca_bounding_sphere(&model0.atoms);
        retained.push(RetainedEntryChain {
            parsed,
            seq_key,
            sphere: ChainBoundingSphere { centroid, radius },
            dedup_mates: Vec::new(),
        });
    }
    retained
}

fn collect_global_assembly1_instances(
    retained: &[RetainedEntryChain],
) -> Vec<GlobalAssemblyInstance> {
    let mut instances = Vec::new();
    for (r_idx, chain) in retained.iter().enumerate() {
        let asm = &chain.parsed.assembly1;
        if asm.in_assembly1 {
            for (op_id, tf) in &asm.assembly1_biomt_ops {
                let is_id = tf.is_near_identity_for_centroid(chain.sphere.centroid, 1e-3, 1e-2);
                instances.push(GlobalAssemblyInstance {
                    src_retained_idx: r_idx,
                    mate_label: format_mate_label(&chain.parsed.chain_label, op_id, is_id),
                    oper_id: op_id.clone(),
                    transform: *tf,
                    flags: ASM_OP_BIOMT_ASSEMBLY1 | ASM_OP_CONFORMER_RMSD_OK,
                    assembly_id: 1,
                });
            }
        }
        for mate in &chain.dedup_mates {
            if !mate.in_assembly1 {
                continue;
            }
            let mate_centroid = mate.kabsch_tf.apply_point(chain.sphere.centroid);
            for (op_id, bio_tf) in &mate.biomt_ops {
                let is_id = bio_tf.is_near_identity_for_centroid(mate_centroid, 1e-3, 1e-2);
                let composed = Se3Transform::compose(*bio_tf, mate.kabsch_tf);
                instances.push(GlobalAssemblyInstance {
                    src_retained_idx: r_idx,
                    mate_label: format_mate_label(&mate.chain_label, op_id, is_id),
                    oper_id: op_id.clone(),
                    transform: composed,
                    flags: ASM_OP_BIOMT_ASSEMBLY1 | ASM_OP_ASU_IDENTICAL | ASM_OP_CONFORMER_RMSD_OK,
                    assembly_id: 1,
                });
            }
        }
    }
    instances
}

fn deduplicate_assembly_instances(
    spheres: &[ChainBoundingSphere],
    raw_candidates: impl Iterator<Item = GlobalAssemblyInstance>,
    suppress_self_owner: Option<usize>,
) -> Vec<DeduplicatedInstance> {
    let mut deduped: Vec<DeduplicatedInstance> = Vec::new();
    for inst in raw_candidates {
        let src_sphere = spheres[inst.src_retained_idx];
        if let Some(owner_idx) = suppress_self_owner
            && inst.src_retained_idx == owner_idx
            && inst
                .transform
                .is_near_identity_for_centroid(spheres[owner_idx].centroid, 1e-2, 0.5)
        {
            continue;
        }
        if deduped.iter().any(|existing| {
            existing.src_retained_idx == inst.src_retained_idx
                && existing
                    .transform
                    .is_near_duplicate(inst.transform, src_sphere.centroid)
        }) {
            continue;
        }
        let Some((rot_3x3, trans)) = inst.transform.to_raw_f32_checked() else {
            continue;
        };
        let Ok(src_u32) = u32::try_from(inst.src_retained_idx) else {
            continue;
        };
        let raw_op = RawAssemblyOp {
            rot_3x3,
            trans,
            source_chain_id: src_u32,
            mate_chain_label: inst.mate_label,
            flags: inst.flags,
            assembly_id: inst.assembly_id,
            reserved: [0; 6],
        };
        deduped.push(DeduplicatedInstance {
            src_retained_idx: inst.src_retained_idx,
            mate_label: inst.mate_label,
            oper_id: inst.oper_id,
            transform: inst.transform,
            raw_op,
        });
    }
    deduped
}

fn rank_and_cap_assembly_instances(
    deduped: Vec<DeduplicatedInstance>,
    spheres: &[ChainBoundingSphere],
    anchor_sphere_world: ChainBoundingSphere,
    anchor_inst_idx: Option<usize>,
) -> (Vec<RawAssemblyOp>, bool) {
    let mut ranked: Vec<RankedMateCandidate> = deduped
        .into_iter()
        .enumerate()
        .map(|(idx, inst)| {
            let src_sphere = spheres[inst.src_retained_idx];
            let mapped_c = inst.transform.apply_point(src_sphere.centroid);
            let dx = mapped_c[0] - anchor_sphere_world.centroid[0];
            let dy = mapped_c[1] - anchor_sphere_world.centroid[1];
            let dz = mapped_c[2] - anchor_sphere_world.centroid[2];
            let centroid_dist = (dx * dx + dy * dy + dz * dz).sqrt();
            let d_lb = (centroid_dist - anchor_sphere_world.radius - src_sphere.radius).max(0.0);
            RankedMateCandidate {
                is_anchor: anchor_inst_idx == Some(idx),
                d_lb,
                centroid_dist,
                mate_label: inst.mate_label,
                oper_id: inst.oper_id,
                raw_op: inst.raw_op,
            }
        })
        .collect();

    // Proximity-prioritized permutation-invariant deterministic sort in Assembly 1 world frame (`INV-ASM-ENTRY-4`).
    ranked.sort_by(|a, b| {
        a.d_lb
            .total_cmp(&b.d_lb)
            .then_with(|| a.centroid_dist.total_cmp(&b.centroid_dist))
            .then_with(|| (!a.is_anchor).cmp(&!b.is_anchor))
            .then_with(|| a.mate_label.cmp(&b.mate_label))
            .then_with(|| a.oper_id.cmp(&b.oper_id))
    });
    let truncated_by_cap = ranked.len() > MAX_ASSEMBLY1_OPS_PER_ENTRY;
    ranked.truncate(MAX_ASSEMBLY1_OPS_PER_ENTRY);
    let ops = ranked.into_iter().map(|c| c.raw_op).collect();
    (ops, truncated_by_cap)
}

fn select_world_frame_anchor(
    deduped: &[DeduplicatedInstance],
    retained: &[RetainedEntryChain],
    spheres: &[ChainBoundingSphere],
) -> Option<(usize, ChainBoundingSphere)> {
    if deduped.is_empty() {
        return None;
    }
    let first_in_asm1 = retained
        .iter()
        .position(|r| r.parsed.assembly1.in_assembly1);
    let anchor_idx = first_in_asm1
        .and_then(|chain_idx| {
            deduped
                .iter()
                .position(|inst| {
                    inst.src_retained_idx == chain_idx
                        && inst.transform.is_near_identity_for_centroid(
                            spheres[chain_idx].centroid,
                            1e-2,
                            0.5,
                        )
                })
                .or_else(|| {
                    deduped
                        .iter()
                        .position(|inst| inst.src_retained_idx == chain_idx)
                })
        })
        .unwrap_or(0);
    let inst0 = &deduped[anchor_idx];
    let src_sphere = spheres[inst0.src_retained_idx];
    let world_sphere = ChainBoundingSphere {
        centroid: inst0.transform.apply_point(src_sphere.centroid),
        radius: src_sphere.radius,
    };
    Some((anchor_idx, world_sphere))
}

fn build_retained_assemblies(retained: &[RetainedEntryChain]) -> EntryAssemblyPlan {
    let spheres: Vec<ChainBoundingSphere> = retained.iter().map(|r| r.sphere).collect();
    let any_has_asm1_meta = retained
        .iter()
        .any(|r| r.parsed.assembly1.has_assembly1_meta);
    let any_expr_truncated = retained
        .iter()
        .any(|r| r.parsed.assembly1.ops_truncated || r.dedup_mates.iter().any(|m| m.ops_truncated));

    let mut entry_ops: Vec<Vec<RawAssemblyOp>> = Vec::new();
    let (shared_asm1_entry_id, shared_cap_trunc) = if any_has_asm1_meta {
        let global_asm1 = collect_global_assembly1_instances(retained);
        let deduped = deduplicate_assembly_instances(&spheres, global_asm1.into_iter(), None);
        if deduped.len() >= 2
            && let Some((anchor_idx, anchor_world)) =
                select_world_frame_anchor(&deduped, retained, &spheres)
        {
            let (ops, cap_trunc) =
                rank_and_cap_assembly_instances(deduped, &spheres, anchor_world, Some(anchor_idx));
            let eid = u32::try_from(entry_ops.len()).unwrap_or(P3D_NO_ASSEMBLY_ENTRY);
            if eid != P3D_NO_ASSEMBLY_ENTRY {
                entry_ops.push(ops);
            }
            (eid, cap_trunc)
        } else {
            (P3D_NO_ASSEMBLY_ENTRY, false)
        }
    } else {
        (P3D_NO_ASSEMBLY_ENTRY, false)
    };

    let mut chain_metas = Vec::with_capacity(retained.len());
    let mut chain_entry_ids = Vec::with_capacity(retained.len());
    for (owner_idx, owner) in retained.iter().enumerate() {
        let asm = &owner.parsed.assembly1;
        if asm.has_assembly1_meta {
            if !asm.in_assembly1 {
                chain_metas.push(RawChainAssemblyMeta {
                    assembly1_homomer_copies: 0,
                    assembly1_total_chains: asm.assembly1_total_chains,
                    flags: CHAIN_ASM_FLAG_HAS_ASSEMBLY1_META,
                    reserved: [0; 3],
                });
                chain_entry_ids.push(P3D_NO_ASSEMBLY_ENTRY);
                continue;
            }
            let mut flags = CHAIN_ASM_FLAG_HAS_ASSEMBLY1_META | CHAIN_ASM_FLAG_IN_ASSEMBLY1;
            if any_expr_truncated || shared_cap_trunc {
                flags |= CHAIN_ASM_FLAG_OPS_TRUNCATED;
            }
            chain_metas.push(RawChainAssemblyMeta {
                assembly1_homomer_copies: asm.assembly1_homomer_copies,
                assembly1_total_chains: asm.assembly1_total_chains,
                flags,
                reserved: [0; 3],
            });
            chain_entry_ids.push(shared_asm1_entry_id);
        } else {
            // Unannotated `.cif` / legacy `.pdb`: per-chain Kabsch ASU mates (`1..=128`), proximity-sorted.
            let asu_iter = owner.dedup_mates.iter().map(|mate| GlobalAssemblyInstance {
                src_retained_idx: owner_idx,
                mate_label: RawAssemblyOp::encode_mate_chain_label(&mate.chain_label),
                oper_id: mate.chain_label.clone(),
                transform: mate.kabsch_tf,
                flags: ASM_OP_ASU_IDENTICAL | ASM_OP_CONFORMER_RMSD_OK,
                assembly_id: 0,
            });
            let deduped = deduplicate_assembly_instances(&spheres, asu_iter, Some(owner_idx));
            let (ops, cap_trunc) =
                rank_and_cap_assembly_instances(deduped, &spheres, spheres[owner_idx], None);
            let meta = if cap_trunc {
                RawChainAssemblyMeta {
                    assembly1_homomer_copies: 0,
                    assembly1_total_chains: 0,
                    flags: CHAIN_ASM_FLAG_OPS_TRUNCATED,
                    reserved: [0; 3],
                }
            } else {
                RawChainAssemblyMeta::EMPTY
            };
            chain_metas.push(meta);
            if ops.is_empty() {
                chain_entry_ids.push(P3D_NO_ASSEMBLY_ENTRY);
            } else {
                let eid = u32::try_from(entry_ops.len()).unwrap_or(P3D_NO_ASSEMBLY_ENTRY);
                if eid != P3D_NO_ASSEMBLY_ENTRY {
                    entry_ops.push(ops);
                }
                chain_entry_ids.push(eid);
            }
        }
    }
    EntryAssemblyPlan {
        chain_metas,
        chain_entry_ids,
        entry_ops,
    }
}

fn compact_entry_assemblies_after_drops(
    entry_ops: Vec<Vec<RawAssemblyOp>>,
    retained_to_emitted: &[Option<u32>],
    out_chains: &mut [(PreparedP3dChain, SiftsChainProvenance)],
) -> Vec<Vec<RawAssemblyOp>> {
    let mut old_to_new = vec![P3D_NO_ASSEMBLY_ENTRY; entry_ops.len()];
    let mut kept_entries: Vec<Vec<RawAssemblyOp>> = Vec::with_capacity(entry_ops.len());
    for (old_eid, mut ops) in entry_ops.into_iter().enumerate() {
        let is_biomt = ops
            .iter()
            .any(|op| (op.flags & ASM_OP_BIOMT_ASSEMBLY1) != 0);
        ops.retain_mut(|op| {
            if let Some(Some(emitted_src)) = retained_to_emitted.get(op.source_chain_id as usize) {
                op.source_chain_id = *emitted_src;
                true
            } else {
                false
            }
        });
        if ops.is_empty() || (is_biomt && ops.len() <= 1) {
            continue;
        }
        if let Ok(new_eid) = u32::try_from(kept_entries.len())
            && new_eid != P3D_NO_ASSEMBLY_ENTRY
        {
            old_to_new[old_eid] = new_eid;
            kept_entries.push(ops);
        }
    }
    for (prepared, _) in out_chains {
        let old_eid = prepared.common.assembly_entry_id;
        if old_eid != P3D_NO_ASSEMBLY_ENTRY {
            prepared.common.assembly_entry_id = old_to_new
                .get(old_eid as usize)
                .copied()
                .unwrap_or(P3D_NO_ASSEMBLY_ENTRY);
        }
    }
    kept_entries
}

pub(super) fn decode_structure_entry(
    entry: &RawArchiveEntry,
    measure_rmsd: bool,
    source_override: Option<StructureSource>,
    license_override: Option<LicenseKind>,
    chain_filter: Option<char>,
) -> anyhow::Result<DecodedBatchItem> {
    let parsed_chains = with_decompressed_entry_bytes(entry, |bytes| {
        parse_structure_bytes(bytes, Some(&entry.name))
    })?;
    if parsed_chains.is_empty() {
        anyhow::bail!("No valid polypeptide backbone chains in '{}'", entry.name);
    }

    let retained = deduplicate_entry_chains(parsed_chains, chain_filter);
    let plan = build_retained_assemblies(&retained);

    let mut out_chains: Vec<(PreparedP3dChain, SiftsChainProvenance)> =
        Vec::with_capacity(retained.len());
    let mut retained_to_emitted: Vec<Option<u32>> = vec![None; retained.len()];
    let mut sampled_rmsd_sum = 0.0f64;
    let mut sampled_rmsd_max = 0.0f32;
    let mut sampled_rmsd_count = 0u64;

    for (r_idx, ((mut item, asm_meta), asm_eid)) in retained
        .into_iter()
        .zip(plan.chain_metas)
        .zip(plan.chain_entry_ids)
        .enumerate()
    {
        if let Some(src) = source_override {
            item.parsed.source = src;
        }
        let full_chain_len = item.parsed.full_chain_len;
        let release_date = item.parsed.release_date;
        let ref_segments = std::mem::take(&mut item.parsed.ref_segments);
        let ligand_contacts = std::mem::take(&mut item.parsed.ligand_contacts);
        let disulfide_pairs = std::mem::take(&mut item.parsed.disulfide_pairs);
        let interchain_disulfide_positions =
            std::mem::take(&mut item.parsed.interchain_disulfide_positions);
        let (seqres_full_len, seqres_n_lead) = if item.parsed.source.is_experimental() {
            (item.parsed.seqres_full_len, item.parsed.seqres_n_lead)
        } else {
            (0, 0)
        };
        if let Some((chain_input, sifts_prov)) = convert_parsed_chain_to_p3d_input(
            item.parsed,
            measure_rmsd,
            &mut sampled_rmsd_sum,
            &mut sampled_rmsd_max,
            &mut sampled_rmsd_count,
        )? {
            let emitted_idx = u32::try_from(out_chains.len())?;
            retained_to_emitted[r_idx] = Some(emitted_idx);
            let prepared = StructureVaultWriter::prepare_chain_input_with_license(
                chain_input,
                license_override,
            )?
            .with_release_date(release_date)
            .with_full_chain_len(full_chain_len)
            .with_seqres_metrics(seqres_full_len, seqres_n_lead)
            .with_assembly_entry(asm_meta, asm_eid)
            .with_ref_segments(ref_segments)
            .with_ligand_contacts(ligand_contacts)
            .with_disulfides(disulfide_pairs, interchain_disulfide_positions);
            out_chains.push((prepared, sifts_prov));
        }
    }

    // Compact entry-local `source_chain_id`s after filtering dropped partners (`INV-ASM-7`).
    let entry_assemblies =
        compact_entry_assemblies_after_drops(plan.entry_ops, &retained_to_emitted, &mut out_chains);

    if out_chains.is_empty() {
        anyhow::bail!(
            "No chains within valid 16-bit residue span in '{}'",
            entry.name
        );
    }

    Ok(DecodedBatchItem {
        chains: out_chains,
        entry_assemblies,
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
) -> anyhow::Result<Option<(P3dChainInput, SiftsChainProvenance)>> {
    let num_models = parsed.models.len();
    let mut models_iter = parsed.models.into_iter();
    let Some(model0) = models_iter.next() else {
        return Ok(None);
    };
    let sifts_prov = SiftsChainProvenance {
        first_modeled_polymer_seq: model0.first_modeled_polymer_seq,
        seq_origin: model0.seq_origin,
        has_explicit_db_align: model0.has_explicit_db_align,
    };
    let Ok(len_u16) = u16::try_from(model0.residues.len()) else {
        return Ok(None);
    };
    let span_start_0based = model0.span_start_1based.saturating_sub(1);
    let Some(span) = CanonicalSpan0::from_raw(span_start_0based, len_u16) else {
        return Ok(None);
    };

    let (mut state0_frame, q0) = model0.to_anchored_torsion_frame_for_source(parsed.source)?;
    let dssp = compute_dssp_secondary_structure_with_gaps(
        &model0.atoms,
        Some(&model0.residues),
        &model0.gap_runs,
    );
    for (t, &ss) in state0_frame.torsions.iter_mut().zip(dssp.states.iter()) {
        t.packed_meta = t.packed_meta.with_secondary_structure(ss);
    }
    if measure_rmsd {
        let recon = state0_frame.reconstruct_full(&model0.residues)?;
        let rmsd = compute_backbone_rmsd(&model0.atoms, &recon);
        *sampled_rmsd_sum += f64::from(rmsd);
        if rmsd > *sampled_rmsd_max {
            *sampled_rmsd_max = rmsd;
        }
        *sampled_rmsd_count += 1;
    }

    let states_3di = extract_3di_sequence_with_gaps(&model0.atoms, &model0.gap_runs);
    let mut variants = Vec::with_capacity(num_models.saturating_sub(1));
    for (v_idx, var_model) in models_iter.enumerate() {
        if var_model.residues.len() != model0.residues.len() {
            continue;
        }
        let q_var = var_model.quantize_quality(parsed.source);
        let var_frame = var_model
            .to_anchored_torsion_frame_with_reference_anchors(&state0_frame.anchor_residues)?
            .with_quality_q(q_var.quality_q.clone())?;
        let delta = ConformationDelta::extract(&state0_frame, &var_frame, 0)?;
        let cond_id = u16::try_from(v_idx + 1).unwrap_or(u16::MAX);
        variants.push(P3dVariantInput {
            delta,
            condition_dict_id: cond_id,
            source: parsed.source,
            mean_quality_q: q_var.col0_mean_q,
        });
    }

    Ok(Some((
        P3dChainInput {
            accession: parsed.primary_accession,
            secondary_accession: parsed.secondary_entry_code,
            description: parsed.description,
            tax_id: parsed.tax_id,
            residues: model0.residues,
            span,
            resolution: parsed.resolution,
            source: parsed.source,
            col0_quality_q: q0.col0_mean_q,
            col1_worst_quality_q: q0.col1_worst_q,
            states_3di,
            state0_frame,
            variants,
            bound_cofactors: parsed.bound_cofactors,
            cofactor_contact_positions: parsed.cofactor_contact_positions,
        },
        sifts_prov,
    )))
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
                    options.license_override,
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
                let ref_table = pvault_storage::metadata::global_uniprot_reference();
                let base_ordinal = u32::try_from(writer.num_chains())?;
                let mut local_to_global_entry: Vec<u32> =
                    Vec::with_capacity(item.entry_assemblies.len());
                for mut ops in item.entry_assemblies {
                    for op in &mut ops {
                        op.source_chain_id = base_ordinal
                            .checked_add(op.source_chain_id)
                            .ok_or_else(|| {
                                anyhow::anyhow!("Assembly source_chain_id ordinal overflow")
                            })?;
                    }
                    local_to_global_entry.push(writer.register_assembly_entry(&ops)?);
                }
                for (mut chain, sifts_prov) in item.chains {
                    let local_eid = chain.common.assembly_entry_id;
                    if local_eid != P3D_NO_ASSEMBLY_ENTRY {
                        chain.common.assembly_entry_id = local_to_global_entry
                            .get(local_eid as usize)
                            .copied()
                            .unwrap_or(P3D_NO_ASSEMBLY_ENTRY);
                    }
                    acc.sifts
                        .enrich_prepared_chain(&mut chain, Some(sifts_prov));
                    chain.common.resolve_termini_with_ref(ref_table.as_deref());
                    acc.total_residues += u64::from(chain.span.len_u16());
                    acc.num_conformations += chain.num_conformations;
                    writer.add_prepared_chain(chain)?;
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

fn ingest_directory_batches(
    input_path: &Path,
    options: &P3dIngestOptions,
    writer: &mut StructureVaultWriter,
    acc: &mut BatchMetricsAccumulator,
) -> anyhow::Result<u64> {
    let scan = scan_directory_structure_files(input_path)?;
    if let Some(zero_path) = scan.zero_byte_files.first() {
        anyhow::bail!(
            "Structure input file is empty (0 bytes): {}",
            zero_path.display()
        );
    }
    acc.deduplicated_pdb_entries += scan.deduplicated_pdb_entries;
    let files = scan.files;
    let trigger = PvaultResourceConfig::global()
        .ingest
        .writer_encode_trigger();
    let mut batch = Vec::with_capacity(512);
    let mut batch_bytes = 0u64;
    let mut input_bytes = 0u64;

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
                process_entry_batch(&batch, options, writer, acc)?;
                batch.clear();
                batch_bytes = 0;
            }
        }
    }
    if !batch.is_empty() {
        process_entry_batch(&batch, options, writer, acc)?;
    }
    Ok(input_bytes)
}

pub(super) fn ensure_output_does_not_alias_inputs(
    input_paths: &[PathBuf],
    output_path: &Path,
) -> anyhow::Result<()> {
    let out_canon = fs::canonicalize(output_path).ok();
    for inp in input_paths {
        if inp == output_path {
            anyhow::bail!(
                "Output path '{}' must not alias input path '{}'",
                output_path.display(),
                inp.display()
            );
        }
        if let (Some(oc), Ok(ic)) = (out_canon.as_ref(), fs::canonicalize(inp))
            && oc == &ic
        {
            anyhow::bail!(
                "Output path '{}' resolves to the same file as input path '{}'",
                output_path.display(),
                inp.display()
            );
        }
    }
    Ok(())
}

fn build_multi_artifact_topology(
    artifacts: &[OwnedInputArtifact],
) -> Option<OwnedInputLineageTopology> {
    if artifacts.is_empty() {
        return None;
    }
    if artifacts.len() == 1 {
        return Some(OwnedInputLineageTopology::SingleStream(
            artifacts[0].clone(),
        ));
    }
    let file_count = NonZeroU32::new(u32::try_from(artifacts.len()).unwrap_or(u32::MAX))
        .unwrap_or(NonZeroU32::MIN);
    let total_sum: u64 = artifacts
        .iter()
        .map(|a| a.byte_len.get())
        .fold(0u64, u64::saturating_add);
    let total_bytes = NonZeroU64::new(total_sum.max(1)).unwrap_or(NonZeroU64::MIN);
    let merkle_root = if artifacts.iter().all(|a| a.sha256.is_none()) {
        None
    } else {
        let mut hasher = Sha256Hasher::new();
        for art in artifacts {
            hasher.update(art.file_name.as_bytes());
            hasher.update(&art.byte_len.get().to_le_bytes());
            if let Some(d) = art.sha256 {
                hasher.update(&d.to_bytes());
            } else {
                hasher.update(&[0u8; 32]);
            }
        }
        Some(hasher.finalize())
    };
    Some(OwnedInputLineageTopology::StructureShards {
        file_count,
        total_bytes,
        merkle_root,
    })
}

pub(super) fn resolve_ingest_provenance(
    lower_name: &str,
    is_multi_input: bool,
    options: &P3dIngestOptions,
    writer: &StructureVaultWriter,
    artifacts: &[OwnedInputArtifact],
) -> DatasetProvenance {
    let mut prov = if let Some(ref custom_prov) = options.provenance_override {
        custom_prov.clone()
    } else {
        let inferred_preset = options.preset.unwrap_or_else(|| {
            if is_multi_input {
                ProvenancePreset::UnifiedStructures3d
            } else if lower_name.contains("up000")
                || lower_name.contains("afdb")
                || lower_name.contains("alphafold")
                || lower_name.starts_with("af-")
                || writer
                    .first_chain_source()
                    .is_some_and(StructureSource::is_afdb)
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
                ProvenancePreset::UnifiedStructures3d => "unified".to_owned(),
                _ => "1.0".to_owned(),
            });
        DatasetProvenance::from_preset(inferred_preset, release)
    };
    prov.ingested_at_unix_secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    if let Some(topology) = build_multi_artifact_topology(artifacts) {
        prov.merkle_root_sha256 = topology.compute_merkle_root();
        prov.topology = Some(topology);
    }
    prov.biological_content_digest = writer.compute_biological_content_digest();
    prov
}

fn ingest_single_input_path(
    input_path: &Path,
    options: &P3dIngestOptions,
    writer: &mut StructureVaultWriter,
    acc: &mut BatchMetricsAccumulator,
    artifacts: &mut Vec<OwnedInputArtifact>,
) -> anyhow::Result<u64> {
    let mut scoped_opts = options.clone();
    if scoped_opts.source_override.is_none() {
        scoped_opts.source_override = infer_source_from_path_hint(input_path);
    }
    let file_name_str = input_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("structures");
    let lower_name = file_name_str.to_ascii_lowercase();
    let ext = input_path.extension().and_then(|s| s.to_str());
    let is_tar = ext
        .is_some_and(|e| e.eq_ignore_ascii_case("tar") || e.eq_ignore_ascii_case("tgz"))
        || lower_name.ends_with(".tar.gz");

    if input_path.is_dir() {
        ingest_directory_batches(input_path, &scoped_opts, writer, acc)
    } else if is_tar {
        let bytes = fs::metadata(input_path).map_or(0, |m| m.len());
        let mut stream = BufferedFileStream::open(input_path)?;
        let dedup = stream_tar_archive(&mut stream, |batch| {
            process_entry_batch(batch, &scoped_opts, writer, acc)
        })?;
        acc.deduplicated_pdb_entries += dedup;
        artifacts.push(lookup_or_hash_input_artifact(input_path));
        Ok(bytes)
    } else {
        let payload = fs::read(input_path)?;
        let bytes = payload.len() as u64;
        let artifact = record_in_memory_input_artifact(input_path, &payload);
        let batch = vec![RawArchiveEntry {
            name: file_name_str.to_owned(),
            payload,
        }];
        process_entry_batch(&batch, &scoped_opts, writer, acc)?;
        artifacts.push(artifact);
        Ok(bytes)
    }
}

/// High-throughput parallel 3D structure ingestion from one or more `.cif`/`.pdb`/`.gz` files,
/// directories of structure files, or `.tar`/`.tar.gz` proteome archives into a single atomic `.p3d`
/// Orthogonal Structural Vault.
pub fn ingest_3d_paths(
    input_paths: &[PathBuf],
    output_path: &Path,
    options: &P3dIngestOptions,
) -> anyhow::Result<P3dIngestReport> {
    if input_paths.is_empty() {
        anyhow::bail!("At least one --input path is required for ingest_3d_paths");
    }
    ensure_output_does_not_alias_inputs(input_paths, output_path)?;

    let t0 = Instant::now();
    let spool_dir = output_path
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .to_path_buf();
    let mut writer = StructureVaultWriter::new()
        .with_header_codec(options.header_codec)
        .with_spool_dir(spool_dir);
    let mut acc = BatchMetricsAccumulator {
        sifts: SiftsCrossRefTable::load_from_options(options)?,
        ..BatchMetricsAccumulator::default()
    };
    let mut total_input_bytes = 0u64;
    let mut artifacts = Vec::with_capacity(input_paths.len());

    for input_path in input_paths {
        total_input_bytes +=
            ingest_single_input_path(input_path, options, &mut writer, &mut acc, &mut artifacts)?;
    }

    if writer.num_chains() == 0 {
        anyhow::bail!("No valid 3D polypeptide chains found in input path(s)");
    }

    writer.resolve_staged_chain_termini(
        pvault_storage::metadata::global_uniprot_reference().as_deref(),
    );

    let first_lower = input_paths[0]
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("structures")
        .to_ascii_lowercase();
    let prov = resolve_ingest_provenance(
        &first_lower,
        input_paths.len() > 1,
        options,
        &writer,
        &artifacts,
    );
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
        input_bytes: total_input_bytes,
        output_p3d_bytes,
        elapsed_secs: t0.elapsed().as_secs_f64(),
        sampled_rmsd_count: acc.sampled_rmsd_count,
        mean_backbone_rmsd_angstroms: mean_rmsd,
        max_backbone_rmsd_angstroms: acc.sampled_rmsd_max,
        provenance: prov,
    })
}

/// High-throughput parallel 3D structure ingestion from a single `.cif`/`.pdb`/`.gz` file,
/// directory of structure files, or `.tar`/`.tar.gz` proteome archive (e.g. `UP000000625_83333_ECOLI_v4.tar`)
/// into an atomic `.p3d` Orthogonal Structural Vault.
pub fn ingest_3d_path(
    input_path: &Path,
    output_path: &Path,
    options: &P3dIngestOptions,
) -> anyhow::Result<P3dIngestReport> {
    ingest_3d_paths(&[input_path.to_path_buf()], output_path, options)
}
