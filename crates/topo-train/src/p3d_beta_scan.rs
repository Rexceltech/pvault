//! Direct Commercial-Clean `structures.p3d` $\beta$-Barrel Outer-Membrane Protein (`BetaOmp`)
//! `SilverSlab3d` Scanner (`RM-176` v2, `INV-TOPO-P3D-BETA-MINING-1`).
//!
//! Mines uncovered commercial-clean `AFDB` (`CC-BY-4.0`) and `wwPDB` (`CC0-1.0`) $\beta$-barrels
//! via a 3-stage zero-false-negative streaming pipeline:
//! - **Stage A**: Single-pass zero-copy `SoaStructure3dView` sheet upper-bound prefilter +
//!   unconditional `SeqHash64` transitive quarantine stem harvest + per-accession top-chain grouping.
//! - **Stage B**: Vault precursor & `<30%`-ID cluster resolution (`sprot2503` + `uniref30_2601`),
//!   full transitive quarantine closure propagation, and strict post-closure precursor length
//!   (`min_seq_len..=max_seq_len`) & canonical-AA gating.
//! - **Stage C**: Bounded chunked (`4,096` accessions) `rayon` evaluation with exact Cauchy-Schwarz
//!   7-strand β-barrel prefiltering before `RM-177` `detect_membrane_slab`, single-pass full-length
//!   AFDB 10-channel feature reuse (`0` `PDB100` 3D features), and `BetaOmp` Anti-SP-Poisoning
//!   N-terminal `SEC_SPI` marginalization.

use crate::crf_labels::{CrfMaskBuildSpec, SilverSlabNonTmPolicy, build_crf_label_masks};
use crate::features_3d::{
    Afdb3dFeaturesV2, AfdbV2FeatureInputs, ChainSlabProjectionInput, MIN_BETA_BARREL_SHEET_AA,
    ProjectedChainSlab, SlabConfidenceGate, build_atom_to_precursor_map,
    extract_best_afdb_3d_features_v2, extract_strict_full_length_afdb_features_v2,
    has_possible_beta_barrel_strands_for_atoms, is_commercial_afdb, is_commercial_pdb,
    is_full_length_afdb_eligible, passes_silver_slab_gate,
    passes_strict_unannotated_beta_barrel_gate, project_evaluated_chain_slab,
};
use crate::quarantine::{QuarantineIndex, batch_resolve_vault_clusters};
use crate::quarantine_homolog::LocalHomologScratch;
use crate::shard_io::SkippedCounters;
use crate::types::{CoarseTaxonomy, SlabSourceKind, TopoProteinClass};
use crate::uniprot_tsv::normalize_accession_stem;
use pvault_3d::dssp::compute_dssp_secondary_structure_with_gaps;
use pvault_3d::hse::compute_hse_up_counts;
use pvault_3d::membrane_slab::{MembraneSlabClass, MembraneSlabInput, detect_membrane_slab};
use pvault_core::types::{
    P3dChainId, RefSegmentTarget, Residue, SeqHash64, SeqId, StructureSource,
    canonicalize_polymer_gap_runs,
};
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::backend::LocalP3dMmapStorage;
use pvault_storage::p3d::format::P3dPinnedIndexView;
use pvault_storage::p3d::reader::StructureVaultReader;
use pvault_storage::reader::VaultReader;
use pvault_storage::taxonomy::TaxPvtaxView;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::time::Instant;

/// Bounded chunk size for Stage B precursor decoding and Stage C β-barrel evaluation.
const SCAN_CHUNK_SIZE: usize = 4_096;

/// Zero-FN Stage A sheet floor (`44 aa`, `4 aa` below `MIN_BETA_BARREL_SHEET_AA = 48`) combined
/// with `+2` quantization steps (`+1.0%` slack) over `SoaStructure3dView::sheet_pct_q`.
const SOA_SHEET_FLOOR_AA: usize = 44;
const SOA_SHEET_Q_SLACK: usize = 2;

/// Summary diagnostics for direct `structures.p3d` β-OMP mining persisted in `manifest.json`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct P3dBetaScanStats {
    pub total_p3d_chains: usize,
    pub soa_sheet_prefilter_passed: usize,
    pub closure_stems_harvested: usize,
    pub unique_uncovered_accs: usize,
    pub vault_mapped_accs: usize,
    pub quarantine_skipped_accs: usize,
    pub dssp_strand_prefilter_passed: usize,
    pub beta_omp_slab_detected: usize,
    pub beta_omp_admitted: usize,
    pub beta_omp_by_superkingdom: BTreeMap<String, usize>,
    pub scan_elapsed_secs: f64,
}

#[derive(Copy, Clone, Debug)]
struct RankedAfdbChain {
    mean_plddt: u8,
    span_len: u16,
    cid: P3dChainId,
}

#[derive(Copy, Clone, Debug)]
struct RankedPdbChain {
    eff_len: u16,
    res_key: u16,
    b_key: u8,
    cid: P3dChainId,
}

#[derive(Clone, Debug, Default)]
struct CandidateChainGroup {
    afdb: Vec<RankedAfdbChain>,
    pdb: Vec<RankedPdbChain>,
}

impl CandidateChainGroup {
    fn insert_afdb(&mut self, cand: RankedAfdbChain) {
        if self.afdb.iter().any(|x| x.cid == cand.cid) {
            return;
        }
        self.afdb.push(cand);
        self.afdb.sort_unstable_by(|a, b| {
            b.mean_plddt
                .cmp(&a.mean_plddt)
                .then_with(|| b.span_len.cmp(&a.span_len))
                .then_with(|| a.cid.get().cmp(&b.cid.get()))
        });
        self.afdb.truncate(2);
    }

    fn insert_pdb(&mut self, cand: RankedPdbChain) {
        if self.pdb.iter().any(|x| x.cid == cand.cid) {
            return;
        }
        self.pdb.push(cand);
        self.pdb.sort_unstable_by(|a, b| {
            b.eff_len
                .cmp(&a.eff_len)
                .then_with(|| a.res_key.cmp(&b.res_key))
                .then_with(|| a.b_key.cmp(&b.b_key))
                .then_with(|| a.cid.get().cmp(&b.cid.get()))
        });
        self.pdb.truncate(2);
    }
}

/// Compact post-Stage-B metadata kept in memory until Stage C (no `Vec<Residue>` retained).
#[derive(Clone, Debug)]
pub(crate) struct StageBCandidateMeta {
    pub accession: String,
    pub sprot_seq_id: Option<SeqId>,
    pub u30_seq_id: Option<SeqId>,
    pub u30_cid: Option<u32>,
    pub sprot_cid: Option<u32>,
    pub seq_hash64: u64,
    pub tax_id: u32,
    pub afdb_cids: Vec<P3dChainId>,
    pub pdb_cids: Vec<P3dChainId>,
}

/// Admitted direct-mined β-OMP candidate returned by Stage C for unified shard emission.
pub(crate) struct DirectBetaOmpHit {
    pub accession: String,
    pub tax_id: u32,
    pub coarse_tax: CoarseTaxonomy,
    pub seq: Vec<Residue>,
    pub seq_hash64: u64,
    pub u30_seq_id: Option<SeqId>,
    pub u30_cid: Option<u32>,
    pub sprot_cid: Option<u32>,
    pub slab: ProjectedChainSlab,
    pub afdb_features: Option<Afdb3dFeaturesV2>,
    pub label_masks: Vec<u16>,
    pub n_term_sorting_marginalized: bool,
    pub has_adjacent_tm_junction: bool,
}

/// Shared read-only vaults and thresholds for Stages A & B.
pub(crate) struct P3dBetaPrepareCtx<'a> {
    pub p3d_reader: &'a StructureVaultReader<LocalP3dMmapStorage>,
    pub u30_reader: &'a VaultReader<LocalMmapStorage>,
    pub sprot_reader: &'a VaultReader<LocalMmapStorage>,
    pub tsv_covered_accs: &'a HashSet<String>,
    pub slab_gate: SlabConfidenceGate,
    pub min_seq_len: u16,
    pub max_seq_len: u16,
}

/// Outputs of Stages A & B handed into the unified post-closure quarantine drop pass.
pub(crate) struct StageBPrepareResult {
    pub candidates: Vec<StageBCandidateMeta>,
    pub stats: P3dBetaScanStats,
    pub pre_dropped_u30: usize,
    pub pre_dropped_sprot: usize,
}

/// Executes Stage A (zero-copy `SoA` prefilter + unconditional `SeqHash64` closure harvest) and
/// Stage B (vault cluster mapping, full transitive quarantine closure, and post-closure precursor
/// length/canonical-AA bounds gating).
pub(crate) fn prepare_p3d_beta_candidates(
    ctx: &P3dBetaPrepareCtx<'_>,
    quarantine: &mut QuarantineIndex,
    skipped: &mut SkippedCounters,
) -> StageBPrepareResult {
    let t0 = Instant::now();
    let mut stats = P3dBetaScanStats::default();
    let (grouped, closure_stems) = run_stage_a_soa_prefilter(ctx, quarantine, &mut stats);

    // Resolve all harvested `SeqHash64` closure stems BEFORE evaluating Stage B drops.
    if !closure_stems.is_empty() {
        let mut sorted_closure: Vec<String> = closure_stems.into_iter().collect();
        sorted_closure.sort_unstable();
        sorted_closure.dedup();
        stats.closure_stems_harvested = sorted_closure.len();
        for (_, cid) in batch_resolve_vault_clusters(ctx.u30_reader, &sorted_closure).into_values()
        {
            quarantine.u30_clusters.insert(cid);
        }
        for (_, cid) in
            batch_resolve_vault_clusters(ctx.sprot_reader, &sorted_closure).into_values()
        {
            quarantine.sprot_clusters.insert(cid);
        }
    }

    stats.unique_uncovered_accs = grouped.len();
    if grouped.is_empty() {
        stats.scan_elapsed_secs = t0.elapsed().as_secs_f64();
        return StageBPrepareResult {
            candidates: Vec::new(),
            stats,
            pre_dropped_u30: 0,
            pre_dropped_sprot: 0,
        };
    }

    let mut sorted_accs: Vec<String> = grouped.keys().cloned().collect();
    sorted_accs.sort_unstable();
    let sprot_map = batch_resolve_vault_clusters(ctx.sprot_reader, &sorted_accs);
    let u30_map = batch_resolve_vault_clusters(ctx.u30_reader, &sorted_accs);

    let mut to_decode: Vec<StageBDecodeTask> = Vec::new();
    let mut pre_dropped_u30 = 0usize;
    let mut pre_dropped_sprot = 0usize;
    for acc in sorted_accs {
        let Some(group) = grouped.get(&acc) else {
            continue;
        };
        let sprot_hit = sprot_map.get(&acc).copied();
        let u30_hit = u30_map.get(&acc).copied();
        if sprot_hit.is_none() && u30_hit.is_none() {
            continue;
        }
        stats.vault_mapped_accs += 1;
        let u30_cid = u30_hit.map(|(_, c)| c);
        let sprot_cid = sprot_hit.map(|(_, c)| c);
        let u30_hit_q = u30_cid.is_some_and(|c| quarantine.u30_clusters.contains(&c));
        let sprot_hit_q = sprot_cid.is_some_and(|c| quarantine.sprot_clusters.contains(&c));
        let all_mapped_quarantined =
            (u30_cid.is_none() || u30_hit_q) && (sprot_cid.is_none() || sprot_hit_q);
        if all_mapped_quarantined {
            stats.quarantine_skipped_accs += 1;
            skipped.skipped_quarantined += 1;
            if u30_hit_q {
                pre_dropped_u30 += 1;
            } else {
                pre_dropped_sprot += 1;
            }
            continue;
        }
        to_decode.push(StageBDecodeTask {
            accession: acc,
            sprot_seq_id: sprot_hit.map(|(sid, _)| sid),
            u30_seq_id: u30_hit.map(|(sid, _)| sid),
            u30_cid,
            sprot_cid,
            afdb_cids: group.afdb.iter().map(|x| x.cid).collect(),
            pdb_cids: group.pdb.iter().map(|x| x.cid).collect(),
        });
    }

    let stage_b_ready = decode_stage_b_chunks(ctx, &to_decode, quarantine, skipped);
    stats.scan_elapsed_secs = t0.elapsed().as_secs_f64();
    StageBPrepareResult {
        candidates: stage_b_ready,
        stats,
        pre_dropped_u30,
        pre_dropped_sprot,
    }
}

struct StageBDecodeTask {
    accession: String,
    sprot_seq_id: Option<SeqId>,
    u30_seq_id: Option<SeqId>,
    u30_cid: Option<u32>,
    sprot_cid: Option<u32>,
    afdb_cids: Vec<P3dChainId>,
    pdb_cids: Vec<P3dChainId>,
}

enum StageBDecodeRes {
    Ready(Box<StageBCandidateMeta>),
    Filtered(StageBFilterReason, String, u64, Option<u32>, Option<u32>),
    Unmapped,
}

#[repr(u8)]
#[derive(Copy, Clone)]
enum StageBFilterReason {
    TooShort,
    TooLong,
    NoCanonicalAa,
}

fn decode_stage_b_chunks(
    ctx: &P3dBetaPrepareCtx<'_>,
    tasks: &[StageBDecodeTask],
    quarantine: &mut QuarantineIndex,
    skipped: &mut SkippedCounters,
) -> Vec<StageBCandidateMeta> {
    let mut out = Vec::new();
    for chunk in tasks.chunks(SCAN_CHUNK_SIZE) {
        let decoded: Vec<StageBDecodeRes> = chunk
            .par_iter()
            .map(|task| decode_one_stage_b_task(task, ctx))
            .collect();
        for res in decoded {
            match res {
                StageBDecodeRes::Ready(meta) => {
                    quarantine.propagate_transitive_candidate(
                        &meta.accession,
                        meta.seq_hash64,
                        meta.u30_cid,
                        meta.sprot_cid,
                    );
                    out.push(*meta);
                }
                StageBDecodeRes::Filtered(reason, acc, seq_hash64, u30_cid, sprot_cid) => {
                    quarantine.propagate_transitive_candidate(&acc, seq_hash64, u30_cid, sprot_cid);
                    match reason {
                        StageBFilterReason::TooShort => skipped.skipped_too_short += 1,
                        StageBFilterReason::TooLong => skipped.skipped_too_long += 1,
                        StageBFilterReason::NoCanonicalAa => skipped.skipped_no_canonical_aa += 1,
                    }
                }
                StageBDecodeRes::Unmapped => {
                    skipped.skipped_unmapped_seq += 1;
                }
            }
        }
    }
    out
}

fn decode_one_stage_b_task(
    task: &StageBDecodeTask,
    ctx: &P3dBetaPrepareCtx<'_>,
) -> StageBDecodeRes {
    let Some(seq) = task
        .sprot_seq_id
        .and_then(|sid| ctx.sprot_reader.decode_sequence(sid).ok())
        .or_else(|| {
            task.u30_seq_id
                .and_then(|sid| ctx.u30_reader.decode_sequence(sid).ok())
        })
    else {
        return StageBDecodeRes::Unmapped;
    };
    let seq_hash64 = SeqHash64::compute(&seq).get();
    if seq.len() < usize::from(ctx.min_seq_len) {
        return StageBDecodeRes::Filtered(
            StageBFilterReason::TooShort,
            task.accession.clone(),
            seq_hash64,
            task.u30_cid,
            task.sprot_cid,
        );
    }
    if seq.len() > usize::from(ctx.max_seq_len) {
        return StageBDecodeRes::Filtered(
            StageBFilterReason::TooLong,
            task.accession.clone(),
            seq_hash64,
            task.u30_cid,
            task.sprot_cid,
        );
    }
    if !seq.iter().any(|r| r.as_usize() < 20) {
        return StageBDecodeRes::Filtered(
            StageBFilterReason::NoCanonicalAa,
            task.accession.clone(),
            seq_hash64,
            task.u30_cid,
            task.sprot_cid,
        );
    }
    let tax_id = task
        .sprot_seq_id
        .and_then(|sid| ctx.sprot_reader.metadata().seq_tax_id(sid))
        .or_else(|| {
            task.u30_seq_id
                .and_then(|sid| ctx.u30_reader.metadata().seq_tax_id(sid))
        })
        .map_or(0, pvault_core::types::TaxId::get);
    StageBDecodeRes::Ready(Box::new(StageBCandidateMeta {
        accession: task.accession.clone(),
        sprot_seq_id: task.sprot_seq_id,
        u30_seq_id: task.u30_seq_id,
        u30_cid: task.u30_cid,
        sprot_cid: task.sprot_cid,
        seq_hash64,
        tax_id,
        afdb_cids: task.afdb_cids.clone(),
        pdb_cids: task.pdb_cids.clone(),
    }))
}

fn run_stage_a_soa_prefilter(
    ctx: &P3dBetaPrepareCtx<'_>,
    quarantine: &QuarantineIndex,
    stats: &mut P3dBetaScanStats,
) -> (HashMap<String, CandidateChainGroup>, HashSet<String>) {
    let view = ctx.p3d_reader.index_view();
    let chains = view.chains();
    let soa = view.soa_3d();
    stats.total_p3d_chains = chains.len();

    let mut grouped: HashMap<String, CandidateChainGroup> = HashMap::new();
    let mut closure_stems: HashSet<String> = HashSet::new();
    let mut acc_buf: Vec<String> = Vec::with_capacity(4);

    for (c_idx, entry) in chains.iter().enumerate() {
        let Ok(raw_cid) = u32::try_from(c_idx) else {
            continue;
        };
        let Some(cid) = P3dChainId::new(raw_cid) else {
            continue;
        };
        let Some(src) = soa.source(c_idx) else {
            continue;
        };

        // Unconditional transitive closure harvest for any `.p3d` chain matching an oracle
        // `SeqHash64` (catches non-UniProt FASTA headers before Stage B).
        if quarantine.seq_hashes.contains(&entry.seq_hash64) {
            acc_buf.clear();
            extract_chain_canonical_accs(ctx.p3d_reader, &view, cid, src, &mut acc_buf);
            for acc in &acc_buf {
                closure_stems.insert(acc.clone());
            }
            continue;
        }

        let is_afdb = is_commercial_afdb(src);
        let is_pdb = is_commercial_pdb(src);
        if !is_afdb && !is_pdb {
            continue;
        }
        let span_len = usize::from(entry.span_len);
        if span_len < MIN_BETA_BARREL_SHEET_AA {
            continue;
        }
        let afdb_plddt = if is_afdb {
            if entry.span_len > ctx.max_seq_len {
                continue;
            }
            let Some(p) = soa.predicted_mean_plddt_at(c_idx) else {
                continue;
            };
            if p < ctx.slab_gate.min_afdb_slab_mean_plddt {
                continue;
            }
            p
        } else {
            0
        };

        // Exact zero-FN Kabsch-Sander sheet upper-bound prefilter (`sheet_pct_q` in 0.5% steps).
        let sq = usize::from(soa.sheet_pct_q(c_idx));
        if sq <= 200 && span_len.saturating_mul(sq + SOA_SHEET_Q_SLACK) < SOA_SHEET_FLOOR_AA * 200 {
            continue;
        }
        stats.soa_sheet_prefilter_passed += 1;

        acc_buf.clear();
        extract_chain_canonical_accs(ctx.p3d_reader, &view, cid, src, &mut acc_buf);
        for acc in &acc_buf {
            if ctx.tsv_covered_accs.contains(acc)
                || quarantine.acc_stems.contains(acc)
                || closure_stems.contains(acc)
            {
                continue;
            }
            let grp = grouped.entry(acc.clone()).or_default();
            if is_afdb {
                grp.insert_afdb(RankedAfdbChain {
                    mean_plddt: afdb_plddt,
                    span_len: entry.span_len,
                    cid,
                });
            } else {
                let eff_len =
                    view.effective_target_atom_len(cid, RefSegmentTarget::ExactAccession(acc));
                if eff_len < u16::try_from(MIN_BETA_BARREL_SHEET_AA).unwrap_or(48) {
                    continue;
                }
                let res_h = soa.resolution_hundredths_at(c_idx);
                let res_key = if res_h == 0 { u16::MAX } else { res_h };
                let mean_b = soa.mean_plddt_q(c_idx);
                let b_key = if mean_b == 0 { u8::MAX } else { mean_b };
                grp.insert_pdb(RankedPdbChain {
                    eff_len,
                    res_key,
                    b_key,
                    cid,
                });
            }
        }
    }

    for stem in &closure_stems {
        grouped.remove(stem);
    }
    grouped.retain(|_, g| !g.afdb.is_empty() || !g.pdb.is_empty());
    (grouped, closure_stems)
}

fn extract_chain_canonical_accs(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    view: &P3dPinnedIndexView<'_>,
    cid: P3dChainId,
    src: StructureSource,
    out: &mut Vec<String>,
) {
    let mut push_norm = |raw: &str| {
        let norm = normalize_accession_stem(raw);
        if !norm.is_empty() && !out.contains(&norm) {
            out.push(norm);
        }
    };
    if is_commercial_afdb(src) {
        if let Some(sid) = SeqId::new(cid.get())
            && let Ok(prim) = p3d.metadata().get_accession(sid)
        {
            push_norm(&prim);
        }
        return;
    }
    if is_commercial_pdb(src) {
        if let Some(sec) = p3d.secondary_accession(cid) {
            push_norm(sec);
        }
        for seg in view.chain_ref_segments(cid) {
            push_norm(seg.ref_accession_str());
        }
    }
}

/// Shared read-only context for Stage C chunked β-barrel evaluation.
pub(crate) struct P3dBetaEvalCtx<'a> {
    pub p3d_reader: &'a StructureVaultReader<LocalP3dMmapStorage>,
    pub u30_reader: &'a VaultReader<LocalMmapStorage>,
    pub sprot_reader: &'a VaultReader<LocalMmapStorage>,
    pub tax_view: &'a TaxPvtaxView,
    pub quarantine: &'a QuarantineIndex,
    pub slab_gate: SlabConfidenceGate,
}

enum StageCEvalOutcome {
    Admitted(Box<DirectBetaOmpHit>),
    QuarantinedLocalHomolog {
        dssp_passed: bool,
        slab_detected: bool,
    },
    UnsatisfiableMask {
        dssp_passed: bool,
        slab_detected: bool,
    },
    Rejected {
        dssp_passed: bool,
        slab_detected: bool,
    },
}

/// Executes Stage C over quarantined Stage B survivors in bounded `4,096`-accession chunks,
/// returning admitted `BetaOmp` `SilverSlab3d` hits and updating `stats` / `skipped` / `q_summary`.
pub(crate) fn evaluate_p3d_beta_survivors(
    survivors: &[StageBCandidateMeta],
    ctx: &P3dBetaEvalCtx<'_>,
    stats: &mut P3dBetaScanStats,
    skipped: &mut SkippedCounters,
    dropped_local_homolog: &mut usize,
) -> Vec<DirectBetaOmpHit> {
    let t0 = Instant::now();
    let mut hits = Vec::new();

    for chunk in survivors.chunks(SCAN_CHUNK_SIZE) {
        let chunk_res: Vec<StageCEvalOutcome> = chunk
            .par_iter()
            .map_init(LocalHomologScratch::default, |scratch, meta| {
                evaluate_one_beta_candidate(meta, ctx, scratch)
            })
            .collect();
        for outcome in chunk_res {
            match outcome {
                StageCEvalOutcome::Admitted(hit) => {
                    stats.dssp_strand_prefilter_passed += 1;
                    stats.beta_omp_slab_detected += 1;
                    stats.beta_omp_admitted += 1;
                    *stats
                        .beta_omp_by_superkingdom
                        .entry(hit.coarse_tax.as_str().to_owned())
                        .or_insert(0) += 1;
                    hits.push(*hit);
                }
                StageCEvalOutcome::QuarantinedLocalHomolog {
                    dssp_passed,
                    slab_detected,
                } => {
                    if dssp_passed {
                        stats.dssp_strand_prefilter_passed += 1;
                    }
                    if slab_detected {
                        stats.beta_omp_slab_detected += 1;
                    }
                    stats.quarantine_skipped_accs += 1;
                    skipped.skipped_quarantined += 1;
                    *dropped_local_homolog += 1;
                }
                StageCEvalOutcome::UnsatisfiableMask {
                    dssp_passed,
                    slab_detected,
                } => {
                    if dssp_passed {
                        stats.dssp_strand_prefilter_passed += 1;
                    }
                    if slab_detected {
                        stats.beta_omp_slab_detected += 1;
                    }
                    skipped.skipped_unsatisfiable_mask += 1;
                }
                StageCEvalOutcome::Rejected {
                    dssp_passed,
                    slab_detected,
                } => {
                    if dssp_passed {
                        stats.dssp_strand_prefilter_passed += 1;
                    }
                    if slab_detected {
                        stats.beta_omp_slab_detected += 1;
                    }
                }
            }
        }
    }

    stats.scan_elapsed_secs += t0.elapsed().as_secs_f64();
    hits
}

struct SelectedBetaSlab {
    dssp_passed: bool,
    slab_detected: bool,
    winning_slab: Option<ProjectedChainSlab>,
    winning_afdb_feats: Option<Afdb3dFeaturesV2>,
    chain_tax_id: u32,
}

fn select_winning_beta_omp_slab(
    meta: &StageBCandidateMeta,
    seq: &[Residue],
    ctx: &P3dBetaEvalCtx<'_>,
) -> SelectedBetaSlab {
    let mut out = SelectedBetaSlab {
        dssp_passed: false,
        slab_detected: false,
        winning_slab: None,
        winning_afdb_feats: None,
        chain_tax_id: 0,
    };

    // 1. Evaluate PDB100 candidates first (matching `select_silver_slab` experimental priority).
    for &cid in &meta.pdb_cids {
        if let Some(res) = try_eval_chain_for_beta_omp(&ChainBetaEvalInput {
            p3d: ctx.p3d_reader,
            cid,
            norm_acc: &meta.accession,
            precursor: seq,
            source_kind: SlabSourceKind::Pdb100,
            slab_gate: &ctx.slab_gate,
            extract_afdb_feats: false,
        }) {
            out.dssp_passed |= res.dssp_passed;
            out.slab_detected |= res.slab_detected;
            if let Some(proj) = res.projected_slab {
                out.winning_slab = Some(proj);
                out.chain_tax_id = res.chain_tax_id;
                return out;
            }
        }
    }

    // 2. If no PDB100 β-OMP slab passed, evaluate AFDB candidates with single-pass v2 feature reuse.
    for &cid in &meta.afdb_cids {
        if let Some(res) = try_eval_chain_for_beta_omp(&ChainBetaEvalInput {
            p3d: ctx.p3d_reader,
            cid,
            norm_acc: &meta.accession,
            precursor: seq,
            source_kind: SlabSourceKind::Afdb,
            slab_gate: &ctx.slab_gate,
            extract_afdb_feats: true,
        }) {
            out.dssp_passed |= res.dssp_passed;
            out.slab_detected |= res.slab_detected;
            if let Some(proj) = res.projected_slab {
                out.winning_slab = Some(proj);
                out.winning_afdb_feats = res.afdb_feats;
                out.chain_tax_id = res.chain_tax_id;
                return out;
            }
        }
    }

    out
}

fn evaluate_one_beta_candidate(
    meta: &StageBCandidateMeta,
    ctx: &P3dBetaEvalCtx<'_>,
    scratch: &mut LocalHomologScratch,
) -> StageCEvalOutcome {
    let Some(seq) = meta
        .sprot_seq_id
        .and_then(|sid| ctx.sprot_reader.decode_sequence(sid).ok())
        .or_else(|| {
            meta.u30_seq_id
                .and_then(|sid| ctx.u30_reader.decode_sequence(sid).ok())
        })
    else {
        return StageCEvalOutcome::Rejected {
            dssp_passed: false,
            slab_detected: false,
        };
    };

    let selected = select_winning_beta_omp_slab(meta, &seq, ctx);
    let dssp_passed = selected.dssp_passed;
    let slab_detected = selected.slab_detected;
    let Some(slab) = selected.winning_slab else {
        return StageCEvalOutcome::Rejected {
            dssp_passed,
            slab_detected,
        };
    };

    // If the winning slab came from PDB100, check whether a full-length AFDB chain exists for
    // 10-channel input features (`INV-TOPO-NO-NTERM-3D-SHORTCUT-1`: NEVER use PDB100 features).
    let winning_afdb_feats =
        if selected.winning_afdb_feats.is_none() && slab.source == SlabSourceKind::Pdb100 {
            let seq_hash =
                SeqHash64::from_raw(meta.seq_hash64).unwrap_or_else(|| SeqHash64::compute(&seq));
            extract_best_afdb_3d_features_v2(ctx.p3d_reader, &meta.accession, "", &seq, seq_hash)
        } else {
            selected.winning_afdb_feats
        };

    let effective_tax_id = if meta.tax_id != 0 {
        meta.tax_id
    } else {
        selected.chain_tax_id
    };
    let coarse_tax = resolve_coarse_tax(ctx.tax_view, effective_tax_id);
    // Archaea lack canonical outer-membrane β-barrels (100% of archaeal hits were soluble
    // αββα PT-barrels like MptA or TruA/TruD/Pus10), and unresolved/viral taxa produced only
    // capsid/spike false positives; admit strictly Bacteria + Eukaryota (mito/chloroplast OMPs).
    if !matches!(coarse_tax, CoarseTaxonomy::Bac | CoarseTaxonomy::Euk) {
        return StageCEvalOutcome::Rejected {
            dssp_passed,
            slab_detected,
        };
    }

    // Apply Axis-5 local-alignment homology quarantine strictly to verified β-OMP survivors
    // (`~50–100` chains instead of `266k` non-β-barrel `.p3d` chains), before CRF admission.
    if ctx.quarantine.check_local_homolog(&seq, scratch) {
        return StageCEvalOutcome::QuarantinedLocalHomolog {
            dssp_passed,
            slab_detected,
        };
    }

    // Enforce `BetaOmp` Anti-SP-Poisoning N-terminal `SEC_SPI` marginalization (`has_rule_only_sorting = true`)
    // and v3 `SilverSlab3d` barrel-domain non-strand partial masking (`D4 P2-3`).
    let mask_spec = CrfMaskBuildSpec {
        seq_len: seq.len(),
        primary_class: TopoProteinClass::BetaOmp,
        coarse_tax,
        verified_sorting: None,
        has_rule_only_sorting: true,
        tm_spans: &slab.spans,
        topo_doms: &[],
        intramems: &[],
        slab_observed: Some(&slab.slab_observed),
        silver_slab_non_tm_policy: SilverSlabNonTmPolicy::DEFAULT_V3,
        protected_loop_positions_1based: &[],
        min_tm_duration_aa: pvault_core::biophysics::pvtopo::PVTOPO_DEFAULT_MIN_TM_DURATION_AA,
    };
    let Some(mask_res) = build_crf_label_masks(&mask_spec) else {
        return StageCEvalOutcome::UnsatisfiableMask {
            dssp_passed,
            slab_detected,
        };
    };

    StageCEvalOutcome::Admitted(Box::new(DirectBetaOmpHit {
        accession: meta.accession.clone(),
        tax_id: effective_tax_id,
        coarse_tax,
        seq,
        seq_hash64: meta.seq_hash64,
        u30_seq_id: meta.u30_seq_id,
        u30_cid: meta.u30_cid,
        sprot_cid: meta.sprot_cid,
        slab,
        afdb_features: winning_afdb_feats,
        label_masks: mask_res.label_masks,
        n_term_sorting_marginalized: mask_res.n_term_sorting_marginalized,
        has_adjacent_tm_junction: mask_res.adjacent_tm_junctions_relaxed > 0,
    }))
}

struct ChainBetaEvalInput<'a> {
    p3d: &'a StructureVaultReader<LocalP3dMmapStorage>,
    cid: P3dChainId,
    norm_acc: &'a str,
    precursor: &'a [Residue],
    source_kind: SlabSourceKind,
    slab_gate: &'a SlabConfidenceGate,
    extract_afdb_feats: bool,
}

struct ChainBetaEvalOutcome {
    projected_slab: Option<ProjectedChainSlab>,
    afdb_feats: Option<Afdb3dFeaturesV2>,
    chain_tax_id: u32,
    dssp_passed: bool,
    slab_detected: bool,
}

impl ChainBetaEvalOutcome {
    const fn rejected(dssp_passed: bool, slab_detected: bool) -> Self {
        Self {
            projected_slab: None,
            afdb_feats: None,
            chain_tax_id: 0,
            dssp_passed,
            slab_detected,
        }
    }
}

fn try_eval_chain_for_beta_omp(inp: &ChainBetaEvalInput<'_>) -> Option<ChainBetaEvalOutcome> {
    let chain = inp.p3d.load_chain(inp.cid).ok()?;
    let source_ok = match inp.source_kind {
        SlabSourceKind::Afdb => is_commercial_afdb(chain.source),
        SlabSourceKind::Pdb100 => is_commercial_pdb(chain.source),
        SlabSourceKind::None => false,
    };
    if !source_ok {
        return None;
    }
    let atoms = chain
        .ensemble
        .state0
        .reconstruct_full(&chain.residues)
        .ok()?;
    let n = atoms.len().min(chain.residues.len());
    if n < MIN_BETA_BARREL_SHEET_AA || inp.precursor.is_empty() {
        return None;
    }
    let canon_gaps = canonicalize_polymer_gap_runs(&chain.ensemble.state0.gap_runs, n);
    let dssp = compute_dssp_secondary_structure_with_gaps(&atoms[..n], None, &canon_gaps);
    let quality = chain.quality_track();

    // Exact zero-FN Cauchy-Schwarz β-strand prefilter: skips Branch A AlphaTm scan on non-barrels.
    if !has_possible_beta_barrel_strands_for_atoms(&atoms[..n], quality, &dssp.states, &canon_gaps)
    {
        return Some(ChainBetaEvalOutcome::rejected(false, false));
    }

    let atom_to_precursor =
        build_atom_to_precursor_map(&chain, &canon_gaps, n, inp.norm_acc, inp.precursor)?;
    let hse_up = compute_hse_up_counts(&atoms[..n]);
    let sp_cleavage_end0 = (chain.span.start().as_usize() == 0)
        .then(|| {
            pvault_core::biophysics::signal_peptide_cleavage_pos(
                pvault_core::types::PolypeptideSlice::full_length(&chain.residues[..n]),
            )
            .map(usize::from)
        })
        .flatten();
    let raw_slab = detect_membrane_slab(&MembraneSlabInput {
        atoms: &atoms[..n],
        residues: &chain.residues[..n],
        gap_runs: &canon_gaps,
        quality,
        dssp_states: Some(&dssp.states),
        hse_up: Some(&hse_up),
        sp_cleavage_end0,
    });
    if raw_slab.class != MembraneSlabClass::BetaOmp {
        return Some(ChainBetaEvalOutcome::rejected(true, false));
    }

    let proj = project_evaluated_chain_slab(&ChainSlabProjectionInput {
        chain: &chain,
        atoms: &atoms[..n],
        dssp_states: &dssp.states,
        atom_to_precursor: &atom_to_precursor,
        precursor_len: inp.precursor.len(),
        source_kind: inp.source_kind,
        raw_slab: &raw_slab,
    });
    if proj.class != MembraneSlabClass::BetaOmp
        || !passes_silver_slab_gate(&proj, inp.precursor.len(), inp.slab_gate)
        || !passes_strict_unannotated_beta_barrel_gate(&proj)
    {
        return Some(ChainBetaEvalOutcome::rejected(true, true));
    }

    let afdb_feats =
        if inp.extract_afdb_feats && is_full_length_afdb_eligible(&chain, &atoms, inp.precursor) {
            extract_strict_full_length_afdb_features_v2(&AfdbV2FeatureInputs {
                chain: &chain,
                atoms: &atoms,
                precursor: inp.precursor,
                dssp_states: &dssp.states,
                hse_up: &hse_up,
                slab: &raw_slab,
            })
        } else {
            None
        };

    let chain_tid = chain.tax_id.map_or(0, pvault_core::types::TaxId::get);
    Some(ChainBetaEvalOutcome {
        projected_slab: Some(proj),
        afdb_feats,
        chain_tax_id: chain_tid,
        dssp_passed: true,
        slab_detected: true,
    })
}

fn resolve_coarse_tax(tax_view: &TaxPvtaxView, tax_id: u32) -> CoarseTaxonomy {
    let Some(tid) = pvault_core::types::TaxId::new(tax_id) else {
        return CoarseTaxonomy::Unknown;
    };
    let Some(node) = tax_view.resolve_tax_id(tid) else {
        return CoarseTaxonomy::Unknown;
    };
    CoarseTaxonomy::from_superkingdom_id(
        node.superkingdom_tax_id.map(pvault_core::types::TaxId::get),
    )
}
