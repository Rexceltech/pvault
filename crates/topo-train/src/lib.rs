//! Zero-Leakage Commercial-Clean Tri-Modal Topology Training Shard Extractor & `RM-177` 3-Bias
//! Auditor (`pvault-topo-train`, `RM-176` Phase 0B).
//!
//! Strictly upholds:
//! - `INV-TOPO-ZERO-LEAKAGE-1`: 4-axis transitive quarantine (`acc_stems`, `seq_hashes`,
//!   `u30_clusters`, `sprot_clusters`) + independent post-build re-read verification over all
//!   staged `.tmp_shard_*.pvtshd` files prior to atomic commit.
//! - `INV-TOPO-NO-NTERM-3D-SHORTCUT-1`: 3D input features exclusively from full-length `AFDB`
//!   (`span_start == 0`, zero gaps, `>= 99%` identity; `0` `PDB100` 3D features).
//! - `INV-TOPO-MSA-PARITY-1`: production `uniref30_2601` MSA pooling + Ekeberg (2013) weighting +
//!   `has_intact_n_term` filtering on `c < 70` + strict `has_msa_col` zeroing.
//! - `INV-TOPO-CRF-SATISFIABLE-1`: 13-state graph-disjoint partial-label CRF masks with Anti-SP /
//!   Anti-TM poisoning guards, canonical isoform-1 filtering, and $O(L \cdot 13^2)$ reachability.
//! - `INV-TOPO-CLUSTER-CV-1`: deterministic 5-fold `<30%`-ID cluster-stratified CV assignment.
//! - `INV-TOPO-PVTSHD01-LAYOUT-1` & `INV-TOPO-ATOMIC-IO-1`: 64B-aligned `bytemuck::Pod` shards,
//!   bounded batched extraction, two-phase atomic commit, and stale-shard pruning.

#![deny(unsafe_code)]

pub mod bias_audit;
pub mod crf_labels;
pub mod features_3d;
pub mod features_msa;
pub mod folds;
pub mod p3d_beta_scan;
pub mod quarantine;
pub mod quarantine_homolog;
pub mod shard_io;
pub mod types;
pub mod uniprot_tsv;

use crate::bias_audit::{
    BiasAuditSample, SlabAuditObs, compute_bias_audit_report, render_bias_audit_markdown,
};
use crate::crf_labels::{
    CrfMaskBuildSpec, SilverSlabNonTmPolicy, SortingPrefixSpec, Span1Based, build_crf_label_masks,
};
use crate::features_3d::{
    Afdb3dFeaturesV2, Protein3dEval, SlabConfidenceGate, evaluate_protein_3d,
    passes_silver_slab_gate, passes_strict_unannotated_beta_barrel_gate,
};
use crate::features_msa::extract_msa_profile;
use crate::folds::{FoldCandidateKey, assign_cluster_stratified_folds};
use crate::p3d_beta_scan::{
    DirectBetaOmpHit, P3dBetaEvalCtx, P3dBetaPrepareCtx, P3dBetaScanStats, StageBCandidateMeta,
    evaluate_p3d_beta_survivors, prepare_p3d_beta_candidates,
};
use crate::quarantine::{
    QuarantineHitReason, QuarantineIndex, QuarantineSummary, batch_resolve_vault_clusters,
};
use crate::quarantine_homolog::LocalHomologScratch;
use crate::shard_io::{
    ClassTierFoldCounts, ExtractedProteinItem, ExtractionTelemetry, ModalityCoverageSummary,
    PvtshdShardBuilder, SkippedCounters, StagedShardSet, TopoTrainManifest,
    verify_staged_shards_zero_leakage, write_text_file_atomic,
};
use crate::types::{
    CanonicalClusterKey, CoarseTaxonomy, DEFAULT_MAX_SEQ_LEN, DEFAULT_MAX_SHARD_BYTES,
    DEFAULT_MIN_SEQ_LEN, LabelSourceTier, MsaExtractMode, NO_AFDB_PLDDT_SENTINEL,
    PvtshdFormatVersion, RawTopoRecord, SlabSourceKind, TopoProteinClass, UNKNOWN_AA_U8,
    UNMAPPED_CLUSTER_ID, col_flags, crf_state, presence_flags,
};
use crate::uniprot_tsv::{
    CandidateParseStats, FtEvidenceTier, SignalKind, SolubleCandidate, SortingTmCandidate,
    TransitKind, TransmemKind, has_twin_arginine_motif, matches_canonical_lipobox,
    parse_soluble_pe1_tsv, parse_sorting_tm_tsv,
};
use anyhow::{Context, Result};
use pvault_3d::membrane_slab::MembraneSlabClass;
use pvault_core::types::{Residue, SeqHash64, SeqId, TaxId};
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::format::IntegrityPolicy;
use pvault_storage::p3d::backend::LocalP3dMmapStorage;
use pvault_storage::p3d::reader::StructureVaultReader;
use pvault_storage::reader::VaultReader;
use pvault_storage::taxonomy::TaxPvtaxView;
use rayon::prelude::*;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// End-to-end configuration for [`run_topo_extract_pipeline`].
#[derive(Clone, Debug)]
pub struct TopoExtractConfig<'a> {
    pub u30_vault: &'a Path,
    pub sprot_vault: &'a Path,
    pub p3d_vault: &'a Path,
    pub tax_pvtax: &'a Path,
    pub sorting_tm_tsv: &'a Path,
    /// Optional supplemental reviewed Swiss-Prot sorting/TM/outer-membrane TSV(s) merged after
    /// `sorting_tm_tsv` (deduplicated by canonical accession stem; primary TSV takes priority).
    pub supplement_sorting_tsvs: &'a [PathBuf],
    pub soluble_pe1_tsv: &'a Path,
    pub exclude_tsvs: &'a [PathBuf],
    pub exclude_fastas: &'a [PathBuf],
    pub out_dir: &'a Path,
    pub bias_audit_report_path: Option<&'a Path>,
    pub msa_mode: MsaExtractMode,
    pub min_seq_len: u16,
    pub max_seq_len: u16,
    pub max_shard_bytes: u64,
    pub slab_gate: SlabConfidenceGate,
    /// When `true`, scans commercial-clean `AFDB` + `wwPDB` chains in `p3d_vault` not already
    /// covered by the TSVs for `BetaOmp` `SilverSlab3d` training examples.
    pub scan_p3d_beta_omp: bool,
    /// Binary shard format version to emit (`PVTSHD02` default, `PVTSHD01` supported).
    pub shard_format: PvtshdFormatVersion,
}

/// Input paths bundle for [`TopoExtractConfig::with_defaults`].
#[derive(Copy, Clone, Debug)]
pub struct TopoExtractPaths<'a> {
    pub u30_vault: &'a Path,
    pub sprot_vault: &'a Path,
    pub p3d_vault: &'a Path,
    pub tax_pvtax: &'a Path,
    pub sorting_tm_tsv: &'a Path,
    pub soluble_pe1_tsv: &'a Path,
    pub exclude_tsvs: &'a [PathBuf],
    pub exclude_fastas: &'a [PathBuf],
    pub out_dir: &'a Path,
}

impl<'a> TopoExtractConfig<'a> {
    /// Constructs a configuration with canonical default bounds (`20..=4096 aa`, `256 MiB` shards,
    /// `PVTSHD02` 10-channel format).
    #[must_use]
    pub fn with_defaults(paths: TopoExtractPaths<'a>) -> Self {
        Self {
            u30_vault: paths.u30_vault,
            sprot_vault: paths.sprot_vault,
            p3d_vault: paths.p3d_vault,
            tax_pvtax: paths.tax_pvtax,
            sorting_tm_tsv: paths.sorting_tm_tsv,
            supplement_sorting_tsvs: &[],
            soluble_pe1_tsv: paths.soluble_pe1_tsv,
            exclude_tsvs: paths.exclude_tsvs,
            exclude_fastas: paths.exclude_fastas,
            out_dir: paths.out_dir,
            bias_audit_report_path: None,
            msa_mode: MsaExtractMode::PooledPass1,
            min_seq_len: DEFAULT_MIN_SEQ_LEN,
            max_seq_len: DEFAULT_MAX_SEQ_LEN,
            max_shard_bytes: DEFAULT_MAX_SHARD_BYTES,
            slab_gate: SlabConfidenceGate::default(),
            scan_p3d_beta_omp: false,
            shard_format: PvtshdFormatVersion::V2,
        }
    }
}

/// Provenance origin of an admitted protein record for coverage telemetry.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum AdmitOrigin {
    SwissProtTsv = 0,
    RescuedNoFtTmBetaOmp = 1,
    DirectP3dBetaOmp = 2,
}

/// Raw pre-extraction candidate carrying its decoded precursor sequence and vault mappings.
struct ResolvedCandidate {
    accession: String,
    entry_name: String,
    tax_id: u32,
    coarse_tax: CoarseTaxonomy,
    seq: Vec<Residue>,
    seq_hash64: u64,
    u30_seq_id: Option<SeqId>,
    u30_cid: Option<u32>,
    sprot_cid: Option<u32>,
    source: CandidateKind,
}

enum CandidateKind {
    SortingTm(Box<SortingTmCandidate>),
    Soluble,
}

struct RawCandidateEntry {
    accession: String,
    entry_name: String,
    tax_id: u32,
    tsv_length: Option<u16>,
    source: CandidateKind,
}

/// Classification outcome for a single quarantined, 3D-evaluated candidate.
struct AdmittedProtein {
    accession: String,
    tax_id: u32,
    coarse_tax: CoarseTaxonomy,
    seq: Vec<Residue>,
    seq_hash64: u64,
    u30_seq_id: Option<SeqId>,
    u30_cid: Option<u32>,
    sprot_cid: Option<u32>,
    cluster_key: CanonicalClusterKey,
    primary_class: TopoProteinClass,
    label_tier: LabelSourceTier,
    cleavage_pos: u16,
    presence_flags: u16,
    tm_span_count: u16,
    slab_orientation_score: f32,
    slab_source: SlabSourceKind,
    afdb_mean_plddt: u8,
    afdb_slab_class: MembraneSlabClass,
    origin: AdmitOrigin,
    label_masks: Vec<u16>,
    struct_3d: Vec<f32>,
    has_3d_col: Vec<bool>,
    n_term_sorting_marginalized: bool,
    has_adjacent_tm_junction: bool,
}

enum EvalOutcome {
    Admitted(Box<AdmittedProtein>, Option<BiasAuditSample>),
    Skipped(SkipReason, Option<BiasAuditSample>),
}

#[repr(u8)]
#[derive(Copy, Clone, Debug)]
enum SkipReason {
    RuleOnlyWithoutSlab,
    MixedRuleTm,
    SlabLowCoverage,
    AmbiguousDualTransit,
    UnsatisfiableMask,
}

/// Executes the complete `RM-176` shard extraction pipeline (`PVTSHD02` default, `PVTSHD01` supported):
/// 1. Loads `.pvault` / `.p3d` / `.pvtax` via zero-copy `mmap` views.
/// 2. Seeds 4-axis quarantine sets from `--exclude-tsv` / `--exclude-fasta` + vault clusters.
/// 3. Streams Swiss-Prot TSVs (+ optional supplements), resolves precursor sequences, runs
///    transitive quarantine closure across BOTH TSV and optional `structures.p3d` β-OMP Stage A/B,
///    and applies one unified post-closure 4-axis quarantine drop pass.
/// 4. Evaluates full-length AFDB 10-channel 3D features + `RM-177` 3D slabs in parallel, computing
///    the Step 2.1 3-Bias Sanity Audit strictly on guaranteed non-oracle proteins, and runs Stage C
///    direct `structures.p3d` β-OMP mining when enabled.
/// 5. Assigns deterministic 5-fold `<30%`-ID cluster-stratified CV folds (`INV-TOPO-CLUSTER-CV-1`).
/// 6. Extracts production-parity MSA profiles in bounded batches, stages `.tmp_shard_*.pvtshd`,
///    runs independent fail-closed post-build 4-axis verification, and commits atomically.
struct OpenedPipelineVaults {
    u30_reader: VaultReader<LocalMmapStorage>,
    sprot_reader: VaultReader<LocalMmapStorage>,
    p3d_reader: StructureVaultReader<LocalP3dMmapStorage>,
    tax_view: TaxPvtaxView,
}

fn open_pipeline_vaults(cfg: &TopoExtractConfig<'_>) -> Result<OpenedPipelineVaults> {
    let u30_storage = LocalMmapStorage::open(cfg.u30_vault)
        .with_context(|| format!("Failed to map UniRef30 vault {}", cfg.u30_vault.display()))?;
    let u30_reader = VaultReader::open(u30_storage)
        .with_context(|| format!("Failed to open UniRef30 vault {}", cfg.u30_vault.display()))?;
    let sprot_storage = LocalMmapStorage::open(cfg.sprot_vault).with_context(|| {
        format!(
            "Failed to map Swiss-Prot vault {}",
            cfg.sprot_vault.display()
        )
    })?;
    let sprot_reader = VaultReader::open(sprot_storage).with_context(|| {
        format!(
            "Failed to open Swiss-Prot vault {}",
            cfg.sprot_vault.display()
        )
    })?;
    let p3d_reader = StructureVaultReader::<LocalP3dMmapStorage>::open_path(cfg.p3d_vault)
        .with_context(|| format!("Failed to open .p3d vault {}", cfg.p3d_vault.display()))?;
    let tax_view = TaxPvtaxView::open(cfg.tax_pvtax, IntegrityPolicy::HeaderOnlyFastOpen)
        .with_context(|| format!("Failed to open .pvtax {}", cfg.tax_pvtax.display()))?;
    Ok(OpenedPipelineVaults {
        u30_reader,
        sprot_reader,
        p3d_reader,
        tax_view,
    })
}

pub fn run_topo_extract_pipeline(cfg: &TopoExtractConfig<'_>) -> Result<TopoTrainManifest> {
    let t0 = Instant::now();
    let OpenedPipelineVaults {
        u30_reader,
        sprot_reader,
        p3d_reader,
        tax_view,
    } = open_pipeline_vaults(cfg)?;

    // 1. Seed 5-axis quarantine index, expand to vault clusters, and compile Axis-5 homology index.
    let mut quarantine = QuarantineIndex::from_files(cfg.exclude_tsvs, cfg.exclude_fastas)?;
    quarantine.expand_vault_clusters(&u30_reader, &sprot_reader)?;

    // 2. Parse primary + supplemental Swiss-Prot candidate TSVs.
    let mut parse_stats = CandidateParseStats::default();
    let mut sorting_rows = parse_sorting_tm_tsv(cfg.sorting_tm_tsv, &mut parse_stats)?;
    for supp_path in cfg.supplement_sorting_tsvs {
        sorting_rows.extend(parse_sorting_tm_tsv(supp_path, &mut parse_stats)?);
    }
    let soluble_rows = parse_soluble_pe1_tsv(cfg.soluble_pe1_tsv, &mut parse_stats)?;

    let mut skipped = SkippedCounters {
        skipped_impure_soluble_negative: parse_stats.skipped_impure_soluble_negative,
        isoform_scoped_features_ignored: parse_stats.isoform_scoped_features_ignored,
        ..SkippedCounters::default()
    };

    // 3. Resolve TSV sequences & run full transitive quarantine closure across TSV + optional p3d Stage A/B.
    let mut resolve_ctx = ResolveQuarantineCtx {
        u30_reader: &u30_reader,
        sprot_reader: &sprot_reader,
        p3d_reader: &p3d_reader,
        tax_view: &tax_view,
        quarantine: &mut quarantine,
        cfg,
        skipped: &mut skipped,
    };
    let QuarantineStageOutputs {
        surviving_tsv,
        surviving_p3d_beta,
        mut q_summary,
        mut p3d_scan_stats,
    } = resolve_and_quarantine_all_pools(sorting_rows, soluble_rows, &mut resolve_ctx);

    let (mut admitted, audit_samples) = collect_evaluated_outcomes(
        surviving_tsv,
        &p3d_reader,
        &cfg.slab_gate,
        cfg.shard_format,
        &mut skipped,
    );

    if let Some(ref mut scan_stats) = p3d_scan_stats {
        append_direct_p3d_beta_hits(
            &surviving_p3d_beta,
            &P3dBetaEvalCtx {
                p3d_reader: &p3d_reader,
                u30_reader: &u30_reader,
                sprot_reader: &sprot_reader,
                tax_view: &tax_view,
                quarantine: &quarantine,
                slab_gate: cfg.slab_gate,
            },
            cfg.shard_format,
            scan_stats,
            &mut skipped,
            &mut q_summary.dropped_by_local_homolog_30pct,
            &mut admitted,
        );
    }
    admitted.sort_unstable_by(|a, b| a.accession.cmp(&b.accession));
    let bias_report = compute_bias_audit_report(&audit_samples, cfg.slab_gate);
    if let Some(report_path) = cfg.bias_audit_report_path {
        write_text_file_atomic(report_path, &render_bias_audit_markdown(&bias_report))?;
    }
    let fold_ids = assign_folds_for_admitted(&admitted);

    let mut staging = StagedShardSet::new(cfg.out_dir)?;
    let mut manifest = TopoTrainManifest::empty_shell_for_version(cfg.slab_gate, cfg.shard_format);
    let mut coverage = ModalityCoverageSummary::default();
    let mut all_clusters: HashSet<CanonicalClusterKey> = HashSet::new();
    let mut ctf_acc: HashMap<(TopoProteinClass, LabelSourceTier), ClassTierFoldAcc> =
        HashMap::new();

    let mut stage_ctx = ShardStagingCtx {
        u30_reader: &u30_reader,
        quarantine: &quarantine,
        cfg,
        staging: &mut staging,
        manifest: &mut manifest,
        coverage: &mut coverage,
        all_clusters: &mut all_clusters,
        ctf_acc: &mut ctf_acc,
    };
    extract_and_stage_shards(&admitted, &fold_ids, &mut stage_ctx)?;

    // Fail-closed independent re-read verification of ALL staged `.tmp_shard_*.pvtshd` files.
    let staged_paths = staging.staged_paths();
    q_summary.post_build_verification =
        verify_staged_shards_zero_leakage(&staged_paths, &quarantine)?;

    finalize_manifest_and_commit(
        staging,
        manifest,
        ManifestCommitInputs {
            coverage,
            unique_clusters: all_clusters.len(),
            ctf_acc: &ctf_acc,
            q_summary,
            skipped,
            bias_report,
            p3d_scan_stats,
            t0,
        },
    )
}

fn append_direct_p3d_beta_hits(
    surviving_p3d_beta: &[StageBCandidateMeta],
    eval_ctx: &P3dBetaEvalCtx<'_>,
    shard_format: PvtshdFormatVersion,
    scan_stats: &mut P3dBetaScanStats,
    skipped: &mut SkippedCounters,
    dropped_local_homolog: &mut usize,
    admitted: &mut Vec<AdmittedProtein>,
) {
    let hits = evaluate_p3d_beta_survivors(
        surviving_p3d_beta,
        eval_ctx,
        scan_stats,
        skipped,
        dropped_local_homolog,
    );
    admitted.extend(
        hits.into_iter()
            .map(|h| admitted_from_direct_beta_hit(h, shard_format)),
    );
}

fn assign_folds_for_admitted(admitted: &[AdmittedProtein]) -> Vec<u8> {
    let fold_keys: Vec<FoldCandidateKey> = admitted
        .iter()
        .map(|p| FoldCandidateKey {
            cluster_key: p.cluster_key,
            u30_cid: p.u30_cid,
            sprot_cid: p.sprot_cid,
            seq_hash64: p.seq_hash64,
            primary_class: p.primary_class,
            label_tier: p.label_tier,
        })
        .collect();
    assign_cluster_stratified_folds(&fold_keys)
}

fn collect_evaluated_outcomes(
    surviving_candidates: Vec<ResolvedCandidate>,
    p3d_reader: &StructureVaultReader<LocalP3dMmapStorage>,
    slab_gate: &SlabConfidenceGate,
    shard_format: PvtshdFormatVersion,
    skipped: &mut SkippedCounters,
) -> (Vec<AdmittedProtein>, Vec<BiasAuditSample>) {
    let outcomes: Vec<EvalOutcome> = surviving_candidates
        .into_par_iter()
        .map(|cand| evaluate_and_classify_candidate(cand, p3d_reader, slab_gate, shard_format))
        .collect();
    let mut admitted = Vec::new();
    let mut audit_samples = Vec::new();
    for outcome in outcomes {
        match outcome {
            EvalOutcome::Admitted(prot, sample) => {
                admitted.push(*prot);
                if let Some(s) = sample {
                    audit_samples.push(s);
                }
            }
            EvalOutcome::Skipped(reason, sample) => {
                match reason {
                    SkipReason::RuleOnlyWithoutSlab => skipped.skipped_rule_only_without_slab += 1,
                    SkipReason::MixedRuleTm => skipped.skipped_mixed_rule_tm += 1,
                    SkipReason::SlabLowCoverage => skipped.skipped_slab_low_coverage += 1,
                    SkipReason::AmbiguousDualTransit => skipped.skipped_ambiguous_dual_transit += 1,
                    SkipReason::UnsatisfiableMask => skipped.skipped_unsatisfiable_mask += 1,
                }
                if let Some(s) = sample {
                    audit_samples.push(s);
                }
            }
        }
    }
    (admitted, audit_samples)
}

struct ManifestCommitInputs<'a> {
    coverage: ModalityCoverageSummary,
    unique_clusters: usize,
    ctf_acc: &'a HashMap<(TopoProteinClass, LabelSourceTier), ClassTierFoldAcc>,
    q_summary: QuarantineSummary,
    skipped: SkippedCounters,
    bias_report: crate::bias_audit::BiasAuditReport,
    p3d_scan_stats: Option<P3dBetaScanStats>,
    t0: Instant,
}

fn finalize_manifest_and_commit(
    staging: StagedShardSet,
    mut manifest: TopoTrainManifest,
    mut inputs: ManifestCommitInputs<'_>,
) -> Result<TopoTrainManifest> {
    inputs.coverage.total_unique_clusters = inputs.unique_clusters;
    manifest.coverage = inputs.coverage;
    manifest.counts_by_class_tier = finalize_class_tier_counts(inputs.ctf_acc);
    manifest.quarantine = inputs.q_summary;
    manifest.skipped = inputs.skipped;
    manifest.bias_audit = Some(inputs.bias_report);
    manifest.p3d_beta_scan = inputs.p3d_scan_stats;

    let elapsed_secs = inputs.t0.elapsed().as_secs_f64();
    let total_shard_bytes: u64 = manifest.shards.iter().map(|s| s.byte_len).sum();
    let proteins_per_sec = if elapsed_secs > 0.0 {
        (manifest.coverage.total_proteins as f64) / elapsed_secs
    } else {
        0.0
    };
    manifest.telemetry = ExtractionTelemetry {
        elapsed_secs,
        peak_rss_mib: read_proc_vmhwm_mib(),
        anon_rss_mib: read_proc_rss_anon_mib(),
        proteins_per_sec,
        total_shard_bytes,
    };
    staging.commit(&manifest)?;
    Ok(manifest)
}

fn admitted_from_direct_beta_hit(
    hit: DirectBetaOmpHit,
    shard_format: PvtshdFormatVersion,
) -> AdmittedProtein {
    let len = hit.seq.len();
    let (struct_3d, has_3d_col, afdb_mean_plddt, afdb_slab_class, f3d_flag) =
        unpack_afdb_3d_features_opt(hit.afdb_features, len, shard_format);
    let mut flags = f3d_flag | presence_flags::HAS_BETA_OMP;
    match hit.slab.source {
        SlabSourceKind::Pdb100 => flags |= presence_flags::HAS_PDB_SLAB_LABEL,
        SlabSourceKind::Afdb => flags |= presence_flags::HAS_AFDB_SLAB_LABEL,
        SlabSourceKind::None => {}
    }
    let cluster_key = canonical_cluster_key(hit.u30_cid, hit.sprot_cid, hit.seq_hash64);
    let tm_span_count = u16::try_from(hit.slab.spans.len()).unwrap_or(u16::MAX);
    AdmittedProtein {
        accession: hit.accession,
        tax_id: hit.tax_id,
        coarse_tax: hit.coarse_tax,
        seq: hit.seq,
        seq_hash64: hit.seq_hash64,
        u30_seq_id: hit.u30_seq_id,
        u30_cid: hit.u30_cid,
        sprot_cid: hit.sprot_cid,
        cluster_key,
        primary_class: TopoProteinClass::BetaOmp,
        label_tier: LabelSourceTier::SilverSlab3d,
        cleavage_pos: 0,
        presence_flags: flags,
        tm_span_count,
        slab_orientation_score: hit.slab.slab_orientation_score,
        slab_source: hit.slab.source,
        afdb_mean_plddt,
        afdb_slab_class,
        origin: AdmitOrigin::DirectP3dBetaOmp,
        label_masks: hit.label_masks,
        struct_3d,
        has_3d_col,
        n_term_sorting_marginalized: hit.n_term_sorting_marginalized,
        has_adjacent_tm_junction: hit.has_adjacent_tm_junction,
    }
}

#[derive(Default)]
struct ClassTierFoldAcc {
    proteins: usize,
    clusters: HashSet<CanonicalClusterKey>,
    per_fold_proteins: [usize; 5],
    per_fold_clusters: [HashSet<CanonicalClusterKey>; 5],
}

struct ResolveQuarantineCtx<'a> {
    u30_reader: &'a VaultReader<LocalMmapStorage>,
    sprot_reader: &'a VaultReader<LocalMmapStorage>,
    p3d_reader: &'a StructureVaultReader<LocalP3dMmapStorage>,
    tax_view: &'a TaxPvtaxView,
    quarantine: &'a mut QuarantineIndex,
    cfg: &'a TopoExtractConfig<'a>,
    skipped: &'a mut SkippedCounters,
}

struct QuarantineStageOutputs {
    surviving_tsv: Vec<ResolvedCandidate>,
    surviving_p3d_beta: Vec<StageBCandidateMeta>,
    q_summary: QuarantineSummary,
    p3d_scan_stats: Option<P3dBetaScanStats>,
}

fn merge_dedup_raw_candidates(
    sorting_rows: Vec<SortingTmCandidate>,
    soluble_rows: Vec<SolubleCandidate>,
) -> (Vec<String>, HashSet<String>, Vec<RawCandidateEntry>) {
    let mut covered_acc_set: HashSet<String> =
        HashSet::with_capacity(sorting_rows.len() + soluble_rows.len());
    let mut all_stems: Vec<String> = Vec::with_capacity(sorting_rows.len() + soluble_rows.len());
    let mut raw_cands: Vec<RawCandidateEntry> =
        Vec::with_capacity(sorting_rows.len() + soluble_rows.len());

    for row in sorting_rows {
        if covered_acc_set.insert(row.accession.clone()) {
            let accession = row.accession.clone();
            let entry_name = row.entry_name.clone();
            let tax_id = row.tax_id;
            let tsv_length = row.tsv_length;
            all_stems.push(accession.clone());
            raw_cands.push(RawCandidateEntry {
                accession,
                entry_name,
                tax_id,
                tsv_length,
                source: CandidateKind::SortingTm(Box::new(row)),
            });
        }
    }
    for row in soluble_rows {
        if covered_acc_set.insert(row.accession.clone()) {
            let accession = row.accession;
            all_stems.push(accession.clone());
            raw_cands.push(RawCandidateEntry {
                accession,
                entry_name: row.entry_name,
                tax_id: row.tax_id,
                tsv_length: row.tsv_length,
                source: CandidateKind::Soluble,
            });
        }
    }
    all_stems.sort_unstable();
    all_stems.dedup();
    (all_stems, covered_acc_set, raw_cands)
}

fn decode_raw_candidate(
    raw: RawCandidateEntry,
    sprot_map: &HashMap<String, (SeqId, u32)>,
    u30_map: &HashMap<String, (SeqId, u32)>,
    ctx: &ResolveQuarantineCtx<'_>,
) -> DecodedOutcome {
    let acc = raw.accession;
    let sprot_hit = sprot_map.get(&acc).copied();
    let u30_hit = u30_map.get(&acc).copied();
    let u30_cid = u30_hit.map(|(_, cid)| cid);
    let sprot_cid = sprot_hit.map(|(_, cid)| cid);
    let Some(seq) = sprot_hit
        .and_then(|(sid, _)| ctx.sprot_reader.decode_sequence(sid).ok())
        .or_else(|| u30_hit.and_then(|(sid, _)| ctx.u30_reader.decode_sequence(sid).ok()))
    else {
        return DecodedOutcome::Skipped(DecodeSkip::UnmappedSeq, None);
    };
    let seq_hash64 = SeqHash64::compute(&seq).get();
    let skip_reason = if let Some(expected_len) = raw.tsv_length
        && seq.len() != usize::from(expected_len)
    {
        Some(DecodeSkip::LengthMismatch)
    } else if seq.len() < usize::from(ctx.cfg.min_seq_len) {
        Some(DecodeSkip::TooShort)
    } else if seq.len() > usize::from(ctx.cfg.max_seq_len) {
        Some(DecodeSkip::TooLong)
    } else if !seq.iter().any(|r| r.as_usize() < 20) {
        Some(DecodeSkip::NoCanonicalAa)
    } else {
        None
    };
    if let Some(reason) = skip_reason {
        return DecodedOutcome::Skipped(
            reason,
            Some(TransitiveClosureRecord {
                accession: acc,
                seq_hash64,
                u30_cid,
                sprot_cid,
            }),
        );
    }
    let coarse_tax = resolve_coarse_taxonomy(ctx.tax_view, raw.tax_id);
    DecodedOutcome::Ready(Box::new(ResolvedCandidate {
        accession: acc,
        entry_name: raw.entry_name,
        tax_id: raw.tax_id,
        coarse_tax,
        seq,
        seq_hash64,
        u30_seq_id: u30_hit.map(|(sid, _)| sid),
        u30_cid,
        sprot_cid,
        source: raw.source,
    }))
}

fn record_quarantine_hit(q_summary: &mut QuarantineSummary, reason: QuarantineHitReason) {
    match reason {
        QuarantineHitReason::AccessionStem => q_summary.dropped_by_acc += 1,
        QuarantineHitReason::SeqHash64 => q_summary.dropped_by_seq_hash += 1,
        QuarantineHitReason::UniRef30Cluster => q_summary.dropped_by_u30_cluster += 1,
        QuarantineHitReason::SprotCluster => q_summary.dropped_by_sprot_cluster += 1,
        QuarantineHitReason::LocalHomolog30Pct => q_summary.dropped_by_local_homolog_30pct += 1,
    }
}

fn apply_post_closure_quarantine_drops(
    pre_quarantine_tsv: Vec<ResolvedCandidate>,
    pre_quarantine_p3d: Vec<StageBCandidateMeta>,
    pre_dropped: (usize, usize),
    mut p3d_scan_stats: Option<P3dBetaScanStats>,
    quarantine: &QuarantineIndex,
    skipped: &mut SkippedCounters,
) -> QuarantineStageOutputs {
    let mut q_summary = QuarantineSummary {
        excluded_files: quarantine.files.clone(),
        acc_stem_count: quarantine.acc_stems.len(),
        seq_hash_count: quarantine.seq_hashes.len(),
        u30_cluster_count: quarantine.u30_clusters.len(),
        sprot_cluster_count: quarantine.sprot_clusters.len(),
        oracle_seq_count: quarantine.oracle_seq_count(),
        dropped_by_u30_cluster: pre_dropped.0,
        dropped_by_sprot_cluster: pre_dropped.1,
        ..QuarantineSummary::default()
    };

    let tsv_checked: Vec<(ResolvedCandidate, Option<QuarantineHitReason>)> = pre_quarantine_tsv
        .into_par_iter()
        .map_init(LocalHomologScratch::default, |scratch, cand| {
            let reason = quarantine.check_candidate_with_seq(
                &cand.accession,
                cand.seq_hash64,
                cand.u30_cid,
                cand.sprot_cid,
                &cand.seq,
                scratch,
            );
            (cand, reason)
        })
        .collect();
    let mut surviving_tsv = Vec::with_capacity(tsv_checked.len());
    for (cand, hit) in tsv_checked {
        if let Some(reason) = hit {
            skipped.skipped_quarantined += 1;
            record_quarantine_hit(&mut q_summary, reason);
            continue;
        }
        surviving_tsv.push(cand);
    }

    let mut surviving_p3d_beta = Vec::with_capacity(pre_quarantine_p3d.len());
    for meta in pre_quarantine_p3d {
        let hit = quarantine.check_candidate(
            &meta.accession,
            meta.seq_hash64,
            meta.u30_cid,
            meta.sprot_cid,
        );
        if let Some(reason) = hit {
            skipped.skipped_quarantined += 1;
            if let Some(ref mut st) = p3d_scan_stats {
                st.quarantine_skipped_accs += 1;
            }
            record_quarantine_hit(&mut q_summary, reason);
            continue;
        }
        surviving_p3d_beta.push(meta);
    }

    QuarantineStageOutputs {
        surviving_tsv,
        surviving_p3d_beta,
        q_summary,
        p3d_scan_stats,
    }
}

fn resolve_and_quarantine_all_pools(
    sorting_rows: Vec<SortingTmCandidate>,
    soluble_rows: Vec<SolubleCandidate>,
    ctx: &mut ResolveQuarantineCtx<'_>,
) -> QuarantineStageOutputs {
    let (all_stems, tsv_covered_accs, raw_cands) =
        merge_dedup_raw_candidates(sorting_rows, soluble_rows);
    let sprot_map = batch_resolve_vault_clusters(ctx.sprot_reader, &all_stems);
    let u30_map = batch_resolve_vault_clusters(ctx.u30_reader, &all_stems);

    // Every decoded candidate computes `SeqHash64` BEFORE length/canonical filtering so even
    // `LengthMismatch` / `TooShort` / `TooLong` / `NoCanonicalAa` rows still propagate transitive
    // `<30%`-ID cluster quarantine (`INV-TOPO-ZERO-LEAKAGE-1`).
    let decoded: Vec<DecodedOutcome> = raw_cands
        .into_par_iter()
        .map(|raw| decode_raw_candidate(raw, &sprot_map, &u30_map, ctx))
        .collect();

    let mut pre_quarantine_tsv: Vec<ResolvedCandidate> = Vec::with_capacity(decoded.len());
    for item in decoded {
        match item {
            DecodedOutcome::Ready(c) => {
                ctx.quarantine.propagate_transitive_candidate(
                    &c.accession,
                    c.seq_hash64,
                    c.u30_cid,
                    c.sprot_cid,
                );
                pre_quarantine_tsv.push(*c);
            }
            DecodedOutcome::Skipped(reason, closure) => {
                if let Some(rec) = closure {
                    ctx.quarantine.propagate_transitive_candidate(
                        &rec.accession,
                        rec.seq_hash64,
                        rec.u30_cid,
                        rec.sprot_cid,
                    );
                }
                match reason {
                    DecodeSkip::UnmappedSeq => ctx.skipped.skipped_unmapped_seq += 1,
                    DecodeSkip::LengthMismatch => ctx.skipped.skipped_length_mismatch += 1,
                    DecodeSkip::TooShort => ctx.skipped.skipped_too_short += 1,
                    DecodeSkip::TooLong => ctx.skipped.skipped_too_long += 1,
                    DecodeSkip::NoCanonicalAa => ctx.skipped.skipped_no_canonical_aa += 1,
                }
            }
        }
    }

    // Optional direct `structures.p3d` β-OMP Stage A + Stage B transitive quarantine expansion
    // runs strictly BEFORE the single unified 4-axis drop pass & 3-Bias Audit (`INV-TOPO-ZERO-LEAKAGE-1`).
    let (pre_quarantine_p3d, p3d_scan_stats, pre_dropped) = if ctx.cfg.scan_p3d_beta_omp {
        let prep_ctx = P3dBetaPrepareCtx {
            p3d_reader: ctx.p3d_reader,
            u30_reader: ctx.u30_reader,
            sprot_reader: ctx.sprot_reader,
            tsv_covered_accs: &tsv_covered_accs,
            slab_gate: ctx.cfg.slab_gate,
            min_seq_len: ctx.cfg.min_seq_len,
            max_seq_len: ctx.cfg.max_seq_len,
        };
        let res = prepare_p3d_beta_candidates(&prep_ctx, ctx.quarantine, ctx.skipped);
        (
            res.candidates,
            Some(res.stats),
            (res.pre_dropped_u30, res.pre_dropped_sprot),
        )
    } else {
        (Vec::new(), None, (0, 0))
    };

    apply_post_closure_quarantine_drops(
        pre_quarantine_tsv,
        pre_quarantine_p3d,
        pre_dropped,
        p3d_scan_stats,
        ctx.quarantine,
        ctx.skipped,
    )
}

#[repr(u8)]
#[derive(Copy, Clone)]
enum DecodeSkip {
    UnmappedSeq,
    LengthMismatch,
    TooShort,
    TooLong,
    NoCanonicalAa,
}

struct TransitiveClosureRecord {
    accession: String,
    seq_hash64: u64,
    u30_cid: Option<u32>,
    sprot_cid: Option<u32>,
}

enum DecodedOutcome {
    Ready(Box<ResolvedCandidate>),
    Skipped(DecodeSkip, Option<TransitiveClosureRecord>),
}

fn resolve_coarse_taxonomy(tax_view: &TaxPvtaxView, tax_id: u32) -> CoarseTaxonomy {
    let Some(tid) = TaxId::new(tax_id) else {
        return CoarseTaxonomy::Unknown;
    };
    let Some(node) = tax_view.resolve_tax_id(tid) else {
        return CoarseTaxonomy::Unknown;
    };
    CoarseTaxonomy::from_superkingdom_id(node.superkingdom_tax_id.map(TaxId::get))
}

fn evaluate_and_classify_candidate(
    cand: ResolvedCandidate,
    p3d_reader: &StructureVaultReader<LocalP3dMmapStorage>,
    slab_gate: &SlabConfidenceGate,
    shard_format: PvtshdFormatVersion,
) -> EvalOutcome {
    let seq_hash =
        SeqHash64::from_raw(cand.seq_hash64).unwrap_or_else(|| SeqHash64::compute(&cand.seq));
    let eval_3d = evaluate_protein_3d(
        p3d_reader,
        &cand.accession,
        &cand.entry_name,
        &cand.seq,
        seq_hash,
    );

    match &cand.source {
        CandidateKind::Soluble => {
            let audit = build_soluble_audit_sample(&eval_3d);
            let admitted = build_globular_admitted(cand, eval_3d, shard_format);
            EvalOutcome::Admitted(Box::new(admitted), audit)
        }
        CandidateKind::SortingTm(row) => {
            let audit = build_tm_audit_sample(row, &eval_3d);
            classify_sorting_tm_candidate(cand, eval_3d, slab_gate, shard_format, audit)
        }
    }
}

fn build_soluble_audit_sample(eval_3d: &Protein3dEval) -> Option<BiasAuditSample> {
    if eval_3d.pdb_slab.is_none() && eval_3d.afdb_slab.is_none() {
        return None;
    }
    Some(BiasAuditSample {
        is_gold269: true,
        is_soluble_negative: true,
        true_is_beta: false,
        true_spans: Vec::new(),
        pdb_slab: eval_3d.pdb_slab.as_ref().map(SlabAuditObs::from_projected),
        afdb_slab: eval_3d.afdb_slab.as_ref().map(SlabAuditObs::from_projected),
    })
}

fn build_tm_audit_sample(
    row: &SortingTmCandidate,
    eval_3d: &Protein3dEval,
) -> Option<BiasAuditSample> {
    if row.transmems.is_empty() || (eval_3d.pdb_slab.is_none() && eval_3d.afdb_slab.is_none()) {
        return None;
    }
    let all_non_rule = row
        .transmems
        .iter()
        .all(|t| t.evidence != FtEvidenceTier::RuleOnly);
    if !all_non_rule {
        return None;
    }
    let is_gold269 = row
        .transmems
        .iter()
        .any(|t| t.evidence == FtEvidenceTier::Gold269);
    let true_is_beta = row
        .transmems
        .iter()
        .any(|t| t.kind == TransmemKind::BetaStranded);
    let true_spans = row
        .transmems
        .iter()
        .map(|t| Span1Based {
            start_1based: t.start_1based,
            end_1based: t.end_1based,
        })
        .collect();
    Some(BiasAuditSample {
        is_gold269,
        is_soluble_negative: false,
        true_is_beta,
        true_spans,
        pdb_slab: eval_3d.pdb_slab.as_ref().map(SlabAuditObs::from_projected),
        afdb_slab: eval_3d.afdb_slab.as_ref().map(SlabAuditObs::from_projected),
    })
}

fn build_globular_admitted(
    cand: ResolvedCandidate,
    eval_3d: Protein3dEval,
    shard_format: PvtshdFormatVersion,
) -> AdmittedProtein {
    let len = cand.seq.len();
    let (struct_3d, has_3d_col, afdb_mean_plddt, afdb_slab_class, f3d_flag) =
        unpack_afdb_3d_features_opt(eval_3d.afdb_features, len, shard_format);
    let cluster_key = canonical_cluster_key(cand.u30_cid, cand.sprot_cid, cand.seq_hash64);
    AdmittedProtein {
        accession: cand.accession,
        tax_id: cand.tax_id,
        coarse_tax: cand.coarse_tax,
        seq: cand.seq,
        seq_hash64: cand.seq_hash64,
        u30_seq_id: cand.u30_seq_id,
        u30_cid: cand.u30_cid,
        sprot_cid: cand.sprot_cid,
        cluster_key,
        primary_class: TopoProteinClass::Globular,
        label_tier: LabelSourceTier::Gold269,
        cleavage_pos: 0,
        presence_flags: f3d_flag,
        tm_span_count: 0,
        slab_orientation_score: 0.0,
        slab_source: SlabSourceKind::None,
        afdb_mean_plddt,
        afdb_slab_class,
        origin: AdmitOrigin::SwissProtTsv,
        label_masks: vec![crf_state::INSIDE; len],
        struct_3d,
        has_3d_col,
        n_term_sorting_marginalized: false,
        has_adjacent_tm_junction: false,
    }
}

struct SortingResolution {
    class: TopoProteinClass,
    tier: LabelSourceTier,
    prefix: SortingPrefixSpec,
    presence_bit: u16,
    cleavage_is_gold269: bool,
}

fn resolve_verified_sorting(
    row: &SortingTmCandidate,
    seq: &[Residue],
    coarse_tax: CoarseTaxonomy,
) -> Result<Option<SortingResolution>, SkipReason> {
    if let Some(sig) = row.signals.iter().find(|s| !s.not_cleaved) {
        return Ok(resolve_verified_signal(row, sig, seq, coarse_tax));
    }
    resolve_verified_transit(row, coarse_tax)
}

fn resolve_verified_signal(
    row: &SortingTmCandidate,
    sig: &crate::uniprot_tsv::ParsedSignalFt,
    seq: &[Residue],
    coarse_tax: CoarseTaxonomy,
) -> Option<SortingResolution> {
    if sig.kind == SignalKind::Tat {
        if !coarse_tax.is_prokaryote() {
            return None;
        }
        let tier = match sig.evidence {
            FtEvidenceTier::Gold269 => Some(LabelSourceTier::Gold269),
            FtEvidenceTier::NonRule => Some(LabelSourceTier::SilverNonRule),
            FtEvidenceTier::RuleOnly => has_twin_arginine_motif(seq, sig.end_1based)
                .then_some(LabelSourceTier::SilverTatSprot),
        }?;
        return Some(SortingResolution {
            class: TopoProteinClass::Tat,
            tier,
            prefix: SortingPrefixSpec {
                state_bit: crf_state::TAT,
                exact_end_1based: sig.end_1based,
            },
            presence_bit: presence_flags::HAS_TAT,
            cleavage_is_gold269: sig.end_1based.is_some()
                && sig.evidence == FtEvidenceTier::Gold269,
        });
    }

    // Prokaryotic lipoproteins (`Lipoprotein` keyword or `FT LIPID` cysteine) MUST NOT fall
    // through to `Sec/SPI` when cleavage is uncertain (`1..?`) or `+1 Cys` is unverified.
    if coarse_tax.is_prokaryote() && (row.has_lipoprotein_kw || !row.lipid_cys.is_empty()) {
        let cleave_end = sig.end_1based?;
        let cys_pos_1based = cleave_end.saturating_add(1);
        let lipid_hit = row
            .lipid_cys
            .iter()
            .find(|l| l.pos_1based == cys_pos_1based);
        let is_cys_at_p1 = seq
            .get(usize::from(cleave_end))
            .is_some_and(|&r| r == Residue::C);
        if !is_cys_at_p1 {
            return None;
        }
        let best_ev = lipid_hit.map_or(sig.evidence, |l| sig.evidence.min(l.evidence));
        let tier = match best_ev {
            FtEvidenceTier::Gold269 => Some(LabelSourceTier::Gold269),
            FtEvidenceTier::NonRule => Some(LabelSourceTier::SilverNonRule),
            FtEvidenceTier::RuleOnly => (lipid_hit.is_some()
                && matches_canonical_lipobox(seq, cleave_end))
            .then_some(LabelSourceTier::SilverLipoboxMotif),
        }?;
        return Some(SortingResolution {
            class: TopoProteinClass::SecSpii,
            tier,
            prefix: SortingPrefixSpec {
                state_bit: crf_state::SEC_SPII,
                exact_end_1based: Some(cleave_end),
            },
            presence_bit: presence_flags::HAS_SEC_SPII,
            cleavage_is_gold269: best_ev == FtEvidenceTier::Gold269,
        });
    }

    let tier = match sig.evidence {
        FtEvidenceTier::Gold269 => Some(LabelSourceTier::Gold269),
        FtEvidenceTier::NonRule => Some(LabelSourceTier::SilverNonRule),
        FtEvidenceTier::RuleOnly => None,
    }?;
    Some(SortingResolution {
        class: TopoProteinClass::SecSpi,
        tier,
        prefix: SortingPrefixSpec {
            state_bit: crf_state::SEC_SPI,
            exact_end_1based: sig.end_1based,
        },
        presence_bit: presence_flags::HAS_SEC_SPI,
        cleavage_is_gold269: sig.end_1based.is_some() && sig.evidence == FtEvidenceTier::Gold269,
    })
}

fn resolve_verified_transit(
    row: &SortingTmCandidate,
    coarse_tax: CoarseTaxonomy,
) -> Result<Option<SortingResolution>, SkipReason> {
    let Some(tr) = row.transits.iter().find(|t| !t.not_cleaved) else {
        return Ok(None);
    };
    if tr.kind == TransitKind::DualMitoChloro {
        return Err(SkipReason::AmbiguousDualTransit);
    }
    if coarse_tax != CoarseTaxonomy::Euk {
        return Ok(None);
    }
    let tier = match tr.evidence {
        FtEvidenceTier::Gold269 => LabelSourceTier::Gold269,
        FtEvidenceTier::NonRule => LabelSourceTier::SilverNonRule,
        FtEvidenceTier::RuleOnly => return Ok(None),
    };
    let (class, state_bit, presence_bit) = match tr.kind {
        TransitKind::Mtp => (
            TopoProteinClass::Mtp,
            crf_state::MTP,
            presence_flags::HAS_MTP,
        ),
        TransitKind::Ctp => (
            TopoProteinClass::Ctp,
            crf_state::CTP,
            presence_flags::HAS_CTP,
        ),
        TransitKind::DualMitoChloro | TransitKind::OtherOrganelle => return Ok(None),
    };
    Ok(Some(SortingResolution {
        class,
        tier,
        prefix: SortingPrefixSpec {
            state_bit,
            exact_end_1based: tr.end_1based,
        },
        presence_bit,
        cleavage_is_gold269: tr.end_1based.is_some() && tr.evidence == FtEvidenceTier::Gold269,
    }))
}

fn admit_pure_sorting_protein(
    cand: ResolvedCandidate,
    eval_3d: Protein3dEval,
    sort: &SortingResolution,
    shard_format: PvtshdFormatVersion,
    audit: Option<BiasAuditSample>,
) -> EvalOutcome {
    let spec = CrfMaskBuildSpec {
        seq_len: cand.seq.len(),
        primary_class: sort.class,
        coarse_tax: cand.coarse_tax,
        verified_sorting: Some(sort.prefix),
        has_rule_only_sorting: false,
        tm_spans: &[],
        topo_doms: &[],
        intramems: &[],
        slab_observed: None,
        silver_slab_non_tm_policy: SilverSlabNonTmPolicy::StrictLoop,
        min_tm_duration_aa: pvault_core::biophysics::pvtopo::PVTOPO_DEFAULT_MIN_TM_DURATION_AA,
    };
    let Some(mask_res) = build_crf_label_masks(&spec) else {
        return EvalOutcome::Skipped(SkipReason::UnsatisfiableMask, audit);
    };

    let len = cand.seq.len();
    let (struct_3d, has_3d_col, afdb_mean_plddt, afdb_slab_class, f3d_flag) =
        unpack_afdb_3d_features_opt(eval_3d.afdb_features, len, shard_format);
    let mut flags = sort.presence_bit | f3d_flag;
    let cleavage_pos = sort.prefix.exact_end_1based.unwrap_or(0);
    if cleavage_pos > 0 {
        flags |= presence_flags::HAS_EXACT_CLEAVAGE;
        if sort.cleavage_is_gold269 {
            flags |= presence_flags::HAS_GOLD269_CLEAVAGE;
        }
    }
    let cluster_key = canonical_cluster_key(cand.u30_cid, cand.sprot_cid, cand.seq_hash64);
    EvalOutcome::Admitted(
        Box::new(AdmittedProtein {
            accession: cand.accession,
            tax_id: cand.tax_id,
            coarse_tax: cand.coarse_tax,
            seq: cand.seq,
            seq_hash64: cand.seq_hash64,
            u30_seq_id: cand.u30_seq_id,
            u30_cid: cand.u30_cid,
            sprot_cid: cand.sprot_cid,
            cluster_key,
            primary_class: sort.class,
            label_tier: sort.tier,
            cleavage_pos,
            presence_flags: flags,
            tm_span_count: 0,
            slab_orientation_score: 0.0,
            slab_source: SlabSourceKind::None,
            afdb_mean_plddt,
            afdb_slab_class,
            origin: AdmitOrigin::SwissProtTsv,
            label_masks: mask_res.label_masks,
            struct_3d,
            has_3d_col,
            n_term_sorting_marginalized: false,
            has_adjacent_tm_junction: false,
        }),
        audit,
    )
}

fn classify_sorting_tm_candidate(
    cand: ResolvedCandidate,
    eval_3d: Protein3dEval,
    slab_gate: &SlabConfidenceGate,
    shard_format: PvtshdFormatVersion,
    audit: Option<BiasAuditSample>,
) -> EvalOutcome {
    let CandidateKind::SortingTm(ref row) = cand.source else {
        return EvalOutcome::Skipped(SkipReason::UnsatisfiableMask, audit);
    };

    let verified_sorting = match resolve_verified_sorting(row, &cand.seq, cand.coarse_tax) {
        Ok(s) => s,
        Err(reason) => return EvalOutcome::Skipped(reason, audit),
    };
    let has_rule_only_sorting = verified_sorting.is_none()
        && (row.signals.iter().any(|s| !s.not_cleaved)
            || row
                .transits
                .iter()
                .any(|t| !t.not_cleaved && matches!(t.kind, TransitKind::Mtp | TransitKind::Ctp)));

    // Symmetric Anti-TM-Poisoning: if ANY canonical `FT TRANSMEM` exists, NEVER fall back to pure soluble!
    if !row.transmems.is_empty() {
        return classify_transmem_protein(
            cand,
            eval_3d,
            slab_gate,
            shard_format,
            verified_sorting,
            has_rule_only_sorting,
            audit,
        );
    }

    // Rescue outer-membrane β-barrels lacking `FT TRANSMEM` via `RM-177` `BetaOmp` `SilverSlab3d`:
    // - Explicitly OM-annotated rows (`KW-1134`, `Porin`, `outer membrane`, `outer envelope`) use
    //   the calibrated `SlabConfidenceGate`.
    // - Unannotated bacterial rows lacking verified soluble sorting use the strict in-slab
    //   β-dominance gate (rejecting soluble secreted peptides like Attacin/Sarcotoxin and αββα
    //   PT-barrels like prenyltransferases while recovering unannotated Gram-negative OMPs).
    if let Some(beta_slab) = select_silver_slab(&eval_3d, cand.seq.len(), slab_gate)
        && beta_slab.class == MembraneSlabClass::BetaOmp
        && ((row.has_beta_omp_kw || row.has_outer_membrane_cc)
            || (verified_sorting.is_none()
                && cand.coarse_tax == CoarseTaxonomy::Bac
                && passes_strict_unannotated_beta_barrel_gate(beta_slab)))
    {
        let slab_spans = beta_slab.spans.clone();
        let slab_observed = beta_slab.slab_observed.clone();
        let slab_orientation_score = beta_slab.slab_orientation_score;
        let slab_source = beta_slab.source;
        let non_rule_topo_doms: Vec<_> = row
            .topo_doms
            .iter()
            .copied()
            .filter(|d| d.evidence != FtEvidenceTier::RuleOnly)
            .collect();
        let marginalize_sp = has_rule_only_sorting || verified_sorting.is_none();
        return finalize_membrane_admitted(
            cand,
            eval_3d,
            MembraneAdmitSpec {
                primary_class: TopoProteinClass::BetaOmp,
                label_tier: LabelSourceTier::SilverSlab3d,
                verified_sorting,
                has_rule_only_sorting: marginalize_sp,
                tm_spans: &slab_spans,
                topo_doms: &non_rule_topo_doms,
                intramems: &[],
                slab_observed: Some(&slab_observed),
                slab_orientation_score,
                slab_source,
                origin: AdmitOrigin::RescuedNoFtTmBetaOmp,
                shard_format,
            },
            audit,
        );
    }

    // Symmetric Anti-TM-Poisoning for `KW-1134` (`Transmembrane beta strand`) entries lacking both
    // `FT TRANSMEM` and a passing `RM-177` β-barrel slab: NEVER demote into pure soluble `Sec/SPI`.
    if row.has_beta_omp_kw {
        let saw_beta_under_gate = eval_3d
            .pdb_slab
            .as_ref()
            .or(eval_3d.afdb_slab.as_ref())
            .is_some_and(|s| s.class == MembraneSlabClass::BetaOmp && !s.spans.is_empty());
        let reason = if saw_beta_under_gate {
            SkipReason::SlabLowCoverage
        } else {
            SkipReason::RuleOnlyWithoutSlab
        };
        return EvalOutcome::Skipped(reason, audit);
    }

    // No canonical `FT TRANSMEM` and not a β-OMP: admit pure verified sorting protein.
    let Some(sort) = verified_sorting else {
        return EvalOutcome::Skipped(SkipReason::RuleOnlyWithoutSlab, audit);
    };
    admit_pure_sorting_protein(cand, eval_3d, &sort, shard_format, audit)
}

fn classify_transmem_protein(
    cand: ResolvedCandidate,
    eval_3d: Protein3dEval,
    slab_gate: &SlabConfidenceGate,
    shard_format: PvtshdFormatVersion,
    verified_sorting: Option<SortingResolution>,
    has_rule_only_sorting: bool,
    audit: Option<BiasAuditSample>,
) -> EvalOutcome {
    let CandidateKind::SortingTm(ref row) = cand.source else {
        return EvalOutcome::Skipped(SkipReason::UnsatisfiableMask, audit);
    };
    let non_rule_tm_cnt = row
        .transmems
        .iter()
        .filter(|t| t.evidence != FtEvidenceTier::RuleOnly)
        .count();
    let all_non_rule_tm = non_rule_tm_cnt == row.transmems.len();
    let is_mixed_rule_tm = non_rule_tm_cnt > 0 && !all_non_rule_tm;

    let non_rule_topo_doms: Vec<_> = row
        .topo_doms
        .iter()
        .copied()
        .filter(|d| d.evidence != FtEvidenceTier::RuleOnly)
        .collect();
    let non_rule_intramems: Vec<_> = row
        .intramems
        .iter()
        .copied()
        .filter(|m| m.evidence != FtEvidenceTier::RuleOnly)
        .collect();

    // Case A: Complete non-rule Swiss-Prot `FT TRANSMEM` (Gold269 or SilverNonRule).
    if all_non_rule_tm {
        let primary_class = if row
            .transmems
            .iter()
            .any(|t| t.kind == TransmemKind::BetaStranded)
        {
            TopoProteinClass::BetaOmp
        } else {
            TopoProteinClass::AlphaTm
        };
        let label_tier = if row
            .transmems
            .iter()
            .any(|t| t.evidence == FtEvidenceTier::Gold269)
        {
            LabelSourceTier::Gold269
        } else {
            LabelSourceTier::SilverNonRule
        };
        let spans: Vec<Span1Based> = row
            .transmems
            .iter()
            .map(|t| Span1Based {
                start_1based: t.start_1based,
                end_1based: t.end_1based,
            })
            .collect();
        return finalize_membrane_admitted(
            cand,
            eval_3d,
            MembraneAdmitSpec {
                primary_class,
                label_tier,
                verified_sorting,
                has_rule_only_sorting,
                tm_spans: &spans,
                topo_doms: &non_rule_topo_doms,
                intramems: &non_rule_intramems,
                slab_observed: None,
                slab_orientation_score: 0.0,
                slab_source: SlabSourceKind::None,
                origin: AdmitOrigin::SwissProtTsv,
                shard_format,
            },
            audit,
        );
    }

    admit_silver_slab_protein(
        cand,
        eval_3d,
        SilverSlabContext {
            slab_gate,
            shard_format,
            verified_sorting,
            has_rule_only_sorting,
            is_mixed_rule_tm,
            non_rule_topo_doms: &non_rule_topo_doms,
            non_rule_intramems: &non_rule_intramems,
        },
        audit,
    )
}

struct SilverSlabContext<'a> {
    slab_gate: &'a SlabConfidenceGate,
    shard_format: PvtshdFormatVersion,
    verified_sorting: Option<SortingResolution>,
    has_rule_only_sorting: bool,
    is_mixed_rule_tm: bool,
    non_rule_topo_doms: &'a [uniprot_tsv::ParsedTopoDomFt],
    non_rule_intramems: &'a [uniprot_tsv::ParsedIntramemFt],
}

fn admit_silver_slab_protein(
    cand: ResolvedCandidate,
    eval_3d: Protein3dEval,
    ctx: SilverSlabContext<'_>,
    audit: Option<BiasAuditSample>,
) -> EvalOutcome {
    let len = cand.seq.len();
    let preferred_slab = select_silver_slab(&eval_3d, len, ctx.slab_gate);
    let Some(slab) = preferred_slab else {
        let has_any_slab_under_coverage = eval_3d
            .pdb_slab
            .as_ref()
            .or(eval_3d.afdb_slab.as_ref())
            .is_some_and(|s| s.class != MembraneSlabClass::Soluble && !s.spans.is_empty());
        let reason = if ctx.is_mixed_rule_tm {
            SkipReason::MixedRuleTm
        } else if has_any_slab_under_coverage {
            SkipReason::SlabLowCoverage
        } else {
            SkipReason::RuleOnlyWithoutSlab
        };
        return EvalOutcome::Skipped(reason, audit);
    };

    let primary_class = match slab.class {
        MembraneSlabClass::AlphaTm => TopoProteinClass::AlphaTm,
        MembraneSlabClass::BetaOmp => TopoProteinClass::BetaOmp,
        MembraneSlabClass::Soluble => {
            return EvalOutcome::Skipped(SkipReason::RuleOnlyWithoutSlab, audit);
        }
    };
    let slab_spans = slab.spans.clone();
    let slab_observed = slab.slab_observed.clone();
    let slab_orientation_score = slab.slab_orientation_score;
    let slab_source = slab.source;
    let marginalize_sp = ctx.has_rule_only_sorting
        || (primary_class == TopoProteinClass::BetaOmp && ctx.verified_sorting.is_none());

    finalize_membrane_admitted(
        cand,
        eval_3d,
        MembraneAdmitSpec {
            primary_class,
            label_tier: LabelSourceTier::SilverSlab3d,
            verified_sorting: ctx.verified_sorting,
            has_rule_only_sorting: marginalize_sp,
            tm_spans: &slab_spans,
            topo_doms: ctx.non_rule_topo_doms,
            intramems: ctx.non_rule_intramems,
            slab_observed: Some(&slab_observed),
            slab_orientation_score,
            slab_source,
            origin: AdmitOrigin::SwissProtTsv,
            shard_format: ctx.shard_format,
        },
        audit,
    )
}

fn select_silver_slab<'a>(
    eval_3d: &'a Protein3dEval,
    seq_len: usize,
    gate: &SlabConfidenceGate,
) -> Option<&'a crate::features_3d::ProjectedChainSlab> {
    if let Some(ref pdb) = eval_3d.pdb_slab
        && passes_silver_slab_gate(pdb, seq_len, gate)
    {
        return Some(pdb);
    }
    if let Some(ref afdb) = eval_3d.afdb_slab
        && passes_silver_slab_gate(afdb, seq_len, gate)
    {
        return Some(afdb);
    }
    None
}

struct MembraneAdmitSpec<'a> {
    primary_class: TopoProteinClass,
    label_tier: LabelSourceTier,
    verified_sorting: Option<SortingResolution>,
    has_rule_only_sorting: bool,
    tm_spans: &'a [Span1Based],
    topo_doms: &'a [crate::uniprot_tsv::ParsedTopoDomFt],
    intramems: &'a [crate::uniprot_tsv::ParsedIntramemFt],
    slab_observed: Option<&'a [bool]>,
    slab_orientation_score: f32,
    slab_source: SlabSourceKind,
    origin: AdmitOrigin,
    shard_format: PvtshdFormatVersion,
}

fn compute_membrane_presence_flags(
    primary_class: TopoProteinClass,
    compatible_sorting: Option<&SortingResolution>,
    has_oriented_topo_dom: bool,
    has_intramem: bool,
    slab_source: SlabSourceKind,
    f3d_flag: u16,
) -> (u16, u16) {
    let mut flags = f3d_flag;
    if primary_class == TopoProteinClass::BetaOmp {
        flags |= presence_flags::HAS_BETA_OMP;
    } else {
        flags |= presence_flags::HAS_ALPHA_TM;
    }
    let cleavage_pos = if let Some(s) = compatible_sorting {
        flags |= s.presence_bit;
        let cp = s.prefix.exact_end_1based.unwrap_or(0);
        if cp > 0 {
            flags |= presence_flags::HAS_EXACT_CLEAVAGE;
            if s.cleavage_is_gold269 {
                flags |= presence_flags::HAS_GOLD269_CLEAVAGE;
            }
        }
        cp
    } else {
        0
    };
    if has_oriented_topo_dom {
        flags |= presence_flags::HAS_ORIENTED_TOPO_DOM;
    }
    if has_intramem {
        flags |= presence_flags::HAS_INTRAMEM;
    }
    match slab_source {
        SlabSourceKind::Pdb100 => flags |= presence_flags::HAS_PDB_SLAB_LABEL,
        SlabSourceKind::Afdb => flags |= presence_flags::HAS_AFDB_SLAB_LABEL,
        SlabSourceKind::None => {}
    }
    (flags, cleavage_pos)
}

fn finalize_membrane_admitted(
    cand: ResolvedCandidate,
    eval_3d: Protein3dEval,
    admit: MembraneAdmitSpec<'_>,
    audit: Option<BiasAuditSample>,
) -> EvalOutcome {
    let MembraneAdmitSpec {
        primary_class,
        label_tier,
        verified_sorting,
        has_rule_only_sorting,
        tm_spans,
        topo_doms,
        intramems,
        slab_observed,
        slab_orientation_score,
        slab_source,
        origin,
        shard_format,
    } = admit;
    // Only keep verified sorting prefixes compatible with the membrane class subgraph.
    let compatible_sorting = verified_sorting.filter(|s| {
        if primary_class == TopoProteinClass::BetaOmp {
            s.prefix.state_bit == crf_state::SEC_SPI
        } else {
            true
        }
    });

    let silver_slab_non_tm_policy = if label_tier == LabelSourceTier::SilverSlab3d {
        SilverSlabNonTmPolicy::DEFAULT_V3
    } else {
        SilverSlabNonTmPolicy::StrictLoop
    };
    let spec = CrfMaskBuildSpec {
        seq_len: cand.seq.len(),
        primary_class,
        coarse_tax: cand.coarse_tax,
        verified_sorting: compatible_sorting.as_ref().map(|s| s.prefix),
        has_rule_only_sorting,
        tm_spans,
        topo_doms,
        intramems,
        slab_observed,
        silver_slab_non_tm_policy,
        min_tm_duration_aa: pvault_core::biophysics::pvtopo::PVTOPO_DEFAULT_MIN_TM_DURATION_AA,
    };
    let Some(mask_res) = build_crf_label_masks(&spec) else {
        return EvalOutcome::Skipped(SkipReason::UnsatisfiableMask, audit);
    };

    let len = cand.seq.len();
    let (struct_3d, has_3d_col, afdb_mean_plddt, afdb_slab_class, f3d_flag) =
        unpack_afdb_3d_features_opt(eval_3d.afdb_features, len, shard_format);
    let (flags, cleavage_pos) = compute_membrane_presence_flags(
        primary_class,
        compatible_sorting.as_ref(),
        mask_res.has_oriented_topo_dom,
        !intramems.is_empty(),
        slab_source,
        f3d_flag,
    );

    let cluster_key = canonical_cluster_key(cand.u30_cid, cand.sprot_cid, cand.seq_hash64);
    let tm_span_count = u16::try_from(tm_spans.len()).unwrap_or(u16::MAX);

    EvalOutcome::Admitted(
        Box::new(AdmittedProtein {
            accession: cand.accession,
            tax_id: cand.tax_id,
            coarse_tax: cand.coarse_tax,
            seq: cand.seq,
            seq_hash64: cand.seq_hash64,
            u30_seq_id: cand.u30_seq_id,
            u30_cid: cand.u30_cid,
            sprot_cid: cand.sprot_cid,
            cluster_key,
            primary_class,
            label_tier,
            cleavage_pos,
            presence_flags: flags,
            tm_span_count,
            slab_orientation_score,
            slab_source,
            afdb_mean_plddt,
            afdb_slab_class,
            origin,
            label_masks: mask_res.label_masks,
            struct_3d,
            has_3d_col,
            n_term_sorting_marginalized: mask_res.n_term_sorting_marginalized,
            has_adjacent_tm_junction: mask_res.adjacent_tm_junctions_relaxed > 0,
        }),
        audit,
    )
}

fn unpack_afdb_3d_features_opt(
    afdb_features: Option<Afdb3dFeaturesV2>,
    len: usize,
    shard_format: PvtshdFormatVersion,
) -> (Vec<f32>, Vec<bool>, u8, MembraneSlabClass, u16) {
    if let Some(afdb) = afdb_features {
        let slab_class = afdb.slab_class;
        let mean_plddt = afdb.mean_plddt;
        let (struct_3d, has_3d_col) = match shard_format {
            PvtshdFormatVersion::V2 => (afdb.struct_3d, afdb.has_3d_col),
            PvtshdFormatVersion::V1 => {
                let v1 = afdb.to_v1();
                (v1.struct_3d, v1.has_3d_col)
            }
        };
        (
            struct_3d,
            has_3d_col,
            mean_plddt,
            slab_class,
            presence_flags::HAS_3D_FEATURES,
        )
    } else {
        (
            vec![0.0f32; len * shard_format.struct3d_channels()],
            vec![false; len],
            NO_AFDB_PLDDT_SENTINEL,
            MembraneSlabClass::Soluble,
            0,
        )
    }
}

#[inline]
const fn canonical_cluster_key(
    u30_cid: Option<u32>,
    sprot_cid: Option<u32>,
    seq_hash64: u64,
) -> CanonicalClusterKey {
    if let Some(c) = u30_cid {
        CanonicalClusterKey::UniRef30(c)
    } else if let Some(c) = sprot_cid {
        CanonicalClusterKey::Sprot2503(c)
    } else {
        CanonicalClusterKey::Singleton(seq_hash64)
    }
}

struct ShardStagingCtx<'a> {
    u30_reader: &'a VaultReader<LocalMmapStorage>,
    quarantine: &'a QuarantineIndex,
    cfg: &'a TopoExtractConfig<'a>,
    staging: &'a mut StagedShardSet,
    manifest: &'a mut TopoTrainManifest,
    coverage: &'a mut ModalityCoverageSummary,
    all_clusters: &'a mut HashSet<CanonicalClusterKey>,
    ctf_acc: &'a mut HashMap<(TopoProteinClass, LabelSourceTier), ClassTierFoldAcc>,
}

fn extract_and_stage_shards(
    admitted: &[AdmittedProtein],
    fold_ids: &[u8],
    ctx: &mut ShardStagingCtx<'_>,
) -> Result<()> {
    const BATCH_PROTEINS: usize = 512;
    let mut shard_idx = 0u32;
    let mut builder = PvtshdShardBuilder::new_with_version(shard_idx, ctx.cfg.shard_format);

    for batch_start in (0..admitted.len()).step_by(BATCH_PROTEINS) {
        let batch_end = (batch_start + BATCH_PROTEINS).min(admitted.len());
        let batch_items: Vec<ExtractedProteinItem> = (batch_start..batch_end)
            .into_par_iter()
            .map(|idx| {
                build_extracted_item(
                    &admitted[idx],
                    fold_ids[idx],
                    ctx.u30_reader,
                    &ctx.quarantine.u30_clusters,
                    ctx.cfg.msa_mode,
                )
            })
            .collect();

        for (local_i, item) in batch_items.into_iter().enumerate() {
            let prot = &admitted[batch_start + local_i];
            let fold = fold_ids[batch_start + local_i];
            record_coverage_and_counts(
                prot,
                &item.record,
                fold,
                ctx.coverage,
                ctx.all_clusters,
                ctx.ctf_acc,
            );

            if builder.num_records() > 0 && builder.estimated_bytes() >= ctx.cfg.max_shard_bytes {
                let (tmp_path, final_name) = ctx.staging.register_shard(shard_idx);
                let entry = builder.write_staged_file(&tmp_path, final_name)?;
                ctx.manifest.shards.push(entry);
                shard_idx += 1;
                builder = PvtshdShardBuilder::new_with_version(shard_idx, ctx.cfg.shard_format);
            }
            builder.push(&item)?;
        }
    }

    if builder.num_records() > 0 || ctx.manifest.shards.is_empty() {
        let (tmp_path, final_name) = ctx.staging.register_shard(shard_idx);
        let entry = builder.write_staged_file(&tmp_path, final_name)?;
        ctx.manifest.shards.push(entry);
    }
    Ok(())
}

fn build_extracted_item(
    prot: &AdmittedProtein,
    cv_fold: u8,
    u30_reader: &VaultReader<LocalMmapStorage>,
    quarantined_u30_clusters: &HashSet<u32>,
    msa_mode: MsaExtractMode,
) -> ExtractedProteinItem {
    let msa = extract_msa_profile(
        u30_reader,
        &prot.seq,
        prot.u30_cid,
        prot.u30_seq_id,
        quarantined_u30_clusters,
        msa_mode,
    );
    let len = prot.seq.len();
    let mut aa_u8 = Vec::with_capacity(len);
    for &r in &prot.seq {
        let idx = r.as_usize();
        aa_u8.push(if idx < 20 {
            u8::try_from(idx).unwrap_or(UNKNOWN_AA_U8)
        } else {
            UNKNOWN_AA_U8
        });
    }
    let col_flags_u8: Vec<u8> = msa
        .has_msa_col
        .iter()
        .zip(prot.has_3d_col.iter())
        .map(|(&has_msa, &has_3d)| {
            let mut f = 0u8;
            if has_msa {
                f |= col_flags::HAS_MSA_COL;
            }
            if has_3d {
                f |= col_flags::HAS_3D_COL;
            }
            f
        })
        .collect();

    let mut pflags = prot.presence_flags;
    if msa.msa_depth > 1 {
        pflags |= presence_flags::HAS_MSA_PROFILE;
    }

    let record = RawTopoRecord {
        res_offset: 0,
        seq_hash64: prot.seq_hash64,
        cluster_id: prot.u30_cid.unwrap_or(UNMAPPED_CLUSTER_ID),
        sprot_cluster_id: prot.sprot_cid.unwrap_or(UNMAPPED_CLUSTER_ID),
        tax_id: prot.tax_id,
        msa_depth: msa.msa_depth,
        n_eff: msa.n_eff,
        slab_orientation_score: prot.slab_orientation_score,
        seq_len: u16::try_from(len).unwrap_or(u16::MAX),
        cleavage_pos: prot.cleavage_pos,
        presence_flags: pflags,
        tm_span_count: prot.tm_span_count,
        primary_class: prot.primary_class as u8,
        label_tier: prot.label_tier as u8,
        coarse_tax: prot.coarse_tax as u8,
        cv_fold,
        afdb_mean_plddt: prot.afdb_mean_plddt,
        slab_source: prot.slab_source as u8,
        cluster_source: prot.cluster_key.source_kind() as u8,
        reserved: [0u8; 9],
    };

    ExtractedProteinItem {
        accession: prot.accession.clone(),
        record,
        aa_u8,
        label_mask_u16: prot.label_masks.clone(),
        col_flags_u8,
        msa_profile_f32: msa.profile_f32,
        struct_3d_f32: prot.struct_3d.clone(),
    }
}

fn record_coverage_and_counts(
    prot: &AdmittedProtein,
    rec: &RawTopoRecord,
    fold: u8,
    coverage: &mut ModalityCoverageSummary,
    all_clusters: &mut HashSet<CanonicalClusterKey>,
    ctf_acc: &mut HashMap<(TopoProteinClass, LabelSourceTier), ClassTierFoldAcc>,
) {
    coverage.total_proteins += 1;
    coverage.total_residues += u64::from(rec.seq_len);
    all_clusters.insert(prot.cluster_key);

    let f = rec.presence_flags;
    if (f & presence_flags::HAS_MSA_PROFILE) != 0 {
        coverage.with_msa_profile += 1;
    }
    if (f & presence_flags::HAS_3D_FEATURES) != 0 {
        coverage.with_afdb_3d_features += 1;
        match prot.afdb_slab_class {
            MembraneSlabClass::AlphaTm => coverage.afdb_slab_alpha_features += 1,
            MembraneSlabClass::BetaOmp => coverage.afdb_slab_beta_features += 1,
            MembraneSlabClass::Soluble => {}
        }
    }
    match prot.origin {
        AdmitOrigin::DirectP3dBetaOmp => coverage.p3d_direct_beta_omp_admitted += 1,
        AdmitOrigin::RescuedNoFtTmBetaOmp => coverage.beta_omp_rescued_from_no_ft_tm += 1,
        AdmitOrigin::SwissProtTsv => {}
    }
    if (f & presence_flags::HAS_GOLD269_CLEAVAGE) != 0 {
        coverage.gold269_cleavage += 1;
    }
    if (f & presence_flags::HAS_ALPHA_TM) != 0 && (f & presence_flags::HAS_SEC_SPI) != 0 {
        coverage.dual_sp_alpha_tm += 1;
    }
    if (f & presence_flags::HAS_BETA_OMP) != 0 && (f & presence_flags::HAS_SEC_SPI) != 0 {
        coverage.dual_sp_beta_omp += 1;
    }
    if (f & presence_flags::HAS_ALPHA_TM) != 0
        && (f & (presence_flags::HAS_MTP | presence_flags::HAS_CTP)) != 0
    {
        coverage.dual_transit_alpha_tm += 1;
    }
    if (f & (presence_flags::HAS_ALPHA_TM | presence_flags::HAS_BETA_OMP)) != 0 {
        if (f & presence_flags::HAS_ORIENTED_TOPO_DOM) != 0 {
            coverage.oriented_topo_dom += 1;
        } else {
            coverage.unoriented_tm += 1;
        }
    }
    if (f
        & (presence_flags::HAS_SEC_SPI
            | presence_flags::HAS_SEC_SPII
            | presence_flags::HAS_TAT
            | presence_flags::HAS_MTP
            | presence_flags::HAS_CTP))
        != 0
    {
        if (f & presence_flags::HAS_EXACT_CLEAVAGE) != 0 {
            coverage.exact_cleavage += 1;
        } else {
            coverage.unknown_cleavage += 1;
        }
    }
    if prot.has_adjacent_tm_junction {
        coverage.adjacent_tm_junction_proteins += 1;
    }
    if (f & presence_flags::HAS_INTRAMEM) != 0 {
        coverage.intramem_proteins += 1;
    }
    if prot.n_term_sorting_marginalized {
        coverage.n_term_sorting_marginalized += 1;
    }

    let entry = ctf_acc
        .entry((prot.primary_class, prot.label_tier))
        .or_default();
    entry.proteins += 1;
    entry.clusters.insert(prot.cluster_key);
    let f_idx = usize::from(fold).min(4);
    entry.per_fold_proteins[f_idx] += 1;
    entry.per_fold_clusters[f_idx].insert(prot.cluster_key);
}

fn finalize_class_tier_counts(
    ctf_acc: &HashMap<(TopoProteinClass, LabelSourceTier), ClassTierFoldAcc>,
) -> BTreeMap<String, BTreeMap<String, ClassTierFoldCounts>> {
    let mut out: BTreeMap<String, BTreeMap<String, ClassTierFoldCounts>> = BTreeMap::new();
    for cls in TopoProteinClass::ALL {
        let mut tier_map = BTreeMap::new();
        for tier in LabelSourceTier::ALL {
            if let Some(acc) = ctf_acc.get(&(cls, tier)) {
                let per_fold_clusters = std::array::from_fn(|f| acc.per_fold_clusters[f].len());
                tier_map.insert(
                    tier.as_str().to_owned(),
                    ClassTierFoldCounts {
                        proteins: acc.proteins,
                        unique_clusters: acc.clusters.len(),
                        per_fold_proteins: acc.per_fold_proteins,
                        per_fold_clusters,
                    },
                );
            }
        }
        if !tier_map.is_empty() {
            out.insert(cls.as_str().to_owned(), tier_map);
        }
    }
    out
}

/// Reads Linux `/proc/self/status` `VmHWM:` peak RSS in MiB when available.
#[must_use]
pub fn read_proc_vmhwm_mib() -> Option<f64> {
    read_proc_status_kib("VmHWM:").map(|kib| kib / 1024.0)
}

/// Reads Linux `/proc/self/status` `RssAnon:` anonymous heap RSS in MiB when available.
#[must_use]
pub fn read_proc_rss_anon_mib() -> Option<f64> {
    read_proc_status_kib("RssAnon:").map(|kib| kib / 1024.0)
}

fn read_proc_status_kib(prefix: &str) -> Option<f64> {
    let text = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix(prefix) {
            return rest.split_whitespace().next()?.parse().ok();
        }
    }
    None
}
