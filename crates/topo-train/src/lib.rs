//! Zero-Leakage Commercial-Clean Tri-Modal Topology Training Shard Extractor (`PVTSHD03`,
//! `RM-194` Phase A) & `RM-177` 3-Bias Auditor (`pvault-topo-train`).
//!
//! Strictly upholds:
//! - `INV-TOPO-V4-CLEAN-LABELS-1` & `INV-DATA-LICENSE-ALLOWLIST-1`: commercial-clean
//!   `MemProtMD` (`CC-BY-4.0`) + `UniProtKB` `ECO:0000269/305` + reviewed `SilverLipoboxMotif` /
//!   `SilverTatSprot` + `PE=1` globulars + `CC0-1.0` PDB `NAG` anchors (`0` `SilverSlab3d`,
//!   `0` unannotated/`ECO:0000250/255` `SilverNonRule` under `PVTSHD03` `StrictV4`).
//! - `INV-TOPO-V4-NONSEG-QUARANTINE-3`: 5-axis transitive + non-SEG unbounded-bucket seeded +
//!   exact exhaustive SIMD Pass-1 SW oracle quarantine with 21-letter `aa_u8` alphabet parity and
//!   post-Step-5 `bias_audit` aggregation.
//! - `INV-TOPO-V4-PAIRWISE-CV-2`: symmetric permutation-invariant pairwise `<30%`-ID SW
//!   connected-component 5-fold CV assignment with fail-closed exhaustive cross-fold verification.
//! - `INV-TOPO-V4-LUPI-TAX6-6`: 6-bucket $O(1)$ `tax.pvtax` biological lineage (`LineageTax6`)
//!   and full-length AFDB `State3Di-v2` packing into `col_flags_u8` bits `2..=6`.

#![deny(unsafe_code)]

pub mod bias_audit;
mod classify;
pub mod crf_labels;
pub mod features_3d;
pub mod features_msa;
pub mod folds;
pub mod loc10;
pub mod memprotmd;
pub mod p3d_beta_scan;
pub mod quarantine;
pub mod quarantine_homolog;
pub mod shard_io;
pub mod taxonomy;
pub mod types;
pub mod uniprot_tsv;

use crate::bias_audit::{BiasAuditSample, compute_bias_audit_report, render_bias_audit_markdown};
use crate::classify::{
    AdmitOrigin, AdmittedMetaFlags, AdmittedProtein, CandidateKind, ClassifyContext, EvalOutcome,
    ResolvedCandidate, SkipReason, admitted_from_direct_beta_hit, evaluate_and_classify_candidate,
};
use crate::features_3d::SlabConfidenceGate;
use crate::features_msa::extract_msa_profile;
use crate::folds::{
    CrossFoldLeakageReceipt, FoldCandidateKey, PairwiseFoldCandidate,
    assign_cluster_stratified_folds, assign_pairwise_sw_stratified_folds_detailed,
    verify_cross_fold_zero_leakage_detailed,
};
use crate::loc10::{
    HARD_NEG_LONG_CYTOSOLIC_MIN_LEN, Loc10Supervision, Loc10TsvRow, SolenoidPfamMatcher,
    parse_uniprot_loc10_tsv,
};
use crate::memprotmd::{
    MemProtMdRecord, NagOrientationAnchor, parse_memprotmd_tsv, parse_nag_anchors_tsv,
    select_best_memprotmd_by_accession,
};
use crate::p3d_beta_scan::{
    P3dBetaEvalCtx, P3dBetaPrepareCtx, P3dBetaScanStats, StageBCandidateMeta,
    evaluate_p3d_beta_survivors, prepare_p3d_beta_candidates,
};
use crate::quarantine::{
    QuarantineHitReason, QuarantineIndex, QuarantineSummary, batch_resolve_vault_clusters,
};
use crate::quarantine_homolog::LocalHomologScratch;
use crate::shard_io::{
    ClassTierFoldCounts, CleanV4ProvenanceSummary, CleanV5Summary, ExtractedProteinItem,
    ExtractionTelemetry, ModalityCoverageSummary, PvtshdShardBuilder, SkippedCounters,
    StagedShardSet, TopoTrainManifest, verify_staged_shards_zero_leakage, write_text_file_atomic,
};
use crate::taxonomy::LineageTax6Resolver;
use crate::types::{
    CanonicalClusterKey, DEFAULT_MAX_SEQ_LEN, DEFAULT_MAX_SHARD_BYTES, DEFAULT_MIN_SEQ_LEN,
    EvidenceAdmissionPolicy, LabelSourceTier, MsaExtractMode, PvtshdFormatVersion, RawTopoRecord,
    SilverSlabPolicy, SlabSourceKind, TopoProteinClass, UNKNOWN_AA_U8, UNMAPPED_CLUSTER_ID,
    col_flags, loc10_bits, mem_assoc4_bits, presence_flags, v5_supervision_flags,
};
use crate::uniprot_tsv::{
    CandidateParseStats, SolubleCandidate, SortingTmCandidate, parse_soluble_pe1_tsv,
    parse_sorting_tm_tsv,
};
use anyhow::{Context, Result, ensure};
use pvault_3d::membrane_slab::MembraneSlabClass;
use pvault_core::types::{Residue, SeqHash64, SeqId};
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
    /// Optional supplemental `UniProtKB` sorting/TM/outer-membrane TSV(s) merged after
    /// `sorting_tm_tsv` (deduplicated by canonical accession stem; primary TSV takes priority).
    pub supplement_sorting_tsvs: &'a [PathBuf],
    pub soluble_pe1_tsv: &'a Path,
    /// Optional supplemental `PE=1` pure globular negative TSV(s) (e.g., hydrophobic-domain
    /// `Walker-A`/`Rossmann`/`Kinase`/`ZnF`/`HTH` hard negatives).
    pub extra_soluble_tsvs: &'a [PathBuf],
    /// Optional commercial-clean `MemProtMD` (`CC-BY-4.0`) bilayer span TSV(s).
    pub memprotmd_tsvs: &'a [PathBuf],
    /// Optional commercial-clean `CC0-1.0` wwPDB covalent `NAG` orientation anchor TSV(s).
    pub nag_anchors_tsvs: &'a [PathBuf],
    /// Optional commercial-clean `CC-BY-4.0` `UniProtKB ECO:0000269` `LOC10` + `MemAssoc4` TSV(s).
    pub loc10_tsvs: &'a [PathBuf],
    /// Optional `Pfam-A` `.pvault` path (with `PVDOM23` `.pdom` sidecar) for cytosolic solenoid
    /// (`HEAT`/`ARM`/`ANK`/`TPR`/`WD40`) hard-negative mining.
    pub pfam_vault: Option<&'a Path>,
    /// Optional `Pfam-A.clans.tsv.gz` path supplementing solenoid Pfam clan matching.
    pub pfam_clans_tsv_gz: Option<&'a Path>,
    pub exclude_tsvs: &'a [PathBuf],
    pub exclude_fastas: &'a [PathBuf],
    pub out_dir: &'a Path,
    pub bias_audit_report_path: Option<&'a Path>,
    pub msa_mode: MsaExtractMode,
    pub min_seq_len: u16,
    pub max_seq_len: u16,
    pub max_shard_bytes: u64,
    pub slab_gate: SlabConfidenceGate,
    /// When `true` (and `silver_slab_policy == EnabledLegacy`), scans commercial-clean `AFDB` +
    /// `wwPDB` chains in `p3d_vault` for `BetaOmp` `SilverSlab3d` examples.
    pub scan_p3d_beta_omp: bool,
    /// Binary shard format version to emit (`PVTSHD04` default, `PVTSHD01`..=`PVTSHD03` supported).
    pub shard_format: PvtshdFormatVersion,
    /// Evidence-tier admission policy (`StrictV4` default).
    pub evidence_policy: EvidenceAdmissionPolicy,
    /// `RM-177` 3D membrane-slab supervision policy (`Disabled` default; `PdbBetaOmpOnly` for v5).
    pub silver_slab_policy: SilverSlabPolicy,
    /// Enables indexed pairwise `<30%`-ID SW + anti-snowballing N-term `70 aa` CV partitioning.
    pub pairwise_cv_sw: bool,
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
    /// Constructs a configuration with canonical `RM-194` `PVTSHD03` clean-v4 defaults
    /// (`20..=4096 aa`, `256 MiB` shards, `PVTSHD03` 6-ch non-slab, `StrictV4`, `SilverSlabPolicy::Disabled`,
    /// `pairwise_cv_sw = true`).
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
            extra_soluble_tsvs: &[],
            memprotmd_tsvs: &[],
            nag_anchors_tsvs: &[],
            loc10_tsvs: &[],
            pfam_vault: None,
            pfam_clans_tsv_gz: None,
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
            shard_format: PvtshdFormatVersion::V4,
            evidence_policy: EvidenceAdmissionPolicy::StrictV4,
            silver_slab_policy: SilverSlabPolicy::Disabled,
            pairwise_cv_sw: true,
        }
    }
}

struct OpenedPipelineVaults {
    u30_reader: VaultReader<LocalMmapStorage>,
    sprot_reader: VaultReader<LocalMmapStorage>,
    p3d_reader: StructureVaultReader<LocalP3dMmapStorage>,
    tax_view: TaxPvtaxView,
    lineage_resolver: LineageTax6Resolver,
    solenoid_matcher: Option<SolenoidPfamMatcher>,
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
    let lineage_resolver = LineageTax6Resolver::from_tax_view(&tax_view);
    let solenoid_matcher = if let Some(pf_path) = cfg.pfam_vault {
        let matcher = SolenoidPfamMatcher::open(pf_path, cfg.pfam_clans_tsv_gz)?;
        eprintln!(
            "[topo-train] SolenoidPfamMatcher indexed {} HEAT/ARM/ANK/TPR/WD40 families from {}",
            matcher.solenoid_family_count(),
            pf_path.display()
        );
        Some(matcher)
    } else {
        None
    };
    Ok(OpenedPipelineVaults {
        u30_reader,
        sprot_reader,
        p3d_reader,
        tax_view,
        lineage_resolver,
        solenoid_matcher,
    })
}

/// Executes the complete `RM-194` `PVTSHD03` (or legacy `PVTSHD01`/`PVTSHD02`) shard extraction
/// pipeline.
pub fn run_topo_extract_pipeline(cfg: &TopoExtractConfig<'_>) -> Result<TopoTrainManifest> {
    let t0 = Instant::now();
    let vaults = open_pipeline_vaults(cfg)?;

    let mut quarantine = QuarantineIndex::from_files(cfg.exclude_tsvs, cfg.exclude_fastas)?;
    quarantine.expand_vault_clusters(&vaults.u30_reader, &vaults.sprot_reader)?;

    let parsed = parse_all_input_tables(cfg)?;
    let mut skipped = SkippedCounters {
        skipped_impure_soluble_negative: parsed.parse_stats.skipped_impure_soluble_negative,
        isoform_scoped_features_ignored: parsed.parse_stats.isoform_scoped_features_ignored,
        ..SkippedCounters::default()
    };

    // Steps 1–2: Decode all candidates (with inline Sequence & SeqHash64 parity), propagate
    // transitive cluster closure, and apply fast 4-axis exact/cluster quarantine.
    let mut resolve_ctx = ResolveQuarantineCtx {
        vaults: &vaults,
        quarantine: &mut quarantine,
        cfg,
        skipped: &mut skipped,
    };
    let QuarantineStageOutputs {
        surviving_tsv,
        surviving_p3d_beta,
        mut q_summary,
        mut p3d_scan_stats,
    } = resolve_and_quarantine_exact_pools(
        parsed.sorting_rows,
        parsed.soluble_rows,
        parsed.memprotmd_by_acc,
        parsed.loc10_by_acc,
        &mut resolve_ctx,
    );

    // Step 3: Classify & 3D-evaluate survivors (pruning non-admitted rows BEFORE heavy non-SEG SW).
    let classify_ctx = ClassifyContext {
        p3d_reader: &vaults.p3d_reader,
        slab_gate: &cfg.slab_gate,
        shard_format: cfg.shard_format,
        evidence_policy: cfg.evidence_policy,
        silver_slab_policy: cfg.silver_slab_policy,
        nag_anchors_by_acc: &parsed.nag_anchors_by_acc,
    };
    let mut classified = collect_evaluated_outcomes(surviving_tsv, &classify_ctx, &mut skipped);

    if let Some(ref mut scan_stats) = p3d_scan_stats {
        append_direct_p3d_beta_hits(
            &surviving_p3d_beta,
            &P3dBetaEvalCtx {
                p3d_reader: &vaults.p3d_reader,
                u30_reader: &vaults.u30_reader,
                sprot_reader: &vaults.sprot_reader,
                tax_view: &vaults.tax_view,
                quarantine: &quarantine,
                slab_gate: cfg.slab_gate,
            },
            &mut DirectBetaAppendState {
                tax_view: &vaults.tax_view,
                lineage_resolver: &vaults.lineage_resolver,
                shard_format: cfg.shard_format,
                scan_stats,
                skipped: &mut skipped,
                dropped_local_homolog: &mut q_summary.dropped_by_local_homolog_30pct,
                classified: &mut classified,
            },
        );
    }

    // Steps 4–5: Exact exhaustive non-SEG hoisted SIMD Pass-1 SW sweep over all classified
    // survivors (with 21-letter aa_u8 parity), BEFORE bias_audit, CV, and MSA extraction.
    let (mut admitted, audit_samples) =
        filter_axis5_and_exhaustive_sw(classified, &quarantine, &mut q_summary, &mut skipped);
    admitted.sort_unstable_by(|a, b| a.accession.cmp(&b.accession));

    // Fail-closed clean-v4 assertions before CV & staging.
    verify_clean_v4_admission_invariants(cfg, &admitted)?;

    // Step 6: Aggregate 3-Bias Audit strictly over post-Step-5 quarantine-clean survivors.
    let bias_report = compute_bias_audit_report(&audit_samples, cfg.slab_gate);
    if let Some(report_path) = cfg.bias_audit_report_path {
        write_text_file_atomic(report_path, &render_bias_audit_markdown(&bias_report))?;
    }

    // Step 7: Pairwise `<30%`-ID SW (or legacy cluster) 5-fold assignment + fail-closed verifier.
    let (fold_ids, cross_fold_receipt) = assign_and_verify_folds(&admitted, cfg.pairwise_cv_sw)?;

    stage_verify_and_commit_shards(
        &admitted,
        &fold_ids,
        &vaults.u30_reader,
        &quarantine,
        cfg,
        StageCommitInputs {
            q_summary,
            cross_fold_receipt,
            skipped,
            bias_report,
            p3d_scan_stats,
            t0,
        },
    )
}

struct StageCommitInputs {
    q_summary: QuarantineSummary,
    cross_fold_receipt: CrossFoldLeakageReceipt,
    skipped: SkippedCounters,
    bias_report: crate::bias_audit::BiasAuditReport,
    p3d_scan_stats: Option<P3dBetaScanStats>,
    t0: Instant,
}

fn stage_verify_and_commit_shards(
    admitted: &[AdmittedProtein],
    fold_ids: &[u8],
    u30_reader: &VaultReader<LocalMmapStorage>,
    quarantine: &QuarantineIndex,
    cfg: &TopoExtractConfig<'_>,
    mut inputs: StageCommitInputs,
) -> Result<TopoTrainManifest> {
    let mut staging = StagedShardSet::new(cfg.out_dir)?;
    let mut manifest = TopoTrainManifest::empty_shell_for_version(cfg.slab_gate, cfg.shard_format);
    let mut coverage = ModalityCoverageSummary::default();
    let mut v4_prov = CleanV4ProvenanceSummary::default();
    let mut v5_acc = V5SummaryAcc::default();
    let mut all_clusters: HashSet<CanonicalClusterKey> = HashSet::new();
    let mut ctf_acc: HashMap<(TopoProteinClass, LabelSourceTier), ClassTierFoldAcc> =
        HashMap::new();

    let mut stage_ctx = ShardStagingCtx {
        u30_reader,
        quarantine,
        cfg,
        staging: &mut staging,
        manifest: &mut manifest,
        coverage: &mut coverage,
        v4_prov: &mut v4_prov,
        v5_acc: &mut v5_acc,
        all_clusters: &mut all_clusters,
        ctf_acc: &mut ctf_acc,
    };
    extract_and_stage_shards(admitted, fold_ids, &mut stage_ctx)?;
    eprintln!(
        "[topo-train] Step 8a ({:.1}s): staged {} shards, running post-build verification",
        inputs.t0.elapsed().as_secs_f64(),
        staging.staged_paths().len()
    );

    let staged_paths = staging.staged_paths();
    inputs.q_summary.post_build_verification =
        verify_staged_shards_zero_leakage(&staged_paths, quarantine)?;

    finalize_manifest_and_commit(
        staging,
        manifest,
        ManifestCommitInputs {
            coverage,
            unique_clusters: all_clusters.len(),
            ctf_acc: &ctf_acc,
            q_summary: inputs.q_summary,
            cross_fold_receipt: inputs.cross_fold_receipt,
            v4_prov,
            v5_summary: v5_acc.into_summary(),
            skipped: inputs.skipped,
            bias_report: inputs.bias_report,
            p3d_scan_stats: inputs.p3d_scan_stats,
            t0: inputs.t0,
        },
    )
}

struct ParsedInputTables {
    sorting_rows: Vec<SortingTmCandidate>,
    soluble_rows: Vec<SolubleCandidate>,
    memprotmd_by_acc: HashMap<String, MemProtMdRecord>,
    nag_anchors_by_acc: HashMap<String, Vec<NagOrientationAnchor>>,
    loc10_by_acc: HashMap<String, Loc10TsvRow>,
    parse_stats: CandidateParseStats,
}

fn parse_all_input_tables(cfg: &TopoExtractConfig<'_>) -> Result<ParsedInputTables> {
    let mut parse_stats = CandidateParseStats::default();
    let mut sorting_rows = parse_sorting_tm_tsv(cfg.sorting_tm_tsv, &mut parse_stats)?;
    for supp_path in cfg.supplement_sorting_tsvs {
        sorting_rows.extend(parse_sorting_tm_tsv(supp_path, &mut parse_stats)?);
    }
    let mut soluble_rows = parse_soluble_pe1_tsv(cfg.soluble_pe1_tsv, &mut parse_stats)?;
    for extra_path in cfg.extra_soluble_tsvs {
        soluble_rows.extend(parse_soluble_pe1_tsv(extra_path, &mut parse_stats)?);
    }
    let mut all_mpm = Vec::new();
    for mpm_path in cfg.memprotmd_tsvs {
        all_mpm.extend(parse_memprotmd_tsv(mpm_path)?);
    }
    let memprotmd_by_acc = select_best_memprotmd_by_accession(all_mpm);

    let mut nag_anchors_by_acc: HashMap<String, Vec<NagOrientationAnchor>> = HashMap::new();
    for nag_path in cfg.nag_anchors_tsvs {
        for (acc, anchors) in parse_nag_anchors_tsv(nag_path)? {
            nag_anchors_by_acc.entry(acc).or_default().extend(anchors);
        }
    }
    for anchors in nag_anchors_by_acc.values_mut() {
        anchors.sort_unstable_by(|a, b| {
            a.pos_1based
                .cmp(&b.pos_1based)
                .then_with(|| a.pdb_id.cmp(&b.pdb_id))
                .then_with(|| a.chain_id.cmp(&b.chain_id))
        });
        anchors.dedup_by(|a, b| a.pos_1based == b.pos_1based);
    }

    let mut loc10_by_acc: HashMap<String, Loc10TsvRow> = HashMap::new();
    for loc_path in cfg.loc10_tsvs {
        for row in parse_uniprot_loc10_tsv(loc_path)? {
            loc10_by_acc.entry(row.accession.clone()).or_insert(row);
        }
    }

    Ok(ParsedInputTables {
        sorting_rows,
        soluble_rows,
        memprotmd_by_acc,
        nag_anchors_by_acc,
        loc10_by_acc,
        parse_stats,
    })
}

fn verify_clean_v4_admission_invariants(
    cfg: &TopoExtractConfig<'_>,
    admitted: &[AdmittedProtein],
) -> Result<()> {
    match cfg.silver_slab_policy {
        SilverSlabPolicy::Disabled => {
            let slab_cnt = admitted
                .iter()
                .filter(|p| p.label_tier == LabelSourceTier::SilverSlab3d)
                .count();
            ensure!(
                slab_cnt == 0,
                "INV-TOPO-V4-CLEAN-LABELS-1 VIOLATION: found {slab_cnt} SilverSlab3d records while SilverSlabPolicy::Disabled"
            );
        }
        SilverSlabPolicy::PdbBetaOmpOnly => {
            let bad_slab_cnt = admitted
                .iter()
                .filter(|p| {
                    p.label_tier == LabelSourceTier::SilverSlab3d
                        && (p.slab_source != SlabSourceKind::Pdb100
                            || p.primary_class != TopoProteinClass::BetaOmp)
                })
                .count();
            ensure!(
                bad_slab_cnt == 0,
                "INV-TOPO-V5-PARTIAL-SPTM-AND-HARDNEG-1 VIOLATION: found {bad_slab_cnt} non-PDB100 or non-BetaOMP SilverSlab3d records under PdbBetaOmpOnly"
            );
        }
        SilverSlabPolicy::EnabledLegacy => {}
    }
    if cfg.evidence_policy == EvidenceAdmissionPolicy::StrictV4 {
        let legacy_cnt = admitted
            .iter()
            .filter(|p| {
                p.meta_flags
                    .has(AdmittedMetaFlags::UNANNOTATED_OR_250_SILVER)
            })
            .count();
        ensure!(
            legacy_cnt == 0,
            "INV-TOPO-V4-CLEAN-LABELS-1 VIOLATION: found {legacy_cnt} unannotated/ECO:0000250 SilverNonRule records under StrictV4"
        );
    }
    Ok(())
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Axis5Verdict {
    Clean = 0,
    DroppedSeeded = 1,
    DroppedExhaustiveSw = 2,
}

fn filter_axis5_and_exhaustive_sw(
    classified: Vec<(AdmittedProtein, Option<BiasAuditSample>)>,
    quarantine: &QuarantineIndex,
    q_summary: &mut QuarantineSummary,
    skipped: &mut SkippedCounters,
) -> (Vec<AdmittedProtein>, Vec<BiasAuditSample>) {
    if quarantine.oracle_seq_count() == 0 {
        let mut admitted = Vec::with_capacity(classified.len());
        let mut audit = Vec::new();
        for (p, s) in classified {
            admitted.push(p);
            if let Some(sample) = s {
                audit.push(sample);
            }
        }
        return (admitted, audit);
    }

    let sw_t0 = Instant::now();
    eprintln!(
        "[topo-train] Steps 4-5 starting: classified={}, oracles={}",
        classified.len(),
        quarantine.oracle_seq_count()
    );
    let checked: Vec<(AdmittedProtein, Option<BiasAuditSample>, Axis5Verdict)> = classified
        .into_par_iter()
        .map_init(LocalHomologScratch::default, |scratch, (prot, sample)| {
            // Step 4: Fast non-SEG seeded index (unbounded buckets, zero coverage loophole).
            // Step 5: Exact exhaustive hoisted SIMD Pass-1 SW sweep strictly for Step-4 survivors.
            let verdict = if quarantine.check_local_homolog(&prot.seq, scratch) {
                Axis5Verdict::DroppedSeeded
            } else if quarantine.check_local_homolog_exhaustive(&prot.seq, scratch) {
                Axis5Verdict::DroppedExhaustiveSw
            } else {
                Axis5Verdict::Clean
            };
            (prot, sample, verdict)
        })
        .collect();

    let mut admitted = Vec::with_capacity(checked.len());
    let mut audit_samples = Vec::new();
    for (prot, sample, verdict) in checked {
        match verdict {
            Axis5Verdict::Clean => {
                admitted.push(prot);
                if let Some(s) = sample {
                    audit_samples.push(s);
                }
            }
            Axis5Verdict::DroppedSeeded => {
                skipped.skipped_quarantined += 1;
                q_summary.dropped_by_local_homolog_30pct += 1;
            }
            Axis5Verdict::DroppedExhaustiveSw => {
                skipped.skipped_quarantined += 1;
                q_summary.dropped_by_local_homolog_30pct += 1;
                q_summary.dropped_by_exhaustive_sw += 1;
            }
        }
    }
    eprintln!(
        "[topo-train] Steps 4-5 done ({:.1}s): admitted={}, sw_dropped={} (exhaustive_misses={})",
        sw_t0.elapsed().as_secs_f64(),
        admitted.len(),
        q_summary.dropped_by_local_homolog_30pct,
        q_summary.dropped_by_exhaustive_sw,
    );
    (admitted, audit_samples)
}

fn assign_and_verify_folds(
    admitted: &[AdmittedProtein],
    pairwise_cv_sw: bool,
) -> Result<(Vec<u8>, CrossFoldLeakageReceipt)> {
    let candidates: Vec<PairwiseFoldCandidate<'_>> = admitted
        .iter()
        .map(|p| PairwiseFoldCandidate {
            key: FoldCandidateKey {
                cluster_key: p.cluster_key,
                u30_cid: p.u30_cid,
                sprot_cid: p.sprot_cid,
                seq_hash64: p.seq_hash64,
                primary_class: p.primary_class,
                label_tier: p.label_tier,
                has_topology_crf_label: p.origin != AdmitOrigin::Loc10Only,
                loc10_mask: p.loc10_mask,
            },
            accession: &p.accession,
            seq: &p.seq,
        })
        .collect();
    if pairwise_cv_sw {
        let assigned = assign_pairwise_sw_stratified_folds_detailed(&candidates)?;
        let receipt = verify_cross_fold_zero_leakage_detailed(
            &candidates,
            &assigned.fold_ids,
            assigned.full_sw_edges_added,
            assigned.nterm_sw_edges_added,
            Some(assigned.fold_balance),
            true,
        )?;
        Ok((assigned.fold_ids, receipt))
    } else {
        let keys: Vec<FoldCandidateKey> = candidates.iter().map(|c| c.key).collect();
        let fold_ids = assign_cluster_stratified_folds(&keys);
        let receipt =
            verify_cross_fold_zero_leakage_detailed(&candidates, &fold_ids, 0, 0, None, false)?;
        Ok((fold_ids, receipt))
    }
}

struct DirectBetaAppendState<'a> {
    tax_view: &'a TaxPvtaxView,
    lineage_resolver: &'a LineageTax6Resolver,
    shard_format: PvtshdFormatVersion,
    scan_stats: &'a mut P3dBetaScanStats,
    skipped: &'a mut SkippedCounters,
    dropped_local_homolog: &'a mut usize,
    classified: &'a mut Vec<(AdmittedProtein, Option<BiasAuditSample>)>,
}

fn append_direct_p3d_beta_hits(
    surviving_p3d_beta: &[StageBCandidateMeta],
    eval_ctx: &P3dBetaEvalCtx<'_>,
    state: &mut DirectBetaAppendState<'_>,
) {
    let hits = evaluate_p3d_beta_survivors(
        surviving_p3d_beta,
        eval_ctx,
        state.scan_stats,
        state.skipped,
        state.dropped_local_homolog,
    );
    state.classified.extend(hits.into_iter().map(|h| {
        let lt = state.lineage_resolver.resolve(state.tax_view, h.tax_id);
        (
            admitted_from_direct_beta_hit(h, lt, state.shard_format),
            None,
        )
    }));
}

fn collect_evaluated_outcomes(
    surviving_candidates: Vec<ResolvedCandidate>,
    classify_ctx: &ClassifyContext<'_>,
    skipped: &mut SkippedCounters,
) -> Vec<(AdmittedProtein, Option<BiasAuditSample>)> {
    let outcomes: Vec<EvalOutcome> = surviving_candidates
        .into_par_iter()
        .map(|cand| evaluate_and_classify_candidate(cand, classify_ctx))
        .collect();
    let mut classified = Vec::new();
    for outcome in outcomes {
        match outcome {
            EvalOutcome::Admitted(prot, sample) => {
                classified.push((*prot, sample));
            }
            EvalOutcome::Skipped(reason, _sample) => match reason {
                SkipReason::RuleOnlyWithoutSlab => skipped.skipped_rule_only_without_slab += 1,
                SkipReason::MixedRuleTm => skipped.skipped_mixed_rule_tm += 1,
                SkipReason::SlabLowCoverage => skipped.skipped_slab_low_coverage += 1,
                SkipReason::AmbiguousDualTransit => skipped.skipped_ambiguous_dual_transit += 1,
                SkipReason::UnsatisfiableMask => skipped.skipped_unsatisfiable_mask += 1,
                SkipReason::StrictV4Evidence => skipped.skipped_strict_v4_evidence += 1,
                SkipReason::MemProtMdInvalidChain => skipped.skipped_memprotmd_invalid_chain += 1,
            },
        }
    }
    classified
}

struct ManifestCommitInputs<'a> {
    coverage: ModalityCoverageSummary,
    unique_clusters: usize,
    ctf_acc: &'a HashMap<(TopoProteinClass, LabelSourceTier), ClassTierFoldAcc>,
    q_summary: QuarantineSummary,
    cross_fold_receipt: CrossFoldLeakageReceipt,
    v4_prov: CleanV4ProvenanceSummary,
    v5_summary: CleanV5Summary,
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
    manifest.cross_fold_verification = Some(inputs.cross_fold_receipt);
    manifest.clean_v4_provenance = Some(inputs.v4_prov);
    manifest.clean_v5_summary = Some(inputs.v5_summary);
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

#[derive(Default)]
struct ClassTierFoldAcc {
    proteins: usize,
    clusters: HashSet<CanonicalClusterKey>,
    per_fold_proteins: [usize; 5],
    per_fold_clusters: [HashSet<CanonicalClusterKey>; 5],
}

struct ResolveQuarantineCtx<'a> {
    vaults: &'a OpenedPipelineVaults,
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

struct RawCandidateEntry {
    accession: String,
    entry_name: String,
    tax_id: u32,
    tsv_length: Option<u16>,
    inline_sequence_primary: Option<String>,
    inline_sequence_secondary: Option<String>,
    loc10_row: Option<Box<Loc10TsvRow>>,
    source: CandidateKind,
}

fn merge_dedup_raw_candidates(
    sorting_rows: Vec<SortingTmCandidate>,
    soluble_rows: Vec<SolubleCandidate>,
    mut memprotmd_by_acc: HashMap<String, MemProtMdRecord>,
    mut loc10_by_acc: HashMap<String, Loc10TsvRow>,
    skipped: &mut SkippedCounters,
) -> (Vec<String>, HashSet<String>, Vec<RawCandidateEntry>) {
    let cap = sorting_rows.len() + soluble_rows.len() + memprotmd_by_acc.len() + loc10_by_acc.len();
    let mut covered_acc_set: HashSet<String> = HashSet::with_capacity(cap);
    let mut all_stems: Vec<String> = Vec::with_capacity(cap);
    let mut raw_cands: Vec<RawCandidateEntry> = Vec::with_capacity(cap);

    // First, detect & reject contradictory accessions present in BOTH `MemProtMD` and `soluble_rows`.
    let mut conflict_accs: HashSet<String> = HashSet::new();
    for sol in &soluble_rows {
        if memprotmd_by_acc.contains_key(&sol.accession) {
            conflict_accs.insert(sol.accession.clone());
        }
    }
    for acc in &conflict_accs {
        memprotmd_by_acc.remove(acc);
        loc10_by_acc.remove(acc);
        covered_acc_set.insert(acc.clone());
        skipped.skipped_memprotmd_soluble_conflict += 1;
    }

    for row in sorting_rows {
        if covered_acc_set.insert(row.accession.clone()) {
            let accession = row.accession.clone();
            let entry_name = row.entry_name.clone();
            let mpm = memprotmd_by_acc.remove(&accession);
            let loc = loc10_by_acc.remove(&accession);
            let tax_id = if row.tax_id != 0 {
                row.tax_id
            } else if let Some(ref m) = mpm
                && m.tax_id != 0
            {
                m.tax_id
            } else {
                loc.as_ref().map_or(0, |l| l.tax_id)
            };
            let tsv_length = row.tsv_length;
            let inline_primary = row
                .inline_sequence
                .clone()
                .or_else(|| loc.as_ref().and_then(|l| l.inline_sequence.clone()));
            let inline_secondary = mpm.as_ref().and_then(|m| m.inline_sequence.clone());
            all_stems.push(accession.clone());
            raw_cands.push(RawCandidateEntry {
                accession,
                entry_name,
                tax_id,
                tsv_length,
                inline_sequence_primary: inline_primary,
                inline_sequence_secondary: inline_secondary,
                loc10_row: loc.map(Box::new),
                source: CandidateKind::SortingTm {
                    row: Box::new(row),
                    memprotmd: mpm.map(Box::new),
                },
            });
        }
    }

    append_soluble_raw_candidates(
        soluble_rows,
        &mut loc10_by_acc,
        &mut covered_acc_set,
        &mut all_stems,
        &mut raw_cands,
    );
    append_remaining_memprotmd_and_loc10(
        memprotmd_by_acc,
        loc10_by_acc,
        &mut covered_acc_set,
        &mut all_stems,
        &mut raw_cands,
    );

    all_stems.sort_unstable();
    all_stems.dedup();
    (all_stems, covered_acc_set, raw_cands)
}

fn append_soluble_raw_candidates(
    soluble_rows: Vec<SolubleCandidate>,
    loc10_by_acc: &mut HashMap<String, Loc10TsvRow>,
    covered_acc_set: &mut HashSet<String>,
    all_stems: &mut Vec<String>,
    raw_cands: &mut Vec<RawCandidateEntry>,
) {
    let mut soluble_idx_by_acc: HashMap<String, usize> = HashMap::new();
    for row in soluble_rows {
        if covered_acc_set.insert(row.accession.clone()) {
            let accession = row.accession;
            let loc = loc10_by_acc.remove(&accession);
            let tax_id = if row.tax_id != 0 {
                row.tax_id
            } else {
                loc.as_ref().map_or(0, |l| l.tax_id)
            };
            let inline_primary = row
                .inline_sequence
                .or_else(|| loc.as_ref().and_then(|l| l.inline_sequence.clone()));
            let idx = raw_cands.len();
            soluble_idx_by_acc.insert(accession.clone(), idx);
            all_stems.push(accession.clone());
            raw_cands.push(RawCandidateEntry {
                accession,
                entry_name: row.entry_name,
                tax_id,
                tsv_length: row.tsv_length,
                inline_sequence_primary: inline_primary,
                inline_sequence_secondary: None,
                loc10_row: loc.map(Box::new),
                source: CandidateKind::Soluble {
                    is_hard_negative_domain: row.is_hard_negative_domain,
                    is_hard_neg_solenoid: false,
                },
            });
        } else if row.is_hard_negative_domain
            && let Some(&existing_idx) = soluble_idx_by_acc.get(&row.accession)
            && let CandidateKind::Soluble {
                ref mut is_hard_negative_domain,
                ..
            } = raw_cands[existing_idx].source
        {
            // Preserve hard-negative clan flag when extra_soluble_tsv overlaps soluble_pe1_tsv.
            *is_hard_negative_domain = true;
        }
    }
}

fn append_remaining_memprotmd_and_loc10(
    memprotmd_by_acc: HashMap<String, MemProtMdRecord>,
    mut loc10_by_acc: HashMap<String, Loc10TsvRow>,
    covered_acc_set: &mut HashSet<String>,
    all_stems: &mut Vec<String>,
    raw_cands: &mut Vec<RawCandidateEntry>,
) {
    let mut mpm_only: Vec<MemProtMdRecord> = memprotmd_by_acc.into_values().collect();
    mpm_only.sort_unstable_by(|a, b| a.accession.cmp(&b.accession));
    for mpm in mpm_only {
        if covered_acc_set.insert(mpm.accession.clone()) {
            let accession = mpm.accession.clone();
            let loc = loc10_by_acc.remove(&accession);
            let tax_id = if mpm.tax_id != 0 {
                mpm.tax_id
            } else {
                loc.as_ref().map_or(0, |l| l.tax_id)
            };
            let inline_primary = mpm
                .inline_sequence
                .clone()
                .or_else(|| loc.as_ref().and_then(|l| l.inline_sequence.clone()));
            all_stems.push(accession.clone());
            raw_cands.push(RawCandidateEntry {
                accession,
                entry_name: loc
                    .as_ref()
                    .map_or_else(String::new, |l| l.entry_name.clone()),
                tax_id,
                tsv_length: None,
                inline_sequence_primary: inline_primary,
                inline_sequence_secondary: None,
                loc10_row: loc.map(Box::new),
                source: CandidateKind::MemProtMdOnly(Box::new(mpm)),
            });
        }
    }

    let mut loc_only: Vec<Loc10TsvRow> = loc10_by_acc.into_values().collect();
    loc_only.sort_unstable_by(|a, b| a.accession.cmp(&b.accession));
    for loc in loc_only {
        if covered_acc_set.insert(loc.accession.clone()) {
            let accession = loc.accession.clone();
            let entry_name = loc.entry_name.clone();
            let tax_id = loc.tax_id;
            let inline_primary = loc.inline_sequence.clone();
            all_stems.push(accession.clone());
            raw_cands.push(RawCandidateEntry {
                accession,
                entry_name,
                tax_id,
                tsv_length: None,
                inline_sequence_primary: inline_primary,
                inline_sequence_secondary: None,
                loc10_row: Some(Box::new(loc)),
                source: CandidateKind::Loc10Only,
            });
        }
    }
}

fn parse_ascii_residues(raw: &str) -> Vec<Residue> {
    raw.bytes().filter_map(Residue::from_ascii).collect()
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

    let vault_seq = sprot_hit
        .and_then(|(sid, _)| ctx.vaults.sprot_reader.decode_sequence(sid).ok())
        .or_else(|| u30_hit.and_then(|(sid, _)| ctx.vaults.u30_reader.decode_sequence(sid).ok()));
    let inline1 = raw
        .inline_sequence_primary
        .as_deref()
        .map(parse_ascii_residues)
        .filter(|v| !v.is_empty());
    let inline2 = raw
        .inline_sequence_secondary
        .as_deref()
        .map(parse_ascii_residues)
        .filter(|v| !v.is_empty());

    // Coordinate-frame `SeqHash64` parity (`INV-TOPO-V4-MEMPROTMD-AND-NAG-1`):
    // if vault and inline sequences (or two joined inline sequences) disagree, fail closed.
    let mut seq_mismatch = false;
    let Some(seq) = vault_seq
        .or_else(|| inline1.clone())
        .or_else(|| inline2.clone())
    else {
        return DecodedOutcome::Skipped(DecodeSkip::UnmappedSeq, None);
    };
    let seq_hash64 = SeqHash64::compute(&seq).get();
    if let Some(ref s1) = inline1
        && (s1.len() != seq.len() || SeqHash64::compute(s1).get() != seq_hash64)
    {
        seq_mismatch = true;
    }
    if let Some(ref s2) = inline2
        && (s2.len() != seq.len() || SeqHash64::compute(s2).get() != seq_hash64)
    {
        seq_mismatch = true;
    }

    let skip_reason = if seq_mismatch
        || raw
            .tsv_length
            .is_some_and(|expected_len| seq.len() != usize::from(expected_len))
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

    let lineage_tax6 = ctx
        .vaults
        .lineage_resolver
        .resolve(&ctx.vaults.tax_view, raw.tax_id);
    let (loc_sup, source) = resolve_candidate_loc10_and_solenoid(
        &acc,
        seq.len(),
        sprot_hit.is_some(),
        lineage_tax6,
        raw.loc10_row.as_deref(),
        raw.source,
        ctx.vaults.solenoid_matcher.as_ref(),
    );

    DecodedOutcome::Ready(Box::new(ResolvedCandidate {
        accession: acc,
        entry_name: raw.entry_name,
        tax_id: raw.tax_id,
        coarse_tax: lineage_tax6.coarse_taxonomy(),
        lineage_tax6,
        seq,
        seq_hash64,
        u30_seq_id: u30_hit.map(|(sid, _)| sid),
        u30_cid,
        sprot_cid,
        loc10_mask: loc_sup.loc10_mask,
        mem_assoc4_mask: loc_sup.mem_assoc4_mask,
        source,
    }))
}

fn resolve_candidate_loc10_and_solenoid(
    acc: &str,
    seq_len: usize,
    in_sprot: bool,
    lineage_tax6: crate::types::LineageTax6,
    loc10_row: Option<&Loc10TsvRow>,
    raw_source: CandidateKind,
    solenoid_matcher: Option<&SolenoidPfamMatcher>,
) -> (Loc10Supervision, CandidateKind) {
    let loc_sup = loc10_row.map_or(Loc10Supervision::default(), |row| {
        row.evaluate_supervision(lineage_tax6)
    });
    let is_solenoid_or_long = || {
        seq_len >= HARD_NEG_LONG_CYTOSOLIC_MIN_LEN
            || solenoid_matcher.is_some_and(|m| m.has_solenoid_domain(acc))
    };
    let source = match raw_source {
        CandidateKind::Soluble {
            is_hard_negative_domain,
            is_hard_neg_solenoid,
        } => {
            let solenoid = is_hard_neg_solenoid || is_solenoid_or_long();
            CandidateKind::Soluble {
                is_hard_negative_domain: is_hard_negative_domain || solenoid,
                is_hard_neg_solenoid: solenoid,
            }
        }
        CandidateKind::Loc10Only => {
            let promote_solenoid = in_sprot
                && loc10_row.is_some_and(Loc10TsvRow::is_pure_cytosolic_nuclear)
                && is_solenoid_or_long();
            if promote_solenoid {
                CandidateKind::Soluble {
                    is_hard_negative_domain: true,
                    is_hard_neg_solenoid: true,
                }
            } else {
                CandidateKind::Loc10Only
            }
        }
        other => other,
    };
    (loc_sup, source)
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

fn apply_exact_quarantine_drops(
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

    let mut surviving_tsv = Vec::with_capacity(pre_quarantine_tsv.len());
    for cand in pre_quarantine_tsv {
        if let Some(reason) = quarantine.check_candidate(
            &cand.accession,
            cand.seq_hash64,
            cand.u30_cid,
            cand.sprot_cid,
        ) {
            skipped.skipped_quarantined += 1;
            record_quarantine_hit(&mut q_summary, reason);
            continue;
        }
        surviving_tsv.push(cand);
    }

    let mut surviving_p3d_beta = Vec::with_capacity(pre_quarantine_p3d.len());
    for meta in pre_quarantine_p3d {
        if let Some(reason) = quarantine.check_candidate(
            &meta.accession,
            meta.seq_hash64,
            meta.u30_cid,
            meta.sprot_cid,
        ) {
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

fn resolve_and_quarantine_exact_pools(
    sorting_rows: Vec<SortingTmCandidate>,
    soluble_rows: Vec<SolubleCandidate>,
    memprotmd_by_acc: HashMap<String, MemProtMdRecord>,
    loc10_by_acc: HashMap<String, Loc10TsvRow>,
    ctx: &mut ResolveQuarantineCtx<'_>,
) -> QuarantineStageOutputs {
    let (all_stems, tsv_covered_accs, raw_cands) = merge_dedup_raw_candidates(
        sorting_rows,
        soluble_rows,
        memprotmd_by_acc,
        loc10_by_acc,
        ctx.skipped,
    );
    let sprot_map = batch_resolve_vault_clusters(&ctx.vaults.sprot_reader, &all_stems);
    let u30_map = batch_resolve_vault_clusters(&ctx.vaults.u30_reader, &all_stems);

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

    let allow_p3d_beta =
        ctx.cfg.scan_p3d_beta_omp && ctx.cfg.silver_slab_policy == SilverSlabPolicy::EnabledLegacy;
    let (pre_quarantine_p3d, p3d_scan_stats, pre_dropped) = if allow_p3d_beta {
        let prep_ctx = P3dBetaPrepareCtx {
            p3d_reader: &ctx.vaults.p3d_reader,
            u30_reader: &ctx.vaults.u30_reader,
            sprot_reader: &ctx.vaults.sprot_reader,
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

    apply_exact_quarantine_drops(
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

#[derive(Default)]
struct V5SummaryAcc {
    topology_crf_count: usize,
    loc10_labeled_count: usize,
    mem_assoc4_labeled_count: usize,
    loc10_only_count: usize,
    partial_gold_sp_tm_count: usize,
    hard_negative_solenoid_count: usize,
    pdb_beta_omp_count: usize,
    loc10_acc: [ClassTierFoldAcc; loc10_bits::COUNT],
    mem_assoc4_acc: [ClassTierFoldAcc; mem_assoc4_bits::COUNT],
}

impl V5SummaryAcc {
    fn record(&mut self, prot: &AdmittedProtein, rec: &RawTopoRecord, fold: u8) {
        let f_idx = usize::from(fold).min(4);
        let flags = rec.v5_supervision_flags;
        let has_crf = prot.origin != AdmitOrigin::Loc10Only;
        if has_crf {
            self.topology_crf_count += 1;
        } else {
            self.loc10_only_count += 1;
        }
        if (flags & v5_supervision_flags::IS_PARTIAL_GOLD_SP_TM) != 0 {
            self.partial_gold_sp_tm_count += 1;
        }
        if (flags & v5_supervision_flags::IS_HARD_NEG_SOLENOID) != 0 {
            self.hard_negative_solenoid_count += 1;
        }
        if prot.origin == AdmitOrigin::PdbBetaOmp {
            self.pdb_beta_omp_count += 1;
        }
        if rec.loc10_mask != 0 {
            self.loc10_labeled_count += 1;
            let mut m = rec.loc10_mask & loc10_bits::VALID_MASK;
            while m != 0 {
                let bit = m.trailing_zeros() as usize;
                let slot = &mut self.loc10_acc[bit];
                slot.proteins += 1;
                slot.clusters.insert(prot.cluster_key);
                slot.per_fold_proteins[f_idx] += 1;
                slot.per_fold_clusters[f_idx].insert(prot.cluster_key);
                m &= m - 1;
            }
        }
        if rec.mem_assoc4_mask != 0 {
            self.mem_assoc4_labeled_count += 1;
            let mut m = rec.mem_assoc4_mask & mem_assoc4_bits::VALID_MASK;
            while m != 0 {
                let bit = m.trailing_zeros() as usize;
                let slot = &mut self.mem_assoc4_acc[bit];
                slot.proteins += 1;
                slot.clusters.insert(prot.cluster_key);
                slot.per_fold_proteins[f_idx] += 1;
                slot.per_fold_clusters[f_idx].insert(prot.cluster_key);
                m &= m - 1;
            }
        }
    }

    fn into_summary(self) -> CleanV5Summary {
        let mut loc10_counts = BTreeMap::new();
        for (bit, name) in loc10_bits::NAMES.iter().enumerate() {
            let acc = &self.loc10_acc[bit];
            if acc.proteins > 0 {
                loc10_counts.insert(
                    (*name).to_owned(),
                    ClassTierFoldCounts {
                        proteins: acc.proteins,
                        unique_clusters: acc.clusters.len(),
                        per_fold_proteins: acc.per_fold_proteins,
                        per_fold_clusters: std::array::from_fn(|f| acc.per_fold_clusters[f].len()),
                    },
                );
            }
        }
        let mut mem_assoc4_counts = BTreeMap::new();
        for (bit, name) in mem_assoc4_bits::NAMES.iter().enumerate() {
            let acc = &self.mem_assoc4_acc[bit];
            if acc.proteins > 0 {
                mem_assoc4_counts.insert(
                    (*name).to_owned(),
                    ClassTierFoldCounts {
                        proteins: acc.proteins,
                        unique_clusters: acc.clusters.len(),
                        per_fold_proteins: acc.per_fold_proteins,
                        per_fold_clusters: std::array::from_fn(|f| acc.per_fold_clusters[f].len()),
                    },
                );
            }
        }
        CleanV5Summary {
            topology_crf_count: self.topology_crf_count,
            loc10_labeled_count: self.loc10_labeled_count,
            mem_assoc4_labeled_count: self.mem_assoc4_labeled_count,
            loc10_only_count: self.loc10_only_count,
            partial_gold_sp_tm_count: self.partial_gold_sp_tm_count,
            hard_negative_solenoid_count: self.hard_negative_solenoid_count,
            pdb_beta_omp_count: self.pdb_beta_omp_count,
            loc10_counts,
            mem_assoc4_counts,
        }
    }
}

struct ShardStagingCtx<'a> {
    u30_reader: &'a VaultReader<LocalMmapStorage>,
    quarantine: &'a QuarantineIndex,
    cfg: &'a TopoExtractConfig<'a>,
    staging: &'a mut StagedShardSet,
    manifest: &'a mut TopoTrainManifest,
    coverage: &'a mut ModalityCoverageSummary,
    v4_prov: &'a mut CleanV4ProvenanceSummary,
    v5_acc: &'a mut V5SummaryAcc,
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
                    ctx.cfg.shard_format,
                )
            })
            .collect();

        for (local_i, item) in batch_items.into_iter().enumerate() {
            let prot = &admitted[batch_start + local_i];
            let fold = fold_ids[batch_start + local_i];
            record_coverage_and_counts(prot, &item, fold, ctx);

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
    shard_format: PvtshdFormatVersion,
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
    let col_flags_u8: Vec<u8> = (0..len)
        .map(|i| {
            let has_msa = msa.has_msa_col[i];
            let has_3d = prot.has_3d_col[i];
            if shard_format.packs_state_3di() {
                col_flags::pack_v3(has_msa, has_3d, prot.states_3di.get(i).copied())
            } else {
                let mut f = 0u8;
                if has_msa {
                    f |= col_flags::HAS_MSA_COL;
                }
                if has_3d {
                    f |= col_flags::HAS_3D_COL;
                }
                f
            }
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
        lineage_tax6: prot.lineage_tax6 as u8,
        loc10_mask: prot.loc10_mask,
        mem_assoc4_mask: prot.mem_assoc4_mask,
        v5_supervision_flags: prot.v5_supervision_flags,
        reserved_v4: [0u8; 4],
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

fn record_v4_provenance(
    prot: &AdmittedProtein,
    item: &ExtractedProteinItem,
    v4_prov: &mut CleanV4ProvenanceSummary,
) {
    if prot.label_tier == LabelSourceTier::SilverSlab3d {
        v4_prov.silver_slab_3d_count += 1;
    }
    if prot
        .meta_flags
        .has(AdmittedMetaFlags::UNANNOTATED_OR_250_SILVER)
    {
        v4_prov.unannotated_or_250_silver_count += 1;
    }
    if prot.label_tier == LabelSourceTier::GoldMemProtMd {
        v4_prov.memprotmd_admitted_count += 1;
    }
    if prot
        .meta_flags
        .has(AdmittedMetaFlags::MEMPROTMD_NAG_ORIENTED)
    {
        v4_prov.memprotmd_nag_oriented_count += 1;
    }
    if prot
        .meta_flags
        .has(AdmittedMetaFlags::HARD_NEGATIVE_GLOBULAR)
    {
        v4_prov.hard_negative_globular_count += 1;
    }
    v4_prov.state_3di_covered_residues += item
        .col_flags_u8
        .iter()
        .filter(|&&f| col_flags::unpack_state_3di_plus1(f) > 0)
        .count() as u64;
    *v4_prov
        .lineage_tax6_counts
        .entry(prot.lineage_tax6.as_str().to_owned())
        .or_insert(0) += 1;
}

fn record_coverage_and_counts(
    prot: &AdmittedProtein,
    item: &ExtractedProteinItem,
    fold: u8,
    ctx: &mut ShardStagingCtx<'_>,
) {
    let rec = &item.record;
    ctx.coverage.total_proteins += 1;
    ctx.coverage.total_residues += u64::from(rec.seq_len);
    ctx.all_clusters.insert(prot.cluster_key);
    record_v4_provenance(prot, item, ctx.v4_prov);
    ctx.v5_acc.record(prot, rec, fold);

    let f = rec.presence_flags;
    if (f & presence_flags::HAS_MSA_PROFILE) != 0 {
        ctx.coverage.with_msa_profile += 1;
    }
    if (f & presence_flags::HAS_3D_FEATURES) != 0 {
        ctx.coverage.with_afdb_3d_features += 1;
        match prot.afdb_slab_class {
            MembraneSlabClass::AlphaTm => ctx.coverage.afdb_slab_alpha_features += 1,
            MembraneSlabClass::BetaOmp => ctx.coverage.afdb_slab_beta_features += 1,
            MembraneSlabClass::Soluble => {}
        }
    }
    match prot.origin {
        AdmitOrigin::DirectP3dBetaOmp => ctx.coverage.p3d_direct_beta_omp_admitted += 1,
        AdmitOrigin::RescuedNoFtTmBetaOmp => ctx.coverage.beta_omp_rescued_from_no_ft_tm += 1,
        AdmitOrigin::SwissProtTsv
        | AdmitOrigin::MemProtMd
        | AdmitOrigin::Loc10Only
        | AdmitOrigin::PartialGoldSpTm
        | AdmitOrigin::PdbBetaOmp => {}
    }
    if (f & presence_flags::HAS_GOLD269_CLEAVAGE) != 0 {
        ctx.coverage.gold269_cleavage += 1;
    }
    if (f & presence_flags::HAS_ALPHA_TM) != 0 && (f & presence_flags::HAS_SEC_SPI) != 0 {
        ctx.coverage.dual_sp_alpha_tm += 1;
    }
    if (f & presence_flags::HAS_BETA_OMP) != 0 && (f & presence_flags::HAS_SEC_SPI) != 0 {
        ctx.coverage.dual_sp_beta_omp += 1;
    }
    if (f & presence_flags::HAS_ALPHA_TM) != 0
        && (f & (presence_flags::HAS_MTP | presence_flags::HAS_CTP)) != 0
    {
        ctx.coverage.dual_transit_alpha_tm += 1;
    }
    if (f & (presence_flags::HAS_ALPHA_TM | presence_flags::HAS_BETA_OMP)) != 0 {
        if (f & presence_flags::HAS_ORIENTED_TOPO_DOM) != 0 {
            ctx.coverage.oriented_topo_dom += 1;
        } else {
            ctx.coverage.unoriented_tm += 1;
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
            ctx.coverage.exact_cleavage += 1;
        } else {
            ctx.coverage.unknown_cleavage += 1;
        }
    }
    if prot.meta_flags.has(AdmittedMetaFlags::ADJACENT_TM_JUNCTION) {
        ctx.coverage.adjacent_tm_junction_proteins += 1;
    }
    if (f & presence_flags::HAS_INTRAMEM) != 0 {
        ctx.coverage.intramem_proteins += 1;
    }
    if prot
        .meta_flags
        .has(AdmittedMetaFlags::N_TERM_SORTING_MARGINALIZED)
    {
        ctx.coverage.n_term_sorting_marginalized += 1;
    }

    if prot.origin != AdmitOrigin::Loc10Only {
        let entry = ctx
            .ctf_acc
            .entry((prot.primary_class, prot.label_tier))
            .or_default();
        entry.proteins += 1;
        entry.clusters.insert(prot.cluster_key);
        let f_idx = usize::from(fold).min(4);
        entry.per_fold_proteins[f_idx] += 1;
        entry.per_fold_clusters[f_idx].insert(prot.cluster_key);
    }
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
