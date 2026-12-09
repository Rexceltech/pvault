//! Dual-mode `ProteinGym`-compatible zero-shot DMS & Clinical variant scoring engine
//! (`pvault_query::dms_scoring`).
//!
//! Supports two complementary evaluation modes sharing the exact same internal epistasis,
//! `ProteinMPNN` 3D inverse-folding, and `Indel3dContext` physics kernels:
//! - **Standalone (`--mode standalone`)**: consumes pre-built `.a2m`/`.a3m` alignments and
//!   optional standalone `.pdb`/`.cif` structures for apples-to-apples benchmark parity (strictly
//!   forbids `.p3d` vaults and `State3Di` structural MSA augmentation).
//! - **Vault (`--mode vault`)**: retrieves homologs and optional 3D structures live from `.pvault`
//!   + `.p3d` vaults with zero pre-built MSAs or `.pdb` files for end-to-end production assessment.

pub mod a2m;
pub mod backbone;
pub mod scorers;
pub mod vep;
pub mod vep_features;

use a2m::{A2mColumnWindow, parse_a2m_file_with_summary, stream_a2m_file_into_gemme_stats};
#[cfg(test)]
use a2m::{parse_a2m_reader, parse_a2m_reader_with_summary, stream_a2m_reader_into_gemme_stats};
pub use backbone::{
    IndelBackboneCoveragePolicy, PdbSourcePolicy, ResolvedBackbone, ResolvedIndel3dBundle,
    WtMpnnDdgContext, build_indel_3d_bundle_from_backbone, compute_wt_mpnn_context_from_backbone,
};
use backbone::{
    build_3d_contacts_from_backbone, load_standalone_pdb_backbone,
    resolved_backbone_with_oligomer_context,
};
pub use scorers::{
    INDEL_STREAM_WINDOW_SIZE, MutantSpecError, MutantSpecWtPolicy, build_giant_indel_windows,
    parse_csv_line, parse_mutant_spec, parse_mutant_spec_with_policy, seq_str_to_residues,
    sum_mpnn_ddg_bits_slices,
};
use scorers::{
    SubstitutionEngine, SubstitutionVariantScore, score_indel_sequences, slice_variant_to_window,
    write_score_csv_row,
};

use crate::p3d_join::P3dJoinIndex;
use crate::reader::epistasis_pool::{
    ExcisedHostSearchPolicy, POOLED_EPISTASIS_DOMAIN_FALLBACK_MIN_PCT_ID,
    POOLED_EPISTASIS_EXCISED_PASS1B_NEFF_FLOOR, POOLED_EPISTASIS_MAX_QUERY_LEN,
    POOLED_EPISTASIS_SHALLOW_NEFF_THRESHOLD, PooledEpistasisParams, StagedSequencePool,
    admits_domain_fallback_hit, build_epistasis_table_from_external_flat_msa_with_gemme_stream,
    build_epistasis_table_from_external_flat_msa_with_scope,
    build_subfamily_weighted_cluster_epistasis_table, excised_domain_host_bounds,
    stage_pooled_sequence_msa_with_env_vaults,
};
use crate::reader::p3d_backbone::{BackboneResolvePolicy, resolve_p3d_backbone_with_policy};
use crate::reader::structural_msa_aug::{
    Query3dEvidenceSource, Query3dStructureEvidence, StructuralMsaAugConfig, StructuralMsaAugInput,
};
use crate::reader::{
    CladeConservationProfile, HoistedTableBuildSpec, HomologSearchParams, PooledEpistasisResult,
    VaultConservationExt, VaultEpistasisExt, VaultSearchExt,
};
use crate::service::{
    FitnessMpnnRoutingWeights, MappedPvvepModel, MpnnModelSet, MpnnRuntimeStatus,
};
use pvault_3d::mpnn::MAX_MPNN_RESIDUES;
use pvault_core::epistasis::{
    ApcMiInitMode, GemmeDistanceScope, HoistedClusterEpistasisTable, MAX_CONSTRUCT_SEQ_LEN,
    MAX_GEMME_STREAMING_ROWS, MpnnEnsembleScale, MpnnScaleInput, PottsColumnScope,
    PottsSolvePolicy,
};
use pvault_core::types::{ClusterId, Residue};
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::backend::LocalP3dMmapStorage;
use pvault_storage::p3d::reader::StructureVaultReader;
use pvault_storage::reader::VaultReader;
use rayon::prelude::*;
use serde::Serialize;
use std::borrow::Cow;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

/// Closed 2-variant benchmark execution mode.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum DmsScoringMode {
    /// Apples-to-apples external `.a2m` MSA + optional standalone `.pdb`/`.cif` (forbids `.p3d`).
    Standalone = 1,
    /// End-to-end live `.pvault` + optional `.p3d` retrieval (forbids `--pdb-dir`).
    Vault = 2,
}

const _: () = assert!(core::mem::size_of::<Option<DmsScoringMode>>() == 1);

/// Closed 4-variant zero-shot benchmark track discriminator.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum DmsTrackKind {
    DmsSubstitutions = 1,
    DmsIndels = 2,
    ClinicalSubstitutions = 3,
    ClinicalIndels = 4,
}

const _: () = assert!(core::mem::size_of::<Option<DmsTrackKind>>() == 1);

impl DmsTrackKind {
    #[inline]
    #[must_use]
    pub const fn is_indel(self) -> bool {
        matches!(self, Self::DmsIndels | Self::ClinicalIndels)
    }

    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DmsSubstitutions => "dms-subs",
            Self::DmsIndels => "dms-indels",
            Self::ClinicalSubstitutions => "clinical-subs",
            Self::ClinicalIndels => "clinical-indels",
        }
    }
}

/// Closed 2-variant indel scoring mode for [`DmsScoringBackend::NeuralPvvep`]
/// (`INV-VEP-INDEL-HYBRID-1`).
///
/// Placed exclusively inside [`DmsScoringBackend::NeuralPvvep`] so `LegacyGemmeMpnn + Hybrid` is
/// unrepresentable at compile time.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum VepIndelScoringMode {
    /// Pure `PVVEP01` Potts Hamiltonian (`score_indel_edit`) with zero analytical indel terms.
    PurePotts = 1,
    /// Hybrid fusion of `PVVEP01` Potts Hamiltonian (nats) + canonical Durbin Profile-HMM
    /// & 3D structural indel physics (`indel_3d`, converted from bits via `LN_2`).
    /// Locked as default after clearing the `>= +0.02` AUROC evidence gate on the strictly
    /// `<30%`-ID disjoint `ClinVar` indels dev panel (`+0.067..+0.073` AUROC Dual/MSA-only,
    /// `+0.045..+0.053` AUROC 3D-only).
    #[default]
    Hybrid = 2,
}

const _: () = assert!(core::mem::size_of::<Option<VepIndelScoringMode>>() == 1);

impl VepIndelScoringMode {
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PurePotts => "pure-potts",
            Self::Hybrid => "hybrid",
        }
    }

    /// Resolves an optional explicit `--vep-indel-mode` override against the model's wire-configured
    /// default (`MappedPvvepModel::default_indel_mode`):
    /// - `Some(mode)` respects the explicit caller override on both `PVVEP01` and `PVVEP05`.
    /// - `None` delegates to `model_default` (`Hybrid` on `PVVEP01`, or the `PVVEP05` header's
    ///   `default_indel_mode`, which defaults to `Hybrid` / `HybridS2`).
    #[inline]
    #[must_use]
    pub const fn resolve_for_model(explicit: Option<Self>, model_default: Self) -> Self {
        match explicit {
            Some(mode) => mode,
            None => model_default,
        }
    }
}

/// Closed 3-variant modality policy for [`DmsScoringBackend::NeuralPvvep`]
/// (`1 byte`, non-zero niche).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum VepModalityPolicy {
    /// Automatic modality routing based on available 3D/MSA inputs and model towers.
    #[default]
    Auto = 1,
    /// Force `MSA_ONLY` regime (`EvoTowerV4` only on `PVVEP05`); skips all 3D structure sources.
    ForceMsaOnly = 2,
    /// Force `STRUCT_3D_ONLY` regime (`Struct3dTowerV3` only on `PVVEP05`); skips all MSA sources.
    Force3dOnly = 3,
}

const _: () = assert!(core::mem::size_of::<Option<VepModalityPolicy>>() == 1);

impl VepModalityPolicy {
    #[inline]
    #[must_use]
    pub const fn is_force_msa_only(self) -> bool {
        matches!(self, Self::ForceMsaOnly)
    }

    #[inline]
    #[must_use]
    pub const fn is_force_3d_only(self) -> bool {
        matches!(self, Self::Force3dOnly)
    }
}

/// Closed 2-variant DMS/Clinical scoring backend selector (`INV-VEP-RUST-MODALITY-1`).
///
/// Defaults to [`Self::LegacyGemmeMpnn`] so all callers omitting `--vep-model` execute the
/// untouched legacy GEMME + 4× MPNN pipeline.
#[derive(Clone, Debug, Default)]
pub enum DmsScoringBackend {
    /// Legacy GEMME + 4× `ProteinMPNN` / `SolubleMPNN` / `MembraneMPNN` pipeline (default).
    #[default]
    LegacyGemmeMpnn,
    /// Pure-Rust zero-copy `PVVEP01` / `PVVEP05` multimodal neural Potts + native indel engine.
    NeuralPvvep {
        model: Arc<MappedPvvepModel>,
        /// Modality policy (`Auto`, `ForceMsaOnly`, or `Force3dOnly`).
        modality: VepModalityPolicy,
        /// Optional indel scoring mode override (`None` delegates to `model.default_indel_mode()`).
        indel_mode: Option<VepIndelScoringMode>,
    },
}

/// Vault and model weight handles shared read-only across Rayon worker threads.
#[derive(Default)]
pub struct DmsVaultBundle {
    pub primary_vault: Option<Arc<VaultReader<LocalMmapStorage>>>,
    pub fallback_vault: Option<Arc<VaultReader<LocalMmapStorage>>>,
    pub pfam_vault: Option<Arc<VaultReader<LocalMmapStorage>>>,
    pub env_vault: Option<Arc<VaultReader<LocalMmapStorage>>>,
    pub primary_p3d_join: Option<Arc<P3dJoinIndex>>,
    pub fallback_p3d_join: Option<Arc<P3dJoinIndex>>,
    pub pfam_p3d_join: Option<Arc<P3dJoinIndex>>,
    pub p3d: Option<Arc<StructureVaultReader<LocalP3dMmapStorage>>>,
    pub mpnn_models: Option<Arc<MpnnModelSet>>,
    pub mpnn_status: MpnnRuntimeStatus,
    pub backend: DmsScoringBackend,
}

/// Configuration for [`run_dms_scoring_benchmark`].
#[derive(Clone, Debug)]
pub struct DmsScoreConfig {
    pub mode: DmsScoringMode,
    pub track: DmsTrackKind,
    pub reference_csv: PathBuf,
    pub assays_dir: PathBuf,
    pub out_dir: PathBuf,
    pub msa_dir: Option<PathBuf>,
    pub pdb_dir: Option<PathBuf>,
    pub pdb_source: PdbSourcePolicy,
    pub score_column: String,
    pub limit: Option<usize>,
    pub dms_id_filter: Option<String>,
}

/// Per-assay execution diagnostics emitted in [`DmsScoringSummary`].
#[derive(Clone, Debug, Serialize)]
pub struct AssayScoringDiag {
    pub dms_id: String,
    pub variants_written: usize,
    pub used_msa: bool,
    pub used_3d_contacts: bool,
    pub used_mpnn_or_indel_3d: bool,
    pub fallback_variants: usize,
    pub effective_neff: f32,
}

/// Aggregate summary returned by [`run_dms_scoring_benchmark`].
#[derive(Clone, Debug, Serialize)]
pub struct DmsScoringSummary {
    pub mode: String,
    pub track: String,
    pub mpnn_status: MpnnRuntimeStatus,
    pub assays_total: usize,
    pub assays_scored: usize,
    pub assays_missing_csv: usize,
    pub assays_with_msa: usize,
    pub assays_with_3d: usize,
    pub total_variants_written: usize,
    pub total_fallback_variants: usize,
    pub elapsed_secs: f64,
}

/// Parsed manifest row from a `ProteinGym` reference CSV.
#[derive(Clone, Debug)]
struct ManifestEntry {
    dms_id: String,
    dms_filename: String,
    target_seq: String,
    uniprot_id: Option<String>,
    msa_filename: Option<String>,
    msa_start_1based: Option<usize>,
    msa_end_1based: Option<usize>,
    pdb_file: Option<String>,
    mutated_seq_col_override: Option<String>,
}

fn parse_optional_usize_field(raw: Option<&str>) -> Option<usize> {
    let trimmed = raw?.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Ok(v) = trimmed.parse::<usize>() {
        return Some(v);
    }
    let f = trimmed.parse::<f64>().ok()?;
    if f.is_finite() && (0.0..=1e9).contains(&f) {
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "Bounded non-negative coordinate <= 1e9 fits in usize"
        )]
        return Some(f.round() as usize);
    }
    None
}

fn parse_manifest_csv(path: &Path) -> anyhow::Result<Vec<ManifestEntry>> {
    let text = fs::read_to_string(path)?;
    let mut lines = text.lines();
    let header_line = lines
        .next()
        .ok_or_else(|| anyhow::anyhow!("Reference CSV '{}' is empty", path.display()))?;
    let cols = parse_csv_line(header_line);
    let idx = |name: &str| cols.iter().position(|c| c.trim() == name);
    let i_id = idx("DMS_id")
        .ok_or_else(|| anyhow::anyhow!("Missing DMS_id column in '{}'", path.display()))?;
    let i_file = idx("DMS_filename")
        .ok_or_else(|| anyhow::anyhow!("Missing DMS_filename column in '{}'", path.display()))?;
    let i_seq = idx("target_seq")
        .ok_or_else(|| anyhow::anyhow!("Missing target_seq column in '{}'", path.display()))?;
    let i_uniprot = idx("UniProt_ID");
    let i_msa = idx("MSA_filename");
    let i_msa_start = idx("MSA_start");
    let i_msa_end = idx("MSA_end");
    let i_pdb = idx("pdb_file");
    let i_mut_col = idx("mutated_sequence_column");

    let mut entries = Vec::new();
    for line in lines {
        if line.trim().is_empty() {
            continue;
        }
        let f = parse_csv_line(line);
        let get_nonempty = |opt_i: Option<usize>| {
            opt_i
                .and_then(|i| f.get(i))
                .map(|s| s.trim())
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
        };
        let (Some(dms_id), Some(dms_filename), Some(target_seq)) = (
            get_nonempty(Some(i_id)),
            get_nonempty(Some(i_file)),
            get_nonempty(Some(i_seq)),
        ) else {
            continue;
        };
        entries.push(ManifestEntry {
            dms_id,
            dms_filename,
            target_seq,
            uniprot_id: get_nonempty(i_uniprot),
            msa_filename: get_nonempty(i_msa),
            msa_start_1based: parse_optional_usize_field(
                i_msa_start.and_then(|i| f.get(i)).map(String::as_str),
            ),
            msa_end_1based: parse_optional_usize_field(
                i_msa_end.and_then(|i| f.get(i)).map(String::as_str),
            ),
            pdb_file: get_nonempty(i_pdb),
            mutated_seq_col_override: get_nonempty(i_mut_col),
        });
    }
    Ok(entries)
}

fn resolve_existing_file(dir: &Path, filename: &str) -> Option<PathBuf> {
    let direct = dir.join(filename);
    if direct.is_file() {
        return Some(direct);
    }
    let gz = dir.join(format!("{filename}.gz"));
    if gz.is_file() {
        return Some(gz);
    }
    None
}

/// Searches `pfam` (`VaultEntityKind::DomainSlice`) for the best `admits_domain_fallback_hit`
/// cluster matching `wt`, falling back to excised-domain host bounds on short queries (`<= 128 aa`).
#[must_use]
pub fn search_best_pfam_fallback_cluster(
    pfam: &VaultReader<LocalMmapStorage>,
    wt: &[Residue],
) -> Option<ClusterId> {
    let best_std = pfam
        .search_homologous_clusters(wt, POOLED_EPISTASIS_DOMAIN_FALLBACK_MIN_PCT_ID, None)
        .into_iter()
        .filter(admits_domain_fallback_hit)
        .max_by_key(|h| h.alignment_score);
    if let Some(hit) = best_std {
        return Some(hit.cluster_id);
    }
    let host_bounds = excised_domain_host_bounds(wt.len())?;
    let params = HomologSearchParams {
        min_pct_id: POOLED_EPISTASIS_DOMAIN_FALLBACK_MIN_PCT_ID,
        centroid_len_policy: crate::reader::CentroidLengthPolicy::ExplicitBounds {
            min_len: host_bounds.min_len,
            max_len: host_bounds.max_len,
        },
        ..HomologSearchParams::default()
    };
    pfam.search_homologous_clusters_with_params(wt, &params)
        .into_iter()
        .filter(admits_domain_fallback_hit)
        .max_by_key(|h| h.alignment_score)
        .map(|h| h.cluster_id)
}

/// Returns `Some(cluster_id)` iff `pfam` (`VaultEntityKind::DomainSlice`) contains a high-identity
/// curated full-domain family covering an excised query (`cov_target >= 80%`, `cov_query >= 70%`,
/// `pct_id_aligned >= 40%`). Used strictly on shallow short domains (`<= 128 aa`) so curated
/// Pfam domain alignments (with exact domain boundaries) take precedence over widening `uniref30`
/// into multi-domain hosts with conserved inter-domain linkers.
#[must_use]
pub fn search_curated_pfam_domain_cluster(
    pfam: &VaultReader<LocalMmapStorage>,
    wt: &[Residue],
) -> Option<ClusterId> {
    let _host_bounds = excised_domain_host_bounds(wt.len())?;
    pfam.search_homologous_clusters(wt, 40, None)
        .into_iter()
        .filter(|h| {
            admits_domain_fallback_hit(h)
                && h.cov_target >= 80
                && h.cov_query >= 70
                && h.pct_id_aligned >= 40
        })
        .max_by_key(|h| h.alignment_score)
        .map(|h| h.cluster_id)
}

/// Borrowed vault readers supplying the canonical multi-stage epistasis waterfall
/// (`primary -> fallback -> env -> pfam`). Zero `Arc` cloning across both `DmsVaultBundle` and
/// external oracle evaluators.
#[derive(Copy, Clone)]
pub struct VaultEpistasisSources<'a> {
    pub primary: Option<(&'static str, &'a VaultReader<LocalMmapStorage>)>,
    pub fallback: Option<(&'static str, &'a VaultReader<LocalMmapStorage>)>,
    pub pfam: Option<&'a VaultReader<LocalMmapStorage>>,
    pub env: Option<&'a VaultReader<LocalMmapStorage>>,
}

impl<'a> VaultEpistasisSources<'a> {
    #[inline]
    #[must_use]
    pub(super) fn from_bundle(vaults: &'a DmsVaultBundle) -> Self {
        Self {
            primary: vaults.primary_vault.as_deref().map(|v| ("primary", v)),
            fallback: vaults.fallback_vault.as_deref().map(|v| ("fallback", v)),
            pfam: vaults.pfam_vault.as_deref(),
            env: vaults.env_vault.as_deref(),
        }
    }
}

/// Selected primary vault reader and best homologous cluster for an input sequence.
#[derive(Copy, Clone)]
pub struct SelectedVaultCluster<'a> {
    pub vault_name: &'static str,
    pub vault: &'a VaultReader<LocalMmapStorage>,
    pub cluster_id: ClusterId,
}

/// Hoisted MSA epistasis table with pooling and `pfam_a` fallback provenance.
pub struct ResolvedVaultEpistasis {
    pub vault_name: &'static str,
    pub cluster_seqs: u32,
    pub primary_neff: f32,
    pub effective_neff: f32,
    pub pooled_clusters: usize,
    pub table: HoistedClusterEpistasisTable,
}

/// Resolution policy controlling optional `pfam_a` fallback and `RM-161` 3Di augmentation.
#[derive(Copy, Clone)]
pub struct VaultEpistasisResolvePolicy<'a> {
    pub allow_pfam_fallback: bool,
    pub struct_aug: Option<&'a StructuralMsaAugInput<'a, LocalP3dMmapStorage>>,
}

/// Selects the highest-scoring homologous cluster across `sources.{primary, fallback}`, skipping
/// premature `primary -> fallback` drop on short excised domains (`<= 128 aa`) when native `2*L`
/// bounds omit multi-domain hosts (`INV-POOL-EXCISED-DOMAIN-CONTAINMENT-1`).
#[must_use]
pub fn select_primary_vault_cluster<'a>(
    sources: VaultEpistasisSources<'a>,
    wt: &[Residue],
) -> Option<SelectedVaultCluster<'a>> {
    let is_excised_query = excised_domain_host_bounds(wt.len()).is_some();
    for (idx, named_opt) in [sources.primary, sources.fallback].into_iter().enumerate() {
        let Some((vault_name, vault)) = named_opt else {
            continue;
        };
        let hits = vault.search_homologous_clusters(wt, 30, None);
        if let Some(best) = hits.into_iter().max_by_key(|h| h.alignment_score) {
            return Some(SelectedVaultCluster {
                vault_name,
                vault,
                cluster_id: best.cluster_id,
            });
        }
        // On short excised domains (`<= 128 aa`), do not prematurely fall back from primary
        // `uniref30` to tiny `sprot2503` when default `2*L` bounds skip multi-domain hosts.
        if idx == 0 && is_excised_query {
            break;
        }
    }
    None
}

#[must_use]
pub fn build_unpooled_skip_potts_table(
    vault: &VaultReader<LocalMmapStorage>,
    cid: ClusterId,
    primary_clade: &CladeConservationProfile,
) -> Option<HoistedClusterEpistasisTable> {
    vault
        .build_hoisted_epistasis_table_with_potts_policy(
            HoistedTableBuildSpec {
                cluster_id: cid,
                clade_profile: primary_clade,
                filtered_seqs: None,
                pinned_seq_id: None,
                epistasis_report: None,
                max_active_cols: 32,
                top_k: 16,
                apc_init: ApcMiInitMode::ComputeIfDeep,
            },
            PottsColumnScope::FullOccupancyFiltered,
            PottsSolvePolicy::Skip,
        )
        .ok()
}

fn build_structural_aug_input<'a>(
    p3d: &'a StructureVaultReader<LocalP3dMmapStorage>,
    bb: &'a ResolvedBackbone,
) -> StructuralMsaAugInput<'a, LocalP3dMmapStorage> {
    StructuralMsaAugInput {
        p3d,
        query_3d: Query3dEvidenceSource::Precomputed(Query3dStructureEvidence {
            residues: Cow::Borrowed(&bb.residues),
            atoms0: Cow::Borrowed(&bb.atoms0),
            gap_runs: Cow::Borrowed(&bb.gap_runs),
            quality_q: Cow::Borrowed(&bb.quality_q),
            is_experimental: bb.is_experimental,
            precomputed_3di: None,
        }),
        config: StructuralMsaAugConfig::default(),
    }
}

fn pooled_to_resolved_epistasis(
    vault_name: &'static str,
    primary_neff: f32,
    pooled: PooledEpistasisResult,
) -> ResolvedVaultEpistasis {
    ResolvedVaultEpistasis {
        vault_name,
        cluster_seqs: u32::try_from(pooled.pooled_raw_seqs).unwrap_or(u32::MAX),
        primary_neff,
        effective_neff: pooled.clade_profile.neff,
        pooled_clusters: pooled.pooled_cluster_count,
        table: pooled.hoisted,
    }
}

fn unpooled_vault_epistasis(
    selected: SelectedVaultCluster<'_>,
    primary_clade: &CladeConservationProfile,
) -> Option<ResolvedVaultEpistasis> {
    let table =
        build_unpooled_skip_potts_table(selected.vault, selected.cluster_id, primary_clade)?;
    Some(ResolvedVaultEpistasis {
        vault_name: selected.vault_name,
        cluster_seqs: primary_clade.total_cluster_seqs,
        primary_neff: primary_clade.neff,
        effective_neff: primary_clade.neff,
        pooled_clusters: 1,
        table,
    })
}

fn try_pfam_fallback_epistasis(
    pfam_opt: Option<&VaultReader<LocalMmapStorage>>,
    wt: &[Residue],
    primary_neff: f32,
    curated_pfam_cid: Option<ClusterId>,
    current_neff: f32,
) -> Option<ResolvedVaultEpistasis> {
    if current_neff >= POOLED_EPISTASIS_EXCISED_PASS1B_NEFF_FLOOR {
        return None;
    }
    let pfam = pfam_opt?;
    let best_pfam_cid = curated_pfam_cid.or_else(|| search_best_pfam_fallback_cluster(pfam, wt))?;
    let pfam_res = build_subfamily_weighted_cluster_epistasis_table(
        pfam,
        wt,
        best_pfam_cid,
        &PooledEpistasisParams {
            potts_policy: PottsSolvePolicy::Skip,
            ..PooledEpistasisParams::default()
        },
    )
    .ok()??;
    (pfam_res.clade_profile.neff > current_neff).then_some(ResolvedVaultEpistasis {
        vault_name: "pfam_a_fallback",
        cluster_seqs: pfam_res.clade_profile.total_cluster_seqs,
        primary_neff,
        effective_neff: pfam_res.clade_profile.neff,
        pooled_clusters: pfam_res.pooled_cluster_count,
        table: pfam_res.hoisted,
    })
}

fn stage_unmatched_sources_sequence_pool<'a>(
    sources: VaultEpistasisSources<'a>,
    env_slice: &[&VaultReader<LocalMmapStorage>],
    wt: &'a [Residue],
    params: &'a PooledEpistasisParams<'a>,
) -> Option<(&'static str, StagedSequencePool<'a>)> {
    let mut empty_fallback: Option<(&'static str, StagedSequencePool<'a>)> = None;
    for (vault_name, vault) in [sources.primary, sources.fallback].into_iter().flatten() {
        if let Some(staged) =
            stage_pooled_sequence_msa_with_env_vaults(vault, env_slice, wt, params)
        {
            if staged.pooled_cluster_count() > 0 {
                return Some((vault_name, staged));
            }
            if empty_fallback.is_none() {
                empty_fallback = Some((vault_name, staged));
            }
        }
    }
    empty_fallback
}

pub(super) fn stage_vault_sequence_pool<'a>(
    sources: VaultEpistasisSources<'a>,
    env_slice: &[&VaultReader<LocalMmapStorage>],
    wt: &'a [Residue],
    selected: Option<SelectedVaultCluster<'a>>,
    params: &'a PooledEpistasisParams<'a>,
) -> Option<(&'static str, StagedSequencePool<'a>)> {
    match selected {
        Some(sel) => stage_pooled_sequence_msa_with_env_vaults(sel.vault, env_slice, wt, params)
            .map(|staged| (sel.vault_name, staged)),
        None => stage_unmatched_sources_sequence_pool(sources, env_slice, wt, params),
    }
}

fn finalize_vault_epistasis_waterfall(
    staged: Option<(&'static str, StagedSequencePool<'_>)>,
    pfam_winner: Option<ResolvedVaultEpistasis>,
    seq_neff: f32,
    primary: Option<(SelectedVaultCluster<'_>, &CladeConservationProfile)>,
    struct_aug: Option<&StructuralMsaAugInput<'_, LocalP3dMmapStorage>>,
) -> Option<ResolvedVaultEpistasis> {
    if pfam_winner.is_some() && seq_neff >= POOLED_EPISTASIS_SHALLOW_NEFF_THRESHOLD {
        return pfam_winner;
    }
    let finalized = staged.and_then(|(vname, s)| {
        s.finalize_with_optional_3di(struct_aug)
            .ok()
            .flatten()
            .map(|pooled| (vname, pooled))
    });
    let primary_neff = primary.map_or(0.0, |(_, c)| c.neff);
    if let Some(pfam_bundle) = pfam_winner {
        return match finalized {
            Some((vname, pooled)) if pooled.clade_profile.neff > pfam_bundle.effective_neff => {
                Some(pooled_to_resolved_epistasis(vname, primary_neff, pooled))
            }
            _ => Some(pfam_bundle),
        };
    }
    if let Some((vname, pooled)) = finalized
        && (primary.is_none() || pooled.clade_profile.neff > primary_neff)
    {
        return Some(pooled_to_resolved_epistasis(vname, primary_neff, pooled));
    }
    primary.and_then(|(sel, clade)| unpooled_vault_epistasis(sel, clade))
}

fn resolve_vault_epistasis_waterfall(
    sources: VaultEpistasisSources<'_>,
    wt: &[Residue],
    primary: Option<(SelectedVaultCluster<'_>, &CladeConservationProfile)>,
    policy: VaultEpistasisResolvePolicy<'_>,
) -> Option<ResolvedVaultEpistasis> {
    let env_arr: [&VaultReader<LocalMmapStorage>; 1];
    let env_slice: &[&VaultReader<LocalMmapStorage>] = match sources.env {
        Some(env) => {
            env_arr = [env];
            &env_arr
        }
        None => &[],
    };
    let curated_pfam_cid = policy
        .allow_pfam_fallback
        .then(|| {
            sources
                .pfam
                .and_then(|pfam| search_curated_pfam_domain_cluster(pfam, wt))
        })
        .flatten();
    let excised_host_policy = if curated_pfam_cid.is_some() {
        ExcisedHostSearchPolicy::NativeLengthBoundsOnly
    } else {
        ExcisedHostSearchPolicy::ExpandIfShallow
    };
    let selected = primary.map(|(s, _)| s);
    let primary_neff = primary.map_or(0.0, |(_, c)| c.neff);
    let base_params = PooledEpistasisParams {
        primary_cluster_id: selected.map(|s| s.cluster_id),
        potts_policy: PottsSolvePolicy::Skip,
        excised_host_policy,
        ..PooledEpistasisParams::default()
    };
    let exp_params = PooledEpistasisParams {
        primary_cluster_id: base_params.primary_cluster_id,
        potts_policy: PottsSolvePolicy::Skip,
        excised_host_policy: ExcisedHostSearchPolicy::ExpandIfShallow,
        ..PooledEpistasisParams::default()
    };

    let mut staged = stage_vault_sequence_pool(sources, env_slice, wt, selected, &base_params);

    // Strict sequence-before-structure ordering (`INV-3DI-STRUCTURAL-MSA-AUG-1`):
    // exhaust `pfam_a` and conditional excised-host expansion BEFORE invoking `RM-161` 3Di.
    let mut seq_neff = staged
        .as_ref()
        .map_or(primary_neff, |(_, s)| s.seq_neff().max(primary_neff));
    let mut pfam_winner = policy
        .allow_pfam_fallback
        .then(|| {
            try_pfam_fallback_epistasis(sources.pfam, wt, primary_neff, curated_pfam_cid, seq_neff)
        })
        .flatten();
    if let Some(ref b) = pfam_winner {
        seq_neff = b.effective_neff;
    }

    if curated_pfam_cid.is_some()
        && seq_neff < POOLED_EPISTASIS_EXCISED_PASS1B_NEFF_FLOOR
        && let Some((vname, staged_exp)) =
            stage_vault_sequence_pool(sources, env_slice, wt, selected, &exp_params)
        && staged_exp.seq_neff() > seq_neff
    {
        seq_neff = staged_exp.seq_neff();
        pfam_winner = None;
        staged = Some((vname, staged_exp));
    }

    finalize_vault_epistasis_waterfall(staged, pfam_winner, seq_neff, primary, policy.struct_aug)
}

/// Builds the hoisted MSA epistasis table for an explicitly selected primary cluster, applying
/// multi-cluster pooling (`primary_neff < 30.0`), optional `pfam_a` fallback (`< 15.0`),
/// conditional Pass-1b excised-host expansion, and conditional `RM-161` `State3Di` structural-MSA
/// augmentation (`< 30.0`) (`INV-POOL-EXCISED-DOMAIN-CONTAINMENT-1`, `INV-3DI-STRUCTURAL-MSA-AUG-1`).
#[must_use]
pub fn resolve_vault_epistasis_for_cluster(
    sources: VaultEpistasisSources<'_>,
    wt: &[Residue],
    selected: SelectedVaultCluster<'_>,
    policy: VaultEpistasisResolvePolicy<'_>,
) -> Option<ResolvedVaultEpistasis> {
    let primary_clade = selected
        .vault
        .compute_filtered_column_profile(selected.cluster_id, None)
        .ok()?;
    if primary_clade.neff >= POOLED_EPISTASIS_SHALLOW_NEFF_THRESHOLD {
        return unpooled_vault_epistasis(selected, &primary_clade);
    }
    resolve_vault_epistasis_waterfall(sources, wt, Some((selected, &primary_clade)), policy)
}

/// Canonical sequence-to-epistasis SSOT entry point shared across `dms_scoring` and scientific
/// oracles: selects the primary cluster (if matched) or routes unmatched short excised domains /
/// zero-sequence orphans through Pass-1b excised-domain containment, `pfam_a` fallback, and
/// conditional `RM-161` `State3Di` augmentation.
#[must_use]
pub fn resolve_vault_epistasis(
    sources: VaultEpistasisSources<'_>,
    wt: &[Residue],
    policy: VaultEpistasisResolvePolicy<'_>,
) -> Option<ResolvedVaultEpistasis> {
    if wt.is_empty() || wt.len() > POOLED_EPISTASIS_MAX_QUERY_LEN {
        return None;
    }
    if let Some(selected) = select_primary_vault_cluster(sources, wt) {
        return resolve_vault_epistasis_for_cluster(sources, wt, selected, policy);
    }
    resolve_vault_epistasis_waterfall(sources, wt, None, policy)
}

fn resolve_vault_epistasis_table(
    vaults: &DmsVaultBundle,
    wt: &[Residue],
    struct_aug: Option<&StructuralMsaAugInput<'_, LocalP3dMmapStorage>>,
) -> Option<HoistedClusterEpistasisTable> {
    resolve_vault_epistasis(
        VaultEpistasisSources::from_bundle(vaults),
        wt,
        VaultEpistasisResolvePolicy {
            allow_pfam_fallback: true,
            struct_aug,
        },
    )
    .map(|r| r.table)
}

fn resolve_standalone_msa_table(
    msa_dir: &Path,
    entry: &ManifestEntry,
    wt: &[Residue],
    window_override: Option<(usize, usize)>,
) -> Option<HoistedClusterEpistasisTable> {
    let msa_name = entry.msa_filename.as_deref()?;
    let msa_path = resolve_existing_file(msa_dir, msa_name)?;
    let raw_start0 = entry
        .msa_start_1based
        .unwrap_or(1)
        .saturating_sub(1)
        .min(wt.len());
    let raw_end0 = entry
        .msa_end_1based
        .unwrap_or(wt.len())
        .min(wt.len())
        .max(raw_start0);
    let msa_span_len = raw_end0.saturating_sub(raw_start0);
    if msa_span_len == 0 {
        return None;
    }

    let (anchor_start0, anchor_end0, col_win) = if let Some((ws, we)) = window_override {
        let clamped_s = ws.max(raw_start0).min(raw_end0);
        let clamped_e = we.min(raw_end0).max(clamped_s);
        let rel_s = clamped_s - raw_start0;
        let rel_e = clamped_e - raw_start0;
        if rel_e == rel_s || rel_e - rel_s > POOLED_EPISTASIS_MAX_QUERY_LEN {
            return None;
        }
        (
            clamped_s,
            clamped_e,
            A2mColumnWindow {
                start_col: rel_s,
                end_col: rel_e,
            },
        )
    } else {
        if msa_span_len > POOLED_EPISTASIS_MAX_QUERY_LEN {
            return None;
        }
        (
            raw_start0,
            raw_end0,
            A2mColumnWindow {
                start_col: 0,
                end_col: msa_span_len,
            },
        )
    };

    let anchor_slice = &wt[anchor_start0..anchor_end0];
    let summary = parse_a2m_file_with_summary(&msa_path, anchor_slice, col_win).ok()?;
    if summary.matrix.n_rows < 2 {
        return None;
    }
    let skip_potts_params = PooledEpistasisParams {
        potts_policy: PottsSolvePolicy::Skip,
        ..PooledEpistasisParams::default()
    };
    let retained_homologs = summary.matrix.n_rows.saturating_sub(1);
    let res = if summary.total_passing_homologs <= retained_homologs {
        build_epistasis_table_from_external_flat_msa_with_scope(
            summary.matrix,
            &skip_potts_params,
            GemmeDistanceScope::FullQuery,
        )?
    } else {
        build_epistasis_table_from_external_flat_msa_with_gemme_stream(
            summary.matrix,
            &skip_potts_params,
            GemmeDistanceScope::FullQuery,
            |stats| {
                let _ = stream_a2m_file_into_gemme_stats(
                    &msa_path,
                    col_win,
                    summary.total_passing_homologs,
                    MAX_GEMME_STREAMING_ROWS,
                    stats,
                );
            },
        )?
    };
    (res.pooled_raw_seqs >= 2).then_some(res.hoisted)
}

/// Resolves the best `.p3d` backbone chain (`<= max_residues`) for `wt`, falling back on short
/// excised domains (`wt.len() <= POOLED_EPISTASIS_EXCISED_MAX_QUERY_LEN`) to multi-domain host
/// containment search (`cov_query >= 75%`, `pct_id_aligned >= 50%`) and exact sub-domain span
/// slicing (`INV-POOL-EXCISED-DOMAIN-CONTAINMENT-1`).
#[must_use]
pub fn resolve_p3d_backbone_with_excised_slicing(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    wt: &[Residue],
    max_residues: usize,
) -> Option<ResolvedBackbone> {
    let resolved = resolve_p3d_backbone_with_policy(
        p3d,
        wt,
        max_residues,
        BackboneResolvePolicy::DMS_WITH_EXCISED_SLICING,
    )?;
    Some(resolved_backbone_with_oligomer_context(
        p3d,
        resolved,
        max_residues,
    ))
}

/// Loads the first matching standalone `.pdb`/`.cif` backbone (`<= max_residues`) for a manifest
/// entry from `cfg.pdb_dir` (`pdb_file` -> `<uniprot_id>.pdb` -> `<dms_id>.pdb`).
#[must_use]
fn load_manifest_standalone_pdb_backbone(
    cfg: &DmsScoreConfig,
    entry: &ManifestEntry,
    max_residues: usize,
) -> Option<ResolvedBackbone> {
    let pdb_dir = cfg.pdb_dir.as_deref()?;
    let uniprot_pdb = entry.uniprot_id.as_ref().map(|u| format!("{u}.pdb"));
    let dms_pdb = format!("{}.pdb", entry.dms_id);
    let candidate_names: [Option<&str>; 3] = [
        entry.pdb_file.as_deref(),
        uniprot_pdb.as_deref(),
        Some(dms_pdb.as_str()),
    ];
    for name in candidate_names.into_iter().flatten() {
        if let Some(pdb_path) = resolve_existing_file(pdb_dir, name)
            && let Some(bb) = load_standalone_pdb_backbone(&pdb_path, cfg.pdb_source)
            && bb.residues.len() <= max_residues
        {
            return Some(bb);
        }
    }
    None
}

fn resolve_assay_backbone(
    cfg: &DmsScoreConfig,
    vaults: &DmsVaultBundle,
    entry: &ManifestEntry,
    wt: &[Residue],
    max_residues: usize,
) -> Option<(ResolvedBackbone, bool)> {
    match cfg.mode {
        DmsScoringMode::Standalone => {
            load_manifest_standalone_pdb_backbone(cfg, entry, max_residues).map(|bb| (bb, true))
        }
        DmsScoringMode::Vault => {
            let p3d = vaults.p3d.as_deref()?;
            resolve_p3d_backbone_with_excised_slicing(p3d, wt, max_residues).map(|bb| (bb, false))
        }
    }
}

fn stream_substitution_csv(
    cfg: &DmsScoreConfig,
    wt: &[Residue],
    engine: &SubstitutionEngine<'_>,
    in_csv: &Path,
    out_csv: &Path,
) -> anyhow::Result<(usize, usize)> {
    let file = File::open(in_csv)?;
    let mut reader = BufReader::with_capacity(64 * 1024, file);
    let mut line = String::new();
    anyhow::ensure!(
        reader.read_line(&mut line)? > 0,
        "Empty assay CSV '{}'",
        in_csv.display()
    );
    let header = parse_csv_line(&line);
    let i_mut = header
        .iter()
        .position(|c| c.trim() == "mutant")
        .ok_or_else(|| anyhow::anyhow!("Missing 'mutant' column in '{}'", in_csv.display()))?;

    let mut out = BufWriter::with_capacity(64 * 1024, File::create(out_csv)?);
    writeln!(out, "mutant,{}", cfg.score_column)?;

    let mut variants_written = 0usize;
    let mut fallback_variants = 0usize;
    loop {
        line.clear();
        if reader.read_line(&mut line)? == 0 {
            break;
        }
        if line.trim().is_empty() {
            continue;
        }
        let fields = parse_csv_line(&line);
        let Some(raw_mut) = fields.get(i_mut).map(|s| s.trim()) else {
            continue;
        };
        if raw_mut.is_empty() {
            continue;
        }
        let scored = if let Some((muts, blosum_delta)) = parse_mutant_spec(raw_mut, wt) {
            engine.score_variant(wt, &muts, blosum_delta)
        } else {
            SubstitutionVariantScore {
                score: 0.0,
                used_fallback: true,
            }
        };
        if scored.used_fallback {
            fallback_variants += 1;
        }
        write_score_csv_row(&mut out, raw_mut, scored.score)?;
        variants_written += 1;
    }
    out.flush()?;
    Ok((variants_written, fallback_variants))
}

fn resolve_substitution_or_indel_table(
    cfg: &DmsScoreConfig,
    vaults: &DmsVaultBundle,
    entry: &ManifestEntry,
    wt: &[Residue],
    backbone_opt: Option<&(ResolvedBackbone, bool)>,
) -> Option<HoistedClusterEpistasisTable> {
    match cfg.mode {
        DmsScoringMode::Standalone => cfg
            .msa_dir
            .as_deref()
            .and_then(|d| resolve_standalone_msa_table(d, entry, wt, None)),
        DmsScoringMode::Vault => {
            let struct_aug = vaults
                .p3d
                .as_deref()
                .zip(backbone_opt.map(|(bb, _)| bb))
                .map(|(p3d, bb)| build_structural_aug_input(p3d, bb));
            resolve_vault_epistasis_table(vaults, wt, struct_aug.as_ref())
        }
    }
}

fn score_substitution_assay(
    cfg: &DmsScoreConfig,
    vaults: &DmsVaultBundle,
    entry: &ManifestEntry,
    in_csv: &Path,
    out_csv: &Path,
) -> anyhow::Result<AssayScoringDiag> {
    let wt = seq_str_to_residues(&entry.target_seq);
    let backbone_opt = resolve_assay_backbone(cfg, vaults, entry, &wt, MAX_CONSTRUCT_SEQ_LEN);
    let mut table_opt =
        resolve_substitution_or_indel_table(cfg, vaults, entry, &wt, backbone_opt.as_ref());

    let mut used_3d_contacts = false;
    if let Some((bb, _)) = backbone_opt.as_ref()
        && let Some(table) = table_opt.take()
    {
        if let Some(contacts) = build_3d_contacts_from_backbone(bb, &table.centroid_residues) {
            table_opt = Some(table.with_contacts_3d(Some(contacts)));
            used_3d_contacts = true;
        } else {
            table_opt = Some(table);
        }
    }

    let wt_ctx_opt = table_opt
        .as_ref()
        .map(|t| t.prepare_wt_epistasis_context(&wt));
    let wt_to_col_opt: Option<Vec<Option<usize>>> = wt_ctx_opt
        .as_ref()
        .map(|ctx| (0..wt.len()).map(|p| ctx.construct_pos_to_col(p)).collect());

    let mpnn_routing = vaults
        .mpnn_models
        .as_deref()
        .map(FitnessMpnnRoutingWeights::from_model_set);
    let mpnn_ctx_opt = backbone_opt.as_ref().and_then(|(bb, is_standalone_pdb)| {
        let routing = mpnn_routing?;
        if bb.residues.len() > MAX_MPNN_RESIDUES {
            return None;
        }
        let msa_patch = table_opt.as_ref().zip(wt_to_col_opt.as_deref());
        compute_wt_mpnn_context_from_backbone(bb, routing, &wt, msa_patch, *is_standalone_pdb)
    });

    let mpnn_scale_opt = match (
        table_opt.as_ref(),
        wt_to_col_opt.as_deref(),
        mpnn_ctx_opt.as_ref(),
    ) {
        (Some(table), Some(wt_to_col), Some(mpnn)) => {
            MpnnEnsembleScale::compute_from_input(&MpnnScaleInput {
                table,
                ref_residues: &wt,
                ref_to_col: wt_to_col,
                ref_to_mpnn_atom: &mpnn.wt_to_atom,
                mpnn_ddg_nats: &mpnn.ddg_log_odds,
                atom_reliability: Some(&mpnn.atom_reliability),
            })
        }
        _ => None,
    };

    let engine = match (
        table_opt.as_ref(),
        wt_ctx_opt.as_ref(),
        mpnn_ctx_opt.as_ref(),
        mpnn_scale_opt,
    ) {
        (Some(table), Some(wt_ctx), Some(mpnn), Some(scale)) => SubstitutionEngine::MsaPlusMpnn3d {
            table,
            wt_ctx,
            mpnn,
            scale,
        },
        (Some(table), Some(wt_ctx), _, _) => SubstitutionEngine::MsaOnly { table, wt_ctx },
        (None, _, Some(mpnn), _) => SubstitutionEngine::Mpnn3dOnly { mpnn },
        _ => SubstitutionEngine::BlosumFallback,
    };

    let used_mpnn = matches!(
        engine,
        SubstitutionEngine::MsaPlusMpnn3d { .. } | SubstitutionEngine::Mpnn3dOnly { .. }
    );
    let (variants_written, fallback_variants) =
        stream_substitution_csv(cfg, &wt, &engine, in_csv, out_csv)?;

    Ok(AssayScoringDiag {
        dms_id: entry.dms_id.clone(),
        variants_written,
        used_msa: table_opt.is_some(),
        used_3d_contacts,
        used_mpnn_or_indel_3d: used_mpnn,
        fallback_variants,
        effective_neff: table_opt.as_ref().map_or(0.0, |t| t.effective_neff),
    })
}

fn read_indel_variant_sequences(
    in_csv: &Path,
    col_override: Option<&str>,
) -> anyhow::Result<Vec<String>> {
    let file = File::open(in_csv)?;
    let mut reader = BufReader::with_capacity(64 * 1024, file);
    let mut line = String::new();
    anyhow::ensure!(
        reader.read_line(&mut line)? > 0,
        "Empty indel CSV '{}'",
        in_csv.display()
    );
    let header = parse_csv_line(&line);
    let target_col = col_override.unwrap_or("mutated_sequence");
    let i_seq = header
        .iter()
        .position(|c| c.trim() == target_col)
        .or_else(|| header.iter().position(|c| c.trim() == "mutated_sequence"))
        .ok_or_else(|| {
            anyhow::anyhow!(
                "Missing '{target_col}' / 'mutated_sequence' column in '{}'",
                in_csv.display()
            )
        })?;
    let mut seqs = Vec::new();
    loop {
        line.clear();
        if reader.read_line(&mut line)? == 0 {
            break;
        }
        if line.trim().is_empty() {
            continue;
        }
        let fields = parse_csv_line(&line);
        if let Some(seq) = fields.get(i_seq).map(|s| s.trim())
            && !seq.is_empty()
        {
            seqs.push(seq.to_owned());
        }
    }
    Ok(seqs)
}

#[expect(
    clippy::cast_precision_loss,
    reason = "Protein sequence length differences <= 16384 fit losslessly in f64"
)]
fn score_giant_indel_assay(
    cfg: &DmsScoreConfig,
    vaults: &DmsVaultBundle,
    entry: &ManifestEntry,
    wt: &[Residue],
    mut_seqs: &[String],
) -> (Vec<f64>, bool, f32, usize) {
    let mut scores_all = vec![f64::NAN; mut_seqs.len()];
    let mut any_msa = false;
    let mut max_neff = 0.0f32;

    let windows =
        build_giant_indel_windows(&entry.target_seq, mut_seqs, POOLED_EPISTASIS_MAX_QUERY_LEN);
    for ((ws, we), member_indices) in windows {
        let win_wt = &wt[ws..we];
        let table_opt = match cfg.mode {
            DmsScoringMode::Standalone => cfg
                .msa_dir
                .as_deref()
                .and_then(|d| resolve_standalone_msa_table(d, entry, wt, Some((ws, we)))),
            DmsScoringMode::Vault => resolve_vault_epistasis_table(vaults, win_wt, None),
        };
        let Some(table) = table_opt else {
            continue;
        };
        any_msa = true;
        max_neff = max_neff.max(table.effective_neff);
        let mut sliced_seqs = Vec::with_capacity(member_indices.len());
        let mut sliced_orig = Vec::with_capacity(member_indices.len());
        for &orig_i in &member_indices {
            if let Some(sub) = slice_variant_to_window(&entry.target_seq, &mut_seqs[orig_i], ws, we)
            {
                sliced_seqs.push(sub.to_owned());
                sliced_orig.push(orig_i);
            }
        }
        if sliced_seqs.is_empty() {
            continue;
        }
        let win_scores = score_indel_sequences(&table, win_wt, None, &sliced_seqs);
        for (&orig_i, &sv) in sliced_orig.iter().zip(win_scores.iter()) {
            scores_all[orig_i] = sv;
        }
    }

    let mut fallbacks = 0usize;
    for i in 0..mut_seqs.len() {
        if !scores_all[i].is_finite() {
            scores_all[i] = -(mut_seqs[i].len().abs_diff(wt.len()) as f64);
            fallbacks += 1;
        }
    }
    (scores_all, any_msa, max_neff, fallbacks)
}

#[expect(
    clippy::cast_precision_loss,
    reason = "Protein sequence length differences <= 16384 fit losslessly in f64"
)]
fn score_indel_assay(
    cfg: &DmsScoreConfig,
    vaults: &DmsVaultBundle,
    entry: &ManifestEntry,
    in_csv: &Path,
    out_csv: &Path,
) -> anyhow::Result<AssayScoringDiag> {
    let wt = seq_str_to_residues(&entry.target_seq);
    let mut_seqs = read_indel_variant_sequences(in_csv, entry.mutated_seq_col_override.as_deref())?;

    let (scores, used_msa, used_3d_contacts, used_indel_3d, neff, fallbacks) = if wt.len()
        > POOLED_EPISTASIS_MAX_QUERY_LEN
    {
        let (s, any_msa, max_neff, fb) =
            score_giant_indel_assay(cfg, vaults, entry, &wt, &mut_seqs);
        (s, any_msa, false, false, max_neff, fb)
    } else {
        let backbone_opt = resolve_assay_backbone(cfg, vaults, entry, &wt, MAX_CONSTRUCT_SEQ_LEN);
        let mut table_opt =
            resolve_substitution_or_indel_table(cfg, vaults, entry, &wt, backbone_opt.as_ref());
        let mut used_contacts = false;
        if let Some((bb, _)) = backbone_opt.as_ref()
            && let Some(table) = table_opt.take()
        {
            if let Some(contacts) = build_3d_contacts_from_backbone(bb, &table.centroid_residues) {
                table_opt = Some(table.with_contacts_3d(Some(contacts)));
                used_contacts = true;
            } else {
                table_opt = Some(table);
            }
        }
        if let Some(table) = table_opt.as_ref() {
            let mpnn_routing = vaults
                .mpnn_models
                .as_deref()
                .map(FitnessMpnnRoutingWeights::from_model_set);
            let indel_3d = backbone_opt.as_ref().and_then(|(bb, is_standalone)| {
                let policy = if *is_standalone {
                    IndelBackboneCoveragePolicy::DomainSubstructureMin10
                } else {
                    IndelBackboneCoveragePolicy::FullLengthMin10
                };
                build_indel_3d_bundle_from_backbone(bb, table, &wt, mpnn_routing, policy)
            });
            let used_3d = indel_3d.is_some();
            let s = score_indel_sequences(table, &wt, indel_3d.as_ref(), &mut_seqs);
            (s, true, used_contacts, used_3d, table.effective_neff, 0)
        } else {
            let fb: Vec<f64> = mut_seqs
                .iter()
                .map(|s| -(s.len().abs_diff(wt.len()) as f64))
                .collect();
            let n_fb = fb.len();
            (fb, false, false, false, 0.0, n_fb)
        }
    };

    let mut out = BufWriter::with_capacity(64 * 1024, File::create(out_csv)?);
    writeln!(out, "mutated_sequence,{}", cfg.score_column)?;
    for (seq, &sv) in mut_seqs.iter().zip(scores.iter()) {
        write_score_csv_row(&mut out, seq, sv)?;
    }
    out.flush()?;

    Ok(AssayScoringDiag {
        dms_id: entry.dms_id.clone(),
        variants_written: mut_seqs.len(),
        used_msa,
        used_3d_contacts,
        used_mpnn_or_indel_3d: used_indel_3d,
        fallback_variants: fallbacks,
        effective_neff: neff,
    })
}

fn dispatch_assay_scoring(
    cfg: &DmsScoreConfig,
    vaults: &DmsVaultBundle,
    entry: &ManifestEntry,
    in_csv: &Path,
    out_csv: &Path,
) -> anyhow::Result<AssayScoringDiag> {
    match &vaults.backend {
        DmsScoringBackend::LegacyGemmeMpnn => {
            if cfg.track.is_indel() {
                score_indel_assay(cfg, vaults, entry, in_csv, out_csv)
            } else {
                score_substitution_assay(cfg, vaults, entry, in_csv, out_csv)
            }
        }
        DmsScoringBackend::NeuralPvvep {
            model,
            modality,
            indel_mode,
        } => {
            let dispatch = vep::VepAssayDispatch {
                cfg,
                vaults,
                model,
                modality: *modality,
                entry,
                in_csv,
                out_csv,
            };
            if cfg.track.is_indel() {
                let resolved_indel_mode =
                    VepIndelScoringMode::resolve_for_model(*indel_mode, model.default_indel_mode());
                vep::score_indel_assay_vep(dispatch, resolved_indel_mode)
            } else {
                vep::score_substitution_assay_vep(dispatch)
            }
        }
    }
}

fn validate_dms_scoring_isolation_and_backend(
    cfg: &DmsScoreConfig,
    vaults: &DmsVaultBundle,
) -> anyhow::Result<()> {
    // Symmetric mode / 3D-source isolation (`INV-SCORE-DMS-MODALITY-ISOLATION-1`):
    // - Standalone mode forbids `.p3d` vaults (only external `--pdb-dir` is permitted).
    // - Vault mode forbids `--pdb-dir` (only `.p3d` vaults are permitted).
    match cfg.mode {
        DmsScoringMode::Standalone => {
            anyhow::ensure!(
                vaults.p3d.is_none(),
                "DmsScoringMode::Standalone forbids attaching a .p3d vault (modality isolation: INV-SCORE-DMS-MODALITY-ISOLATION-1)"
            );
        }
        DmsScoringMode::Vault => {
            anyhow::ensure!(
                cfg.pdb_dir.is_none(),
                "DmsScoringMode::Vault forbids --pdb-dir external PDB structures (modality isolation: INV-SCORE-DMS-MODALITY-ISOLATION-1)"
            );
        }
    }

    if let DmsScoringBackend::NeuralPvvep {
        model, modality, ..
    } = &vaults.backend
    {
        anyhow::ensure!(
            vaults.mpnn_models.is_none(),
            "DmsScoringBackend::NeuralPvvep forbids attaching legacy 4x MPNN models (mutual exclusion: INV-VEP-RUST-MODALITY-1)"
        );
        if modality.is_force_msa_only() {
            anyhow::ensure!(
                model.has_evo(),
                "DmsScoringBackend::NeuralPvvep with ForceMsaOnly requires a model containing EvoTower weights"
            );
            anyhow::ensure!(
                vaults.p3d.is_none() && cfg.pdb_dir.is_none(),
                "DmsScoringBackend::NeuralPvvep with ForceMsaOnly forbids attaching any 3D structure source (.p3d or --pdb-dir)"
            );
        }
        if modality.is_force_3d_only() {
            anyhow::ensure!(
                model.has_struct3d(),
                "DmsScoringBackend::NeuralPvvep with Force3dOnly requires a model containing Struct3dTower weights"
            );
            anyhow::ensure!(
                cfg.msa_dir.is_none()
                    && vaults.primary_vault.is_none()
                    && vaults.fallback_vault.is_none()
                    && vaults.pfam_vault.is_none()
                    && vaults.env_vault.is_none(),
                "DmsScoringBackend::NeuralPvvep with Force3dOnly forbids attaching any MSA source (--msa-dir or .pvault)"
            );
        }
    }
    Ok(())
}

/// Runs the configured zero-shot DMS or Clinical benchmark across all assays in `cfg.reference_csv`,
/// emitting one `<DMS_id>.csv` score file per assay into `cfg.out_dir`.
pub fn run_dms_scoring_benchmark(
    cfg: &DmsScoreConfig,
    vaults: &DmsVaultBundle,
) -> anyhow::Result<DmsScoringSummary> {
    validate_dms_scoring_isolation_and_backend(cfg, vaults)?;

    let mpnn_status = match (&vaults.mpnn_status, vaults.mpnn_models.as_deref()) {
        (MpnnRuntimeStatus::NotRequiredNo3d, Some(models)) => models.bundle_inventory().map_or(
            MpnnRuntimeStatus::NotRequiredNo3d,
            MpnnRuntimeStatus::LoadedFullBundle,
        ),
        (status, _) => status.clone(),
    };

    let t0 = Instant::now();
    fs::create_dir_all(&cfg.out_dir)?;
    let mut entries = parse_manifest_csv(&cfg.reference_csv)?;
    if let Some(ref filter) = cfg.dms_id_filter {
        entries.retain(|e| e.dms_id == *filter);
    }
    if let Some(lim) = cfg.limit {
        entries.truncate(lim);
    }
    let assays_total = entries.len();

    let results: Vec<anyhow::Result<Option<AssayScoringDiag>>> = entries
        .par_iter()
        .map(|entry| {
            let in_csv = cfg.assays_dir.join(&entry.dms_filename);
            if !in_csv.is_file() {
                return Ok(None);
            }
            let out_csv = cfg.out_dir.join(format!("{}.csv", entry.dms_id));
            let diag = dispatch_assay_scoring(cfg, vaults, entry, &in_csv, &out_csv)?;
            Ok(Some(diag))
        })
        .collect();

    let mut assays_scored = 0usize;
    let mut assays_missing_csv = 0usize;
    let mut assays_with_msa = 0usize;
    let mut assays_with_3d = 0usize;
    let mut total_variants_written = 0usize;
    let mut total_fallback_variants = 0usize;

    for r in results {
        match r? {
            Some(d) => {
                assays_scored += 1;
                if d.used_msa {
                    assays_with_msa += 1;
                }
                if d.used_3d_contacts || d.used_mpnn_or_indel_3d {
                    assays_with_3d += 1;
                }
                total_variants_written += d.variants_written;
                total_fallback_variants += d.fallback_variants;
            }
            None => {
                assays_missing_csv += 1;
            }
        }
    }

    Ok(DmsScoringSummary {
        mode: match cfg.mode {
            DmsScoringMode::Standalone => "standalone".to_owned(),
            DmsScoringMode::Vault => "vault".to_owned(),
        },
        track: cfg.track.as_str().to_owned(),
        mpnn_status,
        assays_total,
        assays_scored,
        assays_missing_csv,
        assays_with_msa,
        assays_with_3d,
        total_variants_written,
        total_fallback_variants,
        elapsed_secs: t0.elapsed().as_secs_f64(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reader::epistasis_pool::FLAT_MSA_GAP_BYTE;
    use std::io::Cursor;

    #[test]
    fn parse_a2m_preserves_fixed_width_lowercase_focus_off_columns() {
        // Matches EVcouplings / ProteinGym `.a2m` convention: rec0 has lowercase focus-off
        // columns and homologs have `.` or lowercase residues at those exact column indices.
        let anchor = seq_str_to_residues("MSIQHFRVAL");
        let a2m = ">BLAT/1-10\nmsiqHFRVAL\n>h1\n..aqHFRV-L\n>h2\n....HFRVAI\n";
        let win = A2mColumnWindow {
            start_col: 0,
            end_col: anchor.len(),
        };
        let mat = parse_a2m_reader(Cursor::new(a2m.as_bytes()), &anchor, win)
            .expect("fixed-width a2m parse succeeds");
        assert_eq!(mat.n_rows, 3);
        let has_aligned_h1 = (1..mat.n_rows).any(|r| {
            let row = &mat.flat_msa[r * anchor.len()..(r + 1) * anchor.len()];
            row[0] == FLAT_MSA_GAP_BYTE
                && row[1] == FLAT_MSA_GAP_BYTE
                && row[2] == Residue::A.as_u8()
                && row[3] == Residue::Q.as_u8()
                && row[4] == Residue::H.as_u8()
                && row[8] == FLAT_MSA_GAP_BYTE
                && row[9] == Residue::L.as_u8()
        });
        assert!(has_aligned_h1, "h1 must stay in exact column register");
    }

    #[test]
    fn parse_a3m_extracts_match_cols_and_lowercase_insertions() {
        let anchor = seq_str_to_residues("ACDEFGHIKLM");
        let a3m = ">anchor\nACDEFGHIKLM\n>homolog1\nACaaDEF-HIKbbLM\n>homolog2\nACDEFGHIKLM\n";
        let win = A2mColumnWindow {
            start_col: 0,
            end_col: anchor.len(),
        };
        let mat = parse_a2m_reader(Cursor::new(a3m.as_bytes()), &anchor, win)
            .expect("a3m parse succeeds");
        assert_eq!(mat.n_rows, 3);
        assert_eq!(mat.flat_msa.len(), 3 * anchor.len());
        assert_eq!(mat.flat_msa[0], Residue::A.as_u8());
        assert!(mat.row_ins_events.contains(&(1u16, 2u32)));
        assert!(mat.row_ins_events.contains(&(8u16, 2u32)));
        let has_gap_at_col5 =
            (1..mat.n_rows).any(|r| mat.flat_msa[r * anchor.len() + 5] == FLAT_MSA_GAP_BYTE);
        assert!(has_gap_at_col5);
    }

    #[test]
    fn build_external_epistasis_table_scores_conserved_vs_variable_sites() {
        let anchor = seq_str_to_residues("ACDEFGHIKLMNPQRSTVWY");
        let mut a2m = String::from(">wt\nACDEFGHIKLMNPQRSTVWY\n");
        let alts = [
            "ACDEFGHIKLMNPQRSTVWY",
            "ACDEFGHIKLMNPQRSTVWV",
            "ACDEFGHIKLMNPQRSTVWI",
            "ACDEFGHIKLMNPQRSTVWL",
            "ACDEFGHIKLMNPQRSTVWF",
            "ACDEFGHIKLMNPQRSTVWA",
            "ACDEFGHIKLMNPQRSTVWG",
            "ACDEFGHIKLMNPQRSTVWS",
            "ACDEFGHIKLMNPQRSTVWT",
            "ACDEFGHIKLMNPQRSTVWN",
        ];
        for (i, s) in alts.iter().enumerate() {
            use std::fmt::Write as _;
            let _ = writeln!(a2m, ">h{i}\n{s}");
        }
        let win = A2mColumnWindow {
            start_col: 0,
            end_col: anchor.len(),
        };
        let mat = parse_a2m_reader(Cursor::new(a2m.as_bytes()), &anchor, win)
            .expect("a2m parse succeeds");
        let res = crate::reader::epistasis_pool::build_epistasis_table_from_external_flat_msa(
            mat,
            &PooledEpistasisParams::default(),
        )
        .expect("epistasis table builds");
        let wt_ctx = res.hoisted.prepare_wt_epistasis_context(&anchor);
        let engine = SubstitutionEngine::MsaOnly {
            table: &res.hoisted,
            wt_ctx: &wt_ctx,
        };
        let (mut_conserved, bl_c) = parse_mutant_spec("A1W", &anchor).expect("parse A1W");
        let (mut_variable, bl_v) = parse_mutant_spec("Y20V", &anchor).expect("parse Y20V");
        let sc_c = engine.score_variant(&anchor, &mut_conserved, bl_c);
        let sc_v = engine.score_variant(&anchor, &mut_variable, bl_v);
        assert!(sc_c.score.is_finite() && sc_v.score.is_finite());
        assert!(
            sc_v.score > sc_c.score,
            "variable site Y20V ({}) should score fitter than conserved site A1W ({})",
            sc_v.score,
            sc_c.score
        );
    }

    #[test]
    fn find_indel_edit_span_and_window_slice_roundtrip() {
        let wt = "MAAAAAAAAAACDEFGHIKLMNNNNNNNNNN";
        let mut_del = "MAAAAAAAAAACDFGHIKLMNNNNNNNNNN";
        let (es, ee) = scorers::find_indel_edit_span(wt, mut_del);
        assert_eq!((es, ee), (13, 14));
        let sub = slice_variant_to_window(wt, mut_del, 5, 25).expect("window slice");
        assert_eq!(sub, "AAAAAACDFGHIKLMNNNN");
    }

    #[test]
    fn parse_a2m_uniformly_retains_sub25_pct_id_rows_and_tracks_passing_count() {
        let anchor = seq_str_to_residues("ACDEFGHIKLMNPQRSTVWY");
        // One high-id ortholog (100% cov, 95% id), one divergent <25% ID homolog (100% cov, 10% id),
        // one twilight fragment (30% cov, 0% id), and one ultra-short <25% cov fragment (rejected).
        let a2m = ">wt\nACDEFGHIKLMNPQRSTVWY\n\
                   >ortholog\nACDEFGHIKLMNPQRSTVWA\n\
                   >divergent\nACWWWWWWWWWWWWWWWWWW\n\
                   >frag30\nWWWWWW--------------\n\
                   >frag15\nWWW-----------------\n";
        let win = A2mColumnWindow {
            start_col: 0,
            end_col: anchor.len(),
        };
        let summary = parse_a2m_reader_with_summary(Cursor::new(a2m.as_bytes()), &anchor, win)
            .expect("uniform a2m parse succeeds");
        assert_eq!(summary.total_passing_homologs, 3);
        // Row 0 = anchor + 3 passing homologs (<25% cov frag15 rejected, <25% ID rows retained).
        assert_eq!(summary.matrix.n_rows, 4);
        let has_divergent = (1..summary.matrix.n_rows).any(|r| {
            let row = &summary.matrix.flat_msa[r * anchor.len()..(r + 1) * anchor.len()];
            row[0] == Residue::A.as_u8()
                && row[2] == Residue::W.as_u8()
                && row[19] == Residue::W.as_u8()
        });
        assert!(
            has_divergent,
            "<25% ID divergent homolog must be retained uniformly"
        );
    }

    #[test]
    fn a2m_streaming_matches_in_memory_gemme_bit_identically_and_skips_potts() {
        use std::fmt::Write as _;
        let anchor = seq_str_to_residues("ACDEFGHIKLMNPQRSTVWYACDE");
        let mut a2m = String::from(">wt\nACDEFGHIKLMNPQRSTVWYACDE\n");
        let base_bytes = b"ACDEFGHIKLMNPQRSTVWYACDE";
        let aa_ascii = b"ACDEFGHIKLMNPQRSTVWY";
        for i in 0..80usize {
            let mut row = *base_bytes;
            // Create diverse sequences so Ekeberg Neff >= 64 (would normally trigger plmDCA)
            for k in 2..16 {
                if (i + k) % 3 == 0 {
                    row[k] = aa_ascii[(i * 7 + k * 5) % 20];
                }
            }
            let seq = std::str::from_utf8(&row).expect("ascii");
            let _ = writeln!(a2m, ">h{i}\n{seq}");
        }
        let win = A2mColumnWindow {
            start_col: 0,
            end_col: anchor.len(),
        };
        let summary = parse_a2m_reader_with_summary(Cursor::new(a2m.as_bytes()), &anchor, win)
            .expect("a2m summary");
        let skip_params = PooledEpistasisParams {
            potts_policy: PottsSolvePolicy::Skip,
            ..PooledEpistasisParams::default()
        };
        let direct = build_epistasis_table_from_external_flat_msa_with_scope(
            summary.matrix.clone(),
            &skip_params,
            GemmeDistanceScope::FullQuery,
        )
        .expect("direct table");
        assert!(
            direct.hoisted.potts_model().is_none(),
            "PottsSolvePolicy::Skip must leave potts_model None in dms_scoring"
        );

        let streamed = build_epistasis_table_from_external_flat_msa_with_gemme_stream(
            summary.matrix,
            &skip_params,
            GemmeDistanceScope::FullQuery,
            |stats| {
                let n = stream_a2m_reader_into_gemme_stats(
                    Cursor::new(a2m.as_bytes()),
                    win,
                    summary.total_passing_homologs,
                    MAX_GEMME_STREAMING_ROWS,
                    stats,
                )
                .expect("stream succeeds");
                assert_eq!(n, 80);
            },
        )
        .expect("streamed table");
        assert!(streamed.hoisted.potts_model().is_none());
        assert_eq!(direct.hoisted.dms_delta_e, streamed.hoisted.dms_delta_e);
        assert_eq!(
            direct.hoisted.dms_delta_e_epistatic(),
            streamed.hoisted.dms_delta_e_epistatic()
        );
    }

    #[test]
    fn bresenham_stride_selects_exact_count_and_includes_index_zero() {
        for &(total, cap) in &[
            (10, 3),
            (10, 10),
            (10, 1),
            (50_000, 20_000),
            (20_001, 20_000),
        ] {
            let mut count = 0usize;
            for i in 0..total {
                if a2m::bresenham_stride_selects(i, total, cap) {
                    if count == 0 {
                        assert_eq!(i, 0, "Bresenham stride must always select index 0");
                    }
                    count += 1;
                }
            }
            assert_eq!(
                count,
                total.min(cap),
                "Bresenham stride selected {count} instead of {} for total={total}, cap={cap}",
                total.min(cap)
            );
        }
    }

    #[test]
    fn parse_optional_usize_handles_float_manifest_coords() {
        assert_eq!(parse_optional_usize_field(Some("1.0")), Some(1));
        assert_eq!(parse_optional_usize_field(Some("421.0")), Some(421));
        assert_eq!(parse_optional_usize_field(Some("281")), Some(281));
        assert_eq!(parse_optional_usize_field(Some("")), None);
    }

    fn write_minimal_dms_msa_fixture(root: &Path) -> (PathBuf, PathBuf, &'static str) {
        let msa_dir = root.join("msa");
        let assays_dir = root.join("assays");
        fs::create_dir_all(&msa_dir).expect("mkdir msa");
        fs::create_dir_all(&assays_dir).expect("mkdir assays");
        let wt = "ACDEFGHIKLMNPQRSTVWY";
        let a2m = "\
>wt
ACDEFGHIKLMNPQRSTVWY
>h1
ACDEFGHIKLMNPQRSTVWV
>h2
ACDEFGHIKLMNPQRSTVWI
>h3
ACDEFGHIKLMNPQRSTVWL
>h4
ACDEFGHIKLMNPQRSTVWF
";
        fs::write(msa_dir.join("TEST_ASSAY.a2m"), a2m).expect("write a2m");
        (msa_dir, assays_dir, wt)
    }

    fn assert_strict_two_column_csv(path: &Path, expected_header: &str, expected_data_rows: usize) {
        let csv_text = fs::read_to_string(path).expect("read out csv");
        let lines: Vec<&str> = csv_text.lines().collect();
        assert_eq!(lines.len(), expected_data_rows + 1);
        assert_eq!(lines[0], expected_header);
        for row in &lines[1..] {
            let cols = parse_csv_line(row);
            assert_eq!(
                cols.len(),
                2,
                "expected strict 2-column score row, got: {row}"
            );
            let score: f64 = cols[1].parse().expect("finite score");
            assert!(score.is_finite());
        }
    }

    #[test]
    fn dms_scoring_emits_strict_two_column_csvs_for_subs_and_indels() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let (msa_dir, assays_dir, wt) = write_minimal_dms_msa_fixture(tmp.path());

        let sub_ref = tmp.path().join("subs_ref.csv");
        fs::write(
            &sub_ref,
            format!(
                "DMS_id,DMS_filename,target_seq,MSA_filename,MSA_start,MSA_end\n\
                 TEST_SUB,TEST_SUB.csv,{wt},TEST_ASSAY.a2m,1,{}\n",
                wt.len()
            ),
        )
        .expect("write sub ref");
        fs::write(
            assays_dir.join("TEST_SUB.csv"),
            "mutant,DMS_score\nA1W,-1.0\nY20V,0.5\n",
        )
        .expect("write sub assay");

        let out_subs = tmp.path().join("out_subs");
        let sub_summary = run_dms_scoring_benchmark(
            &DmsScoreConfig {
                mode: DmsScoringMode::Standalone,
                track: DmsTrackKind::DmsSubstitutions,
                reference_csv: sub_ref,
                assays_dir: assays_dir.clone(),
                out_dir: out_subs.clone(),
                msa_dir: Some(msa_dir.clone()),
                pdb_dir: None,
                pdb_source: PdbSourcePolicy::Auto,
                score_column: "pvault_score".to_owned(),
                limit: None,
                dms_id_filter: None,
            },
            &DmsVaultBundle::default(),
        )
        .expect("standalone pure-MSA subs scoring succeeds");
        assert_eq!(sub_summary.assays_scored, 1);
        assert_eq!(sub_summary.assays_with_msa, 1);
        assert_eq!(sub_summary.assays_with_3d, 0);
        assert_eq!(sub_summary.mpnn_status, MpnnRuntimeStatus::NotRequiredNo3d);
        assert_strict_two_column_csv(&out_subs.join("TEST_SUB.csv"), "mutant,pvault_score", 2);

        let indel_ref = tmp.path().join("indels_ref.csv");
        fs::write(
            &indel_ref,
            format!(
                "DMS_id,DMS_filename,target_seq,MSA_filename,MSA_start,MSA_end\n\
                 TEST_INDEL,TEST_INDEL.csv,{wt},TEST_ASSAY.a2m,1,{}\n",
                wt.len()
            ),
        )
        .expect("write indel ref");
        fs::write(
            assays_dir.join("TEST_INDEL.csv"),
            "mutated_sequence,DMS_score\nACDEFGHIKLMNPQRSTVW,-0.2\nACDEFGHIKLMNPQRSTVWYA,0.1\n",
        )
        .expect("write indel assay");

        let out_indels = tmp.path().join("out_indels");
        let indel_summary = run_dms_scoring_benchmark(
            &DmsScoreConfig {
                mode: DmsScoringMode::Standalone,
                track: DmsTrackKind::DmsIndels,
                reference_csv: indel_ref,
                assays_dir,
                out_dir: out_indels.clone(),
                msa_dir: Some(msa_dir),
                pdb_dir: None,
                pdb_source: PdbSourcePolicy::Auto,
                score_column: "pvault_score".to_owned(),
                limit: None,
                dms_id_filter: None,
            },
            &DmsVaultBundle::default(),
        )
        .expect("standalone pure-MSA indels scoring succeeds");
        assert_eq!(indel_summary.assays_scored, 1);
        assert_eq!(indel_summary.assays_with_msa, 1);
        assert_eq!(indel_summary.assays_with_3d, 0);
        assert_eq!(
            indel_summary.mpnn_status,
            MpnnRuntimeStatus::NotRequiredNo3d
        );
        assert_strict_two_column_csv(
            &out_indels.join("TEST_INDEL.csv"),
            "mutated_sequence,pvault_score",
            2,
        );
    }

    #[test]
    fn dms_scoring_enforces_symmetric_mode_3d_source_isolation() {
        use pvault_3d::nerf::{AnchoredTorsionFrame, synthesize_ideal_backbone};
        use pvault_3d::state3di::extract_3di_sequence;
        use pvault_core::types::{CanonicalSpan0, StructureSource, TaxId};
        use pvault_storage::p3d::{P3dChainInput, StructureVaultWriter};

        let tmp = tempfile::tempdir().expect("tempdir");
        let wt = "MKVLWALLVTFLAGACDEFGHIKL";
        let residues = seq_str_to_residues(wt);
        let angles = vec![(-1.0f32, -0.8f32, core::f32::consts::PI); residues.len()];
        let atoms = synthesize_ideal_backbone(&residues, &angles);
        let p3d_path = tmp.path().join("structures.p3d");
        let mut pw = StructureVaultWriter::new().with_spool_dir(tmp.path());
        pw.add_chain(P3dChainInput {
            accession: "SEQ1".to_owned(),
            secondary_accession: None,
            description: "dms_scoring isolation test".to_owned(),
            tax_id: TaxId::new(9606),
            span: CanonicalSpan0::from_raw(0, u16::try_from(residues.len()).unwrap()).unwrap(),
            resolution: None,
            source: StructureSource::AfdbSwissProt,
            col0_quality_q: 90,
            col1_worst_quality_q: 85,
            residues: residues.clone(),
            states_3di: extract_3di_sequence(&atoms),
            state0_frame: AnchoredTorsionFrame::from_cartesian(&residues, &atoms, None).unwrap(),
            variants: Vec::new(),
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
        })
        .expect("add p3d chain");
        pw.finish(&p3d_path).expect("finish p3d");
        let p3d = Arc::new(
            StructureVaultReader::open(LocalP3dMmapStorage::open(&p3d_path).expect("mmap p3d"))
                .expect("open p3d"),
        );

        let ref_csv = tmp.path().join("ref.csv");
        fs::write(
            &ref_csv,
            format!("DMS_id,DMS_filename,target_seq\nT1,T1.csv,{wt}\n"),
        )
        .expect("write ref");

        // 1. Standalone + attached `.p3d` MUST fail closed.
        let standalone_cfg = DmsScoreConfig {
            mode: DmsScoringMode::Standalone,
            track: DmsTrackKind::DmsSubstitutions,
            reference_csv: ref_csv.clone(),
            assays_dir: tmp.path().to_path_buf(),
            out_dir: tmp.path().join("out_sa"),
            msa_dir: Some(tmp.path().to_path_buf()),
            pdb_dir: None,
            pdb_source: PdbSourcePolicy::Auto,
            score_column: "pvault_score".to_owned(),
            limit: None,
            dms_id_filter: None,
        };
        let standalone_err = run_dms_scoring_benchmark(
            &standalone_cfg,
            &DmsVaultBundle {
                p3d: Some(Arc::clone(&p3d)),
                ..DmsVaultBundle::default()
            },
        )
        .expect_err("Standalone mode with .p3d MUST fail closed")
        .to_string();
        assert!(
            standalone_err.contains("Standalone") && standalone_err.contains(".p3d"),
            "unexpected standalone error: {standalone_err}"
        );

        // 2. Vault + `--pdb-dir` MUST fail closed.
        let vault_cfg = DmsScoreConfig {
            mode: DmsScoringMode::Vault,
            track: DmsTrackKind::DmsSubstitutions,
            reference_csv: ref_csv,
            assays_dir: tmp.path().to_path_buf(),
            out_dir: tmp.path().join("out_v"),
            msa_dir: None,
            pdb_dir: Some(tmp.path().join("pdbs")),
            pdb_source: PdbSourcePolicy::Auto,
            score_column: "pvault_score".to_owned(),
            limit: None,
            dms_id_filter: None,
        };
        let vault_err = run_dms_scoring_benchmark(&vault_cfg, &DmsVaultBundle::default())
            .expect_err("Vault mode with --pdb-dir MUST fail closed")
            .to_string();
        assert!(
            vault_err.contains("Vault") && vault_err.contains("--pdb-dir"),
            "unexpected vault error: {vault_err}"
        );
    }
}
