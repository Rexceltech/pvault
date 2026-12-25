//! Zero-Copy `Arc<Mmap>` `PVTOPO01` Neural Topology & Sorting-Signal Weight Handle,
//! Auto-Discovery, Fail-Closed Startup Policy, and Generic Production Feature Extractors
//! (`pvault_query::service::pvtopo`, `INV-TOPO-RUST-INFERENCE-1`, `INV-TOPO-MSA-PARITY-1`,
//! `INV-TOPO-NO-NTERM-3D-SHORTCUT-1`, `INV-VEP-TOPO-FAIL-CLOSED-1`).
//!
//! Maps an immutable `.pvtopo` binary weight snapshot read-only via `memmap2::Mmap`, runs
//! fail-closed Castagnoli CRC-32C + SHA-256 + 13-state CRF grammar + tensor finiteness
//! validation once at startup via [`pvault_core::biophysics::pvtopo::validate_pvtopo_bytes`],
//! and hands out `< 1 µs` zero-copy [`PvTopoWeightsView`] borrows across Rayon worker threads.

use crate::reader::conservation::compute_ekeberg_weights_and_neff;
use crate::reader::epistasis_pool::POOLED_EPISTASIS_SHALLOW_NEFF_THRESHOLD;
use crate::reader::lookup::VaultLookupExt;
use crate::reader::search::{
    CentroidLengthPolicy, HomologSearchParams, TransitiveClusterHit, VaultSearchExt,
};
use memmap2::Mmap;
use pvault_3d::dssp::compute_dssp_secondary_structure_with_gaps;
use pvault_3d::hse::{PerResidue3dQuality, compute_hse_up_counts};
use pvault_3d::nerf::BackboneResidueAtoms;
use pvault_codec::delta_codec::{
    CENTROID_GAP_BYTE, DeltaDecodeContext, decode_record_to_centroid_columns_with_lut_into,
};
use pvault_core::biophysics::pvtopo::types::{
    PVTOPO_N_TERM_INTACT_WINDOW_AA, is_projected_msa_self_copy,
};
use pvault_core::biophysics::pvtopo::{
    CoarseTaxonomy, CrfState, LineageTax6, Loc10Prediction, MemAssoc4Prediction,
    MembraneAssociationKind, MembraneCrossingOrientation, ModalityRegime, PVTOPO_HEADER_BYTES,
    PVTOPO_LOC_MOTIF_THRESHOLD, PVTOPO_MSA_CHANNELS, PVTOPO_NUM_LATENT_CRF_STATES,
    PVTOPO_STRUCT_3D_CHANNELS, PvTopo3dInput, PvTopoError, PvTopoInput, PvTopoMsaInput,
    PvTopoPrediction, PvTopoScratch, PvTopoWeightsProof, PvTopoWeightsView, SubcellularCompartment,
    TopoProteinClass, TopoSortingKind, infer_pvtopo, validate_pvtopo_bytes,
};
use pvault_core::epistasis::FLAT_MSA_GAP_BYTE;
use pvault_core::search::{EValueThreshold, HomologSearchPassMode};
use pvault_core::types::{
    CentroidCol, ClusterId, ClusterMemberRole, Construct, ConstructPos0, ConstructSpan1,
    FrameProjection, P3dChainId, RawClusterMeta, Residue, SecondaryStructure, SeqHash64, SeqId,
    StructureSource, TaxId,
};
use pvault_storage::backend::VaultStorage;
use pvault_storage::p3d::backend::LocalP3dMmapStorage;
use pvault_storage::p3d::format::{CrossTableJoinKey, ResolvedP3dChain};
use pvault_storage::p3d::reader::StructureVaultReader;
use pvault_storage::reader::VaultReader;
use pvault_storage::taxonomy::TaxPvtaxView;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use std::ffi::OsStr;
use std::fs::File;
use std::io::BufRead;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Canonical production `PVTOPO05` (`RM-197`, `A1-V2-Loc10`, 87-ch + 23-state Latent-CS
/// semi-Markov `D_min = 15` CRF + 18-state `*_CS` decode + `LOC10` + `MemAssoc4`, commercial-clean
/// `CC-BY-4.0` training data / `CC-BY-NC-4.0` weights) 5-fold ensemble filename.
pub const CANONICAL_TOPO_MODEL_FILENAME: &str = "pvtopo05_5fold.pvtopo";

/// Environment variable overriding implicit `.pvtopo` model auto-discovery.
pub const PVAULT_TOPO_MODEL_ENV: &str = "PVAULT_TOPO_MODEL";

/// Environment variable explicitly opting out of fail-closed `PVTOPO01` model loading (`1` / `true` / `yes` / `on`).
pub const PVAULT_ALLOW_NO_TOPO_ENV: &str = "PVAULT_ALLOW_NO_TOPO";

/// Maximum aligned homolog rows (including anchor Row `0`) sampled for `PVTOPO01` MSA extraction.
const MAX_PVTOPO_MSA_SAMPLED_ROWS: usize = 512;

/// Maximum secondary homologous clusters inspected during shallow-Neff pooled fallback.
const MAX_PVTOPO_SECONDARY_CLUSTERS: usize = 64;

/// Maximum rows sampled per secondary cluster during shallow-Neff pooled fallback.
const MAX_PVTOPO_ROWS_PER_SECONDARY_CLUSTER: usize = 8;

/// HSE-up normalization denominator (`min(hse_up, 32) / 32.0`).
const PVTOPO_HSE_UP_NORM_DENOM: f32 = 32.0;

/// Minimum exact residue identity (`99%`) required for full-length AFDB 3D input features
/// (`INV-TOPO-NO-NTERM-3D-SHORTCUT-1`).
const PVTOPO_MIN_AFDB_ID_PCT: usize = 99;

/// Closed 1-byte execution policy governing fail-closed `PVTOPO01` loading (`INV-VEP-TOPO-FAIL-CLOSED-1`,
/// `Option<TopoLoadPolicy>` is 1 byte via niche optimization).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum TopoLoadPolicy {
    /// Fail closed unless a validated `.pvtopo` model is explicitly supplied or auto-discovered.
    #[default]
    FailClosed = 1,
    /// Explicitly allow running without a `.pvtopo` model via `--allow-no-topo` / `PVAULT_ALLOW_NO_TOPO=1`
    /// (`0 B` mapped; 1D `SignalP-HMM` + Hessa TM + `RM-177` fallback active). Explicit
    /// `--topo-model` or `PVAULT_TOPO_MODEL` paths STILL fail closed if missing or corrupt.
    AllowMissingByFlag = 2,
}

const _: () = assert!(core::mem::size_of::<TopoLoadPolicy>() == 1);
const _: () = assert!(core::mem::size_of::<Option<TopoLoadPolicy>>() == 1);

impl TopoLoadPolicy {
    /// Parses a raw environment token (`1`, `true`, `yes`, `on`, ASCII case-insensitive).
    #[must_use]
    pub fn parse_allow_no_topo_env(val: Option<&OsStr>) -> bool {
        let Some(s) = val.and_then(OsStr::to_str) else {
            return false;
        };
        let trimmed = s.trim();
        trimmed == "1"
            || trimmed.eq_ignore_ascii_case("true")
            || trimmed.eq_ignore_ascii_case("yes")
            || trimmed.eq_ignore_ascii_case("on")
    }

    /// Resolves execution [`TopoLoadPolicy`] from a CLI `--allow-no-topo` flag and an explicit
    /// `PVAULT_ALLOW_NO_TOPO` environment value without touching process-global state.
    #[inline]
    #[must_use]
    pub fn from_cli_and_env_val(cli_allow_no_topo: bool, env_val: Option<&OsStr>) -> Self {
        if cli_allow_no_topo || Self::parse_allow_no_topo_env(env_val) {
            Self::AllowMissingByFlag
        } else {
            Self::FailClosed
        }
    }

    /// Resolves execution [`TopoLoadPolicy`] from a CLI `--allow-no-topo` flag and the current
    /// `PVAULT_ALLOW_NO_TOPO` process environment variable.
    #[must_use]
    pub fn from_cli_and_env(cli_allow_no_topo: bool) -> Self {
        let env_val = std::env::var_os(PVAULT_ALLOW_NO_TOPO_ENV);
        Self::from_cli_and_env_val(cli_allow_no_topo, env_val.as_deref())
    }
}

/// Canonical validated `PVTOPO01` model metadata exposed on `/api/v1/health`, `/internal/health`,
/// [`crate::service::VaultOverviewDto`], and `pvault inspect`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct TopoModelDescriptor {
    /// Canonical model filename (e.g. `"pvtopo01_v3_a1_5fold.pvtopo"`).
    pub filename: String,
    /// Mapped model snapshot size in bytes.
    pub file_bytes: u64,
    /// Validated wire magic format (`"PVTOPO01"`).
    pub format: String,
    /// Validated wire format version (`1`).
    pub version: u32,
    /// Validated architecture discriminant (`"A1"`).
    pub arch: String,
    /// Per-residue input feature width (`59`).
    pub input_dim: u16,
    /// Backbone convolutional channel width.
    pub channels: u16,
    /// Number of ensemble folds (`1..=5`).
    pub num_members: u8,
    /// Number of CRF states (`13`).
    pub num_states: u8,
}

/// Closed 3-variant runtime `PVTOPO01` availability state surfaced on [`crate::service::VaultService`],
/// [`crate::service::VaultOverviewDto`], `/api/v1/health`, `/internal/health`, and `pvault_vault_overview`
/// (`INV-VEP-TOPO-FAIL-CLOSED-1`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum TopoRuntimeStatus {
    /// Validated `PVTOPO01` ensemble mapped zero-copy read-only.
    Loaded(TopoModelDescriptor),
    /// Intentionally disabled via `--allow-no-topo` / `PVAULT_ALLOW_NO_TOPO=1` (`0 B` mapped).
    DisabledByFlag { reason: String },
    /// Model is absent and has not been explicitly bypassed.
    Missing { reason: String },
}

impl Default for TopoRuntimeStatus {
    fn default() -> Self {
        Self::Missing {
            reason: "Topo model not configured".to_owned(),
        }
    }
}

impl TopoRuntimeStatus {
    /// Returns `true` iff a validated `.pvtopo` model is mapped and ready.
    #[inline]
    #[must_use]
    pub const fn is_loaded(&self) -> bool {
        matches!(self, Self::Loaded(_))
    }

    /// Returns `true` iff topology inference was explicitly disabled via `--allow-no-topo` / `PVAULT_ALLOW_NO_TOPO`.
    #[inline]
    #[must_use]
    pub const fn is_disabled_by_flag(&self) -> bool {
        matches!(self, Self::DisabledByFlag { .. })
    }

    /// Returns `true` iff the service is ready to serve (`Loaded` or explicitly `DisabledByFlag`).
    #[inline]
    #[must_use]
    pub const fn is_ready_to_serve(&self) -> bool {
        matches!(self, Self::Loaded(_) | Self::DisabledByFlag { .. })
    }

    /// Returns the validated [`TopoModelDescriptor`] when [`Self::Loaded`].
    #[inline]
    #[must_use]
    pub const fn descriptor(&self) -> Option<&TopoModelDescriptor> {
        match self {
            Self::Loaded(desc) => Some(desc),
            Self::DisabledByFlag { .. } | Self::Missing { .. } => None,
        }
    }

    /// Canonical wire status string (`"loaded"`, `"disabled_by_flag"`, or `"missing"`).
    #[inline]
    #[must_use]
    pub const fn as_status_str(&self) -> &'static str {
        match self {
            Self::Loaded(_) => "loaded",
            Self::DisabledByFlag { .. } => "disabled_by_flag",
            Self::Missing { .. } => "missing",
        }
    }

    /// Concise single-line summary for server startup logs.
    #[must_use]
    pub fn startup_log_summary(&self) -> String {
        match self {
            Self::Loaded(d) => {
                #[expect(
                    clippy::cast_precision_loss,
                    reason = "Model file byte sizes (~8.5 MiB) fit losslessly in f64 MiB display"
                )]
                let mib = (d.file_bytes as f64) / (1024.0 * 1024.0);
                format!(
                    "loaded ({} v{} {}, {mib:.2} MiB, {} folds, {}ch, {})",
                    d.format, d.version, d.arch, d.num_members, d.channels, d.filename
                )
            }
            Self::DisabledByFlag { reason } => format!("disabled_by_flag (0 B mapped; {reason})"),
            Self::Missing { reason } => format!("missing ({reason})"),
        }
    }
}

/// Non-failing read-only diagnostic `PVTOPO01` probe result emitted by `pvault inspect`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum TopoInspectStatus {
    /// Validated `PVTOPO01` snapshot discovered.
    Loaded(TopoModelDescriptor),
    /// Candidate path exists (or was explicitly requested) but failed validation.
    Invalid { path: String, error: String },
    /// No canonical `.pvtopo` snapshot was found across any probed path.
    NotFound { probed_paths: Vec<String> },
}

/// Cohesive output of fail-closed `PVTOPO01` bundle resolution pairing an optional mapped model
/// with its closed [`TopoRuntimeStatus`].
#[derive(Clone, Debug, Default)]
pub struct ResolvedTopoBundle {
    pub model: Option<Arc<MappedPvTopoModel>>,
    pub status: TopoRuntimeStatus,
}

impl ResolvedTopoBundle {
    /// Constructs a `DisabledByFlag` bundle (`0 B` mapped).
    #[must_use]
    pub fn disabled_by_flag() -> Self {
        Self {
            model: None,
            status: TopoRuntimeStatus::DisabledByFlag {
                reason: "--allow-no-topo / PVAULT_ALLOW_NO_TOPO".to_owned(),
            },
        }
    }

    /// Constructs a `Loaded` bundle from an already-validated [`MappedPvTopoModel`].
    #[must_use]
    pub fn loaded(model: Arc<MappedPvTopoModel>) -> Self {
        let desc = model.descriptor();
        Self {
            model: Some(model),
            status: TopoRuntimeStatus::Loaded(desc),
        }
    }
}

/// Zero-copy read-only `Arc<Mmap>` handle to a validated `PVTOPO01` neural topology &
/// sorting-signal ensemble file.
#[derive(Clone, Debug)]
pub struct MappedPvTopoModel {
    mmap: Arc<Mmap>,
    proof: PvTopoWeightsProof,
    file_bytes: u64,
    filename: String,
    source_path: PathBuf,
}

impl MappedPvTopoModel {
    /// Maps an immutable `.pvtopo` file read-only and performs full fail-closed `PVTOPO01`
    /// validation once upfront (`INV-TOPO-RUST-INFERENCE-1`).
    pub fn open(path: &Path) -> anyhow::Result<Self> {
        let file = File::open(path).map_err(|err| {
            anyhow::anyhow!("Failed to open PVTOPO model '{}': {err}", path.display())
        })?;
        let meta = file.metadata().map_err(|err| {
            anyhow::anyhow!("Failed to stat PVTOPO model '{}': {err}", path.display())
        })?;
        let file_bytes = meta.len();
        if !meta.is_file() || file_bytes < PVTOPO_HEADER_BYTES as u64 {
            anyhow::bail!(
                "PVTOPO model '{}' is not a valid non-empty file ({file_bytes} B)",
                path.display()
            );
        }
        #[expect(
            unsafe_code,
            reason = "Mmap::map over immutable read-only PVTOPO weight file staged atomically via rename"
        )]
        // SAFETY: `.pvtopo` weight files are read-only immutable binary snapshots staged
        // atomically before serving and never modified or truncated in-place while mapped.
        let mmap = unsafe { Mmap::map(&file) }.map_err(|err| {
            anyhow::anyhow!("Failed to mmap PVTOPO model '{}': {err}", path.display())
        })?;
        let proof = validate_pvtopo_bytes(&mmap)
            .map_err(|err| anyhow::anyhow!("Invalid PVTOPO model '{}': {err}", path.display()))?;
        let _view = PvTopoWeightsView::from_validated_bytes(&mmap, proof).map_err(|err| {
            anyhow::anyhow!(
                "Failed to construct validated PVTOPO view for '{}': {err}",
                path.display()
            )
        })?;
        let filename = path
            .file_name()
            .and_then(OsStr::to_str)
            .unwrap_or(CANONICAL_TOPO_MODEL_FILENAME)
            .to_owned();
        Ok(Self {
            mmap: Arc::new(mmap),
            proof,
            file_bytes,
            filename,
            source_path: path.to_path_buf(),
        })
    }

    /// Constructs a `< 1 µs` zero-copy [`PvTopoWeightsView`] over the already-validated mmap.
    #[inline]
    pub fn view(&self) -> Result<PvTopoWeightsView<'_>, PvTopoError> {
        PvTopoWeightsView::from_validated_bytes(&self.mmap, self.proof)
    }

    /// Returns the mapped file size in bytes.
    #[inline]
    #[must_use]
    pub const fn file_bytes(&self) -> u64 {
        self.file_bytes
    }

    /// Returns the basename of the mapped `.pvtopo` snapshot.
    #[inline]
    #[must_use]
    pub fn filename(&self) -> &str {
        &self.filename
    }

    /// Returns the filesystem path from which this `.pvtopo` snapshot was opened.
    #[inline]
    #[must_use]
    pub fn source_path(&self) -> &Path {
        &self.source_path
    }

    /// Returns the validated [`PvTopoWeightsProof`] token.
    #[inline]
    #[must_use]
    pub const fn proof(&self) -> PvTopoWeightsProof {
        self.proof
    }

    /// Builds a serializable [`TopoModelDescriptor`] summarizing this validated model.
    #[must_use]
    pub fn descriptor(&self) -> TopoModelDescriptor {
        let cfg = self.proof.config();
        TopoModelDescriptor {
            filename: self.filename.clone(),
            file_bytes: self.file_bytes,
            format: "PVTOPO05".to_owned(),
            version: cfg.format_version,
            arch: cfg.arch_id.as_str().to_owned(),
            input_dim: u16::try_from(cfg.input_dim).unwrap_or(u16::MAX),
            channels: u16::try_from(cfg.channels).unwrap_or(u16::MAX),
            num_members: u8::try_from(cfg.num_members).unwrap_or(u8::MAX),
            num_states: u8::try_from(PVTOPO_NUM_LATENT_CRF_STATES).unwrap_or(u8::MAX),
        }
    }
}

fn read_env_topo_model() -> Option<PathBuf> {
    std::env::var_os(PVAULT_TOPO_MODEL_ENV)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

/// Builds the canonical deduplicated implicit `.pvtopo` probe path list for one or more base
/// directories (`INV-VEP-TOPO-FAIL-CLOSED-1`):
/// 1. `<dir>/models/pvtopo05_5fold.pvtopo`
/// 2. `<dir>/topo-train-runs/v5-phase-d-5fold/pvtopo05_5fold.pvtopo`
/// 3. `<dir>/pvtopo05_5fold.pvtopo`
#[must_use]
pub fn canonical_topo_probe_paths(base_dirs: &[PathBuf]) -> Vec<PathBuf> {
    let mut out = Vec::with_capacity(base_dirs.len() * 3);
    let mut push_unique = |p: PathBuf| {
        if !out.contains(&p) {
            out.push(p);
        }
    };
    for dir in base_dirs {
        push_unique(dir.join("models").join(CANONICAL_TOPO_MODEL_FILENAME));
        push_unique(
            dir.join("topo-train-runs")
                .join("v5-phase-d-5fold")
                .join(CANONICAL_TOPO_MODEL_FILENAME),
        );
        push_unique(dir.join(CANONICAL_TOPO_MODEL_FILENAME));
    }
    out
}

/// Resolves the `PVTOPO01` model bundle under the exact 5-step fail-closed precedence contract
/// (`INV-VEP-TOPO-FAIL-CLOSED-1`):
/// 1. `explicit_cli_path` (`--topo-model`) — ALWAYS fails closed if missing/corrupt (even under `AllowMissingByFlag`).
/// 2. `env_model_path` (`PVAULT_TOPO_MODEL`, non-empty) — ALWAYS fails closed if missing/corrupt.
/// 3. If `policy == TopoLoadPolicy::AllowMissingByFlag` -> returns [`ResolvedTopoBundle::disabled_by_flag`] (`0 B` mapped).
/// 4. Implicit probe paths in order (`canonical_topo_probe_paths`) — fails closed immediately if an
///    existing candidate file is corrupt, or if none is found.
pub fn resolve_topo_bundle_with_env_and_probe_paths(
    explicit_cli_path: Option<&Path>,
    env_model_path: Option<&Path>,
    policy: TopoLoadPolicy,
    implicit_probe_paths: &[PathBuf],
) -> anyhow::Result<ResolvedTopoBundle> {
    if let Some(path) = explicit_cli_path {
        let model = MappedPvTopoModel::open(path).map_err(|err| {
            anyhow::anyhow!(
                "Explicit --topo-model '{}' failed fail-closed validation (no silent fallthrough): {err}",
                path.display()
            )
        })?;
        return Ok(ResolvedTopoBundle::loaded(Arc::new(model)));
    }

    if let Some(path) = env_model_path.filter(|p| !p.as_os_str().is_empty()) {
        let model = MappedPvTopoModel::open(path).map_err(|err| {
            anyhow::anyhow!(
                "Explicit {PVAULT_TOPO_MODEL_ENV}='{}' failed fail-closed validation (no silent fallthrough): {err}",
                path.display()
            )
        })?;
        return Ok(ResolvedTopoBundle::loaded(Arc::new(model)));
    }

    if policy == TopoLoadPolicy::AllowMissingByFlag {
        return Ok(ResolvedTopoBundle::disabled_by_flag());
    }

    for candidate in implicit_probe_paths {
        if candidate.exists() {
            let model = MappedPvTopoModel::open(candidate).map_err(|err| {
                anyhow::anyhow!(
                    "Auto-discovered Topo model '{}' failed fail-closed validation: {err}. \
                     Replace the corrupt file, pass --topo-model <PATH>, or set --allow-no-topo ({PVAULT_ALLOW_NO_TOPO_ENV}=1).",
                    candidate.display()
                )
            })?;
            return Ok(ResolvedTopoBundle::loaded(Arc::new(model)));
        }
    }

    let tried: Vec<String> = implicit_probe_paths
        .iter()
        .map(|p| p.display().to_string())
        .collect();
    anyhow::bail!(
        "Required PVTOPO05 model '{CANONICAL_TOPO_MODEL_FILENAME}' was not found in probed path(s) [{}]. \
         Provide --topo-model <PATH>, set {PVAULT_TOPO_MODEL_ENV}=<PATH>, stage '{CANONICAL_TOPO_MODEL_FILENAME}' into <vault_dir>/models/, \
         or pass --allow-no-topo ({PVAULT_ALLOW_NO_TOPO_ENV}=1) to fall back to 1D topology heuristics.",
        tried.join(", ")
    )
}

/// Resolves the `PVTOPO01` model bundle reading `PVAULT_TOPO_MODEL` from the environment and probing
/// canonical relative locations beneath `base_dirs` (`INV-VEP-TOPO-FAIL-CLOSED-1`).
pub fn resolve_topo_bundle_for_base_dirs(
    base_dirs: &[PathBuf],
    explicit_cli_path: Option<&Path>,
    policy: TopoLoadPolicy,
) -> anyhow::Result<ResolvedTopoBundle> {
    let env_path = read_env_topo_model();
    let probe_paths = canonical_topo_probe_paths(base_dirs);
    resolve_topo_bundle_with_env_and_probe_paths(
        explicit_cli_path,
        env_path.as_deref(),
        policy,
        &probe_paths,
    )
}

/// Resolves the `PVTOPO01` model bundle beneath a single `base_dir` (`INV-VEP-TOPO-FAIL-CLOSED-1`).
pub fn resolve_topo_bundle_for_base_dir(
    base_dir: &Path,
    explicit_cli_path: Option<&Path>,
    policy: TopoLoadPolicy,
) -> anyhow::Result<ResolvedTopoBundle> {
    resolve_topo_bundle_for_base_dirs(&[base_dir.to_path_buf()], explicit_cli_path, policy)
}

/// Resolves the `PVTOPO01` model bundle relative to a `.pvault` / `.p3d` file's parent directory.
pub fn resolve_topo_bundle_for_vault_path(
    vault_path: &Path,
    explicit_cli_path: Option<&Path>,
    policy: TopoLoadPolicy,
) -> anyhow::Result<ResolvedTopoBundle> {
    let base_dir = vault_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    resolve_topo_bundle_for_base_dir(base_dir, explicit_cli_path, policy)
}

fn inspect_explicit_topo_path(path: &Path) -> TopoInspectStatus {
    match MappedPvTopoModel::open(path) {
        Ok(model) => TopoInspectStatus::Loaded(model.descriptor()),
        Err(err) => {
            if path.exists() {
                TopoInspectStatus::Invalid {
                    path: path.display().to_string(),
                    error: err.to_string(),
                }
            } else {
                TopoInspectStatus::NotFound {
                    probed_paths: vec![path.display().to_string()],
                }
            }
        }
    }
}

/// Pure, non-failing read-only diagnostic `PVTOPO01` prober backing `pvault inspect`.
#[must_use]
pub fn probe_topo_inspect_status_with_env(
    base_dir: &Path,
    explicit_cli_path: Option<&Path>,
    env_model_path: Option<&Path>,
) -> TopoInspectStatus {
    if let Some(path) = explicit_cli_path {
        return inspect_explicit_topo_path(path);
    }
    if let Some(path) = env_model_path.filter(|p| !p.as_os_str().is_empty()) {
        return inspect_explicit_topo_path(path);
    }
    let probed = canonical_topo_probe_paths(&[base_dir.to_path_buf()]);
    for candidate in &probed {
        if candidate.exists() {
            return match MappedPvTopoModel::open(candidate) {
                Ok(model) => TopoInspectStatus::Loaded(model.descriptor()),
                Err(err) => TopoInspectStatus::Invalid {
                    path: candidate.display().to_string(),
                    error: err.to_string(),
                },
            };
        }
    }
    TopoInspectStatus::NotFound {
        probed_paths: probed
            .into_iter()
            .map(|p| p.display().to_string())
            .collect(),
    }
}

/// Non-failing read-only diagnostic `PVTOPO01` prober reading `PVAULT_TOPO_MODEL` from the environment.
#[must_use]
pub fn probe_topo_inspect_status(
    base_dir: &Path,
    explicit_cli_path: Option<&Path>,
) -> TopoInspectStatus {
    let env_path = read_env_topo_model();
    probe_topo_inspect_status_with_env(base_dir, explicit_cli_path, env_path.as_deref())
}

// ============================================================================
// Generic S: VaultStorage Production Feature Extractors (`INV-TOPO-MSA-PARITY-1`,
// `INV-TOPO-NO-NTERM-3D-SHORTCUT-1`) — Zero `pvault-topo-train` Dependency!
// ============================================================================

/// Extracted per-protein 22-channel Ekeberg MSA profile for `PVTOPO01` inference
/// (`INV-TOPO-MSA-PARITY-1`).
#[derive(Clone, Debug)]
pub struct PvTopoMsaFeatures {
    /// Flattened row-major `[seq_len * 22]` tensor:
    /// `[0..20]` Ekeberg-weighted AA freqs, `[20]` Ekeberg-weighted gap frac, `[21]` norm entropy.
    /// Exact `0.0` across all 22 channels whenever `!has_msa_col[c]`.
    pub profile_f32: Vec<f32>,
    /// Per-column `has_msa_col` flags (`|E(c)| >= 2` positively weighted rows).
    pub has_msa_col: Vec<bool>,
    /// Total valid positive-weight rows in the MSA matrix (`>= 1`).
    pub msa_depth: u32,
    /// Exact Ekeberg (2013) `80%`-ID effective depth (`>= 1.0`, finite).
    pub n_eff: f32,
}

impl PvTopoMsaFeatures {
    /// Returns `true` iff at least one residue column has valid MSA support (`|E(c)| >= 2`).
    #[inline]
    #[must_use]
    pub fn has_any_msa_col(&self) -> bool {
        self.has_msa_col.iter().any(|&v| v)
    }
}

/// Extracted strictly full-length commercial-clean `AFDB` 6-channel 3D input features for
/// `PVTOPO01` inference (`INV-TOPO-NO-NTERM-3D-SHORTCUT-1`, NEVER `PDB100`).
#[derive(Clone, Debug)]
pub struct PvTopoAfdb3dFeatures {
    /// Flattened `[seq_len * 6]` channels: `[dssp_h, dssp_e, dssp_c, hse_up_norm, plddt_norm, has_3d_col]`.
    pub features_f32: Vec<f32>,
    /// Per-residue `has_3d_col` flags (`len == seq_len`).
    pub has_3d_col: Vec<bool>,
    /// Mean AFDB `pLDDT` (`0..=100`).
    pub mean_plddt: u8,
}

/// Primary & secondary eukaryotic plastid-bearing NCBI clade IDs (`EukPlastid`).
const EUK_PLASTID_CLADE_IDS: [u32; 7] = [
    33_090, // Viridiplantae
    2_763,  // Rhodophyta
    38_254, // Glaucocystophyceae
    33_634, // Stramenopiles
    3_027,  // Cryptophyceae
    2_830,  // Haptophyta
    2_864,  // Dinophyceae
];

/// Terrabacteria monoderm / Gram-positive NCBI phylum IDs (`BacGramPos`).
const BAC_GRAM_POS_CLADE_IDS: [u32; 3] = [
    1_239,   // Bacillota (Firmicutes)
    201_174, // Actinomycetota (Actinobacteria)
    544_448, // Mycoplasmatota (Tenericutes)
];

const MAX_TAX_PARENT_CLIMB_HOPS: usize = 64;

fn tax_has_ancestor_in(tax_view: &TaxPvtaxView, start_tid: TaxId, targets: &[u32]) -> bool {
    let Some(node) = tax_view.resolve_tax_id(start_tid) else {
        return false;
    };
    let rank = node.euler.start.get();
    for &cid in targets {
        if let Some(tid) = TaxId::new(cid)
            && let Some(iv) = tax_view.euler_interval(tid)
            && iv.start.get() <= rank
            && rank <= iv.end.get()
        {
            return true;
        }
    }
    let mut cur = Some(start_tid);
    for _ in 0..MAX_TAX_PARENT_CLIMB_HOPS {
        let Some(tid) = cur else {
            break;
        };
        if targets.contains(&tid.get()) {
            return true;
        }
        cur = tax_view.resolve_tax_id(tid).and_then(|n| n.parent_tax_id);
    }
    false
}

/// Maps an optional NCBI `TaxId` through `tax.pvtax` into `PVTOPO04`'s closed 6-bucket biological
/// lineage [`LineageTax6`] (`INV-TOPO-V4-LUPI-TAX6-6`), matching `pvault-topo-train` 1:1.
#[must_use]
pub fn resolve_pvtopo_lineage_tax6(
    tax_view: Option<&TaxPvtaxView>,
    tax_id: Option<TaxId>,
) -> LineageTax6 {
    let (Some(tv), Some(tid)) = (tax_view, tax_id) else {
        return LineageTax6::Unknown;
    };
    let Some(node) = tv.resolve_tax_id(tid) else {
        return LineageTax6::Unknown;
    };
    let mut coarse = CoarseTaxonomy::from_superkingdom_id(node.superkingdom_tax_id.map(TaxId::get));
    if coarse == CoarseTaxonomy::Unknown {
        let mut cur = Some(node.tax_id);
        for _ in 0..MAX_TAX_PARENT_CLIMB_HOPS {
            let Some(c_tid) = cur else {
                break;
            };
            let direct = CoarseTaxonomy::from_superkingdom_id(Some(c_tid.get()));
            if direct != CoarseTaxonomy::Unknown {
                coarse = direct;
                break;
            }
            cur = tv.resolve_tax_id(c_tid).and_then(|n| n.parent_tax_id);
        }
    }
    match coarse {
        CoarseTaxonomy::Euk => {
            if tax_has_ancestor_in(tv, node.tax_id, &EUK_PLASTID_CLADE_IDS) {
                LineageTax6::EukPlastid
            } else {
                LineageTax6::EukNonPlastid
            }
        }
        CoarseTaxonomy::Bac => {
            if tax_has_ancestor_in(tv, node.tax_id, &BAC_GRAM_POS_CLADE_IDS) {
                LineageTax6::BacGramPos
            } else {
                LineageTax6::BacGramNeg
            }
        }
        CoarseTaxonomy::Arc => LineageTax6::Arc,
        CoarseTaxonomy::Unknown => LineageTax6::Unknown,
    }
}

/// Maps an optional NCBI `TaxId` through `tax.pvtax` into [`CoarseTaxonomy`].
#[inline]
#[must_use]
pub fn resolve_pvtopo_coarse_taxonomy(
    tax_view: Option<&TaxPvtaxView>,
    tax_id: Option<TaxId>,
) -> CoarseTaxonomy {
    resolve_pvtopo_lineage_tax6(tax_view, tax_id).coarse_taxonomy()
}

struct FlatMsaBuilder {
    l_cols: usize,
    max_rows: usize,
    flat_msa: Vec<u8>,
    row_intact_n_term: Vec<bool>,
    n_rows: usize,
}

impl FlatMsaBuilder {
    fn new(anchor: &[Residue], max_rows: usize) -> Self {
        let l_cols = anchor.len();
        let cap = max_rows.max(1);
        let mut flat_msa = Vec::with_capacity(cap.min(64).saturating_mul(l_cols));
        for &r in anchor {
            let idx = r.as_usize();
            flat_msa.push(if idx < 20 {
                u8::try_from(idx).unwrap_or(FLAT_MSA_GAP_BYTE)
            } else {
                FLAT_MSA_GAP_BYTE
            });
        }
        let mut row_intact_n_term = Vec::with_capacity(cap.min(64));
        row_intact_n_term.push(true);
        Self {
            l_cols,
            max_rows: cap,
            flat_msa,
            row_intact_n_term,
            n_rows: 1,
        }
    }

    fn push_projected_row(&mut self, row: &[u8], intact_n_term: bool) -> bool {
        if self.n_rows >= self.max_rows || row.len() != self.l_cols {
            return false;
        }
        if !row.iter().any(|&b| b < FLAT_MSA_GAP_BYTE) {
            return false;
        }
        self.flat_msa.extend_from_slice(row);
        self.row_intact_n_term.push(intact_n_term);
        self.n_rows += 1;
        true
    }
}

/// Provenance of precomputed homolog cluster hits passed into [`extract_pvtopo_msa_features`],
/// preventing duplicate full-vault homolog searches on orphan or singleton-cluster queries while
/// still running secondary homolog expansion when Stage 0 used an `O(1)` exact-member seed
/// (`INV-TOPO-MSA-PARITY-1`, `INV-VEP-NO-DUP-SEARCH-1`).
#[derive(Copy, Clone, Debug)]
pub enum PvTopoPrecomputedHits<'a> {
    /// No full-vault homolog search has been executed yet; secondary expansion may search.
    Unsearched,
    /// Stage 0 resolved an `O(1)` exact-member cluster seed without running a full-vault homolog
    /// search; secondary homolog expansion runs if the slice contains no secondary clusters.
    ExactMemberSeedOnly(&'a [TransitiveClusterHit]),
    /// Stage 0 already completed an authoritative full-vault Pass-1 homolog search
    /// (`PureFullQueryPass1`); reuse the slice directly (even if empty or 1-element) with zero
    /// duplicate homolog search.
    AuthoritativeFullSearch(&'a [TransitiveClusterHit]),
}

/// Extracts the 22-channel Ekeberg MSA profile for `anchor` from any generic `VaultReader<S>`,
/// reusing `precomputed_hits` when available to avoid duplicate homolog searches and enforcing
/// `universe_mask` tenant/view isolation across both cluster member sampling and secondary search
/// (`INV-TOPO-MSA-PARITY-1`).
#[must_use]
pub fn extract_pvtopo_msa_features<S: VaultStorage>(
    reader: &VaultReader<S>,
    anchor: &[Residue],
    primary_cluster_id: Option<ClusterId>,
    primary_seq_id: Option<SeqId>,
    precomputed_hits: PvTopoPrecomputedHits<'_>,
    universe_mask: Option<&roaring::RoaringBitmap>,
) -> PvTopoMsaFeatures {
    if anchor.is_empty() || !anchor.iter().any(|r| r.as_usize() < 20) {
        return PvTopoMsaFeatures {
            profile_f32: vec![0.0f32; anchor.len() * PVTOPO_MSA_CHANNELS],
            has_msa_col: vec![false; anchor.len()],
            msa_depth: 1,
            n_eff: 1.0,
        };
    }

    let mut builder = FlatMsaBuilder::new(anchor, MAX_PVTOPO_MSA_SAMPLED_ROWS);

    if let Some(cid) = primary_cluster_id {
        append_cluster_members_into(
            reader,
            anchor,
            cid,
            primary_seq_id,
            universe_mask,
            MAX_PVTOPO_MSA_SAMPLED_ROWS.saturating_sub(1),
            &mut builder,
        );
    }

    if builder.n_rows < MAX_PVTOPO_MSA_SAMPLED_ROWS {
        let primary_neff = if builder.n_rows <= 1 {
            1.0
        } else {
            compute_ekeberg_weights_and_neff(&builder.flat_msa, builder.n_rows, builder.l_cols).neff
        };
        if primary_neff < POOLED_EPISTASIS_SHALLOW_NEFF_THRESHOLD {
            append_secondary_clusters(
                reader,
                anchor,
                primary_cluster_id,
                precomputed_hits,
                universe_mask,
                &mut builder,
            );
        }
    }

    summarize_pvtopo_flat_msa(
        &builder.flat_msa,
        &builder.row_intact_n_term,
        builder.n_rows,
        builder.l_cols,
    )
}

fn append_secondary_clusters<S: VaultStorage>(
    reader: &VaultReader<S>,
    anchor: &[Residue],
    primary_cluster_id: Option<ClusterId>,
    precomputed_hits: PvTopoPrecomputedHits<'_>,
    universe_mask: Option<&roaring::RoaringBitmap>,
    builder: &mut FlatMsaBuilder,
) {
    let owned_hits;
    // Reuse authoritative full-vault Pass-1 hits directly (even when empty on orphans or 1-element
    // on shallow singletons — zero duplicate full-vault homolog search). Only run secondary search
    // when Stage 0 did not run a full search (`Unsearched`, or `ExactMemberSeedOnly` carrying only
    // `[primary_cluster_id]` without secondary clusters, `INV-TOPO-MSA-PARITY-1`).
    let hits: &[TransitiveClusterHit] = match precomputed_hits {
        PvTopoPrecomputedHits::AuthoritativeFullSearch(h) => h,
        PvTopoPrecomputedHits::ExactMemberSeedOnly(h)
            if h.iter()
                .any(|hit| Some(hit.cluster_id) != primary_cluster_id) =>
        {
            h
        }
        PvTopoPrecomputedHits::Unsearched | PvTopoPrecomputedHits::ExactMemberSeedOnly(_) => {
            let params = HomologSearchParams {
                min_pct_id: 25,
                min_cov: 50,
                max_e_value: EValueThreshold::new(1e-3),
                pass_mode: HomologSearchPassMode::SinglePassFast,
                centroid_len_policy: CentroidLengthPolicy::StrictNativeBounds,
                candidate_seqs: universe_mask,
                ..HomologSearchParams::default()
            };
            owned_hits = reader.search_homologous_clusters_with_params(anchor, &params);
            &owned_hits
        }
    };
    for hit in hits.iter().take(MAX_PVTOPO_SECONDARY_CLUSTERS) {
        if builder.n_rows >= builder.max_rows {
            break;
        }
        if Some(hit.cluster_id) == primary_cluster_id {
            continue;
        }
        let quota = MAX_PVTOPO_ROWS_PER_SECONDARY_CLUSTER.min(builder.max_rows - builder.n_rows);
        append_cluster_members_into(
            reader,
            anchor,
            hit.cluster_id,
            None,
            universe_mask,
            quota,
            builder,
        );
    }
}

fn append_cluster_members_into<S: VaultStorage>(
    reader: &VaultReader<S>,
    anchor: &[Residue],
    cluster_id: ClusterId,
    skip_seq_id: Option<SeqId>,
    universe_mask: Option<&roaring::RoaringBitmap>,
    quota: usize,
    builder: &mut FlatMsaBuilder,
) {
    if quota == 0 || builder.n_rows >= builder.max_rows {
        return;
    }
    let view = reader.index_view();
    let Some(meta) = view.cluster_meta(cluster_id) else {
        return;
    };
    let Ok(profile) = reader.unpack_centroid_profile(cluster_id) else {
        return;
    };
    let c_len = profile.residues.len();
    if c_len == 0 {
        return;
    }

    let c_to_q = build_centroid_to_anchor_map(anchor, &profile.residues);
    let soa = view.soa_biophys();
    let sampled =
        select_intact_prioritized_members(&meta, skip_seq_id, universe_mask, soa.as_ref(), quota);
    if sampled.is_empty() {
        return;
    }

    let block_bytes = if meta.member_count > 1 {
        let Some(extent) = meta.delta_extent() else {
            return;
        };
        let Ok(bytes) = reader.storage().fetch_extent(extent) else {
            return;
        };
        bytes
    } else {
        bytes::Bytes::new()
    };

    let centroid_u8 = pvault_core::simd::residue_slice_as_u8(&profile.residues);
    let mut col_buf = vec![CENTROID_GAP_BYTE; c_len];
    let mut proj_buf = vec![FLAT_MSA_GAP_BYTE; anchor.len()];

    for (raw_id, intact_n) in sampled {
        if builder.n_rows >= builder.max_rows {
            break;
        }
        let Some(seq_id) = SeqId::new(raw_id) else {
            continue;
        };
        let Some((entry, role)) = view.resolve_cluster_member(cluster_id, &meta, seq_id) else {
            continue;
        };
        let decoded_ok = match role {
            ClusterMemberRole::Centroid => {
                col_buf.copy_from_slice(centroid_u8);
                true
            }
            ClusterMemberRole::DeltaRecord { .. } => {
                if let Some(rec) = role.slice_from_block(&block_bytes) {
                    let ctx = DeltaDecodeContext {
                        tables: &view.header().global_rans_cdfs,
                        luts: reader.decode_luts(),
                        centroid: &profile.residues,
                        col_entropy_bins: &profile.entropy_bins,
                        pct_id_to_centroid: entry.pct_id_to_centroid,
                    };
                    decode_record_to_centroid_columns_with_lut_into(&ctx, rec, &mut col_buf).is_ok()
                } else {
                    false
                }
            }
        };
        if !decoded_ok {
            continue;
        }
        proj_buf.fill(FLAT_MSA_GAP_BYTE);
        for (c_col, &aa) in col_buf.iter().enumerate() {
            let q_col = c_to_q[c_col];
            if q_col != u16::MAX && aa < 20 {
                proj_buf[usize::from(q_col)] = aa;
            }
        }
        // Skip exact or 1-point-mutant self-copies of the anchor row via the shared SSOT predicate
        // (`INV-W1C-TOPO-MSA-PARITY-2`, matching `pvault-topo-train`).
        if is_projected_msa_self_copy(anchor, &proj_buf) {
            continue;
        }
        let _ = builder.push_projected_row(&proj_buf, intact_n);
    }
}

fn build_centroid_to_anchor_map(anchor: &[Residue], centroid: &[Residue]) -> Vec<u16> {
    let mut c_to_q = vec![u16::MAX; centroid.len()];
    if anchor == centroid {
        for (idx, slot) in c_to_q.iter_mut().enumerate() {
            if let Ok(q) = u16::try_from(idx) {
                *slot = q;
            }
        }
        return c_to_q;
    }
    let proj = FrameProjection::<Construct, CentroidCol>::build(anchor, centroid);
    for q_idx in 0..anchor.len() {
        if let Some(q0) = ConstructPos0::try_from_usize(q_idx)
            && let Some(c0) = proj.project_0based(q0)
            && let Ok(q_u16) = u16::try_from(q_idx)
            && let Some(slot) = c_to_q.get_mut(usize::from(c0.get()))
        {
            *slot = q_u16;
        }
    }
    c_to_q
}

fn select_intact_prioritized_members(
    meta: &RawClusterMeta,
    skip_seq_id: Option<SeqId>,
    universe_mask: Option<&roaring::RoaringBitmap>,
    soa: Option<&pvault_core::biophysics::SoaBiophysView<'_>>,
    quota: usize,
) -> Vec<(u32, bool)> {
    let total = meta.member_count as usize;
    if total == 0 || quota == 0 {
        return Vec::new();
    }
    let skip_raw = skip_seq_id.map(SeqId::get);
    let start_id = meta.first_seq_id;
    let mut intact_ids = Vec::new();
    let mut trunc_ids = Vec::new();

    let scan_cap = total.min(4_096);
    for slot in 0..scan_cap {
        let rel = if total <= scan_cap {
            slot
        } else {
            (slot * total) / scan_cap
        };
        let Ok(rel_u32) = u32::try_from(rel) else {
            continue;
        };
        let raw_id = start_id.saturating_add(rel_u32);
        if Some(raw_id) == skip_raw || universe_mask.is_some_and(|u| !u.contains(raw_id)) {
            continue;
        }
        let is_intact = soa.is_none_or(|s| s.has_intact_n_term(raw_id as usize));
        if is_intact {
            intact_ids.push(raw_id);
        } else {
            trunc_ids.push(raw_id);
        }
    }

    let mut out = Vec::with_capacity(quota.min(intact_ids.len() + trunc_ids.len()));
    stride_append(&intact_ids, true, quota, &mut out);
    let rem = quota.saturating_sub(out.len());
    if rem > 0 {
        stride_append(&trunc_ids, false, rem, &mut out);
    }
    out
}

fn stride_append(ids: &[u32], intact: bool, limit: usize, out: &mut Vec<(u32, bool)>) {
    if ids.is_empty() || limit == 0 {
        return;
    }
    let take = ids.len().min(limit);
    for slot in 0..take {
        let idx = if ids.len() <= take {
            slot
        } else {
            (slot * ids.len()) / take
        };
        out.push((ids[idx], intact));
    }
}

/// Summarizes a flat `n_rows × l_cols` MSA matrix into the 22-channel `PVTOPO01` profile tensor
/// strictly obeying `INV-TOPO-MSA-PARITY-1`.
#[must_use]
pub fn summarize_pvtopo_flat_msa(
    flat_msa: &[u8],
    row_intact_n_term: &[bool],
    n_rows: usize,
    l_cols: usize,
) -> PvTopoMsaFeatures {
    let mut profile_f32 = vec![0.0f32; l_cols * PVTOPO_MSA_CHANNELS];
    let mut has_msa_col = vec![false; l_cols];

    if n_rows == 0 || l_cols == 0 {
        return PvTopoMsaFeatures {
            profile_f32,
            has_msa_col,
            msa_depth: 1,
            n_eff: 1.0,
        };
    }

    let mut filtered_msa = Vec::with_capacity(flat_msa.len());
    let mut filtered_intact = Vec::with_capacity(n_rows);
    for r in 0..n_rows {
        let row = &flat_msa[r * l_cols..(r + 1) * l_cols];
        if r == 0 || row.iter().any(|&b| b < FLAT_MSA_GAP_BYTE) {
            filtered_msa.extend_from_slice(row);
            filtered_intact.push(row_intact_n_term.get(r).copied().unwrap_or(true));
        }
    }
    let eff_rows = filtered_intact.len();
    let ekeberg = compute_ekeberg_weights_and_neff(&filtered_msa, eff_rows, l_cols);
    let n_eff = if ekeberg.neff.is_finite() && ekeberg.neff >= 1.0 {
        ekeberg.neff
    } else {
        1.0
    };
    let msa_depth = u32::try_from(eff_rows).unwrap_or(u32::MAX).max(1);
    let inv_log2_20 = 1.0f64 / 20.0f64.log2();

    for c in 0..l_cols {
        let require_intact = c < PVTOPO_N_TERM_INTACT_WINDOW_AA;
        let mut eligible_count = 0usize;
        let mut eligible_w = 0.0f64;
        let mut non_gap_w = 0.0f64;
        let mut aa_w = [0.0f64; 20];

        for r in 0..eff_rows {
            if require_intact && !filtered_intact[r] {
                continue;
            }
            let w = f64::from(ekeberg.weights.get(r).copied().unwrap_or(0.0));
            if !(w.is_finite() && w > 0.0) {
                continue;
            }
            eligible_count += 1;
            eligible_w += w;
            let b = filtered_msa[r * l_cols + c];
            if b < FLAT_MSA_GAP_BYTE {
                aa_w[usize::from(b)] += w;
                non_gap_w += w;
            }
        }

        if eligible_count < 2 || !eligible_w.is_finite() || eligible_w <= 0.0 {
            continue;
        }
        has_msa_col[c] = true;
        let base = c * PVTOPO_MSA_CHANNELS;
        let gap_frac = (1.0 - (non_gap_w / eligible_w)).clamp(0.0, 1.0);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "gap_frac is strictly clamped to [0.0, 1.0] before f32 storage"
        )]
        {
            profile_f32[base + 20] = gap_frac as f32;
        }
        if non_gap_w > 0.0 {
            let inv_ng = 1.0 / non_gap_w;
            let mut entropy_bits = 0.0f64;
            for (a, &w_a) in aa_w.iter().enumerate() {
                if w_a > 0.0 {
                    let p = (w_a * inv_ng).clamp(0.0, 1.0);
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "AA probability p is strictly in [0.0, 1.0] before f32 storage"
                    )]
                    {
                        profile_f32[base + a] = p as f32;
                    }
                    entropy_bits -= p * p.log2();
                }
            }
            let norm_h = (entropy_bits * inv_log2_20).clamp(0.0, 1.0);
            #[expect(
                clippy::cast_possible_truncation,
                reason = "normalized Shannon entropy is strictly clamped to [0.0, 1.0] before f32 storage"
            )]
            {
                profile_f32[base + 21] = norm_h as f32;
            }
        } else {
            profile_f32[base + 20] = 1.0;
            profile_f32[base + 21] = 1.0;
        }
    }

    PvTopoMsaFeatures {
        profile_f32,
        has_msa_col,
        msa_depth,
        n_eff,
    }
}

/// Returns `true` iff `source` is a commercial-clean `AFDB` structure source permitted for
/// `PVTOPO01` 3D channels (`INV-TOPO-NO-NTERM-3D-SHORTCUT-1` — NEVER `WwPdb`!).
#[inline]
#[must_use]
pub const fn is_pvtopo_eligible_afdb_source(source: StructureSource) -> bool {
    matches!(
        source,
        StructureSource::AfdbSwissProt | StructureSource::AfdbProteome
    )
}

/// Extracts strictly full-length commercial-clean `AFDB` 6-channel 3D input features from an
/// already-loaded [`ResolvedP3dChain`] and its reconstructed backbone atoms
/// (`INV-TOPO-NO-NTERM-3D-SHORTCUT-1`: `span_start == 0`, zero gaps, exact length match,
/// `>= 99%` exact residue identity, NEVER `WwPdb`).
#[must_use]
pub fn extract_pvtopo_afdb_3d_features_from_chain(
    chain: &ResolvedP3dChain,
    atoms: &[BackboneResidueAtoms],
    precursor: &[Residue],
) -> Option<PvTopoAfdb3dFeatures> {
    if !is_pvtopo_eligible_afdb_source(chain.source) {
        return None;
    }
    let len = precursor.len();
    if len == 0
        || chain.span.start().as_usize() != 0
        || !chain.ensemble.state0.gap_runs.is_empty()
        || chain.residues.len() != len
        || atoms.len() != len
    {
        return None;
    }
    let matches = chain
        .residues
        .iter()
        .zip(precursor.iter())
        .filter(|&(a, b)| a == b)
        .count();
    if matches.saturating_mul(100) < len.saturating_mul(PVTOPO_MIN_AFDB_ID_PCT) {
        return None;
    }

    let dssp = compute_dssp_secondary_structure_with_gaps(atoms, None, &[]);
    let hse_up = compute_hse_up_counts(atoms);
    let quality = chain.quality_track();
    let plddt_slice = match quality {
        PerResidue3dQuality::PredictedPlddt(q) if q.len() >= len => Some(q),
        _ => None,
    };

    let mut features_f32 = vec![0.0f32; len * PVTOPO_STRUCT_3D_CHANNELS];
    let mut has_3d_col = vec![false; len];
    let mut plddt_sum = 0u64;
    let mut plddt_cnt = 0u64;

    for i in 0..len {
        let ca = atoms[i].ca;
        if !(ca[0].is_finite() && ca[1].is_finite() && ca[2].is_finite()) {
            continue;
        }
        let ss = dssp
            .states
            .get(i)
            .copied()
            .unwrap_or(SecondaryStructure::Loop);
        let (dh, de, dc) = match ss {
            SecondaryStructure::Helix => (1.0f32, 0.0f32, 0.0f32),
            SecondaryStructure::Sheet => (0.0f32, 1.0f32, 0.0f32),
            SecondaryStructure::Loop | SecondaryStructure::Turn => (0.0f32, 0.0f32, 1.0f32),
        };
        let hse_val =
            f32::from(hse_up.get(i).copied().unwrap_or(0).min(32)) / PVTOPO_HSE_UP_NORM_DENOM;
        let raw_plddt = plddt_slice
            .map_or(chain.mean_plddt.unwrap_or(0), |s| s[i])
            .min(100);
        let plddt_norm = f32::from(raw_plddt) / 100.0;

        let base = i * PVTOPO_STRUCT_3D_CHANNELS;
        features_f32[base] = dh;
        features_f32[base + 1] = de;
        features_f32[base + 2] = dc;
        features_f32[base + 3] = hse_val;
        features_f32[base + 4] = plddt_norm;
        features_f32[base + 5] = 1.0;
        has_3d_col[i] = true;
        plddt_sum += u64::from(raw_plddt);
        plddt_cnt += 1;
    }

    if plddt_cnt == 0 {
        return None;
    }
    let mean_plddt = u8::try_from((plddt_sum / plddt_cnt).min(100)).unwrap_or(100);
    Some(PvTopoAfdb3dFeatures {
        features_f32,
        has_3d_col,
        mean_plddt,
    })
}

/// Resolves and extracts strictly full-length commercial-clean `AFDB` 6-channel 3D features for
/// `precursor` from any generic `StructureVaultReader<S>` (`INV-TOPO-NO-NTERM-3D-SHORTCUT-1`).
#[must_use]
pub fn extract_pvtopo_afdb_3d_features<S: VaultStorage>(
    p3d: &StructureVaultReader<S>,
    accession: Option<&str>,
    precursor: &[Residue],
    seq_hash: SeqHash64,
) -> Option<PvTopoAfdb3dFeatures> {
    let mut candidates: Vec<P3dChainId> = Vec::new();
    let mut push_unique = |cid: P3dChainId| {
        if !candidates.contains(&cid) {
            candidates.push(cid);
        }
    };
    for cid in p3d.resolve_join(CrossTableJoinKey::BySeqHash(seq_hash)) {
        push_unique(cid);
    }
    if let Some(acc) = accession.filter(|s| !s.is_empty()) {
        for cid in p3d.resolve_join(CrossTableJoinKey::ByAccession(acc)) {
            push_unique(cid);
        }
        let view = p3d.index_view();
        if view.has_ref_seq_sub_arena() {
            for raw_cid in view.chain_ids_for_ref_accession(acc) {
                if let Some(cid) = P3dChainId::new(raw_cid) {
                    push_unique(cid);
                }
            }
        }
    }
    if candidates.is_empty() {
        return None;
    }
    let view = p3d.index_view();
    let soa = view.soa_3d();
    let mut afdb_cands: Vec<(u8, u16, u32, P3dChainId)> = Vec::new();
    for cid in candidates {
        let c_idx = cid.get() as usize;
        let Some(entry) = view.chain_entry(cid) else {
            continue;
        };
        let src = soa.source(c_idx).unwrap_or(StructureSource::AfdbSwissProt);
        if is_pvtopo_eligible_afdb_source(src) {
            let mean_p = soa.predicted_mean_plddt_at(c_idx).unwrap_or(0);
            afdb_cands.push((mean_p, entry.span_len, cid.get(), cid));
        }
    }
    afdb_cands.sort_unstable_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    for &(_, _, _, cid) in afdb_cands.iter().take(4) {
        let Ok(chain) = p3d.load_chain(cid) else {
            continue;
        };
        if !is_pvtopo_eligible_afdb_source(chain.source) || chain.span.start().as_usize() > 0 {
            continue;
        }
        let Ok(atoms) = chain.ensemble.state0.reconstruct_full(&chain.residues) else {
            continue;
        };
        if let Some(feats) = extract_pvtopo_afdb_3d_features_from_chain(&chain, &atoms, precursor) {
            return Some(feats);
        }
    }
    None
}

// ============================================================================
// Standalone Pure `PVTOPO05` Prediction Service (`RM-199`, `E62` Part 1,
// `INV-TOPO-STANDALONE-SURFACE-1`) — Zero `pvault-audit` Dependency!
// ============================================================================

/// Minimum sequence length in residues required for calibrated `PVTOPO05` inference (`19 aa`).
/// Sequences shorter than `MIN_PVTOPO_SEQ_LEN` are emitted gracefully per record as
/// [`TopoRecordStatusDto::SkippedTooShort`] rather than aborting multi-sequence batches.
pub const MIN_PVTOPO_SEQ_LEN: usize = 19;

/// Hard upper sequence length ceiling supported by `PVTOPO05` (`65,535 aa`, matching `u16::MAX`).
pub const MAX_PVTOPO_SEQ_LEN: usize = u16::MAX as usize;

/// Maximum sequence count per bounded CLI streaming chunk (`INV-1`).
pub const CLI_TOPO_CHUNK_MAX_SEQS: usize = 128;

/// Maximum cumulative residue budget per bounded CLI streaming chunk (`INV-1`).
pub const CLI_TOPO_CHUNK_MAX_RESIDUES: usize = 131_072;

/// Maximum residue capacity retained in the thread-local [`PvTopoScratch`] pool (`1,024 aa`,
/// `<= ~2.5 MiB` per worker thread) so outlier ultra-long chains never pin worker RAM.
const STANDALONE_PVTOPO_TLS_MAX_LEN: usize = 1_024;

/// Maximum top homolog clusters inspected when voting on `Auto` lineage consensus.
const MAX_LINEAGE_VOTE_CLUSTERS: usize = 8;

thread_local! {
    static STANDALONE_TLS_PVTOPO_SCRATCH: RefCell<PvTopoScratch> =
        RefCell::new(PvTopoScratch::new());
}

fn with_standalone_pvtopo_scratch<R>(f: impl FnOnce(&mut PvTopoScratch) -> R) -> R {
    STANDALONE_TLS_PVTOPO_SCRATCH.with(|cell| {
        if let Ok(mut guard) = cell.try_borrow_mut() {
            let out = f(&mut guard);
            guard.shrink_if_oversized(STANDALONE_PVTOPO_TLS_MAX_LEN);
            out
        } else {
            let mut local = PvTopoScratch::new();
            f(&mut local)
        }
    })
}

const fn default_true() -> bool {
    true
}

#[inline]
fn round_prob_3dp(raw: f32) -> f32 {
    if !raw.is_finite() {
        return 0.0;
    }
    let clamped = raw.clamp(0.0, 1.0);
    #[expect(
        clippy::cast_possible_truncation,
        reason = "clamped [0.0, 1.0] rounded to 3dp fits losslessly in f32"
    )]
    {
        ((f64::from(clamped) * 1_000.0).round() / 1_000.0) as f32
    }
}

/// Closed 1-byte standalone `PVTOPO05` inference modality selector (`Option == 1 B`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum TopoInferenceMode {
    /// Automatically selects the highest available modality (`1D+MSA+3D` -> `1D+MSA` -> `1D+3D` -> `1D`).
    #[default]
    #[serde(rename = "auto")]
    Auto = 1,
    /// Pure 1D sequence-only inference (100% vault-free).
    #[serde(rename = "1d")]
    Seq1d = 2,
    /// Explicit `1D+MSA` inference; fails closed if no primary `.pvault` is attached.
    #[serde(rename = "msa")]
    Msa = 3,
    /// Explicit `1D+MSA+3D` inference; fails closed unless both `.pvault` and `.p3d` are attached.
    #[serde(rename = "trimodal")]
    Trimodal = 4,
}

const _: () = assert!(core::mem::size_of::<TopoInferenceMode>() == 1);
const _: () = assert!(core::mem::size_of::<Option<TopoInferenceMode>>() == 1);

impl TopoInferenceMode {
    /// Canonical lowercase wire label (`"auto"`, `"1d"`, `"msa"`, `"trimodal"`).
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Seq1d => "1d",
            Self::Msa => "msa",
            Self::Trimodal => "trimodal",
        }
    }

    /// Parses a case-insensitive mode token (`auto`, `1d`/`seq1d`, `msa`, `trimodal`/`3d`).
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "1d" | "seq1d" | "seq_1d" => Some(Self::Seq1d),
            "msa" | "1d_msa" | "1d+msa" => Some(Self::Msa),
            "trimodal" | "1d_msa_3d" | "1d+msa+3d" => Some(Self::Trimodal),
            _ => None,
        }
    }
}

/// Closed 1-byte vault homolog-search execution budget (`Option == 1 B`, `INV-2` / `INV-4`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum TopoVaultSearchPolicy {
    /// Full homolog retrieval: exact-sequence lookup first, then single `SinglePassFast` fallback.
    #[default]
    AllowFullVaultSearch = 1,
    /// Strictly $O(1)$ exact-sequence lookup + primary-cluster MSA sampling; never invokes full-vault search.
    ExactLookupOnly = 2,
}

const _: () = assert!(core::mem::size_of::<TopoVaultSearchPolicy>() == 1);
const _: () = assert!(core::mem::size_of::<Option<TopoVaultSearchPolicy>>() == 1);

/// Closed 1-byte requested lineage input (`Option == 1 B`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum TopoLineageInput {
    #[default]
    Auto = 1,
    Unknown = 2,
    EukNonPlastid = 3,
    EukPlastid = 4,
    BacGramNeg = 5,
    BacGramPos = 6,
    Arc = 7,
}

const _: () = assert!(core::mem::size_of::<TopoLineageInput>() == 1);
const _: () = assert!(core::mem::size_of::<Option<TopoLineageInput>>() == 1);

impl TopoLineageInput {
    /// Canonical lowercase wire label.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Unknown => "unknown",
            Self::EukNonPlastid => "euk_non_plastid",
            Self::EukPlastid => "euk_plastid",
            Self::BacGramNeg => "bac_gram_neg",
            Self::BacGramPos => "bac_gram_pos",
            Self::Arc => "arc",
        }
    }

    /// Parses canonical wire strings or ergonomic CLI aliases (`euk`, `plant`, `gram_neg`, `gram_pos`, `archaea`).
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "unknown" | "unk" => Some(Self::Unknown),
            "euk" | "eukarya" | "eukaryote" | "euk_non_plastid" | "euk-non-plastid" => {
                Some(Self::EukNonPlastid)
            }
            "plant" | "plastid" | "euk_plastid" | "euk-plastid" => Some(Self::EukPlastid),
            "gram_neg" | "gram-neg" | "bac_gram_neg" | "bac-gram-neg" | "diderm" => {
                Some(Self::BacGramNeg)
            }
            "gram_pos" | "gram-pos" | "bac_gram_pos" | "bac-gram-pos" | "monoderm" => {
                Some(Self::BacGramPos)
            }
            "arc" | "archaea" | "archaeon" => Some(Self::Arc),
            _ => None,
        }
    }

    /// Maps explicit non-`Auto` overrides directly to [`LineageTax6`].
    #[inline]
    #[must_use]
    pub const fn explicit_lineage(self) -> Option<LineageTax6> {
        match self {
            Self::Auto => None,
            Self::Unknown => Some(LineageTax6::Unknown),
            Self::EukNonPlastid => Some(LineageTax6::EukNonPlastid),
            Self::EukPlastid => Some(LineageTax6::EukPlastid),
            Self::BacGramNeg => Some(LineageTax6::BacGramNeg),
            Self::BacGramPos => Some(LineageTax6::BacGramPos),
            Self::Arc => Some(LineageTax6::Arc),
        }
    }
}

/// Closed 1-byte resolved biological lineage emitted on prediction outputs (`Auto` unrepresentable).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum TopoLineageDto {
    Unknown = 1,
    EukNonPlastid = 2,
    EukPlastid = 3,
    BacGramNeg = 4,
    BacGramPos = 5,
    Arc = 6,
}

const _: () = assert!(core::mem::size_of::<TopoLineageDto>() == 1);
const _: () = assert!(core::mem::size_of::<Option<TopoLineageDto>>() == 1);

impl TopoLineageDto {
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Unknown => "unknown",
            Self::EukNonPlastid => "euk_non_plastid",
            Self::EukPlastid => "euk_plastid",
            Self::BacGramNeg => "bac_gram_neg",
            Self::BacGramPos => "bac_gram_pos",
            Self::Arc => "arc",
        }
    }
}

impl From<LineageTax6> for TopoLineageDto {
    #[inline]
    fn from(v: LineageTax6) -> Self {
        match v {
            LineageTax6::Unknown => Self::Unknown,
            LineageTax6::EukNonPlastid => Self::EukNonPlastid,
            LineageTax6::EukPlastid => Self::EukPlastid,
            LineageTax6::BacGramNeg => Self::BacGramNeg,
            LineageTax6::BacGramPos => Self::BacGramPos,
            LineageTax6::Arc => Self::Arc,
        }
    }
}

/// Closed 1-byte effective inference modality regime emitted per record (`Option == 1 B`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum TopoEffectiveRegimeDto {
    #[serde(rename = "1d")]
    Seq1d = 1,
    #[serde(rename = "1d_msa")]
    Seq1dMsa = 2,
    #[serde(rename = "1d_3d")]
    Seq1d3d = 3,
    #[serde(rename = "1d_msa_3d")]
    Seq1dMsa3d = 4,
}

const _: () = assert!(core::mem::size_of::<TopoEffectiveRegimeDto>() == 1);
const _: () = assert!(core::mem::size_of::<Option<TopoEffectiveRegimeDto>>() == 1);

impl TopoEffectiveRegimeDto {
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Seq1d => "1d",
            Self::Seq1dMsa => "1d_msa",
            Self::Seq1d3d => "1d_3d",
            Self::Seq1dMsa3d => "1d_msa_3d",
        }
    }
}

impl From<ModalityRegime> for TopoEffectiveRegimeDto {
    #[inline]
    fn from(r: ModalityRegime) -> Self {
        match r {
            ModalityRegime::Seq1dOnly => Self::Seq1d,
            ModalityRegime::Seq1dMsa => Self::Seq1dMsa,
            ModalityRegime::Seq1d3d => Self::Seq1d3d,
            ModalityRegime::Seq1dMsa3d => Self::Seq1dMsa3d,
        }
    }
}

/// Closed 1-byte per-record prediction status (`Option == 1 B`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum TopoRecordStatusDto {
    Ok = 1,
    SkippedTooShort = 2,
}

const _: () = assert!(core::mem::size_of::<TopoRecordStatusDto>() == 1);
const _: () = assert!(core::mem::size_of::<Option<TopoRecordStatusDto>>() == 1);

impl TopoRecordStatusDto {
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::SkippedTooShort => "skipped_too_short",
        }
    }
}

/// Closed 1-byte `PVTOPO05` 8-class primary protein topology/sorting class (`Option == 1 B`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum TopoProteinClassDto {
    Globular = 1,
    SecSpi = 2,
    SecSpii = 3,
    Tat = 4,
    Mtp = 5,
    Ctp = 6,
    AlphaTm = 7,
    BetaOmp = 8,
}

const _: () = assert!(core::mem::size_of::<TopoProteinClassDto>() == 1);
const _: () = assert!(core::mem::size_of::<Option<TopoProteinClassDto>>() == 1);

impl TopoProteinClassDto {
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Globular => "globular",
            Self::SecSpi => "sec_spi",
            Self::SecSpii => "sec_spii",
            Self::Tat => "tat",
            Self::Mtp => "mtp",
            Self::Ctp => "ctp",
            Self::AlphaTm => "alpha_tm",
            Self::BetaOmp => "beta_omp",
        }
    }

    /// Human-readable DeepTMHMM/SignalP display tag (e.g. `"AlphaTM"`, `"Sec/SPI"`, `"Globular"`).
    #[inline]
    #[must_use]
    pub const fn display_label(self) -> &'static str {
        match self {
            Self::Globular => "Globular",
            Self::SecSpi => "Sec/SPI",
            Self::SecSpii => "Sec/SPII",
            Self::Tat => "Tat",
            Self::Mtp => "mTP",
            Self::Ctp => "cTP",
            Self::AlphaTm => "AlphaTM",
            Self::BetaOmp => "BetaOMP",
        }
    }
}

impl From<TopoProteinClass> for TopoProteinClassDto {
    #[inline]
    fn from(c: TopoProteinClass) -> Self {
        match c {
            TopoProteinClass::Globular => Self::Globular,
            TopoProteinClass::SecSpi => Self::SecSpi,
            TopoProteinClass::SecSpii => Self::SecSpii,
            TopoProteinClass::Tat => Self::Tat,
            TopoProteinClass::Mtp => Self::Mtp,
            TopoProteinClass::Ctp => Self::Ctp,
            TopoProteinClass::AlphaTm => Self::AlphaTm,
            TopoProteinClass::BetaOmp => Self::BetaOmp,
        }
    }
}

/// Closed 1-byte N-terminal sorting signal class (`Option == 1 B`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum TopoSortingKindDto {
    SecSpi = 1,
    SecSpii = 2,
    Tat = 3,
    Mtp = 4,
    Ctp = 5,
}

const _: () = assert!(core::mem::size_of::<TopoSortingKindDto>() == 1);
const _: () = assert!(core::mem::size_of::<Option<TopoSortingKindDto>>() == 1);

impl TopoSortingKindDto {
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SecSpi => "sec_spi",
            Self::SecSpii => "sec_spii",
            Self::Tat => "tat",
            Self::Mtp => "mtp",
            Self::Ctp => "ctp",
        }
    }

    #[inline]
    #[must_use]
    pub const fn display_label(self) -> &'static str {
        match self {
            Self::SecSpi => "Sec/SPI",
            Self::SecSpii => "Sec/SPII",
            Self::Tat => "Tat",
            Self::Mtp => "mTP",
            Self::Ctp => "cTP",
        }
    }
}

impl From<TopoSortingKind> for TopoSortingKindDto {
    #[inline]
    fn from(k: TopoSortingKind) -> Self {
        match k {
            TopoSortingKind::SecSpi => Self::SecSpi,
            TopoSortingKind::SecSpii => Self::SecSpii,
            TopoSortingKind::Tat => Self::Tat,
            TopoSortingKind::Mtp => Self::Mtp,
            TopoSortingKind::Ctp => Self::Ctp,
        }
    }
}

/// Closed 1-byte membrane crossing orientation (`Option == 1 B`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum TopoCrossingOrientationDto {
    InToOut = 1,
    OutToIn = 2,
}

const _: () = assert!(core::mem::size_of::<TopoCrossingOrientationDto>() == 1);
const _: () = assert!(core::mem::size_of::<Option<TopoCrossingOrientationDto>>() == 1);

impl TopoCrossingOrientationDto {
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InToOut => "in_to_out",
            Self::OutToIn => "out_to_in",
        }
    }
}

impl From<MembraneCrossingOrientation> for TopoCrossingOrientationDto {
    #[inline]
    fn from(o: MembraneCrossingOrientation) -> Self {
        match o {
            MembraneCrossingOrientation::InToOut => Self::InToOut,
            MembraneCrossingOrientation::OutToIn => Self::OutToIn,
        }
    }
}

/// Closed 1-byte `PVTOPO05` 10-compartment subcellular localization enum (wire-identical to
/// `SubcellularCompartmentDto` without introducing a `pvault-audit` dependency).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum TopoCompartmentDto {
    Cytoplasm = 1,
    Nucleus = 2,
    Extracellular = 3,
    CellMembrane = 4,
    Mitochondrion = 5,
    Plastid = 6,
    Er = 7,
    Golgi = 8,
    LysosomeVacuole = 9,
    Peroxisome = 10,
}

const _: () = assert!(core::mem::size_of::<TopoCompartmentDto>() == 1);
const _: () = assert!(core::mem::size_of::<Option<TopoCompartmentDto>>() == 1);

impl TopoCompartmentDto {
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cytoplasm => "cytoplasm",
            Self::Nucleus => "nucleus",
            Self::Extracellular => "extracellular",
            Self::CellMembrane => "cell_membrane",
            Self::Mitochondrion => "mitochondrion",
            Self::Plastid => "plastid",
            Self::Er => "er",
            Self::Golgi => "golgi",
            Self::LysosomeVacuole => "lysosome_vacuole",
            Self::Peroxisome => "peroxisome",
        }
    }
}

impl From<SubcellularCompartment> for TopoCompartmentDto {
    #[inline]
    fn from(c: SubcellularCompartment) -> Self {
        match c {
            SubcellularCompartment::Cytoplasm => Self::Cytoplasm,
            SubcellularCompartment::Nucleus => Self::Nucleus,
            SubcellularCompartment::Extracellular => Self::Extracellular,
            SubcellularCompartment::CellMembrane => Self::CellMembrane,
            SubcellularCompartment::Mitochondrion => Self::Mitochondrion,
            SubcellularCompartment::Plastid => Self::Plastid,
            SubcellularCompartment::Er => Self::Er,
            SubcellularCompartment::Golgi => Self::Golgi,
            SubcellularCompartment::LysosomeVacuole => Self::LysosomeVacuole,
            SubcellularCompartment::Peroxisome => Self::Peroxisome,
        }
    }
}

/// Closed 1-byte `PVTOPO05` 4-class `DeepLoc 2.1` membrane association enum (wire-identical to
/// `MembraneAssociationKindDto` without introducing a `pvault-audit` dependency).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum TopoMembraneAssocDto {
    Soluble = 1,
    Transmembrane = 2,
    Peripheral = 3,
    LipidAnchored = 4,
}

const _: () = assert!(core::mem::size_of::<TopoMembraneAssocDto>() == 1);
const _: () = assert!(core::mem::size_of::<Option<TopoMembraneAssocDto>>() == 1);

impl TopoMembraneAssocDto {
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Soluble => "soluble",
            Self::Transmembrane => "transmembrane",
            Self::Peripheral => "peripheral",
            Self::LipidAnchored => "lipid_anchored",
        }
    }
}

impl From<MembraneAssociationKind> for TopoMembraneAssocDto {
    #[inline]
    fn from(k: MembraneAssociationKind) -> Self {
        match k {
            MembraneAssociationKind::Soluble => Self::Soluble,
            MembraneAssociationKind::Transmembrane => Self::Transmembrane,
            MembraneAssociationKind::Peripheral => Self::Peripheral,
            MembraneAssociationKind::LipidAnchored => Self::LipidAnchored,
        }
    }
}

/// Named amino-acid sequence input for standalone `PVTOPO05` prediction (`POST /api/v1/topo`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct TopoSequenceInputDto {
    pub id: String,
    pub sequence: String,
}

/// Request payload for `POST /api/v1/topo` (`INV-TOPO-STANDALONE-SURFACE-1`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct TopoPredictRequestDto {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fasta: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sequences: Vec<TopoSequenceInputDto>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vault: Option<String>,
    #[serde(default)]
    pub mode: TopoInferenceMode,
    #[serde(default)]
    pub lineage: TopoLineageInput,
    #[serde(default = "default_true")]
    pub include_3line: bool,
}

impl Default for TopoPredictRequestDto {
    fn default() -> Self {
        Self {
            fasta: None,
            sequences: Vec::new(),
            vault: None,
            mode: TopoInferenceMode::Auto,
            lineage: TopoLineageInput::Auto,
            include_3line: true,
        }
    }
}

/// Decoded 1-based closed transmembrane α-helix or β-OMP strand span.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct TopoSpanDto {
    pub start_1based: u16,
    pub end_1based: u16,
    pub orientation: TopoCrossingOrientationDto,
}

/// Decoded N-terminal sorting signal and 1-based cleavage end coordinate (`1..=cleavage_end`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct TopoSortingSignalDto {
    pub kind: TopoSortingKindDto,
    pub cleavage_end: u16,
}

/// Calibrated sequence-level 8-class `PVTOPO05` posteriors in `[0.0, 1.0]`.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct TopoClassPosteriorsDto {
    pub globular: f32,
    pub sec_spi: f32,
    pub sec_spii: f32,
    pub tat: f32,
    pub mtp: f32,
    pub ctp: f32,
    pub alpha_tm: f32,
    pub beta_omp: f32,
}

impl TopoClassPosteriorsDto {
    #[must_use]
    pub fn from_raw(raw: &[f32; 8]) -> Self {
        Self {
            globular: round_prob_3dp(raw[TopoProteinClass::Globular as usize]),
            sec_spi: round_prob_3dp(raw[TopoProteinClass::SecSpi as usize]),
            sec_spii: round_prob_3dp(raw[TopoProteinClass::SecSpii as usize]),
            tat: round_prob_3dp(raw[TopoProteinClass::Tat as usize]),
            mtp: round_prob_3dp(raw[TopoProteinClass::Mtp as usize]),
            ctp: round_prob_3dp(raw[TopoProteinClass::Ctp as usize]),
            alpha_tm: round_prob_3dp(raw[TopoProteinClass::AlphaTm as usize]),
            beta_omp: round_prob_3dp(raw[TopoProteinClass::BetaOmp as usize]),
        }
    }
}

/// Calibrated probability and optional 1-based attention motif span for one `LOC10` compartment.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct TopoCompartmentScoreDto {
    pub compartment: TopoCompartmentDto,
    pub probability: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub motif_span: Option<ConstructSpan1>,
}

/// Calibrated probability for one `DeepLoc 2.1` membrane association class.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct TopoMembraneAssocScoreDto {
    pub kind: TopoMembraneAssocDto,
    pub probability: f32,
}

/// Calibrated `PVTOPO05` 10-compartment subcellular localization (`LOC10`) and 4-class
/// `DeepLoc 2.1` membrane association (`MemAssoc4`) prediction block.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct TopoSubcellularLocDto {
    pub top_compartments: Vec<TopoCompartmentScoreDto>,
    pub primary_membrane_association: TopoMembraneAssocDto,
    pub primary_membrane_association_probability: f32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub compartments: Vec<TopoCompartmentScoreDto>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub membrane_associations: Vec<TopoMembraneAssocScoreDto>,
}

impl TopoSubcellularLocDto {
    /// Builds a lossless calibrated [`Self`] from `PVTOPO05` `loc10` and `mem_assoc4` outputs.
    #[must_use]
    pub fn from_pvtopo_predictions(
        loc10: &Loc10Prediction,
        mem_assoc4: &MemAssoc4Prediction,
        seq_len: usize,
    ) -> Self {
        let mut compartments = Vec::with_capacity(SubcellularCompartment::ALL.len());
        for c in SubcellularCompartment::ALL {
            let raw_p = loc10.prob(c);
            let p_clamped = if raw_p.is_finite() {
                raw_p.clamp(0.0, 1.0)
            } else {
                0.0
            };
            let motif_span = if p_clamped >= PVTOPO_LOC_MOTIF_THRESHOLD {
                loc10.motif_span(c).and_then(|ms| {
                    let s1 = u16::try_from(ms.start_1based).ok()?;
                    let e1 = u16::try_from(ms.end_1based).ok()?;
                    if usize::from(e1) > seq_len {
                        return None;
                    }
                    ConstructSpan1::from_raw_1based(s1, e1)
                })
            } else {
                None
            };
            compartments.push(TopoCompartmentScoreDto {
                compartment: TopoCompartmentDto::from(c),
                probability: round_prob_3dp(p_clamped),
                motif_span,
            });
        }

        let mut ranked = compartments.clone();
        ranked.sort_by(|a, b| {
            b.probability
                .total_cmp(&a.probability)
                .then_with(|| a.compartment.cmp(&b.compartment))
        });
        let mut top_compartments: Vec<TopoCompartmentScoreDto> = ranked
            .iter()
            .filter(|entry| entry.probability >= PVTOPO_LOC_MOTIF_THRESHOLD)
            .cloned()
            .collect();
        if top_compartments.is_empty()
            && let Some(best) = ranked.into_iter().next()
        {
            top_compartments.push(best);
        }

        let mut membrane_associations = Vec::with_capacity(MembraneAssociationKind::ALL.len());
        let mut best_mem = TopoMembraneAssocDto::Soluble;
        let mut best_raw = -1.0_f32;
        for kind in MembraneAssociationKind::ALL {
            let raw_p = mem_assoc4.prob(kind);
            let p_clamped = if raw_p.is_finite() {
                raw_p.clamp(0.0, 1.0)
            } else {
                0.0
            };
            let dto_kind = TopoMembraneAssocDto::from(kind);
            if p_clamped > best_raw {
                best_raw = p_clamped;
                best_mem = dto_kind;
            }
            membrane_associations.push(TopoMembraneAssocScoreDto {
                kind: dto_kind,
                probability: round_prob_3dp(p_clamped),
            });
        }

        Self {
            top_compartments,
            primary_membrane_association: best_mem,
            primary_membrane_association_probability: round_prob_3dp(best_raw.max(0.0)),
            compartments,
            membrane_associations,
        }
    }
}

/// Per-sequence standalone `PVTOPO05` prediction result.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct TopoRecordPredictionDto {
    pub id: String,
    pub seq_len: u32,
    pub status: TopoRecordStatusDto,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effective_regime: Option<TopoEffectiveRegimeDto>,
    pub effective_lineage: TopoLineageDto,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub primary_class: Option<TopoProteinClassDto>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub class_confidence: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub class_posteriors: Option<TopoClassPosteriorsDto>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sorting_signal: Option<TopoSortingSignalDto>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub alpha_tm_spans: Vec<TopoSpanDto>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub beta_omp_spans: Vec<TopoSpanDto>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub topology_3line: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subcellular_localization: Option<TopoSubcellularLocDto>,
}

/// Top-level response payload emitted by standalone `PVTOPO05` batch prediction (`POST /api/v1/topo`
/// and `pvault topo --format json`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct TopoPredictResponseDto {
    pub model: TopoModelDescriptor,
    pub requested_mode: TopoInferenceMode,
    pub requested_lineage: TopoLineageInput,
    pub records: Vec<TopoRecordPredictionDto>,
    pub total_records: usize,
    pub predicted_records: usize,
    pub skipped_records: usize,
}

/// Encodes a canonical 13-state `PVTOPO05` Viterbi path into a compact 1-byte-per-residue
/// DeepTMHMM-compatible `.3line` topology string (`len == state_path.len()`):
/// - `I`: cytoplasmic / inside
/// - `O`: extracellular / lumenal / outside (including OMP outer loops)
/// - `P`: OMP periplasmic loop
/// - `M`: α-helical transmembrane span
/// - `B`: β-barrel OMP strand
/// - `S`: Sec/SPI signal peptide
/// - `L`: Sec/SPII lipoprotein signal peptide
/// - `T`: Tat signal peptide
/// - `m`: mitochondrial transit peptide
/// - `c`: chloroplast transit peptide
#[must_use]
pub fn encode_pvtopo_3line(state_path: &[CrfState]) -> String {
    let mut out = String::with_capacity(state_path.len());
    for &st in state_path {
        let ch = match st {
            CrfState::Inside => 'I',
            CrfState::Outside | CrfState::OmpOutside => 'O',
            CrfState::OmpPeriplasm => 'P',
            CrfState::AlphaTmInToOut | CrfState::AlphaTmOutToIn => 'M',
            CrfState::BetaOmpInToOut | CrfState::BetaOmpOutToIn => 'B',
            CrfState::SecSpi => 'S',
            CrfState::SecSpii => 'L',
            CrfState::Tat => 'T',
            CrfState::Mtp => 'm',
            CrfState::Ctp => 'c',
        };
        out.push(ch);
    }
    out
}

/// Extracts an NCBI `TaxId` from a FASTA header carrying `OX=<id>` or `TaxID=<id>`
/// (ASCII case-insensitive token boundary match).
#[must_use]
pub fn extract_fasta_header_tax_id(header: &str) -> Option<TaxId> {
    for raw_tok in header.split_whitespace() {
        let tok = raw_tok.trim_matches(|c: char| matches!(c, '(' | ')' | '[' | ']' | ',' | ';'));
        let Some((key, val)) = tok.split_once('=') else {
            continue;
        };
        if !(key.eq_ignore_ascii_case("OX") || key.eq_ignore_ascii_case("TaxID")) {
            continue;
        }
        let digits: &str = val
            .as_bytes()
            .iter()
            .take_while(|b| b.is_ascii_digit())
            .count()
            .checked_sub(0)
            .map_or("", |n| &val[..n]);
        if let Ok(raw_id) = digits.parse::<u32>()
            && let Some(tid) = TaxId::new(raw_id)
        {
            return Some(tid);
        }
    }
    None
}

/// Parsed, validated input sequence record ready for standalone `PVTOPO05` inference.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TopoInputRecord {
    pub id: String,
    pub sequence: String,
    pub residues: Vec<Residue>,
    pub header_tax_id: Option<TaxId>,
}

/// Validates and parses an amino-acid sequence string into uppercase ASCII + [`Vec<Residue>`],
/// stripping whitespace and trailing `*` stop symbols, mapping ambiguous IUPAC codes (`B,Z,J,U,O,X`)
/// through [`Residue::from_ascii`], and failing closed on empty, invalid-character, or oversized inputs.
pub fn parse_topo_sequence_residues(
    record_id: &str,
    raw_seq: &str,
) -> anyhow::Result<(String, Vec<Residue>)> {
    let mut clean = String::with_capacity(raw_seq.len());
    let mut residues = Vec::with_capacity(raw_seq.len());
    let trimmed = raw_seq.trim();
    let body = trimmed.trim_end_matches('*');
    for (idx, b) in body.bytes().enumerate() {
        if b.is_ascii_whitespace() {
            continue;
        }
        if let Some(res) = Residue::from_ascii(b) {
            residues.push(res);
            clean.push(char::from(res.to_ascii_upper()));
        } else {
            let shown = char::from(b);
            anyhow::bail!(
                "Invalid amino-acid character '{shown}' (byte 0x{b:02X}) in record '{record_id}' at byte offset {idx}"
            );
        }
    }
    if residues.is_empty() {
        anyhow::bail!("Record '{record_id}' contains an empty amino-acid sequence");
    }
    if residues.len() > MAX_PVTOPO_SEQ_LEN {
        anyhow::bail!(
            "Record '{record_id}' length {} exceeds PVTOPO05 hard limit {MAX_PVTOPO_SEQ_LEN} aa",
            residues.len()
        );
    }
    Ok((clean, residues))
}

fn parse_fasta_header_id_and_tax(raw_header: &str, fallback_idx: usize) -> (String, Option<TaxId>) {
    let stripped = raw_header.trim_start_matches('>').trim();
    let id = stripped
        .split_whitespace()
        .next()
        .filter(|s| !s.is_empty())
        .map_or_else(|| format!("query_{fallback_idx}"), str::to_owned);
    let tax_id = extract_fasta_header_tax_id(stripped);
    (id, tax_id)
}

/// Maximum raw byte length permitted for a single FASTA line (header or sequence line)
/// before failing closed, preventing unbounded single-line allocation on malformed inputs (`INV-1`).
const MAX_FASTA_LINE_BYTES: usize = 128 * 1024;

/// Maximum accumulated raw bytes buffered for a single FASTA record sequence (`128 KiB`),
/// accommodating `65_535` aa with optional spacing while preventing `*`/whitespace memory bombs (`INV-1`).
const MAX_FASTA_RECORD_RAW_BYTES: usize = MAX_FASTA_LINE_BYTES;

fn read_bounded_fasta_line<R: BufRead>(
    reader: &mut R,
    out: &mut Vec<u8>,
    max_bytes: usize,
) -> anyhow::Result<usize> {
    out.clear();
    loop {
        let avail = reader.fill_buf()?;
        if avail.is_empty() {
            return Ok(out.len());
        }
        if let Some(nl) = memchr::memchr(b'\n', avail) {
            let take = nl + 1;
            if out.len().saturating_add(take) > max_bytes {
                anyhow::bail!(
                    "FASTA line exceeds bounded maximum {max_bytes} bytes (possible missing newline or oversized record)"
                );
            }
            out.extend_from_slice(&avail[..take]);
            reader.consume(take);
            return Ok(out.len());
        }
        let take = avail.len();
        if out.len().saturating_add(take) > max_bytes {
            anyhow::bail!(
                "FASTA line exceeds bounded maximum {max_bytes} bytes (possible missing newline or oversized record)"
            );
        }
        out.extend_from_slice(avail);
        reader.consume(take);
    }
}

/// Parses one or more FASTA records (or a bare amino-acid sequence without `>`) into validated
/// [`TopoInputRecord`]s.
pub fn parse_topo_fasta_records(raw: &str) -> anyhow::Result<Vec<TopoInputRecord>> {
    let mut reader =
        TopoFastaChunkReader::new(std::io::Cursor::new(raw.as_bytes()), usize::MAX, usize::MAX);
    let records = reader.next_chunk()?;
    if records.is_empty() {
        anyhow::bail!("Input FASTA contains zero sequence records");
    }
    Ok(records)
}

/// Incrementally parses FASTA records one at a time, failing closed immediately once
/// `records.len() > max_seqs` or cumulative residues exceed `max_total_residues` (`INV-4`).
pub fn parse_topo_fasta_records_bounded(
    raw: &str,
    max_seqs: usize,
    max_total_residues: usize,
) -> anyhow::Result<Vec<TopoInputRecord>> {
    let mut reader = TopoFastaChunkReader::new(std::io::Cursor::new(raw.as_bytes()), 1, usize::MAX);
    let mut records = Vec::with_capacity(max_seqs.min(64));
    let mut total_residues = 0usize;
    while let Some(rec) = reader.read_one_record()? {
        if records.len() >= max_seqs {
            anyhow::bail!("Sequence count exceeds bounded limit {max_seqs}");
        }
        total_residues = total_residues.saturating_add(rec.residues.len());
        if total_residues > max_total_residues {
            anyhow::bail!(
                "Total residues ({total_residues}) exceeds bounded limit {max_total_residues}"
            );
        }
        records.push(rec);
    }
    if records.is_empty() {
        anyhow::bail!("Input FASTA contains zero sequence records");
    }
    Ok(records)
}

/// Incremental `BufRead` FASTA chunk reader keeping CLI peak memory strictly $O(\text{chunk\_size})$
/// across proteome-scale FASTA files and unbounded `stdin` streams (`INV-1`).
pub struct TopoFastaChunkReader<R: BufRead> {
    reader: R,
    max_seqs: usize,
    max_residues: usize,
    line_bytes: Vec<u8>,
    pending_header: Option<String>,
    saw_any_header: bool,
    record_counter: usize,
    eof: bool,
}

impl<R: BufRead> TopoFastaChunkReader<R> {
    /// Creates a chunk reader bounded by both `max_seqs` and `max_residues` (each clamped `>= 1`).
    #[must_use]
    pub fn new(reader: R, max_seqs: usize, max_residues: usize) -> Self {
        Self {
            reader,
            max_seqs: max_seqs.max(1),
            max_residues: max_residues.max(1),
            line_bytes: Vec::with_capacity(256),
            pending_header: None,
            saw_any_header: false,
            record_counter: 0,
            eof: false,
        }
    }

    fn read_one_record(&mut self) -> anyhow::Result<Option<TopoInputRecord>> {
        if self.eof && self.pending_header.is_none() {
            return Ok(None);
        }
        let mut active_header = self.pending_header.take();
        let mut seq_buf = String::new();
        let mut non_ws_count = 0usize;

        loop {
            let n = read_bounded_fasta_line(
                &mut self.reader,
                &mut self.line_bytes,
                MAX_FASTA_LINE_BYTES,
            )?;
            if n == 0 {
                self.eof = true;
                break;
            }
            let line_str = std::str::from_utf8(&self.line_bytes)
                .map_err(|err| anyhow::anyhow!("Input FASTA contains invalid UTF-8: {err}"))?;
            let trimmed = line_str.trim();
            if trimmed.is_empty() {
                continue;
            }
            if trimmed.starts_with('>') {
                if active_header.is_some() || !seq_buf.is_empty() {
                    self.pending_header = Some(trimmed.to_owned());
                    break;
                }
                self.saw_any_header = true;
                active_header = Some(trimmed.to_owned());
                continue;
            }
            // Enforce MAX_PVTOPO_SEQ_LEN incrementally while reading lines so a single oversized
            // record never accumulates multi-megabyte buffers in RAM (`INV-1`).
            let line_non_ws = trimmed
                .bytes()
                .filter(|b| !b.is_ascii_whitespace() && *b != b'*')
                .count();
            non_ws_count = non_ws_count.saturating_add(line_non_ws);
            if non_ws_count > MAX_PVTOPO_SEQ_LEN {
                let rec_label = active_header.as_deref().map_or_else(
                    || format!("query_{}", self.record_counter + 1),
                    |h| parse_fasta_header_id_and_tax(h, self.record_counter + 1).0,
                );
                anyhow::bail!(
                    "Record '{rec_label}' exceeds PVTOPO05 hard limit {MAX_PVTOPO_SEQ_LEN} aa"
                );
            }
            if seq_buf.len().saturating_add(trimmed.len()) > MAX_FASTA_RECORD_RAW_BYTES {
                let rec_label = active_header.as_deref().map_or_else(
                    || format!("query_{}", self.record_counter + 1),
                    |h| parse_fasta_header_id_and_tax(h, self.record_counter + 1).0,
                );
                anyhow::bail!(
                    "Record '{rec_label}' raw sequence payload exceeds bounded ceiling {MAX_FASTA_RECORD_RAW_BYTES} bytes"
                );
            }
            seq_buf.push_str(trimmed);
        }

        if active_header.is_none() && seq_buf.is_empty() {
            return Ok(None);
        }
        self.record_counter = self.record_counter.saturating_add(1);
        let (id, header_tax_id) = match active_header {
            Some(h) => parse_fasta_header_id_and_tax(&h, self.record_counter),
            None => (format!("query_{}", self.record_counter), None),
        };
        let (sequence, residues) = parse_topo_sequence_residues(&id, &seq_buf)?;
        Ok(Some(TopoInputRecord {
            id,
            sequence,
            residues,
            header_tax_id,
        }))
    }

    /// Reads the next bounded chunk of records; returns an empty `Vec` at EOF.
    /// Always admits at least one valid record even if its length exceeds `max_residues`.
    pub fn next_chunk(&mut self) -> anyhow::Result<Vec<TopoInputRecord>> {
        let mut chunk = Vec::with_capacity(self.max_seqs.min(CLI_TOPO_CHUNK_MAX_SEQS));
        let mut total_res = 0usize;
        while chunk.len() < self.max_seqs {
            if !chunk.is_empty() && total_res >= self.max_residues {
                break;
            }
            let Some(rec) = self.read_one_record()? else {
                break;
            };
            total_res = total_res.saturating_add(rec.residues.len());
            chunk.push(rec);
        }
        Ok(chunk)
    }
}

/// Cohesive execution context for standalone `PVTOPO05` prediction (`INV-1`..`INV-3`).
pub struct TopoPredictContext<'a, S: VaultStorage> {
    pub model: &'a MappedPvTopoModel,
    pub reader: Option<&'a VaultReader<S>>,
    pub p3d: Option<&'a StructureVaultReader<LocalP3dMmapStorage>>,
    pub tax_view: Option<&'a TaxPvtaxView>,
    pub universe_mask: Option<&'a roaring::RoaringBitmap>,
    pub mode: TopoInferenceMode,
    pub vault_search_policy: TopoVaultSearchPolicy,
    pub lineage: TopoLineageInput,
    pub include_3line: bool,
}

impl<'a, S: VaultStorage> TopoPredictContext<'a, S> {
    /// Creates a minimal 100% vault-free context defaulting to `Auto` mode and `Auto` lineage.
    #[must_use]
    pub const fn vault_free(model: &'a MappedPvTopoModel) -> Self {
        Self {
            model,
            reader: None,
            p3d: None,
            tax_view: None,
            universe_mask: None,
            mode: TopoInferenceMode::Auto,
            vault_search_policy: TopoVaultSearchPolicy::AllowFullVaultSearch,
            lineage: TopoLineageInput::Auto,
            include_3line: true,
        }
    }

    /// Resolves the effective [`TaxPvtaxView`] from explicit override, vault metadata, or `.p3d` metadata.
    #[inline]
    #[must_use]
    pub fn effective_tax_view(&self) -> Option<&'a TaxPvtaxView> {
        self.tax_view
            .or_else(|| {
                self.reader
                    .and_then(|r| r.metadata().taxonomy().map(Arc::as_ref))
            })
            .or_else(|| {
                self.p3d
                    .and_then(|p| p.metadata().taxonomy().map(Arc::as_ref))
            })
    }

    /// Validates requested [`TopoInferenceMode`] fail-closed against attached resources (`INV-2`).
    pub fn validate_modality(&self) -> anyhow::Result<()> {
        match self.mode {
            TopoInferenceMode::Auto | TopoInferenceMode::Seq1d => Ok(()),
            TopoInferenceMode::Msa => {
                if self.reader.is_none() {
                    anyhow::bail!(
                        "Requested mode 'msa' requires a mounted/supplied .pvault sequence database (use --vault <path> or switch to --mode auto / 1d)"
                    );
                }
                Ok(())
            }
            TopoInferenceMode::Trimodal => {
                if self.reader.is_none() || self.p3d.is_none() {
                    anyhow::bail!(
                        "Requested mode 'trimodal' requires both a .pvault sequence database and a .p3d structure vault (provide --vault and --p3d, or switch to --mode auto / msa / 1d)"
                    );
                }
                Ok(())
            }
        }
    }

    #[inline]
    const fn should_use_msa(&self) -> bool {
        match self.mode {
            TopoInferenceMode::Seq1d => false,
            TopoInferenceMode::Auto | TopoInferenceMode::Msa | TopoInferenceMode::Trimodal => {
                self.reader.is_some()
            }
        }
    }

    #[inline]
    const fn should_use_3d(&self) -> bool {
        match self.mode {
            TopoInferenceMode::Seq1d | TopoInferenceMode::Msa => false,
            TopoInferenceMode::Auto | TopoInferenceMode::Trimodal => self.p3d.is_some(),
        }
    }
}

fn lookup_exact_seq_in_vault<S: VaultStorage>(
    reader: &VaultReader<S>,
    residues: &[Residue],
    universe_mask: Option<&roaring::RoaringBitmap>,
) -> Option<(ClusterId, SeqId)> {
    reader
        .find_exact_centroid_seq_id(residues, universe_mask)
        .or_else(|| reader.find_exact_member_in_compact_vault(residues, universe_mask))
}

fn resolve_seq_tax_id<S: VaultStorage>(reader: &VaultReader<S>, sid: SeqId) -> Option<TaxId> {
    let meta = reader.metadata();
    meta.species_tax_id_for_seq(sid)
        .or_else(|| meta.seq_tax_id(sid))
}

fn resolve_cluster_centroid_tax_id<S: VaultStorage>(
    reader: &VaultReader<S>,
    cid: ClusterId,
) -> Option<TaxId> {
    let cmeta = reader.cluster_meta(cid)?;
    let centroid_sid = SeqId::new(cmeta.first_seq_id)?;
    resolve_seq_tax_id(reader, centroid_sid)
}

fn resolve_vault_consensus_lineage<S: VaultStorage>(
    reader: &VaultReader<S>,
    tax_view: Option<&TaxPvtaxView>,
    exact_seq_id: Option<SeqId>,
    primary_cluster_id: Option<ClusterId>,
    hits: &[TransitiveClusterHit],
) -> LineageTax6 {
    let Some(tv) = tax_view else {
        return LineageTax6::Unknown;
    };
    if let Some(sid) = exact_seq_id {
        let lin = resolve_pvtopo_lineage_tax6(Some(tv), resolve_seq_tax_id(reader, sid));
        if lin != LineageTax6::Unknown {
            return lin;
        }
    }
    if let Some(cid) = primary_cluster_id {
        let lin =
            resolve_pvtopo_lineage_tax6(Some(tv), resolve_cluster_centroid_tax_id(reader, cid));
        if lin != LineageTax6::Unknown && hits.len() <= 1 {
            return lin;
        }
    }
    // Majority vote over top non-Unknown homolog cluster centroids (deterministic tie-break
    // by lowest LineageTax6 discriminant).
    let mut counts = [0u32; 6];
    if let Some(cid) = primary_cluster_id {
        let lin =
            resolve_pvtopo_lineage_tax6(Some(tv), resolve_cluster_centroid_tax_id(reader, cid));
        if lin != LineageTax6::Unknown {
            counts[lin.index()] += 1;
        }
    }
    for hit in hits.iter().take(MAX_LINEAGE_VOTE_CLUSTERS) {
        if Some(hit.cluster_id) == primary_cluster_id {
            continue;
        }
        let lin = resolve_pvtopo_lineage_tax6(
            Some(tv),
            resolve_cluster_centroid_tax_id(reader, hit.cluster_id),
        );
        if lin != LineageTax6::Unknown {
            counts[lin.index()] += 1;
        }
    }
    let mut best = LineageTax6::Unknown;
    let mut best_count = 0u32;
    for raw_idx in 1u8..6u8 {
        let c = counts[usize::from(raw_idx)];
        if c > best_count
            && let Some(candidate) = LineageTax6::from_u8(raw_idx)
        {
            best_count = c;
            best = candidate;
        }
    }
    best
}

fn resolve_auto_lineage_for_record<S: VaultStorage>(
    ctx: &TopoPredictContext<'_, S>,
    rec: &TopoInputRecord,
    exact_seq_id: Option<SeqId>,
    primary_cluster_id: Option<ClusterId>,
    hits: &[TransitiveClusterHit],
) -> LineageTax6 {
    if let Some(explicit) = ctx.lineage.explicit_lineage() {
        return explicit;
    }
    let tv = ctx.effective_tax_view();
    if let Some(hdr_tid) = rec.header_tax_id {
        let from_hdr = resolve_pvtopo_lineage_tax6(tv, Some(hdr_tid));
        if from_hdr != LineageTax6::Unknown {
            return from_hdr;
        }
    }
    if let Some(reader) = ctx.reader {
        return resolve_vault_consensus_lineage(reader, tv, exact_seq_id, primary_cluster_id, hits);
    }
    LineageTax6::Unknown
}

fn build_record_dto_from_prediction(
    rec: &TopoInputRecord,
    lineage: LineageTax6,
    pred: &PvTopoPrediction,
    include_3line: bool,
) -> TopoRecordPredictionDto {
    let seq_len = u32::try_from(rec.residues.len()).unwrap_or(u32::MAX);
    let alpha_tm_spans = pred
        .alpha_tm_spans
        .iter()
        .map(|s| TopoSpanDto {
            start_1based: s.start_1based,
            end_1based: s.end_1based,
            orientation: TopoCrossingOrientationDto::from(s.orientation),
        })
        .collect();
    let beta_omp_spans = pred
        .beta_omp_spans
        .iter()
        .map(|s| TopoSpanDto {
            start_1based: s.start_1based,
            end_1based: s.end_1based,
            orientation: TopoCrossingOrientationDto::from(s.orientation),
        })
        .collect();
    let sorting_signal = pred.sorting_signal.map(|s| TopoSortingSignalDto {
        kind: TopoSortingKindDto::from(s.kind),
        cleavage_end: s.cleavage_end0,
    });
    let topology_3line = include_3line.then(|| encode_pvtopo_3line(&pred.state_path));
    let subcellular_localization = TopoSubcellularLocDto::from_pvtopo_predictions(
        &pred.loc10,
        &pred.mem_assoc4,
        rec.residues.len(),
    );
    TopoRecordPredictionDto {
        id: rec.id.clone(),
        seq_len,
        status: TopoRecordStatusDto::Ok,
        effective_regime: Some(TopoEffectiveRegimeDto::from(pred.regime)),
        effective_lineage: TopoLineageDto::from(lineage),
        primary_class: Some(TopoProteinClassDto::from(pred.primary_class)),
        class_confidence: Some(round_prob_3dp(pred.class_confidence)),
        class_posteriors: Some(TopoClassPosteriorsDto::from_raw(&pred.class_posteriors)),
        sorting_signal,
        alpha_tm_spans,
        beta_omp_spans,
        topology_3line,
        subcellular_localization: Some(subcellular_localization),
    }
}

struct RecordVaultContext {
    exact_seq_id: Option<SeqId>,
    primary_cluster_id: Option<ClusterId>,
    hits: Vec<TransitiveClusterHit>,
    msa_feats: Option<PvTopoMsaFeatures>,
}

fn extract_record_vault_context<S: VaultStorage>(
    ctx: &TopoPredictContext<'_, S>,
    residues: &[Residue],
) -> RecordVaultContext {
    let mut out = RecordVaultContext {
        exact_seq_id: None,
        primary_cluster_id: None,
        hits: Vec::new(),
        msa_feats: None,
    };
    if !ctx.should_use_msa() {
        return out;
    }
    let Some(reader) = ctx.reader else {
        return out;
    };
    if let Some((cid, sid)) = lookup_exact_seq_in_vault(reader, residues, ctx.universe_mask) {
        out.primary_cluster_id = Some(cid);
        out.exact_seq_id = Some(sid);
        let precomp = match ctx.vault_search_policy {
            TopoVaultSearchPolicy::AllowFullVaultSearch => {
                PvTopoPrecomputedHits::ExactMemberSeedOnly(&[])
            }
            TopoVaultSearchPolicy::ExactLookupOnly => {
                PvTopoPrecomputedHits::AuthoritativeFullSearch(&[])
            }
        };
        let feats = extract_pvtopo_msa_features(
            reader,
            residues,
            Some(cid),
            Some(sid),
            precomp,
            ctx.universe_mask,
        );
        if feats.has_any_msa_col() {
            out.msa_feats = Some(feats);
        }
        return out;
    }
    if ctx.vault_search_policy != TopoVaultSearchPolicy::AllowFullVaultSearch {
        return out;
    }
    let params = HomologSearchParams {
        min_pct_id: 25,
        min_cov: 50,
        max_e_value: EValueThreshold::new(1e-3),
        pass_mode: HomologSearchPassMode::SinglePassFast,
        centroid_len_policy: CentroidLengthPolicy::StrictNativeBounds,
        candidate_seqs: ctx.universe_mask,
        ..HomologSearchParams::default()
    };
    out.hits = reader.search_homologous_clusters_with_params(residues, &params);
    out.primary_cluster_id = out.hits.first().map(|h| h.cluster_id);
    if !out.hits.is_empty() {
        let feats = extract_pvtopo_msa_features(
            reader,
            residues,
            out.primary_cluster_id,
            None,
            PvTopoPrecomputedHits::AuthoritativeFullSearch(&out.hits),
            ctx.universe_mask,
        );
        if feats.has_any_msa_col() {
            out.msa_feats = Some(feats);
        }
    }
    out
}

fn predict_single_record<S: VaultStorage>(
    ctx: &TopoPredictContext<'_, S>,
    view: &PvTopoWeightsView<'_>,
    rec: &TopoInputRecord,
) -> anyhow::Result<TopoRecordPredictionDto> {
    let seq_len = rec.residues.len();
    if seq_len < MIN_PVTOPO_SEQ_LEN {
        let lineage = resolve_auto_lineage_for_record(ctx, rec, None, None, &[]);
        return Ok(TopoRecordPredictionDto {
            id: rec.id.clone(),
            seq_len: u32::try_from(seq_len).unwrap_or(u32::MAX),
            status: TopoRecordStatusDto::SkippedTooShort,
            effective_regime: None,
            effective_lineage: TopoLineageDto::from(lineage),
            primary_class: None,
            class_confidence: None,
            class_posteriors: None,
            sorting_signal: None,
            alpha_tm_spans: Vec::new(),
            beta_omp_spans: Vec::new(),
            topology_3line: None,
            subcellular_localization: None,
        });
    }

    let vctx = extract_record_vault_context(ctx, &rec.residues);
    let lineage = resolve_auto_lineage_for_record(
        ctx,
        rec,
        vctx.exact_seq_id,
        vctx.primary_cluster_id,
        &vctx.hits,
    );
    let afdb_feats = if ctx.should_use_3d()
        && let Some(p3d) = ctx.p3d
    {
        let seq_hash = SeqHash64::compute(&rec.residues);
        let acc_hint = (!rec.id.is_empty()).then_some(rec.id.as_str());
        extract_pvtopo_afdb_3d_features(p3d, acc_hint, &rec.residues, seq_hash)
    } else {
        None
    };

    let mut inp = PvTopoInput::from_residues(&rec.residues).with_lineage_tax6(lineage);
    if ctx.mode == TopoInferenceMode::Seq1d {
        inp = inp.with_regime_override(ModalityRegime::Seq1dOnly);
    }
    if let Some(ref msa) = vctx.msa_feats {
        inp = inp.with_msa(PvTopoMsaInput {
            profile_f32: &msa.profile_f32,
            has_msa_col: &msa.has_msa_col,
            n_eff: msa.n_eff,
        });
    }
    if let Some(ref s3d) = afdb_feats {
        inp = inp.with_struct_3d(PvTopo3dInput {
            features_f32: &s3d.features_f32,
            has_3d_col: &s3d.has_3d_col,
        });
    }

    let pred = with_standalone_pvtopo_scratch(|scratch| infer_pvtopo(view, &inp, scratch))
        .map_err(|err| anyhow::anyhow!("PVTOPO05 inference failed for '{}': {err}", rec.id))?;
    Ok(build_record_dto_from_prediction(
        rec,
        lineage,
        &pred,
        ctx.include_3line,
    ))
}

/// Runs standalone `PVTOPO05` inference across a slice of validated [`TopoInputRecord`]s using
/// Rayon parallelism with bounded thread-local [`PvTopoScratch`] reuse and deterministic
/// input-order output (`INV-1`..`INV-3`).
pub fn predict_pvtopo_records<S: VaultStorage>(
    ctx: &TopoPredictContext<'_, S>,
    records: &[TopoInputRecord],
) -> anyhow::Result<Vec<TopoRecordPredictionDto>> {
    ctx.validate_modality()?;
    let view = ctx
        .model
        .view()
        .map_err(|err| anyhow::anyhow!("Failed to view mapped PVTOPO05 model: {err}"))?;
    if records.len() <= 1 {
        let mut out = Vec::with_capacity(records.len());
        for rec in records {
            out.push(predict_single_record(ctx, &view, rec)?);
        }
        return Ok(out);
    }
    records
        .par_iter()
        .map(|rec| predict_single_record(ctx, &view, rec))
        .collect()
}

/// Runs standalone `PVTOPO05` inference and wraps results in [`TopoPredictResponseDto`].
pub fn predict_pvtopo_batch<S: VaultStorage>(
    ctx: &TopoPredictContext<'_, S>,
    records: &[TopoInputRecord],
) -> anyhow::Result<TopoPredictResponseDto> {
    let preds = predict_pvtopo_records(ctx, records)?;
    let total_records = preds.len();
    let skipped_records = preds
        .iter()
        .filter(|r| r.status == TopoRecordStatusDto::SkippedTooShort)
        .count();
    let predicted_records = total_records.saturating_sub(skipped_records);
    Ok(TopoPredictResponseDto {
        model: ctx.model.descriptor(),
        requested_mode: ctx.mode,
        requested_lineage: ctx.lineage,
        records: preds,
        total_records,
        predicted_records,
        skipped_records,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use pvault_core::biophysics::pvtopo::build_synthetic_pvtopo05_buf;

    fn write_synthetic_pvtopo(path: &Path) {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).expect("create parent dirs");
        }
        let buf = build_synthetic_pvtopo05_buf(2, 32, 2, &[1, 2], [1.0; 4])
            .expect("build synthetic pvtopo");
        std::fs::write(path, buf.as_bytes()).expect("write synthetic pvtopo");
    }

    #[test]
    fn topo_policy_parses_env_tokens() {
        assert_eq!(
            TopoLoadPolicy::from_cli_and_env_val(false, None),
            TopoLoadPolicy::FailClosed
        );
        assert_eq!(
            TopoLoadPolicy::from_cli_and_env_val(true, None),
            TopoLoadPolicy::AllowMissingByFlag
        );
        for tok in ["1", "true", "YES", "on"] {
            assert_eq!(
                TopoLoadPolicy::from_cli_and_env_val(false, Some(OsStr::new(tok))),
                TopoLoadPolicy::AllowMissingByFlag
            );
        }
        assert_eq!(
            TopoLoadPolicy::from_cli_and_env_val(false, Some(OsStr::new("false"))),
            TopoLoadPolicy::FailClosed
        );
    }

    #[test]
    fn explicit_cli_and_env_topo_paths_fail_closed_even_under_allow_no_topo() {
        let dir = tempfile::tempdir().expect("tempdir");
        let valid_implicit = dir
            .path()
            .join("models")
            .join(CANONICAL_TOPO_MODEL_FILENAME);
        write_synthetic_pvtopo(&valid_implicit);
        let probes = canonical_topo_probe_paths(&[dir.path().to_path_buf()]);

        let missing_cli = dir.path().join("missing.pvtopo");
        let err = resolve_topo_bundle_with_env_and_probe_paths(
            Some(&missing_cli),
            None,
            TopoLoadPolicy::AllowMissingByFlag,
            &probes,
        )
        .expect_err("missing explicit --topo-model must fail closed");
        assert!(err.to_string().contains("--topo-model"));

        let corrupt_env = dir.path().join("corrupt.pvtopo");
        std::fs::write(&corrupt_env, b"corrupt pvtopo bytes").expect("write corrupt");
        let err = resolve_topo_bundle_with_env_and_probe_paths(
            None,
            Some(&corrupt_env),
            TopoLoadPolicy::AllowMissingByFlag,
            &probes,
        )
        .expect_err("corrupt PVAULT_TOPO_MODEL must fail closed");
        assert!(err.to_string().contains(PVAULT_TOPO_MODEL_ENV));
    }

    #[test]
    fn topo_auto_discovery_precedence_and_allow_no_topo_bypass() {
        let dir = tempfile::tempdir().expect("tempdir");
        let probes = canonical_topo_probe_paths(&[dir.path().to_path_buf()]);
        assert_eq!(probes.len(), 3);
        assert!(probes[0].ends_with("models/pvtopo05_5fold.pvtopo"));
        assert!(probes[1].ends_with("topo-train-runs/v5-phase-d-5fold/pvtopo05_5fold.pvtopo"));
        assert!(probes[2].ends_with("pvtopo05_5fold.pvtopo"));

        let err = resolve_topo_bundle_with_env_and_probe_paths(
            None,
            None,
            TopoLoadPolicy::FailClosed,
            &probes,
        )
        .expect_err("missing implicit topo model must fail closed");
        assert!(err.to_string().contains("--allow-no-topo"));

        let disabled = resolve_topo_bundle_with_env_and_probe_paths(
            None,
            None,
            TopoLoadPolicy::AllowMissingByFlag,
            &probes,
        )
        .expect("allow-no-topo bypass");
        assert!(disabled.model.is_none());
        assert!(disabled.status.is_disabled_by_flag());

        write_synthetic_pvtopo(&probes[1]);
        let loaded = resolve_topo_bundle_with_env_and_probe_paths(
            None,
            None,
            TopoLoadPolicy::FailClosed,
            &probes,
        )
        .expect("auto-discovered topo model");
        let model = loaded.model.as_ref().expect("model present");
        assert_eq!(model.source_path(), probes[1].as_path());
        assert!(loaded.status.is_loaded());
        let desc = loaded.status.descriptor().expect("descriptor");
        assert_eq!(desc.format, "PVTOPO05");
        assert_eq!(desc.arch, "A1V2Loc10");
        assert_eq!(desc.num_members, 2);
        assert_eq!(desc.num_states, 23);

        write_synthetic_pvtopo(&probes[0]);
        let loaded0 = resolve_topo_bundle_with_env_and_probe_paths(
            None,
            None,
            TopoLoadPolicy::FailClosed,
            &probes,
        )
        .expect("higher-precedence models/ slot");
        assert_eq!(
            loaded0.model.as_ref().expect("model").source_path(),
            probes[0].as_path()
        );
    }

    #[test]
    fn summarize_pvtopo_flat_msa_enforces_intact_nterm_and_min2_eligible_rows() {
        // 2 rows of length 5: row 0 intact (anchor), row 1 NOT intact at N-term.
        // Columns 0..5 are all < 40, so row 1 is excluded -> only 1 eligible row -> has_msa_col all false & profile all 0.0.
        let flat = vec![0, 1, 2, 3, 4, 0, 1, 2, 3, 4];
        let feats_trunc = summarize_pvtopo_flat_msa(&flat, &[true, false], 2, 5);
        assert!(feats_trunc.has_msa_col.iter().all(|&b| !b));
        assert!(feats_trunc.profile_f32.iter().all(|&v| v == 0.0));

        // When both rows are intact, all 5 columns have 2 eligible rows and exact AA prob 1.0 at anchor AA.
        let feats_ok = summarize_pvtopo_flat_msa(&flat, &[true, true], 2, 5);
        assert!(feats_ok.has_msa_col.iter().all(|&b| b));
        for c in 0..5 {
            assert!((feats_ok.profile_f32[c * PVTOPO_MSA_CHANNELS + c] - 1.0).abs() < 1e-6);
            assert!(feats_ok.profile_f32[c * PVTOPO_MSA_CHANNELS + 20].abs() < 1e-6);
        }
    }

    #[test]
    fn authoritative_full_search_empty_skips_duplicate_secondary_vault_search() {
        use pvault_core::types::TopologyMode;
        use pvault_ingest::stockholm::parse_stockholm_stream;
        use pvault_storage::backend::LocalMmapStorage;
        use pvault_storage::writer::VaultWriter;
        use std::io::Cursor;

        let dir = tempfile::tempdir().expect("tempdir");
        let seq = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK";
        let sto = format!(
            "# STOCKHOLM 1.0\n#=GF ID FAM1\n#=GF AC PF90001\n\
             S1/1-60 {seq}\n\
             S2/1-60 MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGAGTAANLSGAEKAVQVKVI\n//\n"
        );
        let mut writer = VaultWriter::new(TopologyMode::Monolithic);
        parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))
            .expect("parse");
        let vault_path = dir.path().join("mini.pvault");
        writer.finish(&vault_path).expect("write vault");
        let reader =
            VaultReader::open(LocalMmapStorage::open(&vault_path).expect("open")).expect("reader");
        let anchor: Vec<Residue> = seq
            .bytes()
            .map(|b| Residue::from_ascii(b).expect("res"))
            .collect();

        // With `AuthoritativeFullSearch(&[])`, zero duplicate search runs -> stays single-row (no MSA).
        let auth_empty = extract_pvtopo_msa_features(
            &reader,
            &anchor,
            None,
            None,
            PvTopoPrecomputedHits::AuthoritativeFullSearch(&[]),
            None,
        );
        assert_eq!(auth_empty.msa_depth, 1);
        assert!(!auth_empty.has_any_msa_col());

        // With `Unsearched`, secondary homolog search runs and recruits the homologous cluster.
        let unsearched = extract_pvtopo_msa_features(
            &reader,
            &anchor,
            None,
            None,
            PvTopoPrecomputedHits::Unsearched,
            None,
        );
        assert!(unsearched.msa_depth > 1);
        assert!(unsearched.has_any_msa_col());

        // With an empty `universe_mask`, both primary-cluster member sampling and secondary search
        // MUST exclude all out-of-universe sequences (strict tenant/view isolation).
        let empty_mask = roaring::RoaringBitmap::new();
        let masked_unsearched = extract_pvtopo_msa_features(
            &reader,
            &anchor,
            None,
            None,
            PvTopoPrecomputedHits::Unsearched,
            Some(&empty_mask),
        );
        assert_eq!(masked_unsearched.msa_depth, 1);
        assert!(!masked_unsearched.has_any_msa_col());

        let masked_primary = extract_pvtopo_msa_features(
            &reader,
            &anchor,
            ClusterId::new(0),
            None,
            PvTopoPrecomputedHits::AuthoritativeFullSearch(&[]),
            Some(&empty_mask),
        );
        assert_eq!(masked_primary.msa_depth, 1);
        assert!(!masked_primary.has_any_msa_col());
    }

    #[test]
    fn pvtopo_msa_intact_window_70_and_self_copy_parity() {
        assert_eq!(
            PVTOPO_N_TERM_INTACT_WINDOW_AA,
            pvault_core::biophysics::pvtopo::types::PVTOPO_N_TERM_INTACT_WINDOW_AA
        );
        assert_eq!(PVTOPO_N_TERM_INTACT_WINDOW_AA, 70);

        // Columns 40..70 MUST exclude truncated (`has_intact_n_term == false`) homologs, while
        // columns >= 70 MUST include them (`INV-W1C-TOPO-MSA-PARITY-2`).
        let l = 80usize;
        let mut flat_msa = vec![0u8; 2 * l];
        for c in 0..l {
            flat_msa[c] = u8::try_from(c % 20).expect("mod 20");
            flat_msa[l + c] = u8::try_from((c + 1) % 20).expect("mod 20");
        }
        let msa = summarize_pvtopo_flat_msa(&flat_msa, &[true, false], 2, l);
        for c in 0..70 {
            assert!(
                !msa.has_msa_col[c],
                "col {c} inside 0..70 must exclude truncated homolog"
            );
            let base = c * PVTOPO_MSA_CHANNELS;
            assert!(
                msa.profile_f32[base..base + PVTOPO_MSA_CHANNELS]
                    .iter()
                    .all(|&v| v == 0.0),
                "col {c} with !has_msa_col must be exact 0.0"
            );
        }
        for (c, &has_col) in msa.has_msa_col.iter().enumerate().take(l).skip(70) {
            assert!(has_col, "col {c} >= 70 must admit truncated homolog");
        }

        // Self-copy SSOT predicate: exact or 1-point mutant over >= 50 aligned cols is skipped;
        // 2-point mutant or < 50 aligned cols is retained.
        let anchor: Vec<Residue> = (0..60usize)
            .map(|i| Residue::from_u8(u8::try_from(i % 20).expect("mod 20")).expect("canon"))
            .collect();
        let exact_row: Vec<u8> = anchor.iter().map(|r| r.as_u8()).collect();
        assert!(is_projected_msa_self_copy(&anchor, &exact_row));

        let mut one_mut = exact_row.clone();
        one_mut[10] = (one_mut[10] + 1) % 20;
        assert!(is_projected_msa_self_copy(&anchor, &one_mut));

        let mut two_mut = one_mut.clone();
        two_mut[20] = (two_mut[20] + 1) % 20;
        assert!(!is_projected_msa_self_copy(&anchor, &two_mut));

        let short_anchor = &anchor[..49];
        let short_exact: Vec<u8> = short_anchor.iter().map(|r| r.as_u8()).collect();
        assert!(!is_projected_msa_self_copy(short_anchor, &short_exact));
    }

    #[test]
    fn standalone_pvtopo_1d_batch_short_skip_and_3line_invariants() {
        let dir = tempfile::tempdir().expect("tempdir");
        let model_path = dir.path().join("pvtopo05_5fold.pvtopo");
        write_synthetic_pvtopo(&model_path);
        let model = MappedPvTopoModel::open(&model_path).expect("open synthetic pvtopo");

        let fasta = "\
>short_pep OX=9606
MKTLLLTLVVV
>prot_a Human protein OS=Homo sapiens OX=9606
MKTLLLTLVVVTIVCLDLGYTADEFGHIJKLMNPQRSTVWYADEFGHIJK
>prot_b Bacterial protein TaxID=562
MKKTAIAIAVALAGFATVAQAAPKDNTWYTGAKLGWSQYHDTGFINNNGPTHENQLGAGAFGGYQVNPYVGFEMGYDWLGRMPYKGSVENGAYKAQGVQLT*
>prot_c Ambiguous
MKTLLLTLVVVTIVCLDLGYBZXUOJADEFGHIJKLMNPQRSTVWY
";
        let records = parse_topo_fasta_records(fasta).expect("parse fasta");
        assert_eq!(records.len(), 4);
        assert_eq!(records[0].header_tax_id, TaxId::new(9606));
        assert_eq!(records[1].header_tax_id, TaxId::new(9606));
        assert_eq!(records[2].header_tax_id, TaxId::new(562));
        assert_eq!(records[3].header_tax_id, None);

        let ctx: TopoPredictContext<'_, pvault_storage::backend::LocalMmapStorage> =
            TopoPredictContext::vault_free(&model);
        let resp = predict_pvtopo_batch(&ctx, &records).expect("predict 1d batch");
        assert_eq!(resp.total_records, 4);
        assert_eq!(resp.predicted_records, 3);
        assert_eq!(resp.skipped_records, 1);
        assert_eq!(resp.records[0].id, "short_pep");
        assert_eq!(resp.records[0].status, TopoRecordStatusDto::SkippedTooShort);
        assert_eq!(resp.records[0].primary_class, None);
        assert_eq!(resp.records[0].topology_3line, None);

        for idx in 1..=3 {
            let r = &resp.records[idx];
            assert_eq!(r.id, records[idx].id, "deterministic input order preserved");
            assert_eq!(r.status, TopoRecordStatusDto::Ok);
            assert_eq!(r.effective_regime, Some(TopoEffectiveRegimeDto::Seq1d));
            assert!(r.primary_class.is_some());
            let line3 = r.topology_3line.as_ref().expect("3line present");
            assert_eq!(line3.len(), records[idx].residues.len());
            assert!(line3.bytes().all(|b| matches!(
                b,
                b'I' | b'O' | b'P' | b'M' | b'B' | b'S' | b'L' | b'T' | b'm' | b'c'
            )));
            let subloc = r
                .subcellular_localization
                .as_ref()
                .expect("subcellular_localization present");
            assert!(!subloc.top_compartments.is_empty());
            assert_eq!(subloc.compartments.len(), 10);
            assert_eq!(subloc.membrane_associations.len(), 4);
        }
    }

    #[test]
    fn standalone_pvtopo_fail_closed_modality_bounds_and_chunk_reader() {
        let dir = tempfile::tempdir().expect("tempdir");
        let model_path = dir.path().join("pvtopo05_5fold.pvtopo");
        write_synthetic_pvtopo(&model_path);
        let model = MappedPvTopoModel::open(&model_path).expect("open synthetic pvtopo");

        // Explicit Msa / Trimodal without vault or p3d must fail closed.
        let mut ctx_msa: TopoPredictContext<'_, pvault_storage::backend::LocalMmapStorage> =
            TopoPredictContext::vault_free(&model);
        ctx_msa.mode = TopoInferenceMode::Msa;
        assert!(ctx_msa.validate_modality().is_err());

        let mut ctx_tri: TopoPredictContext<'_, pvault_storage::backend::LocalMmapStorage> =
            TopoPredictContext::vault_free(&model);
        ctx_tri.mode = TopoInferenceMode::Trimodal;
        assert!(ctx_tri.validate_modality().is_err());

        // Invalid character and oversized length must fail closed.
        assert!(parse_topo_sequence_residues("bad", "MKT123LL").is_err());
        assert!(parse_topo_sequence_residues("empty", "   * ").is_err());
        let too_long = "A".repeat(MAX_PVTOPO_SEQ_LEN + 1);
        assert!(parse_topo_sequence_residues("giant", &too_long).is_err());

        // Incremental single-record length guard rejects oversized wrapped FASTA early.
        let mut giant_wrapped = String::from(">giant_wrapped\n");
        let line_100 = format!("{}\n", "A".repeat(100));
        for _ in 0..700 {
            giant_wrapped.push_str(&line_100);
        }
        let mut giant_reader =
            TopoFastaChunkReader::new(std::io::Cursor::new(giant_wrapped.as_bytes()), 16, 131_072);
        assert!(giant_reader.next_chunk().is_err());

        // Multi-line `*` / interior-whitespace bomb fails closed on raw record byte ceiling.
        let mut star_bomb = String::from(">star_bomb\n");
        let star_line = format!("{} {}\n", "*".repeat(500), "*".repeat(500));
        for _ in 0..200 {
            star_bomb.push_str(&star_line);
        }
        let mut star_reader =
            TopoFastaChunkReader::new(std::io::Cursor::new(star_bomb.as_bytes()), 16, 131_072);
        assert!(star_reader.next_chunk().is_err());

        // Bounded parser stops incrementally when max_seqs or max_total_residues is exceeded.
        let many_fasta = (0..20).fold(String::new(), |mut acc, i| {
            use std::fmt::Write as _;
            let _ = writeln!(acc, ">s{i}\nMKTLLLTLVVVTIVCLDLGY");
            acc
        });
        assert!(parse_topo_fasta_records_bounded(&many_fasta, 5, 10_000).is_err());
        assert!(parse_topo_fasta_records_bounded(&many_fasta, 64, 50).is_err());
        assert_eq!(
            parse_topo_fasta_records_bounded(&many_fasta, 20, 400)
                .expect("within bounds")
                .len(),
            20
        );

        // Chunk reader splits multi-record FASTA across bounded chunks in exact input order.
        let mut multi = String::new();
        for i in 0..5 {
            use std::fmt::Write as _;
            let _ = writeln!(multi, ">seq_{i}\nMKTLLLTLVVVTIVCLDLGY");
        }
        let mut reader = TopoFastaChunkReader::new(std::io::Cursor::new(multi.as_bytes()), 2, 100);
        let c1 = reader.next_chunk().expect("chunk 1");
        let c2 = reader.next_chunk().expect("chunk 2");
        let c3 = reader.next_chunk().expect("chunk 3");
        let c4 = reader.next_chunk().expect("chunk 4");
        assert_eq!(c1.len(), 2);
        assert_eq!(c2.len(), 2);
        assert_eq!(c3.len(), 1);
        assert!(c4.is_empty());
        assert_eq!(c1[0].id, "seq_0");
        assert_eq!(c3[0].id, "seq_4");
    }

    #[test]
    fn standalone_pvtopo_vault_auto_msa_and_exact_lookup_only_policy() {
        use pvault_core::types::TopologyMode;
        use pvault_ingest::stockholm::parse_stockholm_stream;
        use pvault_storage::backend::LocalMmapStorage;
        use pvault_storage::writer::VaultWriter;
        use std::io::Cursor;

        let dir = tempfile::tempdir().expect("tempdir");
        let model_path = dir.path().join("pvtopo05_5fold.pvtopo");
        write_synthetic_pvtopo(&model_path);
        let model = MappedPvTopoModel::open(&model_path).expect("open synthetic pvtopo");

        // Build tiny synthetic 1-cluster vault with 2 homologous members differing at 4 sites
        // so `is_projected_msa_self_copy` admits the homolog into the Ekeberg MSA profile.
        let s1 = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK";
        let s2 = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGAGTAANLSGAEKAVQVKVI";
        let sto = format!(
            "# STOCKHOLM 1.0\n#=GF ID TestFam\n#=GF AC PF90002\n\
             S1/1-60 {s1}\n\
             S2/1-60 {s2}\n//\n"
        );
        let mut writer = VaultWriter::new(TopologyMode::Monolithic);
        parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))
            .expect("parse");
        let vault_path = dir.path().join("mini.pvault");
        writer.finish(&vault_path).expect("write vault");
        let reader =
            VaultReader::open(LocalMmapStorage::open(&vault_path).expect("open")).expect("reader");

        let exact_rec = parse_topo_fasta_records(&format!(">exact\n{s1}\n")).expect("parse");
        let novel_rec = parse_topo_fasta_records(
            ">novel\nACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY\n",
        )
        .expect("parse");

        // Auto mode with vault promotes exact match to 1D+MSA even under ExactLookupOnly.
        let ctx_exact = TopoPredictContext {
            model: &model,
            reader: Some(&reader),
            p3d: None,
            tax_view: None,
            universe_mask: None,
            mode: TopoInferenceMode::Auto,
            vault_search_policy: TopoVaultSearchPolicy::ExactLookupOnly,
            lineage: TopoLineageInput::EukNonPlastid,
            include_3line: true,
        };
        let out_exact = predict_pvtopo_batch(&ctx_exact, &exact_rec).expect("predict exact");
        assert_eq!(
            out_exact.records[0].effective_regime,
            Some(TopoEffectiveRegimeDto::Seq1dMsa)
        );
        assert_eq!(
            out_exact.records[0].effective_lineage,
            TopoLineageDto::EukNonPlastid
        );

        // Novel sequence under ExactLookupOnly never runs full-vault search and degrades to 1D.
        let out_novel = predict_pvtopo_batch(&ctx_exact, &novel_rec).expect("predict novel");
        assert_eq!(
            out_novel.records[0].effective_regime,
            Some(TopoEffectiveRegimeDto::Seq1d)
        );

        // Explicit Seq1d ignores vault and stays strictly 1D even on exact vault sequence.
        let mut ctx_1d = ctx_exact;
        ctx_1d.mode = TopoInferenceMode::Seq1d;
        let out_1d = predict_pvtopo_batch(&ctx_1d, &exact_rec).expect("predict 1d");
        assert_eq!(
            out_1d.records[0].effective_regime,
            Some(TopoEffectiveRegimeDto::Seq1d)
        );
    }
}
