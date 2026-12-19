//! Zero-Copy `Arc<Mmap>` `PVVEP01` / `PVVEP07` Multimodal Variant-Effect Predictor Weight Handle,
//! Auto-Discovery & Fail-Closed Startup Policy (`pvault_query::service::pvvep`,
//! `INV-VEP-RUST-WIRE-1`, `INV-V50-WIRE-CLEANBREAK-1`, `INV-VEP-TOPO-FAIL-CLOSED-1`).
//!
//! Maps an immutable `.pvvep` binary weight snapshot read-only via `memmap2::Mmap`, runs
//! fail-closed Castagnoli CRC-32C + SHA-256 + `aux_heads_exported == 0` + tensor finiteness
//! validation once at startup via [`pvault_core::biophysics::pvvep::validate_pvvep_any_bytes`],
//! and hands out `< 1 µs` zero-copy [`PvvepAnyWeightsView`] borrows across Rayon worker threads.

use memmap2::Mmap;
use pvault_core::biophysics::pvvep::{
    PVVEP_HEADER_BYTES, PVVEP_VERSION, PVVEP07_VERSION, PVVEP08_VERSION, PvvepAnyWeightsProof,
    PvvepAnyWeightsView, PvvepError, PvvepWeightsView, validate_pvvep_any_bytes,
};
use serde::{Deserialize, Serialize};
use std::ffi::OsStr;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Canonical production `PVVEP08` v8.2 `PoE-F1` model filename (`21.28 MiB`, dual-tower `Struct3dTowerV4` + `EvoTowerV6`, `C2` `UnifiedMdi`).
pub const CANONICAL_VEP_MODEL_FILENAME: &str = "pvvep08_v82_poe_c2_fold1.pvvep";

/// Environment variable overriding implicit `.pvvep` model auto-discovery.
pub const PVAULT_VEP_MODEL_ENV: &str = "PVAULT_VEP_MODEL";

/// Environment variable explicitly opting out of fail-closed `PVVEP07` model loading (`1` / `true` / `yes` / `on`).
pub const PVAULT_ALLOW_NO_VEP_ENV: &str = "PVAULT_ALLOW_NO_VEP";

/// Closed 1-byte execution policy governing fail-closed `PVVEP07` loading (`INV-VEP-TOPO-FAIL-CLOSED-1`,
/// `Option<VepLoadPolicy>` is 1 byte via niche optimization).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum VepLoadPolicy {
    /// Fail closed unless a validated `.pvvep` model is explicitly supplied or auto-discovered.
    #[default]
    FailClosed = 1,
    /// Explicitly allow running without a `.pvvep` model via `--allow-no-vep` / `PVAULT_ALLOW_NO_VEP=1`
    /// (`0 B` mapped; analytical `prod_gemme` MSA fallback active). Explicit `--vep-model` or
    /// `PVAULT_VEP_MODEL` paths STILL fail closed if missing or corrupt.
    AllowMissingByFlag = 2,
}

const _: () = assert!(core::mem::size_of::<VepLoadPolicy>() == 1);
const _: () = assert!(core::mem::size_of::<Option<VepLoadPolicy>>() == 1);

impl VepLoadPolicy {
    /// Parses a raw environment token (`1`, `true`, `yes`, `on`, ASCII case-insensitive).
    #[must_use]
    pub fn parse_allow_no_vep_env(val: Option<&OsStr>) -> bool {
        let Some(s) = val.and_then(OsStr::to_str) else {
            return false;
        };
        let trimmed = s.trim();
        trimmed == "1"
            || trimmed.eq_ignore_ascii_case("true")
            || trimmed.eq_ignore_ascii_case("yes")
            || trimmed.eq_ignore_ascii_case("on")
    }

    /// Resolves execution [`VepLoadPolicy`] from a CLI `--allow-no-vep` flag and an explicit
    /// `PVAULT_ALLOW_NO_VEP` environment value without touching process-global state.
    #[inline]
    #[must_use]
    pub fn from_cli_and_env_val(cli_allow_no_vep: bool, env_val: Option<&OsStr>) -> Self {
        if cli_allow_no_vep || Self::parse_allow_no_vep_env(env_val) {
            Self::AllowMissingByFlag
        } else {
            Self::FailClosed
        }
    }

    /// Resolves execution [`VepLoadPolicy`] from a CLI `--allow-no-vep` flag and the current
    /// `PVAULT_ALLOW_NO_VEP` process environment variable.
    #[must_use]
    pub fn from_cli_and_env(cli_allow_no_vep: bool) -> Self {
        let env_val = std::env::var_os(PVAULT_ALLOW_NO_VEP_ENV);
        Self::from_cli_and_env_val(cli_allow_no_vep, env_val.as_deref())
    }
}

/// Canonical validated `PVVEP` model metadata exposed on `/api/v1/health`, `/internal/health`,
/// [`crate::service::VaultOverviewDto`], and `pvault inspect`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct VepModelDescriptor {
    /// Canonical model filename (e.g. `"pvvep08_v82_poe_c2_fold1.pvvep"`).
    pub filename: String,
    /// Mapped model snapshot size in bytes.
    pub file_bytes: u64,
    /// Validated wire magic format (`"PVVEP08"`, `"PVVEP07"`, or `"PVVEP01"`).
    pub format: String,
    /// Validated wire format version (`8` for `PVVEP08`, `5` for `PVVEP07`, `1` for `PVVEP01`).
    pub version: u32,
    /// Number of ensemble members in the 3D tower (`Struct3dTowerV4`, `Struct3dTowerV3`, or `PVVEP01` joint members).
    pub num_members_3d: u8,
    /// Number of ensemble members in the evolutionary tower (`EvoTowerV6`, `EvoTowerV5`/`V4`, or `PVVEP01` joint members).
    pub num_members_evo: u8,
    /// `true` iff the loaded snapshot supports 3D structure scoring.
    pub has_struct3d: bool,
    /// `true` iff the loaded snapshot supports evolutionary MSA scoring.
    pub has_evo: bool,
    /// Wire-configured indel scoring engine (`"unified_mdi"` for `PVVEP08`/`PVVEP07`, `"hybrid"` for legacy `PVVEP01`).
    pub default_indel_mode: String,
    /// Validated header feature flag bitmask.
    pub flags: u32,
}

/// Closed 3-variant runtime `PVVEP` availability state surfaced on [`crate::service::VaultService`],
/// [`crate::service::VaultOverviewDto`], `/api/v1/health`, `/internal/health`, and `pvault_vault_overview`
/// (`INV-VEP-TOPO-FAIL-CLOSED-1`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum VepRuntimeStatus {
    /// Validated `PVVEP07` / `PVVEP01` model mapped zero-copy read-only.
    Loaded(VepModelDescriptor),
    /// Intentionally disabled via `--allow-no-vep` / `PVAULT_ALLOW_NO_VEP=1` (`0 B` mapped).
    DisabledByFlag { reason: String },
    /// Model is absent and has not been explicitly bypassed.
    Missing { reason: String },
}

impl Default for VepRuntimeStatus {
    fn default() -> Self {
        Self::Missing {
            reason: "VEP model not configured".to_owned(),
        }
    }
}

impl VepRuntimeStatus {
    /// Returns `true` iff a validated `.pvvep` model is mapped and ready.
    #[inline]
    #[must_use]
    pub const fn is_loaded(&self) -> bool {
        matches!(self, Self::Loaded(_))
    }

    /// Returns `true` iff VEP was explicitly disabled via `--allow-no-vep` / `PVAULT_ALLOW_NO_VEP`.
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

    /// Returns the validated [`VepModelDescriptor`] when [`Self::Loaded`].
    #[inline]
    #[must_use]
    pub const fn descriptor(&self) -> Option<&VepModelDescriptor> {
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
                    reason = "Model file byte sizes (~15 MiB) fit losslessly in f64 MiB display"
                )]
                let mib = (d.file_bytes as f64) / (1024.0 * 1024.0);
                format!(
                    "loaded ({} v{}, {mib:.2} MiB, 3d={} evo={}, indel={}, {})",
                    d.format,
                    d.version,
                    d.num_members_3d,
                    d.num_members_evo,
                    d.default_indel_mode,
                    d.filename
                )
            }
            Self::DisabledByFlag { reason } => format!("disabled_by_flag (0 B mapped; {reason})"),
            Self::Missing { reason } => format!("missing ({reason})"),
        }
    }
}

/// Non-failing read-only diagnostic `PVVEP` probe result emitted by `pvault inspect`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum VepInspectStatus {
    /// Validated `PVVEP` snapshot discovered.
    Loaded(VepModelDescriptor),
    /// Candidate path exists (or was explicitly requested) but failed validation.
    Invalid { path: String, error: String },
    /// No canonical `.pvvep` snapshot was found across any probed path.
    NotFound { probed_paths: Vec<String> },
}

/// Cohesive output of fail-closed `PVVEP` bundle resolution pairing an optional mapped model
/// with its closed [`VepRuntimeStatus`].
#[derive(Clone, Debug, Default)]
pub struct ResolvedVepBundle {
    pub model: Option<Arc<MappedPvvepModel>>,
    pub status: VepRuntimeStatus,
}

impl ResolvedVepBundle {
    /// Constructs a `DisabledByFlag` bundle (`0 B` mapped).
    #[must_use]
    pub fn disabled_by_flag() -> Self {
        Self {
            model: None,
            status: VepRuntimeStatus::DisabledByFlag {
                reason: "--allow-no-vep / PVAULT_ALLOW_NO_VEP".to_owned(),
            },
        }
    }

    /// Constructs a `Loaded` bundle from an already-validated [`MappedPvvepModel`].
    #[must_use]
    pub fn loaded(model: Arc<MappedPvvepModel>) -> Self {
        let desc = model.descriptor();
        Self {
            model: Some(model),
            status: VepRuntimeStatus::Loaded(desc),
        }
    }
}

/// Zero-copy read-only `Arc<Mmap>` handle to a validated `PVVEP01` or `PVVEP07` neural VEP model file.
#[derive(Clone, Debug)]
pub struct MappedPvvepModel {
    mmap: Arc<Mmap>,
    proof: PvvepAnyWeightsProof,
    file_bytes: u64,
    filename: String,
    source_path: PathBuf,
}

impl MappedPvvepModel {
    /// Maps an immutable `.pvvep` file read-only and performs full fail-closed `PVVEP01` / `PVVEP07`
    /// validation once upfront (`INV-VEP-RUST-WIRE-1`).
    pub fn open(path: &Path) -> anyhow::Result<Self> {
        let file = File::open(path).map_err(|err| {
            anyhow::anyhow!("Failed to open PVVEP model '{}': {err}", path.display())
        })?;
        let meta = file.metadata().map_err(|err| {
            anyhow::anyhow!("Failed to stat PVVEP model '{}': {err}", path.display())
        })?;
        let file_bytes = meta.len();
        if !meta.is_file() || file_bytes < PVVEP_HEADER_BYTES as u64 {
            anyhow::bail!(
                "PVVEP model '{}' is not a valid non-empty file ({file_bytes} B)",
                path.display()
            );
        }
        #[expect(
            unsafe_code,
            reason = "Mmap::map over immutable read-only PVVEP weight file staged atomically via rename"
        )]
        // SAFETY: `.pvvep` weight files are read-only immutable binary snapshots staged
        // atomically before serving and never modified or truncated in-place while mapped.
        let mmap = unsafe { Mmap::map(&file) }.map_err(|err| {
            anyhow::anyhow!("Failed to mmap PVVEP model '{}': {err}", path.display())
        })?;
        let proof = validate_pvvep_any_bytes(&mmap)
            .map_err(|err| anyhow::anyhow!("Invalid PVVEP model '{}': {err}", path.display()))?;
        let _view = PvvepAnyWeightsView::from_validated_bytes(&mmap, proof).map_err(|err| {
            anyhow::anyhow!(
                "Failed to construct validated PVVEP view for '{}': {err}",
                path.display()
            )
        })?;
        let filename = path
            .file_name()
            .and_then(OsStr::to_str)
            .unwrap_or(CANONICAL_VEP_MODEL_FILENAME)
            .to_owned();
        Ok(Self {
            mmap: Arc::new(mmap),
            proof,
            file_bytes,
            filename,
            source_path: path.to_path_buf(),
        })
    }

    /// Constructs a `< 1 µs` zero-copy [`PvvepAnyWeightsView`] over the already-validated mmap.
    #[inline]
    pub fn view(&self) -> Result<PvvepAnyWeightsView<'_>, PvvepError> {
        PvvepAnyWeightsView::from_validated_bytes(&self.mmap, self.proof)
    }

    /// Returns `true` iff the mapped snapshot uses the `PVVEP07` independent dual-tower wire format.
    #[inline]
    #[must_use]
    pub const fn is_v7(&self) -> bool {
        matches!(self.proof, PvvepAnyWeightsProof::V7(_))
    }

    #[inline]
    #[must_use]
    pub const fn is_v8(&self) -> bool {
        matches!(self.proof, PvvepAnyWeightsProof::V8(_))
    }

    /// Returns the mapped file size in bytes.
    #[inline]
    #[must_use]
    pub const fn file_bytes(&self) -> u64 {
        self.file_bytes
    }

    /// Returns the basename of the mapped `.pvvep` snapshot.
    #[inline]
    #[must_use]
    pub fn filename(&self) -> &str {
        &self.filename
    }

    /// Returns the filesystem path from which this `.pvvep` snapshot was opened.
    #[inline]
    #[must_use]
    pub fn source_path(&self) -> &Path {
        &self.source_path
    }

    /// Builds a serializable [`VepModelDescriptor`] summarizing this validated model.
    #[must_use]
    pub fn descriptor(&self) -> VepModelDescriptor {
        match self.proof {
            PvvepAnyWeightsProof::V1(p) => {
                let n = u8::try_from(p.config().num_members).unwrap_or(u8::MAX);
                VepModelDescriptor {
                    filename: self.filename.clone(),
                    file_bytes: self.file_bytes,
                    format: "PVVEP01".to_owned(),
                    version: PVVEP_VERSION,
                    num_members_3d: n,
                    num_members_evo: n,
                    has_struct3d: true,
                    has_evo: true,
                    default_indel_mode: "hybrid".to_owned(),
                    flags: 0,
                }
            }
            PvvepAnyWeightsProof::V7(p) => {
                let cfg = p.config();
                VepModelDescriptor {
                    filename: self.filename.clone(),
                    file_bytes: self.file_bytes,
                    format: "PVVEP07".to_owned(),
                    version: PVVEP07_VERSION,
                    num_members_3d: u8::try_from(cfg.num_members_3d()).unwrap_or(u8::MAX),
                    num_members_evo: u8::try_from(cfg.num_members_evo()).unwrap_or(u8::MAX),
                    has_struct3d: cfg.has_struct3d(),
                    has_evo: cfg.has_evo(),
                    default_indel_mode: "unified_mdi".to_owned(),
                    flags: cfg.flags.bits(),
                }
            }
            PvvepAnyWeightsProof::V8(p) => {
                let cfg = p.config();
                VepModelDescriptor {
                    filename: self.filename.clone(),
                    file_bytes: self.file_bytes,
                    format: "PVVEP08".to_owned(),
                    version: PVVEP08_VERSION,
                    num_members_3d: u8::try_from(cfg.num_members_3d()).unwrap_or(u8::MAX),
                    num_members_evo: u8::try_from(cfg.num_members_evo()).unwrap_or(u8::MAX),
                    has_struct3d: cfg.has_struct3d(),
                    has_evo: cfg.has_evo(),
                    default_indel_mode: "unified_mdi".to_owned(),
                    flags: cfg.flags.bits(),
                }
            }
        }
    }

    /// Returns the `PVVEP07`/`PVVEP08` pure-3D thermodynamic indel prior weight (`0.0` for `PVVEP01` or pure neural `UnifiedMdi`).
    #[inline]
    #[must_use]
    pub const fn fusion_indel_phys3d_alpha(&self) -> f32 {
        match self.proof {
            PvvepAnyWeightsProof::V1(_) => 0.0,
            PvvepAnyWeightsProof::V7(p) => p.config().fusion.fusion_indel_phys3d_alpha,
            PvvepAnyWeightsProof::V8(p) => p.config().fusion.fusion_indel_phys3d_alpha,
        }
    }

    /// Returns `true` iff this model supports 3D structure scoring (`true` for `PVVEP01`;
    /// tower-specific for `PVVEP07`/`PVVEP08`).
    #[inline]
    #[must_use]
    pub const fn has_struct3d(&self) -> bool {
        match self.proof {
            PvvepAnyWeightsProof::V1(_) => true,
            PvvepAnyWeightsProof::V7(p) => p.config().has_struct3d(),
            PvvepAnyWeightsProof::V8(p) => p.config().has_struct3d(),
        }
    }

    /// Returns `true` iff this model supports evolutionary MSA scoring (`true` for `PVVEP01`;
    /// tower-specific for `PVVEP07`/`PVVEP08`).
    #[inline]
    #[must_use]
    pub const fn has_evo(&self) -> bool {
        match self.proof {
            PvvepAnyWeightsProof::V1(_) => true,
            PvvepAnyWeightsProof::V7(p) => p.config().has_evo(),
            PvvepAnyWeightsProof::V8(p) => p.config().has_evo(),
        }
    }

    /// Returns the validated unified wire proof token.
    #[inline]
    #[must_use]
    pub const fn proof(&self) -> PvvepAnyWeightsProof {
        self.proof
    }

    /// Legacy `PVVEP01`-only view accessor; returns `Err(UnsupportedVersion)` on `PVVEP07`/`PVVEP08` files.
    #[inline]
    pub fn as_view(&self) -> Result<PvvepWeightsView<'_>, PvvepError> {
        match self.proof {
            PvvepAnyWeightsProof::V1(p) => PvvepWeightsView::from_validated_bytes(&self.mmap, p),
            PvvepAnyWeightsProof::V7(_) => Err(PvvepError::UnsupportedVersion {
                found: PVVEP07_VERSION,
                expected: PVVEP_VERSION,
            }),
            PvvepAnyWeightsProof::V8(_) => Err(PvvepError::UnsupportedVersion {
                found: PVVEP08_VERSION,
                expected: PVVEP_VERSION,
            }),
        }
    }
}

fn read_env_vep_model() -> Option<PathBuf> {
    std::env::var_os(PVAULT_VEP_MODEL_ENV)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

/// Builds the canonical deduplicated implicit `.pvvep` probe path list for one or more base
/// directories (`INV-VEP-TOPO-FAIL-CLOSED-1`):
/// 1. `<dir>/models/pvvep08_v82_poe_c2_fold1.pvvep`
/// 2. `<dir>/vep-models/pvvep08_v82_poe_c2_fold1/pvvep08_v82_poe_c2_fold1.pvvep`
/// 3. `<dir>/pvvep08_v82_poe_c2_fold1.pvvep`
#[must_use]
pub fn canonical_vep_probe_paths(base_dirs: &[PathBuf]) -> Vec<PathBuf> {
    let mut out = Vec::with_capacity(base_dirs.len() * 3);
    let mut push_unique = |p: PathBuf| {
        if !out.contains(&p) {
            out.push(p);
        }
    };
    for dir in base_dirs {
        push_unique(dir.join("models").join(CANONICAL_VEP_MODEL_FILENAME));
        push_unique(
            dir.join("vep-models")
                .join("pvvep08_v82_poe_c2_fold1")
                .join(CANONICAL_VEP_MODEL_FILENAME),
        );
        push_unique(dir.join(CANONICAL_VEP_MODEL_FILENAME));
    }
    out
}

/// Resolves the `PVVEP07` model bundle under the exact 5-step fail-closed precedence contract
/// (`INV-VEP-TOPO-FAIL-CLOSED-1`):
/// 1. `explicit_cli_path` (`--vep-model`) — ALWAYS fails closed if missing/corrupt (even under `AllowMissingByFlag`).
/// 2. `env_model_path` (`PVAULT_VEP_MODEL`, non-empty) — ALWAYS fails closed if missing/corrupt.
/// 3. If `policy == VepLoadPolicy::AllowMissingByFlag` -> returns [`ResolvedVepBundle::disabled_by_flag`] (`0 B` mapped).
/// 4. Implicit probe paths in order (`canonical_vep_probe_paths`) — fails closed immediately if an
///    existing candidate file is corrupt, or if none is found.
pub fn resolve_vep_bundle_with_env_and_probe_paths(
    explicit_cli_path: Option<&Path>,
    env_model_path: Option<&Path>,
    policy: VepLoadPolicy,
    implicit_probe_paths: &[PathBuf],
) -> anyhow::Result<ResolvedVepBundle> {
    if let Some(path) = explicit_cli_path {
        let model = MappedPvvepModel::open(path).map_err(|err| {
            anyhow::anyhow!(
                "Explicit --vep-model '{}' failed fail-closed validation (no silent fallthrough): {err}",
                path.display()
            )
        })?;
        return Ok(ResolvedVepBundle::loaded(Arc::new(model)));
    }

    if let Some(path) = env_model_path.filter(|p| !p.as_os_str().is_empty()) {
        let model = MappedPvvepModel::open(path).map_err(|err| {
            anyhow::anyhow!(
                "Explicit {PVAULT_VEP_MODEL_ENV}='{}' failed fail-closed validation (no silent fallthrough): {err}",
                path.display()
            )
        })?;
        return Ok(ResolvedVepBundle::loaded(Arc::new(model)));
    }

    if policy == VepLoadPolicy::AllowMissingByFlag {
        return Ok(ResolvedVepBundle::disabled_by_flag());
    }

    for candidate in implicit_probe_paths {
        if candidate.exists() {
            let model = MappedPvvepModel::open(candidate).map_err(|err| {
                anyhow::anyhow!(
                    "Auto-discovered VEP model '{}' failed fail-closed validation: {err}. \
                     Replace the corrupt file, pass --vep-model <PATH>, or set --allow-no-vep ({PVAULT_ALLOW_NO_VEP_ENV}=1).",
                    candidate.display()
                )
            })?;
            return Ok(ResolvedVepBundle::loaded(Arc::new(model)));
        }
    }

    let tried: Vec<String> = implicit_probe_paths
        .iter()
        .map(|p| p.display().to_string())
        .collect();
    anyhow::bail!(
        "Required PVVEP08 model '{CANONICAL_VEP_MODEL_FILENAME}' was not found in probed path(s) [{}]. \
         Provide --vep-model <PATH>, set {PVAULT_VEP_MODEL_ENV}=<PATH>, stage '{CANONICAL_VEP_MODEL_FILENAME}' into <vault_dir>/models/, \
         or pass --allow-no-vep ({PVAULT_ALLOW_NO_VEP_ENV}=1) to fall back to analytical MSA fitness.",
        tried.join(", ")
    )
}

/// Resolves the `PVVEP07` model bundle reading `PVAULT_VEP_MODEL` from the environment and probing
/// canonical relative locations beneath `base_dirs` (`INV-VEP-TOPO-FAIL-CLOSED-1`).
pub fn resolve_vep_bundle_for_base_dirs(
    base_dirs: &[PathBuf],
    explicit_cli_path: Option<&Path>,
    policy: VepLoadPolicy,
) -> anyhow::Result<ResolvedVepBundle> {
    let env_path = read_env_vep_model();
    let probe_paths = canonical_vep_probe_paths(base_dirs);
    resolve_vep_bundle_with_env_and_probe_paths(
        explicit_cli_path,
        env_path.as_deref(),
        policy,
        &probe_paths,
    )
}

/// Resolves the `PVVEP07` model bundle beneath a single `base_dir` (`INV-VEP-TOPO-FAIL-CLOSED-1`).
pub fn resolve_vep_bundle_for_base_dir(
    base_dir: &Path,
    explicit_cli_path: Option<&Path>,
    policy: VepLoadPolicy,
) -> anyhow::Result<ResolvedVepBundle> {
    resolve_vep_bundle_for_base_dirs(&[base_dir.to_path_buf()], explicit_cli_path, policy)
}

/// Resolves the `PVVEP07` model bundle relative to a `.pvault` / `.p3d` file's parent directory.
pub fn resolve_vep_bundle_for_vault_path(
    vault_path: &Path,
    explicit_cli_path: Option<&Path>,
    policy: VepLoadPolicy,
) -> anyhow::Result<ResolvedVepBundle> {
    let base_dir = vault_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    resolve_vep_bundle_for_base_dir(base_dir, explicit_cli_path, policy)
}

fn inspect_explicit_vep_path(path: &Path) -> VepInspectStatus {
    match MappedPvvepModel::open(path) {
        Ok(model) => VepInspectStatus::Loaded(model.descriptor()),
        Err(err) => {
            if path.exists() {
                VepInspectStatus::Invalid {
                    path: path.display().to_string(),
                    error: err.to_string(),
                }
            } else {
                VepInspectStatus::NotFound {
                    probed_paths: vec![path.display().to_string()],
                }
            }
        }
    }
}

/// Pure, non-failing read-only diagnostic `PVVEP` prober backing `pvault inspect`.
#[must_use]
pub fn probe_vep_inspect_status_with_env(
    base_dir: &Path,
    explicit_cli_path: Option<&Path>,
    env_model_path: Option<&Path>,
) -> VepInspectStatus {
    if let Some(path) = explicit_cli_path {
        return inspect_explicit_vep_path(path);
    }
    if let Some(path) = env_model_path.filter(|p| !p.as_os_str().is_empty()) {
        return inspect_explicit_vep_path(path);
    }
    let probed = canonical_vep_probe_paths(&[base_dir.to_path_buf()]);
    for candidate in &probed {
        if candidate.exists() {
            return match MappedPvvepModel::open(candidate) {
                Ok(model) => VepInspectStatus::Loaded(model.descriptor()),
                Err(err) => VepInspectStatus::Invalid {
                    path: candidate.display().to_string(),
                    error: err.to_string(),
                },
            };
        }
    }
    VepInspectStatus::NotFound {
        probed_paths: probed
            .into_iter()
            .map(|p| p.display().to_string())
            .collect(),
    }
}

/// Non-failing read-only diagnostic `PVVEP` prober reading `PVAULT_VEP_MODEL` from the environment.
#[must_use]
pub fn probe_vep_inspect_status(
    base_dir: &Path,
    explicit_cli_path: Option<&Path>,
) -> VepInspectStatus {
    let env_path = read_env_vep_model();
    probe_vep_inspect_status_with_env(base_dir, explicit_cli_path, env_path.as_deref())
}

#[cfg(test)]
mod tests {
    use super::*;
    use pvault_core::biophysics::pvvep::{SyntheticPvvep07Spec, build_synthetic_pvvep07_buf};

    fn write_synthetic_pvvep(path: &Path) {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).expect("create parent dirs");
        }
        let buf = build_synthetic_pvvep07_buf(SyntheticPvvep07Spec {
            num_members_3d: 1,
            num_members_evo: 1,
            evo_use_gauss_dca_skip: false,
            ..SyntheticPvvep07Spec::default()
        });
        std::fs::write(path, buf.as_bytes()).expect("write synthetic pvvep");
    }

    #[test]
    fn vep_policy_parses_env_tokens() {
        assert_eq!(
            VepLoadPolicy::from_cli_and_env_val(false, None),
            VepLoadPolicy::FailClosed
        );
        assert_eq!(
            VepLoadPolicy::from_cli_and_env_val(true, None),
            VepLoadPolicy::AllowMissingByFlag
        );
        for tok in ["1", "true", "TRUE", "yes", "On"] {
            assert_eq!(
                VepLoadPolicy::from_cli_and_env_val(false, Some(OsStr::new(tok))),
                VepLoadPolicy::AllowMissingByFlag
            );
        }
        assert_eq!(
            VepLoadPolicy::from_cli_and_env_val(false, Some(OsStr::new("0"))),
            VepLoadPolicy::FailClosed
        );
    }

    #[test]
    fn explicit_cli_and_env_vep_paths_fail_closed_even_under_allow_no_vep() {
        let dir = tempfile::tempdir().expect("tempdir");
        let valid_implicit = dir.path().join("models").join(CANONICAL_VEP_MODEL_FILENAME);
        write_synthetic_pvvep(&valid_implicit);
        let probes = canonical_vep_probe_paths(&[dir.path().to_path_buf()]);

        // Missing explicit CLI path MUST fail closed without falling through to implicit model.
        let missing_cli = dir.path().join("nonexistent.pvvep");
        let err = resolve_vep_bundle_with_env_and_probe_paths(
            Some(&missing_cli),
            None,
            VepLoadPolicy::AllowMissingByFlag,
            &probes,
        )
        .expect_err("missing explicit --vep-model must fail closed");
        assert!(err.to_string().contains("--vep-model"));

        // Corrupt explicit env path MUST fail closed without falling through.
        let corrupt_env = dir.path().join("corrupt.pvvep");
        std::fs::write(&corrupt_env, b"not a valid pvvep snapshot").expect("write corrupt");
        let err = resolve_vep_bundle_with_env_and_probe_paths(
            None,
            Some(&corrupt_env),
            VepLoadPolicy::AllowMissingByFlag,
            &probes,
        )
        .expect_err("corrupt PVAULT_VEP_MODEL must fail closed");
        assert!(err.to_string().contains(PVAULT_VEP_MODEL_ENV));
    }

    #[test]
    fn vep_auto_discovery_precedence_and_allow_no_vep_bypass() {
        let dir = tempfile::tempdir().expect("tempdir");
        let probes = canonical_vep_probe_paths(&[dir.path().to_path_buf()]);
        assert_eq!(probes.len(), 3);
        assert!(probes[0].ends_with("models/pvvep08_v82_poe_c2_fold1.pvvep"));
        assert!(
            probes[1]
                .ends_with("vep-models/pvvep08_v82_poe_c2_fold1/pvvep08_v82_poe_c2_fold1.pvvep")
        );
        assert!(probes[2].ends_with("pvvep08_v82_poe_c2_fold1.pvvep"));

        // Missing with FailClosed -> error listing recovery hint.
        let err = resolve_vep_bundle_with_env_and_probe_paths(
            None,
            None,
            VepLoadPolicy::FailClosed,
            &probes,
        )
        .expect_err("missing implicit model must fail closed");
        assert!(err.to_string().contains("--allow-no-vep"));

        // Missing with AllowMissingByFlag -> DisabledByFlag (0 B mapped).
        let disabled = resolve_vep_bundle_with_env_and_probe_paths(
            None,
            None,
            VepLoadPolicy::AllowMissingByFlag,
            &probes,
        )
        .expect("allow-no-vep bypass");
        assert!(disabled.model.is_none());
        assert!(disabled.status.is_disabled_by_flag());

        // Stage at fallback slot 2 (vep-models/pvvep08_v82_poe_c2_fold1/...) -> loads cleanly.
        write_synthetic_pvvep(&probes[1]);
        let loaded = resolve_vep_bundle_with_env_and_probe_paths(
            None,
            None,
            VepLoadPolicy::FailClosed,
            &probes,
        )
        .expect("auto-discovered vep model");
        let model = loaded.model.as_ref().expect("model present");
        assert_eq!(model.source_path(), probes[1].as_path());
        assert!(loaded.status.is_loaded());
        let desc = loaded.status.descriptor().expect("descriptor");
        assert_eq!(desc.format, "PVVEP07");
        assert_eq!(desc.version, PVVEP07_VERSION);
        assert!(desc.has_struct3d && desc.has_evo);

        // Stage higher-precedence models/ slot -> takes precedence over slot 1.
        write_synthetic_pvvep(&probes[0]);
        let loaded0 = resolve_vep_bundle_with_env_and_probe_paths(
            None,
            None,
            VepLoadPolicy::FailClosed,
            &probes,
        )
        .expect("higher-precedence models/ slot");
        assert_eq!(
            loaded0.model.as_ref().expect("model").source_path(),
            probes[0].as_path()
        );
    }

    #[test]
    fn vep_corrupt_implicit_file_fails_closed() {
        let dir = tempfile::tempdir().expect("tempdir");
        let probes = canonical_vep_probe_paths(&[dir.path().to_path_buf()]);
        std::fs::create_dir_all(probes[0].parent().expect("parent")).expect("mkdir");
        std::fs::write(&probes[0], [0u8; 512]).expect("write corrupt implicit");
        let err = resolve_vep_bundle_with_env_and_probe_paths(
            None,
            None,
            VepLoadPolicy::FailClosed,
            &probes,
        )
        .expect_err("corrupt implicit model must fail closed");
        assert!(err.to_string().contains("Auto-discovered VEP model"));
    }
}
