//! Zero-Copy `Arc<Mmap>` `ProteinMPNN` / `SolubleMPNN` / `MembraneMPNN` Weight Discovery &
//! Management (`pvault_query::service::mpnn`, `INV-MPNN-WAVE2-MMAP-1`, `INV-MPNN-FAIL-CLOSED-1`,
//! `INV-INGEST-OVER-STARTUP`).
//!
//! Maps the canonical 4-model `PVMPNN01` weight bundle (`proteinmpnn_v48_020.pvmpnn`,
//! `proteinmpnn_v48_002.pvmpnn`, `solublempnn_v48_020.pvmpnn`, `membrane_mpnn_v48_020.pvmpnn`)
//! once read-only via `memmap2::Mmap`, validates CRC-32C + `MpnnModelKind` + tensor finiteness +
//! cross-model geometry compatibility once via [`pvault_3d::mpnn::validate_mpnn_bytes`], and hands
//! out `< 1 µs` zero-copy [`MpnnWeightsView`] borrows with zero heap weight cloning and `0 B` RAM
//! when absent or disabled.

use memmap2::Mmap;
use pvault_3d::mpnn::{
    ComplexTargetSlice, MAX_MPNN_RESIDUES, MembraneResidueLabel, MpnnBackboneInput, MpnnConfig,
    MpnnFormatError, MpnnModelKind, MpnnPartnerContext, MpnnScratch, MpnnSequenceInput,
    MpnnTiedDdgOutput, MpnnWeightsProof, MpnnWeightsView, assemble_complex_backbone,
    score_single_mutants_tied_ddg_target_only, validate_mpnn_bytes,
};
use pvault_3d::nerf::{BackboneResidueAtoms, PolymerGapRun};
use pvault_core::epistasis::{
    MpnnComplexConditioningMode, MpnnConditioningProvenance, MpnnMembranePriorMode,
};
use pvault_core::types::Residue;
use serde::{Deserialize, Serialize};
use std::ffi::OsStr;
use std::fmt::Write as _;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Canonical filename for Dauparas et al. (2022) `ProteinMPNN` (`v_48_020`) `PVMPNN01` weights.
pub const PROTEIN_MPNN_WEIGHTS_FILENAME: &str = "proteinmpnn_v48_020.pvmpnn";

/// Canonical filename for Dauparas et al. (2022) sharp-backbone `ProteinMPNN` (`v_48_002`)
/// `PVMPNN01` weights, paired automatically with `v_48_020` for shared-geometry 1T multi-noise
/// averaging (`INV-MPNN-SITE-GATE-MULTINOISE-1`).
pub const PROTEIN_MPNN_002_WEIGHTS_FILENAME: &str = "proteinmpnn_v48_002.pvmpnn";

/// Canonical filename for Goverde et al. (2024) `SolubleMPNN` (`soluble_v_48_020`) `PVMPNN01` weights.
pub const SOLUBLE_MPNN_WEIGHTS_FILENAME: &str = "solublempnn_v48_020.pvmpnn";

/// Canonical filename for Dauparas et al. (2025) *Nature Methods* `per_residue_label_membrane_mpnn`
/// (`v_48_020`) `PVMPNN01` weights (`INV-MPNN-MEMBRANE-1`).
pub const MEMBRANE_MPNN_WEIGHTS_FILENAME: &str = "membrane_mpnn_v48_020.pvmpnn";

/// Exact canonical 4-model production bundle slot table (`INV-MPNN-FAIL-CLOSED-1`).
pub const CANONICAL_MPNN_BUNDLE_SLOTS: [(&str, MpnnModelKind); 4] = [
    (PROTEIN_MPNN_WEIGHTS_FILENAME, MpnnModelKind::ProteinMpnn),
    (
        PROTEIN_MPNN_002_WEIGHTS_FILENAME,
        MpnnModelKind::ProteinMpnn,
    ),
    (SOLUBLE_MPNN_WEIGHTS_FILENAME, MpnnModelKind::SolubleMpnn),
    (MEMBRANE_MPNN_WEIGHTS_FILENAME, MpnnModelKind::MembraneMpnn),
];

/// Environment variable overriding implicit `.pvmpnn` weight directory auto-discovery.
pub const PVAULT_MPNN_DIR_ENV: &str = "PVAULT_MPNN_DIR";

/// Environment variable explicitly opting out of fail-closed 3D MPNN loading (`1` / `true` / `yes`).
pub const PVAULT_ALLOW_NO_MPNN_ENV: &str = "PVAULT_ALLOW_NO_MPNN";

/// Closed 1-byte execution policy governing fail-closed 4-model MPNN loading (`INV-MPNN-FAIL-CLOSED-1`,
/// `Option<MpnnLoadPolicy>` is 1 byte via niche optimization).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum MpnnLoadPolicy {
    /// Fail closed whenever a 3D structure source or explicit `--mpnn-dir` / `PVAULT_MPNN_DIR` is active.
    #[default]
    RequireIf3dOrExplicit = 1,
    /// Explicitly disabled via `--allow-no-mpnn` or `PVAULT_ALLOW_NO_MPNN=1` (`0 B` mapped).
    DisabledByFlag = 2,
    /// Synthetic test-only policy: load a valid full 4-model bundle if present, else continue without MPNN.
    OptionalTestOnly = 3,
}

const _: () = assert!(core::mem::size_of::<MpnnLoadPolicy>() == 1);
const _: () = assert!(core::mem::size_of::<Option<MpnnLoadPolicy>>() == 1);

impl MpnnLoadPolicy {
    /// Parses a raw environment token (`1`, `true`, `yes`, `on`, case-insensitive) into an opt-out decision.
    #[must_use]
    pub fn parse_allow_no_mpnn_env(val: Option<&OsStr>) -> bool {
        let Some(s) = val.and_then(OsStr::to_str) else {
            return false;
        };
        let trimmed = s.trim();
        trimmed == "1"
            || trimmed.eq_ignore_ascii_case("true")
            || trimmed.eq_ignore_ascii_case("yes")
            || trimmed.eq_ignore_ascii_case("on")
    }

    /// Resolves execution [`MpnnLoadPolicy`] from a CLI `--allow-no-mpnn` flag and an explicit
    /// `PVAULT_ALLOW_NO_MPNN` environment value without touching process-global state.
    #[inline]
    #[must_use]
    pub fn from_cli_and_env_val(cli_allow_no_mpnn: bool, env_val: Option<&OsStr>) -> Self {
        if cli_allow_no_mpnn || Self::parse_allow_no_mpnn_env(env_val) {
            Self::DisabledByFlag
        } else {
            Self::RequireIf3dOrExplicit
        }
    }

    /// Resolves execution [`MpnnLoadPolicy`] from a CLI `--allow-no-mpnn` flag and the current
    /// `PVAULT_ALLOW_NO_MPNN` process environment variable.
    #[must_use]
    pub fn from_cli_and_env(cli_allow_no_mpnn: bool) -> Self {
        let env_val = std::env::var_os(PVAULT_ALLOW_NO_MPNN_ENV);
        Self::from_cli_and_env_val(cli_allow_no_mpnn, env_val.as_deref())
    }
}

/// Closed 1-byte indicator of whether an active 3D structure source (`.p3d` or `--pdb-dir`) is present
/// (`Option<Mpnn3dSourcePresence>` is 1 byte via niche optimization).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Mpnn3dSourcePresence {
    Absent = 1,
    Present = 2,
}

const _: () = assert!(core::mem::size_of::<Mpnn3dSourcePresence>() == 1);
const _: () = assert!(core::mem::size_of::<Option<Mpnn3dSourcePresence>>() == 1);

impl Mpnn3dSourcePresence {
    #[inline]
    #[must_use]
    pub const fn from_bool(has_3d: bool) -> Self {
        if has_3d { Self::Present } else { Self::Absent }
    }

    #[inline]
    #[must_use]
    pub const fn is_present(self) -> bool {
        matches!(self, Self::Present)
    }
}

/// Canonical per-model descriptor inside [`MpnnBundleInventory`] (`INV-MPNN-FAIL-CLOSED-1`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct MpnnModelDescriptor {
    /// Canonical sidecar filename (e.g. `"proteinmpnn_v48_020.pvmpnn"`).
    pub filename: String,
    /// Validated neural architecture discriminant.
    pub kind: MpnnModelKind,
    /// Mapped sidecar size in bytes.
    pub byte_len: u64,
}

/// Fixed-cardinality 4-slot inventory of a validated production `PVMPNN01` bundle
/// (`proteinmpnn_v48_020`, `proteinmpnn_v48_002`, `solublempnn_v48_020`, `membrane_mpnn_v48_020`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct MpnnBundleInventory {
    pub models: [MpnnModelDescriptor; 4],
}

impl MpnnBundleInventory {
    /// Total mapped size in bytes across all 4 canonical `.pvmpnn` sidecars.
    #[inline]
    #[must_use]
    pub fn total_bytes(&self) -> u64 {
        self.models
            .iter()
            .fold(0u64, |acc, m| acc.saturating_add(m.byte_len))
    }
}

/// Closed 3-variant runtime MPNN availability state surfaced on [`crate::service::VaultService`],
/// [`crate::service::VaultOverviewDto`], `/api/v1/health`, and `pvault_vault_overview`
/// (`INV-MPNN-FAIL-CLOSED-1`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum MpnnRuntimeStatus {
    /// Full validated 4-model `PVMPNN01` bundle mapped zero-copy read-only.
    #[serde(rename = "loaded")]
    LoadedFullBundle(MpnnBundleInventory),
    /// Intentionally disabled via `--allow-no-mpnn` / `PVAULT_ALLOW_NO_MPNN=1` (`0 B` mapped).
    DisabledByFlag,
    /// No 3D structure source active and no explicit MPNN directory requested (`0 B` mapped).
    #[default]
    #[serde(rename = "not_required_no_3d")]
    NotRequiredNo3d,
}

impl MpnnRuntimeStatus {
    /// Returns `true` iff all 4 canonical `.pvmpnn` models are mapped and validated.
    #[inline]
    #[must_use]
    pub const fn is_loaded(&self) -> bool {
        matches!(self, Self::LoadedFullBundle(_))
    }

    /// Returns `true` iff MPNN was explicitly disabled via `--allow-no-mpnn` / `PVAULT_ALLOW_NO_MPNN`.
    #[inline]
    #[must_use]
    pub const fn is_disabled_by_flag(&self) -> bool {
        matches!(self, Self::DisabledByFlag)
    }

    /// Returns the fixed 4-slot [`MpnnBundleInventory`] when [`Self::LoadedFullBundle`].
    #[inline]
    #[must_use]
    pub const fn inventory(&self) -> Option<&MpnnBundleInventory> {
        match self {
            Self::LoadedFullBundle(inv) => Some(inv),
            Self::DisabledByFlag | Self::NotRequiredNo3d => None,
        }
    }

    /// Canonical wire status string (`"loaded"`, `"disabled_by_flag"`, or `"not_required_no_3d"`).
    #[inline]
    #[must_use]
    pub const fn as_status_str(&self) -> &'static str {
        match self {
            Self::LoadedFullBundle(_) => "loaded",
            Self::DisabledByFlag => "disabled_by_flag",
            Self::NotRequiredNo3d => "not_required_no_3d",
        }
    }

    /// Concise single-line summary for server startup logs.
    #[must_use]
    pub fn startup_log_summary(&self) -> String {
        match self {
            Self::LoadedFullBundle(inv) => {
                let total_mib = (inv.total_bytes() as f64) / (1024.0 * 1024.0);
                let names: Vec<&str> = inv.models.iter().map(|m| m.filename.as_str()).collect();
                format!(
                    "loaded (4/4 models, {total_mib:.2} MiB: {})",
                    names.join(", ")
                )
            }
            Self::DisabledByFlag => {
                "disabled_by_flag (0 B mapped; --allow-no-mpnn / PVAULT_ALLOW_NO_MPNN)".to_owned()
            }
            Self::NotRequiredNo3d => "not_required_no_3d (0 B mapped)".to_owned(),
        }
    }
}

/// Diagnostic detail for an invalid or geometry-incompatible `.pvmpnn` file reported by
/// [`MpnnInspectStatus::IncompleteOrInvalid`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct MpnnInvalidFileDetail {
    pub filename: String,
    pub error: String,
}

/// Non-failing read-only diagnostic MPNN probe result emitted by `pvault inspect`
/// (`INV-MPNN-FAIL-CLOSED-1`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum MpnnInspectStatus {
    /// Complete valid 4-model `PVMPNN01` bundle discovered.
    #[serde(rename = "loaded")]
    LoadedFullBundle(MpnnBundleInventory),
    /// Candidate directory exists (or was explicitly requested) but is missing files or contains invalid/incompatible sidecars.
    IncompleteOrInvalid {
        dir: String,
        missing: Vec<String>,
        invalid: Vec<MpnnInvalidFileDetail>,
    },
    /// No canonical `.pvmpnn` sidecars were found in any probed directory.
    NotFound { probed_dirs: Vec<String> },
    /// No `.p3d` structure source is attached and no explicit MPNN directory/env override was given.
    #[serde(rename = "not_applicable_no_3d")]
    NotApplicableNo3d,
}

/// Cohesive output of fail-closed MPNN bundle resolution pairing optional mapped weights with
/// their closed [`MpnnRuntimeStatus`].
#[derive(Clone, Debug, Default)]
pub struct ResolvedMpnnBundle {
    pub models: Option<Arc<MpnnModelSet>>,
    pub status: MpnnRuntimeStatus,
}

impl ResolvedMpnnBundle {
    #[inline]
    #[must_use]
    pub const fn not_required_no_3d() -> Self {
        Self {
            models: None,
            status: MpnnRuntimeStatus::NotRequiredNo3d,
        }
    }

    #[inline]
    #[must_use]
    pub const fn disabled_by_flag() -> Self {
        Self {
            models: None,
            status: MpnnRuntimeStatus::DisabledByFlag,
        }
    }

    #[inline]
    #[must_use]
    pub const fn loaded(models: Arc<MpnnModelSet>, inventory: MpnnBundleInventory) -> Self {
        Self {
            models: Some(models),
            status: MpnnRuntimeStatus::LoadedFullBundle(inventory),
        }
    }
}

/// Zero-copy read-only `Arc<Mmap>` handle to a single validated `PVMPNN01` weight sidecar,
/// optionally paired with a geometry-compatible multi-noise companion (`v_48_002`) and/or
/// transmembrane-conditioned `MembraneMPNN` specialist (`INV-MPNN-WAVE2-MMAP-1`,
/// `INV-MPNN-SITE-GATE-MULTINOISE-1`, `INV-MPNN-MEMBRANE-1`).
#[derive(Clone, Debug)]
pub struct MappedMpnnWeights {
    mmap: Arc<Mmap>,
    proof: MpnnWeightsProof,
    kind: MpnnModelKind,
    config: MpnnConfig,
    source_path: PathBuf,
    companion: Option<Arc<Self>>,
    membrane: Option<Arc<Self>>,
}

impl MappedMpnnWeights {
    /// Maps an immutable `.pvmpnn` weight file read-only and performs full fail-closed `PVMPNN01`
    /// validation once (`validate_mpnn_bytes`), verifying `expected_kind` when provided.
    pub fn open_path(path: &Path, expected_kind: Option<MpnnModelKind>) -> anyhow::Result<Self> {
        let file = File::open(path).map_err(|err| {
            anyhow::anyhow!(
                "Failed to open PVMPNN01 weights '{}': {err}",
                path.display()
            )
        })?;
        let meta = file.metadata().map_err(|err| {
            anyhow::anyhow!(
                "Failed to stat PVMPNN01 weights '{}': {err}",
                path.display()
            )
        })?;
        if !meta.is_file() || meta.len() < 64 {
            anyhow::bail!(
                "PVMPNN01 weights '{}' is not a valid non-empty file ({} B)",
                path.display(),
                meta.len()
            );
        }
        #[expect(
            unsafe_code,
            reason = "Mmap::map over immutable read-only PVMPNN01 weight sidecar staged atomically via rename"
        )]
        // SAFETY: `.pvmpnn` weight sidecars are read-only immutable binary snapshots staged
        // atomically before serving and never modified or truncated in-place while mapped.
        let mmap = unsafe { Mmap::map(&file) }.map_err(|err| {
            anyhow::anyhow!(
                "Failed to mmap PVMPNN01 weights '{}': {err}",
                path.display()
            )
        })?;
        let proof = validate_mpnn_bytes(&mmap).map_err(|err| {
            anyhow::anyhow!("Invalid PVMPNN01 weights '{}': {err}", path.display())
        })?;
        let view = MpnnWeightsView::from_validated_bytes(&mmap, proof).map_err(|err| {
            anyhow::anyhow!(
                "Failed to construct validated view for '{}': {err}",
                path.display()
            )
        })?;
        let kind = view.model_kind();
        if let Some(req_kind) = expected_kind
            && kind != req_kind
        {
            anyhow::bail!(
                "PVMPNN01 model_kind mismatch for '{}': expected {req_kind:?}, found {kind:?}",
                path.display()
            );
        }
        let config = view.config();
        Ok(Self {
            mmap: Arc::new(mmap),
            proof,
            kind,
            config,
            source_path: path.to_path_buf(),
            companion: None,
            membrane: None,
        })
    }

    /// Attaches a validated single-level multi-noise companion handle (e.g., `v_48_002` paired
    /// alongside `v_48_020`), verifying non-recursive nesting, matching non-membrane `model_kind`,
    /// and identical shared geometry `(k_neighbors, max_rel_pos)` (`INV-MPNN-SITE-GATE-MULTINOISE-1`,
    /// `INV-MPNN-MEMBRANE-1`).
    pub fn with_companion(mut self, companion: Arc<Self>) -> anyhow::Result<Self> {
        if self.kind == MpnnModelKind::MembraneMpnn || companion.kind != self.kind {
            anyhow::bail!(
                "Incompatible MPNN companion model_kind ({:?} paired onto {:?}) for '{}'",
                companion.kind,
                self.kind,
                self.source_path.display()
            );
        }
        if self.companion.is_some() || companion.companion.is_some() || companion.membrane.is_some()
        {
            anyhow::bail!(
                "Nested MPNN companion attachment rejected for '{}'",
                self.source_path.display()
            );
        }
        if self.config.k_neighbors != companion.config.k_neighbors
            || self.config.max_rel_pos != companion.config.max_rel_pos
        {
            anyhow::bail!(
                "PVMPNN01 companion '{}' geometry (k={}, max_rel_pos={}) disagrees with primary '{}' (k={}, max_rel_pos={})",
                companion.source_path.display(),
                companion.config.k_neighbors,
                companion.config.max_rel_pos,
                self.source_path.display(),
                self.config.k_neighbors,
                self.config.max_rel_pos
            );
        }
        self.companion = Some(companion);
        Ok(self)
    }

    /// Attaches a validated transmembrane-conditioned [`MpnnModelKind::MembraneMpnn`] specialist
    /// onto a [`MpnnModelKind::ProteinMpnn`] primary handle (may coexist with `companion`),
    /// verifying single-level non-nesting and identical `(k_neighbors, max_rel_pos)`
    /// (`INV-MPNN-MEMBRANE-1`).
    pub fn with_membrane(mut self, membrane: Arc<Self>) -> anyhow::Result<Self> {
        if self.kind != MpnnModelKind::ProteinMpnn || membrane.kind != MpnnModelKind::MembraneMpnn {
            anyhow::bail!(
                "PVMPNN01 membrane attachment requires ProteinMpnn primary + MembraneMpnn specialist (got {:?} + {:?})",
                self.kind,
                membrane.kind
            );
        }
        if self.membrane.is_some() || membrane.companion.is_some() || membrane.membrane.is_some() {
            anyhow::bail!(
                "Nested MPNN membrane attachment rejected for '{}'",
                self.source_path.display()
            );
        }
        if self.config.k_neighbors != membrane.config.k_neighbors
            || self.config.max_rel_pos != membrane.config.max_rel_pos
        {
            anyhow::bail!(
                "PVMPNN01 membrane specialist '{}' geometry (k={}, max_rel_pos={}) disagrees with primary '{}' (k={}, max_rel_pos={})",
                membrane.source_path.display(),
                membrane.config.k_neighbors,
                membrane.config.max_rel_pos,
                self.source_path.display(),
                self.config.k_neighbors,
                self.config.max_rel_pos
            );
        }
        self.membrane = Some(membrane);
        Ok(self)
    }

    /// Borrows a `< 1 µs` zero-copy [`MpnnWeightsView`] over strictly the primary `mmap` backing
    /// (`companion == None`).
    #[inline]
    pub fn primary_view(&self) -> Result<MpnnWeightsView<'_>, MpnnFormatError> {
        MpnnWeightsView::from_validated_bytes(&self.mmap, self.proof)
    }

    /// Borrows a `< 1 µs` zero-copy [`MpnnWeightsView`] over the validated `mmap` backing,
    /// attaching the paired multi-noise companion view when configured (`INV-MPNN-SITE-GATE-MULTINOISE-1`).
    #[inline]
    pub fn view(&self) -> Result<MpnnWeightsView<'_>, MpnnFormatError> {
        let primary = self.primary_view()?;
        if let Some(comp) = self.companion.as_deref() {
            let comp_view = comp.primary_view()?;
            primary
                .with_companion(comp_view)
                .map_err(|_| MpnnFormatError::InvalidDimensions)
        } else {
            Ok(primary)
        }
    }

    /// Returns the attached multi-noise companion handle, if any.
    #[inline]
    #[must_use]
    pub fn companion(&self) -> Option<&Arc<Self>> {
        self.companion.as_ref()
    }

    /// Returns the attached transmembrane-conditioned `MembraneMPNN` specialist handle, if any.
    #[inline]
    #[must_use]
    pub fn membrane(&self) -> Option<&Arc<Self>> {
        self.membrane.as_ref()
    }

    /// Borrows a `< 1 µs` zero-copy [`MpnnWeightsView`] over the attached `MembraneMPNN`
    /// specialist, or `Ok(None)` when no `MembraneMPNN` specialist is attached.
    #[inline]
    pub fn membrane_view(&self) -> Result<Option<MpnnWeightsView<'_>>, MpnnFormatError> {
        self.membrane.as_deref().map(Self::primary_view).transpose()
    }

    /// Returns the validated [`MpnnModelKind`].
    #[inline]
    #[must_use]
    pub const fn model_kind(&self) -> MpnnModelKind {
        self.kind
    }

    /// Returns the validated [`MpnnConfig`].
    #[inline]
    #[must_use]
    pub const fn config(&self) -> MpnnConfig {
        self.config
    }

    /// Returns the source filesystem path from which these weights were mapped.
    #[inline]
    #[must_use]
    pub fn source_path(&self) -> &Path {
        &self.source_path
    }

    /// Returns the mapped file length in bytes.
    #[inline]
    #[must_use]
    pub fn byte_len(&self) -> u64 {
        self.mmap.len() as u64
    }
}

/// Container holding zero-copy `ProteinMPNN` (`v_48_020` + `v_48_002` multi-noise companion),
/// `MembraneMPNN` (`per_residue_label_membrane_mpnn_v_48_020`), and `SolubleMPNN` weight handles
/// (`0 B` weight RAM and `is_empty() == true` when absent/disabled; `INV-MPNN-FAIL-CLOSED-1`,
/// `INV-MPNN-SITE-GATE-MULTINOISE-1`, `INV-MPNN-MEMBRANE-1`).
#[derive(Clone, Debug, Default)]
pub struct MpnnModelSet {
    protein_mpnn: Option<Arc<MappedMpnnWeights>>,
    protein_mpnn_002: Option<Arc<MappedMpnnWeights>>,
    soluble_mpnn: Option<Arc<MappedMpnnWeights>>,
    membrane_mpnn: Option<Arc<MappedMpnnWeights>>,
}

impl MpnnModelSet {
    /// Constructs a set from explicit optional primary `ProteinMPNN` and `SolubleMPNN` handles,
    /// extracting attached `companion()` and `membrane()` handles coherently from `protein_mpnn`.
    #[must_use]
    pub fn new(
        protein_mpnn: Option<Arc<MappedMpnnWeights>>,
        soluble_mpnn: Option<Arc<MappedMpnnWeights>>,
    ) -> Self {
        let protein_mpnn_002 = protein_mpnn.as_ref().and_then(|w| w.companion().cloned());
        let membrane_mpnn = protein_mpnn.as_ref().and_then(|w| w.membrane().cloned());
        Self {
            protein_mpnn,
            protein_mpnn_002,
            soluble_mpnn,
            membrane_mpnn,
        }
    }

    /// Constructs a set from explicit `v_48_020`, optional `v_48_002`, `SolubleMPNN`, and
    /// `MembraneMPNN` handles, attaching both `v_48_002` (`companion`) and `MembraneMPNN`
    /// (`membrane`) onto the primary `ProteinMPNN` handle before `Arc::new` (`INV-MPNN-MEMBRANE-1`).
    pub fn with_multi_noise(
        protein_020: Option<MappedMpnnWeights>,
        protein_002: Option<MappedMpnnWeights>,
        soluble_mpnn: Option<Arc<MappedMpnnWeights>>,
        membrane_mpnn: Option<MappedMpnnWeights>,
    ) -> anyhow::Result<Self> {
        let membrane_arc = membrane_mpnn.map(Arc::new);
        let (primary_raw, protein_mpnn_002) = match (protein_020, protein_002) {
            (Some(w020), Some(w002)) => {
                let comp = Arc::new(w002);
                let paired = w020.with_companion(Arc::clone(&comp))?;
                (Some(paired), Some(comp))
            }
            (Some(w020), None) => (Some(w020), None),
            (None, Some(w002)) => (Some(w002), None),
            (None, None) => (None, None),
        };
        let protein_mpnn = match (primary_raw, membrane_arc.as_ref()) {
            (Some(prim), Some(mem)) => Some(Arc::new(prim.with_membrane(Arc::clone(mem))?)),
            (Some(prim), None) => Some(Arc::new(prim)),
            (None, _) => None,
        };
        Ok(Self {
            protein_mpnn,
            protein_mpnn_002,
            soluble_mpnn,
            membrane_mpnn: membrane_arc,
        })
    }

    /// Returns `true` iff none of `ProteinMPNN`, `SolubleMPNN`, or `MembraneMPNN` is loaded.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.protein_mpnn.is_none() && self.soluble_mpnn.is_none() && self.membrane_mpnn.is_none()
    }

    /// Returns the fixed 4-slot [`MpnnBundleInventory`] iff all 4 canonical `.pvmpnn` models
    /// (`proteinmpnn_v48_020`, `proteinmpnn_v48_002`, `solublempnn_v48_020`, `membrane_mpnn_v48_020`)
    /// are loaded in this set (`INV-MPNN-FAIL-CLOSED-1`).
    #[must_use]
    pub fn bundle_inventory(&self) -> Option<MpnnBundleInventory> {
        let (Some(w020), Some(w002), Some(w_sol), Some(w_mem)) = (
            self.protein_mpnn.as_ref(),
            self.protein_mpnn_002.as_ref(),
            self.soluble_mpnn.as_ref(),
            self.membrane_mpnn.as_ref(),
        ) else {
            return None;
        };
        Some(MpnnBundleInventory {
            models: [
                MpnnModelDescriptor {
                    filename: PROTEIN_MPNN_WEIGHTS_FILENAME.to_owned(),
                    kind: w020.model_kind(),
                    byte_len: w020.byte_len(),
                },
                MpnnModelDescriptor {
                    filename: PROTEIN_MPNN_002_WEIGHTS_FILENAME.to_owned(),
                    kind: w002.model_kind(),
                    byte_len: w002.byte_len(),
                },
                MpnnModelDescriptor {
                    filename: SOLUBLE_MPNN_WEIGHTS_FILENAME.to_owned(),
                    kind: w_sol.model_kind(),
                    byte_len: w_sol.byte_len(),
                },
                MpnnModelDescriptor {
                    filename: MEMBRANE_MPNN_WEIGHTS_FILENAME.to_owned(),
                    kind: w_mem.model_kind(),
                    byte_len: w_mem.byte_len(),
                },
            ],
        })
    }

    /// Returns the mapped primary `ProteinMPNN` handle for fitness / batch / DMS scoring
    /// (carrying validated `v_48_002` companion and `MembraneMPNN` specialist handles when installed).
    #[inline]
    #[must_use]
    pub fn protein_mpnn(&self) -> Option<&Arc<MappedMpnnWeights>> {
        self.protein_mpnn.as_ref()
    }

    /// Returns the paired `v_48_002` sharp-backbone `ProteinMPNN` companion handle when both
    /// `proteinmpnn_v48_020.pvmpnn` and `proteinmpnn_v48_002.pvmpnn` are loaded.
    #[inline]
    #[must_use]
    pub fn protein_mpnn_002(&self) -> Option<&Arc<MappedMpnnWeights>> {
        self.protein_mpnn_002.as_ref()
    }

    /// Returns the mapped `MembraneMPNN` (`per_residue_label_membrane_mpnn_v_48_020`) handle if loaded.
    #[inline]
    #[must_use]
    pub fn membrane_mpnn(&self) -> Option<&Arc<MappedMpnnWeights>> {
        self.membrane_mpnn.as_ref()
    }

    /// Returns the number of active `ProteinMPNN` fitness checkpoints (`0`, `1`, or `2`).
    #[inline]
    #[must_use]
    pub const fn protein_mpnn_checkpoint_count(&self) -> usize {
        match (&self.protein_mpnn, &self.protein_mpnn_002) {
            (Some(_), Some(_)) => 2,
            (Some(_), None) => 1,
            (None, _) => 0,
        }
    }

    /// Returns the mapped `SolubleMPNN` (`soluble_v_48_020`) handle if loaded.
    #[inline]
    #[must_use]
    pub fn soluble_mpnn(&self) -> Option<&Arc<MappedMpnnWeights>> {
        self.soluble_mpnn.as_ref()
    }

    /// Returns the preferred `PROSS` rescue model handle: `SolubleMPNN` when present, falling back
    /// cleanly to `ProteinMPNN` when only `proteinmpnn_v48_020.pvmpnn` is installed (never `MembraneMPNN`).
    #[inline]
    #[must_use]
    pub fn rescue_weights(&self) -> Option<(&Arc<MappedMpnnWeights>, MpnnModelKind)> {
        if let Some(sol) = self.soluble_mpnn.as_ref() {
            Some((sol, MpnnModelKind::SolubleMpnn))
        } else {
            self.protein_mpnn
                .as_ref()
                .map(|prot| (prot, MpnnModelKind::ProteinMpnn))
        }
    }

    /// Strict fail-closed 4-model bundle loader for a single directory (`INV-MPNN-FAIL-CLOSED-1`).
    ///
    /// Requires all 4 canonical `.pvmpnn` sidecars (`proteinmpnn_v48_020.pvmpnn`,
    /// `proteinmpnn_v48_002.pvmpnn`, `solublempnn_v48_020.pvmpnn`, `membrane_mpnn_v48_020.pvmpnn`)
    /// to exist in `dir` and pass CRC-32C, `MpnnModelKind`, tensor finiteness, and cross-model
    /// `(k_neighbors, max_rel_pos)` geometry validation. Rejects missing directories and partial
    /// (`1..=3` of `4`) bundles cleanly with exact missing/invalid filenames.
    pub fn discover_from_dir_strict(dir: &Path) -> anyhow::Result<Self> {
        let (set, _inv) = load_full_bundle_from_dir_strict(dir, "explicit MPNN directory")?;
        Ok(set)
    }

    /// Wraps `self` in `Some(Arc::new(self))` iff non-empty, else `None` (`0 B` overhead when absent).
    #[inline]
    #[must_use]
    pub fn into_opt_arc(self) -> Option<Arc<Self>> {
        (!self.is_empty()).then(|| Arc::new(self))
    }
}

enum DirectoryBundleProbe {
    ValidFull {
        set: MpnnModelSet,
        inventory: MpnnBundleInventory,
    },
    EmptyDir,
    IncompleteOrInvalid {
        dir: PathBuf,
        missing: Vec<String>,
        invalid: Vec<MpnnInvalidFileDetail>,
    },
}

fn probe_dir_for_full_bundle(dir: &Path) -> DirectoryBundleProbe {
    if !dir.is_dir() {
        return DirectoryBundleProbe::EmptyDir;
    }
    let mut any_present = false;
    let mut missing = Vec::new();
    let mut invalid = Vec::new();
    let mut opened: [Option<MappedMpnnWeights>; 4] = [None, None, None, None];

    for (idx, &(filename, expected_kind)) in CANONICAL_MPNN_BUNDLE_SLOTS.iter().enumerate() {
        let path = dir.join(filename);
        if !path.exists() {
            missing.push(filename.to_owned());
            continue;
        }
        any_present = true;
        match MappedMpnnWeights::open_path(&path, Some(expected_kind)) {
            Ok(w) => opened[idx] = Some(w),
            Err(err) => invalid.push(MpnnInvalidFileDetail {
                filename: filename.to_owned(),
                error: err.to_string(),
            }),
        }
    }

    if !any_present {
        return DirectoryBundleProbe::EmptyDir;
    }
    if !missing.is_empty() || !invalid.is_empty() {
        return DirectoryBundleProbe::IncompleteOrInvalid {
            dir: dir.to_path_buf(),
            missing,
            invalid,
        };
    }

    let [Some(w020), Some(w002), Some(w_sol), Some(w_mem)] = opened else {
        unreachable!("all 4 canonical slots validated above");
    };
    let primary_cfg = w020.config();
    for (filename, cand_cfg) in [
        (PROTEIN_MPNN_002_WEIGHTS_FILENAME, w002.config()),
        (SOLUBLE_MPNN_WEIGHTS_FILENAME, w_sol.config()),
        (MEMBRANE_MPNN_WEIGHTS_FILENAME, w_mem.config()),
    ] {
        if cand_cfg.k_neighbors != primary_cfg.k_neighbors
            || cand_cfg.max_rel_pos != primary_cfg.max_rel_pos
        {
            invalid.push(MpnnInvalidFileDetail {
                filename: filename.to_owned(),
                error: format!(
                    "geometry (k_neighbors={}, max_rel_pos={}) disagrees with {} (k_neighbors={}, max_rel_pos={})",
                    cand_cfg.k_neighbors,
                    cand_cfg.max_rel_pos,
                    PROTEIN_MPNN_WEIGHTS_FILENAME,
                    primary_cfg.k_neighbors,
                    primary_cfg.max_rel_pos,
                ),
            });
        }
    }
    if !invalid.is_empty() {
        return DirectoryBundleProbe::IncompleteOrInvalid {
            dir: dir.to_path_buf(),
            missing,
            invalid,
        };
    }

    match MpnnModelSet::with_multi_noise(Some(w020), Some(w002), Some(Arc::new(w_sol)), Some(w_mem))
    {
        Ok(set) => {
            let Some(inventory) = set.bundle_inventory() else {
                return DirectoryBundleProbe::IncompleteOrInvalid {
                    dir: dir.to_path_buf(),
                    missing,
                    invalid: vec![MpnnInvalidFileDetail {
                        filename: PROTEIN_MPNN_WEIGHTS_FILENAME.to_owned(),
                        error: "4-model bundle failed inventory assembly".to_owned(),
                    }],
                };
            };
            DirectoryBundleProbe::ValidFull { set, inventory }
        }
        Err(err) => DirectoryBundleProbe::IncompleteOrInvalid {
            dir: dir.to_path_buf(),
            missing,
            invalid: vec![MpnnInvalidFileDetail {
                filename: PROTEIN_MPNN_WEIGHTS_FILENAME.to_owned(),
                error: err.to_string(),
            }],
        },
    }
}

fn format_incomplete_bundle_error(
    source_label: &str,
    dir: &Path,
    missing: &[String],
    invalid: &[MpnnInvalidFileDetail],
    probed_dirs: &[PathBuf],
    include_recovery_hint: bool,
) -> anyhow::Error {
    let mut msg = format!(
        "Invalid or incomplete 4-model MPNN weight bundle ({source_label}) in '{}'",
        dir.display()
    );
    if !missing.is_empty() {
        let _ = write!(
            msg,
            "; missing {}/4 required file(s): [{}]",
            missing.len(),
            missing.join(", ")
        );
    }
    if !invalid.is_empty() {
        let details: Vec<String> = invalid
            .iter()
            .map(|d| format!("{} ({})", d.filename, d.error))
            .collect();
        let _ = write!(msg, "; invalid file(s): [{}]", details.join("; "));
    }
    if probed_dirs.len() > 1 {
        let dirs: Vec<String> = probed_dirs
            .iter()
            .map(|p| p.display().to_string())
            .collect();
        let _ = write!(msg, "; probed paths: [{}]", dirs.join(", "));
    }
    if include_recovery_hint {
        msg.push_str(
            ". Provide all 4 canonical .pvmpnn models via --mpnn-dir <DIR> or PVAULT_MPNN_DIR=<DIR>, or pass --allow-no-mpnn (PVAULT_ALLOW_NO_MPNN=1) to explicitly disable 3D MPNN scoring.",
        );
    }
    anyhow::anyhow!(msg)
}

fn load_full_bundle_from_dir_strict(
    dir: &Path,
    source_label: &str,
) -> anyhow::Result<(MpnnModelSet, MpnnBundleInventory)> {
    if !dir.is_dir() {
        let required: Vec<&str> = CANONICAL_MPNN_BUNDLE_SLOTS
            .iter()
            .map(|(name, _)| *name)
            .collect();
        anyhow::bail!(
            "MPNN directory ({source_label}) '{}' does not exist or is not a directory (required 4-model bundle: [{}]). Provide --mpnn-dir <DIR>, set PVAULT_MPNN_DIR=<DIR>, or pass --allow-no-mpnn (PVAULT_ALLOW_NO_MPNN=1).",
            dir.display(),
            required.join(", ")
        );
    }
    match probe_dir_for_full_bundle(dir) {
        DirectoryBundleProbe::ValidFull { set, inventory } => Ok((set, inventory)),
        DirectoryBundleProbe::EmptyDir => {
            let missing: Vec<String> = CANONICAL_MPNN_BUNDLE_SLOTS
                .iter()
                .map(|(name, _)| (*name).to_owned())
                .collect();
            Err(format_incomplete_bundle_error(
                source_label,
                dir,
                &missing,
                &[],
                &[dir.to_path_buf()],
                true,
            ))
        }
        DirectoryBundleProbe::IncompleteOrInvalid {
            dir,
            missing,
            invalid,
        } => Err(format_incomplete_bundle_error(
            source_label,
            &dir,
            &missing,
            &invalid,
            std::slice::from_ref(&dir),
            true,
        )),
    }
}

fn dedup_probe_dirs(dirs: &[PathBuf]) -> Vec<PathBuf> {
    let mut out = Vec::with_capacity(dirs.len());
    for d in dirs {
        if !out.iter().any(|existing| existing == d) {
            out.push(d.clone());
        }
    }
    out
}

fn read_env_mpnn_dir() -> Option<PathBuf> {
    std::env::var_os(PVAULT_MPNN_DIR_ENV)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
}

/// Pure, zero-env-mutation Total Resolution Precedence Table evaluator (`INV-MPNN-FAIL-CLOSED-1`):
///
/// 1. Contradictory explicit CLI `--mpnn-dir` + `MpnnLoadPolicy::DisabledByFlag` -> fail closed.
/// 2. `MpnnLoadPolicy::DisabledByFlag` (no explicit CLI dir) -> overrides ambient `PVAULT_MPNN_DIR`,
///    returning `DisabledByFlag` when `source_3d == Present` or `NotRequiredNo3d` when `Absent` (`0 B` mapped).
/// 3. Explicit CLI `--mpnn-dir` -> strict 4-model fail-closed load (zero fallthrough).
/// 4. Explicit `PVAULT_MPNN_DIR` -> strict 4-model fail-closed load (zero fallthrough).
/// 5. Implicit discovery when `source_3d == Present` -> probes `implicit_probe_dirs` in order,
///    failing closed on missing, partial (`1..=3` of `4`), or corrupt bundles.
/// 6. Implicit discovery when `source_3d == Absent` -> `NotRequiredNo3d` (`0 B` mapped).
pub fn resolve_mpnn_bundle_with_env_and_probe_dirs(
    explicit_cli_dir: Option<&Path>,
    env_mpnn_dir: Option<&Path>,
    policy: MpnnLoadPolicy,
    source_3d: Mpnn3dSourcePresence,
    implicit_probe_dirs: &[PathBuf],
) -> anyhow::Result<ResolvedMpnnBundle> {
    if let Some(dir) = explicit_cli_dir
        && policy == MpnnLoadPolicy::DisabledByFlag
    {
        anyhow::bail!(
            "Contradictory MPNN configuration: explicit --mpnn-dir / --mpnn-weights '{}' cannot be combined with --allow-no-mpnn / PVAULT_ALLOW_NO_MPNN",
            dir.display()
        );
    }

    if policy == MpnnLoadPolicy::DisabledByFlag {
        return Ok(if source_3d.is_present() {
            ResolvedMpnnBundle::disabled_by_flag()
        } else {
            ResolvedMpnnBundle::not_required_no_3d()
        });
    }

    if let Some(dir) = explicit_cli_dir {
        let (set, inventory) = load_full_bundle_from_dir_strict(dir, "explicit --mpnn-dir")?;
        return Ok(ResolvedMpnnBundle::loaded(Arc::new(set), inventory));
    }

    if let Some(dir) = env_mpnn_dir.filter(|p| !p.as_os_str().is_empty()) {
        if policy == MpnnLoadPolicy::OptionalTestOnly {
            if let DirectoryBundleProbe::ValidFull { set, inventory } =
                probe_dir_for_full_bundle(dir)
            {
                return Ok(ResolvedMpnnBundle::loaded(Arc::new(set), inventory));
            }
            return Ok(ResolvedMpnnBundle::not_required_no_3d());
        }
        let (set, inventory) = load_full_bundle_from_dir_strict(dir, PVAULT_MPNN_DIR_ENV)?;
        return Ok(ResolvedMpnnBundle::loaded(Arc::new(set), inventory));
    }

    if !source_3d.is_present() {
        return Ok(ResolvedMpnnBundle::not_required_no_3d());
    }

    let probed = dedup_probe_dirs(implicit_probe_dirs);
    for dir in &probed {
        match probe_dir_for_full_bundle(dir) {
            DirectoryBundleProbe::ValidFull { set, inventory } => {
                return Ok(ResolvedMpnnBundle::loaded(Arc::new(set), inventory));
            }
            DirectoryBundleProbe::EmptyDir => {}
            DirectoryBundleProbe::IncompleteOrInvalid {
                dir,
                missing,
                invalid,
            } => {
                if policy != MpnnLoadPolicy::OptionalTestOnly {
                    return Err(format_incomplete_bundle_error(
                        "implicit 3D discovery",
                        &dir,
                        &missing,
                        &invalid,
                        &probed,
                        true,
                    ));
                }
            }
        }
    }

    if policy == MpnnLoadPolicy::OptionalTestOnly {
        return Ok(ResolvedMpnnBundle::not_required_no_3d());
    }

    let required: Vec<&str> = CANONICAL_MPNN_BUNDLE_SLOTS
        .iter()
        .map(|(name, _)| *name)
        .collect();
    let probed_strs: Vec<String> = probed.iter().map(|p| p.display().to_string()).collect();
    anyhow::bail!(
        "3D structure source is active, but no complete 4-model MPNN weight bundle was found in probed path(s) [{}]. Missing all 4 required files: [{}]. Provide --mpnn-dir <DIR>, set PVAULT_MPNN_DIR=<DIR>, or pass --allow-no-mpnn (PVAULT_ALLOW_NO_MPNN=1) to explicitly disable 3D MPNN scoring.",
        probed_strs.join(", "),
        required.join(", ")
    )
}

/// Resolves the 4-model MPNN bundle reading `PVAULT_MPNN_DIR` from the environment and probing
/// explicit `implicit_probe_dirs` when 3D is active (`INV-MPNN-FAIL-CLOSED-1`).
pub fn resolve_mpnn_bundle_with_probe_dirs(
    explicit_cli_dir: Option<&Path>,
    policy: MpnnLoadPolicy,
    source_3d: Mpnn3dSourcePresence,
    implicit_probe_dirs: &[PathBuf],
) -> anyhow::Result<ResolvedMpnnBundle> {
    let env_dir = read_env_mpnn_dir();
    resolve_mpnn_bundle_with_env_and_probe_dirs(
        explicit_cli_dir,
        env_dir.as_deref(),
        policy,
        source_3d,
        implicit_probe_dirs,
    )
}

/// Resolves the 4-model MPNN bundle against `<base_dir>/mpnn` then `<base_dir>`
/// (`INV-MPNN-FAIL-CLOSED-1`).
pub fn resolve_mpnn_bundle_for_base_dir(
    base_dir: &Path,
    explicit_cli_dir: Option<&Path>,
    policy: MpnnLoadPolicy,
    source_3d: Mpnn3dSourcePresence,
) -> anyhow::Result<ResolvedMpnnBundle> {
    let probe_dirs = [base_dir.join("mpnn"), base_dir.to_path_buf()];
    resolve_mpnn_bundle_with_probe_dirs(explicit_cli_dir, policy, source_3d, &probe_dirs)
}

/// Resolves the 4-model MPNN bundle relative to a `.pvault` / `.p3d` file's parent directory
/// (`INV-MPNN-FAIL-CLOSED-1`).
pub fn resolve_mpnn_bundle_for_vault_path(
    vault_path: &Path,
    explicit_cli_dir: Option<&Path>,
    policy: MpnnLoadPolicy,
    source_3d: Mpnn3dSourcePresence,
) -> anyhow::Result<ResolvedMpnnBundle> {
    let base_dir = vault_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    resolve_mpnn_bundle_for_base_dir(base_dir, explicit_cli_dir, policy, source_3d)
}

fn inspect_explicit_single_dir(dir: &Path) -> MpnnInspectStatus {
    if !dir.is_dir() {
        return MpnnInspectStatus::NotFound {
            probed_dirs: vec![dir.display().to_string()],
        };
    }
    match probe_dir_for_full_bundle(dir) {
        DirectoryBundleProbe::ValidFull { inventory, .. } => {
            MpnnInspectStatus::LoadedFullBundle(inventory)
        }
        DirectoryBundleProbe::EmptyDir => MpnnInspectStatus::IncompleteOrInvalid {
            dir: dir.display().to_string(),
            missing: CANONICAL_MPNN_BUNDLE_SLOTS
                .iter()
                .map(|(name, _)| (*name).to_owned())
                .collect(),
            invalid: Vec::new(),
        },
        DirectoryBundleProbe::IncompleteOrInvalid {
            dir,
            missing,
            invalid,
        } => MpnnInspectStatus::IncompleteOrInvalid {
            dir: dir.display().to_string(),
            missing,
            invalid,
        },
    }
}

/// Pure, non-failing read-only diagnostic MPNN prober backing `pvault inspect`
/// (`INV-MPNN-FAIL-CLOSED-1`).
#[must_use]
pub fn probe_mpnn_inspect_status_with_env(
    base_dir: &Path,
    explicit_cli_dir: Option<&Path>,
    env_mpnn_dir: Option<&Path>,
    source_3d: Mpnn3dSourcePresence,
) -> MpnnInspectStatus {
    if let Some(dir) = explicit_cli_dir {
        return inspect_explicit_single_dir(dir);
    }
    if let Some(dir) = env_mpnn_dir.filter(|p| !p.as_os_str().is_empty()) {
        return inspect_explicit_single_dir(dir);
    }
    if !source_3d.is_present() {
        return MpnnInspectStatus::NotApplicableNo3d;
    }
    let probed = dedup_probe_dirs(&[base_dir.join("mpnn"), base_dir.to_path_buf()]);
    for dir in &probed {
        match probe_dir_for_full_bundle(dir) {
            DirectoryBundleProbe::ValidFull { inventory, .. } => {
                return MpnnInspectStatus::LoadedFullBundle(inventory);
            }
            DirectoryBundleProbe::IncompleteOrInvalid {
                dir,
                missing,
                invalid,
            } => {
                return MpnnInspectStatus::IncompleteOrInvalid {
                    dir: dir.display().to_string(),
                    missing,
                    invalid,
                };
            }
            DirectoryBundleProbe::EmptyDir => {}
        }
    }
    MpnnInspectStatus::NotFound {
        probed_dirs: probed
            .into_iter()
            .map(|p| p.display().to_string())
            .collect(),
    }
}

/// Non-failing read-only diagnostic MPNN prober reading `PVAULT_MPNN_DIR` from the environment
/// (`pvault inspect`, `INV-MPNN-FAIL-CLOSED-1`).
#[must_use]
pub fn probe_mpnn_inspect_status(
    base_dir: &Path,
    explicit_cli_dir: Option<&Path>,
    source_3d: Mpnn3dSourcePresence,
) -> MpnnInspectStatus {
    let env_dir = read_env_mpnn_dir();
    probe_mpnn_inspect_status_with_env(base_dir, explicit_cli_dir, env_dir.as_deref(), source_3d)
}

/// Borrowed fitness-scoring MPNN weight pair routing transmembrane targets to `MembraneMPNN`
/// and soluble targets strictly to `ProteinMPNN` (`INV-MPNN-MEMBRANE-1`).
#[derive(Copy, Clone, Debug)]
pub struct FitnessMpnnRoutingWeights<'a> {
    pub protein: Option<&'a MappedMpnnWeights>,
    pub membrane: Option<&'a MappedMpnnWeights>,
}

impl<'a> FitnessMpnnRoutingWeights<'a> {
    /// Builds routing handles from a full [`MpnnModelSet`] (supports both paired and standalone
    /// `MembraneMPNN`-only directories).
    #[inline]
    #[must_use]
    pub fn from_model_set(models: &'a MpnnModelSet) -> Self {
        Self {
            protein: models.protein_mpnn().map(Arc::as_ref),
            membrane: models.membrane_mpnn().map(Arc::as_ref),
        }
    }

    /// Builds routing handles from a primary [`MappedMpnnWeights`] handle, resolving any attached
    /// `membrane()` specialist automatically.
    #[inline]
    #[must_use]
    pub fn from_protein_handle(protein: &'a MappedMpnnWeights) -> Self {
        Self {
            protein: Some(protein),
            membrane: protein.membrane().map(Arc::as_ref),
        }
    }
}

/// Cohesive borrowed target + optional `PV3DASM2` Biological Assembly 1 partner inputs for
/// [`score_fitness_tied_ddg_with_membrane_routing`] (`INV-MPNN-MULTICHAIN-ASM-1`).
#[derive(Copy, Clone, Debug)]
pub struct FitnessMpnnTargetInput<'a> {
    pub target_atoms: &'a [BackboneResidueAtoms],
    pub target_gap_runs: &'a [PolymerGapRun],
    pub target_residues: &'a [Residue],
    pub target_membrane_labels: Option<&'a [MembraneResidueLabel]>,
    pub partner_context: Option<&'a MpnnPartnerContext>,
}

fn score_protein_tied_ddg_from_prepared(
    prot_w: &MappedMpnnWeights,
    prepared: &pvault_3d::mpnn::PreparedBackboneFeatures,
    overlaid_residues: &[Residue],
    target_len: usize,
    scratch: &mut MpnnScratch,
) -> Option<MpnnTiedDdgOutput> {
    let primary_view = prot_w.primary_view().ok()?;
    let primary_out = pvault_3d::mpnn::score_single_mutants_tied_ddg_target_only_from_prepared(
        &primary_view,
        prepared,
        overlaid_residues,
        target_len,
        scratch,
    )
    .ok()?;
    let Some(comp_view) = prot_w.companion().and_then(|c| c.primary_view().ok()) else {
        return Some(primary_out);
    };
    let comp_out = pvault_3d::mpnn::score_single_mutants_tied_ddg_target_only_from_prepared(
        &comp_view,
        prepared,
        overlaid_residues,
        target_len,
        scratch,
    )
    .ok()?;
    pvault_3d::mpnn::combine_tied_ddg_outputs(&[
        (
            &primary_out,
            pvault_3d::mpnn::DEFAULT_MULTINOISE_PRIMARY_WEIGHT,
        ),
        (
            &comp_out,
            pvault_3d::mpnn::DEFAULT_MULTINOISE_COMPANION_WEIGHT,
        ),
    ])
    .ok()
}

fn score_fitness_backbone_with_membrane_routing(
    weights: FitnessMpnnRoutingWeights<'_>,
    backbone: &MpnnBackboneInput<'_>,
    full_residues: &[Residue],
    target_len: usize,
    full_membrane_labels: Option<&[MembraneResidueLabel]>,
    scratch: &mut MpnnScratch,
) -> Option<(MpnnTiedDdgOutput, MpnnMembranePriorMode)> {
    let effective_membrane = weights
        .membrane
        .or_else(|| weights.protein.and_then(|p| p.membrane().map(Arc::as_ref)));
    if let (Some(labels), Some(mem_w)) = (full_membrane_labels, effective_membrane)
        && mem_w.model_kind() == MpnnModelKind::MembraneMpnn
    {
        let mem_view = mem_w.primary_view().ok()?;
        let mem_bb = (*backbone).with_membrane_labels(labels);
        let prot_opt = weights
            .protein
            .filter(|p| p.model_kind() == MpnnModelKind::ProteinMpnn);
        if let Some(prot_w) = prot_opt {
            let m_cfg = mem_view.config();
            let p_cfg = prot_w.config();
            let (mem_out, prot_out) = if m_cfg.k_neighbors == p_cfg.k_neighbors
                && m_cfg.max_rel_pos == p_cfg.max_rel_pos
            {
                let prepared = pvault_3d::mpnn::prepare_backbone_features(
                    &mem_bb,
                    m_cfg.k_neighbors,
                    m_cfg.max_rel_pos,
                    scratch,
                )
                .ok()?;
                let mem_out =
                    pvault_3d::mpnn::score_single_mutants_tied_ddg_target_only_from_prepared(
                        &mem_view,
                        &prepared,
                        full_residues,
                        target_len,
                        scratch,
                    )
                    .ok()?;
                let prot_out = score_protein_tied_ddg_from_prepared(
                    prot_w,
                    &prepared,
                    full_residues,
                    target_len,
                    scratch,
                )?;
                (mem_out, prot_out)
            } else {
                let mem_seq = MpnnSequenceInput::new(mem_bb, full_residues);
                let mem_out = score_single_mutants_tied_ddg_target_only(
                    &mem_view, &mem_seq, target_len, scratch,
                )
                .ok()?;
                let prot_view = prot_w.view().ok()?;
                let prot_seq = MpnnSequenceInput::new(*backbone, full_residues);
                let prot_out = score_single_mutants_tied_ddg_target_only(
                    &prot_view, &prot_seq, target_len, scratch,
                )
                .ok()?;
                (mem_out, prot_out)
            };
            let combined = pvault_3d::mpnn::combine_per_site_membrane_and_soluble_tied_ddg(
                &mem_out,
                &prot_out,
                &labels[..target_len],
            )
            .ok()?;
            return Some((combined, MpnnMembranePriorMode::MembraneConditioned));
        }

        let seq_input = MpnnSequenceInput::new(mem_bb, full_residues);
        let out =
            score_single_mutants_tied_ddg_target_only(&mem_view, &seq_input, target_len, scratch)
                .ok()?;
        return Some((out, MpnnMembranePriorMode::MembraneConditioned));
    }

    let prot_w = weights.protein?;
    if prot_w.model_kind() != MpnnModelKind::ProteinMpnn {
        return None;
    }
    let view = prot_w.view().ok()?;
    let seq_input = MpnnSequenceInput::new(*backbone, full_residues);
    let out =
        score_single_mutants_tied_ddg_target_only(&view, &seq_input, target_len, scratch).ok()?;
    Some((out, MpnnMembranePriorMode::AqueousFallback))
}

/// Canonical fail-closed fitness tied-ddG router shared across `dms_scoring::backbone` and
/// external fitness-scoring callers (`INV-MPNN-MEMBRANE-1`, `INV-MPNN-MULTICHAIN-ASM-1`).
///
/// - When `input.partner_context` is `Some(partner)` and `target_len + partner.len() <= MAX_MPNN_RESIDUES`,
///   assembles the combined `[target || partner]` complex once (`chain_id = 0` target, distinct
///   `chain_ids >= 1` partners, cropped partner `PolymerGapRun`s), encodes shared
///   [`PreparedBackboneFeatures`] once across `MembraneMPNN` + `ProteinMPNN` (`v_48_020` + `v_48_002`),
///   decodes strictly `0..target_len`, and stamps [`MpnnComplexConditioningMode::BioAssemblyComplex`].
/// - Otherwise runs the exact zero-overhead monomeric path (`0.0 ULP` unchanged) and stamps
///   [`MpnnComplexConditioningMode::MonomericFallback`].
#[must_use]
pub fn score_fitness_tied_ddg_with_membrane_routing(
    weights: FitnessMpnnRoutingWeights<'_>,
    input: &FitnessMpnnTargetInput<'_>,
    scratch: &mut MpnnScratch,
) -> Option<(MpnnTiedDdgOutput, MpnnConditioningProvenance)> {
    let target_len = input.target_atoms.len();
    if target_len == 0 || input.target_residues.len() != target_len {
        return None;
    }
    if let Some(partner) = input.partner_context
        && let Some(assembled) = assemble_complex_backbone(
            &ComplexTargetSlice {
                atoms: input.target_atoms,
                gap_runs: input.target_gap_runs,
                residues: input.target_residues,
                membrane_labels: input.target_membrane_labels,
            },
            partner,
            MAX_MPNN_RESIDUES,
        )
    {
        let bb = assembled.as_backbone_input();
        let (out, membrane_prior) = score_fitness_backbone_with_membrane_routing(
            weights,
            &bb,
            &assembled.residues,
            assembled.target_len,
            assembled.membrane_labels.as_deref(),
            scratch,
        )?;
        return Some((
            out,
            MpnnConditioningProvenance::new(
                membrane_prior,
                MpnnComplexConditioningMode::BioAssemblyComplex,
            ),
        ));
    }

    let bb =
        MpnnBackboneInput::single_chain(input.target_atoms).with_gap_runs(input.target_gap_runs);
    let (out, membrane_prior) = score_fitness_backbone_with_membrane_routing(
        weights,
        &bb,
        input.target_residues,
        target_len,
        input.target_membrane_labels,
        scratch,
    )?;
    Some((
        out,
        MpnnConditioningProvenance::new(
            membrane_prior,
            MpnnComplexConditioningMode::MonomericFallback,
        ),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use pvault_3d::mpnn::{
        MPNN_VOCAB_SIZE, MpnnConfig, canonical_tensor_lengths_for_kind, serialize_mpnn_weights,
    };

    fn write_tiny_pvmpnn(path: &Path, kind: MpnnModelKind) {
        write_tiny_pvmpnn_with_k(path, kind, 4);
    }

    fn write_full_tiny_bundle(dir: &Path) {
        std::fs::create_dir_all(dir).expect("mkdir mpnn");
        for &(filename, kind) in &CANONICAL_MPNN_BUNDLE_SLOTS {
            write_tiny_pvmpnn(&dir.join(filename), kind);
        }
    }

    fn write_tiny_pvmpnn_with_k(path: &Path, kind: MpnnModelKind, k_neighbors: usize) {
        let cfg = MpnnConfig {
            hidden_dim: 16,
            pos_emb_dim: 16,
            num_enc_layers: 1,
            num_dec_layers: 1,
            k_neighbors,
            num_rbf: 2,
            max_rel_pos: 4,
            vocab_size: MPNN_VOCAB_SIZE,
        };
        let lens = canonical_tensor_lengths_for_kind(cfg, kind);
        let owned: Vec<Vec<f32>> = lens.iter().map(|&n| vec![0.02_f32; n]).collect();
        let refs: Vec<&[f32]> = owned.iter().map(Vec::as_slice).collect();
        let buf =
            serialize_mpnn_weights(cfg, kind, &refs, "MIT License (test)").expect("serialize");
        std::fs::write(path, buf.as_bytes()).expect("write pvmpnn");
    }

    #[test]
    fn test_rm172_strict_4_model_bundle_rejects_missing_partial_corrupt_and_mismatched() {
        let tmp = tempfile::tempdir().expect("tempdir");

        // 1. Missing directory and empty directory both fail closed listing required filenames.
        let missing_err = MpnnModelSet::discover_from_dir_strict(&tmp.path().join("nope"))
            .expect_err("missing dir must fail");
        assert!(
            missing_err
                .to_string()
                .contains(PROTEIN_MPNN_WEIGHTS_FILENAME)
        );
        let empty_err =
            MpnnModelSet::discover_from_dir_strict(tmp.path()).expect_err("empty dir must fail");
        assert!(empty_err.to_string().contains("missing 4/4"));

        // 2. Partial bundles (1/4, 2/4, 3/4) MUST fail closed listing exact missing files.
        let mpnn_dir = tmp.path().join("mpnn");
        std::fs::create_dir_all(&mpnn_dir).expect("mkdir");
        write_tiny_pvmpnn(
            &mpnn_dir.join(PROTEIN_MPNN_WEIGHTS_FILENAME),
            MpnnModelKind::ProteinMpnn,
        );
        let err_1 = MpnnModelSet::discover_from_dir_strict(&mpnn_dir).expect_err("1/4 must fail");
        assert!(err_1.to_string().contains("missing 3/4"));
        assert!(
            err_1
                .to_string()
                .contains(PROTEIN_MPNN_002_WEIGHTS_FILENAME)
        );
        assert!(err_1.to_string().contains(SOLUBLE_MPNN_WEIGHTS_FILENAME));
        assert!(err_1.to_string().contains(MEMBRANE_MPNN_WEIGHTS_FILENAME));

        write_tiny_pvmpnn(
            &mpnn_dir.join(PROTEIN_MPNN_002_WEIGHTS_FILENAME),
            MpnnModelKind::ProteinMpnn,
        );
        let err_2 = MpnnModelSet::discover_from_dir_strict(&mpnn_dir).expect_err("2/4 must fail");
        assert!(err_2.to_string().contains("missing 2/4"));

        write_tiny_pvmpnn(
            &mpnn_dir.join(SOLUBLE_MPNN_WEIGHTS_FILENAME),
            MpnnModelKind::SolubleMpnn,
        );
        let err_3 = MpnnModelSet::discover_from_dir_strict(&mpnn_dir).expect_err("3/4 must fail");
        assert!(err_3.to_string().contains("missing 1/4"));
        assert!(err_3.to_string().contains(MEMBRANE_MPNN_WEIGHTS_FILENAME));

        // 3. Complete 4/4 bundle succeeds and builds exact 4-slot inventory.
        write_tiny_pvmpnn(
            &mpnn_dir.join(MEMBRANE_MPNN_WEIGHTS_FILENAME),
            MpnnModelKind::MembraneMpnn,
        );
        let full = MpnnModelSet::discover_from_dir_strict(&mpnn_dir).expect("4/4 strict ok");
        assert_eq!(full.protein_mpnn_checkpoint_count(), 2);
        assert!(full.protein_mpnn().expect("prot").companion().is_some());
        assert!(full.protein_mpnn().expect("prot").membrane().is_some());
        assert!(full.soluble_mpnn().is_some());
        assert!(full.membrane_mpnn().is_some());
        assert_eq!(
            full.rescue_weights().map(|(_, k)| k),
            Some(MpnnModelKind::SolubleMpnn)
        );
        let inv = full.bundle_inventory().expect("4-slot inventory");
        assert_eq!(inv.models.len(), 4);
        assert_eq!(inv.models[0].filename, PROTEIN_MPNN_WEIGHTS_FILENAME);
        assert_eq!(inv.models[0].kind, MpnnModelKind::ProteinMpnn);
        assert!(inv.models[0].byte_len > 64);
        assert_eq!(inv.models[1].filename, PROTEIN_MPNN_002_WEIGHTS_FILENAME);
        assert_eq!(inv.models[2].filename, SOLUBLE_MPNN_WEIGHTS_FILENAME);
        assert_eq!(inv.models[2].kind, MpnnModelKind::SolubleMpnn);
        assert_eq!(inv.models[3].filename, MEMBRANE_MPNN_WEIGHTS_FILENAME);
        assert_eq!(inv.models[3].kind, MpnnModelKind::MembraneMpnn);

        // MpnnModelSet::new preserves attached companion() and membrane() coherently.
        let rebuilt = MpnnModelSet::new(full.protein_mpnn().cloned(), full.soluble_mpnn().cloned());
        assert!(rebuilt.bundle_inventory().is_some());

        // Cross-kind attachment guards fail closed.
        let sol = full.soluble_mpnn().expect("sol").as_ref().clone();
        let mem = full.membrane_mpnn().expect("mem").clone();
        assert!(sol.with_membrane(Arc::clone(&mem)).is_err());
        assert!(
            mem.as_ref()
                .clone()
                .with_companion(Arc::clone(&mem))
                .is_err()
        );
    }

    #[test]
    fn test_rm172_strict_4_model_bundle_rejects_corrupt_wrong_kind_and_geometry_mismatch() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let mpnn_dir = tmp.path().join("mpnn");
        write_full_tiny_bundle(&mpnn_dir);

        // 1. Corrupt bytes in any file fails closed naming the corrupt file.
        std::fs::write(
            mpnn_dir.join(SOLUBLE_MPNN_WEIGHTS_FILENAME),
            b"corrupt_bytes_0123456789",
        )
        .expect("write corrupt");
        let err_corrupt =
            MpnnModelSet::discover_from_dir_strict(&mpnn_dir).expect_err("corrupt must fail");
        assert!(
            err_corrupt
                .to_string()
                .contains(SOLUBLE_MPNN_WEIGHTS_FILENAME)
        );

        // 2. Wrong model_kind fails closed.
        write_tiny_pvmpnn(
            &mpnn_dir.join(SOLUBLE_MPNN_WEIGHTS_FILENAME),
            MpnnModelKind::ProteinMpnn,
        );
        assert!(MpnnModelSet::discover_from_dir_strict(&mpnn_dir).is_err());
        write_tiny_pvmpnn(
            &mpnn_dir.join(SOLUBLE_MPNN_WEIGHTS_FILENAME),
            MpnnModelKind::SolubleMpnn,
        );

        // 3. Geometry mismatch on any companion (soluble or membrane) fails closed.
        write_tiny_pvmpnn_with_k(
            &mpnn_dir.join(SOLUBLE_MPNN_WEIGHTS_FILENAME),
            MpnnModelKind::SolubleMpnn,
            8,
        );
        let err_sol_k = MpnnModelSet::discover_from_dir_strict(&mpnn_dir)
            .expect_err("soluble geometry mismatch must fail");
        assert!(
            err_sol_k
                .to_string()
                .contains(SOLUBLE_MPNN_WEIGHTS_FILENAME)
        );
        write_tiny_pvmpnn(
            &mpnn_dir.join(SOLUBLE_MPNN_WEIGHTS_FILENAME),
            MpnnModelKind::SolubleMpnn,
        );

        write_tiny_pvmpnn_with_k(
            &mpnn_dir.join(MEMBRANE_MPNN_WEIGHTS_FILENAME),
            MpnnModelKind::MembraneMpnn,
            8,
        );
        assert!(MpnnModelSet::discover_from_dir_strict(&mpnn_dir).is_err());
    }

    #[test]
    fn test_rm172_precedence_explicit_env_and_opt_out() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let base_dir = tmp.path().join("base");
        let valid_mpnn = base_dir.join("mpnn");
        let partial_dir = tmp.path().join("partial");
        std::fs::create_dir_all(&base_dir).expect("mkdir base");
        std::fs::create_dir_all(&partial_dir).expect("mkdir partial");
        write_full_tiny_bundle(&valid_mpnn);
        write_tiny_pvmpnn(
            &partial_dir.join(PROTEIN_MPNN_WEIGHTS_FILENAME),
            MpnnModelKind::ProteinMpnn,
        );
        let probe_dirs = [valid_mpnn.clone(), base_dir];

        // Row 1: Contradictory explicit --mpnn-dir + DisabledByFlag fails closed immediately.
        let contra = resolve_mpnn_bundle_with_env_and_probe_dirs(
            Some(&valid_mpnn),
            None,
            MpnnLoadPolicy::DisabledByFlag,
            Mpnn3dSourcePresence::Present,
            &probe_dirs,
        )
        .expect_err("explicit dir + DisabledByFlag must fail");
        assert!(contra.to_string().contains("Contradictory"));

        // Row 3: DisabledByFlag overrides broken ambient PVAULT_MPNN_DIR cleanly (0 B mapped).
        let opt_out_3d = resolve_mpnn_bundle_with_env_and_probe_dirs(
            None,
            Some(&partial_dir),
            MpnnLoadPolicy::DisabledByFlag,
            Mpnn3dSourcePresence::Present,
            &probe_dirs,
        )
        .expect("opt-out with 3D ok");
        assert!(opt_out_3d.models.is_none());
        assert_eq!(opt_out_3d.status, MpnnRuntimeStatus::DisabledByFlag);

        let opt_out_no3d = resolve_mpnn_bundle_with_env_and_probe_dirs(
            None,
            Some(&partial_dir),
            MpnnLoadPolicy::DisabledByFlag,
            Mpnn3dSourcePresence::Absent,
            &probe_dirs,
        )
        .expect("opt-out without 3D ok");
        assert!(opt_out_no3d.models.is_none());
        assert_eq!(opt_out_no3d.status, MpnnRuntimeStatus::NotRequiredNo3d);

        // Row 4: Explicit CLI --mpnn-dir fails closed on partial/empty with zero fallthrough.
        assert!(
            resolve_mpnn_bundle_with_env_and_probe_dirs(
                Some(&partial_dir),
                Some(&valid_mpnn),
                MpnnLoadPolicy::RequireIf3dOrExplicit,
                Mpnn3dSourcePresence::Present,
                &probe_dirs,
            )
            .is_err()
        );

        // Row 5: Explicit PVAULT_MPNN_DIR fails closed with ZERO fallthrough to valid <base>/mpnn.
        let env_err = resolve_mpnn_bundle_with_env_and_probe_dirs(
            None,
            Some(&partial_dir),
            MpnnLoadPolicy::RequireIf3dOrExplicit,
            Mpnn3dSourcePresence::Present,
            &probe_dirs,
        )
        .expect_err("broken PVAULT_MPNN_DIR must fail closed without fallthrough");
        assert!(env_err.to_string().contains(PVAULT_MPNN_DIR_ENV));
    }

    #[test]
    fn test_rm172_implicit_discovery() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let base_dir = tmp.path().join("base");
        let valid_mpnn = base_dir.join("mpnn");
        let empty_dir = tmp.path().join("empty");
        std::fs::create_dir_all(&base_dir).expect("mkdir base");
        std::fs::create_dir_all(&empty_dir).expect("mkdir empty");
        write_full_tiny_bundle(&valid_mpnn);
        let probe_dirs = [valid_mpnn, base_dir];

        // Row 6a: Implicit discovery with 3D present loads valid 4-model <base>/mpnn.
        let implicit_ok = resolve_mpnn_bundle_with_env_and_probe_dirs(
            None,
            None,
            MpnnLoadPolicy::RequireIf3dOrExplicit,
            Mpnn3dSourcePresence::Present,
            &probe_dirs,
        )
        .expect("implicit 4/4 ok");
        assert!(implicit_ok.models.is_some());
        assert!(implicit_ok.status.is_loaded());

        // Row 6a (partial in <base>/mpnn): fails closed instead of cross-mixing with <base>.
        let split_base = tmp.path().join("split");
        let split_mpnn = split_base.join("mpnn");
        std::fs::create_dir_all(&split_mpnn).expect("mkdir split");
        write_tiny_pvmpnn(
            &split_mpnn.join(PROTEIN_MPNN_WEIGHTS_FILENAME),
            MpnnModelKind::ProteinMpnn,
        );
        write_full_tiny_bundle(&split_base);
        assert!(
            resolve_mpnn_bundle_with_env_and_probe_dirs(
                None,
                None,
                MpnnLoadPolicy::RequireIf3dOrExplicit,
                Mpnn3dSourcePresence::Present,
                &[split_mpnn, split_base],
            )
            .is_err()
        );

        // Row 6a (absent): fails closed listing recovery flag; Row 6b (no 3D): NotRequiredNo3d.
        let absent_err = resolve_mpnn_bundle_with_env_and_probe_dirs(
            None,
            None,
            MpnnLoadPolicy::RequireIf3dOrExplicit,
            Mpnn3dSourcePresence::Present,
            &[empty_dir.join("mpnn"), empty_dir.clone()],
        )
        .expect_err("absent bundle with 3D must fail closed");
        assert!(absent_err.to_string().contains("--allow-no-mpnn"));

        let no3d = resolve_mpnn_bundle_with_env_and_probe_dirs(
            None,
            None,
            MpnnLoadPolicy::RequireIf3dOrExplicit,
            Mpnn3dSourcePresence::Absent,
            &[empty_dir.join("mpnn"), empty_dir.clone()],
        )
        .expect("no 3D ok");
        assert!(no3d.models.is_none());
        assert_eq!(no3d.status, MpnnRuntimeStatus::NotRequiredNo3d);
    }

    #[test]
    fn test_rm172_inspect_probing_is_non_failing() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let base_dir = tmp.path().join("base");
        let valid_mpnn = base_dir.join("mpnn");
        let empty_dir = tmp.path().join("empty");
        let partial_dir = tmp.path().join("partial");
        std::fs::create_dir_all(&base_dir).expect("mkdir base");
        std::fs::create_dir_all(&empty_dir).expect("mkdir empty");
        std::fs::create_dir_all(&partial_dir).expect("mkdir partial");
        write_full_tiny_bundle(&valid_mpnn);
        write_tiny_pvmpnn(
            &partial_dir.join(PROTEIN_MPNN_WEIGHTS_FILENAME),
            MpnnModelKind::ProteinMpnn,
        );

        assert_eq!(
            probe_mpnn_inspect_status_with_env(
                &empty_dir,
                None,
                None,
                Mpnn3dSourcePresence::Absent,
            ),
            MpnnInspectStatus::NotApplicableNo3d
        );
        assert!(matches!(
            probe_mpnn_inspect_status_with_env(
                &base_dir,
                None,
                None,
                Mpnn3dSourcePresence::Present,
            ),
            MpnnInspectStatus::LoadedFullBundle(_)
        ));
        assert!(matches!(
            probe_mpnn_inspect_status_with_env(
                &empty_dir,
                None,
                None,
                Mpnn3dSourcePresence::Present,
            ),
            MpnnInspectStatus::NotFound { .. }
        ));
        match probe_mpnn_inspect_status_with_env(
            &empty_dir,
            Some(&partial_dir),
            None,
            Mpnn3dSourcePresence::Present,
        ) {
            MpnnInspectStatus::IncompleteOrInvalid {
                missing, invalid, ..
            } => {
                assert_eq!(missing.len(), 3);
                assert!(invalid.is_empty());
            }
            other => panic!("expected IncompleteOrInvalid, got {other:?}"),
        }
    }

    #[test]
    fn test_fitness_routing_fails_closed_for_membrane_handle_on_soluble_chain() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let mem_path = tmp.path().join(MEMBRANE_MPNN_WEIGHTS_FILENAME);
        write_tiny_pvmpnn_with_k(&mem_path, MpnnModelKind::MembraneMpnn, 4);
        let mem = MappedMpnnWeights::open_path(&mem_path, Some(MpnnModelKind::MembraneMpnn))
            .expect("open mem");
        let seq = [Residue::A; 6];
        let angles = [(-1.05_f32, -0.78, core::f32::consts::PI); 6];
        let atoms = pvault_3d::nerf::synthesize_ideal_backbone(&seq, &angles);
        let mut scratch = MpnnScratch::new();
        assert!(
            score_fitness_tied_ddg_with_membrane_routing(
                FitnessMpnnRoutingWeights {
                    protein: Some(&mem),
                    membrane: Some(&mem),
                },
                &FitnessMpnnTargetInput {
                    target_atoms: &atoms,
                    target_gap_runs: &[],
                    target_residues: &seq,
                    target_membrane_labels: None,
                    partner_context: None,
                },
                &mut scratch,
            )
            .is_none()
        );
    }

    #[test]
    fn test_fitness_routing_stamps_bioassembly_complex_vs_monomeric_provenance() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let prot_path = tmp.path().join(PROTEIN_MPNN_WEIGHTS_FILENAME);
        write_tiny_pvmpnn_with_k(&prot_path, MpnnModelKind::ProteinMpnn, 4);
        let prot = MappedMpnnWeights::open_path(&prot_path, Some(MpnnModelKind::ProteinMpnn))
            .expect("open prot");
        let seq = [Residue::L; 6];
        let angles = [(-1.05_f32, -0.78, core::f32::consts::PI); 6];
        let atoms = pvault_3d::nerf::synthesize_ideal_backbone(&seq, &angles);
        let mut partner_atoms = atoms.clone();
        for a in &mut partner_atoms {
            for pt in [&mut a.n, &mut a.ca, &mut a.c, &mut a.o, &mut a.cb] {
                pt[1] += 6.0;
            }
        }
        let partner = MpnnPartnerContext {
            atoms: partner_atoms,
            residues: seq.to_vec(),
            chain_ids: vec![1u16; 6],
            partner_gap_runs: Vec::new(),
            membrane_labels: None,
        };
        let mut scratch = MpnnScratch::new();

        let (mono_out, mono_prov) = score_fitness_tied_ddg_with_membrane_routing(
            FitnessMpnnRoutingWeights::from_protein_handle(&prot),
            &FitnessMpnnTargetInput {
                target_atoms: &atoms,
                target_gap_runs: &[],
                target_residues: &seq,
                target_membrane_labels: None,
                partner_context: None,
            },
            &mut scratch,
        )
        .expect("mono ok");
        assert_eq!(mono_out.ddg_log_odds.len(), 6);
        assert_eq!(
            mono_prov.complex_conditioning,
            MpnnComplexConditioningMode::MonomericFallback
        );

        let (cplx_out, cplx_prov) = score_fitness_tied_ddg_with_membrane_routing(
            FitnessMpnnRoutingWeights::from_protein_handle(&prot),
            &FitnessMpnnTargetInput {
                target_atoms: &atoms,
                target_gap_runs: &[],
                target_residues: &seq,
                target_membrane_labels: None,
                partner_context: Some(&partner),
            },
            &mut scratch,
        )
        .expect("complex ok");
        assert_eq!(cplx_out.ddg_log_odds.len(), 6);
        assert_eq!(
            cplx_prov.complex_conditioning,
            MpnnComplexConditioningMode::BioAssemblyComplex
        );
    }
}
