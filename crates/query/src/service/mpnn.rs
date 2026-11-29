//! Zero-Copy `Arc<Mmap>` `ProteinMPNN` / `SolubleMPNN` Weight Discovery & Management
//! (`pvault_query::service::mpnn`, `INV-MPNN-WAVE2-MMAP-1`, `INV-INGEST-OVER-STARTUP`).
//!
//! Maps immutable `PVMPNN01` weight sidecars (`proteinmpnn_v48_020.pvmpnn`,
//! `solublempnn_v48_020.pvmpnn`) once read-only via `memmap2::Mmap`, validates CRC-32C + weight
//! finiteness once via [`pvault_3d::mpnn::validate_mpnn_bytes`], and hands out `< 1 µs` zero-copy
//! [`MpnnWeightsView`] borrows with zero heap weight cloning and `0 B` RAM when absent.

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

/// Environment variable overriding implicit `.pvmpnn` weight directory auto-discovery.
pub const PVAULT_MPNN_DIR_ENV: &str = "PVAULT_MPNN_DIR";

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
}

/// Container holding optional zero-copy `ProteinMPNN` (`v_48_020` + optional `v_48_002` multi-noise
/// companion), `MembraneMPNN` (`per_residue_label_membrane_mpnn_v_48_020`), and `SolubleMPNN`
/// weight handles (`0 B` weight RAM and `is_empty() == true` when weights are not installed;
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

    /// Strict fail-closed loader for an explicit `--mpnn-dir <DIR>` CLI flag
    /// (`INV-MPNN-WAVE2-MMAP-1`, `INV-MPNN-SITE-GATE-MULTINOISE-1`, `INV-MPNN-MEMBRANE-1`).
    ///
    /// Fails closed if `dir` is not an existing directory, if any recognized `.pvmpnn` file in
    /// `dir` fails validation (corrupt, truncated, non-finite, wrong `MpnnModelKind`, or
    /// geometry-incompatible `v_48_002` / `membrane_mpnn_v48_020`), OR if zero recognized
    /// `.pvmpnn` files exist in `dir`.
    pub fn discover_from_dir_strict(dir: &Path) -> anyhow::Result<Self> {
        if !dir.is_dir() {
            anyhow::bail!(
                "Explicit --mpnn-dir '{}' does not exist or is not a directory",
                dir.display()
            );
        }
        let protein_020 = open_if_exists_strict(
            &dir.join(PROTEIN_MPNN_WEIGHTS_FILENAME),
            MpnnModelKind::ProteinMpnn,
        )?;
        let protein_002 = open_if_exists_strict(
            &dir.join(PROTEIN_MPNN_002_WEIGHTS_FILENAME),
            MpnnModelKind::ProteinMpnn,
        )?;
        let soluble_mpnn = open_if_exists_strict(
            &dir.join(SOLUBLE_MPNN_WEIGHTS_FILENAME),
            MpnnModelKind::SolubleMpnn,
        )?
        .map(Arc::new);
        let membrane_mpnn = open_if_exists_strict(
            &dir.join(MEMBRANE_MPNN_WEIGHTS_FILENAME),
            MpnnModelKind::MembraneMpnn,
        )?;
        let set = Self::with_multi_noise(protein_020, protein_002, soluble_mpnn, membrane_mpnn)?;
        if set.is_empty() {
            anyhow::bail!(
                "Explicit --mpnn-dir '{}' contains none of '{}', '{}', '{}', or '{}'",
                dir.display(),
                PROTEIN_MPNN_WEIGHTS_FILENAME,
                PROTEIN_MPNN_002_WEIGHTS_FILENAME,
                SOLUBLE_MPNN_WEIGHTS_FILENAME,
                MEMBRANE_MPNN_WEIGHTS_FILENAME
            );
        }
        Ok(set)
    }

    /// Fail-open implicit auto-discovery probing `PVAULT_MPNN_DIR` (if set), `<base_dir>/mpnn/`,
    /// and `<base_dir>/` in precedence order (`INV-INGEST-OVER-STARTUP`,
    /// `INV-MPNN-SITE-GATE-MULTINOISE-1`, `INV-MPNN-MEMBRANE-1`).
    ///
    /// Enforces strict same-directory pairing across the fitness bundle (`proteinmpnn_v48_020`,
    /// `proteinmpnn_v48_002`, and `membrane_mpnn_v48_020`): once any fitness sidecar is found in
    /// directory `D`, its companions are probed strictly inside `D` (never cross-mixing an
    /// override directory with a fallback directory), and incompatible membrane sidecars are
    /// dropped cleanly so `set.membrane_mpnn()` and `set.protein_mpnn().membrane()` never diverge.
    #[must_use]
    pub fn discover_optional(base_dir: &Path) -> Self {
        let mut candidate_dirs: Vec<PathBuf> = Vec::with_capacity(3);
        if let Some(env_dir) = std::env::var_os(PVAULT_MPNN_DIR_ENV).filter(|s| !s.is_empty()) {
            candidate_dirs.push(PathBuf::from(env_dir));
        }
        candidate_dirs.push(base_dir.join("mpnn"));
        candidate_dirs.push(base_dir.to_path_buf());

        let mut protein_mpnn: Option<Arc<MappedMpnnWeights>> = None;
        let mut protein_mpnn_002: Option<Arc<MappedMpnnWeights>> = None;
        let mut membrane_mpnn: Option<Arc<MappedMpnnWeights>> = None;
        let mut soluble_mpnn: Option<Arc<MappedMpnnWeights>> = None;
        for dir in &candidate_dirs {
            if !dir.is_dir() {
                continue;
            }
            if protein_mpnn.is_none() && membrane_mpnn.is_none() {
                let bundle = discover_optional_fitness_bundle_in_dir(dir);
                protein_mpnn = bundle.protein_mpnn;
                protein_mpnn_002 = bundle.protein_mpnn_002;
                membrane_mpnn = bundle.membrane_mpnn;
            }
            if soluble_mpnn.is_none() {
                soluble_mpnn = open_optional_in_dir(
                    dir,
                    SOLUBLE_MPNN_WEIGHTS_FILENAME,
                    MpnnModelKind::SolubleMpnn,
                    "SolubleMPNN",
                )
                .map(Arc::new);
            }
            if (protein_mpnn.is_some() || membrane_mpnn.is_some()) && soluble_mpnn.is_some() {
                break;
            }
        }
        Self {
            protein_mpnn,
            protein_mpnn_002,
            soluble_mpnn,
            membrane_mpnn,
        }
    }

    /// Resolves `MpnnModelSet` for a `.pvault` file path with strict explicit `--mpnn-dir`
    /// precedence over fail-open `PVAULT_MPNN_DIR` / sibling `<vault_dir>/mpnn/` auto-discovery.
    pub fn discover_for_vault_path(
        vault_path: &Path,
        explicit_mpnn_dir: Option<&Path>,
    ) -> anyhow::Result<Self> {
        if let Some(dir) = explicit_mpnn_dir {
            return Self::discover_from_dir_strict(dir);
        }
        let base_dir = vault_path.parent().unwrap_or_else(|| Path::new("."));
        Ok(Self::discover_optional(base_dir))
    }

    /// Wraps `self` in `Some(Arc::new(self))` iff non-empty, else `None` (`0 B` overhead when absent).
    #[inline]
    #[must_use]
    pub fn into_opt_arc(self) -> Option<Arc<Self>> {
        (!self.is_empty()).then(|| Arc::new(self))
    }
}

struct DiscoveredFitnessBundle {
    protein_mpnn: Option<Arc<MappedMpnnWeights>>,
    protein_mpnn_002: Option<Arc<MappedMpnnWeights>>,
    membrane_mpnn: Option<Arc<MappedMpnnWeights>>,
}

fn open_if_exists_strict(
    path: &Path,
    expected_kind: MpnnModelKind,
) -> anyhow::Result<Option<MappedMpnnWeights>> {
    if path.exists() {
        Ok(Some(MappedMpnnWeights::open_path(
            path,
            Some(expected_kind),
        )?))
    } else {
        Ok(None)
    }
}

fn open_optional_in_dir(
    dir: &Path,
    filename: &str,
    expected_kind: MpnnModelKind,
    label: &str,
) -> Option<MappedMpnnWeights> {
    let path = dir.join(filename);
    if !path.is_file() {
        return None;
    }
    match MappedMpnnWeights::open_path(&path, Some(expected_kind)) {
        Ok(w) => Some(w),
        Err(err) => {
            eprintln!(
                "[pvault] warning: skipping invalid {label} sidecar '{}': {err}",
                path.display()
            );
            None
        }
    }
}

fn discover_optional_fitness_bundle_in_dir(dir: &Path) -> DiscoveredFitnessBundle {
    let w020 = open_optional_in_dir(
        dir,
        PROTEIN_MPNN_WEIGHTS_FILENAME,
        MpnnModelKind::ProteinMpnn,
        "ProteinMPNN",
    );
    let w002 = open_optional_in_dir(
        dir,
        PROTEIN_MPNN_002_WEIGHTS_FILENAME,
        MpnnModelKind::ProteinMpnn,
        "ProteinMPNN v_48_002",
    );
    let w_mem = open_optional_in_dir(
        dir,
        MEMBRANE_MPNN_WEIGHTS_FILENAME,
        MpnnModelKind::MembraneMpnn,
        "MembraneMPNN",
    );

    let (primary_raw, protein_mpnn_002) = match (w020, w002) {
        (Some(prim), Some(comp)) => {
            let comp_arc = Arc::new(comp);
            match prim.clone().with_companion(Arc::clone(&comp_arc)) {
                Ok(paired) => (Some(paired), Some(comp_arc)),
                Err(err) => {
                    eprintln!(
                        "[pvault] warning: skipping incompatible ProteinMPNN v_48_002 sidecar '{}': {err}",
                        dir.join(PROTEIN_MPNN_002_WEIGHTS_FILENAME).display()
                    );
                    (Some(prim), None)
                }
            }
        }
        (Some(prim), None) => (Some(prim), None),
        (None, Some(comp)) => (Some(comp), None),
        (None, None) => (None, None),
    };

    match (primary_raw, w_mem) {
        (Some(prim), Some(mem)) => {
            let mem_arc = Arc::new(mem);
            match prim.clone().with_membrane(Arc::clone(&mem_arc)) {
                Ok(paired) => DiscoveredFitnessBundle {
                    protein_mpnn: Some(Arc::new(paired)),
                    protein_mpnn_002,
                    membrane_mpnn: Some(mem_arc),
                },
                Err(err) => {
                    eprintln!(
                        "[pvault] warning: skipping incompatible MembraneMPNN sidecar '{}': {err}",
                        dir.join(MEMBRANE_MPNN_WEIGHTS_FILENAME).display()
                    );
                    DiscoveredFitnessBundle {
                        protein_mpnn: Some(Arc::new(prim)),
                        protein_mpnn_002,
                        membrane_mpnn: None,
                    }
                }
            }
        }
        (Some(prim), None) => DiscoveredFitnessBundle {
            protein_mpnn: Some(Arc::new(prim)),
            protein_mpnn_002,
            membrane_mpnn: None,
        },
        (None, Some(mem)) => DiscoveredFitnessBundle {
            protein_mpnn: None,
            protein_mpnn_002: None,
            membrane_mpnn: Some(Arc::new(mem)),
        },
        (None, None) => DiscoveredFitnessBundle {
            protein_mpnn: None,
            protein_mpnn_002: None,
            membrane_mpnn: None,
        },
    }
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

    #[test]
    fn test_mpnn_model_set_strict_vs_optional_discovery() {
        let tmp = tempfile::tempdir().expect("tempdir");

        // 1. Strict on empty dir fails closed; optional on empty dir returns empty set.
        assert!(MpnnModelSet::discover_from_dir_strict(tmp.path()).is_err());
        assert!(MpnnModelSet::discover_optional(tmp.path()).is_empty());

        // 2. Strict on non-existent dir fails closed.
        assert!(MpnnModelSet::discover_from_dir_strict(&tmp.path().join("nope")).is_err());

        // 3. Valid ProteinMPNN + SolubleMPNN under <base>/mpnn/
        let mpnn_dir = tmp.path().join("mpnn");
        std::fs::create_dir_all(&mpnn_dir).expect("mkdir");
        write_tiny_pvmpnn(
            &mpnn_dir.join(PROTEIN_MPNN_WEIGHTS_FILENAME),
            MpnnModelKind::ProteinMpnn,
        );
        write_tiny_pvmpnn(
            &mpnn_dir.join(SOLUBLE_MPNN_WEIGHTS_FILENAME),
            MpnnModelKind::SolubleMpnn,
        );

        let strict = MpnnModelSet::discover_from_dir_strict(&mpnn_dir).expect("strict ok");
        assert!(strict.protein_mpnn().is_some());
        assert!(strict.soluble_mpnn().is_some());
        assert_eq!(
            strict.rescue_weights().map(|(_, k)| k),
            Some(MpnnModelKind::SolubleMpnn)
        );
        let view = strict
            .protein_mpnn()
            .expect("prot")
            .view()
            .expect("fast zero-copy view");
        assert_eq!(view.model_kind(), MpnnModelKind::ProteinMpnn);

        let opt = MpnnModelSet::discover_optional(tmp.path());
        assert!(opt.protein_mpnn().is_some());
        assert!(opt.soluble_mpnn().is_some());

        // 4. Wrong model_kind in soluble file fails strict closed, degrades optional open.
        write_tiny_pvmpnn(
            &mpnn_dir.join(SOLUBLE_MPNN_WEIGHTS_FILENAME),
            MpnnModelKind::ProteinMpnn,
        );
        assert!(MpnnModelSet::discover_from_dir_strict(&mpnn_dir).is_err());
        let opt_degraded = MpnnModelSet::discover_optional(tmp.path());
        assert!(opt_degraded.protein_mpnn().is_some());
        assert!(opt_degraded.soluble_mpnn().is_none());
        assert_eq!(
            opt_degraded.rescue_weights().map(|(_, k)| k),
            Some(MpnnModelKind::ProteinMpnn)
        );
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
    fn test_mpnn_model_set_multinoise_discovery_and_same_dir_pairing() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let mpnn_dir = tmp.path().join("mpnn");
        std::fs::create_dir_all(&mpnn_dir).expect("mkdir");

        // 1. Only v_48_020 -> graceful 1-checkpoint fallback.
        write_tiny_pvmpnn_with_k(
            &mpnn_dir.join(PROTEIN_MPNN_WEIGHTS_FILENAME),
            MpnnModelKind::ProteinMpnn,
            4,
        );
        let one_ckpt = MpnnModelSet::discover_from_dir_strict(&mpnn_dir).expect("1-ckpt strict");
        assert_eq!(one_ckpt.protein_mpnn_checkpoint_count(), 1);
        assert!(one_ckpt.protein_mpnn_002().is_none());
        assert!(
            one_ckpt
                .protein_mpnn()
                .expect("prot")
                .view()
                .expect("view")
                .companion()
                .is_none()
        );

        // 2. Both v_48_020 and v_48_002 in same dir -> 2-checkpoint paired ensemble.
        write_tiny_pvmpnn_with_k(
            &mpnn_dir.join(PROTEIN_MPNN_002_WEIGHTS_FILENAME),
            MpnnModelKind::ProteinMpnn,
            4,
        );
        let two_ckpt = MpnnModelSet::discover_from_dir_strict(&mpnn_dir).expect("2-ckpt strict");
        assert_eq!(two_ckpt.protein_mpnn_checkpoint_count(), 2);
        assert!(two_ckpt.protein_mpnn_002().is_some());
        assert!(
            two_ckpt
                .protein_mpnn()
                .expect("prot")
                .view()
                .expect("view")
                .companion()
                .is_some()
        );
        assert!(
            two_ckpt
                .protein_mpnn()
                .expect("prot")
                .primary_view()
                .expect("primary view")
                .companion()
                .is_none()
        );

        // 3. Same-directory pairing in discover_optional: v_48_002 in fallback base_dir must NOT
        //    pair with v_48_020 in higher-precedence <base_dir>/mpnn/.
        std::fs::remove_file(mpnn_dir.join(PROTEIN_MPNN_002_WEIGHTS_FILENAME)).expect("rm 002");
        write_tiny_pvmpnn_with_k(
            &tmp.path().join(PROTEIN_MPNN_002_WEIGHTS_FILENAME),
            MpnnModelKind::ProteinMpnn,
            4,
        );
        let same_dir = MpnnModelSet::discover_optional(tmp.path());
        assert_eq!(same_dir.protein_mpnn_checkpoint_count(), 1);
        assert!(same_dir.protein_mpnn_002().is_none());

        // 4. Geometry-mismatched v_48_002 fails closed in strict mode and degrades to 1-ckpt in optional mode.
        write_tiny_pvmpnn_with_k(
            &mpnn_dir.join(PROTEIN_MPNN_002_WEIGHTS_FILENAME),
            MpnnModelKind::ProteinMpnn,
            8,
        );
        assert!(MpnnModelSet::discover_from_dir_strict(&mpnn_dir).is_err());
        let opt_mismatch = MpnnModelSet::discover_optional(tmp.path());
        assert_eq!(opt_mismatch.protein_mpnn_checkpoint_count(), 1);
        assert!(opt_mismatch.protein_mpnn_002().is_none());
    }

    #[test]
    fn test_mpnn_model_set_membrane_discovery_coexistence_and_routing() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let mpnn_dir = tmp.path().join("mpnn");
        std::fs::create_dir_all(&mpnn_dir).expect("mkdir");

        // 1. Standalone membrane_mpnn-only directory is valid, rescue_weights remains None.
        write_tiny_pvmpnn_with_k(
            &mpnn_dir.join(MEMBRANE_MPNN_WEIGHTS_FILENAME),
            MpnnModelKind::MembraneMpnn,
            4,
        );
        let mem_only = MpnnModelSet::discover_from_dir_strict(&mpnn_dir).expect("mem-only strict");
        assert!(!mem_only.is_empty());
        assert!(mem_only.protein_mpnn().is_none());
        assert!(mem_only.membrane_mpnn().is_some());
        assert!(mem_only.rescue_weights().is_none());

        // 2. Simultaneous protein_020 + protein_002 + membrane_mpnn + soluble_mpnn in same dir.
        write_tiny_pvmpnn_with_k(
            &mpnn_dir.join(PROTEIN_MPNN_WEIGHTS_FILENAME),
            MpnnModelKind::ProteinMpnn,
            4,
        );
        write_tiny_pvmpnn_with_k(
            &mpnn_dir.join(PROTEIN_MPNN_002_WEIGHTS_FILENAME),
            MpnnModelKind::ProteinMpnn,
            4,
        );
        write_tiny_pvmpnn_with_k(
            &mpnn_dir.join(SOLUBLE_MPNN_WEIGHTS_FILENAME),
            MpnnModelKind::SolubleMpnn,
            4,
        );
        let full = MpnnModelSet::discover_from_dir_strict(&mpnn_dir).expect("full strict");
        assert_eq!(full.protein_mpnn_checkpoint_count(), 2);
        assert!(full.membrane_mpnn().is_some());
        assert!(full.protein_mpnn().expect("prot").companion().is_some());
        assert!(full.protein_mpnn().expect("prot").membrane().is_some());
        assert_eq!(
            full.rescue_weights().map(|(_, k)| k),
            Some(MpnnModelKind::SolubleMpnn)
        );
        // MpnnModelSet::new preserves attached membrane() coherently.
        let rebuilt = MpnnModelSet::new(full.protein_mpnn().cloned(), full.soluble_mpnn().cloned());
        assert!(rebuilt.membrane_mpnn().is_some());
        assert!(rebuilt.protein_mpnn_002().is_some());

        // 3. Cross-kind attachment guards fail closed.
        let sol = full.soluble_mpnn().expect("sol").as_ref().clone();
        let mem = full.membrane_mpnn().expect("mem").clone();
        assert!(sol.with_membrane(Arc::clone(&mem)).is_err());
        assert!(
            mem.as_ref()
                .clone()
                .with_companion(Arc::clone(&mem))
                .is_err()
        );

        // 4. Geometry-mismatched membrane sidecar fails strict closed and clears both handles in
        //    discover_optional so set.membrane_mpnn() and protein_mpnn.membrane() never split-brain.
        write_tiny_pvmpnn_with_k(
            &mpnn_dir.join(MEMBRANE_MPNN_WEIGHTS_FILENAME),
            MpnnModelKind::MembraneMpnn,
            8,
        );
        assert!(MpnnModelSet::discover_from_dir_strict(&mpnn_dir).is_err());
        let opt_bad = MpnnModelSet::discover_optional(tmp.path());
        assert!(opt_bad.membrane_mpnn().is_none());
        assert!(opt_bad.protein_mpnn().expect("prot").membrane().is_none());

        // 5. Same-directory pairing: membrane_mpnn in fallback base_dir must NOT pair with
        //    protein_mpnn in higher-precedence <base_dir>/mpnn/.
        std::fs::remove_file(mpnn_dir.join(MEMBRANE_MPNN_WEIGHTS_FILENAME)).expect("rm mem");
        write_tiny_pvmpnn_with_k(
            &tmp.path().join(MEMBRANE_MPNN_WEIGHTS_FILENAME),
            MpnnModelKind::MembraneMpnn,
            4,
        );
        let same_dir = MpnnModelSet::discover_optional(tmp.path());
        assert!(same_dir.membrane_mpnn().is_none());
        assert!(same_dir.protein_mpnn().expect("prot").membrane().is_none());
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
