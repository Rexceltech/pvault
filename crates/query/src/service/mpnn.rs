//! Zero-Copy `Arc<Mmap>` `ProteinMPNN` / `SolubleMPNN` Weight Discovery & Management
//! (`pvault_query::service::mpnn`, `INV-MPNN-WAVE2-MMAP-1`, `INV-INGEST-OVER-STARTUP`).
//!
//! Maps immutable `PVMPNN01` weight sidecars (`proteinmpnn_v48_020.pvmpnn`,
//! `solublempnn_v48_020.pvmpnn`) once read-only via `memmap2::Mmap`, validates CRC-32C + weight
//! finiteness once via [`pvault_3d::mpnn::validate_mpnn_bytes`], and hands out `< 1 µs` zero-copy
//! [`MpnnWeightsView`] borrows with zero heap weight cloning and `0 B` RAM when absent.

use memmap2::Mmap;
use pvault_3d::mpnn::{
    MpnnConfig, MpnnFormatError, MpnnModelKind, MpnnWeightsProof, MpnnWeightsView,
    validate_mpnn_bytes,
};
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

/// Environment variable overriding implicit `.pvmpnn` weight directory auto-discovery.
pub const PVAULT_MPNN_DIR_ENV: &str = "PVAULT_MPNN_DIR";

/// Zero-copy read-only `Arc<Mmap>` handle to a single validated `PVMPNN01` weight sidecar,
/// optionally paired with a geometry-compatible multi-noise companion (`INV-MPNN-WAVE2-MMAP-1`,
/// `INV-MPNN-SITE-GATE-MULTINOISE-1`).
#[derive(Clone, Debug)]
pub struct MappedMpnnWeights {
    mmap: Arc<Mmap>,
    proof: MpnnWeightsProof,
    kind: MpnnModelKind,
    config: MpnnConfig,
    source_path: PathBuf,
    companion: Option<Arc<Self>>,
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
        })
    }

    /// Attaches a validated single-level multi-noise companion handle (e.g., `v_48_002` paired
    /// alongside `v_48_020`), verifying non-recursive nesting and identical shared geometry
    /// `(k_neighbors, max_rel_pos)` (`INV-MPNN-SITE-GATE-MULTINOISE-1`).
    pub fn with_companion(mut self, companion: Arc<Self>) -> anyhow::Result<Self> {
        if self.companion.is_some() || companion.companion.is_some() {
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
/// companion) and `SolubleMPNN` weight handles (`0 B` weight RAM and `is_empty() == true` when
/// weights are not installed; `INV-MPNN-SITE-GATE-MULTINOISE-1`).
#[derive(Clone, Debug, Default)]
pub struct MpnnModelSet {
    protein_mpnn: Option<Arc<MappedMpnnWeights>>,
    protein_mpnn_002: Option<Arc<MappedMpnnWeights>>,
    soluble_mpnn: Option<Arc<MappedMpnnWeights>>,
}

impl MpnnModelSet {
    /// Constructs a set from explicit optional primary `ProteinMPNN` and `SolubleMPNN` handles.
    #[must_use]
    pub fn new(
        protein_mpnn: Option<Arc<MappedMpnnWeights>>,
        soluble_mpnn: Option<Arc<MappedMpnnWeights>>,
    ) -> Self {
        let protein_mpnn_002 = protein_mpnn.as_ref().and_then(|w| w.companion().cloned());
        Self {
            protein_mpnn,
            protein_mpnn_002,
            soluble_mpnn,
        }
    }

    /// Constructs a set from explicit `v_48_020`, optional `v_48_002`, and `SolubleMPNN` handles,
    /// pairing `v_48_002` as companion on `v_48_020` when both are provided (or promoting standalone
    /// `v_48_002` as primary when `v_48_020` is absent).
    pub fn with_multi_noise(
        protein_020: Option<MappedMpnnWeights>,
        protein_002: Option<MappedMpnnWeights>,
        soluble_mpnn: Option<Arc<MappedMpnnWeights>>,
    ) -> anyhow::Result<Self> {
        match (protein_020, protein_002) {
            (Some(w020), Some(w002)) => {
                let comp = Arc::new(w002);
                let paired = Arc::new(w020.with_companion(Arc::clone(&comp))?);
                Ok(Self {
                    protein_mpnn: Some(paired),
                    protein_mpnn_002: Some(comp),
                    soluble_mpnn,
                })
            }
            (Some(w020), None) => Ok(Self {
                protein_mpnn: Some(Arc::new(w020)),
                protein_mpnn_002: None,
                soluble_mpnn,
            }),
            (None, Some(w002)) => Ok(Self {
                protein_mpnn: Some(Arc::new(w002)),
                protein_mpnn_002: None,
                soluble_mpnn,
            }),
            (None, None) => Ok(Self {
                protein_mpnn: None,
                protein_mpnn_002: None,
                soluble_mpnn,
            }),
        }
    }

    /// Returns `true` iff neither `ProteinMPNN` nor `SolubleMPNN` is loaded.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.protein_mpnn.is_none() && self.soluble_mpnn.is_none()
    }

    /// Returns the mapped primary `ProteinMPNN` handle for fitness / batch / DMS scoring
    /// (carrying the validated `v_48_002` companion when both checkpoints are installed).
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
    /// cleanly to `ProteinMPNN` when only `proteinmpnn_v48_020.pvmpnn` is installed.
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
    /// (`INV-MPNN-WAVE2-MMAP-1`, `INV-MPNN-SITE-GATE-MULTINOISE-1`).
    ///
    /// Fails closed if `dir` is not an existing directory, if any recognized `.pvmpnn` file in
    /// `dir` fails validation (corrupt, truncated, non-finite, wrong `MpnnModelKind`, or
    /// geometry-incompatible `v_48_002`), OR if zero recognized `.pvmpnn` files exist in `dir`.
    pub fn discover_from_dir_strict(dir: &Path) -> anyhow::Result<Self> {
        if !dir.is_dir() {
            anyhow::bail!(
                "Explicit --mpnn-dir '{}' does not exist or is not a directory",
                dir.display()
            );
        }
        let protein_path = dir.join(PROTEIN_MPNN_WEIGHTS_FILENAME);
        let protein_002_path = dir.join(PROTEIN_MPNN_002_WEIGHTS_FILENAME);
        let soluble_path = dir.join(SOLUBLE_MPNN_WEIGHTS_FILENAME);
        let protein_020 = if protein_path.exists() {
            Some(MappedMpnnWeights::open_path(
                &protein_path,
                Some(MpnnModelKind::ProteinMpnn),
            )?)
        } else {
            None
        };
        let protein_002 = if protein_002_path.exists() {
            Some(MappedMpnnWeights::open_path(
                &protein_002_path,
                Some(MpnnModelKind::ProteinMpnn),
            )?)
        } else {
            None
        };
        let soluble_mpnn = if soluble_path.exists() {
            Some(Arc::new(MappedMpnnWeights::open_path(
                &soluble_path,
                Some(MpnnModelKind::SolubleMpnn),
            )?))
        } else {
            None
        };
        let set = Self::with_multi_noise(protein_020, protein_002, soluble_mpnn)?;
        if set.is_empty() {
            anyhow::bail!(
                "Explicit --mpnn-dir '{}' contains none of '{}', '{}', or '{}'",
                dir.display(),
                PROTEIN_MPNN_WEIGHTS_FILENAME,
                PROTEIN_MPNN_002_WEIGHTS_FILENAME,
                SOLUBLE_MPNN_WEIGHTS_FILENAME
            );
        }
        Ok(set)
    }

    /// Fail-open implicit auto-discovery probing `PVAULT_MPNN_DIR` (if set), `<base_dir>/mpnn/`,
    /// and `<base_dir>/` in precedence order (`INV-INGEST-OVER-STARTUP`,
    /// `INV-MPNN-SITE-GATE-MULTINOISE-1`).
    ///
    /// Enforces same-directory pairing: once `proteinmpnn_v48_020.pvmpnn` is found in directory
    /// `D`, `proteinmpnn_v48_002.pvmpnn` is probed strictly inside `D` (never cross-mixing an
    /// override directory with a fallback directory). Missing files degrade silently to 1-checkpoint
    /// mode or `None`; corrupt/incompatible files emit a single `eprintln!` diagnostic without
    /// aborting startup.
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
        let mut soluble_mpnn: Option<Arc<MappedMpnnWeights>> = None;
        for dir in &candidate_dirs {
            if !dir.is_dir() {
                continue;
            }
            if protein_mpnn.is_none() {
                let (prim, comp) = discover_optional_protein_pair_in_dir(dir);
                protein_mpnn = prim;
                protein_mpnn_002 = comp;
            }
            if soluble_mpnn.is_none() {
                let p = dir.join(SOLUBLE_MPNN_WEIGHTS_FILENAME);
                if p.is_file() {
                    match MappedMpnnWeights::open_path(&p, Some(MpnnModelKind::SolubleMpnn)) {
                        Ok(w) => soluble_mpnn = Some(Arc::new(w)),
                        Err(err) => {
                            eprintln!(
                                "[pvault] warning: skipping invalid SolubleMPNN sidecar '{}': {err}",
                                p.display()
                            );
                        }
                    }
                }
            }
            if protein_mpnn.is_some() && soluble_mpnn.is_some() {
                break;
            }
        }
        Self {
            protein_mpnn,
            protein_mpnn_002,
            soluble_mpnn,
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

fn discover_optional_protein_pair_in_dir(
    dir: &Path,
) -> (
    Option<Arc<MappedMpnnWeights>>,
    Option<Arc<MappedMpnnWeights>>,
) {
    let p020 = dir.join(PROTEIN_MPNN_WEIGHTS_FILENAME);
    let w020 = if p020.is_file() {
        match MappedMpnnWeights::open_path(&p020, Some(MpnnModelKind::ProteinMpnn)) {
            Ok(w) => Some(w),
            Err(err) => {
                eprintln!(
                    "[pvault] warning: skipping invalid ProteinMPNN sidecar '{}': {err}",
                    p020.display()
                );
                None
            }
        }
    } else {
        None
    };

    let p002 = dir.join(PROTEIN_MPNN_002_WEIGHTS_FILENAME);
    let w002 = if p002.is_file() {
        match MappedMpnnWeights::open_path(&p002, Some(MpnnModelKind::ProteinMpnn)) {
            Ok(w) => Some(w),
            Err(err) => {
                eprintln!(
                    "[pvault] warning: skipping invalid ProteinMPNN v_48_002 sidecar '{}': {err}",
                    p002.display()
                );
                None
            }
        }
    } else {
        None
    };

    match (w020, w002) {
        (Some(prim), Some(comp)) => {
            let comp_arc = Arc::new(comp);
            match prim.clone().with_companion(Arc::clone(&comp_arc)) {
                Ok(paired) => (Some(Arc::new(paired)), Some(comp_arc)),
                Err(err) => {
                    eprintln!(
                        "[pvault] warning: skipping incompatible ProteinMPNN v_48_002 sidecar '{}': {err}",
                        p002.display()
                    );
                    (Some(Arc::new(prim)), None)
                }
            }
        }
        (Some(prim), None) => (Some(Arc::new(prim)), None),
        (None, Some(comp)) => (Some(Arc::new(comp)), None),
        (None, None) => (None, None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pvault_3d::mpnn::{
        MPNN_VOCAB_SIZE, MpnnConfig, format::canonical_tensor_lengths, serialize_mpnn_weights,
    };

    fn write_tiny_pvmpnn(path: &Path, kind: MpnnModelKind) {
        let cfg = MpnnConfig {
            hidden_dim: 16,
            pos_emb_dim: 16,
            num_enc_layers: 1,
            num_dec_layers: 1,
            k_neighbors: 4,
            num_rbf: 2,
            max_rel_pos: 4,
            vocab_size: MPNN_VOCAB_SIZE,
        };
        let lens = canonical_tensor_lengths(cfg);
        let owned: Vec<Vec<f32>> = lens.iter().map(|&n| vec![0.01_f32; n]).collect();
        let refs: Vec<&[f32]> = owned.iter().map(Vec::as_slice).collect();
        let buf =
            serialize_mpnn_weights(cfg, kind, &refs, "MIT License (test)").expect("serialize");
        std::fs::write(path, buf.as_bytes()).expect("write pvmpnn");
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
        let lens = canonical_tensor_lengths(cfg);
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
}
