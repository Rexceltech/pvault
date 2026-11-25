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

/// Canonical filename for Goverde et al. (2024) `SolubleMPNN` (`soluble_v_48_020`) `PVMPNN01` weights.
pub const SOLUBLE_MPNN_WEIGHTS_FILENAME: &str = "solublempnn_v48_020.pvmpnn";

/// Environment variable overriding implicit `.pvmpnn` weight directory auto-discovery.
pub const PVAULT_MPNN_DIR_ENV: &str = "PVAULT_MPNN_DIR";

/// Zero-copy read-only `Arc<Mmap>` handle to a single validated `PVMPNN01` weight sidecar
/// (`INV-MPNN-WAVE2-MMAP-1`).
#[derive(Clone, Debug)]
pub struct MappedMpnnWeights {
    mmap: Arc<Mmap>,
    proof: MpnnWeightsProof,
    kind: MpnnModelKind,
    config: MpnnConfig,
    source_path: PathBuf,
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
        })
    }

    /// Borrows a `< 1 µs` zero-copy [`MpnnWeightsView`] over the validated `mmap` backing.
    #[inline]
    pub fn view(&self) -> Result<MpnnWeightsView<'_>, MpnnFormatError> {
        MpnnWeightsView::from_validated_bytes(&self.mmap, self.proof)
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

/// Container holding optional zero-copy `ProteinMPNN` and `SolubleMPNN` weight handles
/// (`0 B` weight RAM and `is_empty() == true` when weights are not installed).
#[derive(Clone, Debug, Default)]
pub struct MpnnModelSet {
    protein_mpnn: Option<Arc<MappedMpnnWeights>>,
    soluble_mpnn: Option<Arc<MappedMpnnWeights>>,
}

impl MpnnModelSet {
    /// Constructs a set from explicit optional handles.
    #[must_use]
    pub const fn new(
        protein_mpnn: Option<Arc<MappedMpnnWeights>>,
        soluble_mpnn: Option<Arc<MappedMpnnWeights>>,
    ) -> Self {
        Self {
            protein_mpnn,
            soluble_mpnn,
        }
    }

    /// Returns `true` iff neither `ProteinMPNN` nor `SolubleMPNN` is loaded.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.protein_mpnn.is_none() && self.soluble_mpnn.is_none()
    }

    /// Returns the mapped `ProteinMPNN` (`v_48_020`) handle for fitness / batch / DMS scoring.
    #[inline]
    #[must_use]
    pub fn protein_mpnn(&self) -> Option<&Arc<MappedMpnnWeights>> {
        self.protein_mpnn.as_ref()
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

    /// Strict fail-closed loader for an explicit `--mpnn-dir <DIR>` CLI flag (`INV-MPNN-WAVE2-MMAP-1`).
    ///
    /// Fails closed if `dir` is not an existing directory, if any recognized `.pvmpnn` file in
    /// `dir` fails validation (corrupt, truncated, non-finite, or wrong `MpnnModelKind`), OR if
    /// zero recognized `.pvmpnn` files exist in `dir`.
    pub fn discover_from_dir_strict(dir: &Path) -> anyhow::Result<Self> {
        if !dir.is_dir() {
            anyhow::bail!(
                "Explicit --mpnn-dir '{}' does not exist or is not a directory",
                dir.display()
            );
        }
        let protein_path = dir.join(PROTEIN_MPNN_WEIGHTS_FILENAME);
        let soluble_path = dir.join(SOLUBLE_MPNN_WEIGHTS_FILENAME);
        let protein_mpnn = if protein_path.exists() {
            Some(Arc::new(MappedMpnnWeights::open_path(
                &protein_path,
                Some(MpnnModelKind::ProteinMpnn),
            )?))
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
        let set = Self::new(protein_mpnn, soluble_mpnn);
        if set.is_empty() {
            anyhow::bail!(
                "Explicit --mpnn-dir '{}' contains neither '{}' nor '{}'",
                dir.display(),
                PROTEIN_MPNN_WEIGHTS_FILENAME,
                SOLUBLE_MPNN_WEIGHTS_FILENAME
            );
        }
        Ok(set)
    }

    /// Fail-open implicit auto-discovery probing `PVAULT_MPNN_DIR` (if set), `<base_dir>/mpnn/`,
    /// and `<base_dir>/` in precedence order (`INV-INGEST-OVER-STARTUP`).
    ///
    /// Missing files degrade silently to `None`; corrupt/invalid files emit a single `eprintln!`
    /// diagnostic and leave that model slot as `None` without aborting startup.
    #[must_use]
    pub fn discover_optional(base_dir: &Path) -> Self {
        let mut candidate_dirs: Vec<PathBuf> = Vec::with_capacity(3);
        if let Some(env_dir) = std::env::var_os(PVAULT_MPNN_DIR_ENV).filter(|s| !s.is_empty()) {
            candidate_dirs.push(PathBuf::from(env_dir));
        }
        candidate_dirs.push(base_dir.join("mpnn"));
        candidate_dirs.push(base_dir.to_path_buf());

        let mut protein_mpnn: Option<Arc<MappedMpnnWeights>> = None;
        let mut soluble_mpnn: Option<Arc<MappedMpnnWeights>> = None;
        for dir in &candidate_dirs {
            if !dir.is_dir() {
                continue;
            }
            if protein_mpnn.is_none() {
                let p = dir.join(PROTEIN_MPNN_WEIGHTS_FILENAME);
                if p.is_file() {
                    match MappedMpnnWeights::open_path(&p, Some(MpnnModelKind::ProteinMpnn)) {
                        Ok(w) => protein_mpnn = Some(Arc::new(w)),
                        Err(err) => {
                            eprintln!(
                                "[pvault] warning: skipping invalid ProteinMPNN sidecar '{}': {err}",
                                p.display()
                            );
                        }
                    }
                }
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
        Self::new(protein_mpnn, soluble_mpnn)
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
}
