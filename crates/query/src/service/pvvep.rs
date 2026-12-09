//! Zero-Copy `Arc<Mmap>` `PVVEP01` / `PVVEP05` Multimodal Variant-Effect Predictor Weight Handle
//! (`pvault_query::service::pvvep`, `INV-VEP-RUST-WIRE-1`, `INV-V50-WIRE-CLEANBREAK-1`).
//!
//! Maps an immutable `.pvvep` binary weight snapshot read-only via `memmap2::Mmap`, runs
//! fail-closed Castagnoli CRC-32C + SHA-256 + `aux_heads_exported == 0` + tensor finiteness
//! validation once at startup via [`pvault_core::biophysics::pvvep::validate_pvvep_any_bytes`],
//! seamlessly opening both `PVVEP01` and `PVVEP05` dual-tower snapshots and handing out `< 1 µs`
//! zero-copy [`PvvepAnyWeightsView`] borrows across Rayon worker threads.

use crate::dms_scoring::VepIndelScoringMode;
use memmap2::Mmap;
use pvault_core::biophysics::pvvep::{
    PVVEP_HEADER_BYTES, Pvvep05DefaultIndelMode, PvvepAnyWeightsProof, PvvepAnyWeightsView,
    PvvepError, PvvepWeightsView, validate_pvvep_any_bytes,
};
use std::fs::File;
use std::path::Path;
use std::sync::Arc;

/// Zero-copy read-only `Arc<Mmap>` handle to a validated `PVVEP01` or `PVVEP05` neural VEP model file.
#[derive(Clone, Debug)]
pub struct MappedPvvepModel {
    mmap: Arc<Mmap>,
    proof: PvvepAnyWeightsProof,
}

impl MappedPvvepModel {
    /// Maps an immutable `.pvvep` file read-only and performs full fail-closed `PVVEP01` / `PVVEP05`
    /// validation once upfront (`INV-VEP-RUST-WIRE-1`).
    pub fn open(path: &Path) -> anyhow::Result<Self> {
        let file = File::open(path).map_err(|err| {
            anyhow::anyhow!("Failed to open PVVEP model '{}': {err}", path.display())
        })?;
        let meta = file.metadata().map_err(|err| {
            anyhow::anyhow!("Failed to stat PVVEP model '{}': {err}", path.display())
        })?;
        if !meta.is_file() || meta.len() < PVVEP_HEADER_BYTES as u64 {
            anyhow::bail!(
                "PVVEP model '{}' is not a valid non-empty file ({} B)",
                path.display(),
                meta.len()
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
        Ok(Self {
            mmap: Arc::new(mmap),
            proof,
        })
    }

    /// Constructs a `< 1 µs` zero-copy [`PvvepAnyWeightsView`] over the already-validated mmap.
    #[inline]
    pub fn view(&self) -> Result<PvvepAnyWeightsView<'_>, PvvepError> {
        PvvepAnyWeightsView::from_validated_bytes(&self.mmap, self.proof)
    }

    /// Returns `true` iff the mapped snapshot uses the `PVVEP05` independent dual-tower wire format.
    #[inline]
    #[must_use]
    pub const fn is_v5(&self) -> bool {
        matches!(self.proof, PvvepAnyWeightsProof::V5(_))
    }

    /// Returns the model's wire-configured default indel scoring mode:
    /// - `PVVEP01` defaults to [`VepIndelScoringMode::Hybrid`] (`INV-VEP-INDEL-HYBRID-1`).
    /// - `PVVEP05` maps its validated header `default_indel_mode` field (`PurePotts` vs `HybridS2`).
    #[inline]
    #[must_use]
    pub const fn default_indel_mode(&self) -> VepIndelScoringMode {
        match self.proof {
            PvvepAnyWeightsProof::V1(_) => VepIndelScoringMode::Hybrid,
            PvvepAnyWeightsProof::V5(p) => match p.config().fusion.default_indel_mode {
                Pvvep05DefaultIndelMode::PurePotts => VepIndelScoringMode::PurePotts,
                Pvvep05DefaultIndelMode::HybridS2 => VepIndelScoringMode::Hybrid,
            },
        }
    }

    /// Returns `true` iff this model supports 3D structure scoring (`true` for `PVVEP01`;
    /// tower-specific for `PVVEP05`).
    #[inline]
    #[must_use]
    pub const fn has_struct3d(&self) -> bool {
        match self.proof {
            PvvepAnyWeightsProof::V1(_) => true,
            PvvepAnyWeightsProof::V5(p) => p.config().has_struct3d(),
        }
    }

    /// Returns `true` iff this model supports evolutionary MSA scoring (`true` for `PVVEP01`;
    /// tower-specific for `PVVEP05`).
    #[inline]
    #[must_use]
    pub const fn has_evo(&self) -> bool {
        match self.proof {
            PvvepAnyWeightsProof::V1(_) => true,
            PvvepAnyWeightsProof::V5(p) => p.config().has_evo(),
        }
    }

    /// Returns the validated unified wire proof token.
    #[inline]
    #[must_use]
    pub const fn proof(&self) -> PvvepAnyWeightsProof {
        self.proof
    }

    /// Legacy `PVVEP01`-only view accessor; returns `Err(UnsupportedVersion)` on `PVVEP05` files.
    #[inline]
    pub fn as_view(&self) -> Result<PvvepWeightsView<'_>, PvvepError> {
        match self.proof {
            PvvepAnyWeightsProof::V1(p) => PvvepWeightsView::from_validated_bytes(&self.mmap, p),
            PvvepAnyWeightsProof::V5(_) => Err(PvvepError::UnsupportedVersion {
                found: 5,
                expected: 1,
            }),
        }
    }
}
