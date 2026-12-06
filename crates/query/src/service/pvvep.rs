//! Zero-Copy `Arc<Mmap>` `PVVEP01` Multimodal Variant-Effect Predictor Weight Handle
//! (`pvault_query::service::pvvep`, `INV-VEP-RUST-WIRE-1`).
//!
//! Maps an immutable `.pvvep` binary weight snapshot read-only via `memmap2::Mmap`, runs
//! fail-closed Castagnoli CRC-32C + SHA-256 + `aux_heads_exported == 0` + tensor finiteness
//! validation once at startup via [`pvault_core::biophysics::pvvep::validate_pvvep_bytes`], and
//! hands out `< 1 µs` zero-copy [`PvvepWeightsView`] borrows across Rayon worker threads.

use memmap2::Mmap;
use pvault_core::biophysics::pvvep::{
    PVVEP_HEADER_BYTES, PvvepError, PvvepWeightsProof, PvvepWeightsView, validate_pvvep_bytes,
};
use std::fs::File;
use std::path::Path;
use std::sync::Arc;

/// Zero-copy read-only `Arc<Mmap>` handle to a validated `PVVEP01` neural VEP model file.
#[derive(Clone, Debug)]
pub struct MappedPvvepModel {
    mmap: Arc<Mmap>,
    proof: PvvepWeightsProof,
}

impl MappedPvvepModel {
    /// Maps an immutable `.pvvep` file read-only and performs full fail-closed `PVVEP01`
    /// validation once upfront (`INV-VEP-RUST-WIRE-1`).
    pub fn open(path: &Path) -> anyhow::Result<Self> {
        let file = File::open(path).map_err(|err| {
            anyhow::anyhow!("Failed to open PVVEP01 model '{}': {err}", path.display())
        })?;
        let meta = file.metadata().map_err(|err| {
            anyhow::anyhow!("Failed to stat PVVEP01 model '{}': {err}", path.display())
        })?;
        if !meta.is_file() || meta.len() < PVVEP_HEADER_BYTES as u64 {
            anyhow::bail!(
                "PVVEP01 model '{}' is not a valid non-empty file ({} B)",
                path.display(),
                meta.len()
            );
        }
        #[expect(
            unsafe_code,
            reason = "Mmap::map over immutable read-only PVVEP01 weight file staged atomically via rename"
        )]
        // SAFETY: `.pvvep` weight files are read-only immutable binary snapshots staged
        // atomically before serving and never modified or truncated in-place while mapped.
        let mmap = unsafe { Mmap::map(&file) }.map_err(|err| {
            anyhow::anyhow!("Failed to mmap PVVEP01 model '{}': {err}", path.display())
        })?;
        let proof = validate_pvvep_bytes(&mmap)
            .map_err(|err| anyhow::anyhow!("Invalid PVVEP01 model '{}': {err}", path.display()))?;
        let _view = PvvepWeightsView::from_validated_bytes(&mmap, proof).map_err(|err| {
            anyhow::anyhow!(
                "Failed to construct validated PVVEP01 view for '{}': {err}",
                path.display()
            )
        })?;
        Ok(Self {
            mmap: Arc::new(mmap),
            proof,
        })
    }

    /// Constructs a `< 1 µs` zero-copy [`PvvepWeightsView`] over the already-validated mmap.
    #[inline]
    pub fn as_view(&self) -> Result<PvvepWeightsView<'_>, PvvepError> {
        PvvepWeightsView::from_validated_bytes(&self.mmap, self.proof)
    }
}
