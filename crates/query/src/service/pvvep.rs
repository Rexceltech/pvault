//! Zero-Copy `Arc<Mmap>` `PVVEP01` Multimodal Variant-Effect Predictor Weight Handle
//! (`pvault_query::service::pvvep`, `INV-VEP-RUST-WIRE-1`).
//!
//! Maps an immutable `.pvvep` binary weight snapshot read-only via `memmap2::Mmap`, runs
//! fail-closed Castagnoli CRC-32C + SHA-256 + `aux_heads_exported == 0` + tensor finiteness
//! validation once at startup via [`pvault_core::biophysics::pvvep::validate_pvvep_bytes`], and
//! hands out `< 1 µs` zero-copy [`PvvepWeightsView`] borrows across Rayon worker threads.

use memmap2::Mmap;
use pvault_core::biophysics::pvvep::{
    PVVEP_HEADER_BYTES, PvvepConfig, PvvepError, PvvepWeightsProof, PvvepWeightsView,
    validate_pvvep_bytes,
};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Zero-copy read-only `Arc<Mmap>` handle to a validated `PVVEP01` neural VEP model file.
#[derive(Clone, Debug)]
pub struct MappedPvvepModel {
    mmap: Arc<Mmap>,
    proof: PvvepWeightsProof,
    config: PvvepConfig,
    payload_sha256: [u8; 32],
    source_path: PathBuf,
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
        let view = PvvepWeightsView::from_validated_bytes(&mmap, proof).map_err(|err| {
            anyhow::anyhow!(
                "Failed to construct validated PVVEP01 view for '{}': {err}",
                path.display()
            )
        })?;
        let config = view.config();
        let payload_sha256 = proof.payload_sha256();
        Ok(Self {
            mmap: Arc::new(mmap),
            proof,
            config,
            payload_sha256,
            source_path: path.to_path_buf(),
        })
    }

    /// Constructs a `< 1 µs` zero-copy [`PvvepWeightsView`] over the already-validated mmap.
    #[inline]
    pub fn as_view(&self) -> Result<PvvepWeightsView<'_>, PvvepError> {
        PvvepWeightsView::from_validated_bytes(&self.mmap, self.proof)
    }

    /// Returns the validated model architecture configuration.
    #[inline]
    #[must_use]
    pub const fn config(&self) -> PvvepConfig {
        self.config
    }

    /// Returns the validated SHA-256 digest of the weight payload.
    #[inline]
    #[must_use]
    pub const fn payload_sha256(&self) -> &[u8; 32] {
        &self.payload_sha256
    }

    /// Returns the source filesystem path.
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
