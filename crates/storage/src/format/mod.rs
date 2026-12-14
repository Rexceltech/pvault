//! Dual-Mode Binary Layout Specification (`.pvault` v3.0 / `PVAULT30`) (`pvault_storage::format`).
//!
//! Architecture & Invariants:
//! - All primary on-disk index tables (`RawHeader`, `RawClusterMeta`, `RawSeqEntry`, `RawConformationEntry`)
//!   are `#[repr(C)]`, safely castable directly from a byte slice via `bytemuck::Pod + bytemuck::Zeroable`,
//!   and aligned to 64-byte CPU cache lines (with 4096-byte OS page boundaries between major sections).
//! - Point lookups (`SeqId -> RawSeqEntry`) and cluster membership lookups (`ClusterId -> Range<SeqId>`)
//!   are strictly O(1) arithmetic over the pinned index region with zero heap allocations.

mod envelope;
mod views;

pub use crate::pdom::{
    CompactStemInterner, DomainSidecarView, PdomSidecarColumns, PdomUpgradeStats,
    build_dom_sidecar_bytes_with_proteins, extract_uniprot_protein_stem,
    is_canonical_uniprot_accession, resolve_canonical_protein_stem, upgrade_pdom_sidecar_atomic,
    write_dom_sidecar_atomic_streaming, write_pdom_sidecar_atomic,
};
pub use envelope::{
    BiophysSchemaPolicy, CACHE_LINE_ALIGN, ENT_CHECKPOINT_STRIDE,
    HEADER_FLAG_CURATED_SIGNAL_PEPTIDE, HEADER_FLAG_HAS_LARGE_MEMBER_DELTAS, HEADER_PAGE_BYTES,
    IntegrityPolicy, LargeDeltaEscapeEntry, PAGE_ALIGN, PVPACK_MAGIC, PVPACK10_LEGACY_MAGIC,
    RAW_FOOTER_CRC_BYTES, RawFooter, RawHeader, RawLargeDeltaEscapeHeader, RawPvpackFooter,
    RawPvpackHeader, VAULT_FLAG_CURATED_SIGNAL_PEPTIDE, align_up, compute_header_crc32c,
    compute_pvpack_footer_crc32c, compute_pvpack_header_crc32c, compute_sidecar_header_crc32c,
    dom_sidecar_companion_path, p3d_companion_quartet_paths, p3d_p1d_companion_path,
    p3d_pack_companion_path, pvpack_companion_path, validate_pvpack_envelope,
    validate_pvpack_envelope_with_policy, validate_section0_provenance_block,
    validate_sidecar_header,
};
pub(crate) use envelope::{cast_validated_pod_section, slice_validated_section};
#[cfg(any(test, feature = "test-helpers"))]
pub use envelope::{
    rewrite_p3d_p1d_biophys_algo_fingerprint, rewrite_vault_biophys_algo_fingerprint,
    simulate_legacy_pvault30_p3d_quartet, simulate_legacy_pvault30_vault,
    simulate_stale_p3d_p1d_section6,
};
pub use pvault_core::types::{PVAULT_MAGIC, RawVaultColumnStats};
pub use views::{
    BiophysIndexView, CentroidSearchSpace, ClusterDirView, PinnedIndexView, SeqDirRelativeSpans,
    SeqDirView, SequentialClusterMemberCursor, gallop_cluster_seq_offset,
};

#[cfg(test)]
mod tests;
