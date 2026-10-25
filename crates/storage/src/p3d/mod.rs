//! Orthogonal 3D Structural Vault (`.p3d`) & Cross-Table Biological Identity Join Engine
//! (`pvault_storage::p3d`).

pub mod backend;
pub mod format;
pub mod reader;
pub mod writer;

pub use self::backend::LocalP3dMmapStorage;
pub use self::format::{
    AccessionDomainQuery, ChainLookupQuery, ConformationComparisonDto, CrossTableJoinKey,
    EnsembleResolutionSource, Geometry3dReportDto, P3D_FLAG_HAS_PACKED_RESIDUES, P3D_MAGIC,
    P3dChainInput, P3dChainSearchHitDto, P3dChainSelector, P3dPinnedIndexView,
    P3dStructuralQueryInput, P3dStructuralSearchHitDto, P3dVariantInput, RawP3dFooter,
    RawP3dHeader, ResidueContactMeasurementDto, ResidueContactQuery, ResolvedP3dChain,
    ResolvedSequenceEnsemble3D, StoredEnsemble3D, compute_p3d_header_crc32c,
};
pub use self::reader::{StructureVaultReader, evaluate_3d_geometry_report};
pub use self::writer::{
    P3dIngestErrorPolicy, P3dIngestOptions, P3dIngestReport, StructureVaultWriter, ingest_3d_path,
};
