//! Orthogonal 3D Structural Vault (`.p3d`) & Cross-Table Biological Identity Join Engine
//! (`pvault_storage::p3d`).

pub mod backend;
pub mod format;
pub mod geometry;
pub mod reader;
pub mod search_3di;
pub mod train_3di;
pub mod writer;

pub use self::backend::LocalP3dMmapStorage;
pub use self::format::{
    AccessionDomainQuery, ChainLookupQuery, ConformationComparisonDto, CrossTableJoinKey,
    EnsembleResolutionSource, Geometry3dReportDto, P3D_FLAG_HAS_PACKED_RESIDUES, P3D_MAGIC,
    P3dChainInput, P3dChainSearchHitDto, P3dChainSelector, P3dPinnedIndexView, P3dSourceFilter,
    P3dStructuralQueryInput, P3dStructuralSearchHitDto, P3dVariantInput, RawP3dFooter,
    RawP3dHeader, ResidueContactMeasurementDto, ResidueContactQuery, ResolvedP3dChain,
    ResolvedSequenceEnsemble3D, StoredEnsemble3D, compute_p3d_header_crc32c, find_best_p3d_in_dir,
    resolve_companion_p3d_path,
};
pub use self::reader::{
    P3dPackedResidueTable, P3dResidueSlice, StructureVaultReader, evaluate_3d_geometry_report,
    evaluate_3d_geometry_report_with_entropy,
};
pub use self::train_3di::{
    Compiled3DiCodebook, ScopClassification, Scope40BenchmarkReport, Scope40ModelSpec,
    Train3diConfig, Train3diReport, evaluate_scope40_model, run_train_3di_pipeline,
};
pub use self::writer::{
    P3dIngestErrorPolicy, P3dIngestOptions, P3dIngestReport, StructureVaultWriter, ingest_3d_path,
    ingest_3d_paths, merge_p3d_vaults,
};
