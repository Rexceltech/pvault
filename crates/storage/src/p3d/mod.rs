//! Orthogonal 3D Structural Vault (`.p3d`) & Cross-Table Biological Identity Join Engine
//! (`pvault_storage::p3d`).

pub mod backend;
pub mod format;
pub mod geometry;
pub mod reader;
pub mod writer;

pub use self::backend::LocalP3dMmapStorage;
pub use self::format::{
    AccessionDomainQuery, AfdbModelSelector, CertifiedChainJoinWindow, ChainCoverageTier,
    ChainHomologyMatchInput, ChainLigandEntriesIter, ChainLookupQuery, ChainPriorityRankKey,
    ConformationComparisonDto, CrossTableJoinKey, EnsembleResolutionSource, Geometry3dReportDto,
    GeometryCoordError, GeometryCoordinateFrame, LigandContactEntry, MAX_EXPRESSION_TAG_TRIM_AA,
    MAX_LINKED_P3D_CHAINS, P3D_FLAG_HAS_PACKED_RESIDUES, P3D_MAGIC, P3dCanonicalSpan,
    P3dChainInput, P3dChainSearchHitDto, P3dChainSelector, P3dJoinFlags, P3dLigandContactInput,
    P3dPinnedIndexView, P3dSourceFilter, P3dStructuralQueryInput, P3dStructuralSearchHitDto,
    P3dVariantInput, RawLigandChemistryDesc, RawP3dFooter, RawP3dHeader,
    ResidueContactMeasurementDto, ResidueContactQuery, ResolvedP3dChain,
    ResolvedSequenceEnsemble3D, StoredEnsemble3D, StructuralAccuracyTier,
    certify_homologous_chain_window, certify_homologous_chain_window_with_segments,
    compute_p3d_header_crc32c, find_best_p3d_in_dir, has_structure_file_extension,
    resolve_companion_p3d_path,
};
pub use self::geometry::{
    GeometryReportEvalInput, P3dHingeMetrics, SignalPeptideExcisionInput,
    build_n_terminal_sp_excised_mask, evaluate_3d_geometry_report_rebased,
};
pub use self::reader::{
    P3dChainMetadataSearchSpec, P3dPackedResidueTable, P3dResidueSlice, ResolvedP3dParent,
    StructureVaultReader, evaluate_3d_geometry_report, evaluate_3d_geometry_report_with_entropy,
    slice_chain_by_canonical_range, slice_chain_by_canonical_range_for_target,
};
pub use self::writer::{
    P3dChainCommon, PreEncodedConformationFrame, PreparedP3dChain, PreparedState0Payload,
    StructureVaultWriter, align_up_u64, quantize_secondary_structure_pcts,
};
