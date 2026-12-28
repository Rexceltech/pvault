//! Sans-I/O Three-Stage Query, Conservation, Phylogenetics, Epistasis, Viewport & MSA Export Engine (`pvault_query::reader`).

pub mod conservation;
pub mod epistasis;
pub mod epistasis_pool;
pub mod export;
pub mod lookup;
pub mod motif_and_facet_search;
pub mod p3d_backbone;
pub(crate) mod pssm_p1d_templates;
pub mod search;
pub mod search_3di;
pub mod stratify;
pub mod structural_msa_aug;
pub mod tree;
pub mod viewport;

pub use conservation::{
    CladeConservationProfile, ColumnConservationStats, ColumnEpistasisCoupling,
    ColumnEpistasisReport, ConstructBatchRankEntry, ConstructFitnessSummary, DEFAULT_DMS_TOP_K,
    DmsCoordinateFrame, DmsSingleMutantEntry, FoldabilityTier, MAX_CONSTRUCT_BATCH_SIZE,
    MAX_CONSTRUCT_SEQ_LEN, MAX_DMS_WINDOW_COLS, MIN_VIOLATION_NON_GAP_COUNT, MutationalEffectClass,
    VaultConservationExt, WindowedDmsReport, compute_conservation_profile_from_flat_matrix,
    compute_ekeberg_weights_and_neff,
};
pub use epistasis::{
    DEFAULT_EPISTASIS_CONTACT_CUTOFF_A, EpistasisGatingMode, HoistedClusterEpistasisTable,
    HoistedColumn3dContacts, HoistedConstructSuiteReport, HoistedConstructSuiteRequest,
    HoistedTableBuildPolicies, HoistedTableBuildSpec, MAX_CONSTRUCT_MUTATED_SITES,
    MAX_EPISTASIS_SAMPLED_ROWS, SampledRowBitmask, VaultEpistasisExt, WIRE_MAGIC_EPISTASIS,
    decode_epistasis_table_binary, encode_epistasis_table_binary, parse_batch_fasta_constructs,
    parse_dms_window_spec, parse_labeled_construct_sequence,
};
pub(crate) use epistasis_pool::POOLED_EPISTASIS_CONTAINED_MIN_QUERY_COV_PCT;
pub use epistasis_pool::{
    EpistasisPoolPass2Policy, ExcisedHostSearchPolicy, GemmeBuildPolicy, HostLenBounds,
    POOLED_EPISTASIS_EXCISED_PASS1B_NEFF_FLOOR, POOLED_EPISTASIS_MAX_QUERY_LEN,
    POOLED_EPISTASIS_SHALLOW_NEFF_THRESHOLD, PooledEpistasisParams, PooledEpistasisResult,
    PrecomputedPrimarySearchHits, StagedSequenceMsaView, StagedSequencePool,
    VaultIdentityFingerprint, build_pooled_epistasis_table,
    build_subfamily_weighted_cluster_epistasis_table, excised_domain_host_bounds,
    stage_pooled_sequence_msa_with_env_vaults,
};
pub(crate) use export::{
    A3mChunkSlab, ExportedA3mRowSpan, ExportedA3mSlab, subsample_exported_a3m_slab,
};
pub use export::{
    ExportedA3mRow, MsaExportDropStats, MsaExportQuery, MsaHeaderFormat, MsaProjectionMode,
    MsaSubsamplingMode, VaultExportExt, format_exported_a3m_slab_bytes,
    subsample_exported_a3m_rows,
};
pub(crate) use lookup::SequenceLookupRecord;
pub use lookup::{
    ColumnConstraint, DomainBrick, LookupQuery, ProteinDomainArchitecture, VaultLookupExt,
    project_delta_columns,
};
pub use motif_and_facet_search::{ClusterFacetFilter, PrositeScanMode};
pub use p3d_backbone::{
    BackboneResolvePolicy, BackboneSliceInput, ExcisedSlicingPolicy, P1dHomologyCriterion,
    ResolvedP3dChainBackbone, is_valid_p3d_quality_track, rebase_interior_gap_runs,
    resolve_p3d_backbone_with_policy, slice_quality_and_gap_runs,
};
pub use pvault_core::epistasis::{
    BatchEvalResult, BatchLeaderboardMeta, BatchMultiMutantMode, BatchOutlierKind,
    BatchStruct3dStatus, BatchVariantStatus, PerResidue3dSiteTrack, Residue3dSiteEntry,
    ResidueBurialClass, ResidueDsspClass, Site1dFlags, SmallAsciiTag,
};
pub use pvault_storage::reader::{
    AlignedA3mRow, CentroidProfile, ClusterFilterOutcome, ClusterMetaBounds,
    ClusterPass1ScanConfig, ClusterSelector, MemberSimilarityBounds, RangeAClusterScanStrategy,
    ResolvedMemberDecodeTarget, SingletonScanPolicy, SoaBiophysScanConfig, SoaScanFlags,
    TerminiScanFilter, TerminusBound, TransitiveQueryContext, VaultReader,
};
pub(crate) use search::SeedCentroidEntry;
pub use search::{
    CentroidLengthPolicy, ExcisedHostContainmentConfig, HomologSearchParams, TransitiveClusterHit,
    VaultSearchExt, select_column_balanced_by_span, select_column_balanced_clusters,
};
pub use search_3di::{
    DEFAULT_3DI_MAX_E_VALUE, DEFAULT_3DI_RESCUE_MIN_TM, DEFAULT_3DI_TM_RESCUE_MAX_E_VALUE,
    Structural3DiSearchParams, Structural3DiSignificanceGate, StructureVaultSearchExt,
};
pub(crate) use search_3di::{P3dSearchFilterCtx, resolve_canonical_3di_protein_key_from_parts};
pub(crate) use structural_msa_aug::Query3dStructureEvidence;
pub use structural_msa_aug::{
    Query3dEvidenceSource, StructuralMsaAugConfig, StructuralMsaAugInput,
};
pub use tree::{
    ALT_ALL_CRITERION, AlignedMatrixTreeInput, AltAllSequenceSummary, AmbiguousAncestralColumnDto,
    AncestralNodeReconstruction, AsrSubstitutionModel, CONVERGENCE_MAX_LEAVES, CladeSamplingQuotas,
    ColumnOccupancyThreshold, ConvergenceReportDto, ConvergenceScanConfig, ConvergentBranchPairDto,
    ConvergentSiteDto, ConvergentTransitionSummaryDto, DEFAULT_CONVERGENCE_TOP_K,
    EvolutionaryDistanceMetric, LeafMemberPartition, MAX_CONVERGENCE_TOP_K,
    ML_NNI_MAX_LEAF_PATTERN_CELLS, ML_NNI_MAX_LEAVES, MlNniFallbackReason, NewickInternalLabelMode,
    OutgroupSpec, OwnedOutgroupSpec, PhylogeneticTree, RateShiftReportDto, RateShiftSiteDto,
    RateShiftStatus, TreeAlgorithm, TreeAlignmentBasis, TreeBuildQuery, TreeLeafLimit,
    TreeLeafMeta, TreeNode, TreeNodeId, TreeNodeKind, VaultTreeExt,
    build_phylogeny_from_aligned_matrix, format_newick_tree_with_mode, safe_omega_c_aa,
    scan_tree_convergence_and_rate_shifts,
};
pub use viewport::{
    Centroid3dCoreState, ConstructViolation, ConstructViolationEvalSpec, VaultViewportExt,
    ViewportMsaRow, ViewportMsaTile, ViewportQuery, ViolationSeverityTier,
    evaluate_construct_domain_violations, evaluate_construct_domain_violations_with_3d_core,
    project_model_atom_contacts_to_centroid_cols, project_model_atom_core_states_to_centroid_cols,
};
