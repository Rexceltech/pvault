//! Sans-I/O Three-Stage Query, Conservation, Phylogenetics, Epistasis, Viewport & MSA Export Engine (`pvault_query::reader`).

pub mod conservation;
pub mod epistasis;
pub mod epistasis_pool;
pub mod export;
pub mod lookup;
pub mod motif_and_facet_search;
pub(crate) mod pssm_p1d_templates;
pub mod search;
pub mod search_3di;
pub mod structural_msa_aug;
pub mod tree;
pub mod viewport;

pub use conservation::{
    CladeConservationProfile, ColumnConservationStats, ColumnEpistasisCoupling,
    ColumnEpistasisReport, ConstructBatchRankEntry, ConstructFitnessSummary, DEFAULT_DMS_TOP_K,
    DmsCoordinateFrame, DmsDoubleMutantEntry, DmsSingleMutantEntry, EkebergWeightingResult,
    FoldabilityTier, MAX_CONSTRUCT_BATCH_SIZE, MAX_CONSTRUCT_SEQ_LEN, MAX_DMS_WINDOW_COLS,
    MIN_VIOLATION_NON_GAP_COUNT, MutationalEffectClass, VaultConservationExt, WindowedDmsReport,
    compute_ekeberg_weights_and_neff,
};
pub use epistasis::{
    DEFAULT_EPISTASIS_CONTACT_CUTOFF_A, EpistasisGatingMode, HoistedClusterEpistasisTable,
    HoistedColumn3dContacts, HoistedConstructSuiteReport, HoistedConstructSuiteRequest,
    HoistedTableBuildSpec, HoistedTableCladeExt, MAX_CONSTRUCT_MUTATED_SITES,
    MAX_EPISTASIS_SAMPLED_ROWS, SampledRowBitmask, VaultEpistasisExt, WIRE_MAGIC_EPISTASIS,
    decode_epistasis_table_binary, encode_epistasis_table_binary, parse_batch_fasta_constructs,
    parse_dms_window_spec, parse_labeled_construct_sequence,
};
pub use epistasis_pool::{
    EpistasisPoolPass2Policy, ExcisedHostSearchPolicy, ExternalFlatMsaMatrix, GemmeBuildPolicy,
    POOLED_EPISTASIS_CONTAINED_MIN_BITS_PER_COL, POOLED_EPISTASIS_CONTAINED_MIN_QUERY_COV_PCT,
    POOLED_EPISTASIS_DOMAIN_FALLBACK_MIN_PCT_ID, POOLED_EPISTASIS_ENVDB_FEDERATION_NEFF_FLOOR,
    POOLED_EPISTASIS_EXCISED_MAX_HOST_CENTROID_LEN, POOLED_EPISTASIS_EXCISED_MAX_QUERY_LEN,
    POOLED_EPISTASIS_EXCISED_PASS1B_NEFF_FLOOR, POOLED_EPISTASIS_EXTENDED_MATRIX_BUDGET_BYTES,
    POOLED_EPISTASIS_EXTENDED_POOL_MAX_ROWS, POOLED_EPISTASIS_MAX_CLUSTERS,
    POOLED_EPISTASIS_MAX_QUERY_LEN, POOLED_EPISTASIS_MAX_SEQS_PER_CLUSTER,
    POOLED_EPISTASIS_MIN_CENTROID_PCT_ID, POOLED_EPISTASIS_SHALLOW_NEFF_THRESHOLD,
    POOLED_EPISTASIS_STANDARD_MIN_PCT_ID, POOLED_EPISTASIS_TWILIGHT_MAX_EVALUE,
    POOLED_EPISTASIS_TWILIGHT_MIN_BITS_PER_COL, PoolEscalationState, PooledEpistasisParams,
    PooledEpistasisResult, PrecomputedPrimarySearchHits, StagedSequencePool,
    VaultIdentityFingerprint, admits_domain_fallback_hit,
    build_epistasis_table_from_external_flat_msa,
    build_epistasis_table_from_external_flat_msa_with_3di,
    build_epistasis_table_from_external_flat_msa_with_gemme_stream,
    build_epistasis_table_from_external_flat_msa_with_gemme_stream_and_3di,
    build_epistasis_table_from_external_flat_msa_with_scope, build_pooled_epistasis_table,
    build_pooled_epistasis_table_with_env_and_3di, build_pooled_epistasis_table_with_env_vaults,
    build_subfamily_weighted_cluster_epistasis_table, compute_ekeberg_sequence_weights,
    excised_domain_host_bounds, stage_pooled_sequence_msa_with_env_vaults,
    subfamily_proximity_weight,
};
pub use export::{
    A3mChunkSlab, ClusterBlockContext, ExportedA3mRow, ExportedA3mRowSpan, ExportedA3mSlab,
    MsaExportQuery, MsaHeaderFormat, MsaProjectionMode, MsaSubsamplingMode, VaultExportExt,
    compute_projected_a3m_cov_and_qid, compute_stratified_cluster_quotas,
    format_exported_a3m_bytes, format_exported_a3m_slab_bytes, select_coverage_aware_range_ids,
    select_strided_range_ids, select_strided_slice_ids, subsample_exported_a3m_rows,
    subsample_exported_a3m_slab,
};
pub use lookup::{
    ColumnConstraint, DomainBrick, LookupQuery, ProteinDomainArchitecture, SequenceLookupRecord,
    VaultLookupExt, evaluate_column_constraint, project_delta_columns,
};
pub use motif_and_facet_search::{ClusterFacetFilter, PrositeMemberHit, PrositeScanMode};
pub use pvault_core::epistasis::{
    BatchEvalResult, BatchLeaderboardMeta, BatchMpnn3dStatus, BatchMultiMutantMode,
    BatchOutlierKind, BatchVariantStatus, PerResidue3dSiteTrack, Residue3dSiteEntry,
    ResidueBurialClass, ResidueDsspClass, Site1dFlags, SmallAsciiTag,
};
pub use pvault_storage::reader::{
    AlignedA3mRow, CentroidProfile, ClusterFilterOutcome, ClusterMetaBounds,
    ClusterPass1ScanConfig, ClusterSelector, MemberSimilarityBounds, RangeAClusterScanStrategy,
    ResolvedMemberDecodeTarget, SingletonScanPolicy, SoaBiophysScanConfig, SoaScanFlags,
    TerminiScanFilter, TerminusBound, TransitiveQueryContext, VaultReader,
};
pub use search::{
    CentroidLengthPolicy, EXCISED_HOST_MAX_E_VALUE, ExcisedHostContainmentConfig,
    ExcisedHostVaultScope, HomologSearchParams, PackedClusterVote, SeedCentroidEntry,
    Stage0ClusterCandidate, TransitiveClusterHit, VaultSearchExt,
};
pub use search_3di::{
    P3dSearchFilterCtx, Structural3DiSearchParams, StructureVaultSearchExt,
    resolve_canonical_3di_protein_key_from_parts,
};
pub use structural_msa_aug::{
    AugmentedStructuralRows, Query3dEvidenceSource, Query3dStructureEvidence,
    STRUCTURAL_ORPHAN_MIN_HOMOLOG_ROWS, STRUCTURAL_ROW_MIN_SHANNON_ENTROPY_BITS,
    StructuralAugmentationOutcome, StructuralMsaAugConfig, StructuralMsaAugInput,
    StructuralMsaRetrievalResult, resolve_p3d_query_3d_evidence, retrieve_structural_msa_homologs,
    structural_row_weight_multiplier,
};
pub use tree::{
    AncestralAmbiguity, AncestralColumnCall, AncestralNodeReconstruction, AsrSubstitutionModel,
    ColumnOccupancyThreshold, DEFAULT_TREE_LEAVES, EvolutionaryDistanceMetric,
    MAX_EVOLUTIONARY_DISTANCE, MAX_TREE_LEAVES, MIN_TREE_LEAVES, PhylogeneticTree, TreeAlgorithm,
    TreeBuildQuery, TreeLeafLimit, TreeLeafMeta, TreeNode, TreeNodeId, TreeNodeKind, VaultTreeExt,
    sanitize_newick_label,
};
pub use viewport::{
    AlignedDomainEnvelope, Centroid3dCoreState, ConstructDomainEvaluation, ConstructViolation,
    ConstructViolationEvalSpec, PinnedQuerySpanMeta, VaultViewportExt, ViewportMsaRow,
    ViewportMsaTile, ViewportQuery, ViolationSeverityTier, evaluate_construct_domain_violations,
    evaluate_construct_domain_violations_with_3d_core,
    project_model_atom_contacts_to_centroid_cols, project_model_atom_core_states_to_centroid_cols,
};

use crate::colabfold::VaultColabFoldExt;
use pvault_storage::backend::VaultStorage;

/// Blanket extension trait combining all `pvault-query` read-side operations on [`VaultReader<S>`].
pub trait VaultQueryExt<S: VaultStorage>:
    VaultColabFoldExt<S>
    + VaultConservationExt<S>
    + VaultEpistasisExt<S>
    + VaultExportExt<S>
    + VaultLookupExt<S>
    + VaultSearchExt<S>
    + VaultTreeExt<S>
    + VaultViewportExt<S>
{
}

impl<S: VaultStorage> VaultQueryExt<S> for VaultReader<S> {}
