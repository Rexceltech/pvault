//! Unified Canonical Query Service (`pvault_query::service`).
//!
//! Consolidates read/query orchestration across REST (`/api/v1/*`, `/ticket/*`), MCP, and CLI
//! behind strongly-typed, niche-optimized domain structs and closed sum types.

pub mod catalog;
pub mod colabfold;
pub mod contrast;
pub mod convergence;
pub mod cross_cluster;
pub mod cross_cluster_3di;
pub mod discovery;
pub mod dto;
pub mod filter;
pub mod overview;
pub mod p3d_chain_filter;
pub mod p3d_join_builder;
mod p3d_join_v10;
pub mod projection;
pub mod pvtopo;
pub mod pvvep;
pub mod structure3d;

pub use crate::dsl::{
    ClusterCountSource, CompOp, ConstellationConstraintMatchDto, ConstellationNodeSpec,
    ConstellationSpec, DEFAULT_FILTER_PAGE_LIMIT, DistanceConstraintSpec, EvalCostTier,
    FieldPredicate, FilterClusterSortOrder, FilterExpr, FilterFloatPrecision,
    FilterHistogramPolicy, FilterPageRequest, FilterSortChain, FilterSortOrder,
    FilteredClusterRecordDto, FilteredSeqRecordDto, LabeledLengthBucketDto,
    MAX_3D_CONSTELLATION_CANDIDATES, MAX_CONSTELLATION_CONSTRAINTS, MAX_EXPORT_ROWS,
    MAX_FILTER_PAGE_LIMIT, MAX_SORT_WINDOW, NumericPredicate, PredicatePolarity, ResidueAtomAnchor,
    SelectColumn, label_length_bucket_histogram,
};
pub use crate::prosite::MatchedCatalogMotifDto;
pub use crate::reader::{
    EpistasisPoolPass2Policy, GemmeBuildPolicy, PrositeScanMode, Structural3DiSearchParams,
    ViolationSeverityTier,
};
pub use catalog::{
    AuditRequestSelector, ResolvedVaultTargets, VaultCatalog, VaultGroup, VaultProvenancePolicy,
    VaultTargetQuery, parse_audit_request_selector,
};
pub use colabfold::{
    ChainCachePolicy, ChainCacheRequestContext, ChainCacheSummaryDto, ClonePruneCeiling,
    ColabFoldArchiveBundle, ColabFoldAuditContext, ColabFoldChainCache, ColabFoldChainCacheConfig,
    ColabFoldSynthesisOptions, TemplateSeedPolicy,
};
pub use contrast::{
    CladeContrastOutcome, CladeContrastReportDto, ClusterContrastRequestDto,
    Contrast3dSpatialStatus, ContrastAlignmentFrame, ContrastCladesParams, ContrastCofactorStatus,
    ContrastGroupSummaryDto, ContrastSpatial3dSummaryDto, ContrastiveSdpColumnDto,
    CrossClusterContrastRequest, DEFAULT_CONTRAST_MAX_GROUP_ROWS, DEFAULT_CONTRAST_TOP_K,
    MAX_CONTRAST_GROUP_ROWS, MAX_CONTRAST_TOP_K, SingleClusterContrastRequest,
    UnionClusterContrastRequest, format_clade_contrast_tsv,
};
pub use convergence::{
    ClusterConvergeRequestDto, ConvergenceRunOptions, bitmap_to_tree_leaf_mask,
    evaluate_convergence_on_tree, format_convergence_text, format_convergence_tsv,
    resolve_clade_or_outgroup_bitmap, resolve_outgroup_spec,
};
pub use cross_cluster::{
    AncestralNodeRequest, CrossClusterInspectOptions, CrossClusterInspectionOutcome,
    CrossClusterMsaOptions, CrossClusterMsaOutcome, CrossClusterQueryContext,
    MAX_CROSS_CLUSTER_INSPECT_A3M_BYTES, MAX_CROSS_CLUSTER_RECONCILED_CLUSTERS,
    QueryFrameMsaFilter, SingleClusterQueryMsaRequest,
    materialize_single_cluster_query_filtered_msa_with_reader,
};
pub use cross_cluster_3di::{
    CROSS_CLUSTER_MIN_3DI_TM_SCORE, CROSS_CLUSTER_MIN_CORE_COV_PCT, CrossClusterAnchor3d,
    CrossClusterUnionAnchorSpec, MAX_CLUSTER_3D_REP_CANDIDATES, OwnedCluster3dRep,
    ResolvedUnionAnchorFrame, TWILIGHT_ZONE_MIN_1D_PCT_ID, resolve_best_cluster_3d_representative,
    resolve_union_anchor_frame,
};
pub use discovery::{
    EvaluatedFederatedVaults, FederatedClusterFilterPageRequest, HoistedEpistasisBuildOptions,
    encode_cluster_centroid_fasta, federated_evaluate_vault_bitmaps_with_summary,
    federated_exact_fallback_domain_omission, federated_filter_clusters_with_summary,
    federated_filter_metadata_with_summary, federated_lookup,
    federated_materialize_cluster_page_from_bitmaps, federated_materialize_filtered_cluster_page,
    federated_materialize_filtered_seq_page, federated_materialize_seq_page_from_bitmaps,
    federated_resolve_domain_architecture, federated_search_homologs, is_domain_architecture_vault,
    resolve_aligned_ca_coords_from_p3d, validate_cluster_sort_window,
};
#[cfg(test)]
pub(crate) use discovery::{
    federated_explain_filter_metadata, federated_export_filtered_cluster_fasta,
};
pub(crate) use discovery::{
    federated_explain_filter_metadata_with_mode, federated_export_filtered_fasta,
    federated_search_3di_outcome_with_options, federated_search_3di_with_options,
    federated_search_prosite,
};
pub use dto::{
    BufferZoneVerdict, CleavageMatureProfileDto, ClusterColumn3dContext,
    ClusterColumnConservationRow, ClusterInspectionDto, ClusterInspectionWithColumns,
    ConformationComparisonDto, ConformationFilter, ConservedColumnDto, ConstructCompartmentIntent,
    ConstructDiagnosticCategory, CrossClusterAbstainedClusterDto, CrossClusterAbstentionReason,
    CrossClusterAbstentionSummaryDto, CrossClusterAlignmentMethod, CrossClusterAnchorOrigin,
    CrossClusterClusterAlignmentDto, ExactFallbackDomainOmission, FederatedDedupMode,
    Geometry3dQuery, Geometry3dReportDto, GeometryCoordinateFrame, HomologClusterHitDto,
    HomologSearchDto, HomologSortOrder, HostNDegronOutcomeDto, InterDomainLinkerAuditDto,
    IsoelectricBufferAuditDto, LinkerClass, LookupBiophysicsWire, LookupEnrichment,
    MapExcisionOutcome, Measure3dGeometryReportWireDto, Measure3dTarget, MetadataFilterSpec,
    MetadataFilterSummaryDto, NDegronAuditDto, NDegronPathway, NDegronStabilityTier,
    PartnerGeometrySpec, PartnerSelectorKind, ResidueContactMeasurementDto, ResidueContactQuery,
    ResidueEvolutionaryPrior, SequenceLookupRecordDto, StoredEnsemble3D, SurfaceGeometry3dDto,
    TaxonCountDto, TerminalBoundaryCapAuditDto, TerminiFlagsDto, UnionMsaResponseDto,
    VaultOverviewDto, VaultSectionDto, classify_buffer_zone_ph74, evaluate_n_degron_audit,
};
pub(crate) use dto::{
    MetadataFilterReport, PrositeSampleHitDto, PrositeSearchDto, SearchResultWithBitmap,
};
pub use filter::{
    ClusterPageMaterializeOpts, QueryClustersReportDto, QueryStatementExecOptions,
    QueryStatementOutcome, QueryStructureChainDto, QueryStructuresReportDto, QueryVaultsReportDto,
    StructureChainHydration, execute_structures_query_statement,
    execute_structures_query_statement_with_bitmap, execute_vault_group_query_statement,
    materialize_structure_chain_dto_with_hydration, round_resolution_angstroms_2dp,
    select_sorted_p3d_chain_ids,
};
pub use pvault_3d::{
    HseSapInput, compute_spatial_conservation_hse_and_sap,
    compute_spatial_conservation_hse_sap_with_input,
};
pub use pvault_storage::p3d::{P3dStructuralQueryInput, P3dStructuralSearchHitDto};

pub use crate::p3d_join::{
    CertifiedChainJoinWindow, P3D_JOIN_VERSION, P3dJoinEntriesView, P3dJoinEntry, P3dJoinFlags,
    P3dJoinIndex, P3dJoinLoadPolicy, P3dJoinParentStamp, RawSlice3dSummary, p3djoin_companion_path,
    try_load_p3djoin_sidecar,
};
pub(crate) use crate::p3d_join::{
    ClusterCompartmentConsensus, P3D_JOIN_LEGACY_V8_VERSION, P3D_JOIN_LEGACY_V9_VERSION,
    P3dChainToSeqMap, P3dClusterCompartmentMap, P3dClusterPdbIndex, P3dJoinEntries,
    P3dJoinSidecarRefreshStats, P3dSliceSummaries, RawClusterCompartmentEntry, RawClusterPdbEntry,
    SLICE_FLAG_HAS_DSSP, SLICE_FLAG_HAS_QUALITY, SLICE_PLDDT_UNAVAILABLE, build_multi_chain_counts,
    build_seq_to_chain_offsets, save_p3djoin_sidecar, try_save_p3djoin_sidecar,
};
pub use p3d_chain_filter::{
    collect_primary_and_domain_seq_ids_for_chain, eval_p3d_chain_filter_expr_with_precision,
};
#[cfg(test)]
pub(crate) use p3d_chain_filter::{collect_service_seq_ids_for_chains, eval_p3d_chain_filter_expr};
pub use projection::{
    ProjectedClusterRecord, ProjectedStructureChain, ProjectedVaultRecord,
    format_projected_cluster_tsv_cell, format_projected_structure_tsv_cell,
    format_projected_vault_tsv_cell, parse_select_columns, project_cluster_records,
    project_structure_chains, project_vault_records,
};
pub use pvtopo::{
    CANONICAL_TOPO_MODEL_FILENAME, CLI_TOPO_CHUNK_MAX_RESIDUES, CLI_TOPO_CHUNK_MAX_SEQS,
    MAX_PVTOPO_SEQ_LEN, MIN_PVTOPO_SEQ_LEN, MappedPvTopoModel, PVAULT_ALLOW_NO_TOPO_ENV,
    PVAULT_TOPO_MODEL_ENV, PvTopoAfdb3dFeatures, PvTopoMsaFeatures, PvTopoPrecomputedHits,
    ResolvedTopoBundle, TopoClassPosteriorsDto, TopoCompartmentDto, TopoCompartmentScoreDto,
    TopoCrossingOrientationDto, TopoEffectiveRegimeDto, TopoFastaChunkReader, TopoInferenceMode,
    TopoInputRecord, TopoInspectStatus, TopoLineageDto, TopoLineageInput, TopoLoadPolicy,
    TopoMembraneAssocDto, TopoMembraneAssocScoreDto, TopoModelDescriptor, TopoPredictContext,
    TopoPredictRequestDto, TopoPredictResponseDto, TopoProteinClassDto, TopoRecordPredictionDto,
    TopoRecordStatusDto, TopoRuntimeStatus, TopoSequenceInputDto, TopoSortingKindDto,
    TopoSortingSignalDto, TopoSpanDto, TopoSubcellularLocDto, TopoVaultSearchPolicy,
    canonical_topo_probe_paths, encode_pvtopo_3line, extract_fasta_header_tax_id,
    extract_pvtopo_afdb_3d_features, extract_pvtopo_afdb_3d_features_from_chain,
    extract_pvtopo_msa_features, is_pvtopo_eligible_afdb_source, parse_topo_fasta_records,
    parse_topo_fasta_records_bounded, parse_topo_sequence_residues, predict_pvtopo_batch,
    predict_pvtopo_records, probe_topo_inspect_status, probe_topo_inspect_status_with_env,
    resolve_pvtopo_coarse_taxonomy, resolve_pvtopo_lineage_tax6, resolve_topo_bundle_for_base_dir,
    resolve_topo_bundle_for_base_dirs, resolve_topo_bundle_for_vault_path,
    resolve_topo_bundle_with_env_and_probe_paths, summarize_pvtopo_flat_msa,
};
pub use pvvep::{
    CANONICAL_VEP_MODEL_FILENAME, MappedPvvepModel, PVAULT_ALLOW_NO_VEP_ENV, PVAULT_VEP_MODEL_ENV,
    ResolvedVepBundle, VepInspectStatus, VepLoadPolicy, VepModelDescriptor, VepRuntimeStatus,
    canonical_vep_probe_paths, probe_vep_inspect_status, probe_vep_inspect_status_with_env,
    resolve_vep_bundle_for_base_dir, resolve_vep_bundle_for_base_dirs,
    resolve_vep_bundle_for_vault_path, resolve_vep_bundle_with_env_and_probe_paths,
};
pub use structure3d::{
    LAZY_CACHE_BYTES_PER_RESIDUE, LoadedLocalStructure, STAGED_SEQUENCE_PREVIEW_LEN,
    StagedChainEntry, StagedStructureBundle, StagedStructureRef, StagedStructureResolver,
    Structural3DiEffectiveMode, Structural3DiQueryOptions, Structural3DiQueryServices,
    Structural3DiSearchOutcome, execute_3di_search_outcome_with_services_and_options,
    execute_3di_search_with_services, execute_3di_search_with_services_and_options,
    is_vault_domain_slice_token, looks_like_local_structure_path,
    looks_like_staged_structure_handle, measure_p3d_chain_geometry_with_options,
    measure_staged_chain_geometry, measure_staged_chain_geometry_with_partner,
    merge_chain_selectors, order_service_refs_for_accession, order_services_for_accession,
    parse_staged_structure_ref, read_local_structure_file_bounded,
};

use crate::reader::VaultReader;
use core::num::NonZeroU32;
use pvault_core::types::{DatasetProvenance, PfamTier, SeqId};
use pvault_storage::backend::VaultStorage;
use pvault_storage::p3d::{LocalP3dMmapStorage, StructureVaultReader};
use roaring::RoaringBitmap;
use std::sync::{Arc, OnceLock};

/// Canonical query service wrapping `Arc<VaultReader<S>>` and an optional orthogonal `.p3d`
/// `StructureVaultReader`.
pub struct VaultService<S: VaultStorage> {
    pub(crate) reader: Arc<VaultReader<S>>,
    pub(crate) structure_vault: Option<Arc<StructureVaultReader<LocalP3dMmapStorage>>>,
    /// Optional auxiliary environmental `.pvault` readers (`colabfold_envdb_202108.pvault`) for parallel `ColabFold` synthesis.
    pub(crate) env_vaults: Vec<Arc<VaultReader<S>>>,
    /// Optional companion `.pdom`-equipped `.pvault` readers (`pfam_a.pvault`) for cross-vault domain architecture & linker resolution (`INV-AUDIT-CROSS-VAULT-PDOM-6`).
    pub(crate) domain_vaults: Vec<Arc<VaultReader<S>>>,
    /// Optional reviewed Swiss-Prot `.pvault` reader (`sprot2503.pvault`) attached opportunistically
    /// to unreviewed vaults (`uniref30_*`) for curated `FT SIGNAL`, compartment, and `.pdom`
    /// bridging (`INV-S1B-ZERO-COPY-MMAP-1`).
    pub(crate) reviewed_reference_vault: Option<Arc<VaultReader<S>>>,
    /// Lazily populated [`P3dJoinIndex`] for `.p3d <-> .pvault` cross-vault joins.
    pub(crate) p3d_join_cache: Arc<OnceLock<P3dJoinIndex>>,
    /// Lazily populated intersection of `universe_mask & p3d_join_cache.acc_matches` when `universe_mask` is active.
    pub(crate) p3d_universe_acc_cache: Arc<OnceLock<RoaringBitmap>>,
    /// Lazily populated $O(1)$ cardinality of `p3d_acc_matches_for_universe` (eliminates Roaring container walks).
    pub(crate) p3d_universe_acc_count_cache: Arc<OnceLock<u64>>,
    /// Optional sequence universe restriction bitmap (used by virtual tier aliases such as `pfam_a_seed`).
    pub(crate) universe_mask: Option<Arc<RoaringBitmap>>,
    /// Cached `universe_mask.len()` computed once at `with_pfam_tier` (`0` Roaring container walks per query).
    pub(crate) universe_mask_len: Option<u64>,
    /// Optional canonical vault stem name (e.g. `"sprot2503"`, `"pfam_a_seed"`) stamped by
    /// [`VaultCatalog`] / [`Self::with_vault_name`] to enforce [`ScopedBitmap`] namespace isolation.
    pub(crate) vault_name: Option<Arc<str>>,
    /// Controls whether `.p3djoin` misses build in-memory (`AllowBuildAndSave`) or require a prebuilt sidecar (`PrebuiltSidecarOnly`).
    pub(crate) p3d_join_policy: P3dJoinLoadPolicy,
    /// Optional zero-copy `Arc<Mmap>` `PVVEP07` / `PVVEP01` neural VEP weights (`None` when disabled -> `0 B`).
    pub(crate) vep_model: Option<Arc<MappedPvvepModel>>,
    /// Closed runtime `PVVEP` availability & descriptor state (`INV-VEP-TOPO-FAIL-CLOSED-1`).
    pub(crate) vep_status: VepRuntimeStatus,
    /// Optional zero-copy `Arc<Mmap>` `PVTOPO01` neural topology & sorting-signal ensemble (`None` when disabled -> `0 B`).
    pub(crate) topo_model: Option<Arc<MappedPvTopoModel>>,
    /// Closed runtime `PVTOPO01` availability & descriptor state (`INV-VEP-TOPO-FAIL-CLOSED-1`).
    pub(crate) topo_status: TopoRuntimeStatus,
    /// Optional bounded, byte-capped, short-TTL 2-layer per-chain `ColabFold` LRU cache (`INV-COLABFOLD-CHAIN-CACHE-1`).
    pub(crate) colabfold_chain_cache: Option<Arc<ColabFoldChainCache>>,
    /// Request-level tenant scope and zero-retention bypass policy (defaults fail-closed to `Disabled`).
    pub(crate) colabfold_chain_cache_ctx: ChainCacheRequestContext,
}

impl<S: VaultStorage> Clone for VaultService<S> {
    fn clone(&self) -> Self {
        Self {
            reader: Arc::clone(&self.reader),
            structure_vault: self.structure_vault.as_ref().map(Arc::clone),
            env_vaults: self.env_vaults.clone(),
            domain_vaults: self.domain_vaults.clone(),
            reviewed_reference_vault: self.reviewed_reference_vault.as_ref().map(Arc::clone),
            p3d_join_cache: Arc::clone(&self.p3d_join_cache),
            p3d_universe_acc_cache: Arc::clone(&self.p3d_universe_acc_cache),
            p3d_universe_acc_count_cache: Arc::clone(&self.p3d_universe_acc_count_cache),
            universe_mask: self.universe_mask.as_ref().map(Arc::clone),
            universe_mask_len: self.universe_mask_len,
            vault_name: self.vault_name.as_ref().map(Arc::clone),
            p3d_join_policy: self.p3d_join_policy,
            vep_model: self.vep_model.as_ref().map(Arc::clone),
            vep_status: self.vep_status.clone(),
            topo_model: self.topo_model.as_ref().map(Arc::clone),
            topo_status: self.topo_status.clone(),
            colabfold_chain_cache: self.colabfold_chain_cache.as_ref().map(Arc::clone),
            colabfold_chain_cache_ctx: self.colabfold_chain_cache_ctx,
        }
    }
}

impl<S: VaultStorage> VaultService<S> {
    /// Wraps an `Arc<VaultReader<S>>` in a canonical [`VaultService`].
    #[must_use]
    pub fn new(reader: Arc<VaultReader<S>>) -> Self {
        Self {
            reader,
            structure_vault: None,
            env_vaults: Vec::new(),
            domain_vaults: Vec::new(),
            reviewed_reference_vault: None,
            p3d_join_cache: Arc::new(OnceLock::new()),
            p3d_universe_acc_cache: Arc::new(OnceLock::new()),
            p3d_universe_acc_count_cache: Arc::new(OnceLock::new()),
            universe_mask: None,
            universe_mask_len: None,
            vault_name: None,
            p3d_join_policy: P3dJoinLoadPolicy::AllowBuildAndSave,
            vep_model: None,
            vep_status: VepRuntimeStatus::default(),
            topo_model: None,
            topo_status: TopoRuntimeStatus::default(),
            colabfold_chain_cache: None,
            colabfold_chain_cache_ctx: ChainCacheRequestContext::Disabled,
        }
    }

    /// Attaches a shared [`ColabFoldChainCache`] handle to this [`VaultService`].
    ///
    /// Note that caching remains fail-closed (`ChainCacheRequestContext::Disabled`) until an
    /// explicit tenant scope digest is bound via [`Self::with_colabfold_chain_cache_scope`] or
    /// [`Self::with_colabfold_chain_cache_context`].
    #[must_use]
    pub fn with_colabfold_chain_cache(mut self, cache: Arc<ColabFoldChainCache>) -> Self {
        self.colabfold_chain_cache = Some(cache);
        self
    }

    /// Binds an explicit [`ChainCacheRequestContext`] (opaque tenant `scope_digest` +
    /// [`ChainCachePolicy`]) onto this [`VaultService`].
    #[must_use]
    pub const fn with_colabfold_chain_cache_context(
        mut self,
        ctx: ChainCacheRequestContext,
    ) -> Self {
        self.colabfold_chain_cache_ctx = ctx;
        self
    }

    /// Convenience builder binding an opaque tenant `scope_digest` and [`ChainCachePolicy`].
    #[must_use]
    pub const fn with_colabfold_chain_cache_scope(
        mut self,
        scope_digest: [u8; 32],
        policy: ChainCachePolicy,
    ) -> Self {
        self.colabfold_chain_cache_ctx = ChainCacheRequestContext::Scoped {
            scope_digest,
            policy,
        };
        self
    }

    /// Stamps this [`VaultService`] with its canonical vault stem name (stripping any `.pvault`
    /// suffix) so [`crate::dsl::ScopedBitmap`] namespace enforcement verifies vault ownership.
    #[must_use]
    pub fn with_vault_name(mut self, name: impl AsRef<str>) -> Self {
        let canonical = VaultCatalog::<S>::canonical_vault_stem(name.as_ref());
        self.vault_name = (!canonical.is_empty()).then(|| Arc::from(canonical));
        self
    }

    /// Returns the stamped canonical vault name for this [`VaultService`], if assigned.
    #[inline]
    #[must_use]
    pub fn vault_name(&self) -> Option<&str> {
        self.vault_name.as_deref()
    }

    /// Restricts all queries on this [`VaultService`] to a specific [`PfamTier`] (`seed` or `full`)
    /// using the companion `.pdom` domain sidecar.
    pub fn with_pfam_tier(mut self, tier: PfamTier) -> anyhow::Result<Self> {
        let bm = self.reader.pfam_tier_bitmap(tier).ok_or_else(|| {
            anyhow::anyhow!(
                "Vault does not have a companion .pdom domain sidecar required for tier '{}'",
                tier.as_str()
            )
        })?;
        self.universe_mask_len = Some(bm.len());
        self.universe_mask = Some(bm);
        self.p3d_universe_acc_cache = Arc::new(OnceLock::new());
        self.p3d_universe_acc_count_cache = Arc::new(OnceLock::new());
        Ok(self)
    }

    /// Parses a virtual Pfam tier vault alias (`pfam_a_seed`, `pfam_a_full`, with or without `.pvault`)
    /// into its canonical parent vault name (`"pfam_a.pvault"`) and [`PfamTier`].
    #[must_use]
    pub fn parse_pfam_tier_vault_alias(raw_name: &str) -> Option<(&'static str, PfamTier)> {
        let stem = raw_name
            .trim()
            .strip_suffix(".pvault")
            .unwrap_or(raw_name.trim());
        if stem.eq_ignore_ascii_case("pfam_a_seed") || stem.eq_ignore_ascii_case("pfam-a-seed") {
            Some(("pfam_a.pvault", PfamTier::Seed))
        } else if stem.eq_ignore_ascii_case("pfam_a_full")
            || stem.eq_ignore_ascii_case("pfam-a-full")
        {
            Some(("pfam_a.pvault", PfamTier::Full))
        } else {
            None
        }
    }

    /// Returns the embedded [`DatasetProvenance`] for the primary `.pvault`.
    #[must_use]
    pub fn provenance(&self) -> DatasetProvenance {
        self.reader.provenance()
    }

    /// Attaches an orthogonal `.p3d` [`StructureVaultReader`] for zero-reingestion cross-table
    /// 3D conformational resolution.
    #[must_use]
    pub fn with_structure_vault(
        mut self,
        structure_vault: Arc<StructureVaultReader<LocalP3dMmapStorage>>,
    ) -> Self {
        self.structure_vault = Some(structure_vault);
        self.p3d_universe_acc_cache = Arc::new(OnceLock::new());
        self.p3d_universe_acc_count_cache = Arc::new(OnceLock::new());
        self
    }

    /// Attaches an auxiliary environmental `.pvault` reader for parallel `ColabFold` synthesis (`bfd.mgnify30.metaeuk30.smag30.a3m`).
    #[must_use]
    pub fn with_env_vault(mut self, env_reader: Arc<VaultReader<S>>) -> Self {
        if !self
            .env_vaults
            .iter()
            .any(|existing| Arc::ptr_eq(existing, &env_reader))
        {
            self.env_vaults.push(env_reader);
        }
        self
    }

    /// Attaches zero or more auxiliary environmental `.pvault` readers for parallel `ColabFold` synthesis.
    #[must_use]
    pub fn with_env_vaults(mut self, env_readers: Vec<Arc<VaultReader<S>>>) -> Self {
        for r in env_readers {
            if !self
                .env_vaults
                .iter()
                .any(|existing| Arc::ptr_eq(existing, &r))
            {
                self.env_vaults.push(r);
            }
        }
        self
    }

    /// Returns the attached auxiliary environmental `.pvault` readers.
    #[must_use]
    pub fn env_vaults(&self) -> &[Arc<VaultReader<S>>] {
        &self.env_vaults
    }

    /// Attaches a companion `.pdom`-equipped `.pvault` reader for cross-vault inter-domain linker
    /// resolution (`INV-AUDIT-CROSS-VAULT-PDOM-6`), strictly isolated from `env_vaults` and `universe_mask`.
    #[must_use]
    pub fn with_domain_vault(mut self, dom_reader: Arc<VaultReader<S>>) -> Self {
        if !Arc::ptr_eq(&self.reader, &dom_reader)
            && dom_reader.domain_sidecar().is_some()
            && !self
                .domain_vaults
                .iter()
                .any(|existing| Arc::ptr_eq(existing, &dom_reader))
        {
            self.domain_vaults.push(dom_reader);
        }
        self
    }

    /// Attaches zero or more companion `.pdom`-equipped `.pvault` readers (`INV-AUDIT-CROSS-VAULT-PDOM-6`).
    #[must_use]
    pub fn with_domain_vaults(
        mut self,
        dom_readers: impl IntoIterator<Item = Arc<VaultReader<S>>>,
    ) -> Self {
        for r in dom_readers {
            self = self.with_domain_vault(r);
        }
        self
    }

    /// Returns the attached companion `.pdom`-equipped `.pvault` readers.
    #[must_use]
    pub fn domain_vaults(&self) -> &[Arc<VaultReader<S>>] {
        &self.domain_vaults
    }

    /// Attaches an optional reviewed Swiss-Prot reference `.pvault` reader for opportunistic
    /// curated `FT SIGNAL`, compartment, and `.pdom` bridging on unreviewed vaults.
    ///
    /// Explicitly clears `reviewed_reference_vault` to `None` when `ref_reader` points to this
    /// service's own reader (`Arc::ptr_eq`) or when this service's reader already carries
    /// curated Swiss-Prot signal peptides (`VAULT_FLAG_CURATED_SIGNAL_PEPTIDE`), preventing
    /// self-attachment, redundant attachment, or stale prior references.
    #[must_use]
    pub fn with_reviewed_reference_vault(mut self, ref_reader: Arc<VaultReader<S>>) -> Self {
        if Arc::ptr_eq(&self.reader, &ref_reader) || self.reader.has_curated_signal_peptide() {
            self.reviewed_reference_vault = None;
        } else {
            self.reviewed_reference_vault = Some(ref_reader);
        }
        self
    }

    /// Reconciles the attached reviewed reference vault against an optional candidate: clears to
    /// `None` when `None`, or delegates to [`Self::with_reviewed_reference_vault`] when `Some`.
    #[must_use]
    pub fn with_optional_reviewed_reference_vault(
        mut self,
        ref_reader: Option<Arc<VaultReader<S>>>,
    ) -> Self {
        if let Some(reader) = ref_reader {
            self.with_reviewed_reference_vault(reader)
        } else {
            self.reviewed_reference_vault = None;
            self
        }
    }

    /// Returns the attached reviewed Swiss-Prot reference `.pvault` reader, if any.
    #[inline]
    #[must_use]
    pub const fn reviewed_reference_vault(&self) -> Option<&Arc<VaultReader<S>>> {
        self.reviewed_reference_vault.as_ref()
    }

    /// Attaches a shared [`P3dJoinIndex`] cache (`OnceLock`) across requests.
    #[must_use]
    pub fn with_shared_join_cache(mut self, cache: Arc<OnceLock<P3dJoinIndex>>) -> Self {
        self.p3d_join_cache = cache;
        self.p3d_universe_acc_cache = Arc::new(OnceLock::new());
        self.p3d_universe_acc_count_cache = Arc::new(OnceLock::new());
        self
    }

    /// Configures the [`P3dJoinLoadPolicy`] on this [`VaultService`] (`INV-P3DJOIN-SERVER-FAILFAST-3`).
    #[must_use]
    pub const fn with_p3d_join_policy(mut self, policy: P3dJoinLoadPolicy) -> Self {
        self.p3d_join_policy = policy;
        self
    }

    /// Returns the configured [`P3dJoinLoadPolicy`] on this [`VaultService`].
    #[inline]
    #[must_use]
    pub const fn p3d_join_policy(&self) -> P3dJoinLoadPolicy {
        self.p3d_join_policy
    }

    /// Attaches a validated zero-copy `Arc<Mmap>` `PVVEP07` / `PVVEP01` model (`INV-VEP-TOPO-FAIL-CLOSED-1`).
    #[must_use]
    pub fn with_vep_model(mut self, model: Arc<MappedPvvepModel>) -> Self {
        self.vep_status = VepRuntimeStatus::Loaded(model.descriptor());
        self.vep_model = Some(model);
        self
    }

    /// Attaches a complete fail-closed [`ResolvedVepBundle`] atomically.
    #[must_use]
    pub fn with_vep_bundle(mut self, bundle: ResolvedVepBundle) -> Self {
        self.vep_model = bundle.model;
        self.vep_status = bundle.status;
        self
    }

    /// Marks `PVVEP` neural variant-effect scoring as intentionally disabled via `--allow-no-vep`.
    #[must_use]
    pub fn with_vep_disabled_by_flag(mut self) -> Self {
        self.vep_model = None;
        self.vep_status = ResolvedVepBundle::disabled_by_flag().status;
        self
    }

    /// Returns the closed [`VepRuntimeStatus`] for this service.
    #[inline]
    #[must_use]
    pub const fn vep_status(&self) -> &VepRuntimeStatus {
        &self.vep_status
    }

    /// Returns a borrowed reference to the attached [`MappedPvvepModel`], if any.
    #[inline]
    #[must_use]
    pub fn vep_model(&self) -> Option<&MappedPvvepModel> {
        self.vep_model.as_deref()
    }

    /// Returns a cloned `Arc<MappedPvvepModel>` handle, if any.
    #[inline]
    #[must_use]
    pub fn vep_model_arc(&self) -> Option<Arc<MappedPvvepModel>> {
        self.vep_model.as_ref().map(Arc::clone)
    }

    /// Returns a cloned [`ResolvedVepBundle`] combining mapped weights and runtime status.
    #[inline]
    #[must_use]
    pub fn vep_bundle(&self) -> ResolvedVepBundle {
        ResolvedVepBundle {
            model: self.vep_model.as_ref().map(Arc::clone),
            status: self.vep_status.clone(),
        }
    }

    /// Attaches a validated zero-copy `Arc<Mmap>` `PVTOPO01` topology model (`INV-VEP-TOPO-FAIL-CLOSED-1`).
    #[must_use]
    pub fn with_topo_model(mut self, model: Arc<MappedPvTopoModel>) -> Self {
        self.topo_status = TopoRuntimeStatus::Loaded(model.descriptor());
        self.topo_model = Some(model);
        self
    }

    /// Attaches a complete fail-closed [`ResolvedTopoBundle`] atomically.
    #[must_use]
    pub fn with_topo_bundle(mut self, bundle: ResolvedTopoBundle) -> Self {
        self.topo_model = bundle.model;
        self.topo_status = bundle.status;
        self
    }

    /// Marks `PVTOPO01` neural topology prediction as intentionally disabled via `--allow-no-topo`.
    #[must_use]
    pub fn with_topo_disabled_by_flag(mut self) -> Self {
        self.topo_model = None;
        self.topo_status = ResolvedTopoBundle::disabled_by_flag().status;
        self
    }

    /// Returns the closed [`TopoRuntimeStatus`] for this service.
    #[inline]
    #[must_use]
    pub const fn topo_status(&self) -> &TopoRuntimeStatus {
        &self.topo_status
    }

    /// Returns a borrowed reference to the attached [`MappedPvTopoModel`], if any.
    #[inline]
    #[must_use]
    pub fn topo_model(&self) -> Option<&MappedPvTopoModel> {
        self.topo_model.as_deref()
    }

    /// Returns a cloned `Arc<MappedPvTopoModel>` handle, if any.
    #[inline]
    #[must_use]
    pub fn topo_model_arc(&self) -> Option<Arc<MappedPvTopoModel>> {
        self.topo_model.as_ref().map(Arc::clone)
    }

    /// Returns a cloned [`ResolvedTopoBundle`] combining mapped weights and runtime status.
    #[inline]
    #[must_use]
    pub fn topo_bundle(&self) -> ResolvedTopoBundle {
        ResolvedTopoBundle {
            model: self.topo_model.as_ref().map(Arc::clone),
            status: self.topo_status.clone(),
        }
    }

    #[must_use]
    pub const fn reader(&self) -> &Arc<VaultReader<S>> {
        &self.reader
    }

    #[must_use]
    pub const fn structure_vault(&self) -> Option<&Arc<StructureVaultReader<LocalP3dMmapStorage>>> {
        self.structure_vault.as_ref()
    }

    /// Expands `seed_members` to the union of all complete cluster member ranges
    /// `[first_seq_id .. first_seq_id + member_count)` for every cluster represented in `seed_members`
    /// in $O(K_{\text{unique\_clusters}} \log N_{\text{clusters}})$ time.
    #[must_use]
    pub fn expand_bitmap_to_clusters(&self, seed_members: &RoaringBitmap) -> RoaringBitmap {
        self.reader.expand_bitmap_to_clusters(seed_members)
    }

    /// Subtracts the complete member range `[first_seq_id .. first_seq_id + member_count)` of every
    /// cluster represented in `seed_members` from `target` in place (`RM-42` cluster-level `NOT`).
    pub fn remove_clusters_containing(
        &self,
        target: &mut RoaringBitmap,
        seed_members: &RoaringBitmap,
    ) {
        self.reader.remove_clusters_containing(target, seed_members);
    }

    pub(crate) fn build_p3d_join_index(
        &self,
        p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    ) -> P3dJoinIndex {
        const DOMAIN_SCAN_LIMIT: NonZeroU32 = match NonZeroU32::new(512) {
            Some(v) => v,
            None => unreachable!(),
        };

        let p3d_meta = p3d.metadata();
        let pvault_meta = self.reader.metadata();
        let p3d_view = p3d.index_view();
        let chains = p3d_view.chains();
        let soa_3d = p3d_view.soa_3d();
        let exclusively_uniref100 = pvault_meta.is_exclusively_uniref100();
        let probe_uniref = matches!(
            pvault_meta.uniref100_prefix_presence(),
            pvault_storage::metadata::UniRef100PrefixPresence::Present
        );
        let pipe_presence = pvault_meta.uniprot_pipe_prefix_presence();
        let probe_bare_stems = !exclusively_uniref100
            && (!probe_uniref
                || matches!(
                    pvault_meta.species_namespace_presence(),
                    pvault_storage::metadata::SpeciesNamespacePresence::Present
                ));

        let mut candidates =
            self.sweep_target_bucket_sorted_p3d_probes(structure3d::P3dSortedProbeSweepConfig {
                p3d_meta,
                pvault_meta,
                chains,
                soa_3d: &soa_3d,
                probe_uniref,
                pipe_presence,
                probe_bare_stems,
                exclusively_uniref100,
                limit: DOMAIN_SCAN_LIMIT,
            });

        candidates.sort_unstable_by_key(|c| {
            (
                c.pvault_seq_id,
                c.chain_id.get(),
                c.state_sort_rank(),
                std::cmp::Reverse(c.expected_len),
            )
        });
        candidates.dedup_by(|a, b| a.pvault_seq_id == b.pvault_seq_id && a.chain_id == b.chain_id);
        let mut matched_pairs = self.anchor_p3d_join_entries(p3d, chains, &candidates);
        if pvault_meta.num_seqs() <= 256 && chains.len() <= 256 {
            self.append_small_vault_certified_seq_hash_joins(p3d, chains, &mut matched_pairs);
        }
        let acc_matches = Self::build_sorted_acc_matches_bitmap(&matched_pairs);
        let clusters_with_3d = self.build_clusters_with_3d_bitmap(&matched_pairs);
        let chain_to_seq_id = Self::build_chain_to_seq_map(chains.len(), &matched_pairs);
        let has_multi_chain_seqs = (matched_pairs.len() as u64) > acc_matches.len();
        let seq_to_chain_offsets = build_seq_to_chain_offsets(
            usize::try_from(self.reader.index_view().header().num_seqs).unwrap_or(usize::MAX),
            &matched_pairs,
        );
        let slice_summaries = if self.reader.entity_kind()
            == pvault_core::types::VaultEntityKind::DomainSlice
            && !matched_pairs.is_empty()
        {
            Some(Self::build_domain_slice_summaries(
                p3d,
                chains,
                &soa_3d,
                &matched_pairs,
            ))
        } else {
            None
        };
        let cluster_pdb_index = self.build_cluster_pdb_index(p3d, chains, &soa_3d, &matched_pairs);
        let cluster_compartments =
            self.build_cluster_compartment_consensus(p3d_join_v10::ClusterCompartmentBuildConfig {
                probe_uniref,
                pipe_presence,
                probe_bare_stems,
                exclusively_uniref100,
            });
        let seq_to_chain = P3dJoinEntries::from_boxed(matched_pairs.into_boxed_slice());
        let multi_chain_counts = if has_multi_chain_seqs {
            build_multi_chain_counts(&seq_to_chain)
        } else {
            None
        };
        P3dJoinIndex {
            acc_matches,
            clusters_with_3d,
            seq_to_chain,
            chain_to_seq_id,
            has_multi_chain_seqs,
            seq_to_chain_offsets,
            multi_chain_counts,
            slice_summaries,
            cluster_pdb_index,
            cluster_compartments,
        }
    }

    /// Returns the zero-copy slice of unique experimental `(pdb_id, chain_id)` entries linked to
    /// `cluster_id` in the `.p3djoin` v10 inverted CSR (`&[]` when unavailable).
    #[inline]
    #[must_use]
    pub fn cluster_pdb_entries(
        &self,
        cluster_id: pvault_core::types::ClusterId,
    ) -> &[RawClusterPdbEntry] {
        self.p3d_join_bitmaps()
            .map_or(&[], |idx| idx.cluster_pdb_entries(cluster_id))
    }

    /// Returns the `>= 80%` curated `Swiss-Prot` macro-compartment consensus for `cluster_id` from
    /// `.p3djoin` v10 (`None` when unannotated, mixed, or unavailable).
    #[inline]
    #[must_use]
    pub fn cluster_compartment_consensus(
        &self,
        cluster_id: pvault_core::types::ClusterId,
    ) -> Option<(ClusterCompartmentConsensus, u8, u16)> {
        self.p3d_join_bitmaps()?
            .cluster_compartment_consensus(cluster_id)
    }

    fn build_sorted_acc_matches_bitmap(matched_pairs: &[P3dJoinEntry]) -> RoaringBitmap {
        let mut acc_matches = pvault_storage::metadata::MonotonicRunBitmap::new();
        for e in matched_pairs {
            acc_matches.push_monotonic(e.pvault_seq_id);
        }
        acc_matches.into_bitmap()
    }

    fn build_clusters_with_3d_bitmap(&self, matched_pairs: &[P3dJoinEntry]) -> RoaringBitmap {
        let view = self.reader.index_view();
        let mut clusters = pvault_storage::metadata::MonotonicRunBitmap::new();
        let mut last_seq_id: Option<u32> = None;
        for e in matched_pairs {
            if last_seq_id == Some(e.pvault_seq_id) {
                continue;
            }
            last_seq_id = Some(e.pvault_seq_id);
            if let Some(sid) = SeqId::new(e.pvault_seq_id)
                && let Some(cid) = view.cluster_id_for_seq(sid)
            {
                clusters.push_monotonic(cid.get());
            }
        }
        clusters.into_bitmap()
    }

    fn build_chain_to_seq_map(
        num_chains: usize,
        matched_pairs: &[P3dJoinEntry],
    ) -> P3dChainToSeqMap {
        let mut map = vec![u32::MAX; num_chains].into_boxed_slice();
        for e in matched_pairs {
            if e.is_exact_1d_equiv()
                && let Some(slot) = map.get_mut(e.chain_id.get() as usize)
                && *slot == u32::MAX
            {
                *slot = e.pvault_seq_id;
            }
        }
        for e in matched_pairs {
            if !e.is_exact_1d_equiv()
                && let Some(slot) = map.get_mut(e.chain_id.get() as usize)
                && *slot == u32::MAX
            {
                *slot = e.pvault_seq_id;
            }
        }
        P3dChainToSeqMap::from_boxed(map)
    }
}

#[cfg(test)]
mod tests;
