//! Unified Canonical Query Service (`pvault_query::service`).
//!
//! Consolidates read/query orchestration across REST (`/api/v1/*`, `/ticket/*`), MCP, and CLI
//! behind strongly-typed, niche-optimized domain structs and closed sum types.

pub mod audit;
pub mod catalog;
pub mod colabfold;
pub mod discovery;
pub mod dto;
pub mod filter;
pub mod overview;
pub mod p3d_chain_filter;
pub mod p3d_join_builder;
pub mod p3d_join_cache;
pub mod structure3d;

pub use crate::dsl::{
    ClusterCountSource, CompOp, ConstellationConstraintMatchDto, ConstellationNodeSpec,
    ConstellationSpec, DEFAULT_FILTER_PAGE_LIMIT, DistanceConstraintSpec, EvalCostTier,
    FieldPredicate, FilterClusterSortOrder, FilterExpr, FilterHistogramPolicy, FilterPageRequest,
    FilterSortChain, FilterSortOrder, FilteredClusterRecordDto, FilteredSeqRecordDto,
    MAX_3D_CONSTELLATION_CANDIDATES, MAX_CONSTELLATION_CONSTRAINTS, MAX_EXACT_MOTIF_CANDIDATES,
    MAX_EXACT_MOTIF_DELTA_CANDIDATES, MAX_EXPORT_ROWS, MAX_EXPR_DEPTH, MAX_EXPR_NODES,
    MAX_FILTER_PAGE_LIMIT, MAX_SORT_CHAIN_KEYS, MAX_SORT_WINDOW, MAX_WHERE_LEN, NumericPredicate,
    PredicatePolarity, ResidueAtomAnchor, StringMatchPredicate, Structure3dMetric,
};
pub use crate::prosite::MatchedCatalogMotifDto;
pub use crate::reader::{
    P3dSearchFilterCtx, PrositeScanMode, Structural3DiSearchParams, ViolationSeverityTier,
};
pub use audit::{
    ChainSurfaceAuditDto, ChainViabilityDto, Cluster3dConstructEvalRequest, ClusterRescueEvalSpec,
    ComplexViabilityReportDto, ConstructAuditQuery, ConstructAuditReportDto,
    ConstructColumnViolationDto, ConstructDefectKind, ConstructDiagnosticItemDto,
    ConstructDiagnosticState, ConstructDomainSource, ConstructDomainSpanDto,
    ConstructNoveltyStatus, ConstructTemplateMutationDto, DEFAULT_MAX_ACTIVE_COLS,
    DiagnosticActionKind, OrthologBackupDto, PdbSubunitMappingDto, PreparedCluster3dConstructAudit,
    SharedPdbAssemblyDto, SynthesizedConstructVariantDto, TolerantParsedChains,
    VariantSynthesisContext, parse_audit_chains_tolerant, synthesize_variant_panel_from_components,
    synthesize_variant_panel_with_context,
};
pub use catalog::{
    ResolvedVaultTargets, VaultCatalog, VaultGroup, VaultProvenancePolicy, VaultTargetQuery,
};
pub use colabfold::{ColabFoldArchiveBundle, ColabFoldSynthesisOptions};
pub use discovery::{
    CrossVaultDedupSet, FederatedClusterFilterPageRequest, federated_explain_filter_metadata,
    federated_export_filtered_fasta, federated_filter_clusters_with_summary,
    federated_filter_metadata_with_summary, federated_lookup,
    federated_materialize_filtered_seq_page, federated_resolve_domain_architecture,
    federated_search_3di_by_query_str, federated_search_3di_with_params,
    federated_search_3di_with_resolution_siblings, federated_search_homologs,
    federated_search_prosite,
};
pub use dto::{
    AlignedSpanDto, ChemicalDegradationSiteDto, CleavageMatureProfileDto, ClusterInspectionDto,
    ConformationComparisonDto, ConformationFilter, ConservedColumnDto, ConstellationBatchReportDto,
    ConstellationChainHitDto, ConstructCompartmentIntent, ConstructDiagnosticCategory,
    ConstructDiagnosticSeverity, ConstructPreFlightStatus, ConstructRescueReportDto,
    ElectrostaticPatchDto, ElectrostaticPatchPolarity, FederatedDedupMode, Geometry3dQuery,
    Geometry3dReportDto, HomologClusterHitDto, HomologSearchDto, HomologSortOrder,
    HostNDegronOutcomeDto, InspectSelector, InterDomainLinkerAuditDto, IsoelectricBufferAuditDto,
    LengthWindow, MAX_CONTACT_PAIRS, MapExcisionOutcome, Measure3dTarget, MetadataFilterReport,
    MetadataFilterSpec, MetadataFilterSummaryDto, MotifSpanDto, NDegronAuditDto, NDegronPathway,
    NDegronStabilityTier, PrositeSampleHitDto, PrositeSearchDto, ProssRescueMutationDto,
    ResidueContactMeasurementDto, ResidueContactQuery, ResidueEvolutionaryPrior,
    SearchResultWithBitmap, SequenceLookupRecordDto, SerpPatchDto, StoredEnsemble3D, TaxonCountDto,
    TerminalBoundaryCapAuditDto, TerminiFlagsDto, VaultOverviewDto, VaultSectionDto,
    evaluate_n_degron_audit,
};
pub use pvault_3d::{
    HseSapInput, PropkaDomainSpec, compute_spatial_conservation_hse_and_sap,
    compute_spatial_conservation_hse_sap_with_input,
};
pub use pvault_storage::p3d::{P3dStructuralQueryInput, P3dStructuralSearchHitDto};

pub use p3d_chain_filter::{
    collect_primary_and_domain_seq_ids_for_chain, collect_service_seq_ids_for_chains,
    eval_p3d_chain_filter_expr, project_service_seq_bitmap_to_chains,
    resolve_joined_accession_for_chain,
};
pub use p3d_join_cache::{
    CertifiedChainJoinWindow, P3D_JOIN_MAGIC, P3D_JOIN_VERSION, P3dChainToSeqMap, P3dJoinEntries,
    P3dJoinEntriesView, P3dJoinEntry, P3dJoinFlags, P3dJoinLoadPolicy, P3dJoinParentStamp,
    P3dJoinSidecarRefreshStats, p3djoin_companion_path, save_p3djoin_sidecar,
    try_load_p3djoin_sidecar, try_save_p3djoin_sidecar,
};
pub use structure3d::{
    Structural3DiQueryServices, execute_3di_search_with_services, order_service_refs_for_accession,
    order_services_for_accession,
};

use crate::reader::VaultReader;
use core::num::NonZeroU32;
use pvault_core::types::{DatasetProvenance, P3dChainId, PfamTier, SeqId};
use pvault_storage::backend::VaultStorage;
use pvault_storage::p3d::{LocalP3dMmapStorage, StructureVaultReader};
use roaring::RoaringBitmap;
use std::sync::{Arc, OnceLock};

/// Precomputed cross-vault join index between a `.pvault` sequence vault and its companion `.p3d` structure vault.
pub struct P3dJoinIndex {
    /// Bitmap of `.pvault` `SeqId`s that have a certified homologous `.p3d` structure chain.
    pub acc_matches: RoaringBitmap,
    /// Precomputed bitmap of `.pvault` `ClusterId`s that contain $\ge 1$ member with a certified `.p3d` chain (`INV-P3DJOIN-BIDIRECTIONAL`).
    pub clusters_with_3d: RoaringBitmap,
    /// Sorted 16-byte `P3dJoinEntry` records (`(pvault_seq_id, chain_id)`) enabling $O(1)$ / L1-gallop `.p3d`
    /// chain and certified 1D coordinate window resolution (`INV-P3DJOIN-BIJECTIVE-WINDOW-8`).
    pub seq_to_chain: P3dJoinEntries,
    /// Reverse mapping `chain_to_seq_id: [u32; p3d_num_chains]` (`u32::MAX` if unmapped) for `~2 ns` $O(1)$
    /// `P3dChainId -> SeqId` resolution (`INV-P3DJOIN-BIDIRECTIONAL`).
    pub chain_to_seq_id: P3dChainToSeqMap,
    /// True if any `pvault_seq_id` in `seq_to_chain` maps to two or more `.p3d` chains (`run_len > 1`).
    pub has_multi_chain_seqs: bool,
}

impl P3dJoinIndex {
    /// Resolves `chain_id` to its primary `.pvault` [`SeqId`] in $O(1)$ (`~2 ns`) via direct L1/mmap array read.
    #[inline]
    #[must_use]
    pub fn seq_id_for_chain(&self, chain_id: P3dChainId) -> Option<SeqId> {
        self.chain_to_seq_id.seq_id_for_chain(chain_id)
    }

    /// Looks up the certified [`P3dJoinEntry`] for `(seq_id, chain_id)` in $O(\log K)$ (`~20 ns`) with zero heap allocation.
    #[inline]
    #[must_use]
    pub fn entry_for_seq_and_chain(
        &self,
        seq_id: SeqId,
        chain_id: P3dChainId,
    ) -> Option<P3dJoinEntry> {
        let raw_id = seq_id.get();
        let mut idx = self.seq_to_chain.partition_point_seq_id(raw_id);
        while let Some(entry) = self.seq_to_chain.entry_at(idx) {
            if entry.pvault_seq_id != raw_id {
                break;
            }
            if entry.chain_id == chain_id {
                return Some(entry);
            }
            idx += 1;
        }
        None
    }

    /// Resolves `chain_id` to its primary [`P3dJoinEntry`] in $O(\log K)$ (`~20 ns`) via `chain_to_seq_id` + binary search.
    #[inline]
    #[must_use]
    pub fn primary_entry_for_chain(&self, chain_id: P3dChainId) -> Option<P3dJoinEntry> {
        let sid = self.seq_id_for_chain(chain_id)?;
        self.entry_for_seq_and_chain(sid, chain_id)
    }

    /// Projects a `.pvault` `SeqId` `RoaringBitmap` (intersected with `universe_mask` if present)
    /// across all many-to-many runs in `seq_to_chain` into a `RoaringBitmap` of `P3dChainId`s.
    #[must_use]
    pub fn project_seq_bitmap_to_chains(
        &self,
        seq_bm: &RoaringBitmap,
        universe_mask: Option<&RoaringBitmap>,
    ) -> RoaringBitmap {
        let mut out = RoaringBitmap::new();
        if seq_bm.is_empty() || self.acc_matches.is_empty() || self.seq_to_chain.is_empty() {
            return out;
        }
        let mut active = seq_bm & &self.acc_matches;
        if let Some(umask) = universe_mask {
            active &= umask;
        }
        if active.is_empty() {
            return out;
        }
        let mut cursor = 0usize;
        match self.seq_to_chain.view() {
            P3dJoinEntriesView::Decoded(entries) => {
                for raw_id in active {
                    let rem = &entries[cursor..];
                    if rem.is_empty() {
                        break;
                    }
                    cursor += P3dJoinEntries::gallop_find_decoded_slice(rem, raw_id);
                    while cursor < entries.len() && entries[cursor].pvault_seq_id == raw_id {
                        out.insert(entries[cursor].chain_id.get());
                        cursor += 1;
                    }
                }
            }
            P3dJoinEntriesView::RawChunks(chunks) => {
                for raw_id in active {
                    let rem = &chunks[cursor..];
                    if rem.is_empty() {
                        break;
                    }
                    cursor += P3dJoinEntries::gallop_find_raw_chunks(rem, raw_id);
                    while cursor < chunks.len()
                        && P3dJoinEntry::seq_id_from_le_chunk(chunks[cursor]) == raw_id
                    {
                        if let Some(entry) = P3dJoinEntry::from_le_bytes(chunks[cursor]) {
                            out.insert(entry.chain_id.get());
                        }
                        cursor += 1;
                    }
                }
            }
        }
        out
    }

    /// Maps a `RoaringBitmap` of `.p3d` `P3dChainId`s back to **all** joined `.pvault` `SeqId`s
    /// (including `1:N` multi-domain `pfam_a` sibling rows on a single full-length chain!) surviving
    /// `universe_mask` and optional `scope_bm`.
    #[must_use]
    pub fn collect_seq_ids_for_chains(
        &self,
        chain_bm: &RoaringBitmap,
        scope_bm: Option<&RoaringBitmap>,
        universe_mask: Option<&RoaringBitmap>,
    ) -> RoaringBitmap {
        if chain_bm.is_empty() || self.seq_to_chain.is_empty() {
            return RoaringBitmap::new();
        }
        let mut out = pvault_storage::metadata::MonotonicRunBitmap::new();
        let mut last_pushed: Option<u32> = None;
        match self.seq_to_chain.view() {
            P3dJoinEntriesView::Decoded(entries) => {
                for entry in entries {
                    let raw_id = entry.pvault_seq_id;
                    if last_pushed != Some(raw_id)
                        && chain_bm.contains(entry.chain_id.get())
                        && universe_mask.is_none_or(|u| u.contains(raw_id))
                        && scope_bm.is_none_or(|s| s.contains(raw_id))
                    {
                        last_pushed = Some(raw_id);
                        out.push_monotonic(raw_id);
                    }
                }
            }
            P3dJoinEntriesView::RawChunks(chunks) => {
                for &chunk in chunks {
                    let raw_id = P3dJoinEntry::seq_id_from_le_chunk(chunk);
                    if last_pushed != Some(raw_id)
                        && universe_mask.is_none_or(|u| u.contains(raw_id))
                        && scope_bm.is_none_or(|s| s.contains(raw_id))
                        && let Some(entry) = P3dJoinEntry::from_le_bytes(chunk)
                        && chain_bm.contains(entry.chain_id.get())
                    {
                        last_pushed = Some(raw_id);
                        out.push_monotonic(raw_id);
                    }
                }
            }
        }
        out.into_bitmap()
    }

    /// Collects all [`P3dJoinEntry`] records in the contiguous run for `seq_id` via $O(\log K)$
    /// binary search (`~20 ns`), without allocating or materializing the full `Mmap` entry array (`INV-P3DJOIN-POINT-RESOLVE`).
    #[inline]
    pub fn collect_entries_for_seq(&self, seq_id: SeqId, out: &mut Vec<P3dJoinEntry>) {
        out.clear();
        let raw_id = seq_id.get();
        let start = self.seq_to_chain.partition_point_seq_id(raw_id);
        match self.seq_to_chain.view() {
            P3dJoinEntriesView::Decoded(entries) => {
                for &entry in &entries[start..] {
                    if entry.pvault_seq_id != raw_id {
                        break;
                    }
                    out.push(entry);
                }
            }
            P3dJoinEntriesView::RawChunks(chunks) => {
                for &chunk in &chunks[start..] {
                    if P3dJoinEntry::seq_id_from_le_chunk(chunk) != raw_id {
                        break;
                    }
                    if let Some(entry) = P3dJoinEntry::from_le_bytes(chunk) {
                        out.push(entry);
                    }
                }
            }
        }
    }

    /// Advances `cursor` monotonically (`$O(1)$` amortized exponential gallop + binary search)
    /// to the contiguous run for `seq_id` and returns the first strict `EXACT_1D_EQUIV` [`P3dJoinEntry`],
    /// or `None` if `seq_id` is absent or only has gapped/mutant/partial matches (`INV-P1-ORDER`, `INV-P1-EQUIV`).
    #[inline]
    pub fn lookup_anchored_seq_entry_from(
        &self,
        seq_id: SeqId,
        cursor: &mut usize,
    ) -> Option<P3dJoinEntry> {
        let raw_id = seq_id.get();
        match self.seq_to_chain.view() {
            P3dJoinEntriesView::Decoded(entries) => {
                if *cursor >= entries.len() {
                    return None;
                }
                *cursor = self.seq_to_chain.gallop_find_seq_id_from(*cursor, raw_id);
                let mut scan = *cursor;
                while scan < entries.len() && entries[scan].pvault_seq_id == raw_id {
                    let entry = entries[scan];
                    if entry.is_exact_1d_equiv() {
                        return Some(entry);
                    }
                    scan += 1;
                }
                None
            }
            P3dJoinEntriesView::RawChunks(chunks) => {
                if *cursor >= chunks.len() {
                    return None;
                }
                *cursor = self.seq_to_chain.gallop_find_seq_id_from(*cursor, raw_id);
                let mut scan = *cursor;
                while scan < chunks.len()
                    && P3dJoinEntry::seq_id_from_le_chunk(chunks[scan]) == raw_id
                {
                    if let Some(entry) = P3dJoinEntry::from_le_bytes(chunks[scan])
                        && entry.is_exact_1d_equiv()
                    {
                        return Some(entry);
                    }
                    scan += 1;
                }
                None
            }
        }
    }
}

/// Canonical query service wrapping `Arc<VaultReader<S>>` and an optional orthogonal `.p3d`
/// `StructureVaultReader`.
pub struct VaultService<S: VaultStorage> {
    pub(crate) reader: Arc<VaultReader<S>>,
    pub(crate) structure_vault: Option<Arc<StructureVaultReader<LocalP3dMmapStorage>>>,
    /// Optional auxiliary environmental `.pvault` readers (`colabfold_envdb_202108.pvault`) for parallel `ColabFold` synthesis.
    pub(crate) env_vaults: Vec<Arc<VaultReader<S>>>,
    /// Optional companion `.pdom`-equipped `.pvault` readers (`pfam_a.pvault`) for cross-vault domain architecture & linker resolution (`INV-AUDIT-CROSS-VAULT-PDOM-6`).
    pub(crate) domain_vaults: Vec<Arc<VaultReader<S>>>,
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
    /// Controls whether `.p3djoin` misses build in-memory (`AllowBuildAndSave`) or require a prebuilt sidecar (`PrebuiltSidecarOnly`).
    pub(crate) p3d_join_policy: P3dJoinLoadPolicy,
}

impl<S: VaultStorage> Clone for VaultService<S> {
    fn clone(&self) -> Self {
        Self {
            reader: Arc::clone(&self.reader),
            structure_vault: self.structure_vault.as_ref().map(Arc::clone),
            env_vaults: self.env_vaults.clone(),
            domain_vaults: self.domain_vaults.clone(),
            p3d_join_cache: Arc::clone(&self.p3d_join_cache),
            p3d_universe_acc_cache: Arc::clone(&self.p3d_universe_acc_cache),
            p3d_universe_acc_count_cache: Arc::clone(&self.p3d_universe_acc_count_cache),
            universe_mask: self.universe_mask.as_ref().map(Arc::clone),
            universe_mask_len: self.universe_mask_len,
            p3d_join_policy: self.p3d_join_policy,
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
            p3d_join_cache: Arc::new(OnceLock::new()),
            p3d_universe_acc_cache: Arc::new(OnceLock::new()),
            p3d_universe_acc_count_cache: Arc::new(OnceLock::new()),
            universe_mask: None,
            universe_mask_len: None,
            p3d_join_policy: P3dJoinLoadPolicy::AllowBuildAndSave,
        }
    }

    /// Restricts all queries on this [`VaultService`] to a specific [`PfamTier`] (`seed`, `rp15`, or `rp35`)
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

    /// Parses a virtual Pfam tier vault alias (`pfam_a_seed`, `pfam_a_rp15`, `pfam_a_rp35`, with or without `.pvault`)
    /// into its canonical parent vault name (`"pfam_a.pvault"`) and [`PfamTier`].
    #[must_use]
    pub fn parse_pfam_tier_vault_alias(raw_name: &str) -> Option<(&'static str, PfamTier)> {
        let stem = raw_name
            .trim()
            .strip_suffix(".pvault")
            .unwrap_or(raw_name.trim());
        if stem.eq_ignore_ascii_case("pfam_a_seed") || stem.eq_ignore_ascii_case("pfam-a-seed") {
            Some(("pfam_a.pvault", PfamTier::Seed))
        } else if stem.eq_ignore_ascii_case("pfam_a_rp15")
            || stem.eq_ignore_ascii_case("pfam-a-rp15")
        {
            Some(("pfam_a.pvault", PfamTier::Rp15))
        } else if stem.eq_ignore_ascii_case("pfam_a_rp35")
            || stem.eq_ignore_ascii_case("pfam-a-rp35")
        {
            Some(("pfam_a.pvault", PfamTier::Rp35))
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

    #[must_use]
    pub const fn reader(&self) -> &Arc<VaultReader<S>> {
        &self.reader
    }

    #[must_use]
    pub const fn structure_vault(&self) -> Option<&Arc<StructureVaultReader<LocalP3dMmapStorage>>> {
        self.structure_vault.as_ref()
    }

    #[inline]
    pub(crate) fn clamp_bitmap_to_vault(bm: &mut RoaringBitmap, num_seqs: u32) {
        if bm.max().is_some_and(|max_id| max_id >= num_seqs) {
            bm.remove_range(num_seqs..=u32::MAX);
        }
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

        let _acc_seq_guard = pvault_storage::ScopedSequentialGuard::acc_bucket_arena(
            self.reader.storage(),
            pvault_meta.acc_bucket_arena_relative_span(),
        );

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
        P3dJoinIndex {
            acc_matches,
            clusters_with_3d,
            seq_to_chain: P3dJoinEntries::from_boxed(matched_pairs.into_boxed_slice()),
            chain_to_seq_id,
            has_multi_chain_seqs,
        }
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
        let mut last_seq_id = u32::MAX;
        for e in matched_pairs {
            if e.pvault_seq_id == last_seq_id {
                continue;
            }
            last_seq_id = e.pvault_seq_id;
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
