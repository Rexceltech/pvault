//! Unified Vault Group & Target Catalog Resolution (`pvault_query::service::catalog`).
//!
//! Centralizes single-vault vs. multi-vault (`VaultGroup` / `ResolvedVaultTargets`) routing,
//! virtual Pfam tier aliases (`pfam_a_seed`, `pfam_a_full`), configured group
//! expansion (`VaultGroupSpec`), `"all"` / `"*"` wildcard discovery, comma-separated target lists
//! (`"v1,v2"`), and `ColabFoldEnvDb` companion auto-discovery (`INV-VAULT-CATALOG-COHESION-5`).

use super::{
    ColabFoldArchiveBundle, ColabFoldSynthesisOptions, FederatedClusterFilterPageRequest,
    FederatedDedupMode, FilterPageRequest, FilteredClusterRecordDto, FilteredSeqRecordDto,
    HomologSearchDto, LookupEnrichment, MappedPvTopoModel, MappedPvvepModel, MetadataFilterSpec,
    MetadataFilterSummaryDto, P3dStructuralSearchHitDto, PrositeScanMode, PrositeSearchDto,
    ResolvedTopoBundle, ResolvedVepBundle, SequenceLookupRecordDto, TopoRuntimeStatus,
    VaultService, VepRuntimeStatus, federated_explain_filter_metadata_with_mode,
    federated_export_filtered_fasta, federated_filter_clusters_with_summary,
    federated_filter_metadata_with_summary, federated_lookup,
    federated_materialize_filtered_cluster_page, federated_materialize_filtered_seq_page,
    federated_resolve_domain_architecture, federated_search_3di_outcome_with_options,
    federated_search_3di_with_options, federated_search_homologs, federated_search_prosite,
};
use crate::reader::VaultReader;
use core::num::NonZeroU32;
use pvault_core::types::{
    MAX_FEDERATED_VAULTS, PfamTier, ProvenancePreset, VaultGroupName, VaultGroupSpec,
    VaultGroupTarget, VaultIdentifier,
};
use pvault_storage::backend::VaultStorage;
use smallvec::SmallVec;
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

/// Closed selector for construct audit cluster/family targeting across CLI, MCP, and REST.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AuditRequestSelector {
    /// Automatic homology-based cluster discovery (neither `cluster_id` nor `family_name` specified).
    Auto,
    /// Explicit 0-based numeric [`pvault_core::types::ClusterId`] (`NonMaxU32`, `0` valid, `u32::MAX` invalid).
    ClusterId(pvault_core::types::ClusterId),
    /// Explicit trimmed non-empty family accession/name (e.g., `"PF00071"`).
    FamilyName(String),
}

/// Parses optional `(cluster_id, family_name)` request parameters into a validated
/// [`AuditRequestSelector`]:
/// - Treats blank or whitespace-only `family_name` as `None`.
/// - Rejects specifying both `cluster_id` and a non-empty `family_name` with
///   `"Specify either cluster_id or family_name, not both"`.
/// - Validates `cluster_id` via [`pvault_core::types::ClusterId::new`] (`NonMaxU32`: `0` is valid
///   [`pvault_core::types::ClusterId::ZERO`], `u32::MAX` is rejected as invalid).
pub fn parse_audit_request_selector(
    cluster_id: Option<u32>,
    family_name: Option<&str>,
) -> anyhow::Result<AuditRequestSelector> {
    let trimmed_family = family_name.map(str::trim).filter(|s| !s.is_empty());
    match (cluster_id, trimmed_family) {
        (Some(_), Some(_)) => {
            anyhow::bail!("Specify either cluster_id or family_name, not both");
        }
        (Some(raw), None) => {
            let cid = pvault_core::types::ClusterId::new(raw)
                .ok_or_else(|| anyhow::anyhow!("Invalid cluster_id {raw}"))?;
            Ok(AuditRequestSelector::ClusterId(cid))
        }
        (None, Some(fam)) => Ok(AuditRequestSelector::FamilyName(fam.to_owned())),
        (None, None) => Ok(AuditRequestSelector::Auto),
    }
}

/// Strictly parses an optional construct expression compartment `intent` string across MCP and REST:
/// - `None` or whitespace-only defaults to [`pvault_core::biophysics::ConstructCompartmentIntent::Cytosolic`].
/// - Accepts only `"cytosolic"`, `"secreted"`, or `"membrane"` (ASCII case-insensitive).
/// - Fails closed on any unknown string or legacy alias (e.g. `"extracellular"`).
pub fn parse_strict_compartment_intent(
    raw: Option<&str>,
) -> anyhow::Result<pvault_core::biophysics::ConstructCompartmentIntent> {
    use pvault_core::biophysics::ConstructCompartmentIntent;
    let Some(trimmed) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(ConstructCompartmentIntent::Cytosolic);
    };
    if trimmed.eq_ignore_ascii_case("cytosolic") {
        Ok(ConstructCompartmentIntent::Cytosolic)
    } else if trimmed.eq_ignore_ascii_case("secreted") {
        Ok(ConstructCompartmentIntent::Secreted)
    } else if trimmed.eq_ignore_ascii_case("membrane") {
        Ok(ConstructCompartmentIntent::Membrane)
    } else {
        anyhow::bail!(
            "Invalid intent '{trimmed}'; expected 'cytosolic', 'secreted', or 'membrane'"
        );
    }
}

/// Controls whether single-vault executions through [`VaultGroup`] (`ResolvedVaultTargets`)
/// stamp `vault: Some(vault_name)` or preserve `vault: None` (`INV-VAULT-GROUP-ZERO-ALLOC-DEDUP-4`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum VaultProvenancePolicy {
    /// Leave `vault: None` when `targets.len() == 1` (single-vault CLI/REST wire parity),
    /// and stamp `vault: Some(vault_name)` when `targets.len() > 1`.
    OmitWhenSingleVault = 1,
    /// Always stamp `vault: Some(vault_name)` even when `targets.len() == 1`.
    #[default]
    AlwaysTagVaultName = 2,
}

const _: () = assert!(core::mem::size_of::<Option<VaultProvenancePolicy>>() == 1);

/// Closed sum type classifying a caller-supplied vault or group target query (`INV-VAULT-CATALOG-COHESION-5`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum VaultTargetQuery<'a> {
    /// Omitted (`None`), empty, or `"default"` (case-insensitive).
    Default,
    /// Built-in `"all"` or `"*"` wildcard across all registered vaults.
    AllLoaded,
    /// Virtual Pfam tier alias (`pfam_a_seed`, `pfam_a_full`).
    PfamTierAlias {
        raw_alias: &'a str,
        parent_vault: &'static str,
        tier: PfamTier,
    },
    /// Comma-separated list of target tokens (`"v1,v2"`).
    CommaSeparated(&'a str),
    /// Single named `.pvault` or configured group name.
    Named(&'a str),
}

impl<'a> VaultTargetQuery<'a> {
    /// Classifies an optional raw target string without heap allocation.
    #[must_use]
    pub fn parse(raw: Option<&'a str>) -> Self {
        let Some(trimmed) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
            return Self::Default;
        };
        if trimmed.eq_ignore_ascii_case("default") {
            return Self::Default;
        }
        if trimmed.eq_ignore_ascii_case("all") || trimmed == "*" {
            return Self::AllLoaded;
        }
        if trimmed.contains(',') {
            return Self::CommaSeparated(trimmed);
        }
        if let Some((parent_vault, tier)) =
            VaultService::<pvault_storage::backend::LocalMmapStorage>::parse_pfam_tier_vault_alias(
                trimmed,
            )
        {
            return Self::PfamTierAlias {
                raw_alias: trimmed,
                parent_vault,
                tier,
            };
        }
        Self::Named(trimmed)
    }

    /// Returns `true` when the caller omitted the target or requested `"default"`.
    #[inline]
    #[must_use]
    pub const fn is_default(&self) -> bool {
        matches!(self, Self::Default)
    }
}

/// Canonical single-vault or multi-vault group target handle (`VaultGroup<S>` / `ResolvedVaultTargets<S>`).
///
/// Unifies single-vault queries (`targets.len() == 1`), multi-vault federated group queries
/// (`targets.len() > 1`), and `ColabFold` primary + auxiliary `env_vaults` MSA synthesis behind
/// a single domain abstraction.
pub struct ResolvedVaultTargets<S: VaultStorage> {
    pub target_label: String,
    pub targets: Vec<(String, VaultService<S>)>,
    pub provenance_policy: VaultProvenancePolicy,
    pub(crate) query_resolution_siblings: Vec<VaultService<S>>,
}

/// Canonical alias for a resolved single-vault or multi-vault group target.
pub type VaultGroup<S> = ResolvedVaultTargets<S>;

impl<S: VaultStorage> Clone for ResolvedVaultTargets<S> {
    fn clone(&self) -> Self {
        Self {
            target_label: self.target_label.clone(),
            targets: self.targets.clone(),
            provenance_policy: self.provenance_policy,
            query_resolution_siblings: self.query_resolution_siblings.clone(),
        }
    }
}

impl<S: VaultStorage> ResolvedVaultTargets<S> {
    /// Constructs a [`VaultGroup`] (`ResolvedVaultTargets`) from a label and ordered `(vault_name, VaultService)` members.
    #[must_use]
    pub fn new(target_label: impl Into<String>, targets: Vec<(String, VaultService<S>)>) -> Self {
        Self {
            target_label: target_label.into(),
            targets,
            provenance_policy: VaultProvenancePolicy::AlwaysTagVaultName,
            query_resolution_siblings: Vec::new(),
        }
    }

    /// Constructs a single-member [`VaultGroup`] (`ResolvedVaultTargets`).
    #[must_use]
    pub fn single(name: impl Into<String>, service: VaultService<S>) -> Self {
        let name = name.into();
        Self {
            target_label: name.clone(),
            targets: vec![(name, service)],
            provenance_policy: VaultProvenancePolicy::AlwaysTagVaultName,
            query_resolution_siblings: Vec::new(),
        }
    }

    /// Returns a copy/builder with the specified [`VaultProvenancePolicy`].
    #[inline]
    #[must_use]
    pub const fn with_provenance_policy(mut self, policy: VaultProvenancePolicy) -> Self {
        self.provenance_policy = policy;
        self
    }

    /// Attaches catalog/registry sibling [`VaultService`] handles used exclusively for `3Di`
    /// query accession resolution without altering `self.targets` (`filter_services`,
    /// `INV-3DI-QUERY-CERTIFIED-FIRST-1`).
    #[inline]
    #[must_use]
    pub fn with_query_resolution_siblings(mut self, siblings: Vec<VaultService<S>>) -> Self {
        self.query_resolution_siblings = siblings;
        self
    }

    #[inline]
    const fn omit_single_vault_tag(&self) -> bool {
        self.targets.len() == 1
            && matches!(
                self.provenance_policy,
                VaultProvenancePolicy::OmitWhenSingleVault
            )
    }

    /// Returns the number of member `.pvault` services in this group.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.targets.len()
    }

    /// Returns `true` if this group has no member `.pvault` services.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.targets.is_empty()
    }

    /// Resolves this group into a primary `(vault_name, VaultService<S>)` with any subsequent
    /// group members (`targets[1..]`) attached as `env_vaults` for `ColabFold` synthesis.
    pub fn primary_service_with_env(&self) -> anyhow::Result<(String, VaultService<S>)> {
        let Some((primary_name, primary_svc)) = self.targets.first() else {
            anyhow::bail!("No target vault resolved");
        };
        let mut svc = primary_svc.clone();
        if self.targets.len() > 1 {
            let env_readers: Vec<Arc<VaultReader<S>>> = self.targets[1..]
                .iter()
                .map(|(_, s)| Arc::clone(s.reader()))
                .collect();
            svc = svc.with_env_vaults(env_readers);
        }
        Ok((primary_name.clone(), svc))
    }

    /// Consumes this group into a primary `(vault_name, VaultService<S>)` with any subsequent
    /// group members (`targets[1..]`) attached as `env_vaults`.
    pub fn into_primary_service_with_env(mut self) -> anyhow::Result<(String, VaultService<S>)> {
        if self.targets.is_empty() {
            anyhow::bail!("No target vault resolved");
        }
        let (primary_name, mut primary_svc) = self.targets.remove(0);
        if !self.targets.is_empty() {
            let env_readers: Vec<Arc<VaultReader<S>>> = self
                .targets
                .into_iter()
                .map(|(_, s)| Arc::clone(s.reader()))
                .collect();
            primary_svc = primary_svc.with_env_vaults(env_readers);
        }
        Ok((primary_name, primary_svc))
    }

    /// Executes a sequence lookup across all member vaults in this group with explicit [`LookupEnrichment`].
    pub fn lookup(
        &self,
        query: crate::reader::LookupQuery<'_>,
        dedup_mode: FederatedDedupMode,
        enrichment: LookupEnrichment,
    ) -> anyhow::Result<Vec<SequenceLookupRecordDto>> {
        if self.omit_single_vault_tag() {
            return self.targets[0].1.lookup(query, enrichment);
        }
        federated_lookup(&self.targets, query, dedup_mode, enrichment)
    }

    /// Computes per-`DomainSlice`-vault omission metadata when `ExactAccession(acc)` fell back to
    /// stem lookup across this vault group (`INV-LANE-A-4`).
    #[must_use]
    pub fn exact_fallback_domain_omission(
        &self,
        acc: &str,
        records: &[SequenceLookupRecordDto],
    ) -> Option<crate::service::ExactFallbackDomainOmission> {
        if self.omit_single_vault_tag() {
            let (vname, svc) = &self.targets[0];
            return svc.exact_fallback_domain_omission(acc, vname, false, records);
        }
        crate::service::federated_exact_fallback_domain_omission(&self.targets, acc, records)
    }

    /// Resolves N-to-C 1D domain architecture strictly across `is_domain_architecture_vault`
    /// member vaults in this group (returning empty `bricks` when no domain-capable vault exists).
    pub fn resolve_domain_architecture(
        &self,
        uniprot_stem: &str,
        dedup_mode: FederatedDedupMode,
    ) -> anyhow::Result<crate::reader::ProteinDomainArchitecture> {
        if self.omit_single_vault_tag() {
            let svc = &self.targets[0].1;
            if !super::is_domain_architecture_vault(svc.reader()) {
                let base_stem =
                    pvault_storage::pdom::extract_uniprot_protein_stem(uniprot_stem).to_owned();
                return Ok(crate::reader::ProteinDomainArchitecture {
                    uniprot_stem: if base_stem.is_empty() {
                        uniprot_stem.to_owned()
                    } else {
                        base_stem
                    },
                    organism: None,
                    tax_id: None,
                    bricks: Vec::new(),
                });
            }
            return svc.resolve_domain_architecture(uniprot_stem);
        }
        federated_resolve_domain_architecture(&self.targets, uniprot_stem, dedup_mode)
    }

    /// Executes a bit-parallel PROSITE motif scan across all member vaults in this group.
    pub fn search_prosite(
        &self,
        pattern: &str,
        filter: &MetadataFilterSpec,
        sample_limit: NonZeroU32,
        mode: PrositeScanMode,
        dedup_mode: FederatedDedupMode,
    ) -> anyhow::Result<PrositeSearchDto> {
        if self.omit_single_vault_tag() {
            return Ok(self.targets[0]
                .1
                .search_prosite_with_mode(pattern, filter, sample_limit, mode)?
                .dto);
        }
        federated_search_prosite(
            &self.targets,
            pattern,
            filter,
            sample_limit,
            mode,
            dedup_mode,
        )
    }

    /// Executes a homology search across all member vaults in this group with global Karlin-Altschul rescaling.
    pub fn search_homologs(
        &self,
        query_seq: &str,
        params: &crate::reader::HomologSearchParams<'_>,
        filter: &MetadataFilterSpec,
        cluster_limit: NonZeroU32,
        dedup_mode: FederatedDedupMode,
    ) -> anyhow::Result<HomologSearchDto> {
        if self.omit_single_vault_tag() {
            return Ok(self.targets[0]
                .1
                .search_homologs_with_params(query_seq, params, filter, cluster_limit)?
                .dto);
        }
        federated_search_homologs(
            &self.targets,
            query_seq,
            params,
            filter,
            cluster_limit,
            dedup_mode,
        )
    }

    /// Executes a 3Di structural homology search with full [`crate::reader::Structural3DiSearchParams`]
    /// and chain-space [`MetadataFilterSpec`] pushdown across all unique `.p3d` vaults in this group.
    pub fn search_3di_with_params(
        &self,
        query: &str,
        params: &crate::reader::Structural3DiSearchParams,
        filter: &MetadataFilterSpec,
    ) -> anyhow::Result<Vec<P3dStructuralSearchHitDto>> {
        self.search_3di_with_options(
            query,
            params,
            filter,
            crate::service::Structural3DiQueryOptions::default(),
        )
    }

    /// Executes a 3Di structural homology search with explicit chain selection (`query_chain`)
    /// and optional tenant-scoped [`crate::service::StagedStructureResolver`].
    pub fn search_3di_with_options(
        &self,
        query: &str,
        params: &crate::reader::Structural3DiSearchParams,
        filter: &MetadataFilterSpec,
        options: crate::service::Structural3DiQueryOptions<'_>,
    ) -> anyhow::Result<Vec<P3dStructuralSearchHitDto>> {
        federated_search_3di_with_options(
            &self.targets,
            &self.query_resolution_siblings,
            query,
            params,
            filter,
            options,
        )
    }

    /// Executes a 3Di structural homology search returning full
    /// [`crate::service::Structural3DiSearchOutcome`] with `effective_mode` / `fallback_reason`
    /// provenance (`INV-MCP-FID-3`).
    pub fn search_3di_outcome_with_options(
        &self,
        query: &str,
        params: &crate::reader::Structural3DiSearchParams,
        filter: &MetadataFilterSpec,
        options: crate::service::Structural3DiQueryOptions<'_>,
    ) -> anyhow::Result<crate::service::Structural3DiSearchOutcome> {
        federated_search_3di_outcome_with_options(
            &self.targets,
            &self.query_resolution_siblings,
            query,
            params,
            filter,
            options,
        )
    }

    /// Evaluates a 4-tier [`MetadataFilterSpec`] across all member vaults in this group and returns the merged summary and sequence page.
    pub fn filter_metadata_with_summary(
        &self,
        spec: &MetadataFilterSpec,
    ) -> anyhow::Result<MetadataFilterSummaryDto> {
        if self.omit_single_vault_tag() {
            return Ok(self.targets[0]
                .1
                .filter_metadata_with_summary(spec)?
                .summary);
        }
        federated_filter_metadata_with_summary(&self.targets, spec)
    }

    /// Returns the read-only `EXPLAIN` query plan across this resolved vault group under an
    /// explicit [`crate::dsl::QueryExplainTargetMode`] (`INV-EXPLAIN-ZERO-SCAN`, `INV-TRACK2-EXPLAIN-PARITY-3`).
    pub fn explain_filter_metadata_with_mode(
        &self,
        spec: &MetadataFilterSpec,
        raw_where: Option<&str>,
        target_mode: crate::dsl::QueryExplainTargetMode,
    ) -> anyhow::Result<crate::dsl::QueryExplainPlanDto> {
        if self.omit_single_vault_tag() {
            return Ok(self.targets[0].1.explain_filter_metadata_with_mode(
                spec,
                None,
                raw_where,
                target_mode,
            ));
        }
        federated_explain_filter_metadata_with_mode(
            &self.targets,
            Some(&self.target_label),
            spec,
            raw_where,
            target_mode,
        )
    }

    /// Evaluates a 4-tier [`MetadataFilterSpec`] across all member vaults in this group and projects matching clusters.
    pub fn filter_clusters_with_summary(
        &self,
        spec: &MetadataFilterSpec,
        cluster_page: FederatedClusterFilterPageRequest,
    ) -> anyhow::Result<(MetadataFilterSummaryDto, Vec<FilteredClusterRecordDto>)> {
        if self.omit_single_vault_tag() {
            let eff_limit = cluster_page.effective_limit();
            super::validate_cluster_sort_window(cluster_page.offset, eff_limit, cluster_page.sort)?;
            let svc = &self.targets[0].1;
            let (bitmap, cluster_count_source) = svc
                .evaluate_filter_expr_with_cluster_count_and_precision(
                    &spec.expr,
                    spec.float_precision(),
                )?;
            let (clusters, exact_cnt_opt) =
                svc.materialize_filtered_cluster_page_with_opts(&bitmap, cluster_page);
            let effective_source = exact_cnt_opt.map_or(
                cluster_count_source,
                crate::dsl::ClusterCountSource::Precomputed,
            );
            let mut report = svc.build_filter_report_from_bitmap_with_cluster_count(
                bitmap,
                effective_source,
                FilterPageRequest::summary_only().with_histograms(spec.page.histograms),
            )?;
            report.summary.offset = cluster_page.offset;
            report.summary.limit = eff_limit;
            let next_end = cluster_page
                .offset
                .saturating_add(u64::try_from(clusters.len()).unwrap_or(0));
            report.summary.has_more =
                eff_limit > 0 && next_end < report.summary.matched_cluster_count;
            return Ok((report.summary, clusters));
        }
        federated_filter_clusters_with_summary(&self.targets, spec, cluster_page)
    }

    /// Exports a paginated FASTA byte buffer of matching sequences across all member vaults in this group.
    pub fn export_filtered_fasta(
        &self,
        spec: &MetadataFilterSpec,
        page: FilterPageRequest,
    ) -> anyhow::Result<Vec<u8>> {
        federated_export_filtered_fasta(&self.targets, spec, page)
    }

    /// Summary-free single-pass bounded cluster materialization across all member vaults in this group.
    pub fn materialize_filtered_cluster_page(
        &self,
        spec: &MetadataFilterSpec,
        cluster_page: FederatedClusterFilterPageRequest,
    ) -> anyhow::Result<Vec<FilteredClusterRecordDto>> {
        if self.omit_single_vault_tag() {
            let eff_limit = cluster_page.effective_limit();
            super::validate_cluster_sort_window(cluster_page.offset, eff_limit, cluster_page.sort)?;
            let svc = &self.targets[0].1;
            let bm = svc.evaluate_filter_expr_with_precision(&spec.expr, spec.float_precision())?;
            return Ok(svc
                .materialize_filtered_cluster_page_with_opts(&bm, cluster_page)
                .0);
        }
        federated_materialize_filtered_cluster_page(&self.targets, spec, cluster_page)
    }

    /// Materializes a paginated sequence record slice across all member vaults in this group.
    pub fn materialize_filtered_seq_page(
        &self,
        spec: &MetadataFilterSpec,
        page: FilterPageRequest,
    ) -> anyhow::Result<Vec<FilteredSeqRecordDto>> {
        if self.omit_single_vault_tag() {
            let svc = &self.targets[0].1;
            return svc.materialize_filtered_seq_page_for_expr(&spec.expr, page);
        }
        federated_materialize_filtered_seq_page(&self.targets, spec, page)
    }

    /// Synthesizes a `ColabFold` archive bundle using `targets[0]` as the primary vault and `targets[1..]` as `env_vaults`.
    pub fn synthesize_colabfold(
        &self,
        fasta_q: &str,
        mode: crate::colabfold::ColabFoldSearchMode,
        max_seqs: NonZeroU32,
        pairing_strategy: crate::colabfold::ParalogPairingStrategy,
    ) -> anyhow::Result<ColabFoldArchiveBundle> {
        let (_, svc) = self.primary_service_with_env()?;
        svc.synthesize_colabfold(fasta_q, mode, max_seqs, pairing_strategy)
    }

    /// Synthesizes a `ColabFold` archive bundle with explicit [`crate::reader::MsaSubsamplingMode`] across this group.
    pub fn synthesize_colabfold_with_subsampling(
        &self,
        fasta_q: &str,
        mode: crate::colabfold::ColabFoldSearchMode,
        max_seqs: NonZeroU32,
        pairing_strategy: crate::colabfold::ParalogPairingStrategy,
        subsampling: crate::reader::MsaSubsamplingMode,
    ) -> anyhow::Result<ColabFoldArchiveBundle> {
        let (_, svc) = self.primary_service_with_env()?;
        svc.synthesize_colabfold_with_subsampling(
            fasta_q,
            mode,
            max_seqs,
            pairing_strategy,
            subsampling,
        )
    }

    /// Synthesizes a `ColabFold` archive bundle with explicit [`ColabFoldSynthesisOptions`] across this group.
    pub fn synthesize_colabfold_with_options(
        &self,
        fasta_q: &str,
        opts: ColabFoldSynthesisOptions,
    ) -> anyhow::Result<ColabFoldArchiveBundle> {
        let (_, svc) = self.primary_service_with_env()?;
        svc.synthesize_colabfold_with_options(fasta_q, opts)
    }

    /// Synthesizes a `ColabFold` archive bundle together with the intermediate
    /// [`super::colabfold::ColabFoldAuditContext`] across this group.
    pub fn synthesize_colabfold_with_audit_context(
        &self,
        fasta_q: &str,
        opts: ColabFoldSynthesisOptions,
    ) -> anyhow::Result<(
        ColabFoldArchiveBundle,
        super::colabfold::ColabFoldAuditContext,
    )> {
        let (_, svc) = self.primary_service_with_env()?;
        svc.synthesize_colabfold_with_audit_context(fasta_q, opts)
    }

    /// Resolves a single concrete `(vault_name, VaultService<S>, ClusterId)` for `evaluate_construct`
    /// (`INV-GROUP-CLUSTER-DISAMBIGUATE-1`).
    ///
    /// - When `family_name` is provided, locates the member vault owning that family.
    /// - When `cluster_id` is provided on a multi-vault group:
    ///   - If `construct_seq` is present, aligns `construct_seq` against each candidate member vault's
    ///     centroid at `cluster_id` and selects the highest-identity vault.
    ///   - If `construct_seq` and `handle_vault_hint` are absent and `>= 2` member vaults contain `cluster_id`,
    ///     fails closed with a diagnostic error listing each candidate vault and its centroid accession.
    /// - When both `cluster_id` and `family_name` are omitted, auto-discovers the best homologous cluster
    ///   for `construct_seq` across curated reference vaults (`pfam_a`, `uniref30`, `uniprot_sprot` prioritized
    ///   ahead of `colabfold_envdb`).
    pub fn resolve_construct_cluster_target(
        &self,
        cluster_id: Option<u32>,
        family_name: Option<&str>,
        construct_seq: Option<&str>,
        handle_vault_hint: Option<&str>,
    ) -> anyhow::Result<(String, VaultService<S>, pvault_core::types::ClusterId)> {
        if self.targets.is_empty() {
            anyhow::bail!("No target vault resolved");
        }
        match parse_audit_request_selector(cluster_id, family_name)? {
            AuditRequestSelector::FamilyName(fam) => {
                self.resolve_construct_by_family(&fam, handle_vault_hint)
            }
            AuditRequestSelector::ClusterId(cid) => {
                let construct_residues: Vec<pvault_core::types::Residue> = construct_seq
                    .map_or_else(
                        Vec::new,
                        pvault_core::epistasis::extract_construct_residues_clean,
                    );
                self.resolve_construct_by_cluster_id(cid, &construct_residues, handle_vault_hint)
            }
            AuditRequestSelector::Auto => {
                let construct_residues: Vec<pvault_core::types::Residue> = construct_seq
                    .map_or_else(
                        Vec::new,
                        pvault_core::epistasis::extract_construct_residues_clean,
                    );
                if !construct_residues.is_empty() {
                    return self.auto_discover_construct_cluster(&construct_residues);
                }
                anyhow::bail!("Must provide cluster_id, family_name, or construct_seq")
            }
        }
    }

    fn resolve_construct_by_family(
        &self,
        fam: &str,
        handle_vault_hint: Option<&str>,
    ) -> anyhow::Result<(String, VaultService<S>, pvault_core::types::ClusterId)> {
        if let Some(hint) = handle_vault_hint
            && let Some((vname, svc)) = self.targets.iter().find(|(n, _)| n == hint)
            && let Ok(cid) = svc
                .reader()
                .resolve_cluster(crate::reader::ClusterSelector::ByFamily(fam))
        {
            return Ok((vname.clone(), svc.clone(), cid));
        }
        for (vname, svc) in &self.targets {
            if let Ok(cid) = svc
                .reader()
                .resolve_cluster(crate::reader::ClusterSelector::ByFamily(fam))
            {
                return Ok((vname.clone(), svc.clone(), cid));
            }
        }
        let (first_name, first_svc) = &self.targets[0];
        let cid = first_svc
            .reader()
            .resolve_cluster(crate::reader::ClusterSelector::ByFamily(fam))?;
        Ok((first_name.clone(), first_svc.clone(), cid))
    }

    fn resolve_construct_by_cluster_id(
        &self,
        cid: pvault_core::types::ClusterId,
        construct_residues: &[pvault_core::types::Residue],
        handle_vault_hint: Option<&str>,
    ) -> anyhow::Result<(String, VaultService<S>, pvault_core::types::ClusterId)> {
        if let Some(hint) = handle_vault_hint
            && let Some((vname, svc)) = self.targets.iter().find(|(n, _)| n == hint)
            && svc.reader().cluster_meta(cid).is_some()
        {
            return Ok((vname.clone(), svc.clone(), cid));
        }

        if self.targets.len() == 1 {
            let (vname, svc) = &self.targets[0];
            let resolved = svc
                .reader()
                .resolve_cluster(crate::reader::ClusterSelector::ById(cid))?;
            return Ok((vname.clone(), svc.clone(), resolved));
        }

        let candidates: SmallVec<[&(String, VaultService<S>); 4]> = self
            .targets
            .iter()
            .filter(|(_, svc)| svc.reader().cluster_meta(cid).is_some())
            .collect();
        if candidates.is_empty() {
            anyhow::bail!(
                "ClusterId {} out of bounds across vault group '{}'",
                cid.get(),
                self.target_label
            );
        }
        if candidates.len() == 1 {
            let (vname, svc) = candidates[0];
            return Ok((vname.clone(), svc.clone(), cid));
        }

        if construct_residues.is_empty() {
            let mut summary_parts = Vec::with_capacity(candidates.len());
            for (vname, svc) in &candidates {
                let acc = svc
                    .reader()
                    .cluster_meta(cid)
                    .and_then(|m| pvault_core::types::SeqId::new(m.first_seq_id))
                    .and_then(|sid| svc.reader().metadata().get_header(sid).ok())
                    .map_or_else(|| "unknown".to_owned(), |(a, _)| a);
                summary_parts.push(format!("{vname} (centroid: {acc})"));
            }
            anyhow::bail!(
                "Ambiguous numeric cluster_id={} across multi-vault group '{}' (matches {}). Specify a concrete vault name, family_name, or provide construct_seq to disambiguate by sequence alignment.",
                cid.get(),
                self.target_label,
                summary_parts.join(", ")
            );
        }

        let mut best: Option<(DisambiguatedClusterRankKey, &(String, VaultService<S>))> = None;
        for cand in &candidates {
            let (vname, svc) = *cand;
            let Ok(profile) = svc.reader().unpack_centroid_profile(cid) else {
                continue;
            };
            let aln = pvault_core::align_query_to_centroid(&profile.residues, construct_residues);
            let is_curated = !Self::is_env_vault_name(vname);
            let rank_key = DisambiguatedClusterRankKey {
                homologous: aln.pct_id >= 20 || aln.pct_id_aligned >= 25,
                pct_id: aln.pct_id,
                pct_id_aligned: aln.pct_id_aligned,
                is_curated,
                score: aln.score,
            };
            if best.is_none_or(|(best_key, _)| rank_key > best_key) {
                best = Some((rank_key, *cand));
            }
        }
        let (vname, svc) = best.map_or(candidates[0], |(_, pair)| pair);
        Ok((vname.clone(), svc.clone(), cid))
    }

    fn auto_discover_construct_cluster(
        &self,
        construct_residues: &[pvault_core::types::Residue],
    ) -> anyhow::Result<(String, VaultService<S>, pvault_core::types::ClusterId)> {
        const MIN_AUTO_DISCOVER_DEEP_PCT_ID: u8 = 30;

        let query_str: String = construct_residues.iter().map(|r| r.to_char()).collect();
        let min_pct =
            pvault_core::types::Percentage::new(15).unwrap_or(pvault_core::types::Percentage::ZERO);
        let limit = NonZeroU32::new(4).unwrap_or(NonZeroU32::MIN);
        let filter = MetadataFilterSpec::default();

        let mut ordered_targets: SmallVec<[&(String, VaultService<S>); 4]> =
            self.targets.iter().collect();
        ordered_targets
            .sort_by_key(|(vname, _)| (Self::vault_curated_priority(vname), vname.as_str()));

        let mut candidates: Vec<AutoDiscoveredClusterHit<S>> = Vec::with_capacity(16);
        let mut has_deep_non_env = false;
        for (vname, svc) in ordered_targets {
            let is_env = Self::is_env_vault_name(vname);
            if is_env && has_deep_non_env {
                break;
            }
            let Ok(res) = svc.search_homologs(&query_str, min_pct, &filter, limit) else {
                continue;
            };
            let curated_priority = Self::vault_curated_priority(vname);
            let is_sprot_vault = vname.to_ascii_lowercase().contains("sprot")
                || vname.to_ascii_lowercase().contains("swiss");
            for top in &res.clusters {
                let Some(cid) = pvault_core::types::ClusterId::new(top.cluster_id) else {
                    continue;
                };
                let is_deep_homolog =
                    top.member_count >= 2 && top.pct_id_to_query >= MIN_AUTO_DISCOVER_DEEP_PCT_ID;
                if !is_env && is_deep_homolog {
                    has_deep_non_env = true;
                }
                let is_reviewed_sprot_support = is_sprot_vault
                    || pvault_core::types::ReferenceAccessionTier::classify(Some(
                        top.centroid_accession.as_str(),
                    ))
                    .is_reviewed_swissprot();
                let key = AutoDiscoveredClusterRankKey {
                    is_deep_homolog,
                    is_curated: !is_env,
                    pct_id_to_query: top.pct_id_to_query,
                    alignment_score: top.alignment_score,
                    member_count: top.member_count,
                    curated_priority_tiebreak: std::cmp::Reverse(curated_priority),
                };
                candidates.push(AutoDiscoveredClusterHit {
                    key,
                    is_reviewed_sprot_support,
                    vault_name: vname.clone(),
                    service: svc.clone(),
                    cluster_id: cid,
                });
            }
        }

        if let Some(hit) = select_auto_discovered_cluster_winner(candidates) {
            return Ok((hit.vault_name, hit.service, hit.cluster_id));
        }
        anyhow::bail!(
            "No homologous cluster found for construct_seq across target vault(s) '{}'; specify cluster_id or family_name explicitly.",
            self.target_label
        )
    }

    #[inline]
    fn is_env_vault_name(vname: &str) -> bool {
        let lower = vname.to_ascii_lowercase();
        lower.contains("envdb") || lower.contains("colabfold_env")
    }

    #[inline]
    fn vault_curated_priority(vname: &str) -> u8 {
        let lower = vname.to_ascii_lowercase();
        if lower.contains("pfam") {
            0
        } else if lower.contains("uniref") || lower.contains("sprot") || lower.contains("swiss") {
            1
        } else if Self::is_env_vault_name(&lower) {
            3
        } else {
            2
        }
    }
}

#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct DisambiguatedClusterRankKey {
    homologous: bool,
    pct_id: u8,
    pct_id_aligned: u8,
    is_curated: bool,
    score: i32,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct AutoDiscoveredClusterRankKey {
    is_deep_homolog: bool,
    is_curated: bool,
    pct_id_to_query: u8,
    alignment_score: i32,
    member_count: u32,
    curated_priority_tiebreak: std::cmp::Reverse<u8>,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct AutoDiscoveredTieBandKey {
    depth_tier: pvault_core::types::ClusterDepthTier,
    is_reviewed_sprot_support: bool,
    member_count: u32,
    pct_id_to_query: u8,
    alignment_score: i32,
    curated_priority_tiebreak: std::cmp::Reverse<u8>,
}

struct AutoDiscoveredClusterHit<S: VaultStorage> {
    key: AutoDiscoveredClusterRankKey,
    is_reviewed_sprot_support: bool,
    vault_name: String,
    service: VaultService<S>,
    cluster_id: pvault_core::types::ClusterId,
}

impl<S: VaultStorage> AutoDiscoveredClusterHit<S> {
    #[inline]
    fn outranks(&self, other: &Self) -> bool {
        (
            self.key,
            std::cmp::Reverse(self.vault_name.as_str()),
            std::cmp::Reverse(self.cluster_id.get()),
        ) > (
            other.key,
            std::cmp::Reverse(other.vault_name.as_str()),
            std::cmp::Reverse(other.cluster_id.get()),
        )
    }

    #[inline]
    fn tie_band_key(&self) -> AutoDiscoveredTieBandKey {
        AutoDiscoveredTieBandKey {
            depth_tier: pvault_core::types::ClusterDepthTier::from_member_count(
                self.key.member_count,
            ),
            is_reviewed_sprot_support: self.is_reviewed_sprot_support,
            member_count: self.key.member_count,
            pct_id_to_query: self.key.pct_id_to_query,
            alignment_score: self.key.alignment_score,
            curated_priority_tiebreak: self.key.curated_priority_tiebreak,
        }
    }

    #[inline]
    fn outranks_in_tie_band(&self, other: &Self) -> bool {
        (
            self.tie_band_key(),
            std::cmp::Reverse(self.vault_name.as_str()),
            std::cmp::Reverse(self.cluster_id.get()),
        ) > (
            other.tie_band_key(),
            std::cmp::Reverse(other.vault_name.as_str()),
            std::cmp::Reverse(other.cluster_id.get()),
        )
    }
}

/// Permutation-invariant two-phase `<= 2.0%` `alignment_score` AND `<= 2` `pct_id_to_query`
/// tie-band winner selection across auto-discovered vault clusters (`INV-PR4-TIEBAND-STAB-2`).
fn select_auto_discovered_cluster_winner<S: VaultStorage>(
    mut candidates: Vec<AutoDiscoveredClusterHit<S>>,
) -> Option<AutoDiscoveredClusterHit<S>> {
    if candidates.is_empty() {
        return None;
    }
    // Phase 1: identify unique canonical leader under strict total order.
    let mut leader_idx = 0usize;
    for i in 1..candidates.len() {
        if candidates[i].outranks(&candidates[leader_idx]) {
            leader_idx = i;
        }
    }
    let leader_key = candidates[leader_idx].key;
    // Phase 2: strictly guarded depth-first tie-band stabilization (`alignment_score > 0`,
    // same `(is_deep_homolog, is_curated)` tier, `<= 2.0%` alignment_score, `<= 2` pct_id).
    if leader_key.alignment_score > 0 {
        let min_score_x100 = i64::from(leader_key.alignment_score) * 98;
        let mut best_idx = leader_idx;
        for (i, cand) in candidates.iter().enumerate() {
            if i == leader_idx {
                continue;
            }
            let in_tie_band = cand.key.is_deep_homolog == leader_key.is_deep_homolog
                && cand.key.is_curated == leader_key.is_curated
                && cand.key.alignment_score > 0
                && i64::from(cand.key.alignment_score) * 100 >= min_score_x100
                && cand.key.pct_id_to_query.saturating_add(2) >= leader_key.pct_id_to_query;
            if in_tie_band && cand.outranks_in_tie_band(&candidates[best_idx]) {
                best_idx = i;
            }
        }
        leader_idx = best_idx;
    }
    Some(candidates.swap_remove(leader_idx))
}

/// Shared multi-vault & group resolution catalog (`INV-VAULT-CATALOG-COHESION-5`).
///
/// Consolidates concrete `.pvault` key matching (with or without `.pvault` extension),
/// virtual Pfam tier aliases (`pfam_a_seed`, `pfam_a_full`), configured group
/// expansion (`VaultGroupSpec`), `"all"` / `"*"` wildcard discovery, comma-separated target lists
/// (`"v1,v2"`), and `ColabFoldEnvDb` companion auto-discovery (`RM-92`).
pub struct VaultCatalog<S: VaultStorage> {
    default_vault_name: String,
    default_service: VaultService<S>,
    named_vaults: HashMap<VaultIdentifier, VaultService<S>>,
    vault_groups: HashMap<VaultGroupName, Vec<VaultIdentifier>>,
    domain_vaults: Vec<Arc<VaultReader<S>>>,
    vep_model: Option<Arc<MappedPvvepModel>>,
    vep_status: VepRuntimeStatus,
    topo_model: Option<Arc<MappedPvTopoModel>>,
    topo_status: TopoRuntimeStatus,
    explicit_reviewed_reference_vault: Option<(Option<String>, Arc<VaultReader<S>>)>,
    reviewed_reference_vault: Option<Arc<VaultReader<S>>>,
}

impl<S: VaultStorage> VaultCatalog<S> {
    /// Returns the canonical bare vault stem by trimming whitespace and stripping a trailing
    /// `.pvault` suffix when a non-empty stem remains (`INV-MCP-CATALOG-CANONICAL-STEM-1`).
    #[inline]
    #[must_use]
    pub fn canonical_vault_stem(name: &str) -> &str {
        let trimmed = name.trim();
        match trimmed.strip_suffix(".pvault") {
            Some(stem) if !stem.is_empty() => stem,
            _ => trimmed,
        }
    }

    /// Returns `true` iff `(vault_name, reader)` represents a reviewed `UniProt` Swiss-Prot
    /// reference vault eligible for opportunistic curated SP, compartment, and `.pdom` bridging.
    #[inline]
    #[must_use]
    pub fn is_reviewed_reference_vault(vault_name: &str, reader: &VaultReader<S>) -> bool {
        if reader.has_curated_signal_peptide()
            || reader.provenance().preset == ProvenancePreset::UniProtSwissProt
        {
            return true;
        }
        let stem = Self::canonical_vault_stem(vault_name);
        stem.as_bytes()
            .get(..5)
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case(b"sprot"))
    }

    #[inline]
    fn reviewed_reference_rank<'a>(
        stem: Option<&'a str>,
        reader: &VaultReader<S>,
    ) -> (bool, bool, bool, &'a str) {
        (
            !reader.has_curated_signal_peptide(),
            reader.provenance().preset != ProvenancePreset::UniProtSwissProt,
            stem.is_none(),
            stem.unwrap_or(""),
        )
    }

    /// Deterministically selects the highest-priority reviewed Swiss-Prot reference vault from an
    /// iterator of `(vault_name, reader)` pairs (`INV-S1B-CATALOG-PERMUTATION-INVARIANCE-5`).
    #[must_use]
    pub fn select_reviewed_reference_vault_from_slice<'a>(
        vaults: impl IntoIterator<Item = (&'a str, &'a Arc<VaultReader<S>>)>,
    ) -> Option<Arc<VaultReader<S>>>
    where
        S: 'a,
    {
        let mut best: Option<(&'a str, &'a Arc<VaultReader<S>>)> = None;
        for (raw_name, reader) in vaults {
            if !Self::is_reviewed_reference_vault(raw_name, reader) {
                continue;
            }
            let stem = Self::canonical_vault_stem(raw_name);
            let cand_rank = Self::reviewed_reference_rank(Some(stem), reader);
            if best.is_none_or(|(b_stem, b_reader)| {
                cand_rank < Self::reviewed_reference_rank(Some(b_stem), b_reader)
            }) {
                best = Some((stem, reader));
            }
        }
        best.map(|(_, reader)| Arc::clone(reader))
    }

    /// Deterministically selects the highest-priority reviewed Swiss-Prot reference vault from a
    /// `BTreeMap<VaultIdentifier, Arc<VaultReader<S>>>` (`INV-S1B-CATALOG-PERMUTATION-INVARIANCE-5`).
    #[must_use]
    pub fn select_reviewed_reference_vault_from_map(
        vaults: &BTreeMap<VaultIdentifier, Arc<VaultReader<S>>>,
    ) -> Option<Arc<VaultReader<S>>> {
        Self::select_reviewed_reference_vault_from_slice(
            vaults.iter().map(|(name, reader)| (name.as_str(), reader)),
        )
    }

    fn record_explicit_reviewed_candidate(
        &mut self,
        stem: Option<String>,
        reader: Arc<VaultReader<S>>,
    ) {
        let cand_rank = Self::reviewed_reference_rank(stem.as_deref(), &reader);
        let should_replace =
            self.explicit_reviewed_reference_vault
                .as_ref()
                .is_none_or(|(cur_stem, cur_reader)| {
                    cand_rank < Self::reviewed_reference_rank(cur_stem.as_deref(), cur_reader)
                });
        if should_replace {
            self.explicit_reviewed_reference_vault = Some((stem, reader));
        }
    }

    /// Recomputes the active reviewed reference vault from current live catalog state and
    /// unconditionally reconciles `default_service` and every `named_vaults` entry so stale
    /// attachments, redundant curated attachments, and phantom winners are impossible
    /// (`INV-S1B-CATALOG-PERMUTATION-INVARIANCE-5`).
    fn reconcile_reviewed_reference_vault(&mut self) {
        let mut best: Option<(Option<&str>, &Arc<VaultReader<S>>)> = self
            .explicit_reviewed_reference_vault
            .as_ref()
            .map(|(stem, reader)| (stem.as_deref(), reader));

        if Self::is_reviewed_reference_vault(
            &self.default_vault_name,
            self.default_service.reader(),
        ) {
            let stem = Some(self.default_vault_name.as_str());
            let reader = self.default_service.reader();
            let cand_rank = Self::reviewed_reference_rank(stem, reader);
            if best.is_none_or(|(b_stem, b_reader)| {
                cand_rank < Self::reviewed_reference_rank(b_stem, b_reader)
            }) {
                best = Some((stem, reader));
            }
        }

        for (stem, svc) in &self.named_vaults {
            let reader = svc.reader();
            if !Self::is_reviewed_reference_vault(stem.as_str(), reader) {
                continue;
            }
            let cand_rank = Self::reviewed_reference_rank(Some(stem.as_str()), reader);
            if best.is_none_or(|(b_stem, b_reader)| {
                cand_rank < Self::reviewed_reference_rank(b_stem, b_reader)
            }) {
                best = Some((Some(stem.as_str()), reader));
            }
        }

        let winner = best.map(|(_, reader)| Arc::clone(reader));
        self.reviewed_reference_vault.clone_from(&winner);
        self.default_service = self
            .default_service
            .clone()
            .with_optional_reviewed_reference_vault(winner.clone());
        for svc in self.named_vaults.values_mut() {
            *svc = svc
                .clone()
                .with_optional_reviewed_reference_vault(winner.clone());
        }
    }

    /// Explicitly registers a reviewed Swiss-Prot reference vault across this catalog and
    /// reconciles all registered services (`INV-S1B-CATALOG-PERMUTATION-INVARIANCE-5`).
    pub fn register_reviewed_reference_vault(
        &mut self,
        name: Option<&str>,
        ref_reader: Arc<VaultReader<S>>,
    ) {
        let stem = name
            .map(Self::canonical_vault_stem)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        self.record_explicit_reviewed_candidate(stem, ref_reader);
        self.reconcile_reviewed_reference_vault();
    }

    /// Returns the active winning reviewed Swiss-Prot reference vault tracked by this catalog.
    #[inline]
    #[must_use]
    pub const fn reviewed_reference_vault(&self) -> Option<&Arc<VaultReader<S>>> {
        self.reviewed_reference_vault.as_ref()
    }

    /// Creates a new [`VaultCatalog`] anchored on `default_service`.
    #[must_use]
    pub fn new(default_vault_name: impl Into<String>, default_service: VaultService<S>) -> Self {
        let mut domain_vaults = Vec::new();
        if default_service.reader().domain_sidecar().is_some() {
            domain_vaults.push(Arc::clone(default_service.reader()));
        }
        for dom in default_service.domain_vaults() {
            if dom.domain_sidecar().is_some()
                && !domain_vaults.iter().any(|ex| Arc::ptr_eq(ex, dom))
            {
                domain_vaults.push(Arc::clone(dom));
            }
        }
        let explicit_reviewed_reference_vault = default_service
            .reviewed_reference_vault()
            .map(|r| (None, Arc::clone(r)));
        let raw_default = default_vault_name.into();
        let canonical_default = Self::canonical_vault_stem(&raw_default).to_owned();
        let vep_model = default_service.vep_model_arc();
        let vep_status = default_service.vep_status().clone();
        let topo_model = default_service.topo_model_arc();
        let topo_status = default_service.topo_status().clone();
        let default_service = default_service.with_vault_name(&canonical_default);
        let mut catalog = Self {
            default_vault_name: canonical_default,
            default_service,
            named_vaults: HashMap::new(),
            vault_groups: HashMap::new(),
            domain_vaults,
            vep_model,
            vep_status,
            topo_model,
            topo_status,
            explicit_reviewed_reference_vault,
            reviewed_reference_vault: None,
        };
        catalog.reconcile_reviewed_reference_vault();
        catalog
    }

    /// Propagates a validated zero-copy `Arc<MappedPvvepModel>` across `default_service` and every
    /// registered named `VaultService` order-independently.
    pub fn register_vep_model(&mut self, model: Arc<MappedPvvepModel>) {
        self.register_vep_bundle(ResolvedVepBundle::loaded(model));
    }

    /// Propagates a complete fail-closed [`ResolvedVepBundle`] across `default_service` and every
    /// registered named `VaultService` (`INV-VEP-TOPO-FAIL-CLOSED-1`).
    pub fn register_vep_bundle(&mut self, bundle: ResolvedVepBundle) {
        self.default_service = self.default_service.clone().with_vep_bundle(bundle.clone());
        for svc in self.named_vaults.values_mut() {
            *svc = svc.clone().with_vep_bundle(bundle.clone());
        }
        self.vep_model = bundle.model;
        self.vep_status = bundle.status;
    }

    /// Returns the zero-copy [`MappedPvvepModel`] registered on this catalog, if any.
    #[inline]
    #[must_use]
    pub fn vep_model(&self) -> Option<&Arc<MappedPvvepModel>> {
        self.vep_model.as_ref()
    }

    /// Returns the closed [`VepRuntimeStatus`] registered on this catalog.
    #[inline]
    #[must_use]
    pub const fn vep_status(&self) -> &VepRuntimeStatus {
        &self.vep_status
    }

    /// Propagates a validated zero-copy `Arc<MappedPvTopoModel>` across `default_service` and every
    /// registered named `VaultService` order-independently.
    pub fn register_topo_model(&mut self, model: Arc<MappedPvTopoModel>) {
        self.register_topo_bundle(ResolvedTopoBundle::loaded(model));
    }

    /// Propagates a complete fail-closed [`ResolvedTopoBundle`] across `default_service` and every
    /// registered named `VaultService` (`INV-VEP-TOPO-FAIL-CLOSED-1`).
    pub fn register_topo_bundle(&mut self, bundle: ResolvedTopoBundle) {
        self.default_service = self
            .default_service
            .clone()
            .with_topo_bundle(bundle.clone());
        for svc in self.named_vaults.values_mut() {
            *svc = svc.clone().with_topo_bundle(bundle.clone());
        }
        self.topo_model = bundle.model;
        self.topo_status = bundle.status;
    }

    /// Returns the zero-copy [`MappedPvTopoModel`] registered on this catalog, if any.
    #[inline]
    #[must_use]
    pub fn topo_model(&self) -> Option<&Arc<MappedPvTopoModel>> {
        self.topo_model.as_ref()
    }

    /// Returns the closed [`TopoRuntimeStatus`] registered on this catalog.
    #[inline]
    #[must_use]
    pub const fn topo_status(&self) -> &TopoRuntimeStatus {
        &self.topo_status
    }

    /// Registers a `.pdom`-equipped companion `VaultReader` across `default_service` and all
    /// registered `named_vaults` without inserting it into `named_vaults` (`INV-AUDIT-CROSS-VAULT-PDOM-6`).
    pub fn register_domain_vault(&mut self, dom_reader: Arc<VaultReader<S>>) {
        if dom_reader.domain_sidecar().is_none() {
            return;
        }
        self.default_service = self
            .default_service
            .clone()
            .with_domain_vault(Arc::clone(&dom_reader));
        for svc in self.named_vaults.values_mut() {
            *svc = svc.clone().with_domain_vault(Arc::clone(&dom_reader));
        }
        if !self
            .domain_vaults
            .iter()
            .any(|existing| Arc::ptr_eq(existing, &dom_reader))
        {
            self.domain_vaults.push(dom_reader);
        }
    }

    /// Returns the `.pdom`-equipped companion `VaultReader`s tracked by this catalog.
    #[inline]
    #[must_use]
    pub fn domain_vaults(&self) -> &[Arc<VaultReader<S>>] {
        &self.domain_vaults
    }

    /// Sets the default vault name (canonicalized to bare stem, `INV-MCP-CATALOG-CANONICAL-STEM-1`)
    /// and re-stamps `default_service` so [`crate::dsl::ScopedBitmap`] ownership and reviewed
    /// reference reconciliation stay synchronized. Invalid or empty stems abort atomically with
    /// zero state mutation.
    #[inline]
    pub fn set_default_vault_name(&mut self, name: impl Into<String>) {
        let raw = name.into();
        let canonical = Self::canonical_vault_stem(&raw);
        let Ok(validated) = VaultIdentifier::new(canonical) else {
            return;
        };
        validated.as_str().clone_into(&mut self.default_vault_name);
        self.default_service = self
            .default_service
            .clone()
            .with_vault_name(validated.as_str());
        self.reconcile_reviewed_reference_vault();
    }

    /// Updates the default [`VaultService`], cross-attaching companion `domain_vaults` and
    /// reconciling `reviewed_reference_vault` order-independently while stamping `default_vault_name`.
    pub fn set_default_service(&mut self, service: VaultService<S>) {
        if service.reader().domain_sidecar().is_some() {
            self.register_domain_vault(Arc::clone(service.reader()));
        }
        for dom in service.domain_vaults() {
            self.register_domain_vault(Arc::clone(dom));
        }
        if let Some(vep) = service.vep_model_arc() {
            self.register_vep_model(vep);
        } else if service.vep_status().is_disabled_by_flag() && !self.vep_status.is_loaded() {
            self.register_vep_bundle(ResolvedVepBundle::disabled_by_flag());
        }
        if let Some(topo) = service.topo_model_arc() {
            self.register_topo_model(topo);
        } else if service.topo_status().is_disabled_by_flag() && !self.topo_status.is_loaded() {
            self.register_topo_bundle(ResolvedTopoBundle::disabled_by_flag());
        }
        if let Some(pre_ref) = service.reviewed_reference_vault() {
            self.record_explicit_reviewed_candidate(None, Arc::clone(pre_ref));
        }
        self.default_service = service
            .with_domain_vaults(self.domain_vaults.clone())
            .with_vep_bundle(ResolvedVepBundle {
                model: self.vep_model.clone(),
                status: self.vep_status.clone(),
            })
            .with_topo_bundle(ResolvedTopoBundle {
                model: self.topo_model.clone(),
                status: self.topo_status.clone(),
            })
            .with_vault_name(&self.default_vault_name);
        self.reconcile_reviewed_reference_vault();
    }

    /// Registers an additional named [`VaultService`] under its canonical bare stem, cross-attaching
    /// companion `domain_vaults` and reconciling `reviewed_reference_vault` order-independently
    /// across all previously and newly registered services
    /// (`INV-AUDIT-CROSS-VAULT-PDOM-6`, `INV-MCP-CATALOG-CANONICAL-STEM-1`).
    ///
    /// Validates [`VaultIdentifier`] strictly before mutating any catalog state so rejected stems
    /// never leak companion vaults, model handles, or reviewed-reference attachments.
    pub fn insert_named_vault(&mut self, name: impl Into<String>, service: VaultService<S>) {
        let raw = name.into();
        let canonical_str = Self::canonical_vault_stem(&raw);
        let Ok(canonical_id) = VaultIdentifier::new(canonical_str) else {
            return;
        };
        if service.reader().domain_sidecar().is_some() {
            self.register_domain_vault(Arc::clone(service.reader()));
        }
        for dom in service.domain_vaults() {
            self.register_domain_vault(Arc::clone(dom));
        }
        if let Some(vep) = service.vep_model_arc()
            && self.vep_model.is_none()
        {
            self.register_vep_model(vep);
        } else if service.vep_status().is_disabled_by_flag() && !self.vep_status.is_loaded() {
            self.register_vep_bundle(ResolvedVepBundle::disabled_by_flag());
        }
        if let Some(topo) = service.topo_model_arc()
            && self.topo_model.is_none()
        {
            self.register_topo_model(topo);
        } else if service.topo_status().is_disabled_by_flag() && !self.topo_status.is_loaded() {
            self.register_topo_bundle(ResolvedTopoBundle::disabled_by_flag());
        }
        if let Some(pre_ref) = service.reviewed_reference_vault() {
            self.record_explicit_reviewed_candidate(None, Arc::clone(pre_ref));
        }
        let enriched = service
            .with_domain_vaults(self.domain_vaults.clone())
            .with_vep_bundle(ResolvedVepBundle {
                model: self.vep_model.clone(),
                status: self.vep_status.clone(),
            })
            .with_topo_bundle(ResolvedTopoBundle {
                model: self.topo_model.clone(),
                status: self.topo_status.clone(),
            })
            .with_vault_name(canonical_id.as_str());
        self.named_vaults.insert(canonical_id, enriched);
        self.reconcile_reviewed_reference_vault();
    }

    /// Registers a named vault group (`VaultGroupName -> Vec<VaultIdentifier>`).
    ///
    /// Validates `group_name` and member identifiers before mutating `self.vault_groups`.
    #[inline]
    pub fn insert_vault_group(&mut self, group_name: impl Into<String>, members: Vec<String>) {
        let raw_group = group_name.into();
        let Ok(group_key) = VaultGroupName::new(&raw_group) else {
            return;
        };
        let mut canonical_members: Vec<VaultIdentifier> = Vec::with_capacity(members.len());
        for m in members {
            let stem = Self::canonical_vault_stem(&m);
            if let Ok(member_id) = VaultIdentifier::new(stem)
                && !canonical_members.contains(&member_id)
            {
                canonical_members.push(member_id);
            }
        }
        if !canonical_members.is_empty() {
            self.vault_groups.insert(group_key, canonical_members);
        }
    }

    /// Returns the configured default vault name.
    #[inline]
    #[must_use]
    pub fn default_vault_name(&self) -> &str {
        &self.default_vault_name
    }

    /// Returns the configured vault groups map.
    #[inline]
    #[must_use]
    pub const fn vault_groups(&self) -> &HashMap<VaultGroupName, Vec<VaultIdentifier>> {
        &self.vault_groups
    }

    /// Returns the named vaults map.
    #[inline]
    #[must_use]
    pub const fn named_vaults(&self) -> &HashMap<VaultIdentifier, VaultService<S>> {
        &self.named_vaults
    }

    /// Returns a sorted, deduplicated list of registered canonical bare vault stems
    /// (`INV-MCP-CATALOG-CANONICAL-STEM-1`).
    #[must_use]
    pub fn registered_vault_names(&self) -> Vec<String> {
        let mut names: Vec<String> = self
            .named_vaults
            .keys()
            .map(|k| Self::canonical_vault_stem(k.as_str()).to_owned())
            .collect();
        let default_stem = Self::canonical_vault_stem(&self.default_vault_name);
        if names.is_empty()
            || (default_stem != "default"
                && !self.vault_groups.contains_key(default_stem)
                && !names.iter().any(|n| n == default_stem))
        {
            names.push(default_stem.to_owned());
        }
        names.sort();
        names.dedup();
        names
    }

    /// Returns all registered `(canonical_name, VaultService<S>)` pairs in deterministic sorted order.
    #[must_use]
    pub fn sorted_named_vault_candidates(&self) -> Vec<(String, VaultService<S>)> {
        let mut names = self.registered_vault_names();
        names.sort();
        names
            .into_iter()
            .filter_map(|name| self.resolve_single_named_vault(&name))
            .collect()
    }

    /// Resolves a single concrete named vault (accepting both bare stems and `.pvault`-suffixed
    /// aliases) or virtual Pfam tier alias (`pfam_a_seed`, `pfam_a_full`).
    #[must_use]
    pub fn resolve_single_named_vault(&self, raw_name: &str) -> Option<(String, VaultService<S>)> {
        let name = raw_name.trim();
        let stem = Self::canonical_vault_stem(name);
        if let Some(svc) = self.named_vaults.get(stem) {
            return Some((stem.to_owned(), svc.clone()));
        }
        if name != stem
            && let Some(svc) = self.named_vaults.get(name)
        {
            return Some((stem.to_owned(), svc.clone()));
        }
        let with_ext = format!("{stem}.pvault");
        if let Some(svc) = self.named_vaults.get(with_ext.as_str()) {
            return Some((stem.to_owned(), svc.clone()));
        }
        if let Some((parent_vault, tier)) = VaultService::<S>::parse_pfam_tier_vault_alias(stem) {
            let parent_stem = Self::canonical_vault_stem(parent_vault);
            let base_svc = self
                .named_vaults
                .get(parent_stem)
                .or_else(|| self.named_vaults.get(parent_vault))
                .or_else(|| self.named_vaults.get("pfam_a"))
                .cloned()
                .or_else(|| {
                    (self.default_vault_name == parent_stem
                        || self.default_vault_name == "pfam_a"
                        || self.default_service.reader().domain_sidecar().is_some())
                    .then(|| self.default_service.clone())
                })?;
            if let Ok(tiered) = base_svc.with_pfam_tier(tier) {
                return Some((stem.to_owned(), tiered.with_vault_name(stem)));
            }
        }
        if self.named_vaults.is_empty()
            && !stem.is_empty()
            && stem == Self::canonical_vault_stem(&self.default_vault_name)
        {
            return Some((stem.to_owned(), self.default_service.clone()));
        }
        None
    }

    /// Returns all distinct catalog [`VaultService`] handles (`default_service` + sorted named vaults)
    /// for `3Di` query accession resolution (`INV-3DI-QUERY-CERTIFIED-FIRST-1`).
    #[must_use]
    pub fn all_query_resolution_services(&self) -> Vec<VaultService<S>> {
        let mut out = vec![self.default_service.clone()];
        for (_, svc) in self.sorted_named_vault_candidates() {
            if !out.iter().any(|ex| Arc::ptr_eq(ex.reader(), svc.reader())) {
                out.push(svc);
            }
        }
        out
    }

    /// Resolves `vault_name` (`None`, `"default"`, concrete vault, virtual Pfam tier alias,
    /// configured group name, `"all"` / `"*"`, or `"v1,v2"`) into [`ResolvedVaultTargets`].
    pub fn resolve_targets(
        &self,
        vault_name: Option<&str>,
    ) -> anyhow::Result<ResolvedVaultTargets<S>> {
        let query = VaultTargetQuery::parse(vault_name);
        let effective = match query {
            VaultTargetQuery::Default => self.default_vault_name.as_str(),
            VaultTargetQuery::AllLoaded => "all",
            VaultTargetQuery::PfamTierAlias { raw_alias, .. } => raw_alias,
            VaultTargetQuery::CommaSeparated(raw) | VaultTargetQuery::Named(raw) => raw,
        };
        let siblings = self.all_query_resolution_services();

        if effective == "default" && !self.named_vaults.contains_key("default") {
            return Ok(
                ResolvedVaultTargets::single("default", self.default_service.clone())
                    .with_query_resolution_siblings(siblings),
            );
        }

        // 1. Concrete single vault or Pfam tier alias match
        if let Some((canonical, svc)) = self.resolve_single_named_vault(effective) {
            return Ok(ResolvedVaultTargets::single(canonical, svc)
                .with_query_resolution_siblings(siblings));
        }

        // 2. Configured group name match
        if let Some(members) = self.vault_groups.get(effective) {
            let mut out = Vec::with_capacity(members.len());
            for m in members {
                if let Some(pair) = self.resolve_single_named_vault(m.as_str()) {
                    out.push(pair);
                }
            }
            if !out.is_empty() {
                return Ok(ResolvedVaultTargets::new(effective.to_owned(), out)
                    .with_query_resolution_siblings(siblings));
            }
        }

        // 3. Built-in `"all"` / `"*"` wildcard across all registered named vaults
        if (effective.eq_ignore_ascii_case("all") || effective == "*")
            && !self.named_vaults.is_empty()
        {
            let out = self.sorted_named_vault_candidates();
            return Ok(ResolvedVaultTargets::new("all".to_owned(), out)
                .with_query_resolution_siblings(siblings));
        }

        // 4. Comma-separated ad-hoc list `"v1,v2"`
        if effective.contains(',') {
            let mut out = Vec::new();
            for token in effective.split(',') {
                let t = token.trim();
                if t.is_empty() {
                    anyhow::bail!(
                        "Unknown vault '{effective}' (empty token in comma-separated list)"
                    );
                }
                let Some((canonical, svc)) = self.resolve_single_named_vault(t) else {
                    anyhow::bail!("Unknown vault '{t}'");
                };
                if !out.iter().any(|(existing, _)| existing == &canonical) {
                    out.push((canonical, svc));
                }
            }
            if !out.is_empty() {
                return Ok(ResolvedVaultTargets::new(effective.to_owned(), out)
                    .with_query_resolution_siblings(siblings));
            }
        }

        anyhow::bail!("Unknown vault '{effective}'")
    }

    /// Returns the first attached `.p3d` structure vault across the default and named services.
    #[must_use]
    pub fn find_structure_vault(
        &self,
    ) -> Option<
        Arc<pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>>,
    > {
        if let Some(p3d) = self.default_service.structure_vault() {
            return Some(Arc::clone(p3d));
        }
        self.named_vaults
            .values()
            .find_map(|svc| svc.structure_vault().map(Arc::clone))
    }

    /// Resolves the `FROM <v1> [UNION <v2> ...]` vault target list into a deduplicated [`VaultGroup<S>`].
    pub fn resolve_query_vault_targets(
        &self,
        vault_names: &[String],
    ) -> anyhow::Result<ResolvedVaultTargets<S>> {
        if vault_names.is_empty() {
            return self.resolve_targets(None);
        }
        if vault_names.len() == 1 {
            return self.resolve_targets(Some(&vault_names[0]));
        }
        let siblings = self.all_query_resolution_services();
        let mut out: Vec<(String, VaultService<S>)> = Vec::with_capacity(vault_names.len());
        let mut label_parts: Vec<String> = Vec::with_capacity(vault_names.len());
        for raw_name in vault_names {
            let resolved = self.resolve_targets(Some(raw_name))?;
            let mut added_any = false;
            for (vname, svc) in resolved.targets {
                if !out.iter().any(|(existing, _)| existing == &vname) {
                    if out.len() >= MAX_FEDERATED_VAULTS {
                        anyhow::bail!(
                            "FROM UNION target list exceeds MAX_FEDERATED_VAULTS ({MAX_FEDERATED_VAULTS})"
                        );
                    }
                    out.push((vname, svc));
                    added_any = true;
                }
            }
            if added_any && !label_parts.iter().any(|p| p == &resolved.target_label) {
                label_parts.push(resolved.target_label);
            }
        }
        Ok(ResolvedVaultTargets::new(label_parts.join(","), out)
            .with_query_resolution_siblings(siblings))
    }

    /// Executes a declarative [`crate::dsl::QueryStatement`] (`FROM ... [UNION ...] [WHERE ...] [ORDER BY ...] [LIMIT ...] [OFFSET ...] [SELECT ...]`)
    /// against this catalog (`INV-QUERY-STATEMENT-4SURFACE-4`).
    pub fn execute_query_statement(
        &self,
        raw_stmt: &str,
        opts: super::QueryStatementExecOptions,
    ) -> anyhow::Result<super::QueryStatementOutcome> {
        let stmt = crate::dsl::QueryStatement::parse(raw_stmt)?;
        match &stmt.from {
            crate::dsl::QueryFromTarget::Structures => {
                let Some(p3d) = self.find_structure_vault() else {
                    anyhow::bail!(
                        "FROM structures requires an attached .p3d structure vault (pass --p3d or mount structures.p3d)"
                    );
                };
                let all_svcs = self.all_query_resolution_services();
                let svc_refs: Vec<&VaultService<S>> = all_svcs.iter().collect();
                super::execute_structures_query_statement(&p3d, &svc_refs, &stmt, raw_stmt, opts)
            }
            crate::dsl::QueryFromTarget::Vaults(names) => {
                let group = self.resolve_query_vault_targets(names)?;
                super::execute_vault_group_query_statement(&group, &stmt, raw_stmt, opts)
            }
        }
    }

    /// Resolves a concrete key in a `BTreeMap<VaultIdentifier, V>` matching either `raw` or `"{raw}.pvault"`.
    #[must_use]
    pub fn resolve_concrete_key_in_map<'a, V>(
        vaults: &'a BTreeMap<VaultIdentifier, V>,
        raw: &str,
    ) -> Option<&'a VaultIdentifier> {
        let trimmed = raw.trim();
        if let Some((k, _)) = vaults.get_key_value(trimmed) {
            return Some(k);
        }
        if !trimmed.ends_with(".pvault") {
            let with_ext = format!("{trimmed}.pvault");
            if let Some((k, _)) = vaults.get_key_value(with_ext.as_str()) {
                return Some(k);
            }
        }
        None
    }

    /// Returns all vault keys ordered deterministically by `(total_residues, name)` (capped at `MAX_FEDERATED_VAULTS`).
    #[must_use]
    pub fn sorted_vault_names_by_residues<V>(
        vaults: &BTreeMap<VaultIdentifier, V>,
        total_residues: &BTreeMap<VaultIdentifier, u64>,
    ) -> Vec<VaultIdentifier> {
        let mut names: Vec<VaultIdentifier> = vaults.keys().cloned().collect();
        names.sort_by_key(|k| {
            (
                total_residues.get(k).copied().unwrap_or(u64::MAX),
                k.clone(),
            )
        });
        names.truncate(MAX_FEDERATED_VAULTS);
        names
    }

    /// Returns the canonical names of all loaded `.pvault` datasets stamped with
    /// [`ProvenancePreset::ColabFoldEnvDb`], ordered deterministically by `(total_residues, name)` (`RM-92`).
    #[must_use]
    pub fn colabfold_env_vault_names_from_map(
        vaults: &BTreeMap<VaultIdentifier, Arc<VaultReader<S>>>,
        total_residues: &BTreeMap<VaultIdentifier, u64>,
    ) -> Vec<VaultIdentifier> {
        let mut names: Vec<VaultIdentifier> = vaults
            .iter()
            .filter(|(_, reader)| reader.provenance().preset == ProvenancePreset::ColabFoldEnvDb)
            .map(|(name, _)| name.clone())
            .collect();
        names.sort_by_key(|k| {
            (
                total_residues.get(k).copied().unwrap_or(u64::MAX),
                k.clone(),
            )
        });
        names.truncate(MAX_FEDERATED_VAULTS);
        names
    }

    /// Expands declarative [`VaultGroupSpec`] entries against a loaded `vaults` map.
    #[must_use]
    pub fn expand_vault_group_specs<V>(
        vaults: &BTreeMap<VaultIdentifier, V>,
        total_residues: &BTreeMap<VaultIdentifier, u64>,
        specs: &[VaultGroupSpec],
    ) -> Vec<(VaultGroupName, Vec<VaultIdentifier>)> {
        let mut out: Vec<(VaultGroupName, Vec<VaultIdentifier>)> = Vec::new();
        for spec in specs {
            let members = match &spec.target {
                VaultGroupTarget::AllLoaded => {
                    Self::sorted_vault_names_by_residues(vaults, total_residues)
                }
                VaultGroupTarget::ExplicitMembers(ids) => {
                    let mut m: Vec<VaultIdentifier> = Vec::new();
                    for id in ids {
                        if let Some(canon) = Self::resolve_concrete_key_in_map(vaults, id.as_str())
                            && !m.contains(canon)
                        {
                            m.push(canon.clone());
                            if m.len() >= MAX_FEDERATED_VAULTS {
                                break;
                            }
                        }
                    }
                    m
                }
            };
            if !members.is_empty() {
                let group_name = VaultGroupName::from(spec.name.clone());
                if let Some((_, existing_members)) =
                    out.iter_mut().find(|(g_name, _)| *g_name == group_name)
                {
                    *existing_members = members;
                } else {
                    out.push((group_name, members));
                }
            }
        }
        out
    }

    /// Resolves `name` (`None` / `"default"` -> `default_vault`, concrete `.pvault` name/stem,
    /// configured group name, `"all"` / `"*"`, or comma-separated `"v1,v2"`) into
    /// `(canonical_target_label, Vec<VaultIdentifier>)`.
    #[must_use]
    pub fn resolve_member_names_in_map<V, G>(
        vaults: &BTreeMap<VaultIdentifier, V>,
        total_residues: &BTreeMap<VaultIdentifier, u64>,
        default_vault: &str,
        find_group: G,
        name: Option<&str>,
    ) -> Option<(String, Vec<VaultIdentifier>)>
    where
        G: FnOnce(&str) -> Option<(String, Vec<VaultIdentifier>)>,
    {
        let effective = match name.map(str::trim).filter(|s| !s.is_empty()) {
            None | Some("default") => default_vault,
            Some(explicit) => explicit,
        };

        if let Some(canon) = Self::resolve_concrete_key_in_map(vaults, effective) {
            return Some((canon.as_str().to_owned(), vec![canon.clone()]));
        }

        if let Some((grp_name, grp_members)) = find_group(effective)
            && !grp_members.is_empty()
        {
            return Some((grp_name, grp_members));
        }

        if effective == "all" || effective == "*" {
            let all_members = Self::sorted_vault_names_by_residues(vaults, total_residues);
            if !all_members.is_empty() {
                return Some(("all".to_owned(), all_members));
            }
            return None;
        }

        if effective.contains(',') {
            let mut members: Vec<VaultIdentifier> = Vec::new();
            for token in effective.split(',') {
                let tok = token.trim();
                if tok.is_empty() {
                    return None;
                }
                let canon = Self::resolve_concrete_key_in_map(vaults, tok)?;
                if !members.contains(canon) {
                    members.push(canon.clone());
                    if members.len() > MAX_FEDERATED_VAULTS {
                        return None;
                    }
                }
            }
            if !members.is_empty() {
                return Some((effective.to_owned(), members));
            }
        }

        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pvault_core::types::{Residue, TopologyMode};
    use pvault_ingest::stockholm::parse_stockholm_stream;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::writer::VaultWriter;
    use std::io::Cursor;

    fn build_two_test_vaults(
        dir_name: &str,
    ) -> (
        std::path::PathBuf,
        VaultService<LocalMmapStorage>,
        VaultService<LocalMmapStorage>,
    ) {
        let temp_dir = std::env::temp_dir().join(dir_name);
        let _ = std::fs::remove_dir_all(&temp_dir);
        std::fs::create_dir_all(&temp_dir).expect("mkdir");

        let stk_curated = concat!(
            "# STOCKHOLM 1.0\n",
            "#=GF ID CuratedFam\n",
            "#=GF AC PF00001.1\n",
            "#=GS P12345.1/1-20 OS Homo sapiens (OX=9606)\n",
            "P12345.1/1-20 MKVLWALLVTFLAGACDEFG\n",
            "//\n"
        );
        let curated_path = temp_dir.join("pfam_a.pvault");
        let mut w1 = VaultWriter::new(TopologyMode::Monolithic);
        parse_stockholm_stream(Cursor::new(stk_curated.as_bytes()), |c| w1.add_cluster(c))
            .expect("parse curated");
        w1.finish(&curated_path).expect("finish curated");
        let r1 = Arc::new(
            VaultReader::open(LocalMmapStorage::open(&curated_path).expect("open curated"))
                .expect("reader curated"),
        );

        let stk_env = concat!(
            "# STOCKHOLM 1.0\n",
            "#=GF ID EnvFam\n",
            "#=GF AC PF99999.1\n",
            "#=GS ENV001.1/1-20 OS metagenome (OX=408169)\n",
            "ENV001.1/1-20 WWWWYYYYFFFFHHHHNNNN\n",
            "//\n"
        );
        let env_path = temp_dir.join("colabfold_envdb.pvault");
        let mut w2 = VaultWriter::new(TopologyMode::Monolithic);
        parse_stockholm_stream(Cursor::new(stk_env.as_bytes()), |c| w2.add_cluster(c))
            .expect("parse env");
        w2.finish(&env_path).expect("finish env");
        let r2 = Arc::new(
            VaultReader::open(LocalMmapStorage::open(&env_path).expect("open env"))
                .expect("reader env"),
        );

        (temp_dir, VaultService::new(r1), VaultService::new(r2))
    }

    #[test]
    fn test_resolve_construct_cluster_target_disambiguates_and_auto_discovers() {
        let (temp_dir, svc_curated, svc_env) =
            build_two_test_vaults("pvault_test_construct_group_disambig");
        let group = ResolvedVaultTargets::new(
            "all".to_owned(),
            vec![
                ("pfam_a".to_owned(), svc_curated),
                ("colabfold_envdb".to_owned(), svc_env),
            ],
        );

        // 1. Bare numeric cluster_id=0 across a 2-vault group without construct_seq fails with diagnostic error
        let err = group
            .resolve_construct_cluster_target(Some(0), None, None, None)
            .map(|(v, _, cid)| (v, cid))
            .expect_err("bare numeric cluster_id across multi-vault group must fail");
        let err_msg = err.to_string();
        assert!(err_msg.contains("Ambiguous numeric cluster_id=0"));
        assert!(err_msg.contains("pfam_a"));
        assert!(err_msg.contains("colabfold_envdb"));

        // 2. Numeric cluster_id=0 + construct_seq matching colabfold_envdb centroid disambiguates to colabfold_envdb
        let (vname_env, _, cid_env) = group
            .resolve_construct_cluster_target(Some(0), None, Some("WWWWYYYYFFFFHHHHNNNN"), None)
            .expect("disambiguates to envdb by sequence alignment");
        assert_eq!(vname_env, "colabfold_envdb");
        assert_eq!(cid_env.get(), 0);

        // 3. Sequence-only construct_seq (cluster_id=None, family_name=None) auto-discovers best homologous cluster
        let (vname_auto, _, cid_auto) = group
            .resolve_construct_cluster_target(None, None, Some("MKVLWALLVTFLAGACDEFG"), None)
            .expect("auto-discovers curated pfam_a cluster");
        assert_eq!(vname_auto, "pfam_a");
        assert_eq!(cid_auto.get(), 0);

        // 4. 1D soluble core crop strips N-terminal signal peptide while abstaining on 1D C-terminal IDR tail without 3D
        let raw_seq =
            "MKKLLLLLLLLLLLSTPAQAACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYGSGSGSGSGSGSGSGSGSGSGSGS";
        let residues: Vec<Residue> = raw_seq.bytes().filter_map(Residue::from_ascii).collect();
        let crop = pvault_core::biophysics::compute_soluble_core_crop(
            pvault_core::types::PolypeptideSlice::full_length(&residues),
        );
        assert!(crop.crop_applied);
        assert_eq!(
            crop.signal_peptide_cleavage_pos
                .map(pvault_core::types::Pos1::get),
            Some(20)
        );
        assert_eq!(crop.recommended_span.map(|s| s.start_1based()), Some(21));
        assert_eq!(crop.trimmed_c_term_residues, 0);

        let _ = std::fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn test_parse_audit_request_selector_all_combinations() {
        // 1. Neither specified -> Auto
        assert_eq!(
            parse_audit_request_selector(None, None).expect("none/none -> Auto"),
            AuditRequestSelector::Auto
        );

        // 2. Blank/whitespace-only family_name -> treated as None -> Auto
        assert_eq!(
            parse_audit_request_selector(None, Some("   \t\n ")).expect("blank family -> Auto"),
            AuditRequestSelector::Auto
        );

        // 3. Valid 0-based ClusterId (including ClusterId::ZERO and non-zero with blank family)
        assert_eq!(
            parse_audit_request_selector(Some(0), None).expect("cluster_id 0 is valid NonMaxU32"),
            AuditRequestSelector::ClusterId(pvault_core::types::ClusterId::ZERO)
        );
        assert_eq!(
            parse_audit_request_selector(Some(42), Some("  ")).expect("cluster_id 42 + blank fam"),
            AuditRequestSelector::ClusterId(
                pvault_core::types::ClusterId::new(42).expect("valid cid 42")
            )
        );

        // 4. Invalid ClusterId sentinel (u32::MAX, outside NonMaxU32) -> explicit error
        let err_invalid_cid = parse_audit_request_selector(Some(u32::MAX), None)
            .expect_err("u32::MAX must fail invalid cluster_id");
        assert!(
            err_invalid_cid.to_string().contains("Invalid cluster_id"),
            "unexpected error: {err_invalid_cid}"
        );

        // 5. Trimmed non-empty family_name -> FamilyName
        assert_eq!(
            parse_audit_request_selector(None, Some("  PF00071 \n"))
                .expect("trimmed family_name -> FamilyName"),
            AuditRequestSelector::FamilyName("PF00071".to_owned())
        );

        // 6. Both cluster_id and non-empty family_name -> mutual exclusion error (even if cid is u32::MAX)
        for cid in [0, 7, u32::MAX] {
            let err_both = parse_audit_request_selector(Some(cid), Some("PF00071"))
                .expect_err("both cluster_id and family_name must fail");
            assert_eq!(
                err_both.to_string(),
                "Specify either cluster_id or family_name, not both"
            );
        }
    }

    #[test]
    fn test_parse_strict_compartment_intent_cases() {
        use pvault_core::biophysics::ConstructCompartmentIntent;

        assert_eq!(
            parse_strict_compartment_intent(None).expect("None -> Cytosolic"),
            ConstructCompartmentIntent::Cytosolic
        );
        assert_eq!(
            parse_strict_compartment_intent(Some("   \t ")).expect("blank -> Cytosolic"),
            ConstructCompartmentIntent::Cytosolic
        );
        assert_eq!(
            parse_strict_compartment_intent(Some(" Cytosolic ")).expect("cytosolic"),
            ConstructCompartmentIntent::Cytosolic
        );
        assert_eq!(
            parse_strict_compartment_intent(Some("SECRETED")).expect("secreted"),
            ConstructCompartmentIntent::Secreted
        );
        assert_eq!(
            parse_strict_compartment_intent(Some("Membrane")).expect("membrane"),
            ConstructCompartmentIntent::Membrane
        );

        for invalid in [
            "extracellular",
            "periplasmic",
            "transmembrane",
            "detergent",
            "cytosol",
            "bogus",
        ] {
            let err = parse_strict_compartment_intent(Some(invalid))
                .expect_err("unknown intent or alias must fail closed");
            assert!(
                err.to_string().contains("Invalid intent"),
                "unexpected error for {invalid}: {err}"
            );
        }
    }

    fn build_single_cluster_vault_from_members(
        path: &std::path::Path,
        fam_ac: &str,
        members: &[(&str, &str)],
    ) -> VaultService<LocalMmapStorage> {
        use std::fmt::Write as _;
        let mut sto = format!("# STOCKHOLM 1.0\n#=GF ID TestFam\n#=GF AC {fam_ac}\n");
        for (acc, seq) in members {
            let _ = writeln!(sto, "#=GS {acc}/1-{} OS Homo sapiens (OX=9606)", seq.len());
        }
        for (acc, seq) in members {
            let _ = writeln!(sto, "{acc}/1-{} {seq}", seq.len());
        }
        sto.push_str("//\n");

        let mut writer = VaultWriter::new(TopologyMode::Monolithic);
        parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))
            .expect("parse synthetic stockholm");
        writer.finish(path).expect("finish synthetic vault");
        let reader = Arc::new(
            VaultReader::open(LocalMmapStorage::open(path).expect("open synthetic vault"))
                .expect("read synthetic vault"),
        );
        VaultService::new(reader)
    }

    struct DepthPriorityTestFixture {
        temp_dir: std::path::PathBuf,
        query_seq: &'static str,
        svc_sprot_singleton: VaultService<LocalMmapStorage>,
        svc_uniref_deep: VaultService<LocalMmapStorage>,
        svc_sprot_deep: VaultService<LocalMmapStorage>,
        svc_env_deep: VaultService<LocalMmapStorage>,
        svc_env_singleton: VaultService<LocalMmapStorage>,
        svc_low_id_deep: VaultService<LocalMmapStorage>,
    }

    fn build_depth_priority_fixture(dir_name: &str) -> DepthPriorityTestFixture {
        let temp_dir = std::env::temp_dir().join(dir_name);
        let _ = std::fs::remove_dir_all(&temp_dir);
        std::fs::create_dir_all(&temp_dir).expect("mkdir");

        let query_seq = "MSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTT";
        let deep_centroid = "MSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTA";
        let low_id_noise = "MSKGEELFTGWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWW";

        let svc_sprot_singleton = build_single_cluster_vault_from_members(
            &temp_dir.join("sprot2503.pvault"),
            "SP00001.1",
            &[("P42212.1", query_seq)],
        );
        let mut deep_members: Vec<(String, String)> = Vec::with_capacity(50);
        deep_members.push(("UR30_000".to_owned(), deep_centroid.to_owned()));
        for i in 1..50usize {
            let mut bytes = deep_centroid.as_bytes().to_vec();
            bytes[i % 40] = b'A';
            deep_members.push((
                format!("UR30_{i:03}"),
                String::from_utf8(bytes).expect("ascii"),
            ));
        }
        let deep_refs: Vec<(&str, &str)> = deep_members
            .iter()
            .map(|(a, s)| (a.as_str(), s.as_str()))
            .collect();
        let svc_uniref_deep = build_single_cluster_vault_from_members(
            &temp_dir.join("uniref30_2601.pvault"),
            "UR00001.1",
            &deep_refs,
        );
        let svc_sprot_deep = build_single_cluster_vault_from_members(
            &temp_dir.join("sprot_deep.pvault"),
            "SP00002.1",
            &deep_refs,
        );
        let svc_env_deep = build_single_cluster_vault_from_members(
            &temp_dir.join("colabfold_envdb.pvault"),
            "EV00001.1",
            &deep_refs,
        );
        let svc_env_singleton = build_single_cluster_vault_from_members(
            &temp_dir.join("colabfold_envdb_single.pvault"),
            "EV00002.1",
            &[("ENV_SINGLE", query_seq)],
        );
        let noise_members: Vec<(String, String)> = (0..10usize)
            .map(|i| (format!("NOISE_{i:02}"), low_id_noise.to_owned()))
            .collect();
        let noise_refs: Vec<(&str, &str)> = noise_members
            .iter()
            .map(|(a, s)| (a.as_str(), s.as_str()))
            .collect();
        let svc_low_id_deep = build_single_cluster_vault_from_members(
            &temp_dir.join("uniref30_lowid.pvault"),
            "UR00002.1",
            &noise_refs,
        );

        DepthPriorityTestFixture {
            temp_dir,
            query_seq,
            svc_sprot_singleton,
            svc_uniref_deep,
            svc_sprot_deep,
            svc_env_deep,
            svc_env_singleton,
            svc_low_id_deep,
        }
    }

    #[test]
    fn test_auto_discover_prefers_deep_cluster_over_singleton() {
        let fx = build_depth_priority_fixture("pvault_test_auto_discover_depth_priority");

        // 1. sprot singleton (100% id, 1 member) vs uniref30 deep (98% id, 50 members) -> uniref30 wins
        for targets in [
            vec![
                ("sprot2503".to_owned(), fx.svc_sprot_singleton.clone()),
                ("uniref30_2601".to_owned(), fx.svc_uniref_deep.clone()),
            ],
            vec![
                ("uniref30_2601".to_owned(), fx.svc_uniref_deep.clone()),
                ("sprot2503".to_owned(), fx.svc_sprot_singleton.clone()),
            ],
        ] {
            let group = ResolvedVaultTargets::new("all".to_owned(), targets);
            let (vname, _, cid) = group
                .resolve_construct_cluster_target(None, None, Some(fx.query_seq), None)
                .expect("deep cluster wins over singleton");
            assert_eq!(vname, "uniref30_2601");
            assert_eq!(cid.get(), 0);
        }

        // 2. Curated deep vs env deep -> curated wins regardless of target order
        for targets in [
            vec![
                ("colabfold_envdb".to_owned(), fx.svc_env_deep.clone()),
                ("uniref30_2601".to_owned(), fx.svc_uniref_deep.clone()),
            ],
            vec![
                ("uniref30_2601".to_owned(), fx.svc_uniref_deep.clone()),
                ("colabfold_envdb".to_owned(), fx.svc_env_deep.clone()),
            ],
        ] {
            let group = ResolvedVaultTargets::new("all".to_owned(), targets);
            let (vname, _, _) = group
                .resolve_construct_cluster_target(None, None, Some(fx.query_seq), None)
                .expect("curated deep beats env deep");
            assert_eq!(vname, "uniref30_2601");
        }

        // 3. Curated singleton vs env deep -> env deep rescues singleton
        let group_env_rescue = ResolvedVaultTargets::new(
            "all".to_owned(),
            vec![
                ("sprot2503".to_owned(), fx.svc_sprot_singleton.clone()),
                ("colabfold_envdb".to_owned(), fx.svc_env_deep),
            ],
        );
        let (vname_rescue, _, _) = group_env_rescue
            .resolve_construct_cluster_target(None, None, Some(fx.query_seq), None)
            .expect("env deep rescues curated singleton");
        assert_eq!(vname_rescue, "colabfold_envdb");

        // 4. Curated 100% singleton vs <30% low-identity multi-member noise -> 100% singleton wins
        let group_noise = ResolvedVaultTargets::new(
            "all".to_owned(),
            vec![
                ("sprot2503".to_owned(), fx.svc_sprot_singleton),
                ("uniref30_2601".to_owned(), fx.svc_low_id_deep),
            ],
        );
        let (vname_noise, _, _) = group_noise
            .resolve_construct_cluster_target(None, None, Some(fx.query_seq), None)
            .expect("100% singleton beats <30% noise");
        assert_eq!(vname_noise, "sprot2503");

        let _ = std::fs::remove_dir_all(&fx.temp_dir);
    }

    #[test]
    fn test_auto_discover_fallback_permutation_invariance_and_selector_conflict() {
        let fx = build_depth_priority_fixture("pvault_test_auto_discover_ties_and_conflict");

        // 1. All-singleton fallback -> curated singleton wins over env singleton
        let group_singletons = ResolvedVaultTargets::new(
            "all".to_owned(),
            vec![
                ("colabfold_envdb".to_owned(), fx.svc_env_singleton),
                ("sprot2503".to_owned(), fx.svc_sprot_singleton),
            ],
        );
        let (vname_single, _, _) = group_singletons
            .resolve_construct_cluster_target(None, None, Some(fx.query_seq), None)
            .expect("curated singleton fallback");
        assert_eq!(vname_single, "sprot2503");

        // 2. Tied deep curated vaults -> strictly permutation-invariant regardless of input order
        let group_tie_a = ResolvedVaultTargets::new(
            "all".to_owned(),
            vec![
                ("sprot2503".to_owned(), fx.svc_sprot_deep.clone()),
                ("uniref30_2601".to_owned(), fx.svc_uniref_deep.clone()),
            ],
        );
        let group_tie_b = ResolvedVaultTargets::new(
            "all".to_owned(),
            vec![
                ("uniref30_2601".to_owned(), fx.svc_uniref_deep),
                ("sprot2503".to_owned(), fx.svc_sprot_deep),
            ],
        );
        let (va, _, ca) = group_tie_a
            .resolve_construct_cluster_target(None, None, Some(fx.query_seq), None)
            .expect("tie A");
        let (vb, _, cb) = group_tie_b
            .resolve_construct_cluster_target(None, None, Some(fx.query_seq), None)
            .expect("tie B");
        assert_eq!(
            (va, ca),
            (vb, cb),
            "tied vault resolution must be permutation-invariant"
        );

        // 3. Conflicting cluster_id + family_name fails with canonical Phase 0 error
        let err_conflict = group_singletons
            .resolve_construct_cluster_target(Some(0), Some("SP00001.1"), Some(fx.query_seq), None)
            .map(|(v, _, c)| (v, c))
            .expect_err("conflicting cluster_id and family_name must fail");
        assert_eq!(
            err_conflict.to_string(),
            "Specify either cluster_id or family_name, not both"
        );

        let _ = std::fs::remove_dir_all(&fx.temp_dir);
    }

    fn build_reviewed_test_vault(
        path: &std::path::Path,
        fam_ac: &str,
        curated_sp: bool,
        preset: ProvenancePreset,
    ) -> VaultService<LocalMmapStorage> {
        let sto = format!(
            "# STOCKHOLM 1.0\n#=GF ID RefFam\n#=GF AC {fam_ac}\n#=GS P01241.1/1-25 OS Homo sapiens (OX=9606)\nP01241.1/1-25 MATGSRTSLLLAFGLLCLPWLQEGS\n//\n"
        );
        let mut writer = VaultWriter::new(TopologyMode::Monolithic).with_provenance(
            pvault_core::types::DatasetProvenance::from_preset(preset, "2025_03"),
        );
        if curated_sp {
            writer = writer.with_curated_signal_peptide_mode(
                pvault_storage::writer::CuratedSignalPeptideMode::SwissProtFtSignal,
            );
        }
        parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))
            .expect("parse ref stockholm");
        writer.finish(path).expect("finish ref vault");
        let reader = Arc::new(
            VaultReader::open(LocalMmapStorage::open(path).expect("open ref vault"))
                .expect("read ref vault"),
        );
        VaultService::new(reader)
    }

    #[test]
    fn test_catalog_reviewed_reference_wiring_order_independent() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let svc_uniref = build_reviewed_test_vault(
            &tmp.path().join("uniref30_2601.pvault"),
            "UR001.1",
            false,
            ProvenancePreset::UniRef30,
        );
        let svc_sprot_curated = build_reviewed_test_vault(
            &tmp.path().join("sprot2503.pvault"),
            "SP001.1",
            true,
            ProvenancePreset::UniProtSwissProt,
        );

        // 1. Standalone single-vault has reviewed_reference_vault == None, and multi-byte UTF-8
        //    vault names straddling byte index 5 never panic in is_reviewed_reference_vault.
        assert!(svc_uniref.reviewed_reference_vault().is_none());
        assert!(!VaultCatalog::is_reviewed_reference_vault(
            "αβγ.pvault",
            svc_uniref.reader()
        ));
        assert!(!VaultCatalog::is_reviewed_reference_vault(
            "tst_α.pvault",
            svc_uniref.reader()
        ));
        assert!(!VaultCatalog::is_reviewed_reference_vault(
            "ééé.pvault",
            svc_uniref.reader()
        ));

        // 2. Order-independent auto-wiring (sprot first vs. uniref first)
        let mut cat_a = VaultCatalog::new("sprot2503", svc_sprot_curated.clone());
        cat_a.insert_named_vault("sprot2503", svc_sprot_curated.clone());
        cat_a.insert_named_vault("uniref30_2601", svc_uniref.clone());

        let mut cat_b = VaultCatalog::new("uniref30_2601", svc_uniref.clone());
        cat_b.insert_named_vault("uniref30_2601", svc_uniref);
        cat_b.insert_named_vault("sprot2503", svc_sprot_curated.clone());

        let (_, u_a) = cat_a
            .resolve_single_named_vault("uniref30_2601")
            .expect("u_a");
        let (_, u_b) = cat_b
            .resolve_single_named_vault("uniref30_2601")
            .expect("u_b");
        let (_, s_a) = cat_a.resolve_single_named_vault("sprot2503").expect("s_a");
        let (_, s_b) = cat_b.resolve_single_named_vault("sprot2503").expect("s_b");
        assert!(Arc::ptr_eq(
            u_a.reviewed_reference_vault().expect("u_a ref"),
            svc_sprot_curated.reader()
        ));
        assert!(Arc::ptr_eq(
            u_b.reviewed_reference_vault().expect("u_b ref"),
            svc_sprot_curated.reader()
        ));
        assert!(s_a.reviewed_reference_vault().is_none());
        assert!(s_b.reviewed_reference_vault().is_none());
    }

    #[test]
    fn test_catalog_reviewed_reference_reconciliation_and_ranking() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let svc_uniref = build_reviewed_test_vault(
            &tmp.path().join("uniref30_2601.pvault"),
            "UR001.1",
            false,
            ProvenancePreset::UniRef30,
        );
        let svc_sprot_curated = build_reviewed_test_vault(
            &tmp.path().join("sprot2503.pvault"),
            "SP001.1",
            true,
            ProvenancePreset::UniProtSwissProt,
        );
        let svc_sprot_uncurated_a = build_reviewed_test_vault(
            &tmp.path().join("sprot_a.pvault"),
            "SP002.1",
            false,
            ProvenancePreset::Custom,
        );
        let svc_sprot_uncurated_b = build_reviewed_test_vault(
            &tmp.path().join("sprot_b.pvault"),
            "SP003.1",
            false,
            ProvenancePreset::Custom,
        );

        // 1. Reconciling permutation & rename safety:
        //    new("default", svc_a) -> insert("sprot_b", svc_b) -> set_default_vault_name("sprot_a")
        //    must promote svc_a and clear default_service's stale attachment to svc_b.
        let mut cat_perm = VaultCatalog::new("default", svc_sprot_uncurated_a.clone());
        cat_perm.insert_named_vault("sprot_b", svc_sprot_uncurated_b.clone());
        assert!(Arc::ptr_eq(
            cat_perm
                .resolve_targets(None)
                .expect("default target")
                .targets[0]
                .1
                .reviewed_reference_vault()
                .expect("attached to sprot_b before rename"),
            svc_sprot_uncurated_b.reader()
        ));
        cat_perm.set_default_vault_name("sprot_a");
        assert!(Arc::ptr_eq(
            cat_perm.reviewed_reference_vault().expect("winner sprot_a"),
            svc_sprot_uncurated_a.reader()
        ));
        assert!(
            cat_perm
                .default_service
                .reviewed_reference_vault()
                .is_none(),
            "promoted default sprot_a must have stale sprot_b attachment cleared"
        );
        // Renaming default away from sprot_a demotes it back to sprot_b (no phantom winner)
        cat_perm.set_default_vault_name("uniref_alias");
        assert!(Arc::ptr_eq(
            cat_perm
                .reviewed_reference_vault()
                .expect("reverted sprot_b"),
            svc_sprot_uncurated_b.reader()
        ));

        // 2. with_reviewed_reference_vault clears stale attachment on self-attach AND curated vaults
        let pre_attached = svc_sprot_uncurated_a
            .clone()
            .with_reviewed_reference_vault(Arc::clone(svc_sprot_uncurated_b.reader()));
        assert!(pre_attached.reviewed_reference_vault().is_some());
        let self_cleared =
            pre_attached.with_reviewed_reference_vault(Arc::clone(svc_sprot_uncurated_a.reader()));
        assert!(self_cleared.reviewed_reference_vault().is_none());
        let curated_cleared = svc_sprot_curated
            .clone()
            .with_reviewed_reference_vault(Arc::clone(svc_sprot_uncurated_b.reader()));
        assert!(curated_cleared.reviewed_reference_vault().is_none());

        // 3. Curated SP vault outranks uncurated sprot*, and named stem outranks unnamed pre-attached
        let svc_with_unnamed =
            svc_uniref.with_reviewed_reference_vault(Arc::clone(svc_sprot_uncurated_b.reader()));
        let mut cat_rank = VaultCatalog::new("uniref30_2601", svc_with_unnamed);
        cat_rank.insert_named_vault("sprot_z", svc_sprot_uncurated_a.clone());
        assert!(
            Arc::ptr_eq(
                cat_rank
                    .reviewed_reference_vault()
                    .expect("named sprot_z beats unnamed"),
                svc_sprot_uncurated_a.reader()
            ),
            "named catalog stem must outrank unnamed pre-attached reader"
        );
        cat_rank.insert_named_vault("z_curated", svc_sprot_curated.clone());
        assert!(
            Arc::ptr_eq(
                cat_rank
                    .reviewed_reference_vault()
                    .expect("curated beats uncurated"),
                svc_sprot_curated.reader()
            ),
            "curated VAULT_FLAG_CURATED_SIGNAL_PEPTIDE vault must outrank uncurated sprot*"
        );
    }

    #[test]
    fn vault_catalog_invalid_tokens_are_atomic_noops() {
        let dir = tempfile::tempdir().expect("tempdir");
        let svc_default = build_reviewed_test_vault(
            &dir.path().join("default_v.pvault"),
            "UR001.1",
            false,
            ProvenancePreset::UniRef30,
        );
        let svc_pfam = build_reviewed_test_vault(
            &dir.path().join("pfam_bad.pvault"),
            "PF001.1",
            false,
            ProvenancePreset::Custom,
        );
        let svc_sprot = build_reviewed_test_vault(
            &dir.path().join("sprot_bad.pvault"),
            "SP001.1",
            true,
            ProvenancePreset::UniProtSwissProt,
        );

        let mut cat = VaultCatalog::new("uniref30", svc_default);
        let orig_default = cat.default_vault_name().to_owned();
        let init_domain_vaults = cat.domain_vaults().len();
        assert!(
            svc_pfam.reader().domain_sidecar().is_some(),
            "precondition: svc_pfam carries a .pdom sidecar that would leak if insert_named_vault mutated before validation"
        );
        assert!(cat.reviewed_reference_vault().is_none());

        // Invalid vault stems must NOT partially mutate domain_vaults, reviewed_reference_vault, or named_vaults.
        cat.insert_named_vault("pfam bad/stem", svc_pfam);
        cat.insert_named_vault("sprot invalid space", svc_sprot);
        assert!(cat.named_vaults().is_empty());
        assert_eq!(cat.domain_vaults().len(), init_domain_vaults);
        assert!(cat.reviewed_reference_vault().is_none());

        // Invalid group name or invalid member vault identifier must NOT mutate vault_groups.
        cat.insert_vault_group("bad group", vec!["uniref30".to_owned()]);
        cat.insert_vault_group("valid_group", vec!["bad/member".to_owned()]);
        assert!(cat.vault_groups().is_empty());

        // Invalid default vault rename must be an atomic no-op.
        cat.set_default_vault_name("bad default/name");
        assert_eq!(cat.default_vault_name(), orig_default);
    }
}
