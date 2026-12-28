//! Canonical Single-Source `3Di` Structural Homology Query Router (`pvault_query::service::structure3d::search_3di`).

use super::super::{MetadataFilterSpec, VaultService, p3d_chain_filter};
use super::resolve::order_service_refs_for_accession;
use super::staged::{
    StagedStructureResolver, looks_like_local_structure_path, merge_chain_selectors,
};
use crate::reader::StructureVaultSearchExt;
use core::num::NonZeroU32;
use pvault_3d::pdb_ingest::{
    encode_inline_structure_query_for_chain, looks_like_staged_structure_handle,
    parse_staged_structure_ref,
};
use pvault_core::types::{P3dChainId, Residue, SeqId, State3Di};
use pvault_storage::backend::VaultStorage;
use pvault_storage::p3d::{
    AccessionDomainQuery, AfdbModelSelector, P3dChainSelector, P3dStructuralQueryInput,
    P3dStructuralSearchHitDto, has_structure_file_extension,
};
use serde::{Deserialize, Serialize};

/// Closed 1-byte execution regime of a `structural_3di` search (`size_of == 1`, `Option == 1`,
/// `INV-MCP-FID-3`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum Structural3DiEffectiveMode {
    /// True 3D structural search via `BySequenceAnd3Di` (`State3Di-v2` + 3D backbone coordinates).
    #[default]
    #[serde(rename = "structural_3di")]
    Structural3di = 1,
    /// Degraded 1D sequence fallback via `BySequenceOnly` against `.p3d` chains (no 3D query backbone).
    #[serde(rename = "sequence_1d_fallback")]
    Sequence1dFallback = 2,
}

const _: () = assert!(core::mem::size_of::<Structural3DiEffectiveMode>() == 1);
const _: () = assert!(core::mem::size_of::<Option<Structural3DiEffectiveMode>>() == 1);

impl Structural3DiEffectiveMode {
    /// Returns the canonical lowercase `snake_case` wire string.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Structural3di => "structural_3di",
            Self::Sequence1dFallback => "sequence_1d_fallback",
        }
    }
}

/// Compact query-structure anchor returned alongside [`Structural3DiSearchOutcome`] so downstream
/// `Dual` handle provenance minting (`INV-E64-STRUCTURAL-3DI-PROVENANCE-5`) reuses the exact
/// query residues, `State3Di-v2` trajectory, and State-0 `Cα` coordinates without re-decoding.
///
/// Under [`Structural3DiEffectiveMode::Sequence1dFallback`], `query_states_3di`, `query_ca_coords`,
/// and `query_p3d_chain_id` are strictly `None`.
#[derive(Clone, Debug)]
pub struct Resolved3DiQueryAnchor {
    pub query_residues: Vec<Residue>,
    pub query_label: Option<String>,
    pub query_states_3di: Option<Vec<State3Di>>,
    pub query_ca_coords: Option<Vec<[f32; 3]>>,
    pub query_p3d_chain_id: Option<P3dChainId>,
}

impl Resolved3DiQueryAnchor {
    fn from_3d_frame(
        residues: &[Residue],
        states_3di: &[State3Di],
        frame: &pvault_3d::nerf::AnchoredTorsionFrame,
        label: Option<String>,
        chain_id: Option<P3dChainId>,
    ) -> Self {
        let ca_coords = frame.reconstruct_full(residues).ok().and_then(|atoms| {
            (atoms.len() == residues.len())
                .then(|| atoms.into_iter().map(|a| a.ca).collect::<Vec<[f32; 3]>>())
        });
        let has_matching_3di = states_3di.len() == residues.len();
        Self {
            query_residues: residues.to_vec(),
            query_label: label.filter(|s| !s.trim().is_empty()),
            query_states_3di: (has_matching_3di && ca_coords.is_some())
                .then(|| states_3di.to_vec()),
            query_ca_coords: if has_matching_3di { ca_coords } else { None },
            query_p3d_chain_id: chain_id,
        }
    }

    fn from_1d_fallback(residues: &[Residue], label: Option<String>) -> Self {
        Self {
            query_residues: residues.to_vec(),
            query_label: label.filter(|s| !s.trim().is_empty()),
            query_states_3di: None,
            query_ca_coords: None,
            query_p3d_chain_id: None,
        }
    }
}

/// Canonical `structural_3di` search outcome pairing ranked hits with execution-mode provenance
/// (`INV-MCP-FID-3`, `INV-E64-STRUCTURAL-3DI-PROVENANCE-5`).
#[derive(Clone, Debug, Default)]
pub struct Structural3DiSearchOutcome {
    pub hits: Vec<P3dStructuralSearchHitDto>,
    pub effective_mode: Structural3DiEffectiveMode,
    pub fallback_reason: Option<String>,
    /// `true` iff at least one `.p3d` search dispatch (`BySequenceAnd3Di` or `BySequenceOnly`)
    /// actually executed; `false` on pre-dispatch short-circuits (empty query or empty `WHERE`
    /// candidate chain bitmap) so federated merges ignore non-dispatched groups.
    pub dispatched: bool,
    /// Optional resolved query anchor (`residues`, `State3Di-v2`, `Cα` coordinates) populated when
    /// hits are non-empty for lazy `Dual` handle provenance propagation.
    pub query_anchor: Option<Resolved3DiQueryAnchor>,
}

impl Structural3DiSearchOutcome {
    #[inline]
    #[must_use]
    pub(crate) const fn not_dispatched() -> Self {
        Self {
            hits: Vec::new(),
            effective_mode: Structural3DiEffectiveMode::Structural3di,
            fallback_reason: None,
            dispatched: false,
            query_anchor: None,
        }
    }

    #[inline]
    #[must_use]
    pub(crate) const fn structural_3di_with_anchor(
        hits: Vec<P3dStructuralSearchHitDto>,
        query_anchor: Option<Resolved3DiQueryAnchor>,
    ) -> Self {
        Self {
            hits,
            effective_mode: Structural3DiEffectiveMode::Structural3di,
            fallback_reason: None,
            dispatched: true,
            query_anchor,
        }
    }

    #[inline]
    #[must_use]
    pub(crate) fn sequence_1d_fallback_with_anchor(
        hits: Vec<P3dStructuralSearchHitDto>,
        reason: impl Into<String>,
        query_anchor: Option<Resolved3DiQueryAnchor>,
    ) -> Self {
        Self {
            hits,
            effective_mode: Structural3DiEffectiveMode::Sequence1dFallback,
            fallback_reason: Some(reason.into()),
            dispatched: true,
            query_anchor,
        }
    }
}

const FALLBACK_REASON_RAW_SEQ: &str = "Raw amino-acid sequence has no 3D backbone coordinates; ran 1D sequence fallback against .p3d chains (pass a .p3d/UniProt accession, inline .pdb/.cif, or '@s_<hex>' handle for true 3Di structural fold search)";
const FALLBACK_REASON_UNMODELED_ACCESSION: &str = "Query accession/span had no resolved 3D backbone in .p3d; ran 1D sequence fallback against .p3d chains (pass a modeled .p3d chain, inline .pdb/.cif, or '@s_<hex>' handle for true 3Di structural fold search)";

impl<S: VaultStorage> VaultService<S> {
    /// Executes structural `State3Di` homology search against the attached `.p3d` vault.
    pub fn search_3di_homologs(
        &self,
        input: P3dStructuralQueryInput<'_>,
        min_pct_id_3di: u8,
        limit: NonZeroU32,
    ) -> anyhow::Result<Vec<P3dStructuralSearchHitDto>> {
        let p3d = self.structure_vault.as_ref().ok_or_else(|| {
            anyhow::anyhow!("No orthogonal .p3d structure vault is attached to this VaultService")
        })?;
        p3d.search_3di_homologs(input, min_pct_id_3di, limit)
    }

    /// Resolves a flexible query string (inline `.pdb`/`.cif` coordinates, `.p3d` chain selector,
    /// `.pvault` accession, or raw 1D amino acid sequence) and executes structural `State3Di`
    /// homology search against the attached `.p3d` vault (`RM-45`, `INV-INLINE-3DI-QUERY-ENCODE`).
    pub fn search_3di_by_query_str(
        &self,
        query: &str,
        min_pct_id_3di: u8,
        limit: NonZeroU32,
    ) -> anyhow::Result<Vec<P3dStructuralSearchHitDto>> {
        let params =
            crate::reader::Structural3DiSearchParams::from_min_3di_and_limit(min_pct_id_3di, limit);
        self.search_3di_with_params(query, &params, &MetadataFilterSpec::default())
    }

    /// Executes structural `State3Di` homology search with full [`crate::reader::Structural3DiSearchParams`]
    /// and a 67-field chain-space [`MetadataFilterSpec`] (`INV-3DI-CHAIN-FILTER-PARITY-1`).
    pub fn search_3di_with_params(
        &self,
        query: &str,
        params: &crate::reader::Structural3DiSearchParams,
        filter: &MetadataFilterSpec,
    ) -> anyhow::Result<Vec<P3dStructuralSearchHitDto>> {
        self.search_3di_with_options(query, params, filter, Structural3DiQueryOptions::default())
    }

    /// Executes structural `State3Di` homology search with explicit chain selection (`query_chain`)
    /// and optional tenant-scoped [`StagedStructureResolver`] (`@s_<16-hex>[#<chain>]`).
    pub fn search_3di_with_options(
        &self,
        query: &str,
        params: &crate::reader::Structural3DiSearchParams,
        filter: &MetadataFilterSpec,
        options: Structural3DiQueryOptions<'_>,
    ) -> anyhow::Result<Vec<P3dStructuralSearchHitDto>> {
        let p3d = self.structure_vault.as_ref().ok_or_else(|| {
            anyhow::anyhow!("No orthogonal .p3d structure vault is attached to this VaultService")
        })?;
        execute_3di_search_with_services_and_options(
            p3d,
            Structural3DiQueryServices {
                filter_services: &[self],
                query_resolution_services: &[self],
            },
            query,
            params,
            filter,
            options,
        )
    }
}

/// Optional per-request chain selector and tenant-scoped staged-structure resolver for
/// [`execute_3di_search_with_services_and_options`].
#[derive(Copy, Clone, Default)]
pub struct Structural3DiQueryOptions<'a> {
    pub query_chain: Option<&'a str>,
    pub staged_resolver: Option<&'a dyn StagedStructureResolver>,
}

/// Strictly separated `filter_services` vs. `query_resolution_services` slices for
/// [`execute_3di_search_with_services`] (`INV-3DI-QUERY-CERTIFIED-FIRST-1`).
pub struct Structural3DiQueryServices<'a, S: VaultStorage> {
    /// Target vault service(s) explicitly requested by the caller; ONLY these services evaluate
    /// vault-local relational predicates (`seq_id`, `cluster_id`, `family_id`, `tier`, `@handle`).
    pub filter_services: &'a [&'a VaultService<S>],
    /// All registered sibling services sharing the same `Arc<StructureVaultReader>`, used solely
    /// for query accession/selector resolution and `dedup_by_protein` canonical stem lookup.
    pub query_resolution_services: &'a [&'a VaultService<S>],
}

impl<S: VaultStorage> Copy for Structural3DiQueryServices<'_, S> {}

impl<S: VaultStorage> Clone for Structural3DiQueryServices<'_, S> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

#[derive(Copy, Clone)]
enum ExplicitChain3DiKind<'a> {
    ChainId(P3dChainId),
    AfdbModel(AfdbModelSelector<'a>),
    ExperimentalPdbChain(&'a str),
}

#[derive(Copy, Clone)]
enum Query3DiClassification<'a> {
    StagedHandle(&'a str),
    InlineStructureText(&'a str),
    LocalStructurePath(&'a str),
    ExplicitP3dChainSelector(ExplicitChain3DiKind<'a>),
    ProteinOrDomainAccession(&'a str),
    RawSequenceOrFasta(&'a str),
}

fn classify_3di_query_string<'a, S: VaultStorage>(
    p3d: &pvault_storage::p3d::StructureVaultReader<S>,
    trimmed: &'a str,
) -> Query3DiClassification<'a> {
    if looks_like_staged_structure_handle(trimmed) {
        return Query3DiClassification::StagedHandle(trimmed);
    }
    if pvault_3d::pdb_ingest::looks_like_inline_structure_text(trimmed) {
        return Query3DiClassification::InlineStructureText(trimmed);
    }
    if trimmed.starts_with('>') || trimmed.contains('\n') {
        return Query3DiClassification::RawSequenceOrFasta(trimmed);
    }
    if looks_like_local_structure_path(trimmed) {
        return Query3DiClassification::LocalStructurePath(trimmed);
    }
    if let Some(P3dChainSelector::ByChainId(cid)) = P3dChainSelector::parse(trimmed) {
        return Query3DiClassification::ExplicitP3dChainSelector(ExplicitChain3DiKind::ChainId(
            cid,
        ));
    }
    if let Some(af) = AfdbModelSelector::parse(trimmed) {
        return Query3DiClassification::ExplicitP3dChainSelector(ExplicitChain3DiKind::AfdbModel(
            af,
        ));
    }
    if trimmed.len() <= 128 {
        let before_slash = match trimmed.rsplit_once('/') {
            Some((prefix, range_str))
                if !prefix.contains('/')
                    && range_str.split_once('-').is_some_and(|(s, e)| {
                        s.parse::<u16>().is_ok_and(|v| v > 0)
                            && e.parse::<u16>().is_ok_and(|v| v > 0)
                    }) =>
            {
                prefix
            }
            _ => trimmed,
        };
        if !before_slash.contains('/') && p3d.has_experimental_primary_accession(before_slash) {
            return Query3DiClassification::ExplicitP3dChainSelector(
                ExplicitChain3DiKind::ExperimentalPdbChain(trimmed),
            );
        }
        return Query3DiClassification::ProteinOrDomainAccession(trimmed);
    }
    Query3DiClassification::RawSequenceOrFasta(trimmed)
}

/// Canonical single-source `3Di` structural homology query router shared across `VaultService`,
/// `VaultGroup` / federated search, CLI, MCP, and `/api/v1/search?mode=3di`
/// (`INV-3DI-QUERY-CERTIFIED-FIRST-1`, `INV-3DI-QUERY-NO-SILENT-ID-FALLBACK-2`).
pub fn execute_3di_search_with_services<S: VaultStorage>(
    p3d: &std::sync::Arc<
        pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
    >,
    services: Structural3DiQueryServices<'_, S>,
    query: &str,
    params: &crate::reader::Structural3DiSearchParams,
    filter: &MetadataFilterSpec,
) -> anyhow::Result<Vec<P3dStructuralSearchHitDto>> {
    execute_3di_search_with_services_and_options(
        p3d,
        services,
        query,
        params,
        filter,
        Structural3DiQueryOptions::default(),
    )
}

/// Extended canonical `3Di` structural homology query router supporting explicit chain selection
/// (`query_chain`) and tenant-scoped `@s_<16-hex>[#<chain>]` staged structure handles.
pub fn execute_3di_search_with_services_and_options<S: VaultStorage>(
    p3d: &std::sync::Arc<
        pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
    >,
    services: Structural3DiQueryServices<'_, S>,
    query: &str,
    params: &crate::reader::Structural3DiSearchParams,
    filter: &MetadataFilterSpec,
    options: Structural3DiQueryOptions<'_>,
) -> anyhow::Result<Vec<P3dStructuralSearchHitDto>> {
    execute_3di_search_outcome_with_services_and_options(
        p3d, services, query, params, filter, options,
    )
    .map(|o| o.hits)
}

/// Canonical `3Di` structural homology query router returning full [`Structural3DiSearchOutcome`]
/// with explicit `effective_mode` / `fallback_reason` provenance (`INV-MCP-FID-3`).
pub fn execute_3di_search_outcome_with_services_and_options<S: VaultStorage>(
    p3d: &std::sync::Arc<
        pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
    >,
    services: Structural3DiQueryServices<'_, S>,
    query: &str,
    params: &crate::reader::Structural3DiSearchParams,
    filter: &MetadataFilterSpec,
    options: Structural3DiQueryOptions<'_>,
) -> anyhow::Result<Structural3DiSearchOutcome> {
    params.validate()?;
    let trimmed = query.trim();
    if trimmed.is_empty() {
        return Ok(Structural3DiSearchOutcome::not_dispatched());
    }
    let candidate_chains_opt = if filter.expr.is_all() {
        None
    } else {
        let bm = p3d_chain_filter::eval_p3d_chain_filter_expr(
            p3d,
            services.filter_services,
            &filter.expr,
        )?;
        if bm.is_empty() {
            return Ok(Structural3DiSearchOutcome::not_dispatched());
        }
        Some(bm)
    };
    let ordered_resolution_services =
        order_service_refs_for_accession(services.query_resolution_services, trimmed);
    let stem_resolver = |cid: P3dChainId| -> Option<String> {
        p3d_chain_filter::resolve_joined_accession_for_chain(&ordered_resolution_services, cid)
    };
    let filter_ctx = crate::reader::P3dSearchFilterCtx {
        source_filter: pvault_storage::p3d::P3dSourceFilter::AllSources,
        candidate_chains: candidate_chains_opt.as_ref(),
        p3djoin_stem_resolver: params.dedup_by_protein.then_some(&stem_resolver),
    };
    dispatch_classified_3di_query(
        p3d,
        &ordered_resolution_services,
        trimmed,
        params,
        filter_ctx,
        options,
    )
}

fn dispatch_classified_3di_query<S: VaultStorage>(
    p3d: &pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
    ordered_resolution_services: &[&VaultService<S>],
    trimmed: &str,
    params: &crate::reader::Structural3DiSearchParams,
    filter_ctx: crate::reader::P3dSearchFilterCtx<'_>,
    options: Structural3DiQueryOptions<'_>,
) -> anyhow::Result<Structural3DiSearchOutcome> {
    match classify_3di_query_string(p3d, trimmed) {
        Query3DiClassification::StagedHandle(raw_handle) => {
            let parsed_ref = parse_staged_structure_ref(raw_handle)?;
            let effective_chain = merge_chain_selectors(options.query_chain, parsed_ref.chain)?;
            let resolver = options.staged_resolver.ok_or_else(|| {
                anyhow::anyhow!(
                    "Staged structure handle '{}' cannot be resolved because no StagedStructureResolver is attached in this execution mode",
                    parsed_ref.handle
                )
            })?;
            let bundle = resolver.resolve_staged_structure(parsed_ref.handle)?;
            let chain = bundle.select_chain(effective_chain)?;
            let active_res = chain.precomputed_3d.active_3d_residues();
            let hits = p3d.search_3di_homologs_with_params(
                P3dStructuralQueryInput::BySequenceAnd3Di {
                    residues: active_res,
                    states_3di: &chain.states_3di,
                    query_frame: Some(&chain.precomputed_3d.resolved_3d.ensemble.state0),
                },
                params,
                filter_ctx,
            )?;
            let anchor = (!hits.is_empty()).then(|| {
                Resolved3DiQueryAnchor::from_3d_frame(
                    active_res,
                    &chain.states_3di,
                    &chain.precomputed_3d.resolved_3d.ensemble.state0,
                    Some(parsed_ref.handle.to_owned()),
                    None,
                )
            });
            Ok(Structural3DiSearchOutcome::structural_3di_with_anchor(
                hits, anchor,
            ))
        }
        Query3DiClassification::InlineStructureText(inline_text) => {
            let clean_chain = merge_chain_selectors(options.query_chain, None)?;
            let inline = encode_inline_structure_query_for_chain(inline_text, clean_chain)?;
            let hits = p3d.search_3di_homologs_with_params(
                P3dStructuralQueryInput::BySequenceAnd3Di {
                    residues: &inline.residues,
                    states_3di: &inline.states_3di,
                    query_frame: Some(&inline.frame),
                },
                params,
                filter_ctx,
            )?;
            let anchor = (!hits.is_empty()).then(|| {
                Resolved3DiQueryAnchor::from_3d_frame(
                    &inline.residues,
                    &inline.states_3di,
                    &inline.frame,
                    Some("inline_structure".to_owned()),
                    None,
                )
            });
            Ok(Structural3DiSearchOutcome::structural_3di_with_anchor(
                hits, anchor,
            ))
        }
        Query3DiClassification::LocalStructurePath(raw_path) => {
            anyhow::bail!(
                "Local structure file path '{raw_path}' rejected because server-side file path loading is disabled; pass inline .pdb/.cif coordinate text, stage the file via POST /api/v1/structures/stage -> '@s_<16-hex>', or pass a .p3d archive accession (e.g. '1QYS_A')"
            )
        }
        Query3DiClassification::ExplicitP3dChainSelector(kind) => execute_explicit_chain_3di_query(
            p3d,
            ordered_resolution_services,
            trimmed,
            kind,
            params,
            filter_ctx,
        ),
        Query3DiClassification::ProteinOrDomainAccession(acc_query) => {
            execute_accession_or_fallback_3di_query(
                p3d,
                ordered_resolution_services,
                acc_query,
                params,
                filter_ctx,
            )
        }
        Query3DiClassification::RawSequenceOrFasta(raw_seq) => {
            execute_raw_sequence_or_fasta_3di_query(p3d, raw_seq, params, filter_ctx)
        }
    }
}

fn run_3di_search_for_resolved_chain(
    p3d: &pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
    resolved: &pvault_storage::p3d::ResolvedP3dChain,
    fallback_label: Option<&str>,
    params: &crate::reader::Structural3DiSearchParams,
    filter_ctx: crate::reader::P3dSearchFilterCtx<'_>,
) -> anyhow::Result<Structural3DiSearchOutcome> {
    let hits = p3d.search_3di_homologs_with_params(
        P3dStructuralQueryInput::BySequenceAnd3Di {
            residues: &resolved.residues,
            states_3di: &resolved.states_3di,
            query_frame: Some(&resolved.ensemble.state0),
        },
        params,
        filter_ctx,
    )?;
    let anchor = (!hits.is_empty()).then(|| {
        let label = (!resolved.accession.is_empty())
            .then(|| resolved.accession.clone())
            .or_else(|| fallback_label.map(str::to_owned));
        Resolved3DiQueryAnchor::from_3d_frame(
            &resolved.residues,
            &resolved.states_3di,
            &resolved.ensemble.state0,
            label,
            Some(resolved.chain_id),
        )
    });
    Ok(Structural3DiSearchOutcome::structural_3di_with_anchor(
        hits, anchor,
    ))
}

fn execute_explicit_chain_3di_query<S: VaultStorage>(
    p3d: &pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
    ordered_resolution_services: &[&VaultService<S>],
    trimmed: &str,
    kind: ExplicitChain3DiKind<'_>,
    params: &crate::reader::Structural3DiSearchParams,
    filter_ctx: crate::reader::P3dSearchFilterCtx<'_>,
) -> anyhow::Result<Structural3DiSearchOutcome> {
    match kind {
        ExplicitChain3DiKind::ChainId(cid) => {
            let resolved =
                p3d.resolve_and_load_chain_by_p3d_selector(P3dChainSelector::ByChainId(cid))?;
            run_3di_search_for_resolved_chain(p3d, &resolved, None, params, filter_ctx)
        }
        ExplicitChain3DiKind::ExperimentalPdbChain(raw_sel) => {
            let resolved =
                p3d.resolve_and_load_chain_by_p3d_selector(P3dChainSelector::ByAccession(raw_sel))?;
            run_3di_search_for_resolved_chain(p3d, &resolved, Some(raw_sel), params, filter_ctx)
        }
        ExplicitChain3DiKind::AfdbModel(af) => {
            if let Ok(resolved) =
                p3d.resolve_and_load_chain_by_p3d_selector(P3dChainSelector::ByAccession(trimmed))
            {
                return run_3di_search_for_resolved_chain(
                    p3d,
                    &resolved,
                    Some(trimmed),
                    params,
                    filter_ctx,
                );
            }
            if p3d.has_non_experimental_afdb_chain_for_ac(af.ac) {
                anyhow::bail!(
                    "AlphaFold selector '{trimmed}' did not match any modeled fragment or canonical span for '{}' in .p3d",
                    af.ac
                );
            }
            for &svc in ordered_resolution_services {
                if let Some(seq_id) = svc.lookup_first_masked_pvault_seq(af.ac, false) {
                    let full_res = svc.reader.decode_sequence(seq_id)?;
                    let slice = slice_1d_residues_for_afdb_range(&full_res, af, trimmed)?;
                    let hits = p3d.search_3di_homologs_with_params(
                        P3dStructuralQueryInput::BySequenceOnly { residues: slice },
                        params,
                        filter_ctx,
                    )?;
                    let anchor = (!hits.is_empty()).then(|| {
                        Resolved3DiQueryAnchor::from_1d_fallback(slice, Some(trimmed.to_owned()))
                    });
                    return Ok(
                        Structural3DiSearchOutcome::sequence_1d_fallback_with_anchor(
                            hits,
                            FALLBACK_REASON_UNMODELED_ACCESSION,
                            anchor,
                        ),
                    );
                }
            }
            anyhow::bail!(
                "AlphaFold selector '{trimmed}' did not match any .p3d chain or .pvault sequence"
            )
        }
    }
}

fn slice_1d_residues_for_afdb_range<'a>(
    full_res: &'a [Residue],
    af: AfdbModelSelector<'_>,
    trimmed: &str,
) -> anyhow::Result<&'a [Residue]> {
    const AFDB_FRAGMENT_WINDOW_AA: usize = 1400;
    const AFDB_FRAGMENT_STRIDE_AA: usize = 200;

    if full_res.is_empty() {
        anyhow::bail!("Empty sequence for AlphaFold selector '{trimmed}'");
    }
    let (frag_start_0, frag_end_0) = if af.fragment_num == 1 {
        (0usize, full_res.len().min(AFDB_FRAGMENT_WINDOW_AA))
    } else {
        let prev_end = AFDB_FRAGMENT_STRIDE_AA
            .saturating_mul(usize::from(af.fragment_num - 2))
            .saturating_add(AFDB_FRAGMENT_WINDOW_AA);
        if full_res.len() <= AFDB_FRAGMENT_WINDOW_AA || prev_end >= full_res.len() {
            anyhow::bail!(
                "AlphaFold fragment F{} in '{trimmed}' does not exist for sequence length {}",
                af.fragment_num,
                full_res.len()
            );
        }
        let start_0 = AFDB_FRAGMENT_STRIDE_AA.saturating_mul(usize::from(af.fragment_num - 1));
        (
            start_0,
            full_res
                .len()
                .min(start_0.saturating_add(AFDB_FRAGMENT_WINDOW_AA)),
        )
    };
    let Some((s1, e1)) = af.domain_range_1based else {
        return Ok(&full_res[frag_start_0..frag_end_0]);
    };
    let s0 = usize::from(s1.get() - 1);
    let e0 = usize::from(e1.get());
    if s0 < frag_start_0 || e0 > frag_end_0 {
        anyhow::bail!(
            "Domain range {}-{} on '{trimmed}' lies outside AlphaFold fragment F{} bounds ({}..={})",
            s1.get(),
            e1.get(),
            af.fragment_num,
            frag_start_0 + 1,
            frag_end_0
        );
    }
    Ok(&full_res[s0..e0])
}

fn try_run_joined_3di_for_seq<S: VaultStorage>(
    p3d: &pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
    svc: &VaultService<S>,
    seq_id: SeqId,
    residues: &[Residue],
    params: &crate::reader::Structural3DiSearchParams,
    filter_ctx: crate::reader::P3dSearchFilterCtx<'_>,
) -> anyhow::Result<Option<Structural3DiSearchOutcome>> {
    let Ok(resolved_3d) = svc.resolve_sequence_ensemble_3d(seq_id, residues) else {
        return Ok(None);
    };
    let Some(states_3di) = resolved_3d.states_3di else {
        return Ok(None);
    };
    let active_residues = if resolved_3d.chain_residues.len() == states_3di.len() {
        &resolved_3d.chain_residues
    } else {
        residues
    };
    let hits = p3d.search_3di_homologs_with_params(
        P3dStructuralQueryInput::BySequenceAnd3Di {
            residues: active_residues,
            states_3di: &states_3di,
            query_frame: Some(&resolved_3d.ensemble.state0),
        },
        params,
        filter_ctx,
    )?;
    let anchor = (!hits.is_empty()).then(|| {
        let label = resolved_3d
            .primary_accession
            .clone()
            .or_else(|| svc.reader.metadata().get_accession(seq_id).ok());
        Resolved3DiQueryAnchor::from_3d_frame(
            active_residues,
            &states_3di,
            &resolved_3d.ensemble.state0,
            label,
            svc.resolve_p3d_chain_for_seq(seq_id).map(|e| e.chain_id),
        )
    });
    Ok(Some(
        Structural3DiSearchOutcome::structural_3di_with_anchor(hits, anchor),
    ))
}

fn execute_accession_or_fallback_3di_query<S: VaultStorage>(
    p3d: &pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
    ordered_resolution_services: &[&VaultService<S>],
    trimmed: &str,
    params: &crate::reader::Structural3DiSearchParams,
    filter_ctx: crate::reader::P3dSearchFilterCtx<'_>,
) -> anyhow::Result<Structural3DiSearchOutcome> {
    // Tier 3a: Certified non-ranged/matched `.pvault` + `P3DJOIN2` v8 ensemble
    let mut cached_1d_hit: Option<(&VaultService<S>, SeqId)> = None;
    for &svc in ordered_resolution_services {
        if let Some(seq_id) = svc.lookup_first_masked_pvault_seq(trimmed, false) {
            if cached_1d_hit.is_none() {
                cached_1d_hit = Some((svc, seq_id));
            }
            let residues = svc.reader.decode_sequence(seq_id)?;
            if let Some(outcome) =
                try_run_joined_3di_for_seq(p3d, svc, seq_id, &residues, params, filter_ctx)?
            {
                return Ok(outcome);
            }
        }
    }

    // Tier 3b: Homology-gated `.p3d` accession resolution
    if let Some(sel) = P3dChainSelector::parse(trimmed)
        && let Ok(resolved) = p3d.resolve_and_load_chain_by_p3d_selector(sel)
    {
        return run_3di_search_for_resolved_chain(
            p3d,
            &resolved,
            Some(trimmed),
            params,
            filter_ctx,
        );
    }

    // Tier 3c: `.pvault` fallback (`allow_ranged_on_unranged_query = true` or `BySequenceOnly`)
    if let Some((svc, seq_id)) = cached_1d_hit {
        let residues = svc.reader.decode_sequence(seq_id)?;
        let hits = p3d.search_3di_homologs_with_params(
            P3dStructuralQueryInput::BySequenceOnly {
                residues: &residues,
            },
            params,
            filter_ctx,
        )?;
        let anchor = (!hits.is_empty())
            .then(|| Resolved3DiQueryAnchor::from_1d_fallback(&residues, Some(trimmed.to_owned())));
        return Ok(
            Structural3DiSearchOutcome::sequence_1d_fallback_with_anchor(
                hits,
                FALLBACK_REASON_UNMODELED_ACCESSION,
                anchor,
            ),
        );
    }
    for &svc in ordered_resolution_services {
        if let Some(seq_id) = svc.lookup_first_masked_pvault_seq(trimmed, true) {
            let residues = svc.reader.decode_sequence(seq_id)?;
            if let Some(outcome) =
                try_run_joined_3di_for_seq(p3d, svc, seq_id, &residues, params, filter_ctx)?
            {
                return Ok(outcome);
            }
            let hits = p3d.search_3di_homologs_with_params(
                P3dStructuralQueryInput::BySequenceOnly {
                    residues: &residues,
                },
                params,
                filter_ctx,
            )?;
            let anchor = (!hits.is_empty()).then(|| {
                Resolved3DiQueryAnchor::from_1d_fallback(&residues, Some(trimmed.to_owned()))
            });
            return Ok(
                Structural3DiSearchOutcome::sequence_1d_fallback_with_anchor(
                    hits,
                    FALLBACK_REASON_UNMODELED_ACCESSION,
                    anchor,
                ),
            );
        }
    }
    if let Some((hits, slice)) = try_tier3c_ranged_full_length_1d_slice(
        p3d,
        ordered_resolution_services,
        trimmed,
        params,
        filter_ctx,
    )? {
        let anchor = (!hits.is_empty())
            .then(|| Resolved3DiQueryAnchor::from_1d_fallback(&slice, Some(trimmed.to_owned())));
        return Ok(
            Structural3DiSearchOutcome::sequence_1d_fallback_with_anchor(
                hits,
                FALLBACK_REASON_UNMODELED_ACCESSION,
                anchor,
            ),
        );
    }

    execute_raw_sequence_or_fasta_3di_query(p3d, trimmed, params, filter_ctx)
}

fn try_tier3c_ranged_full_length_1d_slice<S: VaultStorage>(
    p3d: &pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
    ordered_resolution_services: &[&VaultService<S>],
    trimmed: &str,
    params: &crate::reader::Structural3DiSearchParams,
    filter_ctx: crate::reader::P3dSearchFilterCtx<'_>,
) -> anyhow::Result<Option<(Vec<P3dStructuralSearchHitDto>, Vec<Residue>)>> {
    let parsed = AccessionDomainQuery::parse(trimmed);
    let Some((s1, e1)) = parsed.domain_range_1based else {
        return Ok(None);
    };
    if parsed.stem_without_range.is_empty() {
        return Ok(None);
    }
    if p3d
        .resolve_primary_chain_id_for_selector(parsed.stem_without_range)
        .is_some()
    {
        anyhow::bail!(
            "Domain range {}-{} on '{trimmed}' lies outside the modeled canonical span in .p3d",
            s1.get(),
            e1.get()
        );
    }
    let s0 = usize::from(s1.get() - 1);
    let e0 = usize::from(e1.get());
    for &svc in ordered_resolution_services {
        if svc.reader.entity_kind() != pvault_core::types::VaultEntityKind::FullLengthProtein {
            continue;
        }
        if let Some(seq_id) = svc.lookup_first_masked_pvault_seq(parsed.stem_without_range, false) {
            let full_res = svc.reader.decode_sequence(seq_id)?;
            let slice = full_res.get(s0..e0).ok_or_else(|| {
                anyhow::anyhow!(
                    "Domain range {}-{} on '{trimmed}' exceeds sequence length {}",
                    s1.get(),
                    e1.get(),
                    full_res.len()
                )
            })?;
            let hits = p3d.search_3di_homologs_with_params(
                P3dStructuralQueryInput::BySequenceOnly { residues: slice },
                params,
                filter_ctx,
            )?;
            return Ok(Some((hits, slice.to_vec())));
        }
    }
    Ok(None)
}

fn execute_raw_sequence_or_fasta_3di_query(
    p3d: &pvault_storage::p3d::StructureVaultReader<pvault_storage::p3d::LocalP3dMmapStorage>,
    trimmed: &str,
    params: &crate::reader::Structural3DiSearchParams,
    filter_ctx: crate::reader::P3dSearchFilterCtx<'_>,
) -> anyhow::Result<Structural3DiSearchOutcome> {
    if !trimmed.starts_with('>')
        && !trimmed.contains('\n')
        && (trimmed.contains('/')
            || trimmed.contains('\\')
            || has_structure_file_extension(trimmed))
    {
        anyhow::bail!(
            "Query '{trimmed}' did not match any .p3d chain or .pvault accession (server-side file path loading is disabled; pass inline PDB/mmCIF coordinates or read the file on the client)"
        );
    }

    if !trimmed.starts_with('>') {
        if let Some(bad_byte) = trimmed
            .bytes()
            .find(|&b| !b.is_ascii_whitespace() && Residue::from_ascii(b).is_none())
        {
            anyhow::bail!(
                "Query '{trimmed}' did not match any .p3d chain or .pvault accession and contains invalid headerless sequence character '{}'",
                char::from(bad_byte)
            );
        }
        let residues: Vec<Residue> = trimmed.bytes().filter_map(Residue::from_ascii).collect();
        if residues.is_empty() {
            anyhow::bail!(
                "Query '{trimmed}' did not match any .p3d chain or .pvault accession and contained no valid amino acid residues"
            );
        }
        let hits = p3d.search_3di_homologs_with_params(
            P3dStructuralQueryInput::BySequenceOnly {
                residues: &residues,
            },
            params,
            filter_ctx,
        )?;
        let anchor =
            (!hits.is_empty()).then(|| Resolved3DiQueryAnchor::from_1d_fallback(&residues, None));
        return Ok(
            Structural3DiSearchOutcome::sequence_1d_fallback_with_anchor(
                hits,
                FALLBACK_REASON_RAW_SEQ,
                anchor,
            ),
        );
    }

    let mut residues = Vec::new();
    let mut fasta_label: Option<String> = None;
    for line in trimmed.lines() {
        let lt = line.trim_start();
        if let Some(hdr) = lt.strip_prefix('>') {
            if fasta_label.is_none() {
                fasta_label = hdr
                    .split_whitespace()
                    .next()
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned);
            }
        } else {
            residues.extend(line.bytes().filter_map(Residue::from_ascii));
        }
    }
    if residues.is_empty() {
        anyhow::bail!(
            "Query '{trimmed}' did not match any .p3d chain or .pvault accession and contained no valid amino acid residues"
        );
    }
    let hits = p3d.search_3di_homologs_with_params(
        P3dStructuralQueryInput::BySequenceOnly {
            residues: &residues,
        },
        params,
        filter_ctx,
    )?;
    let anchor = (!hits.is_empty())
        .then(|| Resolved3DiQueryAnchor::from_1d_fallback(&residues, fasta_label));
    Ok(
        Structural3DiSearchOutcome::sequence_1d_fallback_with_anchor(
            hits,
            FALLBACK_REASON_RAW_SEQ,
            anchor,
        ),
    )
}
