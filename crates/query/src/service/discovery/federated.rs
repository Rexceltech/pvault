//! Federated Cross-Vault Discovery, Motif Scanning, Homology Search & 3Di Search
//! (`pvault_query::service::discovery::federated`).

use crate::prosite::PrositePattern;
use crate::reader::{HomologSearchParams, LookupQuery, PrositeScanMode, ProteinDomainArchitecture};
use crate::service::{
    FederatedDedupMode, HomologClusterHitDto, HomologSearchDto, LookupEnrichment,
    MetadataFilterSpec, PrositeSearchDto, SequenceLookupRecordDto, VaultService,
};
use pvault_core::search::{
    HomologSearchPassMode, KarlinAltschulParams, Structural3DiRankKey,
    compute_e_value_from_bit_score,
};
use pvault_core::types::{ConstructPos1, ConstructSpan1, TaxId};
use pvault_storage::backend::VaultStorage;
use pvault_storage::format::CentroidSearchSpace;
use pvault_storage::p3d::{LocalP3dMmapStorage, P3dStructuralSearchHitDto, StructureVaultReader};
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::num::NonZeroU32;
use std::sync::Arc;

/// Compact per-accession `(len, query_span)` set optimizing the single-entry case inline
/// without heap allocation while supporting arbitrary multi-length or disjoint-repeat collisions.
#[derive(Clone, Debug)]
enum SeenLengths {
    Single { len: u16, span: ConstructSpan1 },
    Multiple(Vec<(u16, ConstructSpan1)>),
}

#[inline]
const fn construct_spans_overlap_for_dedup(a: ConstructSpan1, b: ConstructSpan1) -> bool {
    a.overlaps_min_residues(b, 11) || a.overlaps_shorter_pct(b, 20)
}

/// Borrow-first cross-vault `(accession, seq_len)` deduplication set (`INV-VAULT-GROUP-ZERO-ALLOC-DEDUP-4`).
///
/// Probes `HashMap<Box<str>, SeenLengths>` by borrowed `&str` (`Borrow<str>`) before allocating
/// an owned `Box<str>` key, ensuring rejected duplicate records perform zero heap allocations.
#[derive(Default, Debug)]
pub struct CrossVaultDedupSet {
    by_key: HashMap<Box<str>, SeenLengths>,
}

impl CrossVaultDedupSet {
    /// Creates an empty deduplication set.
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a deduplication set with preallocated capacity.
    #[inline]
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            by_key: HashMap::with_capacity(capacity),
        }
    }

    /// Returns `true` if `(key, len)` was not previously present and records it;
    /// returns `false` without allocating a `String`/`Box<str>` when `(key, len)` is a duplicate.
    #[inline]
    pub fn insert(&mut self, key: &str, len: u16) -> bool {
        self.insert_with_span(key, len, ConstructSpan1::singleton(ConstructPos1::ONE))
    }

    /// Span-aware cross-vault deduplication: treats `(key, len)` as a duplicate iff a prior hit
    /// with identical `(key, len)` overlaps `span_1based` (`> 10 aa` or `>= 20%` of shorter span),
    /// preserving disjoint tandem-repeat occurrences across or within vaults.
    #[inline]
    pub fn insert_with_span(&mut self, key: &str, len: u16, span_1based: ConstructSpan1) -> bool {
        if let Some(seen) = self.by_key.get_mut(key) {
            match seen {
                SeenLengths::Single {
                    len: existing_len,
                    span: existing_span,
                } => {
                    if *existing_len == len
                        && construct_spans_overlap_for_dedup(*existing_span, span_1based)
                    {
                        return false;
                    }
                    *seen = SeenLengths::Multiple(vec![
                        (*existing_len, *existing_span),
                        (len, span_1based),
                    ]);
                    return true;
                }
                SeenLengths::Multiple(list) => {
                    if list.iter().any(|&(el, es)| {
                        el == len && construct_spans_overlap_for_dedup(es, span_1based)
                    }) {
                        return false;
                    }
                    list.push((len, span_1based));
                    return true;
                }
            }
        }
        self.by_key.insert(
            key.into(),
            SeenLengths::Single {
                len,
                span: span_1based,
            },
        );
        true
    }
}

/// Federated sequence lookup across multiple named `.pvault` services (`rayon` parallel fan-out).
///
/// - Rejects vault-local `LookupQuery::BySeqId` when `services.len() > 1`.
/// - Tags every `.pvault` hit with `vault: Some(vault_name)`.
/// - Deduplicates `.p3d` fallback probes via `Arc::ptr_eq` (`INV-P3D-DEDUP`) and only falls back
///   to synthetic `.p3d`-only chain records (`vault: None`) when zero `.pvault` records matched.
pub fn federated_lookup<S: VaultStorage, N: AsRef<str> + Sync>(
    services: &[(N, VaultService<S>)],
    query: LookupQuery<'_>,
    dedup_mode: FederatedDedupMode,
    enrichment: LookupEnrichment,
) -> anyhow::Result<Vec<SequenceLookupRecordDto>> {
    if services.is_empty() {
        return Ok(Vec::new());
    }
    if services.len() == 1 {
        let (vname, svc) = &services[0];
        return svc.lookup_with_vault_tag(query, Some(vname.as_ref()), enrichment);
    }
    if matches!(query, LookupQuery::BySeqId(_)) {
        anyhow::bail!(
            "Vault-local `seq_id` lookup requires a single concrete `.pvault` target (cannot fan out across {} vaults)",
            services.len()
        );
    }

    let limit_cap: usize = match query {
        LookupQuery::ExactAccession(_) => 16,
        LookupQuery::AccessionPrefix { limit, .. }
        | LookupQuery::AccessionStem { limit, .. }
        | LookupQuery::BySequenceHash { limit, .. } => (limit.get() as usize).min(256),
        LookupQuery::BySeqId(_) => 1,
    };

    let per_vault: Vec<Vec<SequenceLookupRecordDto>> = services
        .par_iter()
        .map(|(vname, svc)| svc.lookup_pvault_only(query, Some(vname.as_ref()), enrichment))
        .collect::<anyhow::Result<Vec<_>>>()?;

    let mut merged = Vec::new();
    let mut seen = CrossVaultDedupSet::with_capacity(limit_cap);
    for batch in per_vault {
        for rec in batch {
            if dedup_mode == FederatedDedupMode::DeduplicateByAccessionAndLength
                && !seen.insert(&rec.accession, rec.seq_len)
            {
                continue;
            }
            merged.push(rec);
            if merged.len() >= limit_cap {
                return Ok(merged);
            }
        }
    }

    if !merged.is_empty() || VaultService::<S>::is_strict_isoform_exact_query(query) {
        return Ok(merged);
    }

    Ok(fallback_p3d_lookup(
        services, query, dedup_mode, enrichment, limit_cap, &mut seen,
    ))
}

/// Computes aggregated per-`DomainSlice`-vault omission metadata across a federated vault group
/// for `LookupQuery::ExactAccession(acc)` (`INV-LANE-A-4`).
///
/// Counts omitted domain bricks strictly per `VaultEntityKind::DomainSlice` vault so hits from
/// `FullLengthProtein` vaults (`sprot2503`) or `.p3d`-only fallbacks never mask omitted domains.
#[must_use]
pub fn federated_exact_fallback_domain_omission<S: VaultStorage, N: AsRef<str>>(
    services: &[(N, VaultService<S>)],
    acc: &str,
    records: &[SequenceLookupRecordDto],
) -> Option<crate::service::ExactFallbackDomainOmission> {
    let mut additional_domains_omitted = 0usize;
    let mut total_domains = 0usize;
    let mut returned_domains = 0usize;
    let mut affected_vaults = Vec::new();
    let match_vault_tag = services.len() > 1 || records.iter().any(|r| r.vault.is_some());

    for (vname, svc) in services {
        if let Some(om) =
            svc.exact_fallback_domain_omission(acc, vname.as_ref(), match_vault_tag, records)
        {
            additional_domains_omitted =
                additional_domains_omitted.saturating_add(om.additional_domains_omitted);
            total_domains = total_domains.saturating_add(om.total_domains);
            returned_domains = returned_domains.saturating_add(om.returned_domains);
            affected_vaults.extend(om.affected_vaults);
        }
    }

    (additional_domains_omitted > 0).then_some(crate::service::ExactFallbackDomainOmission {
        additional_domains_omitted,
        total_domains,
        returned_domains,
        affected_vaults,
    })
}

fn fallback_p3d_lookup<S: VaultStorage, N: AsRef<str>>(
    services: &[(N, VaultService<S>)],
    query: LookupQuery<'_>,
    dedup_mode: FederatedDedupMode,
    enrichment: LookupEnrichment,
    limit_cap: usize,
    seen: &mut CrossVaultDedupSet,
) -> Vec<SequenceLookupRecordDto> {
    let mut unique_p3ds: Vec<Arc<StructureVaultReader<LocalP3dMmapStorage>>> = Vec::new();
    for (_, svc) in services {
        if let Some(p3d) = svc.structure_vault()
            && !unique_p3ds
                .iter()
                .any(|existing| Arc::ptr_eq(existing, p3d))
        {
            unique_p3ds.push(Arc::clone(p3d));
        }
    }

    let fallback_pvtax = services
        .iter()
        .find_map(|(_, svc)| svc.reader().metadata().taxonomy().map(Arc::as_ref));
    let mut merged = Vec::new();
    for p3d in unique_p3ds {
        let (candidate_chain_ids, limit) =
            VaultService::<S>::resolve_p3d_lookup_candidates(&p3d, query);
        for cid in candidate_chain_ids.into_iter().take(limit.get() as usize) {
            if let Some(dto) =
                VaultService::<S>::load_p3d_chain_lookup_dto(&p3d, cid, enrichment, fallback_pvtax)
            {
                if dedup_mode == FederatedDedupMode::DeduplicateByAccessionAndLength
                    && !seen.insert(&dto.accession, dto.seq_len)
                {
                    continue;
                }
                merged.push(dto);
                if merged.len() >= limit_cap {
                    return merged;
                }
            }
        }
    }
    merged
}

/// Canonical predicate identifying vaults that hold protein domain annotations
/// (`VaultEntityKind::DomainSlice` such as `pfam_a`, or any vault with an attached `.pdom` sidecar).
#[inline]
#[must_use]
pub fn is_domain_architecture_vault<S: VaultStorage>(
    reader: &pvault_storage::reader::VaultReader<S>,
) -> bool {
    reader.entity_kind() == pvault_core::types::VaultEntityKind::DomainSlice
        || reader.domain_sidecar().is_some()
}

/// Federated N-to-C 1D multi-domain architecture stitching across multiple named `.pvault` services.
///
/// Scopes domain brick resolution strictly to [`is_domain_architecture_vault`] targets so
/// full-length protein vaults (`sprot2503`, `uniref30_2601`) are never mixed into `bricks` /
/// `domain_count`. Returns an empty architecture (`bricks: []`) when zero domain-capable vaults
/// are present.
pub fn federated_resolve_domain_architecture<S: VaultStorage, N: AsRef<str> + Sync>(
    services: &[(N, VaultService<S>)],
    uniprot_stem: &str,
    dedup_mode: FederatedDedupMode,
) -> anyhow::Result<ProteinDomainArchitecture> {
    if services.is_empty() {
        anyhow::bail!("No target vaults provided for domain architecture resolution");
    }

    let domain_services: Vec<(&str, &VaultService<S>)> = services
        .iter()
        .filter(|(_, svc)| is_domain_architecture_vault(svc.reader()))
        .map(|(vname, svc)| (vname.as_ref(), svc))
        .collect();

    if domain_services.is_empty() {
        let base_stem = pvault_storage::pdom::extract_uniprot_protein_stem(uniprot_stem).to_owned();
        return Ok(ProteinDomainArchitecture {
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

    if domain_services.len() == 1 {
        let (vname_str, svc) = domain_services[0];
        let mut arch = svc.resolve_domain_architecture(uniprot_stem)?;
        for brick in &mut arch.bricks {
            brick.vault = Some(vname_str.to_owned());
        }
        return Ok(arch);
    }

    let per_vault: Vec<(&str, ProteinDomainArchitecture)> = domain_services
        .par_iter()
        .map(|&(vname_str, svc)| {
            let mut arch = svc.resolve_domain_architecture(uniprot_stem)?;
            for brick in &mut arch.bricks {
                brick.vault = Some(vname_str.to_owned());
            }
            Ok((vname_str, arch))
        })
        .collect::<anyhow::Result<Vec<_>>>()?;

    let mut uniprot_stem_out = uniprot_stem.to_owned();
    let mut organism: Option<String> = None;
    let mut tax_id: Option<TaxId> = None;
    let mut bricks = Vec::new();
    let mut seen: HashSet<(String, Option<(u16, u16)>)> = HashSet::new();

    for (_, arch) in per_vault {
        if !arch.uniprot_stem.is_empty() {
            uniprot_stem_out = arch.uniprot_stem;
        }
        if organism.is_none() && arch.organism.is_some() {
            organism = arch.organism;
        }
        if tax_id.is_none() && arch.tax_id.is_some() {
            tax_id = arch.tax_id;
        }
        for brick in arch.bricks {
            let span_key = brick
                .canonical_span
                .map(|sp| (sp.start().get(), sp.end().get()));
            if dedup_mode == FederatedDedupMode::DeduplicateByAccessionAndLength
                && !seen.insert((brick.family_name.clone(), span_key))
            {
                continue;
            }
            bricks.push(brick);
        }
    }

    bricks.sort_unstable_by(|a, b| {
        let ua = a.canonical_span.is_none();
        let ub = b.canonical_span.is_none();
        let (sa, ea) = a
            .canonical_span
            .map_or((0, a.seq_len), |sp| (sp.start().get(), sp.end().get()));
        let (sb, eb) = b
            .canonical_span
            .map_or((0, b.seq_len), |sp| (sp.start().get(), sp.end().get()));
        (ua, sa, ea)
            .cmp(&(ub, sb, eb))
            .then_with(|| a.vault.cmp(&b.vault))
            .then_with(|| a.cluster_id.cmp(&b.cluster_id))
            .then_with(|| a.seq_id.cmp(&b.seq_id))
    });

    Ok(ProteinDomainArchitecture {
        uniprot_stem: uniprot_stem_out,
        organism,
        tax_id,
        bricks,
    })
}

/// Federated bit-parallel PROSITE motif scan across multiple named `.pvault` services (`rayon` parallel fan-out).
pub fn federated_search_prosite<S: VaultStorage, N: AsRef<str> + Sync>(
    services: &[(N, VaultService<S>)],
    pattern: &str,
    filter: &MetadataFilterSpec,
    sample_limit: NonZeroU32,
    mode: PrositeScanMode,
    dedup_mode: FederatedDedupMode,
) -> anyhow::Result<PrositeSearchDto> {
    if services.is_empty() {
        return Ok(PrositeSearchDto {
            pattern: pattern.to_owned(),
            matched_seq_count: 0,
            sample_hits: Vec::new(),
        });
    }
    if services.len() == 1 {
        let (vname, svc) = &services[0];
        let vname_str = vname.as_ref();
        let mut res = svc
            .search_prosite_with_mode(pattern, filter, sample_limit, mode)?
            .dto;
        for hit in &mut res.sample_hits {
            hit.vault = Some(vname_str.to_owned());
        }
        return Ok(res);
    }
    if filter.expr.has_vault_local_ordinals() {
        anyhow::bail!(
            "Vault-local `family_id`, `cluster_id`, `seq_id`, or `@handle` filter requires a single concrete `.pvault` target (use symbolic `family` or `accession` for federated search)"
        );
    }

    let _compiled = PrositePattern::compile(pattern)?;

    let per_vault: Vec<PrositeSearchDto> = services
        .par_iter()
        .map(|(vname, svc)| {
            let vname_str = vname.as_ref();
            let mut dto = svc
                .search_prosite_with_mode(pattern, filter, sample_limit, mode)?
                .dto;
            for hit in &mut dto.sample_hits {
                hit.vault = Some(vname_str.to_owned());
            }
            Ok(dto)
        })
        .collect::<anyhow::Result<Vec<_>>>()?;

    let cap = (sample_limit.get() as usize).min(256);
    let mut matched_seq_count = 0u64;
    let mut sample_hits = Vec::with_capacity(cap);
    let mut seen = CrossVaultDedupSet::with_capacity(cap);

    for dto in per_vault {
        matched_seq_count = matched_seq_count.saturating_add(dto.matched_seq_count);
        for hit in dto.sample_hits {
            if sample_hits.len() >= cap {
                break;
            }
            if dedup_mode == FederatedDedupMode::DeduplicateByAccessionAndLength
                && !seen.insert(&hit.accession, hit.seq_len)
            {
                continue;
            }
            sample_hits.push(hit);
        }
    }

    Ok(PrositeSearchDto {
        pattern: pattern.to_owned(),
        matched_seq_count,
        sample_hits,
    })
}

fn rescale_and_tag_federated_dto(
    vname_str: &str,
    mut dto: HomologSearchDto,
    combined_search_space: CentroidSearchSpace,
    max_e_value: Option<pvault_core::search::EValueThreshold>,
) -> HomologSearchDto {
    let q_len_u16 = u16::try_from(dto.query_len).unwrap_or(u16::MAX);
    let ka_space = combined_search_space.clamped_for_ka();
    dto.clusters.retain_mut(|hit| {
        hit.vault = Some(vname_str.to_owned());
        // Preserve each hit's already-calibrated `bit_score` (honoring Pass-2/3 PSSM lambda-scaling
        // and gamma_gap attenuation) and rescale `e_value` strictly over the combined centroid
        // search space (`INV-W1C-KA-CENTROID-SSOT-1`, `INV-KA-DB-TARGET-INVARIANCE-1`).
        hit.e_value = compute_e_value_from_bit_score(
            f64::from(hit.bit_score),
            q_len_u16,
            hit.centroid_len,
            ka_space.total_residues,
            ka_space.num_clusters,
            KarlinAltschulParams::BLOSUM62_GAPPED,
        );
        hit.exact_member_match || max_e_value.is_none_or(|max_ev| hit.e_value <= max_ev.get())
    });
    dto
}

/// Federated homology search across multiple named `.pvault` services (`rayon` parallel fan-out)
/// with global Karlin-Altschul E-value rescaling over the combined residue search space.
pub fn federated_search_homologs<S: VaultStorage, N: AsRef<str> + Sync>(
    services: &[(N, VaultService<S>)],
    query_seq: &str,
    params: &HomologSearchParams<'_>,
    filter: &MetadataFilterSpec,
    cluster_limit: NonZeroU32,
    dedup_mode: FederatedDedupMode,
) -> anyhow::Result<HomologSearchDto> {
    if services.is_empty() {
        return Ok(HomologSearchDto {
            query_len: 0,
            min_pct_id: params.min_pct_id,
            matched_cluster_count: 0,
            total_homolog_seqs: 0,
            clusters: Vec::new(),
        });
    }
    if services.len() == 1 {
        let (vname, svc) = &services[0];
        let vname_str = vname.as_ref();
        let mut dto = svc
            .search_homologs_with_params(query_seq, params, filter, cluster_limit)?
            .dto;
        for hit in &mut dto.clusters {
            hit.vault = Some(vname_str.to_owned());
        }
        return Ok(dto);
    }
    if filter.expr.has_vault_local_ordinals() {
        anyhow::bail!(
            "Vault-local `family_id`, `cluster_id`, `seq_id`, or `@handle` filter requires a single concrete `.pvault` target (use symbolic `family` or `accession` for federated search)"
        );
    }

    let combined_search_space: CentroidSearchSpace = services
        .iter()
        .map(|(_, svc)| svc.reader().index_view().centroid_search_space())
        .fold(
            CentroidSearchSpace::default(),
            CentroidSearchSpace::saturating_add,
        )
        .clamped_for_ka();

    let run_vault_slice = |slice: &[(N, VaultService<S>)],
                           bridged_seeds: &[crate::reader::SeedCentroidEntry]|
     -> anyhow::Result<Vec<HomologSearchDto>> {
        slice
            .par_iter()
            .map(|(vname, svc)| {
                let mut local_params = params.clone();
                local_params.max_e_value = None;
                if !bridged_seeds.is_empty() {
                    local_params.external_seed_centroids = bridged_seeds;
                }
                let dto = svc
                    .search_homologs_with_params(query_seq, &local_params, filter, cluster_limit)?
                    .dto;
                Ok(rescale_and_tag_federated_dto(
                    vname.as_ref(),
                    dto,
                    combined_search_space,
                    params.max_e_value,
                ))
            })
            .collect()
    };

    let should_bridge_seeds = params.pass_mode != HomologSearchPassMode::SinglePassFast
        && params.external_seed_centroids.is_empty();

    let per_vault: Vec<HomologSearchDto> = if should_bridge_seeds {
        let (primary_name, primary_svc) = &services[0];
        let mut primary_params = params.clone();
        primary_params.max_e_value = None;
        let (primary_res, primary_seeds) = primary_svc.search_homologs_with_optional_seeds(
            query_seq,
            &primary_params,
            filter,
            cluster_limit,
            64,
        )?;
        let primary_dto = rescale_and_tag_federated_dto(
            primary_name.as_ref(),
            primary_res.dto,
            combined_search_space,
            params.max_e_value,
        );
        let companion_dtos = run_vault_slice(&services[1..], &primary_seeds)?;
        let mut all = Vec::with_capacity(services.len());
        all.push(primary_dto);
        all.extend(companion_dtos);
        all
    } else {
        run_vault_slice(services, &[])?
    };

    Ok(merge_federated_homolog_dtos(
        per_vault,
        params.min_pct_id,
        cluster_limit,
        dedup_mode,
    ))
}

fn merge_federated_homolog_dtos(
    per_vault: Vec<HomologSearchDto>,
    min_pct_id: u8,
    cluster_limit: NonZeroU32,
    dedup_mode: FederatedDedupMode,
) -> HomologSearchDto {
    let mut query_len = 0usize;
    let mut matched_cluster_count = 0usize;
    let mut total_homolog_seqs = 0u64;
    let mut all_clusters: Vec<HomologClusterHitDto> = Vec::new();

    for dto in per_vault {
        if dto.query_len > 0 {
            query_len = dto.query_len;
        }
        matched_cluster_count = matched_cluster_count.saturating_add(dto.matched_cluster_count);
        total_homolog_seqs = total_homolog_seqs.saturating_add(dto.total_homolog_seqs);
        all_clusters.extend(dto.clusters);
    }

    let is_direct_hit = |hit: &HomologClusterHitDto| -> bool {
        hit.pct_id_to_query >= min_pct_id
            || hit.pct_id_aligned >= min_pct_id
            || hit.core_pct_id >= min_pct_id
    };
    all_clusters.sort_unstable_by(|a, b| {
        b.exact_member_match
            .cmp(&a.exact_member_match)
            .then_with(|| is_direct_hit(b).cmp(&is_direct_hit(a)))
            .then_with(|| a.e_value.total_cmp(&b.e_value))
            .then_with(|| b.bit_score.total_cmp(&a.bit_score))
            .then_with(|| b.alignment_score.cmp(&a.alignment_score))
            .then_with(|| b.pct_id_aligned.cmp(&a.pct_id_aligned))
            .then_with(|| b.cov_query.cmp(&a.cov_query))
            .then_with(|| a.vault.cmp(&b.vault))
            .then_with(|| a.cluster_id.cmp(&b.cluster_id))
    });

    let cap = (cluster_limit.get() as usize).min(usize::from(crate::dsl::MAX_EXPORT_ROWS));
    let mut deduped = Vec::with_capacity(all_clusters.len());
    let mut seen = CrossVaultDedupSet::with_capacity(all_clusters.len().min(cap));
    for hit in all_clusters {
        if dedup_mode == FederatedDedupMode::DeduplicateByAccessionAndLength
            && !seen.insert_with_span(&hit.centroid_accession, hit.centroid_len, hit.query_span)
        {
            continue;
        }
        deduped.push(hit);
    }
    let exact_prefix_len = deduped.iter().take_while(|h| h.exact_member_match).count();
    crate::reader::search::dp_refine::partition_domain_leaders_first_by(
        &mut deduped[exact_prefix_len..],
        |h| h.query_span,
    );
    crate::reader::search::select_column_balanced_by_span(
        query_len,
        &mut deduped,
        cap,
        exact_prefix_len,
        |h| (h.query_span, h.member_count),
    );

    HomologSearchDto {
        query_len,
        min_pct_id,
        matched_cluster_count,
        total_homolog_seqs,
        clusters: deduped,
    }
}

struct P3dServiceGroup<'a, S: VaultStorage> {
    p3d: &'a Arc<StructureVaultReader<LocalP3dMmapStorage>>,
    filter_services: Vec<&'a VaultService<S>>,
    resolution_services: Vec<&'a VaultService<S>>,
}

/// Federated 3Di structural homology search strictly separating vault-local `filter_services`
/// (`services`) from catalog-wide `resolution_siblings` sharing the same `Arc<StructureVaultReader>`
/// (`INV-3DI-QUERY-CERTIFIED-FIRST-1`).
pub fn federated_search_3di_with_resolution_siblings<S: VaultStorage, N: AsRef<str> + Sync>(
    services: &[(N, VaultService<S>)],
    resolution_siblings: &[VaultService<S>],
    query: &str,
    params: &crate::reader::Structural3DiSearchParams,
    filter: &MetadataFilterSpec,
) -> anyhow::Result<Vec<P3dStructuralSearchHitDto>> {
    federated_search_3di_with_options(
        services,
        resolution_siblings,
        query,
        params,
        filter,
        crate::service::Structural3DiQueryOptions::default(),
    )
}

/// Extended federated 3Di structural homology search supporting explicit `query_chain` selection
/// and tenant-scoped `@s_<16-hex>[#<chain>]` staged structure handles.
pub fn federated_search_3di_with_options<S: VaultStorage, N: AsRef<str> + Sync>(
    services: &[(N, VaultService<S>)],
    resolution_siblings: &[VaultService<S>],
    query: &str,
    params: &crate::reader::Structural3DiSearchParams,
    filter: &MetadataFilterSpec,
    options: crate::service::Structural3DiQueryOptions<'_>,
) -> anyhow::Result<Vec<P3dStructuralSearchHitDto>> {
    federated_search_3di_outcome_with_options(
        services,
        resolution_siblings,
        query,
        params,
        filter,
        options,
    )
    .map(|o| o.hits)
}

/// Canonical federated 3Di structural homology search returning [`crate::service::Structural3DiSearchOutcome`]
/// with explicit `effective_mode` / `fallback_reason` provenance (`INV-MCP-FID-3`).
pub fn federated_search_3di_outcome_with_options<S: VaultStorage, N: AsRef<str> + Sync>(
    services: &[(N, VaultService<S>)],
    resolution_siblings: &[VaultService<S>],
    query: &str,
    params: &crate::reader::Structural3DiSearchParams,
    filter: &MetadataFilterSpec,
    options: crate::service::Structural3DiQueryOptions<'_>,
) -> anyhow::Result<crate::service::Structural3DiSearchOutcome> {
    params.validate()?;
    if services.is_empty() {
        return Ok(crate::service::Structural3DiSearchOutcome::not_dispatched());
    }
    if services.len() > 1 && filter.expr.has_vault_local_ordinals() {
        anyhow::bail!(
            "Vault-local `family_id`, `cluster_id`, `seq_id`, or `@handle` filter requires a single concrete `.pvault` target (use symbolic `family` or `accession` for federated search)"
        );
    }

    let mut groups: Vec<P3dServiceGroup<'_, S>> = Vec::new();
    for (_, svc) in services {
        let Some(p3d) = svc.structure_vault() else {
            continue;
        };
        if let Some(existing) = groups.iter_mut().find(|g| Arc::ptr_eq(g.p3d, p3d)) {
            existing.filter_services.push(svc);
            if !existing
                .resolution_services
                .iter()
                .any(|ex| Arc::ptr_eq(ex.reader(), svc.reader()))
            {
                existing.resolution_services.push(svc);
            }
        } else {
            groups.push(P3dServiceGroup {
                p3d,
                filter_services: vec![svc],
                resolution_services: vec![svc],
            });
        }
    }
    for sib in resolution_siblings {
        let Some(sib_p3d) = sib.structure_vault() else {
            continue;
        };
        for grp in &mut groups {
            if Arc::ptr_eq(grp.p3d, sib_p3d)
                && !grp
                    .resolution_services
                    .iter()
                    .any(|ex| Arc::ptr_eq(ex.reader(), sib.reader()))
            {
                grp.resolution_services.push(sib);
            }
        }
    }

    if groups.is_empty() {
        anyhow::bail!("No orthogonal .p3d structure vault is attached to any target VaultService");
    }
    if groups.len() == 1 {
        return crate::service::execute_3di_search_outcome_with_services_and_options(
            groups[0].p3d,
            crate::service::Structural3DiQueryServices {
                filter_services: &groups[0].filter_services,
                query_resolution_services: &groups[0].resolution_services,
            },
            query,
            params,
            filter,
            options,
        );
    }

    let trimmed = query.trim();
    if trimmed.is_empty() {
        return Ok(crate::service::Structural3DiSearchOutcome::not_dispatched());
    }
    let results: Vec<anyhow::Result<crate::service::Structural3DiSearchOutcome>> = groups
        .par_iter()
        .map(|g| {
            crate::service::execute_3di_search_outcome_with_services_and_options(
                g.p3d,
                crate::service::Structural3DiQueryServices {
                    filter_services: &g.filter_services,
                    query_resolution_services: &g.resolution_services,
                },
                query,
                params,
                filter,
                options,
            )
        })
        .collect();

    let outcomes: Vec<crate::service::Structural3DiSearchOutcome> =
        if results.iter().all(Result::is_err) {
            if let Some(Err(first_err)) = results.into_iter().next() {
                return Err(first_err);
            }
            Vec::new()
        } else {
            results.into_iter().filter_map(Result::ok).collect()
        };

    Ok(merge_federated_3di_outcomes(outcomes, params))
}

/// Resolves merged federated `effective_mode` / `fallback_reason` strictly over dispatched
/// groups (`INV-MCP-FID-3`): non-dispatched pre-filter short-circuits never suppress a sibling
/// group's 1D fallback.
fn merge_federated_3di_outcomes(
    outcomes: Vec<crate::service::Structural3DiSearchOutcome>,
    params: &crate::reader::Structural3DiSearchParams,
) -> crate::service::Structural3DiSearchOutcome {
    let any_dispatched_3di = outcomes.iter().any(|o| {
        o.dispatched
            && o.effective_mode == crate::service::Structural3DiEffectiveMode::Structural3di
    });
    let first_dispatched_fallback_reason = outcomes.iter().find_map(|o| {
        (o.dispatched
            && o.effective_mode == crate::service::Structural3DiEffectiveMode::Sequence1dFallback)
            .then(|| o.fallback_reason.clone())
            .flatten()
    });
    let any_dispatched = outcomes.iter().any(|o| o.dispatched);
    let (effective_mode, fallback_reason) =
        if !any_dispatched_3di && let Some(reason) = first_dispatched_fallback_reason {
            (
                crate::service::Structural3DiEffectiveMode::Sequence1dFallback,
                Some(reason),
            )
        } else {
            (
                crate::service::Structural3DiEffectiveMode::Structural3di,
                None,
            )
        };
    let batches: Vec<Vec<P3dStructuralSearchHitDto>> =
        outcomes.into_iter().map(|o| o.hits).collect();

    crate::service::Structural3DiSearchOutcome {
        hits: merge_and_dedup_federated_3di_hits(batches, params),
        effective_mode,
        fallback_reason,
        dispatched: any_dispatched,
        query_anchor: None,
    }
}

fn merge_and_dedup_federated_3di_hits(
    batches: Vec<Vec<P3dStructuralSearchHitDto>>,
    params: &crate::reader::Structural3DiSearchParams,
) -> Vec<P3dStructuralSearchHitDto> {
    let mut merged: Vec<P3dStructuralSearchHitDto> = batches.into_iter().flatten().collect();
    merged.sort_unstable_by(|a, b| {
        let ka = Structural3DiRankKey::from_optional_metrics(
            a.bit_score,
            a.e_value,
            a.tm_score,
            a.lddt,
            a.alignment_score,
            a.chain_id,
        );
        let kb = Structural3DiRankKey::from_optional_metrics(
            b.bit_score,
            b.e_value,
            b.tm_score,
            b.lddt,
            b.alignment_score,
            b.chain_id,
        );
        ka.cmp_best_first(kb)
    });
    let cap = params.limit.get() as usize;
    let mut deduped = Vec::with_capacity(merged.len().min(cap));
    if params.dedup_by_protein {
        let uniprot_ref = pvault_storage::metadata::global_uniprot_reference();
        let mut seen_protein_modalities: HashSet<(String, bool)> =
            HashSet::with_capacity(merged.len().min(cap));
        for hit in merged {
            if deduped.len() >= cap {
                break;
            }
            let seq_hash = {
                use core::hash::{Hash, Hasher};
                let mut h = std::collections::hash_map::DefaultHasher::new();
                hit.accession.hash(&mut h);
                hit.span_len.hash(&mut h);
                h.finish()
            };
            let pkey = crate::reader::resolve_canonical_3di_protein_key_from_parts(
                &hit.accession,
                hit.secondary_accession.as_deref(),
                None,
                seq_hash,
                uniprot_ref.as_deref(),
            );
            let is_exp = pvault_core::types::StructureSource::is_experimental_label(&hit.source);
            if seen_protein_modalities.insert((pkey, is_exp)) {
                deduped.push(hit);
            }
        }
    } else {
        let mut seen = CrossVaultDedupSet::with_capacity(merged.len().min(cap));
        for hit in merged {
            if deduped.len() >= cap {
                break;
            }
            if seen.insert(&hit.accession, hit.span_len) {
                deduped.push(hit);
            }
        }
    }
    deduped
}

#[cfg(test)]
mod tests {
    use super::*;
    use pvault_core::search::EValueThreshold;

    fn mk_hit(
        cluster_id: u32,
        centroid_len: u16,
        alignment_score: i32,
        bit_score: f32,
    ) -> HomologClusterHitDto {
        HomologClusterHitDto {
            vault: None,
            cluster_id,
            family_name: None,
            centroid_seq_id: cluster_id,
            centroid_accession: format!("ACC_{cluster_id}"),
            centroid_description: String::new(),
            centroid_tax_id: None,
            centroid_taxon_label: None,
            alignment_score,
            bit_score,
            e_value: 1.0,
            pct_id_to_query: 45,
            pct_id_aligned: 45,
            core_pct_id: 45,
            cov_query: 80,
            cov_target: 80,
            query_span: ConstructSpan1::from_raw_1based(1, 120).expect("span"),
            centroid_span: pvault_core::types::CentroidColSpan1::from_raw_1based(
                1,
                centroid_len.clamp(1, 120),
            )
            .expect("span"),
            centroid_len,
            aln_len: 100,
            matches_1d: 45,
            mismatches_1d: 55,
            gap_opens: 0,
            cigar: String::new(),
            member_count: 10,
            has_3d: false,
            exact_member_match: false,
            exact_member_seq_id: None,
            exact_member_accession: None,
            best_member_seq_id: None,
            best_member_accession: None,
            best_member_pct_id: None,
        }
    }

    #[test]
    fn federated_rescale_preserves_target_length_invariance_and_pssm_bit_score() {
        let combined = CentroidSearchSpace {
            total_residues: 10_500_000_000,
            num_clusters: 30_000_000,
        };
        // Pass-2/3 PSSM hit: raw score 90, calibrated PSSM bit_score 34.65 (gamma_gap/lambda-scaled).
        // Under legacy BLOSUM62 recomputation from raw 90, bit_score would corrupt to ~39.28 bits (24.6x E-value error).
        let dto = HomologSearchDto {
            query_len: 150,
            min_pct_id: 25,
            matched_cluster_count: 2,
            total_homolog_seqs: 20,
            clusters: vec![mk_hit(1, 50, 90, 34.65), mk_hit(2, 2_000, 90, 34.65)],
        };
        let rescaled = rescale_and_tag_federated_dto("uniref30", dto, combined, None);
        assert_eq!(rescaled.clusters.len(), 2);
        let h_short = &rescaled.clusters[0];
        let h_long = &rescaled.clusters[1];

        // 1. Calibrated Pass-2/3 PSSM bit_score is preserved verbatim.
        assert_eq!(h_short.bit_score.to_bits(), 34.65_f32.to_bits());
        assert_eq!(h_long.bit_score.to_bits(), 34.65_f32.to_bits());

        // 2. INV-KA-DB-TARGET-INVARIANCE-1: 50-aa vs 2,000-aa centroids yield bit-identical E-values.
        assert_eq!(
            h_short.e_value.to_bits(),
            h_long.e_value.to_bits(),
            "50-aa ({}) vs 2,000-aa ({}) centroids must produce bit-identical federated E-values",
            h_short.e_value,
            h_long.e_value
        );
        let expected_e = compute_e_value_from_bit_score(
            f64::from(34.65_f32),
            150,
            50,
            combined.total_residues,
            combined.num_clusters,
            KarlinAltschulParams::BLOSUM62_GAPPED,
        );
        assert_eq!(h_short.e_value.to_bits(), expected_e.to_bits());
        assert_eq!(h_short.vault.as_deref(), Some("uniref30"));
    }

    #[test]
    fn federated_rescale_non_finite_bit_score_fails_closed_and_empty_space_clamps() {
        let empty = CentroidSearchSpace::default();
        let non_empty = CentroidSearchSpace {
            total_residues: 500_000,
            num_clusters: 2_000,
        };
        assert_eq!(empty.saturating_add(non_empty), non_empty);
        assert_eq!(
            empty.clamped_for_ka(),
            CentroidSearchSpace {
                total_residues: 1,
                num_clusters: 1,
            }
        );

        let dto = HomologSearchDto {
            query_len: 120,
            min_pct_id: 25,
            matched_cluster_count: 2,
            total_homolog_seqs: 2,
            clusters: vec![mk_hit(1, 120, 200, f32::NAN), mk_hit(2, 120, 200, 80.0)],
        };
        let rescaled =
            rescale_and_tag_federated_dto("v1", dto, non_empty, EValueThreshold::new(1e-3));
        assert_eq!(rescaled.clusters.len(), 1);
        assert_eq!(rescaled.clusters[0].cluster_id, 2);
    }

    #[test]
    fn lane_g_federated_exact_member_max_evalue_exemption_and_prefix_partition() {
        let combined = CentroidSearchSpace {
            total_residues: 500_000_000,
            num_clusters: 2_000_000,
        };
        // Exact-member hit with a divergent centroid (low bit_score -> rescaled E-value >> 1e-5)
        // MUST survive tight `max_e_value`.
        let mut exact_div = mk_hit(10, 120, 120, 18.0);
        exact_div.exact_member_match = true;
        exact_div.exact_member_seq_id = Some(99);
        exact_div.exact_member_accession = Some("EXACT_MEM_1".to_owned());
        exact_div.pct_id_to_query = 100;
        exact_div.cov_query = 100;

        let non_exact_weak = mk_hit(11, 120, 120, 18.0);
        let dto_v1 = HomologSearchDto {
            query_len: 120,
            min_pct_id: 25,
            matched_cluster_count: 2,
            total_homolog_seqs: 20,
            clusters: vec![exact_div, non_exact_weak],
        };
        let rescaled_v1 =
            rescale_and_tag_federated_dto("v1", dto_v1, combined, EValueThreshold::new(1e-5));
        assert_eq!(
            rescaled_v1.clusters.len(),
            1,
            "Exact-member hit must be exempt from centroid max_e_value eviction while weak non-exact hit is pruned"
        );
        assert_eq!(rescaled_v1.clusters[0].cluster_id, 10);
        assert!(rescaled_v1.clusters[0].exact_member_match);

        // Two overlapping exact-member hits in v1 & v2 (query span 1..=60) + a strong non-exact
        // hit on a disjoint domain (61..=120): BOTH exact-member hits must remain ahead of the
        // non-exact domain leader after `partition_domain_leaders_first_by`.
        let mut ex_a = mk_hit(1, 120, 60, 45.0);
        ex_a.vault = Some("v1".to_owned());
        ex_a.centroid_accession = "CENT_EX_A".to_owned();
        ex_a.query_span = ConstructSpan1::from_raw_1based(1, 60).expect("span");
        ex_a.exact_member_match = true;
        ex_a.pct_id_to_query = 100;
        ex_a.e_value = 1e-4;

        let mut ex_b = mk_hit(2, 120, 60, 40.0);
        ex_b.vault = Some("v2".to_owned());
        ex_b.centroid_accession = "CENT_EX_B".to_owned();
        ex_b.query_span = ConstructSpan1::from_raw_1based(1, 60).expect("span");
        ex_b.exact_member_match = true;
        ex_b.pct_id_to_query = 100;
        ex_b.e_value = 1e-3;

        let mut dom2 = mk_hit(3, 120, 60, 120.0);
        dom2.vault = Some("v1".to_owned());
        dom2.centroid_accession = "CENT_DOM2".to_owned();
        dom2.query_span = ConstructSpan1::from_raw_1based(61, 120).expect("span");
        dom2.e_value = 1e-25;

        let merged = merge_federated_homolog_dtos(
            vec![
                HomologSearchDto {
                    query_len: 120,
                    min_pct_id: 25,
                    matched_cluster_count: 2,
                    total_homolog_seqs: 20,
                    clusters: vec![dom2, ex_a],
                },
                HomologSearchDto {
                    query_len: 120,
                    min_pct_id: 25,
                    matched_cluster_count: 1,
                    total_homolog_seqs: 10,
                    clusters: vec![ex_b],
                },
            ],
            25,
            NonZeroU32::new(10).expect("nz"),
            FederatedDedupMode::DeduplicateByAccessionAndLength,
        );
        assert_eq!(merged.clusters.len(), 3);
        assert!(merged.clusters[0].exact_member_match);
        assert!(
            merged.clusters[1].exact_member_match,
            "Second exact-member hit must NOT be demoted behind non-exact domain leader"
        );
        assert!(!merged.clusters[2].exact_member_match);
        assert_eq!(merged.clusters[2].cluster_id, 3);
    }

    #[test]
    fn federated_3di_dedup_by_protein_preserves_experimental_pdb_alongside_afdb() {
        let mk_3di = |chain_id: u32,
                      accession: &str,
                      secondary: Option<&str>,
                      source: &str,
                      bit_score: f32,
                      tm_score: f32| P3dStructuralSearchHitDto {
            chain_id,
            accession: accession.to_owned(),
            secondary_accession: secondary.map(str::to_owned),
            description: String::new(),
            tax_id: Some(9606),
            span_len: 100,
            mean_plddt: None,
            mean_b_factor: None,
            resolution_angstroms: None,
            source: source.to_owned(),
            license: "CC0-1.0".to_owned(),
            alignment_score: 200,
            bit_score,
            e_value: 1e-10,
            pct_id_1d: 100,
            pct_id_3di: 100,
            cov_query: 100,
            cov_target: 100,
            query_span: ConstructSpan1::from_raw_1based(1, 100).expect("span"),
            target_span: pvault_core::types::ModelAtomSpan1::from_raw_1based(1, 100).expect("span"),
            aln_len: 100,
            matches_1d: 100,
            mismatches_1d: 0,
            gap_opens: 0,
            cigar: "100M".to_owned(),
            tm_score: Some(tm_score),
            tm_score_query: Some(tm_score),
            superposed_rmsd_angstroms: Some(0.2),
            lddt: Some(0.99),
            fold_similarity_class: Some(pvault_3d::FoldSimilarityClass::from_tm_score(tm_score)),
            fold_probability: Some(pvault_3d::compute_same_fold_probability(tm_score)),
        };
        let mut params = crate::reader::Structural3DiSearchParams::from_min_3di_and_limit(
            0,
            NonZeroU32::new(10).expect("nz"),
        );
        params.dedup_by_protein = true;

        let merged = merge_and_dedup_federated_3di_hits(
            vec![
                vec![mk_3di(
                    1,
                    "AF-Q9H3J6-F1",
                    Some("Q9H3J6"),
                    "afdb_sprot",
                    300.0,
                    1.0,
                )],
                vec![
                    mk_3di(2, "7A5H_C", Some("Q9H3J6"), "pdb100", 295.0, 0.995),
                    mk_3di(3, "7A5H_D", Some("Q9H3J6"), "pdb100", 280.0, 0.980),
                ],
            ],
            &params,
        );
        let accs: Vec<&str> = merged.iter().map(|h| h.accession.as_str()).collect();
        assert_eq!(accs, vec!["AF-Q9H3J6-F1", "7A5H_C"]);
    }
}
