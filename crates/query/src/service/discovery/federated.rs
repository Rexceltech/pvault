//! Federated Cross-Vault Discovery, Motif Scanning, Homology Search & 3Di Search
//! (`pvault_query::service::discovery::federated`).

use crate::backend::VaultStorage;
use crate::p3d::{LocalP3dMmapStorage, P3dStructuralSearchHitDto, StructureVaultReader};
use crate::reader::{HomologSearchParams, LookupQuery, PrositeScanMode, ProteinDomainArchitecture};
use crate::service::{
    FederatedDedupMode, HomologClusterHitDto, HomologSearchDto, MetadataFilterSpec,
    PrositeSearchDto, SequenceLookupRecordDto, VaultService,
};
use pvault_core::search::{PrositePattern, compute_karlin_altschul_stats};
use pvault_core::types::{SeqId, TaxId};
use rayon::prelude::*;
use std::collections::HashSet;
use std::num::NonZeroU32;
use std::sync::Arc;

/// Federated sequence lookup across multiple named `.pvault` services (`rayon` parallel fan-out).
///
/// - Rejects vault-local `LookupQuery::BySeqId` when `services.len() > 1`.
/// - Tags every `.pvault` hit with `vault: Some(vault_name)`.
/// - Deduplicates `.p3d` fallback probes via `Arc::ptr_eq` (`INV-P3D-DEDUP`) and only falls back
///   to synthetic `.p3d`-only chain records (`vault: None`) when zero `.pvault` records matched.
pub fn federated_lookup<S: VaultStorage>(
    services: &[(&str, VaultService<S>)],
    query: LookupQuery<'_>,
    dedup_mode: FederatedDedupMode,
) -> anyhow::Result<Vec<SequenceLookupRecordDto>> {
    if services.is_empty() {
        return Ok(Vec::new());
    }
    if services.len() == 1 {
        let (vname, svc) = &services[0];
        let mut records = svc.lookup(query)?;
        for rec in &mut records {
            if rec.cluster_id != 0
                || SeqId::new(rec.seq_id)
                    .and_then(|sid| svc.reader().seq_entry(sid))
                    .is_some()
            {
                rec.vault = Some((*vname).to_owned());
            }
        }
        return Ok(records);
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
        .map(|(vname, svc)| svc.lookup_pvault_only(query, Some(vname)))
        .collect::<anyhow::Result<Vec<_>>>()?;

    let mut merged = Vec::new();
    let mut seen: HashSet<(String, u16)> = HashSet::new();
    for batch in per_vault {
        for rec in batch {
            if dedup_mode == FederatedDedupMode::DeduplicateByAccessionAndLength
                && !seen.insert((rec.accession.clone(), rec.seq_len))
            {
                continue;
            }
            merged.push(rec);
            if merged.len() >= limit_cap {
                return Ok(merged);
            }
        }
    }

    if !merged.is_empty() {
        return Ok(merged);
    }

    Ok(fallback_p3d_lookup(
        services, query, dedup_mode, limit_cap, &mut seen,
    ))
}

fn fallback_p3d_lookup<S: VaultStorage>(
    services: &[(&str, VaultService<S>)],
    query: LookupQuery<'_>,
    dedup_mode: FederatedDedupMode,
    limit_cap: usize,
    seen: &mut HashSet<(String, u16)>,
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

    let mut merged = Vec::new();
    for p3d in unique_p3ds {
        let (candidate_chain_ids, limit) =
            VaultService::<S>::resolve_p3d_lookup_candidates(&p3d, query);
        for cid in candidate_chain_ids.into_iter().take(limit.get() as usize) {
            if let Ok(resolved) = p3d.load_chain(cid) {
                let seq_len = resolved.span.len.get();
                if dedup_mode == FederatedDedupMode::DeduplicateByAccessionAndLength
                    && !seen.insert((resolved.accession.clone(), seq_len))
                {
                    continue;
                }
                let biophysics = pvault_core::biophysics::BiophysicsSummaryDto::from_residues(
                    &resolved.residues,
                );
                let sequence: String = resolved
                    .residues
                    .iter()
                    .map(|r| char::from(r.to_ascii_upper()))
                    .collect();
                let tax_id = resolved.tax_id.map(TaxId::get);
                let taxon_label = resolved
                    .tax_id
                    .map(|tid| p3d.metadata().taxon_display_label(tid));
                merged.push(SequenceLookupRecordDto {
                    vault: None,
                    seq_id: cid.get(),
                    cluster_id: 0,
                    is_centroid: true,
                    accession: resolved.accession,
                    description: resolved.description,
                    tax_id,
                    taxon_label,
                    family_id: None,
                    family_name: resolved.secondary_accession,
                    pct_id_to_centroid: 100,
                    cov_to_centroid: 100,
                    seq_len,
                    conf_count: u16::try_from(resolved.state_roles.len()).unwrap_or(1),
                    has_3d: true,
                    sequence,
                    biophysics,
                });
                if merged.len() >= limit_cap {
                    return merged;
                }
            }
        }
    }
    merged
}

/// Federated N-to-C 1D multi-domain architecture stitching across multiple named `.pvault` services.
pub fn federated_resolve_domain_architecture<S: VaultStorage>(
    services: &[(&str, VaultService<S>)],
    uniprot_stem: &str,
    dedup_mode: FederatedDedupMode,
) -> anyhow::Result<ProteinDomainArchitecture> {
    if services.is_empty() {
        anyhow::bail!("No target vaults provided for domain architecture resolution");
    }
    if services.len() == 1 {
        let (vname, svc) = &services[0];
        let mut arch = svc.resolve_domain_architecture(uniprot_stem)?;
        for brick in &mut arch.bricks {
            brick.vault = Some((*vname).to_owned());
        }
        return Ok(arch);
    }

    let per_vault: Vec<(&str, ProteinDomainArchitecture)> = services
        .par_iter()
        .map(|(vname, svc)| {
            let mut arch = svc.resolve_domain_architecture(uniprot_stem)?;
            for brick in &mut arch.bricks {
                brick.vault = Some((*vname).to_owned());
            }
            Ok((*vname, arch))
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
            let span_key = brick.residue_span.map(|sp| (sp.start.0, sp.len.get()));
            if dedup_mode == FederatedDedupMode::DeduplicateByAccessionAndLength
                && !seen.insert((brick.family_name.clone(), span_key))
            {
                continue;
            }
            bricks.push(brick);
        }
    }

    bricks.sort_unstable_by(|a, b| {
        let (sa, ea) = a
            .residue_span
            .map_or((0, a.seq_len), |sp| (sp.start.0, sp.end_exclusive()));
        let (sb, eb) = b
            .residue_span
            .map_or((0, b.seq_len), |sp| (sp.start.0, sp.end_exclusive()));
        (sa, ea)
            .cmp(&(sb, eb))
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
pub fn federated_search_prosite<S: VaultStorage>(
    services: &[(&str, VaultService<S>)],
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
        let mut res = svc
            .search_prosite_with_mode(pattern, filter, sample_limit, mode)?
            .dto;
        for hit in &mut res.sample_hits {
            hit.vault = Some((*vname).to_owned());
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
            let mut dto = svc
                .search_prosite_with_mode(pattern, filter, sample_limit, mode)?
                .dto;
            for hit in &mut dto.sample_hits {
                hit.vault = Some((*vname).to_owned());
            }
            Ok(dto)
        })
        .collect::<anyhow::Result<Vec<_>>>()?;

    let cap = (sample_limit.get() as usize).min(256);
    let mut matched_seq_count = 0u64;
    let mut sample_hits = Vec::with_capacity(cap);
    let mut seen: HashSet<(String, u16)> = HashSet::new();

    for dto in per_vault {
        matched_seq_count = matched_seq_count.saturating_add(dto.matched_seq_count);
        for hit in dto.sample_hits {
            if sample_hits.len() >= cap {
                break;
            }
            if dedup_mode == FederatedDedupMode::DeduplicateByAccessionAndLength
                && !seen.insert((hit.accession.clone(), hit.seq_len))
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

/// Federated homology search across multiple named `.pvault` services (`rayon` parallel fan-out)
/// with global Karlin-Altschul E-value rescaling over the combined residue search space.
pub fn federated_search_homologs<S: VaultStorage>(
    services: &[(&str, VaultService<S>)],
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
        let mut dto = svc
            .search_homologs_with_params(query_seq, params, filter, cluster_limit)?
            .dto;
        for hit in &mut dto.clusters {
            hit.vault = Some((*vname).to_owned());
        }
        return Ok(dto);
    }
    if filter.expr.has_vault_local_ordinals() {
        anyhow::bail!(
            "Vault-local `family_id`, `cluster_id`, `seq_id`, or `@handle` filter requires a single concrete `.pvault` target (use symbolic `family` or `accession` for federated search)"
        );
    }

    let combined_total_residues: u64 = services
        .iter()
        .map(|(_, svc)| {
            svc.reader()
                .index_view()
                .header()
                .num_seqs
                .max(1)
                .saturating_mul(250)
        })
        .fold(0u64, u64::saturating_add)
        .max(1);

    let per_vault: Vec<HomologSearchDto> = services
        .par_iter()
        .map(|(vname, svc)| {
            let mut local_params = params.clone();
            local_params.max_e_value = None;
            let mut dto = svc
                .search_homologs_with_params(query_seq, &local_params, filter, cluster_limit)?
                .dto;
            let q_len_u16 = u16::try_from(dto.query_len).unwrap_or(u16::MAX);
            dto.clusters.retain_mut(|hit| {
                hit.vault = Some((*vname).to_owned());
                let ka = compute_karlin_altschul_stats(
                    hit.alignment_score,
                    q_len_u16,
                    hit.centroid_len,
                    combined_total_residues,
                );
                hit.bit_score = ka.bit_score;
                hit.e_value = ka.e_value;
                params
                    .max_e_value
                    .is_none_or(|max_ev| hit.e_value <= max_ev.get())
            });
            Ok(dto)
        })
        .collect::<anyhow::Result<Vec<_>>>()?;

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

    all_clusters.sort_unstable_by(|a, b| {
        a.e_value
            .total_cmp(&b.e_value)
            .then_with(|| b.bit_score.total_cmp(&a.bit_score))
            .then_with(|| b.alignment_score.cmp(&a.alignment_score))
            .then_with(|| a.vault.cmp(&b.vault))
            .then_with(|| a.cluster_id.cmp(&b.cluster_id))
    });

    let cap = (cluster_limit.get() as usize).min(256);
    let mut clusters = Vec::with_capacity(all_clusters.len().min(cap));
    let mut seen: HashSet<(String, u16)> = HashSet::new();
    for hit in all_clusters {
        if clusters.len() >= cap {
            break;
        }
        if dedup_mode == FederatedDedupMode::DeduplicateByAccessionAndLength
            && !seen.insert((hit.centroid_accession.clone(), hit.centroid_len))
        {
            continue;
        }
        clusters.push(hit);
    }

    HomologSearchDto {
        query_len,
        min_pct_id,
        matched_cluster_count,
        total_homolog_seqs,
        clusters,
    }
}

/// Federated 3Di structural homology search across multiple `.pvault` services, deduplicating
/// shared `.p3d` structure readers via `Arc::ptr_eq` (`INV-P3D-DEDUP`) so each `.p3d` is scanned at most once.
pub fn federated_search_3di_by_query_str<S: VaultStorage>(
    services: &[(&str, VaultService<S>)],
    query: &str,
    min_pct_id_3di: u8,
    limit: NonZeroU32,
) -> anyhow::Result<Vec<P3dStructuralSearchHitDto>> {
    if services.is_empty() {
        return Ok(Vec::new());
    }
    if services.len() == 1 {
        return services[0]
            .1
            .search_3di_by_query_str(query, min_pct_id_3di, limit);
    }

    let mut unique_services: Vec<&VaultService<S>> = Vec::new();
    for (_, svc) in services {
        let Some(p3d) = svc.structure_vault() else {
            continue;
        };
        if !unique_services.iter().any(|existing| {
            existing
                .structure_vault()
                .is_some_and(|ex_p3d| Arc::ptr_eq(ex_p3d, p3d))
        }) {
            unique_services.push(svc);
        }
    }

    if unique_services.is_empty() {
        anyhow::bail!("No orthogonal .p3d structure vault is attached to any target VaultService");
    }
    if unique_services.len() == 1 {
        return unique_services[0].search_3di_by_query_str(query, min_pct_id_3di, limit);
    }

    let batches: Vec<Vec<P3dStructuralSearchHitDto>> = unique_services
        .par_iter()
        .map(|svc| {
            svc.search_3di_by_query_str(query, min_pct_id_3di, limit)
                .unwrap_or_default()
        })
        .collect();

    let mut merged: Vec<P3dStructuralSearchHitDto> = batches.into_iter().flatten().collect();
    merged.sort_unstable_by(|a, b| {
        b.tm_score
            .total_cmp(&a.tm_score)
            .then_with(|| a.e_value.total_cmp(&b.e_value))
            .then_with(|| b.alignment_score.cmp(&a.alignment_score))
            .then_with(|| a.chain_id.cmp(&b.chain_id))
    });
    let cap = limit.get() as usize;
    let mut deduped = Vec::with_capacity(merged.len().min(cap));
    let mut seen: HashSet<(String, u16)> = HashSet::new();
    for hit in merged {
        if deduped.len() >= cap {
            break;
        }
        if seen.insert((hit.accession.clone(), hit.span_len)) {
            deduped.push(hit);
        }
    }
    Ok(deduped)
}
