//! Discovery, Motif Scanning, Homology Search, Epistasis & Ancestral Reconstruction Service Methods
//! (`pvault_query::service::discovery`).

use crate::backend::VaultStorage;
use crate::p3d::{
    AccessionDomainQuery, CrossTableJoinKey, LocalP3dMmapStorage, P3dStructuralSearchHitDto,
    StructureVaultReader,
};
use crate::reader::{
    AncestralNodeReconstruction, AsrSubstitutionModel, CentroidProfile, ClusterSelector,
    ColumnConstraint, ColumnEpistasisReport, HomologSearchParams, LookupQuery, PrositeScanMode,
    ProteinDomainArchitecture, TreeAlgorithm, TreeBuildQuery, TreeLeafLimit, TreeNodeId,
    VaultEpistasisExt, VaultLookupExt, VaultSearchExt, VaultTreeExt,
};
use crate::service::{
    FederatedDedupMode, HomologClusterHitDto, HomologSearchDto, MetadataFilterSpec, MotifSpanDto,
    PrositeSampleHitDto, PrositeSearchDto, SearchResultWithBitmap, SequenceLookupRecordDto,
    VaultService,
};
use bytes::Bytes;
use pvault_core::search::{PrositePattern, compute_karlin_altschul_stats};
use pvault_core::types::{
    ClusterId, ClusterMemberRole, FamilyId, Percentage, Residue, SeqHash64, SeqId, TaxId,
};
use rayon::prelude::*;
use roaring::RoaringBitmap;
use std::collections::HashSet;
use std::num::NonZeroU32;
use std::sync::Arc;

impl<S: VaultStorage> VaultService<S> {
    fn resolve_p3d_lookup_candidates(
        p3d: &crate::p3d::StructureVaultReader<crate::p3d::LocalP3dMmapStorage>,
        query: LookupQuery<'_>,
    ) -> (Vec<pvault_core::types::P3dChainId>, NonZeroU32) {
        let mut candidate_chain_ids = Vec::new();
        let limit = match query {
            LookupQuery::BySequenceHash { residues, limit } => {
                candidate_chain_ids =
                    p3d.resolve_join(CrossTableJoinKey::BySeqHash(SeqHash64::compute(residues)));
                limit
            }
            LookupQuery::ExactAccession(acc) => {
                let pa = AccessionDomainQuery::parse(acc);
                for probe in [pa.raw_query, pa.stem_without_range, pa.bare_accession] {
                    if !probe.is_empty() {
                        for cid in p3d.resolve_join(CrossTableJoinKey::ByAccession(probe)) {
                            if !candidate_chain_ids.contains(&cid) {
                                candidate_chain_ids.push(cid);
                            }
                        }
                    }
                }
                NonZeroU32::new(16).unwrap_or(NonZeroU32::MIN)
            }
            LookupQuery::AccessionStem { stem, limit }
            | LookupQuery::AccessionPrefix {
                prefix: stem,
                limit,
            } => {
                let pa = AccessionDomainQuery::parse(stem);
                for probe in [pa.raw_query, pa.stem_without_range, pa.bare_accession] {
                    if !probe.is_empty() {
                        for cid in p3d.resolve_join(CrossTableJoinKey::ByAccession(probe)) {
                            if !candidate_chain_ids.contains(&cid) {
                                candidate_chain_ids.push(cid);
                            }
                        }
                    }
                }
                limit
            }
            LookupQuery::BySeqId(_) => NonZeroU32::MIN,
        };
        (candidate_chain_ids, limit)
    }

    /// Executes a sub-millisecond [`LookupQuery`] and maps the records to serializable [`SequenceLookupRecordDto`]s,
    /// bridging full-length precursor sequence hashes and primary/secondary `UniProt` accession aliases
    /// across the companion `.p3d` vault when `.pvault` stores domain slices.
    pub fn lookup(&self, query: LookupQuery<'_>) -> anyhow::Result<Vec<SequenceLookupRecordDto>> {
        let mut records = self.reader.lookup_sequences(query)?;

        if records.is_empty()
            && let Some(ref p3d) = self.structure_vault
        {
            let (candidate_chain_ids, limit) = Self::resolve_p3d_lookup_candidates(p3d, query);

            let mut alias_stems = Vec::new();
            for cid in &candidate_chain_ids {
                if let Some(sec) = p3d.secondary_accession(*cid)
                    && !alias_stems.iter().any(|s: &String| s == sec)
                {
                    alias_stems.push(sec.to_owned());
                }
                if let Some(sid) = SeqId::new(cid.get())
                    && let Ok(prim) = p3d.metadata().get_accession(sid)
                    && !prim.is_empty()
                    && !alias_stems.iter().any(|s: &String| s == &prim)
                {
                    alias_stems.push(prim);
                }
            }

            for stem in &alias_stems {
                if let Ok(found) = self
                    .reader
                    .lookup_sequences(LookupQuery::AccessionStem { stem, limit })
                {
                    for rec in found {
                        if !records.iter().any(|r| r.seq_id == rec.seq_id) {
                            records.push(rec);
                        }
                    }
                }
                if records.len() >= limit.get() as usize {
                    records.truncate(limit.get() as usize);
                    break;
                }
            }

            if records.is_empty() && !candidate_chain_ids.is_empty() {
                let mut p3d_dtos = Vec::with_capacity(candidate_chain_ids.len());
                for cid in candidate_chain_ids.into_iter().take(limit.get() as usize) {
                    if let Ok(resolved) = p3d.load_chain(cid) {
                        let sequence: String = resolved
                            .residues
                            .iter()
                            .map(|r| char::from(r.to_ascii_upper()))
                            .collect();
                        let tax_id = resolved.tax_id.map(TaxId::get);
                        let taxon_label = resolved
                            .tax_id
                            .map(|tid| p3d.metadata().taxon_display_label(tid));
                        p3d_dtos.push(SequenceLookupRecordDto {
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
                            seq_len: resolved.span.len.get(),
                            conf_count: u16::try_from(resolved.state_roles.len()).unwrap_or(1),
                            has_3d: true,
                            sequence,
                        });
                    }
                }
                return Ok(p3d_dtos);
            }
        }

        let meta_index = self.reader.metadata();
        Ok(records
            .into_iter()
            .map(|r| {
                let sequence = r.residues_ascii();
                let taxon_label = r.tax_id.map(|tid| meta_index.taxon_display_label(tid));
                let has_3d = self.has_3d_for_seq(r.seq_id);
                SequenceLookupRecordDto {
                    vault: None,
                    seq_id: r.seq_id.get(),
                    cluster_id: r.cluster_id.get(),
                    is_centroid: matches!(r.member_role, ClusterMemberRole::Centroid),
                    accession: r.accession,
                    description: r.description,
                    tax_id: r.tax_id.map(TaxId::get),
                    taxon_label,
                    family_id: r.family_id.map(FamilyId::get),
                    family_name: r.family_name,
                    pct_id_to_centroid: r.pct_id_to_centroid.get(),
                    cov_to_centroid: r.cov_to_centroid.get(),
                    seq_len: r.seq_len.0,
                    conf_count: u16::from(has_3d),
                    has_3d,
                    sequence,
                }
            })
            .collect())
    }

    /// Executes a bit-parallel PROSITE motif scan and returns both the serializable [`PrositeSearchDto`]
    /// and the matched `RoaringBitmap`.
    pub fn search_prosite_with_bitmap(
        &self,
        pattern: &str,
        filter: &MetadataFilterSpec<'_>,
        sample_limit: NonZeroU32,
    ) -> anyhow::Result<SearchResultWithBitmap<PrositeSearchDto>> {
        self.search_prosite_with_mode(pattern, filter, sample_limit, PrositeScanMode::default())
    }

    /// Executes a bit-parallel PROSITE motif scan with explicit [`PrositeScanMode`] (`CentroidFast` or `MemberVerified`).
    pub fn search_prosite_with_mode(
        &self,
        pattern: &str,
        filter: &MetadataFilterSpec<'_>,
        sample_limit: NonZeroU32,
        mode: PrositeScanMode,
    ) -> anyhow::Result<SearchResultWithBitmap<PrositeSearchDto>> {
        let compiled = PrositePattern::compile(pattern)?;
        let candidate_bm = self.resolve_candidate_bitmap(filter)?;
        let mut hits_bm = self
            .reader
            .scan_centroids_prosite(&compiled, candidate_bm.as_ref());
        if let Some(union_bm) = filter.union_bitmap {
            hits_bm |= union_bm;
            Self::clamp_bitmap_to_vault(&mut hits_bm, self.reader.metadata().num_seqs());
        }

        let view = self.reader.index_view();
        let meta_index = self.reader.metadata();
        let cap = (sample_limit.get() as usize).min(256);
        let hits_len_usize = usize::try_from(hits_bm.len()).unwrap_or(usize::MAX);
        let mut sample_hits = Vec::with_capacity(cap.min(hits_len_usize));
        let mut cluster_cache: Option<(ClusterId, CentroidProfile, Bytes)> = None;
        let mut seq_scratch: Vec<Residue> = Vec::new();

        for raw_id in &hits_bm {
            if sample_hits.len() >= cap {
                break;
            }
            let Some(seq_id) = SeqId::new(raw_id) else {
                continue;
            };
            let mut motif_spans = Vec::new();
            let mut verified_member_hit = false;
            if self
                .reader
                .decode_sequence_with_cluster_cache(seq_id, &mut cluster_cache, &mut seq_scratch)
                .is_ok()
            {
                let spans = compiled.find_all_spans(&seq_scratch);
                if spans.is_empty() && mode == PrositeScanMode::DeepClusterMembers {
                    continue;
                }
                verified_member_hit = !spans.is_empty();
                motif_spans = spans
                    .into_iter()
                    .map(|s| MotifSpanDto {
                        start_pos: s.start_pos.get(),
                        end_pos: s.end_pos.get(),
                    })
                    .collect();
            }
            let cluster_id = view
                .cluster_id_for_seq(seq_id)
                .map(pvault_core::types::ClusterId::get);
            let (accession, description) = meta_index
                .get_header(seq_id)
                .unwrap_or_else(|_| (format!("seq_{raw_id}"), String::new()));
            let tid_opt = meta_index.seq_tax_id(seq_id);
            let tax_id = tid_opt.map(TaxId::get);
            let taxon_label = tid_opt.map(|tid| meta_index.taxon_display_label(tid));
            let seq_len = view.seq_entry(seq_id).map_or(0, |e| e.seq_len);
            sample_hits.push(PrositeSampleHitDto {
                vault: None,
                seq_id: raw_id,
                cluster_id,
                accession,
                description,
                tax_id,
                taxon_label,
                seq_len,
                motif_spans,
                verified_member_hit,
            });
        }

        let dto = PrositeSearchDto {
            pattern: pattern.to_owned(),
            matched_seq_count: hits_bm.len(),
            sample_hits,
        };
        Ok(SearchResultWithBitmap {
            dto,
            matched_bitmap: hits_bm,
        })
    }

    /// Executes a bit-parallel PROSITE motif scan across all (or metadata-filtered) cluster centroids.
    pub fn search_prosite(
        &self,
        pattern: &str,
        filter: &MetadataFilterSpec<'_>,
        sample_limit: NonZeroU32,
    ) -> anyhow::Result<PrositeSearchDto> {
        Ok(self
            .search_prosite_with_bitmap(pattern, filter, sample_limit)?
            .dto)
    }

    /// Executes the two-stage `QueryKmerScorer` + 64-bit SWAR affine-gap DP homolog search and returns
    /// both the [`HomologSearchDto`] and the matched member `RoaringBitmap`.
    pub fn search_homologs_with_bitmap(
        &self,
        query_seq: &str,
        min_pct_id: Percentage,
        filter: &MetadataFilterSpec<'_>,
        cluster_limit: NonZeroU32,
    ) -> anyhow::Result<SearchResultWithBitmap<HomologSearchDto>> {
        let params = HomologSearchParams {
            min_pct_id: min_pct_id.get(),
            ..HomologSearchParams::default()
        };
        self.search_homologs_with_params(query_seq, &params, filter, cluster_limit)
    }

    /// Executes the two-stage homolog search with full [`HomologSearchParams`] (`min_cov`, `max_e_value`,
    /// `comp_bias`, `scoring_mode`).
    pub fn search_homologs_with_params(
        &self,
        query_seq: &str,
        params: &HomologSearchParams<'_>,
        filter: &MetadataFilterSpec<'_>,
        cluster_limit: NonZeroU32,
    ) -> anyhow::Result<SearchResultWithBitmap<HomologSearchDto>> {
        let residues: Vec<Residue> = query_seq
            .bytes()
            .filter(|b| !b.is_ascii_whitespace() && *b != b'-')
            .map(|b| {
                Residue::from_ascii(b)
                    .ok_or_else(|| anyhow::anyhow!("Invalid amino acid character '{}'", b as char))
            })
            .collect::<anyhow::Result<Vec<_>>>()?;

        if residues.is_empty() {
            anyhow::bail!("Query sequence cannot be empty");
        }

        let mut candidate_bm = self.resolve_candidate_bitmap(filter)?;
        if let (Some(bm), Some(param_cands)) = (&mut candidate_bm, params.candidate_seqs) {
            *bm &= param_cands;
        }
        let active_mask = candidate_bm.as_ref().or(params.candidate_seqs);
        let merged_params = HomologSearchParams {
            min_pct_id: params.min_pct_id,
            min_cov: params.min_cov,
            max_e_value: params.max_e_value,
            comp_bias: params.comp_bias,
            scoring_mode: params.scoring_mode,
            pass_mode: params.pass_mode,
            candidate_seqs: active_mask,
        };
        let hits = self
            .reader
            .search_homologous_clusters_with_params(&residues, &merged_params);

        let mut matched_bitmap = RoaringBitmap::new();
        for hit in &hits {
            if let Some(meta) = self.reader.cluster_meta(hit.cluster_id) {
                let range = meta.seq_id_range();
                match active_mask {
                    Some(mask) => matched_bitmap.extend(range.filter(|&s| mask.contains(s))),
                    None => {
                        matched_bitmap.insert_range(range);
                    }
                }
            }
        }
        if let Some(union_bm) = filter.union_bitmap {
            matched_bitmap |= union_bm;
            Self::clamp_bitmap_to_vault(&mut matched_bitmap, self.reader.metadata().num_seqs());
        }

        let total_homolog_seqs: u64 = hits.iter().map(|h| u64::from(h.member_count)).sum();
        let matched_cluster_count = hits.len();
        let cap = (cluster_limit.get() as usize).min(256);

        let clusters: Vec<HomologClusterHitDto> = hits
            .into_iter()
            .take(cap)
            .map(|h| self.map_homolog_cluster_hit(h))
            .collect();

        let dto = HomologSearchDto {
            query_len: residues.len(),
            min_pct_id: params.min_pct_id,
            matched_cluster_count,
            total_homolog_seqs,
            clusters,
        };

        Ok(SearchResultWithBitmap {
            dto,
            matched_bitmap,
        })
    }

    fn map_homolog_cluster_hit(
        &self,
        h: crate::reader::TransitiveClusterHit,
    ) -> HomologClusterHitDto {
        let meta_index = self.reader.metadata();
        let family_name = self
            .reader
            .family_for_cluster(h.cluster_id)
            .map(|(_, name)| name.into_owned());
        let (centroid_accession, centroid_description) = meta_index
            .get_header(h.centroid_seq_id)
            .unwrap_or_else(|_| (format!("seq_{}", h.centroid_seq_id.get()), String::new()));
        let tid_opt = meta_index.seq_tax_id(h.centroid_seq_id);
        let centroid_tax_id = tid_opt.map(TaxId::get);
        let centroid_taxon_label = tid_opt.map(|tid| meta_index.taxon_display_label(tid));
        let has_3d = self.cluster_has_3d(h.cluster_id);
        HomologClusterHitDto {
            vault: None,
            cluster_id: h.cluster_id.get(),
            family_name,
            centroid_seq_id: h.centroid_seq_id.get(),
            centroid_accession,
            centroid_description,
            centroid_tax_id,
            centroid_taxon_label,
            alignment_score: h.alignment_score,
            bit_score: h.bit_score,
            e_value: h.e_value,
            pct_id_to_query: h.pct_id_to_query,
            pct_id_aligned: h.pct_id_aligned,
            core_pct_id: h.core_pct_id,
            cov_query: h.cov_query,
            cov_target: h.cov_target,
            query_start: h.query_start,
            query_end: h.query_end,
            centroid_start: h.centroid_start,
            centroid_end: h.centroid_end,
            centroid_len: h.centroid_len,
            cigar: h.cigar,
            member_count: h.member_count,
            has_3d,
        }
    }

    /// Executes the two-stage `QueryKmerScorer` + 64-bit SWAR affine-gap DP homolog search.
    pub fn search_homologs(
        &self,
        query_seq: &str,
        min_pct_id: Percentage,
        filter: &MetadataFilterSpec<'_>,
        cluster_limit: NonZeroU32,
    ) -> anyhow::Result<HomologSearchDto> {
        Ok(self
            .search_homologs_with_bitmap(query_seq, min_pct_id, filter, cluster_limit)?
            .dto)
    }

    /// Computes 1D co-evolutionary epistasis (`MI` & APC-corrected `MI_APC`) across the top active
    /// columns of `selector`.
    pub fn compute_column_epistasis(
        &self,
        selector: ClusterSelector<'_>,
        filtered_seqs: Option<&RoaringBitmap>,
        max_active_cols: usize,
        top_k: usize,
    ) -> anyhow::Result<ColumnEpistasisReport> {
        let cluster_id = self.reader.resolve_cluster(selector)?;
        self.reader
            .compute_column_epistasis(cluster_id, filtered_seqs, max_active_cols, top_k)
    }

    /// Reconstructs the ancestral sequence at `node_id` (defaulting to the root node when `None`)
    /// for `selector`'s phylogenetic tree.
    pub fn reconstruct_ancestral_node(
        &self,
        selector: ClusterSelector<'_>,
        filtered_seqs: Option<&RoaringBitmap>,
        node_id: Option<TreeNodeId>,
        algorithm: TreeAlgorithm,
        max_leaves: TreeLeafLimit,
        model: AsrSubstitutionModel,
    ) -> anyhow::Result<AncestralNodeReconstruction> {
        let cluster_id = self.reader.resolve_cluster(selector)?;
        let mut q = TreeBuildQuery::new(cluster_id);
        q.filtered_seqs = filtered_seqs;
        q.algorithm = algorithm;
        q.max_leaves = max_leaves;
        let tree = self.reader.compute_cluster_phylogeny(&q)?;
        let target = node_id.or(tree.root).unwrap_or(TreeNodeId::ROOT_ZERO);
        tree.reconstruct_ancestral_node(target, model)
    }

    /// Resolves N-to-C 1D multi-domain architecture for a `UniProt` stem or accession,
    /// bridging primary accession $\leftrightarrow$ secondary mnemonic aliases across the companion `.p3d`.
    pub fn resolve_domain_architecture(
        &self,
        uniprot_stem: &str,
    ) -> anyhow::Result<ProteinDomainArchitecture> {
        let arch = self.reader.resolve_domain_architecture(uniprot_stem)?;
        if !arch.bricks.is_empty() {
            return Ok(arch);
        }
        if let Some(ref p3d) = self.structure_vault {
            let pa = AccessionDomainQuery::parse(uniprot_stem);
            for probe in [pa.raw_query, pa.stem_without_range, pa.bare_accession] {
                if probe.is_empty() {
                    continue;
                }
                for cid in p3d.resolve_join(CrossTableJoinKey::ByAccession(probe)) {
                    if let Some(sec) = p3d.secondary_accession(cid) {
                        let bridged = self.reader.resolve_domain_architecture(sec)?;
                        if !bridged.bricks.is_empty() {
                            return Ok(bridged);
                        }
                    }
                    if let Some(sid) = SeqId::new(cid.get())
                        && let Ok(prim) = p3d.metadata().get_accession(sid)
                    {
                        let bridged = self.reader.resolve_domain_architecture(&prim)?;
                        if !bridged.bricks.is_empty() {
                            return Ok(bridged);
                        }
                    }
                }
            }
        }
        Ok(arch)
    }

    /// Filters a cluster's active members by multi-column `ColumnConstraint` SDP rules.
    pub fn filter_cluster_by_column_constraints(
        &self,
        selector: ClusterSelector<'_>,
        base_seqs: Option<&RoaringBitmap>,
        constraints: &[ColumnConstraint],
    ) -> anyhow::Result<RoaringBitmap> {
        let cluster_id = self.reader.resolve_cluster(selector)?;
        let owned_bm;
        let candidates = if let Some(bm) = base_seqs {
            bm
        } else {
            let meta = self
                .reader
                .cluster_meta(cluster_id)
                .ok_or_else(|| anyhow::anyhow!("ClusterId {} out of bounds", cluster_id.get()))?;
            let mut bm = RoaringBitmap::new();
            bm.insert_range(meta.seq_id_range());
            owned_bm = bm;
            &owned_bm
        };
        self.reader
            .filter_cluster_by_column_constraints(cluster_id, candidates, constraints)
    }

    fn lookup_pvault_only(
        &self,
        query: LookupQuery<'_>,
        vault_name: Option<&str>,
    ) -> anyhow::Result<Vec<SequenceLookupRecordDto>> {
        let mut records = self.reader.lookup_sequences(query)?;

        if records.is_empty()
            && let Some(ref p3d) = self.structure_vault
        {
            let (candidate_chain_ids, limit) = Self::resolve_p3d_lookup_candidates(p3d, query);
            let mut alias_stems = Vec::new();
            for cid in &candidate_chain_ids {
                if let Some(sec) = p3d.secondary_accession(*cid)
                    && !alias_stems.iter().any(|s: &String| s == sec)
                {
                    alias_stems.push(sec.to_owned());
                }
                if let Some(sid) = SeqId::new(cid.get())
                    && let Ok(prim) = p3d.metadata().get_accession(sid)
                    && !prim.is_empty()
                    && !alias_stems.iter().any(|s: &String| s == &prim)
                {
                    alias_stems.push(prim);
                }
            }

            for stem in &alias_stems {
                if let Ok(found) = self
                    .reader
                    .lookup_sequences(LookupQuery::AccessionStem { stem, limit })
                {
                    for rec in found {
                        if !records.iter().any(|r| r.seq_id == rec.seq_id) {
                            records.push(rec);
                        }
                    }
                }
                if records.len() >= limit.get() as usize {
                    records.truncate(limit.get() as usize);
                    break;
                }
            }
        }

        let meta_index = self.reader.metadata();
        let owned_vault = vault_name.map(str::to_owned);
        Ok(records
            .into_iter()
            .map(|r| {
                let sequence = r.residues_ascii();
                let taxon_label = r.tax_id.map(|tid| meta_index.taxon_display_label(tid));
                let has_3d = self.has_3d_for_seq(r.seq_id);
                SequenceLookupRecordDto {
                    vault: owned_vault.clone(),
                    seq_id: r.seq_id.get(),
                    cluster_id: r.cluster_id.get(),
                    is_centroid: matches!(r.member_role, ClusterMemberRole::Centroid),
                    accession: r.accession,
                    description: r.description,
                    tax_id: r.tax_id.map(TaxId::get),
                    taxon_label,
                    family_id: r.family_id.map(FamilyId::get),
                    family_name: r.family_name,
                    pct_id_to_centroid: r.pct_id_to_centroid.get(),
                    cov_to_centroid: r.cov_to_centroid.get(),
                    seq_len: r.seq_len.0,
                    conf_count: u16::from(has_3d),
                    has_3d,
                    sequence,
                }
            })
            .collect())
    }
}

/// Federated sequence lookup across multiple named `.pvault` services (`rayon` parallel fan-out).
///
/// - Rejects vault-local `LookupQuery::BySeqId` when `services.len() > 1`.
/// - Tags every `.pvault` hit with `vault: Some(vault_name)`.
/// - Deduplicates `.p3d` fallback probes via `Arc::ptr_eq` (`INV-P3D-DEDUP`) and only falls back
///   to synthetic `.p3d`-only chain records (`vault: None`) when zero `.pvault` records matched.
#[expect(
    clippy::too_many_lines,
    reason = "Sequential single-vault fast path and parallel multi-vault map-reduce with optional deduplication"
)]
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
                    .and_then(|sid| svc.reader.seq_entry(sid))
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

    // Fallback to unique `.p3d` structure vaults (`INV-P3D-DEDUP`) when no `.pvault` matched.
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
                });
                if merged.len() >= limit_cap {
                    return Ok(merged);
                }
            }
        }
    }

    Ok(merged)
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
    filter: &MetadataFilterSpec<'_>,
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
    if filter.family_id.is_some() || filter.base_bitmap.is_some() {
        anyhow::bail!(
            "Vault-local `family_id` or `handle_id` filter requires a single concrete `.pvault` target (use symbolic `family_name` for federated search)"
        );
    }

    // Validate pattern compilation up front before parallel fan-out.
    let _compiled = PrositePattern::compile(pattern)?;

    let per_vault: Vec<PrositeSearchDto> = services
        .par_iter()
        .map(|(vname, svc)| {
            if let Some(fname) = filter.family_name
                && svc.reader().resolve_family_name(fname).is_none()
            {
                return Ok(PrositeSearchDto {
                    pattern: pattern.to_owned(),
                    matched_seq_count: 0,
                    sample_hits: Vec::new(),
                });
            }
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
#[expect(
    clippy::too_many_lines,
    reason = "Sequential single-vault fast path and parallel multi-vault homolog search with deterministic E-value/bit-score merge"
)]
pub fn federated_search_homologs<S: VaultStorage>(
    services: &[(&str, VaultService<S>)],
    query_seq: &str,
    params: &HomologSearchParams<'_>,
    filter: &MetadataFilterSpec<'_>,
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
    if filter.family_id.is_some() || filter.base_bitmap.is_some() {
        anyhow::bail!(
            "Vault-local `family_id` or `handle_id` filter requires a single concrete `.pvault` target (use symbolic `family_name` for federated search)"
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
            if let Some(fname) = filter.family_name
                && svc.reader().resolve_family_name(fname).is_none()
            {
                return Ok(HomologSearchDto {
                    query_len: 0,
                    min_pct_id: params.min_pct_id,
                    matched_cluster_count: 0,
                    total_homolog_seqs: 0,
                    clusters: Vec::new(),
                });
            }
            // Relax per-vault max_e_value before rescaling against combined_total_residues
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

    Ok(HomologSearchDto {
        query_len,
        min_pct_id: params.min_pct_id,
        matched_cluster_count,
        total_homolog_seqs,
        clusters,
    })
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

    // Deduplicate target services by `Arc::ptr_eq` on their attached `.p3d` StructureVaultReader (`INV-P3D-DEDUP`).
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
