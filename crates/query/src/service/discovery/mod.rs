//! Discovery, Motif Scanning, Homology Search, Epistasis & Ancestral Reconstruction Service Methods
//! (`pvault_query::service::discovery`).

mod federated;

pub use federated::{
    federated_lookup, federated_resolve_domain_architecture, federated_search_3di_by_query_str,
    federated_search_homologs, federated_search_prosite,
};

use crate::backend::VaultStorage;
use crate::dsl::FilterPageRequest;
use crate::p3d::{AccessionDomainQuery, CrossTableJoinKey};
use crate::reader::{
    AncestralNodeReconstruction, AsrSubstitutionModel, CentroidProfile, ClusterSelector,
    ColumnConstraint, ColumnEpistasisReport, HomologSearchParams, LookupQuery, PrositeScanMode,
    ProteinDomainArchitecture, TreeAlgorithm, TreeBuildQuery, TreeLeafLimit, TreeNodeId,
    VaultEpistasisExt, VaultLookupExt, VaultSearchExt, VaultTreeExt,
};
use crate::service::{
    HomologClusterHitDto, HomologSearchDto, MetadataFilterSpec, MotifSpanDto, PrositeSampleHitDto,
    PrositeSearchDto, SearchResultWithBitmap, SequenceLookupRecordDto, VaultService,
};
use bytes::Bytes;
use pvault_core::search::PrositePattern;
use pvault_core::types::{
    ClusterId, ClusterMemberRole, FamilyId, Percentage, Residue, SeqHash64, SeqId, TaxId,
};
use roaring::RoaringBitmap;
use std::num::NonZeroU32;

impl<S: VaultStorage> VaultService<S> {
    pub(super) fn resolve_p3d_lookup_candidates(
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

    fn build_p3d_chain_lookup_dtos(
        p3d: &crate::p3d::StructureVaultReader<crate::p3d::LocalP3dMmapStorage>,
        candidate_chain_ids: Vec<pvault_core::types::P3dChainId>,
        limit: usize,
    ) -> Vec<SequenceLookupRecordDto> {
        let mut p3d_dtos = Vec::with_capacity(candidate_chain_ids.len());
        for cid in candidate_chain_ids.into_iter().take(limit) {
            if let Ok(resolved) = p3d.load_chain(cid) {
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
                    biophysics,
                });
            }
        }
        p3d_dtos
    }

    /// Executes a sub-millisecond [`LookupQuery`] and maps the records to serializable [`SequenceLookupRecordDto`]s,
    /// bridging full-length precursor sequence hashes and primary/secondary `UniProt` accession aliases
    /// across the companion `.p3d` vault when `.pvault` stores domain slices.
    pub fn lookup(&self, query: LookupQuery<'_>) -> anyhow::Result<Vec<SequenceLookupRecordDto>> {
        let mut records = self.reader.lookup_sequences(query)?;
        if let Some(ref mask) = self.universe_mask {
            records.retain(|r| mask.contains(r.seq_id.get()));
        }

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
                        if self
                            .universe_mask
                            .as_ref()
                            .is_some_and(|m| !m.contains(rec.seq_id.get()))
                        {
                            continue;
                        }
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
                return Ok(Self::build_p3d_chain_lookup_dtos(
                    p3d,
                    candidate_chain_ids,
                    limit.get() as usize,
                ));
            }
        }

        let meta_index = self.reader.metadata();
        Ok(records
            .into_iter()
            .map(|r| {
                let biophysics =
                    pvault_core::biophysics::BiophysicsSummaryDto::from_residues(&r.residues);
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
                    biophysics,
                }
            })
            .collect())
    }

    /// Executes a bit-parallel PROSITE motif scan and returns both the serializable [`PrositeSearchDto`]
    /// and the matched `RoaringBitmap`.
    pub fn search_prosite_with_bitmap(
        &self,
        pattern: &str,
        filter: &MetadataFilterSpec,
        sample_limit: NonZeroU32,
    ) -> anyhow::Result<SearchResultWithBitmap<PrositeSearchDto>> {
        self.search_prosite_with_mode(pattern, filter, sample_limit, PrositeScanMode::default())
    }

    /// Executes a bit-parallel PROSITE motif scan with explicit [`PrositeScanMode`] (`CentroidFast` or `MemberVerified`).
    pub fn search_prosite_with_mode(
        &self,
        pattern: &str,
        filter: &MetadataFilterSpec,
        sample_limit: NonZeroU32,
        mode: PrositeScanMode,
    ) -> anyhow::Result<SearchResultWithBitmap<PrositeSearchDto>> {
        let compiled = PrositePattern::compile(pattern)?;
        let candidate_bm = self.resolve_candidate_bitmap(filter)?;
        let hits_bm = self
            .reader
            .scan_centroids_prosite(&compiled, candidate_bm.as_ref());

        let view = self.reader.index_view();
        let meta_index = self.reader.metadata();
        let cap = (sample_limit.get() as usize).min(256);
        let hits_len_usize = usize::try_from(hits_bm.len()).unwrap_or(usize::MAX);
        let mut sample_hits = Vec::with_capacity(cap.min(hits_len_usize));
        let mut cluster_cache: Option<(ClusterId, CentroidProfile, Bytes)> = None;
        let mut seq_scratch: Vec<Residue> = Vec::new();
        let scan_window_limit: u16 = if mode == PrositeScanMode::DeepClusterMembers {
            u16::try_from(cap.saturating_mul(8).min(2048)).unwrap_or(2048)
        } else {
            u16::try_from(cap).unwrap_or(256)
        };
        let ordered_raw_ids = self.select_sorted_page_raw_ids(
            &hits_bm,
            FilterPageRequest {
                offset: 0,
                limit: scan_window_limit,
                sort: filter.page.sort,
            },
        )?;

        for raw_id in ordered_raw_ids {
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
        filter: &MetadataFilterSpec,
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
        filter: &MetadataFilterSpec,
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
        filter: &MetadataFilterSpec,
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

        let view = self.reader.index_view();
        let mut ranges: Vec<core::ops::Range<u32>> = hits
            .iter()
            .map(|hit| view.cluster_seq_id_range(hit.cluster_id))
            .filter(|r| !r.is_empty())
            .collect();
        ranges.sort_unstable_by_key(|r| r.start);

        let mut matched_bitmap = RoaringBitmap::new();
        let mut run_start = 0u32;
        let mut run_end = 0u32;
        for r in ranges {
            if run_start < run_end && r.start <= run_end {
                run_end = run_end.max(r.end);
            } else {
                if run_start < run_end {
                    matched_bitmap.insert_range(run_start..run_end);
                }
                run_start = r.start;
                run_end = r.end;
            }
        }
        if run_start < run_end {
            matched_bitmap.insert_range(run_start..run_end);
        }
        if let Some(mask) = active_mask {
            matched_bitmap &= mask;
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
        filter: &MetadataFilterSpec,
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

    pub(super) fn lookup_pvault_only(
        &self,
        query: LookupQuery<'_>,
        vault_name: Option<&str>,
    ) -> anyhow::Result<Vec<SequenceLookupRecordDto>> {
        let mut records = self.reader.lookup_sequences(query)?;
        if let Some(ref mask) = self.universe_mask {
            records.retain(|r| mask.contains(r.seq_id.get()));
        }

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
                        if self
                            .universe_mask
                            .as_ref()
                            .is_some_and(|m| !m.contains(rec.seq_id.get()))
                        {
                            continue;
                        }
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
                let biophysics =
                    pvault_core::biophysics::BiophysicsSummaryDto::from_residues(&r.residues);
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
                    biophysics,
                }
            })
            .collect())
    }
}
