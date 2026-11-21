//! Chain Metadata Substring/Indexed Search & Linked Sibling Resolution
//! (`pvault_storage::p3d::reader::search`).

use super::{
    MAX_P3D_SEARCH_SCAN, StructureVaultReader, contains_ascii_case_insensitive,
    for_each_unique_nonempty_probe, format_pipe_prefix_stack,
};
use crate::backend::VaultStorage;
use crate::p3d::format::{
    AccessionDomainQuery, CrossTableJoinKey, MAX_LINKED_P3D_CHAINS, P3dChainSearchHitDto,
    ResolvedP3dChain,
};
use core::num::NonZeroU32;
use pvault_core::types::{
    LicenseKind, P3dChainId, SeqId, SoaStructure3dView, StructureSource, TaxId,
    decode_modality_scalar_quality,
};

/// Cohesive query descriptor for [`StructureVaultReader::search_chains_filtered_with_mask`].
#[derive(Copy, Clone, Debug)]
pub struct P3dChainMetadataSearchSpec<'a> {
    pub query: &'a str,
    pub min_plddt: Option<u8>,
    pub max_b_factor: Option<f32>,
    pub candidate_chains: Option<&'a roaring::RoaringBitmap>,
    pub limit: usize,
}

#[derive(Copy, Clone, Default)]
struct ChainSearchQualityFilter {
    min_plddt: Option<u8>,
    max_b_factor: Option<f32>,
}

#[derive(Copy, Clone)]
struct ChainSearchIndexedQuery<'a> {
    q_trim: &'a str,
    q_upper: &'a str,
    filter: ChainSearchQualityFilter,
    cap: usize,
}

enum ChainTextQueryOutcome {
    Rejected,
    MatchedUnloaded,
    MatchedHeader(String, String),
}

impl ChainSearchQualityFilter {
    #[inline]
    fn is_unfiltered(self) -> bool {
        self.min_plddt.is_none_or(|p| p == 0) && self.max_b_factor.is_none()
    }

    #[inline]
    fn decode_and_match(
        self,
        soa: &SoaStructure3dView<'_>,
        c_idx: usize,
    ) -> Option<(Option<u8>, Option<f32>)> {
        let src_enum = soa.source(c_idx);
        let is_exp = src_enum.is_some_and(StructureSource::is_experimental);
        let (mean_plddt, mean_b_factor) = match src_enum {
            Some(src) => decode_modality_scalar_quality(src, soa.mean_plddt_q(c_idx)),
            None => (None, None),
        };
        if let Some(min_p) = self.min_plddt
            && min_p > 0
            && (is_exp || mean_plddt.is_none_or(|p| p < min_p))
        {
            return None;
        }
        if let Some(max_b) = self.max_b_factor {
            if !max_b.is_finite() || max_b <= 0.0 {
                return None;
            }
            if !is_exp || mean_b_factor.is_none_or(|b| b > max_b) {
                return None;
            }
        }
        Some((mean_plddt, mean_b_factor))
    }
}

impl<S: VaultStorage> StructureVaultReader<S> {
    fn build_chain_search_hit(
        &self,
        cid: P3dChainId,
        filter: ChainSearchQualityFilter,
    ) -> Option<P3dChainSearchHitDto> {
        self.build_chain_search_hit_with_header(cid, filter, None)
    }

    fn build_chain_search_hit_with_header(
        &self,
        cid: P3dChainId,
        filter: ChainSearchQualityFilter,
        pre_header: Option<(String, String)>,
    ) -> Option<P3dChainSearchHitDto> {
        let view = self.index_view();
        let c_idx = cid.get() as usize;
        let entry = view.chain_entry(cid)?;
        let soa = view.soa_3d();
        let (mean_plddt, mean_b_factor) = filter.decode_and_match(&soa, c_idx)?;
        let sid = SeqId::new(cid.get())?;
        let (accession, description) = pre_header.unwrap_or_else(|| {
            self.metadata()
                .get_header(sid)
                .unwrap_or_else(|_| (format!("chain_{}", cid.get()), String::new()))
        });
        let secondary_accession = self.secondary_accession(cid).map(str::to_owned);
        let tax_id = self.metadata().seq_tax_id(sid).map(TaxId::get);
        let src_enum = soa.source(c_idx);
        let source = src_enum
            .map_or("unknown", StructureSource::as_str)
            .to_owned();
        let license = soa
            .license_kind(c_idx)
            .or_else(|| src_enum.map(StructureSource::default_license_kind))
            .map_or("unknown", LicenseKind::default_spdx_id)
            .to_owned();
        let resolution_angstroms = soa
            .resolution(c_idx)
            .map(pvault_core::types::ExperimentalResolution::angstroms);
        Some(P3dChainSearchHitDto {
            chain_id: cid.get(),
            accession,
            secondary_accession,
            description,
            tax_id,
            span_len: entry.span_len,
            conf_count: soa.conf_count(c_idx),
            mean_plddt,
            mean_b_factor,
            resolution_angstroms,
            source,
            license,
        })
    }

    /// Resolves up to [`MAX_LINKED_P3D_CHAINS`] (`32`) sibling `.p3d` chains sharing biological
    /// identity with `resolved` (and optional `query_selector`), ranked by [`Self::chain_priority_key`]
    /// (`INV-P3D-LINKED-CHAINS-BOUNDED`).
    #[must_use]
    pub fn resolve_linked_chains(
        &self,
        resolved: &ResolvedP3dChain,
        query_selector: Option<&str>,
    ) -> Vec<P3dChainSearchHitDto> {
        let mut candidates = vec![resolved.chain_id];
        for raw_acc in [
            Some(resolved.accession.as_str()),
            resolved.secondary_accession.as_deref(),
            query_selector,
        ]
        .into_iter()
        .flatten()
        {
            let trimmed = raw_acc.trim();
            if trimmed.is_empty()
                || trimmed
                    .strip_prefix("chain_")
                    .is_some_and(|r| r.bytes().all(|b| b.is_ascii_digit()))
                || trimmed.bytes().all(|b| b.is_ascii_digit())
            {
                continue;
            }
            let pa = AccessionDomainQuery::parse(trimmed);
            for_each_unique_nonempty_probe(&pa.join_probes(), |probe| {
                for cid in self.resolve_join(CrossTableJoinKey::ByAccession(probe)) {
                    if !candidates.contains(&cid) {
                        candidates.push(cid);
                    }
                }
            });
        }
        self.sort_p3d_candidates_by_priority(&mut candidates, None);
        let no_filter = ChainSearchQualityFilter::default();
        let mut out: Vec<P3dChainSearchHitDto> = candidates
            .into_iter()
            .filter_map(|cid| self.build_chain_search_hit(cid, no_filter))
            .take(MAX_LINKED_P3D_CHAINS)
            .collect();
        if out.len() == MAX_LINKED_P3D_CHAINS
            && !out.iter().any(|h| h.chain_id == resolved.chain_id.get())
            && let Some(active_hit) = self.build_chain_search_hit(resolved.chain_id, no_filter)
            && let Some(last_slot) = out.last_mut()
        {
            *last_slot = active_hit;
        }
        out
    }

    /// Searches chains in the `.p3d` vault by primary accession, secondary `UniProt` mnemonic, or description
    /// with optional `min_plddt` filtering (`0` / `None` = modality-neutral no-op; `> 0` = predicted-only)
    /// and bounded `MAX_P3D_SEARCH_SCAN` (`16,384`) fallback scan.
    #[must_use]
    pub fn search_chains(
        &self,
        query: &str,
        min_plddt: Option<u8>,
        limit: usize,
    ) -> Vec<P3dChainSearchHitDto> {
        self.search_chains_filtered(query, min_plddt, None, limit)
    }

    /// Searches chains in the `.p3d` vault with modality-pure `min_plddt` (`> 0` predicted-only)
    /// and optional `max_b_factor` (experimental-only $\text{\AA}^2$ ceiling) filtering.
    #[must_use]
    pub fn search_chains_filtered(
        &self,
        query: &str,
        min_plddt: Option<u8>,
        max_b_factor: Option<f32>,
        limit: usize,
    ) -> Vec<P3dChainSearchHitDto> {
        self.search_chains_filtered_with_mask(&P3dChainMetadataSearchSpec {
            query,
            min_plddt,
            max_b_factor,
            candidate_chains: None,
            limit,
        })
        .1
    }

    /// Searches chains in the `.p3d` vault with optional pre-evaluated `candidate_chains`
    /// `RoaringBitmap` pushdown (`O(|bm|)` without `MAX_P3D_SEARCH_SCAN` or `limit` pre-truncation),
    /// returning `(matched_count, capped_hits)` where `capped_hits.len() <= limit.clamp(1, 100)`.
    #[must_use]
    pub fn search_chains_filtered_with_mask(
        &self,
        spec: &P3dChainMetadataSearchSpec<'_>,
    ) -> (usize, Vec<P3dChainSearchHitDto>) {
        let filter = ChainSearchQualityFilter {
            min_plddt: spec.min_plddt,
            max_b_factor: spec.max_b_factor,
        };
        let cap = spec.limit.clamp(1, 100);
        let q_trim = spec.query.trim();
        if let Some(bm) = spec.candidate_chains {
            return self.search_masked_candidate_chains(bm, q_trim, filter, cap);
        }

        let view = self.index_view();
        let chains = view.chains();
        if q_trim.is_empty() && filter.is_unfiltered() {
            let mut out = Vec::with_capacity(cap.min(chains.len()));
            for idx in 0..chains.len() {
                if out.len() >= cap {
                    break;
                }
                if let Some(cid) = u32::try_from(idx).ok().and_then(P3dChainId::new)
                    && let Some(hit) = self.build_chain_search_hit(cid, filter)
                {
                    out.push(hit);
                }
            }
            return (chains.len(), out);
        }

        let q_upper = q_trim.to_ascii_uppercase();
        let mut out = Vec::with_capacity(cap.min(chains.len()));
        let mut seen = std::collections::HashSet::with_capacity(cap);
        if !q_trim.is_empty() {
            let indexed_matched = self.collect_indexed_search_hits(
                ChainSearchIndexedQuery {
                    q_trim,
                    q_upper: &q_upper,
                    filter,
                    cap,
                },
                &mut seen,
                &mut out,
            );
            if indexed_matched > 0 {
                return (indexed_matched, out);
            }
        }

        let bare_acc = if q_trim.is_empty() {
            ""
        } else {
            AccessionDomainQuery::parse(q_trim).bare_accession
        };
        let soa = view.soa_3d();
        let scan_end = chains.len().min(MAX_P3D_SEARCH_SCAN);
        let mut matched_count = out.len();
        for idx in 0..scan_end {
            let Some(cid) = u32::try_from(idx).ok().and_then(P3dChainId::new) else {
                continue;
            };
            if seen.contains(&cid) || filter.decode_and_match(&soa, idx).is_none() {
                continue;
            }
            let cached_header = match self.match_chain_text_query(cid, q_trim, bare_acc) {
                ChainTextQueryOutcome::Rejected => continue,
                ChainTextQueryOutcome::MatchedUnloaded => None,
                ChainTextQueryOutcome::MatchedHeader(acc, desc) => Some((acc, desc)),
            };
            if out.len() < cap {
                if let Some(hit) =
                    self.build_chain_search_hit_with_header(cid, filter, cached_header)
                {
                    seen.insert(cid);
                    out.push(hit);
                    matched_count += 1;
                }
            } else {
                matched_count += 1;
            }
        }
        (matched_count, out)
    }

    fn search_masked_candidate_chains(
        &self,
        bm: &roaring::RoaringBitmap,
        q_trim: &str,
        filter: ChainSearchQualityFilter,
        cap: usize,
    ) -> (usize, Vec<P3dChainSearchHitDto>) {
        if bm.is_empty() {
            return (0, Vec::new());
        }
        let view = self.index_view();
        let chains_len = view.chains().len();
        let soa = view.soa_3d();
        let bare_acc = if q_trim.is_empty() {
            ""
        } else {
            AccessionDomainQuery::parse(q_trim).bare_accession
        };
        let init_cap = usize::try_from(bm.len()).unwrap_or(cap).min(cap);
        let mut out = Vec::with_capacity(init_cap);
        let mut matched_count = 0usize;
        for raw_cid in bm {
            let idx = raw_cid as usize;
            if idx >= chains_len {
                continue;
            }
            let Some(cid) = P3dChainId::new(raw_cid) else {
                continue;
            };
            if filter.decode_and_match(&soa, idx).is_none() {
                continue;
            }
            let cached_header = match self.match_chain_text_query(cid, q_trim, bare_acc) {
                ChainTextQueryOutcome::Rejected => continue,
                ChainTextQueryOutcome::MatchedUnloaded => None,
                ChainTextQueryOutcome::MatchedHeader(acc, desc) => Some((acc, desc)),
            };
            if out.len() < cap {
                if let Some(hit) =
                    self.build_chain_search_hit_with_header(cid, filter, cached_header)
                {
                    out.push(hit);
                    matched_count += 1;
                }
            } else {
                matched_count += 1;
            }
        }
        (matched_count, out)
    }

    fn match_chain_text_query(
        &self,
        cid: P3dChainId,
        q_trim: &str,
        bare_acc: &str,
    ) -> ChainTextQueryOutcome {
        if q_trim.is_empty() {
            return ChainTextQueryOutcome::MatchedUnloaded;
        }
        let sec_match = self.secondary_accession(cid).is_some_and(|s| {
            contains_ascii_case_insensitive(s, q_trim)
                || (!bare_acc.is_empty() && contains_ascii_case_insensitive(s, bare_acc))
        });
        let Some(sid) = SeqId::new(cid.get()) else {
            return ChainTextQueryOutcome::Rejected;
        };
        if sec_match {
            return ChainTextQueryOutcome::MatchedUnloaded;
        }
        let Ok((acc, desc)) = self.metadata().get_header(sid) else {
            return ChainTextQueryOutcome::Rejected;
        };
        let matches = contains_ascii_case_insensitive(&acc, q_trim)
            || contains_ascii_case_insensitive(&desc, q_trim)
            || (!bare_acc.is_empty()
                && (contains_ascii_case_insensitive(&acc, bare_acc)
                    || contains_ascii_case_insensitive(&desc, bare_acc)));
        if matches {
            ChainTextQueryOutcome::MatchedHeader(acc, desc)
        } else {
            ChainTextQueryOutcome::Rejected
        }
    }

    fn collect_indexed_search_hits(
        &self,
        q: ChainSearchIndexedQuery<'_>,
        seen: &mut std::collections::HashSet<P3dChainId>,
        out: &mut Vec<P3dChainSearchHitDto>,
    ) -> usize {
        let view = self.index_view();
        let chains_len = view.chains().len();
        let soa = view.soa_3d();
        let mut matched_count = 0usize;
        let pa = AccessionDomainQuery::parse(q.q_trim);
        let mut join_cids = Vec::new();
        for_each_unique_nonempty_probe(
            &[
                q.q_trim,
                q.q_upper,
                pa.stem_without_range,
                pa.bare_accession,
            ],
            |probe| {
                for cid in self.resolve_join(CrossTableJoinKey::ByAccession(probe)) {
                    if seen.insert(cid) {
                        join_cids.push(cid);
                    }
                }
            },
        );
        self.sort_p3d_candidates_by_priority(&mut join_cids, None);
        for cid in join_cids {
            let idx = cid.get() as usize;
            if idx >= chains_len || q.filter.decode_and_match(&soa, idx).is_none() {
                continue;
            }
            if out.len() < q.cap {
                if let Some(hit) = self.build_chain_search_hit(cid, q.filter) {
                    out.push(hit);
                    matched_count += 1;
                }
            } else {
                matched_count += 1;
            }
        }
        let prefix_cap = u32::try_from(MAX_P3D_SEARCH_SCAN).unwrap_or(16_384);
        let Some(lim) = NonZeroU32::new(prefix_cap) else {
            return matched_count;
        };
        self.metadata()
            .for_each_accession_prefix_seq_id(q.q_upper, lim, |sid| {
                let idx = sid.get() as usize;
                if idx < chains_len
                    && let Some(cid) = P3dChainId::new(sid.get())
                    && seen.insert(cid)
                    && q.filter.decode_and_match(&soa, idx).is_some()
                {
                    if out.len() < q.cap {
                        if let Some(hit) = self.build_chain_search_hit(cid, q.filter) {
                            out.push(hit);
                            matched_count += 1;
                        }
                    } else {
                        matched_count += 1;
                    }
                }
            });
        if !super::join::rejects_pipe_prefix_probe(q.q_upper) {
            let pipe = self.pipe_presence();
            let mut prefix_buf = [0u8; 64];
            for (enabled, tag) in [(pipe.has_sp_pipe, b"sp"), (pipe.has_tr_pipe, b"tr")] {
                if !enabled {
                    continue;
                }
                let Some(pipe_prefix) =
                    format_pipe_prefix_stack(&mut prefix_buf, *tag, q.q_upper, false)
                else {
                    continue;
                };
                self.metadata()
                    .for_each_accession_prefix_seq_id(pipe_prefix, lim, |sid| {
                        let idx = sid.get() as usize;
                        if idx < chains_len
                            && let Some(cid) = P3dChainId::new(sid.get())
                            && seen.insert(cid)
                            && q.filter.decode_and_match(&soa, idx).is_some()
                        {
                            if out.len() < q.cap {
                                if let Some(hit) = self.build_chain_search_hit(cid, q.filter) {
                                    out.push(hit);
                                    matched_count += 1;
                                }
                            } else {
                                matched_count += 1;
                            }
                        }
                    });
            }
        }
        matched_count
    }
}
