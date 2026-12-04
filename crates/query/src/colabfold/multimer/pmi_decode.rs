//! Stage-3 Paired Row Projection, `expandaln` Realignment & Inter-Chain PMI Disambiguation (`pvault_query::colabfold::multimer::pmi_decode`).

use super::super::{
    ChainQuery, ColabFoldChainPlan, ColabFoldFilterMode, DirectPssmRealignSpec, MAX_PAIRING_CHAINS,
    PairedMsaSlab, PairedRowSpanInput, align_centroid_for_projection_slices,
    clip_a3m_terminal_target_overhangs_in_place, compute_projected_indel_profile,
    front_load_diverse_projected_indices, realign_projected_member_if_beneficial,
};
use super::pairing::{
    AmbiguousSpeciesCsr, AmbiguousSpeciesMeta, ChainTaxCandidate, ChainTaxCsr, WinningParalogSet,
};
use super::{MAX_ANCHOR_COLS_PER_CHAIN, MIN_PMI_SEED_ROWS, write_u32_decimal_into};
use crate::reader::{CentroidProfile, MsaHeaderFormat, TransitiveQueryContext, VaultReader};
use bytes::Bytes;
use pvault_core::search::{QueryPssmProfile, align_query_to_centroid};
use pvault_core::types::{
    ClusterId, EmittedRowSpan, Percentage, RawClusterMeta, Residue, SeqId, SequenceDelta, TaxId,
};
use pvault_storage::backend::VaultStorage;
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};

/// Keyed by `(unique_seq_idx, ClusterId)` so identical homomer chains reuse cached cluster profiles
/// and alignments without redundant work (`INV-CF-CHAIN-PLAN-DEDUP-4`).
type CachedClusterMap = HashMap<(usize, ClusterId), (CentroidProfile, SequenceDelta, Bytes)>;

fn build_paired_cluster_cache<S: VaultStorage>(
    reader: &VaultReader<S>,
    spec: &PairedStage3DecodeSpec<'_>,
) -> anyhow::Result<CachedClusterMap> {
    let view = reader.index_view();
    let chains = spec.chains;
    let chain_plan = spec.chain_plan;
    let unique_reps = chain_plan.unique_rep_chain_indices();
    let unique_tax_csrs = spec.unique_tax_csrs;
    let winning = spec.winning;
    let ambiguous = spec.ambiguous;
    let mut unique_keys: Vec<(usize, ClusterId)> = Vec::new();
    let mut seen_keys: HashSet<(usize, ClusterId)> = HashSet::new();

    for sp in &winning.species {
        let tuple = winning.tuple_slice(sp.tuple_idx);
        for (chain_idx, cand_opt) in tuple.iter().enumerate() {
            let Some(cand) = *cand_opt else {
                continue;
            };
            let key = (chain_plan.unique_seq_idx(chain_idx), cand.cluster_id);
            if seen_keys.insert(key) {
                unique_keys.push(key);
            }
        }
    }
    for sp in &ambiguous.species {
        for t_idx in ambiguous.tuple_range(sp.species_idx) {
            let tuple = ambiguous.tuple_slice(t_idx);
            for (chain_idx, cand_opt) in tuple.iter().enumerate() {
                let Some(cand) = *cand_opt else {
                    continue;
                };
                let key = (chain_plan.unique_seq_idx(chain_idx), cand.cluster_id);
                if seen_keys.insert(key) {
                    unique_keys.push(key);
                }
            }
        }
    }

    unique_keys.sort_unstable_by_key(|&(u_idx, cid)| (cid, u_idx));

    let built_cache_entries = unique_keys
        .into_par_iter()
        .map(|(u_idx, cluster_id)| {
            let rep_chain_idx = unique_reps[u_idx];
            let meta = view
                .cluster_meta(cluster_id)
                .ok_or_else(|| anyhow::anyhow!("ClusterId {} out of bounds", cluster_id.get()))?;
            let profile = reader.unpack_centroid_profile(cluster_id)?;
            let chain_pssm = spec.unique_pssms.get(u_idx).copied().flatten();
            let q_to_c = chain_pssm
                .and_then(|pssm| {
                    align_centroid_for_projection_slices(
                        chains[rep_chain_idx].residues,
                        Some(pssm),
                        &profile,
                    )
                })
                .or_else(|| {
                    unique_tax_csrs
                        .get(u_idx)
                        .and_then(|csr| csr.cluster_deltas.get(&cluster_id).cloned())
                })
                .or_else(|| {
                    align_centroid_for_projection_slices(
                        chains[rep_chain_idx].residues,
                        None,
                        &profile,
                    )
                })
                .unwrap_or_else(|| {
                    align_query_to_centroid(chains[rep_chain_idx].residues, &profile.residues)
                        .query_to_centroid
                });
            let block_bytes = if meta.member_count <= 1 {
                Bytes::new()
            } else {
                let extent = meta
                    .delta_extent()
                    .ok_or_else(|| anyhow::anyhow!("Invalid cluster delta extent"))?;
                reader.storage().fetch_extent(extent)?
            };
            Ok(((u_idx, cluster_id), (profile, q_to_c, block_bytes)))
        })
        .collect::<anyhow::Result<Vec<_>>>()?;

    Ok(built_cache_entries.into_iter().collect())
}

struct RowProjectionContext<'a, S: VaultStorage> {
    reader: &'a VaultReader<S>,
    view: &'a pvault_storage::format::PinnedIndexView<'a>,
    chains: &'a [ChainQuery<'a>],
    chain_plan: &'a ColabFoldChainPlan,
    unique_pssms: &'a [Option<&'a QueryPssmProfile>],
    cluster_cache: &'a CachedClusterMap,
    header_format: MsaHeaderFormat,
}

#[derive(Copy, Clone)]
struct ProjectedRowMeta {
    tax_id: TaxId,
    mean_pct_id: u8,
    present_chains: u8,
    present_chain_mask: u32,
}

#[derive(Copy, Clone)]
struct ProjectedCopyCacheEntry {
    unique_seq_idx: usize,
    seq_id: SeqId,
    buf_start: usize,
    buf_end: usize,
    row_span: EmittedRowSpan,
}

struct TupleRowScratch {
    row_spans: Vec<EmittedRowSpan>,
    direct_a3m: Vec<u8>,
    projected_copies: [Option<ProjectedCopyCacheEntry>; MAX_PAIRING_CHAINS],
    projected_copy_count: usize,
}

impl TupleRowScratch {
    fn with_chain_capacity(num_chains: usize, max_chain_len: usize) -> Self {
        Self {
            row_spans: Vec::with_capacity(num_chains),
            direct_a3m: Vec::with_capacity(max_chain_len + 32),
            projected_copies: [None; MAX_PAIRING_CHAINS],
            projected_copy_count: 0,
        }
    }

    fn find_prior_copy(&self, u_idx: usize, seq_id: SeqId) -> Option<ProjectedCopyCacheEntry> {
        self.projected_copies[..self.projected_copy_count]
            .iter()
            .flatten()
            .copied()
            .find(|e| e.unique_seq_idx == u_idx && e.seq_id == seq_id)
    }

    fn record_copy(&mut self, entry: ProjectedCopyCacheEntry) {
        if self.projected_copy_count < MAX_PAIRING_CHAINS {
            self.projected_copies[self.projected_copy_count] = Some(entry);
            self.projected_copy_count += 1;
        }
    }
}

fn project_present_chain_into<S: VaultStorage>(
    proj_ctx: &RowProjectionContext<'_, S>,
    chain_idx: usize,
    u_idx: usize,
    cand: ChainTaxCandidate,
    slab: &mut PairedMsaSlab,
    scratch: &mut TupleRowScratch,
) -> anyhow::Result<EmittedRowSpan> {
    if let Some(prior) = scratch.find_prior_copy(u_idx, cand.seq_id) {
        slab.buf.extend_from_within(prior.buf_start..prior.buf_end);
        return Ok(prior.row_span);
    }
    let q_res = proj_ctx.chains[chain_idx].residues;
    let meta: RawClusterMeta = ctx_meta(proj_ctx.view, cand.cluster_id)?;
    let (profile, q_to_c, block_bytes) = proj_ctx
        .cluster_cache
        .get(&(u_idx, cand.cluster_id))
        .ok_or_else(|| anyhow::anyhow!("Missing cached cluster state"))?;

    let tctx = TransitiveQueryContext {
        cluster_id: cand.cluster_id,
        meta: &meta,
        profile,
        query: q_res,
        q_to_c,
        block_bytes,
    };
    let chain_seq_start = slab.buf.len();
    let (_, raw_row_span) = proj_ctx.reader.project_member_to_query_a3m_into(
        &tctx,
        cand.seq_id,
        None,
        &mut slab.buf,
    )?;
    let mut span = clip_a3m_terminal_target_overhangs_in_place(
        &mut slab.buf,
        chain_seq_start,
        q_res.len(),
        raw_row_span,
    );
    let seq_len_aa = proj_ctx
        .view
        .seq_entry(cand.seq_id)
        .map_or(0, |e| e.seq_len);

    if cand.seq_id.get() != meta.first_seq_id
        && let Some(pssm) = proj_ctx.unique_pssms.get(u_idx).copied().flatten()
    {
        let trans_profile =
            compute_projected_indel_profile(q_res.len(), &slab.buf[chain_seq_start..]);
        let _ = realign_projected_member_if_beneficial(
            &DirectPssmRealignSpec {
                reader: proj_ctx.reader,
                tctx: &tctx,
                pssm,
                domain_span_0based: None,
                seq_id: cand.seq_id,
                seq_len: seq_len_aa,
            },
            trans_profile,
            &mut slab.buf,
            chain_seq_start,
            &mut span,
            &mut scratch.direct_a3m,
        );
    }
    scratch.record_copy(ProjectedCopyCacheEntry {
        unique_seq_idx: u_idx,
        seq_id: cand.seq_id,
        buf_start: chain_seq_start,
        buf_end: slab.buf.len(),
        row_span: span,
    });
    Ok(span)
}

fn project_candidate_tuple_row_into<S: VaultStorage>(
    proj_ctx: &RowProjectionContext<'_, S>,
    row_meta: ProjectedRowMeta,
    tuple: &[Option<ChainTaxCandidate>],
    slab: &mut PairedMsaSlab,
    scratch: &mut TupleRowScratch,
) -> anyhow::Result<bool> {
    scratch.row_spans.clear();
    scratch.projected_copy_count = 0;
    let seq_start = slab.buf.len();
    let ends_start = slab.row_chain_seq_ends.len();
    let ids_start = slab.member_seq_ids.len();

    for (chain_idx, cand_opt) in tuple.iter().enumerate() {
        let q_res = proj_ctx.chains[chain_idx].residues;
        let Some(cand) = *cand_opt else {
            // Absent chain under `MultimerPairCoverage::Greedy`: fill with `'-' * L_c` and `None` SeqId.
            slab.buf.resize(slab.buf.len() + q_res.len(), b'-');
            let rel_end = u32::try_from(slab.buf.len() - seq_start)
                .map_err(|_| anyhow::anyhow!("PairedMsaSlab row_chain_seq_end exceeds u32::MAX"))?;
            slab.row_chain_seq_ends.push(rel_end);
            slab.member_seq_ids.push(None);
            scratch.row_spans.push(EmittedRowSpan::full_length(0));
            continue;
        };

        let u_idx = proj_ctx.chain_plan.unique_seq_idx(chain_idx);
        let chain_seq_start = slab.buf.len();
        let row_span = project_present_chain_into(proj_ctx, chain_idx, u_idx, cand, slab, scratch)?;

        // Post-decode overlap guard: when a member from a multi-domain host centroid
        // (`centroid_len > 2 * query_len`) turns out to align strictly to a non-overlapping domain,
        // roll back the partial tuple rather than emitting an all-gap chain slice into `pair.a3m`.
        let matched_cols = slab.buf[chain_seq_start..]
            .iter()
            .filter(|&&b| b.is_ascii_uppercase())
            .count();
        let q_len = q_res.len();
        if q_len > 0
            && matched_cols.saturating_mul(100) < q_len.saturating_mul(25)
            && matched_cols < 35
        {
            slab.buf.truncate(seq_start);
            slab.row_chain_seq_ends.truncate(ends_start);
            slab.member_seq_ids.truncate(ids_start);
            return Ok(false);
        }
        let rel_end = u32::try_from(slab.buf.len() - seq_start)
            .map_err(|_| anyhow::anyhow!("PairedMsaSlab row_chain_seq_end exceeds u32::MAX"))?;
        slab.row_chain_seq_ends.push(rel_end);
        slab.member_seq_ids.push(Some(cand.seq_id));
        scratch.row_spans.push(row_span);
    }
    let seq_len = slab.buf.len() - seq_start;

    let header_start = slab.buf.len();
    write_paired_row_header_into(
        proj_ctx,
        row_meta.tax_id,
        tuple,
        &scratch.row_spans,
        &mut slab.buf,
    );
    let header_len = slab.buf.len() - header_start;

    slab.push_checked_span(PairedRowSpanInput {
        tax_id: row_meta.tax_id,
        mean_pct_id: Percentage::new(row_meta.mean_pct_id).unwrap_or(Percentage::FULL),
        present_chains: row_meta.present_chains,
        present_chain_mask: row_meta.present_chain_mask,
        header_start,
        header_len,
        seq_start,
        seq_len,
    })?;
    Ok(true)
}

fn write_paired_row_header_into<S: VaultStorage>(
    proj_ctx: &RowProjectionContext<'_, S>,
    tax_id: TaxId,
    tuple: &[Option<ChainTaxCandidate>],
    row_spans: &[EmittedRowSpan],
    out_buf: &mut Vec<u8>,
) {
    for (idx, cand_opt) in tuple.iter().enumerate() {
        if idx > 0 {
            out_buf.push(b'\t');
        }
        let Some(cand) = *cand_opt else {
            out_buf.extend_from_slice(b"dummy");
            continue;
        };
        let seq_len_aa = proj_ctx
            .view
            .seq_entry(cand.seq_id)
            .map_or(0, |e| e.seq_len);
        let tok_start = out_buf.len();
        crate::reader::export::write_member_a3m_header_with_span_into(
            proj_ctx.reader,
            cand.seq_id,
            seq_len_aa,
            row_spans[idx],
            proj_ctx.header_format,
            out_buf,
        );
        if let Some(ws_pos) = out_buf[tok_start..]
            .iter()
            .position(u8::is_ascii_whitespace)
        {
            out_buf.truncate(tok_start + ws_pos);
        }
    }
    out_buf.extend_from_slice(b"\tTaxID=");
    write_u32_decimal_into(tax_id.get(), out_buf);
}

#[inline]
fn ctx_meta(
    view: &pvault_storage::format::PinnedIndexView<'_>,
    cluster_id: ClusterId,
) -> anyhow::Result<RawClusterMeta> {
    view.cluster_meta(cluster_id)
        .ok_or_else(|| anyhow::anyhow!("ClusterId {} out of bounds", cluster_id.get()))
}

pub(super) struct PairedStage3DecodeSpec<'a> {
    pub(super) chains: &'a [ChainQuery<'a>],
    pub(super) chain_plan: &'a ColabFoldChainPlan,
    pub(super) unique_tax_csrs: &'a [ChainTaxCsr],
    pub(super) unique_pssms: &'a [Option<&'a QueryPssmProfile>],
    pub(super) winning: &'a WinningParalogSet,
    pub(super) ambiguous: &'a AmbiguousSpeciesCsr,
    pub(super) header_format: MsaHeaderFormat,
    pub(super) filter_mode: ColabFoldFilterMode,
    pub(super) cap: usize,
}

pub(super) fn decode_winning_paired_rows<S: VaultStorage>(
    reader: &VaultReader<S>,
    spec: &PairedStage3DecodeSpec<'_>,
) -> anyhow::Result<PairedMsaSlab> {
    let chains = spec.chains;
    let winning = spec.winning;
    let ambiguous = spec.ambiguous;
    let num_chains = u16::try_from(chains.len())
        .map_err(|_| anyhow::anyhow!("Chain count {} exceeds u16::MAX", chains.len()))?;
    if winning.is_empty() && ambiguous.is_empty() {
        return Ok(PairedMsaSlab::with_num_chains(num_chains));
    }
    let view = reader.index_view();
    let cluster_cache = build_paired_cluster_cache(reader, spec)?;
    let proj_ctx = RowProjectionContext {
        reader,
        view: &view,
        chains,
        chain_plan: spec.chain_plan,
        unique_pssms: spec.unique_pssms,
        cluster_cache: &cluster_cache,
        header_format: spec.header_format,
    };

    let min_grain = pvault_storage::config::PvaultResourceConfig::global()
        .query
        .multimer_decode_min_grain
        .get()
        .get()
        .max(1);
    let max_chain_len = chains.iter().map(|c| c.residues.len()).max().unwrap_or(0);
    let total_q_len: usize = chains.iter().map(|c| c.residues.len()).sum();

    let win_chunks =
        decode_winning_species_chunks(&proj_ctx, winning, num_chains, min_grain, max_chain_len)?;
    let mut slab = PairedMsaSlab::with_num_chains(num_chains);
    for c in &win_chunks {
        slab.extend_from_slab(c)?;
    }

    if !ambiguous.is_empty() {
        let pmi_model = (slab.len() >= MIN_PMI_SEED_ROWS)
            .then(|| InterChainPmiModel::from_seed_slab_with_plan(chains, spec.chain_plan, &slab));
        let amb_chunks = decode_ambiguous_species_chunks(
            &proj_ctx,
            ambiguous,
            pmi_model.as_ref(),
            num_chains,
            min_grain,
            max_chain_len,
        )?;
        for c in &amb_chunks {
            slab.extend_from_slab(c)?;
        }
    }

    finalize_paired_slab_order_and_cap(&mut slab, total_q_len, spec.filter_mode, spec.cap);
    Ok(slab)
}

fn decode_winning_species_chunks<S: VaultStorage>(
    proj_ctx: &RowProjectionContext<'_, S>,
    winning: &WinningParalogSet,
    num_chains: u16,
    min_grain: usize,
    max_chain_len: usize,
) -> anyhow::Result<Vec<PairedMsaSlab>> {
    let n_chains = usize::from(num_chains);
    winning
        .species
        .par_chunks(min_grain)
        .map(|chunk| {
            let mut chunk_slab = PairedMsaSlab::with_num_chains(num_chains);
            chunk_slab.rows.reserve(chunk.len());
            chunk_slab.member_seq_ids.reserve(chunk.len() * n_chains);
            chunk_slab
                .row_chain_seq_ends
                .reserve(chunk.len() * n_chains);
            let mut row_scratch = TupleRowScratch::with_chain_capacity(n_chains, max_chain_len);
            for sp in chunk {
                let tuple = winning.tuple_slice(sp.tuple_idx);
                let _ = project_candidate_tuple_row_into(
                    proj_ctx,
                    ProjectedRowMeta {
                        tax_id: sp.tax_id,
                        mean_pct_id: sp.mean_pct_id,
                        present_chains: sp.present_chains,
                        present_chain_mask: sp.present_chain_mask,
                    },
                    tuple,
                    &mut chunk_slab,
                    &mut row_scratch,
                )?;
            }
            Ok(chunk_slab)
        })
        .collect()
}

fn decode_ambiguous_species_chunks<S: VaultStorage>(
    proj_ctx: &RowProjectionContext<'_, S>,
    ambiguous: &AmbiguousSpeciesCsr,
    pmi_model: Option<&InterChainPmiModel>,
    num_chains: u16,
    min_grain: usize,
    max_chain_len: usize,
) -> anyhow::Result<Vec<PairedMsaSlab>> {
    let n_chains = usize::from(num_chains);
    ambiguous
        .species
        .par_chunks(min_grain)
        .map(|chunk| {
            let mut chunk_slab = PairedMsaSlab::with_num_chains(num_chains);
            chunk_slab.rows.reserve(chunk.len());
            chunk_slab.member_seq_ids.reserve(chunk.len() * n_chains);
            chunk_slab
                .row_chain_seq_ends
                .reserve(chunk.len() * n_chains);
            let mut row_scratch = TupleRowScratch::with_chain_capacity(n_chains, max_chain_len);
            for sp in chunk {
                resolve_ambiguous_species_row_into(
                    proj_ctx,
                    ambiguous,
                    sp,
                    pmi_model,
                    &mut chunk_slab,
                    &mut row_scratch,
                )?;
            }
            Ok(chunk_slab)
        })
        .collect()
}

fn finalize_paired_slab_order_and_cap(
    slab: &mut PairedMsaSlab,
    total_q_len: usize,
    filter_mode: ColabFoldFilterMode,
    cap: usize,
) {
    let n = slab.rows.len();
    let stride = usize::from(slab.num_chains);
    if n <= 1 {
        if n > cap {
            slab.rows.truncate(cap);
            slab.member_seq_ids.truncate(cap * stride);
            slab.row_chain_seq_ends.truncate(cap * stride);
        }
        return;
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_unstable_by(|&ia, &ib| {
        let a = &slab.rows[ia];
        let b = &slab.rows[ib];
        b.present_chains
            .cmp(&a.present_chains)
            .then_with(|| b.mean_pct_id.get().cmp(&a.mean_pct_id.get()))
            .then_with(|| a.tax_id.cmp(&b.tax_id))
    });
    let ordered: Vec<usize> = match filter_mode {
        ColabFoldFilterMode::NoFilter => {
            order.truncate(cap);
            order
        }
        ColabFoldFilterMode::Filtered => {
            // Apply diversity front-loading strictly within each contiguous `present_chains` tier
            // so lower-coverage `pairgreedy` rows never overtake higher-coverage rows (`INV-CF-PAIRGREEDY-COVERAGE-RANK-5`).
            let mut tiered = Vec::with_capacity(order.len().min(cap));
            let mut pos = 0usize;
            while pos < order.len() && tiered.len() < cap {
                let tier_present = slab.rows[order[pos]].present_chains;
                let mut end = pos + 1;
                while end < order.len() && slab.rows[order[end]].present_chains == tier_present {
                    end += 1;
                }
                let tier_indices = order[pos..end].to_vec();
                let front_loaded = front_load_diverse_projected_indices(
                    total_q_len,
                    |idx| slab.row_seq(idx),
                    tier_indices,
                );
                let take = cap.saturating_sub(tiered.len());
                tiered.extend(front_loaded.into_iter().take(take));
                pos = end;
            }
            tiered
        }
    };
    let mut sorted_rows = Vec::with_capacity(ordered.len());
    let mut sorted_ids = Vec::with_capacity(ordered.len() * stride);
    let mut sorted_ends = Vec::with_capacity(ordered.len() * stride);
    for idx in ordered {
        sorted_rows.push(slab.rows[idx]);
        let start = idx * stride;
        sorted_ids.extend_from_slice(&slab.member_seq_ids[start..start + stride]);
        sorted_ends.extend_from_slice(&slab.row_chain_seq_ends[start..start + stride]);
    }
    slab.rows = sorted_rows;
    slab.member_seq_ids = sorted_ids;
    slab.row_chain_seq_ends = sorted_ends;
}

fn resolve_ambiguous_species_row_into<S: VaultStorage>(
    proj_ctx: &RowProjectionContext<'_, S>,
    ambiguous: &AmbiguousSpeciesCsr,
    sp: &AmbiguousSpeciesMeta,
    pmi_model: Option<&InterChainPmiModel>,
    out_slab: &mut PairedMsaSlab,
    row_scratch: &mut TupleRowScratch,
) -> anyhow::Result<()> {
    let t_range = ambiguous.tuple_range(sp.species_idx);
    if pmi_model.is_none() || t_range.len() <= 1 {
        for t_idx in t_range {
            let tuple = ambiguous.tuple_slice(t_idx);
            let mean_pct = ambiguous.tuple_mean_pct_ids[t_idx];
            if project_candidate_tuple_row_into(
                proj_ctx,
                ProjectedRowMeta {
                    tax_id: sp.tax_id,
                    mean_pct_id: mean_pct,
                    present_chains: sp.present_chains,
                    present_chain_mask: sp.present_chain_mask,
                },
                tuple,
                out_slab,
                row_scratch,
            )? {
                return Ok(());
            }
        }
        return Ok(());
    }

    let model = pmi_model.unwrap_or_else(|| unreachable!());
    let total_q_len: usize = proj_ctx.chains.iter().map(|c| c.residues.len()).sum();
    let mut best_ord_tuple: Option<(f32, usize)> = None;
    let mut cand_slab = PairedMsaSlab::with_num_chains(out_slab.num_chains);
    let mut ref_cols = Vec::with_capacity(total_q_len);

    for (ord, t_idx) in t_range.enumerate() {
        let tuple = ambiguous.tuple_slice(t_idx);
        let mean_pct = ambiguous.tuple_mean_pct_ids[t_idx];
        let row_idx = cand_slab.len();
        if !project_candidate_tuple_row_into(
            proj_ctx,
            ProjectedRowMeta {
                tax_id: sp.tax_id,
                mean_pct_id: mean_pct,
                present_chains: sp.present_chains,
                present_chain_mask: sp.present_chain_mask,
            },
            tuple,
            &mut cand_slab,
            row_scratch,
        )? {
            continue;
        }
        extract_reference_column_residues(cand_slab.row_seq(row_idx), total_q_len, &mut ref_cols);
        let pmi_score = model.score_concatenated_row(&ref_cols);
        // Combine mean sequence identity with inter-chain co-evolutionary PMI score; small ordinal tie-breaker favors BestIdentity tuple 0.
        #[expect(clippy::cast_precision_loss, reason = "ord <= 4 fits in f32")]
        let combined = f32::from(mean_pct) + pmi_score * 8.0 - (ord as f32) * 1e-4;
        if best_ord_tuple.is_none_or(|(best_s, _)| combined > best_s) {
            best_ord_tuple = Some((combined, row_idx));
        }
    }

    let Some((_, best_idx)) = best_ord_tuple else {
        return Ok(());
    };
    let best_span = cand_slab.rows[best_idx];
    let hdr = cand_slab.row_header(best_idx).as_bytes();
    let seq = cand_slab.row_seq(best_idx);
    let seq_start = out_slab.buf.len();
    out_slab.buf.extend_from_slice(seq);
    let hdr_start = out_slab.buf.len();
    out_slab.buf.extend_from_slice(hdr);
    out_slab
        .member_seq_ids
        .extend_from_slice(cand_slab.row_member_seq_ids(best_idx));
    out_slab
        .row_chain_seq_ends
        .extend_from_slice(cand_slab.row_chain_seq_ends_slice(best_idx));
    out_slab.push_checked_span(PairedRowSpanInput {
        tax_id: best_span.tax_id,
        mean_pct_id: best_span.mean_pct_id,
        present_chains: best_span.present_chains,
        present_chain_mask: best_span.present_chain_mask,
        header_start: hdr_start,
        header_len: hdr.len(),
        seq_start,
        seq_len: seq.len(),
    })
}

pub(super) fn extract_reference_column_residues(
    a3m_ascii: &[u8],
    total_q_len: usize,
    out: &mut Vec<u8>,
) {
    out.clear();
    for &b in a3m_ascii {
        if !b.is_ascii_lowercase() {
            let up = b.to_ascii_uppercase();
            let aa = Residue::from_ascii(up).map_or(u8::MAX, Residue::as_u8);
            let idx = if aa < 20 { aa } else { u8::MAX };
            out.push(idx);
            if out.len() == total_q_len {
                break;
            }
        }
    }
    while out.len() < total_q_len {
        out.push(u8::MAX);
    }
}

/// Maximum number of unordered distinct unique-chain PMI blocks retained per multimer
/// (`C(8, 2) = 28`, covering 100% of all unique pairs up to 8 unique subunits and bounding CPU/RAM up to 32 chains).
const MAX_PMI_CHAIN_PAIRS: usize = 28;

/// Lightweight inter-chain co-evolutionary Pointwise Mutual Information (`PMI` + `APC`) model
/// trained on unambiguous/operon seed rows across conserved anchor columns (`INV-MULTIMER-FLAT-CSR-3`,
/// `INV-MUL-PMI-ZERO-FLOOR-ALLPAIRS-7`, `INV-CF-CHAIN-PLAN-DEDUP-4`, `INV-CF-PAIRGREEDY-COVERAGE-RANK-5`).
pub(super) struct InterChainPmiModel {
    /// Global column indices (`0..total_q_len`) of selected anchor positions per unique chain.
    unique_anchor_cols: Vec<Vec<usize>>,
    /// Unordered distinct unique-chain pair `(u1, u2)` anchor-pair leave-pair-out
    /// APC-corrected PMI weights and marginal log-odds tables.
    pair_blocks: Vec<ChainPairPmiBlock>,
}

struct ChainPairPmiBlock {
    cols_left: Vec<usize>,
    cols_right: Vec<usize>,
    /// Flat `cols_left.len() * cols_right.len() * 400` log-odds PMI matrix indexed by `((i * n_r + j) * 20 + a) * 20 + b`.
    pmi_lut: Vec<f32>,
    /// Leave-pair-out APC-corrected pair coupling weight `max(0, MI(i, j) - APC_excl(i, j))` per `(i, j)` anchor pair.
    pair_weights: Vec<f32>,
}

struct UniqueAnchorSelection {
    rel_cols: Vec<usize>,
    abs_cols: Vec<usize>,
    compact_base: usize,
}

impl InterChainPmiModel {
    #[cfg(test)]
    pub(super) fn from_seed_slab(chains: &[ChainQuery<'_>], seed_slab: &PairedMsaSlab) -> Self {
        let plan = ColabFoldChainPlan::from_chain_queries(chains);
        Self::from_seed_slab_with_plan(chains, &plan, seed_slab)
    }

    pub(super) fn from_seed_slab_with_plan(
        chains: &[ChainQuery<'_>],
        chain_plan: &ColabFoldChainPlan,
        seed_slab: &PairedMsaSlab,
    ) -> Self {
        let n_rows = seed_slab.len();
        let unique_reps = chain_plan.unique_rep_chain_indices();
        let num_unique = unique_reps.len();
        let mut chain_col_offsets = Vec::with_capacity(chains.len());
        let mut col_offset = 0usize;
        for chain in chains {
            chain_col_offsets.push(col_offset);
            col_offset += chain.residues.len();
        }

        // Pass 1 (<= 128 KiB scratch): select up to 16 anchor columns per unique chain using strictly
        // `present_rows` (rows where the representative chain's `present_chain_mask` bit is set).
        let mut max_unique_len = 0usize;
        for &rep_c in unique_reps {
            max_unique_len = max_unique_len.max(chains[rep_c].residues.len());
        }
        let mut row_buf = Vec::with_capacity(max_unique_len);
        let mut selections: Vec<UniqueAnchorSelection> = Vec::with_capacity(num_unique);
        let mut total_anchors = 0usize;
        for &rep_c in unique_reps {
            let chain_len = chains[rep_c].residues.len();
            let (rel_cols, abs_cols) = select_unique_chain_anchor_columns(
                seed_slab,
                rep_c,
                chain_col_offsets[rep_c],
                chain_len,
                &mut row_buf,
            );
            let compact_base = total_anchors;
            total_anchors += rel_cols.len();
            selections.push(UniqueAnchorSelection {
                rel_cols,
                abs_cols,
                compact_base,
            });
        }

        // Pass 2 (<= 16 MiB at 32,768 rows * 512 anchors): materialize strictly selected anchor columns.
        let mut anchor_matrix = vec![u8::MAX; n_rows.saturating_mul(total_anchors)];
        if total_anchors > 0 && n_rows > 0 {
            for (u_idx, &rep_c) in unique_reps.iter().enumerate() {
                let sel = &selections[u_idx];
                if sel.rel_cols.is_empty() {
                    continue;
                }
                let chain_len = chains[rep_c].residues.len();
                let bit = 1u32 << rep_c;
                for r in 0..n_rows {
                    if (seed_slab.rows[r].present_chain_mask & bit) == 0 {
                        continue;
                    }
                    extract_reference_column_residues(
                        seed_slab.row_chain_seq(r, rep_c),
                        chain_len,
                        &mut row_buf,
                    );
                    let dst_base = r * total_anchors + sel.compact_base;
                    for (k, &rel_col) in sel.rel_cols.iter().enumerate() {
                        anchor_matrix[dst_base + k] = row_buf[rel_col];
                    }
                }
            }
        }

        // Order unique chains by canonical sequence-intrinsic key `(len, residues)` so active pair blocks
        // are 100% invariant to FASTA input chain permutation even when `num_unique > 8` (`C(U, 2) > 28`).
        let mut canonical_unique_order: Vec<usize> = (0..num_unique).collect();
        canonical_unique_order.sort_unstable_by(|&a, &b| {
            let seq_a = chains[unique_reps[a]].residues;
            let seq_b = chains[unique_reps[b]].residues;
            seq_a.len().cmp(&seq_b.len()).then_with(|| seq_a.cmp(seq_b))
        });

        let total_pairs = num_unique.saturating_mul(num_unique.saturating_sub(1)) / 2;
        let mut pair_blocks = Vec::with_capacity(total_pairs.min(MAX_PMI_CHAIN_PAIRS));
        'outer: for sep in 1..num_unique {
            for i in 0..(num_unique - sep) {
                if pair_blocks.len() >= MAX_PMI_CHAIN_PAIRS {
                    break 'outer;
                }
                let u1 = canonical_unique_order[i];
                let u2 = canonical_unique_order[i + sep];
                pair_blocks.push(Self::build_chain_pair_block(
                    &anchor_matrix,
                    n_rows,
                    total_anchors,
                    &selections[u1],
                    &selections[u2],
                ));
            }
        }

        let unique_anchor_cols = selections.into_iter().map(|s| s.abs_cols).collect();
        Self {
            unique_anchor_cols,
            pair_blocks,
        }
    }

    #[cfg(test)]
    pub(super) fn pair_block_weights(&self) -> Vec<&[f32]> {
        self.pair_blocks
            .iter()
            .map(|b| b.pair_weights.as_slice())
            .collect()
    }

    #[cfg(test)]
    pub(super) fn unique_anchor_col_counts(&self) -> Vec<usize> {
        self.unique_anchor_cols.iter().map(Vec::len).collect()
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "Anchor counts <= 16 and row counts <= 32,768 fit in f32"
    )]
    fn build_chain_pair_block(
        anchor_matrix: &[u8],
        n_rows: usize,
        stride: usize,
        left: &UniqueAnchorSelection,
        right: &UniqueAnchorSelection,
    ) -> ChainPairPmiBlock {
        let n_l = left.rel_cols.len();
        let n_r = right.rel_cols.len();
        let n_pairs = n_l * n_r;
        let mut pmi_lut = vec![0.0f32; n_pairs * 400];
        let mut raw_mi = vec![0.0f32; n_pairs];

        for i in 0..n_l {
            let col_l = left.compact_base + i;
            for j in 0..n_r {
                let col_r = right.compact_base + j;
                let pair_idx = i * n_r + j;
                let lut_base = pair_idx * 400;
                let mut counts_l = [0u16; 20];
                let mut counts_r = [0u16; 20];
                let mut joint = [0u16; 400];
                let mut valid_n = 0u32;

                for r in 0..n_rows {
                    let row_slice = &anchor_matrix[r * stride..(r + 1) * stride];
                    let a = row_slice[col_l] as usize;
                    let b = row_slice[col_r] as usize;
                    if a < 20 && b < 20 {
                        counts_l[a] = counts_l[a].saturating_add(1);
                        counts_r[b] = counts_r[b].saturating_add(1);
                        joint[a * 20 + b] = joint[a * 20 + b].saturating_add(1);
                        valid_n += 1;
                    }
                }
                if valid_n < 4 {
                    continue;
                }
                let n_f = valid_n as f32;
                let inv_n = 1.0 / n_f;
                let denom = n_f + 4.0;
                let mut mi_sum = 0.0f32;
                for a in 0..20 {
                    let p_a = (f32::from(counts_l[a]) + 0.2) / denom;
                    let emp_a = f32::from(counts_l[a]);
                    for b in 0..20 {
                        let p_b = (f32::from(counts_r[b]) + 0.2) / denom;
                        let j_ab = joint[a * 20 + b];
                        let p_ab = (f32::from(j_ab) + 0.01) / denom;
                        let pmi = (p_ab / (p_a * p_b)).log2().clamp(-2.0, 2.0);
                        pmi_lut[lut_base + a * 20 + b] = pmi;
                        if j_ab > 0 {
                            let emp_ab = f32::from(j_ab);
                            let emp_b = f32::from(counts_r[b]);
                            mi_sum += (emp_ab * inv_n) * ((emp_ab * n_f) / (emp_a * emp_b)).log2();
                        }
                    }
                }
                raw_mi[pair_idx] = mi_sum.max(0.0);
            }
        }

        let pair_weights = compute_leave_pair_out_apc_weights(&raw_mi, n_l, n_r);
        ChainPairPmiBlock {
            cols_left: left.abs_cols.clone(),
            cols_right: right.abs_cols.clone(),
            pmi_lut,
            pair_weights,
        }
    }

    pub(super) fn score_concatenated_row(&self, ref_cols: &[u8]) -> f32 {
        let _ = &self.unique_anchor_cols;
        let mut total_score = 0.0f32;
        let mut total_weight = 0.0f32;
        for block in &self.pair_blocks {
            let n_r = block.cols_right.len();
            for (i, &col_l) in block.cols_left.iter().enumerate() {
                let a = ref_cols.get(col_l).copied().unwrap_or(u8::MAX) as usize;
                if a >= 20 {
                    continue;
                }
                for (j, &col_r) in block.cols_right.iter().enumerate() {
                    let b = ref_cols.get(col_r).copied().unwrap_or(u8::MAX) as usize;
                    if b >= 20 {
                        continue;
                    }
                    let pair_idx = i * n_r + j;
                    let w = block.pair_weights[pair_idx];
                    if w <= 0.0 {
                        continue;
                    }
                    let pmi = block.pmi_lut[pair_idx * 400 + a * 20 + b];
                    total_score += w * pmi;
                    total_weight += w;
                }
            }
        }
        if total_weight > 0.0 {
            total_score / total_weight
        } else {
            0.0
        }
    }
}

/// Computes leave-pair-out rectangular Average Product Correction (`INV-MUL-PMI-ZERO-FLOOR-ALLPAIRS-7`,
/// Dunn et al. 2008): excludes `(i, j)` from its own row, column, and off-cross global means so
/// isolated true contacts are never self-annihilated while uniform/rank-1 phylogenetic background
/// `M_{i,j} = u_i v_j` cancels to exact `0.0` with zero artificial floor.
#[expect(
    clippy::cast_precision_loss,
    reason = "Anchor counts n_l, n_r <= 16 fit exactly in f32 mantissa"
)]
pub(super) fn compute_leave_pair_out_apc_weights(
    raw_mi: &[f32],
    n_l: usize,
    n_r: usize,
) -> Vec<f32> {
    let n_pairs = n_l * n_r;
    if n_pairs == 0 {
        return Vec::new();
    }
    if n_l < 2 || n_r < 2 {
        return raw_mi.iter().map(|&v| v.max(0.0)).collect();
    }

    let mut row_sums = vec![0.0f32; n_l];
    let mut col_sums = vec![0.0f32; n_r];
    let mut total_sum = 0.0f32;
    for i in 0..n_l {
        for j in 0..n_r {
            let v = raw_mi[i * n_r + j];
            row_sums[i] += v;
            col_sums[j] += v;
            total_sum += v;
        }
    }

    let inv_nr_excl = 1.0 / ((n_r - 1) as f32);
    let inv_nl_excl = 1.0 / ((n_l - 1) as f32);
    let inv_global_excl = inv_nl_excl * inv_nr_excl;
    let mut pair_weights = vec![0.0f32; n_pairs];

    for (i, &r_sum) in row_sums.iter().enumerate() {
        for (j, &c_sum) in col_sums.iter().enumerate() {
            let idx = i * n_r + j;
            let m_ij = raw_mi[idx];
            let m_l_excl = (r_sum - m_ij).max(0.0) * inv_nr_excl;
            let m_r_excl = (c_sum - m_ij).max(0.0) * inv_nl_excl;
            let global_excl = (total_sum - r_sum - c_sum + m_ij).max(0.0) * inv_global_excl;
            let apc = if global_excl > 1e-6 {
                (m_l_excl * m_r_excl) / global_excl
            } else {
                0.0
            };
            pair_weights[idx] = (m_ij - apc).max(0.0);
        }
    }
    pair_weights
}

#[expect(
    clippy::cast_precision_loss,
    reason = "Row count <= 32,768 fits in f32"
)]
fn select_unique_chain_anchor_columns(
    seed_slab: &PairedMsaSlab,
    rep_chain_idx: usize,
    col_offset: usize,
    chain_len: usize,
    row_buf: &mut Vec<u8>,
) -> (Vec<usize>, Vec<usize>) {
    let n_rows = seed_slab.len();
    if chain_len == 0 || n_rows == 0 || rep_chain_idx >= MAX_PAIRING_CHAINS {
        return (Vec::new(), Vec::new());
    }
    let mut non_gap = vec![0u32; chain_len];
    let mut aa_mask = vec![0u32; chain_len];
    let mut present_rows = 0u32;
    let bit = 1u32 << rep_chain_idx;

    for r in 0..n_rows {
        if (seed_slab.rows[r].present_chain_mask & bit) == 0 {
            continue;
        }
        present_rows = present_rows.saturating_add(1);
        extract_reference_column_residues(
            seed_slab.row_chain_seq(r, rep_chain_idx),
            chain_len,
            row_buf,
        );
        for (rel_col, &aa) in row_buf.iter().enumerate().take(chain_len) {
            if aa < 20 {
                non_gap[rel_col] = non_gap[rel_col].saturating_add(1);
                aa_mask[rel_col] |= 1u32 << aa;
            }
        }
    }
    if present_rows == 0 {
        return (Vec::new(), Vec::new());
    }

    let inv_present = 1.0 / (present_rows as f32);
    let mut scored_cols: Vec<(f32, usize)> = Vec::with_capacity(chain_len);
    for rel_col in 0..chain_len {
        let occ = (non_gap[rel_col] as f32) * inv_present;
        if occ < 0.5 {
            continue;
        }
        let distinct = aa_mask[rel_col].count_ones();
        let diversity_bonus = if (2..=12).contains(&distinct) {
            1.0
        } else {
            0.5
        };
        scored_cols.push((occ * diversity_bonus, rel_col));
    }

    scored_cols.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.1.cmp(&b.1))
    });
    scored_cols.truncate(MAX_ANCHOR_COLS_PER_CHAIN);
    let mut rel_cols: Vec<usize> = scored_cols.into_iter().map(|(_, c)| c).collect();
    rel_cols.sort_unstable();
    let abs_cols: Vec<usize> = rel_cols.iter().map(|&c| col_offset + c).collect();
    (rel_cols, abs_cols)
}
