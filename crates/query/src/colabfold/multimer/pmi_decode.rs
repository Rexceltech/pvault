//! Stage-3 Paired Row Projection, `expandaln` Realignment & Inter-Chain PMI Disambiguation (`pvault_query::colabfold::multimer::pmi_decode`).

use super::super::{
    ChainQuery, ColabFoldChainPlan, ColabFoldFilterMode, DirectPssmRealignSpec, MAX_PAIRING_CHAINS,
    MemberProjectionSpec, MemberQscFilterPolicy, PairedMsaSlab, PairedRowSpanInput,
    RealignPostGuard, align_centroid_for_projection_slices, count_observed_a3m_match_cols,
    front_load_diverse_projected_indices, passes_paired_overlap_guard,
    project_clip_and_maybe_realign_member_into, realign_projected_member_if_beneficial,
};
use super::pairing::{
    AmbiguousSpeciesCsr, AmbiguousSpeciesMeta, ChainTaxCandidate, ChainTaxCsr,
    MAX_DISJOINT_ASSIGN_NODES, OperonTaxonomyEligibility, WinningParalogSet,
    classify_operon_taxonomy_eligibility, compute_operon_span_diameter,
};
use super::{MAX_ANCHOR_COLS_PER_CHAIN, MIN_PMI_SEED_ROWS, write_u32_decimal_into};
use crate::reader::{CentroidProfile, MsaHeaderFormat, TransitiveQueryContext, VaultReader};
use bytes::Bytes;
use pvault_core::blosum::BLOSUM62_SCORES;
use pvault_core::search::{
    QueryPssmProfile, align_query_to_centroid, compute_projected_a3m_metrics,
};
use pvault_core::types::{
    ByteExtent, ClusterId, EmittedRowSpan, Percentage, RawClusterMeta, Residue, SeqId,
    SequenceDelta, TaxId,
};
use pvault_storage::backend::VaultStorage;
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};

/// Calibrated coupling weight (`pct-pts / bit`) combining leave-pair-out APC-weighted inter-chain
/// PMI (`[-2.0, +2.0]` bits) with dimensionless `BSR_100` (`(-inf, 100.0]` pct-pts).
const PMI_LOG_ODDS_WEIGHT_PCT_PER_BIT: f32 = 8.0;

/// Maximum top BSR-ranked candidates per active unique chain evaluated during Stage-3 PMI re-ranking.
const MAX_PMI_RERANK_PER_CHAIN: usize = 3;

/// Keyed by `(unique_seq_idx, ClusterId)` so identical homomer chains reuse cached cluster profiles
/// and alignments without redundant work (`INV-CF-CHAIN-PLAN-DEDUP-4`).
type CachedClusterMap = HashMap<(usize, ClusterId), (CentroidProfile, SequenceDelta, Bytes)>;

fn collect_paired_candidate_seq_ids(
    winning: &WinningParalogSet,
    ambiguous: &AmbiguousSpeciesCsr,
) -> Vec<SeqId> {
    let mut seq_ids = Vec::with_capacity(winning.species.len().saturating_mul(2));
    for sp in &winning.species {
        for cand in winning.tuple_slice(sp.tuple_idx).iter().flatten() {
            seq_ids.push(cand.seq_id);
        }
    }
    for sp in &ambiguous.species {
        for t_idx in ambiguous.tuple_range(sp.species_idx) {
            for cand in ambiguous.tuple_slice(t_idx).iter().flatten() {
                seq_ids.push(cand.seq_id);
            }
        }
    }
    seq_ids
}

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
    filter_mode: ColabFoldFilterMode,
}

impl<S: VaultStorage> RowProjectionContext<'_, S> {
    #[inline]
    const fn paired_realign_guard(&self) -> RealignPostGuard {
        let min_gapped_qsc = match self.filter_mode {
            ColabFoldFilterMode::Filtered => {
                Some(MemberQscFilterPolicy::PAIRED_DEFAULT.min_gapped_qsc)
            }
            ColabFoldFilterMode::NoFilter => None,
        };
        RealignPostGuard::PairedQualityGuard { min_gapped_qsc }
    }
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
    let seq_len_aa = proj_ctx
        .view
        .seq_entry(cand.seq_id)
        .map_or(0, |e| e.seq_len);
    let span = project_clip_and_maybe_realign_member_into(
        &MemberProjectionSpec {
            reader: proj_ctx.reader,
            tctx: &tctx,
            seq_id: cand.seq_id,
            seq_len: seq_len_aa,
            realign_pssm: proj_ctx.unique_pssms.get(u_idx).copied().flatten(),
            domain_span: None,
            post_guard: proj_ctx.paired_realign_guard(),
        },
        &mut slab.buf,
        &mut scratch.direct_a3m,
    )?;
    scratch.record_copy(ProjectedCopyCacheEntry {
        unique_seq_idx: u_idx,
        seq_id: cand.seq_id,
        buf_start: chain_seq_start,
        buf_end: slab.buf.len(),
        row_span: span,
    });
    Ok(span)
}

/// Validates paired chain projection quality: requires domain overlap (`passes_paired_overlap_guard`)
/// and, under `ColabFoldFilterMode::Filtered`, clears the gentle drifted/negative-`qsc` guard
/// (`MemberQscFilterPolicy::PAIRED_DEFAULT`), faithful to upstream `pair.sh`.
#[inline]
fn passes_paired_member_quality_guard(
    query: &[Residue],
    a3m_slice: &[u8],
    filter_mode: ColabFoldFilterMode,
) -> bool {
    if !passes_paired_overlap_guard(query.len(), a3m_slice) {
        return false;
    }
    if filter_mode == ColabFoldFilterMode::NoFilter || query.is_empty() {
        return true;
    }
    let m = compute_projected_a3m_metrics(query, a3m_slice, None);
    MemberQscFilterPolicy::PAIRED_DEFAULT.passes(m.qsc_ungapped, m.qsc_gapped)
}

/// Computes the exact local core-span BLOSUM62 affine-gap Score Ratio (`BSR_100`, Henikoff &
/// Henikoff 1992; Altschul et al. 1997; Rasko et al. 2005) and query-normalized canonical
/// percentage identity (`true_pct_id`) of a projected A3M chain alignment against `query`
/// (`INV-PARALOG-SCORE-1`), delegating canonically to `pvault_core::search::compute_projected_a3m_metrics`.
#[expect(
    clippy::cast_precision_loss,
    reason = "query length <= MAX_COLABFOLD_QUERY_RESIDUES and BLOSUM62 half-bit scores fit accurately in f32"
)]
pub(super) fn score_projected_a3m_blosum62_bsr(query: &[Residue], a3m_ascii: &[u8]) -> (f32, u8) {
    let q_len = query.len();
    if q_len == 0 || a3m_ascii.is_empty() {
        return (0.0, 0);
    }
    let m = compute_projected_a3m_metrics(query, a3m_ascii, None);
    if m.non_gap_cols == 0 {
        return (0.0, 0);
    }
    let self_score: i32 = query
        .iter()
        .map(|r| i32::from(BLOSUM62_SCORES[r.as_usize()][r.as_usize()]).max(1))
        .fold(0i32, i32::saturating_add);
    let bsr_100 = (m.raw_gapped_half_bits as f32) * 100.0 / (self_score.max(1) as f32);
    let exact = usize::from(m.exact_canonical_matches);
    let true_pct_id =
        u8::try_from(((exact.saturating_mul(100) + (q_len / 2)) / q_len).min(100)).unwrap_or(100);
    (bsr_100, true_pct_id)
}

#[inline]
fn rounded_mean_pct(sum_pct: u32, present_count: u32, fallback: u8) -> u8 {
    sum_pct
        .saturating_add(present_count / 2)
        .checked_div(present_count)
        .map_or(fallback, |v| u8::try_from(v.min(100)).unwrap_or(100))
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

        // Post-decode overlap & paired-quality guard: when a member aligns strictly to a
        // non-overlapping domain or exhibits clearly drifted negative-qsc alignment, roll back
        // the partial tuple rather than polluting `pair.a3m`.
        if !passes_paired_member_quality_guard(
            q_res,
            &slab.buf[chain_seq_start..],
            proj_ctx.filter_mode,
        ) {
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
        // Paired headers immediately truncate at the first ASCII whitespace, so normalize
        // `Accession` to hot `AccessionOnly` to avoid wasted cold `.pvpack` HeaderPage reads
        // (`INV-HEADER-BATCH-DEFER-4`).
        let effective_format = match proj_ctx.header_format {
            MsaHeaderFormat::Accession => MsaHeaderFormat::AccessionOnly,
            other => other,
        };
        crate::reader::export::write_member_a3m_header_with_span_into(
            proj_ctx.reader,
            cand.seq_id,
            seq_len_aa,
            row_spans[idx],
            effective_format,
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
    let paired_sids = collect_paired_candidate_seq_ids(winning, ambiguous);
    let mut touched_extents: Vec<ByteExtent> = Vec::with_capacity(paired_sids.len());
    reader.collect_member_delta_extents(&paired_sids, &mut touched_extents);
    if !touched_extents.is_empty() {
        reader.storage().advise_willneed_extents(&touched_extents);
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
        filter_mode: spec.filter_mode,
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

    finalize_paired_slab_order_and_cap(
        chains,
        spec.chain_plan,
        &mut slab,
        total_q_len,
        spec.filter_mode,
        spec.cap,
    );
    if !touched_extents.is_empty() {
        reader.storage().demote_cold_extents(&touched_extents);
    }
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

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum RealignmentState {
    TransitiveOnly,
    DirectPssmRealigned,
}

#[derive(Copy, Clone)]
struct ScoredChainCandidate {
    cand: ChainTaxCandidate,
    a3m_start: usize,
    a3m_end: usize,
    ref_cols_start: usize,
    ref_cols_end: usize,
    row_span: EmittedRowSpan,
    bsr_100: f32,
    true_pct_id: u8,
    realign_state: RealignmentState,
}

/// Chunk-scoped reusable flat 1D arenas for Stage-3 ambiguous paralog projection and scoring
/// (`INV-PARALOG-SCORE-3`: zero per-species heap allocations, bounded to `<= 52` surviving entries).
struct AmbiguousDecodeScratch {
    cand_a3m_buf: Vec<u8>,
    scored_cands: Vec<ScoredChainCandidate>,
    slot_ranges: [(usize, usize); MAX_PAIRING_CHAINS],
    ref_cols_pool: Vec<u8>,
    concat_ref_cols: Vec<u8>,
    distinct_cands: Vec<ChainTaxCandidate>,
    chain_col_offsets: Vec<usize>,
    total_q_len: usize,
}

impl AmbiguousDecodeScratch {
    fn new(chains: &[ChainQuery<'_>], max_chain_len: usize) -> Self {
        let mut chain_col_offsets = Vec::with_capacity(chains.len());
        let mut total_q_len = 0usize;
        for chain in chains {
            chain_col_offsets.push(total_q_len);
            total_q_len += chain.residues.len();
        }
        Self {
            cand_a3m_buf: Vec::with_capacity(max_chain_len.saturating_mul(16).max(256)),
            scored_cands: Vec::with_capacity(16),
            slot_ranges: [(0, 0); MAX_PAIRING_CHAINS],
            ref_cols_pool: Vec::with_capacity(max_chain_len.saturating_mul(16)),
            concat_ref_cols: Vec::with_capacity(total_q_len),
            distinct_cands: Vec::with_capacity(12),
            chain_col_offsets,
            total_q_len,
        }
    }

    fn reset_species(&mut self) {
        self.cand_a3m_buf.clear();
        self.scored_cands.clear();
        self.ref_cols_pool.clear();
        self.distinct_cands.clear();
    }
}

struct ActiveUniqueSpeciesPlan {
    num_active_unique: usize,
    present_chains: u32,
    unique_indices: [usize; MAX_PAIRING_CHAINS],
    rep_chain_indices: [usize; MAX_PAIRING_CHAINS],
    slot_multiplicities: [u32; MAX_PAIRING_CHAINS],
    canonical_slot_order: [usize; MAX_PAIRING_CHAINS],
    operon_gate: OperonTaxonomyEligibility,
}

impl ActiveUniqueSpeciesPlan {
    fn build<S: VaultStorage>(
        proj_ctx: &RowProjectionContext<'_, S>,
        sp: &AmbiguousSpeciesMeta,
    ) -> Self {
        let unique_reps = proj_ctx.chain_plan.unique_rep_chain_indices();
        let num_chains = proj_ctx.chains.len().min(MAX_PAIRING_CHAINS);
        let mut unique_indices = [0usize; MAX_PAIRING_CHAINS];
        let mut rep_chain_indices = [0usize; MAX_PAIRING_CHAINS];
        let mut slot_multiplicities = [0u32; MAX_PAIRING_CHAINS];
        let mut num_active_unique = 0usize;

        for (u_idx, &rep_c) in unique_reps.iter().enumerate() {
            if rep_c >= num_chains || (sp.present_chain_mask & (1u32 << rep_c)) == 0 {
                continue;
            }
            let mut mult = 0u32;
            for c_idx in 0..num_chains {
                if (sp.present_chain_mask & (1u32 << c_idx)) != 0
                    && proj_ctx.chain_plan.unique_seq_idx(c_idx) == u_idx
                {
                    mult += 1;
                }
            }
            if mult > 0 && num_active_unique < MAX_PAIRING_CHAINS {
                unique_indices[num_active_unique] = u_idx;
                rep_chain_indices[num_active_unique] = rep_c;
                slot_multiplicities[num_active_unique] = mult;
                num_active_unique += 1;
            }
        }

        let mut canonical_slot_order: [usize; MAX_PAIRING_CHAINS] = core::array::from_fn(|i| i);
        canonical_slot_order[..num_active_unique].sort_unstable_by(|&a, &b| {
            let seq_a = proj_ctx.chains[rep_chain_indices[a]].residues;
            let seq_b = proj_ctx.chains[rep_chain_indices[b]].residues;
            seq_a.len().cmp(&seq_b.len()).then_with(|| seq_a.cmp(seq_b))
        });

        let pvtax = proj_ctx
            .reader
            .metadata()
            .taxonomy()
            .map(std::sync::Arc::as_ref);
        let operon_gate = classify_operon_taxonomy_eligibility(pvtax, sp.tax_id);
        let present_chains = u32::from(sp.present_chains).max(1);

        Self {
            num_active_unique,
            present_chains,
            unique_indices,
            rep_chain_indices,
            slot_multiplicities,
            canonical_slot_order,
            operon_gate,
        }
    }

    #[inline]
    fn slot_for_unique(&self, u_idx: usize) -> Option<usize> {
        self.unique_indices[..self.num_active_unique]
            .iter()
            .position(|&u| u == u_idx)
    }
}

#[inline]
fn sanitize_score(v: f32) -> f32 {
    if v.is_finite() { v } else { f32::NEG_INFINITY }
}

#[derive(Copy, Clone)]
struct AssignmentScoreKey {
    combined_score: f32,
    weighted_true_pct: u32,
    weighted_pre_pct: u32,
    operon_span_diameter: Option<u64>,
    canonical_seq_ids: [u32; MAX_PAIRING_CHAINS],
    assignment: [usize; MAX_PAIRING_CHAINS],
}

fn eval_assignment_operon_span<S: VaultStorage>(
    proj_ctx: &RowProjectionContext<'_, S>,
    plan: &ActiveUniqueSpeciesPlan,
    scored_cands: &[ScoredChainCandidate],
    assignment: &[usize; MAX_PAIRING_CHAINS],
) -> u64 {
    if !(2..=MAX_PAIRING_CHAINS).contains(&plan.num_active_unique) {
        return u64::MAX;
    }
    let first_cand = scored_cands[assignment[0]].cand;
    let mut dense = [first_cand; MAX_PAIRING_CHAINS];
    for slot in 0..plan.num_active_unique {
        dense[slot] = scored_cands[assignment[slot]].cand;
    }
    compute_operon_span_diameter(
        &dense[..plan.num_active_unique],
        Some(proj_ctx.reader.metadata()),
    )
}

fn is_candidate_assignment_better<S: VaultStorage>(
    proj_ctx: &RowProjectionContext<'_, S>,
    plan: &ActiveUniqueSpeciesPlan,
    scored_cands: &[ScoredChainCandidate],
    best: &mut AssignmentScoreKey,
    cand: &mut AssignmentScoreKey,
) -> bool {
    let ord = sanitize_score(cand.combined_score)
        .total_cmp(&sanitize_score(best.combined_score))
        .then_with(|| cand.weighted_true_pct.cmp(&best.weighted_true_pct))
        .then_with(|| cand.weighted_pre_pct.cmp(&best.weighted_pre_pct));
    match ord {
        std::cmp::Ordering::Greater => return true,
        std::cmp::Ordering::Less => return false,
        std::cmp::Ordering::Equal => {}
    }

    if plan.operon_gate.is_eligible() {
        let best_span = *best.operon_span_diameter.get_or_insert_with(|| {
            eval_assignment_operon_span(proj_ctx, plan, scored_cands, &best.assignment)
        });
        let cand_span = *cand.operon_span_diameter.get_or_insert_with(|| {
            eval_assignment_operon_span(proj_ctx, plan, scored_cands, &cand.assignment)
        });
        match cand_span.cmp(&best_span) {
            std::cmp::Ordering::Less => return true,
            std::cmp::Ordering::Greater => return false,
            std::cmp::Ordering::Equal => {}
        }
    }

    cand.canonical_seq_ids[..plan.num_active_unique]
        < best.canonical_seq_ids[..plan.num_active_unique]
}

fn build_assignment_score_key(
    plan: &ActiveUniqueSpeciesPlan,
    scored_cands: &[ScoredChainCandidate],
    assignment: [usize; MAX_PAIRING_CHAINS],
    pmi_bonus: f32,
) -> AssignmentScoreKey {
    let mut weighted_bsr = 0.0f32;
    let mut weighted_true_pct = 0u32;
    let mut weighted_pre_pct = 0u32;
    let mut canonical_seq_ids = [u32::MAX; MAX_PAIRING_CHAINS];

    // Accumulate strictly in `canonical_slot_order` so `f32` addition is bit-identical across all
    // $M!$ FASTA chain permutations (`INV-PARALOG-SCORE-4`).
    for (d, &slot) in plan.canonical_slot_order[..plan.num_active_unique]
        .iter()
        .enumerate()
    {
        let sc = scored_cands[assignment[slot]];
        let mult = plan.slot_multiplicities[slot];
        #[expect(
            clippy::cast_precision_loss,
            reason = "chain multiplicity <= MAX_PAIRING_CHAINS (32) fits exactly in f32"
        )]
        {
            weighted_bsr += sanitize_score(sc.bsr_100) * (mult as f32);
        }
        weighted_true_pct = weighted_true_pct.saturating_add(u32::from(sc.true_pct_id) * mult);
        weighted_pre_pct = weighted_pre_pct.saturating_add(u32::from(sc.cand.pct_id) * mult);
        canonical_seq_ids[d] = sc.cand.seq_id.get();
    }
    #[expect(
        clippy::cast_precision_loss,
        reason = "present_chains <= MAX_PAIRING_CHAINS (32) fits exactly in f32"
    )]
    let mean_bsr = weighted_bsr / (plan.present_chains as f32);
    AssignmentScoreKey {
        combined_score: sanitize_score(mean_bsr + pmi_bonus),
        weighted_true_pct,
        weighted_pre_pct,
        operon_span_diameter: None,
        canonical_seq_ids,
        assignment,
    }
}

fn extract_reference_column_residues_append(a3m_ascii: &[u8], chain_len: usize, out: &mut Vec<u8>) {
    let start = out.len();
    for &b in a3m_ascii {
        if !b.is_ascii_lowercase() {
            let up = b.to_ascii_uppercase();
            let aa = Residue::from_ascii(up).map_or(u8::MAX, Residue::as_u8);
            let idx = if aa < 20 { aa } else { u8::MAX };
            out.push(idx);
            if out.len() - start == chain_len {
                break;
            }
        }
    }
    while out.len() - start < chain_len {
        out.push(u8::MAX);
    }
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
            let mut amb_scratch = AmbiguousDecodeScratch::new(proj_ctx.chains, max_chain_len);
            for sp in chunk {
                resolve_ambiguous_species_row_into(
                    proj_ctx,
                    ambiguous,
                    sp,
                    pmi_model,
                    &mut chunk_slab,
                    &mut row_scratch,
                    &mut amb_scratch,
                )?;
            }
            Ok(chunk_slab)
        })
        .collect()
}

#[derive(Copy, Clone, Default)]
struct Fnv1aBuildHasher;

impl core::hash::BuildHasher for Fnv1aBuildHasher {
    type Hasher = pvault_core::hash::Fnv1a64;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        pvault_core::hash::Fnv1a64::new()
    }
}

/// Closed 1-byte outcome of non-poisoning per-chain ungapped paired row classification
/// (`INV-MSA-PAIR-PERCHAIN-DEDUP-3`, `size_of::<Option<PairedDedupOutcome>>() == 1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum PairedDedupOutcome {
    /// Every present unique chain in the row is strictly unseen across the query and all prior
    /// `PerChainUnique` rows.
    PerChainUnique = 1,
    /// At least one present unique chain was already seen, but the full `(present_chain_mask,
    /// ungapped chains)` joint tuple is strictly unseen (recorded only in `joint_seen`, never
    /// mutating per-chain `seen` sets).
    JointTupleUniqueOnly = 2,
    /// Exact duplicate of the query tuple or a previously recorded joint tuple.
    ExactDuplicate = 3,
}

const _: () = assert!(core::mem::size_of::<Option<PairedDedupOutcome>>() == 1);

#[derive(Copy, Clone)]
struct ArenaSpanNode {
    start: u32,
    len: u32,
    next: u32,
}

/// Flat 1D collision-free ungapped sequence deduplication arena (`INV-MSA-PAIR-PERCHAIN-DEDUP-3`).
///
/// Stores all committed ungapped chain & joint-tuple bytes in one contiguous `Vec<u8>` with
/// intrusive bucket nodes (`0` per-row heap allocations) and exact slice comparison on hash
/// match. Reused identically by `finalize_paired_slab_order_and_cap` and `compute_msa_qc_summary`.
pub(crate) struct UngappedChainArena {
    bytes: Vec<u8>,
    nodes: Vec<ArenaSpanNode>,
    chain_heads: Vec<HashMap<u64, u32, Fnv1aBuildHasher>>,
    joint_heads: HashMap<u64, u32, Fnv1aBuildHasher>,
    scratch_chains: Vec<u8>,
    scratch_joint: Vec<u8>,
}

impl UngappedChainArena {
    /// Appends the ungapped uppercase representation of an A3M chain slice (stripping `-`, `.`,
    /// and ASCII whitespace; uppercasing lowercase insertions; preserving `X` verbatim to match
    /// Boltz-2 `parse_csv` deduplication).
    #[inline]
    pub(crate) fn push_ungapped_upper(a3m_chain: &[u8], out: &mut Vec<u8>) {
        for &b in a3m_chain {
            if b == b'-' || b == b'.' || b.is_ascii_whitespace() {
                continue;
            }
            out.push(b.to_ascii_uppercase());
        }
    }

    /// Creates an arena sized for `num_unique_chains` and pre-seeded with the query chains'
    /// ungapped uppercase sequences (`query_ascii_by_unique[u]` for each `u in 0..num_unique`).
    pub(crate) fn new_seeded<'a>(
        num_unique_chains: usize,
        query_ascii_by_unique: impl Fn(usize) -> &'a [u8],
    ) -> Self {
        let mut arena = Self {
            bytes: Vec::with_capacity(num_unique_chains.saturating_mul(256)),
            nodes: Vec::with_capacity(num_unique_chains.saturating_add(16)),
            chain_heads: (0..num_unique_chains)
                .map(|_| HashMap::with_hasher(Fnv1aBuildHasher))
                .collect(),
            joint_heads: HashMap::with_hasher(Fnv1aBuildHasher),
            scratch_chains: Vec::with_capacity(1024),
            scratch_joint: Vec::with_capacity(1024),
        };
        let mut full_mask = 0u32;
        arena.scratch_joint.clear();
        let mask_placeholder_start = 0usize;
        arena.scratch_joint.extend_from_slice(&0u32.to_le_bytes());
        for u in 0..num_unique_chains {
            let q_seq = query_ascii_by_unique(u);
            arena.scratch_chains.clear();
            Self::push_ungapped_upper(q_seq, &mut arena.scratch_chains);
            if !arena.scratch_chains.is_empty() {
                if u < 32 {
                    full_mask |= 1u32 << u;
                }
                let h = pvault_core::hash::Fnv1a64::hash_bytes(&arena.scratch_chains);
                let slice_start = arena.bytes.len();
                arena.bytes.extend_from_slice(&arena.scratch_chains);
                let slice_len = arena.bytes.len() - slice_start;
                arena.insert_chain_span(u, h, slice_start, slice_len);
                arena.scratch_joint.extend_from_slice(&arena.scratch_chains);
            }
            arena.scratch_joint.push(0u8);
        }
        arena.scratch_joint[mask_placeholder_start..mask_placeholder_start + 4]
            .copy_from_slice(&full_mask.to_le_bytes());
        let jh = pvault_core::hash::Fnv1a64::hash_bytes(&arena.scratch_joint);
        let j_start = arena.bytes.len();
        arena.bytes.extend_from_slice(&arena.scratch_joint);
        let j_len = arena.bytes.len() - j_start;
        arena.insert_joint_span(jh, j_start, j_len);
        arena
    }

    #[inline]
    fn contains_in_map(
        bytes: &[u8],
        nodes: &[ArenaSpanNode],
        map: &HashMap<u64, u32, Fnv1aBuildHasher>,
        hash: u64,
        needle: &[u8],
    ) -> bool {
        let Some(&mut_head) = map.get(&hash) else {
            return false;
        };
        let mut cur = mut_head;
        while cur != u32::MAX {
            let node = nodes[cur as usize];
            let s = node.start as usize;
            let e = s + (node.len as usize);
            if &bytes[s..e] == needle {
                return true;
            }
            cur = node.next;
        }
        false
    }

    fn insert_chain_span(&mut self, u_idx: usize, hash: u64, start: usize, len: usize) {
        let Ok(start_u32) = u32::try_from(start) else {
            return;
        };
        let Ok(len_u32) = u32::try_from(len) else {
            return;
        };
        let Ok(node_idx) = u32::try_from(self.nodes.len()) else {
            return;
        };
        let prev = self.chain_heads[u_idx]
            .insert(hash, node_idx)
            .unwrap_or(u32::MAX);
        self.nodes.push(ArenaSpanNode {
            start: start_u32,
            len: len_u32,
            next: prev,
        });
    }

    fn insert_joint_span(&mut self, hash: u64, start: usize, len: usize) {
        let Ok(start_u32) = u32::try_from(start) else {
            return;
        };
        let Ok(len_u32) = u32::try_from(len) else {
            return;
        };
        let Ok(node_idx) = u32::try_from(self.nodes.len()) else {
            return;
        };
        let prev = self.joint_heads.insert(hash, node_idx).unwrap_or(u32::MAX);
        self.nodes.push(ArenaSpanNode {
            start: start_u32,
            len: len_u32,
            next: prev,
        });
    }

    /// Classifies one paired row non-poisoningly against `chain_heads` and `joint_heads`:
    /// - Evaluates each present unique chain (`u_idx`) ONCE per row (homomer-safe, absent-chain-safe).
    /// - Mutates `chain_heads` strictly when the row is [`PairedDedupOutcome::PerChainUnique`].
    /// - Records [`PairedDedupOutcome::JointTupleUniqueOnly`] strictly in `joint_heads`.
    pub(crate) fn classify_and_record_non_poisoning<'a>(
        &mut self,
        present_chain_mask: u32,
        chain_unique_seq_indices: &[usize],
        chain_seq_at: impl Fn(usize) -> &'a [u8],
    ) -> PairedDedupOutcome {
        let num_unique = self.chain_heads.len().min(MAX_PAIRING_CHAINS);
        let mut rep_chain_for_unique: [Option<usize>; MAX_PAIRING_CHAINS] =
            [None; MAX_PAIRING_CHAINS];
        for (c_idx, &u_idx) in chain_unique_seq_indices.iter().enumerate() {
            if c_idx < 32
                && (present_chain_mask & (1u32 << c_idx)) != 0
                && u_idx < num_unique
                && rep_chain_for_unique[u_idx].is_none()
            {
                rep_chain_for_unique[u_idx] = Some(c_idx);
            }
        }

        self.scratch_chains.clear();
        self.scratch_joint.clear();
        let mut unique_present_mask = 0u32;
        self.scratch_joint.extend_from_slice(&0u32.to_le_bytes());

        let mut spans: [(usize, usize, u64); MAX_PAIRING_CHAINS] = [(0, 0, 0); MAX_PAIRING_CHAINS];
        let mut all_present_unique_unseen = true;
        let mut any_non_empty_chain = false;

        for u_idx in 0..num_unique {
            if let Some(c_idx) = rep_chain_for_unique[u_idx] {
                let s = self.scratch_chains.len();
                Self::push_ungapped_upper(chain_seq_at(c_idx), &mut self.scratch_chains);
                let e = self.scratch_chains.len();
                if e > s {
                    any_non_empty_chain = true;
                    unique_present_mask |= 1u32 << u_idx;
                    let slice = &self.scratch_chains[s..e];
                    let h = pvault_core::hash::Fnv1a64::hash_bytes(slice);
                    spans[u_idx] = (s, e, h);
                    if Self::contains_in_map(
                        &self.bytes,
                        &self.nodes,
                        &self.chain_heads[u_idx],
                        h,
                        slice,
                    ) {
                        all_present_unique_unseen = false;
                    }
                    self.scratch_joint.extend_from_slice(slice);
                }
            }
            self.scratch_joint.push(0u8);
        }
        if !any_non_empty_chain {
            return PairedDedupOutcome::ExactDuplicate;
        }
        self.scratch_joint[0..4].copy_from_slice(&unique_present_mask.to_le_bytes());
        let jh = pvault_core::hash::Fnv1a64::hash_bytes(&self.scratch_joint);

        if all_present_unique_unseen {
            for (u_idx, &(s, e, h)) in spans.iter().enumerate().take(num_unique) {
                if e > s {
                    let dst_start = self.bytes.len();
                    self.bytes.extend_from_slice(&self.scratch_chains[s..e]);
                    let dst_len = self.bytes.len() - dst_start;
                    self.insert_chain_span(u_idx, h, dst_start, dst_len);
                }
            }
            if !Self::contains_in_map(
                &self.bytes,
                &self.nodes,
                &self.joint_heads,
                jh,
                &self.scratch_joint,
            ) {
                let j_start = self.bytes.len();
                self.bytes.extend_from_slice(&self.scratch_joint);
                let j_len = self.bytes.len() - j_start;
                self.insert_joint_span(jh, j_start, j_len);
            }
            return PairedDedupOutcome::PerChainUnique;
        }

        if Self::contains_in_map(
            &self.bytes,
            &self.nodes,
            &self.joint_heads,
            jh,
            &self.scratch_joint,
        ) {
            return PairedDedupOutcome::ExactDuplicate;
        }
        let j_start = self.bytes.len();
        self.bytes.extend_from_slice(&self.scratch_joint);
        let j_len = self.bytes.len() - j_start;
        self.insert_joint_span(jh, j_start, j_len);
        PairedDedupOutcome::JointTupleUniqueOnly
    }
}

/// Computes canonical chain ordering sorted by `(residues.len(), residues)` so paired row
/// tie-breaking is 100% invariant to all $M!$ FASTA chain permutations (`INV-PARALOG-SCORE-4`).
fn canonical_chain_order(chains: &[ChainQuery<'_>]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..chains.len()).collect();
    order.sort_unstable_by(|&a, &b| {
        chains[a]
            .residues
            .len()
            .cmp(&chains[b].residues.len())
            .then_with(|| chains[a].residues.cmp(chains[b].residues))
    });
    order
}

/// Computes per-row minimum canonical (`X`-excluded) coverage (`0..=100`) across all present chains.
pub(crate) fn compute_paired_row_min_chain_qcov(
    slab: &PairedMsaSlab,
    row_idx: usize,
    chain_lens: &[usize],
) -> u8 {
    let mask = slab.rows[row_idx].present_chain_mask;
    let mut min_cov = 100u8;
    let mut any_present = false;
    for (c_idx, &q_len) in chain_lens.iter().enumerate() {
        if c_idx >= 32 || (mask & (1u32 << c_idx)) == 0 || q_len == 0 {
            continue;
        }
        any_present = true;
        let obs = count_observed_a3m_match_cols(slab.row_chain_seq(row_idx, c_idx));
        let cov = u8::try_from((obs.saturating_mul(100) / q_len).min(100)).unwrap_or(100);
        min_cov = min_cov.min(cov);
    }
    if any_present { min_cov } else { 0 }
}

fn cmp_paired_rows_canonical(
    slab: &PairedMsaSlab,
    canon_order: &[usize],
    min_qcov: Option<&[u8]>,
    ia: usize,
    ib: usize,
) -> std::cmp::Ordering {
    let a = &slab.rows[ia];
    let b = &slab.rows[ib];
    let primary = if let Some(qcovs) = min_qcov {
        (qcovs[ib] >= 50)
            .cmp(&(qcovs[ia] >= 50))
            .then_with(|| b.present_chains.cmp(&a.present_chains))
            .then_with(|| b.mean_pct_id.get().cmp(&a.mean_pct_id.get()))
            .then_with(|| qcovs[ib].cmp(&qcovs[ia]))
            .then_with(|| a.tax_id.cmp(&b.tax_id))
    } else {
        b.present_chains
            .cmp(&a.present_chains)
            .then_with(|| b.mean_pct_id.get().cmp(&a.mean_pct_id.get()))
            .then_with(|| a.tax_id.cmp(&b.tax_id))
    };
    if primary != std::cmp::Ordering::Equal {
        return primary;
    }
    let ids_a = slab.row_member_seq_ids(ia);
    let ids_b = slab.row_member_seq_ids(ib);
    for &c_idx in canon_order {
        let sa = ids_a.get(c_idx).copied().flatten().map(SeqId::get);
        let sb = ids_b.get(c_idx).copied().flatten().map(SeqId::get);
        let ord = sa.cmp(&sb);
        if ord != std::cmp::Ordering::Equal {
            return ord;
        }
    }
    for &c_idx in canon_order {
        let ord = slab
            .row_chain_seq(ia, c_idx)
            .cmp(slab.row_chain_seq(ib, c_idx));
        if ord != std::cmp::Ordering::Equal {
            return ord;
        }
    }
    ia.cmp(&ib)
}

fn front_load_paired_rows_by_present_tier(
    slab: &PairedMsaSlab,
    total_q_len: usize,
    indices: &[usize],
    cap: usize,
) -> Vec<usize> {
    let mut tiered = Vec::with_capacity(indices.len().min(cap));
    let mut pos = 0usize;
    while pos < indices.len() && tiered.len() < cap {
        let tier_present = slab.rows[indices[pos]].present_chains;
        let mut end = pos + 1;
        while end < indices.len() && slab.rows[indices[end]].present_chains == tier_present {
            end += 1;
        }
        let tier_indices = indices[pos..end].to_vec();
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

fn select_filtered_paired_indices(
    chains: &[ChainQuery<'_>],
    chain_plan: &ColabFoldChainPlan,
    slab: &PairedMsaSlab,
    total_q_len: usize,
    canon_order: &[usize],
    cap: usize,
) -> Vec<usize> {
    let n = slab.rows.len();
    let chain_lens: Vec<usize> = chains.iter().map(|c| c.residues.len()).collect();
    let min_qcov: Vec<u8> = (0..n)
        .map(|r| compute_paired_row_min_chain_qcov(slab, r, &chain_lens))
        .collect();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_unstable_by(|&ia, &ib| {
        cmp_paired_rows_canonical(slab, canon_order, Some(&min_qcov), ia, ib)
    });

    let unique_reps = chain_plan.unique_rep_chain_indices();
    let unique_queries: Vec<Vec<u8>> = unique_reps
        .iter()
        .map(|&rep| {
            chains[rep]
                .residues
                .iter()
                .map(|r| r.to_ascii_upper())
                .collect()
        })
        .collect();
    let chain_unique_indices = chain_plan.chain_unique_seq_indices();
    let mut arena = UngappedChainArena::new_seeded(unique_reps.len(), |u| &unique_queries[u]);

    // Phase 1 (`min_chain_qcov >= 50` only): strictly non-poisoning per-chain ungapped dedup.
    let split_pos = order.partition_point(|&idx| min_qcov[idx] >= 50);
    let (ge_50, lt_50) = order.split_at(split_pos);
    let mut primary_unique_ge_50 = Vec::with_capacity(ge_50.len());
    let mut joint_backfill_ge_50 = Vec::new();
    for &row_idx in ge_50 {
        match arena.classify_and_record_non_poisoning(
            slab.rows[row_idx].present_chain_mask,
            &chain_unique_indices,
            |c_idx| slab.row_chain_seq(row_idx, c_idx),
        ) {
            PairedDedupOutcome::PerChainUnique => primary_unique_ge_50.push(row_idx),
            PairedDedupOutcome::JointTupleUniqueOnly => joint_backfill_ge_50.push(row_idx),
            PairedDedupOutcome::ExactDuplicate => {}
        }
    }

    // Phase 2: sparse fallback strictly iff Phase 1 yields fewer than `64.min(cap)` rows.
    let sparse_target = MIN_PMI_SEED_ROWS.min(cap);
    let mut backfill = Vec::new();
    if primary_unique_ge_50.len() < sparse_target {
        let need = sparse_target - primary_unique_ge_50.len();
        if primary_unique_ge_50
            .len()
            .saturating_add(joint_backfill_ge_50.len())
            >= sparse_target
        {
            backfill.extend(joint_backfill_ge_50.into_iter().take(need));
        } else {
            let mut primary_unique_lt_50 = Vec::new();
            let mut joint_backfill_lt_50 = Vec::new();
            for &row_idx in lt_50 {
                match arena.classify_and_record_non_poisoning(
                    slab.rows[row_idx].present_chain_mask,
                    &chain_unique_indices,
                    |c_idx| slab.row_chain_seq(row_idx, c_idx),
                ) {
                    PairedDedupOutcome::PerChainUnique => primary_unique_lt_50.push(row_idx),
                    PairedDedupOutcome::JointTupleUniqueOnly => joint_backfill_lt_50.push(row_idx),
                    PairedDedupOutcome::ExactDuplicate => {}
                }
            }
            for src in [
                joint_backfill_ge_50,
                primary_unique_lt_50,
                joint_backfill_lt_50,
            ] {
                let rem = need.saturating_sub(backfill.len());
                if rem == 0 {
                    break;
                }
                backfill.extend(src.into_iter().take(rem));
            }
        }
    }

    // Partitioned front-loading: front-load strictly within `primary_unique_ge_50`, appending
    // any sparse backfill rows strictly afterward (zero priority inversion).
    let mut ordered =
        front_load_paired_rows_by_present_tier(slab, total_q_len, &primary_unique_ge_50, cap);
    let rem = cap.saturating_sub(ordered.len());
    if rem > 0 && !backfill.is_empty() {
        ordered.extend(backfill.into_iter().take(rem));
    }
    ordered
}

pub(super) fn finalize_paired_slab_order_and_cap(
    chains: &[ChainQuery<'_>],
    chain_plan: &ColabFoldChainPlan,
    slab: &mut PairedMsaSlab,
    total_q_len: usize,
    filter_mode: ColabFoldFilterMode,
    cap: usize,
) {
    let stride = usize::from(slab.num_chains);
    if cap == 0 {
        slab.rows.clear();
        slab.member_seq_ids.clear();
        slab.row_chain_seq_ends.clear();
        return;
    }
    let n = slab.rows.len();
    if n == 0 {
        return;
    }
    let canon_order = canonical_chain_order(chains);
    let ordered: Vec<usize> = match filter_mode {
        ColabFoldFilterMode::NoFilter => {
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_unstable_by(|&ia, &ib| {
                cmp_paired_rows_canonical(slab, &canon_order, None, ia, ib)
            });
            order.truncate(cap);
            order
        }
        ColabFoldFilterMode::Filtered => {
            select_filtered_paired_indices(chains, chain_plan, slab, total_q_len, &canon_order, cap)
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

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum CandidateOverlapPolicy {
    TransitiveOnly,
    AllowDirectPssmRescue,
}

#[derive(Copy, Clone)]
struct CandidateProjectionTarget {
    rep_chain_idx: usize,
    u_idx: usize,
    cand: ChainTaxCandidate,
    need_ref_cols: bool,
    overlap_policy: CandidateOverlapPolicy,
}

fn project_single_ambiguous_candidate<S: VaultStorage>(
    proj_ctx: &RowProjectionContext<'_, S>,
    target: CandidateProjectionTarget,
    amb_scratch: &mut AmbiguousDecodeScratch,
    direct_a3m: &mut Vec<u8>,
) -> anyhow::Result<Option<ScoredChainCandidate>> {
    let q_res = proj_ctx.chains[target.rep_chain_idx].residues;
    let cand = target.cand;
    let u_idx = target.u_idx;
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

    let a3m_start = amb_scratch.cand_a3m_buf.len();
    let seq_len_aa = proj_ctx
        .view
        .seq_entry(cand.seq_id)
        .map_or(0, |e| e.seq_len);
    let mut row_span = project_clip_and_maybe_realign_member_into(
        &MemberProjectionSpec {
            reader: proj_ctx.reader,
            tctx: &tctx,
            seq_id: cand.seq_id,
            seq_len: seq_len_aa,
            realign_pssm: None,
            domain_span: None,
            post_guard: RealignPostGuard::None,
        },
        &mut amb_scratch.cand_a3m_buf,
        direct_a3m,
    )?;

    let mut realign_state = RealignmentState::TransitiveOnly;
    if !passes_paired_member_quality_guard(
        q_res,
        &amb_scratch.cand_a3m_buf[a3m_start..],
        proj_ctx.filter_mode,
    ) {
        if target.overlap_policy == CandidateOverlapPolicy::AllowDirectPssmRescue
            && cand.seq_id.get() != meta.first_seq_id
            && let Some(pssm) = proj_ctx.unique_pssms.get(u_idx).copied().flatten()
        {
            let _ = realign_projected_member_if_beneficial(
                &DirectPssmRealignSpec {
                    reader: proj_ctx.reader,
                    tctx: &tctx,
                    pssm,
                    domain_span: None,
                    seq_id: cand.seq_id,
                    seq_len: seq_len_aa,
                    post_guard: proj_ctx.paired_realign_guard(),
                },
                &mut amb_scratch.cand_a3m_buf,
                a3m_start,
                &mut row_span,
                direct_a3m,
            );
            realign_state = RealignmentState::DirectPssmRealigned;
        }
        if !passes_paired_member_quality_guard(
            q_res,
            &amb_scratch.cand_a3m_buf[a3m_start..],
            proj_ctx.filter_mode,
        ) {
            amb_scratch.cand_a3m_buf.truncate(a3m_start);
            return Ok(None);
        }
    }

    let a3m_end = amb_scratch.cand_a3m_buf.len();
    let (bsr_100, true_pct_id) =
        score_projected_a3m_blosum62_bsr(q_res, &amb_scratch.cand_a3m_buf[a3m_start..a3m_end]);
    let (ref_cols_start, ref_cols_end) = if target.need_ref_cols {
        let rc_start = amb_scratch.ref_cols_pool.len();
        extract_reference_column_residues_append(
            &amb_scratch.cand_a3m_buf[a3m_start..a3m_end],
            q_res.len(),
            &mut amb_scratch.ref_cols_pool,
        );
        (rc_start, amb_scratch.ref_cols_pool.len())
    } else {
        (0, 0)
    };

    Ok(Some(ScoredChainCandidate {
        cand,
        a3m_start,
        a3m_end,
        ref_cols_start,
        ref_cols_end,
        row_span,
        bsr_100,
        true_pct_id,
        realign_state,
    }))
}

fn decode_and_score_ambiguous_slots<S: VaultStorage>(
    proj_ctx: &RowProjectionContext<'_, S>,
    ambiguous: &AmbiguousSpeciesCsr,
    plan: &ActiveUniqueSpeciesPlan,
    species_idx: u32,
    need_ref_cols: bool,
    amb_scratch: &mut AmbiguousDecodeScratch,
    direct_a3m: &mut Vec<u8>,
) -> anyhow::Result<bool> {
    amb_scratch.reset_species();
    let t_range = ambiguous.tuple_range(species_idx);

    for slot in 0..plan.num_active_unique {
        let rep_c = plan.rep_chain_indices[slot];
        let u_idx = plan.unique_indices[slot];
        amb_scratch.distinct_cands.clear();
        for t_idx in t_range.clone() {
            if let Some(cand) = ambiguous.tuple_slice(t_idx).get(rep_c).copied().flatten() {
                amb_scratch.distinct_cands.push(cand);
            }
        }
        amb_scratch.distinct_cands.sort_unstable_by(|a, b| {
            a.seq_id
                .get()
                .cmp(&b.seq_id.get())
                .then_with(|| b.pct_id.cmp(&a.pct_id))
                .then_with(|| a.cluster_id.cmp(&b.cluster_id))
        });
        amb_scratch.distinct_cands.dedup_by_key(|c| c.seq_id);

        let slot_start = amb_scratch.scored_cands.len();
        let n_distinct = amb_scratch.distinct_cands.len();
        for i in 0..n_distinct {
            let cand = amb_scratch.distinct_cands[i];
            if let Some(scored) = project_single_ambiguous_candidate(
                proj_ctx,
                CandidateProjectionTarget {
                    rep_chain_idx: rep_c,
                    u_idx,
                    cand,
                    need_ref_cols,
                    overlap_policy: CandidateOverlapPolicy::TransitiveOnly,
                },
                amb_scratch,
                direct_a3m,
            )? {
                amb_scratch.scored_cands.push(scored);
            }
        }
        // Only invoke expensive direct Gotoh PSSM overlap-rescue when ZERO candidates in the slot
        // passed fast transitive overlap, keeping normal scoring strictly Gotoh-free.
        if amb_scratch.scored_cands.len() == slot_start {
            for i in 0..n_distinct {
                let cand = amb_scratch.distinct_cands[i];
                if let Some(scored) = project_single_ambiguous_candidate(
                    proj_ctx,
                    CandidateProjectionTarget {
                        rep_chain_idx: rep_c,
                        u_idx,
                        cand,
                        need_ref_cols,
                        overlap_policy: CandidateOverlapPolicy::AllowDirectPssmRescue,
                    },
                    amb_scratch,
                    direct_a3m,
                )? {
                    amb_scratch.scored_cands.push(scored);
                }
            }
        }
        let slot_end = amb_scratch.scored_cands.len();
        if slot_end == slot_start {
            return Ok(false);
        }
        amb_scratch.scored_cands[slot_start..slot_end].sort_unstable_by(|a, b| {
            sanitize_score(b.bsr_100)
                .total_cmp(&sanitize_score(a.bsr_100))
                .then_with(|| b.true_pct_id.cmp(&a.true_pct_id))
                .then_with(|| b.cand.pct_id.cmp(&a.cand.pct_id))
                .then_with(|| a.cand.seq_id.get().cmp(&b.cand.seq_id.get()))
        });
        amb_scratch.slot_ranges[slot] = (slot_start, slot_end);
    }

    Ok(true)
}

struct BsrDisjointSearch<'a, S: VaultStorage> {
    proj_ctx: &'a RowProjectionContext<'a, S>,
    plan: &'a ActiveUniqueSpeciesPlan,
    amb_scratch: &'a AmbiguousDecodeScratch,
    suffix_max_weighted_bsr: [f32; MAX_PAIRING_CHAINS + 1],
    assigned: [usize; MAX_PAIRING_CHAINS],
    nodes_visited: usize,
    best: Option<AssignmentScoreKey>,
}

impl<S: VaultStorage> BsrDisjointSearch<'_, S> {
    fn search(&mut self, depth: usize, cur_weighted_bsr: f32) {
        if self.nodes_visited >= MAX_DISJOINT_ASSIGN_NODES {
            return;
        }
        self.nodes_visited += 1;

        if let Some(best) = &self.best {
            #[expect(
                clippy::cast_precision_loss,
                reason = "present_chains <= MAX_PAIRING_CHAINS (32) fits exactly in f32"
            )]
            let max_possible_mean = (cur_weighted_bsr + self.suffix_max_weighted_bsr[depth])
                / (self.plan.present_chains as f32);
            if max_possible_mean + 1e-3 < best.combined_score {
                return;
            }
        }

        if depth == self.plan.num_active_unique {
            let mut key = build_assignment_score_key(
                self.plan,
                &self.amb_scratch.scored_cands,
                self.assigned,
                0.0,
            );
            match &mut self.best {
                None => self.best = Some(key),
                Some(best) => {
                    if is_candidate_assignment_better(
                        self.proj_ctx,
                        self.plan,
                        &self.amb_scratch.scored_cands,
                        best,
                        &mut key,
                    ) {
                        *best = key;
                    }
                }
            }
            return;
        }

        let slot = self.plan.canonical_slot_order[depth];
        let (s, e) = self.amb_scratch.slot_ranges[slot];
        #[expect(
            clippy::cast_precision_loss,
            reason = "slot multiplicity <= MAX_PAIRING_CHAINS (32) fits exactly in f32"
        )]
        let mult_f = self.plan.slot_multiplicities[slot] as f32;

        for cand_idx in s..e {
            if self.nodes_visited >= MAX_DISJOINT_ASSIGN_NODES {
                break;
            }
            let seq_id = self.amb_scratch.scored_cands[cand_idx].cand.seq_id;
            if self.is_seq_id_assigned(seq_id, depth) {
                continue;
            }
            self.assigned[slot] = cand_idx;
            let next_bsr = cur_weighted_bsr
                + sanitize_score(self.amb_scratch.scored_cands[cand_idx].bsr_100) * mult_f;
            self.search(depth + 1, next_bsr);
        }
    }

    #[inline]
    fn is_seq_id_assigned(&self, seq_id: SeqId, depth: usize) -> bool {
        for d in 0..depth {
            let prev_slot = self.plan.canonical_slot_order[d];
            if self.amb_scratch.scored_cands[self.assigned[prev_slot]]
                .cand
                .seq_id
                == seq_id
            {
                return true;
            }
        }
        false
    }
}

fn find_bsr_optimal_disjoint_assignment<S: VaultStorage>(
    proj_ctx: &RowProjectionContext<'_, S>,
    plan: &ActiveUniqueSpeciesPlan,
    amb_scratch: &AmbiguousDecodeScratch,
) -> Option<[usize; MAX_PAIRING_CHAINS]> {
    let n = plan.num_active_unique;
    if n == 0 {
        return None;
    }

    // Fast O(U) path when top-1 BSR candidates across slots are pairwise distinct and no slot has
    // a prokaryotic exact-(bsr, true_pct, pre_pct) tie at top-1.
    let mut fast_assign = [0usize; MAX_PAIRING_CHAINS];
    let mut fast_ok = true;
    for slot in 0..n {
        let (s, e) = amb_scratch.slot_ranges[slot];
        let top = amb_scratch.scored_cands[s];
        if plan.operon_gate.is_eligible() && s + 1 < e {
            let next = amb_scratch.scored_cands[s + 1];
            if sanitize_score(next.bsr_100).to_bits() == sanitize_score(top.bsr_100).to_bits()
                && next.true_pct_id == top.true_pct_id
                && next.cand.pct_id == top.cand.pct_id
            {
                fast_ok = false;
                break;
            }
        }
        for prev in 0..slot {
            if amb_scratch.scored_cands[fast_assign[prev]].cand.seq_id == top.cand.seq_id {
                fast_ok = false;
                break;
            }
        }
        if !fast_ok {
            break;
        }
        fast_assign[slot] = s;
    }
    if fast_ok {
        return Some(fast_assign);
    }

    let mut suffix_max = [0.0f32; MAX_PAIRING_CHAINS + 1];
    for d in (0..n).rev() {
        let slot = plan.canonical_slot_order[d];
        let top_bsr =
            sanitize_score(amb_scratch.scored_cands[amb_scratch.slot_ranges[slot].0].bsr_100);
        #[expect(
            clippy::cast_precision_loss,
            reason = "slot multiplicity <= MAX_PAIRING_CHAINS (32) fits exactly in f32"
        )]
        {
            suffix_max[d] = suffix_max[d + 1] + top_bsr * (plan.slot_multiplicities[slot] as f32);
        }
    }

    let mut searcher = BsrDisjointSearch {
        proj_ctx,
        plan,
        amb_scratch,
        suffix_max_weighted_bsr: suffix_max,
        assigned: [0usize; MAX_PAIRING_CHAINS],
        nodes_visited: 0,
        best: None,
    };
    searcher.search(0, 0.0);
    searcher.best.map(|b| b.assignment)
}

fn score_assignment_with_pmi<S: VaultStorage>(
    proj_ctx: &RowProjectionContext<'_, S>,
    plan: &ActiveUniqueSpeciesPlan,
    model: &InterChainPmiModel,
    assignment: [usize; MAX_PAIRING_CHAINS],
    amb_scratch: &mut AmbiguousDecodeScratch,
) -> AssignmentScoreKey {
    let num_chains = proj_ctx.chains.len().min(MAX_PAIRING_CHAINS);
    for c_idx in 0..num_chains {
        let u_idx = proj_ctx.chain_plan.unique_seq_idx(c_idx);
        let Some(slot) = plan.slot_for_unique(u_idx) else {
            continue;
        };
        let sc = amb_scratch.scored_cands[assignment[slot]];
        let col_off = amb_scratch.chain_col_offsets[c_idx];
        let src = &amb_scratch.ref_cols_pool[sc.ref_cols_start..sc.ref_cols_end];
        amb_scratch.concat_ref_cols[col_off..col_off + src.len()].copy_from_slice(src);
    }
    let pmi_score = model.score_concatenated_row(&amb_scratch.concat_ref_cols);
    build_assignment_score_key(
        plan,
        &amb_scratch.scored_cands,
        assignment,
        pmi_score * PMI_LOG_ODDS_WEIGHT_PCT_PER_BIT,
    )
}

fn rerank_disjoint_assignments_with_pmi<S: VaultStorage>(
    proj_ctx: &RowProjectionContext<'_, S>,
    plan: &ActiveUniqueSpeciesPlan,
    model: &InterChainPmiModel,
    base_assignment: [usize; MAX_PAIRING_CHAINS],
    amb_scratch: &mut AmbiguousDecodeScratch,
) -> [usize; MAX_PAIRING_CHAINS] {
    // Reset full `concat_ref_cols` to `u8::MAX` per species so absent chains under `Greedy`
    // never observe stale residue bytes from earlier species in the Rayon chunk (`INV-PARALOG-SCORE-3`).
    amb_scratch.concat_ref_cols.clear();
    amb_scratch
        .concat_ref_cols
        .resize(amb_scratch.total_q_len, u8::MAX);

    // Unconditionally seed with the globally BSR-optimal disjoint base tuple so neutral `PMI == 0`
    // matches `pmi_model.is_none()` identically (`INV-PARALOG-SCORE-2`).
    let mut best = score_assignment_with_pmi(proj_ctx, plan, model, base_assignment, amb_scratch);

    if plan.num_active_unique == 2 {
        let (s0, e0) = amb_scratch.slot_ranges[0];
        let (s1, e1) = amb_scratch.slot_ranges[1];
        let lim0 = (s0 + MAX_PMI_RERANK_PER_CHAIN).min(e0);
        let lim1 = (s1 + MAX_PMI_RERANK_PER_CHAIN).min(e1);
        for i0 in s0..lim0 {
            let sid0 = amb_scratch.scored_cands[i0].cand.seq_id;
            for i1 in s1..lim1 {
                if amb_scratch.scored_cands[i1].cand.seq_id == sid0 {
                    continue;
                }
                let mut cand_assign = base_assignment;
                cand_assign[0] = i0;
                cand_assign[1] = i1;
                if cand_assign[..2] == base_assignment[..2] {
                    continue;
                }
                let mut cand_key =
                    score_assignment_with_pmi(proj_ctx, plan, model, cand_assign, amb_scratch);
                if is_candidate_assignment_better(
                    proj_ctx,
                    plan,
                    &amb_scratch.scored_cands,
                    &mut best,
                    &mut cand_key,
                ) {
                    best = cand_key;
                }
            }
        }
        return best.assignment;
    }

    for &slot in &plan.canonical_slot_order[..plan.num_active_unique] {
        let (s, e) = amb_scratch.slot_ranges[slot];
        let lim = (s + MAX_PMI_RERANK_PER_CHAIN).min(e);
        for alt_idx in s..lim {
            if alt_idx == base_assignment[slot] {
                continue;
            }
            let alt_sid = amb_scratch.scored_cands[alt_idx].cand.seq_id;
            let collides = (0..plan.num_active_unique).any(|other| {
                other != slot
                    && amb_scratch.scored_cands[base_assignment[other]].cand.seq_id == alt_sid
            });
            if collides {
                continue;
            }
            let mut cand_assign = base_assignment;
            cand_assign[slot] = alt_idx;
            let mut cand_key =
                score_assignment_with_pmi(proj_ctx, plan, model, cand_assign, amb_scratch);
            if is_candidate_assignment_better(
                proj_ctx,
                plan,
                &amb_scratch.scored_cands,
                &mut best,
                &mut cand_key,
            ) {
                best = cand_key;
            }
        }
    }
    best.assignment
}

fn emit_single_winning_chain<S: VaultStorage>(
    proj_ctx: &RowProjectionContext<'_, S>,
    chain_idx: usize,
    u_idx: usize,
    winner: ScoredChainCandidate,
    cand_a3m_buf: &[u8],
    out_slab: &mut PairedMsaSlab,
    row_scratch: &mut TupleRowScratch,
) -> anyhow::Result<EmittedRowSpan> {
    if let Some(prior) = row_scratch.find_prior_copy(u_idx, winner.cand.seq_id) {
        out_slab
            .buf
            .extend_from_within(prior.buf_start..prior.buf_end);
        return Ok(prior.row_span);
    }

    let q_res = proj_ctx.chains[chain_idx].residues;
    let chain_seq_start = out_slab.buf.len();
    let trans_slice = &cand_a3m_buf[winner.a3m_start..winner.a3m_end];
    out_slab.buf.extend_from_slice(trans_slice);
    let mut span = winner.row_span;

    if winner.realign_state == RealignmentState::TransitiveOnly {
        let meta: RawClusterMeta = ctx_meta(proj_ctx.view, winner.cand.cluster_id)?;
        if winner.cand.seq_id.get() != meta.first_seq_id
            && let Some(pssm) = proj_ctx.unique_pssms.get(u_idx).copied().flatten()
        {
            let (profile, q_to_c, block_bytes) = proj_ctx
                .cluster_cache
                .get(&(u_idx, winner.cand.cluster_id))
                .ok_or_else(|| anyhow::anyhow!("Missing cached cluster state"))?;
            let tctx = TransitiveQueryContext {
                cluster_id: winner.cand.cluster_id,
                meta: &meta,
                profile,
                query: q_res,
                q_to_c,
                block_bytes,
            };
            let seq_len_aa = proj_ctx
                .view
                .seq_entry(winner.cand.seq_id)
                .map_or(0, |e| e.seq_len);
            let _ = realign_projected_member_if_beneficial(
                &DirectPssmRealignSpec {
                    reader: proj_ctx.reader,
                    tctx: &tctx,
                    pssm,
                    domain_span: None,
                    seq_id: winner.cand.seq_id,
                    seq_len: seq_len_aa,
                    post_guard: proj_ctx.paired_realign_guard(),
                },
                &mut out_slab.buf,
                chain_seq_start,
                &mut span,
                &mut row_scratch.direct_a3m,
            );
        }
    }

    row_scratch.record_copy(ProjectedCopyCacheEntry {
        unique_seq_idx: u_idx,
        seq_id: winner.cand.seq_id,
        buf_start: chain_seq_start,
        buf_end: out_slab.buf.len(),
        row_span: span,
    });
    Ok(span)
}

fn emit_winning_ambiguous_assignment<S: VaultStorage>(
    proj_ctx: &RowProjectionContext<'_, S>,
    sp: &AmbiguousSpeciesMeta,
    plan: &ActiveUniqueSpeciesPlan,
    winning_assignment: [usize; MAX_PAIRING_CHAINS],
    amb_scratch: &AmbiguousDecodeScratch,
    out_slab: &mut PairedMsaSlab,
    row_scratch: &mut TupleRowScratch,
) -> anyhow::Result<()> {
    let num_chains = proj_ctx.chains.len().min(MAX_PAIRING_CHAINS);
    row_scratch.row_spans.clear();
    row_scratch.projected_copy_count = 0;

    let seq_start = out_slab.buf.len();
    let ends_start = out_slab.row_chain_seq_ends.len();
    let ids_start = out_slab.member_seq_ids.len();
    let mut emitted_tuple: [Option<ChainTaxCandidate>; MAX_PAIRING_CHAINS] =
        [None; MAX_PAIRING_CHAINS];
    let mut sum_pre_pct = 0u32;
    let mut present_count = 0u32;

    for chain_idx in 0..num_chains {
        let q_res = proj_ctx.chains[chain_idx].residues;
        if (sp.present_chain_mask & (1u32 << chain_idx)) == 0 {
            out_slab.buf.resize(out_slab.buf.len() + q_res.len(), b'-');
            let rel_end = u32::try_from(out_slab.buf.len() - seq_start)
                .map_err(|_| anyhow::anyhow!("PairedMsaSlab row_chain_seq_end exceeds u32::MAX"))?;
            out_slab.row_chain_seq_ends.push(rel_end);
            out_slab.member_seq_ids.push(None);
            row_scratch.row_spans.push(EmittedRowSpan::full_length(0));
            continue;
        }

        let u_idx = proj_ctx.chain_plan.unique_seq_idx(chain_idx);
        let Some(slot) = plan.slot_for_unique(u_idx) else {
            out_slab.buf.truncate(seq_start);
            out_slab.row_chain_seq_ends.truncate(ends_start);
            out_slab.member_seq_ids.truncate(ids_start);
            return Ok(());
        };
        let winner = amb_scratch.scored_cands[winning_assignment[slot]];
        emitted_tuple[chain_idx] = Some(winner.cand);

        let row_span = emit_single_winning_chain(
            proj_ctx,
            chain_idx,
            u_idx,
            winner,
            &amb_scratch.cand_a3m_buf,
            out_slab,
            row_scratch,
        )?;
        sum_pre_pct += u32::from(winner.cand.pct_id);
        present_count += 1;
        let rel_end = u32::try_from(out_slab.buf.len() - seq_start)
            .map_err(|_| anyhow::anyhow!("PairedMsaSlab row_chain_seq_end exceeds u32::MAX"))?;
        out_slab.row_chain_seq_ends.push(rel_end);
        out_slab.member_seq_ids.push(Some(winner.cand.seq_id));
        row_scratch.row_spans.push(row_span);
    }

    let seq_len = out_slab.buf.len() - seq_start;
    let header_start = out_slab.buf.len();
    write_paired_row_header_into(
        proj_ctx,
        sp.tax_id,
        &emitted_tuple[..num_chains],
        &row_scratch.row_spans,
        &mut out_slab.buf,
    );
    let header_len = out_slab.buf.len() - header_start;

    let row_mean_pct = rounded_mean_pct(sum_pre_pct, present_count, sp.best_mean_pct_id);

    out_slab.push_checked_span(PairedRowSpanInput {
        tax_id: sp.tax_id,
        mean_pct_id: Percentage::new(row_mean_pct).unwrap_or(Percentage::FULL),
        present_chains: sp.present_chains,
        present_chain_mask: sp.present_chain_mask,
        header_start,
        header_len,
        seq_start,
        seq_len,
    })
}

fn resolve_ambiguous_species_row_into<S: VaultStorage>(
    proj_ctx: &RowProjectionContext<'_, S>,
    ambiguous: &AmbiguousSpeciesCsr,
    sp: &AmbiguousSpeciesMeta,
    pmi_model: Option<&InterChainPmiModel>,
    out_slab: &mut PairedMsaSlab,
    row_scratch: &mut TupleRowScratch,
    amb_scratch: &mut AmbiguousDecodeScratch,
) -> anyhow::Result<()> {
    let t_range = ambiguous.tuple_range(sp.species_idx);
    if t_range.is_empty() {
        return Ok(());
    }
    if t_range.len() == 1 {
        let t_idx = t_range.start;
        let tuple = ambiguous.tuple_slice(t_idx);
        let mean_pct = ambiguous.tuple_mean_pct_ids[t_idx];
        let _ = project_candidate_tuple_row_into(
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
        )?;
        return Ok(());
    }

    let plan = ActiveUniqueSpeciesPlan::build(proj_ctx, sp);
    if plan.num_active_unique == 0 {
        return Ok(());
    }
    if !decode_and_score_ambiguous_slots(
        proj_ctx,
        ambiguous,
        &plan,
        sp.species_idx,
        pmi_model.is_some(),
        amb_scratch,
        &mut row_scratch.direct_a3m,
    )? {
        return Ok(());
    }

    let Some(base_assignment) = find_bsr_optimal_disjoint_assignment(proj_ctx, &plan, amb_scratch)
    else {
        return Ok(());
    };

    let winning_assignment = match pmi_model {
        Some(model) => rerank_disjoint_assignments_with_pmi(
            proj_ctx,
            &plan,
            model,
            base_assignment,
            amb_scratch,
        ),
        None => base_assignment,
    };

    emit_winning_ambiguous_assignment(
        proj_ctx,
        sp,
        &plan,
        winning_assignment,
        amb_scratch,
        out_slab,
        row_scratch,
    )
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

/// Gamma-Poisson expected-count shrinkage pseudocount for 400-cell amino-acid PMI tables (`B2`).
const PMI_PRIOR_ALPHA: f32 = 2.0;

/// Maximum number of unordered distinct unique-chain PMI blocks retained per multimer
/// (`C(8, 2) = 28`, covering 100% of all unique pairs up to 8 unique subunits and bounding CPU/RAM up to 32 chains).
const MAX_PMI_CHAIN_PAIRS: usize = 28;

/// Lightweight inter-chain co-evolutionary Pointwise Mutual Information (`PMI` + `APC`) model
/// trained on unambiguous/operon seed rows (`>= MIN_PMI_SEED_ROWS = 64`) across conserved anchor
/// columns (`INV-MULTIMER-FLAT-CSR-3`, `INV-MUL-PMI-ZERO-FLOOR-ALLPAIRS-7`, `B2`).
pub(super) struct InterChainPmiModel {
    /// Flat 1D CSR (`offsets` + `data`) storing global column indices (`0..total_q_len`) of
    /// selected anchor positions per unique chain (test introspection only, zero `Vec<Vec<usize>>`).
    #[cfg(test)]
    unique_anchor_offsets: Vec<usize>,
    #[cfg(test)]
    unique_anchor_data: Vec<usize>,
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

        #[cfg(test)]
        let (unique_anchor_offsets, unique_anchor_data) = {
            let mut offsets = Vec::with_capacity(selections.len() + 1);
            let mut data = Vec::with_capacity(total_anchors);
            offsets.push(0);
            for sel in selections {
                data.extend_from_slice(&sel.abs_cols);
                offsets.push(data.len());
            }
            (offsets, data)
        };
        Self {
            #[cfg(test)]
            unique_anchor_offsets,
            #[cfg(test)]
            unique_anchor_data,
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
        self.unique_anchor_offsets
            .windows(2)
            .map(|w| w[1] - w[0])
            .collect()
    }

    #[cfg(test)]
    pub(super) fn num_unique_anchor_chains(&self) -> usize {
        self.unique_anchor_offsets.len().saturating_sub(1)
    }

    #[cfg(test)]
    pub(super) fn unique_anchor_cols_for(&self, unique_idx: usize) -> &[usize] {
        let start = self.unique_anchor_offsets[unique_idx];
        let end = self.unique_anchor_offsets[unique_idx + 1];
        &self.unique_anchor_data[start..end]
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
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "MIN_PMI_SEED_ROWS (64) fits in u32"
                )]
                if valid_n < (MIN_PMI_SEED_ROWS as u32) {
                    continue;
                }
                // Marginally consistent cell-level Gamma-Poisson expected-count PMI shrinkage
                // (`PMI(a, b) = log2((c_ab + alpha) / (E_ab + alpha))` with `alpha = 2.0`, `B2`):
                // guarantees exact `0.0` on unseen amino acids (`c_ab = E_ab = 0`) and under
                // statistical independence (`c_ab = E_ab`), smoothly shrinking sparse 400-cell
                // contingency counts toward zero without MLE inflation.
                let n_f = valid_n as f32;
                let inv_n = 1.0 / n_f;
                let mut mi_sum = 0.0f32;
                for a in 0..20 {
                    let emp_a = f32::from(counts_l[a]);
                    for b in 0..20 {
                        let emp_b = f32::from(counts_r[b]);
                        let j_ab = joint[a * 20 + b];
                        let emp_ab = f32::from(j_ab);
                        let e_ab = (emp_a * emp_b) * inv_n;
                        let pmi = ((emp_ab + PMI_PRIOR_ALPHA) / (e_ab + PMI_PRIOR_ALPHA))
                            .log2()
                            .clamp(-2.0, 2.0);
                        pmi_lut[lut_base + a * 20 + b] = pmi;
                        if j_ab > 0 {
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

/// Computes continuous Shannon-entropy coevolutionary informativeness score for an MSA column.
///
/// Peaks smoothly around $H \approx 1.55\text{ bits}$ (moderately variable co-evolving sites),
/// gracefully down-weights hypervariable noise ($H > 3\text{ bits}$), and retains a small
/// `0.01 * occ` fallback for strictly invariant columns ($H = 0$) so short synthetic chains
/// (`chain_len <= MAX_ANCHOR_COLS_PER_CHAIN`) still supply `>= 2` anchor columns for leave-pair-out APC.
#[expect(
    clippy::cast_precision_loss,
    reason = "Per-column residue counts <= 32,768 fit exactly in f32 mantissa"
)]
#[inline]
fn column_anchor_info_score(occ: f32, counts: &[u32; 20], non_gap: u32) -> f32 {
    if non_gap == 0 {
        return 0.0;
    }
    let inv_n = 1.0 / (non_gap as f32);
    let mut h_bits = 0.0f32;
    for &c in counts {
        if c > 0 {
            let p = (c as f32) * inv_n;
            h_bits -= p * p.log2();
        }
    }
    let h_pos = h_bits.max(0.0);
    let centered = h_pos - 1.5;
    let info_weight = (h_pos / (h_pos + 0.25)) * (-0.5 * centered * centered).exp();
    occ * (0.01 + info_weight)
}

/// Selects up to [`MAX_ANCHOR_COLS_PER_CHAIN`] anchor columns via uniform spatial stratification
/// across `0..chain_len` (Pass 1: best-scoring column per bin with symmetric bin-midpoint tie-break;
/// Pass 2: global backfill for any empty bins), eliminating N-terminal collapse on uniform-occupancy MSAs.
fn stratify_anchor_columns(scored: &[(f32, usize)], chain_len: usize) -> Vec<usize> {
    if scored.len() <= MAX_ANCHOR_COLS_PER_CHAIN {
        let mut rel_cols: Vec<usize> = scored.iter().map(|&(_, c)| c).collect();
        rel_cols.sort_unstable();
        return rel_cols;
    }

    // Pass 1: 1 best-scoring anchor per uniform spatial bin across [0, chain_len)
    let mut bin_best: [Option<(f32, usize, usize)>; MAX_ANCHOR_COLS_PER_CHAIN] =
        [None; MAX_ANCHOR_COLS_PER_CHAIN];
    for &(score, col) in scored {
        let bin = ((col.saturating_mul(MAX_ANCHOR_COLS_PER_CHAIN)) / chain_len)
            .min(MAX_ANCHOR_COLS_PER_CHAIN - 1);
        let bin_start = (bin * chain_len) / MAX_ANCHOR_COLS_PER_CHAIN;
        let bin_end = ((bin + 1) * chain_len) / MAX_ANCHOR_COLS_PER_CHAIN;
        let dist_mid_x2 = (2 * col + 1).abs_diff(bin_start + bin_end);
        let replace = match bin_best[bin] {
            None => true,
            Some((best_s, best_d, best_c)) => {
                score > best_s
                    || (score.to_bits() == best_s.to_bits()
                        && (dist_mid_x2 < best_d || (dist_mid_x2 == best_d && col < best_c)))
            }
        };
        if replace {
            bin_best[bin] = Some((score, dist_mid_x2, col));
        }
    }

    let mut rel_cols = Vec::with_capacity(MAX_ANCHOR_COLS_PER_CHAIN);
    for (_, _, col) in bin_best.into_iter().flatten() {
        rel_cols.push(col);
    }

    // Pass 2: Backfill any remaining slots (from empty/all-gap bins) by global score descending
    if rel_cols.len() < MAX_ANCHOR_COLS_PER_CHAIN {
        let mut remaining: Vec<(f32, usize, usize)> = scored
            .iter()
            .filter(|&&(_, col)| !rel_cols.contains(&col))
            .map(|&(score, col)| {
                let dist_chain_mid_x2 = (2 * col + 1).abs_diff(chain_len);
                (score, dist_chain_mid_x2, col)
            })
            .collect();
        remaining.sort_unstable_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| a.2.cmp(&b.2))
        });
        let need = MAX_ANCHOR_COLS_PER_CHAIN - rel_cols.len();
        for (_, _, col) in remaining.into_iter().take(need) {
            rel_cols.push(col);
        }
    }

    rel_cols.sort_unstable();
    rel_cols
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
    let mut aa_counts = vec![[0u32; 20]; chain_len];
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
                aa_counts[rel_col][usize::from(aa)] =
                    aa_counts[rel_col][usize::from(aa)].saturating_add(1);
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
        let score = column_anchor_info_score(occ, &aa_counts[rel_col], non_gap[rel_col]);
        scored_cols.push((score, rel_col));
    }

    let rel_cols = stratify_anchor_columns(&scored_cols, chain_len);
    let abs_cols: Vec<usize> = rel_cols.iter().map(|&c| col_offset + c).collect();
    (rel_cols, abs_cols)
}
