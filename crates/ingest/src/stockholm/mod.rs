//! Streaming Stockholm (`Pfam-A.seed` / `.seed.gz` / `.full.gz`) Parser (`pvault_ingest::stockholm`).
//!
//! Architecture & Invariants (`INV-INGEST-STOCKHOLM-PIPELINED-1`):
//! - Sequences are grouped by family/cluster (`//` block in Stockholm format).
//! - Uncompressed bytes are framed in strictly $O(N)$ zero-shift passes (`RawStockholmFrameReader`)
//!   into bounded `CompleteFrame` batches (`<= 64 MiB` raw batch / `<= 32 MiB` frame) parsed and
//!   delta-encoded in deterministic parallel Rayon batches, while giant superfamilies (`> 32 MiB`)
//!   stream in line-aligned `<= 16 MiB` chunk-parallel sparse passes (`GiantBlockAssembler`) to keep
//!   peak RSS `<= 8.5 GiB` on `38 GiB` `Pfam-A.full.gz`.
//! - Alignment rows bypass UTF-8 validation and scan non-gap positions via cross-ISA SIMD
//!   (`pvault_core::simd::extract_stockholm_non_gap_positions`), storing sequence names and `#=GS`
//!   annotations in flat reusable byte arenas (`FlatNameArena`, `FlatGsTable`) with `8 MiB`
//!   post-giant capacity clamping.
//! - Within each cluster, the consensus-medoid sequence is placed at `member_idx = 0` as the
//!   Centroid `C_k`, and all subsequent members (`1..member_count`) are aligned relative to `C_k`
//!   via `SequenceDelta`.

mod arena;
mod framing;
#[cfg(test)]
mod tests;

use arena::{
    FlatGsTable, FlatNameArena, canonical_domain_instance_key, clamp_reusable_vec,
    extract_tax_id_bytes, format_stockholm_member_accession,
};
use framing::{
    FramingConfig, GiantBlockAssembler, RAW_BATCH_BYTE_BUDGET, RawStockholmBlock,
    RawStockholmFrameReader, SpoolIndexedStockholmTier, StockholmBlockBuilder, StockholmFrameEvent,
    parse_raw_frame_spans_parallel,
};
use pvault_core::delta::{DeltaEncoder, EncodedMemberDelta};
use pvault_core::packed::compute_column_entropy_bins;
use pvault_core::types::{PfamTier, Residue, TaxId};
pub use pvault_storage::metadata::extract_uniprot_mnemonic_tax_id;
pub use pvault_storage::writer::{IngestCluster, IngestMember};
use rayon::prelude::*;
use std::collections::HashMap;
use std::io::BufRead;
use std::path::Path;

const PARALLEL_BLOCK_BATCH: usize = 256;
const PARALLEL_SEQ_BATCH: usize = 16_384;

/// Parses a Stockholm stream (such as `Pfam-A.seed` or decompressed `Pfam-A.seed.gz`)
/// in deterministic parallel Rayon batches and invokes `on_cluster` for each family block.
pub fn parse_stockholm_stream<R: BufRead, F>(reader: R, on_cluster: F) -> anyhow::Result<usize>
where
    F: FnMut(IngestCluster) -> anyhow::Result<()>,
{
    parse_stockholm_stream_with_config(reader, FramingConfig::default(), on_cluster)
}

fn parse_stockholm_stream_with_config<R: BufRead, F>(
    reader: R,
    cfg: FramingConfig,
    mut on_cluster: F,
) -> anyhow::Result<usize>
where
    F: FnMut(IngestCluster) -> anyhow::Result<()>,
{
    let trigger = pvault_storage::config::PvaultResourceConfig::global()
        .ingest
        .writer_encode_trigger();
    let max_frames = trigger.max_items.get().clamp(32, PARALLEL_BLOCK_BATCH * 4);

    let mut frame_reader = RawStockholmFrameReader::new(reader, cfg);
    let mut batch_slab: Vec<u8> = Vec::with_capacity(4 * 1024 * 1024);
    let mut frame_spans: Vec<(usize, usize)> = Vec::with_capacity(max_frames.min(256));
    let mut giant = GiantBlockAssembler::new(cfg.min_giant_parallel);
    let mut cluster_count = 0usize;

    while let Some(event) = frame_reader.next_event(&mut batch_slab)? {
        match event {
            StockholmFrameEvent::CompleteFrameSpan { start, end } => {
                frame_spans.push((start, end));
                if batch_slab.len() >= RAW_BATCH_BYTE_BUDGET || frame_spans.len() >= max_frames {
                    flush_raw_frame_batch(
                        &mut batch_slab,
                        &mut frame_spans,
                        &mut on_cluster,
                        &mut cluster_count,
                    )?;
                }
            }
            StockholmFrameEvent::GiantBlockChunk { bytes, is_final } => {
                if !frame_spans.is_empty() {
                    flush_raw_frame_batch(
                        &mut batch_slab,
                        &mut frame_spans,
                        &mut on_cluster,
                        &mut cluster_count,
                    )?;
                }
                giant.push_chunk(&bytes)?;
                if is_final && let Some(block) = giant.finish_block()? {
                    let cluster = build_cluster_from_stockholm_block(&block)?;
                    on_cluster(cluster)?;
                    cluster_count += 1;
                }
            }
        }
    }

    flush_raw_frame_batch(
        &mut batch_slab,
        &mut frame_spans,
        &mut on_cluster,
        &mut cluster_count,
    )?;
    Ok(cluster_count)
}

fn flush_raw_frame_batch<F>(
    batch_slab: &mut Vec<u8>,
    frame_spans: &mut Vec<(usize, usize)>,
    on_cluster: &mut F,
    cluster_count: &mut usize,
) -> anyhow::Result<()>
where
    F: FnMut(IngestCluster) -> anyhow::Result<()>,
{
    if frame_spans.is_empty() {
        batch_slab.clear();
        return Ok(());
    }
    let slab: &[u8] = batch_slab;
    let clusters: anyhow::Result<Vec<Option<IngestCluster>>> = frame_spans
        .par_iter()
        .with_max_len(1)
        .map_init(StockholmBlockBuilder::new, |builder, &(start, end)| {
            if !builder.parse_complete_frame_in_place(&slab[start..end])? {
                return Ok(None);
            }
            let cluster = build_cluster_from_builder_ref(builder)?;
            builder.clear_and_clamp();
            Ok(Some(cluster))
        })
        .collect();
    frame_spans.clear();
    clamp_reusable_vec(batch_slab, RAW_BATCH_BYTE_BUDGET);
    for cluster in clusters?.into_iter().flatten() {
        on_cluster(cluster)?;
        *cluster_count += 1;
    }
    Ok(())
}

#[must_use]
pub fn extract_tax_id(text: &str) -> Option<TaxId> {
    extract_tax_id_bytes(text.as_bytes())
}

/// Selects the index in `0..num_seqs` whose aligned sequence has the highest consensus agreement
/// across all alignment columns (matching majority-occupied columns and avoiding rare insertions).
fn select_consensus_medoid_index(
    num_seqs: usize,
    aln_len: usize,
    row_offsets: &[u32],
    col_arena: &[u32],
    res_arena: &[Residue],
) -> usize {
    if num_seqs <= 2 || aln_len == 0 {
        return 0;
    }

    let n_u32 = u32::try_from(num_seqs).unwrap_or(u32::MAX);
    // Per-column counts: indices 0..26 for Residue::ALL, index 26 for non-gap count.
    let mut col_counts = vec![[0u32; 27]; aln_len];
    for (&col, &res) in col_arena.iter().zip(res_arena) {
        let c = col as usize;
        col_counts[c][res.as_usize()] += 1;
        col_counts[c][26] += 1;
    }

    let mut base_gap_score = 0i64;
    for counts in &col_counts {
        let non_gaps = counts[26];
        let gaps = n_u32 - non_gaps;
        if non_gaps * 2 >= n_u32 {
            base_gap_score -= i64::from(non_gaps) * 2;
        } else {
            base_gap_score += i64::from(gaps);
        }
    }

    let mut best_idx = 0usize;
    let mut best_score = i64::MIN;

    for idx in 0..num_seqs {
        let s = row_offsets[idx] as usize;
        let e = row_offsets[idx + 1] as usize;
        let mut score = base_gap_score;
        for (&col, &res) in col_arena[s..e].iter().zip(&res_arena[s..e]) {
            let counts = &col_counts[col as usize];
            let non_gaps = counts[26];
            let gaps = n_u32 - non_gaps;
            let res_c = counts[res.as_usize()];
            if non_gaps * 2 >= n_u32 {
                score += i64::from(res_c + non_gaps) * 2;
            } else {
                score -= i64::from(gaps) * 3;
            }
        }
        if score > best_score {
            best_score = score;
            best_idx = idx;
        }
    }

    best_idx
}

fn encode_stockholm_member_delta(
    c_cols: &[u32],
    centroid: &[Residue],
    m_cols: &[u32],
    m_res: &[Residue],
    col_counts: &mut [[u32; Residue::COUNT]],
) -> anyhow::Result<EncodedMemberDelta> {
    let centroid_len = centroid.len();
    let mut encoder = DeltaEncoder::with_leading_overhang(0, 8);
    let mut ci = 0usize;
    let mut mi = 0usize;
    while ci < centroid_len || mi < m_cols.len() {
        if ci < centroid_len && (mi == m_cols.len() || c_cols[ci] < m_cols[mi]) {
            encoder.emit_delete_one();
            ci += 1;
        } else if ci < centroid_len && c_cols[ci] == m_cols[mi] {
            let ref_aa = centroid[ci];
            let target_aa = m_res[mi];
            encoder.emit_match_or_sub_one(ref_aa, target_aa)?;
            col_counts[ci][target_aa.as_usize()] += 1;
            ci += 1;
            mi += 1;
        } else {
            encoder.emit_insert_one(m_res[mi])?;
            mi += 1;
        }
    }
    Ok(encoder.finish(centroid_len))
}

struct StockholmBlockSlices<'a> {
    family_ac: &'a str,
    family_id: &'a str,
    gs_table: &'a FlatGsTable,
    seq_names: &'a FlatNameArena,
    aln_len: usize,
    row_offsets: &'a [u32],
    col_arena: &'a [u32],
    res_arena: &'a [Residue],
}

fn build_cluster_from_slices(view: &StockholmBlockSlices<'_>) -> anyhow::Result<IngestCluster> {
    let num_seqs = view.seq_names.len();
    let medoid_idx = select_consensus_medoid_index(
        num_seqs,
        view.aln_len,
        view.row_offsets,
        view.col_arena,
        view.res_arena,
    );

    let c_start = view.row_offsets[medoid_idx] as usize;
    let c_end = view.row_offsets[medoid_idx + 1] as usize;
    let c_cols = &view.col_arena[c_start..c_end];
    let centroid: Vec<Residue> = view.res_arena[c_start..c_end].to_vec();
    let centroid_len = centroid.len();

    let mut col_counts = vec![[0u32; Residue::COUNT]; centroid_len];
    for (c_idx, &res) in centroid.iter().enumerate() {
        col_counts[c_idx][res.as_usize()] += 1;
    }

    let mut members = Vec::with_capacity(num_seqs);

    let centroid_raw_name = view.seq_names.get_str(medoid_idx);
    let (centroid_acc, c_desc, c_tax) = view.gs_table.resolve_header(centroid_raw_name);
    let c_termini = resolve_stockholm_termini(&centroid_acc, &c_desc);
    members.push(
        IngestMember::centroid(centroid_acc, c_desc, c_tax, u16::try_from(centroid_len)?)
            .with_termini(c_termini),
    );

    for pos in 1..num_seqs {
        let orig_idx = if pos == medoid_idx { 0 } else { pos };
        let m_start = view.row_offsets[orig_idx] as usize;
        let m_end = view.row_offsets[orig_idx + 1] as usize;
        let m_cols = &view.col_arena[m_start..m_end];
        let m_res = &view.res_arena[m_start..m_end];

        let encoded =
            encode_stockholm_member_delta(c_cols, &centroid, m_cols, m_res, &mut col_counts)?;
        let raw_name = view.seq_names.get_str(orig_idx);
        let (acc, desc, tax) = view.gs_table.resolve_header(raw_name);
        let m_termini = resolve_stockholm_termini(&acc, &desc);

        members.push(
            IngestMember::aligned_member(
                acc,
                desc,
                tax,
                encoded.seq_len,
                encoded.pct_id,
                encoded.cov,
                encoded.delta,
            )
            .with_termini(m_termini),
        );
    }

    let col_entropy_bins = compute_column_entropy_bins(centroid_len, &col_counts);
    let fam_ac = if view.family_ac.is_empty() {
        view.family_id.to_owned()
    } else {
        view.family_ac.to_owned()
    };

    Ok(IngestCluster {
        family_accession: fam_ac,
        family_id_name: view.family_id.to_owned(),
        centroid,
        col_entropy_bins,
        members,
    })
}

fn build_cluster_from_builder_ref(
    builder: &StockholmBlockBuilder,
) -> anyhow::Result<IngestCluster> {
    build_cluster_from_slices(&StockholmBlockSlices {
        family_ac: &builder.family_ac,
        family_id: &builder.family_id,
        gs_table: &builder.gs_table,
        seq_names: &builder.seq_names,
        aln_len: builder.aln_len,
        row_offsets: &builder.row_offsets,
        col_arena: &builder.col_arena,
        res_arena: &builder.res_arena,
    })
}

fn build_cluster_from_stockholm_block(block: &RawStockholmBlock) -> anyhow::Result<IngestCluster> {
    build_cluster_from_slices(&StockholmBlockSlices {
        family_ac: &block.family_ac,
        family_id: &block.family_id,
        gs_table: &block.gs_table,
        seq_names: &block.seq_names,
        aln_len: block.aln_len,
        row_offsets: &block.row_offsets,
        col_arena: &block.col_arena,
        res_arena: &block.res_arena,
    })
}

#[inline]
fn resolve_stockholm_termini(
    accession: &str,
    description: &str,
) -> pvault_core::types::SequenceTermini {
    pvault_storage::metadata::resolve_sequence_termini(
        pvault_core::types::VaultEntityKind::DomainSlice,
        accession,
        description,
        pvault_storage::metadata::global_uniprot_reference().as_deref(),
    )
}

/// Infers [`PfamTier`] from a Stockholm filename (e.g. `Pfam-A.seed.gz`, `Pfam-A.full.gz`).
#[must_use]
pub fn detect_pfam_tier_from_path(path: &Path) -> Option<PfamTier> {
    let name = path.file_name()?.to_str()?.to_ascii_lowercase();
    if name.contains("seed") {
        Some(PfamTier::Seed)
    } else if name.contains("full") {
        Some(PfamTier::Full)
    } else {
        None
    }
}

fn map_centroid_columns_to_block(
    centroid_raw_name: &str,
    centroid_canon_key: &str,
    centroid_len: usize,
    block: &RawStockholmBlock,
) -> Vec<u32> {
    if centroid_len == 0 {
        return Vec::new();
    }
    let num_seqs = block.seq_count();
    for idx in 0..num_seqs {
        if block.seq_names.get_str(idx) == centroid_raw_name {
            let s = block.row_offsets[idx] as usize;
            let e = block.row_offsets[idx + 1] as usize;
            if e - s == centroid_len {
                return block.col_arena[s..e].to_vec();
            }
            break;
        }
    }
    for idx in 0..num_seqs {
        let n = block.seq_names.get_str(idx);
        let gs_ac = block.gs_table.uniprot_ac(n);
        let enriched = format_stockholm_member_accession(n, gs_ac);
        if canonical_domain_instance_key(&enriched) == centroid_canon_key {
            let s = block.row_offsets[idx] as usize;
            let e = block.row_offsets[idx + 1] as usize;
            if e - s == centroid_len {
                return block.col_arena[s..e].to_vec();
            }
            break;
        }
    }
    if block.aln_len >= centroid_len {
        let mut occ = vec![0u32; block.aln_len];
        for &c in &block.col_arena {
            if (c as usize) < occ.len() {
                occ[c as usize] += 1;
            }
        }
        let mut cols_by_occ: Vec<(u32, u32)> = (0..block.aln_len)
            .filter_map(|c| u32::try_from(c).ok().map(|cu32| (occ[c], cu32)))
            .collect();
        cols_by_occ.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        cols_by_occ.truncate(centroid_len);
        let mut chosen: Vec<u32> = cols_by_occ.into_iter().map(|(_, c)| c).collect();
        chosen.sort_unstable();
        chosen
    } else {
        (0..centroid_len)
            .map(|c| u32::try_from(c).unwrap_or(u32::MAX))
            .collect()
    }
}

/// Controls whether a newly emitted member is indexed in `acc_to_idx` for cross-tier deduplication
/// (`INV-PFAM39-RAM-BUDGET-2`: only `Seed` primary members need indexing when a `Full` block follows).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum MemberDedupMode {
    IndexForSecondaryMerge,
    ProbeOnly,
}

struct MultiTierClusterState {
    family_ac: String,
    family_id: String,
    centroid_raw_name: String,
    centroid_canon_key: String,
    centroid: Vec<Residue>,
    col_counts: Vec<[u32; Residue::COUNT]>,
    members: Vec<IngestMember>,
    member_tiers: Vec<u8>,
    acc_to_idx: HashMap<String, usize>,
}

impl MultiTierClusterState {
    #[inline]
    fn register_member_keys(
        acc_to_idx: &mut HashMap<String, usize>,
        raw_name: &str,
        enriched_acc: &str,
        canon_key: String,
        idx: usize,
    ) {
        acc_to_idx.entry(raw_name.to_owned()).or_insert(idx);
        if enriched_acc != raw_name {
            acc_to_idx.entry(enriched_acc.to_owned()).or_insert(idx);
        }
        acc_to_idx.entry(canon_key).or_insert(idx);
    }

    fn push_or_merge_aligned_member(
        &mut self,
        tier_bit: u8,
        c_cols: &[u32],
        raw_name: &str,
        gs_table: &FlatGsTable,
        m_cols_res: (&[u32], &[Residue]),
        dedup_mode: MemberDedupMode,
    ) -> anyhow::Result<()> {
        if !self.acc_to_idx.is_empty()
            && let Some(&existing_idx) = self.acc_to_idx.get(raw_name)
        {
            self.member_tiers[existing_idx] |= tier_bit;
            return Ok(());
        }
        let (m_cols, m_res) = m_cols_res;
        let (acc, desc, tax) = gs_table.resolve_header(raw_name);
        let canon_key = (!self.acc_to_idx.is_empty()
            || dedup_mode == MemberDedupMode::IndexForSecondaryMerge)
            .then(|| canonical_domain_instance_key(&acc));
        if let Some(ref ck) = canon_key
            && !self.acc_to_idx.is_empty()
            && let Some(&existing_idx) = self
                .acc_to_idx
                .get(&acc)
                .or_else(|| self.acc_to_idx.get(ck))
                .filter(|&&idx| usize::from(self.members[idx].seq_len) == m_res.len())
        {
            self.member_tiers[existing_idx] |= tier_bit;
            return Ok(());
        }
        let encoded = encode_stockholm_member_delta(
            c_cols,
            &self.centroid,
            m_cols,
            m_res,
            &mut self.col_counts,
        )?;
        let m_termini = resolve_stockholm_termini(&acc, &desc);
        let idx = self.members.len();
        if dedup_mode == MemberDedupMode::IndexForSecondaryMerge
            && let Some(ck) = canon_key
        {
            Self::register_member_keys(&mut self.acc_to_idx, raw_name, &acc, ck, idx);
        }
        self.members.push(
            IngestMember::aligned_member(
                acc,
                desc,
                tax,
                encoded.seq_len,
                encoded.pct_id,
                encoded.cov,
                encoded.delta,
            )
            .with_termini(m_termini),
        );
        self.member_tiers.push(tier_bit);
        Ok(())
    }

    fn from_primary_block(
        primary_bit: u8,
        primary_block: &RawStockholmBlock,
        dedup_mode: MemberDedupMode,
    ) -> anyhow::Result<Self> {
        let num_primary = primary_block.seq_count();
        let medoid_idx = select_consensus_medoid_index(
            num_primary,
            primary_block.aln_len,
            &primary_block.row_offsets,
            &primary_block.col_arena,
            &primary_block.res_arena,
        );
        let c_start = primary_block.row_offsets[medoid_idx] as usize;
        let c_end = primary_block.row_offsets[medoid_idx + 1] as usize;
        let c_cols = &primary_block.col_arena[c_start..c_end];
        let centroid: Vec<Residue> = primary_block.res_arena[c_start..c_end].to_vec();
        let centroid_len = centroid.len();

        let mut col_counts = vec![[0u32; Residue::COUNT]; centroid_len];
        for (c_idx, &res) in centroid.iter().enumerate() {
            col_counts[c_idx][res.as_usize()] += 1;
        }

        let mut members = Vec::with_capacity(num_primary);
        let mut member_tiers = Vec::with_capacity(num_primary);
        let mut acc_to_idx: HashMap<String, usize> =
            if dedup_mode == MemberDedupMode::IndexForSecondaryMerge {
                HashMap::with_capacity(num_primary * 3)
            } else {
                HashMap::new()
            };

        let centroid_raw_name = primary_block.seq_names.get_str(medoid_idx).to_owned();
        let (centroid_acc, c_desc, c_tax) =
            primary_block.gs_table.resolve_header(&centroid_raw_name);
        let centroid_canon_key = canonical_domain_instance_key(&centroid_acc);
        let c_termini = resolve_stockholm_termini(&centroid_acc, &c_desc);
        if dedup_mode == MemberDedupMode::IndexForSecondaryMerge {
            Self::register_member_keys(
                &mut acc_to_idx,
                &centroid_raw_name,
                &centroid_acc,
                centroid_canon_key.clone(),
                0,
            );
        }
        members.push(
            IngestMember::centroid(centroid_acc, c_desc, c_tax, u16::try_from(centroid_len)?)
                .with_termini(c_termini),
        );
        member_tiers.push(primary_bit);

        let mut state = Self {
            family_ac: primary_block.family_ac.clone(),
            family_id: primary_block.family_id.clone(),
            centroid_raw_name,
            centroid_canon_key,
            centroid,
            col_counts,
            members,
            member_tiers,
            acc_to_idx,
        };
        for pos in 1..num_primary {
            let orig_idx = if pos == medoid_idx { 0 } else { pos };
            let raw_name = primary_block.seq_names.get_str(orig_idx);
            let m_start = primary_block.row_offsets[orig_idx] as usize;
            let m_end = primary_block.row_offsets[orig_idx + 1] as usize;
            state.push_or_merge_aligned_member(
                primary_bit,
                c_cols,
                raw_name,
                &primary_block.gs_table,
                (
                    &primary_block.col_arena[m_start..m_end],
                    &primary_block.res_arena[m_start..m_end],
                ),
                dedup_mode,
            )?;
        }
        Ok(state)
    }

    fn merge_secondary_block(
        &mut self,
        tier_bit: u8,
        sec_block: &RawStockholmBlock,
    ) -> anyhow::Result<()> {
        let num_sec = sec_block.seq_count();
        let has_new = (0..num_sec).any(|idx| {
            !self
                .acc_to_idx
                .contains_key(sec_block.seq_names.get_str(idx))
        });
        if !has_new {
            for idx in 0..num_sec {
                if let Some(&existing_idx) = self.acc_to_idx.get(sec_block.seq_names.get_str(idx)) {
                    self.member_tiers[existing_idx] |= tier_bit;
                }
            }
            return Ok(());
        }
        let mapped_c_cols = map_centroid_columns_to_block(
            &self.centroid_raw_name,
            &self.centroid_canon_key,
            self.centroid.len(),
            sec_block,
        );
        self.members.reserve(num_sec);
        self.member_tiers.reserve(num_sec);
        for orig_idx in 0..num_sec {
            let raw_name = sec_block.seq_names.get_str(orig_idx);
            let m_start = sec_block.row_offsets[orig_idx] as usize;
            let m_end = sec_block.row_offsets[orig_idx + 1] as usize;
            self.push_or_merge_aligned_member(
                tier_bit,
                &mapped_c_cols,
                raw_name,
                &sec_block.gs_table,
                (
                    &sec_block.col_arena[m_start..m_end],
                    &sec_block.res_arena[m_start..m_end],
                ),
                MemberDedupMode::ProbeOnly,
            )?;
        }
        Ok(())
    }
}

fn build_multi_tier_cluster(
    tiers: [Option<RawStockholmBlock>; 2],
) -> anyhow::Result<(IngestCluster, Vec<u8>)> {
    let mut state = match tiers {
        [Some(seed_block), Some(full_block)] => {
            let mut st = MultiTierClusterState::from_primary_block(
                PfamTier::Seed.bit(),
                &seed_block,
                MemberDedupMode::IndexForSecondaryMerge,
            )?;
            st.merge_secondary_block(PfamTier::Full.bit(), &full_block)?;
            st
        }
        [Some(seed_block), None] => MultiTierClusterState::from_primary_block(
            PfamTier::Seed.bit(),
            &seed_block,
            MemberDedupMode::ProbeOnly,
        )?,
        [None, Some(full_block)] => MultiTierClusterState::from_primary_block(
            PfamTier::Full.bit(),
            &full_block,
            MemberDedupMode::ProbeOnly,
        )?,
        [None, None] => anyhow::bail!("Empty multi-tier Stockholm family"),
    };

    let col_entropy_bins = compute_column_entropy_bins(state.centroid.len(), &state.col_counts);
    let fam_ac = if state.family_ac.is_empty() {
        state.family_id.clone()
    } else {
        std::mem::take(&mut state.family_ac)
    };

    Ok((
        IngestCluster {
            family_accession: fam_ac,
            family_id_name: state.family_id,
            centroid: state.centroid,
            col_entropy_bins,
            members: state.members,
        },
        state.member_tiers,
    ))
}

fn flush_multi_tier_batch<F>(
    batch: &mut Vec<[Option<RawStockholmBlock>; 2]>,
    on_cluster: &mut F,
    cluster_count: &mut usize,
) -> anyhow::Result<()>
where
    F: FnMut(IngestCluster, Vec<u8>) -> anyhow::Result<()>,
{
    if batch.is_empty() {
        return Ok(());
    }
    let built: anyhow::Result<Vec<(IngestCluster, Vec<u8>)>> = batch
        .par_drain(..)
        .with_max_len(1)
        .map(build_multi_tier_cluster)
        .collect();
    for (cluster, tiers) in built? {
        on_cluster(cluster, tiers)?;
        *cluster_count += 1;
    }
    Ok(())
}

struct MultiTierBatchAccumulator {
    trigger: pvault_core::types::resource::DualBatchTrigger,
    max_seqs: usize,
    ready_batch: Vec<[Option<RawStockholmBlock>; 2]>,
    ready_seqs: usize,
    ready_bytes: u64,
    cluster_count: usize,
}

impl MultiTierBatchAccumulator {
    fn new() -> Self {
        let trigger = pvault_storage::config::PvaultResourceConfig::global()
            .ingest
            .writer_encode_trigger();
        let max_seqs = pvault_storage::config::PvaultResourceConfig::global()
            .ingest
            .writer_encode_batch_max_seqs
            .get()
            .get()
            .max(PARALLEL_SEQ_BATCH);
        Self {
            ready_batch: Vec::with_capacity(trigger.max_items.get().min(PARALLEL_BLOCK_BATCH * 4)),
            trigger,
            max_seqs,
            ready_seqs: 0,
            ready_bytes: 0,
            cluster_count: 0,
        }
    }

    fn push_group<F>(
        &mut self,
        group: [Option<RawStockholmBlock>; 2],
        on_cluster: &mut F,
    ) -> anyhow::Result<()>
    where
        F: FnMut(IngestCluster, Vec<u8>) -> anyhow::Result<()>,
    {
        let group_seqs: usize = group
            .iter()
            .flatten()
            .map(RawStockholmBlock::seq_count)
            .sum();
        let group_bytes: u64 = group
            .iter()
            .flatten()
            .map(RawStockholmBlock::estimated_bytes)
            .sum();
        if !self.ready_batch.is_empty()
            && (self.ready_seqs + group_seqs > self.max_seqs
                || self.trigger.should_flush_before_adding(
                    self.ready_bytes,
                    self.ready_batch.len(),
                    group_bytes,
                ))
        {
            flush_multi_tier_batch(&mut self.ready_batch, on_cluster, &mut self.cluster_count)?;
            self.ready_seqs = 0;
            self.ready_bytes = 0;
        }
        self.ready_seqs += group_seqs;
        self.ready_bytes = self.ready_bytes.saturating_add(group_bytes);
        self.ready_batch.push(group);
        if self
            .trigger
            .should_flush(self.ready_bytes, self.ready_batch.len())
            || self.ready_seqs >= self.max_seqs
        {
            flush_multi_tier_batch(&mut self.ready_batch, on_cluster, &mut self.cluster_count)?;
            self.ready_seqs = 0;
            self.ready_bytes = 0;
        }
        Ok(())
    }

    fn finish<F>(mut self, on_cluster: &mut F) -> anyhow::Result<usize>
    where
        F: FnMut(IngestCluster, Vec<u8>) -> anyhow::Result<()>,
    {
        flush_multi_tier_batch(&mut self.ready_batch, on_cluster, &mut self.cluster_count)?;
        Ok(self.cluster_count)
    }
}

/// Streams and merges Pfam 39.0 `Seed` + optional `Full` Stockholm archives per `PFxxxxx` family
/// using the Seed-First Canonical Centroid Rule (`INV-P2-PFAM-TIERS`, `INV-PFAM39-RAM-BUDGET-2`,
/// `INV-INGEST-STOCKHOLM-PIPELINED-1`), spooling `Seed` into `spool_dir` (when provided) to avoid
/// `/tmp` `tmpfs` RAM usage while parsing `Full` in bounded parallel batches.
pub fn parse_pfam_multi_tier_stockholm_with_spool_dir<R1, R2, F>(
    seed_reader: R1,
    full_reader: Option<R2>,
    spool_dir: Option<&Path>,
    on_cluster: F,
) -> anyhow::Result<usize>
where
    R1: BufRead,
    R2: BufRead,
    F: FnMut(IngestCluster, Vec<u8>) -> anyhow::Result<()>,
{
    parse_pfam_multi_tier_stockholm_with_config(
        seed_reader,
        full_reader,
        spool_dir,
        FramingConfig::default(),
        on_cluster,
    )
}

fn parse_pfam_multi_tier_stockholm_with_config<R1, R2, F>(
    seed_reader: R1,
    full_reader: Option<R2>,
    spool_dir: Option<&Path>,
    cfg: FramingConfig,
    mut on_cluster: F,
) -> anyhow::Result<usize>
where
    R1: BufRead,
    R2: BufRead,
    F: FnMut(IngestCluster, Vec<u8>) -> anyhow::Result<()>,
{
    let Some(r_full) = full_reader else {
        let tier_bit = PfamTier::Seed.bit();
        return parse_stockholm_stream_with_config(seed_reader, cfg, |cluster| {
            let tiers = vec![tier_bit; cluster.members.len()];
            on_cluster(cluster, tiers)
        });
    };

    let mut seed_spool = SpoolIndexedStockholmTier::from_reader_in(seed_reader, spool_dir, cfg)?;
    let mut scratch = Vec::with_capacity(64 * 1024);
    let mut batcher = MultiTierBatchAccumulator::new();

    let mut frame_reader = RawStockholmFrameReader::new(r_full, cfg);
    let mut batch_slab: Vec<u8> = Vec::with_capacity(4 * 1024 * 1024);
    let mut frame_spans: Vec<(usize, usize)> = Vec::with_capacity(256);
    let mut giant = GiantBlockAssembler::new(cfg.min_giant_parallel);

    let flush_full_frames = |batch_slab: &mut Vec<u8>,
                             frame_spans: &mut Vec<(usize, usize)>,
                             seed_spool: &mut SpoolIndexedStockholmTier,
                             scratch: &mut Vec<u8>,
                             batcher: &mut MultiTierBatchAccumulator,
                             on_cluster: &mut F|
     -> anyhow::Result<()> {
        for b_full in parse_raw_frame_spans_parallel(batch_slab, frame_spans)? {
            let b_seed = seed_spool.take_block(b_full.family_key(), scratch)?;
            batcher.push_group([b_seed, Some(b_full)], on_cluster)?;
        }
        Ok(())
    };

    while let Some(event) = frame_reader.next_event(&mut batch_slab)? {
        match event {
            StockholmFrameEvent::CompleteFrameSpan { start, end } => {
                frame_spans.push((start, end));
                if batch_slab.len() >= RAW_BATCH_BYTE_BUDGET
                    || frame_spans.len() >= PARALLEL_BLOCK_BATCH
                {
                    flush_full_frames(
                        &mut batch_slab,
                        &mut frame_spans,
                        &mut seed_spool,
                        &mut scratch,
                        &mut batcher,
                        &mut on_cluster,
                    )?;
                }
            }
            StockholmFrameEvent::GiantBlockChunk { bytes, is_final } => {
                if !frame_spans.is_empty() {
                    flush_full_frames(
                        &mut batch_slab,
                        &mut frame_spans,
                        &mut seed_spool,
                        &mut scratch,
                        &mut batcher,
                        &mut on_cluster,
                    )?;
                }
                giant.push_chunk(&bytes)?;
                if is_final && let Some(b_full) = giant.finish_block()? {
                    let b_seed = seed_spool.take_block(b_full.family_key(), &mut scratch)?;
                    batcher.push_group([b_seed, Some(b_full)], &mut on_cluster)?;
                }
            }
        }
    }

    if !frame_spans.is_empty() {
        flush_full_frames(
            &mut batch_slab,
            &mut frame_spans,
            &mut seed_spool,
            &mut scratch,
            &mut batcher,
            &mut on_cluster,
        )?;
    }

    let seed_keys = std::mem::take(&mut seed_spool.order);
    for key in seed_keys {
        if let Some(b_seed) = seed_spool.take_block(&key, &mut scratch)? {
            batcher.push_group([Some(b_seed), None], &mut on_cluster)?;
        }
    }

    batcher.finish(&mut on_cluster)
}

/// Convenience wrapper around [`parse_pfam_multi_tier_stockholm_with_spool_dir`] using the default
/// temporary spool directory.
pub fn parse_pfam_multi_tier_stockholm<R1, R2, F>(
    seed_reader: R1,
    full_reader: Option<R2>,
    on_cluster: F,
) -> anyhow::Result<usize>
where
    R1: BufRead,
    R2: BufRead,
    F: FnMut(IngestCluster, Vec<u8>) -> anyhow::Result<()>,
{
    parse_pfam_multi_tier_stockholm_with_spool_dir(seed_reader, full_reader, None, on_cluster)
}
