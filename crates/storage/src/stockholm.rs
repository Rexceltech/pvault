//! Streaming Stockholm (`Pfam-A.seed` / `.seed.gz`) & Clustered FASTA Parser (`pvault_storage::stockholm`).
//!
//! Architecture & Invariants://! - Sequences are grouped by family/cluster (`//` block in Stockholm format).
//! - Within each cluster, the consensus-medoid sequence is placed at `member_idx = 0` as the Centroid `C_k`,
//!   and all subsequent members (`1..member_count`) are aligned relative to `C_k` via `SequenceDelta`.
//! - Blocks are parsed and delta-extracted in deterministic parallel batches via `rayon`.

use pvault_core::delta::{DeltaEncoder, EncodedMemberDelta};
use pvault_core::packed::compute_column_entropy_bins;
use pvault_core::types::{CentroidPos, EntropyBin, Residue, SequenceDelta, TaxId};
use rayon::prelude::*;
use std::collections::HashMap;
use std::io::BufRead;

const PARALLEL_BLOCK_BATCH: usize = 256;
const PARALLEL_SEQ_BATCH: usize = 16_384;

/// Parsed member sequence within an ingested cluster.
#[derive(Clone, Debug)]
pub struct IngestMember {
    pub accession: String,
    pub description: String,
    pub tax_id: Option<TaxId>,
    pub seq_len: u16,
    pub pct_id_to_centroid: u8,
    pub cov_to_centroid: u8,
    /// `None` for the Centroid (`member_idx == 0`), `Some(SequenceDelta)` for members `1..member_count`.
    pub delta_from_centroid: Option<SequenceDelta>,
}

/// Complete self-contained cluster ready for `VaultWriter` ingestion.
#[derive(Clone, Debug)]
pub struct IngestCluster {
    pub family_accession: String,
    pub family_id_name: String,
    pub centroid: Vec<Residue>,
    pub col_entropy_bins: Vec<EntropyBin>,
    /// `members[0]` is always the Centroid (`C_k`)!
    pub members: Vec<IngestMember>,
}

impl IngestCluster {
    /// Estimates the in-memory footprint (in bytes) of this unencoded `IngestCluster`.
    #[inline]
    #[must_use]
    pub fn estimated_byte_footprint(&self) -> u64 {
        let base = 96u64
            + (self.family_accession.len() as u64)
            + (self.family_id_name.len() as u64)
            + (self.centroid.len() as u64) * 2;
        let members_bytes: u64 = self
            .members
            .iter()
            .map(|m| {
                let ops_len = m.delta_from_centroid.as_ref().map_or(0, |d| d.ops.len());
                64u64
                    + (m.accession.len() as u64)
                    + (m.description.len() as u64)
                    + (ops_len as u64) * 8
            })
            .sum();
        base.saturating_add(members_bytes)
    }

    /// Computes the computational work weight (`member_count * max(centroid_len, 1)`) for Rayon scheduling.
    #[inline]
    #[must_use]
    pub fn work_weight(&self) -> u64 {
        (self.members.len() as u64).saturating_mul(self.centroid.len().max(1) as u64)
    }
}

struct RawStockholmBlock {
    family_ac: String,
    family_id: String,
    gs_descriptions: HashMap<String, (String, Option<TaxId>)>,
    seq_order: Vec<String>,
    aln_len: usize,
    row_offsets: Vec<u32>,
    col_arena: Vec<u16>,
    res_arena: Vec<Residue>,
}

fn flush_stockholm_batch<F>(
    blocks: &mut Vec<RawStockholmBlock>,
    on_cluster: &mut F,
    cluster_count: &mut usize,
) -> anyhow::Result<()>
where
    F: FnMut(IngestCluster) -> anyhow::Result<()>,
{
    if blocks.is_empty() {
        return Ok(());
    }
    let clusters: anyhow::Result<Vec<IngestCluster>> = blocks
        .par_drain(..)
        .with_max_len(1)
        .map(build_cluster_from_stockholm_block)
        .collect();
    for cluster in clusters? {
        on_cluster(cluster)?;
        *cluster_count += 1;
    }
    Ok(())
}

fn parse_gs_annotation_line(
    gs: &str,
    gs_descriptions: &mut HashMap<String, (String, Option<TaxId>)>,
) {
    let mut parts = gs.split_whitespace();
    if let (Some(seq_name), Some(feat)) = (parts.next(), parts.next()) {
        let rest = gs
            .find(feat)
            .map_or("", |idx| gs[idx + feat.len()..].trim());
        let is_de_os = feat == "DE" || feat == "OS";
        let tax = extract_tax_id(rest);
        if !is_de_os && tax.is_none() {
            return;
        }
        let entry = gs_descriptions
            .entry(seq_name.to_string())
            .or_insert_with(|| (String::new(), None));
        if is_de_os {
            if !entry.0.is_empty() {
                entry.0.push(' ');
            }
            entry.0.push_str(rest);
        }
        if let Some(t) = tax {
            entry.1 = Some(t);
        }
    }
}

#[derive(Default)]
struct StockholmBlockBuilder {
    family_ac: String,
    family_id: String,
    gs_descriptions: HashMap<String, (String, Option<TaxId>)>,
    seq_order: Vec<String>,
    aln_len: usize,
    row_offsets: Vec<u32>,
    col_arena: Vec<u16>,
    res_arena: Vec<Residue>,
    interleaved_rows: Option<HashMap<String, Vec<u8>>>,
}

impl StockholmBlockBuilder {
    fn new() -> Self {
        Self {
            row_offsets: vec![0],
            ..Self::default()
        }
    }

    fn clear(&mut self) {
        self.family_ac.clear();
        self.family_id.clear();
        self.gs_descriptions.clear();
        self.seq_order.clear();
        self.aln_len = 0;
        self.row_offsets.clear();
        self.row_offsets.push(0);
        self.col_arena.clear();
        self.res_arena.clear();
        self.interleaved_rows = None;
    }

    fn push_seq_line(&mut self, name: &str, row_bytes: &[u8]) -> anyhow::Result<()> {
        if self.interleaved_rows.is_none()
            && self.seq_order.first().is_some_and(|first| first == name)
        {
            let mut map = HashMap::with_capacity(self.seq_order.len());
            for (idx, seq_name) in self.seq_order.iter().enumerate() {
                let mut dense = vec![b'-'; self.aln_len];
                let s = self.row_offsets[idx] as usize;
                let e = self.row_offsets[idx + 1] as usize;
                for (&c, &r) in self.col_arena[s..e].iter().zip(&self.res_arena[s..e]) {
                    dense[c as usize] = r.to_ascii_upper();
                }
                map.insert(seq_name.clone(), dense);
            }
            self.interleaved_rows = Some(map);
        }

        if let Some(map) = &mut self.interleaved_rows {
            if let Some(existing) = map.get_mut(name) {
                existing.extend_from_slice(row_bytes);
            } else {
                self.seq_order.push(name.to_string());
                map.insert(name.to_string(), row_bytes.to_vec());
            }
        } else {
            if self.seq_order.is_empty() {
                self.aln_len = row_bytes.len();
            } else if row_bytes.len() != self.aln_len {
                anyhow::bail!(
                    "Stockholm alignment length mismatch for {name}: {} != {}",
                    row_bytes.len(),
                    self.aln_len
                );
            }
            self.seq_order.push(name.to_string());
            for (col, &b) in row_bytes.iter().enumerate() {
                if b != b'-' && b != b'.' {
                    self.col_arena.push(u16::try_from(col)?);
                    self.res_arena
                        .push(Residue::from_ascii(b).unwrap_or(Residue::X));
                }
            }
            self.row_offsets.push(u32::try_from(self.col_arena.len())?);
        }
        Ok(())
    }

    fn take_block(&mut self) -> anyhow::Result<Option<RawStockholmBlock>> {
        if self.seq_order.is_empty() {
            self.clear();
            return Ok(None);
        }
        if let Some(map) = self.interleaved_rows.take() {
            self.row_offsets.clear();
            self.row_offsets.push(0);
            self.col_arena.clear();
            self.res_arena.clear();
            self.aln_len = map.get(&self.seq_order[0]).map_or(0, Vec::len);
            for name in &self.seq_order {
                let row = map
                    .get(name)
                    .ok_or_else(|| anyhow::anyhow!("Missing interleaved row for {name}"))?;
                if row.len() != self.aln_len {
                    anyhow::bail!(
                        "Stockholm alignment length mismatch for {name}: {} != {}",
                        row.len(),
                        self.aln_len
                    );
                }
                for (col, &b) in row.iter().enumerate() {
                    if b != b'-' && b != b'.' {
                        self.col_arena.push(u16::try_from(col)?);
                        self.res_arena
                            .push(Residue::from_ascii(b).unwrap_or(Residue::X));
                    }
                }
                self.row_offsets.push(u32::try_from(self.col_arena.len())?);
            }
        }
        let aln_len = self.aln_len;
        self.aln_len = 0;
        Ok(Some(RawStockholmBlock {
            family_ac: std::mem::take(&mut self.family_ac),
            family_id: std::mem::take(&mut self.family_id),
            gs_descriptions: std::mem::take(&mut self.gs_descriptions),
            seq_order: std::mem::take(&mut self.seq_order),
            aln_len,
            row_offsets: std::mem::replace(&mut self.row_offsets, vec![0]),
            col_arena: std::mem::take(&mut self.col_arena),
            res_arena: std::mem::take(&mut self.res_arena),
        }))
    }
}

/// Parses a Stockholm stream (such as `Pfam-A.seed` or decompressed `Pfam-A.seed.gz`)
/// in deterministic parallel Rayon batches and invokes `on_cluster` for each family block.
pub fn parse_stockholm_stream<R: BufRead, F>(
    mut reader: R,
    mut on_cluster: F,
) -> anyhow::Result<usize>
where
    F: FnMut(IngestCluster) -> anyhow::Result<()>,
{
    let mut raw_line = Vec::with_capacity(512);
    let mut cur = StockholmBlockBuilder::new();
    let trigger = crate::config::PvaultResourceConfig::global()
        .ingest
        .writer_encode_trigger();
    let max_seqs = crate::config::PvaultResourceConfig::global()
        .ingest
        .writer_encode_batch_max_seqs
        .get()
        .get()
        .max(PARALLEL_SEQ_BATCH);
    let mut pending_blocks: Vec<RawStockholmBlock> =
        Vec::with_capacity(trigger.max_items.get().min(PARALLEL_BLOCK_BATCH * 4));
    let mut pending_seqs = 0usize;
    let mut pending_bytes = 0u64;
    let mut cluster_count = 0usize;

    loop {
        raw_line.clear();
        let n = reader.read_until(b'\n', &mut raw_line)?;
        if n == 0 {
            break;
        }
        let line = String::from_utf8_lossy(&raw_line);
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with("# STOCKHOLM") {
            continue;
        }

        if trimmed == "//" {
            if let Some(block) = cur.take_block()? {
                let block_seqs = block.seq_order.len();
                let block_bytes = ((block.col_arena.len() * 2)
                    + block.res_arena.len()
                    + (block.row_offsets.len() * 4)
                    + (block.seq_order.len() * 32)) as u64;
                if !pending_blocks.is_empty()
                    && (pending_seqs + block_seqs > max_seqs
                        || trigger.should_flush_before_adding(
                            pending_bytes,
                            pending_blocks.len(),
                            block_bytes,
                        ))
                {
                    flush_stockholm_batch(
                        &mut pending_blocks,
                        &mut on_cluster,
                        &mut cluster_count,
                    )?;
                    pending_seqs = 0;
                    pending_bytes = 0;
                }
                pending_seqs += block_seqs;
                pending_bytes = pending_bytes.saturating_add(block_bytes);
                pending_blocks.push(block);
                if trigger.should_flush(pending_bytes, pending_blocks.len())
                    || pending_seqs >= max_seqs
                {
                    flush_stockholm_batch(
                        &mut pending_blocks,
                        &mut on_cluster,
                        &mut cluster_count,
                    )?;
                    pending_seqs = 0;
                    pending_bytes = 0;
                }
            }
            continue;
        }

        if let Some(gf) = trimmed.strip_prefix("#=GF ") {
            let gf = gf.trim_start();
            if let Some(id_val) = gf.strip_prefix("ID ") {
                cur.family_id = id_val.trim().to_string();
            } else if let Some(ac_val) = gf.strip_prefix("AC ") {
                let raw_ac = ac_val.trim();
                cur.family_ac = raw_ac.split('.').next().unwrap_or(raw_ac).to_string();
            }
            continue;
        }

        if let Some(gs) = trimmed.strip_prefix("#=GS ") {
            parse_gs_annotation_line(gs, &mut cur.gs_descriptions);
            continue;
        }

        if trimmed.starts_with('#') {
            continue;
        }

        let mut parts = trimmed.split_whitespace();
        if let (Some(name), Some(aln_str)) = (parts.next(), parts.next()) {
            cur.push_seq_line(name, aln_str.as_bytes())?;
        }
    }

    if let Some(block) = cur.take_block()? {
        pending_blocks.push(block);
    }
    flush_stockholm_batch(&mut pending_blocks, &mut on_cluster, &mut cluster_count)?;

    Ok(cluster_count)
}

#[must_use]
pub fn extract_tax_id(text: &str) -> Option<TaxId> {
    let bytes = text.as_bytes();
    if bytes.len() < 4 {
        return None;
    }
    let mut i = 2usize;
    while i < bytes.len() {
        let b = bytes[i];
        let matched = if b == b'=' {
            &bytes[i - 2..i] == b"OX"
                || (i >= 5 && (&bytes[i - 5..i] == b"TaxID" || &bytes[i - 5..i] == b"taxid"))
        } else if b == b':' {
            i >= 5 && (&bytes[i - 5..i] == b"TaxID" || &bytes[i - 5..i] == b"taxid")
        } else {
            false
        };
        if matched {
            let mut j = i + 1;
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            let mut val = 0u32;
            let mut digits = 0usize;
            while j < bytes.len() && bytes[j].is_ascii_digit() {
                val = val
                    .checked_mul(10)?
                    .checked_add(u32::from(bytes[j] - b'0'))?;
                digits += 1;
                j += 1;
            }
            if digits > 0
                && let Some(t) = TaxId::new(val)
            {
                return Some(t);
            }
        }
        i += 1;
    }
    None
}

pub use crate::metadata::extract_uniprot_mnemonic_tax_id;

/// Selects the index in `0..num_seqs` whose aligned sequence has the highest consensus agreement
/// across all alignment columns (matching majority-occupied columns and avoiding rare insertions).
fn select_consensus_medoid_index(
    num_seqs: usize,
    aln_len: usize,
    row_offsets: &[u32],
    col_arena: &[u16],
    res_arena: &[Residue],
) -> usize {
    if num_seqs <= 2 || aln_len == 0 {
        return 0;
    }

    let n_u32 = u32::try_from(num_seqs).unwrap_or(u32::MAX);
    // Per-column counts: indices 0..26 for Residue::ALL, index 26 for non-gap count
    let mut col_counts = vec![[0u32; 27]; aln_len];
    for (&col, &res) in col_arena.iter().zip(res_arena) {
        let c = col as usize;
        col_counts[c][res.as_usize()] += 1;
        col_counts[c][26] += 1;
    }

    // Precompute the baseline score of an all-gap sequence and per-(col, res) delta over gap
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
                // Replace gap contribution (-2 * non_gaps) with residue contribution (+2 * res_c)
                score += i64::from(res_c + non_gaps) * 2;
            } else {
                // Replace gap contribution (+gaps) with residue contribution (-2 * gaps)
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
    c_cols: &[u16],
    centroid: &[Residue],
    m_cols: &[u16],
    m_res: &[Residue],
    col_counts: &mut [[u32; Residue::COUNT]],
) -> anyhow::Result<EncodedMemberDelta> {
    let centroid_len = centroid.len();
    let mut encoder = DeltaEncoder::with_leading_overhang(CentroidPos(0), 8);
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

fn build_cluster_from_stockholm_block(block: RawStockholmBlock) -> anyhow::Result<IngestCluster> {
    let RawStockholmBlock {
        family_ac,
        family_id,
        mut gs_descriptions,
        mut seq_order,
        aln_len,
        row_offsets,
        col_arena,
        res_arena,
    } = block;

    let num_seqs = seq_order.len();
    let medoid_idx =
        select_consensus_medoid_index(num_seqs, aln_len, &row_offsets, &col_arena, &res_arena);

    let c_start = row_offsets[medoid_idx] as usize;
    let c_end = row_offsets[medoid_idx + 1] as usize;
    let c_cols = &col_arena[c_start..c_end];
    let centroid: Vec<Residue> = res_arena[c_start..c_end].to_vec();
    let centroid_len = centroid.len();

    let mut col_counts = vec![[0u32; Residue::COUNT]; centroid_len];
    for (c_idx, &res) in centroid.iter().enumerate() {
        col_counts[c_idx][res.as_usize()] += 1;
    }

    let mut members = Vec::with_capacity(num_seqs);

    let centroid_name = std::mem::take(&mut seq_order[medoid_idx]);
    let (c_desc, c_tax) = gs_descriptions.remove(&centroid_name).unwrap_or_default();
    let c_tax = c_tax.or_else(|| extract_uniprot_mnemonic_tax_id(&centroid_name));
    members.push(IngestMember {
        accession: centroid_name,
        description: c_desc,
        tax_id: c_tax,
        seq_len: u16::try_from(centroid_len)?,
        pct_id_to_centroid: 100,
        cov_to_centroid: 100,
        delta_from_centroid: None,
    });

    for pos in 1..num_seqs {
        let orig_idx = if pos == medoid_idx { 0 } else { pos };
        let m_start = row_offsets[orig_idx] as usize;
        let m_end = row_offsets[orig_idx + 1] as usize;
        let m_cols = &col_arena[m_start..m_end];
        let m_res = &res_arena[m_start..m_end];

        let encoded =
            encode_stockholm_member_delta(c_cols, &centroid, m_cols, m_res, &mut col_counts)?;
        let name = std::mem::take(&mut seq_order[orig_idx]);
        let (desc, tax) = gs_descriptions.remove(&name).unwrap_or_default();
        let tax = tax.or_else(|| extract_uniprot_mnemonic_tax_id(&name));

        members.push(IngestMember {
            accession: name,
            description: desc,
            tax_id: tax,
            seq_len: encoded.seq_len,
            pct_id_to_centroid: encoded.pct_id,
            cov_to_centroid: encoded.cov,
            delta_from_centroid: Some(encoded.delta),
        });
    }

    drop(col_arena);
    drop(res_arena);
    drop(row_offsets);
    drop(seq_order);
    drop(gs_descriptions);

    let col_entropy_bins = compute_column_entropy_bins(centroid_len, &col_counts);
    let fam_ac = if family_ac.is_empty() {
        family_id.clone()
    } else {
        family_ac
    };

    Ok(IngestCluster {
        family_accession: fam_ac,
        family_id_name: family_id,
        centroid,
        col_entropy_bins,
        members,
    })
}
