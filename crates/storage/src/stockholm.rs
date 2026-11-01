//! Streaming Stockholm (`Pfam-A.seed` / `.seed.gz`) & Clustered FASTA Parser (`pvault_storage::stockholm`).
//!
//! Architecture & Invariants://! - Sequences are grouped by family/cluster (`//` block in Stockholm format).
//! - Within each cluster, the consensus-medoid sequence is placed at `member_idx = 0` as the Centroid `C_k`,
//!   and all subsequent members (`1..member_count`) are aligned relative to `C_k` via `SequenceDelta`.
//! - Blocks are parsed and delta-extracted in deterministic parallel batches via `rayon`.

use crate::metadata::PreDecomposedMemberMeta;
use pvault_core::delta::{DeltaEncoder, EncodedMemberDelta};
use pvault_core::packed::compute_column_entropy_bins;
use pvault_core::types::{
    CentroidPos, EntropyBin, PfamTier, RawSeqBiophys, Residue, SequenceDelta, TaxId,
};
use rayon::prelude::*;
use std::collections::HashMap;
use std::io::BufRead;
use std::path::Path;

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
    /// Optional pre-decomposed header metadata (e.g. from Pass 2 unified spool).
    pub pre_meta: Option<PreDecomposedMemberMeta>,
    /// Optional pre-computed sequence biophysics (e.g. from Pass 2 unified spool or aligned slice).
    pub pre_biophys: Option<RawSeqBiophys>,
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
        let Some(rel) = bytes[i..].iter().position(|&b| b == b'=' || b == b':') else {
            break;
        };
        let pos = i + rel;
        let next_idx = pos + 1;
        if next_idx >= bytes.len() {
            break;
        }
        let next_b = bytes[next_idx];
        let prev_b = bytes[pos - 1];
        if (!next_b.is_ascii_digit() && !next_b.is_ascii_whitespace())
            || (prev_b != b'X' && prev_b != b'D' && prev_b != b'd')
        {
            i = next_idx;
            continue;
        }
        let b = bytes[pos];
        let matched = if b == b'=' {
            &bytes[pos - 2..pos] == b"OX"
                || (pos >= 5
                    && (&bytes[pos - 5..pos] == b"TaxID" || &bytes[pos - 5..pos] == b"taxid"))
        } else {
            pos >= 5 && (&bytes[pos - 5..pos] == b"TaxID" || &bytes[pos - 5..pos] == b"taxid")
        };
        if matched {
            let mut j = pos + 1;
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
                && val > 0
                && let Some(t) = TaxId::new(val)
            {
                return Some(t);
            }
        }
        i = pos + 1;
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
    let c_tax = c_tax
        .filter(|t| t.get() > 0)
        .or_else(|| extract_tax_id(&c_desc))
        .or_else(|| extract_uniprot_mnemonic_tax_id(&centroid_name));
    members.push(IngestMember {
        accession: centroid_name,
        description: c_desc,
        tax_id: c_tax,
        seq_len: u16::try_from(centroid_len)?,
        pct_id_to_centroid: 100,
        cov_to_centroid: 100,
        delta_from_centroid: None,
        pre_meta: None,
        pre_biophys: None,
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
        let tax = tax
            .filter(|t| t.get() > 0)
            .or_else(|| extract_tax_id(&desc))
            .or_else(|| extract_uniprot_mnemonic_tax_id(&name));

        members.push(IngestMember {
            accession: name,
            description: desc,
            tax_id: tax,
            seq_len: encoded.seq_len,
            pct_id_to_centroid: encoded.pct_id,
            cov_to_centroid: encoded.cov,
            delta_from_centroid: Some(encoded.delta),
            pre_meta: None,
            pre_biophys: None,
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

/// Infers [`PfamTier`] from a Stockholm filename (e.g. `Pfam-A.seed.gz`, `Pfam-A.rp15.gz`, `Pfam-A.rp35.gz`).
#[must_use]
pub fn detect_pfam_tier_from_path(path: &Path) -> Option<PfamTier> {
    let name = path.file_name()?.to_str()?.to_ascii_lowercase();
    if name.contains("seed") {
        Some(PfamTier::Seed)
    } else if name.contains("rp15") {
        Some(PfamTier::Rp15)
    } else if name.contains("rp35") {
        Some(PfamTier::Rp35)
    } else {
        None
    }
}

struct StockholmBlockStream<R: BufRead> {
    reader: R,
    raw_line: Vec<u8>,
    cur: StockholmBlockBuilder,
    eof: bool,
}

impl<R: BufRead> StockholmBlockStream<R> {
    fn new(reader: R) -> Self {
        Self {
            reader,
            raw_line: Vec::with_capacity(512),
            cur: StockholmBlockBuilder::new(),
            eof: false,
        }
    }

    fn next_block(&mut self) -> anyhow::Result<Option<RawStockholmBlock>> {
        if self.eof {
            return Ok(None);
        }
        loop {
            self.raw_line.clear();
            let n = self.reader.read_until(b'\n', &mut self.raw_line)?;
            if n == 0 {
                self.eof = true;
                return self.cur.take_block();
            }
            let line = String::from_utf8_lossy(&self.raw_line);
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with("# STOCKHOLM") {
                continue;
            }
            if trimmed == "//" {
                if let Some(block) = self.cur.take_block()? {
                    return Ok(Some(block));
                }
                continue;
            }
            if let Some(gf) = trimmed.strip_prefix("#=GF ") {
                let gf = gf.trim_start();
                if let Some(id_val) = gf.strip_prefix("ID ") {
                    self.cur.family_id = id_val.trim().to_string();
                } else if let Some(ac_val) = gf.strip_prefix("AC ") {
                    let raw_ac = ac_val.trim();
                    self.cur.family_ac = raw_ac.split('.').next().unwrap_or(raw_ac).to_string();
                }
                continue;
            }
            if let Some(gs) = trimmed.strip_prefix("#=GS ") {
                parse_gs_annotation_line(gs, &mut self.cur.gs_descriptions);
                continue;
            }
            if trimmed.starts_with('#') {
                continue;
            }
            let mut parts = trimmed.split_whitespace();
            if let (Some(name), Some(aln_str)) = (parts.next(), parts.next()) {
                self.cur.push_seq_line(name, aln_str.as_bytes())?;
            }
        }
    }
}

#[inline]
fn block_family_key(b: &RawStockholmBlock) -> &str {
    if b.family_ac.is_empty() {
        &b.family_id
    } else {
        &b.family_ac
    }
}

#[inline]
fn block_estimated_bytes(b: &RawStockholmBlock) -> u64 {
    ((b.col_arena.len() * 2)
        + b.res_arena.len()
        + (b.row_offsets.len() * 4)
        + (b.seq_order.len() * 32)) as u64
}

fn map_centroid_columns_to_block(
    centroid_name: &str,
    centroid_len: usize,
    block: &RawStockholmBlock,
) -> Vec<u16> {
    if centroid_len == 0 {
        return Vec::new();
    }
    if let Some(idx) = block.seq_order.iter().position(|n| n == centroid_name) {
        let s = block.row_offsets[idx] as usize;
        let e = block.row_offsets[idx + 1] as usize;
        if e - s == centroid_len {
            return block.col_arena[s..e].to_vec();
        }
    }
    if block.aln_len >= centroid_len {
        let mut occ = vec![0u32; block.aln_len];
        for &c in &block.col_arena {
            if (c as usize) < occ.len() {
                occ[c as usize] += 1;
            }
        }
        let mut cols_by_occ: Vec<(u32, u16)> = (0..block.aln_len)
            .filter_map(|c| u16::try_from(c).ok().map(|cu16| (occ[c], cu16)))
            .collect();
        cols_by_occ.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        cols_by_occ.truncate(centroid_len);
        let mut chosen: Vec<u16> = cols_by_occ.into_iter().map(|(_, c)| c).collect();
        chosen.sort_unstable();
        chosen
    } else {
        (0..centroid_len)
            .map(|c| u16::try_from(c).unwrap_or(u16::MAX))
            .collect()
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "cohesive Seed-first canonical centroid election and multi-tier (Seed/RP15/RP35) Stockholm column projection"
)]
fn build_multi_tier_cluster(
    tiers: [Option<RawStockholmBlock>; 3],
) -> anyhow::Result<(IngestCluster, Vec<u8>)> {
    const TIER_BITS: [u8; 3] = [
        PfamTier::Seed as u8,
        PfamTier::Rp15 as u8,
        PfamTier::Rp35 as u8,
    ];
    let mut iter = tiers
        .into_iter()
        .enumerate()
        .filter_map(|(idx, b)| b.map(|blk| (TIER_BITS[idx], blk)));
    let (primary_bit, primary_block) = iter
        .next()
        .ok_or_else(|| anyhow::anyhow!("Empty multi-tier Stockholm family"))?;

    let RawStockholmBlock {
        family_ac,
        family_id,
        mut gs_descriptions,
        mut seq_order,
        aln_len,
        row_offsets,
        col_arena,
        res_arena,
    } = primary_block;

    let num_primary = seq_order.len();
    let medoid_idx =
        select_consensus_medoid_index(num_primary, aln_len, &row_offsets, &col_arena, &res_arena);
    let c_start = row_offsets[medoid_idx] as usize;
    let c_end = row_offsets[medoid_idx + 1] as usize;
    let c_cols: Vec<u16> = col_arena[c_start..c_end].to_vec();
    let centroid: Vec<Residue> = res_arena[c_start..c_end].to_vec();
    let centroid_len = centroid.len();

    let mut col_counts = vec![[0u32; Residue::COUNT]; centroid_len];
    for (c_idx, &res) in centroid.iter().enumerate() {
        col_counts[c_idx][res.as_usize()] += 1;
    }

    let mut members = Vec::with_capacity(num_primary);
    let mut member_tiers = Vec::with_capacity(num_primary);
    let mut acc_to_idx: HashMap<String, usize> = HashMap::with_capacity(num_primary * 2);

    let centroid_name = std::mem::take(&mut seq_order[medoid_idx]);
    let (c_desc, c_tax) = gs_descriptions.remove(&centroid_name).unwrap_or_default();
    let c_tax = c_tax
        .filter(|t| t.get() > 0)
        .or_else(|| extract_tax_id(&c_desc))
        .or_else(|| extract_uniprot_mnemonic_tax_id(&centroid_name));
    acc_to_idx.insert(centroid_name.clone(), 0);
    members.push(IngestMember {
        accession: centroid_name.clone(),
        description: c_desc,
        tax_id: c_tax,
        seq_len: u16::try_from(centroid_len)?,
        pct_id_to_centroid: 100,
        cov_to_centroid: 100,
        delta_from_centroid: None,
        pre_meta: None,
        pre_biophys: None,
    });
    member_tiers.push(primary_bit);

    for pos in 1..num_primary {
        let orig_idx = if pos == medoid_idx { 0 } else { pos };
        let name = std::mem::take(&mut seq_order[orig_idx]);
        if let Some(&existing_idx) = acc_to_idx.get(&name) {
            member_tiers[existing_idx] |= primary_bit;
            continue;
        }
        let m_start = row_offsets[orig_idx] as usize;
        let m_end = row_offsets[orig_idx + 1] as usize;
        let m_cols = &col_arena[m_start..m_end];
        let m_res = &res_arena[m_start..m_end];
        let encoded =
            encode_stockholm_member_delta(&c_cols, &centroid, m_cols, m_res, &mut col_counts)?;
        let (desc, tax) = gs_descriptions.remove(&name).unwrap_or_default();
        let tax = tax
            .filter(|t| t.get() > 0)
            .or_else(|| extract_tax_id(&desc))
            .or_else(|| extract_uniprot_mnemonic_tax_id(&name));
        let idx = members.len();
        acc_to_idx.insert(name.clone(), idx);
        members.push(IngestMember {
            accession: name,
            description: desc,
            tax_id: tax,
            seq_len: encoded.seq_len,
            pct_id_to_centroid: encoded.pct_id,
            cov_to_centroid: encoded.cov,
            delta_from_centroid: Some(encoded.delta),
            pre_meta: None,
            pre_biophys: None,
        });
        member_tiers.push(primary_bit);
    }

    drop(col_arena);
    drop(res_arena);
    drop(row_offsets);
    drop(seq_order);
    drop(gs_descriptions);

    for (tier_bit, mut sec_block) in iter {
        let has_new = sec_block
            .seq_order
            .iter()
            .any(|name| !acc_to_idx.contains_key(name));
        if !has_new {
            for name in &sec_block.seq_order {
                if let Some(&idx) = acc_to_idx.get(name) {
                    member_tiers[idx] |= tier_bit;
                }
            }
            continue;
        }
        let mapped_c_cols = map_centroid_columns_to_block(&centroid_name, centroid_len, &sec_block);
        for orig_idx in 0..sec_block.seq_order.len() {
            let name = std::mem::take(&mut sec_block.seq_order[orig_idx]);
            if let Some(&existing_idx) = acc_to_idx.get(&name) {
                member_tiers[existing_idx] |= tier_bit;
                continue;
            }
            let m_start = sec_block.row_offsets[orig_idx] as usize;
            let m_end = sec_block.row_offsets[orig_idx + 1] as usize;
            let m_cols = &sec_block.col_arena[m_start..m_end];
            let m_res = &sec_block.res_arena[m_start..m_end];
            let encoded = encode_stockholm_member_delta(
                &mapped_c_cols,
                &centroid,
                m_cols,
                m_res,
                &mut col_counts,
            )?;
            let (desc, tax) = sec_block.gs_descriptions.remove(&name).unwrap_or_default();
            let tax = tax
                .filter(|t| t.get() > 0)
                .or_else(|| extract_tax_id(&desc))
                .or_else(|| extract_uniprot_mnemonic_tax_id(&name));
            let idx = members.len();
            acc_to_idx.insert(name.clone(), idx);
            members.push(IngestMember {
                accession: name,
                description: desc,
                tax_id: tax,
                seq_len: encoded.seq_len,
                pct_id_to_centroid: encoded.pct_id,
                cov_to_centroid: encoded.cov,
                delta_from_centroid: Some(encoded.delta),
                pre_meta: None,
                pre_biophys: None,
            });
            member_tiers.push(tier_bit);
        }
    }

    let col_entropy_bins = compute_column_entropy_bins(centroid_len, &col_counts);
    let fam_ac = if family_ac.is_empty() {
        family_id.clone()
    } else {
        family_ac
    };

    Ok((
        IngestCluster {
            family_accession: fam_ac,
            family_id_name: family_id,
            centroid,
            col_entropy_bins,
            members,
        },
        member_tiers,
    ))
}

fn flush_multi_tier_batch<F>(
    batch: &mut Vec<[Option<RawStockholmBlock>; 3]>,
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

/// Streams and merges up to three Pfam Stockholm tier files (`Seed`, `Rp15`, `Rp35`) per `PFxxxxx`
/// family using the Seed-First Canonical Centroid Rule (`INV-P2-PFAM-TIERS`), invoking
/// `on_cluster(cluster, member_tiers)` in parallel Rayon batches.
///
/// Order-independent out-of-core join:
/// - `Seed` (`30,134` families) and `Rp15` (`21,117` families) are spooled into anonymous `O_TMPFILE`
///   spools with compact in-memory `PFxxxxx -> (offset, byte_len)` indexes (`< 2 MiB` RAM) in parallel
///   across background threads while `Rp35` (`20,226` families) streams.
/// - Every `PFxxxxx` block in `Rp35` immediately extracts its matching `Seed` and `Rp15` blocks via
///   positional `read_exact_at`, followed by draining any remaining families present only in `Rp15` or `Seed`.
struct SpoolIndexedStockholmTier {
    file: std::fs::File,
    index: HashMap<String, (u64, u32)>,
    order: Vec<String>,
}

impl SpoolIndexedStockholmTier {
    fn from_reader<R: BufRead>(reader: R) -> anyhow::Result<Self> {
        use std::io::{BufWriter, Write};
        let raw_file = tempfile::tempfile()?;
        let mut writer = BufWriter::with_capacity(512 * 1024, raw_file);
        let mut offset = 0u64;
        let mut index = HashMap::with_capacity(32_768);
        let mut order = Vec::with_capacity(32_768);
        let mut stream = StockholmBlockStream::new(reader);
        let mut scratch = Vec::with_capacity(64 * 1024);

        while let Some(block) = stream.next_block()? {
            let key = block_family_key(&block).to_owned();
            scratch.clear();
            serialize_raw_block(&block, &mut scratch)?;
            let byte_len = u32::try_from(scratch.len())?;
            writer.write_all(&scratch)?;
            if let std::collections::hash_map::Entry::Vacant(v) = index.entry(key.clone()) {
                order.push(key);
                v.insert((offset, byte_len));
            }
            offset += u64::from(byte_len);
        }
        writer.flush()?;
        let file = writer
            .into_inner()
            .map_err(std::io::IntoInnerError::into_error)?;
        Ok(Self { file, index, order })
    }

    fn take_block(
        &mut self,
        key: &str,
        scratch: &mut Vec<u8>,
    ) -> anyhow::Result<Option<RawStockholmBlock>> {
        use std::os::unix::fs::FileExt;
        let Some((offset, byte_len)) = self.index.remove(key) else {
            return Ok(None);
        };
        let len = byte_len as usize;
        scratch.resize(len, 0);
        self.file.read_exact_at(scratch, offset)?;
        crate::spool::punch_or_evict_owned_spool_range(&self.file, offset, u64::from(byte_len));
        Ok(Some(deserialize_raw_block(scratch)?))
    }
}

fn serialize_raw_block(block: &RawStockholmBlock, out: &mut Vec<u8>) -> anyhow::Result<()> {
    fn put_u32(out: &mut Vec<u8>, v: u32) {
        out.extend_from_slice(&v.to_le_bytes());
    }
    fn put_str(out: &mut Vec<u8>, s: &str) -> anyhow::Result<()> {
        put_u32(out, u32::try_from(s.len())?);
        out.extend_from_slice(s.as_bytes());
        Ok(())
    }

    put_str(out, &block.family_ac)?;
    put_str(out, &block.family_id)?;
    put_u32(out, u32::try_from(block.aln_len)?);
    put_u32(out, u32::try_from(block.seq_order.len())?);
    for seq_name in &block.seq_order {
        put_str(out, seq_name)?;
        if let Some((desc, tax)) = block.gs_descriptions.get(seq_name) {
            put_str(out, desc)?;
            put_u32(out, tax.map_or(u32::MAX, TaxId::get));
        } else {
            put_u32(out, 0);
            put_u32(out, u32::MAX);
        }
    }
    put_u32(out, u32::try_from(block.row_offsets.len())?);
    for &ro in &block.row_offsets {
        put_u32(out, ro);
    }
    put_u32(out, u32::try_from(block.col_arena.len())?);
    for &col in &block.col_arena {
        out.extend_from_slice(&col.to_le_bytes());
    }
    for &res in &block.res_arena {
        out.push(res as u8);
    }
    Ok(())
}

fn deserialize_raw_block(bytes: &[u8]) -> anyhow::Result<RawStockholmBlock> {
    let mut pos = 0usize;
    let take_u32 = |pos: &mut usize| -> anyhow::Result<u32> {
        let end = pos
            .checked_add(4)
            .ok_or_else(|| anyhow::anyhow!("Truncated spooled Stockholm u32"))?;
        let slice = bytes
            .get(*pos..end)
            .ok_or_else(|| anyhow::anyhow!("Truncated spooled Stockholm u32"))?;
        *pos = end;
        Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
    };
    let take_str = |pos: &mut usize| -> anyhow::Result<String> {
        let len = take_u32(pos)? as usize;
        let end = pos
            .checked_add(len)
            .ok_or_else(|| anyhow::anyhow!("Truncated spooled Stockholm string"))?;
        let slice = bytes
            .get(*pos..end)
            .ok_or_else(|| anyhow::anyhow!("Truncated spooled Stockholm string"))?;
        *pos = end;
        Ok(std::str::from_utf8(slice)?.to_owned())
    };

    let family_ac = take_str(&mut pos)?;
    let family_id = take_str(&mut pos)?;
    let aln_len = take_u32(&mut pos)? as usize;
    let num_seqs = take_u32(&mut pos)? as usize;
    let mut seq_order = Vec::with_capacity(num_seqs);
    let mut gs_descriptions = HashMap::with_capacity(num_seqs);
    for _ in 0..num_seqs {
        let seq_name = take_str(&mut pos)?;
        let desc = take_str(&mut pos)?;
        let raw_tax = take_u32(&mut pos)?;
        let tax = (raw_tax > 0).then(|| TaxId::new(raw_tax)).flatten();
        if !desc.is_empty() || tax.is_some() {
            gs_descriptions.insert(seq_name.clone(), (desc, tax));
        }
        seq_order.push(seq_name);
    }
    let ro_len = take_u32(&mut pos)? as usize;
    let mut row_offsets = Vec::with_capacity(ro_len);
    for _ in 0..ro_len {
        row_offsets.push(take_u32(&mut pos)?);
    }
    let arena_len = take_u32(&mut pos)? as usize;
    let mut col_arena = Vec::with_capacity(arena_len);
    for _ in 0..arena_len {
        let end = pos
            .checked_add(2)
            .ok_or_else(|| anyhow::anyhow!("Truncated spooled Stockholm col_arena"))?;
        let slice = bytes
            .get(pos..end)
            .ok_or_else(|| anyhow::anyhow!("Truncated spooled Stockholm col_arena"))?;
        pos = end;
        col_arena.push(u16::from_le_bytes([slice[0], slice[1]]));
    }
    let res_end = pos
        .checked_add(arena_len)
        .ok_or_else(|| anyhow::anyhow!("Truncated spooled Stockholm res_arena"))?;
    let res_slice = bytes
        .get(pos..res_end)
        .ok_or_else(|| anyhow::anyhow!("Truncated spooled Stockholm res_arena"))?;
    let mut res_arena = Vec::with_capacity(arena_len);
    for &b in res_slice {
        res_arena.push(Residue::from_u8(b).unwrap_or(Residue::X));
    }

    Ok(RawStockholmBlock {
        family_ac,
        family_id,
        gs_descriptions,
        seq_order,
        aln_len,
        row_offsets,
        col_arena,
        res_arena,
    })
}

#[expect(
    clippy::too_many_lines,
    reason = "cohesive 3-way order-independent Stockholm spool join across Seed, RP15, and RP35 with parallel batch flushing"
)]
pub fn parse_pfam_multi_tier_stockholm<R1, R2, R3, F>(
    seed_reader: R1,
    rp15_reader: Option<R2>,
    rp35_reader: Option<R3>,
    mut on_cluster: F,
) -> anyhow::Result<usize>
where
    R1: BufRead + Send,
    R2: BufRead + Send,
    R3: BufRead,
    F: FnMut(IngestCluster, Vec<u8>) -> anyhow::Result<()>,
{
    let trigger = crate::config::PvaultResourceConfig::global()
        .ingest
        .writer_encode_trigger();
    let max_seqs = crate::config::PvaultResourceConfig::global()
        .ingest
        .writer_encode_batch_max_seqs
        .get()
        .get()
        .max(PARALLEL_SEQ_BATCH);

    let mut ready_batch: Vec<[Option<RawStockholmBlock>; 3]> =
        Vec::with_capacity(trigger.max_items.get().min(PARALLEL_BLOCK_BATCH * 4));
    let mut ready_seqs = 0usize;
    let mut ready_bytes = 0u64;
    let mut cluster_count = 0usize;

    let push_group = |group: [Option<RawStockholmBlock>; 3],
                      ready_batch: &mut Vec<[Option<RawStockholmBlock>; 3]>,
                      ready_seqs: &mut usize,
                      ready_bytes: &mut u64,
                      on_cluster: &mut F,
                      cluster_count: &mut usize|
     -> anyhow::Result<()> {
        let group_seqs: usize = group.iter().flatten().map(|b| b.seq_order.len()).sum();
        let group_bytes: u64 = group.iter().flatten().map(block_estimated_bytes).sum();
        if !ready_batch.is_empty()
            && (*ready_seqs + group_seqs > max_seqs
                || trigger.should_flush_before_adding(*ready_bytes, ready_batch.len(), group_bytes))
        {
            flush_multi_tier_batch(ready_batch, on_cluster, cluster_count)?;
            *ready_seqs = 0;
            *ready_bytes = 0;
        }
        *ready_seqs += group_seqs;
        *ready_bytes = ready_bytes.saturating_add(group_bytes);
        ready_batch.push(group);
        if trigger.should_flush(*ready_bytes, ready_batch.len()) || *ready_seqs >= max_seqs {
            flush_multi_tier_batch(ready_batch, on_cluster, cluster_count)?;
            *ready_seqs = 0;
            *ready_bytes = 0;
        }
        Ok(())
    };

    if rp15_reader.is_none() && rp35_reader.is_none() {
        let mut s0 = StockholmBlockStream::new(seed_reader);
        while let Some(b0) = s0.next_block()? {
            push_group(
                [Some(b0), None, None],
                &mut ready_batch,
                &mut ready_seqs,
                &mut ready_bytes,
                &mut on_cluster,
                &mut cluster_count,
            )?;
        }
        flush_multi_tier_batch(&mut ready_batch, &mut on_cluster, &mut cluster_count)?;
        return Ok(cluster_count);
    }

    let (mut seed_spool, mut rp15_spool) = std::thread::scope(|s| -> anyhow::Result<_> {
        let h_seed = s.spawn(|| SpoolIndexedStockholmTier::from_reader(seed_reader));
        let h_rp15 = rp15_reader.map(|r1| s.spawn(|| SpoolIndexedStockholmTier::from_reader(r1)));
        let seed_res = h_seed
            .join()
            .map_err(|_| anyhow::anyhow!("Seed Stockholm spool thread panicked"))??;
        let rp15_res = match h_rp15 {
            Some(h) => Some(
                h.join()
                    .map_err(|_| anyhow::anyhow!("RP15 Stockholm spool thread panicked"))??,
            ),
            None => None,
        };
        Ok((seed_res, rp15_res))
    })?;

    let mut scratch = Vec::with_capacity(64 * 1024);

    if let Some(r2) = rp35_reader {
        let mut s2 = StockholmBlockStream::new(r2);
        while let Some(b2) = s2.next_block()? {
            let key = block_family_key(&b2);
            let b0 = seed_spool.take_block(key, &mut scratch)?;
            let b1 = match &mut rp15_spool {
                Some(sp1) => sp1.take_block(key, &mut scratch)?,
                None => None,
            };
            push_group(
                [b0, b1, Some(b2)],
                &mut ready_batch,
                &mut ready_seqs,
                &mut ready_bytes,
                &mut on_cluster,
                &mut cluster_count,
            )?;
        }
    }

    if let Some(mut sp1) = rp15_spool {
        let keys = std::mem::take(&mut sp1.order);
        for key in keys {
            if let Some(b1) = sp1.take_block(&key, &mut scratch)? {
                let b0 = seed_spool.take_block(&key, &mut scratch)?;
                push_group(
                    [b0, Some(b1), None],
                    &mut ready_batch,
                    &mut ready_seqs,
                    &mut ready_bytes,
                    &mut on_cluster,
                    &mut cluster_count,
                )?;
            }
        }
    }

    let seed_keys = std::mem::take(&mut seed_spool.order);
    for key in seed_keys {
        if let Some(b0) = seed_spool.take_block(&key, &mut scratch)? {
            push_group(
                [Some(b0), None, None],
                &mut ready_batch,
                &mut ready_seqs,
                &mut ready_bytes,
                &mut on_cluster,
                &mut cluster_count,
            )?;
        }
    }

    flush_multi_tier_batch(&mut ready_batch, &mut on_cluster, &mut cluster_count)?;
    Ok(cluster_count)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn test_multi_tier_spooled_stockholm_preserves_mnemonic_tax_ids() -> anyhow::Result<()> {
        let seed_sto = "\
# STOCKHOLM 1.0
#=GF ID 7tm_1
#=GF AC PF00001.24
#=GS OPRD_MOUSE/66-318 DE P32300.1
#=GS OPRM_HUMAN/70-322 DE P35372.2
OPRD_MOUSE/66-318 ACDEFGHIKLMNPQRSTVWY
OPRM_HUMAN/70-322 ACDEFGHIKLMNPQRSTVWY
//
";
        let rp15_sto = "\
# STOCKHOLM 1.0
#=GF ID 7tm_1
#=GF AC PF00001.24
#=GS OPRD_MOUSE/66-318 DE P32300.1
#=GS Q9BXC0_HUMAN/42-298 DE Q9BXC0.1
OPRD_MOUSE/66-318 ACDEFGHIKLMNPQRSTVWY
Q9BXC0_HUMAN/42-298 ACDEFGHIKLMNPQRSTVWY
//
";
        let rp35_sto = "\
# STOCKHOLM 1.0
#=GF ID 7tm_1
#=GF AC PF00001.24
A0A3P6HNI8.1/186-212 ACDEFGHIKLMNPQRSTVWY
//
";
        let mut clusters = Vec::new();
        let count = parse_pfam_multi_tier_stockholm(
            Cursor::new(seed_sto.as_bytes()),
            Some(Cursor::new(rp15_sto.as_bytes())),
            Some(Cursor::new(rp35_sto.as_bytes())),
            |cluster, tiers| {
                clusters.push((cluster, tiers));
                Ok(())
            },
        )?;
        assert_eq!(count, 1);
        assert_eq!(clusters.len(), 1);
        let (cluster, _tiers) = &clusters[0];
        let by_acc: HashMap<&str, Option<TaxId>> = cluster
            .members
            .iter()
            .map(|m| (m.accession.as_str(), m.tax_id))
            .collect();
        assert_eq!(by_acc.get("OPRD_MOUSE/66-318"), Some(&TaxId::new(10090)));
        assert_eq!(by_acc.get("OPRM_HUMAN/70-322"), Some(&TaxId::new(9606)));
        assert_eq!(by_acc.get("Q9BXC0_HUMAN/42-298"), Some(&TaxId::new(9606)));
        assert_eq!(by_acc.get("A0A3P6HNI8.1/186-212"), Some(&None));
        Ok(())
    }
}
