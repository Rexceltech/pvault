//! Streaming Stockholm (`Pfam-A.seed` / `.seed.gz`) & Clustered FASTA Parser (`pvault_ingest::stockholm`).
//!
//! Architecture & Invariants://! - Sequences are grouped by family/cluster (`//` block in Stockholm format).
//! - Within each cluster, the consensus-medoid sequence is placed at `member_idx = 0` as the Centroid `C_k`,
//!   and all subsequent members (`1..member_count`) are aligned relative to `C_k` via `SequenceDelta`.
//! - Blocks are parsed and delta-extracted in deterministic parallel batches via `rayon`.

use pvault_core::delta::{DeltaEncoder, EncodedMemberDelta};
use pvault_core::packed::compute_column_entropy_bins;
use pvault_core::types::{PfamTier, Residue, TaxId};
pub use pvault_storage::writer::{IngestCluster, IngestMember};
use rayon::prelude::*;
use std::collections::HashMap;
use std::io::BufRead;
use std::path::Path;

const PARALLEL_BLOCK_BATCH: usize = 256;
const PARALLEL_SEQ_BATCH: usize = 16_384;

/// Named Stockholm `#=GS` sequence annotation (description, optional NCBI `TaxId`, & optional primary `UniProt` `AC`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct StockholmGsAnnotation {
    description: String,
    tax_id: Option<TaxId>,
    uniprot_ac: Option<String>,
}

impl StockholmGsAnnotation {
    #[inline]
    fn into_resolved_header(self, raw_name: &str) -> (String, String, Option<TaxId>) {
        let enriched_acc = format_stockholm_member_accession(raw_name, self.uniprot_ac.as_deref());
        let tax = self
            .tax_id
            .filter(|t| t.get() > 0)
            .or_else(|| extract_tax_id(&self.description))
            .or_else(|| extract_uniprot_mnemonic_tax_id(raw_name))
            .or_else(|| extract_uniprot_mnemonic_tax_id(&enriched_acc));
        (enriched_acc, self.description, tax)
    }
}

#[inline]
fn parse_gs_uniprot_ac(rest: &str) -> Option<&str> {
    let first_tok = rest.split([';', ' ', '\t']).find(|s| !s.is_empty())?;
    let stem = first_tok.split('.').next().unwrap_or(first_tok).trim();
    pvault_storage::pdom::is_canonical_uniprot_accession(stem).then_some(stem)
}

#[inline]
fn format_stockholm_member_accession(raw_name: &str, gs_ac: Option<&str>) -> String {
    let trimmed = raw_name.trim();
    if trimmed.is_empty()
        || trimmed.starts_with("sp|")
        || trimmed.starts_with("tr|")
        || trimmed.starts_with("UniRef")
        || trimmed.contains('|')
    {
        return raw_name.to_owned();
    }
    let (base_bytes, _) =
        pvault_storage::metadata::accession::strip_canonical_accession_range_bytes(
            trimmed.as_bytes(),
        );
    let base = &trimmed[..base_bytes.len()];
    let range_suffix = &trimmed[base_bytes.len()..];

    if let Some(rt) = pvault_storage::metadata::global_uniprot_reference() {
        if let std::borrow::Cow::Owned(sprot) = rt.normalize_sprot_accession(trimmed) {
            return sprot;
        }
        if let Some(ac) = gs_ac
            && let Some(rec) = rt.lookup_by_token(ac)
        {
            let primary = rec.primary_acc.as_str();
            let entry = rec.entry_name.as_str();
            if !primary.is_empty() && !entry.is_empty() {
                return format!("sp|{primary}|{entry}{range_suffix}");
            }
        }
    }

    if let Some(ac) = gs_ac {
        let base_no_ver = base.split('.').next().unwrap_or(base);
        if !base_no_ver.is_empty() && !base_no_ver.eq_ignore_ascii_case(ac) {
            return format!("tr|{ac}|{base_no_ver}{range_suffix}");
        }
    }
    raw_name.to_owned()
}

#[inline]
fn canonical_domain_instance_key(acc: &str) -> String {
    let (_, range) =
        pvault_storage::metadata::accession::strip_canonical_accession_range_bytes(acc.as_bytes());
    let ref_table = pvault_storage::metadata::global_uniprot_reference();
    let stem = pvault_storage::pdom::resolve_canonical_protein_stem(acc, ref_table.as_deref());
    match range {
        Some(r) => format!("{stem}/{}-{}", r.start, r.end()),
        None => stem.to_owned(),
    }
}

struct RawStockholmBlock {
    family_ac: String,
    family_id: String,
    gs_descriptions: HashMap<String, StockholmGsAnnotation>,
    seq_order: Vec<String>,
    aln_len: usize,
    row_offsets: Vec<u32>,
    col_arena: Vec<u32>,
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
    gs_descriptions: &mut HashMap<String, StockholmGsAnnotation>,
) {
    let gs_trimmed = gs.trim_start();
    let mut parts = gs_trimmed.split_whitespace();
    if let (Some(seq_name), Some(feat)) = (parts.next(), parts.next()) {
        let after_name = gs_trimmed[seq_name.len()..].trim_start();
        let rest = after_name.get(feat.len()..).unwrap_or("").trim();
        let is_de_os = feat == "DE" || feat == "OS";
        let parsed_ac = (feat == "AC").then(|| parse_gs_uniprot_ac(rest)).flatten();
        let tax = extract_tax_id(rest);
        if !is_de_os && tax.is_none() && parsed_ac.is_none() {
            return;
        }
        let entry = gs_descriptions.entry(seq_name.to_string()).or_default();
        if is_de_os {
            if !entry.description.is_empty() {
                entry.description.push(' ');
            }
            entry.description.push_str(rest);
        }
        if let Some(t) = tax {
            entry.tax_id = Some(t);
        }
        if let Some(ac) = parsed_ac {
            entry.uniprot_ac = Some(ac.to_owned());
        }
    }
}

#[derive(Default)]
struct StockholmBlockBuilder {
    family_ac: String,
    family_id: String,
    gs_descriptions: HashMap<String, StockholmGsAnnotation>,
    seq_order: Vec<String>,
    aln_len: usize,
    row_offsets: Vec<u32>,
    col_arena: Vec<u32>,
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
                    self.col_arena.push(u32::try_from(col)?);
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
                        self.col_arena.push(u32::try_from(col)?);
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
    let trigger = pvault_storage::config::PvaultResourceConfig::global()
        .ingest
        .writer_encode_trigger();
    let max_seqs = pvault_storage::config::PvaultResourceConfig::global()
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
                let block_bytes = block_estimated_bytes(&block);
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
        let Some(rel) = memchr::memchr2(b'=', b':', &bytes[i..]) else {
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

pub use pvault_storage::metadata::extract_uniprot_mnemonic_tax_id;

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

    let centroid_raw_name = std::mem::take(&mut seq_order[medoid_idx]);
    let (centroid_acc, c_desc, c_tax) = gs_descriptions
        .remove(&centroid_raw_name)
        .unwrap_or_default()
        .into_resolved_header(&centroid_raw_name);
    let c_termini = resolve_stockholm_termini(&centroid_acc, &c_desc);
    members.push(
        IngestMember::centroid(centroid_acc, c_desc, c_tax, u16::try_from(centroid_len)?)
            .with_termini(c_termini),
    );

    for pos in 1..num_seqs {
        let orig_idx = if pos == medoid_idx { 0 } else { pos };
        let m_start = row_offsets[orig_idx] as usize;
        let m_end = row_offsets[orig_idx + 1] as usize;
        let m_cols = &col_arena[m_start..m_end];
        let m_res = &res_arena[m_start..m_end];

        let encoded =
            encode_stockholm_member_delta(c_cols, &centroid, m_cols, m_res, &mut col_counts)?;
        let raw_name = std::mem::take(&mut seq_order[orig_idx]);
        let (acc, desc, tax) = gs_descriptions
            .remove(&raw_name)
            .unwrap_or_default()
            .into_resolved_header(&raw_name);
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
    ((b.col_arena.len() * 4)
        + b.res_arena.len()
        + (b.row_offsets.len() * 4)
        + (b.seq_order.len() * 32)) as u64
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
    if let Some(idx) = block.seq_order.iter().position(|n| n == centroid_raw_name) {
        let s = block.row_offsets[idx] as usize;
        let e = block.row_offsets[idx + 1] as usize;
        if e - s == centroid_len {
            return block.col_arena[s..e].to_vec();
        }
    }
    if let Some(idx) = block.seq_order.iter().position(|n| {
        let gs_ac = block
            .gs_descriptions
            .get(n)
            .and_then(|g| g.uniprot_ac.as_deref());
        let enriched = format_stockholm_member_accession(n, gs_ac);
        canonical_domain_instance_key(&enriched) == centroid_canon_key
    }) {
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
        gs: StockholmGsAnnotation,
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
        let (acc, desc, tax) = gs.into_resolved_header(raw_name);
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
        primary_block: RawStockholmBlock,
        dedup_mode: MemberDedupMode,
    ) -> anyhow::Result<Self> {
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
        let medoid_idx = select_consensus_medoid_index(
            num_primary,
            aln_len,
            &row_offsets,
            &col_arena,
            &res_arena,
        );
        let c_start = row_offsets[medoid_idx] as usize;
        let c_end = row_offsets[medoid_idx + 1] as usize;
        let c_cols: Vec<u32> = col_arena[c_start..c_end].to_vec();
        let centroid: Vec<Residue> = res_arena[c_start..c_end].to_vec();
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

        let centroid_raw_name = std::mem::take(&mut seq_order[medoid_idx]);
        let (centroid_acc, c_desc, c_tax) = gs_descriptions
            .remove(&centroid_raw_name)
            .unwrap_or_default()
            .into_resolved_header(&centroid_raw_name);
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
            family_ac,
            family_id,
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
            let raw_name = std::mem::take(&mut seq_order[orig_idx]);
            let m_start = row_offsets[orig_idx] as usize;
            let m_end = row_offsets[orig_idx + 1] as usize;
            let gs = gs_descriptions.remove(&raw_name).unwrap_or_default();
            state.push_or_merge_aligned_member(
                primary_bit,
                &c_cols,
                &raw_name,
                gs,
                (&col_arena[m_start..m_end], &res_arena[m_start..m_end]),
                dedup_mode,
            )?;
        }
        Ok(state)
    }

    fn merge_secondary_block(
        &mut self,
        tier_bit: u8,
        mut sec_block: RawStockholmBlock,
    ) -> anyhow::Result<()> {
        let has_new = sec_block
            .seq_order
            .iter()
            .any(|name| !self.acc_to_idx.contains_key(name));
        if !has_new {
            for name in &sec_block.seq_order {
                if let Some(&idx) = self.acc_to_idx.get(name) {
                    self.member_tiers[idx] |= tier_bit;
                }
            }
            return Ok(());
        }
        let mapped_c_cols = map_centroid_columns_to_block(
            &self.centroid_raw_name,
            &self.centroid_canon_key,
            self.centroid.len(),
            &sec_block,
        );
        self.members.reserve(sec_block.seq_order.len());
        self.member_tiers.reserve(sec_block.seq_order.len());
        for orig_idx in 0..sec_block.seq_order.len() {
            let raw_name = std::mem::take(&mut sec_block.seq_order[orig_idx]);
            let m_start = sec_block.row_offsets[orig_idx] as usize;
            let m_end = sec_block.row_offsets[orig_idx + 1] as usize;
            let gs = sec_block
                .gs_descriptions
                .remove(&raw_name)
                .unwrap_or_default();
            self.push_or_merge_aligned_member(
                tier_bit,
                &mapped_c_cols,
                &raw_name,
                gs,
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
                seed_block,
                MemberDedupMode::IndexForSecondaryMerge,
            )?;
            st.merge_secondary_block(PfamTier::Full.bit(), full_block)?;
            st
        }
        [Some(seed_block), None] => MultiTierClusterState::from_primary_block(
            PfamTier::Seed.bit(),
            seed_block,
            MemberDedupMode::ProbeOnly,
        )?,
        [None, Some(full_block)] => MultiTierClusterState::from_primary_block(
            PfamTier::Full.bit(),
            full_block,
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

/// Order-independent out-of-core spool for the small `Pfam-A.seed` tier (`~224 MiB` compressed),
/// indexed in RAM by `PFxxxxx -> (offset, byte_len)` (`< 4 MiB` for `53,275` families) while
/// `Pfam-A.full.gz` (`38 GiB`) streams one family block at a time (`INV-PFAM39-RAM-BUDGET-2`).
struct SpoolIndexedStockholmTier {
    file: std::fs::File,
    index: HashMap<String, (u64, u32)>,
    order: Vec<String>,
}

impl SpoolIndexedStockholmTier {
    fn from_reader_in<R: BufRead>(reader: R, spool_dir: Option<&Path>) -> anyhow::Result<Self> {
        use std::io::{BufWriter, Write};
        let raw_file = match spool_dir {
            Some(dir) => tempfile::tempfile_in(dir)?,
            None => tempfile::tempfile()?,
        };
        let mut writer = BufWriter::with_capacity(512 * 1024, raw_file);
        let mut offset = 0u64;
        let mut index = HashMap::with_capacity(65_536);
        let mut order = Vec::with_capacity(65_536);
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
        pvault_storage::spool::punch_or_evict_owned_spool_range(
            &self.file,
            offset,
            u64::from(byte_len),
        );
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
        if let Some(gs) = block.gs_descriptions.get(seq_name) {
            put_str(out, &gs.description)?;
            put_u32(out, gs.tax_id.map_or(u32::MAX, TaxId::get));
            put_str(out, gs.uniprot_ac.as_deref().unwrap_or(""))?;
        } else {
            put_u32(out, 0);
            put_u32(out, u32::MAX);
            put_u32(out, 0);
        }
    }
    put_u32(out, u32::try_from(block.row_offsets.len())?);
    for &ro in &block.row_offsets {
        put_u32(out, ro);
    }
    put_u32(out, u32::try_from(block.col_arena.len())?);
    for &col in &block.col_arena {
        put_u32(out, col);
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
        let description = take_str(&mut pos)?;
        let raw_tax = take_u32(&mut pos)?;
        let uniprot_ac_raw = take_str(&mut pos)?;
        let tax_id = (raw_tax > 0).then(|| TaxId::new(raw_tax)).flatten();
        let uniprot_ac = (!uniprot_ac_raw.is_empty()).then_some(uniprot_ac_raw);
        if !description.is_empty() || tax_id.is_some() || uniprot_ac.is_some() {
            gs_descriptions.insert(
                seq_name.clone(),
                StockholmGsAnnotation {
                    description,
                    tax_id,
                    uniprot_ac,
                },
            );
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
        col_arena.push(take_u32(&mut pos)?);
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
        let group_seqs: usize = group.iter().flatten().map(|b| b.seq_order.len()).sum();
        let group_bytes: u64 = group.iter().flatten().map(block_estimated_bytes).sum();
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
/// using the Seed-First Canonical Centroid Rule (`INV-P2-PFAM-TIERS`, `INV-PFAM39-RAM-BUDGET-2`),
/// spooling `Seed` into `spool_dir` (when provided) to avoid `/tmp` `tmpfs` RAM usage while
/// streaming `Full` block-by-block.
pub fn parse_pfam_multi_tier_stockholm_with_spool_dir<R1, R2, F>(
    seed_reader: R1,
    full_reader: Option<R2>,
    spool_dir: Option<&Path>,
    mut on_cluster: F,
) -> anyhow::Result<usize>
where
    R1: BufRead,
    R2: BufRead,
    F: FnMut(IngestCluster, Vec<u8>) -> anyhow::Result<()>,
{
    let mut batcher = MultiTierBatchAccumulator::new();

    let Some(r_full) = full_reader else {
        let mut s_seed = StockholmBlockStream::new(seed_reader);
        while let Some(b_seed) = s_seed.next_block()? {
            batcher.push_group([Some(b_seed), None], &mut on_cluster)?;
        }
        return batcher.finish(&mut on_cluster);
    };

    let mut seed_spool = SpoolIndexedStockholmTier::from_reader_in(seed_reader, spool_dir)?;
    let mut scratch = Vec::with_capacity(64 * 1024);

    let mut s_full = StockholmBlockStream::new(r_full);
    while let Some(b_full) = s_full.next_block()? {
        let key = block_family_key(&b_full);
        let b_seed = seed_spool.take_block(key, &mut scratch)?;
        batcher.push_group([b_seed, Some(b_full)], &mut on_cluster)?;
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn test_detect_pfam_tier_from_path_seed_full_and_rejects_retired_rp() {
        assert_eq!(
            detect_pfam_tier_from_path(Path::new("/data/Pfam-A.seed.gz")),
            Some(PfamTier::Seed)
        );
        assert_eq!(
            detect_pfam_tier_from_path(Path::new("/data/Pfam-A.full.gz")),
            Some(PfamTier::Full)
        );
        assert_eq!(
            detect_pfam_tier_from_path(Path::new("/data/Pfam-A.rp15.gz")),
            None
        );
        assert_eq!(
            detect_pfam_tier_from_path(Path::new("/data/Pfam-A.rp35.gz")),
            None
        );
    }

    #[test]
    fn test_multi_tier_spooled_stockholm_preserves_mnemonic_tax_ids_and_dedups_seed_full()
    -> anyhow::Result<()> {
        let seed_sto = "\
# STOCKHOLM 1.0
#=GF ID 7tm_1
#=GF AC PF00001.24
#=GS OPRD_MOUSE/66-318 DE P32300.1
#=GS OPRM_HUMAN/70-322 DE P35372.2
OPRD_MOUSE/66-318 ACDEFGHIKLMNPQRSTVWY
OPRM_HUMAN/70-322 ACDEFGHIKLMNPQRSTVWY
//
# STOCKHOLM 1.0
#=GF ID SeedOnlyFam
#=GF AC PF09999.1
P99999_HUMAN/1-20 ACDEFGHIKLMNPQRSTVWY
//
";
        let full_sto = "\
# STOCKHOLM 1.0
#=GF ID FullOnlyFam
#=GF AC PF08888.1
Q88888/1-20 ACDEFGHIKLMNPQRSTVWY
//
# STOCKHOLM 1.0
#=GF ID 7tm_1
#=GF AC PF00001.24
#=GS OPRD_MOUSE/66-318 DE P32300.1
#=GS Q9BXC0_HUMAN/42-298 DE Q9BXC0.1
OPRD_MOUSE/66-318 ACDEFGHIKLMNPQRSTVWY
Q9BXC0_HUMAN/42-298 ACDEFGHIKLMNPQRSTVWY
A0A3P6HNI8.1/186-212 ACDEFGHIKLMNPQRSTVWY
//
";
        let mut clusters = Vec::new();
        let count = parse_pfam_multi_tier_stockholm(
            Cursor::new(seed_sto.as_bytes()),
            Some(Cursor::new(full_sto.as_bytes())),
            |cluster, tiers| {
                clusters.push((cluster, tiers));
                Ok(())
            },
        )?;
        assert_eq!(count, 3);
        let fam1 = clusters
            .iter()
            .find(|(c, _)| c.family_accession == "PF00001")
            .expect("PF00001");
        let by_acc: HashMap<&str, (Option<TaxId>, u8)> = fam1
            .0
            .members
            .iter()
            .zip(&fam1.1)
            .map(|(m, &t)| (m.accession.as_str(), (m.tax_id, t)))
            .collect();
        assert_eq!(
            by_acc.get("OPRD_MOUSE/66-318"),
            Some(&(
                TaxId::new(10090),
                PfamTier::Seed.bit() | PfamTier::Full.bit()
            ))
        );
        assert_eq!(
            by_acc.get("OPRM_HUMAN/70-322"),
            Some(&(TaxId::new(9606), PfamTier::Seed.bit()))
        );
        assert_eq!(
            by_acc.get("Q9BXC0_HUMAN/42-298"),
            Some(&(TaxId::new(9606), PfamTier::Full.bit()))
        );
        assert_eq!(
            by_acc.get("A0A3P6HNI8.1/186-212"),
            Some(&(None, PfamTier::Full.bit()))
        );
        let full_only = clusters
            .iter()
            .find(|(c, _)| c.family_accession == "PF08888")
            .expect("PF08888");
        assert_eq!(full_only.1, vec![PfamTier::Full.bit()]);
        let seed_only = clusters
            .iter()
            .find(|(c, _)| c.family_accession == "PF09999")
            .expect("PF09999");
        assert_eq!(seed_only.1, vec![PfamTier::Seed.bit()]);
        Ok(())
    }

    #[test]
    fn test_stockholm_gs_ac_enriches_trembl_and_unifies_cross_tier_protein_stems()
    -> anyhow::Result<()> {
        let seed_sto = "\
# STOCKHOLM 1.0
#=GF ID Recep_L_domain
#=GF AC PF01030.25
#=GS EGFR_HUMAN/57-76 AC P00533.4
#=GS A0A023GPK8_9BACT/12-31 AC A0A023GPK8.1
EGFR_HUMAN/57-76       ACDEFGHIKLMNPQRSTVWY
A0A023GPK8_9BACT/12-31 ACDEFGHIKLMNPQRSTVWY
//
";
        let full_sto = "\
# STOCKHOLM 1.0
#=GF ID Recep_L_domain
#=GF AC PF01030.25
P00533.4/57-76     ACDEFGHIKLMNPQRSTVWY
A0A023GPK8.1/12-32 ACDEFGHIKLMNPQRSTVWY
//
";
        let mut clusters = Vec::new();
        parse_pfam_multi_tier_stockholm(
            Cursor::new(seed_sto.as_bytes()),
            Some(Cursor::new(full_sto.as_bytes())),
            |cluster, tiers| {
                clusters.push((cluster, tiers));
                Ok(())
            },
        )?;
        assert_eq!(clusters.len(), 1);
        let (cluster, tiers) = &clusters[0];
        // EGFR_HUMAN/57-76 (Seed) + P00533.4/57-76 (Full) share identical canonical key `P00533/57-76` -> merged!
        // A0A023GPK8_9BACT/12-31 (Seed) vs A0A023GPK8.1/12-32 (Full) differ in 1-aa end -> 2 rows sharing stem `A0A023GPK8`!
        assert_eq!(cluster.members.len(), 3);
        assert_eq!(tiers[0], PfamTier::Seed.bit() | PfamTier::Full.bit());
        assert!(
            cluster.members[0]
                .accession
                .contains("P00533|EGFR_HUMAN/57-76")
        );
        assert_eq!(
            cluster.members[1].accession,
            "tr|A0A023GPK8|A0A023GPK8_9BACT/12-31"
        );
        assert_eq!(
            pvault_storage::pdom::extract_uniprot_protein_stem(&cluster.members[1].accession),
            pvault_storage::pdom::extract_uniprot_protein_stem(&cluster.members[2].accession),
        );
        Ok(())
    }

    #[test]
    fn test_stockholm_wide_alignment_exceeding_u16_max_columns() -> anyhow::Result<()> {
        let pad_left = ".".repeat(66_000);
        let pad_right = ".".repeat(4_000);
        let row_a = format!("{pad_left}ACDEFGHIKL{pad_right}");
        let row_b = format!("{pad_left}ACDEFGHIKM{pad_right}");
        let seed_sto = format!(
            "# STOCKHOLM 1.0\n#=GF ID WideFam\n#=GF AC PF77777.1\nP10001/1-10 {row_a}\n//\n"
        );
        let full_sto = format!(
            "# STOCKHOLM 1.0\n#=GF ID WideFam\n#=GF AC PF77777.1\nP10001/1-10 {row_a}\nP10002/1-10 {row_b}\n//\n"
        );
        let mut clusters = Vec::new();
        let n = parse_pfam_multi_tier_stockholm(
            Cursor::new(seed_sto.as_bytes()),
            Some(Cursor::new(full_sto.as_bytes())),
            |c, t| {
                clusters.push((c, t));
                Ok(())
            },
        )?;
        assert_eq!(n, 1);
        assert_eq!(clusters[0].0.members.len(), 2);
        assert_eq!(
            clusters[0].1,
            vec![
                PfamTier::Seed.bit() | PfamTier::Full.bit(),
                PfamTier::Full.bit()
            ]
        );
        Ok(())
    }
}
