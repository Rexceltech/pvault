//! Unaligned FASTA + `cluster.tsv` CSR Graph Ingest (`pvault_ingest::a3m_ingest::fasta_tsv`).

use super::{
    BorrowedHeaderView, ClusterProfileAccumulator, accumulate_col_counts_from_delta_adaptive,
    parse_fasta_header_view, trim_ascii_slice,
};
use crate::stockholm::IngestCluster;
use pvault_core::search::{AlignerScratch, align_query_to_centroid_with_threshold};
use pvault_core::types::{Residue, TaxId};
use rayon::prelude::*;
use std::hash::{Hash, Hasher};
use std::io::BufRead;

/// 16-byte stack-inline header span referencing `FlatFastaCorpus::header_arena`.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub(crate) struct FlatHeaderSpan {
    pub(crate) acc_start: u64,
    pub(crate) acc_len: u16,
    pub(crate) desc_len: u16,
    pub(crate) tax_id: Option<TaxId>,
}

/// 16-byte accession alias span referencing `FlatFastaCorpus::header_arena`.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
struct AliasSpan {
    byte_start: u64,
    byte_len: u16,
    _pad: u16,
    seq_idx: u32,
}

#[inline]
fn hash_bytes_u64(bytes: &[u8]) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    bytes.hash(&mut hasher);
    hasher.finish()
}

/// Flat Compressed Sparse Row (CSR) sequence & header corpus for unaligned FASTA ingestion.
struct FlatFastaCorpus {
    header_arena: Vec<u8>,
    headers: Vec<FlatHeaderSpan>,
    seq_offsets: Vec<u64>,
    res_arena: Vec<Residue>,
    alias_spans: Vec<AliasSpan>,
    alias_table: Vec<u32>,
    alias_mask: usize,
}

impl FlatFastaCorpus {
    fn from_reader<R: BufRead>(mut reader: R) -> anyhow::Result<Self> {
        let mut header_arena: Vec<u8> = Vec::new();
        let mut headers: Vec<FlatHeaderSpan> = Vec::new();
        let mut seq_offsets: Vec<u64> = vec![0];
        let mut res_arena: Vec<Residue> = Vec::new();
        let mut alias_spans: Vec<AliasSpan> = Vec::new();

        let mut raw_line = Vec::with_capacity(512);
        let mut in_seq = false;

        loop {
            raw_line.clear();
            let n = reader.read_until(b'\n', &mut raw_line)?;
            if n == 0 {
                break;
            }
            let trimmed = trim_ascii_slice(&raw_line);
            if trimmed.is_empty() || trimmed[0] == b';' {
                continue;
            }
            if trimmed[0] == b'>' {
                if in_seq {
                    Self::finalize_fasta_seq(
                        &header_arena,
                        &headers,
                        &mut seq_offsets,
                        &mut res_arena,
                    )?;
                }
                let hdr_str = simdutf8::basic::from_utf8(trimmed)
                    .map_err(|e| anyhow::anyhow!("Invalid UTF-8 in FASTA header: {e}"))?;
                Self::push_fasta_header(
                    hdr_str,
                    &mut header_arena,
                    &mut headers,
                    &mut alias_spans,
                )?;
                in_seq = true;
            } else if in_seq {
                for &b in trimmed {
                    if b == b'-' || b == b'.' || b == b'*' || b.is_ascii_whitespace() {
                        continue;
                    }
                    let res = Residue::from_ascii(b).ok_or_else(|| {
                        let acc = Self::last_acc_str(&header_arena, &headers);
                        anyhow::anyhow!(
                            "Invalid residue byte '{}' (0x{b:02x}) in FASTA sequence '{acc}'",
                            b as char
                        )
                    })?;
                    res_arena.push(res);
                }
            } else if trimmed[0] != b'#' {
                anyhow::bail!("Encountered FASTA sequence line before any '>' header");
            }
        }

        if in_seq {
            Self::finalize_fasta_seq(&header_arena, &headers, &mut seq_offsets, &mut res_arena)?;
        }

        let (alias_table, alias_mask) = Self::build_alias_table(&header_arena, &alias_spans);

        Ok(Self {
            header_arena,
            headers,
            seq_offsets,
            res_arena,
            alias_spans,
            alias_table,
            alias_mask,
        })
    }

    fn last_acc_str<'a>(header_arena: &'a [u8], headers: &[FlatHeaderSpan]) -> &'a str {
        let last_hdr = headers[headers.len() - 1];
        #[expect(
            clippy::cast_possible_truncation,
            reason = "in-memory header_arena offset came from Vec<u8>::len() (usize)"
        )]
        let acc_s = last_hdr.acc_start as usize;
        simdutf8::basic::from_utf8(&header_arena[acc_s..acc_s + usize::from(last_hdr.acc_len)])
            .unwrap_or("UNKNOWN")
    }

    fn finalize_fasta_seq(
        header_arena: &[u8],
        headers: &[FlatHeaderSpan],
        seq_offsets: &mut Vec<u64>,
        res_arena: &mut [Residue],
    ) -> anyhow::Result<()> {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "in-memory seq_offsets came from Vec<Residue>::len() (usize)"
        )]
        let prev_start = seq_offsets[headers.len() - 1] as usize;
        let cur_len = res_arena.len() - prev_start;
        if cur_len == 0 {
            let acc = Self::last_acc_str(header_arena, headers);
            anyhow::bail!("FASTA sequence '{acc}' has 0 residues");
        }
        let _ = u16::try_from(cur_len).map_err(|_| {
            let acc = Self::last_acc_str(header_arena, headers);
            anyhow::anyhow!("FASTA sequence '{acc}' length {cur_len} exceeds u16::MAX")
        })?;
        let last_hdr = headers[headers.len() - 1];
        #[expect(
            clippy::cast_possible_truncation,
            reason = "in-memory header_arena offset came from Vec<u8>::len() (usize)"
        )]
        let acc_s = last_hdr.acc_start as usize;
        let acc_e = acc_s + usize::from(last_hdr.acc_len);
        let desc_e = acc_e + usize::from(last_hdr.desc_len);
        let acc = simdutf8::basic::from_utf8(&header_arena[acc_s..acc_e]).unwrap_or("");
        let desc = simdutf8::basic::from_utf8(&header_arena[acc_e..desc_e]).unwrap_or("");
        super::restore_special_residues_from_global_ref(acc, desc, &mut res_arena[prev_start..]);
        seq_offsets.push(res_arena.len() as u64);
        Ok(())
    }

    fn push_fasta_header(
        hdr_str: &str,
        header_arena: &mut Vec<u8>,
        headers: &mut Vec<FlatHeaderSpan>,
        alias_spans: &mut Vec<AliasSpan>,
    ) -> anyhow::Result<()> {
        let view = parse_fasta_header_view(hdr_str);
        let acc_start = header_arena.len() as u64;
        let acc_len = u16::try_from(view.accession.len())
            .map_err(|_| anyhow::anyhow!("FASTA accession length exceeds u16::MAX"))?;
        let desc_bytes =
            &view.description.as_bytes()[..view.description.len().min(usize::from(u16::MAX))];
        #[expect(
            clippy::cast_possible_truncation,
            reason = "desc_bytes slice length is explicitly clamped to <= u16::MAX"
        )]
        let desc_len = desc_bytes.len() as u16;
        header_arena.extend_from_slice(view.accession.as_bytes());
        header_arena.extend_from_slice(desc_bytes);

        let idx_u32 = u32::try_from(headers.len())
            .map_err(|_| anyhow::anyhow!("FASTA sequence count exceeds u32::MAX"))?;
        push_accession_alias_spans(alias_spans, acc_start, view.accession, idx_u32);
        headers.push(FlatHeaderSpan {
            acc_start,
            acc_len,
            desc_len,
            tax_id: view.tax_id,
        });
        Ok(())
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "in-memory header_arena offsets, hash slots, and alias indices (< u32::MAX) fit in target widths"
    )]
    fn build_alias_table(header_arena: &[u8], alias_spans: &[AliasSpan]) -> (Vec<u32>, usize) {
        let table_cap = (alias_spans.len() * 2).next_power_of_two().max(16);
        let alias_mask = table_cap - 1;
        let mut alias_table = vec![u32::MAX; table_cap];
        for (alias_idx, span) in alias_spans.iter().enumerate() {
            let s = span.byte_start as usize;
            let key = &header_arena[s..s + usize::from(span.byte_len)];
            let mut slot = (hash_bytes_u64(key) as usize) & alias_mask;
            loop {
                let existing = alias_table[slot];
                if existing == u32::MAX {
                    alias_table[slot] = alias_idx as u32;
                    break;
                }
                let ex_span = alias_spans[existing as usize];
                let ex_s = ex_span.byte_start as usize;
                let ex_key = &header_arena[ex_s..ex_s + usize::from(ex_span.byte_len)];
                if ex_key == key {
                    break;
                }
                slot = (slot + 1) & alias_mask;
            }
        }
        (alias_table, alias_mask)
    }

    #[inline]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "in-memory seq_offsets came from Vec<Residue>::len() (usize)"
    )]
    fn seq_slice(&self, seq_idx: u32) -> &[Residue] {
        let i = seq_idx as usize;
        let s = self.seq_offsets[i] as usize;
        let e = self.seq_offsets[i + 1] as usize;
        &self.res_arena[s..e]
    }

    #[inline]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "in-memory header_arena offset came from Vec<u8>::len() (usize)"
    )]
    fn header_view(&self, seq_idx: u32) -> BorrowedHeaderView<'_> {
        let h = self.headers[seq_idx as usize];
        let acc_s = h.acc_start as usize;
        let acc_e = acc_s + usize::from(h.acc_len);
        let desc_e = acc_e + usize::from(h.desc_len);
        let acc = simdutf8::basic::from_utf8(&self.header_arena[acc_s..acc_e]).unwrap_or("");
        let desc = simdutf8::basic::from_utf8(&self.header_arena[acc_e..desc_e]).unwrap_or("");
        BorrowedHeaderView {
            accession: acc,
            description: desc,
            tax_id: h.tax_id,
            pre_meta: None,
        }
    }

    #[inline]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "in-memory header_arena offset and masked hash slot fit in usize"
    )]
    fn lookup_accession(&self, needle: &str) -> Option<u32> {
        if self.alias_spans.is_empty() {
            return None;
        }
        let needle_bytes = needle.as_bytes();
        let mut slot = (hash_bytes_u64(needle_bytes) as usize) & self.alias_mask;
        loop {
            let entry = self.alias_table[slot];
            if entry == u32::MAX {
                return None;
            }
            let span = self.alias_spans[entry as usize];
            let s = span.byte_start as usize;
            let key = &self.header_arena[s..s + usize::from(span.byte_len)];
            if key == needle_bytes {
                return Some(span.seq_idx);
            }
            slot = (slot + 1) & self.alias_mask;
        }
    }
}

fn push_accession_alias_spans(
    alias_spans: &mut Vec<AliasSpan>,
    acc_start: u64,
    acc: &str,
    seq_idx: u32,
) {
    if let Ok(len_u16) = u16::try_from(acc.len()) {
        alias_spans.push(AliasSpan {
            byte_start: acc_start,
            byte_len: len_u16,
            _pad: 0,
            seq_idx,
        });
    }
    let mut parts = acc.split('|');
    if let (Some(db), Some(primary), Some(entry)) = (parts.next(), parts.next(), parts.next()) {
        let primary_off = (db.len() + 1) as u64;
        if !primary.is_empty()
            && let Ok(plen) = u16::try_from(primary.len())
        {
            alias_spans.push(AliasSpan {
                byte_start: acc_start + primary_off,
                byte_len: plen,
                _pad: 0,
                seq_idx,
            });
        }
        let entry_off = primary_off + (primary.len() as u64) + 1;
        if !entry.is_empty()
            && let Ok(elen) = u16::try_from(entry.len())
        {
            alias_spans.push(AliasSpan {
                byte_start: acc_start + entry_off,
                byte_len: elen,
                _pad: 0,
                seq_idx,
            });
        }
    }
}

fn build_cluster_from_csr_slice(
    corpus: &FlatFastaCorpus,
    rep_idx: u32,
    member_indices: &[u32],
) -> anyhow::Result<IngestCluster> {
    let centroid = corpus.seq_slice(rep_idx).to_vec();
    let c_hdr = corpus.header_view(rep_idx);
    let fam_name = c_hdr.accession.to_string();
    let mut acc = ClusterProfileAccumulator::new(
        centroid,
        c_hdr.accession.to_string(),
        c_hdr.description.to_string(),
        c_hdr.tax_id,
        member_indices.len(),
    )?;

    let mut scratch = AlignerScratch::new();
    for &m_idx in &member_indices[1..] {
        let m_seq = corpus.seq_slice(m_idx);
        let m_hdr = corpus.header_view(m_idx);
        let m_seq_len = u16::try_from(m_seq.len())?;

        let aln = align_query_to_centroid_with_threshold(&acc.centroid, m_seq, 0, &mut scratch)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "Unexpected threshold rejection at min_pct_id=0 for member '{}'",
                    m_hdr.accession
                )
            })?;
        acc.col_counts
            .ensure_capacity_for_next_member(acc.members.len());
        accumulate_col_counts_from_delta_adaptive(
            &acc.centroid,
            &aln.query_to_centroid,
            &mut acc.col_counts,
        );

        acc.push_encoded_member(
            m_hdr.accession.to_string(),
            m_hdr.description.to_string(),
            m_hdr.tax_id,
            pvault_core::delta::EncodedMemberDelta {
                delta: aln.query_to_centroid,
                seq_len: m_seq_len,
                pct_id: aln.pct_id,
                cov: aln.cov_query,
            },
        );
    }

    Ok(acc.into_cluster(fam_name.clone(), fam_name))
}

#[repr(C)]
#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct CsrClusterEdge {
    cluster_ord: u32,
    mem_idx: u32,
    edge_ord: u32,
}

fn build_csr_from_edges(
    mut raw_edges: Vec<CsrClusterEdge>,
    num_clusters: usize,
) -> (Vec<u64>, Vec<u32>) {
    raw_edges.par_sort_unstable();
    raw_edges.dedup_by(|a, b| a.cluster_ord == b.cluster_ord && a.mem_idx == b.mem_idx);
    raw_edges.par_sort_unstable_by(|a, b| {
        a.cluster_ord
            .cmp(&b.cluster_ord)
            .then_with(|| a.edge_ord.cmp(&b.edge_ord))
    });

    let mut cluster_offsets = Vec::with_capacity(num_clusters + 1);
    let mut member_indices = Vec::with_capacity(raw_edges.len());
    cluster_offsets.push(0u64);
    let mut cur_cluster = 0usize;
    for edge in raw_edges {
        while cur_cluster < edge.cluster_ord as usize {
            cluster_offsets.push(member_indices.len() as u64);
            cur_cluster += 1;
        }
        member_indices.push(edge.mem_idx);
    }
    while cluster_offsets.len() <= num_clusters {
        cluster_offsets.push(member_indices.len() as u64);
    }
    (cluster_offsets, member_indices)
}

fn read_tsv_cluster_edges<R: BufRead>(
    corpus: &FlatFastaCorpus,
    mut tsv_reader: R,
) -> anyhow::Result<(Vec<u32>, Vec<CsrClusterEdge>)> {
    let mut rep_to_cluster_ord = vec![u32::MAX; corpus.headers.len()];
    let mut cluster_reps: Vec<u32> = Vec::new();
    let mut raw_edges: Vec<CsrClusterEdge> = Vec::new();

    let mut line = String::new();
    let mut line_no = 0usize;
    let mut next_edge_ord = 1u32;
    loop {
        line.clear();
        if tsv_reader.read_line(&mut line)? == 0 {
            break;
        }
        line_no += 1;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        let rep_acc = parts.next().ok_or_else(|| {
            anyhow::anyhow!("Missing representative accession on cluster.tsv line {line_no}")
        })?;
        let mem_acc = parts.next().ok_or_else(|| {
            anyhow::anyhow!(
                "Missing member accession for representative '{rep_acc}' on cluster.tsv line {line_no}"
            )
        })?;

        let rep_idx = corpus.lookup_accession(rep_acc).ok_or_else(|| {
            anyhow::anyhow!(
                "Representative accession '{rep_acc}' on cluster.tsv line {line_no} not found in FASTA"
            )
        })?;
        let mem_idx = corpus.lookup_accession(mem_acc).ok_or_else(|| {
            anyhow::anyhow!(
                "Member accession '{mem_acc}' on cluster.tsv line {line_no} not found in FASTA"
            )
        })?;

        let cluster_ord = {
            let slot = &mut rep_to_cluster_ord[rep_idx as usize];
            if *slot == u32::MAX {
                let ord = u32::try_from(cluster_reps.len())?;
                *slot = ord;
                cluster_reps.push(rep_idx);
                raw_edges.push(CsrClusterEdge {
                    cluster_ord: ord,
                    mem_idx: rep_idx,
                    edge_ord: 0,
                });
                ord
            } else {
                *slot
            }
        };

        if mem_idx != rep_idx {
            raw_edges.push(CsrClusterEdge {
                cluster_ord,
                mem_idx,
                edge_ord: next_edge_ord,
            });
            next_edge_ord = next_edge_ord.saturating_add(1);
        }
    }

    Ok((cluster_reps, raw_edges))
}

/// Parses an unaligned FASTA stream paired with a 2-column `<rep_acc>\t<member_acc>` TSV file
/// (`mmseqs cluster` / `createtsv` format) using a flat CSR cluster graph (`cluster_reps`,
/// `cluster_offsets`, `member_indices`) with zero inner `Vec<u32>` or `HashSet<u32>` allocations.
pub fn parse_fasta_cluster_tsv<R1: BufRead, R2: BufRead, F>(
    fasta_reader: R1,
    tsv_reader: R2,
    mut on_cluster: F,
) -> anyhow::Result<usize>
where
    F: FnMut(IngestCluster) -> anyhow::Result<()>,
{
    let corpus = FlatFastaCorpus::from_reader(fasta_reader)?;
    if corpus.headers.is_empty() {
        return Ok(0);
    }

    let (cluster_reps, raw_edges) = read_tsv_cluster_edges(&corpus, tsv_reader)?;
    let num_clusters = cluster_reps.len();
    let (cluster_offsets, member_indices) = build_csr_from_edges(raw_edges, num_clusters);

    let trigger = pvault_storage::config::PvaultResourceConfig::global()
        .ingest
        .writer_encode_trigger();
    let mut cluster_count = 0usize;
    let mut chunk_start = 0usize;
    while chunk_start < num_clusters {
        let mut chunk_end = chunk_start;
        let mut wave_bytes = 0u64;
        while chunk_end < num_clusters && (chunk_end - chunk_start) < trigger.max_items.get() {
            let s = usize::try_from(cluster_offsets[chunk_end]).unwrap_or(0);
            let e = usize::try_from(cluster_offsets[chunk_end + 1]).unwrap_or(s);
            let est_cluster_bytes = ((e.saturating_sub(s).max(1)) as u64) * 512;
            if chunk_end > chunk_start
                && wave_bytes.saturating_add(est_cluster_bytes) > trigger.max_bytes.as_u64()
            {
                break;
            }
            wave_bytes = wave_bytes.saturating_add(est_cluster_bytes);
            chunk_end += 1;
        }
        let built: anyhow::Result<Vec<IngestCluster>> = (chunk_start..chunk_end)
            .into_par_iter()
            .map(|c_idx| {
                let rep_idx = cluster_reps[c_idx];
                let s = usize::try_from(cluster_offsets[c_idx]).unwrap_or(usize::MAX);
                let e = usize::try_from(cluster_offsets[c_idx + 1]).unwrap_or(usize::MAX);
                build_cluster_from_csr_slice(&corpus, rep_idx, &member_indices[s..e])
            })
            .collect();
        for cluster in built? {
            on_cluster(cluster)?;
            cluster_count += 1;
        }
        chunk_start = chunk_end;
    }

    Ok(cluster_count)
}
