//! Streaming Single-File `ColabFold` / `MMseqs2` Flat TSV Ingest (`pvault_ingest::a3m_ingest::colabfold_tsv`).

use super::{
    ClusterProfileAccumulator, PARALLEL_BLOCK_BATCH, PARALLEL_BYTE_BUDGET, PARALLEL_SEQ_BATCH,
    ParsedFastaHeader, PendingRawA3mBlock, accumulate_col_counts_from_delta_adaptive,
    build_cluster_from_a3m_bytes, count_fasta_headers, parse_fasta_header, trim_ascii_slice,
};
use crate::stockholm::IngestCluster;
use pvault_core::delta::EncodedMemberDelta;
use pvault_core::search::{AlignerScratch, align_query_to_centroid_with_threshold};
use pvault_core::types::Residue;
use rayon::prelude::*;
use std::io::BufRead;

struct PendingUnalignedTsvCluster {
    family_name: String,
    members: Vec<(ParsedFastaHeader, Vec<Residue>)>,
}

fn build_cluster_from_unaligned_tsv(
    raw: PendingUnalignedTsvCluster,
) -> anyhow::Result<IngestCluster> {
    let member_cap = raw.members.len();
    let mut iter = raw.members.into_iter();
    let (c_hdr, centroid) = iter
        .next()
        .ok_or_else(|| anyhow::anyhow!("Empty TSV cluster '{}'", raw.family_name))?;
    let mut acc = ClusterProfileAccumulator::new(
        centroid,
        c_hdr.accession,
        c_hdr.description,
        c_hdr.tax_id,
        member_cap,
    )?;

    let mut scratch = AlignerScratch::new();
    for (m_hdr, m_seq) in iter {
        let m_seq_len = u16::try_from(m_seq.len())?;
        let aln = align_query_to_centroid_with_threshold(&acc.centroid, &m_seq, 0, &mut scratch)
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
            m_hdr.accession,
            m_hdr.description,
            m_hdr.tax_id,
            EncodedMemberDelta {
                delta: aln.query_to_centroid,
                seq_len: m_seq_len,
                pct_id: aln.pct_id,
                cov: aln.cov_query,
            },
        );
    }

    let fam = if raw.family_name.is_empty() {
        acc.members[0].accession.clone()
    } else {
        raw.family_name
    };
    Ok(acc.into_cluster(fam.clone(), fam))
}

enum PendingColabFoldCluster {
    AlignedA3m(PendingRawA3mBlock),
    Unaligned(PendingUnalignedTsvCluster),
}

fn unescape_tsv_payload(raw: &str) -> Vec<u8> {
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'\\' && i + 1 < bytes.len() {
            match bytes[i + 1] {
                b'n' => {
                    out.push(b'\n');
                    i += 2;
                    continue;
                }
                b't' => {
                    out.push(b'\t');
                    i += 2;
                    continue;
                }
                b'0' => {
                    out.push(0);
                    i += 2;
                    continue;
                }
                b'\\' => {
                    out.push(b'\\');
                    i += 2;
                    continue;
                }
                _ => {}
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    out
}

struct ColabFoldTsvState {
    pending: Vec<PendingColabFoldCluster>,
    pending_seqs: usize,
    pending_bytes: usize,
    cluster_count: usize,
    cur_cluster_id: String,
    cur_rows: Vec<(ParsedFastaHeader, String)>,
    cur_is_aligned_a3m: bool,
}

impl ColabFoldTsvState {
    fn new() -> Self {
        Self {
            pending: Vec::with_capacity(PARALLEL_BLOCK_BATCH),
            pending_seqs: 0,
            pending_bytes: 0,
            cluster_count: 0,
            cur_cluster_id: String::new(),
            cur_rows: Vec::new(),
            cur_is_aligned_a3m: false,
        }
    }

    fn flush_pending<F>(&mut self, on_cluster: &mut F) -> anyhow::Result<()>
    where
        F: FnMut(IngestCluster) -> anyhow::Result<()>,
    {
        if self.pending.is_empty() {
            return Ok(());
        }
        let built: anyhow::Result<Vec<Option<IngestCluster>>> = self
            .pending
            .par_drain(..)
            .map(|item| match item {
                PendingColabFoldCluster::AlignedA3m(b) => {
                    build_cluster_from_a3m_bytes(&b.bytes, &b.family_name)
                }
                PendingColabFoldCluster::Unaligned(u) => {
                    build_cluster_from_unaligned_tsv(u).map(Some)
                }
            })
            .collect();
        self.pending_seqs = 0;
        self.pending_bytes = 0;
        for cluster in built?.into_iter().flatten() {
            on_cluster(cluster)?;
            self.cluster_count += 1;
        }
        Ok(())
    }

    fn enqueue_cluster<F>(
        &mut self,
        item: PendingColabFoldCluster,
        cluster_seqs: usize,
        cluster_bytes: usize,
        on_cluster: &mut F,
    ) -> anyhow::Result<()>
    where
        F: FnMut(IngestCluster) -> anyhow::Result<()>,
    {
        if !self.pending.is_empty()
            && (self.pending.len() >= PARALLEL_BLOCK_BATCH
                || self.pending_seqs + cluster_seqs > PARALLEL_SEQ_BATCH
                || self.pending_bytes + cluster_bytes > PARALLEL_BYTE_BUDGET)
        {
            self.flush_pending(on_cluster)?;
        }
        self.pending_seqs += cluster_seqs;
        self.pending_bytes += cluster_bytes;
        self.pending.push(item);
        if self.pending.len() >= PARALLEL_BLOCK_BATCH
            || self.pending_seqs >= PARALLEL_SEQ_BATCH
            || self.pending_bytes >= PARALLEL_BYTE_BUDGET
        {
            self.flush_pending(on_cluster)?;
        }
        Ok(())
    }

    fn flush_grouped_cluster<F>(&mut self, on_cluster: &mut F) -> anyhow::Result<()>
    where
        F: FnMut(IngestCluster) -> anyhow::Result<()>,
    {
        if self.cur_rows.is_empty() {
            return Ok(());
        }
        let row_count = self.cur_rows.len();
        let centroid_len = self.cur_rows[0]
            .1
            .bytes()
            .filter(u8::is_ascii_uppercase)
            .count();
        let all_match_centroid_cols = self.cur_rows.iter().skip(1).all(|(_, s)| {
            s.bytes()
                .filter(|b| b.is_ascii_uppercase() || *b == b'-')
                .count()
                == centroid_len
        });

        if self.cur_is_aligned_a3m && all_match_centroid_cols {
            let mut a3m_buf = Vec::new();
            for (hdr, seq) in self.cur_rows.drain(..) {
                a3m_buf.push(b'>');
                a3m_buf.extend_from_slice(hdr.accession.as_bytes());
                if !hdr.description.is_empty() {
                    a3m_buf.push(b' ');
                    a3m_buf.extend_from_slice(hdr.description.as_bytes());
                }
                a3m_buf.push(b'\n');
                a3m_buf.extend_from_slice(seq.as_bytes());
                a3m_buf.push(b'\n');
            }
            let byte_len = a3m_buf.len();
            self.enqueue_cluster(
                PendingColabFoldCluster::AlignedA3m(PendingRawA3mBlock {
                    family_name: self.cur_cluster_id.clone(),
                    bytes: a3m_buf,
                }),
                row_count,
                byte_len,
                on_cluster,
            )?;
        } else {
            let mut members = Vec::with_capacity(row_count);
            let mut byte_len = 0usize;
            for (hdr, seq_str) in self.cur_rows.drain(..) {
                let mut residues = Vec::with_capacity(seq_str.len());
                for &b in seq_str.as_bytes() {
                    if b == b'-' || b == b'.' || b == b'*' || b.is_ascii_whitespace() {
                        continue;
                    }
                    let res = Residue::from_ascii(b).ok_or_else(|| {
                        anyhow::anyhow!(
                            "Invalid residue '{}' in ColabFold TSV sequence '{}'",
                            b as char,
                            hdr.accession
                        )
                    })?;
                    residues.push(res);
                }
                if residues.is_empty() {
                    anyhow::bail!(
                        "ColabFold TSV sequence '{}' in cluster '{}' has 0 residues",
                        hdr.accession,
                        self.cur_cluster_id
                    );
                }
                super::restore_special_residues_from_global_ref(
                    &hdr.accession,
                    &hdr.description,
                    &mut residues,
                );
                byte_len += hdr.accession.len() + hdr.description.len() + residues.len();
                members.push((hdr, residues));
            }
            self.enqueue_cluster(
                PendingColabFoldCluster::Unaligned(PendingUnalignedTsvCluster {
                    family_name: self.cur_cluster_id.clone(),
                    members,
                }),
                row_count,
                byte_len,
                on_cluster,
            )?;
        }
        Ok(())
    }
}

/// Streams a `ColabFold` / `MMseqs2` flat `.tsv` or `.tsv.gz` export (`colabfold_envdb_202108_db.tsv`,
/// `uniref30_2302_db.tsv`) in a single bounded-memory pass.
pub fn parse_colabfold_tsv_stream<R: BufRead, F>(
    mut reader: R,
    mut on_cluster: F,
) -> anyhow::Result<usize>
where
    F: FnMut(IngestCluster) -> anyhow::Result<()>,
{
    let mut state = ColabFoldTsvState::new();
    let mut line = String::new();
    let mut line_no = 0usize;
    loop {
        line.clear();
        if reader.read_line(&mut line)? == 0 {
            break;
        }
        line_no += 1;
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.trim().is_empty() || trimmed.trim_start().starts_with('#') {
            continue;
        }

        let Some((col1, rest)) = trimmed.split_once('\t') else {
            anyhow::bail!("Expected tab-separated columns on ColabFold TSV line {line_no}");
        };
        let cluster_id = col1.trim();
        let rest_trimmed = rest.trim();

        if !rest_trimmed.contains('\t')
            && rest_trimmed.starts_with('>')
            && (rest_trimmed.contains("\\n") || rest_trimmed.contains('\n'))
        {
            let unescaped = unescape_tsv_payload(rest_trimmed);
            let unescaped_trimmed = trim_ascii_slice(&unescaped);
            if unescaped_trimmed.first() == Some(&b'>') && unescaped_trimmed.contains(&b'\n') {
                state.flush_grouped_cluster(&mut on_cluster)?;
                state.cur_cluster_id.clear();
                state.cur_is_aligned_a3m = false;

                let seq_count = count_fasta_headers(&unescaped).max(1);
                let byte_len = unescaped.len();
                state.enqueue_cluster(
                    PendingColabFoldCluster::AlignedA3m(PendingRawA3mBlock {
                        family_name: cluster_id.to_string(),
                        bytes: unescaped,
                    }),
                    seq_count,
                    byte_len,
                    &mut on_cluster,
                )?;
                continue;
            }
        }

        if cluster_id != state.cur_cluster_id {
            state.flush_grouped_cluster(&mut on_cluster)?;
            state.cur_cluster_id.clear();
            state.cur_cluster_id.push_str(cluster_id);
            state.cur_is_aligned_a3m = false;
        }

        let (hdr, seq_str) = if let Some((col2, col3)) = rest_trimmed.split_once('\t') {
            (parse_fasta_header(col2), col3.trim())
        } else {
            let member_ord = state.cur_rows.len();
            let acc = if member_ord == 0 {
                cluster_id.to_string()
            } else {
                format!("{cluster_id}_{member_ord}")
            };
            (parse_fasta_header(&acc), rest_trimmed)
        };

        if seq_str.bytes().any(|b| b == b'-' || b.is_ascii_lowercase()) {
            state.cur_is_aligned_a3m = true;
        }
        state.cur_rows.push((hdr, seq_str.to_string()));
    }

    state.flush_grouped_cluster(&mut on_cluster)?;
    state.flush_pending(&mut on_cluster)?;
    Ok(state.cluster_count)
}
