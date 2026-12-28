//! Zero-DP `.a3m` Cluster Builder & NUL-Delimited Stream Parser (`pvault_ingest::a3m_ingest::a3m`).

use super::{
    ClusterProfileAccumulator, PARALLEL_BLOCK_BATCH, PARALLEL_BYTE_BUDGET, PARALLEL_SEQ_BATCH,
    ParsedFastaHeader, parse_fasta_header, restore_special_residues_a3m_from_global_ref,
    restore_special_residues_from_global_ref, strip_nul_and_outer_whitespace, trim_ascii_slice,
};
use crate::stockholm::IngestCluster;
use core::num::NonZeroU16;
use pvault_core::delta::{DeltaEncoder, EncodedMemberDelta};
use pvault_core::simd::first_mismatch_offset;
use pvault_core::types::Residue;
use rayon::prelude::*;
use std::io::BufRead;

/// Master-alignment column classification relative to Record 0 (the cluster centroid `C_k`).
#[derive(Copy, Clone, Debug)]
enum MasterCentroidCol {
    /// Record 0 has residue `ref_aa` at centroid coordinate `c_idx`.
    CentroidResidue { c_idx: usize, ref_aa: Residue },
    /// Record 0 had a deletion `'-'` at this match-state column.
    CentroidGap,
}

type RawA3mRecord<'a> = (ParsedFastaHeader, Vec<&'a [u8]>);

fn parse_a3m_records<'a>(
    trimmed_bytes: &'a [u8],
    default_family: &str,
) -> anyhow::Result<(String, String, Vec<RawA3mRecord<'a>>)> {
    let mut family_ac = String::new();
    let mut family_id = String::new();
    let mut records: Vec<RawA3mRecord<'a>> = Vec::new();

    for raw_line in trimmed_bytes.split(|&b| b == b'\n') {
        let line = raw_line.strip_suffix(b"\r").unwrap_or(raw_line);
        let line_trimmed = trim_ascii_slice(line);
        if line_trimmed.is_empty() || line_trimmed == b"//" {
            continue;
        }
        if line_trimmed[0] == b'#' {
            if let Ok(comment_str) = simdutf8::basic::from_utf8(line_trimmed)
                && let Some(gf) = comment_str.strip_prefix("#=GF ")
            {
                let gf = gf.trim_start();
                if let Some(id_val) = gf.strip_prefix("ID ") {
                    family_id = id_val.trim().to_string();
                } else if let Some(ac_val) = gf.strip_prefix("AC ") {
                    let raw_ac = ac_val.trim();
                    family_ac = raw_ac.split('.').next().unwrap_or(raw_ac).to_string();
                }
            }
            continue;
        }
        if line_trimmed[0] == b'>' {
            let hdr_str = simdutf8::basic::from_utf8(line_trimmed).map_err(|e| {
                anyhow::anyhow!("Invalid UTF-8 in A3M header line in {default_family}: {e}")
            })?;
            let parsed = parse_fasta_header(hdr_str);
            records.push((parsed, Vec::with_capacity(2)));
        } else if let Some((_, seq_slices)) = records.last_mut() {
            seq_slices.push(line_trimmed);
        } else {
            anyhow::bail!(
                "Encountered A3M sequence data before any '>' header in cluster '{default_family}'"
            );
        }
    }
    Ok((family_ac, family_id, records))
}

struct ParsedCentroidMaster {
    centroid: Vec<Residue>,
    centroid_upper: Vec<u8>,
    master_cols: Vec<MasterCentroidCol>,
    has_centroid_gaps: bool,
}

fn parse_centroid_master_cols(
    centroid_acc: &str,
    centroid_desc: &str,
    centroid_slices: &[&[u8]],
    default_family: &str,
) -> anyhow::Result<ParsedCentroidMaster> {
    let mut centroid: Vec<Residue> = Vec::new();
    let mut centroid_upper: Vec<u8> = Vec::new();
    let mut master_cols: Vec<MasterCentroidCol> = Vec::new();
    let mut has_centroid_gaps = false;

    for &slice in centroid_slices {
        for &b in slice {
            match b {
                b'.' | b' ' | b'\t' | b'\r' | b'\n' => {}
                b'-' => {
                    has_centroid_gaps = true;
                    master_cols.push(MasterCentroidCol::CentroidGap);
                }
                b'A'..=b'Z' | b'a'..=b'z' => {
                    let res = Residue::from_ascii(b).ok_or_else(|| {
                        anyhow::anyhow!(
                            "Invalid residue byte '{}' in centroid '{}' of cluster '{default_family}'",
                            b as char,
                            centroid_acc
                        )
                    })?;
                    let c_idx = centroid.len();
                    centroid.push(res);
                    centroid_upper.push(res.to_ascii_upper());
                    master_cols.push(MasterCentroidCol::CentroidResidue { c_idx, ref_aa: res });
                }
                _ => {
                    anyhow::bail!(
                        "Unexpected byte 0x{b:02x} in centroid '{centroid_acc}' of cluster '{default_family}'"
                    );
                }
            }
        }
    }
    if restore_special_residues_from_global_ref(centroid_acc, centroid_desc, &mut centroid) > 0 {
        for (dst, &res) in centroid_upper.iter_mut().zip(centroid.iter()) {
            *dst = res.to_ascii_upper();
        }
        for mc in &mut master_cols {
            if let MasterCentroidCol::CentroidResidue { c_idx, ref_aa } = mc
                && let Some(&res) = centroid.get(*c_idx)
            {
                *ref_aa = res;
            }
        }
    }
    Ok(ParsedCentroidMaster {
        centroid,
        centroid_upper,
        master_cols,
        has_centroid_gaps,
    })
}

/// Builds a single `IngestCluster` from an in-memory `.a3m` byte slice with **zero dynamic programming**.
///
/// Returns `Ok(None)` if `a3m_bytes` contains only whitespace, comments, or NUL padding.
pub fn build_cluster_from_a3m_bytes(
    a3m_bytes: &[u8],
    default_family: &str,
) -> anyhow::Result<Option<IngestCluster>> {
    let trimmed_bytes = strip_nul_and_outer_whitespace(a3m_bytes);
    if trimmed_bytes.is_empty() {
        return Ok(None);
    }

    let (family_ac, family_id, records) = parse_a3m_records(trimmed_bytes, default_family)?;
    if records.is_empty() {
        return Ok(None);
    }

    // Record 0 is the Centroid `C_k`.
    let (centroid_hdr, centroid_slices) = &records[0];
    let ParsedCentroidMaster {
        centroid,
        centroid_upper,
        master_cols,
        has_centroid_gaps,
    } = parse_centroid_master_cols(
        &centroid_hdr.accession,
        &centroid_hdr.description,
        centroid_slices,
        default_family,
    )?;

    let centroid_len = centroid.len();
    if centroid_len == 0 {
        anyhow::bail!(
            "Centroid '{}' in cluster '{default_family}' has 0 residues",
            centroid_hdr.accession
        );
    }

    let member_cap = records.len();
    let mut records_iter = records.into_iter();
    let Some((c_hdr, _)) = records_iter.next() else {
        return Ok(None);
    };
    let mut acc = ClusterProfileAccumulator::new(
        centroid,
        c_hdr.accession,
        c_hdr.description,
        c_hdr.tax_id,
        member_cap,
    )?;

    for (m_hdr, m_slices) in records_iter {
        encode_a3m_member_into_accumulator(
            &mut acc,
            &centroid_upper,
            &master_cols,
            has_centroid_gaps,
            m_hdr,
            &m_slices,
            default_family,
        )?;
    }

    let resolved_id = if !family_id.is_empty() {
        family_id
    } else if !default_family.is_empty() {
        default_family.to_string()
    } else {
        acc.members[0].accession.clone()
    };
    let resolved_ac = if family_ac.is_empty() {
        resolved_id.clone()
    } else {
        family_ac
    };

    Ok(Some(acc.into_cluster(resolved_ac, resolved_id)))
}

fn encode_a3m_member_into_accumulator(
    acc: &mut ClusterProfileAccumulator,
    centroid_upper: &[u8],
    master_cols: &[MasterCentroidCol],
    has_centroid_gaps: bool,
    m_hdr: ParsedFastaHeader,
    m_slices: &[&[u8]],
    default_family: &str,
) -> anyhow::Result<()> {
    let centroid_len = acc.centroid.len();
    acc.col_counts
        .ensure_capacity_for_next_member(acc.members.len());
    let patched_member = restore_special_residues_a3m_from_global_ref(
        &m_hdr.accession,
        &m_hdr.description,
        m_slices,
    );
    let patched_single: [&[u8]; 1];
    let member_slices: &[&[u8]] = if let Some(ref patched) = patched_member {
        patched_single = [patched.as_slice()];
        &patched_single
    } else {
        m_slices
    };
    let centroid_ref = &acc.centroid;
    let encoded = match (has_centroid_gaps, &mut acc.col_counts) {
        (true, super::AdaptiveColumnCounts::U16(c)) => encode_member_delta_gapped_master(
            master_cols,
            member_slices,
            &m_hdr.accession,
            default_family,
            centroid_len,
            c.as_mut_slice(),
        )?,
        (true, super::AdaptiveColumnCounts::U32(c)) => encode_member_delta_gapped_master(
            master_cols,
            member_slices,
            &m_hdr.accession,
            default_family,
            centroid_len,
            c.as_mut_slice(),
        )?,
        (false, super::AdaptiveColumnCounts::U16(c)) => encode_member_delta_gapless_centroid(
            centroid_ref,
            centroid_upper,
            member_slices,
            &m_hdr.accession,
            default_family,
            c.as_mut_slice(),
        )?,
        (false, super::AdaptiveColumnCounts::U32(c)) => encode_member_delta_gapless_centroid(
            centroid_ref,
            centroid_upper,
            member_slices,
            &m_hdr.accession,
            default_family,
            c.as_mut_slice(),
        )?,
    };
    acc.push_encoded_member(m_hdr.accession, m_hdr.description, m_hdr.tax_id, encoded);
    Ok(())
}

#[inline]
fn encode_member_delta_gapless_centroid<C: pvault_core::delta::ColumnCountSlice + ?Sized>(
    centroid: &[Residue],
    centroid_upper: &[u8],
    m_slices: &[&[u8]],
    member_acc: &str,
    cluster_name: &str,
    col_counts: &mut C,
) -> anyhow::Result<EncodedMemberDelta> {
    let centroid_len = centroid.len();
    let mut c_idx = 0usize;
    let mut encoder = DeltaEncoder::with_leading_overhang(0, 8);

    for &slice in m_slices {
        let mut s_pos = 0usize;
        while s_pos < slice.len() {
            if c_idx < centroid_len {
                let eq_len = first_mismatch_offset(&slice[s_pos..], &centroid_upper[c_idx..]);
                if eq_len > 0
                    && let Ok(eq_u16) = u16::try_from(eq_len)
                    && let Some(nz_len) = NonZeroU16::new(eq_u16)
                {
                    let mut observed_non_x = 0u16;
                    for (offset, &aa) in centroid[c_idx..c_idx + eq_len].iter().enumerate() {
                        col_counts.increment_col(c_idx + offset, aa.as_usize());
                        if aa != Residue::X {
                            observed_non_x = observed_non_x.saturating_add(1);
                        }
                    }
                    encoder.emit_match_run_with_observed(nz_len, observed_non_x)?;
                    c_idx += eq_len;
                    s_pos += eq_len;
                    if s_pos >= slice.len() {
                        break;
                    }
                }
            }

            let b = slice[s_pos];
            s_pos += 1;
            match b {
                b'.' | b' ' | b'\t' | b'\r' | b'\n' => {}
                b'-' => {
                    if c_idx >= centroid_len {
                        anyhow::bail!(
                            "A3M deletion '-' in member '{member_acc}' exceeds centroid length {centroid_len} in cluster '{cluster_name}'"
                        );
                    }
                    c_idx += 1;
                    encoder.emit_delete_one();
                }
                b'a'..=b'z' => {
                    let target_aa = Residue::from_ascii(b).ok_or_else(|| {
                        anyhow::anyhow!(
                            "Invalid lowercase residue '{}' in member '{member_acc}' of cluster '{cluster_name}'",
                            b as char
                        )
                    })?;
                    encoder.emit_insert_one(target_aa)?;
                }
                b'A'..=b'Z' => {
                    let ref_aa = *centroid.get(c_idx).ok_or_else(|| {
                        anyhow::anyhow!(
                            "A3M match column '{}' in member '{member_acc}' exceeds centroid length {centroid_len} in cluster '{cluster_name}'",
                            b as char
                        )
                    })?;
                    let target_aa = Residue::from_ascii(b).ok_or_else(|| {
                        anyhow::anyhow!(
                            "Invalid uppercase residue '{}' in member '{member_acc}' of cluster '{cluster_name}'",
                            b as char
                        )
                    })?;
                    col_counts.increment_col(c_idx, target_aa.as_usize());
                    c_idx += 1;
                    encoder.emit_match_or_sub_one(ref_aa, target_aa)?;
                }
                _ => {
                    anyhow::bail!(
                        "Unexpected byte 0x{b:02x} in member '{member_acc}' of cluster '{cluster_name}'"
                    );
                }
            }
        }
    }

    if c_idx != centroid_len {
        anyhow::bail!(
            "A3M member '{member_acc}' consumed {c_idx} centroid columns, expected {centroid_len} in cluster '{cluster_name}'"
        );
    }

    Ok(encoder.finish(centroid_len))
}

#[inline]
fn encode_member_delta_gapped_master<C: pvault_core::delta::ColumnCountSlice + ?Sized>(
    master_cols: &[MasterCentroidCol],
    m_slices: &[&[u8]],
    member_acc: &str,
    cluster_name: &str,
    centroid_len: usize,
    col_counts: &mut C,
) -> anyhow::Result<EncodedMemberDelta> {
    let master_len = master_cols.len();
    let mut m_idx = 0usize;
    let mut encoder = DeltaEncoder::with_leading_overhang(0, 8);

    for &slice in m_slices {
        for &b in slice {
            match b {
                b'.' | b' ' | b'\t' | b'\r' | b'\n' => {}
                b'-' => {
                    let mc = *master_cols.get(m_idx).ok_or_else(|| {
                        anyhow::anyhow!(
                            "Gapped A3M deletion '-' in member '{member_acc}' exceeds master length {master_len} in cluster '{cluster_name}'"
                        )
                    })?;
                    m_idx += 1;
                    if let MasterCentroidCol::CentroidResidue { .. } = mc {
                        encoder.emit_delete_one();
                    }
                }
                b'a'..=b'z' => {
                    let target_aa = Residue::from_ascii(b).ok_or_else(|| {
                        anyhow::anyhow!(
                            "Invalid lowercase residue '{}' in member '{member_acc}' of cluster '{cluster_name}'",
                            b as char
                        )
                    })?;
                    encoder.emit_insert_one(target_aa)?;
                }
                b'A'..=b'Z' => {
                    let mc = *master_cols.get(m_idx).ok_or_else(|| {
                        anyhow::anyhow!(
                            "Gapped A3M match column '{}' in member '{member_acc}' exceeds master length {master_len} in cluster '{cluster_name}'",
                            b as char
                        )
                    })?;
                    let target_aa = Residue::from_ascii(b).ok_or_else(|| {
                        anyhow::anyhow!(
                            "Invalid uppercase residue '{}' in member '{member_acc}' of cluster '{cluster_name}'",
                            b as char
                        )
                    })?;
                    m_idx += 1;
                    match mc {
                        MasterCentroidCol::CentroidResidue { c_idx, ref_aa } => {
                            col_counts.increment_col(c_idx, target_aa.as_usize());
                            encoder.emit_match_or_sub_one(ref_aa, target_aa)?;
                        }
                        MasterCentroidCol::CentroidGap => {
                            encoder.emit_insert_one(target_aa)?;
                        }
                    }
                }
                _ => {
                    anyhow::bail!(
                        "Unexpected byte 0x{b:02x} in member '{member_acc}' of cluster '{cluster_name}'"
                    );
                }
            }
        }
    }

    if m_idx != master_len {
        anyhow::bail!(
            "Gapped A3M member '{member_acc}' consumed {m_idx} master columns, expected {master_len} in cluster '{cluster_name}'"
        );
    }

    Ok(encoder.finish(centroid_len))
}

pub(crate) struct PendingRawA3mBlock {
    pub(crate) family_name: String,
    pub(crate) bytes: Vec<u8>,
}

pub(crate) fn flush_a3m_batch<F>(
    pending: &mut Vec<PendingRawA3mBlock>,
    on_cluster: &mut F,
    cluster_count: &mut usize,
) -> anyhow::Result<()>
where
    F: FnMut(IngestCluster) -> anyhow::Result<()>,
{
    if pending.is_empty() {
        return Ok(());
    }
    let built: anyhow::Result<Vec<Option<IngestCluster>>> = pending
        .par_drain(..)
        .with_max_len(1)
        .map(|blk| build_cluster_from_a3m_bytes(&blk.bytes, &blk.family_name))
        .collect();
    for cluster in built?.into_iter().flatten() {
        on_cluster(cluster)?;
        *cluster_count += 1;
    }
    Ok(())
}

pub(crate) fn count_fasta_headers(slice: &[u8]) -> usize {
    slice
        .split(|&b| b == b'\n')
        .filter(|line| trim_ascii_slice(line).first() == Some(&b'>'))
        .count()
}

/// Parses a single `.a3m` or NUL-delimited (`\0`) multi-cluster `.a3m` stream in bounded parallel
/// batches.
pub fn parse_a3m_stream<R: BufRead, F>(
    mut reader: R,
    default_family: &str,
    mut on_cluster: F,
) -> anyhow::Result<usize>
where
    F: FnMut(IngestCluster) -> anyhow::Result<()>,
{
    let mut pending: Vec<PendingRawA3mBlock> = Vec::with_capacity(PARALLEL_BLOCK_BATCH);
    let mut pending_seqs = 0usize;
    let mut pending_bytes = 0usize;
    let mut cluster_count = 0usize;
    let mut block_ordinal = 0usize;

    loop {
        let mut raw_block = Vec::new();
        let n = reader.read_until(b'\0', &mut raw_block)?;
        if n == 0 {
            break;
        }
        if raw_block.last() == Some(&b'\0') {
            raw_block.pop();
        }
        let trimmed = strip_nul_and_outer_whitespace(&raw_block);
        if trimmed.is_empty() {
            continue;
        }
        let approx_seqs = count_fasta_headers(trimmed);
        if approx_seqs == 0 {
            continue;
        }

        let fam_name = if block_ordinal == 0 {
            default_family.to_string()
        } else {
            format!("{default_family}_{block_ordinal:05}")
        };
        block_ordinal += 1;

        if !pending.is_empty()
            && (pending.len() >= PARALLEL_BLOCK_BATCH
                || pending_seqs + approx_seqs > PARALLEL_SEQ_BATCH
                || pending_bytes + raw_block.len() > PARALLEL_BYTE_BUDGET)
        {
            flush_a3m_batch(&mut pending, &mut on_cluster, &mut cluster_count)?;
            pending_seqs = 0;
            pending_bytes = 0;
        }

        pending_seqs += approx_seqs;
        pending_bytes += raw_block.len();
        pending.push(PendingRawA3mBlock {
            family_name: fam_name,
            bytes: raw_block,
        });
    }

    flush_a3m_batch(&mut pending, &mut on_cluster, &mut cluster_count)?;
    Ok(cluster_count)
}
