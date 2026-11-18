//! Streaming Alignment Batch Readers (`_aln.tsv[.gz]`, `MMseqs2` `ffindex`, Bucket Spool)
//! (`pvault_ingest::a3m_ingest::aln_stream`).

use super::cigar_batch::{CigarClusterBatch, CompactCigarRow};
use super::quartet_types::{FfindexRecordStream, MemberSeqId, ffindex_companion_path};
use super::record_source::DirectFfindexCorpus;
use super::{
    BufferedFileStream, open_buffered_stream, parse_ascii_u16, parse_ascii_u32, trim_ascii_slice,
};
use core::num::NonZeroU16;
use std::io::{BufRead, Read};
use std::path::Path;

/// Unified streaming alignment batch reader supporting both legacy 12-column `_aln.tsv[.gz]`
/// and prebuilt 11-column `MMseqs2` `exprofiledb` `_aln` + `_aln.index` `ffindex` files.
pub(crate) enum AlnClusterStream {
    Tsv {
        reader: BufferedFileStream,
        raw_line: Vec<u8>,
        cur_cid: Option<MemberSeqId>,
        pending_first_row: Option<(MemberSeqId, CompactCigarRow, Vec<u8>)>,
    },
    Ffindex(FfindexRecordStream),
}

impl AlnClusterStream {
    pub(crate) fn open(aln_path: &Path) -> anyhow::Result<Self> {
        if let Some(index_path) = ffindex_companion_path(aln_path) {
            Ok(Self::Ffindex(FfindexRecordStream::open(
                aln_path,
                &index_path,
            )?))
        } else {
            Ok(Self::Tsv {
                reader: open_buffered_stream(aln_path)?,
                raw_line: Vec::with_capacity(512),
                cur_cid: None,
                pending_first_row: None,
            })
        }
    }

    pub(crate) fn read_next_batch(
        &mut self,
        batch: &mut CigarClusterBatch,
    ) -> anyhow::Result<bool> {
        self.read_next_batch_visiting(batch, None)
    }

    pub(crate) fn read_next_batch_visiting(
        &mut self,
        batch: &mut CigarClusterBatch,
        visited_corpus: Option<&DirectFfindexCorpus>,
    ) -> anyhow::Result<bool> {
        match self {
            Self::Tsv {
                reader,
                raw_line,
                cur_cid,
                pending_first_row,
            } => read_next_cigar_batch(reader, raw_line, cur_cid, pending_first_row, batch),
            Self::Ffindex(ff) => read_next_ffindex_cigar_batch(ff, batch, visited_corpus),
        }
    }
}

#[inline]
fn next_tab_field<'a>(rem: &mut &'a [u8]) -> Option<&'a [u8]> {
    if rem.is_empty() {
        return None;
    }
    if let Some(pos) = memchr::memchr(b'\t', rem) {
        let field = &(*rem)[..pos];
        *rem = &(*rem)[pos + 1..];
        Some(field)
    } else {
        let field = *rem;
        *rem = &[];
        Some(field)
    }
}

struct ParsedTabCigarRow<'a> {
    cid: MemberSeqId,
    mid: MemberSeqId,
    q_start: u16,
    t_start: u16,
    t_end: u16,
    cigar_raw: &'a [u8],
}

#[inline]
fn parse_tab_cigar_row(trimmed: &[u8]) -> Option<ParsedTabCigarRow<'_>> {
    let mut rem_cols = trimmed;
    let cid_s = next_tab_field(&mut rem_cols)?;
    let mid_s = next_tab_field(&mut rem_cols)?;
    if rem_cols.is_empty() {
        return None;
    }
    let cid = MemberSeqId(parse_ascii_u32(cid_s)?);
    let mid = MemberSeqId(parse_ascii_u32(mid_s)?);
    if cid == mid {
        return Some(ParsedTabCigarRow {
            cid,
            mid,
            q_start: 0,
            t_start: 0,
            t_end: 0,
            cigar_raw: b"",
        });
    }
    let _score = next_tab_field(&mut rem_cols);
    let _seq_id = next_tab_field(&mut rem_cols);
    let _eval = next_tab_field(&mut rem_cols);
    let qs_s = next_tab_field(&mut rem_cols)?;
    let _qe_s = next_tab_field(&mut rem_cols);
    let _ql_s = next_tab_field(&mut rem_cols);
    let ts_s = next_tab_field(&mut rem_cols)?;
    let te_s = next_tab_field(&mut rem_cols)?;
    let _tl_s = next_tab_field(&mut rem_cols);
    let cigar_raw = next_tab_field(&mut rem_cols)?;
    Some(ParsedTabCigarRow {
        cid,
        mid,
        q_start: parse_ascii_u16(qs_s)?,
        t_start: parse_ascii_u16(ts_s)?,
        t_end: parse_ascii_u16(te_s)?,
        cigar_raw,
    })
}

fn read_next_ffindex_cigar_batch(
    ff: &mut FfindexRecordStream,
    batch: &mut CigarClusterBatch,
    visited_corpus: Option<&DirectFfindexCorpus>,
) -> anyhow::Result<bool> {
    while let Some((_profile_id, payload)) = ff.next_record()? {
        let mut cluster_cid: Option<MemberSeqId> = None;
        let mut rem_payload = payload;
        while !rem_payload.is_empty() {
            let raw_line = if let Some(nl) = memchr::memchr(b'\n', rem_payload) {
                let line = &rem_payload[..nl];
                rem_payload = &rem_payload[nl + 1..];
                line
            } else {
                let line = rem_payload;
                rem_payload = &[];
                line
            };
            let trimmed = trim_ascii_slice(raw_line);
            if trimmed.is_empty() {
                continue;
            }
            let mut cols = trimmed
                .split(u8::is_ascii_whitespace)
                .filter(|s| !s.is_empty());
            let Some(mid_s) = cols.next() else { continue };
            let Some(mid_u32) = parse_ascii_u32(mid_s) else {
                if cluster_cid.is_none() {
                    break;
                }
                continue;
            };
            let mid = MemberSeqId(mid_u32);
            if let Some(corpus) = visited_corpus {
                corpus.mark_visited(mid);
            }
            let Some(cid) = cluster_cid else {
                cluster_cid = Some(mid);
                continue;
            };
            if mid == cid {
                continue;
            }
            let _score = cols.next();
            let _seq_id = cols.next();
            let _eval = cols.next();
            let Some(qs_s) = cols.next() else { continue };
            let _qe_s = cols.next();
            let _ql_s = cols.next();
            let Some(ts_s) = cols.next() else { continue };
            let Some(te_s) = cols.next() else { continue };
            let _tl_s = cols.next();
            let Some(cigar_raw) = cols.next() else {
                continue;
            };
            let (Some(q_start), Some(t_start), Some(t_end)) = (
                parse_ascii_u16(qs_s),
                parse_ascii_u16(ts_s),
                parse_ascii_u16(te_s),
            ) else {
                if let Some(corpus) = visited_corpus {
                    corpus.inspect_and_record_oversize(mid);
                }
                continue;
            };
            let cigar_bytes = trim_ascii_slice(cigar_raw);
            let Some(cigar_len) = u16::try_from(cigar_bytes.len())
                .ok()
                .and_then(NonZeroU16::new)
            else {
                continue;
            };
            let cigar_offset = u32::try_from(batch.cigar_arena.len())
                .map_err(|_| anyhow::anyhow!("CIGAR batch arena offset overflows u32"))?;
            batch.cigar_arena.extend_from_slice(cigar_bytes);
            batch.rows.push(CompactCigarRow {
                mid,
                cigar_offset,
                q_start,
                t_start,
                t_end,
                cigar_len,
                _pad: 0,
            });
        }
        if let Some(cid) = cluster_cid {
            batch.finish_cluster(cid);
            if batch.should_flush() {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

pub(crate) fn read_next_cigar_batch<R: BufRead + ?Sized>(
    aln_reader: &mut R,
    raw_line: &mut Vec<u8>,
    cur_cid: &mut Option<MemberSeqId>,
    pending_first_row: &mut Option<(MemberSeqId, CompactCigarRow, Vec<u8>)>,
    batch: &mut CigarClusterBatch,
) -> anyhow::Result<bool> {
    if let Some((cid, mut row, cigar_bytes)) = pending_first_row.take() {
        *cur_cid = Some(cid);
        let cigar_offset = u32::try_from(batch.cigar_arena.len())
            .map_err(|_| anyhow::anyhow!("CIGAR batch arena offset overflows u32"))?;
        row.cigar_offset = cigar_offset;
        batch.cigar_arena.extend_from_slice(&cigar_bytes);
        batch.rows.push(row);
    }

    loop {
        raw_line.clear();
        if aln_reader.read_until(b'\n', raw_line)? == 0 {
            if let Some(last_cid) = cur_cid.take() {
                batch.finish_cluster(last_cid);
            }
            return Ok(true);
        }
        let trimmed = trim_ascii_slice(raw_line);
        if trimmed.is_empty() {
            continue;
        }
        let Some(ParsedTabCigarRow {
            cid,
            mid,
            q_start,
            t_start,
            t_end,
            cigar_raw,
        }) = parse_tab_cigar_row(trimmed)
        else {
            continue;
        };

        if *cur_cid != Some(cid)
            && let Some(prev_cid) = cur_cid.replace(cid)
        {
            batch.finish_cluster(prev_cid);
            if batch.should_flush() {
                if mid != cid {
                    let cigar_bytes = trim_ascii_slice(cigar_raw);
                    if let Some(cigar_len) = u16::try_from(cigar_bytes.len())
                        .ok()
                        .and_then(NonZeroU16::new)
                    {
                        *pending_first_row = Some((
                            cid,
                            CompactCigarRow {
                                mid,
                                cigar_offset: 0,
                                q_start,
                                t_start,
                                t_end,
                                cigar_len,
                                _pad: 0,
                            },
                            cigar_bytes.to_vec(),
                        ));
                    }
                }
                return Ok(false);
            }
        }

        if mid != cid {
            let cigar_bytes = trim_ascii_slice(cigar_raw);
            let Some(cigar_len) = u16::try_from(cigar_bytes.len())
                .ok()
                .and_then(NonZeroU16::new)
            else {
                continue;
            };
            let cigar_offset = u32::try_from(batch.cigar_arena.len())
                .map_err(|_| anyhow::anyhow!("CIGAR batch arena offset overflows u32"))?;
            batch.cigar_arena.extend_from_slice(cigar_bytes);
            batch.rows.push(CompactCigarRow {
                mid,
                cigar_offset,
                q_start,
                t_start,
                t_end,
                cigar_len,
                _pad: 0,
            });
        }
    }
}

pub(crate) fn read_next_bucket_aln_batch_with_scratch<R: Read>(
    reader: &mut R,
    batch: &mut CigarClusterBatch,
    raw_rows_scratch: &mut Vec<u8>,
) -> anyhow::Result<bool> {
    let mut hdr = [0u8; 12];
    loop {
        match reader.read_exact(&mut hdr) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(true),
            Err(e) => return Err(e.into()),
        }
        let cid = MemberSeqId(u32::from_le_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]));
        let row_count = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) as usize;
        let arena_len = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]) as usize;
        let base_cigar_off = u32::try_from(batch.cigar_arena.len())
            .map_err(|_| anyhow::anyhow!("Bucket CIGAR batch arena offset overflows u32"))?;

        batch.rows.reserve(row_count);
        if row_count > 0 {
            let needed = row_count * 16;
            raw_rows_scratch.resize(needed, 0);
            reader.read_exact(&mut raw_rows_scratch[..needed])?;
            for rbuf in raw_rows_scratch[..needed].as_chunks::<16>().0 {
                let mid = MemberSeqId(u32::from_le_bytes([rbuf[0], rbuf[1], rbuf[2], rbuf[3]]));
                let rel_off = u32::from_le_bytes([rbuf[4], rbuf[5], rbuf[6], rbuf[7]]);
                let q_start = u16::from_le_bytes([rbuf[8], rbuf[9]]);
                let t_start = u16::from_le_bytes([rbuf[10], rbuf[11]]);
                let t_end = u16::from_le_bytes([rbuf[12], rbuf[13]]);
                let cigar_len_raw = u16::from_le_bytes([rbuf[14], rbuf[15]]);
                let cigar_len = NonZeroU16::new(cigar_len_raw)
                    .ok_or_else(|| anyhow::anyhow!("Zero cigar_len in BucketAlnSpool"))?;
                batch.rows.push(CompactCigarRow {
                    mid,
                    cigar_offset: base_cigar_off
                        .checked_add(rel_off)
                        .ok_or_else(|| anyhow::anyhow!("Bucket CIGAR offset overflow"))?,
                    q_start,
                    t_start,
                    t_end,
                    cigar_len,
                    _pad: 0,
                });
            }
        }
        let prev_arena_len = batch.cigar_arena.len();
        batch.cigar_arena.resize(prev_arena_len + arena_len, 0);
        reader.read_exact(&mut batch.cigar_arena[prev_arena_len..prev_arena_len + arena_len])?;
        batch.cluster_cids.push(cid);
        let rows_end = u32::try_from(batch.rows.len())
            .map_err(|_| anyhow::anyhow!("Bucket CIGAR batch row count overflows u32"))?;
        batch.cluster_offsets.push(rows_end);

        if batch.should_flush() {
            return Ok(false);
        }
    }
}
