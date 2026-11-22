//! Strictly $O(N)$ zero-shift Stockholm block framing, flat-arena `StockholmBlockBuilder`,
//! validate-before-mutate `GiantBlockAssembler`, and `O_TMPFILE` `Seed` spool codec
//! (`pvault_ingest::stockholm::framing`).

use super::arena::{
    FlatGsEventArena, FlatGsTable, FlatNameArena, REUSABLE_ARENA_CLAMP_BYTES, clamp_reusable_vec,
    is_stockholm_ws, normalize_trimmed_metadata_bytes, normalize_utf8_bytes, split_first_ws_token,
    take_first_aln_token, trim_stockholm_ws, trim_stockholm_ws_start,
};
use memchr::memmem::Finder;
use pvault_core::simd::extract_stockholm_non_gap_positions;
use pvault_core::types::{Residue, TaxId};
use rayon::prelude::*;
use std::collections::HashMap;
use std::io::BufRead;
use std::path::Path;

/// Maximum raw uncompressed family size (`32 MiB`) buffered as a single `CompleteFrame`.
/// Larger superfamilies automatically stream via bounded `GiantBlockChunk`s.
pub(super) const MAX_RAW_FRAME_BYTES: usize = 32 * 1024 * 1024;

/// Line-aligned chunk budget (`16 MiB`) for streaming giant superfamilies.
pub(super) const GIANT_CHUNK_BYTES: usize = 16 * 1024 * 1024;

/// Raw uncompressed batch budget (`64 MiB`) collected before parallel Rayon dispatch.
pub(super) const RAW_BATCH_BYTE_BUDGET: usize = 64 * 1024 * 1024;

/// Minimum chunk bytes (`256 KiB`) before splitting a `GiantBlockChunk` across Rayon workers.
pub(super) const DEFAULT_MIN_GIANT_PARALLEL_BYTES: usize = 256 * 1024;

/// Framing & giant-chunk byte limits (tunable in tests to exercise giant-block chunk-parallel paths).
#[derive(Copy, Clone, Debug)]
pub(super) struct FramingConfig {
    pub(super) max_frame: usize,
    pub(super) giant_chunk: usize,
    pub(super) min_giant_parallel: usize,
}

impl Default for FramingConfig {
    fn default() -> Self {
        Self {
            max_frame: MAX_RAW_FRAME_BYTES,
            giant_chunk: GIANT_CHUNK_BYTES,
            min_giant_parallel: DEFAULT_MIN_GIANT_PARALLEL_BYTES,
        }
    }
}

/// Closed ADT emitted by [`RawStockholmFrameReader`] into a caller-owned reusable batch slab
/// (zero per-frame heap allocation in the common `CompleteFrame` regime).
pub(super) enum StockholmFrameEvent {
    /// One complete Stockholm family (`<= max_frame`) appended into the caller's `batch_slab`
    /// at `[start..end)`.
    CompleteFrameSpan { start: usize, end: usize },
    /// One line-aligned chunk (`<= giant_chunk` unless a single line exceeds it) of a giant
    /// family whose uncompressed text exceeded `max_frame`.
    GiantBlockChunk { bytes: Vec<u8>, is_final: bool },
}

/// Parsed single-family Stockholm block backed by flat contiguous byte/offset CSR arenas.
pub(super) struct RawStockholmBlock {
    pub(super) family_ac: String,
    pub(super) family_id: String,
    pub(super) gs_table: FlatGsTable,
    pub(super) seq_names: FlatNameArena,
    pub(super) aln_len: usize,
    pub(super) row_offsets: Vec<u32>,
    pub(super) col_arena: Vec<u32>,
    pub(super) res_arena: Vec<Residue>,
}

impl RawStockholmBlock {
    #[inline]
    pub(super) fn seq_count(&self) -> usize {
        self.seq_names.len()
    }

    #[inline]
    pub(super) fn family_key(&self) -> &str {
        if self.family_ac.is_empty() {
            &self.family_id
        } else {
            &self.family_ac
        }
    }

    #[inline]
    pub(super) fn estimated_bytes(&self) -> u64 {
        ((self.col_arena.len() * 4)
            + self.res_arena.len()
            + (self.row_offsets.len() * 4)
            + self.seq_names.estimated_bytes()
            + self.gs_table.estimated_bytes()) as u64
    }
}

/// Verifies whether `buf[line_start..line_end]` (excluding any trailing `\n`) trims solely to `b"//"`.
#[inline]
fn is_verified_terminator_match(
    buf: &[u8],
    frame_start: usize,
    scan_end: usize,
    match_pos: usize,
) -> Option<usize> {
    // Walk left to the start of the line (`\n` or `frame_start`), rejecting any non-WS byte.
    let mut left = match_pos;
    while left > frame_start {
        let b = buf[left - 1];
        if b == b'\n' {
            break;
        }
        if !is_stockholm_ws(b) {
            return None;
        }
        left -= 1;
    }

    // Walk right to the end of the line (`\n` or `scan_end`), rejecting any non-WS byte.
    let mut right = match_pos + 2;
    while right < scan_end {
        let b = buf[right];
        if b == b'\n' {
            return Some(right + 1);
        }
        if !is_stockholm_ws(b) {
            return None;
        }
        right += 1;
    }
    Some(scan_end)
}

/// Scans `buf[scan_start..scan_end]` (strictly completed lines ending at `\n`, or EOF) using
/// SIMD `memmem(b"//")` and returns the byte offset immediately after the first verified `//` line.
#[inline]
fn find_terminator_line_end(
    finder: &Finder<'_>,
    buf: &[u8],
    frame_start: usize,
    scan_start: usize,
    scan_end: usize,
) -> Option<usize> {
    let mut cursor = scan_start;
    while cursor < scan_end {
        let rel = finder.find(&buf[cursor..scan_end])?;
        let match_pos = cursor + rel;
        if let Some(line_end) = is_verified_terminator_match(buf, frame_start, scan_end, match_pos)
        {
            return Some(line_end);
        }
        cursor = match_pos + 2;
    }
    None
}

/// Chooses a line-aligned cut offset `chunk_end` in `(frame_start ..= limit_end]` targeting at most
/// `target_chunk_bytes` while never splitting mid-line (falls back to the first `\n` after
/// `frame_start` if a single line exceeds `target_chunk_bytes`).
#[inline]
fn choose_line_aligned_cut(
    buf: &[u8],
    frame_start: usize,
    limit_end: usize,
    target_chunk_bytes: usize,
) -> usize {
    let preferred_end = frame_start
        .saturating_add(target_chunk_bytes)
        .min(limit_end);
    if let Some(rel) = memchr::memrchr(b'\n', &buf[frame_start..preferred_end]) {
        return frame_start + rel + 1;
    }
    if let Some(rel) = memchr::memchr(b'\n', &buf[preferred_end..limit_end]) {
        return preferred_end + rel + 1;
    }
    limit_end
}

/// Strictly $O(N)$ zero-shift Stockholm block frame splitter backed by monotonic
/// `(frame_start, line_scan_pos)` cursors and SIMD `memmem(b"//")` line verification.
pub(super) struct RawStockholmFrameReader<R: BufRead> {
    reader: R,
    finder: Finder<'static>,
    buf: Vec<u8>,
    frame_start: usize,
    line_scan_pos: usize,
    in_giant_block: bool,
    eof: bool,
    cfg: FramingConfig,
}

impl<R: BufRead> RawStockholmFrameReader<R> {
    pub(super) fn new(reader: R, cfg: FramingConfig) -> Self {
        Self {
            reader,
            finder: Finder::new(b"//"),
            buf: Vec::with_capacity(128 * 1024),
            frame_start: 0,
            line_scan_pos: 0,
            in_giant_block: false,
            eof: false,
            cfg,
        }
    }

    pub(super) fn next_event(
        &mut self,
        batch_slab: &mut Vec<u8>,
    ) -> anyhow::Result<Option<StockholmFrameEvent>> {
        loop {
            if let Some(ev) = self.try_emit_from_buffered_lines(batch_slab) {
                return Ok(Some(ev));
            }
            if self.eof {
                return Ok(self.emit_eof_tail(batch_slab));
            }
            self.compact_tail_before_refill();

            let avail = self.reader.fill_buf()?;
            if avail.is_empty() {
                self.eof = true;
                continue;
            }

            // Single-copy fast path when carry-over buffer is empty and not inside a giant block.
            if self.buf.is_empty()
                && !self.in_giant_block
                && let Some(ev) = self.try_emit_direct_from_fill_buf(batch_slab)
            {
                return Ok(Some(ev));
            }

            let avail = self.reader.fill_buf()?;
            // Bound every refill copied into `self.buf` to `giant_chunk` so callers passing a
            // contiguous `&[u8]` or `Cursor<Mmap>` over multi-GiB files never bulk-copy the whole
            // remaining corpus into heap memory when a giant superfamily or EOF tail misses the
            // direct single-copy path. Chunked streams (<= 4 MiB) always satisfy `n == avail.len()`.
            let n = avail.len().min(self.cfg.giant_chunk.max(1));
            self.buf.extend_from_slice(&avail[..n]);
            self.reader.consume(n);
        }
    }

    #[cfg(test)]
    pub(super) const fn buffered_len(&self) -> usize {
        self.buf.len()
    }

    fn try_emit_direct_from_fill_buf(
        &mut self,
        batch_slab: &mut Vec<u8>,
    ) -> Option<StockholmFrameEvent> {
        let avail = self.reader.fill_buf().ok()?;
        let scan_limit = avail.len().min(self.cfg.max_frame);
        let rel_nl = memchr::memrchr(b'\n', &avail[..scan_limit])?;
        let last_nl_end = rel_nl + 1;
        let term_end = find_terminator_line_end(&self.finder, avail, 0, 0, last_nl_end)?;
        if term_end <= self.cfg.max_frame {
            let start = batch_slab.len();
            batch_slab.extend_from_slice(&avail[..term_end]);
            let end = batch_slab.len();
            self.reader.consume(term_end);
            return Some(StockholmFrameEvent::CompleteFrameSpan { start, end });
        }
        None
    }

    fn try_emit_from_buffered_lines(
        &mut self,
        batch_slab: &mut Vec<u8>,
    ) -> Option<StockholmFrameEvent> {
        if self.line_scan_pos >= self.buf.len() {
            return None;
        }
        let rel_nl = memchr::memrchr(b'\n', &self.buf[self.line_scan_pos..])?;
        let last_nl_end = self.line_scan_pos + rel_nl + 1;
        let term_opt = find_terminator_line_end(
            &self.finder,
            &self.buf,
            self.frame_start,
            self.line_scan_pos,
            last_nl_end,
        );

        if !self.in_giant_block {
            if let Some(term_end) = term_opt
                && term_end - self.frame_start <= self.cfg.max_frame
            {
                let start = batch_slab.len();
                batch_slab.extend_from_slice(&self.buf[self.frame_start..term_end]);
                let end = batch_slab.len();
                self.frame_start = term_end;
                self.line_scan_pos = term_end;
                return Some(StockholmFrameEvent::CompleteFrameSpan { start, end });
            }
            if last_nl_end - self.frame_start >= self.cfg.max_frame {
                self.in_giant_block = true;
                let limit_end = term_opt.unwrap_or(last_nl_end);
                return Some(self.emit_giant_chunk_up_to(limit_end, term_opt));
            }
            self.line_scan_pos = last_nl_end;
            return None;
        }

        if let Some(term_end) = term_opt {
            return Some(self.emit_giant_chunk_up_to(term_end, Some(term_end)));
        }
        if last_nl_end - self.frame_start >= self.cfg.giant_chunk {
            return Some(self.emit_giant_chunk_up_to(last_nl_end, None));
        }
        self.line_scan_pos = last_nl_end;
        None
    }

    fn emit_giant_chunk_up_to(
        &mut self,
        limit_end: usize,
        term_end: Option<usize>,
    ) -> StockholmFrameEvent {
        let cut =
            choose_line_aligned_cut(&self.buf, self.frame_start, limit_end, self.cfg.giant_chunk);
        let is_final = term_end.is_some_and(|t| cut == t);
        let bytes = self.buf[self.frame_start..cut].to_vec();
        self.frame_start = cut;
        self.line_scan_pos = cut;
        if is_final {
            self.in_giant_block = false;
        }
        StockholmFrameEvent::GiantBlockChunk { bytes, is_final }
    }

    fn emit_eof_tail(&mut self, batch_slab: &mut Vec<u8>) -> Option<StockholmFrameEvent> {
        if self.frame_start < self.buf.len() {
            let tail = &self.buf[self.frame_start..];
            if self.in_giant_block {
                let bytes = tail.to_vec();
                clamp_reusable_vec(&mut self.buf, REUSABLE_ARENA_CLAMP_BYTES);
                self.frame_start = 0;
                self.line_scan_pos = 0;
                self.in_giant_block = false;
                return Some(StockholmFrameEvent::GiantBlockChunk {
                    bytes,
                    is_final: true,
                });
            }
            let start = batch_slab.len();
            batch_slab.extend_from_slice(tail);
            let end = batch_slab.len();
            clamp_reusable_vec(&mut self.buf, REUSABLE_ARENA_CLAMP_BYTES);
            self.frame_start = 0;
            self.line_scan_pos = 0;
            return Some(StockholmFrameEvent::CompleteFrameSpan { start, end });
        }
        if self.in_giant_block {
            self.in_giant_block = false;
            return Some(StockholmFrameEvent::GiantBlockChunk {
                bytes: Vec::new(),
                is_final: true,
            });
        }
        None
    }

    fn compact_tail_before_refill(&mut self) {
        if self.frame_start == self.buf.len() {
            clamp_reusable_vec(&mut self.buf, REUSABLE_ARENA_CLAMP_BYTES);
            self.frame_start = 0;
            self.line_scan_pos = 0;
        } else if self.frame_start > 0 {
            let rem = self.buf.len() - self.frame_start;
            self.buf.copy_within(self.frame_start.., 0);
            self.buf.truncate(rem);
            self.line_scan_pos = self.line_scan_pos.saturating_sub(self.frame_start);
            self.frame_start = 0;
        }
    }
}

/// Reusable single-family Stockholm parser backed by flat byte arenas and cross-ISA SIMD
/// non-gap extraction, with automatic post-giant capacity clamping.
pub(super) struct StockholmBlockBuilder {
    pub(super) family_ac: String,
    pub(super) family_id: String,
    pub(super) gs_table: FlatGsTable,
    pub(super) seq_names: FlatNameArena,
    pub(super) aln_len: usize,
    pub(super) row_offsets: Vec<u32>,
    pub(super) col_arena: Vec<u32>,
    pub(super) res_arena: Vec<Residue>,
    interleaved_rows: Option<HashMap<Vec<u8>, Vec<u8>>>,
}

impl Default for StockholmBlockBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl StockholmBlockBuilder {
    pub(super) fn new() -> Self {
        Self {
            family_ac: String::new(),
            family_id: String::new(),
            gs_table: FlatGsTable::new(),
            seq_names: FlatNameArena::new(),
            aln_len: 0,
            row_offsets: vec![0],
            col_arena: Vec::new(),
            res_arena: Vec::new(),
            interleaved_rows: None,
        }
    }

    #[inline]
    pub(super) fn is_interleaved(&self) -> bool {
        self.interleaved_rows.is_some()
    }

    pub(super) fn clear_and_clamp(&mut self) {
        self.family_ac.clear();
        self.family_id.clear();
        self.gs_table.clear_and_clamp();
        self.seq_names.clear_and_clamp();
        self.aln_len = 0;
        clamp_reusable_vec(&mut self.row_offsets, REUSABLE_ARENA_CLAMP_BYTES);
        self.row_offsets.push(0);
        clamp_reusable_vec(&mut self.col_arena, REUSABLE_ARENA_CLAMP_BYTES);
        clamp_reusable_vec(&mut self.res_arena, REUSABLE_ARENA_CLAMP_BYTES);
        self.interleaved_rows = None;
    }

    pub(super) fn parse_gf_line(&mut self, gf_payload: &[u8]) {
        let gf = trim_stockholm_ws_start(gf_payload);
        if let Some(id_val) = gf.strip_prefix(b"ID ") {
            let norm = normalize_trimmed_metadata_bytes(id_val);
            self.family_id = String::from_utf8(norm.into_owned()).unwrap_or_default();
        } else if let Some(ac_val) = gf.strip_prefix(b"AC ") {
            let norm = normalize_trimmed_metadata_bytes(ac_val);
            let raw_ac = match memchr::memchr(b'.', norm.as_ref()) {
                Some(dot) => &norm.as_ref()[..dot],
                None => norm.as_ref(),
            };
            self.family_ac = String::from_utf8(raw_ac.to_vec()).unwrap_or_default();
        }
    }

    pub(super) fn push_raw_line(&mut self, raw_line: &[u8]) -> anyhow::Result<()> {
        let trimmed = trim_stockholm_ws(raw_line);
        if trimmed.is_empty() || trimmed == b"//" {
            return Ok(());
        }
        if trimmed[0] == b'#' {
            if let Some(gf) = trimmed.strip_prefix(b"#=GF ") {
                self.parse_gf_line(gf);
            } else if let Some(gs) = trimmed.strip_prefix(b"#=GS ") {
                self.gs_table.parse_gs_line_bytes(gs)?;
            }
            return Ok(());
        }
        if let Some((name_raw, rest)) = split_first_ws_token(trimmed) {
            let aln_bytes = take_first_aln_token(rest);
            if !aln_bytes.is_empty() {
                self.push_seq_line(name_raw, aln_bytes)?;
            }
        }
        Ok(())
    }

    pub(super) fn push_seq_line(
        &mut self,
        name_raw: &[u8],
        row_bytes: &[u8],
    ) -> anyhow::Result<()> {
        let name_norm = normalize_utf8_bytes(name_raw);
        let name_bytes = name_norm.as_ref();

        if self.interleaved_rows.is_none()
            && self
                .seq_names
                .first_bytes()
                .is_some_and(|first| first == name_bytes)
        {
            self.transition_to_interleaved();
        }

        if let Some(map) = &mut self.interleaved_rows {
            if let Some(existing) = map.get_mut(name_bytes) {
                existing.extend_from_slice(row_bytes);
            } else {
                self.seq_names.push_normalized_bytes(name_bytes)?;
                map.insert(name_bytes.to_vec(), row_bytes.to_vec());
            }
        } else {
            if self.seq_names.is_empty() {
                self.aln_len = row_bytes.len();
            } else if row_bytes.len() != self.aln_len {
                let name_display = simdutf8::basic::from_utf8(name_bytes).unwrap_or("");
                anyhow::bail!(
                    "Stockholm alignment length mismatch for {name_display}: {} != {}",
                    row_bytes.len(),
                    self.aln_len
                );
            }
            self.seq_names.push_normalized_bytes(name_bytes)?;
            extract_stockholm_non_gap_positions(
                row_bytes,
                &mut self.col_arena,
                &mut self.res_arena,
            )?;
            self.row_offsets.push(u32::try_from(self.col_arena.len())?);
        }
        Ok(())
    }

    fn transition_to_interleaved(&mut self) {
        let num_seqs = self.seq_names.len();
        let mut map = HashMap::with_capacity(num_seqs);
        for idx in 0..num_seqs {
            let mut dense = vec![b'-'; self.aln_len];
            let s = self.row_offsets[idx] as usize;
            let e = self.row_offsets[idx + 1] as usize;
            for (&c, &r) in self.col_arena[s..e].iter().zip(&self.res_arena[s..e]) {
                dense[c as usize] = r.to_ascii_upper();
            }
            map.insert(self.seq_names.get_bytes(idx).to_vec(), dense);
        }
        self.interleaved_rows = Some(map);
    }

    pub(super) fn finalize_interleaved_if_needed(&mut self) -> anyhow::Result<()> {
        let Some(map) = self.interleaved_rows.take() else {
            return Ok(());
        };
        self.row_offsets.clear();
        self.row_offsets.push(0);
        self.col_arena.clear();
        self.res_arena.clear();
        let first_key = self.seq_names.get_bytes(0);
        self.aln_len = map.get(first_key).map_or(0, Vec::len);
        for idx in 0..self.seq_names.len() {
            let key = self.seq_names.get_bytes(idx);
            let name_display = self.seq_names.get_str(idx);
            let row = map
                .get(key)
                .ok_or_else(|| anyhow::anyhow!("Missing interleaved row for {name_display}"))?;
            if row.len() != self.aln_len {
                anyhow::bail!(
                    "Stockholm alignment length mismatch for {name_display}: {} != {}",
                    row.len(),
                    self.aln_len
                );
            }
            extract_stockholm_non_gap_positions(row, &mut self.col_arena, &mut self.res_arena)?;
            self.row_offsets.push(u32::try_from(self.col_arena.len())?);
        }
        Ok(())
    }

    /// Parses an entire raw family frame slice into this reusable builder (leaving the builder
    /// populated in-place so callers can directly build an `IngestCluster` and then `clear_and_clamp`
    /// without detaching or reallocating its backing slabs).
    pub(super) fn parse_complete_frame_in_place(&mut self, frame: &[u8]) -> anyhow::Result<bool> {
        self.clear_and_clamp();
        let mut cursor = 0usize;
        while cursor < frame.len() {
            let line_end = match memchr::memchr(b'\n', &frame[cursor..]) {
                Some(rel) => cursor + rel,
                None => frame.len(),
            };
            self.push_raw_line(&frame[cursor..line_end])?;
            cursor = (line_end + 1).min(frame.len());
        }
        if self.seq_names.is_empty() {
            self.clear_and_clamp();
            return Ok(false);
        }
        self.finalize_interleaved_if_needed()?;
        Ok(true)
    }

    pub(super) fn take_block(&mut self) -> anyhow::Result<Option<RawStockholmBlock>> {
        if self.seq_names.is_empty() {
            self.clear_and_clamp();
            return Ok(None);
        }
        self.finalize_interleaved_if_needed()?;
        let aln_len = self.aln_len;
        self.aln_len = 0;
        Ok(Some(RawStockholmBlock {
            family_ac: std::mem::take(&mut self.family_ac),
            family_id: std::mem::take(&mut self.family_id),
            gs_table: self.gs_table.take_reusable(),
            seq_names: self.seq_names.take_reusable(),
            aln_len,
            row_offsets: std::mem::replace(&mut self.row_offsets, vec![0]),
            col_arena: std::mem::take(&mut self.col_arena),
            res_arena: std::mem::take(&mut self.res_arena),
        }))
    }
}

/// Worker-local pure parse result for one sub-slice of a `GiantBlockChunk`.
#[derive(Default)]
struct PartialChunkParse {
    family_ac: Option<String>,
    family_id: Option<String>,
    gs_events: FlatGsEventArena,
    seq_names: FlatNameArena,
    first_row_len: Option<usize>,
    row_offsets: Vec<u32>,
    col_arena: Vec<u32>,
    res_arena: Vec<Residue>,
    needs_sequential_replay: bool,
}

fn parse_giant_subslice(slice: &[u8], known_first_name: Option<&[u8]>) -> PartialChunkParse {
    let mut out = PartialChunkParse {
        row_offsets: vec![0],
        ..PartialChunkParse::default()
    };
    let mut cursor = 0usize;
    while cursor < slice.len() {
        let line_end = match memchr::memchr(b'\n', &slice[cursor..]) {
            Some(rel) => cursor + rel,
            None => slice.len(),
        };
        let raw_line = &slice[cursor..line_end];
        cursor = (line_end + 1).min(slice.len());

        let trimmed = trim_stockholm_ws(raw_line);
        if trimmed.is_empty() || trimmed == b"//" {
            continue;
        }
        if trimmed[0] == b'#' {
            if let Some(gf) = trimmed.strip_prefix(b"#=GF ") {
                let gf = trim_stockholm_ws_start(gf);
                if let Some(id_val) = gf.strip_prefix(b"ID ") {
                    let norm = normalize_trimmed_metadata_bytes(id_val);
                    out.family_id = Some(String::from_utf8(norm.into_owned()).unwrap_or_default());
                } else if let Some(ac_val) = gf.strip_prefix(b"AC ") {
                    let norm = normalize_trimmed_metadata_bytes(ac_val);
                    let raw_ac = match memchr::memchr(b'.', norm.as_ref()) {
                        Some(dot) => &norm.as_ref()[..dot],
                        None => norm.as_ref(),
                    };
                    out.family_ac = Some(String::from_utf8(raw_ac.to_vec()).unwrap_or_default());
                }
            } else if let Some(gs) = trimmed.strip_prefix(b"#=GS ")
                && out.gs_events.parse_gs_line_bytes(gs).is_err()
            {
                out.needs_sequential_replay = true;
                return out;
            }
            continue;
        }

        let Some((name_raw, rest)) = split_first_ws_token(trimmed) else {
            continue;
        };
        let aln_bytes = take_first_aln_token(rest);
        if aln_bytes.is_empty() {
            continue;
        }
        let name_norm = normalize_utf8_bytes(name_raw);
        let name_bytes = name_norm.as_ref();

        if known_first_name.is_some_and(|first| first == name_bytes) {
            out.needs_sequential_replay = true;
            return out;
        }
        if let Some(expected_len) = out.first_row_len {
            if aln_bytes.len() != expected_len {
                out.needs_sequential_replay = true;
                return out;
            }
        } else {
            out.first_row_len = Some(aln_bytes.len());
        }

        if out.seq_names.push_normalized_bytes(name_bytes).is_err()
            || extract_stockholm_non_gap_positions(
                aln_bytes,
                &mut out.col_arena,
                &mut out.res_arena,
            )
            .is_err()
        {
            out.needs_sequential_replay = true;
            return out;
        }
        let Ok(col_end) = u32::try_from(out.col_arena.len()) else {
            out.needs_sequential_replay = true;
            return out;
        };
        out.row_offsets.push(col_end);
    }
    out
}

/// Splits `chunk` into `<= max_parts` non-empty line-aligned sub-slices along `\n` boundaries.
fn split_chunk_line_aligned(chunk: &[u8], max_parts: usize) -> Vec<&[u8]> {
    let parts = max_parts.max(1);
    if parts == 1 || chunk.is_empty() {
        return vec![chunk];
    }
    let step = chunk.len() / parts;
    if step == 0 {
        return vec![chunk];
    }
    let mut slices = Vec::with_capacity(parts);
    let mut start = 0usize;
    for p in 1..parts {
        let target = p * step;
        if target <= start || target >= chunk.len() {
            continue;
        }
        if let Some(rel) = memchr::memchr(b'\n', &chunk[target..]) {
            let cut = target + rel + 1;
            if cut > start {
                slices.push(&chunk[start..cut]);
                start = cut;
            }
        } else {
            break;
        }
    }
    if start < chunk.len() {
        slices.push(&chunk[start..]);
    }
    slices
}

/// Two-phase validate-before-mutate giant-block chunk assembler (`INV-INGEST-STOCKHOLM-PIPELINED-1`).
pub(super) struct GiantBlockAssembler {
    builder: StockholmBlockBuilder,
    min_parallel_bytes: usize,
}

impl GiantBlockAssembler {
    pub(super) fn new(min_parallel_bytes: usize) -> Self {
        Self {
            builder: StockholmBlockBuilder::new(),
            min_parallel_bytes,
        }
    }

    pub(super) fn push_chunk(&mut self, chunk: &[u8]) -> anyhow::Result<()> {
        if chunk.is_empty() {
            return Ok(());
        }
        if self.builder.is_interleaved() || chunk.len() < self.min_parallel_bytes {
            return self.replay_chunk_sequential(chunk);
        }

        let max_parts = rayon::current_num_threads().clamp(1, 32);
        let slices = split_chunk_line_aligned(chunk, max_parts);
        if slices.len() <= 1 {
            return self.replay_chunk_sequential(chunk);
        }

        let known_first_name = self.builder.seq_names.first_bytes();
        let partials: Vec<PartialChunkParse> = slices
            .par_iter()
            .map(|&s| parse_giant_subslice(s, known_first_name))
            .collect();

        if !self.validate_partials_clean(&partials) {
            return self.replay_chunk_sequential(chunk);
        }
        self.commit_validated_partials(partials)
    }

    /// Phase 2 validation BEFORE any mutation of `self.builder`: verifies uniform alignment length,
    /// zero replay flags, and zero repeated `effective_first_seq_name` across all `P` partials.
    fn validate_partials_clean(&self, partials: &[PartialChunkParse]) -> bool {
        if partials.iter().any(|p| p.needs_sequential_replay) {
            return false;
        }

        let mut effective_first: Option<&[u8]> = self.builder.seq_names.first_bytes();
        let mut effective_aln_len: Option<usize> =
            (!self.builder.seq_names.is_empty()).then_some(self.builder.aln_len);

        for partial in partials {
            if partial.seq_names.is_empty() {
                continue;
            }
            let Some(p_len) = partial.first_row_len else {
                return false;
            };
            match effective_aln_len {
                Some(exp) if exp != p_len => return false,
                None => effective_aln_len = Some(p_len),
                _ => {}
            }

            if let Some(first_name) = effective_first {
                if partial.seq_names.contains_bytes(first_name) {
                    return false;
                }
            } else {
                let first_name = partial.seq_names.get_bytes(0);
                if partial.seq_names.contains_bytes_from(1, first_name) {
                    return false;
                }
                effective_first = Some(first_name);
            }
        }
        true
    }

    fn commit_validated_partials(
        &mut self,
        partials: Vec<PartialChunkParse>,
    ) -> anyhow::Result<()> {
        for partial in partials {
            if let Some(ac) = partial.family_ac {
                self.builder.family_ac = ac;
            }
            if let Some(id) = partial.family_id {
                self.builder.family_id = id;
            }
            partial.gs_events.replay_into(&mut self.builder.gs_table)?;
            if partial.seq_names.is_empty() {
                continue;
            }
            if self.builder.seq_names.is_empty()
                && let Some(len) = partial.first_row_len
            {
                self.builder.aln_len = len;
            }
            self.builder.seq_names.append_arena(&partial.seq_names)?;
            let base_col = u32::try_from(self.builder.col_arena.len())?;
            self.builder.col_arena.extend_from_slice(&partial.col_arena);
            self.builder.res_arena.extend_from_slice(&partial.res_arena);
            let _ = u32::try_from(self.builder.col_arena.len())?;
            self.builder
                .row_offsets
                .reserve(partial.row_offsets.len().saturating_sub(1));
            for &off in &partial.row_offsets[1..] {
                let shifted = base_col
                    .checked_add(off)
                    .ok_or_else(|| anyhow::anyhow!("Stockholm column arena exceeds 4 GiB"))?;
                self.builder.row_offsets.push(shifted);
            }
        }
        Ok(())
    }

    fn replay_chunk_sequential(&mut self, chunk: &[u8]) -> anyhow::Result<()> {
        let mut cursor = 0usize;
        while cursor < chunk.len() {
            let line_end = match memchr::memchr(b'\n', &chunk[cursor..]) {
                Some(rel) => cursor + rel,
                None => chunk.len(),
            };
            self.builder.push_raw_line(&chunk[cursor..line_end])?;
            cursor = (line_end + 1).min(chunk.len());
        }
        Ok(())
    }

    pub(super) fn finish_block(&mut self) -> anyhow::Result<Option<RawStockholmBlock>> {
        let block = self.builder.take_block()?;
        self.builder.clear_and_clamp();
        Ok(block)
    }
}

/// Parses a batch of `CompleteFrameSpan` slices inside `batch_slab` into `Vec<RawStockholmBlock>`
/// in parallel across Rayon workers using reusable clamped `StockholmBlockBuilder`s (zero
/// per-frame heap allocation).
pub(super) fn parse_raw_frame_spans_parallel(
    batch_slab: &mut Vec<u8>,
    frame_spans: &mut Vec<(usize, usize)>,
) -> anyhow::Result<Vec<RawStockholmBlock>> {
    if frame_spans.is_empty() {
        batch_slab.clear();
        return Ok(Vec::new());
    }
    let slab: &[u8] = batch_slab;
    let parsed: anyhow::Result<Vec<Option<RawStockholmBlock>>> = frame_spans
        .par_iter()
        .with_max_len(1)
        .map_init(StockholmBlockBuilder::new, |builder, &(start, end)| {
            let has_seqs = builder.parse_complete_frame_in_place(&slab[start..end])?;
            if !has_seqs {
                return Ok(None);
            }
            let block = builder.take_block()?;
            builder.clear_and_clamp();
            Ok(block)
        })
        .collect();
    frame_spans.clear();
    clamp_reusable_vec(batch_slab, RAW_BATCH_BYTE_BUDGET);
    Ok(parsed?.into_iter().flatten().collect())
}

/// Order-independent out-of-core spool for the small `Pfam-A.seed` tier (`~224 MiB` compressed),
/// indexed in RAM by `PFxxxxx -> (offset, byte_len)` (`< 4 MiB` for `53,275` families) while
/// `Pfam-A.full.gz` (`38 GiB`) streams in bounded batches (`INV-PFAM39-RAM-BUDGET-2`).
pub(super) struct SpoolIndexedStockholmTier {
    file: std::fs::File,
    index: HashMap<String, (u64, u32)>,
    pub(super) order: Vec<String>,
}

struct SeedSpoolWriter {
    writer: std::io::BufWriter<std::fs::File>,
    offset: u64,
    index: HashMap<String, (u64, u32)>,
    order: Vec<String>,
    scratch: Vec<u8>,
    desc_scratch: Vec<u8>,
}

impl SeedSpoolWriter {
    fn new(spool_dir: Option<&Path>) -> anyhow::Result<Self> {
        let raw_file = match spool_dir {
            Some(dir) => tempfile::tempfile_in(dir)?,
            None => tempfile::tempfile()?,
        };
        Ok(Self {
            writer: std::io::BufWriter::with_capacity(512 * 1024, raw_file),
            offset: 0,
            index: HashMap::with_capacity(65_536),
            order: Vec::with_capacity(65_536),
            scratch: Vec::with_capacity(64 * 1024),
            desc_scratch: Vec::with_capacity(256),
        })
    }

    fn write_block(&mut self, block: &RawStockholmBlock) -> anyhow::Result<()> {
        use std::io::Write;
        let key = block.family_key().to_owned();
        self.scratch.clear();
        serialize_raw_block(block, &mut self.scratch, &mut self.desc_scratch)?;
        let byte_len = u32::try_from(self.scratch.len())?;
        self.writer.write_all(&self.scratch)?;
        if let std::collections::hash_map::Entry::Vacant(v) = self.index.entry(key.clone()) {
            self.order.push(key);
            v.insert((self.offset, byte_len));
        }
        self.offset += u64::from(byte_len);
        Ok(())
    }

    fn flush_pending_frames(
        &mut self,
        batch_slab: &mut Vec<u8>,
        frame_spans: &mut Vec<(usize, usize)>,
    ) -> anyhow::Result<()> {
        for block in parse_raw_frame_spans_parallel(batch_slab, frame_spans)? {
            self.write_block(&block)?;
        }
        Ok(())
    }

    fn finish(mut self) -> anyhow::Result<SpoolIndexedStockholmTier> {
        use std::io::Write;
        self.writer.flush()?;
        let file = self
            .writer
            .into_inner()
            .map_err(std::io::IntoInnerError::into_error)?;
        Ok(SpoolIndexedStockholmTier {
            file,
            index: self.index,
            order: self.order,
        })
    }
}

impl SpoolIndexedStockholmTier {
    pub(super) fn from_reader_in<R: BufRead>(
        reader: R,
        spool_dir: Option<&Path>,
        cfg: FramingConfig,
    ) -> anyhow::Result<Self> {
        let mut sink = SeedSpoolWriter::new(spool_dir)?;
        let mut frame_reader = RawStockholmFrameReader::new(reader, cfg);
        let mut batch_slab: Vec<u8> = Vec::with_capacity(4 * 1024 * 1024);
        let mut frame_spans: Vec<(usize, usize)> = Vec::with_capacity(256);
        let mut giant = GiantBlockAssembler::new(cfg.min_giant_parallel);

        while let Some(event) = frame_reader.next_event(&mut batch_slab)? {
            match event {
                StockholmFrameEvent::CompleteFrameSpan { start, end } => {
                    frame_spans.push((start, end));
                    if batch_slab.len() >= RAW_BATCH_BYTE_BUDGET || frame_spans.len() >= 256 {
                        sink.flush_pending_frames(&mut batch_slab, &mut frame_spans)?;
                    }
                }
                StockholmFrameEvent::GiantBlockChunk { bytes, is_final } => {
                    if !frame_spans.is_empty() {
                        sink.flush_pending_frames(&mut batch_slab, &mut frame_spans)?;
                    }
                    giant.push_chunk(&bytes)?;
                    if is_final && let Some(block) = giant.finish_block()? {
                        sink.write_block(&block)?;
                    }
                }
            }
        }

        if !frame_spans.is_empty() {
            sink.flush_pending_frames(&mut batch_slab, &mut frame_spans)?;
        }
        sink.finish()
    }

    pub(super) fn take_block(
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

fn serialize_raw_block(
    block: &RawStockholmBlock,
    out: &mut Vec<u8>,
    desc_scratch: &mut Vec<u8>,
) -> anyhow::Result<()> {
    fn put_u32(out: &mut Vec<u8>, v: u32) {
        out.extend_from_slice(&v.to_le_bytes());
    }
    fn put_bytes(out: &mut Vec<u8>, s: &[u8]) -> anyhow::Result<()> {
        put_u32(out, u32::try_from(s.len())?);
        out.extend_from_slice(s);
        Ok(())
    }

    put_bytes(out, block.family_ac.as_bytes())?;
    put_bytes(out, block.family_id.as_bytes())?;
    put_u32(out, u32::try_from(block.aln_len)?);
    put_u32(out, u32::try_from(block.seq_names.len())?);
    for idx in 0..block.seq_names.len() {
        let name_bytes = block.seq_names.get_bytes(idx);
        put_bytes(out, name_bytes)?;
        if let Some((entry_idx, tax_id, ac_bytes)) = block.gs_table.lookup_for_spool(name_bytes) {
            desc_scratch.clear();
            block
                .gs_table
                .write_entry_desc_bytes(entry_idx, desc_scratch);
            put_bytes(out, desc_scratch)?;
            put_u32(out, tax_id.map_or(u32::MAX, TaxId::get));
            put_bytes(out, ac_bytes)?;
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
    let take_slice = |pos: &mut usize| -> anyhow::Result<&[u8]> {
        let len = take_u32(pos)? as usize;
        let end = pos
            .checked_add(len)
            .ok_or_else(|| anyhow::anyhow!("Truncated spooled Stockholm string"))?;
        let slice = bytes
            .get(*pos..end)
            .ok_or_else(|| anyhow::anyhow!("Truncated spooled Stockholm string"))?;
        *pos = end;
        Ok(slice)
    };

    let family_ac = simdutf8::basic::from_utf8(take_slice(&mut pos)?)?.to_owned();
    let family_id = simdutf8::basic::from_utf8(take_slice(&mut pos)?)?.to_owned();
    let aln_len = take_u32(&mut pos)? as usize;
    let num_seqs = take_u32(&mut pos)? as usize;
    let mut seq_names = FlatNameArena::with_capacity(num_seqs, num_seqs.saturating_mul(24));
    let mut gs_table = FlatGsTable::with_capacity(num_seqs);

    for _ in 0..num_seqs {
        let seq_name = take_slice(&mut pos)?;
        let _ = simdutf8::basic::from_utf8(seq_name)?;
        let desc_bytes = take_slice(&mut pos)?;
        let _ = simdutf8::basic::from_utf8(desc_bytes)?;
        let raw_tax = take_u32(&mut pos)?;
        let uniprot_ac_raw = take_slice(&mut pos)?;
        let _ = simdutf8::basic::from_utf8(uniprot_ac_raw)?;
        let tax_id = (raw_tax > 0 && raw_tax != u32::MAX)
            .then(|| TaxId::new(raw_tax))
            .flatten();
        let ac_opt = (!uniprot_ac_raw.is_empty()).then_some(uniprot_ac_raw);
        if !desc_bytes.is_empty() || tax_id.is_some() || ac_opt.is_some() {
            gs_table.upsert_normalized(
                seq_name,
                !desc_bytes.is_empty(),
                desc_bytes,
                tax_id,
                ac_opt,
            )?;
        }
        seq_names.push_normalized_bytes(seq_name)?;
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
        gs_table,
        seq_names,
        aln_len,
        row_offsets,
        col_arena,
        res_arena,
    })
}
