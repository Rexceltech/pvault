//! Streaming `.a2m` (fixed-width aligned) and `.a3m` (variable-width with lowercase insertions)
//! MSA parser producing an unbiased, bounded [`ExternalFlatMsaMatrix`] and supporting `O(1)`-memory
//! Bresenham-strided streaming into [`pvault_core::epistasis::GemmeStreamingStats`]
//! (`INV-GEMME-STREAMING-20K-11`).

use crate::reader::epistasis_pool::{
    ExternalFlatMsaMatrix, FLAT_MSA_GAP_BYTE, POOLED_EPISTASIS_EXTENDED_MATRIX_BUDGET_BYTES,
    POOLED_EPISTASIS_EXTENDED_POOL_MAX_ROWS, POOLED_EPISTASIS_MAX_QUERY_LEN,
};
use flate2::read::MultiGzDecoder;
use pvault_core::epistasis::GemmeStreamingStats;
use pvault_core::types::Residue;
use std::collections::BinaryHeap;
use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::Path;

/// Parsed `.a2m`/`.a3m` summary pairing the bounded (`<= 4,096` rows) uniform reservoir matrix
/// with the exact total number of non-anchor records passing `cov >= 25%` (`INV-GEMME-STREAMING-20K-11`).
#[derive(Clone, Debug)]
pub struct ParsedA2mSummary {
    /// Bounded uniform-sample `ExternalFlatMsaMatrix` (row 0 = anchor, `<= 4,096` rows total).
    pub matrix: ExternalFlatMsaMatrix,
    /// Exact total count of non-anchor records in the source alignment passing `cov >= 25%`.
    pub total_passing_homologs: usize,
}

/// Internal unaligned insertion event `(left_col, len)` emitted by `.a3m` decoding (`Copy`, 8 B).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct A2mInsertionEvent {
    left_col: u16,
    len: u32,
}

/// Single parsed MSA row candidate retained in a bounded deterministic FNV-1a min-hash reservoir.
#[derive(Clone, Eq, PartialEq)]
struct ReservoirRowCandidate {
    /// Deterministic FNV-1a 64-bit hash; a max-heap on `hash` retains the smallest `cap` hashes,
    /// yielding an unbiased, permutation-invariant uniform sample of the alignment's empirical
    /// sequence-identity distribution across all `cov >= 25%` rows.
    hash: u64,
    row_bytes: Vec<u8>,
    row_ins: Vec<A2mInsertionEvent>,
}

impl Ord for ReservoirRowCandidate {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.hash
            .cmp(&other.hash)
            .then_with(|| self.row_bytes.cmp(&other.row_bytes))
    }
}

impl PartialOrd for ReservoirRowCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// Optional 0-based half-open slice `[start_col, end_col)` within the alignment's match columns
/// (`0 < end_col - start_col <= POOLED_EPISTASIS_MAX_QUERY_LEN`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct A2mColumnWindow {
    pub start_col: usize,
    pub end_col: usize,
}

impl A2mColumnWindow {
    /// Returns the window column count (`end_col - start_col`).
    #[inline]
    #[must_use]
    pub const fn len(self) -> usize {
        self.end_col.saturating_sub(self.start_col)
    }

    /// Returns `true` when the window spans zero columns.
    #[inline]
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.len() == 0
    }
}

#[inline]
fn pool_row_cap(l_cols: usize) -> usize {
    (POOLED_EPISTASIS_EXTENDED_MATRIX_BUDGET_BYTES / l_cols.max(1))
        .clamp(128, POOLED_EPISTASIS_EXTENDED_POOL_MAX_ROWS)
}

#[inline]
fn fnv1a_64_row(row: &[u8], ins: &[A2mInsertionEvent], ordinal: u64) -> u64 {
    let mut hash = pvault_core::hash::Fnv1a64::new();
    hash.update_bytes(row);
    for &ev in ins {
        hash.update_word(u64::from(ev.left_col));
        hash.update_word(u64::from(ev.len));
    }
    // Mix record ordinal so exact duplicate homologs hash independently and preserve true
    // empirical cluster weights in uniform reservoir sampling.
    hash.update_u64_le(ordinal);
    let mut h = hash.finish();
    // Final Murmur3/SplitMix avalanche mix for uniform top bits.
    h ^= h >> 30;
    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^ (h >> 31)
}

/// Decodes a fixed-width `.a2m` / aligned FASTA record (where `A-Z` and `a-z` are both aligned
/// residues at column index `col`, and `-` / `.` are gaps) into `out_row`, sliced to `window`.
fn decode_fixed_width_a2m_into(
    raw_seq: &[u8],
    window: A2mColumnWindow,
    out_row: &mut [u8],
    out_ins: &mut Vec<A2mInsertionEvent>,
) -> usize {
    out_row.fill(FLAT_MSA_GAP_BYTE);
    out_ins.clear();
    let end = window.end_col.min(raw_seq.len());
    if window.start_col >= end {
        return 0;
    }
    let mut non_gap = 0usize;
    for (rel, &b) in raw_seq[window.start_col..end].iter().enumerate() {
        if b == b'-' || b == b'.' {
            continue;
        }
        if let Some(res) = Residue::from_ascii(b.to_ascii_uppercase()) {
            let aa = res.as_u8();
            if aa < FLAT_MSA_GAP_BYTE {
                out_row[rel] = aa;
                non_gap += 1;
            }
        }
    }
    non_gap
}

/// Decodes a variable-width `.a3m` record (where uppercase/`-` are match columns and lowercase
/// letters are unaligned insertion runs) into `out_row` and sorted internal insertion events
/// `out_ins`, sliced to `window`.
fn decode_variable_a3m_into(
    raw_seq: &[u8],
    window: A2mColumnWindow,
    out_row: &mut [u8],
    out_ins: &mut Vec<A2mInsertionEvent>,
) -> usize {
    out_row.fill(FLAT_MSA_GAP_BYTE);
    out_ins.clear();
    let l_cols = window.len();
    let mut match_col = 0usize;
    let mut non_gap = 0usize;
    let mut last_non_gap_win: Option<usize> = None;
    let mut pending_ins_len = 0u32;

    let flush_pending_ins = |pending: &mut u32,
                             prev_match_col: usize,
                             win: A2mColumnWindow,
                             ins: &mut Vec<A2mInsertionEvent>| {
        let len = *pending;
        *pending = 0;
        if len == 0 || prev_match_col == 0 {
            return;
        }
        let left_col = prev_match_col - 1;
        if left_col >= win.start_col
            && left_col < win.end_col
            && let Ok(rel_u16) = u16::try_from(left_col - win.start_col)
        {
            if let Some(last) = ins.last_mut()
                && last.left_col == rel_u16
            {
                last.len = last.len.saturating_add(len);
            } else {
                ins.push(A2mInsertionEvent {
                    left_col: rel_u16,
                    len,
                });
            }
        }
    };

    for &b in raw_seq {
        if b == b'.' {
            continue;
        }
        if b.is_ascii_lowercase() {
            pending_ins_len = pending_ins_len.saturating_add(1);
            continue;
        }
        flush_pending_ins(&mut pending_ins_len, match_col, window, out_ins);
        if match_col >= window.start_col && match_col < window.end_col {
            let rel = match_col - window.start_col;
            if rel < l_cols
                && let Some(res) = Residue::from_ascii(b)
            {
                let aa = res.as_u8();
                if aa < FLAT_MSA_GAP_BYTE {
                    out_row[rel] = aa;
                    non_gap += 1;
                    last_non_gap_win = Some(rel);
                }
            }
        }
        match_col += 1;
    }

    match last_non_gap_win {
        Some(last_col) if non_gap >= 2 => {
            out_ins.retain(|ev| usize::from(ev.left_col) < last_col);
        }
        _ => out_ins.clear(),
    }
    non_gap
}

/// Streaming bounded uniform min-hash reservoir over ALL external `.a2m`/`.a3m` records passing
/// `cov >= 25%` (retiring the `< 25%` ID Tier-1 drop so divergent families retain 100% of their
/// homolog distribution, `INV-GEMME-STREAMING-20K-11`).
struct UniformMsaReservoir {
    window: A2mColumnWindow,
    min_non_gap: usize,
    /// Maximum non-anchor homolog rows retained (`pool_row_cap(l_cols) - 1`).
    max_homolog_rows: usize,
    rec0_len: usize,
    rec0_has_lower: bool,
    reservoir_heap: BinaryHeap<ReservoirRowCandidate>,
    total_passing_homologs: usize,
    ordinal: u64,
    scratch_row: Vec<u8>,
    scratch_ins: Vec<A2mInsertionEvent>,
}

impl UniformMsaReservoir {
    fn new(l_cols: usize, window: A2mColumnWindow) -> Self {
        let max_homolog_rows = pool_row_cap(l_cols).saturating_sub(1).max(1);
        let min_non_gap = (l_cols / 4).max(1);
        Self {
            window,
            min_non_gap,
            max_homolog_rows,
            rec0_len: 0,
            rec0_has_lower: false,
            reservoir_heap: BinaryHeap::with_capacity(max_homolog_rows.min(1024)),
            total_passing_homologs: 0,
            ordinal: 0,
            scratch_row: vec![FLAT_MSA_GAP_BYTE; l_cols],
            scratch_ins: Vec::new(),
        }
    }

    fn set_rec0_meta(&mut self, raw_rec0: &[u8]) {
        self.rec0_len = raw_rec0.len();
        self.rec0_has_lower = raw_rec0.iter().any(u8::is_ascii_lowercase);
    }

    fn ingest_record(&mut self, raw_seq: &[u8]) {
        if raw_seq.is_empty() {
            return;
        }
        let use_fixed_width = self.rec0_has_lower || raw_seq.len() == self.rec0_len;
        let non_gap = if use_fixed_width {
            decode_fixed_width_a2m_into(
                raw_seq,
                self.window,
                &mut self.scratch_row,
                &mut self.scratch_ins,
            )
        } else {
            decode_variable_a3m_into(
                raw_seq,
                self.window,
                &mut self.scratch_row,
                &mut self.scratch_ins,
            )
        };
        if non_gap < self.min_non_gap {
            return;
        }
        self.total_passing_homologs = self.total_passing_homologs.saturating_add(1);
        self.ordinal = self.ordinal.saturating_add(1);
        let hash = fnv1a_64_row(&self.scratch_row, &self.scratch_ins, self.ordinal);
        if self.reservoir_heap.len() < self.max_homolog_rows {
            self.reservoir_heap.push(ReservoirRowCandidate {
                hash,
                row_bytes: self.scratch_row.clone(),
                row_ins: self.scratch_ins.clone(),
            });
        } else if let Some(worst) = self.reservoir_heap.peek()
            && hash < worst.hash
        {
            self.reservoir_heap.pop();
            self.reservoir_heap.push(ReservoirRowCandidate {
                hash,
                row_bytes: self.scratch_row.clone(),
                row_ins: self.scratch_ins.clone(),
            });
        }
    }

    fn finish(self, anchor_residues: Vec<Residue>) -> ParsedA2mSummary {
        let l_cols = anchor_residues.len();
        let mut kept = self.reservoir_heap.into_vec();
        kept.sort_unstable();
        let kept_len = kept.len();
        let mut flat_msa = Vec::with_capacity((kept_len + 1) * l_cols);
        let mut row_ins_offsets = Vec::with_capacity(kept_len + 2);
        let mut row_ins_events = Vec::new();

        // Pin row 0 to the exact anchor sequence (matching `FlatMsaBuilder::push_anchor_row`).
        row_ins_offsets.push(0u32);
        for &res in &anchor_residues {
            let b = res.as_u8();
            flat_msa.push(if b < FLAT_MSA_GAP_BYTE {
                b
            } else {
                FLAT_MSA_GAP_BYTE
            });
        }
        row_ins_offsets.push(0u32);
        let mut n_rows = 1usize;

        for cand in kept {
            flat_msa.extend_from_slice(&cand.row_bytes);
            row_ins_events.extend(cand.row_ins.iter().map(|ev| (ev.left_col, ev.len)));
            row_ins_offsets.push(u32::try_from(row_ins_events.len()).unwrap_or(u32::MAX));
            n_rows += 1;
        }

        ParsedA2mSummary {
            matrix: ExternalFlatMsaMatrix {
                anchor_residues,
                flat_msa,
                n_rows,
                row_ins_offsets,
                row_ins_events,
            },
            total_passing_homologs: self.total_passing_homologs,
        }
    }
}

/// Shared single-pass FASTA/`.a2m`/`.a3m` record scanner invoking `on_record(is_first, raw_seq)`.
fn for_each_a2m_record_in_reader(
    mut reader: impl BufRead,
    reserve_len: usize,
    mut on_record: impl FnMut(bool, &[u8]),
) -> anyhow::Result<()> {
    let mut cur_seq: Vec<u8> = Vec::with_capacity(reserve_len.saturating_add(64));
    let mut saw_header = false;
    let mut is_first_record = true;
    let mut line = String::new();

    loop {
        line.clear();
        let n = reader.read_line(&mut line)?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.starts_with('>') {
            if saw_header && !cur_seq.is_empty() {
                on_record(is_first_record, &cur_seq);
                is_first_record = false;
            }
            cur_seq.clear();
            saw_header = true;
        } else {
            for &b in trimmed.as_bytes() {
                if !b.is_ascii_whitespace() {
                    cur_seq.push(b);
                }
            }
        }
    }
    if saw_header && !cur_seq.is_empty() {
        on_record(is_first_record, &cur_seq);
    }
    Ok(())
}

/// Streams an `.a2m` / `.a3m` / aligned `.fasta` reader into a bounded uniform [`ParsedA2mSummary`].
pub fn parse_a2m_reader_with_summary(
    reader: impl BufRead,
    anchor_residues: &[Residue],
    window: A2mColumnWindow,
) -> anyhow::Result<ParsedA2mSummary> {
    anyhow::ensure!(
        !anchor_residues.is_empty()
            && anchor_residues.len() == window.len()
            && anchor_residues.len() <= POOLED_EPISTASIS_MAX_QUERY_LEN,
        "Invalid A2M anchor window: anchor_len={}, window_len={}",
        anchor_residues.len(),
        window.len()
    );
    let mut reservoir = UniformMsaReservoir::new(anchor_residues.len(), window);
    for_each_a2m_record_in_reader(reader, window.end_col, |is_first, seq| {
        if is_first {
            reservoir.set_rec0_meta(seq);
        } else {
            reservoir.ingest_record(seq);
        }
    })?;
    Ok(reservoir.finish(anchor_residues.to_vec()))
}

/// Streams an `.a2m` / `.a3m` / aligned `.fasta` reader into a bounded, unbiased
/// [`ExternalFlatMsaMatrix`] anchored on `anchor_residues` over match-column `window`.
#[cfg(test)]
pub(crate) fn parse_a2m_reader(
    reader: impl BufRead,
    anchor_residues: &[Residue],
    window: A2mColumnWindow,
) -> anyhow::Result<ExternalFlatMsaMatrix> {
    Ok(parse_a2m_reader_with_summary(reader, anchor_residues, window)?.matrix)
}

fn is_gzip_file(path: &Path) -> anyhow::Result<bool> {
    let mut file = File::open(path)?;
    let mut magic = [0u8; 2];
    let n = file.read(&mut magic)?;
    Ok(n == 2 && magic == [0x1f, 0x8b])
}

/// Opens a plain or `.gz`-compressed `.a2m`/`.a3m`/`.fasta` file and parses it into a
/// [`ParsedA2mSummary`].
pub fn parse_a2m_file_with_summary(
    path: &Path,
    anchor_residues: &[Residue],
    window: A2mColumnWindow,
) -> anyhow::Result<ParsedA2mSummary> {
    let is_gz = is_gzip_file(path)?;
    let file = File::open(path)?;
    if is_gz {
        parse_a2m_reader_with_summary(
            BufReader::with_capacity(64 * 1024, MultiGzDecoder::new(file)),
            anchor_residues,
            window,
        )
    } else {
        parse_a2m_reader_with_summary(
            BufReader::with_capacity(64 * 1024, file),
            anchor_residues,
            window,
        )
    }
}

/// Exact overflow-free `u64` Bresenham striding selector picking exactly `min(total, max_rows)`
/// evenly spaced passing records (always including `idx == 0`) in $O(1)$ memory.
#[inline]
pub(crate) const fn bresenham_stride_selects(idx: usize, total: usize, max_rows: usize) -> bool {
    if max_rows == 0 {
        return false;
    }
    if total <= max_rows || idx == 0 {
        return true;
    }
    let cur = ((idx as u64).saturating_mul(max_rows as u64)) / (total as u64);
    let prev = (((idx - 1) as u64).saturating_mul(max_rows as u64)) / (total as u64);
    cur > prev
}

/// Streams up to `max_rows` (uniformly Bresenham-strided across `total_passing_homologs`) non-anchor
/// `.a2m`/`.a3m` records from `reader` directly into `stats` using a single `L`-byte scratch row
/// (`INV-GEMME-STREAMING-20K-11`), returning the exact count of streamed rows.
pub fn stream_a2m_reader_into_gemme_stats(
    reader: impl BufRead,
    window: A2mColumnWindow,
    total_passing_homologs: usize,
    max_rows: usize,
    stats: &mut GemmeStreamingStats,
) -> anyhow::Result<usize> {
    let l_cols = window.len();
    anyhow::ensure!(
        l_cols > 0 && l_cols <= POOLED_EPISTASIS_MAX_QUERY_LEN,
        "Invalid A2M streaming window length: {l_cols}"
    );
    let min_non_gap = (l_cols / 4).max(1);
    let mut rec0_len = 0usize;
    let mut rec0_has_lower = false;
    let mut scratch_row = vec![FLAT_MSA_GAP_BYTE; l_cols];
    let mut scratch_ins: Vec<A2mInsertionEvent> = Vec::new();
    let mut passing_idx = 0usize;
    let mut streamed = 0usize;

    for_each_a2m_record_in_reader(reader, window.end_col, |is_first, raw_seq| {
        if is_first {
            rec0_len = raw_seq.len();
            rec0_has_lower = raw_seq.iter().any(u8::is_ascii_lowercase);
            return;
        }
        if raw_seq.is_empty() {
            return;
        }
        let use_fixed_width = rec0_has_lower || raw_seq.len() == rec0_len;
        let non_gap = if use_fixed_width {
            decode_fixed_width_a2m_into(raw_seq, window, &mut scratch_row, &mut scratch_ins)
        } else {
            decode_variable_a3m_into(raw_seq, window, &mut scratch_row, &mut scratch_ins)
        };
        if non_gap < min_non_gap {
            return;
        }
        if bresenham_stride_selects(passing_idx, total_passing_homologs, max_rows) {
            stats.push_row(&scratch_row);
            streamed += 1;
        }
        passing_idx = passing_idx.saturating_add(1);
    })?;

    Ok(streamed)
}

/// Opens a plain or `.gz`-compressed `.a2m`/`.a3m`/`.fasta` file and streams up to `max_rows`
/// uniformly strided records into `stats` (`INV-GEMME-STREAMING-20K-11`).
pub fn stream_a2m_file_into_gemme_stats(
    path: &Path,
    window: A2mColumnWindow,
    total_passing_homologs: usize,
    max_rows: usize,
    stats: &mut GemmeStreamingStats,
) -> anyhow::Result<usize> {
    let is_gz = is_gzip_file(path)?;
    let file = File::open(path)?;
    if is_gz {
        stream_a2m_reader_into_gemme_stats(
            BufReader::with_capacity(64 * 1024, MultiGzDecoder::new(file)),
            window,
            total_passing_homologs,
            max_rows,
            stats,
        )
    } else {
        stream_a2m_reader_into_gemme_stats(
            BufReader::with_capacity(64 * 1024, file),
            window,
            total_passing_homologs,
            max_rows,
            stats,
        )
    }
}

#[cfg(test)]
mod fnv_tests {
    use super::{A2mInsertionEvent, fnv1a_64_row};

    #[test]
    fn fnv1a_64_row_matches_legacy_whole_word_ins_and_le_ordinal_bit_for_bit() {
        let row = b"\x00\x05\x14\x13\x02";
        let ins = &[
            A2mInsertionEvent {
                left_col: 3,
                len: 12,
            },
            A2mInsertionEvent {
                left_col: 258,
                len: 0x0001_0203,
            },
        ];
        let ordinal = 0x0102_0304_0506_0708u64;

        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for &b in row {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        for &ev in ins {
            h ^= u64::from(ev.left_col);
            h = h.wrapping_mul(0x0100_0000_01b3);
            h ^= u64::from(ev.len);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        for b in ordinal.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        h ^= h >> 30;
        h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h ^= h >> 27;
        h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
        let expected = h ^ (h >> 31);

        assert_eq!(fnv1a_64_row(row, ins, ordinal), expected);
    }
}
