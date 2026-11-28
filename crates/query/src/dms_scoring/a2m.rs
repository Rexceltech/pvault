//! Streaming `.a2m` (fixed-width aligned) and `.a3m` (variable-width with lowercase insertions)
//! MSA parser producing an unbiased, bounded [`ExternalFlatMsaMatrix`].

use crate::reader::epistasis_pool::{
    ExternalFlatMsaMatrix, FLAT_MSA_GAP_BYTE, POOLED_EPISTASIS_EXTENDED_MATRIX_BUDGET_BYTES,
    POOLED_EPISTASIS_EXTENDED_POOL_MAX_ROWS, POOLED_EPISTASIS_MAX_QUERY_LEN,
    POOLED_EPISTASIS_MIN_COVERAGE_PCT, POOLED_EPISTASIS_STANDARD_MIN_PCT_ID,
};
use flate2::read::MultiGzDecoder;
use pvault_core::types::Residue;
use std::collections::BinaryHeap;
use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::Path;

/// Single parsed MSA row candidate retained in a bounded deterministic FNV-1a min-hash reservoir.
#[derive(Clone, Eq, PartialEq)]
struct ReservoirRowCandidate {
    /// Deterministic FNV-1a 64-bit hash; a max-heap on `hash` retains the smallest `cap` hashes,
    /// yielding an unbiased, permutation-invariant uniform sample of the alignment's empirical
    /// sequence-identity distribution.
    hash: u64,
    row_bytes: Vec<u8>,
    row_ins: Vec<(u16, u32)>,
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
fn fnv1a_64_row(row: &[u8], ins: &[(u16, u32)], ordinal: u64) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in row {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    for &(col, len) in ins {
        h ^= u64::from(col);
        h = h.wrapping_mul(0x0100_0000_01b3);
        h ^= u64::from(len);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    // Mix record ordinal so exact duplicate homologs hash independently and preserve true
    // empirical cluster weights in uniform reservoir sampling.
    for b in ordinal.to_le_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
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
    out_ins: &mut Vec<(u16, u32)>,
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
    out_ins: &mut Vec<(u16, u32)>,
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
                             ins: &mut Vec<(u16, u32)>| {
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
                && last.0 == rel_u16
            {
                last.1 = last.1.saturating_add(len);
            } else {
                ins.push((rel_u16, len));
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
            out_ins.retain(|&(col, _)| usize::from(col) < last_col);
        }
        _ => out_ins.clear(),
    }
    non_gap
}

/// Returns `true` iff `row` satisfies standard `epistasis_pool` ortholog admission
/// (`cov >= POOLED_EPISTASIS_MIN_COVERAGE_PCT` and `id >= POOLED_EPISTASIS_STANDARD_MIN_PCT_ID`).
#[inline]
fn is_standard_ortholog_row(row: &[u8], anchor_bytes: &[u8], non_gap: usize) -> bool {
    let l_cols = anchor_bytes.len();
    if non_gap.saturating_mul(100)
        < l_cols.saturating_mul(usize::from(POOLED_EPISTASIS_MIN_COVERAGE_PCT))
    {
        return false;
    }
    let mut matches = 0usize;
    let mut shared = 0usize;
    for (&r, &a) in row.iter().zip(anchor_bytes.iter()) {
        if r < FLAT_MSA_GAP_BYTE && a < FLAT_MSA_GAP_BYTE {
            shared += 1;
            matches += usize::from(r == a);
        }
    }
    shared > 0
        && matches.saturating_mul(100)
            >= shared.saturating_mul(usize::from(POOLED_EPISTASIS_STANDARD_MIN_PCT_ID))
}

/// Streaming bounded two-tier uniform min-hash reservoir for external `.a2m`/`.a3m` records:
/// - **Tier 1 (`tier1_heap`)**: standard orthologs (`cov >= 50% && id >= 25%`, matching
///   `epistasis_pool` admission).
/// - **Tier 2 (`tier2_heap`)**: twilight/fragment backfill (`cov >= 25%`), retained strictly when
///   Tier 1 has fewer than `max_homolog_rows` sequences so shallow MSAs lose zero rows.
struct UniformMsaReservoir {
    anchor_bytes: Vec<u8>,
    window: A2mColumnWindow,
    min_non_gap: usize,
    /// Maximum non-anchor homolog rows retained (`pool_row_cap(l_cols) - 1`).
    max_homolog_rows: usize,
    rec0_len: usize,
    rec0_has_lower: bool,
    tier1_heap: BinaryHeap<ReservoirRowCandidate>,
    tier2_heap: BinaryHeap<ReservoirRowCandidate>,
    ordinal: u64,
    scratch_row: Vec<u8>,
    scratch_ins: Vec<(u16, u32)>,
}

impl UniformMsaReservoir {
    fn new(anchor_residues: &[Residue], window: A2mColumnWindow) -> Self {
        let l_cols = anchor_residues.len();
        let max_homolog_rows = pool_row_cap(l_cols).saturating_sub(1).max(1);
        let min_non_gap = (l_cols / 4).max(1);
        let anchor_bytes = pvault_core::simd::residue_slice_as_u8(anchor_residues).to_vec();
        Self {
            anchor_bytes,
            window,
            min_non_gap,
            max_homolog_rows,
            rec0_len: 0,
            rec0_has_lower: false,
            tier1_heap: BinaryHeap::with_capacity(max_homolog_rows.min(1024)),
            tier2_heap: BinaryHeap::new(),
            ordinal: 0,
            scratch_row: vec![FLAT_MSA_GAP_BYTE; l_cols],
            scratch_ins: Vec::new(),
        }
    }

    fn set_rec0_meta(&mut self, raw_rec0: &[u8]) {
        self.rec0_len = raw_rec0.len();
        self.rec0_has_lower = raw_rec0.iter().any(u8::is_ascii_lowercase);
    }

    fn push_into_heap(
        heap: &mut BinaryHeap<ReservoirRowCandidate>,
        cap: usize,
        hash: u64,
        row: &[u8],
        ins: &[(u16, u32)],
    ) {
        if heap.len() < cap {
            heap.push(ReservoirRowCandidate {
                hash,
                row_bytes: row.to_vec(),
                row_ins: ins.to_vec(),
            });
        } else if let Some(worst) = heap.peek()
            && hash < worst.hash
        {
            heap.pop();
            heap.push(ReservoirRowCandidate {
                hash,
                row_bytes: row.to_vec(),
                row_ins: ins.to_vec(),
            });
        }
    }

    fn ingest_record(&mut self, raw_seq: &[u8]) {
        if raw_seq.is_empty() {
            return;
        }
        // Fixed-width aligned `.a2m` (e.g. EVcouplings / ProteinGym): every row has the same
        // column count as `rec0`, and lowercase letters denote aligned focus-off match columns.
        // Variable-width `.a3m` (HHblits / ColabFold): `rec0` is uppercase and homologs carry
        // extra lowercase insertion characters.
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
        let is_tier1 = is_standard_ortholog_row(&self.scratch_row, &self.anchor_bytes, non_gap);
        if !is_tier1 && self.tier1_heap.len() >= self.max_homolog_rows {
            return;
        }
        self.ordinal = self.ordinal.saturating_add(1);
        let hash = fnv1a_64_row(&self.scratch_row, &self.scratch_ins, self.ordinal);
        if is_tier1 {
            Self::push_into_heap(
                &mut self.tier1_heap,
                self.max_homolog_rows,
                hash,
                &self.scratch_row,
                &self.scratch_ins,
            );
        } else {
            let rem_cap = self.max_homolog_rows.saturating_sub(self.tier1_heap.len());
            if rem_cap > 0 {
                Self::push_into_heap(
                    &mut self.tier2_heap,
                    rem_cap,
                    hash,
                    &self.scratch_row,
                    &self.scratch_ins,
                );
            }
        }
    }

    fn finish(self, anchor_residues: Vec<Residue>) -> ExternalFlatMsaMatrix {
        let l_cols = anchor_residues.len();
        let mut tier1 = self.tier1_heap.into_vec();
        tier1.sort_unstable();
        let rem = self.max_homolog_rows.saturating_sub(tier1.len());
        let mut tier2 = if rem > 0 {
            let mut v = self.tier2_heap.into_vec();
            v.sort_unstable();
            v.truncate(rem);
            v
        } else {
            Vec::new()
        };
        let kept = tier1.len() + tier2.len();
        let mut flat_msa = Vec::with_capacity((kept + 1) * l_cols);
        let mut row_ins_offsets = Vec::with_capacity(kept + 2);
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

        for cand in tier1.into_iter().chain(tier2.drain(..)) {
            flat_msa.extend_from_slice(&cand.row_bytes);
            row_ins_events.extend_from_slice(&cand.row_ins);
            row_ins_offsets.push(u32::try_from(row_ins_events.len()).unwrap_or(u32::MAX));
            n_rows += 1;
        }

        ExternalFlatMsaMatrix {
            anchor_residues,
            flat_msa,
            n_rows,
            row_ins_offsets,
            row_ins_events,
        }
    }
}

/// Streams an `.a2m` / `.a3m` / aligned `.fasta` reader into a bounded, unbiased
/// [`ExternalFlatMsaMatrix`] anchored on `anchor_residues` over match-column `window`.
pub fn parse_a2m_reader(
    reader: impl BufRead,
    anchor_residues: &[Residue],
    window: A2mColumnWindow,
) -> anyhow::Result<ExternalFlatMsaMatrix> {
    anyhow::ensure!(
        !anchor_residues.is_empty()
            && anchor_residues.len() == window.len()
            && anchor_residues.len() <= POOLED_EPISTASIS_MAX_QUERY_LEN,
        "Invalid A2M anchor window: anchor_len={}, window_len={}",
        anchor_residues.len(),
        window.len()
    );
    let mut reservoir = UniformMsaReservoir::new(anchor_residues, window);
    let mut cur_seq: Vec<u8> = Vec::with_capacity(window.end_col.saturating_add(64));
    let mut saw_header = false;
    let mut is_first_record = true;
    let mut line = String::new();
    let mut buf_reader = reader;

    loop {
        line.clear();
        let n = buf_reader.read_line(&mut line)?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.starts_with('>') {
            if saw_header && !cur_seq.is_empty() {
                if is_first_record {
                    reservoir.set_rec0_meta(&cur_seq);
                } else {
                    reservoir.ingest_record(&cur_seq);
                }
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
        if is_first_record {
            reservoir.set_rec0_meta(&cur_seq);
        } else {
            reservoir.ingest_record(&cur_seq);
        }
    }

    Ok(reservoir.finish(anchor_residues.to_vec()))
}

/// Opens a plain or `.gz`-compressed `.a2m`/`.a3m`/`.fasta` file and parses it via
/// [`parse_a2m_reader`].
pub fn parse_a2m_file(
    path: &Path,
    anchor_residues: &[Residue],
    window: A2mColumnWindow,
) -> anyhow::Result<ExternalFlatMsaMatrix> {
    let mut file = File::open(path)?;
    let mut magic = [0u8; 2];
    let n = file.read(&mut magic)?;
    let file = File::open(path)?;
    if n == 2 && magic == [0x1f, 0x8b] {
        let dec = MultiGzDecoder::new(file);
        parse_a2m_reader(
            BufReader::with_capacity(64 * 1024, dec),
            anchor_residues,
            window,
        )
    } else {
        parse_a2m_reader(
            BufReader::with_capacity(64 * 1024, file),
            anchor_residues,
            window,
        )
    }
}
