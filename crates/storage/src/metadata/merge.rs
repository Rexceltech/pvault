//! Generic External $k$-Way Min-Heap Merger & 16-Bit Radix + 64-Bit Multi-Key Quicksort (`pvault_storage::metadata::merge`).

use crate::spool::{BufTempFile, OwnedSpoolReader};
use rayon::prelude::*;
use std::fs::File;
use std::io::{BufRead, Read, Write};
use std::marker::PhantomData;
use std::path::Path;

const MULTIKEY_INSERTION_THRESHOLD: usize = 24;
const PAR_MULTIKEY_THRESHOLD: usize = 4_096;

#[inline]
fn read_pod_into_buf<T: bytemuck::Pod, B: BufRead>(
    dst: &mut T,
    reader: &mut B,
) -> std::io::Result<bool> {
    let n = core::mem::size_of::<T>();
    let buf = reader.fill_buf()?;
    if buf.is_empty() {
        return Ok(false);
    }
    if buf.len() >= n {
        bytemuck::bytes_of_mut(dst).copy_from_slice(&buf[..n]);
        reader.consume(n);
        return Ok(true);
    }
    match reader.read_exact(bytemuck::bytes_of_mut(dst)) {
        Ok(()) => Ok(true),
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => Ok(false),
        Err(e) => Err(e),
    }
}

/// Trait implemented by external sort run items (`AccRunRecord`, `TaxSeqPair`, `FamilySeqInterval`)
/// so a single generic `ExternalKWayMerger<T>` consolidates all min-heap streaming merge and
/// intermediate compaction loops.
pub trait ExternalRunItem: Sized + Clone {
    /// Reads the next item from `reader`, returning `Ok(None)` on `UnexpectedEof`.
    fn read_from<R: Read>(reader: &mut R) -> std::io::Result<Option<Self>>;
    /// Reads the next item from `reader` in-place into `self` (reusing any heap allocations),
    /// returning `Ok(false)` on `UnexpectedEof`.
    #[inline]
    fn read_into<R: Read>(&mut self, reader: &mut R) -> std::io::Result<bool> {
        match Self::read_from(reader)? {
            Some(next) => {
                *self = next;
                Ok(true)
            }
            None => Ok(false),
        }
    }
    /// Buffered fast path reading the next item from a [`BufRead`] source.
    #[inline]
    fn read_from_buf<B: BufRead>(reader: &mut B) -> std::io::Result<Option<Self>> {
        Self::read_from(reader)
    }
    /// Buffered fast path reading the next item in-place into `self` from a [`BufRead`] source.
    #[inline]
    fn read_into_buf<B: BufRead>(&mut self, reader: &mut B) -> std::io::Result<bool> {
        self.read_into(reader)
    }
    /// Writes `self` into `writer`.
    fn write_to<W: Write>(&self, writer: &mut W) -> std::io::Result<()>;
    /// Inline 24-byte (`u128` high + `u64` low) primary sort keys cached inside tournament loser-tree nodes.
    fn loser_keys(&self) -> (u128, u64);
    /// Total ordering fallback used only when two records share identical 24-byte `loser_keys()`.
    fn cmp_key(&self, other: &Self) -> std::cmp::Ordering;
}

/// 32-byte register-comparable tournament loser-tree node caching a 24-byte (`u128` + `u64`)
/// primary sort key alongside `run_idx` (`u32::MAX` sentinel for exhausted runs).
#[derive(Copy, Clone, Debug)]
struct LoserNode {
    key_hi: u128,
    key_lo: u64,
    run_idx: u32,
}

impl LoserNode {
    const EXHAUSTED: Self = Self {
        key_hi: u128::MAX,
        key_lo: u64::MAX,
        run_idx: u32::MAX,
    };
}

#[inline]
fn loser_gt<T: ExternalRunItem>(a: LoserNode, b: LoserNode, items: &[T]) -> bool {
    if a.key_hi != b.key_hi {
        return a.key_hi > b.key_hi;
    }
    if a.key_lo != b.key_lo {
        return a.key_lo > b.key_lo;
    }
    if b.run_idx == u32::MAX {
        return false;
    }
    if a.run_idx == u32::MAX {
        return true;
    }
    items[a.run_idx as usize]
        .cmp_key(&items[b.run_idx as usize])
        .then_with(|| a.run_idx.cmp(&b.run_idx))
        == std::cmp::Ordering::Greater
}

/// Total userspace sequential read buffer budget (`256 MiB`) across all open run readers during
/// Section 4 $k$-way external merge (`INV-SEC4-MERGE-SCALING`).
pub const TOTAL_MERGE_BUF_BUDGET_BYTES: usize = 256 * 1024 * 1024;

/// Minimum per-run sequential read buffer capacity (`256 KiB`) during $k$-way external merge.
pub const MIN_MERGE_RUN_BUF_BYTES: usize = 256 * 1024;

/// Maximum per-run sequential read buffer capacity (`16 MiB`) during $k$-way external merge.
pub const MAX_MERGE_RUN_BUF_BYTES: usize = 16 * 1024 * 1024;

/// Computes the dynamically scaled per-run `BufReader` capacity (`INV-SEC4-MERGE-SCALING`):
/// `(TOTAL_MERGE_BUF_BUDGET_BYTES / num_open_runs.max(1)).clamp(MIN_MERGE_RUN_BUF_BYTES, MAX_MERGE_RUN_BUF_BYTES)`.
#[inline]
#[must_use]
pub const fn compute_merge_run_buf_capacity(num_open_runs: usize) -> usize {
    let denom = if num_open_runs == 0 { 1 } else { num_open_runs };
    let raw = TOTAL_MERGE_BUF_BUDGET_BYTES / denom;
    if raw < MIN_MERGE_RUN_BUF_BYTES {
        MIN_MERGE_RUN_BUF_BYTES
    } else if raw > MAX_MERGE_RUN_BUF_BYTES {
        MAX_MERGE_RUN_BUF_BYTES
    } else {
        raw
    }
}

/// Canonical $k$-way tournament loser-tree external merge engine.
pub struct ExternalKWayMerger<T>(PhantomData<T>);

impl<T: ExternalRunItem> ExternalKWayMerger<T> {
    /// Streams all sorted `run_files` in ascending `cmp_key` order, invoking `visit(&item)` for each record
    /// using a cache-resident tournament loser tree (`LoserNode`) that keeps `T` items stationary in a flat
    /// slice and performs `ceil(log2(k))` register comparisons per record.
    pub fn merge_runs<F>(run_files: Vec<File>, buf_cap: usize, mut visit: F) -> anyhow::Result<()>
    where
        F: FnMut(&T) -> anyhow::Result<()>,
    {
        let mut readers: Vec<OwnedSpoolReader> = Vec::with_capacity(run_files.len());
        let mut items: Vec<T> = Vec::with_capacity(run_files.len());

        for file in run_files {
            let mut reader = OwnedSpoolReader::with_capacity(buf_cap, file);
            if let Some(item) = T::read_from_buf(&mut reader)? {
                items.push(item);
                readers.push(reader);
            }
        }

        if items.is_empty() {
            return Ok(());
        }
        if let [reader] = readers.as_mut_slice()
            && let Some(mut item) = items.pop()
        {
            loop {
                visit(&item)?;
                if !item.read_into_buf(reader)? {
                    break;
                }
            }
            return Ok(());
        }

        let p = items.len().next_power_of_two();
        let mut winners = vec![LoserNode::EXHAUSTED; p * 2];
        let mut tree = vec![LoserNode::EXHAUSTED; p];

        for (i, item) in items.iter().enumerate() {
            let (key_hi, key_lo) = item.loser_keys();
            #[expect(
                clippy::cast_possible_truncation,
                reason = "Active external merge runs are bounded by max_open_runs_per_kind (<= u16::MAX < u32::MAX)"
            )]
            let run_idx = i as u32;
            winners[p + i] = LoserNode {
                key_hi,
                key_lo,
                run_idx,
            };
        }

        for idx in (1..p).rev() {
            let left = winners[2 * idx];
            let right = winners[2 * idx + 1];
            if loser_gt(left, right, &items) {
                tree[idx] = left;
                winners[idx] = right;
            } else {
                tree[idx] = right;
                winners[idx] = left;
            }
        }

        let mut cur = winners[1];
        while cur.run_idx != u32::MAX {
            let win_idx = cur.run_idx as usize;
            visit(&items[win_idx])?;
            if items[win_idx].read_into_buf(&mut readers[win_idx])? {
                let (key_hi, key_lo) = items[win_idx].loser_keys();
                cur.key_hi = key_hi;
                cur.key_lo = key_lo;
            } else {
                cur = LoserNode::EXHAUSTED;
            }
            let mut idx = usize::midpoint(p, win_idx);
            while idx > 0 {
                if loser_gt(cur, tree[idx], &items) {
                    core::mem::swap(&mut cur, &mut tree[idx]);
                }
                idx >>= 1;
            }
        }
        Ok(())
    }

    /// Compacts `runs` in-place into a single merged run file in `dir`, optionally coalescing
    /// adjacent items via `coalesce(&mut pending, next)` (returning `true` when `next` was absorbed
    /// into `pending`).
    pub fn compact_runs_in_place<C>(
        runs: &mut Vec<File>,
        dir: &Path,
        mut coalesce: C,
    ) -> anyhow::Result<()>
    where
        C: FnMut(&mut T, &T) -> bool,
    {
        if runs.len() <= 1 {
            return Ok(());
        }
        let mut merged_file = BufTempFile::create(dir)?;
        let run_files = std::mem::take(runs);
        let buf_cap = compute_merge_run_buf_capacity(run_files.len());
        let mut pending: Option<T> = None;

        Self::merge_runs(run_files, buf_cap, |item| {
            if let Some(cur) = &mut pending {
                if !coalesce(cur, item) {
                    cur.write_to(&mut merged_file.writer)?;
                    cur.clone_from(item);
                }
            } else {
                pending = Some(item.clone());
            }
            Ok(())
        })?;

        if let Some(last) = pending {
            last.write_to(&mut merged_file.writer)?;
        }
        runs.push(merged_file.into_file()?);
        Ok(())
    }
}

#[inline]
fn load_be_u128_prefix(bytes: &[u8]) -> u128 {
    if let Some(first_16) = bytes.first_chunk::<16>() {
        return u128::from_be_bytes(*first_16);
    }
    let len = bytes.len();
    if len >= 8 {
        let hi = u64::from_be_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]);
        let lo = if len > 8 {
            let tail = u64::from_be_bytes([
                bytes[len - 8],
                bytes[len - 7],
                bytes[len - 6],
                bytes[len - 5],
                bytes[len - 4],
                bytes[len - 3],
                bytes[len - 2],
                bytes[len - 1],
            ]);
            tail << ((16 - len) * 8)
        } else {
            0
        };
        (u128::from(hi) << 64) | u128::from(lo)
    } else if len >= 4 {
        let hi = u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        let lo = if len > 4 {
            let tail = u32::from_be_bytes([
                bytes[len - 4],
                bytes[len - 3],
                bytes[len - 2],
                bytes[len - 1],
            ]);
            tail << ((8 - len) * 8)
        } else {
            0
        };
        (u128::from(hi) << 96) | (u128::from(lo) << 64)
    } else {
        let mut w = 0u128;
        for (i, &b) in bytes.iter().enumerate() {
            w |= u128::from(b) << (120 - i * 8);
        }
        w
    }
}

#[inline]
fn compute_acc_loser_keys(acc: &[u8]) -> (u128, u64) {
    if let Some(first_24) = acc.first_chunk::<24>() {
        let hi = u128::from_be_bytes([
            first_24[0],
            first_24[1],
            first_24[2],
            first_24[3],
            first_24[4],
            first_24[5],
            first_24[6],
            first_24[7],
            first_24[8],
            first_24[9],
            first_24[10],
            first_24[11],
            first_24[12],
            first_24[13],
            first_24[14],
            first_24[15],
        ]);
        let lo = u64::from_be_bytes([
            first_24[16],
            first_24[17],
            first_24[18],
            first_24[19],
            first_24[20],
            first_24[21],
            first_24[22],
            first_24[23],
        ]);
        return (hi, lo);
    }
    if let Some(first_16) = acc.first_chunk::<16>() {
        let hi = u128::from_be_bytes(*first_16);
        let mut lo_buf = [0u8; 8];
        let rem = &acc[16..];
        lo_buf[..rem.len()].copy_from_slice(rem);
        return (hi, u64::from_be_bytes(lo_buf));
    }
    (load_be_u128_prefix(acc), 0)
}

/// External sort run record for `(accession_bytes, seq_id)`.
#[derive(Debug, PartialEq, Eq)]
pub struct AccRunRecord {
    pub acc: Vec<u8>,
    pub seq_id: u32,
}

impl Clone for AccRunRecord {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            acc: self.acc.clone(),
            seq_id: self.seq_id,
        }
    }

    #[inline]
    fn clone_from(&mut self, source: &Self) {
        self.acc.clone_from(&source.acc);
        self.seq_id = source.seq_id;
    }
}

impl ExternalRunItem for AccRunRecord {
    fn read_from<R: Read>(reader: &mut R) -> std::io::Result<Option<Self>> {
        let mut rec = Self {
            acc: Vec::new(),
            seq_id: 0,
        };
        if rec.read_into(reader)? {
            Ok(Some(rec))
        } else {
            Ok(None)
        }
    }

    #[inline]
    fn read_into<R: Read>(&mut self, reader: &mut R) -> std::io::Result<bool> {
        let mut header = [0u8; 6];
        match reader.read_exact(&mut header) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(false),
            Err(e) => return Err(e),
        }
        let acc_len = u16::from_le_bytes([header[0], header[1]]) as usize;
        self.seq_id = u32::from_le_bytes([header[2], header[3], header[4], header[5]]);
        self.acc.resize(acc_len, 0);
        reader.read_exact(&mut self.acc)?;
        Ok(true)
    }

    #[inline]
    fn read_from_buf<B: BufRead>(reader: &mut B) -> std::io::Result<Option<Self>> {
        let mut rec = Self {
            acc: Vec::new(),
            seq_id: 0,
        };
        if rec.read_into_buf(reader)? {
            Ok(Some(rec))
        } else {
            Ok(None)
        }
    }

    #[inline]
    fn read_into_buf<B: BufRead>(&mut self, reader: &mut B) -> std::io::Result<bool> {
        let buf = reader.fill_buf()?;
        if buf.is_empty() {
            return Ok(false);
        }
        if buf.len() >= 6 {
            let acc_len = u16::from_le_bytes([buf[0], buf[1]]) as usize;
            let total = 6 + acc_len;
            if buf.len() >= total {
                self.seq_id = u32::from_le_bytes([buf[2], buf[3], buf[4], buf[5]]);
                self.acc.clear();
                self.acc.extend_from_slice(&buf[6..total]);
                reader.consume(total);
                return Ok(true);
            }
        }
        self.read_into(reader)
    }

    fn write_to<W: Write>(&self, writer: &mut W) -> std::io::Result<()> {
        let len_u16 = u16::try_from(self.acc.len()).map_err(std::io::Error::other)?;
        if self.acc.len() <= 58 {
            let mut stack_buf = [0u8; 64];
            stack_buf[0..2].copy_from_slice(&len_u16.to_le_bytes());
            stack_buf[2..6].copy_from_slice(&self.seq_id.to_le_bytes());
            let total = 6 + self.acc.len();
            stack_buf[6..total].copy_from_slice(&self.acc);
            writer.write_all(&stack_buf[..total])
        } else {
            let mut header = [0u8; 6];
            header[0..2].copy_from_slice(&len_u16.to_le_bytes());
            header[2..6].copy_from_slice(&self.seq_id.to_le_bytes());
            writer.write_all(&header)?;
            writer.write_all(&self.acc)
        }
    }

    #[inline]
    fn loser_keys(&self) -> (u128, u64) {
        compute_acc_loser_keys(&self.acc)
    }

    #[inline]
    fn cmp_key(&self, other: &Self) -> std::cmp::Ordering {
        let ord =
            if self.acc.len() >= 24 && other.acc.len() >= 24 && self.acc[..24] == other.acc[..24] {
                self.acc[24..].cmp(&other.acc[24..])
            } else {
                self.acc.cmp(&other.acc)
            };
        ord.then_with(|| self.seq_id.cmp(&other.seq_id))
    }
}

/// 8-byte `#[repr(C)]` `bytemuck::Pod` `(tax_id, seq_id)` pair for external sort runs.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, bytemuck::Pod, bytemuck::Zeroable)]
pub struct TaxSeqPair {
    pub tax_id: u32,
    pub seq_id: u32,
}

impl ExternalRunItem for TaxSeqPair {
    fn read_from<R: Read>(reader: &mut R) -> std::io::Result<Option<Self>> {
        let mut pair = Self {
            tax_id: 0,
            seq_id: 0,
        };
        match reader.read_exact(bytemuck::bytes_of_mut(&mut pair)) {
            Ok(()) => Ok(Some(pair)),
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => Ok(None),
            Err(e) => Err(e),
        }
    }

    #[inline]
    fn read_from_buf<B: BufRead>(reader: &mut B) -> std::io::Result<Option<Self>> {
        let mut pair = Self {
            tax_id: 0,
            seq_id: 0,
        };
        if read_pod_into_buf(&mut pair, reader)? {
            Ok(Some(pair))
        } else {
            Ok(None)
        }
    }

    #[inline]
    fn read_into_buf<B: BufRead>(&mut self, reader: &mut B) -> std::io::Result<bool> {
        read_pod_into_buf(self, reader)
    }

    fn write_to<W: Write>(&self, writer: &mut W) -> std::io::Result<()> {
        writer.write_all(bytemuck::bytes_of(self))
    }

    #[inline]
    fn loser_keys(&self) -> (u128, u64) {
        ((u128::from(self.tax_id) << 32) | u128::from(self.seq_id), 0)
    }

    #[inline]
    fn cmp_key(&self, other: &Self) -> std::cmp::Ordering {
        self.cmp(other)
    }
}

/// 12-byte `#[repr(C)]` `bytemuck::Pod` half-open `SeqId` interval `[start..end)` tagged with `family_id`.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, bytemuck::Pod, bytemuck::Zeroable)]
pub struct FamilySeqInterval {
    pub family_id: u32,
    pub start: u32,
    pub end: u32,
}

impl ExternalRunItem for FamilySeqInterval {
    fn read_from<R: Read>(reader: &mut R) -> std::io::Result<Option<Self>> {
        let mut item = Self {
            family_id: 0,
            start: 0,
            end: 0,
        };
        match reader.read_exact(bytemuck::bytes_of_mut(&mut item)) {
            Ok(()) => Ok(Some(item)),
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => Ok(None),
            Err(e) => Err(e),
        }
    }

    #[inline]
    fn read_from_buf<B: BufRead>(reader: &mut B) -> std::io::Result<Option<Self>> {
        let mut item = Self {
            family_id: 0,
            start: 0,
            end: 0,
        };
        if read_pod_into_buf(&mut item, reader)? {
            Ok(Some(item))
        } else {
            Ok(None)
        }
    }

    #[inline]
    fn read_into_buf<B: BufRead>(&mut self, reader: &mut B) -> std::io::Result<bool> {
        read_pod_into_buf(self, reader)
    }

    fn write_to<W: Write>(&self, writer: &mut W) -> std::io::Result<()> {
        writer.write_all(bytemuck::bytes_of(self))
    }

    #[inline]
    fn loser_keys(&self) -> (u128, u64) {
        (
            (u128::from(self.family_id) << 64)
                | (u128::from(self.start) << 32)
                | u128::from(self.end),
            0,
        )
    }

    #[inline]
    fn cmp_key(&self, other: &Self) -> std::cmp::Ordering {
        self.cmp(other)
    }
}

/// 24-byte `#[repr(C)]` `bytemuck::Pod` half-open `SeqId` interval `[start..end)` tagged with
/// a 16-byte NUL-padded uppercase ASCII `gene_bytes` key (`INV-P3-GENE-PE-INDEX`).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GeneSeqInterval {
    pub gene_bytes: [u8; 16],
    pub start: u32,
    pub end: u32,
}

impl Ord for GeneSeqInterval {
    #[inline]
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        u128::from_be_bytes(self.gene_bytes)
            .cmp(&u128::from_be_bytes(other.gene_bytes))
            .then_with(|| self.start.cmp(&other.start))
            .then_with(|| self.end.cmp(&other.end))
    }
}

impl PartialOrd for GeneSeqInterval {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

thread_local! {
    static TLS_GENE_SORT_SCRATCH: std::cell::RefCell<Vec<GeneSeqInterval>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

fn sort_gene_sub_bucket_into_dst(
    sub: &[GeneSeqInterval],
    dst: &mut [GeneSeqInterval],
    sub_diff: u128,
) {
    let next_pos = (sub_diff.leading_zeros() / 8) as usize;
    let mut counts = [0u32; 256];
    let mut min_b = 255usize;
    let mut max_b = 0usize;
    for item in sub {
        let b = usize::from(item.gene_bytes[next_pos]);
        counts[b] += 1;
        min_b = min_b.min(b);
        max_b = max_b.max(b);
    }
    let mut bucket_starts = [0u32; 256];
    let mut running = 0u32;
    for b in min_b..=max_b {
        bucket_starts[b] = running;
        running += counts[b];
        counts[b] = bucket_starts[b];
    }
    for &item in sub {
        let b = usize::from(item.gene_bytes[next_pos]);
        let out_idx = counts[b] as usize;
        dst[out_idx] = item;
        counts[b] += 1;
    }
    for b in min_b..=max_b {
        let s = bucket_starts[b] as usize;
        let e = counts[b] as usize;
        if e - s <= 1 {
            continue;
        }
        let leaf = &mut dst[s..e];
        let mut prev_k = u128::from_be_bytes(leaf[0].gene_bytes);
        for item in &leaf[1..] {
            let k = u128::from_be_bytes(item.gene_bytes);
            if k < prev_k {
                leaf.sort_unstable();
                break;
            }
            prev_k = k;
        }
    }
}

impl GeneSeqInterval {
    #[inline]
    #[must_use]
    pub fn gene_str(&self) -> &str {
        let len = self
            .gene_bytes
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(self.gene_bytes.len());
        core::str::from_utf8(&self.gene_bytes[..len]).unwrap_or("")
    }

    /// Two-level MSB bucket partition over `gene_bytes[0..16]` for arrival buffers,
    /// reusing thread-local scratch memory with zero per-flush heap allocations.
    pub fn sort_arrival_buffer(slice: &mut [Self]) {
        let n = slice.len();
        if n <= 64 {
            slice.sort_unstable();
            return;
        }
        let first_key = u128::from_be_bytes(slice[0].gene_bytes);
        let mut prev_key = first_key;
        let mut prev_start = slice[0].start;
        let mut prev_end = slice[0].end;
        let mut diff_bits = 0u128;
        let mut already_sorted = true;
        let mut monotonic_starts = true;

        for item in &slice[1..] {
            let key = u128::from_be_bytes(item.gene_bytes);
            let mono = (item.start, item.end) >= (prev_start, prev_end);
            monotonic_starts &= mono;
            already_sorted &= key > prev_key || (key == prev_key && mono);
            diff_bits |= key ^ first_key;
            prev_key = key;
            prev_start = item.start;
            prev_end = item.end;
        }
        if already_sorted {
            return;
        }
        if !monotonic_starts || n > 16_384 || diff_bits == 0 {
            slice.sort_unstable();
            return;
        }

        let first_diff_pos = (diff_bits.leading_zeros() / 8) as usize;
        let mut counts = [0u32; 256];
        let mut min_b = 255usize;
        let mut max_b = 0usize;
        for item in slice.iter() {
            let b = usize::from(item.gene_bytes[first_diff_pos]);
            counts[b] += 1;
            min_b = min_b.min(b);
            max_b = max_b.max(b);
        }
        let mut bucket_starts = [0u32; 256];
        let mut running = 0u32;
        for b in min_b..=max_b {
            bucket_starts[b] = running;
            running += counts[b];
            counts[b] = bucket_starts[b];
        }

        let used_tls = TLS_GENE_SORT_SCRATCH.with(|cell| {
            let Ok(mut tmp) = cell.try_borrow_mut() else {
                return false;
            };
            if tmp.len() < n {
                tmp.resize(n, slice[0]);
            }
            let tmp_slice = &mut tmp[..n];
            for &item in slice.iter() {
                let b = usize::from(item.gene_bytes[first_diff_pos]);
                let out_idx = counts[b] as usize;
                tmp_slice[out_idx] = item;
                counts[b] += 1;
            }
            for b in min_b..=max_b {
                let start = bucket_starts[b] as usize;
                let end = counts[b] as usize;
                if start == end {
                    continue;
                }
                if end - start == 1 {
                    slice[start] = tmp_slice[start];
                    continue;
                }
                let sub = &tmp_slice[start..end];
                let first_k = u128::from_be_bytes(sub[0].gene_bytes);
                let mut prev_k = first_k;
                let mut sub_diff = 0u128;
                let mut sub_sorted = true;
                for item in &sub[1..] {
                    let k = u128::from_be_bytes(item.gene_bytes);
                    sub_sorted &= k >= prev_k;
                    sub_diff |= k ^ first_k;
                    prev_k = k;
                }
                if sub_sorted {
                    slice[start..end].copy_from_slice(sub);
                } else {
                    sort_gene_sub_bucket_into_dst(sub, &mut slice[start..end], sub_diff);
                }
            }
            if tmp.capacity() > 16_384 {
                tmp.shrink_to(16_384);
            }
            true
        });
        if !used_tls {
            slice.sort_unstable();
        }
    }
}

impl ExternalRunItem for GeneSeqInterval {
    fn read_from<R: Read>(reader: &mut R) -> std::io::Result<Option<Self>> {
        let mut item = Self {
            gene_bytes: [0u8; 16],
            start: 0,
            end: 0,
        };
        match reader.read_exact(bytemuck::bytes_of_mut(&mut item)) {
            Ok(()) => Ok(Some(item)),
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => Ok(None),
            Err(e) => Err(e),
        }
    }

    #[inline]
    fn read_from_buf<B: BufRead>(reader: &mut B) -> std::io::Result<Option<Self>> {
        let mut item = Self {
            gene_bytes: [0u8; 16],
            start: 0,
            end: 0,
        };
        if read_pod_into_buf(&mut item, reader)? {
            Ok(Some(item))
        } else {
            Ok(None)
        }
    }

    #[inline]
    fn read_into_buf<B: BufRead>(&mut self, reader: &mut B) -> std::io::Result<bool> {
        read_pod_into_buf(self, reader)
    }

    fn write_to<W: Write>(&self, writer: &mut W) -> std::io::Result<()> {
        writer.write_all(bytemuck::bytes_of(self))
    }

    #[inline]
    fn loser_keys(&self) -> (u128, u64) {
        (
            u128::from_be_bytes(self.gene_bytes),
            (u64::from(self.start) << 32) | u64::from(self.end),
        )
    }

    #[inline]
    fn cmp_key(&self, other: &Self) -> std::cmp::Ordering {
        self.cmp(other)
    }
}

/// 16-bit 2-byte big-endian radix prefix bucket key (`(b0 << 8) | b1`).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct RadixBucket16(pub u16);

impl RadixBucket16 {
    #[inline]
    #[must_use]
    pub const fn from_slice(bytes: &[u8]) -> Self {
        let b0 = if bytes.is_empty() { 0 } else { bytes[0] as u16 };
        let b1 = if bytes.len() > 1 { bytes[1] as u16 } else { 0 };
        Self((b0 << 8) | b1)
    }

    #[inline]
    #[must_use]
    pub const fn from_slice_at(bytes: &[u8], depth: usize) -> Self {
        let b0 = if depth < bytes.len() {
            bytes[depth] as u16
        } else {
            0
        };
        let b1 = if depth + 1 < bytes.len() {
            bytes[depth + 1] as u16
        } else {
            0
        };
        Self((b0 << 8) | b1)
    }

    #[inline]
    #[must_use]
    pub const fn as_usize(self) -> usize {
        self.0 as usize
    }
}

/// Computes the corpus-wide longest common byte prefix length shared by all `num_seqs` accessions
/// in `arena`, terminating in $O(1)$ amortized comparisons when prefixes diverge at byte `0`.
#[inline]
fn compute_corpus_lcp_depth(arena: &[u8], offsets: &[u32], num_seqs: u32) -> usize {
    if num_seqs <= 1 {
        return 0;
    }
    let first = acc_slice_at(arena, offsets, 0);
    let mut lcp = first.len();
    if lcp == 0 {
        return 0;
    }
    for idx in 1..num_seqs {
        let cur = acc_slice_at(arena, offsets, idx);
        let max_k = lcp.min(cur.len());
        let mut k = 0usize;
        while k + 8 <= max_k {
            let w1 = u64::from_be_bytes(first[k..k + 8].try_into().unwrap_or([0; 8]));
            let w2 = u64::from_be_bytes(cur[k..k + 8].try_into().unwrap_or([0; 8]));
            if w1 != w2 {
                k += ((w1 ^ w2).leading_zeros() / 8) as usize;
                lcp = k;
                if lcp == 0 {
                    return 0;
                }
                break;
            }
            k += 8;
        }
        if k + 8 > max_k {
            while k < max_k && first[k] == cur[k] {
                k += 1;
            }
            lcp = k;
            if lcp == 0 {
                return 0;
            }
        }
    }
    lcp
}

#[inline]
fn load_be_u64_at(bytes: &[u8], depth: usize) -> u64 {
    if depth >= bytes.len() {
        return 0;
    }
    let rem = &bytes[depth..];
    if rem.len() >= 8 {
        u64::from_be_bytes([
            rem[0], rem[1], rem[2], rem[3], rem[4], rem[5], rem[6], rem[7],
        ])
    } else {
        let mut buf = [0u8; 8];
        buf[..rem.len()].copy_from_slice(rem);
        u64::from_be_bytes(buf)
    }
}

#[inline]
pub(crate) fn acc_slice_at<'a>(arena: &'a [u8], offsets: &[u32], idx: u32) -> &'a [u8] {
    let i = idx as usize;
    &arena[offsets[i] as usize..offsets[i + 1] as usize]
}

fn insertion_sort_accession_bucket(
    bucket: &mut [u32],
    arena: &[u8],
    offsets: &[u32],
    depth: usize,
) {
    for i in 1..bucket.len() {
        let cur = bucket[i];
        let cur_b = acc_slice_at(arena, offsets, cur);
        let cur_tail = if depth < cur_b.len() {
            &cur_b[depth..]
        } else {
            &[]
        };
        let mut j = i;
        while j > 0 {
            let prev = bucket[j - 1];
            let prev_b = acc_slice_at(arena, offsets, prev);
            let prev_tail = if depth < prev_b.len() {
                &prev_b[depth..]
            } else {
                &[]
            };
            let cmp = prev_tail
                .cmp(cur_tail)
                .then_with(|| prev_b.len().cmp(&cur_b.len()))
                .then_with(|| prev.cmp(&cur));
            if cmp != std::cmp::Ordering::Greater {
                break;
            }
            bucket[j] = prev;
            j -= 1;
        }
        bucket[j] = cur;
    }
}

#[inline]
fn sort_terminal_equal_prefix_slice(eq_part: &mut [u32], arena: &[u8], offsets: &[u32]) {
    if eq_part.len() >= PAR_MULTIKEY_THRESHOLD {
        eq_part.par_sort_unstable_by(|&a, &b| {
            let sa = acc_slice_at(arena, offsets, a);
            let sb = acc_slice_at(arena, offsets, b);
            sa.cmp(sb).then_with(|| a.cmp(&b))
        });
    } else {
        eq_part.sort_unstable_by(|&a, &b| {
            let sa = acc_slice_at(arena, offsets, a);
            let sb = acc_slice_at(arena, offsets, b);
            sa.cmp(sb).then_with(|| a.cmp(&b))
        });
    }
}

#[inline]
fn sort_equal_accession_tie_slice(eq_part: &mut [u32]) {
    if eq_part.len() >= PAR_MULTIKEY_THRESHOLD {
        eq_part.par_sort_unstable();
    } else {
        eq_part.sort_unstable();
    }
}

thread_local! {
    static TLS_MULTIKEY_PAIRS: std::cell::RefCell<Vec<(u64, u32)>> = const { std::cell::RefCell::new(Vec::new()) };
}

fn sort_bucket_inline_keys(
    bucket: &mut [u32],
    arena: &[u8],
    offsets: &[u32],
    depth: usize,
) -> Option<u64> {
    let n = bucket.len();
    let mut single_equal_word: Option<u64> = None;
    let mut non_singleton_runs: Vec<(usize, usize, u64)> = Vec::new();
    TLS_MULTIKEY_PAIRS.with(|cell| {
        if let Ok(mut pairs) = cell.try_borrow_mut() {
            pairs.clear();
            pairs.reserve(n);
            for &idx in bucket.iter() {
                let w = load_be_u64_at(acc_slice_at(arena, offsets, idx), depth);
                pairs.push((w, idx));
            }
            pairs.sort_unstable_by_key(|&(w, _)| w);
            for (slot, &(_, idx)) in bucket.iter_mut().zip(pairs.iter()) {
                *slot = idx;
            }
            if pairs[0].0 == pairs[n - 1].0 {
                single_equal_word = Some(pairs[0].0);
            } else {
                let mut run_start = 0usize;
                let mut cur_word = pairs[0].0;
                for (i, &(w, _)) in pairs.iter().enumerate().skip(1) {
                    if w != cur_word {
                        if i - run_start > 1 {
                            non_singleton_runs.push((run_start, i, cur_word));
                        }
                        run_start = i;
                        cur_word = w;
                    }
                }
                if n - run_start > 1 {
                    non_singleton_runs.push((run_start, n, cur_word));
                }
            }
            if pairs.capacity() > 65_536 {
                pairs.shrink_to(65_536);
            }
        }
    });
    if single_equal_word.is_some() {
        return single_equal_word;
    }
    for (run_start, run_end, cur_word) in non_singleton_runs {
        let sub = &mut bucket[run_start..run_end];
        if cur_word.trailing_zeros() >= 8 {
            sort_equal_accession_tie_slice(sub);
        } else {
            sort_accession_bucket_multikey(sub, arena, offsets, depth + 8);
        }
    }
    None
}

fn sort_accession_bucket_multikey(
    mut bucket: &mut [u32],
    arena: &[u8],
    offsets: &[u32],
    mut depth: usize,
) {
    while bucket.len() > MULTIKEY_INSERTION_THRESHOLD {
        let n = bucket.len();
        if n < PAR_MULTIKEY_THRESHOLD {
            if let Some(w) = sort_bucket_inline_keys(bucket, arena, offsets, depth) {
                if w.trailing_zeros() >= 8 {
                    sort_terminal_equal_prefix_slice(bucket, arena, offsets);
                    return;
                }
                depth += 8;
                continue;
            }
            return;
        }

        let mid = n >> 1;
        let k0 = load_be_u64_at(acc_slice_at(arena, offsets, bucket[0]), depth);
        let km = load_be_u64_at(acc_slice_at(arena, offsets, bucket[mid]), depth);
        let kn = load_be_u64_at(acc_slice_at(arena, offsets, bucket[n - 1]), depth);
        let pivot_idx = if (k0 <= km && km <= kn) || (kn <= km && km <= k0) {
            mid
        } else if (km <= k0 && k0 <= kn) || (kn <= k0 && k0 <= km) {
            0
        } else {
            n - 1
        };
        bucket.swap(0, pivot_idx);
        let pivot_word = load_be_u64_at(acc_slice_at(arena, offsets, bucket[0]), depth);

        let mut lt = 0usize;
        let mut i = 1usize;
        let mut gt = n;
        while i < gt {
            let w = load_be_u64_at(acc_slice_at(arena, offsets, bucket[i]), depth);
            match w.cmp(&pivot_word) {
                std::cmp::Ordering::Less => {
                    bucket.swap(lt, i);
                    lt += 1;
                    i += 1;
                }
                std::cmp::Ordering::Greater => {
                    gt -= 1;
                    bucket.swap(i, gt);
                }
                std::cmp::Ordering::Equal => {
                    i += 1;
                }
            }
        }

        let (left, rest) = bucket.split_at_mut(lt);
        let (eq_part, right) = rest.split_at_mut(gt - lt);

        if n >= PAR_MULTIKEY_THRESHOLD && (!left.is_empty() || !right.is_empty()) {
            rayon::join(
                || {
                    if left.len() > 1 {
                        sort_accession_bucket_multikey(left, arena, offsets, depth);
                    }
                },
                || {
                    rayon::join(
                        || {
                            if eq_part.len() > 1 {
                                if pivot_word.trailing_zeros() >= 8 {
                                    sort_terminal_equal_prefix_slice(eq_part, arena, offsets);
                                } else {
                                    sort_accession_bucket_multikey(
                                        eq_part,
                                        arena,
                                        offsets,
                                        depth + 8,
                                    );
                                }
                            }
                        },
                        || {
                            if right.len() > 1 {
                                sort_accession_bucket_multikey(right, arena, offsets, depth);
                            }
                        },
                    );
                },
            );
            return;
        }

        if left.len() > 1 {
            sort_accession_bucket_multikey(left, arena, offsets, depth);
        }
        if right.len() > 1 {
            sort_accession_bucket_multikey(right, arena, offsets, depth);
        }

        if eq_part.len() <= 1 {
            return;
        }
        if pivot_word.trailing_zeros() >= 8 {
            sort_terminal_equal_prefix_slice(eq_part, arena, offsets);
            return;
        }
        bucket = eq_part;
        depth += 8;
    }

    if bucket.len() > 1 {
        insertion_sort_accession_bucket(bucket, arena, offsets, depth);
    }
}

/// Stack-allocated 256-bucket (1-byte) radix sort for small accession batches (`n <= 4,096`),
/// avoiding `3 x 256 KiB` heap allocations and `196,608` bucket loop iterations per run flush.
fn sort_accessions_radix_8bit_small(
    arena: &[u8],
    offsets: &[u32],
    num_seqs: u32,
    lcp_depth: usize,
) -> Vec<u32> {
    let n = num_seqs as usize;
    let mut counts = [0u32; 256];
    for idx in 0..num_seqs {
        let s = acc_slice_at(arena, offsets, idx);
        let b = if lcp_depth < s.len() {
            s[lcp_depth] as usize
        } else {
            0
        };
        counts[b] += 1;
    }

    let mut bucket_starts = [0u32; 257];
    let mut sum = 0u32;
    for i in 0..256 {
        bucket_starts[i] = sum;
        sum += counts[i];
    }
    bucket_starts[256] = sum;

    let mut write_cursors = [0u32; 256];
    write_cursors.copy_from_slice(&bucket_starts[..256]);
    let mut order = vec![0u32; n];
    for idx in 0..num_seqs {
        let s = acc_slice_at(arena, offsets, idx);
        let b = if lcp_depth < s.len() {
            s[lcp_depth] as usize
        } else {
            0
        };
        let pos = write_cursors[b] as usize;
        order[pos] = idx;
        write_cursors[b] += 1;
    }

    let next_depth = lcp_depth + 1;
    for b_idx in 0..256 {
        let start = bucket_starts[b_idx] as usize;
        let end = bucket_starts[b_idx + 1] as usize;
        if end - start <= 1 {
            continue;
        }
        let b_slice = &mut order[start..end];
        if b_idx == 0 {
            sort_terminal_equal_prefix_slice(b_slice, arena, offsets);
        } else {
            sort_accession_bucket_multikey(b_slice, arena, offsets, next_depth);
        }
    }
    order
}

/// Partitions `num_seqs` accession strings into 65,536 2-byte radix buckets in a single $O(N)$ pass
/// starting at the corpus longest common prefix (`lcp_depth`), then sorts all non-empty buckets
/// in parallel via inline-key 64-bit word multi-key sorting.
#[must_use]
pub fn sort_accessions_radix_multikey(arena: &[u8], offsets: &[u32], num_seqs: u32) -> Vec<u32> {
    let n = num_seqs as usize;
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![0];
    }

    let lcp_depth = compute_corpus_lcp_depth(arena, offsets, num_seqs);
    if n <= PAR_MULTIKEY_THRESHOLD {
        return sort_accessions_radix_8bit_small(arena, offsets, num_seqs, lcp_depth);
    }

    let mut counts = vec![0u32; 65_536];
    for idx in 0..num_seqs {
        let b = RadixBucket16::from_slice_at(acc_slice_at(arena, offsets, idx), lcp_depth);
        counts[b.as_usize()] += 1;
    }

    let mut bucket_starts = vec![0u32; 65_537];
    let mut sum = 0u32;
    for i in 0..65_536 {
        bucket_starts[i] = sum;
        sum += counts[i];
    }
    bucket_starts[65_536] = sum;

    let mut write_cursors = bucket_starts[..65_536].to_vec();
    let mut order = vec![0u32; n];
    for idx in 0..num_seqs {
        let b =
            RadixBucket16::from_slice_at(acc_slice_at(arena, offsets, idx), lcp_depth).as_usize();
        let pos = write_cursors[b] as usize;
        order[pos] = idx;
        write_cursors[b] += 1;
    }
    drop(write_cursors);
    drop(counts);

    let mut non_empty_slices: Vec<(u16, &mut [u32])> = Vec::with_capacity(4096);
    let mut rem_slice: &mut [u32] = &mut order[..];
    let mut consumed = 0usize;
    for b_idx in 0..65_536 {
        let start = bucket_starts[b_idx] as usize;
        let end = bucket_starts[b_idx + 1] as usize;
        let len = end - start;
        if len == 0 {
            continue;
        }
        let skip = start - consumed;
        if skip > 0 {
            let (_, after_skip) = rem_slice.split_at_mut(skip);
            rem_slice = after_skip;
        }
        let (b_slice, after_b) = rem_slice.split_at_mut(len);
        rem_slice = after_b;
        consumed = end;
        if len > 1 {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "radix bucket index b_idx is in 0..65536 (16-bit prefix)"
            )]
            let b_u16 = b_idx as u16;
            non_empty_slices.push((b_u16, b_slice));
        }
    }

    let next_depth = lcp_depth + 2;
    non_empty_slices
        .into_par_iter()
        .for_each(|(b_u16, b_slice)| {
            if b_u16.trailing_zeros() >= 8 {
                if b_slice.len() >= PAR_MULTIKEY_THRESHOLD {
                    b_slice.par_sort_unstable_by(|&a, &b| {
                        let sa = acc_slice_at(arena, offsets, a);
                        let sb = acc_slice_at(arena, offsets, b);
                        sa.cmp(sb).then_with(|| a.cmp(&b))
                    });
                } else {
                    b_slice.sort_unstable_by(|&a, &b| {
                        let sa = acc_slice_at(arena, offsets, a);
                        let sb = acc_slice_at(arena, offsets, b);
                        sa.cmp(sb).then_with(|| a.cmp(&b))
                    });
                }
            } else {
                sort_accession_bucket_multikey(b_slice, arena, offsets, next_depth);
            }
        });

    order
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metadata::builder::ExternalRunBudget;

    #[test]
    fn test_compute_merge_run_buf_capacity_scales_and_clamps() {
        assert_eq!(compute_merge_run_buf_capacity(0), MAX_MERGE_RUN_BUF_BYTES);
        assert_eq!(compute_merge_run_buf_capacity(1), MAX_MERGE_RUN_BUF_BYTES);
        assert_eq!(compute_merge_run_buf_capacity(16), MAX_MERGE_RUN_BUF_BYTES);
        assert_eq!(compute_merge_run_buf_capacity(64), 4 * 1024 * 1024);
        assert_eq!(compute_merge_run_buf_capacity(110), 2_440_322);
        assert_eq!(compute_merge_run_buf_capacity(128), 2 * 1024 * 1024);
        assert_eq!(
            compute_merge_run_buf_capacity(2048),
            MIN_MERGE_RUN_BUF_BYTES
        );
    }

    #[test]
    fn test_external_run_budget_scales_past_billion_sequence_corpus_without_compaction() {
        let budget = ExternalRunBudget::DEFAULT;
        assert_eq!(budget.acc_run_seqs.get(), 16_777_216);
        assert_eq!(budget.tax_run_pairs.get(), 16_777_216);
        let envdb_seqs: u64 = 1_301_000_000;
        let runs_needed = envdb_seqs.div_ceil(u64::from(budget.acc_run_seqs.get()));
        assert!(
            runs_needed <= u64::from(budget.max_open_runs_per_kind.get()),
            "1.301B sequences must require <= 128 runs (got {runs_needed})"
        );
    }
}
