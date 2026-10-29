//! Generic External $k$-Way Min-Heap Merger & 16-Bit Radix + 64-Bit Multi-Key Quicksort (`pvault_storage::metadata::merge`).

use crate::spool::{
    BufTempFile, DEFAULT_SPOOL_EVICT_WINDOW_BYTES, punch_or_evict_owned_spool_range,
};
use rayon::prelude::*;
use std::collections::BinaryHeap;
use std::fs::File;
use std::io::{BufReader, Read, Write};
use std::marker::PhantomData;
use std::path::Path;

/// Single-consumer `Read` wrapper over an owned transient `O_TMPFILE` run file that punches holes
/// (`FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE`) across completed `64 MiB` windows as they are consumed.
struct OwnedSpoolReader {
    file: File,
    bytes_read: u64,
    last_punched_offset: u64,
}

impl OwnedSpoolReader {
    #[inline]
    const fn new(file: File) -> Self {
        Self {
            file,
            bytes_read: 0,
            last_punched_offset: 0,
        }
    }
}

impl Read for OwnedSpoolReader {
    #[inline]
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = self.file.read(buf)?;
        if n > 0 {
            self.bytes_read += n as u64;
            let win = DEFAULT_SPOOL_EVICT_WINDOW_BYTES;
            if self.bytes_read.saturating_sub(self.last_punched_offset) >= win {
                let punch_end = (self.bytes_read / win) * win;
                if punch_end > self.last_punched_offset {
                    punch_or_evict_owned_spool_range(
                        &self.file,
                        self.last_punched_offset,
                        punch_end - self.last_punched_offset,
                    );
                    self.last_punched_offset = punch_end;
                }
            }
        }
        Ok(n)
    }
}

const MULTIKEY_INSERTION_THRESHOLD: usize = 24;
const PAR_MULTIKEY_THRESHOLD: usize = 4_096;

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
    /// Writes `self` into `writer`.
    fn write_to<W: Write>(&self, writer: &mut W) -> std::io::Result<()>;
    /// Total ordering key used for ascending min-heap merge.
    fn cmp_key(&self, other: &Self) -> std::cmp::Ordering;
}

struct HeapNode<T> {
    item: T,
    run_idx: usize,
}

impl<T: ExternalRunItem> PartialEq for HeapNode<T> {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == std::cmp::Ordering::Equal
    }
}

impl<T: ExternalRunItem> Eq for HeapNode<T> {}

impl<T: ExternalRunItem> Ord for HeapNode<T> {
    #[inline]
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        // Reverse order for min-heap behavior on `BinaryHeap`
        other
            .item
            .cmp_key(&self.item)
            .then_with(|| other.run_idx.cmp(&self.run_idx))
    }
}

impl<T: ExternalRunItem> PartialOrd for HeapNode<T> {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// Canonical $k$-way min-heap external merge engine.
pub struct ExternalKWayMerger<T>(PhantomData<T>);

impl<T: ExternalRunItem> ExternalKWayMerger<T> {
    /// Streams all sorted `run_files` in ascending `cmp_key` order, invoking `visit(&item)` for each record
    /// while reusing heap node buffers in-place via `BinaryHeap::peek_mut()`.
    pub fn merge_runs<F>(run_files: Vec<File>, buf_cap: usize, mut visit: F) -> anyhow::Result<()>
    where
        F: FnMut(&T) -> anyhow::Result<()>,
    {
        let mut readers: Vec<BufReader<OwnedSpoolReader>> = Vec::with_capacity(run_files.len());
        let mut heap: BinaryHeap<HeapNode<T>> = BinaryHeap::with_capacity(run_files.len());

        for (run_idx, file) in run_files.into_iter().enumerate() {
            let mut reader = BufReader::with_capacity(buf_cap, OwnedSpoolReader::new(file));
            if let Some(item) = T::read_from(&mut reader)? {
                heap.push(HeapNode { item, run_idx });
            }
            readers.push(reader);
        }

        while let Some(mut top) = heap.peek_mut() {
            visit(&top.item)?;
            let r_idx = top.run_idx;
            if !top.item.read_into(&mut readers[r_idx])? {
                std::collections::binary_heap::PeekMut::pop(top);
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
        let mut pending: Option<T> = None;

        Self::merge_runs(run_files, 64 * 1024, |item| {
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
fn compute_acc_sort_prefix(acc: &[u8]) -> u64 {
    let mut b = [0u8; 8];
    let n = acc.len().min(8);
    b[..n].copy_from_slice(&acc[..n]);
    u64::from_be_bytes(b)
}

/// External sort run record for `(accession_bytes, seq_id)` with an inline 8-byte big-endian prefix
/// (`sort_prefix`) for $O(1)$ register comparisons in the min-heap.
#[derive(Debug, PartialEq, Eq)]
pub struct AccRunRecord {
    pub sort_prefix: u64,
    pub acc: Vec<u8>,
    pub seq_id: u32,
}

impl Clone for AccRunRecord {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            sort_prefix: self.sort_prefix,
            acc: self.acc.clone(),
            seq_id: self.seq_id,
        }
    }

    #[inline]
    fn clone_from(&mut self, source: &Self) {
        self.sort_prefix = source.sort_prefix;
        self.acc.clone_from(&source.acc);
        self.seq_id = source.seq_id;
    }
}

impl ExternalRunItem for AccRunRecord {
    fn read_from<R: Read>(reader: &mut R) -> std::io::Result<Option<Self>> {
        let mut rec = Self {
            sort_prefix: 0,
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
        self.sort_prefix = compute_acc_sort_prefix(&self.acc);
        Ok(true)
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
    fn cmp_key(&self, other: &Self) -> std::cmp::Ordering {
        self.sort_prefix
            .cmp(&other.sort_prefix)
            .then_with(|| self.acc.cmp(&other.acc))
            .then_with(|| self.seq_id.cmp(&other.seq_id))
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

    fn write_to<W: Write>(&self, writer: &mut W) -> std::io::Result<()> {
        writer.write_all(bytemuck::bytes_of(self))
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

    fn write_to<W: Write>(&self, writer: &mut W) -> std::io::Result<()> {
        writer.write_all(bytemuck::bytes_of(self))
    }

    #[inline]
    fn cmp_key(&self, other: &Self) -> std::cmp::Ordering {
        self.cmp(other)
    }
}

/// 24-byte `#[repr(C)]` `bytemuck::Pod` half-open `SeqId` interval `[start..end)` tagged with
/// a 16-byte NUL-padded uppercase ASCII `gene_bytes` key (`INV-P3-GENE-PE-INDEX`).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GeneSeqInterval {
    pub gene_bytes: [u8; 16],
    pub start: u32,
    pub end: u32,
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

    fn write_to<W: Write>(&self, writer: &mut W) -> std::io::Result<()> {
        writer.write_all(bytemuck::bytes_of(self))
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
        while k < max_k && first[k] == cur[k] {
            k += 1;
        }
        lcp = k;
        if lcp == 0 {
            return 0;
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
