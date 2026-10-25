//! 4-File `ColabFold` Quartet Domain Types, Compact Indices, and Unified Record Codec
//! (`pvault_ingest::a3m_ingest::quartet_types`).

use super::{
    BorrowedHeaderView, DEFAULT_MAX_DENSE_MEM_ID, DEFAULT_MAX_IN_MEMORY_ARENA_BYTES,
    pack_residues_5bit, packed_5bit_byte_len, unpack_residues_5bit,
};
use core::num::{NonZeroU16, NonZeroU32, NonZeroU64};
use memmap2::{Advice, Mmap};
use pvault_core::types::{Residue, TaxId};
use pvault_storage::spool::BufTempFile;
use std::fs::File;
use std::io::Write;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

/// Resolved file paths for a 4-file `ColabFold` `tsv2exprofiledb` quartet (`<prefix>_h.tsv`, `<prefix>_aln.tsv`, `<prefix>_seq.tsv`).
#[derive(Clone, Debug)]
pub struct ColabFoldTsvQuartet {
    pub header: PathBuf,
    pub aln: PathBuf,
    pub seq: PathBuf,
}

fn find_tsv_variant(dir: &Path, stem: &str, suffix: &str) -> Option<PathBuf> {
    let p1 = dir.join(format!("{stem}{suffix}.tsv"));
    if p1.exists() {
        return Some(p1);
    }
    let p2 = dir.join(format!("{stem}{suffix}.tsv.gz"));
    if p2.exists() {
        return Some(p2);
    }
    None
}

pub(crate) fn resolve_colabfold_tsv_quartet(input: &Path) -> Option<ColabFoldTsvQuartet> {
    let dir = input.parent()?;
    let file_name = input.file_name()?.to_str()?;
    let without_gz = file_name
        .strip_suffix(".gz")
        .or_else(|| file_name.strip_suffix(".GZ"))
        .unwrap_or(file_name);
    let raw_stem = without_gz
        .strip_suffix(".tsv")
        .or_else(|| without_gz.strip_suffix(".TSV"))?;
    let base_stem = raw_stem
        .strip_suffix("_aln")
        .or_else(|| raw_stem.strip_suffix("_seq"))
        .or_else(|| raw_stem.strip_suffix("_h"))
        .unwrap_or(raw_stem);

    let header = find_tsv_variant(dir, base_stem, "_h")?;
    let aln = find_tsv_variant(dir, base_stem, "_aln")?;
    let seq = find_tsv_variant(dir, base_stem, "_seq")?;
    Some(ColabFoldTsvQuartet { header, aln, seq })
}

/// Strongly-typed member sequence identifier in a `ColabFold` 4-file `tsv2exprofiledb` quartet.
#[repr(transparent)]
#[derive(
    Copy,
    Clone,
    Debug,
    Default,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    bytemuck::Pod,
    bytemuck::Zeroable,
)]
pub struct MemberSeqId(pub u32);

/// 16-byte sequence span with a [`NonZeroU16`] length niche (`size_of::<Option<CorpusSeqSpan>>() == 16`).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CorpusSeqSpan {
    pub offset: u64,
    pub len: NonZeroU16,
}

const _: () = {
    assert!(core::mem::size_of::<CorpusSeqSpan>() == 16);
    assert!(core::mem::size_of::<Option<CorpusSeqSpan>>() == 16);
};

/// Resource ceiling configuration for `ColabFoldIndexedCorpus`.
#[derive(Copy, Clone, Debug)]
pub struct QuartetCorpusLimits {
    pub max_in_memory_arena_bytes: usize,
    pub max_dense_mem_id: u32,
}

impl Default for QuartetCorpusLimits {
    fn default() -> Self {
        let fastpath_bytes = pvault_storage::config::PvaultResourceConfig::global()
            .ingest
            .in_memory_fastpath_bytes
            .get()
            .as_usize();
        Self {
            max_in_memory_arena_bytes: fastpath_bytes.max(DEFAULT_MAX_IN_MEMORY_ARENA_BYTES),
            max_dense_mem_id: DEFAULT_MAX_DENSE_MEM_ID,
        }
    }
}

/// 8-byte niche-packed unified record span (`size_of::<Option<PackedRecordSpan>>() == 8`).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PackedRecordSpan(NonZeroU64);

impl PackedRecordSpan {
    pub(crate) const LEN_BITS: u32 = 18;
    pub(crate) const LEN_MASK: u64 = (1u64 << Self::LEN_BITS) - 1;
    const MAX_OFFSET: u64 = (1u64 << 46) - 1;

    #[inline]
    pub fn new(offset: u64, byte_len: usize) -> anyhow::Result<Self> {
        let len_u64 = u64::try_from(byte_len).unwrap_or(u64::MAX);
        if len_u64 == 0 || len_u64 > Self::LEN_MASK {
            anyhow::bail!("Unified spool record length {byte_len} out of 18-bit range");
        }
        if offset > Self::MAX_OFFSET {
            anyhow::bail!("Unified spool record offset {offset} exceeds 46-bit limit");
        }
        let raw = (offset << Self::LEN_BITS) | len_u64;
        NonZeroU64::new(raw)
            .map(Self)
            .ok_or_else(|| anyhow::anyhow!("Unexpected zero in PackedRecordSpan"))
    }

    #[inline]
    #[must_use]
    pub const fn offset(self) -> u64 {
        self.0.get() >> Self::LEN_BITS
    }

    #[inline]
    #[must_use]
    pub const fn byte_len(self) -> usize {
        (self.0.get() & Self::LEN_MASK) as usize
    }

    #[inline]
    #[must_use]
    pub const fn raw_u64(self) -> u64 {
        self.0.get()
    }

    #[inline]
    #[must_use]
    pub fn from_raw_u64(raw: u64) -> Option<Self> {
        let v = NonZeroU64::new(raw)?;
        let span = Self(v);
        if span.byte_len() == 0 {
            None
        } else {
            Some(span)
        }
    }

    #[inline]
    #[must_use]
    pub const fn to_le_bytes(self) -> [u8; 8] {
        self.0.get().to_le_bytes()
    }

    #[inline]
    #[must_use]
    pub fn from_le_bytes(bytes: [u8; 8]) -> Option<Self> {
        Self::from_raw_u64(u64::from_le_bytes(bytes))
    }
}

/// 8-byte niche-packed orphan header span (`size_of::<Option<PackedHeaderSpan>>() == 8`).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PackedHeaderSpan(NonZeroU64);

impl PackedHeaderSpan {
    #[inline]
    pub fn new(offset: u64, byte_len: usize) -> anyhow::Result<Self> {
        PackedRecordSpan::new(offset, byte_len).map(|s| Self(s.0))
    }

    #[inline]
    #[must_use]
    pub const fn offset(self) -> u64 {
        self.0.get() >> PackedRecordSpan::LEN_BITS
    }

    #[inline]
    #[must_use]
    pub const fn byte_len(self) -> usize {
        (self.0.get() & PackedRecordSpan::LEN_MASK) as usize
    }

    #[inline]
    #[must_use]
    pub const fn to_le_bytes(self) -> [u8; 8] {
        self.0.get().to_le_bytes()
    }

    #[inline]
    #[must_use]
    pub fn from_le_bytes(bytes: [u8; 8]) -> Option<Self> {
        PackedRecordSpan::from_le_bytes(bytes).map(|s| Self(s.0))
    }
}

const _: () = {
    assert!(core::mem::size_of::<PackedRecordSpan>() == 8);
    assert!(core::mem::size_of::<Option<PackedRecordSpan>>() == 8);
    assert!(core::mem::size_of::<PackedHeaderSpan>() == 8);
    assert!(core::mem::size_of::<Option<PackedHeaderSpan>>() == 8);
};

pub(crate) fn resolve_writable_spool_dir(preferred: Option<&Path>) -> PathBuf {
    if let Some(dir) = preferred
        && tempfile::tempfile_in(dir).is_ok()
    {
        return dir.to_path_buf();
    }
    if let Ok(cwd) = std::env::current_dir()
        && tempfile::tempfile_in(&cwd).is_ok()
    {
        return cwd;
    }
    std::env::temp_dir()
}

/// Sequential arena writer delegating rolling `64 MiB` `POSIX_FADV_DONTNEED` eviction to [`BufTempFile`].
pub(crate) struct RollingFadviseArenaWriter {
    spool: BufTempFile,
    arena_len: u64,
}

impl RollingFadviseArenaWriter {
    pub(crate) fn create(spool_dir: &Path) -> anyhow::Result<Self> {
        let spool = BufTempFile::create(spool_dir)?;
        Ok(Self {
            spool,
            arena_len: 0,
        })
    }

    #[inline]
    pub(crate) const fn arena_len(&self) -> u64 {
        self.arena_len
    }

    #[inline]
    pub(crate) fn write_all(&mut self, bytes: &[u8]) -> anyhow::Result<()> {
        self.spool.writer.write_all(bytes)?;
        self.arena_len += bytes.len() as u64;
        Ok(())
    }

    pub(crate) fn finish(self) -> anyhow::Result<(File, u64)> {
        let file = self.spool.into_file()?;
        #[cfg(target_os = "linux")]
        {
            let _ = rustix::fs::fadvise(&file, 0, None, rustix::fs::Advice::Random);
        }
        Ok((file, self.arena_len))
    }
}

/// Write-combining sparse index writer for 8-byte fixed-stride records over an anonymous `O_TMPFILE` descriptor.
pub(crate) struct IndexSpoolWriter8B {
    file: File,
    run_start_id: u32,
    run_next_id: u32,
    run_buf: Vec<u8>,
    max_byte_end: u64,
}

impl IndexSpoolWriter8B {
    pub(crate) fn create(spool_dir: &Path) -> anyhow::Result<Self> {
        let file = tempfile::tempfile_in(spool_dir)?;
        Ok(Self {
            file,
            run_start_id: 0,
            run_next_id: 0,
            run_buf: Vec::with_capacity(64 * 1024),
            max_byte_end: 0,
        })
    }

    fn flush_run(&mut self) -> anyhow::Result<()> {
        if self.run_buf.is_empty() {
            return Ok(());
        }
        let byte_off = u64::from(self.run_start_id) * 8;
        self.file.write_all_at(&self.run_buf, byte_off)?;
        let end = byte_off + (self.run_buf.len() as u64);
        if end > self.max_byte_end {
            self.max_byte_end = end;
        }
        self.run_buf.clear();
        Ok(())
    }

    pub(crate) fn write_entry(&mut self, id: u32, rec: [u8; 8]) -> anyhow::Result<()> {
        if self.run_buf.is_empty() {
            self.run_start_id = id;
            self.run_next_id = id.saturating_add(1);
            self.run_buf.extend_from_slice(&rec);
            return Ok(());
        }
        if id == self.run_next_id && self.run_buf.len() < 256 * 1024 {
            self.run_buf.extend_from_slice(&rec);
            self.run_next_id = id.saturating_add(1);
        } else {
            self.flush_run()?;
            self.run_start_id = id;
            self.run_next_id = id.saturating_add(1);
            self.run_buf.extend_from_slice(&rec);
        }
        Ok(())
    }

    pub(crate) fn finish_mmap(mut self) -> anyhow::Result<MmapCompactIndex> {
        self.flush_run()?;
        MmapCompactIndex::from_file(&self.file, self.max_byte_end)
    }
}

/// Memory-mapped 8-byte/ID compact index.
pub(crate) enum MmapCompactIndex {
    Empty,
    Mapped { mmap: Mmap, byte_len: u64 },
}

impl MmapCompactIndex {
    fn from_file(file: &File, byte_len: u64) -> anyhow::Result<Self> {
        if byte_len == 0 {
            return Ok(Self::Empty);
        }
        #[expect(
            unsafe_code,
            reason = "Mmap::map over private immutable O_TMPFILE after finish_mmap"
        )]
        // SAFETY: `file` is a private anonymous `O_TMPFILE` whose writes have been flushed
        // and which is never mutated or truncated after `finish_mmap` transitions to read-only.
        let mmap = unsafe { Mmap::map(file)? };
        let _ = mmap.advise(Advice::WillNeed);
        Ok(Self::Mapped { mmap, byte_len })
    }

    #[inline]
    fn get_raw(&self, mid: MemberSeqId) -> Option<[u8; 8]> {
        match self {
            Self::Empty => None,
            Self::Mapped { mmap, byte_len } => {
                let off = u64::from(mid.0).checked_mul(8)?;
                if off.checked_add(8)? > *byte_len {
                    return None;
                }
                let s = usize::try_from(off).ok()?;
                let slice = mmap.get(s..s + 8)?;
                let mut raw = [0u8; 8];
                raw.copy_from_slice(slice);
                Some(raw)
            }
        }
    }

    #[inline]
    pub(crate) fn get_header_span(&self, mid: MemberSeqId) -> Option<PackedHeaderSpan> {
        PackedHeaderSpan::from_le_bytes(self.get_raw(mid)?)
    }
}

/// Niche-optimized 1-based span index (`size_of::<Option<SpanSlot>>() == 4`).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct SpanSlot(NonZeroU32);

impl SpanSlot {
    #[inline]
    pub(crate) fn from_index(idx: usize) -> anyhow::Result<Self> {
        let one_based = u32::try_from(idx)
            .ok()
            .and_then(|v| v.checked_add(1))
            .and_then(NonZeroU32::new)
            .ok_or_else(|| anyhow::anyhow!("Corpus span index {idx} overflows NonZeroU32"))?;
        Ok(Self(one_based))
    }

    #[inline]
    pub(crate) fn into_index(self) -> usize {
        (self.0.get() - 1) as usize
    }
}

const _: () = {
    assert!(core::mem::size_of::<SpanSlot>() == 4);
    assert!(core::mem::size_of::<Option<SpanSlot>>() == 4);
    assert!(core::mem::size_of::<(MemberSeqId, Option<SpanSlot>)>() == 8);
};

/// Adaptive `MemberSeqId -> SpanSlot` index.
pub(crate) enum CompactIdIndex {
    Dense {
        slots: Vec<Option<SpanSlot>>,
        count: usize,
    },
    Sparse {
        table: Vec<(MemberSeqId, Option<SpanSlot>)>,
        mask: usize,
        count: usize,
    },
}

impl CompactIdIndex {
    pub(crate) fn with_capacity(cap: usize) -> Self {
        Self::Dense {
            slots: Vec::with_capacity(cap),
            count: 0,
        }
    }

    #[inline]
    pub(crate) fn byte_footprint(&self) -> usize {
        match self {
            Self::Dense { slots, .. } => slots.len().saturating_mul(4),
            Self::Sparse { table, .. } => table.len().saturating_mul(8),
        }
    }

    #[inline]
    fn put_sparse_slot(
        table: &mut [(MemberSeqId, Option<SpanSlot>)],
        mask: usize,
        mid: MemberSeqId,
        slot: SpanSlot,
    ) -> bool {
        let mut pos = (mid.0.wrapping_mul(0x9E37_79B9) as usize) & mask;
        loop {
            let (k, v) = table[pos];
            if v.is_none() {
                table[pos] = (mid, Some(slot));
                return true;
            }
            if k == mid {
                table[pos] = (mid, Some(slot));
                return false;
            }
            pos = (pos + 1) & mask;
        }
    }

    pub(crate) fn insert(&mut self, mid: MemberSeqId, slot: SpanSlot) {
        if let Self::Dense { slots, count } = self {
            let mid_usize = mid.0 as usize;
            let dense_limit = (*count).saturating_add(4096).saturating_mul(2);
            if mid_usize <= dense_limit {
                if slots.len() <= mid_usize {
                    slots.resize(mid_usize + 1, None);
                }
                if slots[mid_usize].is_none() {
                    *count += 1;
                }
                slots[mid_usize] = Some(slot);
                return;
            }
            let new_cap = ((*count + 1) * 2).next_power_of_two().max(1024);
            let mask = new_cap - 1;
            let mut table = vec![(MemberSeqId(0), None); new_cap];
            for (idx, &ex) in slots.iter().enumerate() {
                if let Some(ex_slot) = ex
                    && let Ok(idx_u32) = u32::try_from(idx)
                {
                    let _ = Self::put_sparse_slot(&mut table, mask, MemberSeqId(idx_u32), ex_slot);
                }
            }
            *self = Self::Sparse {
                table,
                mask,
                count: *count,
            };
        }

        if let Self::Sparse { table, mask, count } = self {
            if (*count + 1) * 2 > table.len() {
                let new_cap = (table.len() * 2).next_power_of_two().max(1024);
                let new_mask = new_cap - 1;
                let mut new_table = vec![(MemberSeqId(0), None); new_cap];
                for &(k, v) in table.iter() {
                    if let Some(ex_slot) = v {
                        let _ = Self::put_sparse_slot(&mut new_table, new_mask, k, ex_slot);
                    }
                }
                *table = new_table;
                *mask = new_mask;
            }
            if Self::put_sparse_slot(table, *mask, mid, slot) {
                *count += 1;
            }
        }
    }

    #[inline]
    pub(crate) fn get(&self, mid: MemberSeqId) -> Option<usize> {
        match self {
            Self::Dense { slots, .. } => slots
                .get(mid.0 as usize)
                .copied()
                .flatten()
                .map(SpanSlot::into_index),
            Self::Sparse { table, mask, .. } => {
                if table.is_empty() {
                    return None;
                }
                let mut pos = (mid.0.wrapping_mul(0x9E37_79B9) as usize) & *mask;
                loop {
                    let (k, v) = table[pos];
                    let slot = v?;
                    if k == mid {
                        return Some(slot.into_index());
                    }
                    pos = (pos + 1) & *mask;
                }
            }
        }
    }

    pub(crate) fn sorted_entries(&self) -> Vec<(u32, usize)> {
        match self {
            Self::Dense { slots, count } => {
                let mut out = Vec::with_capacity(*count);
                for (idx, &v) in slots.iter().enumerate() {
                    if let Some(slot) = v
                        && let Ok(idx_u32) = u32::try_from(idx)
                    {
                        out.push((idx_u32, slot.into_index()));
                    }
                }
                out
            }
            Self::Sparse { table, count, .. } => {
                let mut out = Vec::with_capacity(*count);
                for &(k, v) in table {
                    if let Some(slot) = v {
                        out.push((k.0, slot.into_index()));
                    }
                }
                out.sort_unstable_by_key(|&(k, _)| k);
                out
            }
        }
    }
}

/// Fixed prefix size (`14 bytes`: `[mid: u32][tax_id: u32][acc_len: u16][desc_len: u16][seq_len: u16]`)
/// of a self-indexing `UnifiedSpoolRecord`.
pub(crate) const UNIFIED_SPOOL_RECORD_PREFIX_BYTES: usize = 14;

/// Encodes a single co-located `UnifiedSpoolRecord` (`[14B prefix: mid, tax_id, acc_len, desc_len, seq_len][28B pre_meta (when acc_len > 0)][acc][desc][5-bit packed seq]`)
/// into `record_scratch`, computing `TaxId` and [`pvault_storage::metadata::PreDecomposedMemberMeta`] in parallel on Rayon worker threads.
pub(crate) fn encode_unified_spool_payload(
    record_scratch: &mut Vec<u8>,
    packed_seq_scratch: &mut Vec<u8>,
    mid: u32,
    header: Option<(&[u8], &[u8], Option<TaxId>)>,
    residues: &[Residue],
) -> anyhow::Result<bool> {
    let seq_len = u16::try_from(residues.len()).map_err(|_| {
        anyhow::anyhow!("Sequence {mid} length {} exceeds u16::MAX", residues.len())
    })?;
    if seq_len == 0 {
        return Ok(false);
    }
    let (acc_bytes, desc_bytes, maybe_tax_id) = header.unwrap_or((&[], &[], None));
    let acc_len = u16::try_from(acc_bytes.len()).unwrap_or(u16::MAX);
    let desc_len = u16::try_from(desc_bytes.len()).unwrap_or(u16::MAX);

    let (tax_id, pre_meta_wire) = if acc_len > 0 {
        let acc_str = std::str::from_utf8(&acc_bytes[..usize::from(acc_len)]).unwrap_or("");
        let desc_str = std::str::from_utf8(&desc_bytes[..usize::from(desc_len)]).unwrap_or("");
        let resolved_tax = maybe_tax_id.or_else(|| super::resolve_header_tax_id(acc_str, desc_str));
        let pre = pvault_storage::metadata::PreDecomposedMemberMeta::from_member(
            acc_str,
            desc_str,
            resolved_tax,
        );
        (resolved_tax, Some(pre.to_wire_bytes()))
    } else {
        (maybe_tax_id, None)
    };

    pack_residues_5bit(residues, packed_seq_scratch);

    let meta_wire_len = if pre_meta_wire.is_some() {
        pvault_storage::metadata::PreDecomposedMemberMeta::WIRE_BYTES
    } else {
        0
    };
    let total_byte_len = UNIFIED_SPOOL_RECORD_PREFIX_BYTES
        + meta_wire_len
        + usize::from(acc_len)
        + usize::from(desc_len)
        + packed_seq_scratch.len();
    record_scratch.clear();
    record_scratch.reserve(total_byte_len);
    record_scratch.extend_from_slice(&mid.to_le_bytes());
    record_scratch.extend_from_slice(&tax_id.map_or(0u32, TaxId::get).to_le_bytes());
    record_scratch.extend_from_slice(&acc_len.to_le_bytes());
    record_scratch.extend_from_slice(&desc_len.to_le_bytes());
    record_scratch.extend_from_slice(&seq_len.to_le_bytes());
    if let Some(ref wire) = pre_meta_wire {
        record_scratch.extend_from_slice(wire);
    }
    record_scratch.extend_from_slice(&acc_bytes[..usize::from(acc_len)]);
    record_scratch.extend_from_slice(&desc_bytes[..usize::from(desc_len)]);
    record_scratch.extend_from_slice(packed_seq_scratch);
    Ok(true)
}

/// Validated 14-byte prefix summary of a self-indexing `UnifiedSpoolRecord`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct UnifiedSpoolRecordHeader {
    pub mid: u32,
    pub total_byte_len: usize,
}

/// Inspects the `14-byte` self-indexing prefix of a `UnifiedSpoolRecord` at the front of `buf`
/// in `O(1)` time (`0` copies) and returns its [`UnifiedSpoolRecordHeader`].
#[inline]
pub(crate) fn inspect_unified_spool_record_header(
    buf: &[u8],
) -> anyhow::Result<UnifiedSpoolRecordHeader> {
    if buf.len() < UNIFIED_SPOOL_RECORD_PREFIX_BYTES {
        anyhow::bail!(
            "Truncated UnifiedSpoolRecord 14-byte prefix: {} bytes",
            buf.len()
        );
    }
    let mid = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
    let acc_len = usize::from(u16::from_le_bytes([buf[8], buf[9]]));
    let desc_len = usize::from(u16::from_le_bytes([buf[10], buf[11]]));
    let seq_residues = usize::from(u16::from_le_bytes([buf[12], buf[13]]));
    if seq_residues == 0 {
        anyhow::bail!("Corrupt UnifiedSpoolRecord for mid={mid}: zero seq_len");
    }
    let meta_wire_len = if acc_len > 0 {
        pvault_storage::metadata::PreDecomposedMemberMeta::WIRE_BYTES
    } else {
        0
    };
    let seq_len = packed_5bit_byte_len(seq_residues);
    let total_byte_len = UNIFIED_SPOOL_RECORD_PREFIX_BYTES
        .checked_add(meta_wire_len)
        .and_then(|v| v.checked_add(acc_len))
        .and_then(|v| v.checked_add(desc_len))
        .and_then(|v| v.checked_add(seq_len))
        .ok_or_else(|| anyhow::anyhow!("UnifiedSpoolRecord total byte length overflow"))?;
    Ok(UnifiedSpoolRecordHeader {
        mid,
        total_byte_len,
    })
}

/// Decodes a `UnifiedSpoolRecord` slice into `seq_out` and returns the inline `(acc, desc, tax_id, pre_meta)` if `acc_len > 0`.
#[inline]
pub(crate) fn decode_unified_spool_record<'a>(
    raw: &'a [u8],
    seq_out: &mut Vec<Residue>,
) -> anyhow::Result<Option<BorrowedHeaderView<'a>>> {
    if raw.len() < UNIFIED_SPOOL_RECORD_PREFIX_BYTES {
        anyhow::bail!(
            "Truncated UnifiedSpoolRecord header prefix: {} bytes",
            raw.len()
        );
    }
    let tax_raw = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]);
    let acc_len = usize::from(u16::from_le_bytes([raw[8], raw[9]]));
    let desc_len = usize::from(u16::from_le_bytes([raw[10], raw[11]]));
    let seq_len = usize::from(u16::from_le_bytes([raw[12], raw[13]]));
    let packed_len = packed_5bit_byte_len(seq_len);
    let meta_wire_len = if acc_len > 0 {
        pvault_storage::metadata::PreDecomposedMemberMeta::WIRE_BYTES
    } else {
        0
    };
    let expected_total =
        UNIFIED_SPOOL_RECORD_PREFIX_BYTES + meta_wire_len + acc_len + desc_len + packed_len;
    if raw.len() < expected_total {
        anyhow::bail!(
            "Corrupt UnifiedSpoolRecord length: expected {expected_total}, got {}",
            raw.len()
        );
    }
    let acc_start = UNIFIED_SPOOL_RECORD_PREFIX_BYTES + meta_wire_len;
    let desc_start = acc_start + acc_len;
    let seq_start = desc_start + desc_len;
    unpack_residues_5bit(&raw[seq_start..seq_start + packed_len], seq_len, seq_out)?;
    if acc_len == 0 {
        return Ok(None);
    }
    let acc = std::str::from_utf8(&raw[acc_start..desc_start]).unwrap_or("");
    let desc = std::str::from_utf8(&raw[desc_start..seq_start]).unwrap_or("");
    let mut wire = [0u8; pvault_storage::metadata::PreDecomposedMemberMeta::WIRE_BYTES];
    wire.copy_from_slice(&raw[UNIFIED_SPOOL_RECORD_PREFIX_BYTES..acc_start]);
    let pre_meta = pvault_storage::metadata::PreDecomposedMemberMeta::from_wire_bytes(acc, &wire);
    Ok(Some(BorrowedHeaderView {
        accession: acc,
        description: desc,
        tax_id: TaxId::new(tax_raw),
        pre_meta: Some(pre_meta),
    }))
}
