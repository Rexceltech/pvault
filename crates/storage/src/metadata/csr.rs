//! Compressed Sparse Row (`CSR`) String Spool & Zero-Copy View (`pvault_storage::metadata::csr`).

use crate::metadata::io::{
    read_pod_span, read_span_u64, read_u32, write_byte_slice_u64_io, write_pod_slice_io,
    write_u32_io, write_u64_io,
};
use crate::spool::BufTempFile;
use core::ops::Range;
use rayon::prelude::*;
use std::collections::HashMap;
use std::io::{Read, Write};
use std::os::unix::fs::FileExt;
use std::path::Path;

const CSR_STRING_SPOOL_THRESHOLD_BYTES: usize = 16 * 1024 * 1024; // 16 MiB (~1.3M family names)
const DEDUP_CSR32_TAG_BIT: u32 = 0x8000_0000;

#[inline]
pub(crate) fn family_stem(s: &str) -> &str {
    s.split('.').next().unwrap_or(s)
}

#[inline]
pub(crate) fn cmp_ascii_case_insensitive(a: &str, b: &str) -> std::cmp::Ordering {
    for (ca, cb) in a.bytes().zip(b.bytes()) {
        match ca.to_ascii_uppercase().cmp(&cb.to_ascii_uppercase()) {
            std::cmp::Ordering::Equal => {}
            non_eq => return non_eq,
        }
    }
    a.len().cmp(&b.len())
}

/// Bounded-memory Compressed Sparse Row (`CSR`) UTF-8 string table builder.
///
/// Replaces ragged `Vec<String>` for `family_names` with contiguous `(offsets: u64, bytes: u8)` streams,
/// automatically spilling to anonymous `O_TMPFILE` descriptors (`BufTempFile`) when `spool_dir` is configured
/// and the byte arena exceeds `16 MiB`.
pub struct CsrStringSpool {
    count: u32,
    total_bytes: u64,
    window_base_idx: u32,
    window_base_byte: u64,
    offsets_mem: Vec<u64>,
    bytes_mem: Vec<u8>,
    match_scratch: Vec<u8>,
    offsets_spool: Option<BufTempFile>,
    bytes_spool: Option<BufTempFile>,
}

impl Default for CsrStringSpool {
    fn default() -> Self {
        Self::new()
    }
}

impl CsrStringSpool {
    #[must_use]
    pub fn new() -> Self {
        Self {
            count: 0,
            total_bytes: 0,
            window_base_idx: 0,
            window_base_byte: 0,
            offsets_mem: vec![0u64],
            bytes_mem: Vec::new(),
            match_scratch: Vec::new(),
            offsets_spool: None,
            bytes_spool: None,
        }
    }

    #[inline]
    #[must_use]
    pub const fn len(&self) -> u32 {
        self.count
    }

    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.count == 0
    }

    #[inline]
    #[must_use]
    pub const fn is_spooled(&self) -> bool {
        self.offsets_spool.is_some()
    }

    /// Returns the string at `idx` when `idx` falls inside the active `16 MiB` in-memory window.
    #[inline]
    #[must_use]
    pub fn get_in_memory(&self, idx: u32) -> Option<&str> {
        if idx < self.window_base_idx || idx >= self.count {
            return None;
        }
        let rel_i = (idx - self.window_base_idx) as usize;
        let start = usize::try_from(
            self.offsets_mem
                .get(rel_i)?
                .checked_sub(self.window_base_byte)?,
        )
        .ok()?;
        let end = usize::try_from(
            self.offsets_mem
                .get(rel_i + 1)?
                .checked_sub(self.window_base_byte)?,
        )
        .ok()?;
        let slice = self.bytes_mem.get(start..end)?;
        simdutf8::basic::from_utf8(slice).ok()
    }

    /// Verifies exact byte-slice equality between the string at `idx` and `candidate`, checking
    /// the active `16 MiB` in-memory window in $O(1)$ RAM and falling back to positional `pread64`
    /// reads (`read_exact_at`) from the spooled window if `idx < self.window_base_idx`.
    pub fn matches_at(&mut self, idx: u32, candidate: &str) -> anyhow::Result<bool> {
        if let Some(in_mem) = self.get_in_memory(idx) {
            return Ok(in_mem == candidate);
        }
        let (Some(off_spool), Some(b_spool)) = (&mut self.offsets_spool, &mut self.bytes_spool)
        else {
            return Ok(false);
        };
        off_spool.writer.flush()?;
        b_spool.writer.flush()?;
        let off_file = off_spool.writer.get_ref().get_ref();
        let off_pos = u64::from(idx) * 8;
        let mut span = [0u64; 2];
        if idx + 1 == self.window_base_idx {
            let mut s0 = [0u8; 8];
            off_file.read_exact_at(&mut s0, off_pos)?;
            span[0] = u64::from_le_bytes(s0);
            span[1] = self.window_base_byte;
        } else {
            off_file.read_exact_at(bytemuck::bytes_of_mut(&mut span), off_pos)?;
        }

        let byte_len = span[1].saturating_sub(span[0]);
        if byte_len != candidate.len() as u64 {
            return Ok(false);
        }
        let b_file = b_spool.writer.get_ref().get_ref();
        self.match_scratch.resize(candidate.len(), 0);
        b_file.read_exact_at(&mut self.match_scratch, span[0])?;
        Ok(self.match_scratch == candidate.as_bytes())
    }

    fn flush_active_window_to_spool(&mut self, dir: &Path) -> anyhow::Result<()> {
        if self.count == self.window_base_idx {
            return Ok(());
        }
        if self.offsets_spool.is_none() {
            self.offsets_spool = Some(BufTempFile::create(dir)?);
            self.bytes_spool = Some(BufTempFile::create(dir)?);
        }
        if let (Some(off_spool), Some(b_spool)) = (&mut self.offsets_spool, &mut self.bytes_spool) {
            let flush_offsets_len = self.offsets_mem.len().saturating_sub(1);
            off_spool
                .writer
                .write_all(bytemuck::cast_slice(&self.offsets_mem[..flush_offsets_len]))?;
            b_spool.writer.write_all(&self.bytes_mem)?;
        }
        self.window_base_idx = self.count;
        self.window_base_byte = self.total_bytes;
        self.offsets_mem.clear();
        self.offsets_mem.push(self.total_bytes);
        self.bytes_mem.clear();
        Ok(())
    }

    /// Appends `s` to the CSR string table, flushing the active `16 MiB` in-memory window to
    /// `spool_dir` whenever `bytes_mem.len() + s.len() >= CSR_STRING_SPOOL_THRESHOLD_BYTES`.
    pub fn push(&mut self, s: &str, spool_dir: Option<&Path>) -> anyhow::Result<u32> {
        let str_bytes = s.as_bytes();
        if let Some(dir) = spool_dir
            && self.bytes_mem.len() + str_bytes.len() >= CSR_STRING_SPOOL_THRESHOLD_BYTES
            && self.count > self.window_base_idx
        {
            self.flush_active_window_to_spool(dir)?;
        }

        let idx = self.count;
        self.count = self
            .count
            .checked_add(1)
            .ok_or_else(|| anyhow::anyhow!("CsrStringSpool count overflow"))?;
        self.total_bytes = self
            .total_bytes
            .checked_add(str_bytes.len() as u64)
            .ok_or_else(|| anyhow::anyhow!("CsrStringSpool byte overflow"))?;

        self.bytes_mem.extend_from_slice(str_bytes);
        self.offsets_mem.push(self.total_bytes);

        Ok(idx)
    }

    /// Serializes the CSR string table (`[offsets_count: u32][offsets: [u64]][byte_len: u64][bytes]`) into `out`.
    pub fn write_v2_csr_into<W: Write>(mut self, out: &mut W) -> anyhow::Result<()> {
        let offsets_count = self
            .count
            .checked_add(1)
            .ok_or_else(|| anyhow::anyhow!("CsrStringSpool offsets_count overflow"))?;
        if let (Some(mut off_spool), Some(mut b_spool)) =
            (self.offsets_spool.take(), self.bytes_spool.take())
        {
            off_spool
                .writer
                .write_all(bytemuck::cast_slice(&self.offsets_mem))?;
            b_spool.writer.write_all(&self.bytes_mem)?;
            let mut off_reader = off_spool.into_reader()?;
            write_u32_io(out, offsets_count)?;
            std::io::copy(&mut off_reader, out)?;

            let mut b_reader = b_spool.into_reader()?;
            write_u64_io(out, self.total_bytes)?;
            std::io::copy(&mut b_reader, out)?;
        } else {
            write_pod_slice_io(out, &self.offsets_mem)?;
            write_byte_slice_u64_io(out, &self.bytes_mem)?;
        }
        Ok(())
    }

    /// Materializes the CSR string table and writes both the CSR arrays and the sorted `family_name_order`
    /// index (`[u32]`) for $O(\log N)$ `resolve_family_name` binary search.
    pub fn write_v2_csr_with_sorted_order_into<W: Write>(
        mut self,
        out: &mut W,
    ) -> anyhow::Result<()> {
        let offsets_count = self
            .count
            .checked_add(1)
            .ok_or_else(|| anyhow::anyhow!("CsrStringSpool offsets_count overflow"))?;
        let (all_offsets, all_bytes) = if let (Some(mut off_spool), Some(mut b_spool)) =
            (self.offsets_spool.take(), self.bytes_spool.take())
        {
            off_spool
                .writer
                .write_all(bytemuck::cast_slice(&self.offsets_mem))?;
            b_spool.writer.write_all(&self.bytes_mem)?;
            let mut off_reader = off_spool.into_reader()?;
            let mut offsets = vec![0u64; offsets_count as usize];
            off_reader.read_exact(bytemuck::cast_slice_mut(&mut offsets))?;

            let mut b_reader = b_spool.into_reader()?;
            let mut bytes = Vec::with_capacity(usize::try_from(self.total_bytes)?);
            b_reader.read_to_end(&mut bytes)?;
            (offsets, bytes)
        } else {
            (self.offsets_mem, self.bytes_mem)
        };

        let slice_at = |idx: u32| -> &str {
            let i = idx as usize;
            #[expect(
                clippy::cast_possible_truncation,
                reason = "CSR string offsets fit in 64-bit host slice indices"
            )]
            let (s, e) = (all_offsets[i] as usize, all_offsets[i + 1] as usize);
            simdutf8::basic::from_utf8(&all_bytes[s..e]).unwrap_or("")
        };

        let mut sorted_order: Vec<u32> = (0..self.count)
            .filter(|&idx| !slice_at(idx).is_empty())
            .collect();
        sorted_order.par_sort_unstable_by(|&a, &b| {
            let sa = slice_at(a);
            let sb = slice_at(b);
            cmp_ascii_case_insensitive(family_stem(sa), family_stem(sb))
                .then_with(|| cmp_ascii_case_insensitive(sa, sb))
                .then_with(|| a.cmp(&b))
        });

        if self.count > 0
            && self.count < DEDUP_CSR32_TAG_BIT
            && u32::try_from(all_bytes.len()).is_ok()
        {
            let count_usize = self.count as usize;
            let mut unique_offsets = Vec::with_capacity(count_usize.min(65_536) + 1);
            unique_offsets.push(0u32);
            let mut unique_bytes = Vec::with_capacity(all_bytes.len().min(4 * 1024 * 1024));
            let mut item_to_unique_id = Vec::with_capacity(count_usize);
            let mut intern_map: HashMap<
                &[u8],
                u32,
                crate::metadata::accession::SpeciesBuildHasher,
            > = HashMap::default();

            for idx in 0..self.count {
                let s_bytes = slice_at(idx).as_bytes();
                let uid = if let Some(&existing) = intern_map.get(s_bytes) {
                    existing
                } else {
                    let next_uid = u32::try_from(unique_offsets.len() - 1)?;
                    unique_bytes.extend_from_slice(s_bytes);
                    unique_offsets.push(u32::try_from(unique_bytes.len())?);
                    intern_map.insert(s_bytes, next_uid);
                    next_uid
                };
                item_to_unique_id.push(uid);
            }
            drop(intern_map);

            let dedup_csr_bytes = 4usize
                .saturating_add(4 + item_to_unique_id.len() * 4)
                .saturating_add(4 + unique_offsets.len() * 4)
                .saturating_add(8 + unique_bytes.len());
            let flat_csr64_bytes = (4 + all_offsets.len() * 8).saturating_add(8 + all_bytes.len());
            if dedup_csr_bytes < flat_csr64_bytes {
                write_u32_io(out, self.count | DEDUP_CSR32_TAG_BIT)?;
                write_pod_slice_io(out, &item_to_unique_id)?;
                write_pod_slice_io(out, &unique_offsets)?;
                write_byte_slice_u64_io(out, &unique_bytes)?;
                write_pod_slice_io(out, &sorted_order)?;
                return Ok(());
            }
        }

        write_pod_slice_io(out, &all_offsets)?;
        write_byte_slice_u64_io(out, &all_bytes)?;
        write_pod_slice_io(out, &sorted_order)?;
        Ok(())
    }
}

/// Zero-copy string table view over `MetadataIndex::raw_bytes`.
///
/// Eliminates all `Vec<String>` heap allocations and eager UTF-8 scans when opening a `.pvault` file:
/// - `Csr64`: $O(1)$ slice indexing over contiguous `[offsets: [u64]]` + `[bytes: [u8]]` arenas (`V2Csr64`),
///   validating UTF-8 lazily per accessed slice.
/// - `DedupCsr32`: $O(1)$ 2-step dictionary-interned slice indexing over
///   `[item_to_unique_id: [u32; N]]` + `[unique_offsets: [u32; U + 1]]` + `[unique_bytes: [u8]]`
///   (`INV-P1D-COALIGNED-DEDUP-3`).
#[derive(Clone, Debug, Default)]
pub enum ZeroCopyStringTable {
    #[default]
    Empty,
    Csr64 {
        count: usize,
        offsets_span: Range<usize>,
        bytes_span: Range<usize>,
    },
    DedupCsr32 {
        count: usize,
        unique_count: usize,
        item_to_unique_span: Range<usize>,
        unique_offsets_span: Range<usize>,
        bytes_span: Range<usize>,
    },
}

impl ZeroCopyStringTable {
    pub(crate) fn from_v2_csr(bytes: &[u8], cursor: &mut usize) -> anyhow::Result<Self> {
        let header_word = read_u32(bytes, cursor)?;
        if (header_word & DEDUP_CSR32_TAG_BIT) != 0 {
            let count = (header_word & !DEDUP_CSR32_TAG_BIT) as usize;
            let (item_to_unique_span, item_count) = read_pod_span::<u32>(bytes, cursor)?;
            anyhow::ensure!(
                item_count == count,
                "DedupCsr32 item_to_unique count {item_count} != header count {count}"
            );
            let (unique_offsets_span, unique_offsets_count) = read_pod_span::<u32>(bytes, cursor)?;
            let bytes_span = read_span_u64(bytes, cursor)?;
            if bytes.get(bytes_span.clone()).is_none() {
                anyhow::bail!("CSR string byte arena out of bounds");
            }
            let unique_count = unique_offsets_count.saturating_sub(1);
            if count == 0 || unique_count == 0 {
                Ok(Self::Empty)
            } else {
                Ok(Self::DedupCsr32 {
                    count,
                    unique_count,
                    item_to_unique_span,
                    unique_offsets_span,
                    bytes_span,
                })
            }
        } else {
            let offsets_count = header_word as usize;
            let byte_len = offsets_count
                .checked_mul(core::mem::size_of::<u64>())
                .ok_or_else(|| anyhow::anyhow!("Pod span byte_len overflow in MetadataIndex"))?;
            let start = *cursor;
            let end = start
                .checked_add(byte_len)
                .ok_or_else(|| anyhow::anyhow!("Pod span end overflow in MetadataIndex"))?;
            if end > bytes.len() {
                anyhow::bail!("Unexpected EOF reading Pod span in MetadataIndex");
            }
            *cursor = end;
            let offsets_span = start..end;
            let bytes_span = read_span_u64(bytes, cursor)?;
            if bytes.get(bytes_span.clone()).is_none() {
                anyhow::bail!("CSR string byte arena out of bounds");
            }
            let count = offsets_count.saturating_sub(1);
            if count == 0 {
                Ok(Self::Empty)
            } else {
                Ok(Self::Csr64 {
                    count,
                    offsets_span,
                    bytes_span,
                })
            }
        }
    }

    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        match self {
            Self::Empty => 0,
            Self::Csr64 { count, .. } | Self::DedupCsr32 { count, .. } => *count,
        }
    }

    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    #[must_use]
    pub fn get_bytes<'a>(&self, raw_bytes: &'a [u8], idx: usize) -> Option<&'a [u8]> {
        match self {
            Self::Empty => None,
            Self::Csr64 {
                count,
                offsets_span,
                bytes_span,
            } => {
                if idx >= *count {
                    return None;
                }
                let off_pos = offsets_span.start.checked_add(idx.checked_mul(8)?)?;
                let b = raw_bytes.get(off_pos..off_pos.checked_add(16)?)?;
                let rel_start = usize::try_from(u64::from_le_bytes([
                    b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
                ]))
                .ok()?;
                let rel_end = usize::try_from(u64::from_le_bytes([
                    b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15],
                ]))
                .ok()?;
                if rel_end < rel_start {
                    return None;
                }
                let abs_start = bytes_span.start.checked_add(rel_start)?;
                let abs_end = bytes_span.start.checked_add(rel_end)?;
                if abs_end > bytes_span.end {
                    return None;
                }
                raw_bytes.get(abs_start..abs_end)
            }
            Self::DedupCsr32 {
                count,
                unique_count,
                item_to_unique_span,
                unique_offsets_span,
                bytes_span,
            } => {
                if idx >= *count {
                    return None;
                }
                let uid_pos = item_to_unique_span.start.checked_add(idx.checked_mul(4)?)?;
                let ub = raw_bytes.get(uid_pos..uid_pos.checked_add(4)?)?;
                let uid = u32::from_le_bytes([ub[0], ub[1], ub[2], ub[3]]) as usize;
                if uid >= *unique_count {
                    return None;
                }
                let off_pos = unique_offsets_span.start.checked_add(uid.checked_mul(4)?)?;
                let b = raw_bytes.get(off_pos..off_pos.checked_add(8)?)?;
                let rel_start = u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize;
                let rel_end = u32::from_le_bytes([b[4], b[5], b[6], b[7]]) as usize;
                if rel_end < rel_start {
                    return None;
                }
                let abs_start = bytes_span.start.checked_add(rel_start)?;
                let abs_end = bytes_span.start.checked_add(rel_end)?;
                if abs_end > bytes_span.end {
                    return None;
                }
                raw_bytes.get(abs_start..abs_end)
            }
        }
    }

    #[inline]
    #[must_use]
    pub fn get<'a>(&self, raw_bytes: &'a [u8], idx: usize) -> Option<&'a str> {
        let slice = self.get_bytes(raw_bytes, idx)?;
        simdutf8::basic::from_utf8(slice).ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dedup_csr32_round_trip_and_compression() -> anyhow::Result<()> {
        let mut spool = CsrStringSpool::new();
        for i in 0..1_000u32 {
            let s = match i % 4 {
                0 => "P04637",
                1 => "",
                2 => "P00533",
                _ => "Q9Y6K9",
            };
            spool.push(s, None)?;
        }
        let mut buf = Vec::new();
        spool.write_v2_csr_with_sorted_order_into(&mut buf)?;

        let mut cursor = 0usize;
        let table = ZeroCopyStringTable::from_v2_csr(&buf, &mut cursor)?;
        assert!(matches!(
            table,
            ZeroCopyStringTable::DedupCsr32 {
                count: 1_000,
                unique_count: 4,
                ..
            }
        ));
        let (order_span, order_count) = read_pod_span::<u32>(&buf, &mut cursor)?;
        assert_eq!(cursor, buf.len());
        assert_eq!(order_count, 750); // 250 empty strings excluded from sorted_order
        assert_eq!(order_span.len(), 750 * 4);

        for i in 0..1_000usize {
            let expected = match i % 4 {
                0 => "P04637",
                1 => "",
                2 => "P00533",
                _ => "Q9Y6K9",
            };
            assert_eq!(table.get(&buf, i), Some(expected));
        }
        assert_eq!(table.get(&buf, 1_000), None);
        Ok(())
    }
}
