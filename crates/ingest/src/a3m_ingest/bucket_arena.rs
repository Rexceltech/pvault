//! In-RAM Bucket Sequence+Header Arena & Parallel Columnar Frame Decompression
//! (`pvault_ingest::a3m_ingest::bucket_arena`).

use super::packed_5bit_byte_len;
use super::quartet_types::{MemberSeqId, PackedRecordSpan, UNIFIED_SPOOL_RECORD_PREFIX_BYTES};
use rayon::prelude::*;
use std::io::Read;

/// Fixed `20-byte` little-endian frame header
/// (`[uncomp_len: u32][comp_len: u32][rec_count: u32][meta_len: u32][ascii_len: u32]`)
/// for each 3-way columnar `zstd -1` block frame in [`BucketSeqSpool`].
pub(crate) const SPOOL_FRAME_HEADER_BYTES: usize = 20;

/// Validated `20-byte` frame header for a 3-way columnar `zstd -1` block in [`BucketSeqSpool`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct SpoolFrameHeader {
    pub(crate) uncomp_len: u32,
    pub(crate) comp_len: u32,
    pub(crate) rec_count: u32,
    pub(crate) meta_len: u32,
    pub(crate) ascii_len: u32,
}

impl SpoolFrameHeader {
    #[inline]
    pub(crate) const fn to_le_bytes(self) -> [u8; SPOOL_FRAME_HEADER_BYTES] {
        let h0 = self.uncomp_len.to_le_bytes();
        let h1 = self.comp_len.to_le_bytes();
        let h2 = self.rec_count.to_le_bytes();
        let h3 = self.meta_len.to_le_bytes();
        let h4 = self.ascii_len.to_le_bytes();
        [
            h0[0], h0[1], h0[2], h0[3], h1[0], h1[1], h1[2], h1[3], h2[0], h2[1], h2[2], h2[3],
            h3[0], h3[1], h3[2], h3[3], h4[0], h4[1], h4[2], h4[3],
        ]
    }

    #[inline]
    const fn from_le_bytes(b: [u8; SPOOL_FRAME_HEADER_BYTES]) -> Self {
        Self {
            uncomp_len: u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
            comp_len: u32::from_le_bytes([b[4], b[5], b[6], b[7]]),
            rec_count: u32::from_le_bytes([b[8], b[9], b[10], b[11]]),
            meta_len: u32::from_le_bytes([b[12], b[13], b[14], b[15]]),
            ascii_len: u32::from_le_bytes([b[16], b[17], b[18], b[19]]),
        }
    }
}

/// Validated byte and record span for a single 3-way columnar `zstd -1` block frame inside
/// [`CompressedBucketSlab`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct SpoolFrameSpan {
    comp_offset: usize,
    comp_len: usize,
    uncomp_offset: usize,
    uncomp_len: usize,
    rec_offset: usize,
    rec_count: usize,
    meta_len: usize,
    ascii_len: usize,
}

/// Reusable compressed `LZ4` bucket slab and validated frame offset directory populated by
/// [`BucketArenaPrefetcher`] (`"pvault-bkt-pre"`), decompressed in parallel across Rayon worker
/// threads, and immediately recycled before slot sorting and cluster encoding.
pub(crate) struct CompressedBucketSlab {
    pub(crate) raw_bytes: Vec<u8>,
    pub(crate) frames: Vec<SpoolFrameSpan>,
    pub(crate) uncomp_total_bytes: usize,
    pub(crate) total_records: usize,
}

impl CompressedBucketSlab {
    pub(crate) fn with_capacity(max_comp_bytes: usize, max_frames: usize) -> Self {
        let mut raw_bytes = Vec::new();
        raw_bytes.reserve_exact(max_comp_bytes);
        let mut frames = Vec::new();
        frames.reserve_exact(max_frames);
        Self {
            raw_bytes,
            frames,
            uncomp_total_bytes: 0,
            total_records: 0,
        }
    }

    pub(crate) fn read_and_index_from_spool(
        &mut self,
        payload_spool: Option<pvault_storage::spool::BufTempFile>,
        expected_comp_bytes: usize,
        expected_uncomp_bytes: usize,
        expected_records: usize,
        expected_frames: usize,
        soft_max_bytes: usize,
    ) -> anyhow::Result<()> {
        self.frames.clear();
        if self.raw_bytes.capacity() > soft_max_bytes && expected_comp_bytes <= soft_max_bytes {
            self.raw_bytes.truncate(expected_comp_bytes);
            self.raw_bytes.shrink_to(expected_comp_bytes);
        }
        if expected_comp_bytes > self.raw_bytes.capacity() {
            self.raw_bytes
                .reserve_exact(expected_comp_bytes - self.raw_bytes.len());
        }
        if expected_frames > self.frames.capacity() {
            self.frames
                .reserve_exact(expected_frames - self.frames.len());
        }
        self.uncomp_total_bytes = expected_uncomp_bytes;
        self.total_records = expected_records;

        if expected_uncomp_bytes == 0 {
            anyhow::ensure!(
                expected_comp_bytes == 0 && expected_records == 0 && expected_frames == 0,
                "Empty bucket uncompressed payload with non-zero metadata (comp={expected_comp_bytes}, recs={expected_records}, frames={expected_frames})"
            );
            self.raw_bytes.clear();
            return Ok(());
        }

        let Some(spool) = payload_spool else {
            anyhow::bail!(
                "BucketSeqSpool missing payload_spool for non-empty bucket (uncomp={expected_uncomp_bytes})"
            );
        };
        let mut payload_file = spool.into_file()?;
        self.raw_bytes.resize(expected_comp_bytes, 0);
        payload_file.read_exact(&mut self.raw_bytes)?;
        pvault_storage::spool::punch_or_evict_owned_spool_range(
            &payload_file,
            0,
            expected_comp_bytes as u64,
        );
        drop(payload_file);

        self.parse_frame_index(expected_uncomp_bytes, expected_records, expected_frames)
    }

    pub(crate) fn parse_frame_index(
        &mut self,
        expected_uncomp_bytes: usize,
        expected_records: usize,
        expected_frames: usize,
    ) -> anyhow::Result<()> {
        self.frames.clear();
        self.uncomp_total_bytes = expected_uncomp_bytes;
        self.total_records = expected_records;
        let total_comp = self.raw_bytes.len();
        let mut comp_cursor = 0usize;
        let mut uncomp_cursor = 0usize;
        let mut rec_cursor = 0usize;

        while comp_cursor < total_comp {
            let hdr_end = comp_cursor
                .checked_add(SPOOL_FRAME_HEADER_BYTES)
                .ok_or_else(|| anyhow::anyhow!("BucketSeqSpool LZ4 header offset overflow"))?;
            let Some(hdr_slice) = self.raw_bytes.get(comp_cursor..hdr_end) else {
                anyhow::bail!(
                    "BucketSeqSpool truncated LZ4 12-byte frame header at offset {comp_cursor} (total_comp={total_comp})"
                );
            };
            let mut hdr_bytes = [0u8; SPOOL_FRAME_HEADER_BYTES];
            hdr_bytes.copy_from_slice(hdr_slice);
            let hdr = SpoolFrameHeader::from_le_bytes(hdr_bytes);
            let uncomp_len = hdr.uncomp_len as usize;
            let comp_len = hdr.comp_len as usize;
            let rec_count = hdr.rec_count as usize;
            let meta_len = hdr.meta_len as usize;
            let ascii_len = hdr.ascii_len as usize;
            let Some(meta_plus_ascii) = meta_len.checked_add(ascii_len) else {
                anyhow::bail!("BucketSeqSpool frame meta_len + ascii_len overflow");
            };
            if uncomp_len == 0
                || comp_len == 0
                || comp_len > uncomp_len
                || rec_count == 0
                || meta_len != rec_count.saturating_mul(UNIFIED_SPOOL_RECORD_PREFIX_BYTES)
                || meta_plus_ascii >= uncomp_len
            {
                anyhow::bail!(
                    "BucketSeqSpool invalid columnar zstd frame at offset {comp_cursor} (uncomp={uncomp_len}, comp={comp_len}, recs={rec_count}, meta={meta_len}, ascii={ascii_len})"
                );
            }
            let comp_end = hdr_end
                .checked_add(comp_len)
                .ok_or_else(|| anyhow::anyhow!("BucketSeqSpool zstd compressed frame overflow"))?;
            if comp_end > total_comp {
                anyhow::bail!(
                    "BucketSeqSpool zstd frame compressed payload overruns slab ({comp_end} > {total_comp})"
                );
            }
            let uncomp_end = uncomp_cursor.checked_add(uncomp_len).ok_or_else(|| {
                anyhow::anyhow!("BucketSeqSpool zstd uncompressed frame overflow")
            })?;
            if uncomp_end > expected_uncomp_bytes {
                anyhow::bail!(
                    "BucketSeqSpool zstd frame overruns uncompressed arena ({uncomp_end} > {expected_uncomp_bytes})"
                );
            }
            let rec_end = rec_cursor.checked_add(rec_count).ok_or_else(|| {
                anyhow::anyhow!("BucketSeqSpool zstd frame record count overflow")
            })?;
            if rec_end > expected_records {
                anyhow::bail!(
                    "BucketSeqSpool zstd frame overruns bucket record count ({rec_end} > {expected_records})"
                );
            }
            self.frames.push(SpoolFrameSpan {
                comp_offset: hdr_end,
                comp_len,
                uncomp_offset: uncomp_cursor,
                uncomp_len,
                rec_offset: rec_cursor,
                rec_count,
                meta_len,
                ascii_len,
            });
            comp_cursor = comp_end;
            uncomp_cursor = uncomp_end;
            rec_cursor = rec_end;
        }

        anyhow::ensure!(
            uncomp_cursor == expected_uncomp_bytes,
            "BucketSeqSpool LZ4 total uncompressed bytes mismatch: expected {expected_uncomp_bytes}, indexed {uncomp_cursor}"
        );
        anyhow::ensure!(
            rec_cursor == expected_records,
            "BucketSeqSpool LZ4 total record count mismatch: expected {expected_records}, indexed {rec_cursor}"
        );
        anyhow::ensure!(
            self.frames.len() == expected_frames,
            "BucketSeqSpool LZ4 frame count mismatch: expected {expected_frames}, indexed {}",
            self.frames.len()
        );
        Ok(())
    }
}

/// Safe divide-and-conquer parallel `zstd -1` 3-way columnar frame decompression and in-cache
/// `UnifiedSpoolRecord` reassembly + slot indexing (`0` `unsafe`).
fn decompress_and_index_lz4_frames_dc(
    raw_bytes: &[u8],
    frames: &[SpoolFrameSpan],
    base_uncomp_offset: usize,
    base_rec_offset: usize,
    out_payload: &mut [u8],
    out_slots: &mut [BucketArenaSlot],
) -> anyhow::Result<()> {
    if frames.len() <= 2 {
        let mut frame_scratch = Vec::new();
        for frame in frames {
            let local_uncomp_start = frame
                .uncomp_offset
                .checked_sub(base_uncomp_offset)
                .ok_or_else(|| anyhow::anyhow!("zstd frame uncompressed offset underflow"))?;
            let local_uncomp_end = local_uncomp_start
                .checked_add(frame.uncomp_len)
                .ok_or_else(|| anyhow::anyhow!("zstd frame uncompressed end overflow"))?;
            let local_rec_start = frame
                .rec_offset
                .checked_sub(base_rec_offset)
                .ok_or_else(|| anyhow::anyhow!("zstd frame record offset underflow"))?;
            let local_rec_end = local_rec_start
                .checked_add(frame.rec_count)
                .ok_or_else(|| anyhow::anyhow!("zstd frame record end overflow"))?;
            let comp_end = frame
                .comp_offset
                .checked_add(frame.comp_len)
                .ok_or_else(|| anyhow::anyhow!("zstd frame compressed end overflow"))?;
            let Some(comp_slice) = raw_bytes.get(frame.comp_offset..comp_end) else {
                anyhow::bail!("zstd frame compressed slice out of bounds");
            };
            let Some(dst_payload) = out_payload.get_mut(local_uncomp_start..local_uncomp_end)
            else {
                anyhow::bail!("zstd frame destination payload slice out of bounds");
            };
            let Some(dst_slots) = out_slots.get_mut(local_rec_start..local_rec_end) else {
                anyhow::bail!("zstd frame destination slot slice out of bounds");
            };
            let raw_columnar: &[u8] = if frame.comp_len == frame.uncomp_len {
                comp_slice
            } else {
                frame_scratch.resize(frame.uncomp_len, 0);
                let written = zstd::bulk::decompress_to_buffer(comp_slice, &mut frame_scratch)
                    .map_err(|e| anyhow::anyhow!("BucketSeqSpool zstd decompress failed: {e}"))?;
                if written != frame.uncomp_len {
                    anyhow::bail!(
                        "BucketSeqSpool zstd decompressed length mismatch: expected {}, got {written}",
                        frame.uncomp_len
                    );
                }
                &frame_scratch[..frame.uncomp_len]
            };
            let ascii_end = frame.meta_len + frame.ascii_len;
            let meta_slice = &raw_columnar[..frame.meta_len];
            let ascii_slice = &raw_columnar[frame.meta_len..ascii_end];
            let seqs_slice = &raw_columnar[ascii_end..frame.uncomp_len];
            reassemble_and_index_columnar_frame_in_cache(
                meta_slice,
                ascii_slice,
                seqs_slice,
                frame.uncomp_offset,
                dst_payload,
                dst_slots,
            )?;
        }
        return Ok(());
    }

    let mid = frames.len() / 2;
    let (left_frames, right_frames) = frames.split_at(mid);
    let right_first = &right_frames[0];
    let split_uncomp_pos = right_first
        .uncomp_offset
        .checked_sub(base_uncomp_offset)
        .ok_or_else(|| anyhow::anyhow!("zstd frame split uncompressed offset underflow"))?;
    let split_rec_pos = right_first
        .rec_offset
        .checked_sub(base_rec_offset)
        .ok_or_else(|| anyhow::anyhow!("zstd frame split record offset underflow"))?;
    if split_uncomp_pos > out_payload.len() || split_rec_pos > out_slots.len() {
        anyhow::bail!("zstd frame split offset exceeds output slice bounds");
    }
    let (left_payload, right_payload) = out_payload.split_at_mut(split_uncomp_pos);
    let (left_slots, right_slots) = out_slots.split_at_mut(split_rec_pos);
    let (res_l, res_r) = rayon::join(
        || {
            decompress_and_index_lz4_frames_dc(
                raw_bytes,
                left_frames,
                base_uncomp_offset,
                base_rec_offset,
                left_payload,
                left_slots,
            )
        },
        || {
            decompress_and_index_lz4_frames_dc(
                raw_bytes,
                right_frames,
                right_first.uncomp_offset,
                right_first.rec_offset,
                right_payload,
                right_slots,
            )
        },
    );
    res_l?;
    res_r
}

/// Reassembles a newly decompressed `~1 MiB` 3-way columnar frame (`[meta_slice][ascii_slice][seqs_slice]`)
/// warm in L2 cache directly into `dst_payload` while populating `dst_slots`.
#[inline]
fn reassemble_and_index_columnar_frame_in_cache(
    meta_slice: &[u8],
    ascii_slice: &[u8],
    seqs_slice: &[u8],
    frame_uncomp_offset: usize,
    dst_payload: &mut [u8],
    dst_slots: &mut [BucketArenaSlot],
) -> anyhow::Result<()> {
    let (mut meta_cur, mut ascii_cur, mut seq_cur, mut dst_cur) = (0usize, 0usize, 0usize, 0usize);
    for slot_out in dst_slots.iter_mut() {
        let Some(m_rem) = meta_slice.get(meta_cur..) else {
            anyhow::bail!("BucketSeqSpool columnar meta cursor out of bounds");
        };
        let hdr = super::quartet_types::inspect_unified_spool_record_header(m_rem)?;
        let mid = hdr.mid;
        let acc_len = usize::from(u16::from_le_bytes([m_rem[12], m_rem[13]]));
        let desc_len = usize::from(u16::from_le_bytes([m_rem[14], m_rem[15]]));
        let seq_residues = usize::from(u16::from_le_bytes([m_rem[16], m_rem[17]]));
        let rec_meta_len = UNIFIED_SPOOL_RECORD_PREFIX_BYTES;
        let rec_ascii_len = acc_len + desc_len;
        let rec_seq_len = packed_5bit_byte_len(seq_residues);
        let rec_total_len = hdr.total_byte_len;

        let Some(rec_meta) = meta_slice.get(meta_cur..meta_cur + rec_meta_len) else {
            anyhow::bail!("Truncated record meta in columnar zstd frame");
        };
        let Some(rec_ascii) = ascii_slice.get(ascii_cur..ascii_cur + rec_ascii_len) else {
            anyhow::bail!("Truncated record ascii in columnar zstd frame");
        };
        let Some(rec_seq) = seqs_slice.get(seq_cur..seq_cur + rec_seq_len) else {
            anyhow::bail!("Truncated record seq in columnar zstd frame");
        };
        let Some(dst_rec) = dst_payload.get_mut(dst_cur..dst_cur + rec_total_len) else {
            anyhow::bail!("Destination payload overrun in columnar zstd frame");
        };

        dst_rec[..rec_meta_len].copy_from_slice(rec_meta);
        dst_rec[rec_meta_len..rec_meta_len + rec_ascii_len].copy_from_slice(rec_ascii);
        dst_rec[rec_meta_len + rec_ascii_len..].copy_from_slice(rec_seq);

        let abs_off = (frame_uncomp_offset + dst_cur) as u64;
        let span = PackedRecordSpan::new(abs_off, rec_total_len)?;
        *slot_out = BucketArenaSlot::new(MemberSeqId(mid), span);

        meta_cur += rec_meta_len;
        ascii_cur += rec_ascii_len;
        seq_cur += rec_seq_len;
        dst_cur += rec_total_len;
    }
    anyhow::ensure!(
        meta_cur == meta_slice.len()
            && ascii_cur == ascii_slice.len()
            && seq_cur == seqs_slice.len()
            && dst_cur == dst_payload.len(),
        "Columnar frame cursor mismatch (meta={meta_cur}/{}, ascii={ascii_cur}/{}, seq={seq_cur}/{}, dst={dst_cur}/{})",
        meta_slice.len(),
        ascii_slice.len(),
        seqs_slice.len(),
        dst_payload.len()
    );
    Ok(())
}

pub(crate) const ARENA_PREFIX_BUCKETS: usize = 65_536;
const ARENA_DIRECT_BINARY_SEARCH_MAX_SLOTS: usize = 256;

#[inline]
pub(crate) const fn compute_arena_prefix_shift(max_mid: u32, num_buckets: usize) -> u32 {
    let span = (max_mid as u64) + 1;
    let per_bucket = span.div_ceil(num_buckets as u64);
    if per_bucket <= 1 {
        0
    } else {
        per_bucket.next_power_of_two().trailing_zeros()
    }
}

#[inline]
pub(crate) const fn arena_prefix_idx(mid: MemberSeqId, shift: u32, num_buckets: usize) -> usize {
    let shifted = (mid.0 as usize) >> shift;
    if shifted < num_buckets {
        shifted
    } else {
        num_buckets - 1
    }
}

/// 16-byte `#[repr(C)]` `Pod + Zeroable` bucket arena index slot.
///
/// Uses an explicit zeroed `_pad: u32` field and a plain `raw_span: u64` field so bulk file reads
/// into `&mut [BucketArenaSlot]` never produce uninitialized padding or `NonZeroU64` zero-init UB.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct BucketArenaSlot {
    mid: MemberSeqId,
    _pad: u32,
    raw_span: u64,
}

const _: () = assert!(core::mem::size_of::<BucketArenaSlot>() == 16);

impl BucketArenaSlot {
    #[inline]
    pub(crate) const fn new(mid: MemberSeqId, span: PackedRecordSpan) -> Self {
        Self {
            mid,
            _pad: 0,
            raw_span: span.raw_u64(),
        }
    }

    #[cfg(test)]
    #[inline]
    pub(crate) const fn offset(self) -> u64 {
        self.raw_span >> PackedRecordSpan::LEN_BITS
    }

    #[inline]
    fn span(self) -> Option<PackedRecordSpan> {
        PackedRecordSpan::from_raw_u64(self.raw_span)
    }
}

/// Contiguous in-RAM sequence+header arena for a single active cluster bucket
pub(crate) struct BucketRecordArena {
    pub(crate) payload_arena: Vec<u8>,
    pub(crate) slots: Vec<BucketArenaSlot>,
    ordinal_spans: Vec<u64>,
    pub(crate) prefix_offsets: Vec<u32>,
    prefix_shift: u32,
}

impl BucketRecordArena {
    pub(crate) fn with_capacity(max_payload_bytes: usize, max_records: usize) -> Self {
        let mut payload_arena = Vec::new();
        payload_arena.reserve_exact(max_payload_bytes);
        let mut slots = Vec::new();
        slots.reserve_exact(max_records);
        let mut ordinal_spans = Vec::new();
        ordinal_spans.reserve_exact(max_records);
        let init_buckets = if max_records <= ARENA_DIRECT_BINARY_SEARCH_MAX_SLOTS {
            0
        } else {
            (max_records / 8)
                .next_power_of_two()
                .clamp(64, ARENA_PREFIX_BUCKETS)
                + 1
        };
        Self {
            payload_arena,
            slots,
            ordinal_spans,
            prefix_offsets: Vec::with_capacity(init_buckets),
            prefix_shift: 13,
        }
    }

    #[inline]
    pub(crate) fn prepare_for_bucket(
        &mut self,
        expected_payload_bytes: usize,
        expected_records: usize,
        soft_max_bytes: usize,
    ) {
        self.ordinal_spans.clear();
        self.prefix_offsets.clear();
        self.prefix_shift = 13;
        if self.payload_arena.capacity() > soft_max_bytes
            && expected_payload_bytes <= soft_max_bytes
        {
            self.payload_arena.truncate(expected_payload_bytes);
            self.payload_arena.shrink_to(expected_payload_bytes);
        }
        if expected_payload_bytes > self.payload_arena.capacity() {
            self.payload_arena
                .reserve_exact(expected_payload_bytes - self.payload_arena.len());
        }
        if expected_records > self.slots.capacity() {
            self.slots
                .reserve_exact(expected_records - self.slots.len());
        }
    }

    /// Decompresses all `LZ4` frames from `comp_slab` directly into `self.payload_arena` and
    /// populates `self.slots` in parallel across Rayon worker threads using safe divide-and-conquer
    /// slice splitting and in-cache 75-byte header hops.
    pub(crate) fn decompress_and_index_from_slab_parallel(
        &mut self,
        comp_slab: &CompressedBucketSlab,
        soft_max_bytes: usize,
    ) -> anyhow::Result<()> {
        self.prepare_for_bucket(
            comp_slab.uncomp_total_bytes,
            comp_slab.total_records,
            soft_max_bytes,
        );
        if comp_slab.uncomp_total_bytes == 0 {
            anyhow::ensure!(
                comp_slab.frames.is_empty() && comp_slab.total_records == 0,
                "Empty bucket uncompressed total with non-empty frames ({}) or records ({})",
                comp_slab.frames.len(),
                comp_slab.total_records
            );
            self.payload_arena.clear();
            self.slots.clear();
            self.rebuild_prefix_directory();
            return Ok(());
        }
        self.payload_arena.resize(comp_slab.uncomp_total_bytes, 0);
        self.slots
            .resize(comp_slab.total_records, bytemuck::Zeroable::zeroed());
        decompress_and_index_lz4_frames_dc(
            &comp_slab.raw_bytes,
            &comp_slab.frames,
            0,
            0,
            &mut self.payload_arena,
            &mut self.slots,
        )
    }

    /// Populates the direct $O(1)$ `ordinal_spans` directory (`INV-INGEST-DIRECT-ORDINAL-ARENA`)
    /// from `self.slots` in a single linear pass without radix sorting or prefix directory building.
    ///
    /// First-wins semantics are preserved (`ordinal_spans[ord] == 0`) if duplicate sequence rows exist.
    pub(crate) fn index_by_ordinal(&mut self, ordinal_count: usize) {
        self.ordinal_spans.clear();
        self.ordinal_spans.resize(ordinal_count, 0);
        for slot in &self.slots {
            let ord = slot.mid.0 as usize;
            if let Some(cell) = self.ordinal_spans.get_mut(ord)
                && *cell == 0
            {
                *cell = slot.raw_span;
            }
        }
    }

    /// Sorts `self.slots` by `(mid, offset)` using linear-time $O(N)$ stable radix sort, deduplicates any
    /// duplicate `mid` rows deterministically, and builds the 65,536-entry prefix directory in a
    /// single linear pass.
    #[cfg(test)]
    pub(crate) fn sort_and_build_prefix_directory(&mut self) {
        if !self.slots.is_sorted_by_key(|s| (s.mid, s.offset())) {
            pvault_core::sort::stable_radix_sort_by_u32_key(&mut self.slots, |s| s.mid.0);
        }
        let has_dups = self.slots.windows(2).any(|w| w[0].mid == w[1].mid);
        if has_dups {
            self.slots.dedup_by(|a, b| {
                if a.mid == b.mid {
                    *b = *a;
                    true
                } else {
                    false
                }
            });
        }
        self.rebuild_prefix_directory();
    }

    pub(crate) fn rebuild_prefix_directory(&mut self) {
        self.prefix_offsets.clear();
        if self.slots.len() <= ARENA_DIRECT_BINARY_SEARCH_MAX_SLOTS {
            self.prefix_shift = 13;
            return;
        }
        let Some(last_slot) = self.slots.last() else {
            self.prefix_shift = 13;
            return;
        };
        let num_buckets = (self.slots.len() / 8)
            .next_power_of_two()
            .clamp(64, ARENA_PREFIX_BUCKETS);
        self.prefix_offsets.resize(num_buckets + 1, 0);
        let shift = compute_arena_prefix_shift(last_slot.mid.0, num_buckets);
        self.prefix_shift = shift;
        if self.slots.len() >= ARENA_PREFIX_BUCKETS && self.slots.is_sorted_by_key(|s| s.mid) {
            let slots = &self.slots[..];
            self.prefix_offsets[1..=num_buckets]
                .par_chunks_mut(4096)
                .enumerate()
                .for_each(|(chunk_idx, out_chunk)| {
                    let p_start = chunk_idx * 4096;
                    let p_end = p_start + out_chunk.len();
                    let mut cur_slot = slots
                        .partition_point(|s| arena_prefix_idx(s.mid, shift, num_buckets) < p_start);
                    let slot_end = if p_end >= num_buckets {
                        slots.len()
                    } else {
                        slots.partition_point(|s| {
                            arena_prefix_idx(s.mid, shift, num_buckets) < p_end
                        })
                    };
                    for (local_i, out_val) in out_chunk.iter_mut().enumerate() {
                        let p = p_start + local_i;
                        while cur_slot < slot_end
                            && arena_prefix_idx(slots[cur_slot].mid, shift, num_buckets) <= p
                        {
                            cur_slot += 1;
                        }
                        #[expect(
                            clippy::cast_possible_truncation,
                            reason = "Bucket slot count is bounded well below u32::MAX"
                        )]
                        {
                            *out_val = cur_slot as u32;
                        }
                    }
                });
            return;
        }
        for slot in &self.slots {
            let p = arena_prefix_idx(slot.mid, shift, num_buckets);
            self.prefix_offsets[p + 1] += 1;
        }
        let mut running = 0u32;
        for off in &mut self.prefix_offsets {
            running += *off;
            *off = running;
        }
    }

    #[inline]
    pub(crate) fn get_raw_record(&self, mid: MemberSeqId) -> Option<&[u8]> {
        if !self.ordinal_spans.is_empty() {
            let raw_span = *self.ordinal_spans.get(mid.0 as usize)?;
            let span = PackedRecordSpan::from_raw_u64(raw_span)?;
            let s = usize::try_from(span.offset()).ok()?;
            let e = s.checked_add(span.byte_len())?;
            return self.payload_arena.get(s..e);
        }
        let window = if self.prefix_offsets.len() > 1 {
            let num_buckets = self.prefix_offsets.len() - 1;
            let p = arena_prefix_idx(mid, self.prefix_shift, num_buckets);
            let start = self.prefix_offsets[p] as usize;
            let end = self.prefix_offsets[p + 1] as usize;
            self.slots.get(start..end)?
        } else {
            &self.slots[..]
        };
        let idx = window.binary_search_by_key(&mid, |s| s.mid).ok()?;
        let span = window[idx].span()?;
        let s = usize::try_from(span.offset()).ok()?;
        let e = s.checked_add(span.byte_len())?;
        self.payload_arena.get(s..e)
    }
}
