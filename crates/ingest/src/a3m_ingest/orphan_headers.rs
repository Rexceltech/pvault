//! Lockstep Header Channel Streaming & Out-of-Order Orphan Header Spool (`pvault_ingest::a3m_ingest::orphan_headers`).

use super::fasta_tsv::FlatHeaderSpan;
use super::quartet_types::{
    CompactIdIndex, IndexSpoolWriter8B, KeyedRecordStream, MemberSeqId, MmapCompactIndex,
    PackedHeaderSpan, RollingFadviseArenaWriter, SpanSlot, resolve_tax_mapping_path,
};
use super::{
    BorrowedHeaderView, ORPHAN_HEADER_IN_MEM_LIMIT, parse_ascii_u32, parse_fasta_header_view,
    resolve_header_tax_id, split_fasta_header_tokens,
};
use pvault_core::types::TaxId;
use pvault_storage::writer::clamp_str_to_u16_char_boundary;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;

/// 16-byte parsed header entry inside a streamed [`HeaderStreamBatch`].
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub(crate) struct HeaderBatchEntry {
    pub(crate) mid: u32,
    pub(crate) byte_start: u32,
    pub(crate) acc_len: u16,
    pub(crate) desc_len: u16,
    pub(crate) tax_id: Option<TaxId>,
}

/// Chunk of parsed headers streamed from the `_h.tsv` producer thread to the `_seq.tsv` unified merger thread.
pub(crate) struct HeaderStreamBatch {
    pub(crate) entries: Vec<HeaderBatchEntry>,
    pub(crate) arena: String,
    max_entries: usize,
    max_bytes: usize,
}

impl HeaderStreamBatch {
    fn new() -> Self {
        let trigger = pvault_storage::config::PvaultResourceConfig::global()
            .ingest
            .orphan_header_trigger();
        let max_entries = trigger.max_items.get();
        let max_bytes = trigger.max_bytes.as_usize();
        Self {
            entries: Vec::with_capacity(max_entries.min(65_536)),
            arena: String::with_capacity(max_bytes.min(16 * 1024 * 1024)),
            max_entries,
            max_bytes,
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline]
    fn should_flush(&self) -> bool {
        self.entries.len() >= self.max_entries || self.arena.len() >= self.max_bytes
    }

    #[inline]
    pub(crate) fn view(&self, idx: usize) -> BorrowedHeaderView<'_> {
        let e = self.entries[idx];
        let s = e.byte_start as usize;
        let ae = s + usize::from(e.acc_len);
        let de = ae + usize::from(e.desc_len);
        let acc = self.arena.get(s..ae).unwrap_or("");
        let desc = self.arena.get(ae..de).unwrap_or("");
        BorrowedHeaderView {
            accession: acc,
            description: desc,
            tax_id: e.tax_id,
            pre_meta: None,
        }
    }
}

pub(crate) fn stream_headers_to_channel(
    header_path: &Path,
    tx: &std::sync::mpsc::SyncSender<anyhow::Result<HeaderStreamBatch>>,
) {
    stream_headers_to_channel_with_mode(header_path, tx, false);
}

/// Streams `_h.tsv` headers while deferring `TaxId` extraction and `PreDecomposedMemberMeta`
/// decomposition to the 8 Rayon workers in `flush_pass2_batch`.
pub(crate) fn stream_headers_to_channel_deferred(
    header_path: &Path,
    tx: &std::sync::mpsc::SyncSender<anyhow::Result<HeaderStreamBatch>>,
) {
    stream_headers_to_channel_with_mode(header_path, tx, true);
}

/// `MMseqs2` `Parameters::DBTYPE_OMIT_FILE` / `TAXM` binary taxonomy mapping magic (`0x0c170013` LE).
pub(crate) const MMSEQS_DBTYPE_TAXM: u32 = 0x0c17_0013;

const TAXM_EVICT_WINDOW_BYTES: usize = 64 * 1024 * 1024;

/// 8-byte `#[repr(C)]` `Pod` binary record in an `MMseqs2` `*_mapping` file (`TAXM` `0x0c170013`).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct RawTaxmEntry {
    pub(crate) mid_le: u32,
    pub(crate) tax_id_le: u32,
}

const _: () = assert!(core::mem::size_of::<RawTaxmEntry>() == 8);

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct BinaryTaxmHeaderSpec {
    header_offset: usize,
    entries: usize,
}

fn classify_taxm_mapping(
    map_path: &Path,
    file_len: u64,
    head: &[u8],
) -> anyhow::Result<Option<BinaryTaxmHeaderSpec>> {
    if file_len == 0 {
        return Ok(None);
    }
    if let Some(first4) = head.get(..4)
        && u32::from_le_bytes([first4[0], first4[1], first4[2], first4[3]]) == MMSEQS_DBTYPE_TAXM
    {
        if file_len < 5 || !(file_len - 5).is_multiple_of(8) {
            anyhow::bail!(
                "Truncated MMseqs2 binary TAXM mapping file '{}' ({} bytes: (len - 5) is not a multiple of 8)",
                map_path.display(),
                file_len
            );
        }
        return Ok(Some(BinaryTaxmHeaderSpec {
            header_offset: 5,
            entries: usize::try_from((file_len - 5) / 8)?,
        }));
    }

    let mut dbtype_os = map_path.as_os_str().to_os_string();
    dbtype_os.push(".dbtype");
    let dbtype_path = std::path::PathBuf::from(dbtype_os);
    let has_taxm_dbtype = std::fs::read(&dbtype_path)
        .ok()
        .and_then(|bytes| {
            let first4 = bytes.get(..4)?;
            Some(
                u32::from_le_bytes([first4[0], first4[1], first4[2], first4[3]])
                    == MMSEQS_DBTYPE_TAXM,
            )
        })
        .unwrap_or(false);

    if has_taxm_dbtype {
        if !file_len.is_multiple_of(8) {
            anyhow::bail!(
                "Truncated MMseqs2 binary TAXM mapping file '{}' ({} bytes: len is not a multiple of 8)",
                map_path.display(),
                file_len
            );
        }
        return Ok(Some(BinaryTaxmHeaderSpec {
            header_offset: 0,
            entries: usize::try_from(file_len / 8)?,
        }));
    }

    if file_len.is_multiple_of(8) && head.contains(&0) {
        return Ok(Some(BinaryTaxmHeaderSpec {
            header_offset: 0,
            entries: usize::try_from(file_len / 8)?,
        }));
    }
    Ok(None)
}

#[inline]
fn decode_taxm_entry_at(
    mmap: &memmap2::Mmap,
    header_offset: usize,
    idx: usize,
) -> Option<RawTaxmEntry> {
    let byte_off = header_offset.checked_add(idx.checked_mul(8)?)?;
    let s = mmap.get(byte_off..byte_off + 8)?;
    Some(RawTaxmEntry {
        mid_le: u32::from_le_bytes([s[0], s[1], s[2], s[3]]).to_le(),
        tax_id_le: u32::from_le_bytes([s[4], s[5], s[6], s[7]]).to_le(),
    })
}

#[inline]
fn lookup_binary_taxm_by_mid(
    mmap: &memmap2::Mmap,
    header_offset: usize,
    entries: usize,
    target_mid: u32,
) -> Option<TaxId> {
    let direct_idx = target_mid as usize;
    if direct_idx < entries
        && let Some(e) = decode_taxm_entry_at(mmap, header_offset, direct_idx)
        && u32::from_le(e.mid_le) == target_mid
    {
        return Some(u32::from_le(e.tax_id_le))
            .filter(|&v| v > 0)
            .and_then(TaxId::new);
    }
    let end_byte = header_offset.checked_add(entries.checked_mul(8)?)?;
    let (chunks, _) = mmap.get(header_offset..end_byte)?.as_chunks::<8>();
    let pos = chunks
        .binary_search_by_key(&target_mid, |c| {
            u32::from_le_bytes([c[0], c[1], c[2], c[3]])
        })
        .ok()?;
    let c = &chunks[pos];
    Some(u32::from_le_bytes([c[4], c[5], c[6], c[7]]))
        .filter(|&v| v > 0)
        .and_then(TaxId::new)
}

/// Random-access taxonomy mapping table used by [`super::cigar_batch::DirectFfindexCorpus`].
pub(crate) enum TaxMappingLookup {
    BinaryTaxmMmap {
        mmap: memmap2::Mmap,
        header_offset: usize,
        entries: usize,
    },
    AsciiMap(std::collections::HashMap<u32, TaxId>),
}

impl TaxMappingLookup {
    pub(crate) fn open_optional(path_in_dir: &Path) -> anyhow::Result<Option<Self>> {
        let Some(map_path) = resolve_tax_mapping_path(path_in_dir) else {
            return Ok(None);
        };
        let file = File::open(&map_path)?;
        let file_len = file.metadata()?.len();
        if file_len == 0 {
            return Ok(None);
        }
        #[expect(
            unsafe_code,
            reason = "read-only mmap over immutable MMseqs2 _mapping file"
        )]
        // SAFETY: `file` is an immutable on-disk `_mapping` input file opened read-only.
        let mmap = unsafe { memmap2::Mmap::map(&file)? };
        let head_end = mmap.len().min(16);
        if let Some(spec) = classify_taxm_mapping(&map_path, file_len, &mmap[..head_end])? {
            return Ok(Some(Self::BinaryTaxmMmap {
                header_offset: spec.header_offset,
                entries: spec.entries,
                mmap,
            }));
        }
        drop(mmap);
        let mut stream = KeyedRecordStream::open(&map_path)?;
        let mut map = std::collections::HashMap::new();
        while let Some((mid, payload)) = stream.next_record()? {
            if let Some(tax) = parse_ascii_u32(payload)
                .filter(|&v| v > 0)
                .and_then(TaxId::new)
            {
                map.insert(mid, tax);
            }
        }
        Ok(Some(Self::AsciiMap(map)))
    }

    #[inline]
    pub(crate) fn lookup_by_mid(&self, target_mid: u32) -> Option<TaxId> {
        match self {
            Self::BinaryTaxmMmap {
                mmap,
                header_offset,
                entries,
            } => lookup_binary_taxm_by_mid(mmap, *header_offset, *entries, target_mid),
            Self::AsciiMap(map) => map.get(&target_mid).copied(),
        }
    }
}

/// Closed sum type for sequential lockstep `MMseqs2` `_mapping` streams (`Plan §1.2`).
pub(crate) enum TaxMappingBackend {
    BinaryTaxmMmap {
        file: File,
        mmap: memmap2::Mmap,
        header_offset: usize,
        entries: usize,
        cursor: usize,
        evicted_bytes: usize,
    },
    AsciiTsv {
        stream: KeyedRecordStream,
        peeked: Option<(u32, Option<TaxId>)>,
    },
}

pub(crate) struct TaxMappingStream {
    backend: TaxMappingBackend,
}

impl TaxMappingStream {
    pub(crate) fn open_optional(header_path: &Path) -> anyhow::Result<Option<Self>> {
        let Some(map_path) = resolve_tax_mapping_path(header_path) else {
            return Ok(None);
        };
        let file = File::open(&map_path)?;
        let file_len = file.metadata()?.len();
        if file_len == 0 {
            return Ok(None);
        }
        #[expect(
            unsafe_code,
            reason = "read-only mmap over immutable MMseqs2 _mapping file"
        )]
        // SAFETY: `file` is an immutable on-disk `_mapping` input file opened read-only.
        let mmap = unsafe { memmap2::Mmap::map(&file)? };
        let head_end = mmap.len().min(16);
        if let Some(spec) = classify_taxm_mapping(&map_path, file_len, &mmap[..head_end])? {
            let _ = mmap.advise(memmap2::Advice::Sequential);
            return Ok(Some(Self {
                backend: TaxMappingBackend::BinaryTaxmMmap {
                    header_offset: spec.header_offset,
                    entries: spec.entries,
                    file,
                    mmap,
                    cursor: 0,
                    evicted_bytes: 0,
                },
            }));
        }
        drop(mmap);
        let stream = KeyedRecordStream::open(&map_path)?;
        Ok(Some(Self {
            backend: TaxMappingBackend::AsciiTsv {
                stream,
                peeked: None,
            },
        }))
    }

    pub(crate) fn lookup_lockstep(&mut self, target_mid: u32) -> Option<TaxId> {
        match &mut self.backend {
            TaxMappingBackend::BinaryTaxmMmap {
                file,
                mmap,
                header_offset,
                entries,
                cursor,
                evicted_bytes,
            } => {
                while *cursor < *entries {
                    let Some(entry) = decode_taxm_entry_at(mmap, *header_offset, *cursor) else {
                        break;
                    };
                    let mid = u32::from_le(entry.mid_le);
                    let tax = Some(u32::from_le(entry.tax_id_le))
                        .filter(|&v| v > 0)
                        .and_then(TaxId::new);
                    let cur_byte = header_offset.saturating_add((*cursor) * 8);
                    if cur_byte.saturating_sub(*evicted_bytes) >= TAXM_EVICT_WINDOW_BYTES {
                        let page_end = cur_byte & !4095;
                        if page_end > *evicted_bytes {
                            pvault_storage::spool::advise_dontneed_range(
                                file,
                                *evicted_bytes as u64,
                                (page_end - *evicted_bytes) as u64,
                            );
                            *evicted_bytes = page_end;
                        }
                    }
                    match mid.cmp(&target_mid) {
                        std::cmp::Ordering::Less => {
                            *cursor += 1;
                        }
                        std::cmp::Ordering::Equal => {
                            *cursor += 1;
                            return tax;
                        }
                        std::cmp::Ordering::Greater => {
                            return lookup_binary_taxm_by_mid(
                                mmap,
                                *header_offset,
                                *entries,
                                target_mid,
                            );
                        }
                    }
                }
                lookup_binary_taxm_by_mid(mmap, *header_offset, *entries, target_mid)
            }
            TaxMappingBackend::AsciiTsv { stream, peeked } => loop {
                if let Some((mid, tax)) = *peeked {
                    if mid == target_mid {
                        *peeked = None;
                        return tax;
                    } else if mid > target_mid {
                        return None;
                    }
                    *peeked = None;
                }
                let Ok(Some((mid, payload))) = stream.next_record() else {
                    return None;
                };
                let tax = parse_ascii_u32(payload)
                    .filter(|&v| v > 0)
                    .and_then(TaxId::new);
                if mid == target_mid {
                    return tax;
                } else if mid > target_mid {
                    *peeked = Some((mid, tax));
                    return None;
                }
            },
        }
    }
}

fn stream_headers_to_channel_with_mode(
    header_path: &Path,
    tx: &std::sync::mpsc::SyncSender<anyhow::Result<HeaderStreamBatch>>,
    defer_tax_id: bool,
) {
    let run = || -> anyhow::Result<()> {
        let mut reader = KeyedRecordStream::open(header_path)?;
        let mut tax_mapping = TaxMappingStream::open_optional(header_path)?;
        let mut batch = HeaderStreamBatch::new();
        while let Some((mid, hdr_bytes)) = reader.next_record()? {
            let mapped_tax = tax_mapping.as_mut().and_then(|m| m.lookup_lockstep(mid));
            let Ok(hdr_str) = std::str::from_utf8(hdr_bytes) else {
                continue;
            };
            let (accession, description, mut tax_id) = if defer_tax_id {
                let (acc, desc) = split_fasta_header_tokens(hdr_str);
                let deferred_tax =
                    if mapped_tax.is_some() && !desc.contains("OX=") && !desc.contains("TaxID=") {
                        mapped_tax
                    } else {
                        None
                    };
                (acc, desc, deferred_tax)
            } else {
                let view = parse_fasta_header_view(hdr_str);
                (view.accession, view.description, view.tax_id.or(mapped_tax))
            };
            let mut acc_owned;
            let desc_ref = description;
            let acc_ref = if pvault_storage::metadata::global_uniprot_reference().is_some() {
                acc_owned = accession.to_string();
                pvault_storage::metadata::enrich_member_header_in_place(
                    &mut acc_owned,
                    desc_ref,
                    &mut tax_id,
                );
                acc_owned.as_str()
            } else {
                accession
            };
            let (acc_str, acc_len) = clamp_str_to_u16_char_boundary(acc_ref);
            let (desc_str, desc_len) = clamp_str_to_u16_char_boundary(desc_ref);
            let row_bytes = usize::from(acc_len) + usize::from(desc_len);
            if !batch.is_empty()
                && (batch.should_flush()
                    || u32::try_from(batch.arena.len().saturating_add(row_bytes)).is_err())
            {
                let finished = std::mem::replace(&mut batch, HeaderStreamBatch::new());
                if tx.send(Ok(finished)).is_err() {
                    return Ok(());
                }
            }
            let byte_start = u32::try_from(batch.arena.len()).unwrap_or(0);
            batch.arena.push_str(acc_str);
            batch.arena.push_str(desc_str);
            batch.entries.push(HeaderBatchEntry {
                mid,
                byte_start,
                acc_len,
                desc_len,
                tax_id,
            });
        }
        if !batch.is_empty() {
            let _ = tx.send(Ok(batch));
        }
        Ok(())
    };
    if let Err(e) = run() {
        let _ = tx.send(Err(e));
    }
}

/// Auxiliary store for headers that did not arrive in lockstep order with `_seq.tsv`.
pub(crate) enum OrphanHeaderBuilder {
    InMemory {
        arena: String,
        spans: Vec<FlatHeaderSpan>,
        id_index: CompactIdIndex,
    },
    DiskSpool {
        arena_writer: RollingFadviseArenaWriter,
        index_writer: IndexSpoolWriter8B,
        row_scratch: Vec<u8>,
    },
}

pub(crate) enum OrphanHeaderStore {
    Empty,
    InMemory {
        arena: String,
        spans: Vec<FlatHeaderSpan>,
        id_index: CompactIdIndex,
    },
    DiskSpool {
        arena_file: File,
        arena_len: u64,
        index: MmapCompactIndex,
    },
}

impl OrphanHeaderBuilder {
    pub(crate) fn new() -> Self {
        Self::InMemory {
            arena: String::new(),
            spans: Vec::new(),
            id_index: CompactIdIndex::with_capacity(0),
        }
    }

    fn write_disk_record(
        arena_writer: &mut RollingFadviseArenaWriter,
        index_writer: &mut IndexSpoolWriter8B,
        row_scratch: &mut Vec<u8>,
        mid: u32,
        acc_bytes: &[u8],
        desc_bytes: &[u8],
        tax_id: Option<TaxId>,
    ) -> anyhow::Result<()> {
        let acc_len = u16::try_from(acc_bytes.len()).unwrap_or(u16::MAX);
        let desc_len = u16::try_from(desc_bytes.len()).unwrap_or(u16::MAX);
        let offset = arena_writer.arena_len();
        let total_len = 8 + usize::from(acc_len) + usize::from(desc_len);
        row_scratch.clear();
        row_scratch.reserve(total_len);
        row_scratch.extend_from_slice(&tax_id.map_or(0u32, TaxId::get).to_le_bytes());
        row_scratch.extend_from_slice(&acc_len.to_le_bytes());
        row_scratch.extend_from_slice(&desc_len.to_le_bytes());
        row_scratch.extend_from_slice(&acc_bytes[..usize::from(acc_len)]);
        row_scratch.extend_from_slice(&desc_bytes[..usize::from(desc_len)]);
        arena_writer.write_all(row_scratch)?;
        let span = PackedHeaderSpan::new(offset, total_len)?;
        index_writer.write_entry(mid, span.to_le_bytes())
    }

    pub(crate) fn insert(
        &mut self,
        mid: u32,
        view: BorrowedHeaderView<'_>,
        spool_dir: &Path,
    ) -> anyhow::Result<()> {
        let resolved_tax_id = view
            .tax_id
            .or_else(|| resolve_header_tax_id(view.accession, view.description));
        let (acc_str, acc_len) = clamp_str_to_u16_char_boundary(view.accession);
        let (desc_str, desc_len) = clamp_str_to_u16_char_boundary(view.description);
        let row_bytes = usize::from(acc_len) + usize::from(desc_len);

        if let Self::InMemory {
            arena,
            spans,
            id_index,
        } = self
        {
            let projected = arena
                .len()
                .saturating_add(row_bytes)
                .saturating_add((spans.len() + 1).saturating_mul(16))
                .saturating_add(id_index.byte_footprint());
            if projected > ORPHAN_HEADER_IN_MEM_LIMIT {
                let mut arena_writer = RollingFadviseArenaWriter::create(spool_dir)?;
                let mut index_writer = IndexSpoolWriter8B::create(spool_dir)?;
                let mut row_scratch = Vec::with_capacity(512);
                let arena_bytes = arena.as_bytes();
                for (id, span_idx) in id_index.sorted_entries() {
                    let sp = spans[span_idx];
                    if sp.acc_len > 0 {
                        #[expect(
                            clippy::cast_possible_truncation,
                            reason = "in-memory arena offset came from String::len() (usize)"
                        )]
                        let as_ = sp.acc_start as usize;
                        let ae = as_ + usize::from(sp.acc_len);
                        let de = ae + usize::from(sp.desc_len);
                        Self::write_disk_record(
                            &mut arena_writer,
                            &mut index_writer,
                            &mut row_scratch,
                            id,
                            &arena_bytes[as_..ae],
                            &arena_bytes[ae..de],
                            sp.tax_id,
                        )?;
                    }
                }
                *self = Self::DiskSpool {
                    arena_writer,
                    index_writer,
                    row_scratch,
                };
            }
        }

        match self {
            Self::InMemory {
                arena,
                spans,
                id_index,
            } => {
                let acc_start = arena.len() as u64;
                arena.push_str(acc_str);
                arena.push_str(desc_str);
                let slot = SpanSlot::from_index(spans.len())?;
                spans.push(FlatHeaderSpan {
                    acc_start,
                    acc_len,
                    desc_len,
                    tax_id: resolved_tax_id,
                });
                id_index.insert(MemberSeqId(mid), slot);
                Ok(())
            }
            Self::DiskSpool {
                arena_writer,
                index_writer,
                row_scratch,
            } => Self::write_disk_record(
                arena_writer,
                index_writer,
                row_scratch,
                mid,
                acc_str.as_bytes(),
                desc_str.as_bytes(),
                resolved_tax_id,
            ),
        }
    }

    #[inline]
    pub(crate) fn get_in_memory(&self, mid: MemberSeqId) -> Option<BorrowedHeaderView<'_>> {
        if let Self::InMemory {
            arena,
            spans,
            id_index,
        } = self
        {
            let span_idx = id_index.get(mid)?;
            let h = spans.get(span_idx)?;
            if h.acc_len == 0 {
                return None;
            }
            let as_ = usize::try_from(h.acc_start).ok()?;
            let ae = as_ + usize::from(h.acc_len);
            let de = ae + usize::from(h.desc_len);
            let acc = arena.get(as_..ae)?;
            let desc = arena.get(ae..de)?;
            Some(BorrowedHeaderView {
                accession: acc,
                description: desc,
                tax_id: h.tax_id,
                pre_meta: None,
            })
        } else {
            None
        }
    }

    pub(crate) fn finish(self) -> anyhow::Result<OrphanHeaderStore> {
        match self {
            Self::InMemory {
                arena,
                spans,
                id_index,
            } => {
                if spans.is_empty() {
                    Ok(OrphanHeaderStore::Empty)
                } else {
                    Ok(OrphanHeaderStore::InMemory {
                        arena,
                        spans,
                        id_index,
                    })
                }
            }
            Self::DiskSpool {
                arena_writer,
                index_writer,
                ..
            } => {
                let (arena_file, arena_len) = arena_writer.finish()?;
                let index = index_writer.finish_mmap()?;
                Ok(OrphanHeaderStore::DiskSpool {
                    arena_file,
                    arena_len,
                    index,
                })
            }
        }
    }
}

impl OrphanHeaderStore {
    pub(crate) fn resolve_borrowed<'a>(
        &'a self,
        mid: MemberSeqId,
        scratch: &'a mut Vec<u8>,
    ) -> anyhow::Result<Option<BorrowedHeaderView<'a>>> {
        match self {
            Self::Empty => Ok(None),
            Self::InMemory {
                arena,
                spans,
                id_index,
            } => {
                let Some(span_idx) = id_index.get(mid) else {
                    return Ok(None);
                };
                let Some(h) = spans.get(span_idx) else {
                    return Ok(None);
                };
                if h.acc_len == 0 {
                    return Ok(None);
                }
                let as_ = usize::try_from(h.acc_start).unwrap_or(0);
                let ae = as_ + usize::from(h.acc_len);
                let de = ae + usize::from(h.desc_len);
                let acc = arena.get(as_..ae).unwrap_or("");
                let desc = arena.get(ae..de).unwrap_or("");
                Ok(Some(BorrowedHeaderView {
                    accession: acc,
                    description: desc,
                    tax_id: h.tax_id,
                    pre_meta: None,
                }))
            }
            Self::DiskSpool {
                arena_file,
                arena_len,
                index,
            } => {
                let Some(span) = index.get_header_span(mid) else {
                    return Ok(None);
                };
                let offset = span.offset();
                let byte_len = span.byte_len();
                if byte_len < 8
                    || offset
                        .checked_add(byte_len as u64)
                        .is_none_or(|e| e > *arena_len)
                {
                    return Ok(None);
                }
                scratch.resize(byte_len, 0);
                arena_file.read_exact_at(scratch, offset)?;
                let tax_raw = u32::from_le_bytes([scratch[0], scratch[1], scratch[2], scratch[3]]);
                let acc_len = usize::from(u16::from_le_bytes([scratch[4], scratch[5]]));
                let desc_len = usize::from(u16::from_le_bytes([scratch[6], scratch[7]]));
                if acc_len == 0 || 8 + acc_len + desc_len > byte_len {
                    return Ok(None);
                }
                let acc = std::str::from_utf8(&scratch[8..8 + acc_len]).unwrap_or("");
                let desc = std::str::from_utf8(&scratch[8 + acc_len..8 + acc_len + desc_len])
                    .unwrap_or("");
                Ok(Some(BorrowedHeaderView {
                    accession: acc,
                    description: desc,
                    tax_id: (tax_raw > 0).then(|| TaxId::new(tax_raw)).flatten(),
                    pre_meta: None,
                }))
            }
        }
    }
}

/// Cursor over the `_h.tsv` batch channel that pairs lockstep headers in $O(1)$ and stashes any out-of-order headers.
pub(crate) struct HeaderStreamCursor {
    rx: std::sync::mpsc::Receiver<anyhow::Result<HeaderStreamBatch>>,
    cur_batch: Option<HeaderStreamBatch>,
    cur_idx: usize,
    eof: bool,
}

impl HeaderStreamCursor {
    pub(crate) fn new(rx: std::sync::mpsc::Receiver<anyhow::Result<HeaderStreamBatch>>) -> Self {
        Self {
            rx,
            cur_batch: None,
            cur_idx: 0,
            eof: false,
        }
    }

    fn ensure_front(&mut self) -> anyhow::Result<Option<u32>> {
        loop {
            if let Some(batch) = &self.cur_batch {
                if self.cur_idx < batch.entries.len() {
                    return Ok(Some(batch.entries[self.cur_idx].mid));
                }
                self.cur_batch = None;
                self.cur_idx = 0;
            }
            if self.eof {
                return Ok(None);
            }
            match self.rx.recv() {
                Ok(Ok(next_batch)) => {
                    self.cur_batch = Some(next_batch);
                    self.cur_idx = 0;
                }
                Ok(Err(e)) => return Err(e),
                Err(_) => {
                    self.eof = true;
                    return Ok(None);
                }
            }
        }
    }

    /// Zero-allocation header cursor match: invokes `on_header(front_mid, view, is_equal)` while `front_mid <= seq_mid`.
    pub(crate) fn match_or_stash_each<F>(
        &mut self,
        seq_mid: u32,
        mut on_header: F,
    ) -> anyhow::Result<bool>
    where
        F: FnMut(u32, BorrowedHeaderView<'_>, bool) -> anyhow::Result<()>,
    {
        while let Some(front_mid) = self.ensure_front()? {
            match front_mid.cmp(&seq_mid) {
                std::cmp::Ordering::Equal => {
                    let batch = self
                        .cur_batch
                        .as_ref()
                        .ok_or_else(|| anyhow::anyhow!("Missing current header batch"))?;
                    let view = batch.view(self.cur_idx);
                    self.cur_idx += 1;
                    on_header(front_mid, view, true)?;
                    return Ok(true);
                }
                std::cmp::Ordering::Less => {
                    let batch = self
                        .cur_batch
                        .as_ref()
                        .ok_or_else(|| anyhow::anyhow!("Missing current header batch"))?;
                    let view = batch.view(self.cur_idx);
                    on_header(front_mid, view, false)?;
                    self.cur_idx += 1;
                }
                std::cmp::Ordering::Greater => break,
            }
        }
        Ok(false)
    }

    /// Zero-allocation header cursor match: appends matched
    /// `accession` and `description` bytes directly into `staged_bytes` and returns `(acc_len, desc_len, tax_id)`.
    pub(crate) fn append_matching_or_stash_into<F>(
        &mut self,
        seq_mid: u32,
        staged_bytes: &mut Vec<u8>,
        mut on_stash: F,
    ) -> anyhow::Result<Option<(u16, u16, Option<TaxId>)>>
    where
        F: FnMut(u32, BorrowedHeaderView<'_>) -> anyhow::Result<()>,
    {
        let mut matched = None;
        self.match_or_stash_each(seq_mid, |front_mid, view, is_equal| {
            if is_equal {
                let (acc_str, acc_len) = clamp_str_to_u16_char_boundary(view.accession);
                let (desc_str, desc_len) = clamp_str_to_u16_char_boundary(view.description);
                staged_bytes.extend_from_slice(acc_str.as_bytes());
                staged_bytes.extend_from_slice(desc_str.as_bytes());
                matched = Some((acc_len, desc_len, view.tax_id));
                Ok(())
            } else {
                on_stash(front_mid, view)
            }
        })?;
        Ok(matched)
    }

    pub(crate) fn drain_remaining<F>(&mut self, mut on_header: F) -> anyhow::Result<()>
    where
        F: FnMut(u32, BorrowedHeaderView<'_>) -> anyhow::Result<()>,
    {
        while let Some(front_mid) = self.ensure_front()? {
            let batch = self
                .cur_batch
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("Missing current header batch"))?;
            let view = batch.view(self.cur_idx);
            on_header(front_mid, view)?;
            self.cur_idx += 1;
        }
        Ok(())
    }
}
