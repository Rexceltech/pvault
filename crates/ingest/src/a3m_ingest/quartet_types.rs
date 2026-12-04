//! 4-File `ColabFold` Quartet Domain Types, Compact Indices, and Unified Record Codec
//! (`pvault_ingest::a3m_ingest::quartet_types`).

use super::{
    BorrowedHeaderView, BufferedFileStream, DEFAULT_MAX_DENSE_MEM_ID,
    DEFAULT_MAX_IN_MEMORY_ARENA_BYTES, has_ext_ci, open_buffered_stream, packed_5bit_byte_len,
    parse_ascii_u32, trim_ascii_slice,
};
use core::cell::Cell;
use core::num::{NonZeroU16, NonZeroU32, NonZeroU64};
use memmap2::{Advice, Mmap};
use pvault_core::packed::{
    pack_residues_5bit_into_vec as pack_residues_5bit,
    unpack_residues_5bit_into_checked as unpack_residues_5bit,
};
use pvault_core::types::{
    PolypeptideSlice, RawSeqBiophys, Residue, SequenceTermini, TaxId, VaultEntityKind,
};
use pvault_storage::metadata::PreDecomposedMemberMeta;
use pvault_storage::spool::BufTempFile;
use std::fs::File;
use std::io::{BufRead, Write};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

/// Maximum canonical IUPAC residue length (`65,535` = `u16::MAX`) representable in a `.pvault`
/// (`PVAULT30`) `RawSeqEntry`, `CompactDeltaOp`, and 1-based [`AccessionRange`](pvault_storage::metadata::accession::AccessionRange).
///
/// Raw quartet sequences with `0` or `> MAX_QUARTET_SEQ_LEN` canonical residues are deterministically
/// skipped across `InMemoryQuartetCorpus`, `DirectFfindexCorpus`, and `UnifiedSpool` without aborting ingestion.
pub const MAX_QUARTET_SEQ_LEN: usize = u16::MAX as usize;

thread_local! {
    static LAST_QUARTET_OVERSIZE_SKIPPED: Cell<u64> = const { Cell::new(0) };
}

/// Returns the number of oversize (`> 65,535` canonical residues) quartet sequences skipped
/// by the most recently completed quartet ingestion run on the calling thread
/// (`INV-INGEST-QUARTET-THREAD-ISOLATION-1`).
#[inline]
#[must_use]
pub fn last_quartet_oversize_skipped_count() -> u64 {
    LAST_QUARTET_OVERSIZE_SKIPPED.with(Cell::get)
}

/// Records the completed quartet run's skipped-oversize sequence count on the calling thread and
/// emits a single summary diagnostic line to `stderr` when `skipped_oversize > 0`.
#[inline]
pub(crate) fn record_quartet_oversize_skipped_summary(skipped_oversize: u64) {
    LAST_QUARTET_OVERSIZE_SKIPPED.with(|cell| cell.set(skipped_oversize));
    if skipped_oversize > 0 {
        eprintln!(
            "[pvault-ingest] quartet ingest skipped {skipped_oversize} sequence(s) exceeding {MAX_QUARTET_SEQ_LEN} canonical residues"
        );
    }
}

/// Shared process-wide test synchronization lock guarding the global
/// `pvault_storage::spool::evict_consumed_source_files_enabled()` flag across all `a3m_ingest`
/// unit test modules (`INV-INGEST-QUARTET-THREAD-ISOLATION-1`).
///
/// Lock hierarchy: always acquire this lock **outer** to `GLOBAL_UNIPROT_REF_INGEST_TEST_LOCK`.
#[cfg(test)]
static GLOBAL_EVICT_SOURCE_TEST_RWLOCK: std::sync::RwLock<()> = std::sync::RwLock::new(());

/// Acquires a shared read guard guaranteeing `evict_consumed_source_files_enabled()` remains
/// `false` while non-evicting quartet unit tests execute concurrently.
#[cfg(test)]
pub(super) fn evict_source_test_read_guard() -> std::sync::RwLockReadGuard<'static, ()> {
    GLOBAL_EVICT_SOURCE_TEST_RWLOCK
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Exclusive RAII guard enabling `evict_consumed_source_files` for a single eviction test while
/// holding the write lock, resetting the flag to `false` strictly before releasing the lock even
/// on panic unwind (`INV-INGEST-QUARTET-THREAD-ISOLATION-1`).
#[cfg(test)]
pub(super) struct EvictSourceTestWriteGuard {
    _write_guard: std::sync::RwLockWriteGuard<'static, ()>,
}

#[cfg(test)]
impl EvictSourceTestWriteGuard {
    pub(super) fn enable() -> Self {
        let write_guard = GLOBAL_EVICT_SOURCE_TEST_RWLOCK
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        pvault_storage::spool::set_evict_consumed_source_files(true);
        Self {
            _write_guard: write_guard,
        }
    }
}

#[cfg(test)]
impl Drop for EvictSourceTestWriteGuard {
    fn drop(&mut self) {
        pvault_storage::spool::set_evict_consumed_source_files(false);
    }
}

/// Closed sum type distinguishing legacy `.tsv`/`.tsv.gz` quartets from prebuilt `MMseqs2`
/// `exprofiledb` `ffindex` quartets (`2503` / `2601` / `2023+`, `INV-INGEST-EXPROFILE-ZERO-EXPAND`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ColabFoldQuartetLayout {
    /// Legacy `2302` / `202108` `.tsv` or `.tsv.gz` 2-column / 12-column streams.
    Tsv {
        header: PathBuf,
        aln: PathBuf,
        seq: PathBuf,
    },
    /// Prebuilt `MMseqs2` `exprofiledb` `ffindex` files (`2503` / `2601` / `2023+`).
    ExprofileFfindex {
        header_data: PathBuf,
        header_index: PathBuf,
        aln_data: PathBuf,
        aln_index: PathBuf,
        seq_data: PathBuf,
        seq_index: PathBuf,
        tax_mapping: Option<PathBuf>,
    },
}

/// Resolved file paths for a 4-file `ColabFold` `tsv2exprofiledb` or `exprofiledb` quartet
/// (`<prefix>_h.tsv[.gz]` / `<prefix>_seq_h`, `<prefix>_aln.tsv[.gz]` / `<prefix>_aln`, `<prefix>_seq.tsv[.gz]` / `<prefix>_seq`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ColabFoldTsvQuartet {
    pub header: PathBuf,
    pub aln: PathBuf,
    pub seq: PathBuf,
}

impl ColabFoldTsvQuartet {
    /// Returns the resolved [`ColabFoldQuartetLayout`] (`Tsv` or `ExprofileFfindex`) for this quartet.
    #[must_use]
    pub fn layout(&self) -> ColabFoldQuartetLayout {
        if let (Some(header_index), Some(aln_index), Some(seq_index)) = (
            ffindex_companion_path(&self.header),
            ffindex_companion_path(&self.aln),
            ffindex_companion_path(&self.seq),
        ) {
            return ColabFoldQuartetLayout::ExprofileFfindex {
                header_data: self.header.clone(),
                header_index,
                aln_data: self.aln.clone(),
                aln_index,
                seq_data: self.seq.clone(),
                seq_index,
                tax_mapping: resolve_tax_mapping_path(&self.aln),
            };
        }
        ColabFoldQuartetLayout::Tsv {
            header: self.header.clone(),
            aln: self.aln.clone(),
            seq: self.seq.clone(),
        }
    }

    /// Returns all resolved regular-file paths participating in this quartet (`Tsv` or `ExprofileFfindex`).
    #[must_use]
    pub fn component_paths(&self) -> Vec<PathBuf> {
        match self.layout() {
            ColabFoldQuartetLayout::Tsv { header, aln, seq } => vec![header, aln, seq],
            ColabFoldQuartetLayout::ExprofileFfindex {
                header_data,
                header_index,
                aln_data,
                aln_index,
                seq_data,
                seq_index,
                tax_mapping,
            } => {
                let mut paths = vec![
                    header_data,
                    header_index,
                    aln_data,
                    aln_index,
                    seq_data,
                    seq_index,
                ];
                if let Some(tm) = tax_mapping {
                    paths.push(tm);
                }
                paths
            }
        }
    }
}

#[inline]
pub(crate) fn append_index_ext(path: &Path) -> PathBuf {
    let mut os = path.as_os_str().to_os_string();
    os.push(".index");
    PathBuf::from(os)
}

#[inline]
pub(crate) fn ffindex_companion_path(data_path: &Path) -> Option<PathBuf> {
    if has_ext_ci(data_path, "tsv") || has_ext_ci(data_path, "gz") {
        return None;
    }
    let idx = append_index_ext(data_path);
    idx.is_file().then_some(idx)
}

pub(crate) fn resolve_tax_mapping_path(path: &Path) -> Option<PathBuf> {
    let dir = path.parent()?;
    let file_name = path.file_name()?.to_str()?;
    let base_stem = strip_colabfold_component_suffix(file_name)?;
    let mapping = dir.join(format!("{base_stem}_mapping"));
    mapping.is_file().then_some(mapping)
}

fn strip_colabfold_component_suffix(file_name: &str) -> Option<&str> {
    let without_gz = file_name
        .strip_suffix(".gz")
        .or_else(|| file_name.strip_suffix(".GZ"))
        .unwrap_or(file_name);
    let without_ext = without_gz
        .strip_suffix(".tsv")
        .or_else(|| without_gz.strip_suffix(".TSV"))
        .or_else(|| without_gz.strip_suffix(".index"))
        .or_else(|| without_gz.strip_suffix(".INDEX"))
        .or_else(|| without_gz.strip_suffix(".dbtype"))
        .or_else(|| without_gz.strip_suffix(".DBTYPE"))
        .unwrap_or(without_gz);
    if without_ext.is_empty() {
        return None;
    }
    let base_stem = without_ext
        .strip_suffix("_seq_h")
        .or_else(|| without_ext.strip_suffix("_aln"))
        .or_else(|| without_ext.strip_suffix("_seq"))
        .or_else(|| without_ext.strip_suffix("_h"))
        .or_else(|| without_ext.strip_suffix("_mapping"))
        .unwrap_or(without_ext);
    (!base_stem.is_empty()).then_some(base_stem)
}

fn find_tsv_variant(dir: &Path, stem: &str, suffix: &str) -> Option<PathBuf> {
    let p1 = dir.join(format!("{stem}{suffix}.tsv"));
    if p1.is_file() {
        return Some(p1);
    }
    let p2 = dir.join(format!("{stem}{suffix}.tsv.gz"));
    if p2.is_file() {
        return Some(p2);
    }
    None
}

fn resolve_quartet_in_dir_by_stem(dir: &Path, base_stem: &str) -> Option<ColabFoldTsvQuartet> {
    let ff_header = dir.join(format!("{base_stem}_seq_h"));
    let ff_aln = dir.join(format!("{base_stem}_aln"));
    let ff_seq = dir.join(format!("{base_stem}_seq"));
    if ff_header.is_file()
        && append_index_ext(&ff_header).is_file()
        && ff_aln.is_file()
        && append_index_ext(&ff_aln).is_file()
        && ff_seq.is_file()
        && append_index_ext(&ff_seq).is_file()
    {
        return Some(ColabFoldTsvQuartet {
            header: ff_header,
            aln: ff_aln,
            seq: ff_seq,
        });
    }
    let header = find_tsv_variant(dir, base_stem, "_h")?;
    let aln = find_tsv_variant(dir, base_stem, "_aln")?;
    let seq = find_tsv_variant(dir, base_stem, "_seq")?;
    Some(ColabFoldTsvQuartet { header, aln, seq })
}

/// Resolves a 4-file `ColabFold` `tsv2exprofiledb` or `exprofiledb` quartet from a directory or member file path.
#[must_use]
pub fn resolve_colabfold_tsv_quartet(input: &Path) -> Option<ColabFoldTsvQuartet> {
    if input.is_dir() {
        let mut names: Vec<String> = std::fs::read_dir(input)
            .ok()?
            .filter_map(|e| e.ok()?.file_name().into_string().ok())
            .filter(|name| {
                name.ends_with("_aln.index")
                    || name.ends_with("_aln.tsv")
                    || name.ends_with("_aln.tsv.gz")
            })
            .collect();
        names.sort_unstable();
        for name in names {
            if let Some(stem) = strip_colabfold_component_suffix(&name)
                && let Some(q) = resolve_quartet_in_dir_by_stem(input, stem)
            {
                return Some(q);
            }
        }
        return None;
    }

    let dir = input.parent()?;
    let file_name = input.file_name()?.to_str()?;
    let base_stem = strip_colabfold_component_suffix(file_name)?;
    resolve_quartet_in_dir_by_stem(dir, base_stem)
}

/// Scans `dir` for `0`-byte regular files matching `ColabFold` quartet or `Pfam` alignment suffixes
/// (e.g., stub files left behind by `--evict-source` even when `.index` companions were removed).
#[must_use]
pub fn find_evicted_source_stubs_in_dir(dir: &Path) -> Vec<PathBuf> {
    if !dir.is_dir() {
        return Vec::new();
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut stubs = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        if !meta.is_file() || meta.len() != 0 {
            continue;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let lower = name.to_ascii_lowercase();
        let is_source_stub = [
            "_seq",
            "_aln",
            "_seq_h",
            "_mapping",
            ".index",
            "_h.tsv",
            "_aln.tsv",
            "_seq.tsv",
            "_h.tsv.gz",
            "_aln.tsv.gz",
            "_seq.tsv.gz",
            ".seed",
            ".seed.gz",
            ".full",
            ".full.gz",
        ]
        .iter()
        .any(|suf| lower.ends_with(suf));
        if is_source_stub {
            stubs.push(path);
        }
    }
    stubs.sort();
    stubs
}

const FFINDEX_EVICT_WINDOW_BYTES: usize = 64 * 1024 * 1024;

#[inline]
pub(crate) fn map_readonly_optional(path: &Path) -> anyhow::Result<Option<Mmap>> {
    Ok(map_source_file_and_mmap_optional(path, false)?.map(|(_, m)| m))
}

#[inline]
fn map_source_file_and_mmap_optional(
    path: &Path,
    evict_source: bool,
) -> anyhow::Result<Option<(File, Mmap)>> {
    let file = pvault_storage::spool::open_source_file_for_stream(path, evict_source)?;
    let len = file.metadata()?.len();
    if len == 0 {
        return Ok(None);
    }
    #[expect(unsafe_code, reason = "read-only mmap over MMseqs2 ffindex file")]
    // SAFETY: `file` is an on-disk `MMseqs2` `ffindex` data or `.index` file.
    let mmap = unsafe { Mmap::map(&file)? };
    Ok(Some((file, mmap)))
}

#[inline]
pub(crate) fn trim_ffindex_record_bytes(slice: &[u8]) -> &[u8] {
    let mut end = slice.len();
    while end > 0 && matches!(slice[end - 1], 0 | b'\n' | b'\r' | b' ' | b'\t') {
        end -= 1;
    }
    &slice[..end]
}

struct FfindexInlineHasher {
    data_path: PathBuf,
    data_modified: Option<std::time::SystemTime>,
    hashed_data_offset: usize,
    hasher: pvault_core::sha256::Sha256Hasher,
}

/// Zero-copy `mmap`-backed streaming reader for an `MMseqs2` `ffindex` pair (`<name>` + `<name>.index`,
/// `INV-INGEST-EXPROFILE-ZERO-EXPAND`, `INV-INGEST-INLINE-SHA256`, `RM-83`, `RM-97`).
pub(crate) struct FfindexRecordStream {
    index_mmap: Option<(File, Mmap)>,
    data_mmap: Option<(File, Mmap)>,
    data_file_len: u64,
    index_cursor: usize,
    cursor_offset: u64,
    evicted_index_offset: usize,
    evicted_data_offset: usize,
    evict_source: bool,
    inline_hash: Option<Box<FfindexInlineHasher>>,
}

impl FfindexRecordStream {
    pub(crate) fn open(data_path: &Path, index_path: &Path) -> anyhow::Result<Self> {
        let evict_source = pvault_storage::spool::evict_consumed_source_files_enabled();
        let data_modified = std::fs::metadata(data_path)
            .ok()
            .and_then(|m| m.modified().ok());
        let data_mmap = map_source_file_and_mmap_optional(data_path, evict_source)?;
        let data_file_len = data_mmap.as_ref().map_or(0, |(_, m)| m.len() as u64);
        if let Some((_, ref m)) = data_mmap {
            let _ = m.advise(Advice::Sequential);
        }
        let index_mmap = map_source_file_and_mmap_optional(index_path, evict_source)?;
        if let Some((_, ref m)) = index_mmap {
            let _ = m.advise(Advice::Sequential);
        }
        let inline_hash =
            (!pvault_storage::spool::has_recorded_input_artifact(data_path)).then(|| {
                Box::new(FfindexInlineHasher {
                    data_path: data_path.to_path_buf(),
                    data_modified,
                    hashed_data_offset: 0,
                    hasher: pvault_core::sha256::Sha256Hasher::new(),
                })
            });
        Ok(Self {
            index_mmap,
            data_mmap,
            data_file_len,
            index_cursor: 0,
            cursor_offset: 0,
            evicted_index_offset: 0,
            evicted_data_offset: 0,
            evict_source,
            inline_hash,
        })
    }

    #[inline]
    fn finalize_inline_hash_at_eof(&mut self) {
        let finalized_hash = self.inline_hash.take().map(|mut state| {
            if let Some((_, ref data_mmap)) = self.data_mmap
                && state.hashed_data_offset < data_mmap.len()
            {
                state.hasher.update(&data_mmap[state.hashed_data_offset..]);
                state.hashed_data_offset = data_mmap.len();
            }
            (
                state.data_path,
                state.data_modified,
                state.hasher.finalize(),
            )
        });
        if self.evict_source {
            if let Some((data_file, data_mmap)) = self.data_mmap.take() {
                drop(data_mmap);
                pvault_storage::spool::punch_and_truncate_consumed_source_file(
                    &data_file,
                    self.data_file_len,
                );
            }
            if let Some((idx_file, idx_mmap)) = self.index_mmap.take() {
                let idx_len = idx_mmap.len() as u64;
                drop(idx_mmap);
                pvault_storage::spool::punch_and_truncate_consumed_source_file(&idx_file, idx_len);
            }
        }
        if let Some((data_path, data_modified, digest)) = finalized_hash {
            let _ = pvault_storage::spool::record_completed_input_artifact(
                &data_path,
                self.data_file_len,
                data_modified,
                digest,
            );
        }
    }

    pub(crate) fn next_record(&mut self) -> anyhow::Result<Option<(u32, &[u8])>> {
        let Some((ref idx_file, ref idx_mmap)) = self.index_mmap else {
            self.finalize_inline_hash_at_eof();
            return Ok(None);
        };
        let idx_bytes = &idx_mmap[..];
        loop {
            if self.index_cursor >= idx_bytes.len() {
                self.finalize_inline_hash_at_eof();
                return Ok(None);
            }
            if self.index_cursor.saturating_sub(self.evicted_index_offset)
                >= FFINDEX_EVICT_WINDOW_BYTES
            {
                let page_end = self.index_cursor & !4095;
                if page_end > self.evicted_index_offset {
                    let off = self.evicted_index_offset as u64;
                    let len = (page_end - self.evicted_index_offset) as u64;
                    if self.evict_source {
                        pvault_storage::spool::punch_or_evict_owned_spool_range(idx_file, off, len);
                    } else {
                        pvault_storage::spool::advise_dontneed_range(idx_file, off, len);
                    }
                    self.evicted_index_offset = page_end;
                }
            }
            let rem = &idx_bytes[self.index_cursor..];
            let line_len = memchr::memchr(b'\n', rem).map_or(rem.len(), |pos| pos + 1);
            let line = &rem[..line_len];
            self.index_cursor += line_len;

            let trimmed = trim_ascii_slice(line);
            if trimmed.is_empty() {
                continue;
            }
            let mut cols = trimmed.split(|&b| b == b'\t');
            let (Some(id_s), Some(off_s), Some(len_s)) = (cols.next(), cols.next(), cols.next())
            else {
                anyhow::bail!("Malformed ffindex line: expected 3 tab-separated columns");
            };
            let record_id = parse_ascii_u32(id_s)
                .ok_or_else(|| anyhow::anyhow!("Invalid ffindex record ID"))?;
            let offset = parse_ascii_u64(off_s)
                .ok_or_else(|| anyhow::anyhow!("Invalid ffindex offset for record {record_id}"))?;
            let length = parse_ascii_u64(len_s)
                .ok_or_else(|| anyhow::anyhow!("Invalid ffindex length for record {record_id}"))?;

            if offset < self.cursor_offset {
                anyhow::bail!(
                    "Non-monotonic ffindex offset {offset} < cursor {} at record {record_id}",
                    self.cursor_offset
                );
            }
            let end_offset = offset.checked_add(length).ok_or_else(|| {
                anyhow::anyhow!("ffindex offset+length overflow at record {record_id}")
            })?;
            if end_offset > self.data_file_len {
                anyhow::bail!(
                    "ffindex record {record_id} span {offset}..{end_offset} exceeds data file length {}",
                    self.data_file_len
                );
            }
            self.cursor_offset = end_offset;

            let start_usize = usize::try_from(offset)?;
            let end_usize = usize::try_from(end_offset)?;
            let Some((ref data_file, ref data_mmap)) = self.data_mmap else {
                return Ok(Some((record_id, &[])));
            };
            if let Some(ref mut state) = self.inline_hash
                && end_usize > state.hashed_data_offset
            {
                state
                    .hasher
                    .update(&data_mmap[state.hashed_data_offset..end_usize]);
                state.hashed_data_offset = end_usize;
            }
            if start_usize.saturating_sub(self.evicted_data_offset) >= FFINDEX_EVICT_WINDOW_BYTES {
                let page_end = start_usize & !4095;
                if page_end > self.evicted_data_offset {
                    let off = self.evicted_data_offset as u64;
                    let len = (page_end - self.evicted_data_offset) as u64;
                    if self.evict_source {
                        pvault_storage::spool::punch_or_evict_owned_spool_range(
                            data_file, off, len,
                        );
                    } else {
                        pvault_storage::spool::advise_dontneed_range(data_file, off, len);
                    }
                    self.evicted_data_offset = page_end;
                }
            }
            let raw_slice = &data_mmap[start_usize..end_usize];
            return Ok(Some((record_id, trim_ffindex_record_bytes(raw_slice))));
        }
    }
}

#[inline]
fn parse_ascii_u64(slice: &[u8]) -> Option<u64> {
    let trimmed = trim_ascii_slice(slice);
    if trimmed.is_empty() {
        return None;
    }
    let mut val = 0u64;
    for &b in trimmed {
        if !b.is_ascii_digit() {
            return None;
        }
        val = val.checked_mul(10)?.checked_add(u64::from(b - b'0'))?;
    }
    Some(val)
}

/// Unified streaming reader yielding `(MemberSeqId_u32, payload_bytes)` across both `.tsv[.gz]`
/// (`<id>\t<payload>\n`) and `MMseqs2` `ffindex` (`<name>` + `<name>.index`) files.
pub(crate) enum KeyedRecordStream {
    Tsv {
        reader: BufferedFileStream,
        line_buf: Vec<u8>,
    },
    Ffindex(FfindexRecordStream),
}

impl KeyedRecordStream {
    pub(crate) fn open(data_path: &Path) -> anyhow::Result<Self> {
        if let Some(index_path) = ffindex_companion_path(data_path) {
            Ok(Self::Ffindex(FfindexRecordStream::open(
                data_path,
                &index_path,
            )?))
        } else {
            Ok(Self::Tsv {
                reader: open_buffered_stream(data_path)?,
                line_buf: Vec::with_capacity(1024),
            })
        }
    }

    pub(crate) fn next_record(&mut self) -> anyhow::Result<Option<(u32, &[u8])>> {
        match self {
            Self::Tsv { reader, line_buf } => {
                let (mid, start, end) = loop {
                    line_buf.clear();
                    if reader.read_until(b'\n', line_buf)? == 0 {
                        return Ok(None);
                    }
                    let Some(tab_pos) = memchr::memchr(b'\t', line_buf) else {
                        continue;
                    };
                    let Some(mid) = parse_ascii_u32(&line_buf[..tab_pos]) else {
                        continue;
                    };
                    let rest = &line_buf[tab_pos + 1..];
                    let rel_s = rest
                        .iter()
                        .position(|b| !b.is_ascii_whitespace() && *b != 0)
                        .unwrap_or(rest.len());
                    let rel_e = rest
                        .iter()
                        .rposition(|b| !b.is_ascii_whitespace() && *b != 0)
                        .map_or(rel_s, |p| p + 1);
                    break (mid, tab_pos + 1 + rel_s, tab_pos + 1 + rel_e);
                };
                Ok(Some((mid, &line_buf[start..end])))
            }
            Self::Ffindex(ff) => ff.next_record(),
        }
    }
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

/// Niche-packed 8-byte `(byte_offset_44bit, byte_len_20bit)` span into an `mmap`'d `ffindex` data file
/// (`Plan §1.3`, `size_of::<Option<PackedFfindexSpan>>() == 8`).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PackedFfindexSpan(NonZeroU64);

const _: () = {
    assert!(core::mem::size_of::<PackedFfindexSpan>() == 8);
    assert!(core::mem::size_of::<Option<PackedFfindexSpan>>() == 8);
};

impl PackedFfindexSpan {
    pub const LEN_BITS: u32 = 20;
    pub const LEN_MASK: u64 = (1u64 << Self::LEN_BITS) - 1;
    const MAX_OFFSET: u64 = (1u64 << 44) - 1;

    #[inline]
    pub fn new(offset: u64, byte_len: u64) -> Option<Self> {
        if byte_len == 0 || byte_len > Self::LEN_MASK || offset > Self::MAX_OFFSET {
            return None;
        }
        let raw = (offset << Self::LEN_BITS) | byte_len;
        NonZeroU64::new(raw).map(Self)
    }

    #[inline]
    #[must_use]
    pub const fn offset(self) -> usize {
        (self.0.get() >> Self::LEN_BITS) as usize
    }

    #[inline]
    #[must_use]
    pub const fn byte_len(self) -> usize {
        (self.0.get() & Self::LEN_MASK) as usize
    }
}

/// Zero-copy span directory over an `MMseqs2` `.index` file (`Plan §1.3`).
pub enum FfindexSpanDirectory {
    /// Dense `0..N` `MemberSeqId` layout (`O(1)` direct array indexing, 8 bytes/record).
    DenseByMemberRank(Vec<Option<PackedFfindexSpan>>),
    /// Sparse or non-contiguous `MemberSeqId` layout (`O(log N)` binary search, 12 bytes/record `SoA`).
    SparseSorted {
        mids: Vec<u32>,
        spans: Vec<PackedFfindexSpan>,
    },
}

fn peek_last_ffindex_record_id(bytes: &[u8]) -> Option<u32> {
    let trimmed = trim_ascii_slice(bytes);
    if trimmed.is_empty() {
        return None;
    }
    let last_line_start = trimmed
        .iter()
        .rposition(|&b| b == b'\n')
        .map_or(0, |pos| pos + 1);
    let last_line = trim_ascii_slice(&trimmed[last_line_start..]);
    let first_col = last_line.split(|&b| b == b'\t').next()?;
    parse_ascii_u32(first_col)
}

impl FfindexSpanDirectory {
    pub(crate) fn parse_from_index(
        index_path: &Path,
        data_file_len: u64,
        max_dense_mem_id: u32,
    ) -> anyhow::Result<(Self, u64)> {
        let Some(idx_mmap) = map_readonly_optional(index_path)? else {
            return Ok((Self::DenseByMemberRank(Vec::new()), 0));
        };
        let bytes = &idx_mmap[..];
        let est_records = peek_last_ffindex_record_id(bytes)
            .filter(|&id| id <= max_dense_mem_id)
            .map_or_else(
                || (bytes.len() / 16).max(64).min(max_dense_mem_id as usize),
                |id| (id as usize).saturating_add(1),
            );
        let mut dense: Option<Vec<Option<PackedFfindexSpan>>> =
            Some(Vec::with_capacity(est_records));
        let mut sparse_pairs: Vec<(u32, PackedFfindexSpan)> = Vec::new();
        let mut skipped_oversize_spans = 0u64;
        let mut cursor = 0usize;

        while cursor < bytes.len() {
            let rem = &bytes[cursor..];
            let line_len = rem
                .iter()
                .position(|&b| b == b'\n')
                .map_or(rem.len(), |pos| pos + 1);
            let line = &rem[..line_len];
            cursor += line_len;

            let trimmed = trim_ascii_slice(line);
            if trimmed.is_empty() {
                continue;
            }
            let mut cols = trimmed.split(|&b| b == b'\t');
            let (Some(id_s), Some(off_s), Some(len_s)) = (cols.next(), cols.next(), cols.next())
            else {
                anyhow::bail!("Malformed ffindex line in {}", index_path.display());
            };
            let (Some(record_id), Some(offset), Some(length)) = (
                parse_ascii_u32(id_s),
                parse_ascii_u64(off_s),
                parse_ascii_u64(len_s),
            ) else {
                anyhow::bail!("Malformed numeric ffindex span in {}", index_path.display());
            };
            if offset
                .checked_add(length)
                .is_none_or(|end| end > data_file_len)
            {
                anyhow::bail!(
                    "ffindex span {offset}..+{length} exceeds data length {data_file_len} in {}",
                    index_path.display()
                );
            }
            if length == 0 {
                continue;
            }
            if length > PackedFfindexSpan::LEN_MASK {
                skipped_oversize_spans += 1;
                continue;
            }
            let Some(span) = PackedFfindexSpan::new(offset, length) else {
                anyhow::bail!(
                    "Invalid ffindex span offset={offset} length={length} in {}",
                    index_path.display()
                );
            };

            if let Some(ref mut d_vec) = dense {
                let id_usize = record_id as usize;
                let dense_limit = d_vec
                    .capacity()
                    .max(d_vec.len().saturating_add(4096).saturating_mul(2));
                if record_id <= max_dense_mem_id && id_usize <= dense_limit {
                    if d_vec.len() <= id_usize {
                        d_vec.resize(id_usize + 1, None);
                    }
                    d_vec[id_usize] = Some(span);
                    continue;
                }
                for (idx, &opt) in d_vec.iter().enumerate() {
                    if let Some(sp) = opt
                        && let Ok(idx_u32) = u32::try_from(idx)
                    {
                        sparse_pairs.push((idx_u32, sp));
                    }
                }
                dense = None;
            }
            sparse_pairs.push((record_id, span));
        }

        if let Some(d_vec) = dense {
            Ok((Self::DenseByMemberRank(d_vec), skipped_oversize_spans))
        } else {
            if !sparse_pairs.is_sorted_by_key(|&(mid, _)| mid) {
                sparse_pairs.sort_unstable_by_key(|&(mid, _)| mid);
            }
            let mut mids = Vec::with_capacity(sparse_pairs.len());
            let mut spans = Vec::with_capacity(sparse_pairs.len());
            for (m, s) in sparse_pairs {
                mids.push(m);
                spans.push(s);
            }
            Ok((Self::SparseSorted { mids, spans }, skipped_oversize_spans))
        }
    }

    #[inline]
    #[must_use]
    pub fn get(&self, mid: MemberSeqId) -> Option<PackedFfindexSpan> {
        match self {
            Self::DenseByMemberRank(slots) => slots.get(mid.0 as usize).copied().flatten(),
            Self::SparseSorted { mids, spans } => {
                let idx = mids.binary_search(&mid.0).ok()?;
                spans.get(idx).copied()
            }
        }
    }

    #[inline]
    #[must_use]
    pub fn max_member_id_bound(&self) -> usize {
        match self {
            Self::DenseByMemberRank(slots) => slots.len(),
            Self::SparseSorted { mids, .. } => {
                mids.last().map_or(0, |&m| (m as usize).saturating_add(1))
            }
        }
    }

    pub fn for_each_entry<F>(&self, mut f: F) -> anyhow::Result<()>
    where
        F: FnMut(MemberSeqId, PackedFfindexSpan) -> anyhow::Result<()>,
    {
        match self {
            Self::DenseByMemberRank(slots) => {
                for (idx, &opt) in slots.iter().enumerate() {
                    if let Some(sp) = opt
                        && let Ok(mid) = u32::try_from(idx)
                    {
                        f(MemberSeqId(mid), sp)?;
                    }
                }
            }
            Self::SparseSorted { mids, spans } => {
                for (&mid, &sp) in mids.iter().zip(spans.iter()) {
                    f(MemberSeqId(mid), sp)?;
                }
            }
        }
        Ok(())
    }
}

pub(crate) fn resolve_writable_spool_dir(preferred: Option<&Path>) -> PathBuf {
    use std::sync::{LazyLock, Mutex};
    static VERIFIED_DIRS: LazyLock<Mutex<Vec<PathBuf>>> = LazyLock::new(|| Mutex::new(Vec::new()));

    let is_verified_or_probe = |dir: &Path| -> bool {
        if let Ok(guard) = VERIFIED_DIRS.lock()
            && guard.iter().any(|p| p == dir)
        {
            return true;
        }
        if tempfile::tempfile_in(dir).is_ok() {
            if let Ok(mut guard) = VERIFIED_DIRS.lock()
                && !guard.iter().any(|p| p == dir)
            {
                guard.push(dir.to_path_buf());
            }
            return true;
        }
        false
    };

    if let Some(dir) = preferred
        && is_verified_or_probe(dir)
    {
        return dir.to_path_buf();
    }
    if let Ok(cwd) = std::env::current_dir()
        && is_verified_or_probe(&cwd)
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

    pub(crate) fn for_each_entry(&self, mut f: impl FnMut(MemberSeqId, usize)) {
        match self {
            Self::Dense { slots, .. } => {
                for (idx, &slot_opt) in slots.iter().enumerate() {
                    if let Some(slot) = slot_opt
                        && let Ok(mid_u32) = u32::try_from(idx)
                    {
                        f(MemberSeqId(mid_u32), slot.into_index());
                    }
                }
            }
            Self::Sparse { table, .. } => {
                for &(mid, slot_opt) in table {
                    if let Some(slot) = slot_opt {
                        f(mid, slot.into_index());
                    }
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

/// 1-byte packed provenance flags carried alongside `full_biophys` inside each transient
/// `UnifiedSpoolRecord` prefix (`INV-RM125-5`):
/// - Bits `0..=1`: [`SequenceTermini`] under which `full_biophys` was computed in Pass 2.
/// - Bit `2`: `FLAG_TERMINI_RESOLVED` (`1` iff resolved from inline header; `0` if orphan header).
/// - Bit `3`: `FLAG_OVERFLOW_CLEAN` (`1` iff zero overflow sentinels & zero MW overflow risk).
/// - Bits `4..=7`: reserved `0` (validated fail-closed on decode).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct SpoolBiophysMeta(u8);

impl SpoolBiophysMeta {
    const TERMINI_MASK: u8 = 0b0000_0011;
    const FLAG_TERMINI_RESOLVED: u8 = 0b0000_0100;
    const FLAG_OVERFLOW_CLEAN: u8 = 0b0000_1000;
    const RESERVED_MASK: u8 = 0b1111_0000;

    #[inline]
    pub(crate) const fn resolved(termini: SequenceTermini, overflow_clean: bool) -> Self {
        let mut raw = termini.bits() | Self::FLAG_TERMINI_RESOLVED;
        if overflow_clean {
            raw |= Self::FLAG_OVERFLOW_CLEAN;
        }
        Self(raw)
    }

    #[inline]
    pub(crate) const fn unresolved_default(overflow_clean: bool) -> Self {
        let mut raw = SequenceTermini::BOTH_INTACT.bits();
        if overflow_clean {
            raw |= Self::FLAG_OVERFLOW_CLEAN;
        }
        Self(raw)
    }

    #[inline]
    pub(crate) const fn from_raw(raw: u8) -> Option<Self> {
        if (raw & Self::RESERVED_MASK) == 0 {
            Some(Self(raw))
        } else {
            None
        }
    }

    #[inline]
    pub(crate) const fn as_u8(self) -> u8 {
        self.0
    }

    #[inline]
    pub(crate) const fn termini(self) -> SequenceTermini {
        match SequenceTermini::from_bits(self.0 & Self::TERMINI_MASK) {
            Some(t) => t,
            None => SequenceTermini::NONE,
        }
    }

    #[inline]
    pub(crate) const fn has_resolved_termini(self) -> bool {
        (self.0 & Self::FLAG_TERMINI_RESOLVED) != 0
    }

    #[inline]
    pub(crate) const fn is_overflow_clean(self) -> bool {
        (self.0 & Self::FLAG_OVERFLOW_CLEAN) != 0
    }
}

const _: () = assert!(core::mem::size_of::<SpoolBiophysMeta>() == 1);

/// Cohesive precomputed Pass-2 biophysics payload and provenance flags forwarded to Pass-3
/// `select_full_chain_biophys` (`INV-RM125-5`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct SpoolPrecomputedBiophys {
    pub biophys: RawSeqBiophys,
    pub meta: SpoolBiophysMeta,
}

/// Fixed prefix size (`33 + PreDecomposedMemberMeta::WIRE_BYTES` = `97 bytes`:
/// `[local_ordinal: u32][orig_mid: u32][tax_id: u32][acc_len: u16][desc_len: u16][seq_len: u16][full_biophys: 14B][biophys_meta: 1B][pre_meta: 64B]`)
/// of a self-indexing `UnifiedSpoolRecord` (`INV-INGEST-UNIFIED-SPOOL-META`, `INV-RM125-5`).
pub(crate) const UNIFIED_SPOOL_RECORD_PREFIX_BYTES: usize =
    33 + PreDecomposedMemberMeta::WIRE_BYTES;

/// Decoded metadata and optional header view from a `UnifiedSpoolRecord`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct DecodedUnifiedSpoolRecord<'a> {
    pub orig_mid: MemberSeqId,
    pub seq_len: u16,
    pub full_biophys: RawSeqBiophys,
    pub biophys_meta: SpoolBiophysMeta,
    pub header: Option<BorrowedHeaderView<'a>>,
}

/// Encodes a single co-located `UnifiedSpoolRecord`
/// (`[97B prefix: local_ordinal, orig_mid, tax_id, acc_len, desc_len, seq_len, full_biophys (14B), biophys_meta (1B), pre_meta (64B)][acc][desc][5-bit packed seq]`)
/// into `record_scratch`, resolving [`SequenceTermini`] and computing `RawSeqBiophys` +
/// `PreDecomposedMemberMeta` once in parallel on Rayon worker threads.
pub(crate) fn encode_unified_spool_payload(
    record_scratch: &mut Vec<u8>,
    packed_seq_scratch: &mut Vec<u8>,
    mid: u32,
    header: Option<(&[u8], &[u8], Option<TaxId>)>,
    residues: &[Residue],
) -> bool {
    if residues.is_empty() || residues.len() > MAX_QUARTET_SEQ_LEN {
        return false;
    }
    let Ok(seq_len) = u16::try_from(residues.len()) else {
        return false;
    };
    let (acc_bytes, desc_bytes, maybe_tax_id) = header.unwrap_or((&[], &[], None));
    let raw_acc_len = u16::try_from(acc_bytes.len()).unwrap_or(u16::MAX);
    let desc_len = u16::try_from(desc_bytes.len()).unwrap_or(u16::MAX);

    let (norm_acc_cow, tax_id, pre_meta_wire, resolved_termini) = if raw_acc_len > 0 {
        let raw_acc_str =
            simdutf8::basic::from_utf8(&acc_bytes[..usize::from(raw_acc_len)]).unwrap_or("");
        let desc_str =
            simdutf8::basic::from_utf8(&desc_bytes[..usize::from(desc_len)]).unwrap_or("");
        let ref_table = pvault_storage::metadata::global_uniprot_reference();
        let norm_acc = match ref_table.as_deref() {
            Some(rt) => rt.normalize_sprot_accession(raw_acc_str),
            None => std::borrow::Cow::Borrowed(raw_acc_str),
        };
        let initial_tid =
            maybe_tax_id.or_else(|| super::resolve_header_tax_id(&norm_acc, desc_str));
        let (pre, tid) = PreDecomposedMemberMeta::from_member_with_resolved_tax(
            &norm_acc,
            desc_str,
            initial_tid,
        );
        let final_acc_len = u16::try_from(norm_acc.len()).unwrap_or(u16::MAX);
        let final_acc_str =
            simdutf8::basic::from_utf8(&norm_acc.as_bytes()[..usize::from(final_acc_len)])
                .unwrap_or("");
        let termini = pvault_storage::metadata::resolve_sequence_termini(
            VaultEntityKind::FullLengthProtein,
            final_acc_str,
            desc_str,
            ref_table.as_deref(),
        );
        (norm_acc, tid, pre.to_wire_bytes(), Some(termini))
    } else {
        (
            std::borrow::Cow::Borrowed(""),
            maybe_tax_id,
            [0u8; PreDecomposedMemberMeta::WIRE_BYTES],
            None,
        )
    };
    let final_acc_bytes = norm_acc_cow.as_bytes();
    let acc_len = u16::try_from(final_acc_bytes.len()).unwrap_or(u16::MAX);

    let effective_termini = resolved_termini.unwrap_or(SequenceTermini::BOTH_INTACT);
    let full_biophys = RawSeqBiophys::from_polypeptide(PolypeptideSlice::with_termini(
        residues,
        effective_termini,
    ));
    let overflow_clean = !full_biophys.has_any_overflow_sentinel()
        && !pvault_core::biophysics::mw_seq_len_may_overflow(seq_len);
    let biophys_meta = match resolved_termini {
        Some(t) => SpoolBiophysMeta::resolved(t, overflow_clean),
        None => SpoolBiophysMeta::unresolved_default(overflow_clean),
    };
    pack_residues_5bit(residues, packed_seq_scratch);

    let total_byte_len = UNIFIED_SPOOL_RECORD_PREFIX_BYTES
        + usize::from(acc_len)
        + usize::from(desc_len)
        + packed_seq_scratch.len();
    record_scratch.clear();
    record_scratch.reserve(total_byte_len);
    record_scratch.extend_from_slice(&mid.to_le_bytes());
    record_scratch.extend_from_slice(&mid.to_le_bytes());
    record_scratch.extend_from_slice(&tax_id.map_or(0u32, TaxId::get).to_le_bytes());
    record_scratch.extend_from_slice(&acc_len.to_le_bytes());
    record_scratch.extend_from_slice(&desc_len.to_le_bytes());
    record_scratch.extend_from_slice(&seq_len.to_le_bytes());
    record_scratch.extend_from_slice(bytemuck::bytes_of(&full_biophys));
    record_scratch.push(biophys_meta.as_u8());
    record_scratch.extend_from_slice(&pre_meta_wire);
    record_scratch.extend_from_slice(&final_acc_bytes[..usize::from(acc_len)]);
    record_scratch.extend_from_slice(&desc_bytes[..usize::from(desc_len)]);
    record_scratch.extend_from_slice(packed_seq_scratch);
    true
}

/// Validated 97-byte prefix summary of a self-indexing `UnifiedSpoolRecord`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct UnifiedSpoolRecordHeader {
    pub mid: u32,
    pub total_byte_len: usize,
}

/// Inspects the `97-byte` self-indexing prefix of a `UnifiedSpoolRecord` at the front of `buf`
/// in `O(1)` time (`0` copies) and returns its [`UnifiedSpoolRecordHeader`].
#[inline]
pub(crate) fn inspect_unified_spool_record_header(
    buf: &[u8],
) -> anyhow::Result<UnifiedSpoolRecordHeader> {
    if buf.len() < UNIFIED_SPOOL_RECORD_PREFIX_BYTES {
        anyhow::bail!(
            "Truncated UnifiedSpoolRecord {UNIFIED_SPOOL_RECORD_PREFIX_BYTES}-byte prefix: {} bytes",
            buf.len()
        );
    }
    let mid = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
    let acc_len = usize::from(u16::from_le_bytes([buf[12], buf[13]]));
    let desc_len = usize::from(u16::from_le_bytes([buf[14], buf[15]]));
    let seq_residues = usize::from(u16::from_le_bytes([buf[16], buf[17]]));
    if seq_residues == 0 {
        anyhow::bail!("Corrupt UnifiedSpoolRecord for mid={mid}: zero seq_len");
    }
    let seq_len = packed_5bit_byte_len(seq_residues);
    let total_byte_len = UNIFIED_SPOOL_RECORD_PREFIX_BYTES
        .checked_add(acc_len)
        .and_then(|v| v.checked_add(desc_len))
        .and_then(|v| v.checked_add(seq_len))
        .ok_or_else(|| anyhow::anyhow!("UnifiedSpoolRecord total byte length overflow"))?;
    Ok(UnifiedSpoolRecordHeader {
        mid,
        total_byte_len,
    })
}

#[inline]
fn parse_unified_spool_record_meta(
    raw: &[u8],
) -> anyhow::Result<(DecodedUnifiedSpoolRecord<'_>, &[u8])> {
    if raw.len() < UNIFIED_SPOOL_RECORD_PREFIX_BYTES {
        anyhow::bail!(
            "Truncated UnifiedSpoolRecord header prefix: {} bytes",
            raw.len()
        );
    }
    let orig_mid = MemberSeqId(u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]));
    let tax_raw = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]);
    let acc_len = usize::from(u16::from_le_bytes([raw[12], raw[13]]));
    let desc_len = usize::from(u16::from_le_bytes([raw[14], raw[15]]));
    let seq_len_u16 = u16::from_le_bytes([raw[16], raw[17]]);
    let seq_len = usize::from(seq_len_u16);
    let packed_len = packed_5bit_byte_len(seq_len);
    let expected_total = UNIFIED_SPOOL_RECORD_PREFIX_BYTES + acc_len + desc_len + packed_len;
    if raw.len() < expected_total {
        anyhow::bail!(
            "Corrupt UnifiedSpoolRecord length: expected {expected_total}, got {}",
            raw.len()
        );
    }
    let mut biophys_bytes = [0u8; 14];
    biophys_bytes.copy_from_slice(&raw[18..32]);
    let full_biophys: RawSeqBiophys = bytemuck::cast(biophys_bytes);
    let Some(biophys_meta) = SpoolBiophysMeta::from_raw(raw[32]) else {
        anyhow::bail!(
            "Corrupt UnifiedSpoolRecord biophys_meta flags: {:#04x}",
            raw[32]
        );
    };
    debug_assert!(
        !biophys_meta.is_overflow_clean()
            || (!full_biophys.has_any_overflow_sentinel()
                && !pvault_core::biophysics::mw_seq_len_may_overflow(seq_len_u16))
    );

    let acc_start = UNIFIED_SPOOL_RECORD_PREFIX_BYTES;
    let desc_start = acc_start + acc_len;
    let seq_start = desc_start + desc_len;
    let packed_slice = &raw[seq_start..seq_start + packed_len];

    let header = if acc_len == 0 {
        None
    } else {
        let acc = simdutf8::basic::from_utf8(&raw[acc_start..desc_start]).unwrap_or("");
        let desc = simdutf8::basic::from_utf8(&raw[desc_start..seq_start]).unwrap_or("");
        let mut pre_wire = [0u8; PreDecomposedMemberMeta::WIRE_BYTES];
        pre_wire.copy_from_slice(&raw[33..UNIFIED_SPOOL_RECORD_PREFIX_BYTES]);
        let pre_meta = PreDecomposedMemberMeta::from_wire_bytes(acc, &pre_wire);
        Some(BorrowedHeaderView {
            accession: acc,
            description: desc,
            tax_id: (tax_raw > 0).then(|| TaxId::new(tax_raw)).flatten(),
            pre_meta: Some(pre_meta),
        })
    };

    Ok((
        DecodedUnifiedSpoolRecord {
            orig_mid,
            seq_len: seq_len_u16,
            full_biophys,
            biophys_meta,
            header,
        },
        packed_slice,
    ))
}

/// Decodes a full `UnifiedSpoolRecord` slice into `seq_out` along with its [`DecodedUnifiedSpoolRecord`]
/// (`orig_mid`, `seq_len`, precomputed `full_biophys`, and optional [`BorrowedHeaderView`]).
#[inline]
pub(crate) fn decode_unified_spool_record_full<'a>(
    raw: &'a [u8],
    seq_out: &mut Vec<Residue>,
) -> anyhow::Result<DecodedUnifiedSpoolRecord<'a>> {
    let (decoded, packed_slice) = parse_unified_spool_record_meta(raw)?;
    unpack_residues_5bit(packed_slice, usize::from(decoded.seq_len), seq_out)?;
    Ok(decoded)
}

/// Decodes only the `[t_start..=t_end]` aligned residue window of a `UnifiedSpoolRecord` into `seq_out`
/// using 5-byte-aligned SWAR block unpacking (`unpack_residues_5bit_window`), returning the exact
/// borrowed sub-slice and its [`DecodedUnifiedSpoolRecord`].
#[inline]
pub(crate) fn decode_unified_spool_record_window<'a, 'b>(
    raw: &'a [u8],
    t_start: usize,
    t_end: usize,
    seq_out: &'b mut Vec<Residue>,
) -> anyhow::Result<Option<(&'b [Residue], DecodedUnifiedSpoolRecord<'a>)>> {
    let (decoded, packed_slice) = parse_unified_spool_record_meta(raw)?;
    let seq_len = usize::from(decoded.seq_len);
    if t_end >= seq_len || t_start > t_end {
        return Ok(None);
    }
    if t_start == 0 && t_end + 1 == seq_len {
        unpack_residues_5bit(packed_slice, seq_len, seq_out)?;
        Ok(Some((seq_out.as_slice(), decoded)))
    } else {
        let Some(window_slice) = pvault_core::packed::unpack_residues_5bit_window(
            packed_slice,
            seq_len,
            t_start,
            t_end,
            seq_out,
        ) else {
            anyhow::bail!("Invalid 5-bit residue discriminant in windowed sequence slice");
        };
        Ok(Some((window_slice, decoded)))
    }
}
