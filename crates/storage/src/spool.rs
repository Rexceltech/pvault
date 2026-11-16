//! Shared Disk-Spooling, Incremental CRC32C, and Atomic Staging Primitives (`pvault_storage::spool`).
//!
//! Provides:
//! - Anonymous, unlinked temporary files (`O_TMPFILE` via `tempfile::tempfile_in`) in `CrcSpool` and
//!   `BufTempFile` that transition from writing to reading via `Seek::rewind()`, guaranteeing zero orphan `.tmp` files even under `SIGKILL` (`kill -9`).
//! - In-kernel zero-copy section splicing (`copy_file_range(2)`) via direct `File`-to-`File`
//!   `std::io::copy` in `SectionPayload::write_to` and `splice_file_to_writer`.
//! - Advisory contiguous physical extent pre-allocation (`preallocate_file` via `fallocate` with
//!   `FallocateFlags::KEEP_SIZE`).
//! - Deterministic RAII cleanup (`StagingTargetGuard`) for atomic `.pvault.tmp` output staging.

use crate::format::{
    PAGE_ALIGN, PVPACK_MAGIC, RawPvpackFooter, RawPvpackHeader, align_up,
    compute_pvpack_footer_crc32c, compute_pvpack_header_crc32c,
};
use flate2::read::MultiGzDecoder;
use pvault_core::sha256::Sha256Hasher;
use pvault_core::types::OwnedInputArtifact;
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, IntoInnerError, Read, Seek, Write};
use std::num::NonZeroU64;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

pub const STREAM_BUF_CAPACITY: usize = 1024 * 1024;

/// Default rolling page-cache eviction window (`64 MiB`) for write-once disk spools.
pub const DEFAULT_SPOOL_EVICT_WINDOW_BYTES: u64 = 64 * 1024 * 1024;

/// Niche-optimized OS page-cache eviction policy for disk-backed spools (`size_of::<SpoolCachePolicy>() == 8`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SpoolCachePolicy {
    /// Retains written pages in the OS page cache for immediate re-read.
    RetainInPageCache,
    /// Evicts written pages every `window_bytes` via `POSIX_FADV_DONTNEED`.
    RollingEvict { window_bytes: NonZeroU64 },
}

const _: () = {
    assert!(core::mem::size_of::<SpoolCachePolicy>() == 8);
};

impl SpoolCachePolicy {
    /// Default rolling `64 MiB` `POSIX_FADV_DONTNEED` eviction policy.
    pub const DEFAULT_ROLLING: Self = match NonZeroU64::new(DEFAULT_SPOOL_EVICT_WINDOW_BYTES) {
        Some(w) => Self::RollingEvict { window_bytes: w },
        None => unreachable!(),
    };
}

impl Default for SpoolCachePolicy {
    fn default() -> Self {
        Self::DEFAULT_ROLLING
    }
}

#[cfg(target_os = "linux")]
#[inline]
pub fn advise_dontneed_range(file: &File, offset: u64, len: u64) {
    if len > 0 {
        let _ = rustix::fs::fadvise(
            file,
            offset,
            NonZeroU64::new(len),
            rustix::fs::Advice::DontNeed,
        );
    }
}

#[cfg(not(target_os = "linux"))]
#[inline]
pub fn advise_dontneed_range(_file: &File, _offset: u64, _len: u64) {}

#[cfg(target_os = "linux")]
const SYNC_FILE_RANGE_WAIT_BEFORE: u32 = 1;
#[cfg(target_os = "linux")]
const SYNC_FILE_RANGE_WRITE: u32 = 2;
#[cfg(target_os = "linux")]
const SYNC_FILE_RANGE_WAIT_AFTER: u32 = 4;

#[cfg(target_os = "linux")]
#[inline]
#[expect(
    unsafe_code,
    reason = "Advisory Linux sync_file_range(2) syscall over valid open File descriptor and non-negative 64-bit range"
)]
fn sync_file_range_advisory(file: &File, offset: u64, len: u64, flags: u32) {
    use std::os::fd::AsRawFd;
    unsafe extern "C" {
        fn sync_file_range(
            fd: core::ffi::c_int,
            offset: i64,
            nbytes: i64,
            flags: core::ffi::c_uint,
        ) -> core::ffi::c_int;
    }
    if len > 0
        && let (Ok(off_i64), Ok(len_i64)) = (i64::try_from(offset), i64::try_from(len))
    {
        // SAFETY: `file.as_raw_fd()` is a valid open file descriptor and `off_i64`/`len_i64` are non-negative.
        let _ = unsafe { sync_file_range(file.as_raw_fd(), off_i64, len_i64, flags) };
    }
}

#[cfg(not(target_os = "linux"))]
#[inline]
fn sync_file_range_advisory(_file: &File, _offset: u64, _len: u64, _flags: u32) {}

/// Releases backing filesystem blocks and page-cache pages for an already-consumed range `[offset..offset + len)`
/// of an owned, single-consumer transient `O_TMPFILE` spool via `fallocate(FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE)`,
/// falling back to `POSIX_FADV_DONTNEED` if hole-punching is unsupported by the underlying filesystem.
#[cfg(target_os = "linux")]
#[inline]
pub fn punch_or_evict_owned_spool_range(file: &File, offset: u64, len: u64) {
    if len > 0 {
        let flags = rustix::fs::FallocateFlags::PUNCH_HOLE | rustix::fs::FallocateFlags::KEEP_SIZE;
        if rustix::fs::fallocate(file, flags, offset, len).is_err() {
            advise_dontneed_range(file, offset, len);
        }
    }
}

#[cfg(not(target_os = "linux"))]
#[inline]
pub fn punch_or_evict_owned_spool_range(_file: &File, _offset: u64, _len: u64) {}

static EVICT_CONSUMED_SOURCE_FILES: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Enables or disables rolling `64 MiB` `FALLOC_FL_PUNCH_HOLE` block reclamation and EOF truncation
/// on source input files as they are streamed during ingestion (`--evict-source`).
#[inline]
pub fn set_evict_consumed_source_files(enable: bool) {
    EVICT_CONSUMED_SOURCE_FILES.store(enable, std::sync::atomic::Ordering::Release);
}

/// Returns `true` when source input file block reclamation (`--evict-source`) is active.
#[inline]
#[must_use]
pub fn evict_consumed_source_files_enabled() -> bool {
    EVICT_CONSUMED_SOURCE_FILES.load(std::sync::atomic::Ordering::Acquire)
}

/// Opens a source input file for streaming, requesting `O_RDWR` when `evict_source` is enabled so
/// `fallocate(FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE)` and EOF truncation can reclaim disk blocks,
/// falling back to read-only `File::open` if write access is unavailable.
#[inline]
pub fn open_source_file_for_stream(path: &Path, evict_source: bool) -> std::io::Result<File> {
    if evict_source && let Ok(file) = fs::OpenOptions::new().read(true).write(true).open(path) {
        return Ok(file);
    }
    File::open(path)
}

/// Punches any remaining physical blocks in `[0..len)` and truncates `file` to `0` bytes at EOF.
#[inline]
pub fn punch_and_truncate_consumed_source_file(file: &File, len: u64) {
    if len > 0 {
        punch_or_evict_owned_spool_range(file, 0, len);
    }
    let _ = file.set_len(0);
}

/// Best-effort `fsync` on the parent directory of `target_path` after an atomic `rename(2)` so the
/// updated directory entry is durable across power loss.
#[inline]
pub fn sync_parent_dir(target_path: &Path) {
    if let Some(parent) = target_path.parent() {
        let dir = if parent.as_os_str().is_empty() {
            Path::new(".")
        } else {
            parent
        };
        if let Ok(dir_file) = File::open(dir) {
            let _ = dir_file.sync_all();
        }
    }
}

/// Shared two-window rolling writeback + `POSIX_FADV_DONTNEED` page-cache eviction tracker used by both
/// [`CrcFileWriter`] and [`EvictingFileWriter`].
///
/// On Linux, `POSIX_FADV_DONTNEED` silently ignores dirty pages (`mm/fadvise.c`). To guarantee
/// deterministic page-cache reclamation on multi-GiB streaming writes without stalling `< 64 MiB`
/// transient spools:
/// - When window `W_i` `[last_submitted_offset..submit_end)` completes in `on_write`, it initiates
///   asynchronous writeback (`SYNC_FILE_RANGE_WRITE`).
/// - Simultaneously, if a prior window `W_{i-1}` `[last_evicted_offset..last_submitted_offset)` was
///   already in flight, it synchronizes `W_{i-1}` (`SYNC_FILE_RANGE_WAIT_BEFORE | WRITE | WAIT_AFTER`)
///   and evicts the now-clean pages via `POSIX_FADV_DONTNEED`.
/// - `evict_remaining` never issues blocking `sync_file_range(WAIT)` barriers, ensuring transient
///   spools `< 64 MiB` never block on disk flush barriers before immediate re-read.
#[derive(Copy, Clone, Debug)]
struct RollingPageCacheEvictor {
    policy: SpoolCachePolicy,
    preallocated_end_offset: u64,
    last_submitted_offset: u64,
    last_evicted_offset: u64,
}

impl RollingPageCacheEvictor {
    #[inline]
    const fn new(policy: SpoolCachePolicy) -> Self {
        Self {
            policy,
            preallocated_end_offset: 0,
            last_submitted_offset: 0,
            last_evicted_offset: 0,
        }
    }

    #[inline]
    fn on_write(&mut self, file: &File, byte_len: u64) {
        if let SpoolCachePolicy::RollingEvict { window_bytes } = self.policy {
            let win = window_bytes.get();
            while byte_len > self.preallocated_end_offset {
                preallocate_file_range(file, self.preallocated_end_offset, win);
                self.preallocated_end_offset = self.preallocated_end_offset.saturating_add(win);
            }
            if byte_len.saturating_sub(self.last_submitted_offset) >= win {
                let submit_end = (byte_len / win) * win;
                if submit_end > self.last_submitted_offset {
                    if self.last_submitted_offset > self.last_evicted_offset {
                        let prev_len = self.last_submitted_offset - self.last_evicted_offset;
                        #[cfg(target_os = "linux")]
                        sync_file_range_advisory(
                            file,
                            self.last_evicted_offset,
                            prev_len,
                            SYNC_FILE_RANGE_WAIT_BEFORE
                                | SYNC_FILE_RANGE_WRITE
                                | SYNC_FILE_RANGE_WAIT_AFTER,
                        );
                        advise_dontneed_range(file, self.last_evicted_offset, prev_len);
                        self.last_evicted_offset = self.last_submitted_offset;
                    }
                    #[cfg(target_os = "linux")]
                    sync_file_range_advisory(
                        file,
                        self.last_submitted_offset,
                        submit_end - self.last_submitted_offset,
                        SYNC_FILE_RANGE_WRITE,
                    );
                    self.last_submitted_offset = submit_end;
                }
            }
        }
    }

    #[inline]
    fn evict_remaining(&mut self, file: &File, byte_len: u64) {
        if let SpoolCachePolicy::RollingEvict { .. } = self.policy
            && byte_len > self.last_evicted_offset
        {
            advise_dontneed_range(
                file,
                self.last_evicted_offset,
                byte_len - self.last_evicted_offset,
            );
            self.last_evicted_offset = byte_len;
            self.last_submitted_offset = byte_len;
        }
    }
}

/// RAII guard for atomic `.tmp` output staging files.
/// Removes the staging file on drop unless explicitly disarmed after `sync_all()` + rename.
#[derive(Debug)]
pub struct StagingTargetGuard {
    path: PathBuf,
    armed: bool,
}

impl StagingTargetGuard {
    #[must_use]
    pub const fn new_file(path: PathBuf) -> Self {
        Self { path, armed: true }
    }

    pub fn disarm(mut self) {
        self.armed = false;
    }
}

impl Drop for StagingTargetGuard {
    fn drop(&mut self) {
        if self.armed && self.path.exists() {
            let _ = fs::remove_file(&self.path);
        }
    }
}

/// Advises the OS filesystem allocator to reserve a single contiguous physical extent of `byte_len`
/// bytes starting at `offset` for `file` without advancing its logical `i_size` (`FALLOC_FL_KEEP_SIZE`).
///
/// Silently ignores `ENOSYS` / `EOPNOTSUPP` / `EINVAL` on filesystems that do not support `fallocate`.
#[cfg(target_os = "linux")]
#[inline]
pub fn preallocate_file_range(file: &File, offset: u64, byte_len: u64) {
    if byte_len > 0 {
        let _ = rustix::fs::fallocate(
            file,
            rustix::fs::FallocateFlags::KEEP_SIZE,
            offset,
            byte_len,
        );
    }
}

/// Non-Linux no-op fallback for advisory physical extent reservation.
#[cfg(not(target_os = "linux"))]
#[inline]
pub fn preallocate_file_range(_file: &File, _offset: u64, _byte_len: u64) {}

/// Advises the OS filesystem allocator to reserve a single contiguous physical extent of `byte_len`
/// bytes at offset `0` for `file` without advancing its logical `i_size` (`FALLOC_FL_KEEP_SIZE`).
///
/// Silently ignores `ENOSYS` / `EOPNOTSUPP` / `EINVAL` on filesystems that do not support `fallocate`.
#[inline]
pub fn preallocate_file(file: &File, byte_len: u64) {
    preallocate_file_range(file, 0, byte_len);
}

/// `Write` adapter that computes an incremental hardware CRC32C checksum, tracks total byte count,
/// and enforces rolling `POSIX_FADV_DONTNEED` page-cache eviction.
#[derive(Debug)]
pub struct CrcFileWriter {
    pub file: File,
    pub crc32c: u32,
    pub byte_len: u64,
    evictor: RollingPageCacheEvictor,
}

impl CrcFileWriter {
    #[must_use]
    pub const fn new(file: File) -> Self {
        Self::with_cache_policy(file, SpoolCachePolicy::DEFAULT_ROLLING)
    }

    #[must_use]
    pub const fn with_cache_policy(file: File, cache_policy: SpoolCachePolicy) -> Self {
        Self {
            file,
            crc32c: 0,
            byte_len: 0,
            evictor: RollingPageCacheEvictor::new(cache_policy),
        }
    }

    #[inline]
    fn evict_remaining(&mut self) {
        self.evictor.evict_remaining(&self.file, self.byte_len);
    }
}

impl Write for CrcFileWriter {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let n = self.file.write(buf)?;
        self.crc32c = crc32c::crc32c_append(self.crc32c, &buf[..n]);
        self.byte_len += n as u64;
        self.evictor.on_write(&self.file, self.byte_len);
        Ok(n)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.file.flush()
    }
}

/// Buffered anonymous (`O_TMPFILE`) section spool with incremental CRC32C calculation.
///
/// Backed by an unlinked read+write `File` created via `tempfile::tempfile_in(base_dir)` so zero
/// directory entries exist on disk and zero orphan `.tmp` files can remain on `SIGKILL`.
#[derive(Debug)]
pub struct CrcSpool {
    writer: BufWriter<CrcFileWriter>,
}

impl CrcSpool {
    pub fn create(base_dir: &Path) -> std::io::Result<Self> {
        let file = tempfile::tempfile_in(base_dir)?;
        Ok(Self {
            writer: BufWriter::with_capacity(512 * 1024, CrcFileWriter::new(file)),
        })
    }

    #[inline]
    pub fn writer_mut(&mut self) -> &mut BufWriter<CrcFileWriter> {
        &mut self.writer
    }

    #[inline]
    #[must_use]
    pub fn writer_ref(&self) -> &CrcFileWriter {
        self.writer.get_ref()
    }

    /// Flushes the userspace buffer to the underlying anonymous file, evicts written pages if configured,
    /// truncates any post-EOF preallocated physical blocks, and returns `(byte_len, crc32c)`.
    pub fn flush_stats(&mut self) -> std::io::Result<(u64, u32)> {
        self.writer.flush()?;
        let inner = self.writer.get_mut();
        inner.evict_remaining();
        let _ = inner.file.set_len(inner.byte_len);
        Ok((inner.byte_len, inner.crc32c))
    }

    /// Flushes pending writes, evicts written pages, truncates post-EOF preallocated blocks, rewinds the underlying
    /// `File` cursor to `0`, and returns a mutable reference to the raw `File` alongside `(byte_len, crc32c)`.
    pub fn rewind_file_mut(&mut self) -> std::io::Result<(&mut File, u64, u32)> {
        self.writer.flush()?;
        let inner = self.writer.get_mut();
        inner.evict_remaining();
        let byte_len = inner.byte_len;
        let crc32c = inner.crc32c;
        let _ = inner.file.set_len(byte_len);
        inner.file.rewind()?;
        Ok((&mut inner.file, byte_len, crc32c))
    }

    /// Consumes the spool, flushes pending writes, evicts written pages, truncates post-EOF preallocated blocks,
    /// rewinds the `File` cursor to `0`, and returns the owned `(File, byte_len, crc32c)`.
    pub fn into_rewound_file(mut self) -> std::io::Result<(File, u64, u32)> {
        self.writer.flush()?;
        let mut inner = self
            .writer
            .into_inner()
            .map_err(IntoInnerError::into_error)?;
        inner.evict_remaining();
        let _ = inner.file.set_len(inner.byte_len);
        inner.file.rewind()?;
        Ok((inner.file, inner.byte_len, inner.crc32c))
    }
}

/// `Write` adapter that tracks total written bytes and applies [`SpoolCachePolicy`] rolling page-cache eviction.
#[derive(Debug)]
pub struct EvictingFileWriter {
    file: File,
    byte_len: u64,
    evictor: RollingPageCacheEvictor,
}

impl EvictingFileWriter {
    #[must_use]
    pub const fn new(file: File, cache_policy: SpoolCachePolicy) -> Self {
        Self {
            file,
            byte_len: 0,
            evictor: RollingPageCacheEvictor::new(cache_policy),
        }
    }

    #[inline]
    pub const fn get_mut(&mut self) -> &mut File {
        &mut self.file
    }

    #[inline]
    #[must_use]
    pub const fn get_ref(&self) -> &File {
        &self.file
    }

    #[inline]
    #[must_use]
    pub const fn byte_len(&self) -> u64 {
        self.byte_len
    }

    #[inline]
    fn into_file_evicted(mut self) -> File {
        self.evictor.evict_remaining(&self.file, self.byte_len);
        let _ = self.file.set_len(self.byte_len);
        self.file
    }
}

impl Write for EvictingFileWriter {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let n = self.file.write(buf)?;
        self.byte_len += n as u64;
        self.evictor.on_write(&self.file, self.byte_len);
        Ok(n)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.file.flush()
    }
}

/// Buffered anonymous (`O_TMPFILE`) run file used by external $k$-way merge sort and sub-section spooling.
pub struct BufTempFile {
    pub writer: BufWriter<EvictingFileWriter>,
}

impl BufTempFile {
    pub fn create(base_dir: &Path) -> std::io::Result<Self> {
        Self::create_with_policy(base_dir, SpoolCachePolicy::DEFAULT_ROLLING)
    }

    pub fn create_with_policy(
        base_dir: &Path,
        cache_policy: SpoolCachePolicy,
    ) -> std::io::Result<Self> {
        let file = tempfile::tempfile_in(base_dir)?;
        Ok(Self {
            writer: BufWriter::with_capacity(
                256 * 1024,
                EvictingFileWriter::new(file, cache_policy),
            ),
        })
    }

    /// Flushes the `BufWriter`, evicts written pages if configured, rewinds the underlying `File` cursor to `0`, and returns the raw `File`.
    pub fn into_file(mut self) -> std::io::Result<File> {
        self.writer.flush()?;
        let inner = self
            .writer
            .into_inner()
            .map_err(IntoInnerError::into_error)?;
        let mut file = inner.into_file_evicted();
        file.rewind()?;
        Ok(file)
    }

    /// Flushes the `BufWriter`, rewinds the underlying `File` cursor to `0`, and wraps it in an [`OwnedSpoolReader`]
    /// that punches `64 MiB` holes as the transient spool is consumed and truncates to `0` on drop.
    pub fn into_reader(self) -> std::io::Result<OwnedSpoolReader> {
        let file = self.into_file()?;
        Ok(OwnedSpoolReader::with_capacity(128 * 1024, file))
    }
}

/// Single-consumer `BufRead` wrapper over an owned transient `O_TMPFILE` spool that uses
/// `BufReader<File>` directly (preserving `std::fs::File::read_buf` uninitialized buffer reads without
/// `default_read_buf` zero-fill overhead), punches holes across completed `64 MiB` windows, and
/// truncates the underlying inode to `0` bytes when dropped.
pub struct OwnedSpoolReader {
    inner: BufReader<File>,
    bytes_read: u64,
    last_punched_offset: u64,
}

impl OwnedSpoolReader {
    #[inline]
    #[must_use]
    pub fn with_capacity(cap: usize, file: File) -> Self {
        Self {
            inner: BufReader::with_capacity(cap, file),
            bytes_read: 0,
            last_punched_offset: 0,
        }
    }

    #[inline]
    #[must_use]
    pub fn file_ref(&self) -> &File {
        self.inner.get_ref()
    }

    #[inline]
    fn record_consumed(&mut self, n: usize) {
        if n > 0 {
            self.bytes_read += n as u64;
            let win = DEFAULT_SPOOL_EVICT_WINDOW_BYTES;
            if self.bytes_read.saturating_sub(self.last_punched_offset) >= win {
                let punch_end = (self.bytes_read / win) * win;
                if punch_end > self.last_punched_offset {
                    punch_or_evict_owned_spool_range(
                        self.inner.get_ref(),
                        self.last_punched_offset,
                        punch_end - self.last_punched_offset,
                    );
                    self.last_punched_offset = punch_end;
                }
            }
        }
    }
}

impl Read for OwnedSpoolReader {
    #[inline]
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = self.inner.read(buf)?;
        self.record_consumed(n);
        Ok(n)
    }
}

impl BufRead for OwnedSpoolReader {
    #[inline]
    fn fill_buf(&mut self) -> std::io::Result<&[u8]> {
        self.inner.fill_buf()
    }

    #[inline]
    fn consume(&mut self, amt: usize) {
        self.inner.consume(amt);
        self.record_consumed(amt);
    }
}

impl Drop for OwnedSpoolReader {
    fn drop(&mut self) {
        let _ = self.inner.get_ref().set_len(0);
    }
}

/// Flushes `writer`, rewinds `spool_file` to offset `0`, and splices `expected_len` bytes into
/// `writer.get_mut()` in bounded `64 MiB` (`DEFAULT_SPOOL_EVICT_WINDOW_BYTES`) windows via
/// `std::io::copy` (`copy_file_range(2)` on Linux), punching filesystem holes (`FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE`)
/// across each completed window and truncating `spool_file` to `0` bytes upon completion.
pub fn splice_file_to_writer(
    mut spool_file: &File,
    expected_len: u64,
    writer: &mut BufWriter<File>,
) -> std::io::Result<()> {
    writer.flush()?;
    spool_file.rewind()?;
    let dst_file = writer.get_mut();
    let mut spliced = 0u64;
    while spliced < expected_len {
        let window_len = (expected_len - spliced).min(DEFAULT_SPOOL_EVICT_WINDOW_BYTES);
        let copied = std::io::copy(&mut (&mut spool_file).take(window_len), dst_file)?;
        if copied == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                format!("short spool splice: expected {expected_len} bytes, copied {spliced}"),
            ));
        }
        punch_or_evict_owned_spool_range(spool_file, spliced, copied);
        spliced += copied;
    }
    let _ = spool_file.set_len(0);
    Ok(())
}

/// Represents a `.pvault` section payload either as a borrowed in-memory byte slice or a disk-spooled file.
#[derive(Copy, Clone, Debug)]
pub enum SectionPayload<'a> {
    Slice(&'a [u8]),
    Spool {
        file: &'a File,
        byte_len: u64,
        crc32c: u32,
    },
}

impl SectionPayload<'_> {
    #[inline]
    #[must_use]
    pub const fn byte_len(&self) -> usize {
        match self {
            Self::Slice(b) => b.len(),
            #[expect(
                clippy::cast_possible_truncation,
                reason = "SectionPayload spooled byte length fits in 64-bit usize"
            )]
            Self::Spool { byte_len, .. } => *byte_len as usize,
        }
    }

    #[inline]
    #[must_use]
    pub fn crc32c(&self) -> u32 {
        match self {
            Self::Slice(b) => crc32c::crc32c(b),
            Self::Spool { crc32c, .. } => *crc32c,
        }
    }

    /// Writes the section payload into `writer`, using buffered userspace writes for small in-memory
    /// slices and direct `File`-to-`File` `copy_file_range(2)` splicing for disk-spooled sections.
    pub fn write_to(&self, writer: &mut BufWriter<File>) -> std::io::Result<()> {
        match self {
            Self::Slice(b) => writer.write_all(b),
            Self::Spool { file, byte_len, .. } => splice_file_to_writer(file, *byte_len, writer),
        }
    }
}

/// Writes `count` zero padding bytes to `writer` using a static 4096-byte page buffer.
pub fn write_zero_padding<W: Write>(writer: &mut W, mut count: usize) -> std::io::Result<()> {
    const ZEROS: [u8; PAGE_ALIGN] = [0u8; PAGE_ALIGN];
    while count > 0 {
        let chunk = count.min(PAGE_ALIGN);
        writer.write_all(&ZEROS[..chunk])?;
        count -= chunk;
    }
    Ok(())
}

/// Appends `.tmp` to `target` for atomic output staging.
#[must_use]
pub fn staging_path(target: &Path) -> PathBuf {
    let mut os = target.as_os_str().to_os_string();
    os.push(".tmp");
    PathBuf::from(os)
}

/// Creates `path`, pre-allocates `bytes.len()` physical blocks, writes `bytes`, and invokes `sync_data()`.
pub fn write_and_sync(path: &Path, bytes: &[u8]) -> anyhow::Result<()> {
    let mut f = File::create(path)?;
    preallocate_file(&f, bytes.len() as u64);
    f.write_all(bytes)?;
    f.sync_data()?;
    Ok(())
}

/// Threshold (`8 MiB`) at which [`ColdPackSink`] spills from in-memory `Vec<u8>` to an anonymous
/// `O_TMPFILE` spool when `spool_dir` is configured.
const COLD_PACK_SPOOL_THRESHOLD_BYTES: usize = 8 * 1024 * 1024;

#[derive(Debug)]
enum ColdPackBackend {
    InMemory { buf: Vec<u8>, crc32c: u32 },
    Spooled { spool: CrcSpool, logical_len: u64 },
}

/// Zero-copy companion cold payload sink (`*.pvpack` and `*.p3d.pack`).
///
/// Reserves offset `0..64` for [`RawPvpackHeader`], appends aligned payload blocks with rolling
/// `64 MiB` `POSIX_FADV_DONTNEED` eviction when spooled to an anonymous `O_TMPFILE`, and materializes
/// the final `.pvpack` / `.p3d.pack` file via `linkat(AT_SYMLINK_FOLLOW)` + `rename` with zero
/// payload bytes copied at `.finish()`.
#[derive(Debug)]
pub struct ColdPackSink {
    backend: ColdPackBackend,
}

impl Default for ColdPackSink {
    fn default() -> Self {
        Self::new()
    }
}

impl ColdPackSink {
    #[must_use]
    pub fn new() -> Self {
        Self {
            backend: ColdPackBackend::InMemory {
                buf: vec![0u8; core::mem::size_of::<RawPvpackHeader>()],
                crc32c: 0,
            },
        }
    }

    #[inline]
    #[must_use]
    pub fn current_offset(&self) -> u64 {
        match &self.backend {
            ColdPackBackend::InMemory { buf, .. } => buf.len() as u64,
            ColdPackBackend::Spooled { logical_len, .. } => *logical_len,
        }
    }

    fn spill_to_spool_if_needed(
        &mut self,
        next_end: u64,
        spool_dir: Option<&Path>,
    ) -> anyhow::Result<()> {
        if let ColdPackBackend::InMemory { buf, .. } = &mut self.backend
            && let Some(dir) = spool_dir
            && next_end >= COLD_PACK_SPOOL_THRESHOLD_BYTES as u64
        {
            let existing = std::mem::take(buf);
            let mut spool = CrcSpool::create(dir)?;
            spool.writer_mut().write_all(&existing[..64])?;
            spool.writer_mut().flush()?;
            spool.writer_mut().get_mut().crc32c = 0;
            if existing.len() > 64 {
                spool.writer_mut().write_all(&existing[64..])?;
            }
            self.backend = ColdPackBackend::Spooled {
                spool,
                logical_len: existing.len() as u64,
            };
        }
        Ok(())
    }

    /// Appends `bytes` at the next `align`-byte boundary inside the cold pack sink, returning
    /// `(pack_offset, byte_len)` after verifying `bytes.len() <= u32::MAX`.
    pub fn append_aligned(
        &mut self,
        bytes: &[u8],
        align: usize,
        spool_dir: Option<&Path>,
    ) -> anyhow::Result<(u64, u32)> {
        let byte_len_u32 = u32::try_from(bytes.len()).map_err(|_| {
            anyhow::anyhow!(
                "ColdPackSink block length ({} bytes) exceeds u32::MAX",
                bytes.len()
            )
        })?;
        let cur = usize::try_from(self.current_offset())?;
        let aligned = align_up(cur, align);
        let pad = aligned - cur;
        let next_end = aligned
            .checked_add(bytes.len())
            .ok_or_else(|| anyhow::anyhow!("ColdPackSink byte offset overflow"))?;

        self.spill_to_spool_if_needed(next_end as u64, spool_dir)?;

        match &mut self.backend {
            ColdPackBackend::InMemory { buf, crc32c } => {
                if pad > 0 {
                    buf.resize(aligned, 0);
                    *crc32c = crc32c::crc32c_append(*crc32c, &buf[cur..aligned]);
                }
                buf.extend_from_slice(bytes);
                *crc32c = crc32c::crc32c_append(*crc32c, bytes);
            }
            ColdPackBackend::Spooled { spool, logical_len } => {
                write_zero_padding(spool.writer_mut(), pad)?;
                spool.writer_mut().write_all(bytes)?;
                *logical_len = next_end as u64;
            }
        }

        Ok((aligned as u64, byte_len_u32))
    }

    /// Streams `expected_len` contiguous bytes from `reader` into the cold pack sink (`INV-PVPACK-PLANAR-SOA`),
    /// returning the starting byte offset `start_offset` of the appended zone.
    pub fn append_reader<R: Read>(
        &mut self,
        reader: &mut R,
        expected_len: u64,
        spool_dir: Option<&Path>,
    ) -> anyhow::Result<u64> {
        let start_offset = self.current_offset();
        if expected_len == 0 {
            return Ok(start_offset);
        }
        let next_end = start_offset
            .checked_add(expected_len)
            .ok_or_else(|| anyhow::anyhow!("ColdPackSink byte offset overflow"))?;
        self.spill_to_spool_if_needed(next_end, spool_dir)?;

        match &mut self.backend {
            ColdPackBackend::InMemory { buf, crc32c } => {
                let start_idx = buf.len();
                let add_len = usize::try_from(expected_len)?;
                buf.reserve(add_len);
                let copied = std::io::copy(&mut reader.take(expected_len), buf)?;
                anyhow::ensure!(
                    copied == expected_len,
                    "Short ColdPackSink stream append: expected {expected_len} bytes, copied {copied}"
                );
                *crc32c = crc32c::crc32c_append(*crc32c, &buf[start_idx..]);
            }
            ColdPackBackend::Spooled { spool, logical_len } => {
                let copied = std::io::copy(&mut reader.take(expected_len), spool.writer_mut())?;
                anyhow::ensure!(
                    copied == expected_len,
                    "Short ColdPackSink stream append: expected {expected_len} bytes, copied {copied}"
                );
                *logical_len = next_end;
            }
        }
        Ok(start_offset)
    }

    /// Flushes pending writes and returns `(payload_byte_len_excluding_header, payload_crc32c)`.
    pub fn flush_payload_stats(&mut self) -> anyhow::Result<(u64, u32)> {
        match &mut self.backend {
            ColdPackBackend::InMemory { buf, crc32c } => {
                Ok(((buf.len().saturating_sub(64)) as u64, *crc32c))
            }
            ColdPackBackend::Spooled { spool, .. } => {
                let (total_len, crc) = spool.flush_stats()?;
                Ok((total_len.saturating_sub(64), crc))
            }
        }
    }

    /// Splices `expected_payload_bytes` starting at offset `64` from an existing `.p3d.pack` file
    /// directly into this cold pack sink using kernel `copy_file_range(2)` (`std::io::copy` from
    /// `&File` to `&File`), reusing `precomputed_payload_crc` without touching or re-hashing
    /// conformation bytes in userspace (`INV-P3D-SEQUENTIAL-PACK-IO`).
    pub fn splice_existing_pack_payload(
        &mut self,
        src_pack_path: &Path,
        expected_payload_bytes: u64,
        precomputed_payload_crc: u32,
        spool_dir: Option<&Path>,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.current_offset() == 64,
            "splice_existing_pack_payload requires an empty ColdPackSink at offset 64"
        );
        let mut src_file = File::open(src_pack_path)?;
        let src_len = src_file.metadata()?.len();
        anyhow::ensure!(
            src_len >= 64u64.saturating_add(expected_payload_bytes),
            "Source pack {} too short ({src_len} B) for {expected_payload_bytes} B payload",
            src_pack_path.display()
        );
        src_file.seek(std::io::SeekFrom::Start(64))?;

        let Some(dir) = spool_dir else {
            let mut buf = vec![0u8; 64];
            buf.reserve(usize::try_from(expected_payload_bytes)?);
            let copied =
                std::io::copy(&mut (&mut src_file).take(expected_payload_bytes), &mut buf)?;
            anyhow::ensure!(
                copied == expected_payload_bytes,
                "Short pack payload copy: expected {expected_payload_bytes}, copied {copied}"
            );
            self.backend = ColdPackBackend::InMemory {
                buf,
                crc32c: precomputed_payload_crc,
            };
            return Ok(());
        };

        let mut spool = CrcSpool::create(dir)?;
        spool.writer_mut().write_all(&[0u8; 64])?;
        spool.writer_mut().flush()?;
        {
            let inner = spool.writer_mut().get_mut();
            let src_ref: &File = &src_file;
            let mut spliced = 0u64;
            while spliced < expected_payload_bytes {
                let win = (expected_payload_bytes - spliced).min(DEFAULT_SPOOL_EVICT_WINDOW_BYTES);
                let copied = std::io::copy(&mut src_ref.take(win), &mut inner.file)?;
                if copied == 0 {
                    anyhow::bail!(
                        "Short kernel pack splice from {}: expected {expected_payload_bytes}, copied {spliced}",
                        src_pack_path.display()
                    );
                }
                advise_dontneed_range(src_ref, 64 + spliced, copied);
                spliced += copied;
                inner.evictor.on_write(&inner.file, 64 + spliced);
            }
            inner.byte_len = 64 + expected_payload_bytes;
            inner.crc32c = precomputed_payload_crc;
        }
        self.backend = ColdPackBackend::Spooled {
            spool,
            logical_len: 64 + expected_payload_bytes,
        };
        Ok(())
    }

    /// Stamps [`RawPvpackHeader`] at offset `0` and [`RawPvpackFooter`] at `payload_total_bytes`,
    /// synchronizes the file, and materializes `pack_path` atomically.
    pub fn finalize_to_path(
        &mut self,
        pack_path: &Path,
        num_seqs: u64,
        num_clusters: u64,
        total_residues: u64,
        header_crc32c: u32,
        biological_digest: [u8; 32],
    ) -> anyhow::Result<(u64, u32)> {
        let (payload_bytes, payload_crc32c) = self.flush_payload_stats()?;
        let payload_total_bytes = payload_bytes + 64;

        let mut hdr = RawPvpackHeader {
            magic: PVPACK_MAGIC,
            num_seqs,
            num_clusters,
            total_residues,
            header_crc32c,
            payload_crc32c,
            pack_header_crc32c: 0,
            reserved: [0u8; 20],
        };
        hdr.pack_header_crc32c = compute_pvpack_header_crc32c(&hdr);

        let mut ftr = RawPvpackFooter {
            magic: PVPACK_MAGIC,
            payload_total_bytes,
            header_crc32c,
            payload_crc32c,
            biological_digest,
            footer_crc32c: 0,
            reserved: [0u8; 4],
        };
        ftr.footer_crc32c = compute_pvpack_footer_crc32c(&ftr);

        let tmp_pack_path = staging_path(pack_path);
        let _ = fs::remove_file(&tmp_pack_path);
        let guard = StagingTargetGuard::new_file(tmp_pack_path.clone());

        match &mut self.backend {
            ColdPackBackend::InMemory { buf, .. } => {
                buf[..64].copy_from_slice(bytemuck::bytes_of(&hdr));
                buf.extend_from_slice(bytemuck::bytes_of(&ftr));
                write_and_sync(&tmp_pack_path, buf)?;
            }
            ColdPackBackend::Spooled { spool, .. } => {
                spool.writer_mut().flush()?;
                let total_file_bytes = payload_total_bytes + 64;
                let file = &spool.writer_ref().file;
                file.write_all_at(bytemuck::bytes_of(&hdr), 0)?;
                file.write_all_at(bytemuck::bytes_of(&ftr), payload_total_bytes)?;
                let _ = file.set_len(total_file_bytes);
                file.sync_all()?;

                #[cfg(target_os = "linux")]
                let linked = {
                    use std::os::fd::AsRawFd;
                    let proc_fd = format!("/proc/self/fd/{}", file.as_raw_fd());
                    rustix::fs::linkat(
                        rustix::fs::CWD,
                        &proc_fd,
                        rustix::fs::CWD,
                        &tmp_pack_path,
                        rustix::fs::AtFlags::SYMLINK_FOLLOW,
                    )
                    .is_ok()
                };
                #[cfg(not(target_os = "linux"))]
                let linked = false;

                if !linked {
                    let out_file = File::create(&tmp_pack_path)?;
                    preallocate_file(
                        &out_file,
                        total_file_bytes.min(DEFAULT_SPOOL_EVICT_WINDOW_BYTES),
                    );
                    let mut out_writer = BufWriter::with_capacity(256 * 1024, out_file);
                    splice_file_to_writer(file, total_file_bytes, &mut out_writer)?;
                    out_writer.flush()?;
                    let _ = out_writer.get_ref().set_len(total_file_bytes);
                    out_writer.get_ref().sync_data()?;
                }
            }
        }

        fs::rename(&tmp_pack_path, pack_path)?;
        sync_parent_dir(pack_path);
        guard.disarm();
        Ok((payload_bytes, payload_crc32c))
    }
}

const MAX_RECORDED_ARTIFACTS: usize = 64;

#[derive(Clone)]
struct CachedInputArtifactEntry {
    file_len: u64,
    modified: Option<std::time::SystemTime>,
    disk_len: u64,
    disk_modified: Option<std::time::SystemTime>,
    artifact: OwnedInputArtifact,
}

impl CachedInputArtifactEntry {
    #[inline]
    fn matches(&self, len: u64, mtime: Option<std::time::SystemTime>) -> bool {
        (self.file_len == len && self.modified == mtime)
            || (self.disk_len == len && self.disk_modified == mtime)
    }
}

fn recorded_input_artifacts() -> &'static Mutex<HashMap<PathBuf, CachedInputArtifactEntry>> {
    static REGISTRY: OnceLock<Mutex<HashMap<PathBuf, CachedInputArtifactEntry>>> = OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(HashMap::new()))
}

fn record_completed_artifact(
    path: PathBuf,
    file_len: u64,
    modified: Option<std::time::SystemTime>,
    artifact: OwnedInputArtifact,
) {
    let cur_meta = std::fs::metadata(&path).ok();
    let disk_len = cur_meta.as_ref().map_or(file_len, std::fs::Metadata::len);
    let disk_modified = cur_meta
        .as_ref()
        .and_then(|m| m.modified().ok())
        .or(modified);
    if let Ok(mut map) = recorded_input_artifacts().lock() {
        if map.len() >= MAX_RECORDED_ARTIFACTS && !map.contains_key(&path) {
            map.clear();
        }
        map.insert(
            path,
            CachedInputArtifactEntry {
                file_len,
                modified,
                disk_len,
                disk_modified,
                artifact,
            },
        );
    }
}

/// Records a pre-hashed input artifact in the process-wide input artifact cache so subsequent
/// [`lookup_or_hash_input_artifact`] calls return in $O(1)$ without re-opening or re-reading `path`.
#[must_use]
pub fn record_completed_input_artifact(
    path: &Path,
    file_len: u64,
    modified: Option<std::time::SystemTime>,
    sha256: pvault_core::types::Sha256Digest,
) -> OwnedInputArtifact {
    let file_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_string();
    let artifact = OwnedInputArtifact::new(file_name, file_len, Some(sha256));
    record_completed_artifact(path.to_path_buf(), file_len, modified, artifact.clone());
    artifact
}

/// Returns `true` if `path` currently has a valid recorded [`OwnedInputArtifact`] entry matching its
/// on-disk byte length and modification timestamp.
#[must_use]
pub fn has_recorded_input_artifact(path: &Path) -> bool {
    let meta = std::fs::metadata(path).ok();
    let expected_len = meta.as_ref().map(std::fs::Metadata::len);
    let expected_mtime = meta.as_ref().and_then(|m| m.modified().ok());
    if let Some(len) = expected_len
        && let Ok(map) = recorded_input_artifacts().lock()
        && let Some(found) = map.get(path)
    {
        found.matches(len, expected_mtime)
    } else {
        false
    }
}

/// Computes the SHA-256 [`OwnedInputArtifact`] for an already-loaded in-memory file buffer `payload`
/// and records it in the artifact cache so subsequent lineage lookups avoid re-reading `path` from disk.
#[must_use]
pub fn record_in_memory_input_artifact(path: &Path, payload: &[u8]) -> OwnedInputArtifact {
    let modified = std::fs::metadata(path).ok().and_then(|m| m.modified().ok());
    let byte_len = payload.len() as u64;
    let mut hasher = Sha256Hasher::new();
    hasher.update(payload);
    record_completed_input_artifact(path, byte_len, modified, hasher.finalize())
}

/// Looks up a previously streamed [`OwnedInputArtifact`] for `path` (validating on-disk size and mtime),
/// or computes it on demand (e.g., for positional `pread64` `.ffdata` or small companion `.index` files).
#[must_use]
pub fn lookup_or_hash_input_artifact(path: &Path) -> OwnedInputArtifact {
    let meta = std::fs::metadata(path).ok();
    let expected_len = meta.as_ref().map(std::fs::Metadata::len);
    let expected_mtime = meta.as_ref().and_then(|m| m.modified().ok());

    if let Some(len) = expected_len
        && let Ok(map) = recorded_input_artifacts().lock()
        && let Some(found) = map.get(path)
        && found.matches(len, expected_mtime)
    {
        return found.artifact.clone();
    }
    let file_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_string();
    let Ok(mut file) = File::open(path) else {
        return OwnedInputArtifact::new(file_name, 1, None);
    };
    let mut hasher = Sha256Hasher::new();
    let mut byte_len = 0u64;
    let mut last_evicted_offset = 0u64;
    let mut buf = vec![0u8; STREAM_BUF_CAPACITY];
    loop {
        match file.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                hasher.update(&buf[..n]);
                byte_len += n as u64;
                if byte_len.saturating_sub(last_evicted_offset) >= DEFAULT_SPOOL_EVICT_WINDOW_BYTES
                {
                    let evict_end = (byte_len / DEFAULT_SPOOL_EVICT_WINDOW_BYTES)
                        * DEFAULT_SPOOL_EVICT_WINDOW_BYTES;
                    if evict_end > last_evicted_offset {
                        advise_dontneed_range(
                            &file,
                            last_evicted_offset,
                            evict_end - last_evicted_offset,
                        );
                        last_evicted_offset = evict_end;
                    }
                }
            }
            Err(_) => {
                return OwnedInputArtifact::new(file_name, byte_len, None);
            }
        }
    }
    if byte_len > last_evicted_offset {
        advise_dontneed_range(&file, last_evicted_offset, byte_len - last_evicted_offset);
    }
    let artifact = OwnedInputArtifact::new(file_name, byte_len, Some(hasher.finalize()));
    record_completed_artifact(
        path.to_path_buf(),
        byte_len,
        expected_mtime,
        artifact.clone(),
    );
    artifact
}

struct HashingFileReader {
    file: File,
    hasher: Sha256Hasher,
    byte_len: u64,
    last_evicted_offset: u64,
    evict_source: bool,
}

impl HashingFileReader {
    fn new(file: File, evict_source: bool) -> Self {
        Self {
            file,
            hasher: Sha256Hasher::new(),
            byte_len: 0,
            last_evicted_offset: 0,
            evict_source,
        }
    }

    fn drain_remaining_and_finalize(mut self, path: &Path) -> (u64, OwnedInputArtifact) {
        let mut drain_buf = [0u8; 16 * 1024];
        while let Ok(n) = self.read(&mut drain_buf) {
            if n == 0 {
                break;
            }
        }
        let len = self.byte_len;
        if self.evict_source {
            punch_and_truncate_consumed_source_file(&self.file, len);
        } else if len > self.last_evicted_offset {
            advise_dontneed_range(
                &self.file,
                self.last_evicted_offset,
                len - self.last_evicted_offset,
            );
        }
        let file_name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_string();
        (
            len,
            OwnedInputArtifact::new(file_name, len, Some(self.hasher.finalize())),
        )
    }
}

impl Read for HashingFileReader {
    #[inline]
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = self.file.read(buf)?;
        if n > 0 {
            self.hasher.update(&buf[..n]);
            self.byte_len += n as u64;
            if self.byte_len.saturating_sub(self.last_evicted_offset)
                >= DEFAULT_SPOOL_EVICT_WINDOW_BYTES
            {
                let evict_end = (self.byte_len / DEFAULT_SPOOL_EVICT_WINDOW_BYTES)
                    * DEFAULT_SPOOL_EVICT_WINDOW_BYTES;
                if evict_end > self.last_evicted_offset {
                    let span_len = evict_end - self.last_evicted_offset;
                    if self.evict_source {
                        punch_or_evict_owned_spool_range(
                            &self.file,
                            self.last_evicted_offset,
                            span_len,
                        );
                    } else {
                        advise_dontneed_range(&self.file, self.last_evicted_offset, span_len);
                    }
                    self.last_evicted_offset = evict_end;
                }
            }
        }
        Ok(n)
    }
}

/// Pipelined background file stream
/// that offloads `MultiGzDecoder` decompression and FIPS 180-4 SHA-256 input hashing onto a
/// dedicated producer thread with a byte-budgeted (`stream_lookahead_bytes`) recycling channel.
pub struct BufferedFileStream {
    data_rx: Option<std::sync::mpsc::Receiver<std::io::Result<Vec<u8>>>>,
    free_tx: Option<std::sync::mpsc::SyncSender<Vec<u8>>>,
    producer_handle: Option<std::thread::JoinHandle<()>>,
    cur_chunk: Vec<u8>,
    pos: usize,
    eof: bool,
}

impl BufferedFileStream {
    pub fn open(path: &Path) -> anyhow::Result<Self> {
        let evict_source = evict_consumed_source_files_enabled();
        let file = open_source_file_for_stream(path, evict_source)?;
        let modified = file.metadata().ok().and_then(|m| m.modified().ok());
        let is_gz_ext = path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("gz") || ext.eq_ignore_ascii_case("tgz"));

        let lookahead_bytes = crate::config::PvaultResourceConfig::global()
            .ingest
            .stream_lookahead_bytes
            .get()
            .as_usize();
        let channel_depth = (lookahead_bytes / STREAM_BUF_CAPACITY).clamp(8, 256);

        let (data_tx, data_rx) =
            std::sync::mpsc::sync_channel::<std::io::Result<Vec<u8>>>(channel_depth);
        let (free_tx, free_rx) = std::sync::mpsc::sync_channel::<Vec<u8>>(channel_depth);
        let path_owned = path.to_path_buf();

        let producer_handle = std::thread::spawn(move || {
            let mut buffered = BufReader::with_capacity(
                STREAM_BUF_CAPACITY,
                HashingFileReader::new(file, evict_source),
            );
            let is_gz_magic = buffered
                .fill_buf()
                .is_ok_and(|b| b.len() >= 2 && b[0] == 0x1f && b[1] == 0x8b);
            if is_gz_ext || is_gz_magic {
                let mut decoder = MultiGzDecoder::new(buffered);
                let ok = pump_reader_to_channel(&mut decoder, &data_tx, &free_rx);
                if ok {
                    let hashing_inner = decoder.into_inner().into_inner();
                    let (len, artifact) = hashing_inner.drain_remaining_and_finalize(&path_owned);
                    record_completed_artifact(path_owned, len, modified, artifact);
                }
                drop(data_tx);
            } else {
                let ok = pump_reader_to_channel(&mut buffered, &data_tx, &free_rx);
                if ok {
                    let hashing_inner = buffered.into_inner();
                    let (len, artifact) = hashing_inner.drain_remaining_and_finalize(&path_owned);
                    record_completed_artifact(path_owned, len, modified, artifact);
                }
                drop(data_tx);
            }
        });

        Ok(Self {
            data_rx: Some(data_rx),
            free_tx: Some(free_tx),
            producer_handle: Some(producer_handle),
            cur_chunk: Vec::new(),
            pos: 0,
            eof: false,
        })
    }

    /// Returns a non-consuming view of the first available chunk in the stream so callers can
    /// classify format headers without re-opening or re-decompressing the file.
    #[inline]
    pub fn peek_prefix(&mut self) -> std::io::Result<&[u8]> {
        self.fill_buf()
    }
}

impl Drop for BufferedFileStream {
    fn drop(&mut self) {
        let _ = self.data_rx.take();
        let _ = self.free_tx.take();
        if let Some(handle) = self.producer_handle.take() {
            let _ = handle.join();
        }
    }
}

fn pump_reader_to_channel<R: Read>(
    reader: &mut R,
    data_tx: &std::sync::mpsc::SyncSender<std::io::Result<Vec<u8>>>,
    free_rx: &std::sync::mpsc::Receiver<Vec<u8>>,
) -> bool {
    loop {
        let mut buf = free_rx
            .try_recv()
            .unwrap_or_else(|_| Vec::with_capacity(STREAM_BUF_CAPACITY));
        buf.resize(STREAM_BUF_CAPACITY, 0);
        let mut filled = 0usize;
        while filled < STREAM_BUF_CAPACITY {
            match reader.read(&mut buf[filled..]) {
                Ok(0) => break,
                Ok(n) => filled += n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                Err(e) => {
                    let _ = data_tx.send(Err(e));
                    return false;
                }
            }
        }
        if filled == 0 {
            return true;
        }
        buf.truncate(filled);
        if data_tx.send(Ok(buf)).is_err() {
            return false;
        }
    }
}

impl Read for BufferedFileStream {
    #[inline]
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        let avail = self.fill_buf()?;
        if avail.is_empty() {
            return Ok(0);
        }
        let n = avail.len().min(out.len());
        out[..n].copy_from_slice(&avail[..n]);
        self.consume(n);
        Ok(n)
    }
}

impl BufRead for BufferedFileStream {
    #[inline]
    fn fill_buf(&mut self) -> std::io::Result<&[u8]> {
        while self.pos >= self.cur_chunk.len() && !self.eof {
            if self.cur_chunk.capacity() >= STREAM_BUF_CAPACITY {
                let recycled = std::mem::take(&mut self.cur_chunk);
                if let Some(ref tx) = self.free_tx {
                    let _ = tx.try_send(recycled);
                }
            } else {
                self.cur_chunk.clear();
            }
            self.pos = 0;
            let Some(ref rx) = self.data_rx else {
                self.eof = true;
                break;
            };
            match rx.recv() {
                Ok(Ok(chunk)) => {
                    self.cur_chunk = chunk;
                }
                Ok(Err(err)) => {
                    self.eof = true;
                    return Err(err);
                }
                Err(_) => {
                    self.eof = true;
                    break;
                }
            }
        }
        Ok(&self.cur_chunk[self.pos..])
    }

    #[inline]
    fn consume(&mut self, amt: usize) {
        self.pos = (self.pos + amt).min(self.cur_chunk.len());
    }
}

/// Snapshot of unprivileged available and total filesystem bytes (`statvfs`, `INV-INGEST-PREFLIGHT-DAG`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct FilesystemSpaceSnapshot {
    pub available_bytes: u64,
    pub total_bytes: u64,
}

/// Warning record for an existing target artifact whose POSIX link count exceeds `1` (`st_nlink > 1`),
/// indicating that unlinking or overwriting the path alone will not free underlying filesystem blocks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HardlinkedArtifactWarning {
    pub path: PathBuf,
    pub nlink: u64,
    pub byte_len: u64,
}

/// Closed preflight disk-headroom policy mapping resolved regular-file `input_bytes` to minimum
/// fail-fast and advisory warning byte thresholds (`INV-INGEST-PREFLIGHT-DAG`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum DiskHeadroomPolicy {
    /// Source files remain on disk throughout ingestion (`--keep-source` / default).
    RetainSource = 0,
    /// Source files are progressively hole-punched (`64 MiB` `FALLOC_FL_PUNCH_HOLE`) and truncated (`--evict-source`).
    EvictSource = 1,
    /// Zero-redecode `merge-3d` writing a complete consolidated `.p3d` quartet alongside input vault(s).
    Merge3dCopy = 2,
}

const _: () = assert!(core::mem::size_of::<DiskHeadroomPolicy>() == 1);

impl DiskHeadroomPolicy {
    /// Minimum unprivileged free filesystem bytes required before ingestion starts (`64 MiB` floor).
    #[inline]
    #[must_use]
    pub const fn min_free_bytes(self, input_bytes: u64) -> u64 {
        const MIN_FLOOR: u64 = 64 * 1024 * 1024;
        match self {
            Self::RetainSource => {
                let half = input_bytes / 2;
                if half > MIN_FLOOR { half } else { MIN_FLOOR }
            }
            Self::EvictSource => {
                let fifth = input_bytes / 5;
                if fifth > MIN_FLOOR { fifth } else { MIN_FLOOR }
            }
            Self::Merge3dCopy => input_bytes.saturating_add(MIN_FLOOR),
        }
    }

    /// Advisory free-space threshold below which a preflight warning is emitted (`256 MiB` floor).
    #[inline]
    #[must_use]
    pub const fn warn_free_bytes(self, input_bytes: u64) -> u64 {
        const WARN_FLOOR: u64 = 256 * 1024 * 1024;
        match self {
            Self::RetainSource => {
                if input_bytes > WARN_FLOOR {
                    input_bytes
                } else {
                    WARN_FLOOR
                }
            }
            Self::EvictSource => {
                let third = input_bytes / 3;
                if third > WARN_FLOOR {
                    third
                } else {
                    WARN_FLOOR
                }
            }
            Self::Merge3dCopy => {
                let with_margin = input_bytes.saturating_add(input_bytes / 4);
                if with_margin > WARN_FLOOR {
                    with_margin
                } else {
                    WARN_FLOOR
                }
            }
        }
    }
}

#[inline]
fn saturating_u128_to_u64(val: u128) -> u64 {
    u64::try_from(val).unwrap_or(u64::MAX)
}

/// Queries unprivileged available and total filesystem bytes via `statvfs` on `target_dir`
/// (walking up to the nearest existing ancestor directory if `target_dir` has not been created yet).
#[must_use]
pub fn probe_filesystem_space(target_dir: &Path) -> Option<FilesystemSpaceSnapshot> {
    #[cfg(target_os = "linux")]
    {
        let probe_path = target_dir
            .ancestors()
            .find(|p| !p.as_os_str().is_empty() && p.exists())
            .unwrap_or_else(|| Path::new("."));
        let stat = rustix::fs::statvfs(probe_path).ok()?;
        let frsize = if stat.f_frsize > 0 {
            u128::from(stat.f_frsize)
        } else {
            u128::from(stat.f_bsize)
        };
        if frsize == 0 {
            return None;
        }
        let available_bytes =
            saturating_u128_to_u64(u128::from(stat.f_bavail).saturating_mul(frsize));
        let total_bytes = saturating_u128_to_u64(u128::from(stat.f_blocks).saturating_mul(frsize));
        Some(FilesystemSpaceSnapshot {
            available_bytes,
            total_bytes,
        })
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = target_dir;
        None
    }
}

/// Inspects `paths` and returns a [`HardlinkedArtifactWarning`] for every existing regular file
/// with POSIX `st_nlink > 1` (`INV-INGEST-PREFLIGHT-DAG`).
#[must_use]
pub fn detect_hardlink_shadows(paths: &[PathBuf]) -> Vec<HardlinkedArtifactWarning> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let mut warnings = Vec::new();
        for path in paths {
            if let Ok(meta) = fs::metadata(path)
                && meta.is_file()
                && meta.nlink() > 1
            {
                warnings.push(HardlinkedArtifactWarning {
                    path: path.clone(),
                    nlink: meta.nlink(),
                    byte_len: meta.len(),
                });
            }
        }
        warnings
    }
    #[cfg(not(unix))]
    {
        let _ = paths;
        Vec::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;

    #[test]
    fn test_anonymous_spools_leave_zero_directory_entries_and_splice_cleanly() -> anyhow::Result<()>
    {
        let temp_dir = tempfile::tempdir()?;
        let spool_dir = temp_dir.path();

        // 1. Create active CrcSpool and BufTempFile inside spool_dir
        let mut crc_spool = CrcSpool::create(spool_dir)?;
        let payload_a = vec![0xA5u8; 65_536];
        crc_spool.writer_mut().write_all(&payload_a)?;
        let (byte_len, crc) = crc_spool.flush_stats()?;
        assert_eq!(byte_len, payload_a.len() as u64);
        assert_eq!(crc, crc32c::crc32c(&payload_a));

        let mut buf_temp = BufTempFile::create(spool_dir)?;
        let payload_b = vec![0x5Au8; 32_768];
        buf_temp.writer.write_all(&payload_b)?;

        // Verify anonymous spool fd invariant: zero directory entries exist in spool_dir while files are open!
        let visible_entries: Vec<_> = fs::read_dir(spool_dir)?.collect();
        assert!(
            visible_entries.is_empty(),
            "Expected 0 visible directory entries for O_TMPFILE spools, found {}",
            visible_entries.len()
        );

        // Verify rewind invariant on BufTempFile
        let mut reader = buf_temp.into_reader()?;
        let mut read_back_b = Vec::new();
        reader.read_to_end(&mut read_back_b)?;
        assert_eq!(read_back_b, payload_b);

        // Verify splice cursor sync and length verification via SectionPayload::Spool
        let target_path = spool_dir.join("spliced_output.bin");
        let target_file = File::create(&target_path)?;
        let header_slice = b"PVAULT_HEADER_PREFIX";
        let footer_slice = b"PVAULT_FOOTER_SUFFIX";
        let total_expected = header_slice.len() + payload_a.len() + footer_slice.len();
        preallocate_file(&target_file, total_expected as u64);

        let mut writer = BufWriter::with_capacity(64 * 1024, target_file);
        SectionPayload::Slice(header_slice).write_to(&mut writer)?;
        SectionPayload::Spool {
            file: &crc_spool.writer_ref().file,
            byte_len,
            crc32c: crc,
        }
        .write_to(&mut writer)?;
        SectionPayload::Slice(footer_slice).write_to(&mut writer)?;
        writer.flush()?;

        let final_bytes = fs::read(&target_path)?;
        assert_eq!(final_bytes.len(), total_expected);
        assert_eq!(&final_bytes[..header_slice.len()], header_slice);
        assert_eq!(
            &final_bytes[header_slice.len()..header_slice.len() + payload_a.len()],
            payload_a.as_slice()
        );
        assert_eq!(
            &final_bytes[header_slice.len() + payload_a.len()..],
            footer_slice
        );
        Ok(())
    }

    #[test]
    fn test_cold_pack_sink_zero_copy_otmpfile_linkat_and_envelope_validation() -> anyhow::Result<()>
    {
        use crate::format::validate_pvpack_envelope;

        let temp_dir = tempfile::tempdir()?;
        let spool_dir = temp_dir.path();
        let mut sink = ColdPackSink::new();

        // Force spill over 8 MiB threshold into anonymous O_TMPFILE, with unaligned tail length
        let block_a = vec![0x3Cu8; 5 * 1024 * 1024];
        let block_b = vec![0x9Au8; 4 * 1024 * 1024 + 3];
        let (off_a, len_a) = sink.append_aligned(&block_a, 64, Some(spool_dir))?;
        let (off_b, len_b) = sink.append_aligned(&block_b, 1, Some(spool_dir))?;
        let off_a_usize = usize::try_from(off_a)?;
        let off_b_usize = usize::try_from(off_b)?;
        assert_eq!(off_a_usize, 64);
        assert_eq!(len_a as usize, block_a.len());
        assert_eq!(off_b_usize, 64 + block_a.len());
        assert_eq!(len_b as usize, block_b.len());

        // Verify anonymous spool fd while ColdPackSink is spooled
        let visible_entries: Vec<_> = fs::read_dir(spool_dir)?.collect();
        assert!(visible_entries.is_empty());

        let pack_path = spool_dir.join("test_vault.pvpack");
        let bio_digest = [0x42u8; 32];
        let (payload_bytes, payload_crc) =
            sink.finalize_to_path(&pack_path, 1_000, 100, 250_000, 0xCAFE_BABE, bio_digest)?;
        assert_eq!(
            usize::try_from(payload_bytes)?,
            block_a.len() + block_b.len()
        );

        let disk_bytes = fs::read(&pack_path)?;
        let validated_total = validate_pvpack_envelope(
            &disk_bytes,
            0xCAFE_BABE,
            payload_crc,
            1_000,
            100,
            Some(bio_digest),
        )?;
        assert_eq!(validated_total, payload_bytes + 64);
        // Mismatched header_crc32c, payload_crc32c, cardinality, or biological_digest must fail fast
        assert!(
            validate_pvpack_envelope(
                &disk_bytes,
                0xDEAD_BEEF,
                payload_crc,
                1_000,
                100,
                Some(bio_digest)
            )
            .is_err()
        );
        assert!(
            validate_pvpack_envelope(
                &disk_bytes,
                0xCAFE_BABE,
                payload_crc ^ 1,
                1_000,
                100,
                Some(bio_digest)
            )
            .is_err()
        );
        assert!(
            validate_pvpack_envelope(
                &disk_bytes,
                0xCAFE_BABE,
                payload_crc,
                1_001,
                100,
                Some(bio_digest)
            )
            .is_err()
        );
        assert!(
            validate_pvpack_envelope(
                &disk_bytes,
                0xCAFE_BABE,
                payload_crc,
                1_000,
                100,
                Some([0x99u8; 32])
            )
            .is_err()
        );
        assert_eq!(
            &disk_bytes[off_a_usize..off_a_usize + len_a as usize],
            block_a.as_slice()
        );
        assert_eq!(
            &disk_bytes[off_b_usize..off_b_usize + len_b as usize],
            block_b.as_slice()
        );
        Ok(())
    }

    #[test]
    fn test_rolling_spool_hole_punch_and_owned_spool_reader_reclaim_blocks() -> anyhow::Result<()> {
        let temp_dir = tempfile::tempdir()?;
        let spool_dir = temp_dir.path();

        // Write 140 MiB (> 2 * 64 MiB windows) to both CrcSpool and BufTempFile
        let chunk_size = 4 * 1024 * 1024;
        let num_chunks = 35usize; // 140 MiB
        let total_expected_bytes = (chunk_size * num_chunks) as u64;

        let mut crc_spool = CrcSpool::create(spool_dir)?;
        let mut buf_temp = BufTempFile::create(spool_dir)?;
        let mut expected_crc = 0u32;

        for i in 0..num_chunks {
            #[expect(clippy::cast_possible_truncation, reason = "i < 35 fits in u8")]
            let fill_byte = (i as u8).wrapping_mul(37).wrapping_add(11);
            let chunk = vec![fill_byte; chunk_size];
            expected_crc = crc32c::crc32c_append(expected_crc, &chunk);
            crc_spool.writer_mut().write_all(&chunk)?;
            buf_temp.writer.write_all(&chunk)?;
        }

        let (byte_len, actual_crc) = crc_spool.flush_stats()?;
        assert_eq!(byte_len, total_expected_bytes);
        assert_eq!(actual_crc, expected_crc);
        assert_eq!(
            crc_spool.writer_ref().evictor.preallocated_end_offset,
            3 * DEFAULT_SPOOL_EVICT_WINDOW_BYTES
        );
        assert_eq!(
            crc_spool.writer_ref().file.metadata()?.len(),
            total_expected_bytes
        );

        // 1. Verify OwnedSpoolReader (via BufTempFile::into_reader) punches holes across 64 MiB windows
        //    and truncates to 0 on drop while streaming all 140 MiB accurately.
        let mut reader = buf_temp.into_reader()?;
        let mut stream_crc = 0u32;
        let mut stream_bytes = 0u64;
        let mut read_buf = vec![0u8; 1024 * 1024];
        loop {
            let n = reader.read(&mut read_buf)?;
            if n == 0 {
                break;
            }
            stream_crc = crc32c::crc32c_append(stream_crc, &read_buf[..n]);
            stream_bytes += n as u64;
        }
        assert_eq!(stream_bytes, total_expected_bytes);
        assert_eq!(stream_crc, expected_crc);
        let reader_fd_clone = reader.file_ref().try_clone()?;
        drop(reader);
        assert_eq!(reader_fd_clone.metadata()?.len(), 0);
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::fs::MetadataExt;
            assert_eq!(reader_fd_clone.metadata()?.blocks(), 0);
        }

        // 2. Verify splice_file_to_writer splices across 64 MiB windows, truncates the source spool
        //    to 0 bytes, and produces an exact CRC-verified output file.
        let out_path = spool_dir.join("spliced_140m.bin");
        let out_file = File::create(&out_path)?;
        let mut out_writer = BufWriter::with_capacity(256 * 1024, out_file);
        splice_file_to_writer(
            &crc_spool.writer_ref().file,
            total_expected_bytes,
            &mut out_writer,
        )?;
        out_writer.flush()?;

        assert_eq!(crc_spool.writer_ref().file.metadata()?.len(), 0);
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::fs::MetadataExt;
            assert_eq!(crc_spool.writer_ref().file.metadata()?.blocks(), 0);
        }

        let artifact = lookup_or_hash_input_artifact(&out_path);
        assert_eq!(artifact.byte_len.get(), total_expected_bytes);
        assert!(artifact.sha256.is_some());
        Ok(())
    }

    #[test]
    fn test_filesystem_space_hardlink_shadows_and_headroom_monotonicity() -> anyhow::Result<()> {
        let temp_dir = tempfile::tempdir()?;
        let missing_child = temp_dir.path().join("uncreated_staging_subdir");
        let snap = probe_filesystem_space(&missing_child)
            .ok_or_else(|| anyhow::anyhow!("expected statvfs snapshot on Linux"))?;
        assert!(snap.total_bytes > 0);
        assert!(snap.available_bytes <= snap.total_bytes);

        let primary = temp_dir.path().join("vault.pvault");
        let linked = temp_dir.path().join("live_vault.pvault");
        fs::write(&primary, vec![0x55u8; 4096])?;
        assert!(detect_hardlink_shadows(std::slice::from_ref(&primary)).is_empty());

        fs::hard_link(&primary, &linked)?;
        let shadows = detect_hardlink_shadows(std::slice::from_ref(&primary));
        assert_eq!(shadows.len(), 1);
        assert_eq!(shadows[0].nlink, 2);
        assert_eq!(shadows[0].byte_len, 4096);

        fs::remove_file(&linked)?;
        assert!(detect_hardlink_shadows(std::slice::from_ref(&primary)).is_empty());

        for policy in [
            DiskHeadroomPolicy::RetainSource,
            DiskHeadroomPolicy::EvictSource,
            DiskHeadroomPolicy::Merge3dCopy,
        ] {
            let mut prev_min = 0u64;
            let mut prev_warn = 0u64;
            for gib in [0u64, 1, 10, 100, 300] {
                let bytes = gib * 1024 * 1024 * 1024;
                let min_b = policy.min_free_bytes(bytes);
                let warn_b = policy.warn_free_bytes(bytes);
                assert!(min_b >= prev_min);
                assert!(warn_b >= prev_warn);
                assert!(warn_b >= min_b);
                prev_min = min_b;
                prev_warn = warn_b;
            }
        }
        Ok(())
    }
}
