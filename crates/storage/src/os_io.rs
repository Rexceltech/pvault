//! Centralized Read-Only Immutable `mmap` Tiering, Runtime-Page-Aligned Extent Coalescing,
//! & Batched `process_madvise(2)` / `madvise(2)` Hints (`pvault_storage::os_io`).
//!
//! Enforces:
//! - `INV-OS-MMAP-TIERS-1`: Single canonical opener for immutable read-only archives, sidecars,
//!   and neural weights (`MmapTier::{HotIndex, HotModel, ColdPack}`).
//! - `INV-PROCESS-MADVISE-COALESCE-2`: Runtime OS page-size alignment (`rustix::param::page_size()`),
//!   explicit [`CoalescePolicy`] (`GapBridgeEbs256K` vs. `ExactContiguousOnly`), and batched Linux
//!   `process_madvise(2)` (`IOV_MAX = 1024`) with fork-safe cached `pidfd_open(2)` and automatic
//!   per-advice fallback to `madvise(2)`.
//! - `INV-COLD-DEMOTE-SCOPED-3`: `COLD_DEMOTE_MIN_SHARD_BYTES` (`16 GiB`) floor ensuring compact
//!   resident packs (`structures.p3d.pack`, `sprot2503.pvpack`) are never demoted by query paths.

use memmap2::{Advice, Mmap};
use pvault_core::types::ByteExtent;
use std::fs::File;
use std::sync::Arc;
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
use std::sync::OnceLock;

/// Minimum byte span (`2 MiB`) eligible for `MADV_HUGEPAGE` 2 MiB PMD promotion.
pub const MIN_HUGEPAGE_SPAN_BYTES: usize = 2 * 1024 * 1024;

/// Maximum gap (`64 KiB`) bridged between nearby extents under [`CoalescePolicy::GapBridgeEbs256K`].
pub const EXTENT_COALESCE_GAP_BYTES: usize = 64 * 1024;

/// Maximum merged span (`256 KiB`, matching AWS EBS `gp3`'s single-IOPS billing unit) allowed
/// when gap-bridging under [`CoalescePolicy::GapBridgeEbs256K`]. Single extents whose own
/// runtime-page-aligned length already exceeds this bound are emitted verbatim without splitting.
pub const EXTENT_COALESCE_MAX_SPAN_BYTES: usize = 256 * 1024;

/// Minimum cold-pack shard byte size (`16 GiB`) eligible for runtime `MADV_COLD` LRU demotion
/// (`INV-COLD-DEMOTE-SCOPED-3`), protecting pre-warmed resident packs such as `structures.p3d.pack`
/// (`6.46 GiB`) and `sprot2503.pvpack` (`80 MiB`) from query-time eviction.
pub const COLD_DEMOTE_MIN_SHARD_BYTES: usize = 16 * 1024 * 1024 * 1024;

/// Closed 1-byte tier ADT governing whole-file OS page-cache policy on immutable read-only `mmap`s
/// (`INV-OS-MMAP-TIERS-1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum MmapTier {
    /// Hot index or sidecar (`.pvault`, `.p3d`, `.pdom`, `.pvtax`, `.p3djoin`): whole-file
    /// `MADV_NORMAL` + `MADV_HUGEPAGE` when `len >= 2 MiB`.
    HotIndex = 1,
    /// Hot immutable neural weight file (`.pvvep`, `.pvtopo`): whole-file `MADV_NORMAL` +
    /// `MADV_HUGEPAGE` when `len >= 2 MiB`.
    HotModel = 2,
    /// Cold random-access payload pack (`.pvpack`, `.p3d.pack`): whole-file `MADV_RANDOM`.
    ColdPack = 3,
}

const _: () = assert!(core::mem::size_of::<Option<MmapTier>>() == 1);

/// Closed 1-byte OS extent-hint kind for batched `process_madvise(2)` / `madvise(2)`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum ExtentAdvice {
    /// Asynchronous kernel readahead (`MADV_WILLNEED`).
    WillNeed = 1,
    /// Non-destructive LRU demotion (`MADV_COLD`), strictly gated by [`COLD_DEMOTE_MIN_SHARD_BYTES`].
    Cold = 2,
}

const _: () = assert!(core::mem::size_of::<Option<ExtentAdvice>>() == 1);

/// Closed 1-byte span coalescing policy separating EBS gap-bridging prefetch from strict
/// contiguous-only header-page scanning (`INV-PROCESS-MADVISE-COALESCE-2`, `INV-DESC-CHUNK-PREFETCH-EXACT`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum CoalescePolicy {
    /// Merge sorted, runtime-page-aligned spans across gaps `<= 64 KiB` up to a `256 KiB` merged
    /// span cap (preserving single extents `> 256 KiB` verbatim).
    GapBridgeEbs256K = 1,
    /// Merge strictly overlapping or directly contiguous (`gap = 0`) page-aligned spans without
    /// ever crossing non-matching pages or interleaved MSA delta blocks.
    ExactContiguousOnly = 2,
}

const _: () = assert!(core::mem::size_of::<Option<CoalescePolicy>>() == 1);

/// Returns the cached runtime OS virtual memory page size in bytes (`>= 4096`, power of two).
#[inline]
#[must_use]
pub fn runtime_page_size() -> usize {
    static CACHED_PAGE_SIZE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CACHED_PAGE_SIZE.get_or_init(|| {
        #[cfg(unix)]
        {
            let ps = rustix::param::page_size();
            if ps >= 4096 && ps.is_power_of_two() {
                return ps;
            }
        }
        4096
    })
}

/// Returns `true` iff a cold-pack shard of length `shard_len` meets the `16 GiB` floor for
/// runtime `MADV_COLD` LRU demotion (`INV-COLD-DEMOTE-SCOPED-3`).
#[inline]
#[must_use]
pub const fn should_demote_cold_shard(shard_len: usize) -> bool {
    shard_len >= COLD_DEMOTE_MIN_SHARD_BYTES
}

/// Advises the OS kernel that `[offset..offset + len)` inside `mmap` is eligible for `2 MiB`
/// Transparent Huge Pages (`MADV_HUGEPAGE`) when `len >= 2 MiB` (`INV-MADVISE-2TIER-WHOLE-FILE-THP-1`).
#[inline]
pub fn advise_hugepage_span(mmap: &Mmap, offset: usize, len: usize) {
    #[cfg(target_os = "linux")]
    if len >= MIN_HUGEPAGE_SPAN_BYTES && offset.saturating_add(len) <= mmap.len() {
        let _ = mmap.advise_range(Advice::HugePage, offset, len);
    }
    #[cfg(not(target_os = "linux"))]
    let _ = (mmap, offset, len);
}

/// Advises the kernel that `[offset..offset + len)` is accessed randomly (`MADV_RANDOM`).
#[inline]
pub fn advise_random_span(mmap: &Mmap, offset: usize, len: usize) {
    if len > 0 && offset.saturating_add(len) <= mmap.len() {
        let _ = mmap.advise_range(Advice::Random, offset, len);
    }
}

/// Maps an immutable read-only snapshot file (`file`) and applies its canonical [`MmapTier`]
/// whole-file kernel hint (`INV-OS-MMAP-TIERS-1`).
///
/// # Errors
/// Returns an `io::Error` if the underlying `mmap(2)` call fails.
pub fn map_immutable_file(file: &File, tier: MmapTier) -> std::io::Result<Mmap> {
    #[expect(
        unsafe_code,
        reason = "Centralized read-only Mmap::map over immutable analytical snapshots staged atomically via rename (INV-OS-MMAP-TIERS-1)"
    )]
    // SAFETY: Callers pass immutable read-only `.pvault`/`.pvpack`/`.p3d`/`.p3d.pack`/`.pdom`/
    // `.pvtax`/`.p3djoin`/`.pvvep`/`.pvtopo` snapshots written atomically via temp-file rename
    // and never mutated or truncated in place.
    let mmap = unsafe { Mmap::map(file)? };
    apply_tier_advice(&mmap, tier);
    Ok(mmap)
}

/// Applies the canonical whole-file [`MmapTier`] advice to an existing read-only `Mmap`.
#[inline]
pub fn apply_tier_advice(mmap: &Mmap, tier: MmapTier) {
    match tier {
        MmapTier::HotIndex | MmapTier::HotModel => {
            advise_hugepage_span(mmap, 0, mmap.len());
        }
        MmapTier::ColdPack => {
            advise_random_span(mmap, 0, mmap.len());
        }
    }
}

/// Aligns `[offset..offset + len)` to runtime `page_size` boundaries (flooring `start`, ceiling
/// `end`, clamped to `mmap_len`), returning `(aligned_start, aligned_end)` as a half-open byte
/// range, or `None` if empty or out of bounds.
#[inline]
#[must_use]
pub(crate) fn align_span_to_page_size(
    offset: usize,
    len: usize,
    mmap_len: usize,
    page_size: usize,
) -> Option<(usize, usize)> {
    if len == 0 || offset >= mmap_len || page_size == 0 || !page_size.is_power_of_two() {
        return None;
    }
    let raw_end = offset.saturating_add(len).min(mmap_len);
    if raw_end <= offset {
        return None;
    }
    let mask = page_size - 1;
    let aligned_start = offset & !mask;
    let aligned_end = raw_end.saturating_add(mask) & !mask;
    let clamped_end = aligned_end.min(mmap_len);
    (clamped_end > aligned_start).then_some((aligned_start, clamped_end))
}

/// Sorts (if unsorted) and coalesces half-open page-aligned `(start, end)` spans in place
/// according to `policy` (`INV-PROCESS-MADVISE-COALESCE-2`).
pub(crate) fn coalesce_page_aligned_spans(spans: &mut Vec<(usize, usize)>, policy: CoalescePolicy) {
    if spans.len() <= 1 {
        return;
    }
    let is_sorted = spans.windows(2).all(|w| w[0] <= w[1]);
    if !is_sorted {
        spans.sort_unstable();
    }
    let mut write_idx = 0usize;
    let mut cur_start = spans[0].0;
    let mut cur_end = spans[0].1;

    for idx in 1..spans.len() {
        let (next_start, next_end) = spans[idx];
        let merge = if next_start <= cur_end {
            true
        } else {
            match policy {
                CoalescePolicy::ExactContiguousOnly => false,
                CoalescePolicy::GapBridgeEbs256K => {
                    let gap_ok = next_start <= cur_end.saturating_add(EXTENT_COALESCE_GAP_BYTES);
                    let merged_end = cur_end.max(next_end);
                    gap_ok && merged_end.saturating_sub(cur_start) <= EXTENT_COALESCE_MAX_SPAN_BYTES
                }
            }
        };
        if merge {
            cur_end = cur_end.max(next_end);
        } else {
            spans[write_idx] = (cur_start, cur_end);
            write_idx += 1;
            cur_start = next_start;
            cur_end = next_end;
        }
    }
    spans[write_idx] = (cur_start, cur_end);
    spans.truncate(write_idx + 1);
}

#[inline]
fn advise_single_aligned_span(mmap: &Mmap, start: usize, len: usize, advice: ExtentAdvice) {
    if len == 0 || start.saturating_add(len) > mmap.len() {
        return;
    }
    match advice {
        ExtentAdvice::WillNeed => {
            let _ = mmap.advise_range(Advice::WillNeed, start, len);
        }
        ExtentAdvice::Cold => {
            #[cfg(target_os = "linux")]
            {
                let ptr = (mmap.as_ptr() as usize + start) as *mut core::ffi::c_void;
                #[expect(
                    unsafe_code,
                    reason = "MADV_COLD is a non-destructive page-cache LRU demotion hint over runtime-page-aligned validated Mmap bounds"
                )]
                // SAFETY: `start..start + len` is runtime-page-aligned and within `mmap.len()`,
                // and `LinuxCold` (`MADV_COLD`) is a non-destructive kernel LRU aging hint.
                let _ = unsafe { rustix::mm::madvise(ptr, len, rustix::mm::Advice::LinuxCold) };
            }
            #[cfg(not(target_os = "linux"))]
            let _ = (mmap, start, len);
        }
    }
}

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod linux_batch {
    use super::{ExtentAdvice, OnceLock, advise_single_aligned_span};
    use memmap2::Mmap;
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
    use std::sync::atomic::{AtomicBool, Ordering};

    /// Architecture-unified Linux syscall numbers (`asm-generic/unistd.h` on `x86_64` & `aarch64`).
    const SYS_PIDFD_OPEN: core::ffi::c_long = 434;
    const SYS_PROCESS_MADVISE: core::ffi::c_long = 440;
    const MADV_WILLNEED_LINUX: core::ffi::c_int = 3;
    const MADV_COLD_LINUX: core::ffi::c_int = 20;
    const PROCESS_MADVISE_MAX_IOV: usize = 1024;
    const STACK_IOV_CAP: usize = 128;

    const EPERM: i32 = 1;
    const EACCES: i32 = 13;
    const EINVAL: i32 = 22;
    const ENOSYS: i32 = 38;

    #[repr(C)]
    #[derive(Copy, Clone)]
    struct RawIoVec {
        iov_base: *mut core::ffi::c_void,
        iov_len: usize,
    }

    static PIDFD_CACHE: OnceLock<Option<(u32, OwnedFd)>> = OnceLock::new();
    static WILLNEED_BATCH_SUPPORTED: AtomicBool = AtomicBool::new(true);
    static COLD_BATCH_SUPPORTED: AtomicBool = AtomicBool::new(true);

    #[expect(
        unsafe_code,
        reason = "Direct Linux syscall(2) FFI for architecture-unified pidfd_open(434) and process_madvise(440)"
    )]
    unsafe extern "C" {
        fn syscall(number: core::ffi::c_long, ...) -> core::ffi::c_long;
    }

    #[inline]
    fn cached_self_pidfd() -> Option<RawFd> {
        let current_pid = std::process::id();
        let entry = PIDFD_CACHE.get_or_init(|| {
            #[expect(
                unsafe_code,
                reason = "pidfd_open(getpid(), 0) opens a process-owned pidfd once for process_madvise batching"
            )]
            // SAFETY: `SYS_PIDFD_OPEN` takes `(pid_t, unsigned int flags=0)` and returns a new fd or -1.
            let raw_fd = unsafe { syscall(SYS_PIDFD_OPEN, core::ffi::c_long::from(current_pid), 0i64) };
            let Ok(fd_i32) = i32::try_from(raw_fd) else {
                return None;
            };
            if fd_i32 < 0 {
                return None;
            }
            #[expect(
                unsafe_code,
                reason = "Newly returned non-negative pidfd descriptor transferred into OwnedFd"
            )]
            // SAFETY: `fd_i32` is a freshly opened valid descriptor owned solely by `PIDFD_CACHE`.
            let owned = unsafe { OwnedFd::from_raw_fd(fd_i32) };
            Some((current_pid, owned))
        });
        entry
            .as_ref()
            .and_then(|(creator_pid, fd)| (*creator_pid == current_pid).then(|| fd.as_raw_fd()))
    }

    #[inline]
    fn support_flag(advice: ExtentAdvice) -> &'static AtomicBool {
        match advice {
            ExtentAdvice::WillNeed => &WILLNEED_BATCH_SUPPORTED,
            ExtentAdvice::Cold => &COLD_BATCH_SUPPORTED,
        }
    }

    #[inline]
    const fn linux_advice_code(advice: ExtentAdvice) -> core::ffi::c_int {
        match advice {
            ExtentAdvice::WillNeed => MADV_WILLNEED_LINUX,
            ExtentAdvice::Cold => MADV_COLD_LINUX,
        }
    }

    #[inline]
    const fn is_permanent_unsupported_errno(errno: i32) -> bool {
        matches!(errno, ENOSYS | EPERM | EACCES | EINVAL)
    }

    #[inline]
    fn submit_iovec_slice(
        pidfd: RawFd,
        iovs: &[RawIoVec],
        advice: ExtentAdvice,
    ) -> Result<(), i32> {
        #[expect(
            unsafe_code,
            reason = "process_madvise(2) applies non-destructive MADV_WILLNEED / MADV_COLD hints over runtime-page-aligned Mmap spans"
        )]
        // SAFETY: Every `RawIoVec` entry points into a live, validated, runtime-page-aligned range
        // within `mmap`, `pidfd` refers to the current process, and `advice` is non-destructive.
        let rc = unsafe {
            syscall(
                SYS_PROCESS_MADVISE,
                core::ffi::c_long::from(pidfd),
                iovs.as_ptr(),
                iovs.len(),
                core::ffi::c_long::from(linux_advice_code(advice)),
                0i64,
            )
        };
        if rc < 0 {
            Err(std::io::Error::last_os_error().raw_os_error().unwrap_or(0))
        } else {
            Ok(())
        }
    }

    pub(super) fn advise_coalesced_spans(
        mmap: &Mmap,
        spans: &[(usize, usize)],
        advice: ExtentAdvice,
    ) {
        if spans.is_empty() {
            return;
        }
        if spans.len() == 1 {
            let (s, e) = spans[0];
            advise_single_aligned_span(mmap, s, e - s, advice);
            return;
        }

        let flag = support_flag(advice);
        let Some(pidfd) = flag
            .load(Ordering::Relaxed)
            .then(cached_self_pidfd)
            .flatten()
        else {
            for &(s, e) in spans {
                advise_single_aligned_span(mmap, s, e - s, advice);
            }
            return;
        };

        let base_addr = mmap.as_ptr() as usize;
        if spans.len() <= STACK_IOV_CAP {
            let mut stack_iovs = [RawIoVec {
                iov_base: core::ptr::null_mut(),
                iov_len: 0,
            }; STACK_IOV_CAP];
            for (dst, &(s, e)) in stack_iovs.iter_mut().zip(spans.iter()) {
                *dst = RawIoVec {
                    iov_base: (base_addr + s) as *mut core::ffi::c_void,
                    iov_len: e - s,
                };
            }
            if let Err(errno) = submit_iovec_slice(pidfd, &stack_iovs[..spans.len()], advice) {
                if is_permanent_unsupported_errno(errno) {
                    flag.store(false, Ordering::Relaxed);
                }
                for &(s, e) in spans {
                    advise_single_aligned_span(mmap, s, e - s, advice);
                }
            }
            return;
        }

        let mut iov_buf = Vec::with_capacity(spans.len().min(PROCESS_MADVISE_MAX_IOV));
        let mut chunk_start = 0usize;
        while chunk_start < spans.len() {
            let chunk_end = (chunk_start + PROCESS_MADVISE_MAX_IOV).min(spans.len());
            iov_buf.clear();
            for &(s, e) in &spans[chunk_start..chunk_end] {
                iov_buf.push(RawIoVec {
                    iov_base: (base_addr + s) as *mut core::ffi::c_void,
                    iov_len: e - s,
                });
            }
            if let Err(errno) = submit_iovec_slice(pidfd, &iov_buf, advice) {
                if is_permanent_unsupported_errno(errno) {
                    flag.store(false, Ordering::Relaxed);
                    for &(s, e) in &spans[chunk_start..] {
                        advise_single_aligned_span(mmap, s, e - s, advice);
                    }
                    return;
                }
                for &(s, e) in &spans[chunk_start..chunk_end] {
                    advise_single_aligned_span(mmap, s, e - s, advice);
                }
            }
            chunk_start = chunk_end;
        }
    }
}

#[cfg(not(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
)))]
mod linux_batch {
    use super::{ExtentAdvice, advise_single_aligned_span};
    use memmap2::Mmap;

    pub(super) fn advise_coalesced_spans(
        mmap: &Mmap,
        spans: &[(usize, usize)],
        advice: ExtentAdvice,
    ) {
        for &(s, e) in spans {
            advise_single_aligned_span(mmap, s, e - s, advice);
        }
    }
}

/// Advises the OS kernel over raw `(offset, len)` byte spans within a single `mmap` using
/// runtime page-size alignment, `policy` coalescing, and batched `process_madvise(2)` / `madvise(2)`.
///
/// For [`ExtentAdvice::Cold`], strictly enforces [`COLD_DEMOTE_MIN_SHARD_BYTES`] (`16 GiB`) so
/// smaller resident packs are never demoted.
pub fn advise_mmap_ranges(
    mmap: &Mmap,
    ranges: &[(usize, usize)],
    advice: ExtentAdvice,
    policy: CoalescePolicy,
) {
    if ranges.is_empty() || mmap.is_empty() {
        return;
    }
    if advice == ExtentAdvice::Cold && !should_demote_cold_shard(mmap.len()) {
        return;
    }
    let page_size = runtime_page_size();
    let mmap_len = mmap.len();
    if ranges.len() == 1 {
        let (off, len) = ranges[0];
        if let Some((s, e)) = align_span_to_page_size(off, len, mmap_len, page_size) {
            advise_single_aligned_span(mmap, s, e - s, advice);
        }
        return;
    }

    let mut spans = Vec::with_capacity(ranges.len());
    for &(off, len) in ranges {
        if let Some(span) = align_span_to_page_size(off, len, mmap_len, page_size) {
            spans.push(span);
        }
    }
    if spans.is_empty() {
        return;
    }
    coalesce_page_aligned_spans(&mut spans, policy);
    linux_batch::advise_coalesced_spans(mmap, &spans, advice);
}

/// Advises the OS kernel across multi-shard [`ByteExtent`]s using runtime page-size alignment,
/// `policy` coalescing, and batched `process_madvise(2)` / `madvise(2)`.
///
/// For [`ExtentAdvice::Cold`], skips any shard with `mmap.len() < COLD_DEMOTE_MIN_SHARD_BYTES`.
#[expect(
    clippy::cast_possible_truncation,
    reason = "64-bit .pvault/.p3d extent offsets map directly into 64-bit virtual address space"
)]
pub fn advise_extents_coalesced(
    shards: &[Arc<Mmap>],
    extents: &[ByteExtent],
    advice: ExtentAdvice,
    policy: CoalescePolicy,
) {
    if extents.is_empty() || shards.is_empty() {
        return;
    }
    let page_size = runtime_page_size();
    if extents.len() == 1 {
        let ext = extents[0];
        let Some(mmap) = shards.get(ext.shard.get() as usize) else {
            return;
        };
        if advice == ExtentAdvice::Cold && !should_demote_cold_shard(mmap.len()) {
            return;
        }
        if let Some((s, e)) =
            align_span_to_page_size(ext.offset as usize, ext.len as usize, mmap.len(), page_size)
        {
            advise_single_aligned_span(mmap, s, e - s, advice);
        }
        return;
    }

    // Fast path: single-shard monolithic vault (99%+ of production calls).
    if shards.len() == 1 {
        let mmap = &shards[0];
        if advice == ExtentAdvice::Cold && !should_demote_cold_shard(mmap.len()) {
            return;
        }
        let mmap_len = mmap.len();
        let mut spans = Vec::with_capacity(extents.len());
        for &ext in extents {
            if ext.shard.get() == 0
                && let Some(span) = align_span_to_page_size(
                    ext.offset as usize,
                    ext.len as usize,
                    mmap_len,
                    page_size,
                )
            {
                spans.push(span);
            }
        }
        if spans.is_empty() {
            return;
        }
        coalesce_page_aligned_spans(&mut spans, policy);
        linux_batch::advise_coalesced_spans(mmap, &spans, advice);
        return;
    }

    // Multi-shard path: group by shard_id via sort, then submit one batch per shard.
    let mut keyed: Vec<(u16, usize, usize)> = Vec::with_capacity(extents.len());
    for &ext in extents {
        let shard_idx = ext.shard.get() as usize;
        let Some(mmap) = shards.get(shard_idx) else {
            continue;
        };
        if advice == ExtentAdvice::Cold && !should_demote_cold_shard(mmap.len()) {
            continue;
        }
        if let Some((s, e)) =
            align_span_to_page_size(ext.offset as usize, ext.len as usize, mmap.len(), page_size)
        {
            keyed.push((ext.shard.get(), s, e));
        }
    }
    if keyed.is_empty() {
        return;
    }
    keyed.sort_unstable();

    let mut shard_spans = Vec::new();
    let mut i = 0usize;
    while i < keyed.len() {
        let shard_raw = keyed[i].0;
        shard_spans.clear();
        while i < keyed.len() && keyed[i].0 == shard_raw {
            shard_spans.push((keyed[i].1, keyed[i].2));
            i += 1;
        }
        coalesce_page_aligned_spans(&mut shard_spans, policy);
        if let Some(mmap) = shards.get(shard_raw as usize) {
            linux_batch::advise_coalesced_spans(mmap, &shard_spans, advice);
        }
    }
}

/// Advises whole-file `MADV_COLD` on `mmap` strictly when `mmap.len() >= COLD_DEMOTE_MIN_SHARD_BYTES`
/// (`INV-COLD-DEMOTE-SCOPED-3`).
#[inline]
pub fn advise_cold_whole_shard_if_eligible(mmap: &Mmap) {
    if should_demote_cold_shard(mmap.len()) {
        advise_single_aligned_span(mmap, 0, mmap.len(), ExtentAdvice::Cold);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pvault_core::types::ShardId;
    use std::io::Write;

    #[test]
    fn align_span_handles_4k_16k_64k_pages_and_oob() {
        for page_size in [4096usize, 16 * 1024, 64 * 1024] {
            let mmap_len = page_size * 4 + 128; // unaligned tail
            assert_eq!(align_span_to_page_size(0, 0, mmap_len, page_size), None);
            assert_eq!(
                align_span_to_page_size(mmap_len, 16, mmap_len, page_size),
                None
            );
            assert_eq!(
                align_span_to_page_size(100, 50, mmap_len, page_size),
                Some((0, page_size))
            );
            assert_eq!(
                align_span_to_page_size(page_size - 10, 20, mmap_len, page_size),
                Some((0, page_size * 2))
            );
            // Tail clamped cleanly to mmap_len
            assert_eq!(
                align_span_to_page_size(page_size * 4 + 10, 500, mmap_len, page_size),
                Some((page_size * 4, mmap_len))
            );
        }
    }

    #[test]
    fn coalesce_gap_bridge_ebs256k_respects_gap_and_max_span_and_oversized() {
        let p = 4096usize;
        // Unsorted, duplicate, <= 64 KiB gap merge, > 64 KiB split, 256 KiB cap, oversized verbatim.
        let mut spans = vec![
            (30 * p, 31 * p), // gap from 12*p is 18*p = 72 KiB > 64 KiB -> separate
            (0, p),           // 0..4 KiB
            (0, p),           // duplicate
            (10 * p, 12 * p), // gap = 9*p = 36 KiB <= 64 KiB -> merges with 0..4 KiB => 0..48 KiB
            (32 * p, 34 * p), // gap from 31*p is 4 KiB <= 64 KiB -> merges => 120..136 KiB
            (100 * p, 100 * p + 200 * 1024), // 200 KiB span
            (100 * p + 216 * 1024, 100 * p + 280 * 1024), // gap 16 KiB <= 64 KiB, but total 280 KiB > 256 KiB -> NOT merged!
            (300 * p, 300 * p + 512 * 1024), // single 512 KiB oversized span -> kept verbatim
            (300 * p + 516 * 1024, 300 * p + 520 * 1024), // gap 4 KiB, total > 256 KiB -> NOT merged into oversized
        ];
        coalesce_page_aligned_spans(&mut spans, CoalescePolicy::GapBridgeEbs256K);
        assert_eq!(
            spans,
            vec![
                (0, 12 * p),
                (30 * p, 34 * p),
                (100 * p, 100 * p + 200 * 1024),
                (100 * p + 216 * 1024, 100 * p + 280 * 1024),
                (300 * p, 300 * p + 512 * 1024),
                (300 * p + 516 * 1024, 300 * p + 520 * 1024),
            ]
        );
    }

    #[test]
    fn coalesce_exact_contiguous_never_bridges_gaps() {
        let p = 4096usize;
        let mut spans = vec![
            (3 * p, 4 * p),
            (0, p),
            (p, 2 * p),         // directly contiguous with (0, p) -> merges to (0, 2*p)
            (2 * p + p, 5 * p), // starts at 3*p, overlaps (3*p, 4*p) -> merges to (3*p, 5*p), NOT with 2*p!
        ];
        coalesce_page_aligned_spans(&mut spans, CoalescePolicy::ExactContiguousOnly);
        assert_eq!(spans, vec![(0, 2 * p), (3 * p, 5 * p)]);
    }

    #[test]
    fn cold_demote_threshold_gates_below_16gib() {
        assert!(!should_demote_cold_shard(0));
        assert!(!should_demote_cold_shard(6_500_000_000)); // structures.p3d.pack ~6.5 GiB
        assert!(!should_demote_cold_shard(COLD_DEMOTE_MIN_SHARD_BYTES - 1));
        assert!(should_demote_cold_shard(COLD_DEMOTE_MIN_SHARD_BYTES));
        assert!(should_demote_cold_shard(84_134_130_000)); // uniref30.pvpack ~84 GiB
    }

    #[test]
    fn live_mmap_tiers_and_batched_advise_smoke() -> anyhow::Result<()> {
        let mut tmp = tempfile::tempfile()?;
        let page = runtime_page_size();
        let buf = vec![0xABu8; page * 8 + 128];
        tmp.write_all(&buf)?;
        tmp.flush()?;

        let hot = map_immutable_file(&tmp, MmapTier::HotIndex)?;
        let model = map_immutable_file(&tmp, MmapTier::HotModel)?;
        let cold = Arc::new(map_immutable_file(&tmp, MmapTier::ColdPack)?);
        assert_eq!(hot.len(), buf.len());
        assert_eq!(model.len(), buf.len());

        let extents = [
            ByteExtent::new(ShardId::MONOLITHIC, 0, 512),
            ByteExtent::new(ShardId::MONOLITHIC, (page * 3) as u64, 1024),
            ByteExtent::new(ShardId::MONOLITHIC, (page * 7) as u64, 200),
            ByteExtent::new(ShardId::MONOLITHIC, (page * 99) as u64, 64), // OOB ignored
        ];
        advise_extents_coalesced(
            core::slice::from_ref(&cold),
            &extents,
            ExtentAdvice::WillNeed,
            CoalescePolicy::GapBridgeEbs256K,
        );
        advise_extents_coalesced(
            core::slice::from_ref(&cold),
            &extents,
            ExtentAdvice::Cold,
            CoalescePolicy::GapBridgeEbs256K,
        );
        advise_mmap_ranges(
            &cold,
            &[(0, page), (page * 3, page)],
            ExtentAdvice::WillNeed,
            CoalescePolicy::ExactContiguousOnly,
        );
        Ok(())
    }
}
