//! Zero-copy borrowed view (`RoaringView<'a>`) over standard serialized `RoaringBitmap`
//! byte slices (`mmap`-backed `.pvault`, `.pdom`, `.pvtax`, `.p3djoin` arenas).
//!
//! Eliminates `RoaringBitmap::deserialize_unchecked_from` heap allocations and container
//! copies on read-only membership (`contains`), exact cardinality (`len`), and skew-aware
//! container-by-container intersection (`intersection_len`) paths.

const SERIAL_COOKIE_NO_RUNCONTAINER: u32 = 12346;
const SERIAL_COOKIE: u32 = 12347;
const NO_OFFSET_THRESHOLD: usize = 4;
const BITSET_CONTAINER_BYTES: usize = 8192;
const BITSET_WORDS: usize = 1024;
const ARRAY_MAX_CARD: u32 = 4096;

/// Zero-copy borrowed container payload inside a serialized [`RoaringView`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ContainerView<'a> {
    /// Sorted `u16` LE elements (`2 * card` bytes, `card <= 4096`).
    Array(&'a [u8]),
    /// Fixed `1024 × u64` LE bitset (`8192` bytes, `card > 4096`).
    Bitset(&'a [u8]),
    /// `n_runs` pairs of `(start: u16, len_minus_1: u16)` LE (`4 * n_runs` bytes).
    Run(&'a [u8]),
}

/// Zero-copy borrowed view over a standard serialized `RoaringBitmap` byte slice.
#[derive(Copy, Clone, Debug)]
pub struct RoaringView<'a> {
    bytes: &'a [u8],
    num_containers: usize,
    has_run_bitset: bool,
    desc_start: usize,
    offsets_start: Option<usize>,
    /// Precomputed container payload start offsets when `offsets_start` is `None`
    /// (only possible when `has_run_bitset && num_containers < 4`).
    inline_starts: [usize; NO_OFFSET_THRESHOLD],
}

impl<'a> RoaringView<'a> {
    /// Parses a standard serialized `RoaringBitmap` byte slice in $O(1)$ time (or $O(C)$ for
    /// `< 4` containers with run-compression) with **zero heap allocations**.
    #[inline]
    #[must_use]
    pub fn parse(bytes: &'a [u8]) -> Option<Self> {
        let cookie_bytes = bytes.get(0..4)?;
        let cookie = u32::from_le_bytes([
            cookie_bytes[0],
            cookie_bytes[1],
            cookie_bytes[2],
            cookie_bytes[3],
        ]);

        let (num_containers, has_run_bitset, desc_start) =
            if cookie == SERIAL_COOKIE_NO_RUNCONTAINER {
                let count_bytes = bytes.get(4..8)?;
                let count = usize::try_from(u32::from_le_bytes([
                    count_bytes[0],
                    count_bytes[1],
                    count_bytes[2],
                    count_bytes[3],
                ]))
                .ok()?;
                (count, false, 8usize)
            } else if (cookie & 0xFFFF) == SERIAL_COOKIE {
                let count = usize::try_from((cookie >> 16).checked_add(1)?).ok()?;
                let run_bitset_bytes = count.checked_add(7)? / 8;
                (count, true, 4usize.checked_add(run_bitset_bytes)?)
            } else {
                return None;
            };

        let desc_bytes = num_containers.checked_mul(4)?;
        let desc_end = desc_start.checked_add(desc_bytes)?;
        if bytes.len() < desc_end {
            return None;
        }

        let has_offsets = !has_run_bitset || num_containers >= NO_OFFSET_THRESHOLD;
        if has_offsets {
            let offsets_bytes = num_containers.checked_mul(4)?;
            let offsets_end = desc_end.checked_add(offsets_bytes)?;
            if bytes.len() < offsets_end {
                return None;
            }
            return Some(Self {
                bytes,
                num_containers,
                has_run_bitset,
                desc_start,
                offsets_start: Some(desc_end),
                inline_starts: [0; NO_OFFSET_THRESHOLD],
            });
        }

        let mut inline_starts = [0usize; NO_OFFSET_THRESHOLD];
        let mut cursor = desc_end;
        for (idx, slot) in inline_starts.iter_mut().take(num_containers).enumerate() {
            *slot = cursor;
            let is_run = is_run_container_raw(bytes, has_run_bitset, idx);
            let card = desc_card_raw(bytes, desc_start, idx)?;
            let payload_len = container_payload_total_len(bytes, cursor, is_run, card)?;
            cursor = cursor.checked_add(payload_len)?;
        }
        if bytes.len() < cursor {
            return None;
        }

        Some(Self {
            bytes,
            num_containers,
            has_run_bitset,
            desc_start,
            offsets_start: None,
            inline_starts,
        })
    }

    /// Number of 16-bit containers in this bitmap.
    #[inline]
    #[must_use]
    pub const fn num_containers(&self) -> usize {
        self.num_containers
    }

    /// Returns `true` if the bitmap contains zero elements.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.num_containers == 0
    }

    /// Computes exact cardinality (`u64`) from the 4-byte descriptive header with zero allocation.
    #[inline]
    #[must_use]
    pub fn len(&self) -> u64 {
        let mut total = 0u64;
        let desc_end = self.desc_start + self.num_containers * 4;
        for chunk in self.bytes[self.desc_start..desc_end].as_chunks::<4>().0 {
            let card_minus_1 = u16::from_le_bytes([chunk[2], chunk[3]]);
            total += u64::from(card_minus_1) + 1;
        }
        total
    }

    /// Returns the 16-bit high key of container `idx`.
    #[inline]
    #[must_use]
    pub fn key_at(&self, idx: usize) -> Option<u16> {
        if idx >= self.num_containers {
            return None;
        }
        let off = self.desc_start + idx * 4;
        let b = self.bytes.get(off..off + 2)?;
        Some(u16::from_le_bytes([b[0], b[1]]))
    }

    /// Returns the cardinality (`1..=65536`) of container `idx`.
    #[inline]
    #[must_use]
    pub fn card_at(&self, idx: usize) -> Option<u32> {
        if idx >= self.num_containers {
            return None;
        }
        desc_card_raw(self.bytes, self.desc_start, idx)
    }

    /// Borrows container `idx` directly from the underlying byte slice.
    #[inline]
    #[must_use]
    pub fn container_at(&self, idx: usize) -> Option<ContainerView<'a>> {
        if idx >= self.num_containers {
            return None;
        }
        let is_run = is_run_container_raw(self.bytes, self.has_run_bitset, idx);
        let card = desc_card_raw(self.bytes, self.desc_start, idx)?;
        let start = if let Some(offsets_start) = self.offsets_start {
            let off_pos = offsets_start + idx * 4;
            let b = self.bytes.get(off_pos..off_pos + 4)?;
            usize::try_from(u32::from_le_bytes([b[0], b[1], b[2], b[3]])).ok()?
        } else {
            self.inline_starts[idx]
        };

        if is_run {
            let n_runs_bytes = self.bytes.get(start..start + 2)?;
            let n_runs = usize::from(u16::from_le_bytes([n_runs_bytes[0], n_runs_bytes[1]]));
            let pairs_start = start.checked_add(2)?;
            let pairs_end = pairs_start.checked_add(n_runs.checked_mul(4)?)?;
            Some(ContainerView::Run(self.bytes.get(pairs_start..pairs_end)?))
        } else if card <= ARRAY_MAX_CARD {
            let byte_len = usize::try_from(card).ok()?.checked_mul(2)?;
            let end = start.checked_add(byte_len)?;
            Some(ContainerView::Array(self.bytes.get(start..end)?))
        } else {
            let end = start.checked_add(BITSET_CONTAINER_BYTES)?;
            Some(ContainerView::Bitset(self.bytes.get(start..end)?))
        }
    }

    /// Binary-searches for container index matching `key` within `lo..self.num_containers`.
    #[inline]
    #[must_use]
    pub fn find_container_from(&self, key: u16, lo: usize) -> Option<usize> {
        let mut left = lo.min(self.num_containers);
        let mut right = self.num_containers;
        while left < right {
            let mid = left + (right - left) / 2;
            let mid_key = self.key_at(mid)?;
            match mid_key.cmp(&key) {
                std::cmp::Ordering::Less => left = mid + 1,
                std::cmp::Ordering::Greater => right = mid,
                std::cmp::Ordering::Equal => return Some(mid),
            }
        }
        None
    }

    /// Returns `true` if `id` is present in the bitmap without allocating.
    #[inline]
    #[must_use]
    pub fn contains(&self, id: u32) -> bool {
        let key = u16::try_from(id >> 16).unwrap_or(u16::MAX);
        let Some(idx) = self.find_container_from(key, 0) else {
            return false;
        };
        let Some(container) = self.container_at(idx) else {
            return false;
        };
        let low = u16::try_from(id & 0xFFFF).unwrap_or(u16::MAX);
        container.contains(low)
    }

    /// Computes exact `|self ∩ other|` with zero heap allocation and skew-aware container
    /// galloping.
    #[must_use]
    pub fn intersection_len(&self, other: &RoaringView<'_>) -> u64 {
        let (n_a, n_b) = (self.num_containers, other.num_containers);
        if n_a == 0 || n_b == 0 {
            return 0;
        }
        let (Some(a_min), Some(a_max), Some(b_min), Some(b_max)) = (
            self.key_at(0),
            self.key_at(n_a - 1),
            other.key_at(0),
            other.key_at(n_b - 1),
        ) else {
            return 0;
        };
        if a_max < b_min || b_max < a_min {
            return 0;
        }

        if n_a.saturating_mul(8) < n_b {
            return intersect_len_skewed(self, other);
        }
        if n_b.saturating_mul(8) < n_a {
            return intersect_len_skewed(other, self);
        }

        let (mut i, mut j) = (0usize, 0usize);
        let mut total = 0u64;
        while i < n_a && j < n_b {
            let (Some(ka), Some(kb)) = (self.key_at(i), other.key_at(j)) else {
                break;
            };
            match ka.cmp(&kb) {
                std::cmp::Ordering::Less => i += 1,
                std::cmp::Ordering::Greater => j += 1,
                std::cmp::Ordering::Equal => {
                    if let (Some(ca), Some(cb)) = (self.container_at(i), other.container_at(j)) {
                        total += ca.intersection_len(&cb);
                    }
                    i += 1;
                    j += 1;
                }
            }
        }
        total
    }
}

impl ContainerView<'_> {
    /// Returns `true` if `low` (`0..=65535`) is present in this container.
    #[inline]
    #[must_use]
    pub fn contains(&self, low: u16) -> bool {
        match *self {
            Self::Array(bytes) => array_contains(bytes, low),
            Self::Bitset(bytes) => bitset_contains(bytes, low),
            Self::Run(bytes) => run_contains(bytes, low),
        }
    }

    /// Computes exact `|self ∩ other|` across two containers sharing the same 16-bit key.
    #[inline]
    #[must_use]
    pub fn intersection_len(&self, other: &ContainerView<'_>) -> u64 {
        container_intersection_len(*self, *other)
    }
}

#[inline]
fn container_intersection_len(a: ContainerView<'_>, b: ContainerView<'_>) -> u64 {
    match (a, b) {
        (ContainerView::Bitset(a), ContainerView::Bitset(b)) => {
            bitset_bitset_intersection_len(a, b)
        }
        (ContainerView::Array(a), ContainerView::Bitset(b))
        | (ContainerView::Bitset(b), ContainerView::Array(a)) => {
            array_bitset_intersection_len(a, b)
        }
        (ContainerView::Array(a), ContainerView::Array(b)) => array_array_intersection_len(a, b),
        (ContainerView::Run(r), ContainerView::Bitset(b))
        | (ContainerView::Bitset(b), ContainerView::Run(r)) => run_bitset_intersection_len(r, b),
        (ContainerView::Run(r), ContainerView::Array(a))
        | (ContainerView::Array(a), ContainerView::Run(r)) => run_array_intersection_len(r, a),
        (ContainerView::Run(a), ContainerView::Run(b)) => run_run_intersection_len(a, b),
    }
}

fn intersect_len_skewed(small: &RoaringView<'_>, large: &RoaringView<'_>) -> u64 {
    let mut large_lo = 0usize;
    let mut total = 0u64;
    for i in 0..small.num_containers {
        let Some(key) = small.key_at(i) else {
            break;
        };
        let pos = lower_bound_container_key(large, key, large_lo);
        large_lo = pos;
        if pos >= large.num_containers {
            break;
        }
        if large.key_at(pos) == Some(key) {
            if let (Some(ca), Some(cb)) = (small.container_at(i), large.container_at(pos)) {
                total += ca.intersection_len(&cb);
            }
            large_lo = pos + 1;
        }
    }
    total
}

#[inline]
fn lower_bound_container_key(view: &RoaringView<'_>, key: u16, lo: usize) -> usize {
    let mut left = lo.min(view.num_containers);
    let mut right = view.num_containers;
    while left < right {
        let mid = left + (right - left) / 2;
        if view.key_at(mid).is_some_and(|k| k < key) {
            left = mid + 1;
        } else {
            right = mid;
        }
    }
    left
}

#[inline]
fn is_run_container_raw(bytes: &[u8], has_run_bitset: bool, idx: usize) -> bool {
    if !has_run_bitset {
        return false;
    }
    let byte_idx = 4 + (idx >> 3);
    bytes
        .get(byte_idx)
        .is_some_and(|&b| ((b >> (idx & 7)) & 1) != 0)
}

#[inline]
fn desc_card_raw(bytes: &[u8], desc_start: usize, idx: usize) -> Option<u32> {
    let off = desc_start + idx * 4 + 2;
    let b = bytes.get(off..off + 2)?;
    Some(u32::from(u16::from_le_bytes([b[0], b[1]])) + 1)
}

#[inline]
fn container_payload_total_len(
    bytes: &[u8],
    start: usize,
    is_run: bool,
    card: u32,
) -> Option<usize> {
    if is_run {
        let n_runs_b = bytes.get(start..start + 2)?;
        let n_runs = usize::from(u16::from_le_bytes([n_runs_b[0], n_runs_b[1]]));
        2usize.checked_add(n_runs.checked_mul(4)?)
    } else if card <= ARRAY_MAX_CARD {
        usize::try_from(card).ok()?.checked_mul(2)
    } else {
        Some(BITSET_CONTAINER_BYTES)
    }
}

#[inline]
fn read_u16_le(bytes: &[u8], idx: usize) -> u16 {
    let off = idx * 2;
    u16::from_le_bytes([bytes[off], bytes[off + 1]])
}

#[inline]
fn read_u64_le(bytes: &[u8], word_idx: usize) -> u64 {
    let off = word_idx * 8;
    u64::from_le_bytes([
        bytes[off],
        bytes[off + 1],
        bytes[off + 2],
        bytes[off + 3],
        bytes[off + 4],
        bytes[off + 5],
        bytes[off + 6],
        bytes[off + 7],
    ])
}

#[inline]
fn array_contains(bytes: &[u8], target: u16) -> bool {
    let n = bytes.len() / 2;
    if n <= 16 {
        for chunk in bytes.as_chunks::<2>().0 {
            let v = u16::from_le_bytes(*chunk);
            if v >= target {
                return v == target;
            }
        }
        return false;
    }
    let (mut lo, mut hi) = (0usize, n);
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let v = read_u16_le(bytes, mid);
        match v.cmp(&target) {
            std::cmp::Ordering::Less => lo = mid + 1,
            std::cmp::Ordering::Greater => hi = mid,
            std::cmp::Ordering::Equal => return true,
        }
    }
    false
}

#[inline]
fn bitset_contains(bytes: &[u8], low: u16) -> bool {
    let word_idx = usize::from(low >> 6);
    if word_idx * 8 + 8 > bytes.len() {
        return false;
    }
    let word = read_u64_le(bytes, word_idx);
    ((word >> (low & 63)) & 1) != 0
}

#[inline]
fn run_contains(bytes: &[u8], low: u16) -> bool {
    let n_runs = bytes.len() / 4;
    let (mut lo, mut hi) = (0usize, n_runs);
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let off = mid * 4;
        let start = u16::from_le_bytes([bytes[off], bytes[off + 1]]);
        let len_minus_1 = u16::from_le_bytes([bytes[off + 2], bytes[off + 3]]);
        let end = start.saturating_add(len_minus_1);
        if low < start {
            hi = mid;
        } else if low > end {
            lo = mid + 1;
        } else {
            return true;
        }
    }
    false
}

#[inline]
fn bitset_bitset_intersection_len(a: &[u8], b: &[u8]) -> u64 {
    if a.len() < BITSET_CONTAINER_BYTES || b.len() < BITSET_CONTAINER_BYTES {
        return 0;
    }
    let (a_words, _) = a[..BITSET_CONTAINER_BYTES].as_chunks::<32>();
    let (b_words, _) = b[..BITSET_CONTAINER_BYTES].as_chunks::<32>();
    let mut total = 0u64;
    for (ca, cb) in a_words.iter().zip(b_words.iter()) {
        let w0 = u64::from_le_bytes([ca[0], ca[1], ca[2], ca[3], ca[4], ca[5], ca[6], ca[7]])
            & u64::from_le_bytes([cb[0], cb[1], cb[2], cb[3], cb[4], cb[5], cb[6], cb[7]]);
        let w1 = u64::from_le_bytes([ca[8], ca[9], ca[10], ca[11], ca[12], ca[13], ca[14], ca[15]])
            & u64::from_le_bytes([cb[8], cb[9], cb[10], cb[11], cb[12], cb[13], cb[14], cb[15]]);
        let w2 = u64::from_le_bytes([
            ca[16], ca[17], ca[18], ca[19], ca[20], ca[21], ca[22], ca[23],
        ]) & u64::from_le_bytes([
            cb[16], cb[17], cb[18], cb[19], cb[20], cb[21], cb[22], cb[23],
        ]);
        let w3 = u64::from_le_bytes([
            ca[24], ca[25], ca[26], ca[27], ca[28], ca[29], ca[30], ca[31],
        ]) & u64::from_le_bytes([
            cb[24], cb[25], cb[26], cb[27], cb[28], cb[29], cb[30], cb[31],
        ]);
        total += u64::from(w0.count_ones() + w1.count_ones() + w2.count_ones() + w3.count_ones());
    }
    total
}

#[inline]
fn array_bitset_intersection_len(array_bytes: &[u8], bitset_bytes: &[u8]) -> u64 {
    if bitset_bytes.len() < BITSET_CONTAINER_BYTES {
        return 0;
    }
    let mut count = 0u64;
    for chunk in array_bytes.as_chunks::<2>().0 {
        let v = u16::from_le_bytes(*chunk);
        count += u64::from(bitset_contains(bitset_bytes, v));
    }
    count
}

fn array_array_intersection_len(a: &[u8], b: &[u8]) -> u64 {
    let (na, nb) = (a.len() / 2, b.len() / 2);
    if na == 0 || nb == 0 {
        return 0;
    }
    let (a_min, a_max) = (read_u16_le(a, 0), read_u16_le(a, na - 1));
    let (b_min, b_max) = (read_u16_le(b, 0), read_u16_le(b, nb - 1));
    if a_max < b_min || b_max < a_min {
        return 0;
    }
    if na.saturating_mul(8) < nb {
        return array_array_gallop_len(a, na, b, nb);
    }
    if nb.saturating_mul(8) < na {
        return array_array_gallop_len(b, nb, a, na);
    }
    let (mut i, mut j) = (0usize, 0usize);
    let mut count = 0u64;
    while i < na && j < nb {
        let va = read_u16_le(a, i);
        let vb = read_u16_le(b, j);
        match va.cmp(&vb) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                count += 1;
                i += 1;
                j += 1;
            }
        }
    }
    count
}

fn array_array_gallop_len(small: &[u8], ns: usize, large: &[u8], nl: usize) -> u64 {
    let mut lo = 0usize;
    let mut count = 0u64;
    for i in 0..ns {
        let target = read_u16_le(small, i);
        let (mut l, mut r) = (lo, nl);
        while l < r {
            let mid = l + (r - l) / 2;
            if read_u16_le(large, mid) < target {
                l = mid + 1;
            } else {
                r = mid;
            }
        }
        lo = l;
        if lo >= nl {
            break;
        }
        if read_u16_le(large, lo) == target {
            count += 1;
            lo += 1;
        }
    }
    count
}

fn run_bitset_intersection_len(run_bytes: &[u8], bitset_bytes: &[u8]) -> u64 {
    if bitset_bytes.len() < BITSET_CONTAINER_BYTES {
        return 0;
    }
    let mut total = 0u64;
    for chunk in run_bytes.as_chunks::<4>().0 {
        let start = u16::from_le_bytes([chunk[0], chunk[1]]);
        let len_minus_1 = u16::from_le_bytes([chunk[2], chunk[3]]);
        let end = start.saturating_add(len_minus_1);
        total += bitset_range_popcount(bitset_bytes, start, end);
    }
    total
}

#[inline]
fn bitset_range_popcount(bitset_bytes: &[u8], start: u16, end: u16) -> u64 {
    let start_word = usize::from(start >> 6);
    let end_word = usize::from(end >> 6);
    if end_word >= BITSET_WORDS {
        return 0;
    }
    let start_bit = u32::from(start & 63);
    let end_bit = u32::from(end & 63);
    let start_mask = u64::MAX << start_bit;
    let end_mask = u64::MAX >> (63 - end_bit);

    if start_word == end_word {
        let w = read_u64_le(bitset_bytes, start_word) & (start_mask & end_mask);
        return u64::from(w.count_ones());
    }

    let mut total = u64::from((read_u64_le(bitset_bytes, start_word) & start_mask).count_ones());
    for word_idx in (start_word + 1)..end_word {
        total += u64::from(read_u64_le(bitset_bytes, word_idx).count_ones());
    }
    total += u64::from((read_u64_le(bitset_bytes, end_word) & end_mask).count_ones());
    total
}

fn run_array_intersection_len(run_bytes: &[u8], array_bytes: &[u8]) -> u64 {
    let n_runs = run_bytes.len() / 4;
    let n_arr = array_bytes.len() / 2;
    let (mut r_idx, mut a_idx) = (0usize, 0usize);
    let mut total = 0u64;
    while r_idx < n_runs && a_idx < n_arr {
        let roff = r_idx * 4;
        let r_start = u16::from_le_bytes([run_bytes[roff], run_bytes[roff + 1]]);
        let r_end = r_start.saturating_add(u16::from_le_bytes([
            run_bytes[roff + 2],
            run_bytes[roff + 3],
        ]));
        let a_val = read_u16_le(array_bytes, a_idx);
        if a_val < r_start {
            a_idx += 1;
        } else if a_val > r_end {
            r_idx += 1;
        } else {
            total += 1;
            a_idx += 1;
        }
    }
    total
}

fn run_run_intersection_len(a: &[u8], b: &[u8]) -> u64 {
    let (na, nb) = (a.len() / 4, b.len() / 4);
    let (mut i, mut j) = (0usize, 0usize);
    let mut total = 0u64;
    while i < na && j < nb {
        let (ao, bo) = (i * 4, j * 4);
        let a_start = u16::from_le_bytes([a[ao], a[ao + 1]]);
        let a_end = a_start.saturating_add(u16::from_le_bytes([a[ao + 2], a[ao + 3]]));
        let b_start = u16::from_le_bytes([b[bo], b[bo + 1]]);
        let b_end = b_start.saturating_add(u16::from_le_bytes([b[bo + 2], b[bo + 3]]));

        let ov_start = a_start.max(b_start);
        let ov_end = a_end.min(b_end);
        if ov_start <= ov_end {
            total += u64::from(ov_end - ov_start) + 1;
        }
        if a_end <= b_end {
            i += 1;
        } else {
            j += 1;
        }
    }
    total
}
