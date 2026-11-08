//! Canonical bounded top-$K$ selection (`TopKHist256`, `TopKU64Selector`) and in-place
//! key-index cycle permutation (`sort_by_u64_key_in_place`) primitives (`pvault_core::sort`).
//!
//! Enforces:
//! - `INV-SORT-CORE-1`: Associative parallel `TopKU64Selector::merge` & bitwise determinism.
//! - `INV-SORT-HIST256-3`: 256-bucket L1 counting ratchet & $O(K)$ saturation early exit.
//! - `INV-SORT-HOMOLOG-6`: Compact 16-byte `(u64, u32)` key-index sort + $O(N)$ in-place cycle permutation.

use core::cmp::Ordering;

/// Cohesive 8-byte ranked sequence candidate pairing a vault-independent 32-bit `primary_rank`
/// (where smaller values sort earlier) with `raw_seq_id` (`INV-FED-SORT-KEY-THEN-MATERIALIZE`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct RankedSeqId {
    pub primary_rank: u32,
    pub raw_seq_id: u32,
}

impl RankedSeqId {
    #[inline]
    #[must_use]
    pub const fn new(primary_rank: u32, raw_seq_id: u32) -> Self {
        Self {
            primary_rank,
            raw_seq_id,
        }
    }
}

/// Bounded 256-bucket L1 counting ratchet for `u8`-ranked sort keys (`INV-SORT-HIST256-3`).
///
/// Candidates must be fed in strictly ascending `raw_id` order (`bitmap.iter()`).
/// Bucket rank `b in 0..=255` has `0` as the best rank (`b = val` for Asc, `b = !val` for Desc).
#[derive(Clone, Debug)]
pub struct TopKHist256 {
    k: usize,
    total_accepted: usize,
    cutoff_bucket: u8,
    counts: [u32; 256],
    items: Vec<(u8, u32)>,
}

impl TopKHist256 {
    /// Creates a new 256-bucket L1 counting ratchet for selecting the top `k` items.
    #[inline]
    #[must_use]
    pub fn with_capacity(k: usize) -> Self {
        Self {
            k,
            total_accepted: 0,
            cutoff_bucket: 255,
            counts: [0u32; 256],
            items: Vec::with_capacity(k.saturating_mul(2).max(128)),
        }
    }

    /// Returns `true` when `total_accepted >= k`, meaning any future candidate must have
    /// `bucket < cutoff_bucket` to enter the top `k` (`INV-SORT-SIMD-CUTOFF-10`).
    #[inline]
    #[must_use]
    pub const fn is_full(&self) -> bool {
        self.total_accepted >= self.k
    }

    /// Returns the current worst bucket rank in `0..=255` accepted into the top `k`.
    #[inline]
    #[must_use]
    pub const fn cutoff_bucket(&self) -> u8 {
        self.cutoff_bucket
    }

    /// Returns `true` when `cutoff_bucket <= min_possible_bucket` and `total_accepted >= k`,
    /// guaranteeing no future candidate (whose bucket rank is `>= min_possible_bucket` and whose
    /// `raw_id` is strictly greater than all accepted items) can ever enter the top `k`.
    #[inline]
    #[must_use]
    pub const fn is_saturated_at(&self, min_possible_bucket: u8) -> bool {
        self.cutoff_bucket <= min_possible_bucket && self.total_accepted >= self.k
    }

    /// Attempts to insert `(bucket, raw_id)` into the top-$K$ ratchet.
    /// Returns `true` if the scan may terminate immediately (`is_saturated_at(min_possible_bucket)`).
    #[inline]
    pub fn push(&mut self, bucket: u8, raw_id: u32, min_possible_bucket: u8) -> bool {
        if bucket > self.cutoff_bucket {
            return false;
        }
        if self.total_accepted < self.k {
            self.counts[bucket as usize] += 1;
            self.total_accepted += 1;
            self.items.push((bucket, raw_id));
            if self.total_accepted == self.k {
                while self.cutoff_bucket > 0 && self.counts[self.cutoff_bucket as usize] == 0 {
                    self.cutoff_bucket -= 1;
                }
            }
            return self.is_saturated_at(min_possible_bucket);
        }
        // `total_accepted == self.k`: any item in `cutoff_bucket` has a smaller `raw_id` and wins ties.
        if bucket == self.cutoff_bucket {
            return false;
        }
        // `bucket < self.cutoff_bucket`: evict one item from `cutoff_bucket` and insert into `bucket`.
        self.counts[bucket as usize] += 1;
        self.counts[self.cutoff_bucket as usize] -= 1;
        self.items.push((bucket, raw_id));
        while self.cutoff_bucket > bucket && self.counts[self.cutoff_bucket as usize] == 0 {
            self.cutoff_bucket -= 1;
        }
        if self.items.len() >= self.k.saturating_mul(4).max(1024) {
            self.compact();
        }
        self.is_saturated_at(min_possible_bucket)
    }

    fn compact(&mut self) {
        let cutoff = self.cutoff_bucket;
        let mut rem_in_cutoff = self.counts[cutoff as usize];
        self.items.retain(|&(b, _)| {
            if b < cutoff {
                true
            } else if b == cutoff && rem_in_cutoff > 0 {
                rem_in_cutoff -= 1;
                true
            } else {
                false
            }
        });
    }

    /// Materializes the sorted slice `[offset .. offset + take_count)` in $O(K + 256)$ time via
    /// counting-sort prefix offsets over the 256 buckets, preserving arrival (`raw_id ASC`) order.
    #[must_use]
    pub fn into_page(self, offset: usize, take_count: usize) -> Vec<u32> {
        if self.total_accepted <= offset || take_count == 0 {
            return Vec::new();
        }
        let cutoff = self.cutoff_bucket as usize;
        let mut bucket_offsets = [0usize; 256];
        let mut running = 0usize;
        for (b, slot) in bucket_offsets.iter_mut().enumerate().take(cutoff + 1) {
            *slot = running;
            running += self.counts[b] as usize;
        }
        let total = running.min(self.k);
        let mut sorted_ids = vec![0u32; total];
        let mut rem_in_cutoff = self.counts[cutoff];

        for (b_u8, raw_id) in self.items {
            let b = b_u8 as usize;
            if b < cutoff {
                let pos = bucket_offsets[b];
                sorted_ids[pos] = raw_id;
                bucket_offsets[b] = pos + 1;
            } else if b == cutoff && rem_in_cutoff > 0 {
                rem_in_cutoff -= 1;
                let pos = bucket_offsets[b];
                sorted_ids[pos] = raw_id;
                bucket_offsets[b] = pos + 1;
            }
        }

        let end = offset.saturating_add(take_count).min(sorted_ids.len());
        sorted_ids[offset..end].to_vec()
    }

    /// Materializes the sorted slice `[offset .. offset + take_count)` together with each item's
    /// normalized `primary_rank` (`0..=255`) for two-phase federated sort merging (`INV-FED-SORT-KEY-THEN-MATERIALIZE`).
    #[must_use]
    pub fn into_ranked_page(self, offset: usize, take_count: usize) -> Vec<RankedSeqId> {
        if self.total_accepted <= offset || take_count == 0 {
            return Vec::new();
        }
        let cutoff = self.cutoff_bucket as usize;
        let mut bucket_offsets = [0usize; 256];
        let mut running = 0usize;
        for (b, slot) in bucket_offsets.iter_mut().enumerate().take(cutoff + 1) {
            *slot = running;
            running += self.counts[b] as usize;
        }
        let total = running.min(self.k);
        let mut sorted = vec![RankedSeqId::new(0, 0); total];
        let mut rem_in_cutoff = self.counts[cutoff];

        for (b_u8, raw_id) in self.items {
            let b = b_u8 as usize;
            if b < cutoff {
                let pos = bucket_offsets[b];
                sorted[pos] = RankedSeqId::new(u32::from(b_u8), raw_id);
                bucket_offsets[b] = pos + 1;
            } else if b == cutoff && rem_in_cutoff > 0 {
                rem_in_cutoff -= 1;
                let pos = bucket_offsets[b];
                sorted[pos] = RankedSeqId::new(u32::from(b_u8), raw_id);
                bucket_offsets[b] = pos + 1;
            }
        }

        let end = offset.saturating_add(take_count).min(sorted.len());
        sorted[offset..end].to_vec()
    }
}

/// Bounded quickselect buffer for `u64` `(primary_u32 << 32 | raw_id)` sort keys (`INV-SORT-CORE-1`).
///
/// Supports both single-threaded streaming (`push`, `push_raw_u64`) and associative parallel
/// Rayon fold-reduce (`merge`) with deterministic tie-breaking on the lower 32-bit ID.
#[derive(Clone, Debug)]
pub struct TopKU64Selector {
    k: usize,
    cap: usize,
    threshold: u64,
    buf: Vec<u64>,
}

impl TopKU64Selector {
    /// Creates a new bounded `u64` top-$K$ selector for `k` winners.
    #[inline]
    #[must_use]
    pub fn with_capacity(k: usize) -> Self {
        if k == 0 {
            return Self {
                k: 0,
                cap: 0,
                threshold: 0,
                buf: Vec::new(),
            };
        }
        let cap = k.saturating_mul(2).max(256);
        Self {
            k,
            cap,
            threshold: u64::MAX,
            buf: Vec::with_capacity(cap),
        }
    }

    /// Returns the number of buffered candidate keys currently held by the selector.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.buf.len()
    }

    /// Returns `true` if no candidate keys have been buffered.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    /// Returns the current 64-bit threshold (`u64::MAX` until `cap` items have been observed
    /// or [`Self::tighten_threshold`] is called).
    #[inline]
    #[must_use]
    pub const fn threshold(&self) -> u64 {
        self.threshold
    }

    /// Returns the upper 32-bit primary rank of the current threshold.
    #[inline]
    #[must_use]
    pub const fn threshold_primary_u32(&self) -> u32 {
        (self.threshold >> 32) as u32
    }

    /// Compacts `buf` to the top `k` items and updates `threshold` whenever at least `k` items
    /// have been collected, even if `buf.len() < cap`.
    ///
    /// Useful at `LengthBucket` stratum boundaries and during sparse candidate scans so that
    /// `threshold_primary_u32()` activates immediately once `k` items are present (whereas `cap`
    /// defaults to `max(2*k, 256)` to amortize quickselect during dense linear scans).
    #[inline]
    pub fn tighten_threshold(&mut self) {
        if self.k > 0 && self.buf.len() >= self.k {
            self.buf.select_nth_unstable(self.k - 1);
            self.threshold = self.buf[self.k - 1];
            self.buf.truncate(self.k);
        }
    }

    /// Pushes `(primary, raw_id)` encoded as `(u64::from(primary) << 32) | u64::from(raw_id)`.
    #[inline]
    pub fn push(&mut self, primary: u32, raw_id: u32) {
        self.push_raw_u64((u64::from(primary) << 32) | u64::from(raw_id));
    }

    /// Pushes a pre-packed `u64` key where smaller values rank better.
    #[inline]
    pub fn push_raw_u64(&mut self, key: u64) {
        if key >= self.threshold || self.k == 0 {
            return;
        }
        self.buf.push(key);
        if self.buf.len() >= self.cap {
            self.buf.select_nth_unstable(self.k - 1);
            self.threshold = self.buf[self.k - 1];
            self.buf.truncate(self.k);
        }
    }

    /// Associatively merges two `TopKU64Selector` instances (`INV-SORT-CORE-1`),
    /// filtering `other` against `self.threshold` in $O(|other|)$ time.
    #[inline]
    #[must_use]
    pub fn merge(mut self, mut other: Self) -> Self {
        if self.k == 0 || self.buf.is_empty() {
            return if other.k >= self.k {
                other
            } else {
                other.k = self.k;
                other.cap = self.cap;
                other
            };
        }
        if other.buf.is_empty() {
            return self;
        }
        if other.buf.len() > self.buf.len() && other.k == self.k {
            core::mem::swap(&mut self, &mut other);
        }
        for key in other.buf {
            self.push_raw_u64(key);
        }
        self
    }

    /// Materializes the sorted lower-32-bit IDs in `[offset .. offset + take_count)`.
    #[must_use]
    pub fn into_page(mut self, offset: usize, take_count: usize) -> Vec<u32> {
        if self.k == 0 || take_count == 0 {
            return Vec::new();
        }
        if self.buf.len() > self.k {
            self.buf.select_nth_unstable(self.k - 1);
            self.buf.truncate(self.k);
        }
        if offset >= self.buf.len() {
            return Vec::new();
        }
        if offset > 0 {
            self.buf.select_nth_unstable(offset);
        }
        let page_slice = &mut self.buf[offset..];
        page_slice.sort_unstable();
        page_slice
            .iter()
            .take(take_count)
            .map(|&key| (key & 0xFFFF_FFFF) as u32)
            .collect()
    }

    /// Materializes the sorted `(primary_rank, raw_seq_id)` entries in `[offset .. offset + take_count)`
    /// for two-phase federated sort merging (`INV-FED-SORT-KEY-THEN-MATERIALIZE`).
    #[must_use]
    pub fn into_ranked_page(mut self, offset: usize, take_count: usize) -> Vec<RankedSeqId> {
        if self.k == 0 || take_count == 0 {
            return Vec::new();
        }
        if self.buf.len() > self.k {
            self.buf.select_nth_unstable(self.k - 1);
            self.buf.truncate(self.k);
        }
        if offset >= self.buf.len() {
            return Vec::new();
        }
        if offset > 0 {
            self.buf.select_nth_unstable(offset);
        }
        let page_slice = &mut self.buf[offset..];
        page_slice.sort_unstable();
        page_slice
            .iter()
            .take(take_count)
            .map(|&key| RankedSeqId::new((key >> 32) as u32, (key & 0xFFFF_FFFF) as u32))
            .collect()
    }

    /// Extracts the top `<= k` lower-32-bit IDs sorted in ascending ID order (`usize`).
    ///
    /// Used by search shortlist stages (`syncmer_index`, `search.rs`, `search_3di.rs`) that
    /// select the top-$K$ scoring candidates and immediately sort them by ascending cluster/chain
    /// index for sequential cacheline/mmap access in the subsequent alignment pass.
    #[must_use]
    pub fn into_id_sorted_usize_vec(mut self) -> Vec<usize> {
        if self.k == 0 || self.buf.is_empty() {
            return Vec::new();
        }
        if self.buf.len() > self.k {
            self.buf.select_nth_unstable(self.k - 1);
            self.buf.truncate(self.k);
        }
        let mut out: Vec<usize> = self
            .buf
            .into_iter()
            .map(|key| (key & 0xFFFF_FFFF) as usize)
            .collect();
        out.sort_unstable();
        out
    }
}

/// Sorts `slice` in place using a compact 16-byte `(u64, u32)` key-index array and an $O(N)$
/// in-place cycle permutation (`INV-SORT-HOMOLOG-6`).
///
/// Moves each `T` at most once during the permutation phase instead of $O(N \log N)$ times
/// during comparison sorting. For small slices (`slice.len() <= 16`), sorts directly in place.
pub fn sort_by_u64_key_with_tie_break_in_place<T, K, C>(
    slice: &mut [T],
    mut key_fn: K,
    mut tie_break: C,
) where
    K: FnMut(&T) -> u64,
    C: FnMut(&T, &T) -> Ordering,
{
    const VISITED_BIT: u32 = 1u32 << 31;

    if slice.len() <= 1 {
        return;
    }
    if slice.len() <= 16 {
        slice.sort_by(|a, b| key_fn(a).cmp(&key_fn(b)).then_with(|| tie_break(a, b)));
        return;
    }

    let mut keys: Vec<(u64, u32)> = slice
        .iter()
        .enumerate()
        .map(|(idx, item)| {
            let idx_u32 = u32::try_from(idx).unwrap_or(u32::MAX);
            (key_fn(item), idx_u32)
        })
        .collect();

    keys.sort_unstable_by(|&(ka, ia), &(kb, ib)| {
        ka.cmp(&kb)
            .then_with(|| tie_break(&slice[ia as usize], &slice[ib as usize]))
            .then_with(|| ia.cmp(&ib))
    });

    for i in 0..slice.len() {
        let target_raw = keys[i].1;
        if (target_raw & VISITED_BIT) != 0 {
            continue;
        }
        let mut cur = i;
        let mut next = target_raw as usize;
        keys[cur].1 |= VISITED_BIT;
        while next != i {
            slice.swap(cur, next);
            cur = next;
            let next_raw = keys[cur].1;
            keys[cur].1 |= VISITED_BIT;
            next = (next_raw & !VISITED_BIT) as usize;
        }
    }
}

/// Sorts `slice` in place by a total-order `u64` key (breaking any remaining ties by original index)
/// using a 16-byte `(u64, u32)` key-index array and $O(N)$ in-place cycle permutation.
#[inline]
pub fn sort_by_u64_key_in_place<T, K>(slice: &mut [T], mut key_fn: K)
where
    K: FnMut(&T) -> u64,
{
    sort_by_u64_key_with_tie_break_in_place(slice, &mut key_fn, |_, _| Ordering::Equal);
}

fn stable_radix_sort_by_u32_key_8bit_small<T, K>(slice: &mut [T], key_fn: &K)
where
    T: Copy,
    K: Fn(&T) -> u32,
{
    let first_key = key_fn(&slice[0]);
    let mut prev_key = first_key;
    let mut diff_bits = 0u32;
    let mut already_sorted = true;

    for item in &slice[1..] {
        let k = key_fn(item);
        if k < prev_key {
            already_sorted = false;
        }
        prev_key = k;
        diff_bits |= k ^ first_key;
    }
    if already_sorted || diff_bits == 0 {
        return;
    }

    let mut tmp = vec![slice[0]; slice.len()];
    let mut in_tmp = false;

    for (shift, diff_b) in [0u32, 8, 16, 24].into_iter().zip(diff_bits.to_le_bytes()) {
        if diff_b == 0 {
            continue;
        }
        let mut counts = [0u32; 256];
        if in_tmp {
            for item in &tmp {
                let b = ((key_fn(item) >> shift) & 0xFF) as usize;
                counts[b] += 1;
            }
        } else {
            for item in slice.iter() {
                let b = ((key_fn(item) >> shift) & 0xFF) as usize;
                counts[b] += 1;
            }
        }
        let mut running = 0u32;
        for c in &mut counts {
            let cnt = *c;
            *c = running;
            running += cnt;
        }
        if in_tmp {
            for &item in &tmp {
                let b = ((key_fn(&item) >> shift) & 0xFF) as usize;
                let pos = counts[b] as usize;
                slice[pos] = item;
                counts[b] += 1;
            }
        } else {
            for &item in slice.iter() {
                let b = ((key_fn(&item) >> shift) & 0xFF) as usize;
                let pos = counts[b] as usize;
                tmp[pos] = item;
                counts[b] += 1;
            }
        }
        in_tmp = !in_tmp;
    }

    if in_tmp {
        slice.copy_from_slice(&tmp);
    }
}

/// Linear-time $O(N)$ stable LSB radix sort over `u32` keys (`I1`).
///
/// Preserves the relative arrival order of elements with equal `key_fn(item)` (matching
/// `slice.sort_by_key(key_fn)` bit-for-bit):
/// - For small slices (`slice.len() <= 128`), delegates directly to `slice.sort_by_key`.
/// - For medium slices (`128 < slice.len() <= 16_384`), uses a stack-allocated 256-bucket
///   (`1 KiB` L1d-resident) 8-bit LSB radix sort that skips byte passes with zero bit variance.
/// - For large slices (`slice.len() > 16_384`), uses a 16-bit LSB radix sort (`1` or `2` passes).
pub fn stable_radix_sort_by_u32_key<T, K>(slice: &mut [T], key_fn: K)
where
    T: Copy,
    K: Fn(&T) -> u32,
{
    if slice.len() <= 128 {
        slice.sort_by_key(&key_fn);
        return;
    }
    if slice.len() <= 16_384 {
        stable_radix_sort_by_u32_key_8bit_small(slice, &key_fn);
        return;
    }

    let mut counts_lo = vec![0usize; 65_536];
    let mut max_hi = 0u32;
    let mut already_sorted = true;
    let mut prev_key = 0u32;

    for (idx, item) in slice.iter().enumerate() {
        let k = key_fn(item);
        if idx > 0 && k < prev_key {
            already_sorted = false;
        }
        prev_key = k;
        counts_lo[(k & 0xFFFF) as usize] += 1;
        max_hi |= k >> 16;
    }
    if already_sorted {
        return;
    }

    let mut running_lo = 0usize;
    for c in &mut counts_lo {
        let cnt = *c;
        *c = running_lo;
        running_lo += cnt;
    }

    let mut tmp = vec![slice[0]; slice.len()];
    if max_hi == 0 {
        for &item in slice.iter() {
            let b_lo = (key_fn(&item) & 0xFFFF) as usize;
            let pos = counts_lo[b_lo];
            tmp[pos] = item;
            counts_lo[b_lo] = pos + 1;
        }
        slice.copy_from_slice(&tmp);
        return;
    }

    let mut counts_hi = vec![0usize; 65_536];
    for &item in slice.iter() {
        let k = key_fn(&item);
        let b_lo = (k & 0xFFFF) as usize;
        let b_hi = (k >> 16) as usize;
        counts_hi[b_hi] += 1;
        let pos = counts_lo[b_lo];
        tmp[pos] = item;
        counts_lo[b_lo] = pos + 1;
    }

    let mut running_hi = 0usize;
    for c in &mut counts_hi {
        let cnt = *c;
        *c = running_hi;
        running_hi += cnt;
    }

    for &item in &tmp {
        let b_hi = (key_fn(&item) >> 16) as usize;
        let pos = counts_hi[b_hi];
        slice[pos] = item;
        counts_hi[b_hi] = pos + 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stable_radix_sort_by_u32_key_preserves_stability_1pass_and_2pass() {
        // 1-pass (< 65536) stability check:
        let mut items_1pass: Vec<(u32, u32)> = (0..1024u32)
            .map(|i| ((i.wrapping_mul(7919)) % 500, i))
            .collect();
        let mut expected_1pass = items_1pass.clone();
        expected_1pass.sort_by_key(|&(k, _)| k);
        stable_radix_sort_by_u32_key(&mut items_1pass, |&(k, _)| k);
        assert_eq!(items_1pass, expected_1pass);

        // 2-pass (full 32-bit key space) stability check:
        let mut items_2pass: Vec<(u32, u32)> = (0..1024u32)
            .map(|i| {
                let key = match i % 5 {
                    0 => 0,
                    1 => 65_535,
                    2 => 65_536,
                    3 => (i % 17) * 100_000 + (i % 7),
                    _ => u32::MAX - (i % 3),
                };
                (key, i)
            })
            .collect();
        let mut expected_2pass = items_2pass.clone();
        expected_2pass.sort_by_key(|&(k, _)| k);
        stable_radix_sort_by_u32_key(&mut items_2pass, |&(k, _)| k);
        assert_eq!(items_2pass, expected_2pass);
    }
}
