//! Shared Byte-Matching & 128-Slot Bitmask Primitives and Scan Module Re-Exports (`pvault_storage::metadata::index::scans`).

pub(super) use super::accession_scans::BucketStemScanState;
pub use super::description_scans::{DescriptionScanTerm, ScanTermPolarity};

#[inline]
pub(super) fn starts_with_ascii_case_insensitive_bytes(haystack: &[u8], prefix: &[u8]) -> bool {
    haystack
        .get(..prefix.len())
        .is_some_and(|head| head.eq_ignore_ascii_case(prefix))
}

#[inline]
pub(super) fn ends_with_ascii_case_insensitive_bytes(haystack: &[u8], suffix: &[u8]) -> bool {
    haystack
        .len()
        .checked_sub(suffix.len())
        .and_then(|start| haystack.get(start..))
        .is_some_and(|tail| tail.eq_ignore_ascii_case(suffix))
}

#[inline]
pub(super) fn contains_with_underscore_at(
    haystack: &[u8],
    needle: &[u8],
    underscore_pos: usize,
) -> bool {
    let Some(max_start) = haystack.len().checked_sub(needle.len()) else {
        return false;
    };
    let Some(end_underscore) = max_start.checked_add(underscore_pos) else {
        return false;
    };
    let Some(search_slice) = haystack.get(underscore_pos..=end_underscore) else {
        return false;
    };
    for start in memchr::memchr_iter(b'_', search_slice) {
        if haystack[start..start + needle.len()].eq_ignore_ascii_case(needle) {
            return true;
        }
    }
    false
}

#[inline]
pub(crate) fn contains_ascii_case_insensitive(haystack: &[u8], needle: &[u8]) -> bool {
    let n = needle.len();
    if n == 0 {
        return true;
    }
    let Some(max_start) = haystack.len().checked_sub(n) else {
        return false;
    };
    let first_u = needle[0].to_ascii_uppercase();
    let first_l = first_u.to_ascii_lowercase();
    if n == 1 {
        return memchr::memchr2(first_u, first_l, haystack).is_some();
    }
    let last_u = needle[n - 1].to_ascii_uppercase();
    let last_l = last_u.to_ascii_lowercase();
    let mid_needle = &needle[1..n - 1];
    let search_head = &haystack[..=max_start];
    let mut i = 0usize;
    while let Some(rel) = memchr::memchr2(first_u, first_l, &search_head[i..]) {
        let pos = i + rel;
        let b_last = haystack[pos + n - 1];
        if (b_last == last_u || b_last == last_l)
            && haystack[pos + 1..pos + n - 1].eq_ignore_ascii_case(mid_needle)
        {
            return true;
        }
        i = pos + 1;
    }
    false
}

#[inline]
pub(super) fn contains_upper_needle(haystack: &[u8], needle_upper: &[u8]) -> bool {
    contains_ascii_case_insensitive(haystack, needle_upper)
}

#[inline]
pub(super) const fn full_mask_for_len(slot_count: usize) -> [u64; 2] {
    if slot_count >= 128 {
        [u64::MAX, u64::MAX]
    } else if slot_count > 64 {
        [u64::MAX, (1u64 << (slot_count - 64)) - 1]
    } else if slot_count == 64 {
        [u64::MAX, 0]
    } else if slot_count > 0 {
        [(1u64 << slot_count) - 1, 0]
    } else {
        [0, 0]
    }
}

#[inline]
pub(super) const fn max_slot_in_mask(slot_mask: [u64; 2]) -> usize {
    if slot_mask[1] != 0 {
        127 - (slot_mask[1].leading_zeros() as usize)
    } else if slot_mask[0] != 0 {
        63 - (slot_mask[0].leading_zeros() as usize)
    } else {
        0
    }
}
