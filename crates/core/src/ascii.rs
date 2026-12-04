//! SIMD-Accelerated ASCII Case-Insensitive Substring Search & Explicit Fold-Polarity Collation
//! (`pvault_core::ascii`).
//!
//! Single source of truth consumed across `pvault-core`, `pvault-storage`, `pvault-query`,
//! and downstream catalog services (`INV-SIMD-BYTE-SCAN-1`).

use core::cmp::Ordering;

/// Returns `true` iff `haystack` contains `needle` under ASCII case-insensitive matching
/// (`INV-SIMD-BYTE-SCAN-1`).
///
/// Matches Rust `str::contains("") == true` for empty needles, uses `memchr::memchr2`
/// (`AVX2` / `SSE2` / `NEON` / `wasm32` `simd128`) for first-byte candidate search, and guards
/// multi-byte needles with a last-byte check before `eq_ignore_ascii_case` interior verification.
#[inline]
#[must_use]
pub fn contains_ascii_case_insensitive_bytes(haystack: &[u8], needle: &[u8]) -> bool {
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

/// Returns `true` iff `haystack` contains `needle` under ASCII case-insensitive matching
/// (`INV-SIMD-BYTE-SCAN-1`).
#[inline]
#[must_use]
pub fn contains_ascii_case_insensitive(haystack: &str, needle: &str) -> bool {
    contains_ascii_case_insensitive_bytes(haystack.as_bytes(), needle.as_bytes())
}

/// Lexicographically compares `a` and `b` using **uppercase** ASCII folding (`'A'..'Z' < '['..'_'`).
///
/// Preserves the exact on-disk collation order of `.pvault` `family_names` CSR tables and
/// `PROSITE_MOTIFS` binary-search tables (`INV-LANE1-ZERO-OND-LAYOUT-DRIFT-1`).
#[inline]
#[must_use]
pub fn cmp_ascii_case_insensitive_upper_bytes(a: &[u8], b: &[u8]) -> Ordering {
    for (&ba, &bb) in a.iter().zip(b.iter()) {
        match ba.to_ascii_uppercase().cmp(&bb.to_ascii_uppercase()) {
            Ordering::Equal => {}
            non_eq => return non_eq,
        }
    }
    a.len().cmp(&b.len())
}

/// Lexicographically compares `a` and `b` using **uppercase** ASCII folding (`'A'..'Z' < '['..'_'`).
#[inline]
#[must_use]
pub fn cmp_ascii_case_insensitive_upper(a: &str, b: &str) -> Ordering {
    cmp_ascii_case_insensitive_upper_bytes(a.as_bytes(), b.as_bytes())
}

/// Lexicographically compares `a` and `b` using **lowercase** ASCII folding (`'['..'_' < 'a'..'z'`).
///
/// Preserves the exact on-disk collation order of `tax.pvtax` sorted scientific-name tables
/// (including bracketed NCBI taxonomy names such as `[Clostridium]` and `[Candida]`,
/// `INV-LANE1-ZERO-OND-LAYOUT-DRIFT-1`).
#[inline]
#[must_use]
pub fn cmp_ascii_case_insensitive_lower_bytes(a: &[u8], b: &[u8]) -> Ordering {
    for (&ba, &bb) in a.iter().zip(b.iter()) {
        match ba.to_ascii_lowercase().cmp(&bb.to_ascii_lowercase()) {
            Ordering::Equal => {}
            non_eq => return non_eq,
        }
    }
    a.len().cmp(&b.len())
}

/// Lexicographically compares `a` and `b` using **lowercase** ASCII folding (`'['..'_' < 'a'..'z'`).
#[inline]
#[must_use]
pub fn cmp_ascii_case_insensitive_lower(a: &str, b: &str) -> Ordering {
    cmp_ascii_case_insensitive_lower_bytes(a.as_bytes(), b.as_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scalar_contains_ci(haystack: &[u8], needle: &[u8]) -> bool {
        if needle.is_empty() {
            return true;
        }
        if needle.len() > haystack.len() {
            return false;
        }
        haystack
            .windows(needle.len())
            .any(|w| w.eq_ignore_ascii_case(needle))
    }

    #[test]
    fn contains_ascii_ci_matches_scalar_across_lengths_and_simd_boundaries() {
        assert!(contains_ascii_case_insensitive("", ""));
        assert!(contains_ascii_case_insensitive("abc", ""));
        assert!(!contains_ascii_case_insensitive("", "a"));
        assert!(!contains_ascii_case_insensitive("ab", "abc"));
        assert!(contains_ascii_case_insensitive("AbC", "b"));
        assert!(contains_ascii_case_insensitive("AbC", "BC"));
        assert!(contains_ascii_case_insensitive(
            "Kinase (Fragment)",
            "(fragment)"
        ));
        assert!(!contains_ascii_case_insensitive_bytes(
            &[0xC0, 0xE0],
            &[0xE0, 0xC0]
        ));

        // Sweep across 16B/32B memchr2 SIMD chunk boundaries with false-start decoys.
        let mut buf = vec![b'x'; 80];
        for pos in [0usize, 1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 72] {
            buf.fill(b'x');
            buf[pos..pos + 6].copy_from_slice(b"KiNaSe");
            // Add decoy first-byte match earlier
            if pos > 2 {
                buf[pos - 2] = b'k';
                buf[pos - 1] = b'z';
            }
            for needle in [
                b"kinase".as_slice(),
                b"KINASE",
                b"k",
                b"E",
                b"kinasx",
                b"inase",
            ] {
                assert_eq!(
                    contains_ascii_case_insensitive_bytes(&buf, needle),
                    scalar_contains_ci(&buf, needle),
                    "mismatch at pos={pos}, needle={needle:?}"
                );
            }
        }
    }

    #[test]
    fn cmp_ascii_ci_preserves_explicit_upper_vs_lower_fold_polarity() {
        // Uppercase fold: 'Z' (0x5A) < '[' (0x5B) < '_' (0x5F)
        assert_eq!(
            cmp_ascii_case_insensitive_upper("z_foo", "[clostridium]"),
            Ordering::Less
        );
        assert_eq!(
            cmp_ascii_case_insensitive_upper("egfr_human", "EGFR_HUMAN"),
            Ordering::Equal
        );
        assert_eq!(cmp_ascii_case_insensitive_upper("AB", "A_"), Ordering::Less);

        // Lowercase fold: '[' (0x5B) < '_' (0x5F) < 'a' (0x61)
        assert_eq!(
            cmp_ascii_case_insensitive_lower("[Clostridium]", "Actinomyces"),
            Ordering::Less
        );
        assert_eq!(cmp_ascii_case_insensitive_lower("A_", "AB"), Ordering::Less);
        assert_eq!(
            cmp_ascii_case_insensitive_lower("Homo sapiens", "HOMO SAPIENS"),
            Ordering::Equal
        );
    }
}
