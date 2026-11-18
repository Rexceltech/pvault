//! IEEE-754 Bit-Exact Fast ASCII Numeric Parsers for `PDB` / `mmCIF` Streams
//! (`pvault_3d::pdb_ingest::ascii`).

use crate::pdb_residues::trim_ascii_fast;

const POW10_F32: [f32; 8] = [
    1.0,
    10.0,
    100.0,
    1_000.0,
    10_000.0,
    100_000.0,
    1_000_000.0,
    10_000_000.0,
];

/// Fast IEEE-754 bit-exact ASCII decimal float parser (`INV-FLOAT-EXACT-IEEE754-2`).
///
/// Includes branchless fixed-decimal fast paths for `.ddd` (`1..=2` integer digits + 3 fractional
/// digits, matching `> 99.8%` of PDB and `AlphaFold` mmCIF coordinates) and `.dd` (`1..=2` integer
/// digits + 2 fractional digits, matching `> 99.9%` of B-factors/pLDDT) without jump tables or loops.
/// For general decimals with `<= 7` significant digits and `<= 7` fractional digits, both
/// `mantissa <= 9_999_999 < 2^24` and `10^frac_digits <= 10^7 < 2^24` are exact in IEEE-754 `f32`,
/// so hardware `fdiv` (`(mantissa as f32) / POW10_F32[frac_digits]`) produces the exact
/// round-to-nearest-even `f32` bit pattern of `str::parse::<f32>()`.
/// Falls back to `str::parse::<f32>()` for `> 7` digits or scientific notation.
#[inline]
pub(super) fn parse_f32_fast_bytes(bytes: &[u8]) -> Option<f32> {
    let s = trim_ascii_fast(bytes);
    if s.is_empty() {
        return None;
    }
    let (neg, rem) = match s[0] {
        b'-' => (true, &s[1..]),
        b'+' => (false, &s[1..]),
        _ => (false, s),
    };
    let rlen = rem.len();

    // Branchless Fast Path 1: 1 or 2 integer digits + ".ddd" (length 5 or 6, e.g. "3.772", "22.686").
    // When rlen == 5, rem[0] and rem[rlen - 5] both alias the single integer digit and `(rlen == 6)` is 0.
    // When rlen == 6, rem[0] is tens and rem[rlen - 5] is ones, and `(rlen == 6)` is 1.
    if (rlen == 5 || rlen == 6) && rem[rlen - 4] == b'.' {
        let d_tens = rem[0].wrapping_sub(b'0');
        let d_ones = rem[rlen - 5].wrapping_sub(b'0');
        let f0 = rem[rlen - 3].wrapping_sub(b'0');
        let f1 = rem[rlen - 2].wrapping_sub(b'0');
        let f2 = rem[rlen - 1].wrapping_sub(b'0');
        if d_tens.max(d_ones).max(f0).max(f1).max(f2) <= 9 {
            let int_part = u32::from(d_tens) * (10 * u32::from(rlen == 6)) + u32::from(d_ones);
            let mantissa =
                int_part * 1_000 + u32::from(f0) * 100 + u32::from(f1) * 10 + u32::from(f2);
            #[expect(
                clippy::cast_precision_loss,
                reason = "int_part <= 99 guarantees mantissa <= 99_999 < 2^24, which is exact in IEEE-754 f32"
            )]
            let val = (mantissa as f32) / 1_000.0_f32;
            return Some(if neg { -val } else { val });
        }
    }

    // Branchless Fast Path 2: 1 or 2 integer digits + ".dd" (length 4 or 5, e.g. "9.12", "46.33").
    if (rlen == 4 || rlen == 5) && rem[rlen - 3] == b'.' {
        let d_tens = rem[0].wrapping_sub(b'0');
        let d_ones = rem[rlen - 4].wrapping_sub(b'0');
        let f0 = rem[rlen - 2].wrapping_sub(b'0');
        let f1 = rem[rlen - 1].wrapping_sub(b'0');
        if d_tens.max(d_ones).max(f0).max(f1) <= 9 {
            let int_part = u32::from(d_tens) * (10 * u32::from(rlen == 5)) + u32::from(d_ones);
            let mantissa = int_part * 100 + u32::from(f0) * 10 + u32::from(f1);
            #[expect(
                clippy::cast_precision_loss,
                reason = "int_part <= 99 guarantees mantissa <= 9_999 < 2^24, which is exact in IEEE-754 f32"
            )]
            let val = (mantissa as f32) / 100.0_f32;
            return Some(if neg { -val } else { val });
        }
    }

    let mut mantissa: u32 = 0;
    let mut total_digits: u32 = 0;
    let mut sig_digits: u32 = 0;
    let mut frac_digits: u32 = 0;
    let mut seen_dot = false;
    let mut fast_ok = true;

    for &b in rem {
        let d = b.wrapping_sub(b'0');
        if d <= 9 {
            total_digits += 1;
            if mantissa > 0 || d > 0 {
                sig_digits += 1;
                if sig_digits <= 7 {
                    mantissa = mantissa * 10 + u32::from(d);
                }
            }
            if seen_dot {
                frac_digits += 1;
            }
        } else if b == b'.' && !seen_dot {
            seen_dot = true;
        } else {
            fast_ok = false;
            break;
        }
    }

    if fast_ok && total_digits > 0 && sig_digits <= 7 && frac_digits <= 7 {
        #[expect(
            clippy::cast_precision_loss,
            reason = "sig_digits <= 7 guarantees mantissa <= 9_999_999 < 2^24, which is exact in IEEE-754 f32"
        )]
        let num = mantissa as f32;
        let val = num / POW10_F32[frac_digits as usize];
        return Some(if neg { -val } else { val });
    }

    std::str::from_utf8(s).ok()?.parse::<f32>().ok()
}

/// Fast ASCII signed 32-bit integer parser for PDB/mmCIF residue sequence numbers.
#[inline]
pub(super) fn parse_i32_fast_bytes(bytes: &[u8]) -> Option<i32> {
    let s = trim_ascii_fast(bytes);
    if s.is_empty() {
        return None;
    }
    let (neg, mut idx) = match s[0] {
        b'-' => (true, 1usize),
        b'+' => (false, 1usize),
        _ => (false, 0usize),
    };
    let rem = s.len() - idx;
    if rem == 0 || rem > 9 {
        return std::str::from_utf8(s).ok()?.parse::<i32>().ok();
    }
    let mut acc: i32 = 0;
    while idx < s.len() {
        let d = s[idx].wrapping_sub(b'0');
        if d > 9 {
            return None;
        }
        acc = acc * 10 + i32::from(d);
        idx += 1;
    }
    Some(if neg { -acc } else { acc })
}

/// Fast ASCII unsigned 16-bit integer parser for PDB/mmCIF model numbers.
#[inline]
pub(super) fn parse_u16_fast_bytes(bytes: &[u8]) -> Option<u16> {
    let s = trim_ascii_fast(bytes);
    if let [b] = *s {
        let d = b.wrapping_sub(b'0');
        if d <= 9 {
            return Some(u16::from(d));
        }
        return None;
    }
    if s.is_empty() || s.len() > 5 {
        return std::str::from_utf8(s).ok()?.parse::<u16>().ok();
    }
    let mut acc: u32 = 0;
    for &b in s {
        let d = b.wrapping_sub(b'0');
        if d > 9 {
            return None;
        }
        acc = acc * 10 + u32::from(d);
    }
    u16::try_from(acc).ok()
}
