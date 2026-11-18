//! Shared CCI Hybrid-36 Serial/Sequence & 3-Letter IUPAC/CCD Residue Codecs
//! (`pvault_3d::pdb_residues`).

use pvault_core::types::Residue;

const BASE36_UPPER: &[u8; 36] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ";
const BASE36_LOWER: &[u8; 36] = b"0123456789abcdefghijklmnopqrstuvwxyz";

const HYBRID36_W4_DECIMAL_MAX: i32 = 9_999;
const HYBRID36_W4_UPPER_SPAN: i32 = 26 * 36 * 36 * 36; // 1,213,056
const HYBRID36_W4_UPPER_MAX: i32 = 10_000 + HYBRID36_W4_UPPER_SPAN - 1; // 1,223,055
const HYBRID36_W4_LOWER_MAX: i32 = HYBRID36_W4_UPPER_MAX + HYBRID36_W4_UPPER_SPAN; // 2,436,111
const HYBRID36_W4_BASE_OFFSET: u32 = 10 * 36 * 36 * 36; // 466,560

const HYBRID36_W5_DECIMAL_MAX: u32 = 99_999;
const HYBRID36_W5_UPPER_SPAN: u64 = 26 * 36 * 36 * 36 * 36; // 43,670,016
const HYBRID36_W5_UPPER_MAX: u64 = 100_000 + HYBRID36_W5_UPPER_SPAN - 1; // 43,770,015
const HYBRID36_W5_LOWER_MAX: u64 = HYBRID36_W5_UPPER_MAX + HYBRID36_W5_UPPER_SPAN; // 87,440,031
const HYBRID36_W5_BASE_OFFSET: u64 = 10 * 36 * 36 * 36 * 36; // 16,796,160

/// Fast single-comparison (`b <= b' '`) ASCII leading/trailing whitespace trimmer (`INV-MMCIF-ASCII-WS-3`).
#[inline]
#[must_use]
pub(crate) const fn trim_ascii_fast(mut bytes: &[u8]) -> &[u8] {
    while let [first, rest @ ..] = bytes {
        if *first <= b' ' {
            bytes = rest;
        } else {
            break;
        }
    }
    while let [rest @ .., last] = bytes {
        if *last <= b' ' {
            bytes = rest;
        } else {
            break;
        }
    }
    bytes
}

/// Encodes a signed PDB residue sequence number (`resSeq`, columns `23..=26`) into exact 4-column
/// CCI Hybrid-36 ASCII (`-999..=9,999` decimal, `10,000..=1,223,055` `A000..ZZZZ`,
/// `1,223,056..=2,436,111` `a000..zzzz`, saturating outside `[-999, 2,436,111]`).
#[inline]
#[must_use]
pub fn encode_hybrid36_i32_4(res_seq: i32) -> [u8; 4] {
    if res_seq <= HYBRID36_W4_DECIMAL_MAX {
        let clamped = res_seq.max(-999);
        let mut out = [b' '; 4];
        let is_neg = clamped < 0;
        let mut mag = clamped.unsigned_abs();
        let mut pos = 4usize;
        loop {
            pos -= 1;
            out[pos] = b'0' + u8::try_from(mag % 10).unwrap_or(0);
            mag /= 10;
            if mag == 0 {
                break;
            }
        }
        if is_neg && pos > 0 {
            out[pos - 1] = b'-';
        }
        return out;
    }
    if res_seq > HYBRID36_W4_LOWER_MAX {
        return *b"zzzz";
    }
    let (mut val, table) = if res_seq <= HYBRID36_W4_UPPER_MAX {
        (
            HYBRID36_W4_BASE_OFFSET + (res_seq - 10_000).cast_unsigned(),
            BASE36_UPPER,
        )
    } else {
        (
            HYBRID36_W4_BASE_OFFSET + (res_seq - (HYBRID36_W4_UPPER_MAX + 1)).cast_unsigned(),
            BASE36_LOWER,
        )
    };
    let mut out = [b'0'; 4];
    for slot in out.iter_mut().rev() {
        *slot = table[usize::try_from(val % 36).unwrap_or(0)];
        val /= 36;
    }
    out
}

/// Encodes an unsigned PDB atom/TER serial (`columns 7..=11`) into exact 5-column CCI Hybrid-36
/// ASCII (`0..=99,999` decimal, `100,000..=43,770,015` `A0000..ZZZZZ`,
/// `43,770,016..=87,440,031` `a0000..zzzzz`, saturating `> 87,440,031` to `"zzzzz"`).
#[inline]
#[must_use]
pub fn encode_hybrid36_u32_5(serial: u32) -> [u8; 5] {
    if serial <= HYBRID36_W5_DECIMAL_MAX {
        let mut out = [b' '; 5];
        let mut mag = serial;
        let mut pos = 5usize;
        loop {
            pos -= 1;
            out[pos] = b'0' + u8::try_from(mag % 10).unwrap_or(0);
            mag /= 10;
            if mag == 0 {
                break;
            }
        }
        return out;
    }
    let serial_u64 = u64::from(serial);
    if serial_u64 > HYBRID36_W5_LOWER_MAX {
        return *b"zzzzz";
    }
    let (mut val, table) = if serial_u64 <= HYBRID36_W5_UPPER_MAX {
        (
            HYBRID36_W5_BASE_OFFSET + (serial_u64 - 100_000),
            BASE36_UPPER,
        )
    } else {
        (
            HYBRID36_W5_BASE_OFFSET + (serial_u64 - (HYBRID36_W5_UPPER_MAX + 1)),
            BASE36_LOWER,
        )
    };
    let mut out = [b'0'; 5];
    for slot in out.iter_mut().rev() {
        *slot = table[usize::try_from(val % 36).unwrap_or(0)];
        val /= 36;
    }
    out
}

/// Decodes a 4- or 5-column decimal or CCI Hybrid-36 field (`resSeq` or `serial`) into `i32`.
#[inline]
#[must_use]
pub fn decode_hybrid36_i32(raw: &[u8]) -> Option<i32> {
    let trimmed = raw.trim_ascii();
    if trimmed.is_empty() || trimmed.len() > 5 {
        return None;
    }
    let first = trimmed[0];
    if first.is_ascii_digit() || first == b'-' || first == b'+' {
        let s = core::str::from_utf8(trimmed).ok()?;
        return s.parse::<i32>().ok();
    }
    let is_upper = first.is_ascii_uppercase();
    let is_lower = first.is_ascii_lowercase();
    if !is_upper && !is_lower {
        return None;
    }

    let mut val: i64 = 0;
    for &b in trimmed {
        let digit = if b.is_ascii_digit() {
            i64::from(b - b'0')
        } else if is_upper && b.is_ascii_uppercase() {
            i64::from(b - b'A' + 10)
        } else if is_lower && b.is_ascii_lowercase() {
            i64::from(b - b'a' + 10)
        } else {
            return None;
        };
        val = val * 36 + digit;
    }

    let width = u32::try_from(trimmed.len()).ok()?;
    let dec_ceil = 10_i64.pow(width);
    let pow36 = 36_i64.pow(width - 1);
    let base_offset = 10 * pow36;
    let case_offset = if is_lower { 26 * pow36 } else { 0 };
    let decoded = dec_ceil + case_offset + (val - base_offset);
    i32::try_from(decoded).ok()
}

/// Converts a [`Residue`] back to its canonical 3-letter PDB residue name.
#[inline]
#[must_use]
pub const fn residue_to_three_letter(res: Residue) -> &'static str {
    match res {
        Residue::A => "ALA",
        Residue::C => "CYS",
        Residue::D => "ASP",
        Residue::E => "GLU",
        Residue::F => "PHE",
        Residue::G => "GLY",
        Residue::H => "HIS",
        Residue::I => "ILE",
        Residue::K => "LYS",
        Residue::L => "LEU",
        Residue::M => "MET",
        Residue::N => "ASN",
        Residue::O => "PYL",
        Residue::P => "PRO",
        Residue::Q => "GLN",
        Residue::R => "ARG",
        Residue::S => "SER",
        Residue::T => "THR",
        Residue::U => "SEC",
        Residue::V => "VAL",
        Residue::W => "TRP",
        Residue::Y => "TYR",
        Residue::B => "ASX",
        Residue::Z => "GLX",
        Residue::J => "XLE",
        Residue::X => "UNK",
    }
}

/// Zero-allocation conversion of a 3-letter IUPAC amino acid byte slice (`b"ALA"`, `b"MSE"`, `b"SEC"`, ...)
/// to [`Residue`].
#[inline]
#[must_use]
pub const fn parse_three_letter_residue_bytes(comp_bytes: &[u8]) -> Option<Residue> {
    let [b0, b1, b2] = *trim_ascii_fast(comp_bytes) else {
        return None;
    };
    match &[
        b0.to_ascii_uppercase(),
        b1.to_ascii_uppercase(),
        b2.to_ascii_uppercase(),
    ] {
        b"ALA" => Some(Residue::A),
        b"CYS" | b"CSO" | b"CSD" | b"CME" | b"CSS" => Some(Residue::C),
        b"ASP" | b"IAS" => Some(Residue::D),
        b"GLU" | b"PCA" | b"CGU" => Some(Residue::E),
        b"PHE" => Some(Residue::F),
        b"GLY" => Some(Residue::G),
        b"HIS" | b"HID" | b"HIE" | b"HIP" | b"HSD" | b"HSE" | b"HSP" => Some(Residue::H),
        b"ILE" => Some(Residue::I),
        b"LYS" | b"MLY" | b"KCX" | b"LLP" => Some(Residue::K),
        b"LEU" => Some(Residue::L),
        b"MET" | b"MSE" | b"FME" => Some(Residue::M),
        b"ASN" => Some(Residue::N),
        b"PYL" => Some(Residue::O),
        b"PRO" | b"HYP" => Some(Residue::P),
        b"GLN" => Some(Residue::Q),
        b"ARG" => Some(Residue::R),
        b"SER" | b"SEP" => Some(Residue::S),
        b"THR" | b"TPO" => Some(Residue::T),
        b"SEC" => Some(Residue::U),
        b"VAL" => Some(Residue::V),
        b"TRP" => Some(Residue::W),
        b"TYR" | b"PTR" | b"TYS" => Some(Residue::Y),
        b"ASX" => Some(Residue::B),
        b"GLX" => Some(Residue::Z),
        b"XLE" => Some(Residue::J),
        b"UNK" | b"XAA" => Some(Residue::X),
        _ => None,
    }
}

/// Converts a 3-letter IUPAC amino acid code (`"ALA"`, `"MSE"`, `"SEC"`, ...) to [`Residue`].
#[inline]
#[must_use]
pub fn parse_three_letter_residue(comp_id: &str) -> Option<Residue> {
    parse_three_letter_residue_bytes(comp_id.as_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_26_residue_three_letter_roundtrip_and_ccd_aliases() {
        for &res in &Residue::ALL {
            let three = residue_to_three_letter(res);
            assert_eq!(three.len(), 3);
            assert_eq!(parse_three_letter_residue(three), Some(res));
            assert_eq!(
                parse_three_letter_residue(&three.to_ascii_lowercase()),
                Some(res)
            );
        }
        assert_eq!(parse_three_letter_residue(" MSE "), Some(Residue::M));
        assert_eq!(parse_three_letter_residue("SEP"), Some(Residue::S));
        assert_eq!(parse_three_letter_residue("TPO"), Some(Residue::T));
        assert_eq!(parse_three_letter_residue("PTR"), Some(Residue::Y));
        assert_eq!(parse_three_letter_residue("HOH"), None);
    }
}
