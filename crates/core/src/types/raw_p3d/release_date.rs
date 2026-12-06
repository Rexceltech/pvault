//! Niche-Optimized Structure Release Date ADT (`StructureReleaseDate`) & Pure Calendar Bijection
//! (`pvault_core::types::raw_p3d::release_date`).
//!
//! Encodes Gregorian calendar dates as unsigned days since Unix epoch `1970-01-01` inside a
//! `NonZeroU16` (`1..=65,535` = `1970-01-02..=2149-06-06`; raw `0` = unknown / `None`), covering
//! 100% of PDB (founded 1971) and AFDB release history at `2 B/chain` with `size_of::<Option<_>>() == 2`.

use core::fmt;
use core::num::NonZeroU16;

/// Niche-optimized Gregorian release date encoded as days since Unix epoch `1970-01-01`
/// (`1..=65,535` covers `1970-01-02` through `2149-06-06`; raw `0` = unknown / `None`).
///
/// `size_of::<StructureReleaseDate>() == 2` and `size_of::<Option<StructureReleaseDate>>() == 2`.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StructureReleaseDate(pub NonZeroU16);

const _: () = assert!(core::mem::size_of::<StructureReleaseDate>() == 2);
const _: () = assert!(core::mem::size_of::<Option<StructureReleaseDate>>() == 2);

/// Aggregate release-date coverage summary over a `.p3d` Section 4 (`PV3DSOA3`) column.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct ReleaseDateSummary {
    pub populated_chains: u64,
    pub total_chains: u64,
    pub min_date: Option<StructureReleaseDate>,
    pub max_date: Option<StructureReleaseDate>,
}

const fn is_leap_year(year: i32) -> bool {
    (year % 4 == 0 && year % 100 != 0) || year % 400 == 0
}

const fn days_in_month(year: i32, month: u8) -> u8 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap_year(year) {
                29
            } else {
                28
            }
        }
        _ => 0,
    }
}

/// Howard Hinnant `days_from_civil` proleptic Gregorian conversion bounded strictly to `1..=65,535`
/// (`1970-01-02..=2149-06-06`).
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "y - era * 400 is in 0..=399 and days is explicitly bounded to 1..=u16::MAX"
)]
const fn days_from_civil(year: i32, month: u8, day: u8) -> Option<u16> {
    if year < 1970 || year > 2149 || month < 1 || month > 12 {
        return None;
    }
    if day < 1 || day > days_in_month(year, month) {
        return None;
    }
    let y = if month <= 2 { year - 1 } else { year };
    let era = y.div_euclid(400);
    let yoe = (y - era * 400) as u32;
    let m_adj = if month > 2 {
        (month - 3) as u32
    } else {
        (month + 9) as u32
    };
    let doy = (153 * m_adj + 2) / 5 + (day as u32) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = (era as i64) * 146_097 + (doe as i64) - 719_468;
    if days < 1 || days > (u16::MAX as i64) {
        return None;
    }
    Some(days as u16)
}

/// Howard Hinnant `civil_from_days` proleptic Gregorian inverse for `days in 1..=65,535`
/// (`1970-01-02..=2149-06-06`).
#[expect(
    clippy::cast_possible_truncation,
    reason = "for days in 0..=u16::MAX, y_final is in 1970..=2149, m is in 1..=12, and d is in 1..=31"
)]
const fn civil_from_days(days: u16) -> (u16, u8, u8) {
    let z = (days as u64) + 719_468;
    let era = z / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y_final = if m <= 2 { y + 1 } else { y };
    (y_final as u16, m as u8, d as u8)
}

const fn parse_ascii_2digits(b0: u8, b1: u8) -> Option<u8> {
    if !b0.is_ascii_digit() || !b1.is_ascii_digit() {
        return None;
    }
    Some((b0 - b'0') * 10 + (b1 - b'0'))
}

const fn parse_ascii_4digits(b0: u8, b1: u8, b2: u8, b3: u8) -> Option<i32> {
    if !b0.is_ascii_digit() || !b1.is_ascii_digit() || !b2.is_ascii_digit() || !b3.is_ascii_digit()
    {
        return None;
    }
    Some(
        ((b0 - b'0') as i32) * 1000
            + ((b1 - b'0') as i32) * 100
            + ((b2 - b'0') as i32) * 10
            + ((b3 - b'0') as i32),
    )
}

const fn parse_pdb_month_3(m0: u8, m1: u8, m2: u8) -> Option<u8> {
    match [
        m0.to_ascii_uppercase(),
        m1.to_ascii_uppercase(),
        m2.to_ascii_uppercase(),
    ] {
        [b'J', b'A', b'N'] => Some(1),
        [b'F', b'E', b'B'] => Some(2),
        [b'M', b'A', b'R'] => Some(3),
        [b'A', b'P', b'R'] => Some(4),
        [b'M', b'A', b'Y'] => Some(5),
        [b'J', b'U', b'N'] => Some(6),
        [b'J', b'U', b'L'] => Some(7),
        [b'A', b'U', b'G'] => Some(8),
        [b'S', b'E', b'P'] => Some(9),
        [b'O', b'C', b'T'] => Some(10),
        [b'N', b'O', b'V'] => Some(11),
        [b'D', b'E', b'C'] => Some(12),
        _ => None,
    }
}

impl StructureReleaseDate {
    /// Earliest representable release date (`1970-01-02`, day `1`).
    pub const MIN: Self = match NonZeroU16::new(1) {
        Some(nz) => Self(nz),
        None => unreachable!(),
    };

    /// Latest representable release date (`2149-06-06`, day `65,535`).
    pub const MAX: Self = match NonZeroU16::new(u16::MAX) {
        Some(nz) => Self(nz),
        None => unreachable!(),
    };

    /// Decodes a raw `u16` days-since-`1970-01-01` count (`0` -> `None`).
    #[inline]
    #[must_use]
    pub const fn from_days_since_epoch(days: u16) -> Option<Self> {
        match NonZeroU16::new(days) {
            Some(nz) => Some(Self(nz)),
            None => None,
        }
    }

    /// Returns the non-zero day count since `1970-01-01` (`1..=65,535`).
    #[inline]
    #[must_use]
    pub const fn days_since_epoch(self) -> u16 {
        self.0.get()
    }

    /// Constructs a validated [`StructureReleaseDate`] from Gregorian `(year, month, day)`.
    ///
    /// Rejects invalid calendar dates (non-leap Feb 29, out-of-range months/days) and any date
    /// outside `[1970-01-02, 2149-06-06]`.
    #[inline]
    #[must_use]
    pub const fn from_ymd(year: i32, month: u8, day: u8) -> Option<Self> {
        match days_from_civil(year, month, day) {
            Some(days) => Self::from_days_since_epoch(days),
            None => None,
        }
    }

    /// Converts this release date back into Gregorian `(year, month, day)`.
    #[inline]
    #[must_use]
    pub const fn to_ymd(self) -> (u16, u8, u8) {
        civil_from_days(self.0.get())
    }

    /// Parses a trimmed 10-byte ASCII ISO-8601 date (`YYYY-MM-DD`) strictly within
    /// `1970-01-02..=2149-06-06`.
    #[inline]
    #[must_use]
    pub fn parse_iso_ymd(raw: &str) -> Option<Self> {
        let b = raw.trim().as_bytes();
        if b.len() != 10 || b[4] != b'-' || b[7] != b'-' {
            return None;
        }
        let year = parse_ascii_4digits(b[0], b[1], b[2], b[3])?;
        let month = parse_ascii_2digits(b[5], b[6])?;
        let day = parse_ascii_2digits(b[8], b[9])?;
        Self::from_ymd(year, month, day)
    }

    /// Parses a legacy PDB 9-byte ASCII `DD-MMM-YY` date (e.g. `"08-MAR-96"`, `"15-OCT-91"`,
    /// `"24-FEB-09"`) using the canonical PDB 1971 pivot (`71..=99 => 1900 + yy`,
    /// `00..=70 => 2000 + yy`).
    #[inline]
    #[must_use]
    pub fn parse_pdb_dd_mmm_yy(raw: &str) -> Option<Self> {
        let b = raw.trim().as_bytes();
        if b.len() != 9 || b[2] != b'-' || b[6] != b'-' {
            return None;
        }
        let day = parse_ascii_2digits(b[0], b[1])?;
        let month = parse_pdb_month_3(b[3], b[4], b[5])?;
        let yy = i32::from(parse_ascii_2digits(b[7], b[8])?);
        let year = if yy >= 71 { 1900 + yy } else { 2000 + yy };
        Self::from_ymd(year, month, day)
    }

    /// Formats this date into a stack-allocated 10-byte ASCII ISO-8601 buffer (`YYYY-MM-DD`)
    /// with zero heap allocation.
    #[inline]
    #[must_use]
    pub const fn format_iso_bytes(self) -> [u8; 10] {
        let (year, month, day) = self.to_ymd();
        [
            b'0' + ((year / 1000) % 10) as u8,
            b'0' + ((year / 100) % 10) as u8,
            b'0' + ((year / 10) % 10) as u8,
            b'0' + (year % 10) as u8,
            b'-',
            b'0' + (month / 10),
            b'0' + (month % 10),
            b'-',
            b'0' + (day / 10),
            b'0' + (day % 10),
        ]
    }
}

impl fmt::Display for StructureReleaseDate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let buf = self.format_iso_bytes();
        let s = core::str::from_utf8(&buf).unwrap_or("1970-01-01");
        f.write_str(s)
    }
}
