//! Shared unit-test helpers for `pvault_core` (`#[cfg(test)]`).

use crate::types::Residue;

/// Parses a strict ASCII residue string into `Vec<Residue>`, panicking on any non-residue byte.
#[must_use]
pub(crate) fn parse_seq(ascii: &str) -> Vec<Residue> {
    ascii
        .bytes()
        .map(|b| Residue::from_ascii(b).expect("valid residue ASCII"))
        .collect()
}

/// Parses an ASCII residue string into `Vec<Residue>`, ignoring non-residue bytes (e.g. whitespace or gaps).
#[must_use]
pub(crate) fn parse_seq_lossy(ascii: &str) -> Vec<Residue> {
    ascii.bytes().filter_map(Residue::from_ascii).collect()
}
