//! Biological Alphabet & Substitution Rank ADTs (`pvault_core::types::alphabet`).

use serde::{Deserialize, Serialize};

/// Closed 26-symbol biological alphabet (20 canonical + 6 extended IUPAC ambiguity codes).
/// Values `26..=255` are exploited by `rustc` as memory niches (`size_of::<Option<Residue>>() == 1`).
#[expect(
    clippy::unsafe_derive_deserialize,
    reason = "Residue is a closed #[repr(u8)] enum whose serde::Deserialize implementation validates variant tags"
)]
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Residue {
    // 20 Canonical (0..=19)
    A = 0,
    C = 1,
    D = 2,
    E = 3,
    F = 4,
    G = 5,
    H = 6,
    I = 7,
    K = 8,
    L = 9,
    M = 10,
    N = 11,
    P = 12,
    Q = 13,
    R = 14,
    S = 15,
    T = 16,
    V = 17,
    W = 18,
    Y = 19,
    // 6 Extended / Ambiguous (20..=25)
    B = 20,
    Z = 21,
    J = 22,
    U = 23,
    O = 24,
    X = 25,
}

impl Residue {
    pub const COUNT: usize = 26;

    pub const ALL: [Residue; 26] = [
        Residue::A,
        Residue::C,
        Residue::D,
        Residue::E,
        Residue::F,
        Residue::G,
        Residue::H,
        Residue::I,
        Residue::K,
        Residue::L,
        Residue::M,
        Residue::N,
        Residue::P,
        Residue::Q,
        Residue::R,
        Residue::S,
        Residue::T,
        Residue::V,
        Residue::W,
        Residue::Y,
        Residue::B,
        Residue::Z,
        Residue::J,
        Residue::U,
        Residue::O,
        Residue::X,
    ];

    #[inline]
    #[must_use]
    pub const fn from_u8(val: u8) -> Option<Self> {
        if val < 26 {
            #[expect(
                unsafe_code,
                reason = "Residue is #[repr(u8)] with contiguous discriminants 0..=25 verified by const assertion"
            )]
            // SAFETY: `Residue` is `#[repr(u8)]` with contiguous variants `0..=25`, and `val < 26` is checked above.
            Some(unsafe { core::mem::transmute::<u8, Self>(val) })
        } else {
            None
        }
    }

    #[inline]
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    #[inline]
    #[must_use]
    pub const fn as_usize(self) -> usize {
        self as usize
    }

    /// Returns `true` iff `self` is one of the 20 standard genetically encoded amino acids
    /// (`A..=Y`, discriminants `0..20`), excluding extended/ambiguous IUPAC symbols (`B, Z, J, U, O, X`).
    #[inline]
    #[must_use]
    pub const fn is_canonical(self) -> bool {
        (self as u8) < 20
    }

    /// 256-entry branchless lookup table mapping any ASCII byte (`'A'..='Z'` or `'a'..='z'`) to `Option<Residue>`.
    /// Exploits `Residue`'s niche (`size_of::<Option<Residue>>() == 1`) so the entire table occupies 256 bytes (4 cache lines).
    pub const ASCII_LUT: [Option<Self>; 256] = {
        let mut lut = [None; 256];
        let mut i = 0usize;
        while i < 256 {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "Loop invariant i < 256 guarantees i fits in u8"
            )]
            let byte = i as u8;
            lut[i] = Self::from_ascii_slow(byte);
            i += 1;
        }
        lut
    };

    #[inline]
    #[must_use]
    pub const fn from_ascii(byte: u8) -> Option<Self> {
        Self::ASCII_LUT[byte as usize]
    }

    #[inline]
    const fn from_ascii_slow(byte: u8) -> Option<Self> {
        match byte.to_ascii_uppercase() {
            b'A' => Some(Self::A),
            b'C' => Some(Self::C),
            b'D' => Some(Self::D),
            b'E' => Some(Self::E),
            b'F' => Some(Self::F),
            b'G' => Some(Self::G),
            b'H' => Some(Self::H),
            b'I' => Some(Self::I),
            b'K' => Some(Self::K),
            b'L' => Some(Self::L),
            b'M' => Some(Self::M),
            b'N' => Some(Self::N),
            b'P' => Some(Self::P),
            b'Q' => Some(Self::Q),
            b'R' => Some(Self::R),
            b'S' => Some(Self::S),
            b'T' => Some(Self::T),
            b'V' => Some(Self::V),
            b'W' => Some(Self::W),
            b'Y' => Some(Self::Y),
            b'B' => Some(Self::B),
            b'Z' => Some(Self::Z),
            b'J' => Some(Self::J),
            b'U' => Some(Self::U),
            b'O' => Some(Self::O),
            b'X' => Some(Self::X),
            _ => None,
        }
    }

    /// 26-entry constant lookup table mapping `Residue` discriminants (`0..=25`) directly to
    /// uppercase IUPAC ASCII bytes (`'A'..='Z'`).
    pub const ASCII_UPPER_LUT: [u8; 26] = *b"ACDEFGHIKLMNPQRSTVWYBZJUOX";

    #[inline]
    #[must_use]
    pub const fn to_ascii_upper(self) -> u8 {
        Self::ASCII_UPPER_LUT[self as usize]
    }

    #[inline]
    #[must_use]
    pub const fn to_ascii_lower(self) -> u8 {
        self.to_ascii_upper() + 32
    }

    #[inline]
    #[must_use]
    pub const fn to_char(self) -> char {
        self.to_ascii_upper() as char
    }

    /// Converts a [`Residue`] to its canonical 3-letter IUPAC/PDB amino acid code (`"ALA"`,
    /// `"SEC"`, `"PYL"`, `"ASX"`, `"GLX"`, `"XLE"`, `"UNK"`).
    #[inline]
    #[must_use]
    pub const fn to_three_letter(self) -> &'static str {
        match self {
            Self::A => "ALA",
            Self::C => "CYS",
            Self::D => "ASP",
            Self::E => "GLU",
            Self::F => "PHE",
            Self::G => "GLY",
            Self::H => "HIS",
            Self::I => "ILE",
            Self::K => "LYS",
            Self::L => "LEU",
            Self::M => "MET",
            Self::N => "ASN",
            Self::O => "PYL",
            Self::P => "PRO",
            Self::Q => "GLN",
            Self::R => "ARG",
            Self::S => "SER",
            Self::T => "THR",
            Self::U => "SEC",
            Self::V => "VAL",
            Self::W => "TRP",
            Self::Y => "TYR",
            Self::B => "ASX",
            Self::Z => "GLX",
            Self::J => "XLE",
            Self::X => "UNK",
        }
    }

    /// Zero-allocation parser for strictly the 26 canonical 3-letter IUPAC amino acid codes
    /// (`ALA..=VAL`, `ASX`, `GLX`, `XLE`, `SEC`, `PYL`, `XAA`), case-insensitive, without PDB
    /// PTM aliases or `"UNK"`.
    #[inline]
    #[must_use]
    pub const fn from_three_letter_canonical_bytes(bytes: &[u8]) -> Option<Self> {
        let [b0, b1, b2] = *bytes else {
            return None;
        };
        match &[
            b0.to_ascii_uppercase(),
            b1.to_ascii_uppercase(),
            b2.to_ascii_uppercase(),
        ] {
            b"ALA" => Some(Self::A),
            b"CYS" => Some(Self::C),
            b"ASP" => Some(Self::D),
            b"GLU" => Some(Self::E),
            b"PHE" => Some(Self::F),
            b"GLY" => Some(Self::G),
            b"HIS" => Some(Self::H),
            b"ILE" => Some(Self::I),
            b"LYS" => Some(Self::K),
            b"LEU" => Some(Self::L),
            b"MET" => Some(Self::M),
            b"ASN" => Some(Self::N),
            b"PYL" => Some(Self::O),
            b"PRO" => Some(Self::P),
            b"GLN" => Some(Self::Q),
            b"ARG" => Some(Self::R),
            b"SER" => Some(Self::S),
            b"THR" => Some(Self::T),
            b"SEC" => Some(Self::U),
            b"VAL" => Some(Self::V),
            b"TRP" => Some(Self::W),
            b"TYR" => Some(Self::Y),
            b"ASX" => Some(Self::B),
            b"GLX" => Some(Self::Z),
            b"XLE" => Some(Self::J),
            b"XAA" => Some(Self::X),
            _ => None,
        }
    }

    /// Zero-allocation parser for 3-letter IUPAC and PDB CCD amino acid codes (canonical 26 codes
    /// plus `"UNK"` and standard PTM/protonation CCD aliases such as `"MSE"`, `"SEP"`, `"TPO"`,
    /// `"PTR"`, `"CSO"`, `"HID"`).
    #[inline]
    #[must_use]
    pub const fn from_three_letter_pdb_bytes(bytes: &[u8]) -> Option<Self> {
        if let Some(res) = Self::from_three_letter_canonical_bytes(bytes) {
            return Some(res);
        }
        let [b0, b1, b2] = *bytes else {
            return None;
        };
        match &[
            b0.to_ascii_uppercase(),
            b1.to_ascii_uppercase(),
            b2.to_ascii_uppercase(),
        ] {
            b"CSO" | b"CSD" | b"CME" | b"CSS" => Some(Self::C),
            b"IAS" => Some(Self::D),
            b"PCA" | b"CGU" => Some(Self::E),
            b"HID" | b"HIE" | b"HIP" | b"HSD" | b"HSE" | b"HSP" => Some(Self::H),
            b"MLY" | b"KCX" | b"LLP" => Some(Self::K),
            b"MSE" | b"FME" => Some(Self::M),
            b"HYP" => Some(Self::P),
            b"SEP" => Some(Self::S),
            b"TPO" => Some(Self::T),
            b"PTR" | b"TYS" => Some(Self::Y),
            b"UNK" => Some(Self::X),
            _ => None,
        }
    }
}

/// 20 Foldseek local 3D structural states (0..=19) + Unmodeled (20).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum State3Di {
    S0 = 0,
    S1 = 1,
    S2 = 2,
    S3 = 3,
    S4 = 4,
    S5 = 5,
    S6 = 6,
    S7 = 7,
    S8 = 8,
    S9 = 9,
    S10 = 10,
    S11 = 11,
    S12 = 12,
    S13 = 13,
    S14 = 14,
    S15 = 15,
    S16 = 16,
    S17 = 17,
    S18 = 18,
    S19 = 19,
    Unknown = 20,
}

impl State3Di {
    pub const COUNT: usize = 21;

    /// Canonical Foldseek 20-state 3Di uppercase ASCII letters (`S0..=S19` -> `ACDEFGHIKLMNPQRSTVWY`).
    /// `State3Di::Unknown` (`20`) maps to `b'X'`. Non-Foldseek letters (`B, J, O, U, Z`) are invalid.
    pub const CANONICAL_ASCII: [u8; 20] = *b"ACDEFGHIKLMNPQRSTVWY";

    /// 21-entry constant lookup table mapping `State3Di` discriminants (`0..=20`) to uppercase
    /// canonical Foldseek ASCII bytes (`ACDEFGHIKLMNPQRSTVWY` + `X` for `Unknown`).
    pub const ASCII_UPPER_LUT: [u8; 21] = *b"ACDEFGHIKLMNPQRSTVWYX";

    pub const ALL: [State3Di; 21] = [
        State3Di::S0,
        State3Di::S1,
        State3Di::S2,
        State3Di::S3,
        State3Di::S4,
        State3Di::S5,
        State3Di::S6,
        State3Di::S7,
        State3Di::S8,
        State3Di::S9,
        State3Di::S10,
        State3Di::S11,
        State3Di::S12,
        State3Di::S13,
        State3Di::S14,
        State3Di::S15,
        State3Di::S16,
        State3Di::S17,
        State3Di::S18,
        State3Di::S19,
        State3Di::Unknown,
    ];

    #[inline]
    #[must_use]
    pub const fn from_u8(val: u8) -> Option<Self> {
        if val < 21 {
            #[expect(
                unsafe_code,
                reason = "State3Di is #[repr(u8)] with contiguous discriminants 0..=20 verified by const assertion"
            )]
            // SAFETY: `State3Di` is `#[repr(u8)]` with contiguous variants `0..=20`, and `val < 21` is checked above.
            Some(unsafe { core::mem::transmute::<u8, Self>(val) })
        } else {
            None
        }
    }

    #[inline]
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    #[inline]
    #[must_use]
    pub const fn as_usize(self) -> usize {
        self as usize
    }

    #[inline]
    #[must_use]
    pub const fn to_ascii_upper(self) -> u8 {
        Self::ASCII_UPPER_LUT[self as usize]
    }

    #[inline]
    #[must_use]
    pub const fn to_ascii_char(self) -> char {
        self.to_ascii_upper() as char
    }

    #[inline]
    #[must_use]
    pub const fn from_ascii(byte: u8) -> Option<Self> {
        match byte.to_ascii_uppercase() {
            b'A' => Some(Self::S0),
            b'C' => Some(Self::S1),
            b'D' => Some(Self::S2),
            b'E' => Some(Self::S3),
            b'F' => Some(Self::S4),
            b'G' => Some(Self::S5),
            b'H' => Some(Self::S6),
            b'I' => Some(Self::S7),
            b'K' => Some(Self::S8),
            b'L' => Some(Self::S9),
            b'M' => Some(Self::S10),
            b'N' => Some(Self::S11),
            b'P' => Some(Self::S12),
            b'Q' => Some(Self::S13),
            b'R' => Some(Self::S14),
            b'S' => Some(Self::S15),
            b'T' => Some(Self::S16),
            b'V' => Some(Self::S17),
            b'W' => Some(Self::S18),
            b'Y' => Some(Self::S19),
            b'X' => Some(Self::Unknown),
            _ => None,
        }
    }
}

/// Strictly bounded 0..=24 BLOSUM62 transition rank (0 = most likely conservative substitution).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SubRank {
    R0 = 0,
    R1 = 1,
    R2 = 2,
    R3 = 3,
    R4 = 4,
    R5 = 5,
    R6 = 6,
    R7 = 7,
    R8 = 8,
    R9 = 9,
    R10 = 10,
    R11 = 11,
    R12 = 12,
    R13 = 13,
    R14 = 14,
    R15 = 15,
    R16 = 16,
    R17 = 17,
    R18 = 18,
    R19 = 19,
    R20 = 20,
    R21 = 21,
    R22 = 22,
    R23 = 23,
    R24 = 24,
}

impl SubRank {
    pub const COUNT: usize = 25;

    pub const ALL: [SubRank; 25] = [
        SubRank::R0,
        SubRank::R1,
        SubRank::R2,
        SubRank::R3,
        SubRank::R4,
        SubRank::R5,
        SubRank::R6,
        SubRank::R7,
        SubRank::R8,
        SubRank::R9,
        SubRank::R10,
        SubRank::R11,
        SubRank::R12,
        SubRank::R13,
        SubRank::R14,
        SubRank::R15,
        SubRank::R16,
        SubRank::R17,
        SubRank::R18,
        SubRank::R19,
        SubRank::R20,
        SubRank::R21,
        SubRank::R22,
        SubRank::R23,
        SubRank::R24,
    ];

    #[inline]
    #[must_use]
    pub const fn from_u8(val: u8) -> Option<Self> {
        if val < 25 {
            #[expect(
                unsafe_code,
                reason = "SubRank is #[repr(u8)] with contiguous discriminants 0..=24 verified by const assertion"
            )]
            // SAFETY: `SubRank` is `#[repr(u8)]` with contiguous variants `0..=24`, and `val < 25` is checked above.
            Some(unsafe { core::mem::transmute::<u8, Self>(val) })
        } else {
            None
        }
    }

    #[inline]
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    #[inline]
    #[must_use]
    pub const fn as_usize(self) -> usize {
        self as usize
    }
}

const _: () = assert!(core::mem::size_of::<Option<Residue>>() == 1);
const _: () = assert!(core::mem::size_of::<Option<State3Di>>() == 1);
const _: () = assert!(core::mem::size_of::<Option<SubRank>>() == 1);
const _: () = {
    let mut i = 0usize;
    while i < Residue::COUNT {
        let r = Residue::ALL[i];
        assert!(r as usize == i);
        let ascii = r.to_ascii_upper();
        assert!(matches!(Residue::from_ascii_slow(ascii), Some(parsed) if parsed as u8 == r as u8));
        i += 1;
    }
    let mut s = 0usize;
    while s < State3Di::COUNT {
        let st = State3Di::ALL[s];
        assert!(st as usize == s);
        let ascii = st.to_ascii_upper();
        assert!(matches!(State3Di::from_ascii(ascii), Some(parsed) if parsed as u8 == st as u8));
        assert!(
            matches!(State3Di::from_ascii(ascii.to_ascii_lowercase()), Some(parsed) if parsed as u8 == st as u8)
        );
        if s < 20 {
            assert!(ascii == State3Di::CANONICAL_ASCII[s]);
        } else {
            assert!(ascii == b'X');
        }
        s += 1;
    }
    assert!(State3Di::from_ascii(b'B').is_none());
    assert!(State3Di::from_ascii(b'J').is_none());
    assert!(State3Di::from_ascii(b'O').is_none());
    assert!(State3Di::from_ascii(b'U').is_none());
    assert!(State3Di::from_ascii(b'Z').is_none());
    assert!(matches!(
        Residue::from_three_letter_canonical_bytes(b"ALA"),
        Some(Residue::A)
    ));
    assert!(matches!(
        Residue::from_three_letter_canonical_bytes(b"xaa"),
        Some(Residue::X)
    ));
    assert!(Residue::from_three_letter_canonical_bytes(b"UNK").is_none());
    assert!(Residue::from_three_letter_canonical_bytes(b"MSE").is_none());
    assert!(matches!(
        Residue::from_three_letter_pdb_bytes(b"UNK"),
        Some(Residue::X)
    ));
    assert!(matches!(
        Residue::from_three_letter_pdb_bytes(b"MSE"),
        Some(Residue::M)
    ));
    assert!(Residue::from_three_letter_pdb_bytes(b"HOH").is_none());
    let mut k = 0usize;
    while k < SubRank::COUNT {
        assert!(SubRank::ALL[k] as usize == k);
        k += 1;
    }
};
