//! Motif dialect, terminal anchor, quantifier, and composition bound AST types.

use super::{AaComposition, NonZeroU16, Residue, TeddyAnchorMasks, quantize_hydropathy_i8};

/// Maximum number of top-level or inline alternation branches (`(A|B)`) supported in a single
/// [`PrositePattern`] (`INV-MOTIF-DIALECT-1`).
pub const MAX_MOTIF_BRANCHES: usize = 4;

/// Swiss-Prot / `UniProtKB` background amino acid frequencies in parts per `10_000` for
/// information-theoretic 2-position SIMD Teddy anchor selection (`INV-MOTIF-TEDDY-SIMD-3`).
pub(super) const RESIDUE_BG_FREQ_PP10K: [u32; Residue::COUNT] = [
    825, // A
    137, // C
    545, // D
    675, // E
    386, // F
    707, // G
    227, // H
    596, // I
    584, // K
    966, // L
    242, // M
    406, // N
    470, // P
    393, // Q
    553, // R
    656, // S
    534, // T
    687, // V
    108, // W
    292, // Y
    5,   // B
    5,   // Z
    5,   // J
    5,   // U
    5,   // O
    5,   // X
];

/// Syntax dialect classification for a compiled [`PrositePattern`] (`INV-MOTIF-DIALECT-1`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum MotifSyntaxDialect {
    /// Canonical PROSITE hyphen-separated pattern (`C-x(2,4)-C`, `[LIVM]-x(2)-G-{P}-[ST]`, `<M`, `K-D-E-L>`).
    Prosite,
    /// Eukaryotic Linear Motif (ELM / `SLiM`) PCRE-subset regex (`[RK].[^P][ST]P`, `^M.{0,1}[ST]`, `[KRHQSAP][DENQT]EL$`).
    ElmRegex,
    /// 20-state 3Di structural alphabet motif (`A-[BD]-x(2,4)-{P}-T`).
    Structural3Di,
}

/// Sequence terminus anchoring constraint (`^`/`<` for N-terminus, `$`/`>` for C-terminus).
#[derive(
    Copy, Clone, Debug, Default, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize,
)]
pub enum TerminalAnchorSpec {
    #[default]
    Unanchored,
    NTerminal,
    CTerminal,
    BothTermini,
}

impl TerminalAnchorSpec {
    #[inline]
    #[must_use]
    pub const fn is_anchored(self) -> bool {
        !matches!(self, Self::Unanchored)
    }

    /// Returns `true` iff this anchor constraint requires an intact biological N-terminus (`<` / `^`).
    #[inline]
    #[must_use]
    pub const fn is_n_anchored(self) -> bool {
        matches!(self, Self::NTerminal | Self::BothTermini)
    }

    /// Returns `true` iff this anchor constraint requires an intact biological C-terminus (`>` / `$`).
    #[inline]
    #[must_use]
    pub const fn is_c_anchored(self) -> bool {
        matches!(self, Self::CTerminal | Self::BothTermini)
    }

    /// Returns `true` iff `termini` satisfies the biological terminus intactness required by `self`
    /// (`INV-TERMINUS-QUERY-PRE-POLARITY-3`).
    #[inline]
    #[must_use]
    pub const fn is_satisfied_by(self, termini: crate::types::SequenceTermini) -> bool {
        match self {
            Self::Unanchored => true,
            Self::NTerminal => termini.has_intact_n_term(),
            Self::CTerminal => termini.has_intact_c_term(),
            Self::BothTermini => termini.is_both_intact(),
        }
    }

    #[inline]
    #[must_use]
    pub(super) const fn merge(self, other: Self) -> Self {
        let n = matches!(self, Self::NTerminal | Self::BothTermini)
            || matches!(other, Self::NTerminal | Self::BothTermini);
        let c = matches!(self, Self::CTerminal | Self::BothTermini)
            || matches!(other, Self::CTerminal | Self::BothTermini);
        match (n, c) {
            (false, false) => Self::Unanchored,
            (true, false) => Self::NTerminal,
            (false, true) => Self::CTerminal,
            (true, true) => Self::BothTermini,
        }
    }
}

/// Bounded repetition quantifier `[min_rep, max_rep]` (`0 <= min_rep <= max_rep <= 64`, `max_rep >= 1`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct MotifQuantifier {
    pub min_rep: u8,
    pub max_rep: u8,
}

impl MotifQuantifier {
    pub const EXACT_ONE: Self = Self {
        min_rep: 1,
        max_rep: 1,
    };

    pub const OPTIONAL_ONE: Self = Self {
        min_rep: 0,
        max_rep: 1,
    };

    /// Validates and constructs a bounded [`MotifQuantifier`] (`0 <= min_rep <= max_rep <= 64`, `max_rep >= 1`).
    pub fn new(min_rep: usize, max_rep: usize) -> anyhow::Result<Self> {
        if max_rep == 0 || max_rep < min_rep || max_rep > 64 {
            anyhow::bail!(
                "Invalid repetition range ({min_rep}, {max_rep}) in motif pattern (expected 0 <= min <= max <= 64, max >= 1)"
            );
        }
        let min_u8 = u8::try_from(min_rep)?;
        let max_u8 = u8::try_from(max_rep)?;
        Ok(Self {
            min_rep: min_u8,
            max_rep: max_u8,
        })
    }

    #[inline]
    #[must_use]
    pub const fn min_usize(self) -> usize {
        self.min_rep as usize
    }

    #[inline]
    #[must_use]
    pub const fn max_usize(self) -> usize {
        self.max_rep as usize
    }
}

/// Information-theoretically selected 2-position (or 1-position when `masks.delta == 0`) SIMD Teddy
/// prefilter anchor within a rigid sub-segment of a [`PrositeBranch`] (`INV-MOTIF-TEDDY-SIMD-3`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct TeddyAnchorPair {
    pub masks: TeddyAnchorMasks,
    pub lead_min_prefix: u8,
    pub lead_max_prefix: u8,
    pub trail_min_suffix: u8,
    pub trail_max_suffix: u8,
    /// `true` when the branch is unanchored, fixed-length (`min_len == len == delta + 1`), and all
    /// positions outside `lead` (offset `0`) and `trail` (offset `delta`) are unconstrained wildcards.
    pub exact_pair_only: bool,
}

/// Compile-time lower bounds on sequence length and canonical amino acid class counts implied by
/// mandatory non-wildcard repetitions in a [`PrositePattern`] (`INV-OPT-DOMAIN-BOUNDS`, `INV-MOTIF-BIOPHYS-PROJECTION`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct MotifCompositionBounds {
    pub min_len: u16,
    /// Exact upper bound on sequence length when `anchors == TerminalAnchorSpec::BothTermini` (`^...$` / `<...>`).
    pub max_len: Option<u16>,
    pub min_cys: u16,
    pub min_his: u16,
    pub min_pro: u16,
    pub min_gly: u16,
    pub min_trp_tyr: u16,
    pub min_aromatic: u16,
    pub min_acidic: u16,
    pub min_basic: u16,
    /// Mandatory `D|E|K|R` count (charged residues excluding `H`, exact numerator of `fcr`).
    pub min_charged_dekr: u16,
    /// Mandatory `A|V|I|L` count (aliphatic residues, positive terms of `ai`).
    pub min_aliphatic: u16,
    /// Lower bound (`0..=2`) on the number of distinct canonical residue classes required (`>= 2` implies `entropy > 0`).
    pub min_distinct_canon_classes: u8,
    /// Worst-case lower bound on the 19-residue Kyte-Doolittle hydropathy sum in tenths (`-855..=855`, where `855 = 19 * 45`).
    /// Defaults to `-855` (`19 * -45`, all `Arg`). When `> 0`, implies `max_hydro_19 > 0.0`.
    pub min_max_hydro_19_tenths: i16,
    /// Worst-case lower bound on the 19-residue Kyte-Doolittle hydropathy sum in tenths when all non-mandatory
    /// `W/Y` positions inside the window take their minimum non-`W/Y` hydropathy (`-855..=855`).
    pub min_max_hydro_19_no_wy_tenths: i16,
    /// Maximum per-residue Kyte-Doolittle hydropathy drop in tenths (`0..=90`) within the best `no_wy` window
    /// when a position chooses `W` or `Y` instead of its minimum non-`W/Y` residue.
    pub max_wy_hydro_drop_tenths: i16,
}

impl Default for MotifCompositionBounds {
    #[inline]
    fn default() -> Self {
        Self {
            min_len: 0,
            max_len: None,
            min_cys: 0,
            min_his: 0,
            min_pro: 0,
            min_gly: 0,
            min_trp_tyr: 0,
            min_aromatic: 0,
            min_acidic: 0,
            min_basic: 0,
            min_charged_dekr: 0,
            min_aliphatic: 0,
            min_distinct_canon_classes: 0,
            min_max_hydro_19_tenths: -855,
            min_max_hydro_19_no_wy_tenths: -855,
            max_wy_hydro_drop_tenths: 0,
        }
    }
}

impl MotifCompositionBounds {
    /// Returns the minimum quantized `max_hydro_19_q` (`> 0`) required for any sequence whose total
    /// `W + Y` count is at most `max_trp_tyr`, or `None` if the lower bound is `<= 0`.
    #[inline]
    #[must_use]
    pub fn required_min_hydro_19_q(&self, max_trp_tyr: u8) -> Option<i8> {
        let wy_penalty = i16::from(max_trp_tyr).saturating_mul(self.max_wy_hydro_drop_tenths);
        let tenths = self.min_max_hydro_19_tenths.max(
            self.min_max_hydro_19_no_wy_tenths
                .saturating_sub(wy_penalty),
        );
        if tenths <= 0 {
            return None;
        }
        let q = quantize_hydropathy_i8(f32::from(tenths) / 190.0);
        (q > 0).then_some(q)
    }
    /// Returns `true` if `comp` satisfies all mandatory residue-count lower bounds (and optional `max_len`) of this motif.
    #[inline]
    #[must_use]
    pub fn is_satisfied_by(&self, comp: &AaComposition) -> bool {
        let tot = comp.total_len();
        if tot < u32::from(self.min_len) {
            return false;
        }
        if let Some(max_l) = self.max_len
            && tot > u32::from(max_l)
        {
            return false;
        }
        let counts = comp.canonical_counts();
        if counts[Residue::C.as_usize()] < self.min_cys
            || counts[Residue::H.as_usize()] < self.min_his
            || counts[Residue::P.as_usize()] < self.min_pro
            || counts[Residue::G.as_usize()] < self.min_gly
        {
            return false;
        }
        let trp_tyr = counts[Residue::W.as_usize()].saturating_add(counts[Residue::Y.as_usize()]);
        if trp_tyr < self.min_trp_tyr {
            return false;
        }
        let aromatic = trp_tyr.saturating_add(counts[Residue::F.as_usize()]);
        if aromatic < self.min_aromatic {
            return false;
        }
        let acidic = counts[Residue::D.as_usize()].saturating_add(counts[Residue::E.as_usize()]);
        if acidic < self.min_acidic {
            return false;
        }
        let lys_arg = counts[Residue::K.as_usize()].saturating_add(counts[Residue::R.as_usize()]);
        if acidic.saturating_add(lys_arg) < self.min_charged_dekr {
            return false;
        }
        let basic = lys_arg.saturating_add(counts[Residue::H.as_usize()]);
        if basic < self.min_basic {
            return false;
        }
        let aliphatic = counts[Residue::A.as_usize()]
            .saturating_add(counts[Residue::V.as_usize()])
            .saturating_add(counts[Residue::I.as_usize()])
            .saturating_add(counts[Residue::L.as_usize()]);
        aliphatic >= self.min_aliphatic
    }

    /// Component-wise minimum across alternation branches (`OR` of branches requires at least the
    /// minimum mandatory count of every branch).
    #[inline]
    #[must_use]
    pub const fn min_with(self, other: Self) -> Self {
        let max_len = match (self.max_len, other.max_len) {
            (Some(a), Some(b)) => Some(if a > b { a } else { b }),
            _ => None,
        };
        Self {
            min_len: if self.min_len < other.min_len {
                self.min_len
            } else {
                other.min_len
            },
            max_len,
            min_cys: if self.min_cys < other.min_cys {
                self.min_cys
            } else {
                other.min_cys
            },
            min_his: if self.min_his < other.min_his {
                self.min_his
            } else {
                other.min_his
            },
            min_pro: if self.min_pro < other.min_pro {
                self.min_pro
            } else {
                other.min_pro
            },
            min_gly: if self.min_gly < other.min_gly {
                self.min_gly
            } else {
                other.min_gly
            },
            min_trp_tyr: if self.min_trp_tyr < other.min_trp_tyr {
                self.min_trp_tyr
            } else {
                other.min_trp_tyr
            },
            min_aromatic: if self.min_aromatic < other.min_aromatic {
                self.min_aromatic
            } else {
                other.min_aromatic
            },
            min_acidic: if self.min_acidic < other.min_acidic {
                self.min_acidic
            } else {
                other.min_acidic
            },
            min_basic: if self.min_basic < other.min_basic {
                self.min_basic
            } else {
                other.min_basic
            },
            min_charged_dekr: if self.min_charged_dekr < other.min_charged_dekr {
                self.min_charged_dekr
            } else {
                other.min_charged_dekr
            },
            min_aliphatic: if self.min_aliphatic < other.min_aliphatic {
                self.min_aliphatic
            } else {
                other.min_aliphatic
            },
            min_distinct_canon_classes: if self.min_distinct_canon_classes
                < other.min_distinct_canon_classes
            {
                self.min_distinct_canon_classes
            } else {
                other.min_distinct_canon_classes
            },
            min_max_hydro_19_tenths: if self.min_max_hydro_19_tenths < other.min_max_hydro_19_tenths
            {
                self.min_max_hydro_19_tenths
            } else {
                other.min_max_hydro_19_tenths
            },
            min_max_hydro_19_no_wy_tenths: if self.min_max_hydro_19_no_wy_tenths
                < other.min_max_hydro_19_no_wy_tenths
            {
                self.min_max_hydro_19_no_wy_tenths
            } else {
                other.min_max_hydro_19_no_wy_tenths
            },
            max_wy_hydro_drop_tenths: if self.max_wy_hydro_drop_tenths
                > other.max_wy_hydro_drop_tenths
            {
                self.max_wy_hydro_drop_tenths
            } else {
                other.max_wy_hydro_drop_tenths
            },
        }
    }

    /// Component-wise maximum across conjunctive (`AND`) motif predicates (`INV-OPT-DOMAIN-BOUNDS`).
    #[inline]
    #[must_use]
    pub const fn max_with(self, other: Self) -> Self {
        let max_len = match (self.max_len, other.max_len) {
            (Some(a), Some(b)) => Some(if a < b { a } else { b }),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };
        let (min_max_hydro_19_no_wy_tenths, max_wy_hydro_drop_tenths) =
            if self.min_max_hydro_19_no_wy_tenths >= other.min_max_hydro_19_no_wy_tenths {
                (
                    self.min_max_hydro_19_no_wy_tenths,
                    self.max_wy_hydro_drop_tenths,
                )
            } else {
                (
                    other.min_max_hydro_19_no_wy_tenths,
                    other.max_wy_hydro_drop_tenths,
                )
            };
        Self {
            min_len: if self.min_len > other.min_len {
                self.min_len
            } else {
                other.min_len
            },
            max_len,
            min_cys: if self.min_cys > other.min_cys {
                self.min_cys
            } else {
                other.min_cys
            },
            min_his: if self.min_his > other.min_his {
                self.min_his
            } else {
                other.min_his
            },
            min_pro: if self.min_pro > other.min_pro {
                self.min_pro
            } else {
                other.min_pro
            },
            min_gly: if self.min_gly > other.min_gly {
                self.min_gly
            } else {
                other.min_gly
            },
            min_trp_tyr: if self.min_trp_tyr > other.min_trp_tyr {
                self.min_trp_tyr
            } else {
                other.min_trp_tyr
            },
            min_aromatic: if self.min_aromatic > other.min_aromatic {
                self.min_aromatic
            } else {
                other.min_aromatic
            },
            min_acidic: if self.min_acidic > other.min_acidic {
                self.min_acidic
            } else {
                other.min_acidic
            },
            min_basic: if self.min_basic > other.min_basic {
                self.min_basic
            } else {
                other.min_basic
            },
            min_charged_dekr: if self.min_charged_dekr > other.min_charged_dekr {
                self.min_charged_dekr
            } else {
                other.min_charged_dekr
            },
            min_aliphatic: if self.min_aliphatic > other.min_aliphatic {
                self.min_aliphatic
            } else {
                other.min_aliphatic
            },
            min_distinct_canon_classes: if self.min_distinct_canon_classes
                > other.min_distinct_canon_classes
            {
                self.min_distinct_canon_classes
            } else {
                other.min_distinct_canon_classes
            },
            min_max_hydro_19_tenths: if self.min_max_hydro_19_tenths > other.min_max_hydro_19_tenths
            {
                self.min_max_hydro_19_tenths
            } else {
                other.min_max_hydro_19_tenths
            },
            min_max_hydro_19_no_wy_tenths,
            max_wy_hydro_drop_tenths,
        }
    }
}

/// 1-based inclusive motif match coordinate span (`4 bytes`, `size_of::<Option<MotifSpan>>() == 4`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct MotifSpan {
    pub start_pos: NonZeroU16,
    pub end_pos: NonZeroU16,
}

const _: () = assert!(core::mem::size_of::<MotifSpan>() == 4);
const _: () = assert!(core::mem::size_of::<Option<MotifSpan>>() == 4);

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) struct ParsedMotifToken {
    pub(super) allowed: [bool; Residue::COUNT],
    pub(super) quantifier: MotifQuantifier,
}
