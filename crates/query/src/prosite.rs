//! Unified Bit-Parallel PROSITE & ELM (`SLiM`) Motif Compiler and SIMD Teddy Scanner (`pvault_query::prosite`).

use crate::dsl::ast::{CompOp, NumericPredicate, TerminalWindowPredicate};
use core::num::NonZeroU16;
use pvault_core::biophysics::{
    AaComposition, KYTE_DOOLITTLE_TENTHS, MAX_TERMINAL_WINDOW_LEN, MIN_TERMINAL_WINDOW_LEN,
    Q74_ASP, Q74_C_TERM, Q74_N_TERM, TerminalMetricKind, TerminusKind, quantize_hydropathy_i8,
    residue_charge_ph74,
};
use pvault_core::packed::{packed_5bit_byte_len, unpack_3di_at, unpack_residue_at};
use pvault_core::search::syncmer::{
    SyncmerBucketId, extract_strict_open_syncmers_3di, extract_strict_open_syncmers_residues,
};
use pvault_core::simd::{
    MASK_60BIT_12LANES, SmallClassCodes, TeddyAnchorMasks, decode_8_residues_swar,
    decode_8_state3di_swar, find_teddy_pair_in_residues, packed_8x_5bit_all_below_26,
    packed_8x_5bit_has_lane_eq, packed_8x_5bit_has_pair_eq, packed_8x_5bit_lane_eq_mask,
    packed_8x_5bit_pair_eq_mask, packed_12x_5bit_has_lane_eq, packed_12x_5bit_has_pair_eq,
    packed_12x_5bit_lane_eq_mask, packed_12x_5bit_pair_eq_mask, unpack_packed_window_fixed64,
};
use pvault_core::types::{CentroidPos, Residue, State3Di};

/// Maximum number of top-level or inline alternation branches (`(A|B)`) supported in a single
/// [`PrositePattern`] (`INV-MOTIF-DIALECT-1`).
pub const MAX_MOTIF_BRANCHES: usize = 4;

/// Swiss-Prot / `UniProtKB` background amino acid frequencies in parts per `10_000` for
/// information-theoretic 2-position SIMD Teddy anchor selection (`INV-MOTIF-TEDDY-SIMD-3`).
const RESIDUE_BG_FREQ_PP10K: [u32; Residue::COUNT] = [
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

    #[inline]
    #[must_use]
    const fn merge(self, other: Self) -> Self {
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
struct ParsedMotifToken {
    allowed: [bool; Residue::COUNT],
    quantifier: MotifQuantifier,
}

/// Unidirectional 64-state Shift-Or (Baeza-Yates) automaton with two-stage two's-complement carry
/// propagation supporting arbitrary bounded `[0..=m]` and `[n..=m]` quantifiers.
#[derive(Clone, Debug, PartialEq, Eq)]
struct ShiftOrAutomaton {
    char_masks: [u64; Residue::COUNT],
    start_entry_mask: u64,
    opt_mask_0: u64,
    opt_entry_0: u64,
    opt_mask_1: u64,
    opt_entry_1: u64,
    min_len: usize,
    len: usize,
    accept_bit: u64,
}

impl ShiftOrAutomaton {
    fn from_tokens(tokens: &[ParsedMotifToken]) -> anyhow::Result<Self> {
        let mut char_masks = [!0u64; Residue::COUNT];
        let mut start_entry_mask = 1u64;
        let mut prefix_all_optional = true;
        let mut opt_mask_0 = 0u64;
        let mut opt_entry_0 = 0u64;
        let mut opt_mask_1 = 0u64;
        let mut opt_entry_1 = 0u64;
        let mut pos = 0usize;
        let mut min_len = 0usize;

        for token in tokens {
            let tok_min = token.quantifier.min_usize();
            let tok_max = token.quantifier.max_usize();
            if tok_max == 0 || tok_max < tok_min {
                anyhow::bail!("Invalid repetition range ({tok_min}, {tok_max}) in motif pattern");
            }
            if pos + tok_max > 64 {
                anyhow::bail!("Motif pattern exceeds 64-bit Shift-Or state capacity");
            }

            for r in 0..tok_max {
                let bit = 1u64 << (pos + r);
                for (aa_idx, &is_ok) in token.allowed.iter().enumerate() {
                    if is_ok {
                        char_masks[aa_idx] &= !bit;
                    }
                }
            }

            if prefix_all_optional {
                if tok_min == 0 {
                    for r in 0..tok_max {
                        if pos + r + 1 < 64 {
                            start_entry_mask |= 1u64 << (pos + r + 1);
                        }
                    }
                } else {
                    prefix_all_optional = false;
                }
            }

            let opt_start = pos + tok_min;
            if tok_max > tok_min && opt_start > 0 {
                let mut run_mask = 0u64;
                for bit_idx in opt_start..(pos + tok_max) {
                    run_mask |= 1u64 << bit_idx;
                }
                let entry_bit = 1u64 << opt_start;
                if (opt_mask_0 & (entry_bit >> 1)) == 0 {
                    opt_mask_0 |= run_mask;
                    opt_entry_0 |= entry_bit;
                } else {
                    opt_mask_1 |= run_mask;
                    opt_entry_1 |= entry_bit;
                }
            }

            pos += tok_max;
            min_len += tok_min;
        }

        if pos == 0 {
            anyhow::bail!("Motif pattern compiled to 0 positions");
        }
        if min_len == 0 {
            anyhow::bail!("Motif pattern must have at least 1 mandatory residue position");
        }

        Ok(Self {
            char_masks,
            start_entry_mask,
            opt_mask_0,
            opt_entry_0,
            opt_mask_1,
            opt_entry_1,
            min_len,
            len: pos,
            accept_bit: 1u64 << (pos - 1),
        })
    }

    #[inline]
    fn step_with_entry(&self, mut state: u64, sym_idx: usize, allow_new_start: bool) -> u64 {
        let shifted = if allow_new_start {
            (state << 1) & !self.start_entry_mask
        } else {
            (state << 1) | 1
        };
        state = shifted | self.char_masks[sym_idx];
        let opt0 = self.opt_mask_0;
        if opt0 != 0 {
            let opt1 = self.opt_mask_1;
            loop {
                let prev = state;
                let newly_entered = ((!state) << 1) & self.opt_entry_0;
                let can_skip = (opt0.wrapping_add(newly_entered) ^ opt0) & opt0;
                state &= !can_skip;
                if opt1 != 0 {
                    let newly_entered_1 = ((!state) << 1) & self.opt_entry_1;
                    let can_skip_1 = (opt1.wrapping_add(newly_entered_1) ^ opt1) & opt1;
                    state &= !can_skip_1;
                }
                if opt1 == 0 || state == prev {
                    break;
                }
            }
        }
        state
    }

    #[inline]
    fn step(&self, state: u64, res: Residue) -> u64 {
        self.step_with_entry(state, res.as_usize(), true)
    }

    /// Resolves the longest valid match start index in `seq` for a match ending at `end_idx`
    /// in a single $O(\text{max\_len})$ backward pass (`INV-MOTIF-BIDIR-SPAN-4`).
    #[inline]
    fn resolve_longest_start(&self, seq: &[Residue], end_idx: usize) -> usize {
        if self.min_len == self.len {
            return end_idx.saturating_add(1).saturating_sub(self.len);
        }
        let max_cand = self.len.min(end_idx + 1);
        let mut resolved_start = end_idx.saturating_add(1).saturating_sub(self.min_len);
        let mut rev_state = !0u64;
        for offset in 0..max_cand {
            let cur_idx = end_idx - offset;
            rev_state = self.step_with_entry(rev_state, seq[cur_idx].as_usize(), offset == 0);
            if (rev_state & self.accept_bit) == 0 {
                resolved_start = cur_idx;
            }
            if rev_state == !0u64 {
                break;
            }
        }
        resolved_start
    }
}

/// Single compiled branch of a [`PrositePattern`] with forward/reverse Shift-Or automata,
/// terminal anchor specification, and optional 2-position SIMD Teddy prefilter.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrositeBranch {
    fwd: ShiftOrAutomaton,
    rev: ShiftOrAutomaton,
    tokens: Vec<ParsedMotifToken>,
    anchors: TerminalAnchorSpec,
    teddy_anchor: Option<TeddyAnchorPair>,
    first_fixed_code: Option<u8>,
    first_small_class: Option<SmallClassCodes>,
    first_entry_mask32: u32,
    composition_bounds: MotifCompositionBounds,
    strict_syncmer_anchors: Vec<SyncmerBucketId>,
}

impl PrositeBranch {
    #[inline]
    #[must_use]
    pub const fn min_len(&self) -> usize {
        self.fwd.min_len
    }

    #[inline]
    #[must_use]
    pub fn strict_syncmer_anchors(&self) -> &[SyncmerBucketId] {
        &self.strict_syncmer_anchors
    }

    fn extract_branch_strict_syncmers(
        tokens: &[ParsedMotifToken],
        is_3di: bool,
    ) -> Vec<SyncmerBucketId> {
        let mut strict_syncmer_anchors: Vec<SyncmerBucketId> = Vec::new();
        let mut run_syncmers: Vec<SyncmerBucketId> = Vec::new();
        if is_3di {
            let mut cur_literal_run: Vec<State3Di> = Vec::new();
            for token in tokens {
                let tok_min = token.quantifier.min_usize();
                let tok_max = token.quantifier.max_usize();
                let (allowed_count, single_code) = count_allowed(&token.allowed);
                if allowed_count == 1
                    && tok_min == tok_max
                    && let Some(code) = single_code
                    && let Some(fixed_s) = State3Di::from_u8(code)
                    && fixed_s != State3Di::Unknown
                {
                    cur_literal_run.extend(core::iter::repeat_n(fixed_s, tok_max));
                } else {
                    if cur_literal_run.len() >= 7 {
                        extract_strict_open_syncmers_3di(&cur_literal_run, &mut run_syncmers);
                        strict_syncmer_anchors.extend_from_slice(&run_syncmers);
                    }
                    cur_literal_run.clear();
                }
            }
            if cur_literal_run.len() >= 7 {
                extract_strict_open_syncmers_3di(&cur_literal_run, &mut run_syncmers);
                strict_syncmer_anchors.extend_from_slice(&run_syncmers);
            }
        } else {
            let mut cur_literal_run: Vec<Residue> = Vec::new();
            for token in tokens {
                let tok_min = token.quantifier.min_usize();
                let tok_max = token.quantifier.max_usize();
                let (allowed_count, single_code) = count_allowed(&token.allowed);
                if allowed_count == 1
                    && tok_min == tok_max
                    && let Some(code) = single_code
                    && let Some(fixed_r) = Residue::from_u8(code)
                {
                    cur_literal_run.extend(core::iter::repeat_n(fixed_r, tok_max));
                } else {
                    if cur_literal_run.len() >= 7 {
                        extract_strict_open_syncmers_residues(&cur_literal_run, &mut run_syncmers);
                        strict_syncmer_anchors.extend_from_slice(&run_syncmers);
                    }
                    cur_literal_run.clear();
                }
            }
            if cur_literal_run.len() >= 7 {
                extract_strict_open_syncmers_residues(&cur_literal_run, &mut run_syncmers);
                strict_syncmer_anchors.extend_from_slice(&run_syncmers);
            }
        }
        strict_syncmer_anchors.sort_unstable();
        strict_syncmer_anchors.dedup();
        strict_syncmer_anchors
    }

    fn from_tokens(
        tokens: &[ParsedMotifToken],
        anchors: TerminalAnchorSpec,
        is_3di: bool,
    ) -> anyhow::Result<Self> {
        let fwd = ShiftOrAutomaton::from_tokens(tokens)?;
        let rev_tokens: Vec<ParsedMotifToken> = tokens.iter().rev().copied().collect();
        let rev = ShiftOrAutomaton::from_tokens(&rev_tokens)?;

        let mut first_fixed_code: Option<u8> = None;
        let mut first_small_class: Option<SmallClassCodes> = None;
        if let Some(token) = tokens.first()
            && token.quantifier.min_usize() >= 1
        {
            let (allowed_count, single_code) = count_allowed(&token.allowed);
            if allowed_count == 1 {
                first_fixed_code = single_code;
            } else if allowed_count <= 4 {
                first_small_class = SmallClassCodes::from_allowed(&token.allowed);
            }
        }
        let strict_syncmer_anchors = Self::extract_branch_strict_syncmers(tokens, is_3di);

        let composition_bounds = if is_3di {
            MotifCompositionBounds {
                min_len: u16::try_from(fwd.min_len).unwrap_or(u16::MAX),
                ..MotifCompositionBounds::default()
            }
        } else {
            compute_branch_composition_bounds(tokens, anchors, fwd.min_len, fwd.len)
        };

        let mut first_entry_mask32 = 0u32;
        for r in 0..Residue::COUNT {
            if (fwd.char_masks[r] & fwd.start_entry_mask) != fwd.start_entry_mask {
                first_entry_mask32 |= 1u32 << r;
            }
        }

        let teddy_anchor = if anchors == TerminalAnchorSpec::Unanchored {
            select_teddy_anchor_pair(tokens, fwd.min_len, fwd.len)
        } else {
            None
        };

        Ok(Self {
            fwd,
            rev,
            tokens: tokens.to_vec(),
            anchors,
            teddy_anchor,
            first_fixed_code,
            first_small_class,
            first_entry_mask32,
            composition_bounds,
            strict_syncmer_anchors,
        })
    }

    #[inline]
    fn find_first_unanchored_shift_or(&self, seq: &[Residue]) -> Option<usize> {
        if seq.len() < self.fwd.min_len {
            return None;
        }
        let mut state = !0u64;
        for (i, &res) in seq.iter().enumerate() {
            state = self.fwd.step(state, res);
            if (state & self.fwd.accept_bit) == 0 {
                return Some(i);
            }
        }
        None
    }

    #[inline]
    fn find_first(&self, seq: &[Residue]) -> Option<usize> {
        if seq.len() < self.fwd.min_len {
            return None;
        }
        match self.anchors {
            TerminalAnchorSpec::NTerminal => {
                let win_len = seq.len().min(self.fwd.len);
                let mut state = !0u64;
                for (idx, &res) in seq[..win_len].iter().enumerate() {
                    state = self.fwd.step_with_entry(state, res.as_usize(), idx == 0);
                    if (state & self.fwd.accept_bit) == 0 {
                        return Some(idx);
                    }
                    if state == !0u64 {
                        return None;
                    }
                }
                None
            }
            TerminalAnchorSpec::CTerminal => {
                let max_len = seq.len().min(self.rev.len);
                let last_idx = seq.len() - 1;
                let mut rev_state = !0u64;
                for offset in 0..max_len {
                    let cur_idx = last_idx - offset;
                    rev_state =
                        self.rev
                            .step_with_entry(rev_state, seq[cur_idx].as_usize(), offset == 0);
                    if (rev_state & self.rev.accept_bit) == 0 {
                        return Some(last_idx);
                    }
                    if rev_state == !0u64 {
                        return None;
                    }
                }
                None
            }
            TerminalAnchorSpec::BothTermini => {
                if seq.len() > self.fwd.len {
                    return None;
                }
                let mut state = !0u64;
                for (idx, &res) in seq.iter().enumerate() {
                    state = self.fwd.step_with_entry(state, res.as_usize(), idx == 0);
                    if state == !0u64 {
                        return None;
                    }
                }
                ((state & self.fwd.accept_bit) == 0).then_some(seq.len() - 1)
            }
            TerminalAnchorSpec::Unanchored => {
                if let Some(anchor) = &self.teddy_anchor {
                    let min_pre = usize::from(anchor.lead_min_prefix);
                    let max_pre = usize::from(anchor.lead_max_prefix);
                    let min_suf = usize::from(anchor.trail_min_suffix);
                    let max_suf = usize::from(anchor.trail_max_suffix);
                    let delta = usize::from(anchor.masks.delta);
                    let search_end = seq.len().saturating_sub(min_suf);
                    let mut cur = min_pre;
                    while cur + delta < search_end {
                        let rel =
                            find_teddy_pair_in_residues(&seq[cur..search_end], &anchor.masks)?;
                        let p = cur + rel;
                        if anchor.exact_pair_only {
                            return Some(p + delta);
                        }
                        let win_start = p.saturating_sub(max_pre);
                        let win_end = (p + delta + 1 + max_suf).min(seq.len());
                        if let Some(rel_end) =
                            self.find_first_unanchored_shift_or(&seq[win_start..win_end])
                        {
                            return Some(win_start + rel_end);
                        }
                        cur = p + 1;
                    }
                    None
                } else {
                    self.find_first_unanchored_shift_or(seq)
                }
            }
        }
    }

    fn append_spans(&self, seq: &[Residue], spans: &mut Vec<MotifSpan>) {
        if seq.len() < self.fwd.min_len {
            return;
        }
        match self.anchors {
            TerminalAnchorSpec::NTerminal => {
                let win_len = seq.len().min(self.fwd.len);
                let mut state = !0u64;
                for (end_idx, &res) in seq[..win_len].iter().enumerate() {
                    state = self
                        .fwd
                        .step_with_entry(state, res.as_usize(), end_idx == 0);
                    if (state & self.fwd.accept_bit) == 0 {
                        push_span_1based(spans, 0, end_idx);
                    }
                    if state == !0u64 {
                        break;
                    }
                }
            }
            TerminalAnchorSpec::CTerminal => {
                let max_len = seq.len().min(self.rev.len);
                let last_idx = seq.len() - 1;
                let mut rev_state = !0u64;
                let mut best_start: Option<usize> = None;
                for offset in 0..max_len {
                    let cur_idx = last_idx - offset;
                    rev_state =
                        self.rev
                            .step_with_entry(rev_state, seq[cur_idx].as_usize(), offset == 0);
                    if (rev_state & self.rev.accept_bit) == 0 {
                        best_start = Some(cur_idx);
                    }
                    if rev_state == !0u64 {
                        break;
                    }
                }
                if let Some(start_idx) = best_start {
                    push_span_1based(spans, start_idx, last_idx);
                }
            }
            TerminalAnchorSpec::BothTermini => {
                if seq.len() > self.fwd.len {
                    return;
                }
                let mut state = !0u64;
                for (idx, &res) in seq.iter().enumerate() {
                    state = self.fwd.step_with_entry(state, res.as_usize(), idx == 0);
                    if state == !0u64 {
                        return;
                    }
                }
                if (state & self.fwd.accept_bit) == 0 {
                    push_span_1based(spans, 0, seq.len() - 1);
                }
            }
            TerminalAnchorSpec::Unanchored => self.append_unanchored_spans(seq, spans),
        }
    }

    fn append_unanchored_spans(&self, seq: &[Residue], spans: &mut Vec<MotifSpan>) {
        if let Some(anchor) = &self.teddy_anchor {
            let min_pre = usize::from(anchor.lead_min_prefix);
            let max_pre = usize::from(anchor.lead_max_prefix);
            let min_suf = usize::from(anchor.trail_min_suffix);
            let max_suf = usize::from(anchor.trail_max_suffix);
            let delta = usize::from(anchor.masks.delta);
            let search_end = seq.len().saturating_sub(min_suf);
            let mut cur = min_pre;
            let mut scanned_until = 0usize;
            while cur + delta < search_end {
                let Some(rel) = find_teddy_pair_in_residues(&seq[cur..search_end], &anchor.masks)
                else {
                    break;
                };
                let p = cur + rel;
                if anchor.exact_pair_only {
                    push_span_1based(spans, p, p + delta);
                    cur = p + 1;
                    continue;
                }
                let win_start = p.saturating_sub(max_pre);
                let win_end = (p + delta + 1 + max_suf).min(seq.len());
                if win_end > scanned_until {
                    let mut state = !0u64;
                    for (rel_idx, &res) in seq[win_start..win_end].iter().enumerate() {
                        let end_idx = win_start + rel_idx;
                        state = self.fwd.step(state, res);
                        if end_idx >= scanned_until && (state & self.fwd.accept_bit) == 0 {
                            let start_idx = self.rev.resolve_longest_start(seq, end_idx);
                            push_span_1based(spans, start_idx, end_idx);
                        }
                    }
                    scanned_until = win_end;
                }
                cur = p + 1;
            }
        } else {
            let mut state = !0u64;
            for (end_idx, &res) in seq.iter().enumerate() {
                state = self.fwd.step(state, res);
                if (state & self.fwd.accept_bit) == 0 {
                    let start_idx = self.rev.resolve_longest_start(seq, end_idx);
                    push_span_1based(spans, start_idx, end_idx);
                }
            }
        }
    }

    #[inline]
    fn is_match_packed_subwindow(&self, packed: &[u8], start_off: usize, len_usize: usize) -> bool {
        let slice_len = len_usize.saturating_sub(start_off);
        if slice_len < self.fwd.min_len || packed.len() < packed_5bit_byte_len(len_usize) {
            return false;
        }
        match self.anchors {
            TerminalAnchorSpec::NTerminal => {
                let win_len = slice_len.min(self.fwd.len);
                let mut buf = [Residue::A; 64];
                if !unpack_packed_window(packed, start_off, win_len, &mut buf) {
                    return false;
                }
                self.find_first(&buf[..win_len]).is_some()
            }
            TerminalAnchorSpec::CTerminal => {
                let win_len = slice_len.min(self.rev.len);
                let win_start = len_usize - win_len;
                let mut buf = [Residue::A; 64];
                if !unpack_packed_window(packed, win_start, win_len, &mut buf) {
                    return false;
                }
                self.find_first(&buf[..win_len]).is_some()
            }
            TerminalAnchorSpec::BothTermini => {
                if slice_len > self.fwd.len {
                    return false;
                }
                let mut buf = [Residue::A; 64];
                if !unpack_packed_window(packed, start_off, slice_len, &mut buf) {
                    return false;
                }
                self.find_first(&buf[..slice_len]).is_some()
            }
            TerminalAnchorSpec::Unanchored => {
                if let Some(anchor) = &self.teddy_anchor {
                    let target = PackedAnchorTarget {
                        packed,
                        start_off,
                        len_usize,
                        anchor,
                    };
                    if anchor.masks.delta > 0
                        && let (Some(l_code), Some(t_code)) = (
                            anchor.masks.lead_single_code,
                            anchor.masks.trail_single_code,
                        )
                    {
                        return self.is_match_packed_dual_anchor(target, l_code, t_code);
                    }
                    if anchor.masks.lead_single_code.is_some()
                        || anchor.masks.trail_single_code.is_some()
                    {
                        return self.is_match_packed_single_anchor(target);
                    }
                    if anchor.masks.delta > 0
                        && let (Some(l_class), Some(t_class)) = (
                            anchor.masks.lead_small_class,
                            anchor.masks.trail_small_class,
                        )
                    {
                        return self.is_match_packed_dual_class_anchor(target, l_class, t_class);
                    }
                    if anchor.masks.lead_small_class.is_some()
                        || anchor.masks.trail_small_class.is_some()
                    {
                        return self.is_match_packed_small_class_anchor(target);
                    }
                }
                self.is_match_packed_swar(packed, start_off, len_usize)
            }
        }
    }

    #[inline]
    fn is_match_packed_small_class_anchor(&self, target: PackedAnchorTarget<'_>) -> bool {
        let PackedAnchorTarget {
            packed,
            start_off,
            len_usize,
            anchor,
        } = target;
        let (scan_lead, scan_class, partner_mask32) = match (
            anchor.masks.lead_small_class,
            anchor.masks.trail_small_class,
        ) {
            (Some(l_c), Some(t_c)) if t_c.len < l_c.len => (false, t_c, anchor.masks.lead_mask32),
            (Some(l_c), _) => (true, l_c, anchor.masks.trail_mask32),
            (None, Some(t_c)) => (false, t_c, anchor.masks.lead_mask32),
            (None, None) => return self.is_match_packed_swar(packed, start_off, len_usize),
        };

        let mut idx = 0usize;
        let mut byte_idx = 0usize;
        while idx + 24 <= len_usize && byte_idx + 15 <= packed.len() {
            let w0 = read_u64_le_at(packed, byte_idx) & MASK_60BIT_12LANES;
            let w1 = (read_u64_le_at(packed, byte_idx + 7) >> 4) & MASK_60BIT_12LANES;
            let m0 = scan_class.lane12_eq_mask(w0);
            if m0 != 0
                && self.verify_single_anchor_lane_mask(target, m0, idx, scan_lead, partner_mask32)
            {
                return true;
            }
            let m1 = scan_class.lane12_eq_mask(w1);
            if m1 != 0
                && self.verify_single_anchor_lane_mask(
                    target,
                    m1,
                    idx + 12,
                    scan_lead,
                    partner_mask32,
                )
            {
                return true;
            }
            idx += 24;
            byte_idx += 15;
        }

        while idx + 8 <= len_usize && byte_idx + 5 <= packed.len() {
            let b = &packed[byte_idx..byte_idx + 5];
            let w = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], 0, 0, 0]);
            let m = scan_class.lane8_eq_mask(w);
            if m != 0
                && self.verify_single_anchor_lane_mask(target, m, idx, scan_lead, partner_mask32)
            {
                return true;
            }
            idx += 8;
            byte_idx += 5;
        }

        if idx < len_usize {
            let w_tail = load_partial_5bit_word(&packed[byte_idx..], len_usize - idx);
            let m_tail = scan_class.lane8_eq_mask(w_tail);
            if m_tail != 0
                && self.verify_single_anchor_lane_mask(
                    target,
                    m_tail,
                    idx,
                    scan_lead,
                    partner_mask32,
                )
            {
                return true;
            }
        }
        false
    }

    #[inline]
    fn is_match_packed_dual_class_anchor(
        &self,
        target: PackedAnchorTarget<'_>,
        l_class: SmallClassCodes,
        t_class: SmallClassCodes,
    ) -> bool {
        let PackedAnchorTarget {
            packed,
            len_usize,
            anchor,
            ..
        } = target;
        let delta = usize::from(anchor.masks.delta);
        let delta_byte = (delta * 5) >> 3;
        let delta_bit = (delta * 5) & 7;
        let min_suf = usize::from(anchor.trail_min_suffix);
        let tail_limit = len_usize.saturating_sub(delta + min_suf);

        let mut idx = 0usize;
        let mut byte_idx = 0usize;

        while idx + 24 + delta <= len_usize && byte_idx + delta_byte + 16 <= packed.len() {
            let lead128 = read_u128_le_at(packed, byte_idx);
            let trail128 = read_u128_le_at(packed, byte_idx + delta_byte) >> delta_bit;
            #[expect(
                clippy::cast_possible_truncation,
                reason = "Explicitly extracting low 60 bits of u128 into u64 via MASK_60BIT_12LANES"
            )]
            let (w_lead0, w_lead1, w_trail0, w_trail1) = (
                (lead128 as u64) & MASK_60BIT_12LANES,
                ((lead128 >> 60) as u64) & MASK_60BIT_12LANES,
                (trail128 as u64) & MASK_60BIT_12LANES,
                ((trail128 >> 60) as u64) & MASK_60BIT_12LANES,
            );
            let pair_mask0 = l_class.lane12_eq_mask(w_lead0) & t_class.lane12_eq_mask(w_trail0);
            if pair_mask0 != 0
                && self.verify_dual_anchor_swar_word(target, pair_mask0, idx, tail_limit)
            {
                return true;
            }
            let pair_mask1 = l_class.lane12_eq_mask(w_lead1) & t_class.lane12_eq_mask(w_trail1);
            if pair_mask1 != 0
                && self.verify_dual_anchor_swar_word(target, pair_mask1, idx + 12, tail_limit)
            {
                return true;
            }
            idx += 24;
            byte_idx += 15;
        }

        while idx + 8 <= len_usize
            && idx + delta + 8 <= len_usize
            && byte_idx + delta_byte + 6 <= packed.len()
        {
            let lb = &packed[byte_idx..byte_idx + 5];
            let w_lead = u64::from_le_bytes([lb[0], lb[1], lb[2], lb[3], lb[4], 0, 0, 0]);
            let tb = &packed[byte_idx + delta_byte..byte_idx + delta_byte + 6];
            let w_trail = (u64::from_le_bytes([tb[0], tb[1], tb[2], tb[3], tb[4], tb[5], 0, 0])
                >> delta_bit)
                & 0x0000_00FF_FFFF_FFFF;

            let pair_mask = l_class.lane8_eq_mask(w_lead) & t_class.lane8_eq_mask(w_trail);
            if pair_mask != 0
                && self.verify_dual_anchor_swar_word(target, pair_mask, idx, tail_limit)
            {
                return true;
            }
            idx += 8;
            byte_idx += 5;
        }

        self.is_match_packed_dual_class_anchor_tail(target, l_class, idx, byte_idx, tail_limit)
    }

    #[inline]
    fn is_match_packed_dual_class_anchor_tail(
        &self,
        target: PackedAnchorTarget<'_>,
        l_class: SmallClassCodes,
        mut idx: usize,
        mut byte_idx: usize,
        tail_limit: usize,
    ) -> bool {
        let PackedAnchorTarget {
            packed,
            start_off,
            len_usize,
            anchor,
        } = target;
        let delta = usize::from(anchor.masks.delta);
        let min_lead = start_off + usize::from(anchor.lead_min_prefix);
        let trail_mask32 = anchor.masks.trail_mask32;
        while idx < tail_limit && byte_idx < packed.len() {
            let w = if idx + 8 <= len_usize && byte_idx + 5 <= packed.len() {
                let lb = &packed[byte_idx..byte_idx + 5];
                u64::from_le_bytes([lb[0], lb[1], lb[2], lb[3], lb[4], 0, 0, 0])
            } else {
                load_partial_5bit_word(&packed[byte_idx..], tail_limit - idx)
            };
            if l_class.has_lane8_eq(w) {
                let mut m = l_class.lane8_eq_mask(w);
                while m != 0 {
                    let lane = (m.trailing_zeros() as usize) / 5;
                    m &= m - 1;
                    let lead_pos = idx + lane;
                    if lead_pos >= min_lead && lead_pos < tail_limit {
                        #[expect(
                            clippy::cast_possible_truncation,
                            reason = "lead_pos + delta < len_usize <= u16::MAX fits in u16"
                        )]
                        let Some(r_trail) =
                            unpack_residue_at(packed, CentroidPos((lead_pos + delta) as u16))
                        else {
                            return false;
                        };
                        if (trail_mask32 & (1u32 << r_trail.as_u8())) != 0
                            && self.verify_packed_candidate_window(target, lead_pos)
                        {
                            return true;
                        }
                    }
                }
            }
            idx += 8;
            byte_idx += 5;
        }
        false
    }

    #[inline]
    fn is_match_packed_single_anchor(&self, target: PackedAnchorTarget<'_>) -> bool {
        let PackedAnchorTarget {
            packed,
            start_off,
            len_usize,
            anchor,
        } = target;
        if anchor.masks.delta > 0
            && let (Some(l_code), Some(t_code)) = (
                anchor.masks.lead_single_code,
                anchor.masks.trail_single_code,
            )
        {
            return self.is_match_packed_dual_anchor(target, l_code, t_code);
        }

        let (scan_lead, scan_code, partner_mask32) = match (
            anchor.masks.lead_single_code,
            anchor.masks.trail_single_code,
        ) {
            (Some(l_code), _) => (true, l_code, anchor.masks.trail_mask32),
            (None, Some(t_code)) => (false, t_code, anchor.masks.lead_mask32),
            (None, None) => return self.is_match_packed_swar(packed, start_off, len_usize),
        };

        let mut idx = 0usize;
        let mut byte_idx = 0usize;
        while idx + 24 <= len_usize && byte_idx + 15 <= packed.len() {
            let w0 = read_u64_le_at(packed, byte_idx) & MASK_60BIT_12LANES;
            let w1 = (read_u64_le_at(packed, byte_idx + 7) >> 4) & MASK_60BIT_12LANES;
            if packed_12x_5bit_has_lane_eq(w0, scan_code)
                && self.verify_single_anchor_lane_mask(
                    target,
                    packed_12x_5bit_lane_eq_mask(w0, scan_code),
                    idx,
                    scan_lead,
                    partner_mask32,
                )
            {
                return true;
            }
            if packed_12x_5bit_has_lane_eq(w1, scan_code)
                && self.verify_single_anchor_lane_mask(
                    target,
                    packed_12x_5bit_lane_eq_mask(w1, scan_code),
                    idx + 12,
                    scan_lead,
                    partner_mask32,
                )
            {
                return true;
            }
            idx += 24;
            byte_idx += 15;
        }

        while idx + 8 <= len_usize && byte_idx + 5 <= packed.len() {
            let b = &packed[byte_idx..byte_idx + 5];
            let w = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], 0, 0, 0]);
            if packed_8x_5bit_has_lane_eq(w, scan_code)
                && self.verify_single_anchor_lane_mask(
                    target,
                    packed_8x_5bit_lane_eq_mask(w, scan_code),
                    idx,
                    scan_lead,
                    partner_mask32,
                )
            {
                return true;
            }
            idx += 8;
            byte_idx += 5;
        }

        if idx < len_usize {
            let w_tail = load_partial_5bit_word(&packed[byte_idx..], len_usize - idx);
            if packed_8x_5bit_has_lane_eq(w_tail, scan_code)
                && self.verify_single_anchor_lane_mask(
                    target,
                    packed_8x_5bit_lane_eq_mask(w_tail, scan_code),
                    idx,
                    scan_lead,
                    partner_mask32,
                )
            {
                return true;
            }
        }
        false
    }

    #[inline]
    fn verify_single_anchor_lane_mask(
        &self,
        target: PackedAnchorTarget<'_>,
        mut m: u64,
        idx: usize,
        scan_lead: bool,
        partner_mask32: u32,
    ) -> bool {
        let PackedAnchorTarget {
            packed,
            start_off,
            len_usize,
            anchor,
        } = target;
        let delta = usize::from(anchor.masks.delta);
        let min_lead = start_off + usize::from(anchor.lead_min_prefix);
        let min_suf = usize::from(anchor.trail_min_suffix);
        while m != 0 {
            let lane = (m.trailing_zeros() as usize) / 5;
            m &= m - 1;
            let hit_pos = idx + lane;
            let Some(lead_pos) = (if scan_lead {
                Some(hit_pos)
            } else {
                hit_pos.checked_sub(delta)
            }) else {
                continue;
            };
            if lead_pos < min_lead || lead_pos + delta + min_suf >= len_usize {
                continue;
            }
            if delta == 0 {
                if self.verify_packed_candidate_window(target, lead_pos) {
                    return true;
                }
                continue;
            }
            let partner_pos = if scan_lead {
                lead_pos + delta
            } else {
                lead_pos
            };
            #[expect(
                clippy::cast_possible_truncation,
                reason = "partner_pos < len_usize <= u16::MAX fits in u16"
            )]
            let Some(partner_res) = unpack_residue_at(packed, CentroidPos(partner_pos as u16))
            else {
                return false;
            };
            if (partner_mask32 & (1u32 << partner_res.as_u8())) != 0
                && self.verify_packed_candidate_window(target, lead_pos)
            {
                return true;
            }
        }
        false
    }

    #[inline]
    fn is_match_packed_dual_anchor(
        &self,
        target: PackedAnchorTarget<'_>,
        l_code: u8,
        t_code: u8,
    ) -> bool {
        let PackedAnchorTarget {
            packed,
            len_usize,
            anchor,
            ..
        } = target;
        let delta = usize::from(anchor.masks.delta);
        let delta_byte = (delta * 5) >> 3;
        let delta_bit = (delta * 5) & 7;
        let min_suf = usize::from(anchor.trail_min_suffix);
        let tail_limit = len_usize.saturating_sub(delta + min_suf);

        let mut idx = 0usize;
        let mut byte_idx = 0usize;

        while idx + 24 + delta <= len_usize && byte_idx + delta_byte + 16 <= packed.len() {
            let lead128 = read_u128_le_at(packed, byte_idx);
            let trail128 = read_u128_le_at(packed, byte_idx + delta_byte) >> delta_bit;
            #[expect(
                clippy::cast_possible_truncation,
                reason = "Explicitly extracting low 60 bits of u128 into u64 via MASK_60BIT_12LANES"
            )]
            let (w_lead0, w_lead1, w_trail0, w_trail1) = (
                (lead128 as u64) & MASK_60BIT_12LANES,
                ((lead128 >> 60) as u64) & MASK_60BIT_12LANES,
                (trail128 as u64) & MASK_60BIT_12LANES,
                ((trail128 >> 60) as u64) & MASK_60BIT_12LANES,
            );
            if packed_12x_5bit_has_pair_eq(w_lead0, l_code, w_trail0, t_code)
                && self.verify_dual_anchor_swar_word(
                    target,
                    packed_12x_5bit_pair_eq_mask(w_lead0, l_code, w_trail0, t_code),
                    idx,
                    tail_limit,
                )
            {
                return true;
            }
            if packed_12x_5bit_has_pair_eq(w_lead1, l_code, w_trail1, t_code)
                && self.verify_dual_anchor_swar_word(
                    target,
                    packed_12x_5bit_pair_eq_mask(w_lead1, l_code, w_trail1, t_code),
                    idx + 12,
                    tail_limit,
                )
            {
                return true;
            }
            idx += 24;
            byte_idx += 15;
        }

        while idx + 8 <= len_usize
            && idx + delta + 8 <= len_usize
            && byte_idx + delta_byte + 6 <= packed.len()
        {
            let lb = &packed[byte_idx..byte_idx + 5];
            let w_lead = u64::from_le_bytes([lb[0], lb[1], lb[2], lb[3], lb[4], 0, 0, 0]);
            let tb = &packed[byte_idx + delta_byte..byte_idx + delta_byte + 6];
            let w_trail = (u64::from_le_bytes([tb[0], tb[1], tb[2], tb[3], tb[4], tb[5], 0, 0])
                >> delta_bit)
                & 0x0000_00FF_FFFF_FFFF;

            if packed_8x_5bit_has_pair_eq(w_lead, l_code, w_trail, t_code)
                && self.verify_dual_anchor_swar_word(
                    target,
                    packed_8x_5bit_pair_eq_mask(w_lead, l_code, w_trail, t_code),
                    idx,
                    tail_limit,
                )
            {
                return true;
            }
            idx += 8;
            byte_idx += 5;
        }

        self.is_match_packed_dual_anchor_tail(target, l_code, t_code, idx, byte_idx, tail_limit)
    }

    #[inline]
    fn verify_dual_anchor_swar_word(
        &self,
        target: PackedAnchorTarget<'_>,
        mut m: u64,
        idx: usize,
        tail_limit: usize,
    ) -> bool {
        let min_lead = target.start_off + usize::from(target.anchor.lead_min_prefix);
        while m != 0 {
            let lane = (m.trailing_zeros() as usize) / 5;
            m &= m - 1;
            let lead_pos = idx + lane;
            if lead_pos >= min_lead
                && lead_pos < tail_limit
                && self.verify_packed_candidate_window(target, lead_pos)
            {
                return true;
            }
        }
        false
    }

    #[inline]
    fn is_match_packed_dual_anchor_tail(
        &self,
        target: PackedAnchorTarget<'_>,
        l_code: u8,
        t_code: u8,
        mut idx: usize,
        mut byte_idx: usize,
        tail_limit: usize,
    ) -> bool {
        let PackedAnchorTarget {
            packed,
            start_off,
            len_usize,
            anchor,
        } = target;
        let delta = usize::from(anchor.masks.delta);
        let min_lead = start_off + usize::from(anchor.lead_min_prefix);
        while idx < tail_limit && byte_idx < packed.len() {
            let w = if idx + 8 <= len_usize && byte_idx + 5 <= packed.len() {
                let lb = &packed[byte_idx..byte_idx + 5];
                u64::from_le_bytes([lb[0], lb[1], lb[2], lb[3], lb[4], 0, 0, 0])
            } else {
                load_partial_5bit_word(&packed[byte_idx..], tail_limit - idx)
            };
            if packed_8x_5bit_has_lane_eq(w, l_code) {
                let mut m = packed_8x_5bit_lane_eq_mask(w, l_code);
                while m != 0 {
                    let lane = (m.trailing_zeros() as usize) / 5;
                    m &= m - 1;
                    let lead_pos = idx + lane;
                    if lead_pos >= min_lead && lead_pos < tail_limit {
                        #[expect(
                            clippy::cast_possible_truncation,
                            reason = "lead_pos + delta < len_usize <= u16::MAX fits in u16"
                        )]
                        let Some(r_trail) =
                            unpack_residue_at(packed, CentroidPos((lead_pos + delta) as u16))
                        else {
                            return false;
                        };
                        if r_trail.as_u8() == t_code
                            && self.verify_packed_candidate_window(target, lead_pos)
                        {
                            return true;
                        }
                    }
                }
            }
            idx += 8;
            byte_idx += 5;
        }
        false
    }

    #[inline]
    fn verify_packed_candidate_window(
        &self,
        target: PackedAnchorTarget<'_>,
        lead_pos: usize,
    ) -> bool {
        let PackedAnchorTarget {
            packed,
            start_off,
            len_usize,
            anchor,
        } = target;
        let delta = usize::from(anchor.masks.delta);
        let max_pre = usize::from(anchor.lead_max_prefix);
        let max_suf = usize::from(anchor.trail_max_suffix);
        let win_start = lead_pos.saturating_sub(max_pre).max(start_off);
        let win_end = (lead_pos + delta + 1 + max_suf).min(len_usize);
        let win_len = win_end - win_start;
        let mut buf = [Residue::A; 64];
        if !unpack_packed_window(packed, win_start, win_len, &mut buf) {
            return false;
        }
        if anchor.exact_pair_only {
            true
        } else {
            self.find_first_unanchored_shift_or(&buf[..win_len])
                .is_some()
        }
    }

    #[inline]
    fn can_skip_idle_swar_word(&self, w: u64) -> bool {
        if let Some(first_code) = self.first_fixed_code {
            !packed_8x_5bit_has_lane_eq(w, first_code) && packed_8x_5bit_all_below_26(w)
        } else if let Some(first_class) = self.first_small_class {
            !first_class.has_lane8_eq(w) && packed_8x_5bit_all_below_26(w)
        } else {
            false
        }
    }

    #[inline]
    fn is_match_packed_tail_scalar(
        &self,
        packed: &[u8],
        mut idx: usize,
        len_usize: usize,
        mut state: u64,
    ) -> bool {
        let accept = self.fwd.accept_bit;
        while idx < len_usize {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "idx < len_usize <= u16::MAX fits in u16"
            )]
            let Some(res) = unpack_residue_at(packed, CentroidPos(idx as u16)) else {
                return false;
            };
            state = self.fwd.step(state, res);
            if (state & accept) == 0 {
                return true;
            }
            idx += 1;
        }
        false
    }

    #[inline]
    fn is_match_packed_swar(&self, packed: &[u8], start_off: usize, len_usize: usize) -> bool {
        let mut state = !0u64;
        let accept = self.fwd.accept_bit;
        let mut idx = start_off;
        let mut byte_idx = 0usize;

        if start_off > 0 {
            let first_aligned = 8.min(len_usize);
            if self.is_match_packed_tail_scalar(packed, idx, first_aligned, state) {
                return true;
            }
            while idx < first_aligned {
                #[expect(clippy::cast_possible_truncation, reason = "idx < 8 fits in u16")]
                let Some(res) = unpack_residue_at(packed, CentroidPos(idx as u16)) else {
                    return false;
                };
                state = self.fwd.step(state, res);
                idx += 1;
            }
            byte_idx = 5;
        }

        if self.fwd.opt_mask_0 == 0 && self.fwd.start_entry_mask == 1 {
            while idx + 8 <= len_usize && byte_idx + 5 <= packed.len() {
                let b = &packed[byte_idx..byte_idx + 5];
                let w = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], 0, 0, 0]);
                if state == !0u64 && self.can_skip_idle_swar_word(w) {
                    idx += 8;
                    byte_idx += 5;
                    continue;
                }
                if let Some(block) = decode_8_residues_swar(w) {
                    let mut hit_acc = !0u64;
                    for res in block {
                        state = (state << 1) | self.fwd.char_masks[res.as_usize()];
                        hit_acc &= state;
                    }
                    if (hit_acc & accept) == 0 {
                        return true;
                    }
                    idx += 8;
                    byte_idx += 5;
                } else {
                    break;
                }
            }
        } else {
            let entry_mask32 = self.first_entry_mask32;
            while idx + 8 <= len_usize && byte_idx + 5 <= packed.len() {
                let b = &packed[byte_idx..byte_idx + 5];
                let w = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], 0, 0, 0]);
                if state == !0u64 && self.can_skip_idle_swar_word(w) {
                    idx += 8;
                    byte_idx += 5;
                    continue;
                }
                if let Some(block) = decode_8_residues_swar(w) {
                    let mut hit_acc = !0u64;
                    for res in block {
                        if state == !0u64 && (entry_mask32 & (1u32 << res.as_u8())) == 0 {
                            continue;
                        }
                        state = self.fwd.step(state, res);
                        hit_acc &= state;
                    }
                    if (hit_acc & accept) == 0 {
                        return true;
                    }
                    idx += 8;
                    byte_idx += 5;
                } else {
                    break;
                }
            }
        }
        self.is_match_packed_tail_scalar(packed, idx, len_usize, state)
    }
}

/// Compiled bit-parallel Shift-Or (Baeza-Yates) and SIMD Teddy pattern matcher supporting both
/// PROSITE (`C-x(2,4)-C`) and ELM/SLiM (`[RK].[^P][ST]P`, `^M.{0,1}[ST]`, `KDEL$`) motifs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrositePattern {
    branches: Vec<PrositeBranch>,
    dialect: MotifSyntaxDialect,
    anchors: TerminalAnchorSpec,
    min_len: usize,
    max_len: usize,
    composition_bounds: MotifCompositionBounds,
    strict_syncmer_anchors: Vec<SyncmerBucketId>,
}

impl PrositePattern {
    /// Compiles a PROSITE or ELM (`SLiM`) motif string into a [`PrositePattern`].
    pub fn compile(pattern: &str) -> anyhow::Result<Self> {
        let trimmed = pattern.trim();
        if trimmed.is_empty() {
            anyhow::bail!("Empty motif pattern");
        }
        let dialect = detect_motif_dialect(trimmed);
        let branch_strings = expand_motif_alternations(trimmed)?;
        if branch_strings.is_empty() {
            anyhow::bail!("Motif pattern compiled to 0 branches");
        }
        if branch_strings.len() > MAX_MOTIF_BRANCHES {
            anyhow::bail!(
                "Motif pattern expands to {} branches (maximum supported is {MAX_MOTIF_BRANCHES})",
                branch_strings.len()
            );
        }

        let mut branches = Vec::with_capacity(branch_strings.len());
        for b_str in &branch_strings {
            let (tokens, b_anchors) = parse_sequence_branch_tokens(b_str)?;
            branches.push(PrositeBranch::from_tokens(&tokens, b_anchors, false)?);
        }

        let mut min_len = usize::MAX;
        let mut max_len = 0usize;
        let mut anchors = branches[0].anchors;
        let mut composition_bounds = branches[0].composition_bounds;
        let mut strict_syncmer_anchors = branches[0].strict_syncmer_anchors.clone();

        for b in &branches {
            min_len = min_len.min(b.fwd.min_len);
            max_len = max_len.max(b.fwd.len);
            if b.anchors != anchors {
                anchors = anchors.merge(b.anchors);
            }
            composition_bounds = composition_bounds.min_with(b.composition_bounds);
            strict_syncmer_anchors.retain(|id| b.strict_syncmer_anchors.binary_search(id).is_ok());
        }

        Ok(Self {
            branches,
            dialect,
            anchors,
            min_len,
            max_len,
            composition_bounds,
            strict_syncmer_anchors,
        })
    }

    /// Compiles a 3Di structural motif pattern over the 20-state `State3Di` alphabet (`A..=T` plus `x`/`X` wildcard,
    /// `[...]` inclusion brackets, `{...}` exclusion braces, and `(n)` / `(n,m)` bounded quantifiers)
    /// into a bit-parallel Shift-Or `PrositePattern`.
    pub fn compile_3di(pattern: &str) -> anyhow::Result<Self> {
        let trimmed = pattern.trim().trim_matches('-');
        if trimmed.is_empty() {
            anyhow::bail!("Empty 3Di motif pattern");
        }

        let mut tokens = Vec::new();
        for token in trimmed.split('-') {
            if token.is_empty() {
                continue;
            }
            let (base, quantifier) = parse_token_repetition(token)?;
            if quantifier.min_rep == 0 {
                anyhow::bail!(
                    "Invalid repetition range ({}, {}) in 3Di token '{token}'",
                    quantifier.min_rep,
                    quantifier.max_rep
                );
            }
            let allowed_3di = parse_3di_class(base)?;
            let mut allowed = [false; Residue::COUNT];
            allowed[..State3Di::COUNT].copy_from_slice(&allowed_3di);
            tokens.push(ParsedMotifToken {
                allowed,
                quantifier,
            });
        }
        let branch = PrositeBranch::from_tokens(&tokens, TerminalAnchorSpec::Unanchored, true)?;
        let min_len = branch.fwd.min_len;
        let max_len = branch.fwd.len;
        let composition_bounds = branch.composition_bounds;
        let strict_syncmer_anchors = branch.strict_syncmer_anchors.clone();

        Ok(Self {
            branches: vec![branch],
            dialect: MotifSyntaxDialect::Structural3Di,
            anchors: TerminalAnchorSpec::Unanchored,
            min_len,
            max_len,
            composition_bounds,
            strict_syncmer_anchors,
        })
    }

    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.max_len
    }

    #[inline]
    #[must_use]
    pub const fn min_len(&self) -> usize {
        self.min_len
    }

    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.max_len == 0
    }

    #[inline]
    #[must_use]
    pub const fn dialect(&self) -> MotifSyntaxDialect {
        self.dialect
    }

    #[inline]
    #[must_use]
    pub const fn anchors(&self) -> TerminalAnchorSpec {
        self.anchors
    }

    #[inline]
    #[must_use]
    pub fn branches(&self) -> &[PrositeBranch] {
        &self.branches
    }

    /// Returns the compile-time [`MotifCompositionBounds`] for this pattern.
    #[inline]
    #[must_use]
    pub const fn composition_bounds(&self) -> &MotifCompositionBounds {
        &self.composition_bounds
    }

    /// Returns the sorted, deduplicated strictly context-free (`t = 2`) Open Syncmer buckets
    /// extracted from fixed literal runs of length `>= 7` mandatory across all branches.
    #[inline]
    #[must_use]
    pub fn strict_syncmer_anchors(&self) -> &[SyncmerBucketId] {
        &self.strict_syncmer_anchors
    }

    /// Synthesizes sound (`0` false-negative) N- or C-terminal biophysical lower-bound predicates
    /// (`n_term_gravy(W)`, `n_term_charge(W)`, `c_term_gravy(W)`, `c_term_charge(W)`) implied by
    /// an N-anchored (`<...` / `^...`) or C-anchored (`...>` / `...$`) amino acid motif at its
    /// natural clamped window length $W = \text{max\_len.clamp}(8, 64)$ (`INV-TERMINAL-SOA-SOUNDNESS`).
    #[must_use]
    pub fn synthesized_terminal_predicates(&self) -> Vec<TerminalWindowPredicate> {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "clamped to [MIN_TERMINAL_WINDOW_LEN, MAX_TERMINAL_WINDOW_LEN] (8..=64) which fits in u8"
        )]
        let w = self.max_len.clamp(
            usize::from(MIN_TERMINAL_WINDOW_LEN),
            usize::from(MAX_TERMINAL_WINDOW_LEN),
        ) as u8;
        self.synthesized_terminal_predicates_for_window(w)
    }

    /// Synthesizes sound (`0` false-negative) N- or C-terminal biophysical lower-bound predicates
    /// for a specific `window_len` (`8..=64`) implied by this anchored motif (`INV-TERMINAL-SOA-SOUNDNESS`).
    #[must_use]
    pub fn synthesized_terminal_predicates_for_window(
        &self,
        window_len: u8,
    ) -> Vec<TerminalWindowPredicate> {
        if self.dialect == MotifSyntaxDialect::Structural3Di
            || !self.anchors.is_anchored()
            || self.branches.is_empty()
            || !(MIN_TERMINAL_WINDOW_LEN..=MAX_TERMINAL_WINDOW_LEN).contains(&window_len)
        {
            return Vec::new();
        }
        let mut out = Vec::new();
        for terminus in [TerminusKind::NTerm, TerminusKind::CTerm] {
            let mut min_gravy = f32::INFINITY;
            let mut min_charge = f32::INFINITY;
            let mut all_anchored = true;
            for b in &self.branches {
                if let Some((bg, bc)) = branch_terminal_lower_bounds(b, terminus, window_len) {
                    min_gravy = min_gravy.min(bg);
                    min_charge = min_charge.min(bc);
                } else {
                    all_anchored = false;
                    break;
                }
            }
            if !all_anchored {
                continue;
            }
            if min_gravy.is_finite() && min_gravy > -4.45 {
                out.push(TerminalWindowPredicate {
                    terminus,
                    metric: TerminalMetricKind::Gravy,
                    window_len,
                    bounds: NumericPredicate::Compare {
                        op: CompOp::Ge,
                        val: min_gravy - 1e-4,
                    },
                });
            }
            let trivial_charge_floor = -(f32::from(window_len)) + 0.05;
            if min_charge.is_finite() && min_charge > trivial_charge_floor {
                out.push(TerminalWindowPredicate {
                    terminus,
                    metric: TerminalMetricKind::NetChargePh74,
                    window_len,
                    bounds: NumericPredicate::Compare {
                        op: CompOp::Ge,
                        val: min_charge - 1e-4,
                    },
                });
            }
        }
        out
    }

    /// Scans an unpacked `&[Residue]` slice, returning the 0-based ending position of the first match.
    #[inline]
    #[must_use]
    pub fn find_first(&self, seq: &[Residue]) -> Option<usize> {
        if seq.len() < self.min_len {
            return None;
        }
        if self.branches.len() == 1 {
            return self.branches[0].find_first(seq);
        }
        self.branches.iter().filter_map(|b| b.find_first(seq)).min()
    }

    /// Returns the first 0-based half-open match interval `Some((start_0based, end_exclusive))`
    /// on `seq` when the pattern is unanchored (`TerminalAnchorSpec::Unanchored`), without heap allocation.
    #[inline]
    #[must_use]
    pub fn find_first_unanchored_span_0based(&self, seq: &[Residue]) -> Option<(usize, usize)> {
        if self.anchors.is_anchored() || seq.len() < self.min_len {
            return None;
        }
        for b in &self.branches {
            if !b.anchors.is_anchored()
                && let Some(end_idx) = b.find_first(seq)
            {
                let start_idx = b.rev.resolve_longest_start(seq, end_idx);
                return Some((start_idx, end_idx + 1));
            }
        }
        None
    }

    /// Scans an unpacked `&[Residue]` slice and returns all 1-based inclusive [`MotifSpan`]
    /// intervals matching the compiled PROSITE or ELM pattern.
    #[must_use]
    pub fn find_all_spans(&self, seq: &[Residue]) -> Vec<MotifSpan> {
        let mut spans = Vec::new();
        if seq.len() < self.min_len {
            return spans;
        }
        for branch in &self.branches {
            branch.append_spans(seq, &mut spans);
        }
        if self.branches.len() > 1 && spans.len() > 1 {
            spans.sort_unstable_by_key(|s| (s.end_pos, s.start_pos));
            spans.dedup_by_key(|s| s.end_pos);
        }
        spans
    }

    /// Returns `true` if `seq` matches the compiled PROSITE or ELM motif.
    #[inline]
    #[must_use]
    pub fn is_match(&self, seq: &[Residue]) -> bool {
        if seq.len() < self.min_len {
            return false;
        }
        self.branches.iter().any(|b| b.find_first(seq).is_some())
    }

    /// Scans a 5-bit packed centroid buffer directly without allocating a `Vec<Residue>`.
    #[inline]
    #[must_use]
    pub fn is_match_packed(&self, packed: &[u8], len: u16) -> bool {
        self.is_match_packed_subwindow(packed, 0, len)
    }

    /// Scans a 0-based sub-window `[start_0based .. start_0based + slice_len)` inside a 5-bit
    /// packed residue buffer directly via 5-byte (`8`-residue) block alignment without unpacking
    /// the slice into a heap or scratch `Vec<Residue>`.
    #[inline]
    #[must_use]
    pub fn is_match_packed_subwindow(
        &self,
        packed: &[u8],
        start_0based: u16,
        slice_len: u16,
    ) -> bool {
        let len_usize = usize::from(slice_len);
        if len_usize < self.min_len {
            return false;
        }
        let start_usize = usize::from(start_0based);
        let Some(end_usize) = start_usize.checked_add(len_usize) else {
            return false;
        };
        if end_usize > usize::from(u16::MAX) || packed.len() < packed_5bit_byte_len(end_usize) {
            return false;
        }
        let block_start = start_usize & !7;
        let byte_start = (block_start >> 3) * 5;
        let rem = start_usize & 7;
        let aligned_packed = &packed[byte_start..];
        let aligned_end = rem + len_usize;
        self.branches
            .iter()
            .any(|b| b.is_match_packed_subwindow(aligned_packed, rem, aligned_end))
    }

    /// Returns `true` if unpacked `states` matches the compiled 3Di structural motif anywhere.
    #[inline]
    #[must_use]
    pub fn is_match_3di(&self, states: &[State3Di]) -> bool {
        if states.len() < self.min_len {
            return false;
        }
        let Some(branch) = self.branches.first() else {
            return false;
        };
        let mut state = !0u64;
        for &st in states {
            state = branch.fwd.step_with_entry(state, st.as_usize(), true);
            if (state & branch.fwd.accept_bit) == 0 {
                return true;
            }
        }
        false
    }

    /// Scans a 5-bit packed `State3Di` buffer directly without allocating a `Vec<State3Di>`.
    #[inline]
    #[must_use]
    pub fn is_match_packed_3di(&self, packed: &[u8], len: usize) -> bool {
        if len < self.min_len {
            return false;
        }
        let Some(branch) = self.branches.first() else {
            return false;
        };
        let mut state = !0u64;
        let accept = branch.fwd.accept_bit;
        let mut idx = 0usize;
        let mut byte_idx = 0usize;

        if branch.fwd.opt_mask_0 == 0 {
            while idx + 8 <= len && byte_idx + 5 <= packed.len() {
                let b = &packed[byte_idx..byte_idx + 5];
                let w = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], 0, 0, 0]);
                if state == !0u64
                    && let Some(first_code) = branch.first_fixed_code
                    && !packed_8x_5bit_has_lane_eq(w, first_code)
                    && decode_8_state3di_swar(w).is_some()
                {
                    idx += 8;
                    byte_idx += 5;
                    continue;
                }
                if let Some(block) = decode_8_state3di_swar(w) {
                    let mut hit_acc = !0u64;
                    for st in block {
                        state = (state << 1) | branch.fwd.char_masks[st.as_usize()];
                        hit_acc &= state;
                    }
                    if (hit_acc & accept) == 0 {
                        return true;
                    }
                    idx += 8;
                    byte_idx += 5;
                } else {
                    break;
                }
            }
            while idx < len {
                let Ok(pos) = u16::try_from(idx) else {
                    return false;
                };
                let Some(st) = unpack_3di_at(packed, CentroidPos(pos)) else {
                    return false;
                };
                state = (state << 1) | branch.fwd.char_masks[st.as_usize()];
                if (state & accept) == 0 {
                    return true;
                }
                idx += 1;
            }
        } else {
            while idx + 8 <= len && byte_idx + 5 <= packed.len() {
                let b = &packed[byte_idx..byte_idx + 5];
                let w = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], 0, 0, 0]);
                if state == !0u64
                    && let Some(first_code) = branch.first_fixed_code
                    && !packed_8x_5bit_has_lane_eq(w, first_code)
                    && decode_8_state3di_swar(w).is_some()
                {
                    idx += 8;
                    byte_idx += 5;
                    continue;
                }
                if let Some(block) = decode_8_state3di_swar(w) {
                    let mut hit_acc = !0u64;
                    for st in block {
                        state = branch.fwd.step_with_entry(state, st.as_usize(), true);
                        hit_acc &= state;
                    }
                    if (hit_acc & accept) == 0 {
                        return true;
                    }
                    idx += 8;
                    byte_idx += 5;
                } else {
                    break;
                }
            }
            while idx < len {
                let Ok(pos) = u16::try_from(idx) else {
                    return false;
                };
                let Some(st) = unpack_3di_at(packed, CentroidPos(pos)) else {
                    return false;
                };
                state = branch.fwd.step_with_entry(state, st.as_usize(), true);
                if (state & accept) == 0 {
                    return true;
                }
                idx += 1;
            }
        }
        false
    }
}

#[inline]
fn push_span_1based(spans: &mut Vec<MotifSpan>, start_idx: usize, end_idx: usize) {
    if let (Some(start_pos), Some(end_pos)) = (
        u16::try_from(start_idx.saturating_add(1))
            .ok()
            .and_then(NonZeroU16::new),
        u16::try_from(end_idx.saturating_add(1))
            .ok()
            .and_then(NonZeroU16::new),
    ) {
        spans.push(MotifSpan { start_pos, end_pos });
    }
}

#[derive(Copy, Clone)]
struct PackedAnchorTarget<'a> {
    packed: &'a [u8],
    start_off: usize,
    len_usize: usize,
    anchor: &'a TeddyAnchorPair,
}

#[inline]
fn read_u64_le_at(bytes: &[u8], offset: usize) -> u64 {
    let mut buf = [0u8; 8];
    buf.copy_from_slice(&bytes[offset..offset + 8]);
    u64::from_le_bytes(buf)
}

#[inline]
fn read_u128_le_at(bytes: &[u8], offset: usize) -> u128 {
    let mut buf = [0u8; 16];
    buf.copy_from_slice(&bytes[offset..offset + 16]);
    u128::from_le_bytes(buf)
}

/// Loads `rem_lanes` (`1..=7`) 5-bit lanes from `tail_bytes` into a 40-bit SWAR word, filling unused
/// upper lanes with `0x1F` (`31`) so they never match any valid residue discriminant (`0..26`).
#[inline]
fn load_partial_5bit_word(tail_bytes: &[u8], rem_lanes: usize) -> u64 {
    let mut b = [0xFFu8; 8];
    let n = tail_bytes.len().min(5);
    b[..n].copy_from_slice(&tail_bytes[..n]);
    let raw = u64::from_le_bytes(b);
    #[expect(
        clippy::cast_possible_truncation,
        reason = "rem_lanes.min(7) * 5 <= 35, which fits in u32"
    )]
    let valid_bits = (rem_lanes.min(7) * 5) as u32;
    let valid_mask = (1u64 << valid_bits) - 1;
    ((raw & valid_mask) | (!valid_mask)) & 0x0000_00FF_FFFF_FFFF
}

#[inline]
fn unpack_packed_window(
    packed: &[u8],
    win_start: usize,
    win_len: usize,
    out: &mut [Residue; 64],
) -> bool {
    unpack_packed_window_fixed64(packed, win_start, win_len, out)
}

#[inline]
fn count_allowed(allowed: &[bool; Residue::COUNT]) -> (usize, Option<u8>) {
    let mut count = 0usize;
    let mut single_code = None;
    for (idx, &ok) in allowed.iter().enumerate() {
        if ok {
            count += 1;
            #[expect(
                clippy::cast_possible_truncation,
                reason = "idx < Residue::COUNT (26), which fits in u8"
            )]
            {
                single_code = Some(idx as u8);
            }
        }
    }
    (count, if count == 1 { single_code } else { None })
}

#[inline]
fn is_wildcard_class(allowed: &[bool; Residue::COUNT]) -> bool {
    allowed.iter().all(|&ok| ok)
}

#[inline]
fn class_bg_prob_pp10k(allowed: &[bool; Residue::COUNT]) -> u32 {
    if is_wildcard_class(allowed) {
        return 10_000;
    }
    let mut sum = 0u32;
    for i in 0..Residue::COUNT {
        if allowed[i] {
            sum += RESIDUE_BG_FREQ_PP10K[i];
        }
    }
    sum.clamp(1, 10_000)
}

#[derive(Copy, Clone)]
struct RigidAnchorPos {
    allowed: [bool; Residue::COUNT],
    prob_pp10k: u32,
    seg_id: usize,
    seg_offset: usize,
    min_prefix: usize,
    max_prefix: usize,
    min_suffix: usize,
    max_suffix: usize,
}

fn collect_rigid_anchor_positions(
    tokens: &[ParsedMotifToken],
    total_min_len: usize,
    total_max_len: usize,
) -> (Vec<RigidAnchorPos>, usize) {
    let mut positions: Vec<RigidAnchorPos> = Vec::with_capacity(total_min_len);
    let mut seg_id = 0usize;
    let mut seg_offset = 0usize;
    let mut min_pre = 0usize;
    let mut max_pre = 0usize;
    let mut non_wildcard_count = 0usize;

    for tok in tokens {
        let tok_min = tok.quantifier.min_usize();
        let tok_max = tok.quantifier.max_usize();
        let prob = class_bg_prob_pp10k(&tok.allowed);
        let is_wc = is_wildcard_class(&tok.allowed);
        for r in 0..tok_min {
            if !is_wc {
                non_wildcard_count += 1;
            }
            let min_suf = total_min_len.saturating_sub(min_pre + r + 1);
            let max_suf = total_max_len.saturating_sub(max_pre + r + 1);
            positions.push(RigidAnchorPos {
                allowed: tok.allowed,
                prob_pp10k: prob,
                seg_id,
                seg_offset: seg_offset + r,
                min_prefix: min_pre + r,
                max_prefix: max_pre + r,
                min_suffix: min_suf,
                max_suffix: max_suf,
            });
        }
        min_pre += tok_min;
        max_pre += tok_max;
        if tok_min == tok_max {
            seg_offset += tok_min;
        } else {
            seg_id += 1;
            seg_offset = 0;
        }
    }
    (positions, non_wildcard_count)
}

/// Selects the lowest-probability fixed-offset mandatory residue pair `(lead, trail)` inside any
/// rigid sub-segment of `tokens` (`INV-MOTIF-TEDDY-SIMD-3`).
fn select_teddy_anchor_pair(
    tokens: &[ParsedMotifToken],
    total_min_len: usize,
    total_max_len: usize,
) -> Option<TeddyAnchorPair> {
    let (positions, non_wildcard_count) =
        collect_rigid_anchor_positions(tokens, total_min_len, total_max_len);

    // Search for the best 2-position anchor pair (a, b) in the same rigid segment:
    let mut best_pair: Option<(u64, usize, usize)> = None;
    for i in 0..positions.len() {
        let pa = &positions[i];
        if pa.prob_pp10k >= 10_000 {
            continue;
        }
        for (j, pb) in positions.iter().enumerate().skip(i + 1) {
            if pb.seg_id != pa.seg_id || pb.prob_pp10k >= 10_000 {
                continue;
            }
            let delta = pb.seg_offset - pa.seg_offset;
            if delta > 31 {
                continue;
            }
            let mut score = u64::from(pa.prob_pp10k) * u64::from(pb.prob_pp10k);
            // Favor pairs where one or both anchors are single fixed residues or small classes (<= 4) for 5-bit SWAR skipping:
            let a_count = count_allowed(&pa.allowed).0;
            let b_count = count_allowed(&pb.allowed).0;
            if a_count == 1 && b_count == 1 {
                score /= 4;
            } else if (a_count == 1 && b_count <= 4) || (b_count == 1 && a_count <= 4) {
                score /= 3;
            } else if a_count == 1 || b_count == 1 {
                score /= 2;
            } else if a_count <= 4 && b_count <= 4 {
                score = (score * 2) / 3;
            }
            if best_pair.is_none_or(|(best_s, _, _)| score < best_s) {
                best_pair = Some((score, i, j));
            }
        }
    }

    if let Some((_, i, j)) = best_pair {
        let pa = &positions[i];
        let pb = &positions[j];
        let delta = pb.seg_offset - pa.seg_offset;
        let (Ok(d_u8), Ok(min_p), Ok(max_p), Ok(min_s), Ok(max_s)) = (
            u8::try_from(delta),
            u8::try_from(pa.min_prefix),
            u8::try_from(pa.max_prefix),
            u8::try_from(pb.min_suffix),
            u8::try_from(pb.max_suffix),
        ) else {
            return None;
        };
        let exact_pair_only = total_min_len == total_max_len
            && non_wildcard_count == 2
            && pa.min_prefix == 0
            && pb.min_suffix == 0;
        return Some(TeddyAnchorPair {
            masks: TeddyAnchorMasks::new(&pa.allowed, &pb.allowed, d_u8),
            lead_min_prefix: min_p,
            lead_max_prefix: max_p,
            trail_min_suffix: min_s,
            trail_max_suffix: max_s,
            exact_pair_only,
        });
    }

    // Fallback: best single-position mandatory non-wildcard anchor (delta = 0)
    let best_single = positions
        .iter()
        .filter(|p| p.prob_pp10k < 9_000)
        .min_by_key(|p| {
            let mut s = p.prob_pp10k;
            if count_allowed(&p.allowed).0 == 1 {
                s /= 2;
            }
            s
        })?;
    let (Ok(min_p), Ok(max_p), Ok(min_s), Ok(max_s)) = (
        u8::try_from(best_single.min_prefix),
        u8::try_from(best_single.max_prefix),
        u8::try_from(best_single.min_suffix),
        u8::try_from(best_single.max_suffix),
    ) else {
        return None;
    };
    Some(TeddyAnchorPair {
        masks: TeddyAnchorMasks::new(&best_single.allowed, &best_single.allowed, 0),
        lead_min_prefix: min_p,
        lead_max_prefix: max_p,
        trail_min_suffix: min_s,
        trail_max_suffix: max_s,
        exact_pair_only: total_min_len == 1 && total_max_len == 1 && non_wildcard_count == 1,
    })
}

fn detect_motif_dialect(pattern: &str) -> MotifSyntaxDialect {
    let bytes = pattern.as_bytes();
    if bytes.starts_with(b"^")
        || bytes.ends_with(b"$")
        || pattern.contains("[^")
        || pattern.contains('.')
        || pattern.contains('?')
        || pattern.contains('|')
    {
        return MotifSyntaxDialect::ElmRegex;
    }
    if !pattern.contains('-')
        && pattern.len() > 1
        && !pattern.starts_with('[')
        && !pattern.starts_with('{')
    {
        return MotifSyntaxDialect::ElmRegex;
    }
    MotifSyntaxDialect::Prosite
}

/// Expands top-level and parenthesized `(A|B)` alternations into at most [`MAX_MOTIF_BRANCHES`]
/// concrete branch strings, collapsing single-residue alternations like `(S|T)` into `[ST]`.
fn expand_motif_alternations(pattern: &str) -> anyhow::Result<Vec<String>> {
    validate_balanced_delimiters(pattern)?;
    let mut queue = vec![pattern.trim().to_string()];
    let mut completed = Vec::new();

    while let Some(cur) = queue.pop() {
        if let Some(parts) = split_top_level_pipe(&cur) {
            for part in parts.into_iter().rev() {
                let p = part.trim();
                if p.is_empty() {
                    anyhow::bail!("Empty alternation branch in motif pattern '{pattern}'");
                }
                queue.push(p.to_string());
            }
            if queue.len() + completed.len() > MAX_MOTIF_BRANCHES {
                anyhow::bail!(
                    "Motif pattern exceeds maximum of {MAX_MOTIF_BRANCHES} alternation branches"
                );
            }
            continue;
        }

        if let Some((open_idx, close_idx)) = find_innermost_elm_group(&cur) {
            let prefix = &cur[..open_idx];
            let suffix = &cur[close_idx + 1..];
            let raw_inner = &cur[open_idx + 1..close_idx];
            let inner = raw_inner.strip_prefix("?:").unwrap_or(raw_inner);
            if inner.is_empty() {
                anyhow::bail!("Empty parentheses '()' in motif pattern '{pattern}'");
            }
            if let Some(parts) = split_top_level_pipe(inner) {
                if parts
                    .iter()
                    .all(|p| p.len() == 1 && Residue::from_ascii(p.as_bytes()[0]).is_some())
                {
                    let bracket: String = parts.into_iter().collect();
                    queue.push(format!("{prefix}[{bracket}]{suffix}"));
                } else {
                    for part in parts.into_iter().rev() {
                        if part.is_empty() {
                            anyhow::bail!("Empty alternation branch in motif pattern '{pattern}'");
                        }
                        queue.push(format!("{prefix}{part}{suffix}"));
                    }
                    if queue.len() + completed.len() > MAX_MOTIF_BRANCHES {
                        anyhow::bail!(
                            "Motif pattern exceeds maximum of {MAX_MOTIF_BRANCHES} alternation branches"
                        );
                    }
                }
            } else {
                queue.push(format!("{prefix}{inner}{suffix}"));
            }
        } else {
            completed.push(cur);
            if completed.len() > MAX_MOTIF_BRANCHES {
                anyhow::bail!(
                    "Motif pattern exceeds maximum of {MAX_MOTIF_BRANCHES} alternation branches"
                );
            }
        }
    }

    Ok(completed)
}

fn validate_balanced_delimiters(pattern: &str) -> anyhow::Result<()> {
    let mut paren_depth = 0i32;
    let mut in_bracket = false;
    let mut in_brace = false;
    for b in pattern.bytes() {
        match b {
            b'[' if !in_brace => {
                if in_bracket {
                    anyhow::bail!("Nested '[' in motif pattern '{pattern}'");
                }
                in_bracket = true;
            }
            b']' if !in_brace => {
                if !in_bracket {
                    anyhow::bail!("Unmatched ']' in motif pattern '{pattern}'");
                }
                in_bracket = false;
            }
            b'{' if !in_bracket => {
                if in_brace {
                    anyhow::bail!("Nested '{{' in motif pattern '{pattern}'");
                }
                in_brace = true;
            }
            b'}' if !in_bracket => {
                if !in_brace {
                    anyhow::bail!("Unmatched '}}' in motif pattern '{pattern}'");
                }
                in_brace = false;
            }
            b'(' if !in_bracket && !in_brace => paren_depth += 1,
            b')' if !in_bracket && !in_brace => {
                paren_depth -= 1;
                if paren_depth < 0 {
                    anyhow::bail!("Unmatched ')' in motif pattern '{pattern}'");
                }
            }
            _ => {}
        }
    }
    if in_bracket || in_brace || paren_depth != 0 {
        anyhow::bail!("Unclosed delimiter in motif pattern '{pattern}'");
    }
    Ok(())
}

fn split_top_level_pipe(s: &str) -> Option<Vec<&str>> {
    let mut paren_depth = 0usize;
    let mut in_bracket = false;
    let mut in_brace = false;
    let mut parts = Vec::new();
    let mut last = 0usize;

    for (idx, b) in s.bytes().enumerate() {
        match b {
            b'[' if !in_brace => in_bracket = true,
            b']' if !in_brace => in_bracket = false,
            b'{' if !in_bracket => in_brace = true,
            b'}' if !in_bracket => in_brace = false,
            b'(' if !in_bracket && !in_brace => paren_depth += 1,
            b')' if !in_bracket && !in_brace => paren_depth = paren_depth.saturating_sub(1),
            b'|' if !in_bracket && !in_brace && paren_depth == 0 => {
                parts.push(&s[last..idx]);
                last = idx + 1;
            }
            _ => {}
        }
    }
    if parts.is_empty() {
        None
    } else {
        parts.push(&s[last..]);
        Some(parts)
    }
}

/// Finds an innermost `(...)` group that is NOT a PROSITE numeric repetition `(n)` or `(n,m)`.
fn find_innermost_elm_group(s: &str) -> Option<(usize, usize)> {
    let mut in_bracket = false;
    let mut in_brace = false;
    let mut last_open: Option<usize> = None;

    for (idx, b) in s.bytes().enumerate() {
        match b {
            b'[' if !in_brace => in_bracket = true,
            b']' if !in_brace => in_bracket = false,
            b'{' if !in_bracket => in_brace = true,
            b'}' if !in_bracket => in_brace = false,
            b'(' if !in_bracket && !in_brace => last_open = Some(idx),
            b')' if !in_bracket && !in_brace => {
                if let Some(open_idx) = last_open.take() {
                    let inner = &s[open_idx + 1..idx];
                    let is_prosite_rep = open_idx > 0
                        && !inner.is_empty()
                        && inner
                            .bytes()
                            .all(|c| c.is_ascii_digit() || c == b',' || c.is_ascii_whitespace());
                    if !is_prosite_rep {
                        return Some((open_idx, idx));
                    }
                }
            }
            _ => {}
        }
    }
    None
}

/// Tokenizes a single PROSITE or ELM branch string into `(Vec<ParsedMotifToken>, TerminalAnchorSpec)`.
fn parse_sequence_branch_tokens(
    branch_str: &str,
) -> anyhow::Result<(Vec<ParsedMotifToken>, TerminalAnchorSpec)> {
    let mut s = branch_str.trim().trim_matches('-');
    let mut n_term = false;
    let mut c_term = false;

    while s.starts_with('^') || s.starts_with('<') {
        n_term = true;
        s = s[1..].trim_start_matches('-');
    }
    while s.ends_with('$') || s.ends_with('>') {
        c_term = true;
        s = s[..s.len() - 1].trim_end_matches('-');
    }
    if s.is_empty() {
        anyhow::bail!("Empty motif branch '{branch_str}'");
    }

    let anchors = match (n_term, c_term) {
        (false, false) => TerminalAnchorSpec::Unanchored,
        (true, false) => TerminalAnchorSpec::NTerminal,
        (false, true) => TerminalAnchorSpec::CTerminal,
        (true, true) => TerminalAnchorSpec::BothTermini,
    };

    let bytes = s.as_bytes();
    let mut i = 0usize;
    let mut tokens = Vec::new();

    while i < bytes.len() {
        if bytes[i] == b'-' || bytes[i].is_ascii_whitespace() {
            i += 1;
            continue;
        }
        let (allowed, next_i) = parse_next_motif_atom(s, i)?;
        let (quantifier, after_q) = parse_optional_quantifier(s, next_i)?;
        tokens.push(ParsedMotifToken {
            allowed,
            quantifier,
        });
        i = after_q;
    }

    if tokens.is_empty() {
        anyhow::bail!("Motif branch '{branch_str}' compiled to 0 tokens");
    }
    Ok((tokens, anchors))
}

fn parse_next_motif_atom(s: &str, start: usize) -> anyhow::Result<([bool; Residue::COUNT], usize)> {
    let bytes = s.as_bytes();
    match bytes[start] {
        b'[' => {
            let rel_close = s[start + 1..]
                .find(']')
                .ok_or_else(|| anyhow::anyhow!("Unclosed '[' in motif '{s}'"))?;
            let close_idx = start + 1 + rel_close;
            let inner = &s[start + 1..close_idx];
            if inner.is_empty() {
                anyhow::bail!("Empty character class '[]' in motif '{s}'");
            }
            if let Some(negated) = inner.strip_prefix('^') {
                if negated.is_empty() {
                    anyhow::bail!("Empty negated character class '[^]' in motif '{s}'");
                }
                let mut mask = [true; Residue::COUNT];
                for b in negated.bytes() {
                    let r = Residue::from_ascii(b).ok_or_else(|| {
                        anyhow::anyhow!(
                            "Invalid residue '{}' in negated bracket '[^...]'",
                            b as char
                        )
                    })?;
                    mask[r.as_usize()] = false;
                }
                Ok((mask, close_idx + 1))
            } else {
                let mut mask = [false; Residue::COUNT];
                for b in inner.bytes() {
                    let r = Residue::from_ascii(b).ok_or_else(|| {
                        anyhow::anyhow!("Invalid residue '{}' in bracket '[...]'", b as char)
                    })?;
                    mask[r.as_usize()] = true;
                }
                Ok((mask, close_idx + 1))
            }
        }
        b'{' => {
            let rel_close = s[start + 1..]
                .find('}')
                .ok_or_else(|| anyhow::anyhow!("Unclosed '{{' in motif '{s}'"))?;
            let close_idx = start + 1 + rel_close;
            let inner = &s[start + 1..close_idx];
            if inner.is_empty() {
                anyhow::bail!("Empty PROSITE negation '{{}}' in motif '{s}'");
            }
            let mut mask = [true; Residue::COUNT];
            for b in inner.bytes() {
                let r = Residue::from_ascii(b).ok_or_else(|| {
                    anyhow::anyhow!(
                        "Invalid residue '{}' in PROSITE negation '{{...}}'",
                        b as char
                    )
                })?;
                mask[r.as_usize()] = false;
            }
            Ok((mask, close_idx + 1))
        }
        b'.' | b'x' | b'X' => Ok(([true; Residue::COUNT], start + 1)),
        b'^' | b'$' | b'<' | b'>' => {
            anyhow::bail!(
                "Mid-pattern terminal anchor '{}' in motif '{s}'",
                bytes[start] as char
            )
        }
        b'*' | b'+' | b'?' | b'(' | b')' | b'}' | b']' => {
            anyhow::bail!(
                "Unexpected quantifier or delimiter '{}' without preceding atom in motif '{s}'",
                bytes[start] as char
            )
        }
        b => {
            let r = Residue::from_ascii(b).ok_or_else(|| {
                anyhow::anyhow!("Invalid residue '{}' in motif pattern '{s}'", b as char)
            })?;
            let mut mask = [false; Residue::COUNT];
            mask[r.as_usize()] = true;
            Ok((mask, start + 1))
        }
    }
}

fn parse_optional_quantifier(s: &str, start: usize) -> anyhow::Result<(MotifQuantifier, usize)> {
    let bytes = s.as_bytes();
    if start >= bytes.len() {
        return Ok((MotifQuantifier::EXACT_ONE, start));
    }
    match bytes[start] {
        b'?' => Ok((MotifQuantifier::OPTIONAL_ONE, start + 1)),
        b'*' | b'+' => anyhow::bail!(
            "Unbounded quantifier '{}' in motif pattern '{s}'; use bounded {{min,max}}",
            bytes[start] as char
        ),
        b'(' => {
            let rel_close = s[start + 1..]
                .find(')')
                .ok_or_else(|| anyhow::anyhow!("Unclosed '(' in motif '{s}'"))?;
            let close_idx = start + 1 + rel_close;
            let inner = &s[start + 1..close_idx];
            let q = parse_quantifier_range(inner, s)?;
            Ok((q, close_idx + 1))
        }
        b'{' => {
            let rel_close = s[start + 1..]
                .find('}')
                .ok_or_else(|| anyhow::anyhow!("Unclosed '{{' in motif '{s}'"))?;
            let close_idx = start + 1 + rel_close;
            let inner = s[start + 1..close_idx].trim();
            // Distinguish ELM numeric quantifier `{n,m}` from an adjacent PROSITE negation `{P}`:
            if inner
                .bytes()
                .next()
                .is_some_and(|c| c.is_ascii_digit() || c == b',')
            {
                let q = parse_quantifier_range(inner, s)?;
                Ok((q, close_idx + 1))
            } else {
                Ok((MotifQuantifier::EXACT_ONE, start))
            }
        }
        _ => Ok((MotifQuantifier::EXACT_ONE, start)),
    }
}

fn parse_quantifier_range(inner: &str, full_pattern: &str) -> anyhow::Result<MotifQuantifier> {
    if let Some((a, b)) = inner.split_once(',') {
        let a_trim = a.trim();
        let b_trim = b.trim();
        if a_trim.is_empty() || b_trim.is_empty() {
            anyhow::bail!(
                "Unbounded or malformed quantifier '{{{inner}}}' in motif '{full_pattern}'"
            );
        }
        let min_rep: usize = a_trim.parse()?;
        let max_rep: usize = b_trim.parse()?;
        MotifQuantifier::new(min_rep, max_rep)
    } else {
        let rep: usize = inner.trim().parse()?;
        MotifQuantifier::new(rep, rep)
    }
}

fn compute_branch_composition_bounds(
    tokens: &[ParsedMotifToken],
    anchors: TerminalAnchorSpec,
    min_len: usize,
    max_len: usize,
) -> MotifCompositionBounds {
    let mut bounds = MotifCompositionBounds {
        min_len: u16::try_from(min_len).unwrap_or(u16::MAX),
        max_len: (anchors == TerminalAnchorSpec::BothTermini)
            .then(|| u16::try_from(max_len).unwrap_or(u16::MAX)),
        ..MotifCompositionBounds::default()
    };

    let mut canon_mandatory_positions = 0usize;
    let mut common_canon_mask = 0u32;
    let mut run_min_kd: Vec<(i16, i16)> = Vec::with_capacity(max_len);

    for token in tokens {
        let tok_min = token.quantifier.min_usize();
        let tok_max = token.quantifier.max_usize();
        accumulate_token_composition_bounds(&mut bounds, &token.allowed, tok_min);

        let is_canon_only = token.allowed[20..Residue::COUNT].iter().all(|&ok| !ok);
        if tok_min > 0 && is_canon_only {
            let mut tok_mask = 0u32;
            for (idx, &ok) in token.allowed[..20].iter().enumerate() {
                if ok {
                    tok_mask |= 1u32 << idx;
                }
            }
            if tok_mask != 0 {
                if canon_mandatory_positions == 0 {
                    common_canon_mask = tok_mask;
                } else {
                    common_canon_mask &= tok_mask;
                }
                canon_mandatory_positions += tok_min;
            }
        }

        if tok_min == tok_max
            && is_canon_only
            && let Some(kd_pair) = min_canonical_kd_tenths_pair(&token.allowed)
        {
            run_min_kd.extend(core::iter::repeat_n(kd_pair, tok_max));
        } else {
            update_hydro19_lower_bound_from_run(&run_min_kd, &mut bounds);
            run_min_kd.clear();
        }
    }
    update_hydro19_lower_bound_from_run(&run_min_kd, &mut bounds);

    if canon_mandatory_positions >= 2 && common_canon_mask == 0 {
        bounds.min_distinct_canon_classes = 2;
    } else if canon_mandatory_positions >= 1 {
        bounds.min_distinct_canon_classes = 1;
    }

    bounds
}

#[inline]
fn token_min_kd_and_charge(allowed: &[bool; Residue::COUNT]) -> (i16, f32) {
    let mut min_kd = i16::MAX;
    let mut min_q74 = f32::INFINITY;
    for (idx, &ok) in allowed.iter().enumerate() {
        if !ok {
            continue;
        }
        if idx < 20 {
            min_kd = min_kd.min(KYTE_DOOLITTLE_TENTHS[idx]);
            min_q74 = min_q74.min(residue_charge_ph74(Residue::ALL[idx], false, false));
        } else {
            min_kd = min_kd.min(0);
            min_q74 = min_q74.min(0.0);
        }
    }
    if min_kd == i16::MAX {
        (-45, Q74_ASP)
    } else {
        (min_kd, min_q74)
    }
}

fn branch_terminal_lower_bounds(
    branch: &PrositeBranch,
    terminus: TerminusKind,
    window_len: u8,
) -> Option<(f32, f32)> {
    let anchored = match terminus {
        TerminusKind::NTerm => matches!(
            branch.anchors,
            TerminalAnchorSpec::NTerminal | TerminalAnchorSpec::BothTermini
        ),
        TerminusKind::CTerm => matches!(
            branch.anchors,
            TerminalAnchorSpec::CTerminal | TerminalAnchorSpec::BothTermini
        ),
    };
    if !anchored {
        return None;
    }
    let w_usize = usize::from(window_len);
    let w_eff_min = w_usize.min(branch.fwd.min_len.max(1));
    let w_eff_max = if branch.anchors == TerminalAnchorSpec::BothTermini {
        w_usize.min(branch.fwd.len)
    } else {
        w_usize
    };
    if w_eff_min > w_eff_max || w_eff_min == 0 {
        return None;
    }

    let mut min_gravy = f32::INFINITY;
    let mut min_charge = f32::INFINITY;

    for w_eff in w_eff_min..=w_eff_max {
        let mut max_offset = 0usize;
        let mut mandatory_in_win = 0usize;
        let mut kd_sum_tenths = 0i32;
        let mut sc_charge_sum = 0.0_f32;

        let mut accumulate = |tok: &ParsedMotifToken| {
            let (tok_kd, tok_q74) = token_min_kd_and_charge(&tok.allowed);
            for r in 0..tok.quantifier.min_usize() {
                if max_offset + r < w_eff {
                    mandatory_in_win += 1;
                    kd_sum_tenths += i32::from(tok_kd);
                    sc_charge_sum += tok_q74;
                }
            }
            max_offset = max_offset.saturating_add(tok.quantifier.max_usize());
        };

        match terminus {
            TerminusKind::NTerm => {
                for tok in &branch.tokens {
                    accumulate(tok);
                }
            }
            TerminusKind::CTerm => {
                for tok in branch.tokens.iter().rev() {
                    accumulate(tok);
                }
            }
        }

        let unconstrained = w_eff.saturating_sub(mandatory_in_win);
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_possible_wrap,
            clippy::cast_precision_loss,
            reason = "w_eff and unconstrained are <= 64, so casts to i32 and f32 are exact"
        )]
        let (worst_gravy, unc_f32) = {
            let worst_kd = kd_sum_tenths - 45 * (unconstrained as i32);
            (
                (worst_kd as f32) / ((w_eff * 10) as f32),
                unconstrained as f32,
            )
        };
        let term_backbone_q = match terminus {
            TerminusKind::NTerm => {
                let can_include_c_term = w_eff < w_usize || branch.fwd.min_len <= w_usize;
                Q74_N_TERM + if can_include_c_term { Q74_C_TERM } else { 0.0 }
            }
            TerminusKind::CTerm => {
                let must_include_n_term = w_eff < w_usize
                    || (branch.anchors == TerminalAnchorSpec::BothTermini
                        && branch.fwd.len <= w_usize);
                Q74_C_TERM + if must_include_n_term { Q74_N_TERM } else { 0.0 }
            }
        };
        let worst_charge = term_backbone_q + sc_charge_sum + unc_f32 * Q74_ASP;
        min_gravy = min_gravy.min(worst_gravy);
        min_charge = min_charge.min(worst_charge);
    }

    (min_gravy.is_finite() && min_charge.is_finite()).then_some((min_gravy, min_charge))
}

#[inline]
fn min_canonical_kd_tenths_pair(allowed: &[bool; Residue::COUNT]) -> Option<(i16, i16)> {
    let mut min_kd: Option<i16> = None;
    let mut min_kd_no_wy: Option<i16> = None;
    for (idx, &ok) in allowed[..20].iter().enumerate() {
        if ok {
            let kd = KYTE_DOOLITTLE_TENTHS[idx];
            min_kd = Some(min_kd.map_or(kd, |cur| cur.min(kd)));
            if idx != Residue::W.as_usize() && idx != Residue::Y.as_usize() {
                min_kd_no_wy = Some(min_kd_no_wy.map_or(kd, |cur| cur.min(kd)));
            }
        }
    }
    let kd_all = min_kd?;
    Some((kd_all, min_kd_no_wy.unwrap_or(kd_all)))
}

fn update_hydro19_lower_bound_from_run(
    run_min_kd: &[(i16, i16)],
    bounds: &mut MotifCompositionBounds,
) {
    for s in 0..run_min_kd.len() {
        let mut win_sum = 0i16;
        let mut win_sum_no_wy = 0i16;
        let mut max_drop = 0i16;
        let max_k = 19usize.min(run_min_kd.len() - s);
        for k in 1..=max_k {
            let (kd_all, kd_no_wy) = run_min_kd[s + k - 1];
            win_sum = win_sum.saturating_add(kd_all);
            win_sum_no_wy = win_sum_no_wy.saturating_add(kd_no_wy);
            let drop = kd_no_wy.saturating_sub(kd_all).max(0);
            if drop > max_drop {
                max_drop = drop;
            }
            let pad_arg = 45i16.saturating_mul(i16::try_from(19 - k).unwrap_or(0));
            let worst_case_19 = win_sum.saturating_sub(pad_arg);
            if worst_case_19 > bounds.min_max_hydro_19_tenths {
                bounds.min_max_hydro_19_tenths = worst_case_19;
            }
            let worst_case_no_wy_19 = win_sum_no_wy.saturating_sub(pad_arg);
            if worst_case_no_wy_19 > bounds.min_max_hydro_19_no_wy_tenths
                || (worst_case_no_wy_19 == bounds.min_max_hydro_19_no_wy_tenths
                    && max_drop < bounds.max_wy_hydro_drop_tenths)
            {
                bounds.min_max_hydro_19_no_wy_tenths = worst_case_no_wy_19;
                bounds.max_wy_hydro_drop_tenths = max_drop;
            }
        }
    }
}

fn accumulate_token_composition_bounds(
    bounds: &mut MotifCompositionBounds,
    allowed: &[bool; Residue::COUNT],
    min_rep: usize,
) {
    if min_rep == 0 {
        return;
    }
    let rep = u16::try_from(min_rep).unwrap_or(u16::MAX);
    let mut any_allowed = false;
    let mut only_cys = true;
    let mut only_his = true;
    let mut only_pro = true;
    let mut only_gly = true;
    let mut only_trp_tyr = true;
    let mut only_aromatic = true;
    let mut only_acidic = true;
    let mut only_basic = true;
    let mut only_charged_dekr = true;
    let mut only_aliphatic = true;

    for (idx, &ok) in allowed.iter().enumerate() {
        if !ok {
            continue;
        }
        any_allowed = true;
        if idx != Residue::C.as_usize() {
            only_cys = false;
        }
        if idx != Residue::H.as_usize() {
            only_his = false;
        }
        if idx != Residue::P.as_usize() {
            only_pro = false;
        }
        if idx != Residue::G.as_usize() {
            only_gly = false;
        }
        if idx != Residue::W.as_usize() && idx != Residue::Y.as_usize() {
            only_trp_tyr = false;
        }
        if idx != Residue::F.as_usize()
            && idx != Residue::W.as_usize()
            && idx != Residue::Y.as_usize()
        {
            only_aromatic = false;
        }
        if idx != Residue::D.as_usize() && idx != Residue::E.as_usize() {
            only_acidic = false;
        }
        if idx != Residue::K.as_usize()
            && idx != Residue::R.as_usize()
            && idx != Residue::H.as_usize()
        {
            only_basic = false;
        }
        if idx != Residue::D.as_usize()
            && idx != Residue::E.as_usize()
            && idx != Residue::K.as_usize()
            && idx != Residue::R.as_usize()
        {
            only_charged_dekr = false;
        }
        if idx != Residue::A.as_usize()
            && idx != Residue::V.as_usize()
            && idx != Residue::I.as_usize()
            && idx != Residue::L.as_usize()
        {
            only_aliphatic = false;
        }
    }
    if !any_allowed {
        return;
    }
    if only_cys {
        bounds.min_cys = bounds.min_cys.saturating_add(rep);
    }
    if only_his {
        bounds.min_his = bounds.min_his.saturating_add(rep);
    }
    if only_pro {
        bounds.min_pro = bounds.min_pro.saturating_add(rep);
    }
    if only_gly {
        bounds.min_gly = bounds.min_gly.saturating_add(rep);
    }
    if only_trp_tyr {
        bounds.min_trp_tyr = bounds.min_trp_tyr.saturating_add(rep);
    }
    if only_aromatic {
        bounds.min_aromatic = bounds.min_aromatic.saturating_add(rep);
    }
    if only_acidic {
        bounds.min_acidic = bounds.min_acidic.saturating_add(rep);
    }
    if only_basic {
        bounds.min_basic = bounds.min_basic.saturating_add(rep);
    }
    if only_charged_dekr {
        bounds.min_charged_dekr = bounds.min_charged_dekr.saturating_add(rep);
    }
    if only_aliphatic {
        bounds.min_aliphatic = bounds.min_aliphatic.saturating_add(rep);
    }
}

fn parse_token_repetition(token: &str) -> anyhow::Result<(&str, MotifQuantifier)> {
    if let Some(open) = token.find('(') {
        if !token.ends_with(')') {
            anyhow::bail!("Malformed repetition in token '{token}'");
        }
        let base = &token[..open];
        let inner = &token[open + 1..token.len() - 1];
        let q = parse_quantifier_range(inner, token)?;
        Ok((base, q))
    } else {
        Ok((token, MotifQuantifier::EXACT_ONE))
    }
}

#[inline]
const fn parse_3di_symbol(b: u8) -> Option<usize> {
    let upper = b.to_ascii_uppercase();
    if upper >= b'A' && upper <= b'T' {
        Some((upper - b'A') as usize)
    } else {
        None
    }
}

fn parse_3di_class(base: &str) -> anyhow::Result<[bool; State3Di::COUNT]> {
    if base.eq_ignore_ascii_case("x") {
        return Ok([true; State3Di::COUNT]);
    }
    if base.starts_with('[') && base.ends_with(']') {
        let inner = &base[1..base.len() - 1];
        if inner.is_empty() {
            anyhow::bail!("Empty 3Di bracket '[]' in motif_3di pattern");
        }
        let mut mask = [false; State3Di::COUNT];
        for b in inner.bytes() {
            let idx = parse_3di_symbol(b).ok_or_else(|| {
                anyhow::anyhow!(
                    "Invalid 3Di state '{}' in bracket (expected A..=T)",
                    b as char
                )
            })?;
            mask[idx] = true;
        }
        return Ok(mask);
    }
    if base.starts_with('{') && base.ends_with('}') {
        let inner = &base[1..base.len() - 1];
        if inner.is_empty() {
            anyhow::bail!("Empty 3Di negation '{{}}' in motif_3di pattern");
        }
        let mut mask = [true; State3Di::COUNT];
        for b in inner.bytes() {
            let idx = parse_3di_symbol(b).ok_or_else(|| {
                anyhow::anyhow!(
                    "Invalid 3Di state '{}' in negation (expected A..=T)",
                    b as char
                )
            })?;
            mask[idx] = false;
        }
        return Ok(mask);
    }
    if base.len() == 1 {
        let b = base.as_bytes()[0];
        let idx = parse_3di_symbol(b).ok_or_else(|| {
            anyhow::anyhow!(
                "Invalid single 3Di state '{base}' in motif_3di pattern (expected A..=T or x)"
            )
        })?;
        let mut mask = [false; State3Di::COUNT];
        mask[idx] = true;
        return Ok(mask);
    }
    anyhow::bail!("Unrecognized 3Di motif token '{base}'");
}

impl PrositePattern {
    /// Evaluates this compiled [`PrositePattern`] directly over a 5-bit packed `.p3d` residue slice
    /// without unpacking into a `Vec<Residue>`.
    #[inline]
    #[must_use]
    pub fn matches_p3d_residue_slice(
        &self,
        slice: pvault_storage::p3d::P3dResidueSlice<'_>,
    ) -> bool {
        match slice {
            pvault_storage::p3d::P3dResidueSlice::FullChainPacked { packed_5bit, len } => {
                self.is_match_packed(packed_5bit, len)
            }
            pvault_storage::p3d::P3dResidueSlice::SubChainWindow {
                packed_5bit,
                chain_len,
                start_0based,
                slice_len,
            } => {
                let end_0based = u32::from(start_0based).saturating_add(u32::from(slice_len));
                if slice_len == 0 || end_0based > u32::from(chain_len) {
                    return false;
                }
                self.is_match_packed_subwindow(packed_5bit, start_0based, slice_len)
            }
        }
    }
}

/// Exact context-free `SyncmerIndex` prefilter for [`PrositePattern`]
/// (supporting single-branch and multi-branch `(A|B)` PROSITE and ELM patterns).
///
/// Returns `Some(sorted_cluster_indices)` when **every** branch of `pattern` has `>= 1`
/// strict 7-mer Open Syncmer anchors (`strict_syncmer_anchors`). Returns `None` when any branch requires a full scan.
#[must_use]
pub fn query_prosite_candidate_clusters(
    view: pvault_storage::syncmer_index::SyncmerIndexView<'_>,
    pattern: &PrositePattern,
    index: &pvault_storage::format::PinnedIndexView<'_>,
    candidate_seqs: Option<&roaring::RoaringBitmap>,
) -> Option<Vec<usize>> {
    let branches = pattern.branches();
    if branches.is_empty()
        || !branches
            .iter()
            .all(|b| !b.strict_syncmer_anchors().is_empty())
    {
        return None;
    }

    let mut all_candidates = Vec::new();
    for branch in branches {
        let sync_cids = pvault_storage::syncmer_index::query_prosite_strict_anchor_clusters(
            view,
            branch.strict_syncmer_anchors(),
            branch.min_len(),
            index,
            candidate_seqs,
        )?;
        all_candidates.extend(sync_cids);
    }

    if branches.len() > 1 {
        all_candidates.sort_unstable();
        all_candidates.dedup();
    }
    Some(all_candidates)
}

#[cfg(test)]
mod tests {
    use super::*;
    use pvault_core::packed::{pack_3di_5bit, pack_residues_5bit};

    fn parse_seq(s: &str) -> Vec<Residue> {
        s.bytes().filter_map(Residue::from_ascii).collect()
    }

    #[test]
    fn test_compile_and_match_packed_3di() {
        let pat = PrositePattern::compile_3di("A-[BD]-x(2,4)-{P}-T").expect("valid 3Di pattern");
        let states = [
            State3Di::S2,
            State3Di::S2,
            State3Di::S0,  // A
            State3Di::S3,  // D (matches [BD])
            State3Di::S5,  // x1
            State3Di::S6,  // x2
            State3Di::S7,  // x3
            State3Di::S1,  // B (matches {P}, since P is S15)
            State3Di::S19, // T
            State3Di::S0,
            State3Di::S0,
            State3Di::S0,
            State3Di::S0,
            State3Di::S0,
        ];
        let packed = pack_3di_5bit(&states);
        assert!(pat.is_match_3di(&states));
        assert!(pat.is_match_packed_3di(&packed, states.len()));

        let mut bad_states = states;
        bad_states[7] = State3Di::S15;
        let bad_packed = pack_3di_5bit(&bad_states);
        assert!(!pat.is_match_3di(&bad_states));
        assert!(!pat.is_match_packed_3di(&bad_packed, bad_states.len()));

        for invalid in ["U-A-B", "A-[UV]-C", "A-{W}-D", "A-Y-B", "A-Z-B"] {
            assert!(
                PrositePattern::compile_3di(invalid).is_err(),
                "expected '{invalid}' to be rejected"
            );
        }
    }

    #[test]
    fn test_wide_variable_gap_carry_propagation_and_swar_anchor_skip() {
        let pat = PrositePattern::compile("C-x(2,6)-H-x(3,5)-C").expect("valid pattern");
        let bounds = pat.composition_bounds();
        assert_eq!(bounds.min_len, 8);
        assert_eq!(bounds.min_cys, 2);
        assert_eq!(bounds.min_his, 1);

        for gap1 in 0..=8 {
            for gap2 in 0..=7 {
                let mut seq_str = String::from("AAAAAAAAAAAAAAAAAAAAAAAA");
                seq_str.push('C');
                for _ in 0..gap1 {
                    seq_str.push('A');
                }
                seq_str.push('H');
                for _ in 0..gap2 {
                    seq_str.push('A');
                }
                seq_str.push('C');
                seq_str.push_str("AAAAAAAAAA");

                let residues = parse_seq(&seq_str);
                let packed = pack_residues_5bit(&residues);
                let expected = (2..=6).contains(&gap1) && (3..=5).contains(&gap2);
                assert_eq!(
                    pat.is_match(&residues),
                    expected,
                    "is_match failed for gap1={gap1}, gap2={gap2}"
                );
                assert_eq!(
                    pat.is_match_packed(&packed, u16::try_from(residues.len()).unwrap()),
                    expected,
                    "is_match_packed failed for gap1={gap1}, gap2={gap2}"
                );
                assert_eq!(
                    pat.find_first(&residues).is_some(),
                    expected,
                    "find_first failed for gap1={gap1}, gap2={gap2}"
                );
            }
        }
    }

    #[test]
    fn test_elm_regex_and_prosite_dialect_equivalence() {
        let pairs = [
            ("[RK]-x-{P}-[ST]-P", "[RK].[^P][ST]P"),
            ("<M-G-x(3)-[ST]", "^MG.{3}[ST]"),
            ("[RK]-x-K-D-E-L>", "[RK].KDEL$"),
            ("C-x(2,4)-C-x(12)-H-x(3,5)-H", "C.{2,4}C.{12}H.{3,5}H"),
        ];
        let test_seqs = [
            "MGGAASTAAAAARKASPAAAAARKAKDEL",
            "AAAAARKPSPTAAAAACAAACAAAAAAAAAAAAHAAAHAAAA",
            "MGAAAST",
            "ARKAKDEL",
        ];

        for (prosite_str, elm_str) in pairs {
            let p_pat = PrositePattern::compile(prosite_str).expect("compile PROSITE");
            let e_pat = PrositePattern::compile(elm_str).expect("compile ELM");
            assert_eq!(p_pat.anchors(), e_pat.anchors());
            for seq_s in test_seqs {
                let seq = parse_seq(seq_s);
                let packed = pack_residues_5bit(&seq);
                let len = u16::try_from(seq.len()).unwrap();
                assert_eq!(p_pat.is_match(&seq), e_pat.is_match(&seq));
                assert_eq!(
                    p_pat.is_match_packed(&packed, len),
                    e_pat.is_match_packed(&packed, len)
                );
                assert_eq!(p_pat.find_first(&seq), e_pat.find_first(&seq));
                assert_eq!(p_pat.find_all_spans(&seq), e_pat.find_all_spans(&seq));
            }
        }
    }

    #[test]
    fn test_elm_zero_min_quantifiers_and_alternation() {
        // Test leading optional `^M?G.{2}[ST]` and inline alternation `([RK].[ST]P|[DE].[ST]P)`
        let n_pat = PrositePattern::compile("^M?G.{2}[ST]").expect("compile ^M?G.{2}[ST]");
        for (s, expected, exp_end) in [
            ("MGAASAAAA", true, Some(4)),
            ("GAASTAAAA", true, Some(3)),
            ("AGAASAAAA", false, None),
        ] {
            let seq = parse_seq(s);
            let packed = pack_residues_5bit(&seq);
            assert_eq!(n_pat.is_match(&seq), expected, "seq={s}");
            assert_eq!(
                n_pat.is_match_packed(&packed, u16::try_from(seq.len()).unwrap()),
                expected,
                "packed seq={s}"
            );
            assert_eq!(n_pat.find_first(&seq), exp_end, "find_first seq={s}");
        }

        let alt_pat =
            PrositePattern::compile("([RK].[ST]P|[DE].[ST]P)").expect("compile alternation");
        for (s, expected) in [
            ("AAAKASPAAA", true),
            ("AAADTSPAAA", true),
            ("AAAAASPAAA", false),
        ] {
            let seq = parse_seq(s);
            let packed = pack_residues_5bit(&seq);
            assert_eq!(alt_pat.is_match(&seq), expected);
            assert_eq!(
                alt_pat.is_match_packed(&packed, u16::try_from(seq.len()).unwrap()),
                expected
            );
        }

        // Verify > 4 branches or unbounded `*` / `+` are rejected
        assert!(PrositePattern::compile("A.*B").is_err());
        assert!(PrositePattern::compile("A.+B").is_err());
        assert!(PrositePattern::compile("(AA|CC|DD|EE|FF)").is_err());
    }

    #[test]
    fn test_non_canonical_residue_exclusion_and_swar12_single_anchor() {
        // Regression test for P0-1: `C-{X}-H` / `C[^X]H` must NOT treat `{X}` / `[^X]` as a full wildcard
        let pat_no_x = PrositePattern::compile("C-{X}-H").expect("compile C-{X}-H");
        let seq_x = parse_seq("AACXHAA");
        let packed_x = pack_residues_5bit(&seq_x);
        assert!(!pat_no_x.is_match(&seq_x));
        assert!(!pat_no_x.is_match_packed(&packed_x, u16::try_from(seq_x.len()).unwrap()));
        assert!(pat_no_x.find_all_spans(&seq_x).is_empty());

        let seq_ok = parse_seq("AACAHAA");
        let packed_ok = pack_residues_5bit(&seq_ok);
        assert!(pat_no_x.is_match(&seq_ok));
        assert!(pat_no_x.is_match_packed(&packed_ok, u16::try_from(seq_ok.len()).unwrap()));
        assert_eq!(pat_no_x.find_all_spans(&seq_ok).len(), 1);

        // Verify 12-lane SWAR single-anchor (`delta == 0`, e.g. `C-x(2,4)-C`, `[RK]-x(2,3)-[DE]-x(2,3)-Y`)
        // and `delta <= 4` dual-anchor (`N-{P}-[ST]-{P}`) across all alignment offsets `0..64`
        for pat_str in [
            "C-x(2,4)-C",
            "[RK]-x(2,3)-[DE]-x(2,3)-Y",
            "N-{P}-[ST]-{P}",
            "C-x(2)-C-x(3)-[LIVMFYWC]-x(8)-H-x(3,5)-H",
        ] {
            let pat = PrositePattern::compile(pat_str).expect("compile motif");
            for pre in 0..40 {
                for suf in 0..30 {
                    let mut s = "A".repeat(pre);
                    s.push_str("CAACKAAEDAAYAAANASTACAAACAALAAAAAAAAHAAAAH");
                    s.push_str(&"G".repeat(suf));
                    let seq = parse_seq(&s);
                    let packed = pack_residues_5bit(&seq);
                    let len = u16::try_from(seq.len()).unwrap();
                    assert_eq!(
                        pat.is_match_packed(&packed, len),
                        pat.is_match(&seq),
                        "mismatch for {pat_str} at pre={pre}, suf={suf}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_rm79_packed_char_class_swar_window_and_extended_bounds() {
        // 1. Verify bit-shifted 8-residue SWAR `unpack_packed_window` across all bit alignments `0..8` and lengths `0..=64`
        let seq = parse_seq(
            "ACDEFGHIKLMNPQRSTVWYBZXACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY",
        );
        let packed = pack_residues_5bit(&seq);
        for win_start in 0..=16 {
            for win_len in 0..=64 {
                if win_start + win_len > seq.len() {
                    continue;
                }
                let mut buf = [Residue::A; 64];
                assert!(unpack_packed_window(&packed, win_start, win_len, &mut buf));
                assert_eq!(
                    &buf[..win_len],
                    &seq[win_start..win_start + win_len],
                    "window mismatch at win_start={win_start}, win_len={win_len}"
                );
            }
        }

        // 2. Verify packed small character-class anchors (`1..=4` codes) and BothTermini across all alignment offsets
        for pat_str in [
            "[LIVM]-x(2)-[DE]-x(3)-[RK]",
            "[AVIL]-x(4)-[FYW]",
            "[LIVMFW](4)-[AVIL](3)-[LIVMFW](5)-[AVIL](3)-[LIVMFW](4)",
            "<M-x(2,5)-[RK]>",
        ] {
            let pat = PrositePattern::compile(pat_str).expect("compile motif");
            for pre in 0..32 {
                for suf in 0..24 {
                    for hit in [true, false] {
                        let mut s = "A".repeat(pre);
                        if hit {
                            s.push_str("LAADAAAKAAAVAAAAYLLLLAAALLLLLAAALLLL");
                        } else {
                            s.push_str("GGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGG");
                        }
                        s.push_str(&"G".repeat(suf));
                        let seq_r = parse_seq(&s);
                        let pk = pack_residues_5bit(&seq_r);
                        let len = u16::try_from(seq_r.len()).unwrap();
                        assert_eq!(
                            pat.is_match_packed(&pk, len),
                            pat.is_match(&seq_r),
                            "mismatch for {pat_str} at pre={pre}, suf={suf}, hit={hit}"
                        );
                    }
                }
            }
        }

        // 3. Verify extended `MotifCompositionBounds` (`max_len`, `min_charged_dekr`, `min_aliphatic`, `min_distinct_canon_classes`, `min_max_hydro_19_tenths`)
        let char_pat = PrositePattern::compile("[LIVM]-x(2)-[DE]-x(3)-[RK]").unwrap();
        let cb = char_pat.composition_bounds();
        assert_eq!(cb.min_len, 8);
        assert_eq!(cb.max_len, None);
        assert_eq!(cb.min_acidic, 1);
        assert_eq!(cb.min_basic, 1);
        assert_eq!(cb.min_charged_dekr, 2);
        assert_eq!(cb.min_distinct_canon_classes, 2);

        let both_pat = PrositePattern::compile("<M-x(2,5)-[RK]>").unwrap();
        assert_eq!(both_pat.composition_bounds().min_len, 4);
        assert_eq!(both_pat.composition_bounds().max_len, Some(7));

        let hydro_pat =
            PrositePattern::compile("[LIVMF](4)-[AVIL](3)-[LIVMF](5)-[AVIL](3)-[LIVMF](4)")
                .unwrap();
        let hb = hydro_pat.composition_bounds();
        assert_eq!(hb.min_aliphatic, 6);
        assert_eq!(hb.min_max_hydro_19_tenths, 13 * 19 + 6 * 18);
    }

    #[test]
    fn test_is_match_packed_subwindow_parity_across_all_alignments() {
        let full_seq = parse_seq(
            "ACDEFGHIKLMNPQRSTVWYCACAACACGHACDEFKDELMAAAARSTVWYCACAACACGHALIVMAADAAAKKDEL",
        );
        let packed = pack_residues_5bit(&full_seq);
        for pat_str in [
            "C-x(2,4)-C-x(3)-[LIVMFYWC]-x(8)-H-x(3,5)-H",
            "[LIVM]-x(2)-[DE]-x(3)-[RK]",
            "[LIVMFW](2)-x(1,3)-[AVIL](2)",
            "<M-x(1,4)-[RK]",
            "K-D-E-L>",
            "<M-A-A-A-A-R>",
        ] {
            let pat = PrositePattern::compile(pat_str).expect("compile motif");
            for start in 0..full_seq.len() {
                for end in start..=full_seq.len() {
                    let sub_slice = &full_seq[start..end];
                    let start_u16 = u16::try_from(start).unwrap();
                    let len_u16 = u16::try_from(end - start).unwrap();
                    assert_eq!(
                        pat.is_match_packed_subwindow(&packed, start_u16, len_u16),
                        pat.is_match(sub_slice),
                        "subwindow mismatch for {pat_str} at [{start}..{end})"
                    );
                }
            }
        }
    }

    #[test]
    fn test_motif_span_niche_and_packed_equivalence_across_lengths() {
        assert_eq!(core::mem::size_of::<Option<MotifSpan>>(), 4);

        let pat = PrositePattern::compile("C-x(2,4)-C").unwrap();
        let seq = parse_seq("AACGGCAACAGGGCA");
        let spans = pat.find_all_spans(&seq);
        assert_eq!(spans.len(), 3);
        assert_eq!((spans[0].start_pos.get(), spans[0].end_pos.get()), (3, 6));
        assert_eq!((spans[1].start_pos.get(), spans[1].end_pos.get()), (6, 9));
        assert_eq!((spans[2].start_pos.get(), spans[2].end_pos.get()), (9, 14));

        let fixed_pat = PrositePattern::compile("[ACDEFG]-x(2)-[HIKLMN]-[PQRSTV]").unwrap();
        let var_pat = PrositePattern::compile("[ACDEFG]-x(1,3)-[HIKLMN]").unwrap();
        let mut rng = 0x9E37_79B9_7F4A_7C15_u64;
        for len in 0..=40_usize {
            for _ in 0..64 {
                let centroid: Vec<Residue> = (0..len)
                    .map(|_| {
                        rng ^= rng << 13;
                        rng ^= rng >> 7;
                        rng ^= rng << 17;
                        Residue::ALL[usize::try_from(rng % 26).unwrap()]
                    })
                    .collect();
                let packed_c = pack_residues_5bit(&centroid);
                let c_len_u16 = u16::try_from(centroid.len()).unwrap();
                assert_eq!(
                    fixed_pat.is_match_packed(&packed_c, c_len_u16),
                    fixed_pat.is_match(&centroid)
                );
                assert_eq!(
                    var_pat.is_match_packed(&packed_c, c_len_u16),
                    var_pat.is_match(&centroid)
                );
            }
        }
    }

    #[test]
    fn test_shift_or_four_consecutive_optional_tokens() {
        let pat = PrositePattern::compile("A-x(0,1)-x(0,1)-x(0,1)-x(0,1)-B").unwrap();
        for matching in ["AB", "ACDB", "AB", "AWB", "AWYB", "AWYFB", "GGGGABGGGG"] {
            let seq = parse_seq(matching);
            let packed = pack_residues_5bit(&seq);
            let len_u16 = u16::try_from(seq.len()).unwrap();
            assert!(
                pat.is_match(&seq),
                "Expected A-x(0,1)-x(0,1)-x(0,1)-x(0,1)-B to match {matching}"
            );
            assert!(
                pat.is_match_packed(&packed, len_u16),
                "Expected packed Shift-Or to match {matching}"
            );
            assert!(
                pat.find_first(&seq).is_some(),
                "Expected find_first to locate match in {matching}"
            );
            assert!(
                !pat.find_all_spans(&seq).is_empty(),
                "Expected find_all_spans to locate match in {matching}"
            );
        }

        let too_far = parse_seq("ACDEFGB");
        let packed_far = pack_residues_5bit(&too_far);
        assert!(!pat.is_match(&too_far));
        assert!(!pat.is_match_packed(&packed_far, u16::try_from(too_far.len()).unwrap()));
    }
}
