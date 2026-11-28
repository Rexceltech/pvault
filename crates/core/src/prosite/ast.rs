//! Motif dialect, terminal anchor, quantifier, and composition bound AST types.

use super::{
    AaComposition, NonZeroU16, Residue, TeddyAnchorMasks, quantize_hydropathy_i8,
    quantize_net_charge_ph74_i8, quantize_pi_q_with_total, quantize_u8_sign_preserving,
};

/// Maximum number of top-level or inline alternation branches (`(A|B)`) supported in a single
/// [`PrositePattern`] (`INV-MOTIF-DIALECT-1`, `INV-MOTIF-MULTIBRANCH-GUARD-1`).
pub const MAX_MOTIF_BRANCHES: usize = 8;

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
    /// Foldseek 20-state 3Di structural alphabet motif (`A-[CE]-x(2,4)-{S}-Y`).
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

/// Closed 3-state topology implication derived from a motif's `(-45)`-spacer-bridged canonical-only
/// 19-residue Kyte-Doolittle window (`INV-MOTIF-HYDRO19-SPACER-BRIDGE-2`, `INV-DOMAIN-ADT-NICHE-0`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MotifTopologyImplication {
    /// Motif does not guarantee a 19-residue $\overline{\text{KD}}_{19} \ge 1.60$ window.
    #[default]
    None = 0,
    /// `min_len >= 19` and a 19-slot bridged canonical window has sum $\ge 304$ tenths:
    /// implies `tm_helices >= 1 || has_signal_peptide` (`(topology_q & 0x8F) != 0`).
    SignalPeptideOrTm = 1,
    /// Post-`34`-mandatory-residue suffix has mandatory length $\ge 19$ and a 19-slot bridged
    /// canonical window with sum $\ge 304$ tenths: unconditionally implies mature `tm_helices >= 1`.
    MatureTm = 2,
}

const _: () = assert!(core::mem::size_of::<Option<MotifTopologyImplication>>() == 1);

impl MotifTopologyImplication {
    #[inline]
    #[must_use]
    pub const fn implies_sp_or_tm(self) -> bool {
        !matches!(self, Self::None)
    }

    #[inline]
    #[must_use]
    pub const fn implies_mature_tm(self) -> bool {
        matches!(self, Self::MatureTm)
    }

    /// Weakest implication across `OR` alternation branches (`min`).
    #[inline]
    #[must_use]
    pub const fn min_with(self, other: Self) -> Self {
        if (self as u8) <= (other as u8) {
            self
        } else {
            other
        }
    }

    /// Strongest implication across `AND` conjuncts (`max`).
    #[inline]
    #[must_use]
    pub const fn max_with(self, other: Self) -> Self {
        if (self as u8) >= (other as u8) {
            self
        } else {
            other
        }
    }
}

/// Disjoint per-branch pH-invariant Bjellqvist electrostatic extremum counts over
/// `[D, E, U, C, Y, Neutral, H, K, R]` plus precomputed `BothTermini` upper quantized bounds
/// (`INV-MOTIF-BIOPHYS-TWO-SIDED-SOUNDNESS-3`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct BranchElectrostaticBounds {
    /// Mandatory minimum-charge residue counts `[D, E, U, C, Y, Neutral, H, K, R]` (sum == `branch.min_len <= 64`).
    pub min_charge_base: [u8; 9],
    /// Exact quantized `charge_q` upper bound when `anchors == TerminalAnchorSpec::BothTermini`.
    pub both_termini_max_charge_q: Option<i8>,
    /// Exact quantized `pi_q` upper bound when `anchors == TerminalAnchorSpec::BothTermini`.
    pub both_termini_max_pi_q: Option<u8>,
}

impl BranchElectrostaticBounds {
    /// Computes exact quantized `(min_charge_q, min_pi_q)` lower bounds for any sequence of length
    /// `<= max_len` matching this branch by filling unconstrained slots with `Asp` (`D`, global
    /// minimum side-chain charge at every $\text{pH} \in [0, 14]$). Returns `None` if `max_len`
    /// is smaller than this branch's mandatory length.
    #[must_use]
    pub fn lower_bounds_for_max_len(&self, max_len: u16) -> Option<(i8, u8)> {
        let base_len: u16 = self.min_charge_base.iter().map(|&c| u16::from(c)).sum();
        if max_len == 0 || max_len < base_len {
            return None;
        }
        let extra_asp = max_len - base_len;
        let mut counts = [0u16; 20];
        counts[Residue::D.as_usize()] =
            u16::from(self.min_charge_base[0]).saturating_add(extra_asp);
        counts[Residue::E.as_usize()] = u16::from(self.min_charge_base[1]);
        let sec_count = u16::from(self.min_charge_base[2]);
        counts[Residue::C.as_usize()] = u16::from(self.min_charge_base[3]);
        counts[Residue::Y.as_usize()] = u16::from(self.min_charge_base[4]);
        counts[Residue::A.as_usize()] = u16::from(self.min_charge_base[5]);
        counts[Residue::H.as_usize()] = u16::from(self.min_charge_base[6]);
        counts[Residue::K.as_usize()] = u16::from(self.min_charge_base[7]);
        counts[Residue::R.as_usize()] = u16::from(self.min_charge_base[8]);
        // Attach conservative minimum-charge termini (Thr N-term pKa=6.82, Default C-term pKa=3.55)
        // so `Q_lo(pH) <= Q(s; pH)` pointwise across all pH in [0, 14] (`INV-MOTIF-BIOPHYS-TWO-SIDED-SOUNDNESS-3`).
        let comp = AaComposition::from_raw_parts_with_sec(counts, sec_count, 0)
            .with_termini(Some(Residue::T), None);
        let tot = u32::from(max_len);
        Some((
            quantize_net_charge_ph74_i8(&comp, tot),
            quantize_pi_q_with_total(&comp, tot),
        ))
    }
}

/// Aggregated quantized whole-protein electrostatic (`NetChargePh74` & `IsoelectricPoint`) bounds
/// for a compiled [`super::PrositePattern`] (`INV-MOTIF-BIOPHYS-TWO-SIDED-SOUNDNESS-3`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct MotifElectrostaticBounds {
    pub min_charge_q: Option<i8>,
    pub max_charge_q: Option<i8>,
    pub min_pi_q: Option<u8>,
    pub max_pi_q: Option<u8>,
}

#[inline]
const fn min_u16(a: u16, b: u16) -> u16 {
    if a < b { a } else { b }
}

#[inline]
const fn max_u16(a: u16, b: u16) -> u16 {
    if a > b { a } else { b }
}

#[inline]
const fn opt_max_u16(a: Option<u16>, b: Option<u16>) -> Option<u16> {
    match (a, b) {
        (Some(x), Some(y)) => Some(max_u16(x, y)),
        _ => None,
    }
}

#[inline]
const fn opt_min_u16(a: Option<u16>, b: Option<u16>) -> Option<u16> {
    match (a, b) {
        (Some(x), Some(y)) => Some(min_u16(x, y)),
        (Some(x), None) => Some(x),
        (None, Some(y)) => Some(y),
        (None, None) => None,
    }
}

#[inline]
const fn opt_max_u32(a: Option<u32>, b: Option<u32>) -> Option<u32> {
    match (a, b) {
        (Some(x), Some(y)) => Some(if x > y { x } else { y }),
        _ => None,
    }
}

#[inline]
const fn opt_min_u32(a: Option<u32>, b: Option<u32>) -> Option<u32> {
    match (a, b) {
        (Some(x), Some(y)) => Some(if x < y { x } else { y }),
        (Some(x), None) => Some(x),
        (None, Some(y)) => Some(y),
        (None, None) => None,
    }
}

#[inline]
const fn opt_max_i8(a: Option<i8>, b: Option<i8>) -> Option<i8> {
    match (a, b) {
        (Some(x), Some(y)) => Some(if x > y { x } else { y }),
        _ => None,
    }
}

#[inline]
const fn opt_min_i8(a: Option<i8>, b: Option<i8>) -> Option<i8> {
    match (a, b) {
        (Some(x), Some(y)) => Some(if x < y { x } else { y }),
        (Some(x), None) => Some(x),
        (None, Some(y)) => Some(y),
        (None, None) => None,
    }
}

/// Compile-time two-sided lower and `BothTermini` upper bounds on sequence length, canonical amino
/// acid class counts, directed residue mass, bridged 19-residue hydropathy, and construct topology
/// (`INV-OPT-DOMAIN-BOUNDS`, `INV-MOTIF-BIOPHYS-PROJECTION`, `INV-MOTIF-BIOPHYS-TWO-SIDED-SOUNDNESS-3`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct MotifCompositionBounds {
    pub min_len: u16,
    /// Exact upper bound on sequence length when every branch is `BothTermini` (`^...$` / `<...>`).
    pub max_len: Option<u16>,
    /// Mandatory count of canonical-only (`allowed[20..26]` all `false`) positions.
    pub min_canon_len: u16,
    /// `true` iff every token in every branch forbids all non-canonical residue codes (`20..26`).
    pub all_tokens_canonical_only: bool,
    pub min_cys: u16,
    pub min_his: u16,
    pub min_pro: u16,
    pub min_gly: u16,
    pub min_trp_tyr: u16,
    pub min_aromatic: u16,
    pub min_acidic: u16,
    pub min_basic: u16,
    /// Mandatory `K|R` count (strong basic residues excluding `H`).
    pub min_lys_arg: u16,
    /// Mandatory `D|E|K|R` count (charged residues excluding `H`, exact numerator of `fcr`).
    pub min_charged_dekr: u16,
    /// Mandatory `A|V|I|L` count (aliphatic residues, positive terms of `ai`).
    pub min_aliphatic: u16,
    /// Lower bound (`0..=2`) on the number of distinct canonical residue classes required (`>= 2` implies `entropy > 0`).
    pub min_distinct_canon_classes: u8,
    /// `BothTermini` upper bounds on canonical amino acid class counts (`None` unless every branch is `BothTermini`).
    pub max_cys: Option<u16>,
    pub max_pro: Option<u16>,
    pub max_trp_tyr: Option<u16>,
    pub max_aromatic: Option<u16>,
    pub max_acidic: Option<u16>,
    pub max_basic: Option<u16>,
    pub max_charged_dekr: Option<u16>,
    pub max_aliphatic: Option<u16>,
    /// Exact quantized `gravy_q` upper bound when every branch is `BothTermini && all_tokens_canonical_only`.
    pub both_termini_max_gravy_q: Option<i8>,
    /// Directed floor lower bound on residue mass in tenths of a Dalton (excluding terminal $\text{H}_2\text{O}$).
    pub min_residue_mass_tenths_da: u32,
    /// Directed ceiling upper bound on residue mass in tenths of a Dalton when `BothTermini` (excluding terminal $\text{H}_2\text{O}$).
    pub max_residue_mass_tenths_da: Option<u32>,
    /// Worst-case lower bound on the 19-residue Kyte-Doolittle hydropathy sum in tenths (`-855..=855`, where `855 = 19 * 45`).
    pub min_max_hydro_19_tenths: i16,
    /// Worst-case lower bound on the 19-residue Kyte-Doolittle hydropathy sum in tenths when all non-mandatory
    /// `W/Y` positions inside the window take their minimum non-`W/Y` hydropathy (`-855..=855`).
    pub min_max_hydro_19_no_wy_tenths: i16,
    /// Maximum per-residue Kyte-Doolittle hydropathy drop in tenths (`0..=90`) within the best `no_wy` window
    /// when a position chooses `W` or `Y` instead of its minimum non-`W/Y` residue.
    pub max_wy_hydro_drop_tenths: i16,
    /// Closed 3-state topology implication (`None`, `SignalPeptideOrTm`, `MatureTm`).
    pub topology_implication: MotifTopologyImplication,
}

impl Default for MotifCompositionBounds {
    #[inline]
    fn default() -> Self {
        Self {
            min_len: 0,
            max_len: None,
            min_canon_len: 0,
            all_tokens_canonical_only: false,
            min_cys: 0,
            min_his: 0,
            min_pro: 0,
            min_gly: 0,
            min_trp_tyr: 0,
            min_aromatic: 0,
            min_acidic: 0,
            min_basic: 0,
            min_lys_arg: 0,
            min_charged_dekr: 0,
            min_aliphatic: 0,
            min_distinct_canon_classes: 0,
            max_cys: None,
            max_pro: None,
            max_trp_tyr: None,
            max_aromatic: None,
            max_acidic: None,
            max_basic: None,
            max_charged_dekr: None,
            max_aliphatic: None,
            both_termini_max_gravy_q: None,
            min_residue_mass_tenths_da: 0,
            max_residue_mass_tenths_da: None,
            min_max_hydro_19_tenths: -855,
            min_max_hydro_19_no_wy_tenths: -855,
            max_wy_hydro_drop_tenths: 0,
            topology_implication: MotifTopologyImplication::None,
        }
    }
}

impl MotifCompositionBounds {
    /// Returns `true` iff this motif guarantees `tm_helices >= 1 || has_signal_peptide`.
    #[inline]
    #[must_use]
    pub const fn implies_sp_or_tm(&self) -> bool {
        self.topology_implication.implies_sp_or_tm()
    }

    /// Returns `true` iff this motif unconditionally guarantees mature-chain `tm_helices >= 1`.
    #[inline]
    #[must_use]
    pub const fn implies_mature_tm(&self) -> bool {
        self.topology_implication.implies_mature_tm()
    }

    /// Returns the sound upper bound on quantized `ai_q` (`0..195`) when `BothTermini` caps
    /// aliphatic count and `min_canon_len > 0` (or `max_aliphatic == Some(0)`).
    #[inline]
    #[must_use]
    pub fn max_aliphatic_index_q(&self) -> Option<u8> {
        let max_a = self.max_aliphatic?;
        if max_a == 0 {
            return Some(0);
        }
        if self.min_canon_len == 0 {
            return None;
        }
        let max_ai = ((390.0_f32 * f32::from(max_a)) / f32::from(self.min_canon_len)).min(390.0);
        let q = quantize_u8_sign_preserving(max_ai + 1e-4, 0.5, 195);
        (q < 195).then_some(q)
    }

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

    /// Returns `true` if `comp` satisfies all mandatory lower and `BothTermini` upper residue-count
    /// bounds in $O(1)$ without running a 20-AA mass dot product.
    #[inline]
    #[must_use]
    pub fn is_satisfied_by(&self, comp: &AaComposition) -> bool {
        let tot = comp.total_len();
        if tot < u32::from(self.min_len) || self.max_len.is_some_and(|hi| tot > u32::from(hi)) {
            return false;
        }
        if self.min_canon_len > 0 && comp.canonical_len() < u32::from(self.min_canon_len) {
            return false;
        }
        let counts = comp.canonical_counts();
        let cys = counts[Residue::C.as_usize()];
        let his = counts[Residue::H.as_usize()];
        let pro = counts[Residue::P.as_usize()];
        let gly = counts[Residue::G.as_usize()];
        if cys < self.min_cys || his < self.min_his || pro < self.min_pro || gly < self.min_gly {
            return false;
        }
        let trp_tyr = counts[Residue::W.as_usize()].saturating_add(counts[Residue::Y.as_usize()]);
        let aromatic = trp_tyr.saturating_add(counts[Residue::F.as_usize()]);
        let acidic = counts[Residue::D.as_usize()].saturating_add(counts[Residue::E.as_usize()]);
        let lys_arg = counts[Residue::K.as_usize()].saturating_add(counts[Residue::R.as_usize()]);
        let charged_dekr = acidic.saturating_add(lys_arg);
        let basic = lys_arg.saturating_add(his);
        let aliphatic = counts[Residue::A.as_usize()]
            .saturating_add(counts[Residue::V.as_usize()])
            .saturating_add(counts[Residue::I.as_usize()])
            .saturating_add(counts[Residue::L.as_usize()]);
        if trp_tyr < self.min_trp_tyr
            || aromatic < self.min_aromatic
            || acidic < self.min_acidic
            || lys_arg < self.min_lys_arg
            || charged_dekr < self.min_charged_dekr
            || basic < self.min_basic
            || aliphatic < self.min_aliphatic
        {
            return false;
        }
        self.max_cys.is_none_or(|hi| cys <= hi)
            && self.max_pro.is_none_or(|hi| pro <= hi)
            && self.max_trp_tyr.is_none_or(|hi| trp_tyr <= hi)
            && self.max_aromatic.is_none_or(|hi| aromatic <= hi)
            && self.max_acidic.is_none_or(|hi| acidic <= hi)
            && self.max_basic.is_none_or(|hi| basic <= hi)
            && self.max_charged_dekr.is_none_or(|hi| charged_dekr <= hi)
            && self.max_aliphatic.is_none_or(|hi| aliphatic <= hi)
    }

    /// Evaluates [`Self::is_satisfied_by`] plus hoisted directed integer residue-mass bounds
    /// (`seq_mass_floor_tenths`, `seq_mass_ceil_tenths` computed once per sequence,
    /// `INV-MOTIF-BIOPHYS-TWO-SIDED-SOUNDNESS-3`).
    #[inline]
    #[must_use]
    pub fn is_satisfied_by_with_mass(
        &self,
        comp: &AaComposition,
        seq_mass_floor_tenths: u32,
        seq_mass_ceil_tenths: u32,
    ) -> bool {
        if seq_mass_floor_tenths < self.min_residue_mass_tenths_da
            || self
                .max_residue_mass_tenths_da
                .is_some_and(|hi| seq_mass_ceil_tenths > hi)
        {
            return false;
        }
        self.is_satisfied_by(comp)
    }

    /// Component-wise relaxation across `OR` alternation branches.
    #[inline]
    #[must_use]
    pub const fn min_with(self, other: Self) -> Self {
        Self {
            min_len: min_u16(self.min_len, other.min_len),
            max_len: opt_max_u16(self.max_len, other.max_len),
            min_canon_len: min_u16(self.min_canon_len, other.min_canon_len),
            all_tokens_canonical_only: self.all_tokens_canonical_only
                && other.all_tokens_canonical_only,
            min_cys: min_u16(self.min_cys, other.min_cys),
            min_his: min_u16(self.min_his, other.min_his),
            min_pro: min_u16(self.min_pro, other.min_pro),
            min_gly: min_u16(self.min_gly, other.min_gly),
            min_trp_tyr: min_u16(self.min_trp_tyr, other.min_trp_tyr),
            min_aromatic: min_u16(self.min_aromatic, other.min_aromatic),
            min_acidic: min_u16(self.min_acidic, other.min_acidic),
            min_basic: min_u16(self.min_basic, other.min_basic),
            min_lys_arg: min_u16(self.min_lys_arg, other.min_lys_arg),
            min_charged_dekr: min_u16(self.min_charged_dekr, other.min_charged_dekr),
            min_aliphatic: min_u16(self.min_aliphatic, other.min_aliphatic),
            min_distinct_canon_classes: if self.min_distinct_canon_classes
                < other.min_distinct_canon_classes
            {
                self.min_distinct_canon_classes
            } else {
                other.min_distinct_canon_classes
            },
            max_cys: opt_max_u16(self.max_cys, other.max_cys),
            max_pro: opt_max_u16(self.max_pro, other.max_pro),
            max_trp_tyr: opt_max_u16(self.max_trp_tyr, other.max_trp_tyr),
            max_aromatic: opt_max_u16(self.max_aromatic, other.max_aromatic),
            max_acidic: opt_max_u16(self.max_acidic, other.max_acidic),
            max_basic: opt_max_u16(self.max_basic, other.max_basic),
            max_charged_dekr: opt_max_u16(self.max_charged_dekr, other.max_charged_dekr),
            max_aliphatic: opt_max_u16(self.max_aliphatic, other.max_aliphatic),
            both_termini_max_gravy_q: opt_max_i8(
                self.both_termini_max_gravy_q,
                other.both_termini_max_gravy_q,
            ),
            min_residue_mass_tenths_da: if self.min_residue_mass_tenths_da
                < other.min_residue_mass_tenths_da
            {
                self.min_residue_mass_tenths_da
            } else {
                other.min_residue_mass_tenths_da
            },
            max_residue_mass_tenths_da: opt_max_u32(
                self.max_residue_mass_tenths_da,
                other.max_residue_mass_tenths_da,
            ),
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
            topology_implication: self
                .topology_implication
                .min_with(other.topology_implication),
        }
    }

    /// Component-wise tightening across conjunctive (`AND`) motif predicates (`INV-OPT-DOMAIN-BOUNDS`).
    #[inline]
    #[must_use]
    pub const fn max_with(self, other: Self) -> Self {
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
            min_len: max_u16(self.min_len, other.min_len),
            max_len: opt_min_u16(self.max_len, other.max_len),
            min_canon_len: max_u16(self.min_canon_len, other.min_canon_len),
            all_tokens_canonical_only: (self.max_len.is_some() && self.all_tokens_canonical_only)
                || (other.max_len.is_some() && other.all_tokens_canonical_only),
            min_cys: max_u16(self.min_cys, other.min_cys),
            min_his: max_u16(self.min_his, other.min_his),
            min_pro: max_u16(self.min_pro, other.min_pro),
            min_gly: max_u16(self.min_gly, other.min_gly),
            min_trp_tyr: max_u16(self.min_trp_tyr, other.min_trp_tyr),
            min_aromatic: max_u16(self.min_aromatic, other.min_aromatic),
            min_acidic: max_u16(self.min_acidic, other.min_acidic),
            min_basic: max_u16(self.min_basic, other.min_basic),
            min_lys_arg: max_u16(self.min_lys_arg, other.min_lys_arg),
            min_charged_dekr: max_u16(self.min_charged_dekr, other.min_charged_dekr),
            min_aliphatic: max_u16(self.min_aliphatic, other.min_aliphatic),
            min_distinct_canon_classes: if self.min_distinct_canon_classes
                > other.min_distinct_canon_classes
            {
                self.min_distinct_canon_classes
            } else {
                other.min_distinct_canon_classes
            },
            max_cys: opt_min_u16(self.max_cys, other.max_cys),
            max_pro: opt_min_u16(self.max_pro, other.max_pro),
            max_trp_tyr: opt_min_u16(self.max_trp_tyr, other.max_trp_tyr),
            max_aromatic: opt_min_u16(self.max_aromatic, other.max_aromatic),
            max_acidic: opt_min_u16(self.max_acidic, other.max_acidic),
            max_basic: opt_min_u16(self.max_basic, other.max_basic),
            max_charged_dekr: opt_min_u16(self.max_charged_dekr, other.max_charged_dekr),
            max_aliphatic: opt_min_u16(self.max_aliphatic, other.max_aliphatic),
            both_termini_max_gravy_q: opt_min_i8(
                self.both_termini_max_gravy_q,
                other.both_termini_max_gravy_q,
            ),
            min_residue_mass_tenths_da: if self.min_residue_mass_tenths_da
                > other.min_residue_mass_tenths_da
            {
                self.min_residue_mass_tenths_da
            } else {
                other.min_residue_mass_tenths_da
            },
            max_residue_mass_tenths_da: opt_min_u32(
                self.max_residue_mass_tenths_da,
                other.max_residue_mass_tenths_da,
            ),
            min_max_hydro_19_tenths: if self.min_max_hydro_19_tenths > other.min_max_hydro_19_tenths
            {
                self.min_max_hydro_19_tenths
            } else {
                other.min_max_hydro_19_tenths
            },
            min_max_hydro_19_no_wy_tenths,
            max_wy_hydro_drop_tenths,
            topology_implication: self
                .topology_implication
                .max_with(other.topology_implication),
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
