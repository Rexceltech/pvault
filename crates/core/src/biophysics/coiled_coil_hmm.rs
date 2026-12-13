//! Clean-room Delorenzi & Speed (2002) *Bioinformatics* 18(4):617–625 `MARCOIL-64` windowless
//! coiled-coil Hidden Markov Model with Berger et al. (1995) `PairCoil` / `McDonnell` et al. (2006)
//! `Paircoil2` / Trigg et al. (2011) `Multicoil2` (`d = 1, 3, 4`) block-gated pairwise MRF
//! potentials and exact Rabiner-scaled $O(L)$ Forward-Backward decoding.
//!
//! ## Architecture & Mathematical Guarantees
//! * **64 Hidden States & Exact Block-Gated Paircoil2 MRF (`INV-CC-MARCOIL-HMM-1`)**: State `0`
//!   (background, emission ratio `1.0`) plus 63 coiled-coil states partitioned into 9 contiguous
//!   heptad blocks × 7 registers `a..g` (`state(b, r) = 1 + 7 * b + r` for `b in 0..9`, `r in 0..7`):
//!   - Block `0` (`1..=7`): N-terminal entry residue (`zone 0`: 1st-order `u1`, zero pair terms).
//!   - Blocks `1..3` (`8..=21`): N-terminal turn (`zone 1`: `u1 * f1` for `d = 1`).
//!   - Block `3` (`22..=28`): 4th N-terminal residue (`zone 2`: `u1 * f1 * f3` for `d = 1, 3`).
//!   - Block `4` (`29..=35`): cyclic internal core heptad loop (`zone 3`: `u1 * f1 * f3 * f4`)
//!     with canonical continuation `MARCOIL_P_CORE`, exit `MARCOIL_P_EXIT = 0.05` to Block `5`
//!     (mean coiled-coil length `4 + 1/0.05 + 4 = 28 aa`), and non-canonical heptad phase
//!     discontinuity (`stutter`/`stammer`/`skip`) probability `MARCOIL_P_SHIFT = 1e-4` to each of
//!     the 6 other registers.
//!   - Blocks `5..9` (`36..=63`): 4-residue deterministic C-terminal exit turn (`zone 3`) returning
//!     from Block `8` (`57..=63`) back to background state `0`.
//! * **Provably Zero-FN Two-Stage Partition-Function Dominance Gate (`INV-CC-MARCOIL-PREGATE-2`)**:
//!   - Stage 1 evaluates a register-resident stack-only (`bg` + 5 × `[f32; 8]` SIMD blocks, zero
//!     heap/TLS writes) 36-state N-exact / C-collapsed Forward pass (`dom36`), keeping Blocks `0..4`
//!     (`zone 0, 1, 1, 2`) exact and collapsing Blocks `4..9` (which all share bit-identical
//!     `zone 3` emissions) into a single cyclic core block with entry scaled by
//!     `MARCOIL_DOM36_ENTRY_FACTOR = 1.25 > 1.015 * P_CORE^{-4}` and exact terminal mask
//!     `z_term_36 = bg + sum(b4)`. Because every emission is bit-identical in IEEE-754 `f32`
//!     (`MARCOIL_EMIT_RATIO_32` and `MARCOIL_PAIR_FACTOR_U8`),
//!     `Z_0(X) <= Z_64(X) <= Z_36(X)` holds strictly for every sequence of every length `L >= 14`.
//!   - Stage 2 applies the identical union bound `ln Z - L * ln(1 - p_init) < ln(2) - eps_gate(L)`
//!     to terminal-masked `ln Z_64(X)` before running the 64-state Backward pass.
//! * **Unified Posterior `a`/`d` Core Predicate (`INV-CC-MARCOIL-CORE-BALANCE-3`, `INV-CC-MARCOIL-PARITY-4`)**:
//!   Segment Crick (1953) / Lupas (1996) hydrophobic core validation, Harbury (1993) oligomerization
//!   classification, and `mark_coiled_coil_heptad_core_mask` all share the exact same posterior
//!   marginal predicate `post_a[t] + post_d[t] >= 0.50 * post_cc[t]`.

pub use super::coiled_coil_hmm_luts::MARCOIL_EMIT_RATIO_32;
use super::coiled_coil_hmm_luts::{
    MARCOIL_PAIR_FACTOR_BASE, MARCOIL_PAIR_FACTOR_STEP, MARCOIL_PAIR_FACTOR_U8,
    MARCOIL_PAIR_NEUTRAL_U8,
};
use super::composition::CoiledCoilOligomerState;
use crate::types::{ConstructSpan1, Residue};
use core::cell::RefCell;

/// Number of contiguous heptad blocks in the Delorenzi & Speed (2002) `MARCOIL` automaton.
pub const COILED_COIL_HMM_BLOCKS: usize = 9;

/// Block renormalization stride (`16` residues) for the Stage-1 `dom36` forward pass:
/// `max_em <= 13^16 = 6.7e17 << f32::MAX`, `bg` stays `~0.992` (`0.9995^16`),
/// eliminating 93.75% of serial FP divisions while keeping all 5 blocks register-resident.
const DOM36_RENORM_STRIDE: usize = 16;

/// Block renormalization stride (`4` residues) for the Stage-2 64-state Rabiner Forward-Backward
/// pass (`max_em^4 <= 1.5e6`, `min^4 >= 2.5e-10`), eliminating 75% of divisions and backward scalings.
const FWD64_RENORM_STRIDE: usize = 4;

/// Neutral 8-lane pair factor code (`[64; 8] -> [1.0; 8]`).
const PAIR_NEUTRAL_U8X8: [u8; 8] = [MARCOIL_PAIR_NEUTRAL_U8; 8];

/// Canonical 2-heptad (`2 × 7 = 14` aa) minimum called coiled-coil segment length
/// (Walshaw & Woolfson 2001; Delorenzi & Speed 2002 short coiled-coil minimum).
pub const COILED_COIL_MIN_SPAN_LEN: usize = 14;

/// Standard published Delorenzi & Speed (2002) posterior probability threshold (`P >= 0.50`)
/// for calling coiled-coil segments.
pub const MARCOIL_POSTERIOR_THRESHOLD: f32 = 0.50;

/// Background-to-Block-0 initiation probability (`p_init = 0.0005`, split uniformly as
/// `p_init / 7` across all 7 entry heptad phases `a..g`; frozen via 5-fold CV on `CoCoNat`
/// `training`).
pub const MARCOIL_P_INIT: f32 = 0.0005;

/// Background self-loop transition probability (`1 - p_init = 0.9995`).
const MARCOIL_P_BG_STAY: f32 = 1.0 - MARCOIL_P_INIT;

/// Per-register entry probability from background state `0` into Block `0` (`p_init / 7`).
const MARCOIL_P_ENTER_EACH: f32 = MARCOIL_P_INIT / 7.0;

/// Group 5 core exit probability into C-terminal turn Group 6 (`t = 0.05`, giving canonical
/// mean coiled-coil length `4 + 1 / 0.05 + 4 = 28` residues).
pub const MARCOIL_P_EXIT: f32 = 0.05;

/// Group 5 non-canonical heptad phase discontinuity probability (`r = 1e-4`) to each of the
/// 6 non-sequential registers, modeling stutters (`+4`), stammers (`+3`), and skips (`+1`).
pub const MARCOIL_P_SHIFT: f32 = 0.0001;

/// Group 5 canonical heptad continuation probability (`1 - p_exit - 6 * p_shift = 0.9494`).
const MARCOIL_P_CORE: f32 = 1.0 - MARCOIL_P_EXIT - 6.0 * MARCOIL_P_SHIFT;

/// Incremental canonical continuation weight above uniform `MARCOIL_P_SHIFT` inside Block `4`.
const MARCOIL_CONT_DELTA: f32 = MARCOIL_P_CORE - MARCOIL_P_SHIFT;

/// Exact path-weight dominance multiplier `1.25 > 1.015 * P_CORE^{-4} = 1.2308564` for the
/// Stage-1 36-state N-exact / C-collapsed Forward pre-gate, strictly dominating both interior
/// runs (`P_CORE^{-4} = 1.2308564`) and up to 5 C-terminal exit-block preimages
/// (`1 + P_EXIT * sum_{k=1..=4} P_CORE^{-k} = 1.2281069`).
const MARCOIL_DOM36_ENTRY_FACTOR: f32 = 1.25;

/// Boosted per-register entry probability in the Stage-1 36-state dominance Forward pass.
const MARCOIL_DOM36_P_ENTER_EACH: f32 = MARCOIL_P_ENTER_EACH * MARCOIL_DOM36_ENTRY_FACTOR;

/// Maximum per-thread retained sequence capacity in the reusable `thread_local!` HMM workspace
/// (`2,048` aa `~788 KiB` max per thread); giant chains (`> 2,048` aa) grow on demand without
/// truncation and release excess capacity immediately after decoding.
const WORKSPACE_RETAIN_MAX_LEN: usize = 2_048;

/// Block size (`16` residues) for overflow/underflow-proof `f64` scaling-sum log accumulation.
const LOG_NORM_BLOCK_LEN: usize = 16;

/// 5-bit residue code bitmask for canonical hydrophobic coiled-coil core residues
/// `{F, I, L, M, V, Y}` plus IUPAC `J` (`Xle = Ile/Leu`, code `22`).
const CC_CORE_HYDRO_WITH_J_MASK: u32 =
    (1 << 4) | (1 << 7) | (1 << 9) | (1 << 10) | (1 << 17) | (1 << 19) | (1 << 22);

/// Closed 7-variant coiled-coil heptad repeat register (`a..g`, `size_of == 1`, `Option` niche `== 1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum HeptadRegister {
    #[default]
    A = 0,
    B = 1,
    C = 2,
    D = 3,
    E = 4,
    F = 5,
    G = 6,
}

const _: () = assert!(core::mem::size_of::<HeptadRegister>() == 1);
const _: () = assert!(core::mem::size_of::<Option<HeptadRegister>>() == 1);

impl HeptadRegister {
    /// All 7 canonical heptad registers in cyclic order `[A, B, C, D, E, F, G]`.
    pub const ALL: [Self; 7] = [
        Self::A,
        Self::B,
        Self::C,
        Self::D,
        Self::E,
        Self::F,
        Self::G,
    ];

    /// Returns `true` iff this register is an inward-facing hydrophobic core position (`a` or `d`).
    #[inline]
    #[must_use]
    pub const fn is_core_ad(self) -> bool {
        matches!(self, Self::A | Self::D)
    }

    /// Returns the canonical next heptad register `(r + 1) % 7`.
    #[inline]
    #[must_use]
    pub const fn next(self) -> Self {
        Self::ALL[(self as usize + 1) % 7]
    }

    /// Returns the canonical previous heptad register `(r + 6) % 7`.
    #[inline]
    #[must_use]
    pub const fn prev(self) -> Self {
        Self::ALL[(self as usize + 6) % 7]
    }

    /// Zero-based register index `0..7`.
    #[inline]
    #[must_use]
    pub const fn as_usize(self) -> usize {
        self as usize
    }
}

/// Cohesive decoded coiled-coil domain descriptor emitted by the 64-state `MARCOIL` MRF-HMM.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct CoiledCoilSegment {
    /// Inclusive 0-based start residue index.
    pub start_0based: usize,
    /// Exclusive 0-based end residue index (`>= start_0based + COILED_COIL_MIN_SPAN_LEN`).
    pub end_0based_excl: usize,
    /// Peak per-residue coiled-coil posterior probability within the segment (`[0.50, 1.0]`).
    pub peak_posterior: f32,
    /// Saturating count of internal non-canonical MAP register transitions (stutters/stammers/skips).
    pub heptad_stutters: u8,
    /// Harbury et al. (1993) heptad `a`/`d` `{I, V, L, N}` packing oligomerization state
    /// (`ParallelDimer`, `Trimer`, or `Tetramer`).
    pub oligomer_state: Option<CoiledCoilOligomerState>,
}

impl CoiledCoilSegment {
    /// Segment length in residues.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.end_0based_excl.saturating_sub(self.start_0based)
    }

    /// Returns `true` if the segment is empty (never true for validated emitted segments).
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.end_0based_excl <= self.start_0based
    }

    /// Converts to a 1-based inclusive [`ConstructSpan1`] clamped to `max_len_u16`.
    #[inline]
    #[must_use]
    pub fn to_construct_span1(&self, max_len_u16: u16) -> Option<ConstructSpan1> {
        let cap = usize::from(max_len_u16);
        let s = self.start_0based.min(cap);
        let e = self.end_0based_excl.min(cap);
        if e <= s {
            return None;
        }
        let s1 = u16::try_from(s.saturating_add(1)).ok()?;
        let e1 = u16::try_from(e).ok()?;
        ConstructSpan1::from_raw_1based(s1, e1)
    }
}

/// Borrowed zero-copy view over a decoded [`CoiledCoilHmmWorkspace`].
#[derive(Copy, Clone, Debug)]
pub struct CoiledCoilDecodeResult<'a> {
    pub segments: &'a [CoiledCoilSegment],
    pub post_cc: &'a [f32],
    pub post_a: &'a [f32],
    pub post_d: &'a [f32],
    pub best_reg: &'a [HeptadRegister],
}

/// SIMD-friendly 8-lane padded state vector for the 64-state `MARCOIL` automaton (`bg` + 9 blocks
/// × 8 lanes with lane `7 == 0.0_f32`), enabling branchless AVX2/`simd128` cyclic shifts and FMAs
/// with zero `% 7` modulo arithmetic.
#[derive(Copy, Clone, Debug, Default)]
struct HmmState64 {
    bg: f32,
    blocks: [[f32; 8]; COILED_COIL_HMM_BLOCKS],
}

/// Reusable flat-slab scratch workspace for zero-allocation repeated 64-state `MARCOIL` MRF-HMM
/// decoding (`INV-CC-MARCOIL-MEM-6`).
#[derive(Clone, Debug, Default)]
pub struct CoiledCoilHmmWorkspace {
    em_zones: Vec<[[f32; 8]; 4]>,
    alpha: Vec<HmmState64>,
    scales: Vec<f32>,
    post_cc: Vec<f32>,
    post_a: Vec<f32>,
    post_d: Vec<f32>,
    best_reg: Vec<HeptadRegister>,
    segments: Vec<CoiledCoilSegment>,
}

/// Unified sequence-element trait allowing identical bit-exact HMM decoding over both
/// `&[Residue]` and unpacked 5-bit `[u8]` buffers without code duplication.
trait HmmSeqElem: Copy {
    fn code_5bit(self) -> u8;
}

impl HmmSeqElem for Residue {
    #[inline]
    fn code_5bit(self) -> u8 {
        self.as_u8() & 0x1F
    }
}

impl HmmSeqElem for u8 {
    #[inline]
    fn code_5bit(self) -> u8 {
        self & 0x1F
    }
}

/// Canonical Harbury et al. (1993) *Science* 262:1401–1407 heptad `a`/`d` `{I, V, L, N}` packing
/// oligomerization accumulator tracking `Ile` (`i_at_d`) and `Val` (`v_at_d`) separately at heptad
/// `d` so `GCN4-pLI` (`a=L, d=I` -> `Tetramer`) and `GCN4-pLV` (`a=L, d=V` -> `Trimer`) are
/// distinguished accurately.
#[derive(Copy, Clone, Debug, Default)]
struct HarburyCoreCounts {
    iv_at_a: u16,
    l_at_a: u16,
    n_at_a: u16,
    i_at_d: u16,
    v_at_d: u16,
    l_at_d: u16,
}

impl HarburyCoreCounts {
    #[inline]
    fn record(&mut self, code: u8, is_a: bool) {
        if is_a {
            match code {
                7 | 17 => self.iv_at_a = self.iv_at_a.saturating_add(1),
                9 => self.l_at_a = self.l_at_a.saturating_add(1),
                11 => self.n_at_a = self.n_at_a.saturating_add(1),
                _ => {}
            }
        } else {
            match code {
                7 => self.i_at_d = self.i_at_d.saturating_add(1),
                17 => self.v_at_d = self.v_at_d.saturating_add(1),
                9 => self.l_at_d = self.l_at_d.saturating_add(1),
                _ => {}
            }
        }
    }

    #[inline]
    const fn classify(self) -> Option<CoiledCoilOligomerState> {
        let iv_at_d = self.i_at_d.saturating_add(self.v_at_d);
        if self.n_at_a >= 1 && self.l_at_d >= iv_at_d {
            return Some(CoiledCoilOligomerState::ParallelDimer);
        }
        let a_beta = self.iv_at_a > self.l_at_a;
        let d_leu = self.l_at_d > iv_at_d;
        let d_beta = iv_at_d > self.l_at_d;
        let a_leu = self.l_at_a > self.iv_at_a;
        if a_beta && d_leu {
            Some(CoiledCoilOligomerState::ParallelDimer)
        } else if a_leu && d_beta {
            if self.i_at_d > self.v_at_d {
                Some(CoiledCoilOligomerState::Tetramer)
            } else {
                Some(CoiledCoilOligomerState::Trimer)
            }
        } else if a_beta && d_beta {
            Some(CoiledCoilOligomerState::Trimer)
        } else if (self.iv_at_a.saturating_add(self.l_at_a) >= 2)
            && (iv_at_d.saturating_add(self.l_at_d) >= 2)
        {
            Some(CoiledCoilOligomerState::ParallelDimer)
        } else {
            None
        }
    }
}

/// Unified posterior `a`/`d` heptad core position predicate (`INV-CC-MARCOIL-CORE-BALANCE-3`):
/// shared identically by segment validation, Harbury oligomerization, and
/// `mark_coiled_coil_heptad_core_mask`.
#[inline]
#[must_use]
pub const fn is_unified_heptad_ad_core(post_a: f32, post_d: f32, post_cc: f32) -> bool {
    post_a + post_d >= 0.50 * post_cc
}

#[inline]
const fn is_core_hydro_code(code: u8) -> bool {
    ((CC_CORE_HYDRO_WITH_J_MASK >> (code & 0x1F)) & 1) != 0
}

#[inline]
const fn load_emit_f32x8(code: u8) -> [f32; 8] {
    let u = MARCOIL_EMIT_RATIO_32[code as usize];
    [u[0], u[1], u[2], u[3], u[4], u[5], u[6], 0.0]
}

#[inline]
fn decode_pair_u8x8(raw: [u8; 8]) -> [f32; 8] {
    [
        MARCOIL_PAIR_FACTOR_BASE + f32::from(raw[0]) * MARCOIL_PAIR_FACTOR_STEP,
        MARCOIL_PAIR_FACTOR_BASE + f32::from(raw[1]) * MARCOIL_PAIR_FACTOR_STEP,
        MARCOIL_PAIR_FACTOR_BASE + f32::from(raw[2]) * MARCOIL_PAIR_FACTOR_STEP,
        MARCOIL_PAIR_FACTOR_BASE + f32::from(raw[3]) * MARCOIL_PAIR_FACTOR_STEP,
        MARCOIL_PAIR_FACTOR_BASE + f32::from(raw[4]) * MARCOIL_PAIR_FACTOR_STEP,
        MARCOIL_PAIR_FACTOR_BASE + f32::from(raw[5]) * MARCOIL_PAIR_FACTOR_STEP,
        MARCOIL_PAIR_FACTOR_BASE + f32::from(raw[6]) * MARCOIL_PAIR_FACTOR_STEP,
        MARCOIL_PAIR_FACTOR_BASE + f32::from(raw[7]) * MARCOIL_PAIR_FACTOR_STEP,
    ]
}

#[inline]
fn mul8(a: [f32; 8], b: [f32; 8]) -> [f32; 8] {
    [
        a[0] * b[0],
        a[1] * b[1],
        a[2] * b[2],
        a[3] * b[3],
        a[4] * b[4],
        a[5] * b[5],
        a[6] * b[6],
        a[7] * b[7],
    ]
}

#[inline]
fn scale8(a: [f32; 8], s: f32) -> [f32; 8] {
    [
        a[0] * s,
        a[1] * s,
        a[2] * s,
        a[3] * s,
        a[4] * s,
        a[5] * s,
        a[6] * s,
        0.0,
    ]
}

#[inline]
const fn rot_right7(v: [f32; 8]) -> [f32; 8] {
    [v[6], v[0], v[1], v[2], v[3], v[4], v[5], 0.0]
}

#[inline]
const fn rot_left7(v: [f32; 8]) -> [f32; 8] {
    [v[1], v[2], v[3], v[4], v[5], v[6], v[0], 0.0]
}

#[inline]
fn sum7(v: [f32; 8]) -> f32 {
    (v[0] + v[1]) + (v[2] + v[3]) + (v[4] + v[5]) + v[6]
}

#[inline]
fn dot7(a: [f32; 8], b: [f32; 8]) -> f32 {
    (a[0] * b[0] + a[1] * b[1])
        + (a[2] * b[2] + a[3] * b[3])
        + (a[4] * b[4] + a[5] * b[5])
        + a[6] * b[6]
}

#[inline]
fn core_forward_combine8(
    prev_b3_rot: [f32; 8],
    prev_b4_rot: [f32; 8],
    core_shift: f32,
) -> [f32; 8] {
    [
        prev_b3_rot[0] + prev_b4_rot[0] * MARCOIL_CONT_DELTA + core_shift,
        prev_b3_rot[1] + prev_b4_rot[1] * MARCOIL_CONT_DELTA + core_shift,
        prev_b3_rot[2] + prev_b4_rot[2] * MARCOIL_CONT_DELTA + core_shift,
        prev_b3_rot[3] + prev_b4_rot[3] * MARCOIL_CONT_DELTA + core_shift,
        prev_b3_rot[4] + prev_b4_rot[4] * MARCOIL_CONT_DELTA + core_shift,
        prev_b3_rot[5] + prev_b4_rot[5] * MARCOIL_CONT_DELTA + core_shift,
        prev_b3_rot[6] + prev_b4_rot[6] * MARCOIL_CONT_DELTA + core_shift,
        0.0,
    ]
}

#[inline]
fn add8(a: [f32; 8], b: [f32; 8]) -> [f32; 8] {
    [
        a[0] + b[0],
        a[1] + b[1],
        a[2] + b[2],
        a[3] + b[3],
        a[4] + b[4],
        a[5] + b[5],
        a[6] + b[6],
        0.0,
    ]
}

/// Fast branch-minimal interior (`t >= 4`) emission-zone evaluator using caller-maintained
/// sliding residue codes `(c0, c1, c3, c4)` — eliminates 3 per-residue index bounds checks
/// and collapses 4 canonicality guards into one bit-OR check.
#[inline]
fn compute_em_zones_interior(c0: u8, c1: u8, c3: u8, c4: u8) -> [[f32; 8]; 4] {
    let u1 = load_emit_f32x8(c0);
    if (c0 | c1 | c3 | c4) < 20 {
        let a = usize::from(c0);
        let z1 = mul8(
            u1,
            decode_pair_u8x8(MARCOIL_PAIR_FACTOR_U8[0][usize::from(c1) * 20 + a]),
        );
        let z2 = mul8(
            z1,
            decode_pair_u8x8(MARCOIL_PAIR_FACTOR_U8[1][usize::from(c3) * 20 + a]),
        );
        let z3 = mul8(
            z2,
            decode_pair_u8x8(MARCOIL_PAIR_FACTOR_U8[2][usize::from(c4) * 20 + a]),
        );
        return [u1, z1, z2, z3];
    }
    if c0 >= 20 {
        return [u1, u1, u1, u1];
    }
    let a = usize::from(c0);
    let raw1 = if c1 < 20 {
        MARCOIL_PAIR_FACTOR_U8[0][usize::from(c1) * 20 + a]
    } else {
        PAIR_NEUTRAL_U8X8
    };
    let raw3 = if c3 < 20 {
        MARCOIL_PAIR_FACTOR_U8[1][usize::from(c3) * 20 + a]
    } else {
        PAIR_NEUTRAL_U8X8
    };
    let raw4 = if c4 < 20 {
        MARCOIL_PAIR_FACTOR_U8[2][usize::from(c4) * 20 + a]
    } else {
        PAIR_NEUTRAL_U8X8
    };
    let z1 = mul8(u1, decode_pair_u8x8(raw1));
    let z2 = mul8(z1, decode_pair_u8x8(raw3));
    let z3 = mul8(z2, decode_pair_u8x8(raw4));
    [u1, z1, z2, z3]
}

/// Computes the 4 exact block-gated `Paircoil2`/`Multicoil2` (`d = 1, 3, 4`) MRF emission ratio
/// vectors `[zone 0, zone 1, zone 2, zone 3]` at sequence position `t` in SIMD-friendly `[f32; 8]`
/// layout (lane `7 == 0.0_f32`), with zero gathers and zero `f32::exp()` calls:
/// - `zone 0` (Block `0`): 1st-order `u1` only (`0` pair terms)
/// - `zone 1` (Blocks `1, 2`): `u1 * f1` (`d = 1`)
/// - `zone 2` (Block `3`): `u1 * f1 * f3` (`d = 1, 3`)
/// - `zone 3` (Blocks `4..8`): `u1 * f1 * f3 * f4` (`d = 1, 3, 4`)
#[cfg(test)]
#[inline]
fn compute_em_zones_at<T: HmmSeqElem>(seq: &[T], t: usize) -> [[f32; 8]; 4] {
    let c0 = seq[t].code_5bit();
    let c1 = if t >= 1 { seq[t - 1].code_5bit() } else { 31 };
    let c3 = if t >= 3 { seq[t - 3].code_5bit() } else { 31 };
    let c4 = if t >= 4 { seq[t - 4].code_5bit() } else { 31 };
    compute_em_zones_interior(c0, c1, c3, c4)
}

/// Length-proportional union-bound safety margin `ln(2) - (1e-5 + 5e-7 * L)` strictly dominating
/// worst-case `O(L * eps_f32)` renormalization drift through `L = 65,535`.
#[inline]
fn dominance_gate_threshold(seq_len: usize) -> f64 {
    let margin = 1.0e-5 + 5.0e-7 * (seq_len as f64);
    core::f64::consts::LN_2 - margin
}

/// Exact `f64` baseline log-weight `L * ln(f64::from(MARCOIL_P_BG_STAY))` matching
/// the `f32` transition constant used in both Stage-1 and Stage-2 Forward passes.
#[inline]
fn all_bg_log_weight(seq_len: usize) -> f64 {
    let len_f64 = seq_len as f64;
    len_f64 * f64::from(MARCOIL_P_BG_STAY).ln()
}

/// Stage-1 stack-only (register-resident `[f32; 8]` blocks, zero heap/TLS writes) 36-state
/// N-exact / C-collapsed Forward dominance pass (`INV-CC-MARCOIL-PREGATE-2`), returning
/// `ln Z_36(X) - L * ln(1 - p_init)` (or `f64::INFINITY` on non-finite scaling so the caller
/// safely falls through to Stage 2).
///
/// Keeps Blocks `0..4` (`b = 0, 1, 2, 3`, `zone 0, 1, 1, 2`) exact and collapses Blocks `4..9`
/// (all sharing `zone 3`) into cyclic Block `4` with entry boosted by
/// `MARCOIL_DOM36_ENTRY_FACTOR = 1.25` and exact terminal mask `z_term_36 = bg + sum(b4)`.
fn stage1_dom36_log_partition_excess<T: HmmSeqElem>(seq: &[T]) -> f64 {
    if seq.is_empty() {
        return 0.0;
    }
    let u0 = load_emit_f32x8(seq[0].code_5bit());
    let mut bg = MARCOIL_P_BG_STAY;
    let mut b0 = scale8(u0, MARCOIL_DOM36_P_ENTER_EACH);
    let mut b1 = [0.0_f32; 8];
    let mut b2 = [0.0_f32; 8];
    let mut b3 = [0.0_f32; 8];
    let mut b4 = [0.0_f32; 8];

    let mut log_z = 0.0_f64;
    let mut prod_s = 1.0_f64;
    let mut norm_cnt = 0usize;

    let mut c4 = 31u8;
    let mut c3 = 31u8;
    let mut c2 = 31u8;
    let mut c1 = seq[0].code_5bit();

    for (idx, &elem) in seq[1..].iter().enumerate() {
        let t = idx + 1;
        let c0 = elem.code_5bit();
        let [em0, em1, em2, em3] = compute_em_zones_interior(c0, c1, c3, c4);
        c4 = c3;
        c3 = c2;
        c2 = c1;
        c1 = c0;

        let core_sum = sum7(b4);
        let next_bg = bg * MARCOIL_P_BG_STAY + core_sum * MARCOIL_P_EXIT;
        let p0_enter = bg * MARCOIL_DOM36_P_ENTER_EACH;
        let core_shift = core_sum * MARCOIL_P_SHIFT;

        let r0 = rot_right7(b0);
        let r1 = rot_right7(b1);
        let r2 = rot_right7(b2);
        let r3 = rot_right7(b3);
        let r4 = rot_right7(b4);

        bg = next_bg;
        b0 = scale8(em0, p0_enter);
        b1 = mul8(r0, em1);
        b2 = mul8(r1, em1);
        b3 = mul8(r2, em2);
        b4 = mul8(core_forward_combine8(r3, r4, core_shift), em3);

        if (t & (DOM36_RENORM_STRIDE - 1)) == (DOM36_RENORM_STRIDE - 1) {
            let vsum = add8(add8(b0, b1), add8(b2, add8(b3, b4)));
            let st = bg + sum7(vsum);
            if !(st > 0.0 && st.is_finite()) {
                return f64::INFINITY;
            }
            let inv = 1.0_f32 / st;
            bg *= inv;
            b0 = scale8(b0, inv);
            b1 = scale8(b1, inv);
            b2 = scale8(b2, inv);
            b3 = scale8(b3, inv);
            b4 = scale8(b4, inv);
            prod_s *= f64::from(st);
            norm_cnt += 1;
            if norm_cnt == LOG_NORM_BLOCK_LEN {
                if !(prod_s > 0.0 && prod_s.is_finite()) {
                    return f64::INFINITY;
                }
                log_z += prod_s.ln();
                prod_s = 1.0_f64;
                norm_cnt = 0;
            }
        }
    }

    if norm_cnt > 0 {
        if !(prod_s > 0.0 && prod_s.is_finite()) {
            return f64::INFINITY;
        }
        log_z += prod_s.ln();
    }

    let z_term = bg + sum7(b4);
    if !(z_term > 0.0 && z_term.is_finite()) {
        return f64::INFINITY;
    }
    log_z + f64::from(z_term).ln() - all_bg_log_weight(seq.len())
}

/// Evaluates one forward step of the 64-state block-gated `MARCOIL` MRF-HMM from `prev` into
/// `cur` using branchless 8-lane SIMD block operations (zero `% 7` modulo).
#[inline]
fn forward_step_64(prev: &HmmState64, zones: &[[f32; 8]; 4], cur: &mut HmmState64) {
    let [em0, em1, em2, em3] = *zones;
    cur.bg = prev.bg * MARCOIL_P_BG_STAY + sum7(prev.blocks[8]);

    let p0_enter = prev.bg * MARCOIL_P_ENTER_EACH;
    let core_sum = sum7(prev.blocks[4]);
    let core_shift = core_sum * MARCOIL_P_SHIFT;

    let r0 = rot_right7(prev.blocks[0]);
    let r1 = rot_right7(prev.blocks[1]);
    let r2 = rot_right7(prev.blocks[2]);
    let r3 = rot_right7(prev.blocks[3]);
    let r4 = rot_right7(prev.blocks[4]);
    let r5 = rot_right7(prev.blocks[5]);
    let r6 = rot_right7(prev.blocks[6]);
    let r7 = rot_right7(prev.blocks[7]);

    cur.blocks[0] = scale8(em0, p0_enter);
    cur.blocks[1] = mul8(r0, em1);
    cur.blocks[2] = mul8(r1, em1);
    cur.blocks[3] = mul8(r2, em2);
    cur.blocks[4] = mul8(core_forward_combine8(r3, r4, core_shift), em3);
    cur.blocks[5] = mul8(scale8(r4, MARCOIL_P_EXIT), em3);
    cur.blocks[6] = mul8(r5, em3);
    cur.blocks[7] = mul8(r6, em3);
    cur.blocks[8] = mul8(r7, em3);
}

#[inline]
fn state64_sum(state: &HmmState64) -> f32 {
    state.bg
        + sum7(state.blocks[0])
        + sum7(state.blocks[1])
        + sum7(state.blocks[2])
        + sum7(state.blocks[3])
        + sum7(state.blocks[4])
        + sum7(state.blocks[5])
        + sum7(state.blocks[6])
        + sum7(state.blocks[7])
        + sum7(state.blocks[8])
}

#[inline]
fn state64_scale_in_place(state: &mut HmmState64, factor: f32) {
    state.bg *= factor;
    for blk in &mut state.blocks {
        *blk = scale8(*blk, factor);
    }
}

/// Evaluates one backward step of the 64-state block-gated `MARCOIL` MRF-HMM from `beta_next`
/// (at `t`) into `beta_cur` (at `t - 1`), applying `scale_prev` only on block-normalized steps.
#[inline]
fn backward_step_64(
    beta_next: &HmmState64,
    zones_next: &[[f32; 8]; 4],
    scale_prev: f32,
    beta_cur: &mut HmmState64,
) {
    let [em0, em1, em2, em3] = *zones_next;

    let enter_acc = dot7(beta_next.blocks[0], em0);
    let core_w = mul8(beta_next.blocks[4], em3);
    let core_shift_sum = sum7(core_w) * MARCOIL_P_SHIFT;
    let b0_next = beta_next.bg;

    let w1 = rot_left7(mul8(beta_next.blocks[1], em1));
    let w2 = rot_left7(mul8(beta_next.blocks[2], em1));
    let w3 = rot_left7(mul8(beta_next.blocks[3], em2));
    let w4 = rot_left7(core_w);
    let w5 = rot_left7(mul8(beta_next.blocks[5], em3));
    let w6 = rot_left7(mul8(beta_next.blocks[6], em3));
    let w7 = rot_left7(mul8(beta_next.blocks[7], em3));
    let w8 = rot_left7(mul8(beta_next.blocks[8], em3));

    beta_cur.bg = MARCOIL_P_BG_STAY * b0_next + MARCOIL_P_ENTER_EACH * enter_acc;
    beta_cur.blocks[0] = w1;
    beta_cur.blocks[1] = w2;
    beta_cur.blocks[2] = w3;
    beta_cur.blocks[3] = w4;
    beta_cur.blocks[4] = [
        MARCOIL_CONT_DELTA * w4[0] + core_shift_sum + MARCOIL_P_EXIT * w5[0],
        MARCOIL_CONT_DELTA * w4[1] + core_shift_sum + MARCOIL_P_EXIT * w5[1],
        MARCOIL_CONT_DELTA * w4[2] + core_shift_sum + MARCOIL_P_EXIT * w5[2],
        MARCOIL_CONT_DELTA * w4[3] + core_shift_sum + MARCOIL_P_EXIT * w5[3],
        MARCOIL_CONT_DELTA * w4[4] + core_shift_sum + MARCOIL_P_EXIT * w5[4],
        MARCOIL_CONT_DELTA * w4[5] + core_shift_sum + MARCOIL_P_EXIT * w5[5],
        MARCOIL_CONT_DELTA * w4[6] + core_shift_sum + MARCOIL_P_EXIT * w5[6],
        0.0,
    ];
    beta_cur.blocks[5] = w6;
    beta_cur.blocks[6] = w7;
    beta_cur.blocks[7] = w8;
    beta_cur.blocks[8] = [
        b0_next, b0_next, b0_next, b0_next, b0_next, b0_next, b0_next, 0.0,
    ];

    if scale_prev.to_bits() != 1.0_f32.to_bits() {
        state64_scale_in_place(beta_cur, scale_prev);
    }
}

/// Computes normalized coiled-coil, `a`-register, `d`-register posteriors and MAP heptad register
/// at position `t` directly from `alpha[t]` and `beta[t]`.
#[inline]
fn compute_position_posteriors(
    alpha_t: &HmmState64,
    beta_t: &HmmState64,
) -> (f32, f32, f32, HeptadRegister) {
    let g0 = alpha_t.bg * beta_t.bg;
    let mut rmass = [0.0_f32; 8];
    for b in 0..COILED_COIL_HMM_BLOCKS {
        let p = mul8(alpha_t.blocks[b], beta_t.blocks[b]);
        for r in 0..7 {
            rmass[r] += p[r];
        }
    }
    let cc_mass = sum7(rmass);
    let gtot = g0 + cc_mass;
    if !(gtot > 0.0 && gtot.is_finite()) {
        return (0.0, 0.0, 0.0, HeptadRegister::A);
    }
    let inv_g = 1.0_f32 / gtot;
    let p_cc = (cc_mass * inv_g).clamp(0.0, 1.0);
    let p_a = (rmass[0] * inv_g).clamp(0.0, 1.0);
    let p_d = (rmass[3] * inv_g).clamp(0.0, 1.0);

    let mut best_idx = 0usize;
    let mut best_val = rmass[0];
    for (r, &v) in rmass[..7].iter().enumerate().skip(1) {
        if v > best_val {
            best_val = v;
            best_idx = r;
        }
    }
    (p_cc, p_a, p_d, HeptadRegister::ALL[best_idx])
}

impl CoiledCoilHmmWorkspace {
    /// Creates an empty reusable workspace.
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Decodes a `&[Residue]` sequence using the two-stage dominance pre-gate and exact 64-state
    /// block-gated `MARCOIL` MRF-HMM Forward-Backward algorithm.
    #[must_use]
    pub fn decode_residues(&mut self, residues: &[Residue]) -> CoiledCoilDecodeResult<'_> {
        self.decode_slice_impl(residues, true)
    }

    /// Decodes a raw 5-bit residue code slice (`0..32`) identically to [`Self::decode_residues`].
    #[must_use]
    pub fn decode_codes(&mut self, codes: &[u8]) -> CoiledCoilDecodeResult<'_> {
        self.decode_slice_impl(codes, true)
    }

    /// Runs the 64-state Forward pass into `self.em_zones`, `self.alpha`, and `self.scales`
    /// with block-4 Rabiner renormalization, returning the exact terminal-masked log partition
    /// excess `ln Z_64(X) - L * ln(1 - p_init)` (or `None` when `Z_term <= 0`).
    fn run_forward_64<T: HmmSeqElem>(&mut self, seq: &[T]) -> Option<f64> {
        let len = seq.len();
        if len == 0 {
            return None;
        }
        self.em_zones.resize(len, [[0.0_f32; 8]; 4]);
        self.alpha.resize(len, HmmState64::default());
        self.scales.resize(len, 1.0_f32);

        let mut c4 = 31u8;
        let mut c3 = 31u8;
        let mut c2 = 31u8;
        let mut c1 = 31u8;
        for (dst, &elem) in self.em_zones.iter_mut().zip(seq.iter()) {
            let c0 = elem.code_5bit();
            *dst = compute_em_zones_interior(c0, c1, c3, c4);
            c4 = c3;
            c3 = c2;
            c2 = c1;
            c1 = c0;
        }

        let em0 = self.em_zones[0][0];
        let a0 = &mut self.alpha[0];
        *a0 = HmmState64::default();
        a0.bg = MARCOIL_P_BG_STAY;
        a0.blocks[0] = scale8(em0, MARCOIL_P_ENTER_EACH);
        self.scales[0] = 1.0_f32;

        let mut log_z = 0.0_f64;
        let mut prod_s = 1.0_f64;
        let mut norm_cnt = 0usize;

        for t in 1..len {
            let (left, right) = self.alpha.split_at_mut(t);
            let prev = &left[t - 1];
            let cur = &mut right[0];
            forward_step_64(prev, &self.em_zones[t], cur);

            if (t & (FWD64_RENORM_STRIDE - 1)) == (FWD64_RENORM_STRIDE - 1) || t == len - 1 {
                let sum_t = state64_sum(cur);
                if sum_t > 0.0 && sum_t.is_finite() {
                    let inv = 1.0_f32 / sum_t;
                    state64_scale_in_place(cur, inv);
                    self.scales[t] = inv;
                    prod_s *= f64::from(sum_t);
                    norm_cnt += 1;
                    if norm_cnt == LOG_NORM_BLOCK_LEN {
                        if prod_s > 0.0 && prod_s.is_finite() {
                            log_z += prod_s.ln();
                        } else {
                            return Some(f64::INFINITY);
                        }
                        prod_s = 1.0_f64;
                        norm_cnt = 0;
                    }
                } else {
                    *cur = HmmState64::default();
                    cur.bg = 1.0_f32;
                    self.scales[t] = 1.0_f32;
                }
            } else {
                self.scales[t] = 1.0_f32;
            }
        }
        if norm_cnt > 0 {
            if prod_s > 0.0 && prod_s.is_finite() {
                log_z += prod_s.ln();
            } else {
                return Some(f64::INFINITY);
            }
        }

        let last = &self.alpha[len - 1];
        let z_term = last.bg
            + sum7(last.blocks[4])
            + sum7(last.blocks[5])
            + sum7(last.blocks[6])
            + sum7(last.blocks[7])
            + sum7(last.blocks[8]);
        if !(z_term > 0.0 && z_term.is_finite()) {
            return None;
        }
        Some(log_z + f64::from(z_term).ln() - all_bg_log_weight(len))
    }

    /// Runs the 64-state Backward pass with exact per-position `g_tot` posterior normalization
    /// (`INV-CC-MARCOIL-HMM-1`), populating `post_cc`, `post_a`, `post_d`, and `best_reg`.
    fn run_backward_64(&mut self, len: usize) {
        self.post_cc.resize(len, 0.0_f32);
        self.post_a.resize(len, 0.0_f32);
        self.post_d.resize(len, 0.0_f32);
        self.best_reg.resize(len, HeptadRegister::A);

        let mut beta_next = HmmState64::default();
        let mut beta_cur = HmmState64::default();

        let scale_last = self.scales[len - 1];
        beta_next.bg = scale_last;
        let term_row = [
            scale_last, scale_last, scale_last, scale_last, scale_last, scale_last, scale_last, 0.0,
        ];
        beta_next.blocks[4..COILED_COIL_HMM_BLOCKS].fill(term_row);

        for t in (0..len).rev() {
            let (p_cc, p_a, p_d, reg) = compute_position_posteriors(&self.alpha[t], &beta_next);
            self.post_cc[t] = p_cc;
            self.post_a[t] = p_a;
            self.post_d[t] = p_d;
            self.best_reg[t] = reg;

            if t > 0 {
                backward_step_64(
                    &beta_next,
                    &self.em_zones[t],
                    self.scales[t - 1],
                    &mut beta_cur,
                );
                beta_next = beta_cur;
            }
        }
    }

    /// Extracts validated `CoiledCoilSegment`s from `post_cc`, `post_a`, `post_d`, and `best_reg`
    /// under `INV-CC-MARCOIL-CORE-BALANCE-3`.
    fn extract_segments<T: HmmSeqElem>(&mut self, seq: &[T]) {
        self.segments.clear();
        let len = seq.len();
        let mut i = 0usize;
        while i < len {
            if self.post_cc[i] < MARCOIL_POSTERIOR_THRESHOLD {
                i += 1;
                continue;
            }
            let start = i;
            let mut peak = self.post_cc[i];
            i += 1;
            while i < len && self.post_cc[i] >= MARCOIL_POSTERIOR_THRESHOLD {
                if self.post_cc[i] > peak {
                    peak = self.post_cc[i];
                }
                i += 1;
            }
            let end = i;
            if end - start < COILED_COIL_MIN_SPAN_LEN {
                continue;
            }
            if let Some(seg) = self.validate_and_build_segment(seq, start, end, peak) {
                self.segments.push(seg);
            }
        }
    }

    fn validate_and_build_segment<T: HmmSeqElem>(
        &self,
        seq: &[T],
        start: usize,
        end: usize,
        peak_posterior: f32,
    ) -> Option<CoiledCoilSegment> {
        let mut ad_cnt = 0usize;
        let mut ad_hydro = 0usize;
        let mut stutters = 0u8;
        let mut harbury = HarburyCoreCounts::default();

        for (offset, &elem) in seq[start..end].iter().enumerate() {
            let k = start + offset;
            if offset > 0 && self.best_reg[k] != self.best_reg[k - 1].next() {
                stutters = stutters.saturating_add(1);
            }
            let pa = self.post_a[k];
            let pd = self.post_d[k];
            if is_unified_heptad_ad_core(pa, pd, self.post_cc[k]) {
                let code = elem.code_5bit();
                let is_a = pa >= pd;
                ad_cnt += 1;
                if is_core_hydro_code(code) {
                    ad_hydro += 1;
                }
                harbury.record(code, is_a);
            }
        }

        let need_hydro = 2usize.max((ad_cnt + 2) / 4);
        if ad_hydro >= need_hydro {
            Some(CoiledCoilSegment {
                start_0based: start,
                end_0based_excl: end,
                peak_posterior,
                heptad_stutters: stutters,
                oligomer_state: harbury.classify(),
            })
        } else {
            None
        }
    }

    fn decode_slice_impl<T: HmmSeqElem>(
        &mut self,
        seq: &[T],
        use_pregate: bool,
    ) -> CoiledCoilDecodeResult<'_> {
        let len = seq.len();
        self.segments.clear();
        if len < COILED_COIL_MIN_SPAN_LEN {
            self.post_cc.clear();
            self.post_cc.resize(len, 0.0_f32);
            self.post_a.clear();
            self.post_a.resize(len, 0.0_f32);
            self.post_d.clear();
            self.post_d.resize(len, 0.0_f32);
            self.best_reg.clear();
            self.best_reg.resize(len, HeptadRegister::A);
            return self.as_result();
        }

        let thr = dominance_gate_threshold(len);
        if use_pregate && stage1_dom36_log_partition_excess(seq) < thr {
            self.post_cc.clear();
            self.post_cc.resize(len, 0.0_f32);
            self.post_a.clear();
            self.post_a.resize(len, 0.0_f32);
            self.post_d.clear();
            self.post_d.resize(len, 0.0_f32);
            self.best_reg.clear();
            self.best_reg.resize(len, HeptadRegister::A);
            return self.as_result();
        }

        let Some(excess_64) = self.run_forward_64(seq) else {
            self.post_cc.clear();
            self.post_cc.resize(len, 0.0_f32);
            self.post_a.clear();
            self.post_a.resize(len, 0.0_f32);
            self.post_d.clear();
            self.post_d.resize(len, 0.0_f32);
            self.best_reg.clear();
            self.best_reg.resize(len, HeptadRegister::A);
            return self.as_result();
        };

        if use_pregate && excess_64 < thr {
            self.post_cc.clear();
            self.post_cc.resize(len, 0.0_f32);
            self.post_a.clear();
            self.post_a.resize(len, 0.0_f32);
            self.post_d.clear();
            self.post_d.resize(len, 0.0_f32);
            self.best_reg.clear();
            self.best_reg.resize(len, HeptadRegister::A);
            return self.as_result();
        }

        self.run_backward_64(len);
        self.extract_segments(seq);
        self.as_result()
    }

    #[inline]
    fn as_result(&self) -> CoiledCoilDecodeResult<'_> {
        CoiledCoilDecodeResult {
            segments: &self.segments,
            post_cc: &self.post_cc,
            post_a: &self.post_a,
            post_d: &self.post_d,
            best_reg: &self.best_reg,
        }
    }

    /// Releases excess capacity after decoding unusually long (`> 2,048` aa) chains so per-thread
    /// retained scratch memory remains strictly bounded (`INV-CC-MARCOIL-MEM-6`).
    fn shrink_if_oversized(&mut self) {
        if self.alpha.capacity() > WORKSPACE_RETAIN_MAX_LEN
            || self.em_zones.capacity() > WORKSPACE_RETAIN_MAX_LEN
        {
            self.em_zones.clear();
            self.em_zones.shrink_to(WORKSPACE_RETAIN_MAX_LEN);
            self.alpha.clear();
            self.alpha.shrink_to(WORKSPACE_RETAIN_MAX_LEN);
            self.scales.clear();
            self.scales.shrink_to(WORKSPACE_RETAIN_MAX_LEN);
            self.post_cc.clear();
            self.post_cc.shrink_to(WORKSPACE_RETAIN_MAX_LEN);
            self.post_a.clear();
            self.post_a.shrink_to(WORKSPACE_RETAIN_MAX_LEN);
            self.post_d.clear();
            self.post_d.shrink_to(WORKSPACE_RETAIN_MAX_LEN);
            self.best_reg.clear();
            self.best_reg.shrink_to(WORKSPACE_RETAIN_MAX_LEN);
            self.segments.clear();
            self.segments.shrink_to(64);
        }
    }
}

/// Reusable per-thread workspace + unpack buffer (zero allocations on hot sequences `L <= 2,048`).
struct ThreadLocalHmmScratch {
    ws: CoiledCoilHmmWorkspace,
    packed_codes: Vec<u8>,
}

impl ThreadLocalHmmScratch {
    fn new() -> Self {
        Self {
            ws: CoiledCoilHmmWorkspace::new(),
            packed_codes: Vec::new(),
        }
    }

    fn shrink_if_oversized(&mut self) {
        self.ws.shrink_if_oversized();
        if self.packed_codes.capacity() > WORKSPACE_RETAIN_MAX_LEN {
            self.packed_codes.clear();
            self.packed_codes.shrink_to(WORKSPACE_RETAIN_MAX_LEN);
        }
    }
}

thread_local! {
    static HMM_TLS_SCRATCH: RefCell<ThreadLocalHmmScratch> =
        RefCell::new(ThreadLocalHmmScratch::new());
}

fn with_hmm_scratch<R>(f: impl FnOnce(&mut ThreadLocalHmmScratch) -> R) -> R {
    HMM_TLS_SCRATCH.with(|cell| {
        if let Ok(mut guard) = cell.try_borrow_mut() {
            let out = f(&mut guard);
            guard.shrink_if_oversized();
            out
        } else {
            let mut local = ThreadLocalHmmScratch::new();
            f(&mut local)
        }
    })
}

/// Unpacks `seq_len` 5-bit residue codes from `packed_seq` into `dst` (bit-exact with
/// `crate::packed::unpack_5bit_to_residues`), returning `false` if `packed_seq` is truncated.
fn unpack_5bit_codes_into(packed_seq: &[u8], seq_len: usize, dst: &mut Vec<u8>) -> bool {
    let needed = crate::packed::packed_5bit_byte_len(seq_len);
    if packed_seq.len() < needed {
        return false;
    }
    dst.clear();
    dst.reserve(seq_len);
    let full_chunks = seq_len / 8;
    for chunk_idx in 0..full_chunks {
        let base = chunk_idx * 5;
        let b0 = packed_seq[base];
        let b1 = packed_seq[base + 1];
        let b2 = packed_seq[base + 2];
        let b3 = packed_seq[base + 3];
        let b4 = packed_seq[base + 4];
        let word = u64::from(b0)
            | (u64::from(b1) << 8)
            | (u64::from(b2) << 16)
            | (u64::from(b3) << 24)
            | (u64::from(b4) << 32);
        let lanes: [u8; 8] = [
            (word & 0x1F) as u8,
            ((word >> 5) & 0x1F) as u8,
            ((word >> 10) & 0x1F) as u8,
            ((word >> 15) & 0x1F) as u8,
            ((word >> 20) & 0x1F) as u8,
            ((word >> 25) & 0x1F) as u8,
            ((word >> 30) & 0x1F) as u8,
            ((word >> 35) & 0x1F) as u8,
        ];
        dst.extend_from_slice(&lanes);
    }
    let rem = seq_len % 8;
    if rem > 0 {
        let base = full_chunks * 5;
        let mut word = 0u64;
        for (i, &byte) in packed_seq[base..needed].iter().enumerate() {
            word |= u64::from(byte) << (i * 8);
        }
        for k in 0..rem {
            dst.push(((word >> (k * 5)) & 0x1F) as u8);
        }
    }
    true
}

fn count_coiled_coil_segments_slice<T: HmmSeqElem>(seq: &[T]) -> u8 {
    if seq.len() < COILED_COIL_MIN_SPAN_LEN {
        return 0;
    }
    let thr = dominance_gate_threshold(seq.len());
    if stage1_dom36_log_partition_excess(seq) < thr {
        return 0;
    }
    with_hmm_scratch(|scratch| {
        let ws = &mut scratch.ws;
        let Some(excess_64) = ws.run_forward_64(seq) else {
            return 0;
        };
        if excess_64 < thr {
            return 0;
        }
        ws.run_backward_64(seq.len());
        ws.extract_segments(seq);
        u8::try_from(ws.segments.len()).unwrap_or(u8::MAX)
    })
}

/// Counts validated coiled-coil segments in a `&[Residue]` slice using the fast two-stage
/// dominance pre-gate (`INV-CC-MARCOIL-PREGATE-2`) and exact 64-state block-gated `MARCOIL`
/// MRF-HMM (`u8` saturated).
#[inline]
#[must_use]
pub fn count_coiled_coil_segments_residues(residues: &[Residue]) -> u8 {
    count_coiled_coil_segments_slice(residues)
}

/// Counts validated coiled-coil segments in an unpacked 5-bit residue code slice with 100%
/// bit-exact parity against [`count_coiled_coil_segments_residues`] (`INV-CC-MARCOIL-PARITY-4`).
#[inline]
#[must_use]
pub(crate) fn count_coiled_coil_segments_codes(codes: &[u8]) -> u8 {
    count_coiled_coil_segments_slice(codes)
}

/// Alias retained for direct `coiled_coil_hmm` callers.
#[inline]
#[must_use]
pub fn count_coiled_coils_hmm_residues(residues: &[Residue]) -> u8 {
    count_coiled_coil_segments_residues(residues)
}

/// Counts validated coiled-coil segments in a 5-bit packed sequence buffer with 100% bit-exact
/// parity against [`count_coiled_coils_hmm_residues`] (`INV-CC-MARCOIL-PARITY-4`).
#[inline]
#[must_use]
pub fn count_coiled_coils_hmm_packed(packed_seq: &[u8], seq_len: usize) -> u8 {
    if seq_len < COILED_COIL_MIN_SPAN_LEN {
        return 0;
    }
    with_hmm_scratch(|scratch| {
        if !unpack_5bit_codes_into(packed_seq, seq_len, &mut scratch.packed_codes) {
            return 0;
        }
        let codes = &scratch.packed_codes;
        let thr = dominance_gate_threshold(codes.len());
        if stage1_dom36_log_partition_excess(codes) < thr {
            return 0;
        }
        let ws = &mut scratch.ws;
        let Some(excess_64) = ws.run_forward_64(codes) else {
            return 0;
        };
        if excess_64 < thr {
            return 0;
        }
        ws.run_backward_64(codes.len());
        ws.extract_segments(codes);
        u8::try_from(ws.segments.len()).unwrap_or(u8::MAX)
    })
}

/// Decodes validated coiled-coil segments for `residues` and invokes `on_segment` for each
/// non-overlapping segment in N-to-C order (zero extra heap allocation via thread-local scratch).
pub fn visit_coiled_coil_segments_residues(
    residues: &[Residue],
    mut on_segment: impl FnMut(CoiledCoilSegment),
) {
    if residues.len() < COILED_COIL_MIN_SPAN_LEN {
        return;
    }
    let thr = dominance_gate_threshold(residues.len());
    if stage1_dom36_log_partition_excess(residues) < thr {
        return;
    }
    with_hmm_scratch(|scratch| {
        let ws = &mut scratch.ws;
        let Some(excess_64) = ws.run_forward_64(residues) else {
            return;
        };
        if excess_64 < thr {
            return;
        }
        ws.run_backward_64(residues.len());
        ws.extract_segments(residues);
        for &seg in &ws.segments {
            on_segment(seg);
        }
    });
}

/// Marks inward-facing hydrophobic heptad `a`/`d` core positions in `mask` using the exact same
/// 64-state block-gated `MARCOIL` MRF-HMM decoding and unified `post_a + post_d >= 0.50 * post_cc`
/// core predicate as segment counting and topology span emission (`INV-CC-MARCOIL-CORE-BALANCE-3`,
/// `INV-CC-MARCOIL-PARITY-4`).
pub fn mark_coiled_coil_heptad_core_mask_hmm(residues: &[Residue], mask: &mut [bool]) {
    let n = residues.len().min(mask.len());
    if n < COILED_COIL_MIN_SPAN_LEN {
        return;
    }
    let slice = &residues[..n];
    let thr = dominance_gate_threshold(n);
    if stage1_dom36_log_partition_excess(slice) < thr {
        return;
    }
    with_hmm_scratch(|scratch| {
        let ws = &mut scratch.ws;
        let Some(excess_64) = ws.run_forward_64(slice) else {
            return;
        };
        if excess_64 < thr {
            return;
        }
        ws.run_backward_64(n);
        ws.extract_segments(slice);
        for &seg in &ws.segments {
            for (offset, slot) in mask[seg.start_0based..seg.end_0based_excl]
                .iter_mut()
                .enumerate()
            {
                let pos = seg.start_0based + offset;
                if is_unified_heptad_ad_core(ws.post_a[pos], ws.post_d[pos], ws.post_cc[pos]) {
                    *slot = true;
                }
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::biophysics::coiled_coil_hmm_luts::MARCOIL_BG_FREQ_20;
    use crate::packed::pack_residues_5bit;

    use crate::test_helpers::parse_seq;

    fn log_add(a: f64, b: f64) -> f64 {
        if a == f64::NEG_INFINITY {
            return b;
        }
        if b == f64::NEG_INFINITY {
            return a;
        }
        let m = a.max(b);
        m + ((a - m).exp() + (b - m).exp()).ln()
    }

    const fn ref_state_zone(b: usize) -> usize {
        match b {
            0 => 0,
            1 | 2 => 1,
            3 => 2,
            _ => 3,
        }
    }

    fn reference_logspace_forward_64(em_zones: &[[[f64; 7]; 4]]) -> Vec<[f64; 64]> {
        let len = em_zones.len();
        let lp_bg = f64::from(MARCOIL_P_BG_STAY).ln();
        let lp_ent = f64::from(MARCOIL_P_ENTER_EACH).ln();
        let lp_core = f64::from(MARCOIL_P_CORE).ln();
        let lp_exit = f64::from(MARCOIL_P_EXIT).ln();
        let lp_shift = f64::from(MARCOIL_P_SHIFT).ln();

        let mut la = vec![[f64::NEG_INFINITY; 64]; len];
        la[0][0] = lp_bg;
        for r in 0..7 {
            la[0][1 + r] = lp_ent + em_zones[0][0][r];
        }
        for t in 1..len {
            let mut acc0 = la[t - 1][0] + lp_bg;
            for r in 0..7 {
                acc0 = log_add(acc0, la[t - 1][57 + r]);
            }
            la[t][0] = acc0;
            for r in 0..7 {
                la[t][1 + r] = la[t - 1][0] + lp_ent + em_zones[t][0][r];
            }
            for b in 1..4 {
                let zi = ref_state_zone(b);
                for r in 0..7 {
                    let pr = (r + 6) % 7;
                    la[t][1 + 7 * b + r] = la[t - 1][1 + 7 * (b - 1) + pr] + em_zones[t][zi][r];
                }
            }
            for r in 0..7 {
                let pr = (r + 6) % 7;
                let mut acc = la[t - 1][22 + pr];
                for q in 0..7 {
                    let lt = if q == pr { lp_core } else { lp_shift };
                    acc = log_add(acc, la[t - 1][29 + q] + lt);
                }
                la[t][29 + r] = acc + em_zones[t][3][r];
            }
            for r in 0..7 {
                let pr = (r + 6) % 7;
                la[t][36 + r] = la[t - 1][29 + pr] + lp_exit + em_zones[t][3][r];
            }
            for b in 6..9 {
                for r in 0..7 {
                    let pr = (r + 6) % 7;
                    la[t][1 + 7 * b + r] = la[t - 1][1 + 7 * (b - 1) + pr] + em_zones[t][3][r];
                }
            }
        }
        la
    }

    fn reference_logspace_backward_64(em_zones: &[[[f64; 7]; 4]]) -> Vec<[f64; 64]> {
        let len = em_zones.len();
        let lp_bg = f64::from(MARCOIL_P_BG_STAY).ln();
        let lp_ent = f64::from(MARCOIL_P_ENTER_EACH).ln();
        let lp_core = f64::from(MARCOIL_P_CORE).ln();
        let lp_exit = f64::from(MARCOIL_P_EXIT).ln();
        let lp_shift = f64::from(MARCOIL_P_SHIFT).ln();

        let mut lb = vec![[f64::NEG_INFINITY; 64]; len];
        lb[len - 1][0] = 0.0;
        lb[len - 1][29..64].fill(0.0);
        for t in (0..len - 1).rev() {
            let mut acc0 = lp_bg + lb[t + 1][0];
            for r in 0..7 {
                acc0 = log_add(acc0, lp_ent + em_zones[t + 1][0][r] + lb[t + 1][1 + r]);
            }
            lb[t][0] = acc0;
            for b in 0..4 {
                let next_zi = ref_state_zone(b + 1);
                for r in 0..7 {
                    let nr = (r + 1) % 7;
                    lb[t][1 + 7 * b + r] =
                        em_zones[t + 1][next_zi][nr] + lb[t + 1][1 + 7 * (b + 1) + nr];
                }
            }
            for r in 0..7 {
                let nr = (r + 1) % 7;
                let mut acc = lp_exit + em_zones[t + 1][3][nr] + lb[t + 1][36 + nr];
                for q in 0..7 {
                    let lt = if q == nr { lp_core } else { lp_shift };
                    acc = log_add(acc, lt + em_zones[t + 1][3][q] + lb[t + 1][29 + q]);
                }
                lb[t][29 + r] = acc;
            }
            for b in 5..8 {
                for r in 0..7 {
                    let nr = (r + 1) % 7;
                    lb[t][1 + 7 * b + r] = em_zones[t + 1][3][nr] + lb[t + 1][1 + 7 * (b + 1) + nr];
                }
            }
            for r in 0..7 {
                lb[t][57 + r] = lb[t + 1][0];
            }
        }
        lb
    }

    /// Independent textbook unscaled `f64` log-space 64-state block-gated MRF-HMM Forward-Backward
    /// reference oracle (verifying `INV-CC-MARCOIL-HMM-1` without any scaling tricks).
    fn reference_logspace_forward_backward_64(
        seq: &[Residue],
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<HeptadRegister>) {
        let len = seq.len();
        let em_zones: Vec<[[f64; 7]; 4]> = (0..len)
            .map(|t| {
                let z = compute_em_zones_at(seq, t);
                let mut out = [[0.0_f64; 7]; 4];
                for zi in 0..4 {
                    for r in 0..7 {
                        out[zi][r] = f64::from(z[zi][r]).ln();
                    }
                }
                out
            })
            .collect();

        let la = reference_logspace_forward_64(&em_zones);
        let lb = reference_logspace_backward_64(&em_zones);

        let mut p_cc = vec![0.0; len];
        let mut p_a = vec![0.0; len];
        let mut p_d = vec![0.0; len];
        let mut breg = vec![HeptadRegister::A; len];
        for t in 0..len {
            let mut log_z = f64::NEG_INFINITY;
            for s in 0..64 {
                log_z = log_add(log_z, la[t][s] + lb[t][s]);
            }
            let mut rm = [0.0_f64; 7];
            for b in 0..9 {
                for (r, slot) in rm.iter_mut().enumerate() {
                    let s = 1 + 7 * b + r;
                    *slot += (la[t][s] + lb[t][s] - log_z).exp();
                }
            }
            p_cc[t] = rm.iter().sum::<f64>();
            p_a[t] = rm[0];
            p_d[t] = rm[3];
            let best_i = rm
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.total_cmp(b))
                .map_or(0, |(i, _)| i);
            breg[t] = HeptadRegister::ALL[best_i];
        }
        (p_cc, p_a, p_d, breg)
    }

    #[test]
    fn test_emission_column_normalization_exp_lut_and_iupac_consistency() {
        // 1. Exact column normalization against CoCoNat training confirmed-negative background
        for r in 0..7 {
            let col_sum: f64 = MARCOIL_BG_FREQ_20
                .iter()
                .zip(MARCOIL_EMIT_RATIO_32.iter())
                .map(|(&bg, row)| bg * f64::from(row[r]))
                .sum();
            assert!(
                (col_sum - 1.0).abs() < 1.0e-4,
                "column {r} must normalize to 1.0, got {col_sum}"
            );
            // IUPAC B (20) = mean(D=2, N=11), Z (21) = mean(E=3, Q=13), J (22) = mean(I=7, L=9)
            for (amb, a, b) in [(20, 2, 11), (21, 3, 13), (22, 7, 9)] {
                let expected =
                    f32::midpoint(MARCOIL_EMIT_RATIO_32[a][r], MARCOIL_EMIT_RATIO_32[b][r]);
                assert!(
                    (MARCOIL_EMIT_RATIO_32[amb][r] - expected).abs() < 1.0e-5,
                    "IUPAC code {amb} register {r} mismatch"
                );
            }
        }
        // 2. Neutral pair code decodes to bit-exact 1.0_f32 and lane 7 is always neutral
        let neutral = decode_pair_u8x8(PAIR_NEUTRAL_U8X8);
        for &v in &neutral {
            assert_eq!(v.to_bits(), 1.0_f32.to_bits());
        }
        // 3. Padding lane 7 of MARCOIL_PAIR_FACTOR_U8 must always be neutral 64 and all entries positive
        for (d_idx, dist_tbl) in MARCOIL_PAIR_FACTOR_U8.iter().enumerate() {
            for pair_row in dist_tbl {
                assert_eq!(pair_row[7], MARCOIL_PAIR_NEUTRAL_U8);
                for &code in &pair_row[..7] {
                    assert!(
                        (24..=240).contains(&code),
                        "pair factor code {code} outside expected shifted-Q7 range"
                    );
                }
            }
            // INV-MARCOIL-PAIR-BG-NORM: each (d, r) slice must normalize to unit expectation
            // under the background product distribution BG x BG within shifted-Q7 quantization <= 0.005.
            let mut pair_exps = [0.0_f64; 7];
            for (ap, &bg_prev) in MARCOIL_BG_FREQ_20.iter().enumerate() {
                for (ac, &bg_cur) in MARCOIL_BG_FREQ_20.iter().enumerate() {
                    let weight = bg_prev * bg_cur;
                    let row = &dist_tbl[ap * 20 + ac][..7];
                    for (acc, &code) in pair_exps.iter_mut().zip(row) {
                        let factor = f64::from(MARCOIL_PAIR_FACTOR_BASE)
                            + f64::from(code) * f64::from(MARCOIL_PAIR_FACTOR_STEP);
                        *acc += weight * factor;
                    }
                }
            }
            for (r, &pair_exp) in pair_exps.iter().enumerate() {
                assert!(
                    (pair_exp - 1.0).abs() <= 0.005,
                    "MARCOIL_PAIR_FACTOR_U8[d={d_idx}][r={r}] BG x BG expectation drifted: {pair_exp}"
                );
            }
        }
        // 4. IUPAC J-substituted leucine zipper must be detected with hydrophobic core occupancy
        assert!(is_core_hydro_code(Residue::J.as_u8()));
        let j_zipper = parse_seq("JQEJQQJJQEJQQJJQEJQQJ");
        assert_eq!(count_coiled_coils_hmm_residues(&j_zipper), 1);
    }

    #[test]
    fn test_exact_64state_reference_oracle_parity() {
        let cases = [
            "MKQLEDKVEELLSKNYHLENEVARLKKLVGER",
            "LQEQLQQLQEQLQQ",
            "RRIQLVEEELDRAQERLATALQKLEEAEKAADESER",
            "GGGGPKELEEKLKELEEKLKELEEKLKELEEKLKELEEKGGGGGG",
            "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG",
            // C-terminal-initiating tail where Z_term < 1 tests exact per-position g_tot normalization
            "PPPPPPPPPPPPPPPPPPPPPPPPPPPLQEQLQ",
        ];
        let mut ws = CoiledCoilHmmWorkspace::new();
        for seq_s in cases {
            let seq = parse_seq(seq_s);
            let (ref_cc, ref_a, ref_d, ref_reg) = reference_logspace_forward_backward_64(&seq);
            let got = ws.decode_slice_impl(&seq, false);
            for t in 0..seq.len() {
                let err_cc = (f64::from(got.post_cc[t]) - ref_cc[t]).abs();
                let err_a = (f64::from(got.post_a[t]) - ref_a[t]).abs();
                let err_d = (f64::from(got.post_d[t]) - ref_d[t]).abs();
                assert!(
                    err_cc < 1.0e-5 && err_a < 1.0e-5 && err_d < 1.0e-5,
                    "oracle mismatch on {seq_s} at t={t}: cc={err_cc}, a={err_a}, d={err_d}"
                );
                if ref_cc[t] > 1.0e-3 {
                    assert_eq!(got.best_reg[t], ref_reg[t], "reg mismatch on {seq_s} t={t}");
                }
            }
        }
    }

    #[test]
    fn test_dom36_pregate_dominance_zero_false_negatives() {
        let mut ws_gated = CoiledCoilHmmWorkspace::new();
        let mut ws_exact = CoiledCoilHmmWorkspace::new();

        let special: Vec<String> = vec![
            // Adversarial periodic multi-phase repeats
            format!("GGGGGG{}GGGGGG", "ALN".repeat(17)),
            format!("GGGGGG{}GGGGGG", "LAE".repeat(10)),
            format!("GGGGGG{}GGGGGG", "LEA".repeat(10)),
            // N-terminal coiled coil starting at t = 0
            "LQEQLQQLQEQLQQGGGGGGGGGGGGGGG".to_owned(),
            // C-terminal coiled coil ending at t = L - 1
            "GGGGGGGGGGGGGGGLQEQLQQLQEQLQQ".to_owned(),
            // Long low-background chains (4,096 and 16,384 aa) with embedded coiled coil
            format!("{}LQEQLQQLQEQLQQ{}", "P".repeat(2040), "P".repeat(2042)),
            format!(
                "{}MKQLEDKVEELLSKNYHLENEVARLKKLVGER{}",
                "X".repeat(8176),
                "X".repeat(8176)
            ),
        ];

        for seq_s in &special {
            let seq = parse_seq(seq_s);
            let ex36 = stage1_dom36_log_partition_excess(&seq);
            let ex64 = ws_exact.run_forward_64(&seq).unwrap_or(f64::NEG_INFINITY);
            let tol = 1.0e-5 + 5.0e-7 * (seq.len() as f64);
            assert!(
                ex64 <= ex36 + tol,
                "dominance violated on len={}: ex64={ex64} > ex36={ex36} + {tol}",
                seq.len()
            );
            let g_segs = ws_gated.decode_slice_impl(&seq, true).segments.to_vec();
            let e_segs = ws_exact.decode_slice_impl(&seq, false).segments.to_vec();
            assert_eq!(
                g_segs,
                e_segs,
                "gated vs exact mismatch on len={}",
                seq.len()
            );
        }

        // 500 deterministic pseudo-random sequences (lengths 14..=350, coiled-coil biased + uniform)
        let alphabet = b"ACDEFGHIKLMNPQRSTVWYBZJUOX";
        let cc_biased = b"LEIKQARNDVSMTEKLQEIKL";
        let mut rng = 0x51A7_9E37_79B9_7F4A_u64;
        let mut next_u64 = || {
            rng = rng
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            rng
        };
        for case_idx in 0..500usize {
            let len = 14 + usize::try_from(next_u64() % 337).expect("fits");
            let use_cc_pool = case_idx % 3 == 0;
            let pool: &[u8] = if use_cc_pool {
                cc_biased.as_slice()
            } else {
                alphabet.as_slice()
            };
            let seq: Vec<Residue> = (0..len)
                .map(|_| {
                    let idx = usize::try_from(next_u64() % (pool.len() as u64)).expect("fits");
                    Residue::from_ascii(pool[idx]).expect("valid")
                })
                .collect();
            let ex36 = stage1_dom36_log_partition_excess(&seq);
            let ex64 = ws_exact.run_forward_64(&seq).unwrap_or(f64::NEG_INFINITY);
            let tol = 1.0e-5 + 5.0e-7 * (len as f64);
            assert!(
                ex64 <= ex36 + tol,
                "dominance violated at case={case_idx} len={len}: ex64={ex64} > ex36={ex36}"
            );
            let g_segs = ws_gated.decode_slice_impl(&seq, true).segments.to_vec();
            let e_segs = ws_exact.decode_slice_impl(&seq, false).segments.to_vec();
            assert_eq!(g_segs, e_segs, "gated vs exact mismatch at case={case_idx}");

            // Unified core predicate guarantee: count > 0 <=> masked_bits >= 2 * count
            let mut mask = vec![false; len];
            mark_coiled_coil_heptad_core_mask_hmm(&seq, &mut mask);
            let masked_bits = mask.iter().filter(|&&b| b).count();
            if g_segs.is_empty() {
                assert_eq!(masked_bits, 0);
            } else {
                assert!(masked_bits >= 2 * g_segs.len());
            }
        }
    }

    #[test]
    fn test_packed_vs_unpacked_exact_parity_all_lengths_and_residues() {
        let mut rng = 0xCAFE_BABE_1234_5678_u64;
        let mut next_u64 = || {
            rng = rng
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            rng
        };
        for &len in &[
            0usize, 1, 13, 14, 15, 18, 19, 20, 21, 28, 29, 64, 255, 1025, 4096,
        ] {
            let mut seq: Vec<Residue> = (0..len)
                .map(|_| {
                    let idx = usize::try_from(next_u64() % Residue::COUNT as u64).expect("fits");
                    Residue::from_u8(u8::try_from(idx).expect("fits")).expect("valid")
                })
                .collect();
            if len >= 32 {
                let gcn4 = parse_seq("MKQLEDKVEELLSKNYHLENEVARLKKLVGER");
                seq[..32].copy_from_slice(&gcn4);
            }
            let packed = pack_residues_5bit(&seq);
            assert_eq!(
                count_coiled_coils_hmm_residues(&seq),
                count_coiled_coils_hmm_packed(&packed, len),
                "packed vs unpacked mismatch at len={len}"
            );
        }
        // Truncated packed buffer returns 0 safely without panicking
        assert_eq!(count_coiled_coils_hmm_packed(&[0u8; 3], 40), 0);
    }

    #[test]
    fn test_segment_count_span_and_heptad_mask_single_source_of_truth() {
        let seq = parse_seq("GGGGMKQLEDKVEELLSKNYHLENEVARLKKLVGERGGGG");
        let cnt = count_coiled_coils_hmm_residues(&seq);
        assert_eq!(cnt, 1);

        let mut segs = Vec::new();
        visit_coiled_coil_segments_residues(&seq, |s| segs.push(s));
        assert_eq!(segs.len(), usize::from(cnt));
        assert!(segs[0].len() >= COILED_COIL_MIN_SPAN_LEN);
        assert!(segs[0].peak_posterior >= MARCOIL_POSTERIOR_THRESHOLD);

        let mut mask = vec![false; seq.len()];
        mark_coiled_coil_heptad_core_mask_hmm(&seq, &mut mask);
        for (pos, &m) in mask.iter().enumerate() {
            if pos < segs[0].start_0based || pos >= segs[0].end_0based_excl {
                assert!(!m, "masked bit outside validated segment at pos={pos}");
            }
        }
        assert!(mask.iter().filter(|&&b| b).count() >= 2);
    }

    #[test]
    fn test_harbury_1993_gcn4_core_mutants_distinguish_trimer_plv_from_tetramer_pli() {
        // Harbury et al. (1993) Science 262:1401-1407 Table 1 canonical GCN4-p1 core mutants:
        // - GCN4-pIL (a=I, d=L) -> ParallelDimer
        // - GCN4-pII (a=I, d=I) -> Trimer
        // - GCN4-pLI (a=L, d=I) -> Tetramer
        // - GCN4-pLV (a=L, d=V) -> Trimer (previously misclassified as Tetramer when I/V at d were merged)
        let mut pil = HarburyCoreCounts::default();
        let mut pii = HarburyCoreCounts::default();
        let mut pli = HarburyCoreCounts::default();
        let mut plv = HarburyCoreCounts::default();
        for _ in 0..4 {
            pil.record(Residue::I.as_u8(), true);
            pil.record(Residue::L.as_u8(), false);

            pii.record(Residue::I.as_u8(), true);
            pii.record(Residue::I.as_u8(), false);

            pli.record(Residue::L.as_u8(), true);
            pli.record(Residue::I.as_u8(), false);

            plv.record(Residue::L.as_u8(), true);
            plv.record(Residue::V.as_u8(), false);
        }
        assert_eq!(pil.classify(), Some(CoiledCoilOligomerState::ParallelDimer));
        assert_eq!(pii.classify(), Some(CoiledCoilOligomerState::Trimer));
        assert_eq!(pli.classify(), Some(CoiledCoilOligomerState::Tetramer));
        assert_eq!(plv.classify(), Some(CoiledCoilOligomerState::Trimer));

        // End-to-end MARCOIL-64 decode check on canonical 33-aa Harbury GCN4-p1 mutant sequences
        // (RMKQLED|KVEELLS|KNYHLEN|EVARLKK|LVGER with a/d core positions mutated across 4 heptads):
        let seq_pil = parse_seq("RMKQLEDKIEELLSKIYHLENEIARLKKLIGER");
        let seq_pii = parse_seq("RMKQIEDKIEEILSKIYHIENEIARIKKLIGER");
        let seq_pli = parse_seq("RMKQIEDKLEEILSKLYHIENELARIKKLLGER");
        let seq_plv = parse_seq("RMKQVEDKLEEVLSKLYHVENELARVKKLLGER");

        let classify_seq = |s: &[Residue]| -> Option<CoiledCoilOligomerState> {
            let mut segs = Vec::new();
            visit_coiled_coil_segments_residues(s, |seg| segs.push(seg));
            segs.first().and_then(|seg| seg.oligomer_state)
        };
        assert_eq!(
            classify_seq(&seq_pil),
            Some(CoiledCoilOligomerState::ParallelDimer)
        );
        assert_eq!(
            classify_seq(&seq_pii),
            Some(CoiledCoilOligomerState::Trimer)
        );
        assert_eq!(
            classify_seq(&seq_pli),
            Some(CoiledCoilOligomerState::Tetramer)
        );
        assert_eq!(
            classify_seq(&seq_plv),
            Some(CoiledCoilOligomerState::Trimer)
        );
    }
}
