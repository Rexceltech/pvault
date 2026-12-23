//! Closed Domain ADTs & Wire Constants for Zero-Copy `PVTOPO04` Neural Topology Inference
//! (`pvault_core::biophysics::pvtopo::types`, `INV-TOPO-RUST-INFERENCE-1`, `RM-194`).

use crate::types::Residue;
use core::fmt;
use serde::{Deserialize, Serialize};

/// 8-byte `PVTOPO04` binary file magic (clean break from legacy `PVTOPO01`).
pub const PVTOPO_MAGIC: [u8; 8] = *b"PVTOPO04";
/// Canonical `PVTOPO04` wire format version (`4`).
pub const PVTOPO_VERSION_V4: u32 = 4;
/// Canonical default `PVTOPO04` wire format version (`4`).
pub const PVTOPO_VERSION: u32 = PVTOPO_VERSION_V4;
/// Canonical `PVTOPO04` minimum α-TM helix residency duration in residues (`RM-194`).
pub const PVTOPO_DEFAULT_MIN_TM_DURATION_AA: u8 = 15;
/// Maximum permitted `min_tm_duration_aa` bounding expanded CRF state space (`E <= 23 + 2*(32-1) = 85`).
pub const PVTOPO_MAX_MIN_TM_DURATION_AA: u8 = 32;
/// Exact `RawPvTopoHeader` size in bytes (`256 B`, zero implicit padding).
pub const PVTOPO_HEADER_BYTES: usize = 256;
/// Required 64-byte cache-line alignment for header, members, and every tensor slab.
pub const PVTOPO_ALIGN: usize = 64;
/// Maximum number of ensemble members in a `PVTOPO04` file.
pub const PVTOPO_MAX_MEMBERS: usize = 5;
/// Maximum number of dilated residual blocks serialized in a `PVTOPO04` header.
pub const PVTOPO_MAX_BLOCKS: usize = 8;
/// Number of amino-acid one-hot input channels (`0..20` canonical + `20` unknown).
pub const PVTOPO_NUM_AA_TOKENS: usize = 21;
/// Index of unknown/non-canonical amino acid token (`B/Z/J/U/O/X`).
pub const PVTOPO_UNKNOWN_AA_U8: u8 = 20;
/// Number of MSA profile input channels (`20` AA freqs + Ekeberg `gap_frac` + `norm_entropy`).
pub const PVTOPO_MSA_CHANNELS: usize = 22;
/// Number of per-residue non-slab AFDB 3D input channels (`dssp_h`, `dssp_e`, `dssp_c`, `hse_up_norm`, `plddt_norm`, `has_3d_col`).
pub const PVTOPO_STRUCT_3D_CHANNELS: usize = 6;
/// Number of coarse taxonomy one-hot channels (`Unknown`, `Euk`, `Bac`, `Arc`).
pub const PVTOPO_COARSE_TAX_CHANNELS: usize = 4;
/// Number of 6-bucket biological lineage taxonomy one-hot channels (`LineageTax6`).
pub const PVTOPO_LINEAGE_TAX6_CHANNELS: usize = 6;
/// Number of length-invariant saturating positional encoding channels.
pub const PVTOPO_POS_ENC_CHANNELS: usize = 5;
/// Number of deterministic pure-Rust 1D biophysical feature channels (`biophys_1d`).
pub const PVTOPO_BIOPHYS_1D_CHANNELS: usize = 18;
/// Total `PVTOPO04` per-residue input feature dimension (`21 + 22 + 1 + 6 + 6 + 5 + 18 = 79`).
pub const PVTOPO_FEATURE_DIM: usize = 79;
/// Canonical number of collapsed graph-disjoint CRF states exposed to downstream surfaces.
pub const PVTOPO_NUM_CRF_STATES: usize = 13;
/// Number of latent region sub-states serialized and decoded by `PVTOPO04`.
pub const PVTOPO_NUM_LATENT_CRF_STATES: usize = 23;
/// Bitmask of all `13` canonical CRF states (`0x1FFF`).
pub const PVTOPO_ALL_VALID_CRF_MASK: u16 = (1u16 << PVTOPO_NUM_CRF_STATES) - 1;
/// Bitmask of all `23` valid `PVTOPO04` latent CRF states (`0x007F_FFFF`).
pub const PVTOPO_ALL_VALID_LATENT_CRF_MASK: u32 = (1u32 << PVTOPO_NUM_LATENT_CRF_STATES) - 1;
/// Minimum legal Gibbs calibration temperature (`T_min = 0.5`).
pub const PVTOPO_TEMP_MIN: f32 = 0.5;
/// Maximum legal Gibbs calibration temperature (`T_max = 4.0`).
pub const PVTOPO_TEMP_MAX: f32 = 4.0;
/// Maximum permitted channel width preventing malformed-header allocation bombs.
pub const PVTOPO_MAX_CHANNELS: u16 = 1024;
/// Maximum permitted convolution kernel size.
pub const PVTOPO_MAX_KERNEL_SIZE: u8 = 31;
/// Maximum permitted FFN expansion ratio.
pub const PVTOPO_MAX_EXPAND_RATIO: u8 = 8;
/// Default `PVTOPO04` `global_ctx_block_mask` (`(1<<1)|(1<<3)|(1<<5) = 0x2A`).
pub const PVTOPO_DEFAULT_GLOBAL_CTX_BLOCK_MASK: u8 = 0x2A;
/// Default `PVTOPO04` `global_ctx_bottleneck` (`16`).
pub const PVTOPO_DEFAULT_GLOBAL_CTX_BOTTLENECK: u8 = 16;
/// Maximum permitted `global_ctx_bottleneck` preventing stack/heap allocation bombs.
pub const PVTOPO_MAX_GLOBAL_CTX_BOTTLENECK: u8 = 128;
/// Wire `weight_dtype` code for canonical `f32` weights (`0`).
pub const PVTOPO_WEIGHT_DTYPE_F32: u8 = 0;

/// Header flag bit 0: parallel multi-scale stem (`stem_k1` + `stem_k2`).
pub const PVTOPO_FLAG_MULTISCALE_STEM: u32 = 1 << 0;
/// Header flag bit 1: 23-state Latent Region Sub-State semi-Markov CRF.
pub const PVTOPO_FLAG_LATENT23_CRF: u32 = 1 << 1;
/// Header flag bit 2: 18-channel deterministic `biophys_1d` features at channels `61..79`.
pub const PVTOPO_FLAG_BIOPHYS_1D: u32 = 1 << 2;
/// Header flag bit 3: 6-bucket `LineageTax6` one-hot at channels `50..56`.
pub const PVTOPO_FLAG_LINEAGE_TAX6: u32 = 1 << 3;
/// Header flag bit 4: continuous `clamp(log2(1 + N_eff) / 6.0, 0, 1)` MSA depth at channel `43`.
pub const PVTOPO_FLAG_CONTINUOUS_NEFF: u32 = 1 << 4;
/// Exact canonical `PVTOPO04` header flags bitmask (`0x1F`).
pub const PVTOPO_CANONICAL_V4_FLAGS: u32 = PVTOPO_FLAG_MULTISCALE_STEM
    | PVTOPO_FLAG_LATENT23_CRF
    | PVTOPO_FLAG_BIOPHYS_1D
    | PVTOPO_FLAG_LINEAGE_TAX6
    | PVTOPO_FLAG_CONTINUOUS_NEFF;

/// Single-source-of-truth N-terminal column window (`0..70`) over which `PVTOPO04` MSA aggregation
/// restricts strictly to homologs with `SoaBiophysView::has_intact_n_term == true` across both
/// `pvault-topo-train` shard generation and `pvault-query` serving (`INV-TOPO-MSA-PARITY-1`,
/// `INV-W1C-TOPO-MSA-PARITY-2`).
pub const PVTOPO_N_TERM_INTACT_WINDOW_AA: usize = 70;
/// Minimum aligned canonical residues required before a projected homolog row can be rejected as
/// an exact or 1-point-mutant self-copy of the anchor (`INV-W1C-TOPO-MSA-PARITY-2`).
pub const PVTOPO_SELF_COPY_MIN_ALIGNED_COLS: usize = 50;
/// Maximum canonical residue differences relative to the anchor row for self-copy exclusion
/// (`INV-W1C-TOPO-MSA-PARITY-2`).
pub const PVTOPO_SELF_COPY_MAX_DIFF_COLS: usize = 1;

/// Maps effective MSA depth `n_eff` to continuous confidence `clamp(log2(1 + max(n_eff, 0)) / 6.0, 0.0, 1.0)`
/// matching `pvault/scripts/topo_train/constants.py::neff_to_confidence` bit-for-bit.
#[inline]
#[must_use]
pub fn neff_to_confidence(n_eff: f32) -> f32 {
    if !n_eff.is_finite() || n_eff <= 0.0 {
        return 0.0_f32;
    }
    let val = (1.0_f64 + f64::from(n_eff)).log2() / 6.0_f64;
    #[expect(
        clippy::cast_possible_truncation,
        reason = "clamped in [0.0, 1.0]; f64 -> f32 narrowing matches Python np.float32(neff_to_confidence)"
    )]
    {
        val.clamp(0.0_f64, 1.0_f64) as f32
    }
}

/// Returns `true` iff `projected_row` (encoded as `0..20` canonical AA codes, `>= 20` gap/unknown)
/// is an exact or 1-point-mutant self-copy of `anchor` over at least
/// [`PVTOPO_SELF_COPY_MIN_ALIGNED_COLS`] (`50`) aligned canonical columns (`INV-W1C-TOPO-MSA-PARITY-2`).
///
/// Shared identically by `pvault-topo-train` and `pvault-query::service::pvtopo` so WT and
/// unanchored single-point-mutant inputs never double-count the anchor as Row 1 and never suffer
/// train-vs-serve MSA entropy drift.
#[inline]
#[must_use]
pub fn is_projected_msa_self_copy(anchor: &[Residue], projected_row: &[u8]) -> bool {
    let len = anchor.len().min(projected_row.len());
    let mut aligned_cols = 0usize;
    let mut diff_cols = 0usize;
    for i in 0..len {
        let aa = projected_row[i];
        if aa < 20 {
            aligned_cols += 1;
            if anchor[i].as_usize() != usize::from(aa) {
                diff_cols += 1;
            }
        }
    }
    aligned_cols >= PVTOPO_SELF_COPY_MIN_ALIGNED_COLS && diff_cols <= PVTOPO_SELF_COPY_MAX_DIFF_COLS
}

/// Closed neural architecture discriminant serialized in `PVTOPO04` headers.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PvTopoArchId {
    /// `PVTOPO04` `A1-V2`: multi-scale (`k=3+9`) stem + dilated depthwise `ConvNeXt` +
    /// `MaskedGlobalContextGate` `FiLM` + 23-state Latent Region Sub-State semi-Markov CRF.
    A1V2 = 2,
}

const _: () = assert!(core::mem::size_of::<Option<PvTopoArchId>>() == 1);

impl PvTopoArchId {
    /// Decodes a raw `u32` wire discriminant into [`Self`] (fail-closed rejecting legacy `1`).
    #[inline]
    #[must_use]
    pub const fn from_u32(raw: u32) -> Option<Self> {
        match raw {
            2 => Some(Self::A1V2),
            _ => None,
        }
    }

    /// Canonical architecture display string.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::A1V2 => "A1V2",
        }
    }
}

/// Closed 4-value coarse evolutionary superkingdom (`0..=3`).
#[repr(u8)]
#[derive(
    Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum CoarseTaxonomy {
    #[default]
    Unknown = 0,
    Euk = 1,
    Bac = 2,
    Arc = 3,
}

const _: () = assert!(core::mem::size_of::<CoarseTaxonomy>() == 1);
const _: () = assert!(core::mem::size_of::<Option<CoarseTaxonomy>>() == 1);

impl CoarseTaxonomy {
    /// NCBI Taxonomy Bacteria superkingdom ID.
    pub const NCBI_BACTERIA: u32 = 2;
    /// NCBI Taxonomy Archaea superkingdom ID.
    pub const NCBI_ARCHAEA: u32 = 2_157;
    /// NCBI Taxonomy Eukaryota superkingdom ID.
    pub const NCBI_EUKARYOTA: u32 = 2_759;

    /// Maps an NCBI superkingdom `TaxId` (`2`, `2157`, `2759`) to [`Self`].
    #[inline]
    #[must_use]
    pub const fn from_superkingdom_id(sk: Option<u32>) -> Self {
        match sk {
            Some(Self::NCBI_EUKARYOTA) => Self::Euk,
            Some(Self::NCBI_BACTERIA) => Self::Bac,
            Some(Self::NCBI_ARCHAEA) => Self::Arc,
            _ => Self::Unknown,
        }
    }

    /// Decodes a raw `u8` wire discriminant (`0..=3`).
    #[inline]
    #[must_use]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Unknown),
            1 => Some(Self::Euk),
            2 => Some(Self::Bac),
            3 => Some(Self::Arc),
            _ => None,
        }
    }

    /// Returns `true` iff `self` is prokaryotic (`Bacteria` or `Archaea`).
    #[inline]
    #[must_use]
    pub const fn is_prokaryote(self) -> bool {
        matches!(self, Self::Bac | Self::Arc)
    }

    /// Returns the `0..4` legacy channel offset.
    #[inline]
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }
}

/// Closed 6-bucket biological `tax.pvtax` lineage (`0..=5`) encoded at channels `50..56` of `PVTOPO04`
/// (`INV-TOPO-V4-LUPI-TAX6-6`).
#[repr(u8)]
#[derive(
    Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum LineageTax6 {
    #[default]
    Unknown = 0,
    EukNonPlastid = 1,
    EukPlastid = 2,
    BacGramNeg = 3,
    BacGramPos = 4,
    Arc = 5,
}

const _: () = assert!(core::mem::size_of::<LineageTax6>() == 1);
const _: () = assert!(core::mem::size_of::<Option<LineageTax6>>() == 1);

impl LineageTax6 {
    /// Decodes a raw `u8` wire discriminant (`0..=5`).
    #[inline]
    #[must_use]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Unknown),
            1 => Some(Self::EukNonPlastid),
            2 => Some(Self::EukPlastid),
            3 => Some(Self::BacGramNeg),
            4 => Some(Self::BacGramPos),
            5 => Some(Self::Arc),
            _ => None,
        }
    }

    /// Deterministic fallback mapping coarse superkingdom into [`Self`] when clade-level lineage
    /// is unavailable (`Euk -> EukNonPlastid`, `Bac -> BacGramNeg`, `Arc -> Arc`, `Unknown -> Unknown`).
    #[inline]
    #[must_use]
    pub const fn from_coarse_taxonomy(coarse: CoarseTaxonomy) -> Self {
        match coarse {
            CoarseTaxonomy::Unknown => Self::Unknown,
            CoarseTaxonomy::Euk => Self::EukNonPlastid,
            CoarseTaxonomy::Bac => Self::BacGramNeg,
            CoarseTaxonomy::Arc => Self::Arc,
        }
    }

    /// Projects this 6-bucket lineage back onto its parent [`CoarseTaxonomy`].
    #[inline]
    #[must_use]
    pub const fn coarse_taxonomy(self) -> CoarseTaxonomy {
        match self {
            Self::Unknown => CoarseTaxonomy::Unknown,
            Self::EukNonPlastid | Self::EukPlastid => CoarseTaxonomy::Euk,
            Self::BacGramNeg | Self::BacGramPos => CoarseTaxonomy::Bac,
            Self::Arc => CoarseTaxonomy::Arc,
        }
    }

    /// Returns the `0..6` channel offset inside `SLICE_TAX6`.
    #[inline]
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Canonical display name matching `constants.py::LineageTax6`.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Unknown => "Unknown",
            Self::EukNonPlastid => "EukNonPlastid",
            Self::EukPlastid => "EukPlastid",
            Self::BacGramNeg => "BacGramNeg",
            Self::BacGramPos => "BacGramPos",
            Self::Arc => "Arc",
        }
    }
}

/// Closed 4-regime inference modality specification indexing `RawPvTopoHeader::temperatures_f32`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ModalityRegime {
    Seq1dOnly = 0,
    Seq1dMsa = 1,
    Seq1d3d = 2,
    Seq1dMsa3d = 3,
}

const _: () = assert!(core::mem::size_of::<Option<ModalityRegime>>() == 1);

impl ModalityRegime {
    /// Decodes a `0..=3` regime index.
    #[inline]
    #[must_use]
    pub const fn from_index(idx: usize) -> Option<Self> {
        match idx {
            0 => Some(Self::Seq1dOnly),
            1 => Some(Self::Seq1dMsa),
            2 => Some(Self::Seq1d3d),
            3 => Some(Self::Seq1dMsa3d),
            _ => None,
        }
    }

    /// Constructs the regime from `(use_msa, use_3d)` availability flags.
    #[inline]
    #[must_use]
    pub const fn from_modalities(use_msa: bool, use_3d: bool) -> Self {
        match (use_msa, use_3d) {
            (false, false) => Self::Seq1dOnly,
            (true, false) => Self::Seq1dMsa,
            (false, true) => Self::Seq1d3d,
            (true, true) => Self::Seq1dMsa3d,
        }
    }

    /// Returns the `0..4` index into `temperatures_f32`.
    #[inline]
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Returns `true` iff MSA channels are active in this regime.
    #[inline]
    #[must_use]
    pub const fn use_msa(self) -> bool {
        matches!(self, Self::Seq1dMsa | Self::Seq1dMsa3d)
    }

    /// Returns `true` iff AFDB 3D channels are active in this regime.
    #[inline]
    #[must_use]
    pub const fn use_3d(self) -> bool {
        matches!(self, Self::Seq1d3d | Self::Seq1dMsa3d)
    }

    /// Canonical display name matching training/evaluation receipts.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Seq1dOnly => "1D-only",
            Self::Seq1dMsa => "1D+MSA",
            Self::Seq1d3d => "1D+3D",
            Self::Seq1dMsa3d => "1D+MSA+3D",
        }
    }
}

/// Canonical 13-state collapsed graph-disjoint CRF state space consumed by downstream audit,
/// query, and web surfaces.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CrfState {
    Inside = 0,
    Outside = 1,
    OmpPeriplasm = 2,
    OmpOutside = 3,
    SecSpi = 4,
    SecSpii = 5,
    Tat = 6,
    Mtp = 7,
    Ctp = 8,
    AlphaTmInToOut = 9,
    AlphaTmOutToIn = 10,
    BetaOmpInToOut = 11,
    BetaOmpOutToIn = 12,
}

const _: () = assert!(core::mem::size_of::<CrfState>() == 1);
const _: () = assert!(core::mem::size_of::<Option<CrfState>>() == 1);

impl CrfState {
    /// Decodes a `0..=12` canonical CRF state index.
    #[inline]
    #[must_use]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Inside),
            1 => Some(Self::Outside),
            2 => Some(Self::OmpPeriplasm),
            3 => Some(Self::OmpOutside),
            4 => Some(Self::SecSpi),
            5 => Some(Self::SecSpii),
            6 => Some(Self::Tat),
            7 => Some(Self::Mtp),
            8 => Some(Self::Ctp),
            9 => Some(Self::AlphaTmInToOut),
            10 => Some(Self::AlphaTmOutToIn),
            11 => Some(Self::BetaOmpInToOut),
            12 => Some(Self::BetaOmpOutToIn),
            _ => None,
        }
    }

    /// Returns the `0..13` array index of this state.
    #[inline]
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Returns `Some(TopoSortingKind)` iff this state is an N-terminal sorting peptide state.
    #[inline]
    #[must_use]
    pub const fn sorting_kind(self) -> Option<TopoSortingKind> {
        match self {
            Self::SecSpi => Some(TopoSortingKind::SecSpi),
            Self::SecSpii => Some(TopoSortingKind::SecSpii),
            Self::Tat => Some(TopoSortingKind::Tat),
            Self::Mtp => Some(TopoSortingKind::Mtp),
            Self::Ctp => Some(TopoSortingKind::Ctp),
            Self::Inside
            | Self::Outside
            | Self::OmpPeriplasm
            | Self::OmpOutside
            | Self::AlphaTmInToOut
            | Self::AlphaTmOutToIn
            | Self::BetaOmpInToOut
            | Self::BetaOmpOutToIn => None,
        }
    }

    /// Returns `Some(orientation)` iff this state is an α-helical transmembrane state.
    #[inline]
    #[must_use]
    pub const fn alpha_tm_orientation(self) -> Option<MembraneCrossingOrientation> {
        match self {
            Self::AlphaTmInToOut => Some(MembraneCrossingOrientation::InToOut),
            Self::AlphaTmOutToIn => Some(MembraneCrossingOrientation::OutToIn),
            _ => None,
        }
    }

    /// Returns `Some(orientation)` iff this state is a β-barrel OMP strand state.
    #[inline]
    #[must_use]
    pub const fn beta_omp_orientation(self) -> Option<MembraneCrossingOrientation> {
        match self {
            Self::BetaOmpInToOut => Some(MembraneCrossingOrientation::InToOut),
            Self::BetaOmpOutToIn => Some(MembraneCrossingOrientation::OutToIn),
            _ => None,
        }
    }
}

/// Closed 23-state Latent Region Sub-State semi-Markov CRF state space (`PVTOPO04`,
/// `INV-TOPO-V4-CLEAVAGE-AUX-4`) matching `pvault/scripts/topo_train/constants.py::LatentCrfState`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LatentCrfState {
    Inside = 0,
    Outside = 1,
    OmpPeriplasm = 2,
    OmpOutside = 3,
    AlphaTmInToOut = 4,
    AlphaTmOutToIn = 5,
    BetaOmpInToOut = 6,
    BetaOmpOutToIn = 7,
    SpN = 8,
    SpH = 9,
    SpC = 10,
    SpCs = 11,
    LipoN = 12,
    LipoH = 13,
    LipoCs = 14,
    TatN = 15,
    TatH = 16,
    TatC = 17,
    TatCs = 18,
    MtpBody = 19,
    MtpCs = 20,
    CtpBody = 21,
    CtpCs = 22,
}

const _: () = assert!(core::mem::size_of::<LatentCrfState>() == 1);
const _: () = assert!(core::mem::size_of::<Option<LatentCrfState>>() == 1);

/// Exact surjective lookup table mapping each 23-state [`LatentCrfState`] index (`0..23`) onto
/// its canonical 13-state [`CrfState`] index (`0..13`), matching `LATENT23_TO_CANON13`.
pub const LATENT23_TO_CANON13: [CrfState; PVTOPO_NUM_LATENT_CRF_STATES] = [
    CrfState::Inside,
    CrfState::Outside,
    CrfState::OmpPeriplasm,
    CrfState::OmpOutside,
    CrfState::AlphaTmInToOut,
    CrfState::AlphaTmOutToIn,
    CrfState::BetaOmpInToOut,
    CrfState::BetaOmpOutToIn,
    CrfState::SecSpi,
    CrfState::SecSpi,
    CrfState::SecSpi,
    CrfState::SecSpi,
    CrfState::SecSpii,
    CrfState::SecSpii,
    CrfState::SecSpii,
    CrfState::Tat,
    CrfState::Tat,
    CrfState::Tat,
    CrfState::Tat,
    CrfState::Mtp,
    CrfState::Mtp,
    CrfState::Ctp,
    CrfState::Ctp,
];

impl LatentCrfState {
    /// Decodes a `0..=22` latent CRF state index.
    #[inline]
    #[must_use]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Inside),
            1 => Some(Self::Outside),
            2 => Some(Self::OmpPeriplasm),
            3 => Some(Self::OmpOutside),
            4 => Some(Self::AlphaTmInToOut),
            5 => Some(Self::AlphaTmOutToIn),
            6 => Some(Self::BetaOmpInToOut),
            7 => Some(Self::BetaOmpOutToIn),
            8 => Some(Self::SpN),
            9 => Some(Self::SpH),
            10 => Some(Self::SpC),
            11 => Some(Self::SpCs),
            12 => Some(Self::LipoN),
            13 => Some(Self::LipoH),
            14 => Some(Self::LipoCs),
            15 => Some(Self::TatN),
            16 => Some(Self::TatH),
            17 => Some(Self::TatC),
            18 => Some(Self::TatCs),
            19 => Some(Self::MtpBody),
            20 => Some(Self::MtpCs),
            21 => Some(Self::CtpBody),
            22 => Some(Self::CtpCs),
            _ => None,
        }
    }

    /// Returns the `0..23` array index of this latent state.
    #[inline]
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Surjectively collapses this latent sub-state onto its canonical 13-state [`CrfState`].
    #[inline]
    #[must_use]
    pub const fn to_canon13(self) -> CrfState {
        LATENT23_TO_CANON13[self as usize]
    }
}

/// Closed 5-variant N-terminal sorting peptide taxonomy.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TopoSortingKind {
    SecSpi = 1,
    SecSpii = 2,
    Tat = 3,
    Mtp = 4,
    Ctp = 5,
}

const _: () = assert!(core::mem::size_of::<Option<TopoSortingKind>>() == 1);

impl TopoSortingKind {
    /// Returns `true` iff this sorting signal is a secretory signal peptide (`Sec/SPI`, `Sec/SPII`, or `Tat`).
    #[inline]
    #[must_use]
    pub const fn is_signal_peptide(self) -> bool {
        matches!(self, Self::SecSpi | Self::SecSpii | Self::Tat)
    }

    /// Converts this sorting kind into its corresponding soluble [`TopoProteinClass`].
    #[inline]
    #[must_use]
    pub const fn to_protein_class(self) -> TopoProteinClass {
        match self {
            Self::SecSpi => TopoProteinClass::SecSpi,
            Self::SecSpii => TopoProteinClass::SecSpii,
            Self::Tat => TopoProteinClass::Tat,
            Self::Mtp => TopoProteinClass::Mtp,
            Self::Ctp => TopoProteinClass::Ctp,
        }
    }
}

/// Closed 8-class sorting & membrane topology taxonomy.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TopoProteinClass {
    Globular = 0,
    SecSpi = 1,
    SecSpii = 2,
    Tat = 3,
    Mtp = 4,
    Ctp = 5,
    AlphaTm = 6,
    BetaOmp = 7,
}

const _: () = assert!(core::mem::size_of::<Option<TopoProteinClass>>() == 1);

impl TopoProteinClass {
    /// Decodes a `0..=7` class discriminant.
    #[inline]
    #[must_use]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Globular),
            1 => Some(Self::SecSpi),
            2 => Some(Self::SecSpii),
            3 => Some(Self::Tat),
            4 => Some(Self::Mtp),
            5 => Some(Self::Ctp),
            6 => Some(Self::AlphaTm),
            7 => Some(Self::BetaOmp),
            _ => None,
        }
    }

    /// Returns `true` iff this primary class is a soluble secretory signal-peptide class
    /// (`Sec/SPI`, `Sec/SPII`, or `Tat`).
    #[inline]
    #[must_use]
    pub const fn is_soluble_signal_peptide(self) -> bool {
        matches!(self, Self::SecSpi | Self::SecSpii | Self::Tat)
    }

    /// Canonical display name matching training/evaluation receipts.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Globular => "Globular",
            Self::SecSpi => "Sec/SPI",
            Self::SecSpii => "Sec/SPII",
            Self::Tat => "Tat",
            Self::Mtp => "mTP",
            Self::Ctp => "cTP",
            Self::AlphaTm => "AlphaTM",
            Self::BetaOmp => "BetaOMP",
        }
    }
}

/// Directed transmembrane crossing orientation decoded by the CRF.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MembraneCrossingOrientation {
    InToOut = 1,
    OutToIn = 2,
}

const _: () = assert!(core::mem::size_of::<Option<MembraneCrossingOrientation>>() == 1);

/// Decoded 1-based closed transmembrane α-helix or β-OMP strand span `[start_1based, end_1based]`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PvTopoSpan {
    pub start_1based: u16,
    pub end_1based: u16,
    pub orientation: MembraneCrossingOrientation,
}

/// Decoded N-terminal sorting signal prefix (including dual `SP+AlphaTM` and `SP+BetaOMP` chains).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PvTopoSortingSignal {
    pub kind: TopoSortingKind,
    /// Exact contiguous prefix length = 0-based exclusive end = 1-based cleavage end residue.
    pub cleavage_end0: u16,
}

/// Borrowed sequence input accepting either canonical [`Residue`] slices or raw `0..=20` tokens.
#[derive(Copy, Clone, Debug)]
pub enum PvTopoSequence<'a> {
    Residues(&'a [Residue]),
    RawAaU8(&'a [u8]),
}

impl PvTopoSequence<'_> {
    /// Returns the sequence length in residues.
    #[inline]
    #[must_use]
    pub const fn len(self) -> usize {
        match self {
            Self::Residues(s) => s.len(),
            Self::RawAaU8(s) => s.len(),
        }
    }

    /// Returns `true` iff the sequence has zero residues.
    #[inline]
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.len() == 0
    }
}

/// Borrowed per-residue 22-channel Ekeberg MSA profile + column availability flags + `N_eff`.
#[derive(Copy, Clone, Debug)]
pub struct PvTopoMsaInput<'a> {
    /// Flat row-major `[L * 22]` tensor.
    pub profile_f32: &'a [f32],
    /// Per-column availability flags (`len == L`).
    pub has_msa_col: &'a [bool],
    /// Ekeberg effective sequence depth `N_eff` mapped onto channel `43` via [`neff_to_confidence`].
    pub n_eff: f32,
}

/// Borrowed per-residue 6-channel full-length non-slab AFDB 3D features + column availability flags.
#[derive(Copy, Clone, Debug)]
pub struct PvTopo3dInput<'a> {
    /// Flat row-major `[L * 6]` tensor (`[dssp_h, dssp_e, dssp_c, hse_up_norm, plddt_norm, has_3d_col]`).
    pub features_f32: &'a [f32],
    /// Per-column availability flags (`len == L`).
    pub has_3d_col: &'a [bool],
}

/// Cohesive domain input bundle for [`crate::biophysics::pvtopo::infer_pvtopo`].
#[derive(Copy, Clone, Debug)]
pub struct PvTopoInput<'a> {
    pub seq: PvTopoSequence<'a>,
    pub msa: Option<PvTopoMsaInput<'a>>,
    pub struct_3d: Option<PvTopo3dInput<'a>>,
    pub lineage_tax6: LineageTax6,
    pub regime_override: Option<ModalityRegime>,
    /// Optional adversarial guard zeroing 3D channels on residues `0..min(k, L)`.
    pub adversarial_mask_nterm_3d_aa: usize,
}

impl<'a> PvTopoInput<'a> {
    /// Creates a minimal 1D-only input borrowing a [`Residue`] slice.
    #[inline]
    #[must_use]
    pub const fn from_residues(residues: &'a [Residue]) -> Self {
        Self {
            seq: PvTopoSequence::Residues(residues),
            msa: None,
            struct_3d: None,
            lineage_tax6: LineageTax6::Unknown,
            regime_override: None,
            adversarial_mask_nterm_3d_aa: 0,
        }
    }

    /// Creates a minimal 1D-only input borrowing raw `0..=20` amino acid tokens.
    #[inline]
    #[must_use]
    pub const fn from_aa_u8(aa_u8: &'a [u8]) -> Self {
        Self {
            seq: PvTopoSequence::RawAaU8(aa_u8),
            msa: None,
            struct_3d: None,
            lineage_tax6: LineageTax6::Unknown,
            regime_override: None,
            adversarial_mask_nterm_3d_aa: 0,
        }
    }

    /// Attaches a 22-channel Ekeberg MSA profile with continuous `N_eff`.
    #[inline]
    #[must_use]
    pub const fn with_msa(mut self, msa: PvTopoMsaInput<'a>) -> Self {
        self.msa = Some(msa);
        self
    }

    /// Attaches a 6-channel full-length non-slab AFDB 3D feature block.
    #[inline]
    #[must_use]
    pub const fn with_struct_3d(mut self, struct_3d: PvTopo3dInput<'a>) -> Self {
        self.struct_3d = Some(struct_3d);
        self
    }

    /// Sets the 6-bucket biological lineage taxonomy (`LineageTax6`).
    #[inline]
    #[must_use]
    pub const fn with_lineage_tax6(mut self, lineage_tax6: LineageTax6) -> Self {
        self.lineage_tax6 = lineage_tax6;
        self
    }

    /// Sets the taxonomy from a coarse superkingdom via [`LineageTax6::from_coarse_taxonomy`].
    #[inline]
    #[must_use]
    pub const fn with_coarse_tax(mut self, coarse_tax: CoarseTaxonomy) -> Self {
        self.lineage_tax6 = LineageTax6::from_coarse_taxonomy(coarse_tax);
        self
    }

    /// Pins an explicit [`ModalityRegime`] for both channel masking and temperature lookup.
    #[inline]
    #[must_use]
    pub const fn with_regime_override(mut self, regime: ModalityRegime) -> Self {
        self.regime_override = Some(regime);
        self
    }

    /// Masks 3D channels on residues `0..min(k, L)` for adversarial N-terminal 3D guard checks.
    #[inline]
    #[must_use]
    pub const fn with_adversarial_mask_nterm_3d_aa(mut self, k: usize) -> Self {
        self.adversarial_mask_nterm_3d_aa = k;
        self
    }
}

/// Complete deterministic output of single-member or multi-member `PVTOPO04` inference.
#[derive(Clone, Debug)]
pub struct PvTopoPrediction {
    pub primary_class: TopoProteinClass,
    pub sorting_signal: Option<PvTopoSortingSignal>,
    /// Convenience mirror of `sorting_signal.map(|s| s.cleavage_end0)`.
    pub cleavage_end0: Option<u16>,
    pub alpha_tm_spans: Vec<PvTopoSpan>,
    pub beta_omp_spans: Vec<PvTopoSpan>,
    /// Collapsed canonical 13-state Viterbi path (`len == L`).
    pub state_path: Vec<CrfState>,
    /// Exact 23-state latent region sub-state Viterbi path (`len == L`).
    pub latent_state_path: Vec<LatentCrfState>,
    /// Collapsed canonical 13-state Forward-Backward marginals (`len == L`, each row sums to `1.0`).
    pub state_posteriors: Vec<[f32; PVTOPO_NUM_CRF_STATES]>,
    /// Ensemble-averaged 23-state latent CRF emissions (`len == L`).
    pub emissions: Vec<[f32; PVTOPO_NUM_LATENT_CRF_STATES]>,
    /// Calibrated exact sequence-level 8-class posteriors `P(class | x)` indexed by [`TopoProteinClass`].
    pub class_posteriors: [f32; 8],
    pub regime: ModalityRegime,
    pub temperature: f32,
    pub log_z: f32,
    /// Calibrated exact sequence-level class posterior `P(primary_class | x)` in `[0.0, 1.0]`.
    pub class_confidence: f32,
}

/// Fail-closed error enum covering `PVTOPO04` binary validation and inference bounds.
#[derive(Clone, Debug, PartialEq)]
pub enum PvTopoError {
    BufferTooShort {
        actual: usize,
        min_required: usize,
    },
    UnalignedBuffer {
        addr: usize,
        required_align: usize,
    },
    InvalidMagic([u8; 8]),
    UnsupportedVersion {
        found: u32,
        expected: u32,
    },
    UnsupportedArchId(u32),
    UnsupportedFlags(u32),
    UnsupportedWeightDtype(u8),
    InvalidMinTmDuration {
        version: u32,
        value: u8,
    },
    NonZeroReservedBytes,
    HeaderCrcMismatch {
        stored: u32,
        actual: u32,
    },
    PayloadCrcMismatch {
        stored: u32,
        actual: u32,
    },
    PayloadSha256Mismatch,
    InvalidDimensions(&'static str),
    InvalidTemperature {
        regime_idx: usize,
        value: f32,
    },
    InvalidGrammarMask(&'static str),
    LengthMismatch {
        actual: usize,
        expected: u64,
    },
    ProofMismatch(&'static str),
    NonZeroTailPadding {
        member_idx: usize,
        tensor_idx: usize,
    },
    NonFiniteWeight {
        member_idx: usize,
        tensor_idx: usize,
        elem_idx: usize,
    },
    EmptySequence,
    SequenceTooLong {
        len: usize,
        max: u16,
    },
    InvalidAaToken {
        pos: usize,
        token: u8,
    },
    FeatureShapeMismatch {
        modality: &'static str,
        actual: usize,
        expected: usize,
    },
    NonFiniteFeature {
        modality: &'static str,
        index: usize,
    },
    NoLegalCrfPath,
}

impl PvTopoError {
    fn fmt_format_error(&self, f: &mut fmt::Formatter<'_>) -> Option<fmt::Result> {
        match self {
            Self::BufferTooShort {
                actual,
                min_required,
            } => Some(write!(
                f,
                "INV-TOPO-RUST-INFERENCE-1: PVTOPO04 buffer too short ({actual} B < {min_required} B)"
            )),
            Self::UnalignedBuffer {
                addr,
                required_align,
            } => Some(write!(
                f,
                "INV-TOPO-RUST-INFERENCE-1: PVTOPO04 buffer address {addr:#x} is not {required_align}-byte aligned; use mmap or AlignedPvTopoBuf"
            )),
            Self::InvalidMagic(m) => Some(write!(
                f,
                "INV-TOPO-RUST-INFERENCE-1: invalid PVTOPO04 magic {m:?} (expected b\"PVTOPO04\"; legacy PVTOPO01 snapshots are rejected fail-closed)"
            )),
            Self::UnsupportedVersion { found, expected } => Some(write!(
                f,
                "INV-TOPO-RUST-INFERENCE-1: unsupported PVTOPO04 version {found} (expected {expected})"
            )),
            Self::UnsupportedArchId(id) => Some(write!(
                f,
                "INV-TOPO-RUST-INFERENCE-1: unsupported PVTOPO04 arch_id {id} (expected 2=A1V2)"
            )),
            Self::UnsupportedFlags(flags) => Some(write!(
                f,
                "INV-TOPO-RUST-INFERENCE-1: unsupported PVTOPO04 flags {flags:#x} (expected canonical {PVTOPO_CANONICAL_V4_FLAGS:#x})"
            )),
            Self::UnsupportedWeightDtype(dtype) => Some(write!(
                f,
                "INV-TOPO-RUST-INFERENCE-1: unsupported PVTOPO04 weight_dtype {dtype} (expected 0=f32)"
            )),
            Self::InvalidMinTmDuration { version, value } => Some(write!(
                f,
                "INV-TOPO-RUST-INFERENCE-1: invalid PVTOPO04 header min_tm_duration_aa={value} for version {version} (valid 1..={PVTOPO_MAX_MIN_TM_DURATION_AA})"
            )),
            Self::NonZeroReservedBytes => Some(write!(
                f,
                "INV-TOPO-RUST-INFERENCE-1: PVTOPO04 header reserved[21] contains non-zero bytes"
            )),
            Self::HeaderCrcMismatch { stored, actual } => Some(write!(
                f,
                "INV-TOPO-RUST-INFERENCE-1: PVTOPO04 header CRC32C mismatch (stored {stored:#010x}, actual {actual:#010x})"
            )),
            Self::PayloadCrcMismatch { stored, actual } => Some(write!(
                f,
                "INV-TOPO-RUST-INFERENCE-1: PVTOPO04 payload CRC32C mismatch (stored {stored:#010x}, actual {actual:#010x})"
            )),
            Self::PayloadSha256Mismatch => Some(write!(
                f,
                "INV-TOPO-RUST-INFERENCE-1: PVTOPO04 payload SHA-256 digest mismatch"
            )),
            Self::InvalidDimensions(msg) => Some(write!(
                f,
                "INV-TOPO-RUST-INFERENCE-1: invalid PVTOPO04 dimensions: {msg}"
            )),
            Self::InvalidTemperature { regime_idx, value } => Some(write!(
                f,
                "INV-TOPO-RUST-INFERENCE-1: PVTOPO04 temperatures_f32[{regime_idx}]={value} outside [{PVTOPO_TEMP_MIN}, {PVTOPO_TEMP_MAX}]"
            )),
            Self::InvalidGrammarMask(msg) => Some(write!(
                f,
                "INV-TOPO-RUST-INFERENCE-1: invalid PVTOPO04 CRF grammar mask: {msg}"
            )),
            Self::LengthMismatch { actual, expected } => Some(write!(
                f,
                "INV-TOPO-RUST-INFERENCE-1: PVTOPO04 buffer length {actual} B != header expected {expected} B"
            )),
            Self::ProofMismatch(msg) => Some(write!(
                f,
                "INV-TOPO-RUST-INFERENCE-1: PVTOPO04 proof mismatch: {msg}"
            )),
            _ => None,
        }
    }
}

impl fmt::Display for PvTopoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(res) = self.fmt_format_error(f) {
            return res;
        }
        match self {
            Self::NonZeroTailPadding {
                member_idx,
                tensor_idx,
            } => write!(
                f,
                "INV-TOPO-RUST-INFERENCE-1: PVTOPO04 member {member_idx} tensor #{tensor_idx} has non-zero 64B tail padding"
            ),
            Self::NonFiniteWeight {
                member_idx,
                tensor_idx,
                elem_idx,
            } => write!(
                f,
                "INV-TOPO-RUST-INFERENCE-1: PVTOPO04 member {member_idx} tensor #{tensor_idx} has non-finite float32 at elem {elem_idx}"
            ),
            Self::EmptySequence => write!(
                f,
                "INV-TOPO-RUST-INFERENCE-1: cannot run PVTOPO04 inference on empty 0-residue sequence"
            ),
            Self::SequenceTooLong { len, max } => write!(
                f,
                "INV-TOPO-RUST-INFERENCE-1: sequence length {len} exceeds maximum {max}"
            ),
            Self::InvalidAaToken { pos, token } => write!(
                f,
                "INV-TOPO-RUST-INFERENCE-1: invalid aa_u8 token {token} at position {pos} (must be 0..=20)"
            ),
            Self::FeatureShapeMismatch {
                modality,
                actual,
                expected,
            } => write!(
                f,
                "INV-TOPO-RUST-INFERENCE-1: {modality} length {actual} != expected {expected}"
            ),
            Self::NonFiniteFeature { modality, index } => write!(
                f,
                "INV-TOPO-RUST-INFERENCE-1: non-finite float32 in {modality}[{index}]"
            ),
            Self::NoLegalCrfPath => write!(
                f,
                "INV-TOPO-RUST-INFERENCE-1: no legal 23-state CRF path exists for sequence"
            ),
            _ => unreachable!("handled by fmt_format_error"),
        }
    }
}

impl std::error::Error for PvTopoError {}
