//! Closed Domain ADTs & Wire Constants for Zero-Copy `PVTOPO05` 4-in-1 Trafficking,
//! Topology & 10-Compartment Subcellular Localization Inference
//! (`pvault_core::biophysics::pvtopo::types`, `INV-TOPO-V5-WIRE-AND-PARITY-7`, `RM-197`).

use crate::types::Residue;
use core::fmt;
use serde::{Deserialize, Serialize};

/// 8-byte `PVTOPO05` binary file magic (clean wire break replacing `PVTOPO01..04`).
pub const PVTOPO_MAGIC: [u8; 8] = *b"PVTOPO05";
/// Canonical `PVTOPO05` wire format version (`5`).
pub const PVTOPO_VERSION_V5: u32 = 5;
/// Canonical default `PVTOPO05` wire format version (`5`).
pub const PVTOPO_VERSION: u32 = PVTOPO_VERSION_V5;
/// Canonical `PVTOPO05` minimum α-TM helix residency duration in residues.
pub const PVTOPO_DEFAULT_MIN_TM_DURATION_AA: u8 = 15;
/// Maximum permitted `min_tm_duration_aa` bounding expanded CRF state space (`E <= 23 + 2*(32-1) = 85`).
pub const PVTOPO_MAX_MIN_TM_DURATION_AA: u8 = 32;
/// Exact `RawPvTopo5Header` size in bytes (`512 B` = 8 cache lines, zero implicit padding).
pub const PVTOPO_HEADER_BYTES: usize = 512;
/// Byte offset of `header_crc32c` inside `RawPvTopo5Header` (`44..48`).
pub const PVTOPO_HEADER_CRC_OFFSET: usize = 44;
/// Exclusive end byte offset of `header_crc32c` inside `RawPvTopo5Header` (`48`).
pub const PVTOPO_HEADER_CRC_END: usize = 48;
/// Required 64-byte cache-line alignment for header, members, and every tensor slab.
pub const PVTOPO_ALIGN: usize = 64;
/// Maximum number of ensemble members in a `PVTOPO05` file.
pub const PVTOPO_MAX_MEMBERS: usize = 5;
/// Maximum number of dilated residual blocks serialized in a `PVTOPO05` header.
pub const PVTOPO_MAX_BLOCKS: usize = 8;
/// Number of amino-acid one-hot input channels (`0..20` canonical + `20` unknown).
pub const PVTOPO_NUM_AA_TOKENS: usize = 21;
/// Index of unknown/non-canonical amino acid token (`B/Z/J/U/O/X`).
pub const PVTOPO_UNKNOWN_AA_U8: u8 = 20;
/// Number of MSA profile input channels (`20` AA freqs + Ekeberg `gap_frac` + `norm_entropy`).
pub const PVTOPO_MSA_CHANNELS: usize = 22;
/// Number of partial-missingness-safe PSSM profile biophysical channels (`Hessa dG`, `beta-moment`, `dH_msa cliff`).
pub const PVTOPO_PSSM_PROFILE_CHANNELS: usize = 3;
/// Number of per-residue non-slab AFDB 3D input channels (`dssp_h`, `dssp_e`, `dssp_c`, `hse_up_norm`, `plddt_norm`, `has_3d_col`).
pub const PVTOPO_STRUCT_3D_CHANNELS: usize = 6;
/// Number of coarse taxonomy one-hot channels (`Unknown`, `Euk`, `Bac`, `Arc`).
pub const PVTOPO_COARSE_TAX_CHANNELS: usize = 4;
/// Number of 6-bucket biological lineage taxonomy one-hot channels (`LineageTax6`).
pub const PVTOPO_LINEAGE_TAX6_CHANNELS: usize = 6;
/// Number of length-invariant saturating positional encoding channels.
pub const PVTOPO_POS_ENC_CHANNELS: usize = 5;
/// Number of deterministic pure-Rust 1D biophysical feature channels (`18` v4 + `5` v5 motifs = `23`).
pub const PVTOPO_BIOPHYS_1D_CHANNELS: usize = 23;
/// Total `PVTOPO05` per-residue input feature dimension (`21 + 22 + 1 + 3 + 6 + 6 + 5 + 23 = 87`).
pub const PVTOPO_FEATURE_DIM: usize = 87;
/// Canonical number of collapsed graph-disjoint CRF states exposed to downstream surfaces.
pub const PVTOPO_NUM_CRF_STATES: usize = 13;
/// Number of gauge-invariant 18-state ensemble decode states (`13` canonical + `5` pinned `*_CS` states).
pub const PVTOPO_NUM_STATE18_STATES: usize = 18;
/// Number of pinned 1-residue `*_CS` boundary states (`SecSpiCs`, `SecSpiiCs`, `TatCs`, `MtpCs`, `CtpCs`).
pub const PVTOPO_NUM_CS_STATES: usize = 5;
/// Number of latent region sub-states serialized and decoded by `PVTOPO05`.
pub const PVTOPO_NUM_LATENT_CRF_STATES: usize = 23;
/// Number of biological subcellular localization compartments (`LOC10` / `E57`).
pub const PVTOPO_NUM_LOC_CLASSES: usize = 10;
/// Number of `DeepLoc` 2.1 membrane association classes (`MemAssoc4`).
pub const PVTOPO_NUM_MEM_ASSOC: usize = 4;
/// Default `Loc10MemAssocHead` bottleneck width (`24`).
pub const PVTOPO_DEFAULT_LOC_HEAD_BOTTLENECK: u8 = 24;
/// Maximum permitted `Loc10MemAssocHead` bottleneck width (`255`).
pub const PVTOPO_MAX_LOC_HEAD_BOTTLENECK: u8 = 255;
/// Default window width in residues for deterministic `LOC10` top-attended `motif_span` extraction.
pub const PVTOPO_MOTIF_WINDOW_AA: usize = 15;
/// Minimum calibrated compartment probability required to emit a `motif_span` (`0.30`).
pub const PVTOPO_LOC_MOTIF_THRESHOLD: f32 = 0.30;
/// Bitmask of all `13` canonical CRF states (`0x1FFF`).
pub const PVTOPO_ALL_VALID_CRF_MASK: u16 = (1u16 << PVTOPO_NUM_CRF_STATES) - 1;
/// Bitmask of all `18` gauge-invariant decode states (`0x3FFFF`).
pub const PVTOPO_ALL_VALID_STATE18_MASK: u32 = (1u32 << PVTOPO_NUM_STATE18_STATES) - 1;
/// Bitmask of all `23` valid `PVTOPO05` latent CRF states (`0x007F_FFFF`).
pub const PVTOPO_ALL_VALID_LATENT_CRF_MASK: u32 = (1u32 << PVTOPO_NUM_LATENT_CRF_STATES) - 1;
/// Minimum legal Gibbs/sigmoid calibration temperature (`T_min = 0.5`).
pub const PVTOPO_TEMP_MIN: f32 = 0.5;
/// Maximum legal Gibbs/sigmoid calibration temperature (`T_max = 4.0`).
pub const PVTOPO_TEMP_MAX: f32 = 4.0;
/// Maximum permitted channel width preventing malformed-header allocation bombs (`512`, matching `constants.py`).
pub const PVTOPO_MAX_CHANNELS: u16 = 512;
/// Maximum permitted optional `BiGRU` hidden size (`256`, matching `constants.py`).
pub const PVTOPO_MAX_BIGRU_HIDDEN: u16 = 256;
/// Maximum permitted convolution kernel size.
pub const PVTOPO_MAX_KERNEL_SIZE: u8 = 31;
/// Maximum permitted FFN expansion ratio.
pub const PVTOPO_MAX_EXPAND_RATIO: u8 = 8;
/// Default `PVTOPO05` `global_ctx_block_mask` (`(1<<1)|(1<<3)|(1<<5) = 0x2A`).
pub const PVTOPO_DEFAULT_GLOBAL_CTX_BLOCK_MASK: u8 = 0x2A;
/// Default `PVTOPO05` `global_ctx_bottleneck` (`16`).
pub const PVTOPO_DEFAULT_GLOBAL_CTX_BOTTLENECK: u8 = 16;
/// Maximum permitted `global_ctx_bottleneck` preventing stack/heap allocation bombs.
pub const PVTOPO_MAX_GLOBAL_CTX_BOTTLENECK: u8 = 255;
/// Wire `weight_dtype` code for canonical `f32` weights (`0`).
pub const PVTOPO_WEIGHT_DTYPE_F32: u8 = 0;

/// Header flag bit 0: parallel multi-scale stem (`stem_k1` + `stem_k2`).
pub const PVTOPO_FLAG_MULTISCALE_STEM: u32 = 1 << 0;
/// Header flag bit 1: 23-state Latent Region Sub-State semi-Markov CRF.
pub const PVTOPO_FLAG_LATENT23_CRF: u32 = 1 << 1;
/// Header flag bit 2: deterministic `biophys_1d` features.
pub const PVTOPO_FLAG_BIOPHYS_1D: u32 = 1 << 2;
/// Header flag bit 3: 6-bucket `LineageTax6` one-hot.
pub const PVTOPO_FLAG_LINEAGE_TAX6: u32 = 1 << 3;
/// Header flag bit 4: continuous `clamp(log2(1 + N_eff) / 6.0, 0, 1)` MSA depth at channel `43`.
pub const PVTOPO_FLAG_CONTINUOUS_NEFF: u32 = 1 << 4;
/// Header flag bit 5: 3-channel partial-missingness-safe PSSM profile biophysics (`44..47`).
pub const PVTOPO_FLAG_PSSM_PROFILE_3CH: u32 = 1 << 5;
/// Header flag bit 6: 23-channel v5 trafficking/cleavage `biophys_1d` features (`64..87`).
pub const PVTOPO_FLAG_V5_MOTIFS_23CH: u32 = 1 << 6;
/// Header flag bit 7: $O(1)$ `6×23` `LineageTax6 -> CRF` start prior.
pub const PVTOPO_FLAG_TAX_CRF_START_BIAS: u32 = 1 << 7;
/// Header flag bit 8: gauge-invariant `18`-state `*_CS`-preserving Posterior-Viterbi decode.
pub const PVTOPO_FLAG_STATE18_CS_DECODE: u32 = 1 << 8;
/// Header flag bit 9: decoupled `Loc10MemAssocHead` (`LOC10` + `MemAssoc4`).
pub const PVTOPO_FLAG_LOC10_MEMASSOC4: u32 = 1 << 9;
/// Optional header flag bit 10: concat `[pooled, g_mean, g_max, tax6]` (`3*D + 6`) into `loc_fc1`.
pub const PVTOPO_FLAG_LOC10_GLOBAL_CTX: u32 = 1 << 10;

/// Required canonical `PVTOPO05` header flags bitmask (`0x3FF`).
pub const PVTOPO_V5_CANONICAL_FLAGS: u32 = PVTOPO_FLAG_MULTISCALE_STEM
    | PVTOPO_FLAG_LATENT23_CRF
    | PVTOPO_FLAG_BIOPHYS_1D
    | PVTOPO_FLAG_LINEAGE_TAX6
    | PVTOPO_FLAG_CONTINUOUS_NEFF
    | PVTOPO_FLAG_PSSM_PROFILE_3CH
    | PVTOPO_FLAG_V5_MOTIFS_23CH
    | PVTOPO_FLAG_TAX_CRF_START_BIAS
    | PVTOPO_FLAG_STATE18_CS_DECODE
    | PVTOPO_FLAG_LOC10_MEMASSOC4;

/// Superset of all valid `PVTOPO05` header flag bits (`0x7FF`, canonical + optional global ctx).
pub const PVTOPO_V5_VALID_FLAGS_MASK: u32 =
    PVTOPO_V5_CANONICAL_FLAGS | PVTOPO_FLAG_LOC10_GLOBAL_CTX;

/// Single-source-of-truth N-terminal column window (`0..70`) over which `PVTOPO` MSA aggregation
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

/// Closed neural architecture discriminant serialized in `PVTOPO05` headers.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PvTopoArchId {
    /// `PVTOPO05` `A1-V2-Loc10`: multi-scale (`k=3+9`) stem + dilated depthwise `ConvNeXt` +
    /// `MaskedGlobalContextGate` `FiLM` + 23-state Latent-CS CRF (`6×23` `tax_crf_bias`) +
    /// decoupled `Loc10MemAssocHead` (`bigru_hidden == 0`).
    A1V2Loc10 = 3,
    /// `PVTOPO05` `A1-V2-BiGRU-Loc10`: `A1-V2-Loc10` with a 1-layer bidirectional GRU (`1 <= bigru_hidden <= 256`).
    A1V2BiGruLoc10 = 4,
}

const _: () = assert!(core::mem::size_of::<PvTopoArchId>() == 1);
const _: () = assert!(core::mem::size_of::<Option<PvTopoArchId>>() == 1);

impl PvTopoArchId {
    /// Decodes a raw `u32` wire discriminant into [`Self`] (fail-closed rejecting legacy `1`/`2`).
    #[inline]
    #[must_use]
    pub const fn from_u32(raw: u32) -> Option<Self> {
        match raw {
            3 => Some(Self::A1V2Loc10),
            4 => Some(Self::A1V2BiGruLoc10),
            _ => None,
        }
    }

    /// Canonical architecture display string.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::A1V2Loc10 => "A1V2Loc10",
            Self::A1V2BiGruLoc10 => "A1V2BiGruLoc10",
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

/// Closed 6-bucket biological `tax.pvtax` lineage (`0..=5`) encoded at channels `53..59` of `PVTOPO05`.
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

    /// Returns the `0..6` channel offset inside `SLICE_TAX6_V5`.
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

/// Closed 4-regime inference modality specification indexing the 3 calibration temperature tables.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ModalityRegime {
    Seq1dOnly = 0,
    Seq1dMsa = 1,
    Seq1d3d = 2,
    Seq1dMsa3d = 3,
}

const _: () = assert!(core::mem::size_of::<ModalityRegime>() == 1);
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

    /// Returns the `0..4` index into per-regime temperature arrays.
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
/// query, VEP, and web surfaces.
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

/// Gauge-invariant 18-state ensemble decode state space (`13` canonical biological states + `5`
/// pinned 1-residue `*_CS` boundary states, `INV-TOPO-V5-STATE18-CS-DECODE-4`), matching
/// `pvault/scripts/topo_train/constants.py::State18`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum State18 {
    Inside = 0,
    Outside = 1,
    OmpPeriplasm = 2,
    OmpOutside = 3,
    SecSpiBody = 4,
    SecSpiiBody = 5,
    TatBody = 6,
    MtpBody = 7,
    CtpBody = 8,
    AlphaTmInToOut = 9,
    AlphaTmOutToIn = 10,
    BetaOmpInToOut = 11,
    BetaOmpOutToIn = 12,
    SecSpiCs = 13,
    SecSpiiCs = 14,
    TatCs = 15,
    MtpCs = 16,
    CtpCs = 17,
}

const _: () = assert!(core::mem::size_of::<State18>() == 1);
const _: () = assert!(core::mem::size_of::<Option<State18>>() == 1);

impl State18 {
    /// Decodes a `0..=17` gauge-invariant state index.
    #[inline]
    #[must_use]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Inside),
            1 => Some(Self::Outside),
            2 => Some(Self::OmpPeriplasm),
            3 => Some(Self::OmpOutside),
            4 => Some(Self::SecSpiBody),
            5 => Some(Self::SecSpiiBody),
            6 => Some(Self::TatBody),
            7 => Some(Self::MtpBody),
            8 => Some(Self::CtpBody),
            9 => Some(Self::AlphaTmInToOut),
            10 => Some(Self::AlphaTmOutToIn),
            11 => Some(Self::BetaOmpInToOut),
            12 => Some(Self::BetaOmpOutToIn),
            13 => Some(Self::SecSpiCs),
            14 => Some(Self::SecSpiiCs),
            15 => Some(Self::TatCs),
            16 => Some(Self::MtpCs),
            17 => Some(Self::CtpCs),
            _ => None,
        }
    }

    /// Returns the `0..18` array index of this state.
    #[inline]
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Re-collapses this 18-state label onto canonical 13-state [`CrfState`].
    #[inline]
    #[must_use]
    pub const fn to_canon13(self) -> CrfState {
        STATE18_TO_CANON13[self as usize]
    }
}

/// Closed 23-state Latent Region Sub-State semi-Markov CRF state space (`PVTOPO05`), matching
/// `pvault/scripts/topo_train/constants.py::LatentCrfState`.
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

/// Exact surjective lookup table mapping each 23-state [`LatentCrfState`] (`0..23`) onto its
/// gauge-invariant 18-state [`State18`] (`0..18`), matching `LATENT23_TO_STATE18`.
pub const LATENT23_TO_STATE18: [State18; PVTOPO_NUM_LATENT_CRF_STATES] = [
    State18::Inside,
    State18::Outside,
    State18::OmpPeriplasm,
    State18::OmpOutside,
    State18::AlphaTmInToOut,
    State18::AlphaTmOutToIn,
    State18::BetaOmpInToOut,
    State18::BetaOmpOutToIn,
    State18::SecSpiBody,
    State18::SecSpiBody,
    State18::SecSpiBody,
    State18::SecSpiCs,
    State18::SecSpiiBody,
    State18::SecSpiiBody,
    State18::SecSpiiCs,
    State18::TatBody,
    State18::TatBody,
    State18::TatBody,
    State18::TatCs,
    State18::MtpBody,
    State18::MtpCs,
    State18::CtpBody,
    State18::CtpCs,
];

/// Exact surjective lookup table mapping each 18-state [`State18`] (`0..18`) back onto canonical
/// 13-state [`CrfState`] (`0..13`), matching `STATE18_TO_CANON13`.
pub const STATE18_TO_CANON13: [CrfState; PVTOPO_NUM_STATE18_STATES] = [
    CrfState::Inside,
    CrfState::Outside,
    CrfState::OmpPeriplasm,
    CrfState::OmpOutside,
    CrfState::SecSpi,
    CrfState::SecSpii,
    CrfState::Tat,
    CrfState::Mtp,
    CrfState::Ctp,
    CrfState::AlphaTmInToOut,
    CrfState::AlphaTmOutToIn,
    CrfState::BetaOmpInToOut,
    CrfState::BetaOmpOutToIn,
    CrfState::SecSpi,
    CrfState::SecSpii,
    CrfState::Tat,
    CrfState::Mtp,
    CrfState::Ctp,
];

/// Exact ordered indices of the 5 pinned `*_CS` states inside `State18` (`[13, 14, 15, 16, 17]`).
pub const STATE18_CS_INDICES: [usize; PVTOPO_NUM_CS_STATES] = [
    State18::SecSpiCs as usize,
    State18::SecSpiiCs as usize,
    State18::TatCs as usize,
    State18::MtpCs as usize,
    State18::CtpCs as usize,
];

// Compile-time proof that `LATENT23 -> STATE18 -> CANON13` equals `LATENT23 -> CANON13`.
const _: () = {
    let mut i = 0usize;
    while i < PVTOPO_NUM_LATENT_CRF_STATES {
        let s18 = LATENT23_TO_STATE18[i] as usize;
        assert!(STATE18_TO_CANON13[s18] as u8 == LATENT23_TO_CANON13[i] as u8);
        i += 1;
    }
};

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

    /// Surjectively collapses this latent sub-state onto its gauge-invariant 18-state [`State18`].
    #[inline]
    #[must_use]
    pub const fn to_state18(self) -> State18 {
        LATENT23_TO_STATE18[self as usize]
    }
}

/// Closed 10-compartment biological localization taxonomy (`E57` `PVLOC01` / `DeepLoc 2.0`),
/// matching `pvault/scripts/topo_train/constants.py::SubcellularCompartment` in canonical order.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum SubcellularCompartment {
    Cytoplasm = 0,
    Nucleus = 1,
    Extracellular = 2,
    CellMembrane = 3,
    Mitochondrion = 4,
    Plastid = 5,
    Er = 6,
    Golgi = 7,
    LysosomeVacuole = 8,
    Peroxisome = 9,
}

const _: () = assert!(core::mem::size_of::<SubcellularCompartment>() == 1);
const _: () = assert!(core::mem::size_of::<Option<SubcellularCompartment>>() == 1);

impl SubcellularCompartment {
    /// All 10 compartments in canonical `LOC10` index order (`0..10`).
    pub const ALL: [Self; PVTOPO_NUM_LOC_CLASSES] = [
        Self::Cytoplasm,
        Self::Nucleus,
        Self::Extracellular,
        Self::CellMembrane,
        Self::Mitochondrion,
        Self::Plastid,
        Self::Er,
        Self::Golgi,
        Self::LysosomeVacuole,
        Self::Peroxisome,
    ];

    /// Decodes a `0..=9` canonical `LOC10` index.
    #[inline]
    #[must_use]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Cytoplasm),
            1 => Some(Self::Nucleus),
            2 => Some(Self::Extracellular),
            3 => Some(Self::CellMembrane),
            4 => Some(Self::Mitochondrion),
            5 => Some(Self::Plastid),
            6 => Some(Self::Er),
            7 => Some(Self::Golgi),
            8 => Some(Self::LysosomeVacuole),
            9 => Some(Self::Peroxisome),
            _ => None,
        }
    }

    /// Returns the `0..10` canonical array index.
    #[inline]
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Canonical display name matching `constants.py::SubcellularCompartment.display_name`.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cytoplasm => "Cytoplasm",
            Self::Nucleus => "Nucleus",
            Self::Extracellular => "Extracellular",
            Self::CellMembrane => "CellMembrane",
            Self::Mitochondrion => "Mitochondrion",
            Self::Plastid => "Plastid",
            Self::Er => "Er",
            Self::Golgi => "Golgi",
            Self::LysosomeVacuole => "LysosomeVacuole",
            Self::Peroxisome => "Peroxisome",
        }
    }
}

/// Exact `6 × 10` biological taxonomy feasibility mask (`INV-TOPO-V5-LOC10-MEMASSOC-HEAD-5`),
/// matching `constants.py::LOC10_TAX_MASK`:
/// - Row `0` (`Unknown`): all 10 compartments enabled (abstain zero-masks).
/// - Row `1` (`EukNonPlastid`): `Plastid` (`5`) masked `false`; other 9 enabled.
/// - Row `2` (`EukPlastid`): all 10 enabled.
/// - Rows `3..=5` (`BacGramNeg`, `BacGramPos`, `Arc`): `{Cytoplasm, Extracellular, CellMembrane}`
///   enabled; all 7 eukaryotic organelles masked `false`.
pub const LOC10_TAX_MASK: [[bool; PVTOPO_NUM_LOC_CLASSES]; PVTOPO_LINEAGE_TAX6_CHANNELS] = [
    [true, true, true, true, true, true, true, true, true, true], // 0: Unknown
    [true, true, true, true, true, false, true, true, true, true], // 1: EukNonPlastid
    [true, true, true, true, true, true, true, true, true, true], // 2: EukPlastid
    [
        true, false, true, true, false, false, false, false, false, false,
    ], // 3: BacGramNeg
    [
        true, false, true, true, false, false, false, false, false, false,
    ], // 4: BacGramPos
    [
        true, false, true, true, false, false, false, false, false, false,
    ], // 5: Arc
];

/// Closed 4-class `DeepLoc 2.1` membrane association taxonomy, matching
/// `pvault/scripts/topo_train/constants.py::MembraneAssociationKind` in canonical order.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum MembraneAssociationKind {
    Soluble = 0,
    Transmembrane = 1,
    Peripheral = 2,
    LipidAnchored = 3,
}

const _: () = assert!(core::mem::size_of::<MembraneAssociationKind>() == 1);
const _: () = assert!(core::mem::size_of::<Option<MembraneAssociationKind>>() == 1);

impl MembraneAssociationKind {
    /// All 4 membrane-association kinds in canonical `MemAssoc4` index order (`0..4`).
    pub const ALL: [Self; PVTOPO_NUM_MEM_ASSOC] = [
        Self::Soluble,
        Self::Transmembrane,
        Self::Peripheral,
        Self::LipidAnchored,
    ];

    /// Decodes a `0..=3` canonical `MemAssoc4` index.
    #[inline]
    #[must_use]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Soluble),
            1 => Some(Self::Transmembrane),
            2 => Some(Self::Peripheral),
            3 => Some(Self::LipidAnchored),
            _ => None,
        }
    }

    /// Returns the `0..4` canonical array index.
    #[inline]
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Canonical display name matching `constants.py::MembraneAssociationKind.display_name`.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Soluble => "Soluble",
            Self::Transmembrane => "Transmembrane",
            Self::Peripheral => "Peripheral",
            Self::LipidAnchored => "LipidAnchored",
        }
    }
}

/// Deterministic 1-based closed top-attended residue window (`W_eff = min(15, L)`) for one
/// `LOC10` compartment (`INV-TOPO-V5-LOC10-MEMASSOC-HEAD-5`).
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LocMotifSpan {
    pub start_1based: u32,
    pub end_1based: u32,
    pub attention_mass: f32,
}

/// Calibrated 10-compartment multi-label localization prediction + per-compartment motif spans
/// (`INV-TOPO-V5-LOC10-MEMASSOC-HEAD-5`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Loc10Prediction {
    /// Calibrated taxonomy-masked sigmoid probabilities indexed by [`SubcellularCompartment`].
    pub probs: [f32; PVTOPO_NUM_LOC_CLASSES],
    /// Deterministic `W_eff = min(15, L)` top-attended motif spans (`None` when taxonomy-masked
    /// or `probs[c] < 0.30`).
    pub motif_spans: [Option<LocMotifSpan>; PVTOPO_NUM_LOC_CLASSES],
}

impl Loc10Prediction {
    /// Returns the calibrated probability for `compartment`.
    #[inline]
    #[must_use]
    pub const fn prob(&self, compartment: SubcellularCompartment) -> f32 {
        self.probs[compartment.index()]
    }

    /// Returns the top-attended motif span for `compartment`, if emitted.
    #[inline]
    #[must_use]
    pub const fn motif_span(&self, compartment: SubcellularCompartment) -> Option<LocMotifSpan> {
        self.motif_spans[compartment.index()]
    }

    /// Returns the `6 × 10` biological taxonomy feasibility mask row for `lineage_tax6`.
    #[inline]
    #[must_use]
    pub const fn tax_mask(lineage_tax6: LineageTax6) -> [bool; PVTOPO_NUM_LOC_CLASSES] {
        LOC10_TAX_MASK[lineage_tax6.index()]
    }

    /// Returns up to `max_k` compartments with probability `>= min_prob`, sorted descending by
    /// probability (ties broken deterministically by smallest canonical compartment index).
    #[must_use]
    pub fn top_compartments(
        &self,
        min_prob: f32,
        max_k: usize,
    ) -> Vec<(SubcellularCompartment, f32)> {
        if max_k == 0 {
            return Vec::new();
        }
        let mut items: Vec<(SubcellularCompartment, f32)> = SubcellularCompartment::ALL
            .iter()
            .copied()
            .filter_map(|c| {
                let p = self.probs[c.index()];
                (p.is_finite() && p >= min_prob).then_some((c, p))
            })
            .collect();
        items.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        items.truncate(max_k);
        items
    }
}

/// Calibrated 4-class `DeepLoc 2.1` multi-label membrane association prediction
/// (`INV-TOPO-V5-LOC10-MEMASSOC-HEAD-5`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct MemAssoc4Prediction {
    /// Calibrated independent sigmoid probabilities indexed by [`MembraneAssociationKind`].
    pub probs: [f32; PVTOPO_NUM_MEM_ASSOC],
}

impl MemAssoc4Prediction {
    /// Returns the calibrated probability for `kind`.
    #[inline]
    #[must_use]
    pub const fn prob(&self, kind: MembraneAssociationKind) -> f32 {
        self.probs[kind.index()]
    }

    /// Returns the highest-probability [`MembraneAssociationKind`] and its score (ties broken
    /// deterministically by smallest canonical index).
    #[must_use]
    pub fn primary(&self) -> (MembraneAssociationKind, f32) {
        let mut best_kind = MembraneAssociationKind::Soluble;
        let mut best_prob = self.probs[0];
        for &kind in &MembraneAssociationKind::ALL[1..] {
            let p = self.probs[kind.index()];
            if p > best_prob {
                best_prob = p;
                best_kind = kind;
            }
        }
        (best_kind, best_prob)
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

const _: () = assert!(core::mem::size_of::<TopoSortingKind>() == 1);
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

const _: () = assert!(core::mem::size_of::<TopoProteinClass>() == 1);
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

const _: () = assert!(core::mem::size_of::<MembraneCrossingOrientation>() == 1);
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

/// Complete deterministic output of single-member or multi-member `PVTOPO05` inference.
#[derive(Clone, Debug)]
pub struct PvTopoPrediction {
    pub primary_class: TopoProteinClass,
    pub sorting_signal: Option<PvTopoSortingSignal>,
    /// Convenience mirror of `sorting_signal.map(|s| s.cleavage_end0)`.
    pub cleavage_end0: Option<u16>,
    pub alpha_tm_spans: Vec<PvTopoSpan>,
    pub beta_omp_spans: Vec<PvTopoSpan>,
    /// Collapsed canonical 13-state Posterior-Viterbi path (`len == L`).
    pub state_path: Vec<CrfState>,
    /// Gauge-invariant 18-state `*_CS`-preserving Posterior-Viterbi path (`len == L`).
    pub state18_path: Vec<State18>,
    /// Exact 23-state latent region sub-state Viterbi path (`len == L` for `K=1`, empty for `K>1`).
    pub latent_state_path: Vec<LatentCrfState>,
    /// Canonical 13-state Forward-Backward marginals (`len == L`, each row sums to `1.0`,
    /// re-collapsed `*_Body + *_CS -> *` per `INV-TOPO-V5-STATE18-CS-DECODE-4`).
    pub state_posteriors: Vec<[f32; PVTOPO_NUM_CRF_STATES]>,
    /// Pinned 1-residue `*_CS` boundary posteriors `[SecSpiCs, SecSpiiCs, TatCs, MtpCs, CtpCs]`
    /// (`len == L`).
    pub cs_posteriors: Vec<[f32; PVTOPO_NUM_CS_STATES]>,
    /// Ensemble-averaged 23-state latent CRF emissions (`len == L`).
    pub emissions: Vec<[f32; PVTOPO_NUM_LATENT_CRF_STATES]>,
    /// Calibrated exact sequence-level 8-class posteriors `P(class | x)` indexed by [`TopoProteinClass`].
    pub class_posteriors: [f32; 8],
    /// Calibrated taxonomy-masked 10-compartment localization posteriors + motif spans (`E57`).
    pub loc10: Loc10Prediction,
    /// Calibrated 4-class `DeepLoc 2.1` membrane association posteriors.
    pub mem_assoc4: MemAssoc4Prediction,
    pub regime: ModalityRegime,
    pub temperature: f32,
    pub log_z: f32,
    /// Calibrated exact sequence-level class posterior `P(primary_class | x)` in `[0.0, 1.0]`.
    pub class_confidence: f32,
}

/// Identifies which temperature table failed bounds validation in `RawPvTopo5Header`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum TemperatureTableKind {
    Crf = 1,
    Loc10 = 2,
    MemAssoc4 = 3,
}

const _: () = assert!(core::mem::size_of::<TemperatureTableKind>() == 1);
const _: () = assert!(core::mem::size_of::<Option<TemperatureTableKind>>() == 1);

impl TemperatureTableKind {
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Crf => "crf_temperatures_f32",
            Self::Loc10 => "loc10_temperatures_f32",
            Self::MemAssoc4 => "memassoc4_temperatures_f32",
        }
    }
}

/// Fail-closed error enum covering `PVTOPO05` binary validation and inference bounds.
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
        table: TemperatureTableKind,
        regime_idx: usize,
        class_idx: usize,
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
                "INV-TOPO-V5-WIRE-AND-PARITY-7: PVTOPO05 buffer too short ({actual} B < {min_required} B)"
            )),
            Self::UnalignedBuffer {
                addr,
                required_align,
            } => Some(write!(
                f,
                "INV-TOPO-V5-WIRE-AND-PARITY-7: PVTOPO05 buffer address {addr:#x} is not {required_align}-byte aligned; use mmap or AlignedPvTopoBuf"
            )),
            Self::InvalidMagic(m) => Some(write!(
                f,
                "INV-TOPO-V5-WIRE-AND-PARITY-7: invalid PVTOPO05 magic {m:?} (expected b\"PVTOPO05\"; legacy PVTOPO01..04 snapshots are rejected fail-closed)"
            )),
            Self::UnsupportedVersion { found, expected } => Some(write!(
                f,
                "INV-TOPO-V5-WIRE-AND-PARITY-7: unsupported PVTOPO05 version {found} (expected {expected})"
            )),
            Self::UnsupportedArchId(id) => Some(write!(
                f,
                "INV-TOPO-V5-WIRE-AND-PARITY-7: unsupported PVTOPO05 arch_id {id} (expected 3=A1V2Loc10 or 4=A1V2BiGruLoc10)"
            )),
            Self::UnsupportedFlags(flags) => Some(write!(
                f,
                "INV-TOPO-V5-WIRE-AND-PARITY-7: unsupported PVTOPO05 flags {flags:#x} (required {PVTOPO_V5_CANONICAL_FLAGS:#x}, valid mask {PVTOPO_V5_VALID_FLAGS_MASK:#x})"
            )),
            Self::UnsupportedWeightDtype(dtype) => Some(write!(
                f,
                "INV-TOPO-V5-WIRE-AND-PARITY-7: unsupported PVTOPO05 weight_dtype {dtype} (expected 0=f32)"
            )),
            Self::InvalidMinTmDuration { version, value } => Some(write!(
                f,
                "INV-TOPO-V5-WIRE-AND-PARITY-7: invalid PVTOPO05 min_tm_duration_aa={value} for version {version} (valid 1..={PVTOPO_MAX_MIN_TM_DURATION_AA})"
            )),
            Self::NonZeroReservedBytes => Some(write!(
                f,
                "INV-TOPO-V5-WIRE-AND-PARITY-7: PVTOPO05 header reserved[48] contains non-zero bytes"
            )),
            Self::HeaderCrcMismatch { stored, actual } => Some(write!(
                f,
                "INV-TOPO-V5-WIRE-AND-PARITY-7: PVTOPO05 header CRC32C mismatch (stored {stored:#010x}, actual {actual:#010x})"
            )),
            Self::PayloadCrcMismatch { stored, actual } => Some(write!(
                f,
                "INV-TOPO-V5-WIRE-AND-PARITY-7: PVTOPO05 payload CRC32C mismatch (stored {stored:#010x}, actual {actual:#010x})"
            )),
            Self::PayloadSha256Mismatch => Some(write!(
                f,
                "INV-TOPO-V5-WIRE-AND-PARITY-7: PVTOPO05 payload SHA-256 digest mismatch"
            )),
            Self::InvalidDimensions(msg) => Some(write!(
                f,
                "INV-TOPO-V5-WIRE-AND-PARITY-7: invalid PVTOPO05 dimensions: {msg}"
            )),
            Self::InvalidTemperature {
                table,
                regime_idx,
                class_idx,
                value,
            } => Some(write!(
                f,
                "INV-TOPO-V5-WIRE-AND-PARITY-7: PVTOPO05 {}[{regime_idx}][{class_idx}]={value} outside [{PVTOPO_TEMP_MIN}, {PVTOPO_TEMP_MAX}]",
                table.as_str()
            )),
            Self::InvalidGrammarMask(msg) => Some(write!(
                f,
                "INV-TOPO-V5-WIRE-AND-PARITY-7: invalid PVTOPO05 CRF grammar mask: {msg}"
            )),
            Self::LengthMismatch { actual, expected } => Some(write!(
                f,
                "INV-TOPO-V5-WIRE-AND-PARITY-7: PVTOPO05 buffer length {actual} B != header expected {expected} B"
            )),
            Self::ProofMismatch(msg) => Some(write!(
                f,
                "INV-TOPO-V5-WIRE-AND-PARITY-7: PVTOPO05 proof mismatch: {msg}"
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
                "INV-TOPO-V5-WIRE-AND-PARITY-7: PVTOPO05 member {member_idx} tensor #{tensor_idx} has non-zero 64B tail padding"
            ),
            Self::NonFiniteWeight {
                member_idx,
                tensor_idx,
                elem_idx,
            } => write!(
                f,
                "INV-TOPO-V5-WIRE-AND-PARITY-7: PVTOPO05 member {member_idx} tensor #{tensor_idx} has non-finite float32 at elem {elem_idx}"
            ),
            Self::EmptySequence => write!(
                f,
                "INV-TOPO-V5-WIRE-AND-PARITY-7: cannot run PVTOPO05 inference on empty 0-residue sequence"
            ),
            Self::SequenceTooLong { len, max } => write!(
                f,
                "INV-TOPO-V5-WIRE-AND-PARITY-7: sequence length {len} exceeds maximum {max}"
            ),
            Self::InvalidAaToken { pos, token } => write!(
                f,
                "INV-TOPO-V5-WIRE-AND-PARITY-7: invalid aa_u8 token {token} at position {pos} (must be 0..=20)"
            ),
            Self::FeatureShapeMismatch {
                modality,
                actual,
                expected,
            } => write!(
                f,
                "INV-TOPO-V5-WIRE-AND-PARITY-7: {modality} length {actual} != expected {expected}"
            ),
            Self::NonFiniteFeature { modality, index } => write!(
                f,
                "INV-TOPO-V5-WIRE-AND-PARITY-7: non-finite float32 in {modality}[{index}]"
            ),
            Self::NoLegalCrfPath => write!(
                f,
                "INV-TOPO-V5-WIRE-AND-PARITY-7: no legal 23-state/18-state CRF path exists for sequence"
            ),
            _ => unreachable!("handled by fmt_format_error"),
        }
    }
}

impl std::error::Error for PvTopoError {}
