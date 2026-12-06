//! Pure-Rust Zero-Copy `ProteinMPNN` / `SolubleMPNN` Inverse-Folding Engine (`pvault_3d::mpnn`).
//!
//! Implements exact canonical Dauparas et al. (2022) *Science* 378:49–56 backbone featurization,
//! 3-layer message-passing encoder, and 3-layer autoregressive decoder alongside exact zero-leakage
//! Dutton et al. (2024) *ProteinMPNN-ddG* binary-tree tied decoding (`work_efficient_decode_last`),
//! backed by 64-byte-aligned zero-copy `PVMPNN01` `F32` weight sidecars (`#![deny(unsafe_code)]`,
//! `wasm32-unknown-unknown` `simd128` clean, zero external ML dependencies).

pub mod features;
pub mod format;
pub mod kernel;
pub mod scoring;

use crate::nerf::{BackboneResidueAtoms, PolymerGapRun};
use core::fmt;
use pvault_core::types::Residue;

pub use crate::mpnn::features::{
    PreparedBackboneFeatures, build_atom_membrane_labels, build_atom_membrane_labels_from_slab,
    dauparas_virtual_cb, prepare_backbone_features,
};
pub use crate::mpnn::format::{
    AlignedWeightsBuf, DecLayerWeights, EncLayerWeights, LayerNormWeights, LinearWeights,
    MAX_MPNN_K_NEIGHBORS, MAX_MPNN_MAX_REL_POS, MembraneNodeWeights, MpnnConfig, MpnnDtype,
    MpnnFormatError, MpnnModelKind, MpnnWeightsProof, MpnnWeightsView, PVMPNN_ALIGN,
    PVMPNN_HEADER_BYTES, PVMPNN_MAGIC, PVMPNN_VERSION, RawMpnnHeader,
    canonical_tensor_lengths_for_kind, crc32c_castagnoli, serialize_mpnn_weights,
    validate_mpnn_bytes,
};
pub use crate::mpnn::kernel::MpnnScratch;
pub use crate::mpnn::scoring::{
    DEFAULT_MULTINOISE_COMPANION_WEIGHT, DEFAULT_MULTINOISE_PRIMARY_WEIGHT, MpnnCausalOutput,
    MpnnEncodedBackbone, MpnnTiedDdgOutput, MpnnUnconditionalOutput, MpnnWeightedCheckpoint,
    canonical_tied_decoding_order, canonical_tied_decoding_order_with_context,
    combine_per_site_membrane_and_soluble_tied_ddg, combine_tied_ddg_outputs, encode_backbone,
    encode_backbone_from_prepared, encode_backbone_with_scratch, forward_causal,
    forward_causal_from_encoded, score_sequence_causal_multi_order,
    score_sequence_causal_multi_order_from_encoded, score_single_mutants_tied_ddg,
    score_single_mutants_tied_ddg_ensemble, score_single_mutants_tied_ddg_from_encoded,
    score_single_mutants_tied_ddg_from_prepared, score_single_mutants_tied_ddg_target_only,
    score_single_mutants_tied_ddg_target_only_from_encoded,
    score_single_mutants_tied_ddg_target_only_from_prepared,
    score_single_mutants_tied_ddg_target_only_weighted_ensemble,
    score_single_mutants_tied_ddg_weighted_ensemble, tied_tree_bits, unconditional_probs,
    unconditional_probs_from_encoded,
};

/// Hard per-chain residue ceiling for `ProteinMPNN` / `SolubleMPNN` audit & rescue execution
/// (`INV-MPNN-WAVE2-BOUNDED-MEM-3`), bounding transient encoder + tied-tree decoder heap to
/// `<= 180 MiB` and single-thread latency to `<= 2.5 s`.
pub const MAX_MPNN_RESIDUES: usize = 2_048;

/// Canonical Dauparas `ProteinMPNN` 21-token alphabet: `"ACDEFGHIKLMNPQRSTVWYX"`.
pub const MPNN_ALPHABET: &[u8; 21] = b"ACDEFGHIKLMNPQRSTVWYX";
/// Number of canonical amino acids (`0..20`, `A..Y`).
pub const MPNN_CANONICAL_AA_COUNT: usize = 20;
/// Total `ProteinMPNN` vocabulary size (`20` canonical + `1` unknown `'X'`).
pub const MPNN_VOCAB_SIZE: usize = 21;

/// Number of categorical per-residue membrane environment classes in Dauparas et al. (2025)
/// `per_residue_label_membrane_mpnn` (`0 = Soluble`, `1 = Interface`, `2 = Buried`).
pub const MEMBRANE_NUM_CLASSES: usize = 3;

/// Number of juxtamembrane residues flanking each Hessa et al. (2007) TM helix cap labeled as
/// [`MembraneResidueLabel::Interface`] (`4 aa` ≈ `5.5–6.0 Å` phospholipid headgroup interface zone;
/// White & Wimley 1999; Lomize et al. 2012; `INV-MPNN-MEMBRANE-1`).
pub const MEMBRANE_INTERFACE_FLANK_RESIDUES: usize = 4;

/// Closed 3-variant per-residue transmembrane environment label for Dauparas et al. (2025)
/// *Nature Methods* `per_residue_label_membrane_mpnn` (`INV-MPNN-MEMBRANE-1`).
///
/// Discriminants match `dauparas/LigandMPNN` `run.py` / `ProteinFeaturesMembrane(num_classes=3)`
/// exact one-hot indices (`0 = Soluble/other`, `1 = Interface`, `2 = Buried`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MembraneResidueLabel {
    /// Aqueous / soluble / non-membrane residue (class index `0`).
    #[default]
    Soluble = 0,
    /// Membrane-water phospholipid headgroup interface residue (class index `1`).
    Interface = 1,
    /// Hydrophobic lipid-bilayer transmembrane core residue (class index `2`).
    Buried = 2,
}

const _: () = assert!(core::mem::size_of::<MembraneResidueLabel>() == 1);
const _: () = assert!(core::mem::size_of::<Option<MembraneResidueLabel>>() == 1);

impl MembraneResidueLabel {
    /// Returns the canonical `dauparas/LigandMPNN` one-hot class index in `0..3`.
    #[inline]
    #[must_use]
    pub const fn as_usize(self) -> usize {
        self as usize
    }

    /// Idempotent precedence join (`Buried > Interface > Soluble`).
    #[inline]
    #[must_use]
    pub const fn join(self, other: Self) -> Self {
        if (self as u8) >= (other as u8) {
            self
        } else {
            other
        }
    }
}

// Compile-time bijection proof between `pvault_core::types::Residue` (0..=19) and `MPNN_ALPHABET`.
const _: () = {
    assert!(Residue::A as usize == 0 && MPNN_ALPHABET[0] == b'A');
    assert!(Residue::C as usize == 1 && MPNN_ALPHABET[1] == b'C');
    assert!(Residue::D as usize == 2 && MPNN_ALPHABET[2] == b'D');
    assert!(Residue::E as usize == 3 && MPNN_ALPHABET[3] == b'E');
    assert!(Residue::F as usize == 4 && MPNN_ALPHABET[4] == b'F');
    assert!(Residue::G as usize == 5 && MPNN_ALPHABET[5] == b'G');
    assert!(Residue::H as usize == 6 && MPNN_ALPHABET[6] == b'H');
    assert!(Residue::I as usize == 7 && MPNN_ALPHABET[7] == b'I');
    assert!(Residue::K as usize == 8 && MPNN_ALPHABET[8] == b'K');
    assert!(Residue::L as usize == 9 && MPNN_ALPHABET[9] == b'L');
    assert!(Residue::M as usize == 10 && MPNN_ALPHABET[10] == b'M');
    assert!(Residue::N as usize == 11 && MPNN_ALPHABET[11] == b'N');
    assert!(Residue::P as usize == 12 && MPNN_ALPHABET[12] == b'P');
    assert!(Residue::Q as usize == 13 && MPNN_ALPHABET[13] == b'Q');
    assert!(Residue::R as usize == 14 && MPNN_ALPHABET[14] == b'R');
    assert!(Residue::S as usize == 15 && MPNN_ALPHABET[15] == b'S');
    assert!(Residue::T as usize == 16 && MPNN_ALPHABET[16] == b'T');
    assert!(Residue::V as usize == 17 && MPNN_ALPHABET[17] == b'V');
    assert!(Residue::W as usize == 18 && MPNN_ALPHABET[18] == b'W');
    assert!(Residue::Y as usize == 19 && MPNN_ALPHABET[19] == b'Y');
    assert!(MPNN_ALPHABET[20] == b'X');
};

/// Closed 21-state `ProteinMPNN` token (`0..=19` canonical `A..Y`, `20` = unknown `'X'`).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct MpnnToken(u8);

impl MpnnToken {
    /// Unknown / non-canonical residue token (`'X' = 20`).
    pub const UNKNOWN: Self = Self(20);

    /// Maps any [`Residue`] into its canonical Dauparas `ProteinMPNN` token (`0..=20`).
    ///
    /// Canonical residues `A..=Y` (`0..=19`) map bijectively (`1:1`), and all extended/ambiguous
    /// IUPAC symbols (`B, Z, J, U, O, X`) map deterministically to [`Self::UNKNOWN`] (`20`).
    #[inline]
    #[must_use]
    pub const fn from_residue(residue: Residue) -> Self {
        let code = residue.as_u8();
        if code < 20 { Self(code) } else { Self::UNKNOWN }
    }

    /// Returns the raw token index in `0..=20`.
    #[inline]
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self.0
    }

    /// Returns the raw token index as `usize` in `0..=20`.
    #[inline]
    #[must_use]
    pub const fn as_usize(self) -> usize {
        self.0 as usize
    }
}

/// Borrowed backbone geometry and polymer-indexing input for `ProteinMPNN` / `SolubleMPNN` / `MembraneMPNN`.
#[derive(Copy, Clone, Debug)]
pub struct MpnnBackboneInput<'a> {
    /// Per-residue heavy backbone atoms (`N, Ca, C, O` are read; virtual `Cb` is computed via the
    /// exact Dauparas `ProteinFeatures` formula).
    pub atoms: &'a [BackboneResidueAtoms],
    /// Optional per-residue chain IDs for multimeric assemblies (`None` = single chain `0`).
    /// Distinct chains must occupy contiguous spans and trigger Dauparas's `+100` residue-index
    /// jump plus `same_chain = 0` in `PositionalEncodings`.
    pub chain_ids: Option<&'a [u16]>,
    /// Optional missing-density polymer gap runs advancing canonical intra-chain residue indices.
    pub gap_runs: &'a [PolymerGapRun],
    /// Optional per-residue transmembrane environment labels (`len == atoms.len()`) for
    /// [`MpnnModelKind::MembraneMpnn`] (`None` defaults every residue to
    /// [`MembraneResidueLabel::Soluble`]; ignored with zero overhead on non-membrane models).
    pub membrane_labels: Option<&'a [MembraneResidueLabel]>,
}

impl<'a> MpnnBackboneInput<'a> {
    /// Creates a single-chain contiguous backbone input.
    #[inline]
    #[must_use]
    pub const fn single_chain(atoms: &'a [BackboneResidueAtoms]) -> Self {
        Self {
            atoms,
            chain_ids: None,
            gap_runs: &[],
            membrane_labels: None,
        }
    }

    /// Attaches per-residue chain IDs for multimer scoring.
    #[inline]
    #[must_use]
    pub const fn with_chain_ids(mut self, chain_ids: &'a [u16]) -> Self {
        self.chain_ids = Some(chain_ids);
        self
    }

    /// Attaches missing-density `PolymerGapRun` annotations.
    #[inline]
    #[must_use]
    pub const fn with_gap_runs(mut self, gap_runs: &'a [PolymerGapRun]) -> Self {
        self.gap_runs = gap_runs;
        self
    }

    /// Attaches per-residue membrane environment labels for [`MpnnModelKind::MembraneMpnn`].
    #[inline]
    #[must_use]
    pub const fn with_membrane_labels(
        mut self,
        membrane_labels: &'a [MembraneResidueLabel],
    ) -> Self {
        self.membrane_labels = Some(membrane_labels);
        self
    }
}

/// Borrowed backbone geometry paired with a wild-type / query amino-acid sequence.
#[derive(Copy, Clone, Debug)]
pub struct MpnnSequenceInput<'a> {
    pub backbone: MpnnBackboneInput<'a>,
    pub residues: &'a [Residue],
}

impl<'a> MpnnSequenceInput<'a> {
    /// Pairs a backbone input with its residue sequence.
    #[inline]
    #[must_use]
    pub const fn new(backbone: MpnnBackboneInput<'a>, residues: &'a [Residue]) -> Self {
        Self { backbone, residues }
    }
}

/// Interface-cropped (`<= 15.0 Å` $C_\alpha$) partner backbone context for multi-chain complex
/// `ProteinMPNN` / `MembraneMPNN` conditioning (`INV-MPNN-MULTICHAIN-ASM-1`).
///
/// All coordinates live in the target chain's coordinate frame (`self_atoms` unchanged), each
/// partner symmetry copy/chain carries a distinct contiguous `chain_id >= 1`, and non-contiguous
/// cropped partner segments carry explicit `partner_gap_runs` so relative sequence-offset features
/// never treat cropped jumps as covalent peptide bonds.
#[derive(Clone, Debug)]
pub struct MpnnPartnerContext {
    /// Cropped partner heavy backbone atoms (`len == partner_len >= 1`).
    pub atoms: Vec<BackboneResidueAtoms>,
    /// Wild-type partner residue identities (`len == partner_len`).
    pub residues: Vec<Residue>,
    /// Contiguous per-partner-atom chain IDs (`>= 1`, distinct per Biological Assembly 1 partner op).
    pub chain_ids: Vec<u16>,
    /// Original polymer residue index (`0..=u16::MAX`, clamped from canonical polymer coordinates),
    /// co-indexed with `atoms` and `chain_ids`.
    pub partner_orig_res_idx: Vec<u16>,
    /// Partner-local missing-density and interface-crop gap runs (`1 <= atom_idx < partner_len`,
    /// strictly interior to a partner chain so `chain_ids[atom_idx] == chain_ids[atom_idx - 1]`).
    pub partner_gap_runs: Vec<PolymerGapRun>,
    /// Optional per-partner-atom transmembrane environment labels for `MembraneMPNN`
    /// (`len == partner_len` when present; `None` when zero partner chains carry Hessa TM helices).
    pub membrane_labels: Option<Vec<MembraneResidueLabel>>,
}

impl MpnnPartnerContext {
    /// Number of partner context residues.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.atoms.len()
    }

    /// Returns `true` iff this context carries zero partner residues.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.atoms.is_empty()
    }
}

/// Owned combined `[target || partner]` multi-chain backbone ready for target-only complex
/// `ProteinMPNN` / `MembraneMPNN` scoring (`INV-MPNN-MULTICHAIN-ASM-1`).
#[derive(Clone, Debug)]
pub struct AssembledComplexBackbone {
    pub target_len: usize,
    pub atoms: Vec<BackboneResidueAtoms>,
    pub residues: Vec<Residue>,
    pub chain_ids: Vec<u16>,
    pub gap_runs: Vec<PolymerGapRun>,
    pub membrane_labels: Option<Vec<MembraneResidueLabel>>,
}

impl AssembledComplexBackbone {
    /// Returns a borrowed [`MpnnBackboneInput`] over the full `[target || partner]` complex
    /// (without membrane labels; attach labels explicitly for `MembraneMPNN`).
    #[inline]
    #[must_use]
    pub fn as_backbone_input(&self) -> MpnnBackboneInput<'_> {
        MpnnBackboneInput::single_chain(&self.atoms)
            .with_chain_ids(&self.chain_ids)
            .with_gap_runs(&self.gap_runs)
    }

    /// Returns a borrowed [`MpnnBackboneInput`] including per-residue membrane labels if present.
    #[inline]
    #[must_use]
    pub fn as_backbone_input_with_membrane(&self) -> MpnnBackboneInput<'_> {
        let mut bb = self.as_backbone_input();
        if let Some(labels) = self.membrane_labels.as_deref() {
            bb = bb.with_membrane_labels(labels);
        }
        bb
    }
}

/// Cohesive borrowed target inputs for [`assemble_complex_backbone`].
#[derive(Copy, Clone, Debug)]
pub struct ComplexTargetSlice<'a> {
    pub atoms: &'a [BackboneResidueAtoms],
    pub gap_runs: &'a [PolymerGapRun],
    pub residues: &'a [Residue],
    pub membrane_labels: Option<&'a [MembraneResidueLabel]>,
}

/// Concatenates a target chain (`chain_id = 0`) with a validated [`MpnnPartnerContext`]
/// (`chain_ids >= 1`), shifting partner-local `PolymerGapRun` indices by `+target_len` and
/// enforcing `target_len + partner_len <= max_total_residues` (`INV-MPNN-MULTICHAIN-ASM-1`).
///
/// Fails closed (`None`) on empty target/partner, slice length mismatch, `chain_id == 0` in
/// partner, budget overflow, or out-of-range shifted gap indices.
#[must_use]
pub fn assemble_complex_backbone(
    target: &ComplexTargetSlice<'_>,
    partner: &MpnnPartnerContext,
    max_total_residues: usize,
) -> Option<AssembledComplexBackbone> {
    let target_len = target.atoms.len();
    let partner_len = partner.atoms.len();
    if target_len == 0
        || partner_len == 0
        || target.residues.len() != target_len
        || partner.residues.len() != partner_len
        || partner.chain_ids.len() != partner_len
        || (!partner.partner_orig_res_idx.is_empty()
            && partner.partner_orig_res_idx.len() != partner_len)
        || target
            .membrane_labels
            .is_some_and(|labels| labels.len() != target_len)
        || partner
            .membrane_labels
            .as_deref()
            .is_some_and(|labels| labels.len() != partner_len)
    {
        return None;
    }
    let total_len = target_len.checked_add(partner_len)?;
    if total_len > max_total_residues || total_len > usize::from(u16::MAX) {
        return None;
    }
    if partner.chain_ids.contains(&0) {
        return None;
    }

    let mut atoms = Vec::with_capacity(total_len);
    atoms.extend_from_slice(target.atoms);
    atoms.extend_from_slice(&partner.atoms);

    let mut residues = Vec::with_capacity(total_len);
    residues.extend_from_slice(target.residues);
    residues.extend_from_slice(&partner.residues);

    let mut chain_ids = Vec::with_capacity(total_len);
    chain_ids.resize(target_len, 0);
    chain_ids.extend_from_slice(&partner.chain_ids);

    let mut gap_runs = Vec::with_capacity(target.gap_runs.len() + partner.partner_gap_runs.len());
    for &g in target.gap_runs {
        let idx = usize::from(g.atom_idx);
        if idx == 0 || idx >= target_len {
            return None;
        }
        gap_runs.push(g);
    }
    for &g in &partner.partner_gap_runs {
        let p_idx = usize::from(g.atom_idx);
        if p_idx == 0 || p_idx >= partner_len {
            return None;
        }
        if partner.chain_ids[p_idx] != partner.chain_ids[p_idx - 1] {
            return None;
        }
        let shifted = u16::try_from(target_len.checked_add(p_idx)?).ok()?;
        gap_runs.push(PolymerGapRun {
            atom_idx: shifted,
            missing_residues: g.missing_residues,
        });
    }

    let membrane_labels = target.membrane_labels.map(|t_labels| {
        let mut combined = Vec::with_capacity(total_len);
        combined.extend_from_slice(t_labels);
        if let Some(p_labels) = partner.membrane_labels.as_deref() {
            combined.extend_from_slice(p_labels);
        } else {
            combined.resize(total_len, MembraneResidueLabel::Soluble);
        }
        combined
    });

    Some(AssembledComplexBackbone {
        target_len,
        atoms,
        residues,
        chain_ids,
        gap_runs,
        membrane_labels,
    })
}

/// Fail-closed input validation errors for `ProteinMPNN` / `SolubleMPNN` inference.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum MpnnInputError {
    /// Input backbone has zero residues (`L == 0`).
    EmptyBackbone,
    /// Backbone coordinate (`N`, `Ca`, `C`, or `O`) at `residue_idx` is `NaN` or infinite.
    NonFiniteCoordinate { residue_idx: usize },
    /// Slice length mismatch (e.g. `residues.len() != atoms.len()`, `chain_ids.len() != atoms.len()`,
    /// or `encoded.len != residues.len()`).
    LengthMismatch {
        field: &'static str,
        expected: usize,
        actual: usize,
    },
    /// `decoding_order` is not a valid bijection of `0..L` (wrong length, duplicate, or out-of-range).
    InvalidDecodingOrder,
    /// `chain_ids` revisits a previously closed chain ID (non-contiguous chain layout).
    ChainOrderInvalid { residue_idx: usize, chain_id: u16 },
    /// A `PolymerGapRun` has `atom_idx == 0` or `atom_idx >= atoms.len()`.
    GapRunOutOfBounds { atom_idx: u16, len: usize },
    /// Multi-order causal scoring was invoked with `num_orders == 0`.
    InvalidOrderCount,
    /// Pre-encoded backbone hidden dimension does not match the provided weights view.
    WeightsMismatch {
        expected_dim: usize,
        actual_dim: usize,
    },
    /// Shared-geometry parameter (`k_neighbors` or `max_rel_pos`) is zero or exceeds `PVMPNN01` bounds.
    InvalidGeometryParam {
        field: &'static str,
        value: usize,
        max: usize,
    },
    /// Multi-checkpoint companion attachment rejected (nested companion or mismatched `(k_neighbors, max_rel_pos)`).
    IncompatibleCompanion,
    /// Multi-checkpoint ensemble weights are empty, non-finite, or non-positive.
    InvalidEnsembleWeights,
    /// Multi-checkpoint `tied_ddg` outputs disagree on length or `wt_tokens`, or contain non-finite values.
    IncompatibleEnsembleOutputs,
}

impl fmt::Display for MpnnInputError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::EmptyBackbone => write!(f, "MPNN backbone input must contain at least 1 residue"),
            Self::NonFiniteCoordinate { residue_idx } => {
                write!(
                    f,
                    "MPNN backbone contains non-finite coordinate at residue {residue_idx}"
                )
            }
            Self::LengthMismatch {
                field,
                expected,
                actual,
            } => write!(
                f,
                "MPNN input length mismatch for {field}: expected {expected}, got {actual}"
            ),
            Self::InvalidDecodingOrder => {
                write!(f, "MPNN decoding_order must be a valid permutation of 0..L")
            }
            Self::ChainOrderInvalid {
                residue_idx,
                chain_id,
            } => write!(
                f,
                "MPNN chain_ids must group each chain contiguously; chain {chain_id} revisited at residue {residue_idx}"
            ),
            Self::GapRunOutOfBounds { atom_idx, len } => write!(
                f,
                "MPNN PolymerGapRun atom_idx={atom_idx} out of valid interior range 1..{len}"
            ),
            Self::InvalidOrderCount => {
                write!(
                    f,
                    "MPNN multi-order causal scoring requires num_orders >= 1"
                )
            }
            Self::WeightsMismatch {
                expected_dim,
                actual_dim,
            } => write!(
                f,
                "MPNN encoded backbone hidden_dim ({actual_dim}) does not match weights ({expected_dim})"
            ),
            Self::InvalidGeometryParam { field, value, max } => write!(
                f,
                "MPNN geometry parameter {field}={value} out of valid bounds 1..={max}"
            ),
            Self::IncompatibleCompanion => write!(
                f,
                "MPNN companion weights must be single-level and match primary (k_neighbors, max_rel_pos)"
            ),
            Self::InvalidEnsembleWeights => write!(
                f,
                "MPNN ensemble requires >= 1 checkpoint with strictly positive finite weights"
            ),
            Self::IncompatibleEnsembleOutputs => write!(
                f,
                "MPNN ensemble outputs must be non-empty, finite, and share identical length and wt_tokens"
            ),
        }
    }
}

impl std::error::Error for MpnnInputError {}
