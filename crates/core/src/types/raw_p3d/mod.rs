//! Orthogonal `.p3d` Structural Vault & Cross-Table Join Types (`pvault_core::types::raw_p3d`).

use crate::types::alphabet::Residue;
use crate::types::coords::CanonicalSpan0;
use crate::types::ids::{ConfId, SeqId, ShardId, StructureSource};
use crate::types::provenance::LicenseKind;
use crate::types::raw_pvault::SectionKind;
use crate::types::windows::ByteExtent;
use core::num::{NonZeroU16, NonZeroU64};
use core::ops::Range;
use nonmax::NonMaxU32;
use serde::{Deserialize, Serialize};

mod biolip2;
mod pfam_cofactors;
pub use self::biolip2::{
    BIOLIP2_ARTIFACT_CODES, BIOLIP2_BIOLOGICAL_RESCUE_CODES, COVALENT_GLYCAN_CCD_CODES,
    CofactorClass, ENDOGENOUS_SUBSTRATE_CCD_CODES, POLYMER_TERMINAL_CAP_CCD_CODES,
    WATER_AND_UNKNOWN_CCD_CODES, classify_cofactor_hint,
};
pub use self::pfam_cofactors::{
    CofactorEvidenceClass, PFAM_CYTOCHROME_C_FAMILIES, PFAM_OBLIGATE_COFACTOR_FAMILIES,
    PFAM_OUTER_MEMBRANE_BETA_BARREL_FAMILIES, PFAM_PHYSIOLOGICAL_NI_FAMILIES, PfamObligateCofactor,
    is_pfam_cytochrome_c_family, is_pfam_outer_membrane_beta_barrel,
    is_pfam_physiological_ni_family, lookup_pfam_obligate_cofactor,
};

// Orthogonal 3D Structural Vault (`.p3d`) & Cross-Table Biological Identity Join Types
// ============================================================================

/// Niche-optimized 64-bit content-addressed biological sequence join key (`size_of::<Option<SeqHash64>>() == 8`).
///
/// Computed in a single deterministic streaming pass (`FNV-1a` + `SplitMix64` avalanche) over canonical
/// ungapped `&[Residue]`, folding a raw `0` output to `1` so `NonZeroU64` is always inhabited.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SeqHash64(pub NonZeroU64);

impl SeqHash64 {
    const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

    #[inline]
    #[must_use]
    pub const fn from_raw(val: u64) -> Option<Self> {
        match NonZeroU64::new(val) {
            Some(nz) => Some(Self(nz)),
            None => None,
        }
    }

    #[inline]
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0.get()
    }

    /// Computes a deterministic 64-bit content-addressed hash over a canonical ungapped `Residue` slice.
    #[inline]
    #[must_use]
    pub const fn compute(residues: &[Residue]) -> Self {
        let mut h = Self::FNV_OFFSET_BASIS ^ (residues.len() as u64);
        let mut i = 0usize;
        while i < residues.len() {
            h ^= residues[i].as_u8() as u64;
            h = h.wrapping_mul(Self::FNV_PRIME);
            i += 1;
        }
        // Final SplitMix64-style bijective avalanche
        h ^= h >> 30;
        h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h ^= h >> 27;
        h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
        h ^= h >> 31;
        let non_zero = if h == 0 { 1 } else { h };
        match NonZeroU64::new(non_zero) {
            Some(nz) => Self(nz),
            None => unreachable!(),
        }
    }
}

/// Crystallographic or cryo-EM experimental resolution in hundredths of an Angstrom (`1..=65,535`,
/// e.g. `185` = `1.85 Å`), backed by `NonZeroU16` (`size_of::<Option<ExperimentalResolution>>() == 2`).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ExperimentalResolution(pub NonZeroU16);

impl ExperimentalResolution {
    #[inline]
    #[must_use]
    pub const fn from_hundredths(hundredths: u16) -> Option<Self> {
        match NonZeroU16::new(hundredths) {
            Some(nz) => Some(Self(nz)),
            None => None,
        }
    }

    #[inline]
    #[must_use]
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "Resolution in Angstroms scaled by 100 and clamped to 1..=u16::MAX fits in u16"
    )]
    pub fn from_angstroms(ang: f32) -> Option<Self> {
        if !ang.is_finite() || ang <= 0.0 {
            return None;
        }
        let hundredths = (ang * 100.0).round().clamp(1.0, f32::from(u16::MAX)) as u16;
        Self::from_hundredths(hundredths)
    }

    #[inline]
    #[must_use]
    pub const fn hundredths(self) -> u16 {
        self.0.get()
    }

    #[inline]
    #[must_use]
    pub fn angstroms(self) -> f32 {
        f32::from(self.0.get()) * 0.01
    }
}

/// Strongly-typed 0-based chain ordinal inside a `.p3d` Structural Vault (`size_of::<Option<P3dChainId>>() == 4`).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct P3dChainId(pub NonMaxU32);

impl P3dChainId {
    #[inline]
    #[must_use]
    pub const fn new(val: u32) -> Option<Self> {
        match NonMaxU32::new(val) {
            Some(v) => Some(Self(v)),
            None => None,
        }
    }

    #[inline]
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0.get()
    }
}

/// Closed Algebraic Data Type modeling the state hierarchy of a 3D conformation inside `.p3d`
/// without exposing magic `u32::MAX` sentinels in domain code.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum ConformationStateRole {
    /// Reference conformation (`State 0`, `AnchoredTorsionFrame`) covering `residue_len` residues.
    ReferenceState0 { residue_len: NonZeroU16 },
    /// Sparse conformational variant (`States 1..M`, rANS `ConformationDelta`) relative to `parent_conf_id`.
    DeltaVariant {
        parent_conf_id: ConfId,
        condition_dict_id: u16,
    },
}

/// Identifies one of the 7 canonical sections in an orthogonal `.p3d` Structural Vault (`PVAULT32`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum P3dSectionKind {
    /// Section 0: Fixed 32 KiB `.p3d` Header (`SidecarHeader` + `RawP3dHeader` + `RawProvenanceBlock`).
    Header = 0,
    /// Section 1: Sorted Chain Join Directory (`[RawP3dChainEntry]`, 16B/entry).
    ChainJoinDir = 1,
    /// Section 2: 3D Conformation Directory (`[RawConformationEntry]`, 32B/entry).
    ConformationDir = 2,
    /// Section 3: 64-byte-aligned 5-bit `State3Di` Structural Alphabet Arena (`state3di_checkpoints` + `packed_3di`).
    State3DiArena = 3,
    /// Section 4: Columnar 3D Structural Metadata Arena (`SoaStructure3dView`, `PV3DSOA2` + optional `PV3DCOF1` sub-arena).
    ChainMetadataArena = 4,
    /// Section 5: 3D Conformation Frame Arena (`AnchoredTorsionFrame` State 0 + rANS `ConformationDelta`).
    ConformationArena = 5,
    /// Section 6: Context-Free `State3Di-v2` Open Syncmer Inverted Index (`PVSYNCM1`, 262,144 buckets).
    Syncmer3DiIndex = 6,
}

impl P3dSectionKind {
    /// Number of primary section descriptors (`0..=5`) stored in `RawP3dHeader::section_descriptors`
    /// prior to the trailing `syncmer_3di_descriptor` field.
    pub const PRIMARY_DESCRIPTOR_COUNT: usize = 6;
    /// Current canonical section count (`7`, including `Syncmer3DiIndex`).
    pub const COUNT: usize = 7;
    pub const ALL: [Self; 7] = [
        Self::Header,
        Self::ChainJoinDir,
        Self::ConformationDir,
        Self::State3DiArena,
        Self::ChainMetadataArena,
        Self::ConformationArena,
        Self::Syncmer3DiIndex,
    ];

    #[inline]
    #[must_use]
    pub const fn as_usize(self) -> usize {
        self as usize
    }

    #[inline]
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Header => "Header",
            Self::ChainJoinDir => "ChainJoinDir",
            Self::ConformationDir => "ConformationDir",
            Self::State3DiArena => "State3DiArena",
            Self::ChainMetadataArena => "ChainMetadataArena",
            Self::ConformationArena => "ConformationArena",
            Self::Syncmer3DiIndex => "Syncmer3DiIndex",
        }
    }
}

/// 8-byte sidecar magic for the Phase 3 Columnar 3D Structural Sidecar (`"PV3DSID2"`).
pub const PV3D_SIDECAR_MAGIC: [u8; 8] = *b"PV3DSID2";

/// 8-byte magic identifier for the Phase 3 `SoaStructure3dView` header (`"PV3DSOA2"`).
pub const PV3D_SOA_MAGIC: [u8; 8] = *b"PV3DSOA2";

/// 8-byte magic identifier for the Section 4 Cofactor & Ligand Contact Sub-Arena (`"PV3DCOF1"`, `INV-P3D-COFACTOR-CONTACT-INDEX-4`).
pub const PV3D_COFACTOR_MAGIC: [u8; 8] = *b"PV3DCOF1";

/// 8-byte magic identifier for the Section 4 Polymer Gap Sub-Arena (`"PV3DGAP1"`, `INV-PDB-DBREF-SPAN-START-AND-GAP-DOMAIN-4`).
pub const PV3D_GAP_MAGIC: [u8; 8] = *b"PV3DGAP1";

/// 8-byte magic identifier for the Section 4 Entry-Level Biological Assembly 1 `SE(3)` Sub-Arena (`"PV3DASM2"`).
pub const PV3D_ASSEMBLY_MAGIC: [u8; 8] = *b"PV3DASM2";

/// Persisted per-entry ceiling on `RawAssemblyOp` operators stored inside `PV3DASM2`, enforced
/// strictly after deduplication and proximity-prioritized sorting (`INV-ASM-ENTRY-2`, `INV-ASM-5`).
pub const MAX_ASSEMBLY1_OPS_PER_ENTRY: usize = 128;

/// Sentinel stored in `PV3DASM2::chain_to_entry` when a chain has no associated assembly entry
/// (AFDB/predicted chains, monomers with `<= 1` instance, excluded `!in_assembly1` ASU decoys, or
/// unannotated chains with `0` deduplicated ASU mates).
pub const P3D_NO_ASSEMBLY_ENTRY: u32 = u32::MAX;

/// Bounded DoS-guard ceiling on single-expression `_pdbx_struct_assembly_gen.oper_expression`
/// Cartesian expansion prior to proximity sorting (`INV-ASM-5`).
pub const MAX_ASSEMBLY1_EXPANDED_OPS_PER_EXPR: usize = 2_048;

/// In-memory staging sentinel for `RawAssemblyOp::source_chain_id` indicating the owning chain
/// itself, resolved to the chain's `input_ordinal` in `StructureVaultWriter::add_chain_with_assembly`
/// and never persisted to disk (`INV-ASM-7`).
pub const P3D_SELF_SOURCE_CHAIN_ID: u32 = u32::MAX;

/// `RawChainAssemblyMeta::flags` bit 0: authoritative mmCIF Assembly 1 metadata was present.
pub const CHAIN_ASM_FLAG_HAS_ASSEMBLY1_META: u8 = 1 << 0;
/// `RawChainAssemblyMeta::flags` bit 1: this chain participates in Biological Assembly 1.
pub const CHAIN_ASM_FLAG_IN_ASSEMBLY1: u8 = 1 << 1;
/// `RawChainAssemblyMeta::flags` bit 2: assembly operator list was capped (`> 128` entry instances or `> 2048` expr ops).
pub const CHAIN_ASM_FLAG_OPS_TRUNCATED: u8 = 1 << 2;
/// Union of all valid `RawChainAssemblyMeta::flags` bits.
pub const CHAIN_ASM_FLAG_ALL_KNOWN: u8 =
    CHAIN_ASM_FLAG_HAS_ASSEMBLY1_META | CHAIN_ASM_FLAG_IN_ASSEMBLY1 | CHAIN_ASM_FLAG_OPS_TRUNCATED;

/// `RawAssemblyOp::flags` bit 0: operator belongs to authoritative mmCIF Biological Assembly 1.
pub const ASM_OP_BIOMT_ASSEMBLY1: u8 = 1 << 0;
/// `RawAssemblyOp::flags` bit 1: operator includes a Kabsch superposition from a deduplicated ASU copy.
pub const ASM_OP_ASU_IDENTICAL: u8 = 1 << 1;
/// `RawAssemblyOp::flags` bit 2: Kabsch fit RMSD `<= 1.5 Å` (or exact `BIOMT` / identity transform).
pub const ASM_OP_CONFORMER_RMSD_OK: u8 = 1 << 2;
/// Union of all valid `RawAssemblyOp::flags` bits.
pub const ASM_OP_ALL_KNOWN: u8 =
    ASM_OP_BIOMT_ASSEMBLY1 | ASM_OP_ASU_IDENTICAL | ASM_OP_CONFORMER_RMSD_OK;

/// Compact 4-byte polymer gap / chain-break descriptor (`INV-NERF-MULTI-ANCHOR-GAPS-1`).
///
/// Records a polymer or physical peptide break immediately preceding 0-based `ModelAtomIdx0`
/// `atom_idx` (`1 <= atom_idx < num_res`):
/// - `missing_residues >= 1`: `missing_residues` unmodeled polymer sequence positions occur
///   between `atom_idx - 1` and `atom_idx`.
/// - `missing_residues == 0`: physical-only peptide discontinuity (`dist_sq(C_{r-1}, N_r) > 6.25 Å²`)
///   with consecutive polymer sequence numbers.
#[repr(C, align(4))]
#[derive(
    Copy,
    Clone,
    Debug,
    Default,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    Serialize,
    Deserialize,
    bytemuck::Pod,
    bytemuck::Zeroable,
)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct PolymerGapRun {
    /// 0-based `ModelAtomIdx0` (`1..num_res`) immediately following the gap/break.
    pub atom_idx: u16,
    /// Number of unmodeled polymer sequence positions (`0` for physical-only break).
    pub missing_residues: u16,
}

const _: () = assert!(core::mem::size_of::<PolymerGapRun>() == 4);
const _: () = assert!(core::mem::align_of::<PolymerGapRun>() == 4);

impl PolymerGapRun {
    #[inline]
    #[must_use]
    pub const fn new(atom_idx: u16, missing_residues: u16) -> Self {
        Self {
            atom_idx,
            missing_residues,
        }
    }
}

#[cold]
#[inline(never)]
fn canonicalize_polymer_gap_runs_slow(
    runs: &[PolymerGapRun],
    modeled_len: usize,
) -> std::borrow::Cow<'_, [PolymerGapRun]> {
    let mut valid: Vec<PolymerGapRun> = runs
        .iter()
        .copied()
        .filter(|g| g.atom_idx >= 1 && usize::from(g.atom_idx) < modeled_len)
        .collect();
    if valid.is_empty() {
        return std::borrow::Cow::Borrowed(&[]);
    }
    valid.sort_unstable_by_key(|g| g.atom_idx);
    let mut coalesced: Vec<PolymerGapRun> = Vec::with_capacity(valid.len());
    for g in valid {
        if let Some(last) = coalesced.last_mut()
            && last.atom_idx == g.atom_idx
        {
            last.missing_residues = last.missing_residues.saturating_add(g.missing_residues);
        } else {
            coalesced.push(g);
        }
    }
    std::borrow::Cow::Owned(coalesced)
}

/// Canonicalizes an arbitrary `PolymerGapRun` slice against `modeled_len` (`0..modeled_len`):
/// filters out invalid boundary indices (`atom_idx == 0` or `usize::from(atom_idx) >= modeled_len`),
/// sorts strictly ascending by `atom_idx`, and coalesces duplicate `atom_idx` entries via
/// `missing_residues.saturating_add`.
///
/// Returns `Cow::Borrowed` with zero heap allocation whenever `runs` is already canonical.
#[inline]
#[must_use]
pub fn canonicalize_polymer_gap_runs(
    runs: &[PolymerGapRun],
    modeled_len: usize,
) -> std::borrow::Cow<'_, [PolymerGapRun]> {
    if runs.is_empty() || modeled_len <= 1 {
        return std::borrow::Cow::Borrowed(&[]);
    }
    let mut prev = 0u16;
    for g in runs {
        if g.atom_idx == 0 || usize::from(g.atom_idx) >= modeled_len || g.atom_idx <= prev {
            return canonicalize_polymer_gap_runs_slow(runs, modeled_len);
        }
        prev = g.atom_idx;
    }
    std::borrow::Cow::Borrowed(runs)
}

/// Computes the 0-based polymer sequence offset `r + sum_{g.atom_idx <= r} g.missing_residues`
/// for 0-based `ModelAtomIdx0` `r` against sorted `gap_runs`.
///
/// Executes in $O(1)$ (`return r`) when `gap_runs` is empty.
#[inline]
#[must_use]
pub fn polymer_offset_0based_slice(gap_runs: &[PolymerGapRun], r: usize) -> usize {
    if gap_runs.is_empty() {
        return r;
    }
    let mut missing_sum = 0usize;
    for g in gap_runs {
        if usize::from(g.atom_idx) > r {
            break;
        }
        missing_sum = missing_sum.saturating_add(usize::from(g.missing_residues));
    }
    r.saturating_add(missing_sum)
}

/// Computes the total polymer span length (`last_polymer_offset + 1`, or `0` when `modeled_len == 0`)
/// covered from `r == 0` through `r == modeled_len - 1` inclusive of internal `missing_residues`.
#[inline]
#[must_use]
pub fn polymer_span_len_slice(gap_runs: &[PolymerGapRun], modeled_len: usize) -> usize {
    if modeled_len == 0 {
        0
    } else {
        polymer_offset_0based_slice(gap_runs, modeled_len - 1).saturating_add(1)
    }
}

/// Computes the exact unsigned polymer sequence separation `|polymer_offset(j) - polymer_offset(i)|`
/// between two 0-based `ModelAtomIdx0` indices `i` and `j`.
#[inline]
#[must_use]
pub fn polymer_sep_slice(gap_runs: &[PolymerGapRun], i: usize, j: usize) -> usize {
    let (lo, hi) = if i <= j { (i, j) } else { (j, i) };
    if gap_runs.is_empty() {
        return hi - lo;
    }
    polymer_offset_0based_slice(gap_runs, hi)
        .saturating_sub(polymer_offset_0based_slice(gap_runs, lo))
}

/// Returns `true` iff sorted `gap_runs` contains an entry with `atom_idx == r_next`.
#[inline]
#[must_use]
pub fn has_gap_run_at_slice(gap_runs: &[PolymerGapRun], r_next: usize) -> bool {
    if gap_runs.is_empty() {
        return false;
    }
    let Ok(target) = u16::try_from(r_next) else {
        return false;
    };
    gap_runs
        .binary_search_by_key(&target, |g| g.atom_idx)
        .is_ok()
}

/// Translates an inclusive 1-based canonical residue span `[s1..=e1]` onto an **exact** half-open
/// `ModelAtomIdx0` range `r_start..r_end_excl` iff every canonical position in `[s1..=e1]` is
/// modeled without internal missing polymer residues (`r_end_excl - r_start == e1 - s1 + 1`).
#[must_use]
pub fn translate_canonical_1based_exact(
    chain_span_start0: u16,
    modeled_len: usize,
    gap_runs: &[PolymerGapRun],
    s1: usize,
    e1: usize,
) -> Option<Range<usize>> {
    if modeled_len == 0 || s1 == 0 || s1 > e1 {
        return None;
    }
    let chain_start1 = usize::from(chain_span_start0) + 1;
    if gap_runs.is_empty() {
        let chain_end1 = chain_start1.saturating_add(modeled_len - 1);
        if s1 >= chain_start1 && e1 <= chain_end1 {
            return Some((s1 - chain_start1)..(e1 - chain_start1 + 1));
        }
        return None;
    }
    let canon_at = |r: usize| chain_start1.saturating_add(polymer_offset_0based_slice(gap_runs, r));
    let mut lo = 0usize;
    let mut hi = modeled_len;
    while lo < hi {
        let mid = lo + ((hi - lo) >> 1);
        if canon_at(mid) < s1 {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    let r_start = lo;
    if r_start >= modeled_len || canon_at(r_start) != s1 {
        return None;
    }
    let req_len = e1 - s1 + 1;
    let r_end_excl = r_start.checked_add(req_len)?;
    if r_end_excl > modeled_len || canon_at(r_end_excl - 1) != e1 {
        return None;
    }
    if gap_runs.iter().any(|g| {
        let idx = usize::from(g.atom_idx);
        idx > r_start && idx < r_end_excl
    }) {
        return None;
    }
    Some(r_start..r_end_excl)
}

/// Translates an inclusive 1-based canonical residue span `[s1..=e1]` contained within the chain's
/// polymer envelope `[chain_start1..=chain_end1]` onto the non-empty half-open `ModelAtomIdx0`
/// sub-range `r_start..r_end_excl` of all modeled residues inside `[s1..=e1]` (admitting chains
/// with internal missing-density loops while rejecting out-of-bounds `[s1..=e1]` spans under
/// `INV-P3D-SUBCHAIN-SPAN-START-1`).
#[must_use]
pub fn translate_canonical_1based_modeled_subspan(
    chain_span_start0: u16,
    modeled_len: usize,
    gap_runs: &[PolymerGapRun],
    s1: usize,
    e1: usize,
) -> Option<Range<usize>> {
    if modeled_len == 0 || s1 == 0 || s1 > e1 {
        return None;
    }
    let chain_start1 = usize::from(chain_span_start0) + 1;
    if gap_runs.is_empty() {
        let chain_end1 = chain_start1.saturating_add(modeled_len - 1);
        if s1 >= chain_start1 && e1 <= chain_end1 {
            return Some((s1 - chain_start1)..(e1 - chain_start1 + 1));
        }
        return None;
    }
    let chain_end1 =
        chain_start1.saturating_add(polymer_offset_0based_slice(gap_runs, modeled_len - 1));
    if s1 < chain_start1 || e1 > chain_end1 {
        return None;
    }
    let canon_at = |r: usize| chain_start1.saturating_add(polymer_offset_0based_slice(gap_runs, r));
    let mut lo = 0usize;
    let mut hi = modeled_len;
    while lo < hi {
        let mid = lo + ((hi - lo) >> 1);
        if canon_at(mid) < s1 {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    let r_start = lo;
    let mut lo2 = r_start;
    let mut hi2 = modeled_len;
    while lo2 < hi2 {
        let mid = lo2 + ((hi2 - lo2) >> 1);
        if canon_at(mid) <= e1 {
            lo2 = mid + 1;
        } else {
            hi2 = mid;
        }
    }
    let r_end_excl = lo2;
    (r_start < r_end_excl).then_some(r_start..r_end_excl)
}

/// Maximum heavy-atom Euclidean contact distance (`4.5 Å`) squared (`20.25 Å^2`) for cofactor/ligand binding residues.
pub const COFACTOR_CONTACT_DIST_SQ_ANGSTROM: f32 = 20.25;

/// Hard upper bound on `HETATM` heavy atoms buffered per PDB/mmCIF structure during ingestion.
pub const MAX_HETATM_ATOMS_PER_ENTRY: usize = 8_192;

/// Hard upper bound on distinct bound cofactor codes recorded per chain.
pub const MAX_COFACTORS_PER_CHAIN: usize = 64;

/// Fixed-width 8-byte null-padded uppercase ASCII PDB/CCD chemical component identifier
/// (e.g. `b"ZN\0\0\0\0\0\0"`, `b"ATP\0\0\0\0\0"`, `b"HEM\0\0\0\0\0"`, `b"NAD\0\0\0\0\0"`).
#[repr(C, align(8))]
#[derive(
    Copy, Clone, Default, PartialEq, Eq, PartialOrd, Ord, Hash, bytemuck::Pod, bytemuck::Zeroable,
)]
pub struct CofactorCode(pub [u8; 8]);

impl CofactorCode {
    /// Const-time constructor from a `1..=8`-byte uppercase ASCII chemical component literal.
    #[inline]
    #[must_use]
    pub const fn from_ascii_const(raw: &[u8]) -> Self {
        let mut bytes = [0u8; 8];
        let mut i = 0usize;
        while i < raw.len() && i < 8 {
            bytes[i] = raw[i];
            i += 1;
        }
        Self(bytes)
    }

    /// Parses a trimmed uppercase ASCII chemical component code (`1..=8` alphanumeric/hyphen/underscore bytes).
    #[inline]
    #[must_use]
    pub fn from_ascii_trimmed(raw: &str) -> Option<Self> {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.len() > 8 {
            return None;
        }
        let mut bytes = [0u8; 8];
        for (i, b) in trimmed.bytes().enumerate() {
            if !b.is_ascii_alphanumeric() && b != b'_' && b != b'-' {
                return None;
            }
            bytes[i] = b.to_ascii_uppercase();
        }
        Some(Self(bytes))
    }

    /// Parses a PDB/mmCIF `HETATM` `resName` / `label_comp_id` into a [`CofactorCode`],
    /// filtering out canonical `BioLiP2` crystallographic water, salts, buffers, detergents,
    /// artifacts, and wwPDB CCD polymer terminal capping groups (`ACE`, `FOR`, `NH2`, `NME`).
    #[inline]
    #[must_use]
    pub fn from_hetatm_comp_id(raw: &str) -> Option<Self> {
        let code = Self::from_ascii_trimmed(raw)?;
        if code.is_non_biological_hetatm() {
            None
        } else {
            Some(code)
        }
    }

    /// Returns `true` if this component code is a canonical `BioLiP2` crystallographic solvent,
    /// buffer, cryoprotectant, detergent, counter-ion, or unknown placeholder (`463`-code table minus
    /// curated [`BIOLIP2_BIOLOGICAL_RESCUE_CODES`] + water/unknown placeholders,
    /// `INV-COFACTOR-BIOLIP2-463-AND-CLASS-1`).
    #[inline]
    #[must_use]
    pub fn is_crystallographic_solvent_or_buffer(&self) -> bool {
        if BIOLIP2_BIOLOGICAL_RESCUE_CODES.binary_search(self).is_ok() {
            return false;
        }
        BIOLIP2_ARTIFACT_CODES.binary_search(self).is_ok()
            || WATER_AND_UNKNOWN_CCD_CODES.binary_search(self).is_ok()
    }

    /// Returns `true` if this component code is a wwPDB CCD polymer terminal capping group
    /// (`ACE`, `FOR`, `NH2`, `NME`; `INV-W1B-COFACTOR-MOTIF-7`).
    #[inline]
    #[must_use]
    pub fn is_polymer_terminal_cap(&self) -> bool {
        POLYMER_TERMINAL_CAP_CCD_CODES.binary_search(self).is_ok()
    }

    /// Returns `true` if this component code is excluded from biological cofactors/ligands at
    /// ingest and runtime (`is_crystallographic_solvent_or_buffer() || is_polymer_terminal_cap()`,
    /// `INV-W1B-COFACTOR-MOTIF-7`).
    #[inline]
    #[must_use]
    pub fn is_non_biological_hetatm(&self) -> bool {
        self.is_crystallographic_solvent_or_buffer() || self.is_polymer_terminal_cap()
    }

    /// Returns the trimmed UTF-8 string view of the cofactor code.
    #[inline]
    #[must_use]
    pub fn as_str(&self) -> &str {
        let len = self.0.iter().position(|&b| b == 0).unwrap_or(8);
        core::str::from_utf8(&self.0[..len]).unwrap_or("")
    }

    /// Classifies a non-artifact [`CofactorCode`] into its 4-way [`CofactorClass`], returning `None`
    /// for every `BioLiP2` crystallographic artifact / solvent / placeholder and polymer terminal
    /// cap (`ACE`, `FOR`, `NH2`, `NME`; `INV-COFACTOR-BIOLIP2-463-AND-CLASS-1`, `INV-W1B-COFACTOR-MOTIF-7`).
    #[inline]
    #[must_use]
    pub fn classify_cofactor(&self) -> Option<CofactorClass> {
        if self.is_non_biological_hetatm() {
            return None;
        }
        if self.is_polynuclear_fe_s_cluster()
            || self.is_porphyrin_heme()
            || self.is_structural_transition_metal()
            || matches!(
                self.as_str(),
                "BCL"
                    | "CLA"
                    | "B12"
                    | "CNC"
                    | "COB"
                    | "FAD"
                    | "FMN"
                    | "PLP"
                    | "PMP"
                    | "BTN"
                    | "TPP"
                    | "TDP"
                    | "PQQ"
                    | "MGD"
                    | "MCD"
                    | "MCN"
                    | "F42"
                    | "H4B"
                    | "THB"
                    | "PNS"
            )
        {
            Some(CofactorClass::ProstheticMetalOrRedox)
        } else if self.is_catalytic_alkaline_earth_cation()
            || matches!(self.as_str(), "GDP" | "GTP" | "GNP" | "GSP" | "GCP")
        {
            Some(CofactorClass::FoldingEssentialLigand)
        } else if ENDOGENOUS_SUBSTRATE_CCD_CODES.binary_search(self).is_ok() {
            Some(CofactorClass::ReversibleCatalyticSubstrate)
        } else {
            Some(CofactorClass::SmallMoleculeLigandOrInhibitor)
        }
    }

    /// Returns `true` if this component code is a non-artifact polynuclear Fe-S / `FeMo` metallocluster.
    #[inline]
    #[must_use]
    pub fn is_polynuclear_fe_s_cluster(&self) -> bool {
        !self.is_crystallographic_solvent_or_buffer()
            && matches!(
                self.as_str(),
                "SF4"
                    | "F4S"
                    | "FES"
                    | "F3S"
                    | "FS2"
                    | "FS3"
                    | "FS4"
                    | "CFM"
                    | "CFN"
                    | "CLF"
                    | "FEO"
            )
    }

    /// Returns `true` if this component code is a non-artifact structural/catalytic transition metal.
    #[inline]
    #[must_use]
    pub fn is_structural_transition_metal(&self) -> bool {
        !self.is_crystallographic_solvent_or_buffer()
            && matches!(
                self.as_str(),
                "ZN" | "FE" | "FE2" | "CU" | "CU1" | "CU3" | "CO" | "CO3" | "MO" | "MOO" | "V"
            )
    }

    /// Returns `true` if this component code is a non-artifact catalytic/alkaline-earth cation
    /// (`MG`, `MN`, `MN3`, `CA`).
    #[inline]
    #[must_use]
    pub fn is_catalytic_alkaline_earth_cation(&self) -> bool {
        !self.is_crystallographic_solvent_or_buffer()
            && matches!(self.as_str(), "MG" | "MN" | "MN3" | "CA")
    }

    /// Returns `true` if this component code is a non-artifact heme/porphyrin/siroheme tetrapyrrole macrocycle
    /// capable of axial (`k == 1`) or bis-axial (`k >= 2`) `{Cys, His}` ligation (`INV-3D-HOLO-COFACTOR-METAL-MASK-5`).
    #[inline]
    #[must_use]
    pub fn is_porphyrin_heme(&self) -> bool {
        !self.is_crystallographic_solvent_or_buffer()
            && matches!(
                self.as_str(),
                "HEM" | "HEC" | "HEA" | "HEB" | "HEO" | "HDD" | "DHE" | "SRM"
            )
    }

    /// Returns `true` if this component code is a non-artifact, non-porphyrin transition/divalent metal ion
    /// or polynuclear metallocluster (`Zn2+`, `Fe-S`, `FeMo-co`, `Cu`, `Mn`, `Mg`, `Ca`, `Co`, `Mo`, `V`,
    /// `INV-3D-HOLO-COFACTOR-METAL-MASK-5`, `INV-COFACTOR-BIOLIP2-463-AND-CLASS-1`).
    #[inline]
    #[must_use]
    pub fn is_non_porphyrin_metal_or_cluster(&self) -> bool {
        !self.is_crystallographic_solvent_or_buffer()
            && (self.is_structural_transition_metal()
                || self.is_catalytic_alkaline_earth_cation()
                || self.is_polynuclear_fe_s_cluster()
                || matches!(
                    self.as_str(),
                    "NI3"
                        | "RH"
                        | "SN"
                        | "BI"
                        | "ICS"
                        | "HC0"
                        | "HC1"
                        | "PCD"
                        | "MGD"
                        | "CUA"
                        | "CUO"
                        | "NFU"
                        | "NFE"
                        | "FEC"
                        | "OEC"
                        | "OEX"
                ))
    }

    /// Returns `true` if this component code is a non-artifact coordinating metal ion, metallocluster,
    /// or metalloporphyrin rather than a non-coordinating organic substrate/nucleotide/sugar cofactor
    /// (`INV-3D-HOLO-COFACTOR-METAL-MASK-5`).
    #[inline]
    #[must_use]
    pub fn is_coordinating_metal_or_cluster(&self) -> bool {
        self.is_porphyrin_heme() || self.is_non_porphyrin_metal_or_cluster()
    }

    /// Returns `true` if this component code is a canonical covalent post-translational N-/O-glycan
    /// monosaccharide (`BGC`, `BMA`, `FUC`, `GAL`, `GLC`, `MAN`, `NAG`, `NDG`, `NGA`, `SIA`, `XYP`),
    /// excluded from small-molecule cofactor validation in `holo_propagate`
    /// (`INV-D2-PDB-HOLO-COORDINATION-4`).
    #[inline]
    #[must_use]
    pub fn is_covalent_glycan_monosaccharide(&self) -> bool {
        COVALENT_GLYCAN_CCD_CODES.binary_search(self).is_ok()
    }
}

impl core::fmt::Debug for CofactorCode {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "CofactorCode({:?})", self.as_str())
    }
}

impl core::fmt::Display for CofactorCode {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl Serialize for CofactorCode {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for CofactorCode {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let s = <&str>::deserialize(deserializer)?;
        Self::from_ascii_trimmed(s).ok_or_else(|| {
            serde::de::Error::custom("invalid CofactorCode (expected 1..=8 ASCII chars)")
        })
    }
}

/// 32-byte header at `cofactor_arena_offset` inside `.p3d` Section 4 (`ChainMetadataArena`, `INV-P3D-COFACTOR-CONTACT-INDEX-4`).
///
/// Followed immediately by arrays ordered strictly by descending alignment (`8B -> 4B -> 2B -> 1B`)
/// so every slice is naturally aligned for zero-copy `bytemuck::try_cast_slice` without interior padding:
/// 1. `cofactor_codes: [CofactorCode; num_cofactors]` (`8B` alignment)
/// 2. `cofactor_bitmap_offsets: [u32; num_cofactors + 1]` (`4B` alignment)
/// 3. `contact_chain_ids: [u32; num_contact_chains]` (`4B` alignment, sorted ascending `P3dChainId`s)
/// 4. `chain_cofactor_offsets: [u32; num_contact_chains + 1]` (`4B` alignment)
/// 5. `chain_pos_offsets: [u32; num_contact_chains + 1]` (`4B` alignment)
/// 6. `chain_cofactor_ids: [u16; total_chain_cofactors]` (`2B` alignment, indices into `cofactor_codes`)
/// 7. `chain_contact_positions: [u16; total_contact_positions]` (`2B` alignment, 0-based residue positions)
/// 8. `cofactor_bitmap_arena: [u8; cofactor_bitmap_offsets[num_cofactors]]` (`1B` alignment, serialized `RoaringBitmap`s)
#[repr(C, align(32))]
#[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RawCofactorSubArenaHeader {
    pub magic: [u8; 8],
    pub num_cofactors: u32,
    pub num_contact_chains: u32,
    pub total_chain_cofactors: u32,
    pub total_contact_positions: u32,
    pub bitmap_arena_byte_len: u32,
    pub reserved: u32,
}

const _: () = assert!(core::mem::size_of::<CofactorCode>() == 8);
const _: () = assert!(core::mem::align_of::<CofactorCode>() == 8);
const _: () = assert!(core::mem::size_of::<RawCofactorSubArenaHeader>() == 32);
const _: () = assert!(core::mem::align_of::<RawCofactorSubArenaHeader>() == 32);

/// 32-byte header at `gap_arena_offset` inside `.p3d` Section 4 (`ChainMetadataArena`, `INV-PDB-DBREF-SPAN-START-AND-GAP-DOMAIN-4`).
///
/// Followed immediately by 4-byte-aligned CSR arrays (zero-padded to `padded_byte_len`, a multiple of `64 B`):
/// 1. `gap_chain_ids: [u32; num_gapped_chains]` (`4B` alignment, strictly ascending `P3dChainId`s)
/// 2. `gap_run_offsets: [u32; num_gapped_chains + 1]` (`4B` alignment, monotonic CSR offsets into `gap_runs`)
/// 3. `gap_runs: [PolymerGapRun; total_gap_runs]` (`4B` alignment, per-chain strictly ascending `atom_idx >= 1`)
#[repr(C, align(32))]
#[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RawPolymerGapSubArenaHeader {
    pub magic: [u8; 8],
    pub num_gapped_chains: u32,
    pub total_gap_runs: u32,
    pub padded_byte_len: u32,
    pub reserved: [u32; 3],
}

const _: () = assert!(core::mem::size_of::<RawPolymerGapSubArenaHeader>() == 32);
const _: () = assert!(core::mem::align_of::<RawPolymerGapSubArenaHeader>() == 32);

/// 64-byte cache-line-aligned header at the start of the Section 4 `PV3DASM2` Entry-Level
/// Biological Assembly 1 `SE(3)` Sub-Arena (`P3D_VERSION = 4`, `INV-ASM-ENTRY-1`).
///
/// Followed immediately by four 64-byte-aligned flat arrays with zero-filled inter-array padding:
/// 1. `chain_assembly_meta: [RawChainAssemblyMeta; num_chains]` at offset `64`
/// 2. `chain_to_entry: [u32; num_chains]` at `align_up(meta_end, 64)` (`P3D_NO_ASSEMBLY_ENTRY` when absent)
/// 3. `entry_op_offsets: [u32; num_entries + 1]` at `align_up(chain_to_entry_end, 64)`
/// 4. `ops: [RawAssemblyOp; total_ops]` at `align_up(offsets_end, 64)`
#[repr(C, align(64))]
#[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RawAssemblyOpSubArenaHeader {
    pub magic: [u8; 8],
    pub num_chains: u32,
    pub num_entries: u32,
    pub total_ops: u32,
    pub flags: u32,
    pub padded_byte_len: u64,
    pub reserved: [u64; 4],
}

const _: () = assert!(core::mem::size_of::<RawAssemblyOpSubArenaHeader>() == 64);
const _: () = assert!(core::mem::align_of::<RawAssemblyOpSubArenaHeader>() == 64);
const _: () = assert!(core::mem::offset_of!(RawAssemblyOpSubArenaHeader, num_chains) == 8);
const _: () = assert!(core::mem::offset_of!(RawAssemblyOpSubArenaHeader, num_entries) == 12);
const _: () = assert!(core::mem::offset_of!(RawAssemblyOpSubArenaHeader, total_ops) == 16);
const _: () = assert!(core::mem::offset_of!(RawAssemblyOpSubArenaHeader, flags) == 20);
const _: () = assert!(core::mem::offset_of!(RawAssemblyOpSubArenaHeader, padded_byte_len) == 24);
const _: () = assert!(core::mem::offset_of!(RawAssemblyOpSubArenaHeader, reserved) == 32);

/// Per-chain 8-byte Biological Assembly 1 stoichiometry & status record inside `PV3DASM2`.
#[repr(C, align(4))]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RawChainAssemblyMeta {
    /// Exact pre-truncation copies of this chain's polymer entity in Biological Assembly 1
    /// (`0` if `!in_assembly1`, `1` for monomer/single-copy heteromer, `>= 2` for homomer).
    pub assembly1_homomer_copies: u16,
    /// Exact pre-truncation total parsed polypeptide chains in Biological Assembly 1 (`0` if absent).
    pub assembly1_total_chains: u16,
    /// Bitmask (`CHAIN_ASM_FLAG_HAS_ASSEMBLY1_META | CHAIN_ASM_FLAG_IN_ASSEMBLY1 | CHAIN_ASM_FLAG_OPS_TRUNCATED`).
    pub flags: u8,
    /// Reserved zero padding (`[0; 3]`).
    pub reserved: [u8; 3],
}

const _: () = assert!(core::mem::size_of::<RawChainAssemblyMeta>() == 8);
const _: () = assert!(core::mem::align_of::<RawChainAssemblyMeta>() == 4);
const _: () = assert!(core::mem::offset_of!(RawChainAssemblyMeta, assembly1_total_chains) == 2);
const _: () = assert!(core::mem::offset_of!(RawChainAssemblyMeta, flags) == 4);
const _: () = assert!(core::mem::offset_of!(RawChainAssemblyMeta, reserved) == 5);

impl RawChainAssemblyMeta {
    pub const EMPTY: Self = Self {
        assembly1_homomer_copies: 0,
        assembly1_total_chains: 0,
        flags: 0,
        reserved: [0; 3],
    };

    #[inline]
    #[must_use]
    pub const fn has_assembly1_meta(self) -> bool {
        (self.flags & CHAIN_ASM_FLAG_HAS_ASSEMBLY1_META) != 0
    }

    #[inline]
    #[must_use]
    pub const fn in_assembly1(self) -> bool {
        (self.flags & CHAIN_ASM_FLAG_IN_ASSEMBLY1) != 0
    }

    #[inline]
    #[must_use]
    pub const fn ops_truncated(self) -> bool {
        (self.flags & CHAIN_ASM_FLAG_OPS_TRUNCATED) != 0
    }

    #[inline]
    #[must_use]
    pub const fn is_valid(self) -> bool {
        self.reserved[0] == 0
            && self.reserved[1] == 0
            && self.reserved[2] == 0
            && (self.flags & !CHAIN_ASM_FLAG_ALL_KNOWN) == 0
    }
}

/// 64-byte cache-line-aligned proper $SE(3)$ symmetry/mate operator stored in `PV3DASM2` (`INV-ASM-ENTRY-1`, `INV-ASM-5`).
#[repr(C, align(64))]
#[derive(Copy, Clone, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RawAssemblyOp {
    /// Row-major $3 \times 3$ proper orthogonal rotation matrix $R \in SO(3)$ (`det(R) ~ +1`, finite).
    pub rot_3x3: [f32; 9],
    /// Translation vector $t$ in Angstroms ($x' = R x + t$, finite).
    pub trans: [f32; 3],
    /// Resolved post-sort `P3dChainId` of the stored canonical chain whose coordinates are transformed.
    pub source_chain_id: u32,
    /// ASCII right-zero-padded mate chain label (e.g. `b"B\0\0\0"` or `b"A#2\0"`).
    pub mate_chain_label: [u8; 4],
    /// Bitmask (`ASM_OP_BIOMT_ASSEMBLY1 | ASM_OP_ASU_IDENTICAL | ASM_OP_CONFORMER_RMSD_OK`).
    pub flags: u8,
    /// 1-based biological assembly ID (`1` for Biological Assembly 1, `0` for unverified ASU mate).
    pub assembly_id: u8,
    /// Reserved zero padding (`[0; 6]`).
    pub reserved: [u8; 6],
}

const _: () = assert!(core::mem::size_of::<RawAssemblyOp>() == 64);
const _: () = assert!(core::mem::align_of::<RawAssemblyOp>() == 64);
const _: () = assert!(core::mem::offset_of!(RawAssemblyOp, trans) == 36);
const _: () = assert!(core::mem::offset_of!(RawAssemblyOp, source_chain_id) == 48);
const _: () = assert!(core::mem::offset_of!(RawAssemblyOp, mate_chain_label) == 52);
const _: () = assert!(core::mem::offset_of!(RawAssemblyOp, flags) == 56);
const _: () = assert!(core::mem::offset_of!(RawAssemblyOp, assembly_id) == 57);
const _: () = assert!(core::mem::offset_of!(RawAssemblyOp, reserved) == 58);

impl RawAssemblyOp {
    /// Encodes up to 4 ASCII bytes of `label` right-zero-padded into `[u8; 4]`.
    #[inline]
    #[must_use]
    pub fn encode_mate_chain_label(label: &str) -> [u8; 4] {
        let mut out = [0u8; 4];
        for (dst, src) in out.iter_mut().zip(label.bytes().take(4)) {
            *dst = if src.is_ascii_graphic() { src } else { b'_' };
        }
        out
    }

    /// Returns the trimmed ASCII mate chain label string.
    #[inline]
    #[must_use]
    pub fn mate_chain_label_str(&self) -> &str {
        let len = self
            .mate_chain_label
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(4);
        core::str::from_utf8(&self.mate_chain_label[..len]).unwrap_or("")
    }

    /// Validates that `rot_3x3` and `trans` are finite and `rot_3x3` is a proper $SO(3)$ rotation
    /// ($\det(R) \in [0.95, 1.05]$ and $\|R^T R - I\|_F \le 0.05$, `INV-ASM-5`).
    #[inline]
    #[must_use]
    pub fn is_valid_proper_se3(&self) -> bool {
        if !self.rot_3x3.iter().all(|v| v.is_finite()) || !self.trans.iter().all(|v| v.is_finite())
        {
            return false;
        }
        let r = &self.rot_3x3;
        let det = f64::from(r[0])
            * (f64::from(r[4]) * f64::from(r[8]) - f64::from(r[5]) * f64::from(r[7]))
            - f64::from(r[1])
                * (f64::from(r[3]) * f64::from(r[8]) - f64::from(r[5]) * f64::from(r[6]))
            + f64::from(r[2])
                * (f64::from(r[3]) * f64::from(r[7]) - f64::from(r[4]) * f64::from(r[6]));
        if !det.is_finite() || !(0.95..=1.05).contains(&det) {
            return false;
        }
        let mut frob_sq = 0.0f64;
        for c0 in 0..3 {
            for c1 in 0..3 {
                let dot = f64::from(r[c0]) * f64::from(r[c1])
                    + f64::from(r[3 + c0]) * f64::from(r[3 + c1])
                    + f64::from(r[6 + c0]) * f64::from(r[6 + c1]);
                let target = if c0 == c1 { 1.0 } else { 0.0 };
                let diff = dot - target;
                frob_sq += diff * diff;
            }
        }
        frob_sq.is_finite() && frob_sq <= 0.05 * 0.05
    }

    /// Validates all persisted on-disk invariants of a `RawAssemblyOp` for a vault of `num_chains`.
    #[inline]
    #[must_use]
    pub fn is_valid_for_chain_count(&self, num_chains: u32) -> bool {
        self.source_chain_id < num_chains
            && self.reserved == [0; 6]
            && (self.flags & !ASM_OP_ALL_KNOWN) == 0
            && self.is_valid_proper_se3()
    }

    /// Applies this rigid $SE(3)$ transform ($x' = R x + t$) to a single 3D Cartesian coordinate.
    #[inline]
    #[must_use]
    pub fn transform_point(&self, xyz: [f32; 3]) -> [f32; 3] {
        let rot = &self.rot_3x3;
        let trans = &self.trans;
        let x = xyz[0];
        let y = xyz[1];
        let z = xyz[2];
        [
            rot[0] * x + rot[1] * y + rot[2] * z + trans[0],
            rot[3] * x + rot[4] * y + rot[5] * z + trans[1],
            rot[6] * x + rot[7] * y + rot[8] * z + trans[2],
        ]
    }
}

/// Applies `op` ($x' = R x + t$) across `src_xyz`, writing transformed coordinates into `out`
/// (reusing `out`'s existing allocation).
#[inline]
pub fn apply_se3_transform_coords(
    src_xyz: &[[f32; 3]],
    op: &RawAssemblyOp,
    out: &mut Vec<[f32; 3]>,
) {
    out.clear();
    out.reserve(src_xyz.len());
    for &pt in src_xyz {
        out.push(op.transform_point(pt));
    }
}

/// Exact 64-byte-aligned byte offsets for the four contiguous arrays inside `PV3DASM2` (`INV-ASM-ENTRY-1`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct AssemblySubArenaLayout {
    pub meta_start: usize,
    pub meta_end: usize,
    pub chain_to_entry_start: usize,
    pub chain_to_entry_end: usize,
    pub offsets_start: usize,
    pub offsets_end: usize,
    pub ops_start: usize,
    pub ops_end: usize,
    pub padded_byte_len: usize,
}

/// Computes exact 64-byte-aligned array offsets for a `PV3DASM2` sub-arena (`None` on overflow).
#[inline]
#[must_use]
pub const fn expected_assembly_sub_arena_layout(
    num_chains: usize,
    num_entries: usize,
    total_ops: usize,
) -> Option<AssemblySubArenaLayout> {
    let meta_start = core::mem::size_of::<RawAssemblyOpSubArenaHeader>();
    let Some(meta_bytes) = num_chains.checked_mul(core::mem::size_of::<RawChainAssemblyMeta>())
    else {
        return None;
    };
    let Some(meta_end) = meta_start.checked_add(meta_bytes) else {
        return None;
    };
    let Some(meta_padded_plus) = meta_end.checked_add(63) else {
        return None;
    };
    let chain_to_entry_start = meta_padded_plus & !63;
    let Some(c2e_bytes) = num_chains.checked_mul(core::mem::size_of::<u32>()) else {
        return None;
    };
    let Some(chain_to_entry_end) = chain_to_entry_start.checked_add(c2e_bytes) else {
        return None;
    };
    let Some(c2e_padded_plus) = chain_to_entry_end.checked_add(63) else {
        return None;
    };
    let offsets_start = c2e_padded_plus & !63;
    let Some(offsets_count) = num_entries.checked_add(1) else {
        return None;
    };
    let Some(offsets_bytes) = offsets_count.checked_mul(core::mem::size_of::<u32>()) else {
        return None;
    };
    let Some(offsets_end) = offsets_start.checked_add(offsets_bytes) else {
        return None;
    };
    let Some(offsets_padded_plus) = offsets_end.checked_add(63) else {
        return None;
    };
    let ops_start = offsets_padded_plus & !63;
    let Some(ops_bytes) = total_ops.checked_mul(core::mem::size_of::<RawAssemblyOp>()) else {
        return None;
    };
    let Some(ops_end) = ops_start.checked_add(ops_bytes) else {
        return None;
    };
    Some(AssemblySubArenaLayout {
        meta_start,
        meta_end,
        chain_to_entry_start,
        chain_to_entry_end,
        offsets_start,
        offsets_end,
        ops_start,
        ops_end,
        padded_byte_len: ops_end,
    })
}

/// Canonical stride (`64` chains) for `state3di_checkpoints: [u64; num_chains.div_ceil(64)]`
/// inside `State3DiArena` (`INV-P3-3DI-ARENA`).
pub const STATE3DI_CHECKPOINT_STRIDE: usize = 64;

/// `.p3d` Section 1: Sorted Chain Join Directory Entry (`16 bytes`, 4 per 64B CPU cache line, `INV-P3-SOA-3D`).
///
/// Sorted deterministically by `(seq_hash64, span_start, span_len)` so content-addressed cross-table
/// joins from `.pvault` to `.p3d` execute in $O(\log N_{\text{chains}})$ binary search with zero heap allocations.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RawP3dChainEntry {
    /// 64-bit content-addressed hash (`SeqHash64`) of the chain's ungapped `Residue` sequence.
    pub seq_hash64: u64,
    /// Contiguous starting `ConfId` in `.p3d` Section 2 (`ConformationDir`); `first_conf_id` is always `State 0`.
    pub first_conf_id: u32,
    /// 0-based starting residue coordinate on the full canonical sequence (`CanonicalSpan0::start`).
    pub span_start: u16,
    /// Non-zero residue count modeled by this structural chain (`CanonicalSpan0::len_u16`).
    pub span_len: u16,
}

const _: () = assert!(core::mem::size_of::<Option<SectionKind>>() == 1);
const _: () = assert!(core::mem::size_of::<SeqHash64>() == 8);
const _: () = assert!(core::mem::size_of::<Option<SeqHash64>>() == 8);
const _: () = assert!(core::mem::size_of::<CanonicalSpan0>() == 4);
const _: () = assert!(core::mem::size_of::<Option<CanonicalSpan0>>() == 4);
const _: () = assert!(core::mem::size_of::<ExperimentalResolution>() == 2);
const _: () = assert!(core::mem::size_of::<Option<ExperimentalResolution>>() == 2);
const _: () = assert!(core::mem::size_of::<P3dChainId>() == 4);
const _: () = assert!(core::mem::size_of::<Option<P3dChainId>>() == 4);
const _: () = assert!(core::mem::size_of::<ConformationStateRole>() == 8);
const _: () = assert!(core::mem::size_of::<Option<ConformationStateRole>>() == 8);
const _: () = assert!(core::mem::size_of::<Option<P3dSectionKind>>() == 1);
const _: () = assert!(core::mem::size_of::<RawP3dChainEntry>() == 16);
const _: () = assert!(core::mem::align_of::<RawP3dChainEntry>() == 16);

impl RawP3dChainEntry {
    #[inline]
    #[must_use]
    pub const fn seq_hash(&self) -> Option<SeqHash64> {
        SeqHash64::from_raw(self.seq_hash64)
    }

    #[inline]
    #[must_use]
    pub const fn first_conf_id(&self) -> Option<ConfId> {
        ConfId::new(self.first_conf_id)
    }

    #[inline]
    #[must_use]
    pub const fn residue_span(&self) -> Option<CanonicalSpan0> {
        CanonicalSpan0::from_raw(self.span_start, self.span_len)
    }

    #[inline]
    #[must_use]
    pub const fn conf_id_range(&self, conf_count: u16) -> Range<u32> {
        self.first_conf_id..(self.first_conf_id.saturating_add(conf_count as u32))
    }
}

/// Identifies one of the 7 `1 B/chain` Structure-of-Arrays (`SoA`) 3D structural columns in `PVAULT32` (`INV-P3-SOA-3D`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Structure3dColumnId {
    /// State 0 mean pLDDT confidence score (`0..=100`).
    MeanPlddt = 0,
    /// State 0 minimum residue pLDDT confidence score (`0..=100`).
    MinPlddt = 1,
    /// `StructureSource` (`0 = WwPdb`, `1 = AfdbSwissProt`, `2 = EsmFold`, `3 = AfdbProteome`, ...).
    SourceKind = 2,
    /// State 0 quantized $\alpha$-helix percentage (`round(helix_pct * 2.0)` in `0..=200`, `0.5%` steps).
    HelixPct = 3,
    /// State 0 quantized $\beta$-sheet percentage (`round(sheet_pct * 2.0)` in `0..=200`, `0.5%` steps).
    SheetPct = 4,
    /// State 0 quantized loop/coil percentage (`round(coil_pct * 2.0)` in `0..=200`, `0.5%` steps).
    CoilPct = 5,
    /// Per-chain `LicenseKind` (`1 = CC0-1.0`, `2 = CC-BY-4.0`, `3 = Permissive`, `4 = Proprietary`, `5 = CC-BY-SA-4.0`, `255 = NonCommercial`).
    LicenseKind = 6,
}

impl Structure3dColumnId {
    /// Number of base `u8` columns (`0..6`) stored in `RawSoaStructure3dHeader::u8_col_offsets`
    /// prior to `license_col_offset`.
    pub const BASE_U8_COL_COUNT: usize = 6;
    /// Total number of `u8` columns including `LicenseKind` (`7`).
    pub const COUNT: usize = 7;
    pub const ALL: [Self; 7] = [
        Self::MeanPlddt,
        Self::MinPlddt,
        Self::SourceKind,
        Self::HelixPct,
        Self::SheetPct,
        Self::CoilPct,
        Self::LicenseKind,
    ];

    #[inline]
    #[must_use]
    pub const fn as_usize(self) -> usize {
        self as usize
    }

    #[inline]
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }
}

/// 64-byte (`1 CPU cache line`) header at the start of `.p3d` Section 4 (`ChainMetadataArena`) in `PVAULT32` (`INV-P3-SOA-3D`).
///
/// Bytes `0..48` preserve the exact binary layout of legacy 6-column `.p3d` vaults, `license_col_offset`
/// occupies bytes `48..52`, `cofactor_arena_offset` occupies bytes `52..56`, `cofactor_index_byte_len`
/// occupies bytes `56..60`, and `gap_arena_offset` occupies bytes `60..64` (`0` when absent).
#[repr(C, align(64))]
#[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RawSoaStructure3dHeader {
    pub magic: [u8; 8],
    pub num_chains: u64,
    pub u8_col_offsets: [u32; Structure3dColumnId::BASE_U8_COL_COUNT],
    pub resolution_offset: u32,
    pub conf_count_offset: u32,
    pub license_col_offset: u32,
    pub cofactor_arena_offset: u32,
    pub cofactor_index_byte_len: u32,
    pub gap_arena_offset: u32,
}

const _: () = assert!(core::mem::size_of::<RawSoaStructure3dHeader>() == 64);
const _: () = assert!(core::mem::align_of::<RawSoaStructure3dHeader>() == 64);
const _: () = assert!(core::mem::offset_of!(RawSoaStructure3dHeader, resolution_offset) == 40);
const _: () = assert!(core::mem::offset_of!(RawSoaStructure3dHeader, conf_count_offset) == 44);
const _: () = assert!(core::mem::offset_of!(RawSoaStructure3dHeader, license_col_offset) == 48);
const _: () = assert!(core::mem::offset_of!(RawSoaStructure3dHeader, cofactor_arena_offset) == 52);
const _: () =
    assert!(core::mem::offset_of!(RawSoaStructure3dHeader, cofactor_index_byte_len) == 56);
const _: () = assert!(core::mem::offset_of!(RawSoaStructure3dHeader, gap_arena_offset) == 60);

/// Computes the 64-byte aligned byte length of a `[u8; num_chains]` column in `SoaStructure3dView`.
#[inline]
#[must_use]
pub const fn aligned_p3d_u8_col_byte_len(num_chains: usize) -> usize {
    (num_chains + 63) & !63
}

/// Computes the 64-byte aligned byte length of a `[u16; num_chains]` column in `SoaStructure3dView`.
#[inline]
#[must_use]
pub const fn aligned_p3d_u16_col_byte_len(num_chains: usize) -> usize {
    let bytes = num_chains * core::mem::size_of::<u16>();
    (bytes + 63) & !63
}

/// Computes the legacy 6-column byte length of `.p3d` Section 4 (`RawSoaStructure3dHeader` +
/// `6 * pad64([u8; num_chains])` + `2 * pad64([u16; num_chains])`).
#[inline]
#[must_use]
pub const fn expected_legacy_soa_structure3d_byte_len(num_chains: usize) -> usize {
    let u8_col_bytes = aligned_p3d_u8_col_byte_len(num_chains);
    let u16_col_bytes = aligned_p3d_u16_col_byte_len(num_chains);
    core::mem::size_of::<RawSoaStructure3dHeader>()
        + (Structure3dColumnId::BASE_U8_COL_COUNT * u8_col_bytes)
        + (2 * u16_col_bytes)
}

/// Sentinel byte stored in Section 2 `RawConformationEntry::mean_quality_q` and Section 4
/// `MeanPlddt` / `MinPlddt` columns for coordinate-only predicted inputs lacking `pLDDT` scores
/// (`INV-P3D-PER-RESIDUE-CONFIDENCE`).
pub const UNANNOTATED_PLDDT_SENTINEL: u8 = 255;

/// Pre-RM-120 `RawP3dColumnStats` Section 4 trailing byte length (`81 * 64 = 5,184 B`), accepted
/// by bounded Section 4 tail validation (`column_stats = None`) so pre-rebuild `.p3d` vaults fall
/// back cleanly to modality-pure `stratified_block64_ranges` sampling while arbitrary truncated
/// byte counts fail closed.
pub const LEGACY_RAW_P3D_COLUMN_STATS_BYTES: usize = 5_184;

/// Quantizes a positive experimental Debye-Waller $B$-factor ($\text{\AA}^2$) in `0.5 Å²` steps
/// onto `1..=255` (`0.5..=127.5 Å²`), reserving `0` strictly for unannotated / zero-occupancy /
/// Solution NMR coordinates (`INV-P3D-PER-RESIDUE-CONFIDENCE`).
#[inline]
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "(ang_sq * 2.0).round() is clamped onto finite 1.0..=255.0 before u8 cast"
)]
pub fn quantize_experimental_bfactor_half(ang_sq: f32) -> u8 {
    if !ang_sq.is_finite() || ang_sq <= 0.0 {
        return 0;
    }
    (ang_sq * 2.0).round().clamp(1.0, 255.0) as u8
}

/// Dequantizes an experimental `0.5 Å²` half-step $B$-factor byte (`1..=255`) into $\text{\AA}^2$,
/// returning `None` when `half_steps == 0` (unannotated / Solution NMR).
#[inline]
#[must_use]
pub fn dequantize_experimental_bfactor_half(half_steps: u8) -> Option<f32> {
    if half_steps == 0 {
        None
    } else {
        Some(f32::from(half_steps) * 0.5)
    }
}

/// Decodes a predicted `pLDDT` byte (`0..=100`), returning `None` for `UNANNOTATED_PLDDT_SENTINEL` (`> 100`).
#[inline]
#[must_use]
pub const fn decode_predicted_plddt_q(raw_q: u8) -> Option<u8> {
    if raw_q <= 100 { Some(raw_q) } else { None }
}

/// Canonical modality-pure scalar quality decoder mapping `(source, raw_col0_q)` onto
/// `(mean_plddt: Option<u8>, mean_b_factor: Option<f32>)`.
#[inline]
#[must_use]
pub fn decode_modality_scalar_quality(
    source: StructureSource,
    raw_col0_q: u8,
) -> (Option<u8>, Option<f32>) {
    if source.is_experimental() {
        (None, dequantize_experimental_bfactor_half(raw_col0_q))
    } else {
        (decode_predicted_plddt_q(raw_col0_q), None)
    }
}

/// Returns `true` iff `tail_len` is a valid `.p3d` Section 4 trailing stats byte length
/// (`0`, pre-RM-120 `5,184 B`, or current `6,208 B`).
#[inline]
#[must_use]
pub const fn is_valid_soa_section4_tail_len(tail_len: usize) -> bool {
    tail_len == 0
        || tail_len == LEGACY_RAW_P3D_COLUMN_STATS_BYTES
        || tail_len == core::mem::size_of::<RawP3dColumnStats>()
}

/// 64-byte cache-line-aligned on-disk wrapper around [`crate::column_stats::P3dColumnStats`]
/// (`6,208 B = 97 * 64 B`, `INV-EXACT-INGEST-COLUMN-STATS`, `INV-P3D-PER-RESIDUE-CONFIDENCE`),
/// persisted at the tail of `.p3d` Section 4 (`ChainMetadataArena`) so `StructureVaultReader::open`
/// and `StructureVaultReader::column_stats` execute a `0 ns` zero-copy `bytemuck::try_from_bytes` cast.
#[repr(C, align(64))]
#[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RawP3dColumnStats {
    pub stats: crate::column_stats::P3dColumnStats,
    pub reserved: [u8; 40],
}

const _: () = assert!(core::mem::size_of::<RawP3dColumnStats>() == 6_208);
const _: () = assert!(core::mem::size_of::<RawP3dColumnStats>().is_multiple_of(64));
const _: () = assert!(core::mem::align_of::<RawP3dColumnStats>() == 64);

impl Default for RawP3dColumnStats {
    fn default() -> Self {
        Self::EMPTY
    }
}

impl RawP3dColumnStats {
    pub const EMPTY: Self = Self {
        stats: crate::column_stats::P3dColumnStats::EMPTY,
        reserved: [0; 40],
    };

    #[inline]
    #[must_use]
    pub const fn from_stats(stats: crate::column_stats::P3dColumnStats) -> Self {
        Self {
            stats,
            reserved: [0; 40],
        }
    }
}

/// Computes the exact 7-column byte length of `.p3d` Section 4 (`RawSoaStructure3dHeader` +
/// `7 * pad64([u8; num_chains])` + `2 * pad64([u16; num_chains])`).
#[inline]
#[must_use]
pub const fn expected_soa_structure3d_byte_len(num_chains: usize) -> usize {
    let u8_col_bytes = aligned_p3d_u8_col_byte_len(num_chains);
    let u16_col_bytes = aligned_p3d_u16_col_byte_len(num_chains);
    core::mem::size_of::<RawSoaStructure3dHeader>()
        + (Structure3dColumnId::COUNT * u8_col_bytes)
        + (2 * u16_col_bytes)
}

/// `.p3d` Section 2: 3D Conformation Directory Entry (32 bytes, 2 per 64B CPU cache line).
#[repr(C, align(32))]
#[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RawConformationEntry {
    pub seq_id: u32,
    /// `u32::MAX` if State 0 (Anchored `NeRF`), else base `ConfId`.
    pub parent_conf_id: u32,
    pub condition_dict_id: u16,
    /// `StructureSource` byte (`0 = WwPdb`, `1 = AfdbSwissProt`, `2 = EsmFold`, ...).
    pub source_kind: u8,
    /// Modality-tagged scalar quality matching Section 4 Column `0` (`0..=100` predicted `mean_plddt`,
    /// `255` unannotated predicted, `0` unannotated/NMR experimental, `1..=255` positive `0.5 Å²` `mean_bfactor_h`).
    pub mean_quality_q: u8,
    pub frame_shard_id: u16,
    pub frame_byte_len: u16,
    pub frame_offset: u64,
    /// High 16 bits of 32-bit conformation frame byte length in `reserved[0..2]`, plus reserved padding.
    pub reserved: [u8; 8],
}

const _: () = assert!(core::mem::size_of::<RawConformationEntry>() == 32);
const _: () = assert!(core::mem::align_of::<RawConformationEntry>() == 32);

impl RawConformationEntry {
    #[inline]
    #[must_use]
    pub const fn seq_id(&self) -> Option<SeqId> {
        SeqId::new(self.seq_id)
    }

    #[inline]
    #[must_use]
    pub const fn parent_conf_id(&self) -> Option<ConfId> {
        ConfId::new(self.parent_conf_id)
    }

    #[inline]
    #[must_use]
    pub const fn is_reference_state(&self) -> bool {
        self.parent_conf_id == u32::MAX
    }

    #[inline]
    #[must_use]
    pub const fn source(&self) -> Option<StructureSource> {
        StructureSource::from_u8(self.source_kind)
    }

    /// Returns `(mean_plddt: Option<u8>, mean_b_factor: Option<f32>)` decoded under `self.source()`.
    #[inline]
    #[must_use]
    pub fn decoded_scalar_quality(&self) -> (Option<u8>, Option<f32>) {
        match self.source() {
            Some(src) => decode_modality_scalar_quality(src, self.mean_quality_q),
            None => (None, None),
        }
    }

    /// Returns `Some(mean_plddt)` (`0..=100`) strictly when `self.source()` is non-experimental and annotated.
    #[inline]
    #[must_use]
    pub const fn predicted_mean_plddt(&self) -> Option<u8> {
        match self.source() {
            Some(src) if !src.is_experimental() => decode_predicted_plddt_q(self.mean_quality_q),
            _ => None,
        }
    }

    /// Returns `Some(mean_b_factor)` (`0.5..=127.5 Å²`) strictly when `self.source()` is experimental and positive.
    #[inline]
    #[must_use]
    pub fn experimental_mean_bfactor(&self) -> Option<f32> {
        match self.source() {
            Some(src) if src.is_experimental() => {
                dequantize_experimental_bfactor_half(self.mean_quality_q)
            }
            _ => None,
        }
    }

    #[inline]
    #[must_use]
    pub const fn frame_shard_id(&self) -> Option<ShardId> {
        ShardId::new(self.frame_shard_id)
    }

    /// Splits a 32-bit conformation extent byte length and per-chain [`LicenseKind`] into
    /// `(frame_byte_len_lo, reserved_with_hi16_and_license)` (`reserved[2] = license.as_u8()`).
    #[inline]
    #[must_use]
    pub const fn encode_frame_byte_len_and_license(
        len: u32,
        license: LicenseKind,
    ) -> (u16, [u8; 8]) {
        Self::encode_frame_byte_len_license_and_seqres(len, license, 0, 0)
    }

    /// Splits a 32-bit conformation extent byte length, per-chain [`LicenseKind`] (`reserved[2]`),
    /// and State-0 crystallized construct `SEQRES` metrics (`reserved[3..5] = seqres_full_len`,
    /// `reserved[5..7] = seqres_n_lead`, both `0` on non-State-0 delta conformations).
    #[inline]
    #[must_use]
    pub const fn encode_frame_byte_len_license_and_seqres(
        len: u32,
        license: LicenseKind,
        seqres_full_len: u16,
        seqres_n_lead: u16,
    ) -> (u16, [u8; 8]) {
        let lo = (len & 0xFFFF) as u16;
        let hi = (len >> 16) as u16;
        let hi_bytes = hi.to_le_bytes();
        let full_bytes = seqres_full_len.to_le_bytes();
        let lead_bytes = seqres_n_lead.to_le_bytes();
        (
            lo,
            [
                hi_bytes[0],
                hi_bytes[1],
                license.as_u8(),
                full_bytes[0],
                full_bytes[1],
                lead_bytes[0],
                lead_bytes[1],
                0,
            ],
        )
    }

    /// Returns the State-0 crystallized construct `SEQRES` / `_entity_poly` length stored in
    /// `reserved[3..5]` (`0` when unknown or on non-State-0 delta conformations).
    #[inline]
    #[must_use]
    pub const fn seqres_full_len(&self) -> u16 {
        if self.is_reference_state() {
            u16::from_le_bytes([self.reserved[3], self.reserved[4]])
        } else {
            0
        }
    }

    /// Returns the State-0 unmodeled N-terminal `SEQRES` residue lead stored in `reserved[5..7]`
    /// (`0` when unknown or on non-State-0 delta conformations).
    #[inline]
    #[must_use]
    pub const fn seqres_n_lead(&self) -> u16 {
        if self.is_reference_state() {
            u16::from_le_bytes([self.reserved[5], self.reserved[6]])
        } else {
            0
        }
    }

    /// Returns the per-conformation [`LicenseKind`] stored in `reserved[2]`, falling back to
    /// `self.source().map(StructureSource::default_license_kind)` when `reserved[2] == 0`.
    #[inline]
    #[must_use]
    pub const fn license_kind(&self) -> Option<LicenseKind> {
        match LicenseKind::from_raw(self.reserved[2]) {
            Some(lic) => Some(lic),
            None => match self.source() {
                Some(src) => Some(src.default_license_kind()),
                None => None,
            },
        }
    }

    /// Reconstructs the 32-bit conformation frame byte length from `frame_byte_len` (low 16 bits)
    /// and `reserved[0..2]` (high 16 bits).
    #[inline]
    #[must_use]
    pub const fn total_frame_byte_len(&self) -> u32 {
        let hi = u16::from_le_bytes([self.reserved[0], self.reserved[1]]) as u32;
        (hi << 16) | (self.frame_byte_len as u32)
    }

    #[inline]
    #[must_use]
    pub const fn frame_extent(&self) -> Option<ByteExtent> {
        match self.frame_shard_id() {
            Some(shard) => Some(ByteExtent::new(
                shard,
                self.frame_offset,
                self.total_frame_byte_len(),
            )),
            None => None,
        }
    }
}

mod ref_segments;
mod soa_view;

pub use self::ref_segments::*;
pub use self::soa_view::*;

#[cfg(test)]
mod tests;
