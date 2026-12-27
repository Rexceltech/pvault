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
    CcdChemicalRole, CofactorClass, ENDOGENOUS_SUBSTRATE_CCD_CODES, POLYMER_TERMINAL_CAP_CCD_CODES,
    POTENTIAL_GLYCAN_SUGAR_CCD_CODES, STANDARD_AND_D_AA_CCD_CODES, WATER_AND_UNKNOWN_CCD_CODES,
    classify_cofactor_hint,
};
pub use self::pfam_cofactors::{
    CofactorEvidenceClass, PFAM_CYTOCHROME_C_FAMILIES, PFAM_OBLIGATE_COFACTOR_FAMILIES,
    PFAM_OUTER_MEMBRANE_BETA_BARREL_FAMILIES, PFAM_PHYSIOLOGICAL_NI_FAMILIES, PfamObligateCofactor,
    is_pfam_cytochrome_c_family, is_pfam_outer_membrane_beta_barrel,
    is_pfam_physiological_ni_family, is_pfam_redox_cxxc_fold, lookup_pfam_obligate_cofactor,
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
        let mut hasher = crate::hash::Fnv1a64::with_basis(
            crate::hash::Fnv1a64::OFFSET_BASIS ^ (residues.len() as u64),
        );
        let mut i = 0usize;
        while i < residues.len() {
            hasher = hasher.with_byte(residues[i].as_u8());
            i += 1;
        }
        let mut h = hasher.finish();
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

const _: () = assert!(core::mem::size_of::<Option<P3dChainId>>() == 4);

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

impl core::fmt::Display for P3dChainId {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{}", self.get())
    }
}

impl Serialize for P3dChainId {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.get().serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for P3dChainId {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = u32::deserialize(deserializer)?;
        Self::new(raw).ok_or_else(|| serde::de::Error::custom("P3dChainId out of range"))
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
    /// Section 4: Columnar 3D Structural Metadata Arena (`SoaStructure3dView`, `PV3DSOA3` + optional `PV3DCOF2`/`PV3DGAP1`/`PV3DASM2`/`PV3DREF1` sub-arenas).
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

/// 8-byte magic identifier for the `.p3d` v7 `SoaStructure3dView` header (`"PV3DSOA4"`, `INV-P3D-SOA-U64-OFFSETS`).
pub const PV3D_SOA_MAGIC: [u8; 8] = *b"PV3DSOA4";

/// Retired legacy `.p3d` v6 `SoaStructure3dView` magic (`"PV3DSOA3"`), retained solely for
/// fail-closed legacy detection and actionable `pvault ingest-3d` / `--raw-p3d` rebuild diagnostics.
pub const PV3D_SOA_LEGACY_V3_MAGIC: [u8; 8] = *b"PV3DSOA3";

/// Retired legacy `.p3d` v2..v5 `SoaStructure3dView` magic (`"PV3DSOA2"`), retained solely for
/// fail-closed legacy detection and actionable `pvault ingest-3d` rebuild diagnostics.
pub const PV3D_SOA_LEGACY_V2_MAGIC: [u8; 8] = *b"PV3DSOA2";

/// 8-byte magic identifier for the Section 4 Per-Ligand Contact & Donor Chemistry Sub-Arena (`"PV3DCOF2"`, `INV-COF2-ALIGN-1`).
pub const PV3D_COFACTOR_MAGIC: [u8; 8] = *b"PV3DCOF2";

/// Legacy v1 cofactor sub-arena magic (`"PV3DCOF1"`), retained solely for fail-closed legacy
/// detection and actionable `--raw-p3d` rebuild diagnostics.
pub const PV3D_COFACTOR_LEGACY_V1_MAGIC: [u8; 8] = *b"PV3DCOF1";

/// `RawLigandChemistryDesc::flags` bit 0: winning ligand instance contacts (`<= 4.5 Å`) at least
/// one other `MODEL 1` polymer chain in the same entry.
pub const LIGAND_FLAG_INTERCHAIN_BRIDGE: u16 = 1 << 0;
/// `RawLigandChemistryDesc::flags` bit 1: at least one modeled main-chain `N` or `O` donor atom
/// on this chain lies within the ligand coordination/contact shell.
pub const LIGAND_FLAG_HAS_BACKBONE_DONOR: u16 = 1 << 1;
/// `RawLigandChemistryDesc::flags` bit 2: gated strictly to `code.is_non_porphyrin_metal_or_cluster()`
/// (`<= 2.8 Å` first coordination shell, Harding 2004/2006) with `donor_atom_count >= 3` and
/// `cys_donors + his_asp_glu_donors >= 2`.
pub const LIGAND_FLAG_COORD_VALENCE_VERIFIED: u16 = 1 << 2;
/// `RawLigandChemistryDesc::flags` bit 3: gated strictly to `!code.is_non_porphyrin_metal_or_cluster()`
/// with minimum modeled protein heavy-atom to ligand heavy-atom distance `<= 2.0 Å` (e.g., covalent
/// heme `HEC` thioether, covalent inhibitor, or covalent glycan).
pub const LIGAND_FLAG_COVALENT_LINK: u16 = 1 << 3;
/// Union of all defined `RawLigandChemistryDesc::flags` bits.
pub const LIGAND_FLAGS_KNOWN_MASK: u16 = LIGAND_FLAG_INTERCHAIN_BRIDGE
    | LIGAND_FLAG_HAS_BACKBONE_DONOR
    | LIGAND_FLAG_COORD_VALENCE_VERIFIED
    | LIGAND_FLAG_COVALENT_LINK;
/// Sentinel stored in `RawLigandChemistryDesc::min_dist_tenth_a` when no 3D heavy-atom coordinates
/// were available (e.g., synthetic legacy `P3dChainInput` test fixtures).
pub const LIGAND_MIN_DIST_UNKNOWN: u8 = u8::MAX;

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

/// Closed 1-byte canonical biological cofactor chemical group SSOT (`size_of::<Option<_>>() == 1`,
/// `INV-T1-6`).
///
/// Unifies CCD chemical-component grouping across `pvault-core` and `pvault-audit` so 1D motif/Pfam
/// cofactor predictions merge cleanly with 3D PDB holo ligands without split-brain CCD tables.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CanonicalCofactorGroup {
    IronSulfur = 1,
    Heme = 2,
    Zinc = 3,
    Iron = 4,
    Copper = 5,
    Magnesium = 6,
    Manganese = 7,
    Calcium = 8,
    Cobalt = 9,
    Flavin = 10,
    Plp = 11,
    Thiamine = 12,
    Biotin = 13,
    Cobalamin = 14,
    GuanineNucleotide = 15,
    AdenineNucleotide = 16,
    Nad = 17,
    Sam = 18,
    Coa = 19,
    Molybdopterin = 20,
    Pqq = 21,
    Tetrahydrobiopterin = 22,
    Phosphopantetheine = 23,
    Nickel = 24,
}

const _: () = assert!(core::mem::size_of::<CanonicalCofactorGroup>() == 1);

impl CanonicalCofactorGroup {
    /// Returns `true` for prosthetic groups covalently attached to polymer sidechains as modified
    /// residues in wwPDB/mmCIF (`PLP` -> `LLP`, `Biotin` -> `B3K`/`BTI`, `4'-phosphopantetheine`
    /// -> `PNS`/`4HH`), making their absence from free-`HETATM` `PV3DCOF2` ligand records
    /// physically non-refutative (`INV-W14A-PFAM-EXP-REFUTE-3`).
    #[inline]
    #[must_use]
    pub const fn is_covalent_polymer_ptm_in_pdb(self) -> bool {
        matches!(self, Self::Plp | Self::Biotin | Self::Phosphopantetheine)
    }
}

/// Internal single-source-of-truth partition of non-excluded wwPDB CCD codes (`HA-15`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum BiologicalCcdPartition {
    PolynuclearFeSCluster = 1,
    MonoatomicTransitionMetal = 2,
    PolynuclearCopperCluster = 3,
    MonoatomicRedoxManganese = 4,
    PolynuclearRedoxManganese = 5,
    AlkalineEarthCation = 6,
    PorphyrinHeme = 7,
    PolyatomicOrganicProsthetic = 8,
    FoldingEssentialOrganic = 9,
    EndogenousSubstrate = 10,
    ExogenousSmallMolecule = 11,
}
const _: () = assert!(core::mem::size_of::<Option<CanonicalCofactorGroup>>() == 1);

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

    /// Returns `true` if this component code is a standard free L-amino acid or canonical D-amino
    /// acid monomer (`INV-AUDIT-ADT-TRUST-8`).
    #[inline]
    #[must_use]
    pub fn is_standard_or_d_amino_acid(&self) -> bool {
        STANDARD_AND_D_AA_CCD_CODES.binary_search(self).is_ok()
    }

    /// Classifies this component code into its closed 1-byte [`CcdChemicalRole`]
    /// (`INV-AUDIT-ADT-TRUST-8`), derived from the single [`BiologicalCcdPartition`] SSOT so
    /// [`Self::chemical_role`], [`Self::classify_cofactor`], [`Self::canonical_group`],
    /// [`Self::is_non_biological_hetatm`], [`Self::is_non_porphyrin_metal_or_cluster`], and
    /// `pvault_3d::MetalClass::from_code` can never drift (`HA-15`).
    #[inline]
    #[must_use]
    pub fn chemical_role(&self) -> CcdChemicalRole {
        if self.is_polymer_terminal_cap() {
            CcdChemicalRole::PolymerTerminalCap
        } else if self.is_crystallographic_solvent_or_buffer() {
            CcdChemicalRole::ArtifactOrSolvent
        } else if self.is_standard_or_d_amino_acid() {
            CcdChemicalRole::StandardOrDPolymerMonomer
        } else if self.is_biological_cofactor_or_substrate() {
            CcdChemicalRole::BiologicalCofactor
        } else {
            CcdChemicalRole::ExogenousLigand
        }
    }

    /// Single non-recursive internal classification partition over all non-excluded wwPDB CCD
    /// codes (`HA-15`). Returns `None` for excluded non-biological HETATMs (terminal caps,
    /// `BioLiP2` artifacts/solvents, and standard/D-amino acid monomers).
    #[inline]
    fn biological_partition(self) -> Option<BiologicalCcdPartition> {
        if self.is_polymer_terminal_cap()
            || self.is_crystallographic_solvent_or_buffer()
            || self.is_standard_or_d_amino_acid()
        {
            return None;
        }
        let partition = match self.as_str() {
            "SF4" | "F4S" | "FES" | "F3S" | "FS2" | "FS3" | "FS4" | "CFM" | "CFN" | "CLF"
            | "FEO" | "ICS" | "NFU" | "NFE" | "FEC" | "HC0" | "HC1" => {
                BiologicalCcdPartition::PolynuclearFeSCluster
            }
            "ZN" | "FE" | "FE2" | "CU" | "CU1" | "CU3" | "CO" | "CO3" | "MO" | "MOO" | "V"
            | "NI3" => BiologicalCcdPartition::MonoatomicTransitionMetal,
            "CUA" | "CUO" => BiologicalCcdPartition::PolynuclearCopperCluster,
            "MN" | "MN3" => BiologicalCcdPartition::MonoatomicRedoxManganese,
            "OEC" | "OEX" => BiologicalCcdPartition::PolynuclearRedoxManganese,
            "MG" | "CA" => BiologicalCcdPartition::AlkalineEarthCation,
            "HEM" | "HEC" | "HEA" | "HEB" | "HEO" | "HDD" | "DHE" | "SRM" => {
                BiologicalCcdPartition::PorphyrinHeme
            }
            "F43" | "BCL" | "CLA" | "B12" | "CNC" | "COB" | "FAD" | "FMN" | "PLP" | "PMP"
            | "BTN" | "TPP" | "TDP" | "PQQ" | "MGD" | "PCD" | "MCD" | "MCN" | "PGD" | "6MO"
            | "MSS" | "MD1" | "F42" | "H4B" | "THB" | "PNS" => {
                BiologicalCcdPartition::PolyatomicOrganicProsthetic
            }
            "GDP" | "GTP" | "GNP" | "GSP" | "GCP" | "IHP" => {
                BiologicalCcdPartition::FoldingEssentialOrganic
            }
            _ if ENDOGENOUS_SUBSTRATE_CCD_CODES.binary_search(&self).is_ok() => {
                BiologicalCcdPartition::EndogenousSubstrate
            }
            _ => BiologicalCcdPartition::ExogenousSmallMolecule,
        };
        Some(partition)
    }

    #[inline]
    fn is_biological_cofactor_or_substrate(self) -> bool {
        self.classify_cofactor()
            .is_some_and(|class| class != CofactorClass::SmallMoleculeLigandOrInhibitor)
    }

    /// Maps a non-excluded wwPDB CCD [`CofactorCode`] to its canonical [`CanonicalCofactorGroup`]
    /// SSOT (`INV-T1-6`, `HA-15`). Returns `None` for excluded non-biological HETATMs (including
    /// `BioLiP2` crystallization artifacts such as `NI`, `MTE`, and `MOS`).
    #[inline]
    #[must_use]
    pub fn canonical_group(&self) -> Option<CanonicalCofactorGroup> {
        use CanonicalCofactorGroup as G;
        match self.biological_partition()? {
            BiologicalCcdPartition::PorphyrinHeme => Some(G::Heme),
            BiologicalCcdPartition::PolynuclearFeSCluster => Some(G::IronSulfur),
            BiologicalCcdPartition::MonoatomicRedoxManganese
            | BiologicalCcdPartition::PolynuclearRedoxManganese => Some(G::Manganese),
            BiologicalCcdPartition::PolynuclearCopperCluster => Some(G::Copper),
            BiologicalCcdPartition::MonoatomicTransitionMetal
            | BiologicalCcdPartition::AlkalineEarthCation
            | BiologicalCcdPartition::PolyatomicOrganicProsthetic
            | BiologicalCcdPartition::FoldingEssentialOrganic
            | BiologicalCcdPartition::EndogenousSubstrate
            | BiologicalCcdPartition::ExogenousSmallMolecule => match self.as_str() {
                "ZN" => Some(G::Zinc),
                "FE" | "FE2" => Some(G::Iron),
                "CU" | "CU1" | "CU3" => Some(G::Copper),
                "MG" => Some(G::Magnesium),
                "CA" => Some(G::Calcium),
                "CO" | "CO3" => Some(G::Cobalt),
                "FAD" | "FMN" => Some(G::Flavin),
                "PLP" | "PMP" => Some(G::Plp),
                "TPP" | "TDP" => Some(G::Thiamine),
                "BTN" => Some(G::Biotin),
                "B12" | "CNC" | "COB" => Some(G::Cobalamin),
                "GDP" | "GTP" | "GNP" | "GSP" | "GCP" | "DGP" | "GMP" => Some(G::GuanineNucleotide),
                "ATP" | "ADP" | "AMP" | "ANP" | "ACP" | "AGS" | "APC" | "DTP" => {
                    Some(G::AdenineNucleotide)
                }
                "NAD" | "NAI" | "NAP" | "NDP" => Some(G::Nad),
                "SAM" | "SAH" => Some(G::Sam),
                "COA" | "ACO" => Some(G::Coa),
                "MGD" | "PCD" | "MCD" | "MCN" | "PGD" | "6MO" | "MO" | "MOO" | "MSS" | "MD1" => {
                    Some(G::Molybdopterin)
                }
                "PQQ" => Some(G::Pqq),
                "H4B" | "THB" => Some(G::Tetrahydrobiopterin),
                "PNS" => Some(G::Phosphopantetheine),
                "NI3" | "F43" => Some(G::Nickel),
                _ => None,
            },
        }
    }

    /// Returns `true` if this component code is excluded from biological cofactors/ligands at
    /// ingest and runtime (`self.chemical_role().is_excluded_hetatm()`,
    /// `INV-W1B-COFACTOR-MOTIF-7`, `INV-AUDIT-ADT-TRUST-8`).
    #[inline]
    #[must_use]
    pub fn is_non_biological_hetatm(&self) -> bool {
        self.chemical_role().is_excluded_hetatm()
    }

    /// Returns the trimmed UTF-8 string view of the cofactor code.
    #[inline]
    #[must_use]
    pub fn as_str(&self) -> &str {
        let len = self.0.iter().position(|&b| b == 0).unwrap_or(8);
        core::str::from_utf8(&self.0[..len]).unwrap_or("")
    }

    /// Classifies a non-artifact [`CofactorCode`] into its 4-way [`CofactorClass`], returning `None`
    /// for every `BioLiP2` crystallographic artifact / solvent / placeholder, polymer terminal cap
    /// (`ACE`, `FOR`, `NH2`, `NME`), and standard/D-amino acid monomer
    /// (`INV-COFACTOR-BIOLIP2-463-AND-CLASS-1`, `INV-W1B-COFACTOR-MOTIF-7`, `HA-15`).
    #[inline]
    #[must_use]
    pub fn classify_cofactor(&self) -> Option<CofactorClass> {
        let class = match self.biological_partition()? {
            BiologicalCcdPartition::PolynuclearFeSCluster
            | BiologicalCcdPartition::MonoatomicTransitionMetal
            | BiologicalCcdPartition::PolynuclearCopperCluster
            | BiologicalCcdPartition::MonoatomicRedoxManganese
            | BiologicalCcdPartition::PolynuclearRedoxManganese
            | BiologicalCcdPartition::PorphyrinHeme
            | BiologicalCcdPartition::PolyatomicOrganicProsthetic => {
                CofactorClass::ProstheticMetalOrRedox
            }
            BiologicalCcdPartition::AlkalineEarthCation
            | BiologicalCcdPartition::FoldingEssentialOrganic => {
                CofactorClass::FoldingEssentialLigand
            }
            BiologicalCcdPartition::EndogenousSubstrate => {
                CofactorClass::ReversibleCatalyticSubstrate
            }
            BiologicalCcdPartition::ExogenousSmallMolecule => {
                CofactorClass::SmallMoleculeLigandOrInhibitor
            }
        };
        Some(class)
    }

    /// Returns `true` if this component code is a non-artifact polynuclear Fe-S / `FeMo` / `FeNi`
    /// metallocluster (`SF4`, `F4S`, `FES`, `F3S`, `FS2`, `FS3`, `FS4`, `CFM`, `CFN`, `CLF`,
    /// `FEO`, `ICS`, `NFU`, `NFE`, `FEC`, `HC0`, `HC1`).
    #[inline]
    #[must_use]
    pub fn is_polynuclear_fe_s_cluster(&self) -> bool {
        self.biological_partition() == Some(BiologicalCcdPartition::PolynuclearFeSCluster)
    }

    /// Returns `true` if this component code is a non-artifact structural/catalytic transition
    /// metal ion or dinuclear copper cluster (`ZN`, `FE`, `FE2`, `CU`, `CU1`, `CU3`, `CO`, `CO3`,
    /// `MO`, `MOO`, `V`, `NI3`, `CUA`, `CUO`).
    #[inline]
    #[must_use]
    pub fn is_structural_transition_metal(&self) -> bool {
        matches!(
            self.biological_partition(),
            Some(
                BiologicalCcdPartition::MonoatomicTransitionMetal
                    | BiologicalCcdPartition::PolynuclearCopperCluster
            )
        )
    }

    /// Returns `true` if this component code is a non-artifact alkaline-earth cation (`MG`, `CA`)
    /// classified under [`CofactorClass::FoldingEssentialLigand`] (`INV-W12-COFACTOR-SSOT-1`).
    #[inline]
    #[must_use]
    pub fn is_alkaline_earth_cation(&self) -> bool {
        self.biological_partition() == Some(BiologicalCcdPartition::AlkalineEarthCation)
    }

    /// Returns `true` if this component code is a non-artifact redox manganese ion or cluster
    /// (`MN`, `MN3`, `OEC`, `OEX`), aligned with `pvault_3d::MetalClass::ManganeseRedox` and
    /// classified under [`CofactorClass::ProstheticMetalOrRedox`] (`INV-W12-COFACTOR-SSOT-1`,
    /// `HA-15`).
    #[inline]
    #[must_use]
    pub fn is_redox_manganese_metal(&self) -> bool {
        matches!(
            self.biological_partition(),
            Some(
                BiologicalCcdPartition::MonoatomicRedoxManganese
                    | BiologicalCcdPartition::PolynuclearRedoxManganese
            )
        )
    }

    /// Returns `true` if this component code is a divalent nucleotide-bridge cation (`MG`, `MN`,
    /// `MN3`) used for kinase/NTPase orthosteric-inhibitor exclusion (`INV-W12-COFACTOR-SSOT-1`).
    #[inline]
    #[must_use]
    pub fn is_divalent_nucleotide_bridge_cation(&self) -> bool {
        match self.biological_partition() {
            Some(BiologicalCcdPartition::MonoatomicRedoxManganese) => true,
            Some(BiologicalCcdPartition::AlkalineEarthCation) => self.as_str() == "MG",
            _ => false,
        }
    }

    /// Returns `true` if this component code is any monoatomic biological metal ion (transition,
    /// redox manganese, or alkaline-earth), strictly excluding polyatomic organic/porphyrin
    /// cofactors and polynuclear clusters (`Fe-S`, `CUA`/`CUO`, `OEC`/`OEX`;
    /// `INV-W12-COFACTOR-SSOT-1`).
    #[inline]
    #[must_use]
    pub fn is_monoatomic_biological_metal(&self) -> bool {
        matches!(
            self.biological_partition(),
            Some(
                BiologicalCcdPartition::MonoatomicTransitionMetal
                    | BiologicalCcdPartition::MonoatomicRedoxManganese
                    | BiologicalCcdPartition::AlkalineEarthCation
            )
        )
    }

    /// Returns `true` if this component code is a polyatomic prosthetic or redox cofactor
    /// (`HEM`/`HEC`, `FAD`/`FMN`, `PLP`, `MGD`, `PCD`, `F43`, `TPP`, `BTN`, `B12`, `PQQ`, `H4B`,
    /// Fe-S clusters, `CUA`/`CUO`, `OEC`/`OEX`), strictly excluding monoatomic metal ions
    /// (`INV-W12-COFACTOR-SSOT-1`).
    #[inline]
    #[must_use]
    pub fn is_polyatomic_prosthetic_cofactor(&self) -> bool {
        self.classify_cofactor() == Some(CofactorClass::ProstheticMetalOrRedox)
            && !self.is_monoatomic_biological_metal()
    }

    /// Returns `true` if this component code is a non-artifact heme/porphyrin/siroheme tetrapyrrole macrocycle
    /// capable of axial (`k == 1`) or bis-axial (`k >= 2`) `{Cys, His}` ligation (`INV-3D-HOLO-COFACTOR-METAL-MASK-5`).
    #[inline]
    #[must_use]
    pub fn is_porphyrin_heme(&self) -> bool {
        self.biological_partition() == Some(BiologicalCcdPartition::PorphyrinHeme)
    }

    /// Returns `true` if this component code is a non-artifact, non-porphyrin transition/divalent
    /// metal ion or polynuclear metallocluster (`Zn2+`, `Fe-S`, `FeMo-co`, `Cu`/`CUA`/`CUO`,
    /// `Mn`/`OEC`/`OEX`, `Mg`, `Ca`, `Co`, `Mo`, `V`, `NI3`), standing in exact 1-to-1 bijection
    /// with `pvault_3d::MetalClass::from_code(code).is_some()`
    /// (`INV-3D-HOLO-COFACTOR-METAL-MASK-5`, `INV-COFACTOR-BIOLIP2-463-AND-CLASS-1`, `HA-15`).
    #[inline]
    #[must_use]
    pub fn is_non_porphyrin_metal_or_cluster(&self) -> bool {
        matches!(
            self.biological_partition(),
            Some(
                BiologicalCcdPartition::PolynuclearFeSCluster
                    | BiologicalCcdPartition::MonoatomicTransitionMetal
                    | BiologicalCcdPartition::PolynuclearCopperCluster
                    | BiologicalCcdPartition::MonoatomicRedoxManganese
                    | BiologicalCcdPartition::PolynuclearRedoxManganese
                    | BiologicalCcdPartition::AlkalineEarthCation
            )
        )
    }

    /// Returns `true` if this component code is a non-artifact coordinating metal ion, metallocluster,
    /// or metalloporphyrin rather than a non-coordinating organic substrate/nucleotide/sugar cofactor
    /// (`INV-3D-HOLO-COFACTOR-METAL-MASK-5`).
    #[inline]
    #[must_use]
    pub fn is_coordinating_metal_or_cluster(&self) -> bool {
        self.is_porphyrin_heme() || self.is_non_porphyrin_metal_or_cluster()
    }

    /// Returns `true` if this component code is an obligate covalent N-/O-glycan core/linker
    /// monosaccharide (`XYP` from [`COVALENT_GLYCAN_CCD_CODES`], plus the three `BioLiP2`-listed
    /// core anchors `NAG`, `NDG`, `NGA`; `INV-W1B-CCD-ORTHOGONALITY-4`).
    #[inline]
    #[must_use]
    pub fn is_obligate_covalent_glycan(&self) -> bool {
        COVALENT_GLYCAN_CCD_CODES.binary_search(self).is_ok()
            || matches!(self.as_str(), "NAG" | "NDG" | "NGA")
    }

    /// Returns `true` if this component code is a dual-role monosaccharide
    /// ([`POTENTIAL_GLYCAN_SUGAR_CCD_CODES`] $\subset$ [`ENDOGENOUS_SUBSTRATE_CCD_CODES`]:
    /// `BGC`, `BMA`, `FUC`, `GAL`, `GLA`, `GLC`, `MAN`, `SIA`) that can occur either as a genuine
    /// free enzyme/lectin substrate or as a distal branch of a covalent N-/O-glycan
    /// (`INV-W1B-CCD-ORTHOGONALITY-4`).
    #[inline]
    #[must_use]
    pub fn is_potential_glycan_sugar(&self) -> bool {
        POTENTIAL_GLYCAN_SUGAR_CCD_CODES.binary_search(self).is_ok()
    }

    /// Returns `true` if this component code is any of the 12 canonical covalent post-translational
    /// N-/O-glycan monosaccharides (conservative union of [`Self::is_obligate_covalent_glycan`] and
    /// [`Self::is_potential_glycan_sugar`]: `BGC`, `BMA`, `FUC`, `GAL`, `GLA`, `GLC`, `MAN`,
    /// `NAG`, `NDG`, `NGA`, `SIA`, `XYP`), used by bare-code callers lacking `PV3DCOF2` 3D
    /// chemistry (`INV-D2-PDB-HOLO-COORDINATION-4`, `INV-W1B-CCD-ORTHOGONALITY-4`).
    #[inline]
    #[must_use]
    pub fn is_covalent_glycan_monosaccharide(&self) -> bool {
        self.is_obligate_covalent_glycan() || self.is_potential_glycan_sugar()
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

/// 8-byte aligned per-`(chain, ccd_code)` heavy-atom donor chemistry descriptor stored 1-to-1
/// alongside `chain_cofactor_ids` inside `.p3d` Section 4 `PV3DCOF2` (`INV-COF2-CHEM-SHELL-5`).
#[repr(C, align(8))]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RawLigandChemistryDesc {
    /// Saturating count (`0..=255`) of distinct protein heavy donor atoms (`N`, `O`, `S`: modeled
    /// backbone `N`, modeled-only backbone `O`, and coordinating sidechain `N/O/S`) on this chain
    /// within the coordination/contact shell (`<= 2.8 Å` for non-porphyrin metals & Fe-S clusters;
    /// `<= 4.0 Å` for porphyrins & organic ligands) of the winning ligand instance.
    pub donor_atom_count: u8,
    /// Saturating count (`0..=255`) of unique `CYS` residues contributing `>= 1` coordinating
    /// sidechain donor atom (`SG`) within the shell.
    pub cys_donors: u8,
    /// Saturating count (`0..=255`) of unique `HIS`/`ASP`/`GLU` residues contributing `>= 1`
    /// coordinating sidechain donor atom (`ND1`/`NE2`/`OD1`/`OD2`/`OE1`/`OE2`) within the shell.
    pub his_asp_glu_donors: u8,
    /// Minimum modeled protein heavy-atom to ligand heavy-atom distance quantized in tenths of an
    /// Angstrom (`0..=254` = `0.0..=25.4 Å`; `LIGAND_MIN_DIST_UNKNOWN = 255` when unavailable).
    pub min_dist_tenth_a: u8,
    /// Bitmask of `LIGAND_FLAG_*` flags (`(flags & !LIGAND_FLAGS_KNOWN_MASK) == 0`).
    pub flags: u16,
    /// Reserved zero padding (`0`).
    pub reserved: u16,
}

const _: () = assert!(core::mem::size_of::<RawLigandChemistryDesc>() == 8);
const _: () = assert!(core::mem::align_of::<RawLigandChemistryDesc>() == 8);
const _: () = assert!(core::mem::offset_of!(RawLigandChemistryDesc, donor_atom_count) == 0);
const _: () = assert!(core::mem::offset_of!(RawLigandChemistryDesc, cys_donors) == 1);
const _: () = assert!(core::mem::offset_of!(RawLigandChemistryDesc, his_asp_glu_donors) == 2);
const _: () = assert!(core::mem::offset_of!(RawLigandChemistryDesc, min_dist_tenth_a) == 3);
const _: () = assert!(core::mem::offset_of!(RawLigandChemistryDesc, flags) == 4);
const _: () = assert!(core::mem::offset_of!(RawLigandChemistryDesc, reserved) == 6);

impl Default for RawLigandChemistryDesc {
    #[inline]
    fn default() -> Self {
        Self::UNKNOWN
    }
}

impl RawLigandChemistryDesc {
    /// Sentinel descriptor for synthetic legacy fixtures without 3D heavy-atom donor coordinates.
    pub const UNKNOWN: Self = Self {
        donor_atom_count: 0,
        cys_donors: 0,
        his_asp_glu_donors: 0,
        min_dist_tenth_a: LIGAND_MIN_DIST_UNKNOWN,
        flags: 0,
        reserved: 0,
    };

    #[inline]
    #[must_use]
    pub const fn is_interchain_bridge(self) -> bool {
        (self.flags & LIGAND_FLAG_INTERCHAIN_BRIDGE) != 0
    }

    #[inline]
    #[must_use]
    pub const fn has_backbone_donor(self) -> bool {
        (self.flags & LIGAND_FLAG_HAS_BACKBONE_DONOR) != 0
    }

    #[inline]
    #[must_use]
    pub const fn is_coord_valence_verified(self) -> bool {
        (self.flags & LIGAND_FLAG_COORD_VALENCE_VERIFIED) != 0
    }

    #[inline]
    #[must_use]
    pub const fn is_covalent_link(self) -> bool {
        (self.flags & LIGAND_FLAG_COVALENT_LINK) != 0
    }

    /// Closed qualifying biological-metal predicate `Q(i)` (`INV-COF2-PERMUTATION-INVARIANCE-4`):
    /// `is_coord_valence_verified() || (donor_atom_count >= 2 && !is_interchain_bridge())`.
    #[inline]
    #[must_use]
    pub const fn is_qualifying_biological_metal(self) -> bool {
        self.is_coord_valence_verified()
            || (self.donor_atom_count >= 2 && !self.is_interchain_bridge())
    }

    /// Decodes `min_dist_tenth_a` into Angstroms (`None` when `LIGAND_MIN_DIST_UNKNOWN = 255`).
    #[inline]
    #[must_use]
    pub fn min_dist_angstroms(self) -> Option<f32> {
        if self.min_dist_tenth_a == LIGAND_MIN_DIST_UNKNOWN {
            None
        } else {
            Some(f32::from(self.min_dist_tenth_a) * 0.1)
        }
    }

    /// Validates persisted on-disk invariants (`reserved == 0` and no unknown flag bits).
    #[inline]
    #[must_use]
    pub const fn is_valid(self) -> bool {
        self.reserved == 0 && (self.flags & !LIGAND_FLAGS_KNOWN_MASK) == 0
    }

    /// Returns a sanitized copy with `reserved = 0` and unknown flag bits cleared.
    #[inline]
    #[must_use]
    pub const fn sanitized(self) -> Self {
        Self {
            flags: self.flags & LIGAND_FLAGS_KNOWN_MASK,
            reserved: 0,
            ..self
        }
    }
}

/// Zero-copy borrowed per-ligand contact & donor chemistry entry yielded from `.p3d` Section 4
/// `PV3DCOF2` (`INV-COF2-ALIGN-1`, `INV-COF2-COORD-FRAME-3`, `INV-COF2-DIRECT-METAL-1`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct LigandContactEntry<'a> {
    pub code: CofactorCode,
    pub chemistry: RawLigandChemistryDesc,
    /// Strictly ascending, deduplicated 0-based `ModelAtomIdx0` residue positions (`<= 4.5 Å`).
    pub contact_positions: &'a [u16],
    /// Strictly ascending, deduplicated 0-based `ModelAtomIdx0` residue positions directly
    /// coordinating a ligand `MetalCenter` atom (`<= 2.70 Å` porphyrin/metal-organic, `<= 2.80 Å`
    /// non-porphyrin metal/Fe-S, plus `<= 2.00 Å` covalent `HEC` thioether Cys `SG`), guaranteed
    /// to be a subset of `contact_positions` (`INV-COF2-DIRECT-METAL-1`).
    pub direct_metal_contact_positions: &'a [u16],
}

/// Owned per-ligand contact & donor chemistry record shared across `pvault-3d`, `pvault-storage`,
/// and `pvault-ingest` (`ParsedStructureChain`, `P3dChainCommon`, `ResolvedP3dChain`, `merge-3d`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct P3dLigandContactInput {
    pub code: CofactorCode,
    pub chemistry: RawLigandChemistryDesc,
    /// 0-based `ModelAtomIdx0` residue positions (`<= 4.5 Å` of this ligand on this chain).
    pub contact_positions: Vec<u16>,
    /// 0-based `ModelAtomIdx0` residue positions directly coordinating this ligand's metal center
    /// (or covalent `HEC` thioether Cys `SG`), strictly a subset of `contact_positions`.
    pub direct_metal_contact_positions: Vec<u16>,
}

impl P3dLigandContactInput {
    /// Materializes an owned [`P3dLigandContactInput`] from a zero-copy [`LigandContactEntry`].
    #[inline]
    #[must_use]
    pub fn from_entry(entry: LigandContactEntry<'_>) -> Self {
        Self {
            code: entry.code,
            chemistry: entry.chemistry,
            contact_positions: entry.contact_positions.to_vec(),
            direct_metal_contact_positions: entry.direct_metal_contact_positions.to_vec(),
        }
    }

    /// Deterministic chemical-class rank key (`INV-COF2-PERMUTATION-INVARIANCE-4`) used to
    /// collapse duplicate `CofactorCode` entries deterministically.
    #[inline]
    #[must_use]
    pub fn collapse_rank_key(&self) -> LigandSiteRankKey {
        LigandSiteRankKey::for_entry(self.code, self.chemistry, self.contact_positions.len(), 0)
    }
}

/// Closed chemical-class-dispatched total-order rank key for multi-instance ligand site election
/// and per-residue `cof:<CCD>` tie-breaking (`INV-COF2-PERMUTATION-INVARIANCE-4`, `NEW-01`).
///
/// Variants are declared in strictly ascending priority order so derived [`Ord`] enforces
/// `ExogenousLigand < BiologicalOrganicOrPorphyrin < MetalOrCluster` unconditionally (higher key
/// strictly wins): catalytic prosthetic metals (`ZN`, `FES`) outrank biological organic/porphyrin
/// cofactors (`HEM`, `FAD`, `NAD`), which outrank exogenous synthetic ligands/inhibitors (`B22`,
/// `PIN`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum LigandSiteRankKey {
    /// Exogenous small-molecule ligands, synthetic inhibitors, and drug leads (`<= 4.0 Å` pocket
    /// shell): buried intra-chain pockets outrank peripheral inter-chain crystal contacts.
    ExogenousLigand {
        intra_chain: bool,
        contact_count: u16,
        donor_atom_count: u8,
        rev_min_dist: core::cmp::Reverse<u8>,
        rev_instance_key: core::cmp::Reverse<u64>,
    },
    /// Biological porphyrins (`HEM`/`HEC`), flavins/nucleotides/organic cofactors, and endogenous
    /// catalytic substrates (`CcdChemicalRole::BiologicalCofactor`, `<= 4.0 Å` pocket shell):
    /// strictly outranks exogenous ligands and ranks buried intra-chain pockets ahead of
    /// peripheral inter-chain contacts.
    BiologicalOrganicOrPorphyrin {
        intra_chain: bool,
        contact_count: u16,
        donor_atom_count: u8,
        rev_min_dist: core::cmp::Reverse<u8>,
        rev_instance_key: core::cmp::Reverse<u64>,
    },
    /// Non-porphyrin metal & Fe-S cluster (`<= 2.8 Å` coordination shell): highest biological
    /// precedence tier with 3-tier valence partition (`coord_valence_verified` -> qualifying `Q(i)`
    /// -> unverified surface/bridge).
    MetalOrCluster {
        coord_valence_verified: bool,
        qualifying_metal: bool,
        primary_sidechain_donors: u8,
        donor_atom_count: u8,
        intra_chain: bool,
        contact_count: u16,
        rev_min_dist: core::cmp::Reverse<u8>,
        rev_instance_key: core::cmp::Reverse<u64>,
    },
}

impl LigandSiteRankKey {
    /// Builds the canonical chemical-class election key for `(code, chemistry, contact_count, instance_key)`.
    #[inline]
    #[must_use]
    pub fn for_entry(
        code: CofactorCode,
        chemistry: RawLigandChemistryDesc,
        contact_count: usize,
        instance_key: u64,
    ) -> Self {
        let count_u16 = u16::try_from(contact_count).unwrap_or(u16::MAX);
        if code.is_non_porphyrin_metal_or_cluster() {
            Self::MetalOrCluster {
                coord_valence_verified: chemistry.is_coord_valence_verified(),
                qualifying_metal: chemistry.is_qualifying_biological_metal(),
                primary_sidechain_donors: chemistry
                    .cys_donors
                    .saturating_add(chemistry.his_asp_glu_donors),
                donor_atom_count: chemistry.donor_atom_count,
                intra_chain: !chemistry.is_interchain_bridge(),
                contact_count: count_u16,
                rev_min_dist: core::cmp::Reverse(chemistry.min_dist_tenth_a),
                rev_instance_key: core::cmp::Reverse(instance_key),
            }
        } else if code.chemical_role() == CcdChemicalRole::BiologicalCofactor {
            Self::BiologicalOrganicOrPorphyrin {
                intra_chain: !chemistry.is_interchain_bridge(),
                contact_count: count_u16,
                donor_atom_count: chemistry.donor_atom_count,
                rev_min_dist: core::cmp::Reverse(chemistry.min_dist_tenth_a),
                rev_instance_key: core::cmp::Reverse(instance_key),
            }
        } else {
            Self::ExogenousLigand {
                intra_chain: !chemistry.is_interchain_bridge(),
                contact_count: count_u16,
                donor_atom_count: chemistry.donor_atom_count,
                rev_min_dist: core::cmp::Reverse(chemistry.min_dist_tenth_a),
                rev_instance_key: core::cmp::Reverse(instance_key),
            }
        }
    }
}

/// 64-byte cache-line-aligned header at `cofactor_arena_offset` inside `.p3d` v7 Section 4
/// (`ChainMetadataArena`, `PV3DCOF2`, `INV-COF2-ALIGN-1`, `INV-COF2-DIRECT-METAL-1`).
///
/// Followed immediately by 11 strictly 64-byte-aligned contiguous arrays with zero-filled
/// inter-array and tail alignment padding (`expected_cofactor_sub_arena_layout`):
/// 1. `cofactor_codes: [CofactorCode; num_cofactors]` (`8 B/elem`, strictly ascending)
/// 2. `ligand_chemistry_descs: [RawLigandChemistryDesc; total_chain_cofactors]` (`8 B/elem`)
/// 3. `cofactor_bitmap_offsets: [u32; num_cofactors + 1]` (`4 B/elem`)
/// 4. `contact_chain_ids: [u32; num_contact_chains]` (`4 B/elem`, strictly ascending `P3dChainId`s)
/// 5. `chain_cofactor_offsets: [u32; num_contact_chains + 1]` (`4 B/elem`, strictly increasing)
/// 6. `ligand_pos_offsets: [u32; total_chain_cofactors + 1]` (`4 B/elem`, monotonic)
/// 7. `chain_cofactor_ids: [u16; total_chain_cofactors]` (`2 B/elem`, strictly ascending per chain)
/// 8. `ligand_contact_positions: [u16; total_contact_positions]` (`2 B/elem`, 0-based `ModelAtomIdx0`, strictly ascending per ligand)
/// 9. `direct_metal_pos_offsets: [u32; total_chain_cofactors + 1]` (`4 B/elem`, monotonic)
/// 10. `direct_metal_contact_positions: [u16; total_direct_metal_positions]` (`2 B/elem`, 0-based `ModelAtomIdx0`, strictly ascending per ligand, guaranteed subset of `ligand_contact_positions`)
/// 11. `cofactor_bitmap_arena: [u8; bitmap_arena_byte_len]` (`1 B/elem`, serialized `RoaringBitmap`s)
#[repr(C, align(64))]
#[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RawCofactorSubArenaHeader {
    pub magic: [u8; 8],
    pub num_cofactors: u32,
    pub num_contact_chains: u32,
    pub total_chain_cofactors: u32,
    pub total_contact_positions: u32,
    pub bitmap_arena_byte_len: u32,
    pub flags: u32,
    pub padded_byte_len: u64,
    pub total_direct_metal_positions: u32,
    pub reserved_u32: u32,
    pub reserved: [u64; 2],
}

const _: () = assert!(core::mem::size_of::<CofactorCode>() == 8);
const _: () = assert!(core::mem::align_of::<CofactorCode>() == 8);
const _: () = assert!(core::mem::size_of::<RawCofactorSubArenaHeader>() == 64);
const _: () = assert!(core::mem::align_of::<RawCofactorSubArenaHeader>() == 64);
const _: () = assert!(core::mem::offset_of!(RawCofactorSubArenaHeader, num_cofactors) == 8);
const _: () = assert!(core::mem::offset_of!(RawCofactorSubArenaHeader, num_contact_chains) == 12);
const _: () =
    assert!(core::mem::offset_of!(RawCofactorSubArenaHeader, total_chain_cofactors) == 16);
const _: () =
    assert!(core::mem::offset_of!(RawCofactorSubArenaHeader, total_contact_positions) == 20);
const _: () =
    assert!(core::mem::offset_of!(RawCofactorSubArenaHeader, bitmap_arena_byte_len) == 24);
const _: () = assert!(core::mem::offset_of!(RawCofactorSubArenaHeader, flags) == 28);
const _: () = assert!(core::mem::offset_of!(RawCofactorSubArenaHeader, padded_byte_len) == 32);
const _: () =
    assert!(core::mem::offset_of!(RawCofactorSubArenaHeader, total_direct_metal_positions) == 40);
const _: () = assert!(core::mem::offset_of!(RawCofactorSubArenaHeader, reserved_u32) == 44);
const _: () = assert!(core::mem::offset_of!(RawCofactorSubArenaHeader, reserved) == 48);

/// Exact 64-byte-aligned `(start, end)` byte extents for all 11 contiguous arrays inside `PV3DCOF2`
/// (`INV-COF2-ALIGN-1`, `INV-COF2-DIRECT-METAL-1`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CofactorSubArenaLayout {
    pub codes: (usize, usize),
    pub chemistry_descs: (usize, usize),
    pub bitmap_offsets: (usize, usize),
    pub contact_chain_ids: (usize, usize),
    pub chain_cofactor_offsets: (usize, usize),
    pub ligand_pos_offsets: (usize, usize),
    pub chain_cofactor_ids: (usize, usize),
    pub ligand_contact_positions: (usize, usize),
    pub direct_metal_pos_offsets: (usize, usize),
    pub direct_metal_contact_positions: (usize, usize),
    pub bitmap_arena: (usize, usize),
    pub padded_byte_len: usize,
}

use crate::wire::align_up_64_checked;

#[inline]
const fn next_aligned64_extent(
    prev_end: usize,
    count: usize,
    elem_size: usize,
) -> Option<(usize, usize)> {
    let Some(start) = align_up_64_checked(prev_end) else {
        return None;
    };
    let Some(bytes) = count.checked_mul(elem_size) else {
        return None;
    };
    let Some(end) = start.checked_add(bytes) else {
        return None;
    };
    Some((start, end))
}

/// Computes exact 64-byte-aligned array extents for a `PV3DCOF2` sub-arena (`None` on overflow).
#[inline]
#[must_use]
pub const fn expected_cofactor_sub_arena_layout(
    hdr: &RawCofactorSubArenaHeader,
) -> Option<CofactorSubArenaLayout> {
    let num_cof = hdr.num_cofactors as usize;
    let num_chains = hdr.num_contact_chains as usize;
    let total_ligs = hdr.total_chain_cofactors as usize;
    let total_pos = hdr.total_contact_positions as usize;
    let total_direct = hdr.total_direct_metal_positions as usize;
    let bm_len = hdr.bitmap_arena_byte_len as usize;

    let Some(num_cof_p1) = num_cof.checked_add(1) else {
        return None;
    };
    let Some(num_chains_p1) = num_chains.checked_add(1) else {
        return None;
    };
    let Some(total_ligs_p1) = total_ligs.checked_add(1) else {
        return None;
    };

    let Some(codes) = next_aligned64_extent(
        core::mem::size_of::<RawCofactorSubArenaHeader>(),
        num_cof,
        core::mem::size_of::<CofactorCode>(),
    ) else {
        return None;
    };
    let Some(chemistry_descs) = next_aligned64_extent(
        codes.1,
        total_ligs,
        core::mem::size_of::<RawLigandChemistryDesc>(),
    ) else {
        return None;
    };
    let Some(bitmap_offsets) =
        next_aligned64_extent(chemistry_descs.1, num_cof_p1, core::mem::size_of::<u32>())
    else {
        return None;
    };
    let Some(contact_chain_ids) =
        next_aligned64_extent(bitmap_offsets.1, num_chains, core::mem::size_of::<u32>())
    else {
        return None;
    };
    let Some(chain_cofactor_offsets) = next_aligned64_extent(
        contact_chain_ids.1,
        num_chains_p1,
        core::mem::size_of::<u32>(),
    ) else {
        return None;
    };
    let Some(ligand_pos_offsets) = next_aligned64_extent(
        chain_cofactor_offsets.1,
        total_ligs_p1,
        core::mem::size_of::<u32>(),
    ) else {
        return None;
    };
    let Some(chain_cofactor_ids) = next_aligned64_extent(
        ligand_pos_offsets.1,
        total_ligs,
        core::mem::size_of::<u16>(),
    ) else {
        return None;
    };
    let Some(ligand_contact_positions) =
        next_aligned64_extent(chain_cofactor_ids.1, total_pos, core::mem::size_of::<u16>())
    else {
        return None;
    };
    let Some(direct_metal_pos_offsets) = next_aligned64_extent(
        ligand_contact_positions.1,
        total_ligs_p1,
        core::mem::size_of::<u32>(),
    ) else {
        return None;
    };
    let Some(direct_metal_contact_positions) = next_aligned64_extent(
        direct_metal_pos_offsets.1,
        total_direct,
        core::mem::size_of::<u16>(),
    ) else {
        return None;
    };
    let Some(bitmap_arena) = next_aligned64_extent(direct_metal_contact_positions.1, bm_len, 1)
    else {
        return None;
    };
    let Some(padded_byte_len) = align_up_64_checked(bitmap_arena.1) else {
        return None;
    };
    Some(CofactorSubArenaLayout {
        codes,
        chemistry_descs,
        bitmap_offsets,
        contact_chain_ids,
        chain_cofactor_offsets,
        ligand_pos_offsets,
        chain_cofactor_ids,
        ligand_contact_positions,
        direct_metal_pos_offsets,
        direct_metal_contact_positions,
        bitmap_arena,
        padded_byte_len,
    })
}

/// 64-byte cache-line-aligned header at `gap_arena_offset` inside `.p3d` v7 Section 4
/// (`ChainMetadataArena`, `PV3DGAP1`, `INV-PDB-DBREF-SPAN-START-AND-GAP-DOMAIN-4`, `INV-P3D-SOA-U64-OFFSETS`).
///
/// Followed immediately by 3 strictly 64-byte-aligned CSR arrays with zero-filled inter-array
/// and tail alignment padding (`expected_polymer_gap_sub_arena_layout`):
/// 1. `gap_chain_ids: [u32; num_gapped_chains]` (strictly ascending `P3dChainId`s)
/// 2. `gap_run_offsets: [u32; num_gapped_chains + 1]` (monotonic CSR offsets into `gap_runs`)
/// 3. `gap_runs: [PolymerGapRun; total_gap_runs]` (per-chain strictly ascending `atom_idx >= 1`)
#[repr(C, align(64))]
#[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RawPolymerGapSubArenaHeader {
    pub magic: [u8; 8],
    pub num_gapped_chains: u32,
    pub total_gap_runs: u32,
    pub flags: u32,
    pub reserved_u32: u32,
    pub padded_byte_len: u64,
    pub reserved: [u64; 4],
}

const _: () = assert!(core::mem::size_of::<RawPolymerGapSubArenaHeader>() == 64);
const _: () = assert!(core::mem::align_of::<RawPolymerGapSubArenaHeader>() == 64);
const _: () = assert!(core::mem::offset_of!(RawPolymerGapSubArenaHeader, num_gapped_chains) == 8);
const _: () = assert!(core::mem::offset_of!(RawPolymerGapSubArenaHeader, total_gap_runs) == 12);
const _: () = assert!(core::mem::offset_of!(RawPolymerGapSubArenaHeader, flags) == 16);
const _: () = assert!(core::mem::offset_of!(RawPolymerGapSubArenaHeader, reserved_u32) == 20);
const _: () = assert!(core::mem::offset_of!(RawPolymerGapSubArenaHeader, padded_byte_len) == 24);
const _: () = assert!(core::mem::offset_of!(RawPolymerGapSubArenaHeader, reserved) == 32);

/// Exact 64-byte-aligned `(start, end)` byte extents for all 3 contiguous arrays inside `PV3DGAP1`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct PolymerGapSubArenaLayout {
    pub chain_ids: (usize, usize),
    pub run_offsets: (usize, usize),
    pub gap_runs: (usize, usize),
    pub padded_byte_len: usize,
}

/// Computes exact 64-byte-aligned array extents for a `PV3DGAP1` sub-arena (`None` on overflow).
#[inline]
#[must_use]
pub const fn expected_polymer_gap_sub_arena_layout(
    hdr: &RawPolymerGapSubArenaHeader,
) -> Option<PolymerGapSubArenaLayout> {
    let num_gapped = hdr.num_gapped_chains as usize;
    let total_runs = hdr.total_gap_runs as usize;
    let Some(num_gapped_p1) = num_gapped.checked_add(1) else {
        return None;
    };
    let Some(chain_ids) = next_aligned64_extent(
        core::mem::size_of::<RawPolymerGapSubArenaHeader>(),
        num_gapped,
        core::mem::size_of::<u32>(),
    ) else {
        return None;
    };
    let Some(run_offsets) =
        next_aligned64_extent(chain_ids.1, num_gapped_p1, core::mem::size_of::<u32>())
    else {
        return None;
    };
    let Some(gap_runs) = next_aligned64_extent(
        run_offsets.1,
        total_runs,
        core::mem::size_of::<PolymerGapRun>(),
    ) else {
        return None;
    };
    let Some(padded_byte_len) = align_up_64_checked(gap_runs.1) else {
        return None;
    };
    Some(PolymerGapSubArenaLayout {
        chain_ids,
        run_offsets,
        gap_runs,
        padded_byte_len,
    })
}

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

    /// Returns `true` iff this rigid $SE(3)$ operator is the identity transform within `1e-6`
    /// componentwise (`|R - I| <= 1e-6` and `|t| <= 1e-6 Å`), failing closed (`false`) on non-finite
    /// entries. Covers both raw `BIOMT` identity records and composed $R_{\text{self}}^T R_{\text{partner}}$
    /// relative transforms while remaining $10^4\times$ tighter than atomic coordinate resolution.
    #[inline]
    #[must_use]
    pub fn is_exact_identity(&self) -> bool {
        const IDENTITY_ROT: [f32; 9] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        const IDENTITY_TOL: f32 = 1e-6;
        self.rot_3x3
            .iter()
            .zip(IDENTITY_ROT)
            .all(|(&a, b)| (a - b).abs() <= IDENTITY_TOL)
            && self.trans.iter().all(|&t| t.abs() <= IDENTITY_TOL)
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

/// 128-byte (`2 CPU cache lines`) header at the start of `.p3d` v7 Section 4 (`ChainMetadataArena`,
/// `PV3DSOA4`, `INV-P3D-SOA-U64-OFFSETS`).
///
/// Promotes all base-column and optional sub-arena offsets (`PV3DCOF2`, `PV3DGAP1`, `PV3DASM2`,
/// `PV3DREF1`, `PV3DSSB1`) to 64-bit `u64` byte offsets with 4 reserved `u64` headroom slots
/// (`+64 B` fixed per `.p3d` file, `0 B/chain`, `0 B/residue`).
///
/// Followed immediately at `u8_cols_offset == 128` by 10 strictly 64-byte-aligned base columns
/// (`6` contiguous `u8` columns + `resolution_hundredths: [u16]` + `conf_counts: [u16]` +
/// `release_date_days: [u16]` + mandatory `license_kind: [u8]`) ending at
/// `expected_soa_structure3d_byte_len(num_chains)`, followed by optional 64-byte-aligned
/// sub-arenas (`PV3DCOF2`, `PV3DGAP1`, `PV3DASM2`, `PV3DREF1`, `PV3DSSB1`) and `RawP3dColumnStats`.
#[repr(C, align(64))]
#[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RawSoaStructure3dHeader {
    pub magic: [u8; 8],
    pub num_chains: u64,
    pub u8_cols_offset: u64,
    pub resolution_offset: u64,
    pub conf_count_offset: u64,
    pub release_date_offset: u64,
    pub license_col_offset: u64,
    pub cofactor_arena_offset: u64,
    pub gap_arena_offset: u64,
    pub assembly_arena_offset: u64,
    pub ref_arena_offset: u64,
    pub disulfide_arena_offset: u64,
    pub reserved: [u64; 4],
}

const _: () = assert!(core::mem::size_of::<RawSoaStructure3dHeader>() == 128);
const _: () = assert!(core::mem::align_of::<RawSoaStructure3dHeader>() == 64);
const _: () = assert!(core::mem::offset_of!(RawSoaStructure3dHeader, magic) == 0);
const _: () = assert!(core::mem::offset_of!(RawSoaStructure3dHeader, num_chains) == 8);
const _: () = assert!(core::mem::offset_of!(RawSoaStructure3dHeader, u8_cols_offset) == 16);
const _: () = assert!(core::mem::offset_of!(RawSoaStructure3dHeader, resolution_offset) == 24);
const _: () = assert!(core::mem::offset_of!(RawSoaStructure3dHeader, conf_count_offset) == 32);
const _: () = assert!(core::mem::offset_of!(RawSoaStructure3dHeader, release_date_offset) == 40);
const _: () = assert!(core::mem::offset_of!(RawSoaStructure3dHeader, license_col_offset) == 48);
const _: () = assert!(core::mem::offset_of!(RawSoaStructure3dHeader, cofactor_arena_offset) == 56);
const _: () = assert!(core::mem::offset_of!(RawSoaStructure3dHeader, gap_arena_offset) == 64);
const _: () = assert!(core::mem::offset_of!(RawSoaStructure3dHeader, assembly_arena_offset) == 72);
const _: () = assert!(core::mem::offset_of!(RawSoaStructure3dHeader, ref_arena_offset) == 80);
const _: () = assert!(core::mem::offset_of!(RawSoaStructure3dHeader, disulfide_arena_offset) == 88);
const _: () = assert!(core::mem::offset_of!(RawSoaStructure3dHeader, reserved) == 96);

/// Checked `u64` Section 4 base column offsets computed from `num_chains` (`INV-P3D-SOA-U64-OFFSETS`),
/// supporting `> u32::MAX` (`> 4 GiB`) Section 4 footprints without allocating RAM.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct SoaStructure3dBaseOffsetsU64 {
    pub u8_cols_offset: u64,
    pub u8_col_stride: u64,
    pub u16_col_stride: u64,
    pub resolution_offset: u64,
    pub conf_count_offset: u64,
    pub release_date_offset: u64,
    pub license_col_offset: u64,
    pub base_soa_end: u64,
}

#[inline]
#[must_use]
pub const fn align_up_64_u64(val: u64) -> Option<u64> {
    match val.checked_add(63) {
        Some(v) => Some(v & !63),
        None => None,
    }
}

/// Computes exact checked `u64` Section 4 base column offsets and total base length for `num_chains`.
#[inline]
#[must_use]
pub const fn expected_soa_base_offsets_u64(
    num_chains: u64,
) -> Option<SoaStructure3dBaseOffsetsU64> {
    let hdr_size = core::mem::size_of::<RawSoaStructure3dHeader>() as u64;
    let Some(u8_col_stride) = align_up_64_u64(num_chains) else {
        return None;
    };
    let Some(u16_raw) = num_chains.checked_mul(2) else {
        return None;
    };
    let Some(u16_col_stride) = align_up_64_u64(u16_raw) else {
        return None;
    };
    let Some(base_u8_total) =
        u8_col_stride.checked_mul(Structure3dColumnId::BASE_U8_COL_COUNT as u64)
    else {
        return None;
    };
    let Some(resolution_offset) = hdr_size.checked_add(base_u8_total) else {
        return None;
    };
    let Some(conf_count_offset) = resolution_offset.checked_add(u16_col_stride) else {
        return None;
    };
    let Some(release_date_offset) = conf_count_offset.checked_add(u16_col_stride) else {
        return None;
    };
    let Some(license_col_offset) = release_date_offset.checked_add(u16_col_stride) else {
        return None;
    };
    let Some(base_soa_end) = license_col_offset.checked_add(u8_col_stride) else {
        return None;
    };
    Some(SoaStructure3dBaseOffsetsU64 {
        u8_cols_offset: hdr_size,
        u8_col_stride,
        u16_col_stride,
        resolution_offset,
        conf_count_offset,
        release_date_offset,
        license_col_offset,
        base_soa_end,
    })
}

/// Computes the exact `.p3d` v7 (`PV3DSOA4`) base byte length of Section 4 in checked `u64`.
#[inline]
#[must_use]
pub const fn expected_soa_structure3d_byte_len_u64(num_chains: u64) -> Option<u64> {
    match expected_soa_base_offsets_u64(num_chains) {
        Some(o) => Some(o.base_soa_end),
        None => None,
    }
}

impl RawSoaStructure3dHeader {
    /// Returns the checked `u64` byte offset for any of the 7 `u8` columns in Section 4.
    #[inline]
    #[must_use]
    pub const fn u8_col_offset(&self, col: Structure3dColumnId) -> Option<u64> {
        if matches!(col, Structure3dColumnId::LicenseKind) {
            Some(self.license_col_offset)
        } else {
            let Some(stride) = align_up_64_u64(self.num_chains) else {
                return None;
            };
            let Some(delta) = stride.checked_mul(col.as_usize() as u64) else {
                return None;
            };
            self.u8_cols_offset.checked_add(delta)
        }
    }

    /// Constructs a canonical `PV3DSOA4` header with checked `u64` column and optional sub-arena
    /// byte offsets (`None` on `u64` overflow or non-64B-aligned sub-arena byte length).
    #[inline]
    #[must_use]
    pub const fn build_checked(
        num_chains: u64,
        cof_len: u64,
        gap_len: u64,
        asm_len: u64,
        ref_len: u64,
        disulfide_len: u64,
    ) -> Option<(Self, u64)> {
        if !cof_len.is_multiple_of(64)
            || !gap_len.is_multiple_of(64)
            || !asm_len.is_multiple_of(64)
            || !ref_len.is_multiple_of(64)
            || !disulfide_len.is_multiple_of(64)
        {
            return None;
        }
        let Some(base) = expected_soa_base_offsets_u64(num_chains) else {
            return None;
        };
        let mut cursor = base.base_soa_end;
        let cofactor_arena_offset = if cof_len > 0 { cursor } else { 0 };
        let Some(c1) = cursor.checked_add(cof_len) else {
            return None;
        };
        cursor = c1;
        let gap_arena_offset = if gap_len > 0 { cursor } else { 0 };
        let Some(c2) = cursor.checked_add(gap_len) else {
            return None;
        };
        cursor = c2;
        let assembly_arena_offset = if asm_len > 0 { cursor } else { 0 };
        let Some(c3) = cursor.checked_add(asm_len) else {
            return None;
        };
        cursor = c3;
        let ref_arena_offset = if ref_len > 0 { cursor } else { 0 };
        let Some(c4) = cursor.checked_add(ref_len) else {
            return None;
        };
        cursor = c4;
        let disulfide_arena_offset = if disulfide_len > 0 { cursor } else { 0 };
        let Some(total_len) = cursor.checked_add(disulfide_len) else {
            return None;
        };
        Some((
            Self {
                magic: PV3D_SOA_MAGIC,
                num_chains,
                u8_cols_offset: base.u8_cols_offset,
                resolution_offset: base.resolution_offset,
                conf_count_offset: base.conf_count_offset,
                release_date_offset: base.release_date_offset,
                license_col_offset: base.license_col_offset,
                cofactor_arena_offset,
                gap_arena_offset,
                assembly_arena_offset,
                ref_arena_offset,
                disulfide_arena_offset,
                reserved: [0; 4],
            },
            total_len,
        ))
    }
}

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

/// Sentinel byte stored in Section 2 `RawConformationEntry::mean_quality_q` and Section 4
/// `MeanPlddt` / `MinPlddt` columns for coordinate-only predicted inputs lacking `pLDDT` scores
/// (`INV-P3D-PER-RESIDUE-CONFIDENCE`).
pub const UNANNOTATED_PLDDT_SENTINEL: u8 = 255;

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

/// Returns `true` iff `tail_len` is a valid `.p3d` v7 Section 4 trailing stats byte length
/// (`0` or current `6,208 B` `RawP3dColumnStats`).
#[inline]
#[must_use]
pub const fn is_valid_soa_section4_tail_len(tail_len: usize) -> bool {
    tail_len == 0 || tail_len == core::mem::size_of::<RawP3dColumnStats>()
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

/// Computes the exact `.p3d` v7 (`PV3DSOA4`) base byte length of Section 4
/// (`RawSoaStructure3dHeader` `128 B` + `7 * pad64([u8; num_chains])` + `3 * pad64([u16; num_chains])`,
/// including `release_date_days: [u16; num_chains]`).
#[inline]
#[must_use]
pub const fn expected_soa_structure3d_byte_len(num_chains: usize) -> usize {
    let u8_col_bytes = aligned_p3d_u8_col_byte_len(num_chains);
    let u16_col_bytes = aligned_p3d_u16_col_byte_len(num_chains);
    core::mem::size_of::<RawSoaStructure3dHeader>()
        + (Structure3dColumnId::COUNT * u8_col_bytes)
        + (3 * u16_col_bytes)
}

const _: () = assert!(expected_soa_structure3d_byte_len(0) == 128);
const _: () = assert!(expected_soa_structure3d_byte_len(1).is_multiple_of(64));
const _: () = assert!(expected_soa_structure3d_byte_len(1) == 128 + 7 * 64 + 3 * 64);
const _: () = assert!(expected_soa_structure3d_byte_len(33).is_multiple_of(64));
const _: () = assert!(expected_soa_structure3d_byte_len(65).is_multiple_of(64));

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

mod disulfides;
mod ref_segments;
mod release_date;
mod soa_view;

pub use self::disulfides::*;
pub use self::ref_segments::*;
pub use self::release_date::*;
pub use self::soa_view::*;

#[cfg(test)]
mod tests;
