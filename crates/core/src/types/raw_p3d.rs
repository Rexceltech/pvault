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
    /// filtering out ubiquitous crystallographic water, salts, buffers, and cryoprotectants.
    #[inline]
    #[must_use]
    pub fn from_hetatm_comp_id(raw: &str) -> Option<Self> {
        let code = Self::from_ascii_trimmed(raw)?;
        if code.is_crystallographic_solvent_or_buffer() {
            None
        } else {
            Some(code)
        }
    }

    /// Returns `true` if this component code is a ubiquitous crystallographic solvent, buffer,
    /// cryoprotectant, or counter-ion rather than a biological cofactor or ligand.
    #[inline]
    #[must_use]
    pub fn is_crystallographic_solvent_or_buffer(&self) -> bool {
        matches!(
            self.as_str(),
            "HOH"
                | "WAT"
                | "DOD"
                | "D2O"
                | "SO4"
                | "PO4"
                | "GOL"
                | "EDO"
                | "PEG"
                | "PGE"
                | "PG4"
                | "1PE"
                | "P6G"
                | "ACT"
                | "ACE"
                | "DMS"
                | "MPD"
                | "TRS"
                | "EPE"
                | "MES"
                | "CIT"
                | "FMT"
                | "BME"
                | "DTT"
                | "CL"
                | "BR"
                | "IOD"
                | "NA"
                | "K"
                | "LI"
                | "RB"
                | "CS"
                | "NH4"
                | "NO3"
                | "SCN"
                | "AZI"
                | "URE"
                | "2ME"
                | "UNX"
                | "UNL"
                | "UNK"
        )
    }

    /// Returns the trimmed UTF-8 string view of the cofactor code.
    #[inline]
    #[must_use]
    pub fn as_str(&self) -> &str {
        let len = self.0.iter().position(|&b| b == 0).unwrap_or(8);
        core::str::from_utf8(&self.0[..len]).unwrap_or("")
    }

    /// Returns `true` if this component code is a heme/porphyrin/siroheme tetrapyrrole macrocycle
    /// capable of axial (`k == 1`) or bis-axial (`k >= 2`) `{Cys, His}` ligation (`INV-3D-HOLO-COFACTOR-METAL-MASK-5`).
    #[inline]
    #[must_use]
    pub fn is_porphyrin_heme(&self) -> bool {
        matches!(
            self.as_str(),
            "HEM" | "HEC" | "HEA" | "HEB" | "HEO" | "HDD" | "DHE" | "SRM"
        )
    }

    /// Returns `true` if this component code is a non-porphyrin transition/divalent metal ion or
    /// polynuclear metallocluster (`Zn2+`, `Fe-S`, `FeMo-co`, `Cu`, `Ni`, `Mn`, `Mg`, `Co`, `Hg`, etc.,
    /// `INV-3D-HOLO-COFACTOR-METAL-MASK-5`).
    #[inline]
    #[must_use]
    pub fn is_non_porphyrin_metal_or_cluster(&self) -> bool {
        matches!(
            self.as_str(),
            "ZN" | "FE"
                | "FE2"
                | "CU"
                | "CU1"
                | "CU3"
                | "MN"
                | "MN3"
                | "MG"
                | "CA"
                | "CO"
                | "CO3"
                | "NI"
                | "NI3"
                | "MO"
                | "W"
                | "V"
                | "CD"
                | "HG"
                | "PB"
                | "PT"
                | "AU"
                | "AG"
                | "RU"
                | "OS"
                | "IR"
                | "RH"
                | "PD"
                | "CR"
                | "GA"
                | "IN"
                | "SN"
                | "SB"
                | "BI"
                | "LA"
                | "CE"
                | "EU"
                | "GD"
                | "TB"
                | "YB"
                | "LU"
                | "SR"
                | "BA"
                | "AL"
                | "SF4"
                | "FES"
                | "F3S"
                | "FS2"
                | "FS3"
                | "FS4"
                | "F4S"
                | "CLF"
                | "CFM"
                | "CFN"
                | "ICS"
                | "HC0"
                | "HC1"
                | "PCD"
                | "MGD"
                | "MOS"
                | "MO1"
                | "MO2"
                | "MO3"
                | "CUA"
                | "CUO"
                | "C2O"
                | "NFU"
                | "NFE"
                | "FEC"
                | "OEC"
                | "OEX"
        )
    }

    /// Returns `true` if this component code is a coordinating metal ion, metallocluster, or
    /// metalloporphyrin rather than a non-coordinating organic substrate/nucleotide/sugar cofactor
    /// (`INV-3D-HOLO-COFACTOR-METAL-MASK-5`).
    #[inline]
    #[must_use]
    pub fn is_coordinating_metal_or_cluster(&self) -> bool {
        self.is_porphyrin_heme() || self.is_non_porphyrin_metal_or_cluster()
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
    /// `StructureSource` (`0 = WwPdb`, `1 = AfdbSwissProt`, `2 = EsmFold`, `3 = AfdbProteome`, `4 = Scope40`, ...).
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

#[inline]
#[must_use]
const fn license_range_to_source_lut(lo: u8, hi: u8) -> [u64; 4] {
    let mut lut = [0u64; 4];
    let mut s = 0usize;
    while s <= 255 {
        #[expect(clippy::cast_possible_truncation, reason = "s is in 0..=255")]
        if let Some(src) = StructureSource::from_u8(s as u8) {
            let lic = src.default_license_kind().as_u8();
            if lic >= lo && lic <= hi {
                lut[s >> 6] |= 1u64 << (s & 63);
            }
        }
        s += 1;
    }
    lut
}

#[inline]
#[must_use]
const fn license_lut_to_source_lut(lic_lut: &[u64; 4]) -> [u64; 4] {
    let mut lut = [0u64; 4];
    let mut s = 0usize;
    while s <= 255 {
        #[expect(clippy::cast_possible_truncation, reason = "s is in 0..=255")]
        if let Some(src) = StructureSource::from_u8(s as u8) {
            let lic = src.default_license_kind().as_u8();
            if (lic_lut[(lic >> 6) as usize] & (1u64 << (lic & 63))) != 0 {
                lut[s >> 6] |= 1u64 << (s & 63);
            }
        }
        s += 1;
    }
    lut
}

#[inline]
#[must_use]
const fn build_source_modality_lut(experimental: bool) -> [u64; 4] {
    let mut lut = [0u64; 4];
    let mut s = 0usize;
    while s <= 255 {
        #[expect(clippy::cast_possible_truncation, reason = "s is in 0..=255")]
        if let Some(src) = StructureSource::from_u8(s as u8)
            && src.is_experimental() == experimental
        {
            lut[s >> 6] |= 1u64 << (s & 63);
        }
        s += 1;
    }
    lut
}

const PREDICTED_SOURCE_LUT: [u64; 4] = build_source_modality_lut(false);
const EXPERIMENTAL_SOURCE_LUT: [u64; 4] = build_source_modality_lut(true);

/// Modality discriminator tagging Section 4 `MeanPlddt` / `MinPlddt` `SoA` predicates (`INV-DSL-MODALITY-SIMD-GATE`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum P3dQualityModality {
    /// Modality-agnostic column (`SourceKind`, `LicenseKind`, `HelixPct`, `SheetPct`, `CoilPct`).
    #[default]
    AnySource = 0,
    /// Predicted structures only (`!src.is_experimental()` and `q in 0..=100`).
    PredictedOnly = 1,
    /// Experimental structures with positive Debye-Waller $B$-factors (`src.is_experimental()` and `q in 1..=255`).
    ExperimentalNonZero = 2,
}

const _: () = assert!(core::mem::size_of::<Option<P3dQualityModality>>() == 1);

impl P3dQualityModality {
    #[inline]
    #[must_use]
    const fn matches_source_raw(self, raw_source: u8) -> bool {
        match self {
            Self::AnySource => true,
            Self::PredictedOnly => {
                (PREDICTED_SOURCE_LUT[(raw_source >> 6) as usize] & (1u64 << (raw_source & 63)))
                    != 0
            }
            Self::ExperimentalNonZero => {
                (EXPERIMENTAL_SOURCE_LUT[(raw_source >> 6) as usize] & (1u64 << (raw_source & 63)))
                    != 0
            }
        }
    }

    #[inline]
    #[must_use]
    fn source_mask64(self, soa: &SoaStructure3dView<'_>, base_chain_idx: usize, n: usize) -> u64 {
        match self {
            Self::AnySource => u64::MAX,
            Self::PredictedOnly => {
                let src_slice = &soa.u8_column(Structure3dColumnId::SourceKind)
                    [base_chain_idx..base_chain_idx + n];
                crate::simd::eval_u8_lut_mask64(src_slice, &PREDICTED_SOURCE_LUT)
            }
            Self::ExperimentalNonZero => {
                let src_slice = &soa.u8_column(Structure3dColumnId::SourceKind)
                    [base_chain_idx..base_chain_idx + n];
                crate::simd::eval_u8_lut_mask64(src_slice, &EXPERIMENTAL_SOURCE_LUT)
            }
        }
    }

    #[inline]
    #[must_use]
    const fn select_cdf(
        self,
        st: &crate::column_stats::P3dColumnStats,
        col: Structure3dColumnId,
    ) -> &crate::column_stats::ColumnCdf256 {
        match (self, col) {
            (Self::ExperimentalNonZero, Structure3dColumnId::MeanPlddt) => &st.mean_bfactor_cdf,
            (Self::ExperimentalNonZero, Structure3dColumnId::MinPlddt) => &st.max_bfactor_cdf,
            _ => &st.u8_col_cdf[col.as_usize()],
        }
    }
}

/// Compiled hot `.p3d` Section 4 (`SoaStructure3dArena`) predicate for 32-wide AVX2 / 64-lane
/// chunk evaluation (`INV-P3-SOA-3D`, `INV-DSL-MODALITY-SIMD-GATE`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CompiledStructure3dPredicate {
    /// Contiguous inclusive byte range `[lo, hi]` over one of the 7 `1 B/chain` `u8` columns,
    /// evaluated 32 bytes at a time via AVX2 (`eval_u8_range_mask64`) and intersected with `modality`.
    U8Range {
        col: Structure3dColumnId,
        modality: P3dQualityModality,
        lo: u8,
        hi: u8,
    },
    /// Arbitrary 256-bit lookup table (`[u64; 4]`) over one of the 7 `1 B/chain` `u8` columns,
    /// evaluated via `eval_u8_lut_mask64` and intersected with `modality`.
    U8Lut {
        col: Structure3dColumnId,
        modality: P3dQualityModality,
        lut: [u64; 4],
    },
    /// Contiguous inclusive `u16` range `[lo_hundredths, hi_hundredths]` (`>= 1`) over
    /// `resolution_hundredths` (`0` = non-experimental/unannotated).
    ResolutionRange {
        lo_hundredths: u16,
        hi_hundredths: u16,
    },
    /// Disjoint `u16` intervals `(lo_hundredths, hi_hundredths)` (`>= 1`) over `resolution_hundredths`.
    ResolutionIntervals(Vec<(u16, u16)>),
    /// Contiguous inclusive `u16` range `[lo, hi]` over `conf_counts`.
    ConfCountRange { lo: u16, hi: u16 },
    /// Disjoint `u16` intervals `(lo, hi)` over `conf_counts`.
    ConfCountIntervals(Vec<(u16, u16)>),
    /// Predicate is provably unsatisfiable over the column's quantized domain.
    AlwaysFalse,
}

impl CompiledStructure3dPredicate {
    /// Compiles a modality-agnostic boolean predicate `matches(q)` over `0..=max_val` into
    /// either `U8Range`, `U8Lut`, or `AlwaysFalse`.
    #[must_use]
    pub fn from_u8_domain(
        col: Structure3dColumnId,
        max_val: u8,
        matches: impl FnMut(u8) -> bool,
    ) -> Self {
        Self::from_u8_domain_with_modality(col, P3dQualityModality::AnySource, 0, max_val, matches)
    }

    /// Compiles a modality-tagged boolean predicate `matches(q)` over inclusive domain `min_val..=max_val`
    /// into `U8Range`, `U8Lut`, or `AlwaysFalse` (`INV-DSL-MODALITY-SIMD-GATE`).
    #[must_use]
    pub fn from_u8_domain_with_modality(
        col: Structure3dColumnId,
        modality: P3dQualityModality,
        min_val: u8,
        max_val: u8,
        mut matches: impl FnMut(u8) -> bool,
    ) -> Self {
        if min_val > max_val {
            return Self::AlwaysFalse;
        }
        let effective_min = match modality {
            P3dQualityModality::ExperimentalNonZero => min_val.max(1),
            P3dQualityModality::AnySource | P3dQualityModality::PredictedOnly => min_val,
        };
        let effective_max = match modality {
            P3dQualityModality::PredictedOnly => max_val.min(100),
            P3dQualityModality::AnySource | P3dQualityModality::ExperimentalNonZero => max_val,
        };
        if effective_min > effective_max {
            return Self::AlwaysFalse;
        }
        let mut lut = [0u64; 4];
        let mut first_match: Option<u8> = None;
        let mut last_match: u8 = 0;
        let mut match_count = 0u32;
        for q in effective_min..=effective_max {
            if matches(q) {
                lut[(q >> 6) as usize] |= 1u64 << (q & 63);
                if first_match.is_none() {
                    first_match = Some(q);
                }
                last_match = q;
                match_count += 1;
            }
        }
        let Some(lo) = first_match else {
            return Self::AlwaysFalse;
        };
        let span = u32::from(last_match - lo) + 1;
        if span == match_count {
            Self::U8Range {
                col,
                modality,
                lo,
                hi: last_match,
            }
        } else {
            Self::U8Lut { col, modality, lut }
        }
    }

    #[inline]
    #[must_use]
    pub const fn is_always_false(&self) -> bool {
        matches!(self, Self::AlwaysFalse)
    }

    /// Estimates the empirical `.p3d` chain survival fraction in permille (`0..=1000`) using
    /// joint-probability `stats` (`INV-HIST-PRED-ORDER-2`), falling back to static bin span when `stats` is `None`.
    #[inline]
    #[must_use]
    pub fn est_survival_permille(
        &self,
        stats: Option<&crate::column_stats::P3dColumnStats>,
    ) -> u16 {
        use crate::column_stats::quantize_resolution_bin;
        match self {
            Self::AlwaysFalse => 0,
            Self::U8Range {
                col,
                modality,
                lo,
                hi,
            } => {
                if lo > hi {
                    return 0;
                }
                let fallback = Self::span_permille(u32::from(*hi - *lo) + 1);
                stats
                    .and_then(|st| {
                        modality
                            .select_cdf(st, *col)
                            .range_survival_permille(*lo, *hi)
                    })
                    .unwrap_or(fallback)
            }
            Self::U8Lut { col, modality, lut } => {
                let bits = lut[0].count_ones()
                    + lut[1].count_ones()
                    + lut[2].count_ones()
                    + lut[3].count_ones();
                if bits == 0 {
                    return 0;
                }
                let fallback = Self::span_permille(bits);
                stats
                    .and_then(|st| modality.select_cdf(st, *col).lut_survival_permille(lut))
                    .unwrap_or(fallback)
            }
            Self::ResolutionRange {
                lo_hundredths,
                hi_hundredths,
            } => {
                if lo_hundredths > hi_hundredths {
                    return 0;
                }
                let b_lo = quantize_resolution_bin(*lo_hundredths);
                let b_hi = quantize_resolution_bin(*hi_hundredths);
                let fallback = Self::span_permille(u32::from(b_hi.saturating_sub(b_lo)) + 1);
                stats
                    .and_then(|st| st.resolution_cdf.range_survival_permille(b_lo, b_hi))
                    .unwrap_or(fallback)
            }
            Self::ResolutionIntervals(ivs) => Self::intervals_survival_permille(
                ivs,
                stats.map(|st| &st.resolution_cdf),
                250,
                quantize_resolution_bin,
            ),
            Self::ConfCountRange { lo, hi } => {
                if lo > hi {
                    return 0;
                }
                let b_lo = Self::clamp_u16_to_u8(*lo);
                let b_hi = Self::clamp_u16_to_u8(*hi);
                let fallback = if *lo >= 2 { 100 } else { 900 };
                stats
                    .and_then(|st| st.conf_count_cdf.range_survival_permille(b_lo, b_hi))
                    .unwrap_or(fallback)
            }
            Self::ConfCountIntervals(ivs) => Self::intervals_survival_permille(
                ivs,
                stats.map(|st| &st.conf_count_cdf),
                200,
                Self::clamp_u16_to_u8,
            ),
        }
    }

    #[inline]
    const fn span_permille(active_bins: u32) -> u16 {
        let pm = (active_bins * 1000) / 256;
        let clamped = if pm == 0 {
            1
        } else if pm > 1000 {
            1000
        } else {
            pm
        };
        #[expect(
            clippy::cast_possible_truncation,
            reason = "clamped is bounded within 1..=1000"
        )]
        let out = clamped as u16;
        out
    }

    #[inline]
    const fn clamp_u16_to_u8(val: u16) -> u8 {
        let c = if val > 255 { 255 } else { val };
        #[expect(clippy::cast_possible_truncation, reason = "c <= 255")]
        let out = c as u8;
        out
    }

    #[inline]
    fn intervals_survival_permille(
        ivs: &[(u16, u16)],
        cdf_opt: Option<&crate::column_stats::ColumnCdf256>,
        fallback: u16,
        map_bin: fn(u16) -> u8,
    ) -> u16 {
        if ivs.is_empty() {
            return 0;
        }
        let Some(cdf) = cdf_opt else {
            return fallback;
        };
        let total = cdf.sample_count();
        if total == 0 {
            return fallback;
        }
        let mut matched: u32 = 0;
        for &(lo, hi) in ivs {
            if hi >= lo {
                matched += u32::from(cdf.range_count(map_bin(lo), map_bin(hi)));
            }
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "(matched.min(total) * 1000) / total is bounded within 0..=1000"
        )]
        let pm = ((matched.min(u32::from(total)) * 1000) / u32::from(total)) as u16;
        pm.max(1)
    }

    /// Evaluates this predicate for a single chain `chain_idx` in `soa`.
    #[inline]
    #[must_use]
    pub fn evaluate_chain(&self, soa: &SoaStructure3dView<'_>, chain_idx: usize) -> bool {
        match self {
            Self::U8Range {
                col,
                modality,
                lo,
                hi,
            } => {
                if !modality.matches_source_raw(soa.source_kind(chain_idx)) {
                    return false;
                }
                let v = if *col == Structure3dColumnId::LicenseKind
                    && !soa.has_explicit_license_column()
                {
                    soa.license_kind_raw(chain_idx)
                } else {
                    soa.u8_column(*col)[chain_idx]
                };
                v >= *lo && v <= *hi
            }
            Self::U8Lut { col, modality, lut } => {
                if !modality.matches_source_raw(soa.source_kind(chain_idx)) {
                    return false;
                }
                let v = if *col == Structure3dColumnId::LicenseKind
                    && !soa.has_explicit_license_column()
                {
                    soa.license_kind_raw(chain_idx)
                } else {
                    soa.u8_column(*col)[chain_idx]
                };
                (lut[(v >> 6) as usize] & (1u64 << (v & 63))) != 0
            }
            Self::ResolutionRange {
                lo_hundredths,
                hi_hundredths,
            } => {
                let r = soa.resolution_hundredths_at(chain_idx);
                r != 0 && r >= *lo_hundredths && r <= *hi_hundredths
            }
            Self::ResolutionIntervals(ivs) => {
                let r = soa.resolution_hundredths_at(chain_idx);
                r != 0 && ivs.iter().any(|&(lo, hi)| r >= lo && r <= hi)
            }
            Self::ConfCountRange { lo, hi } => {
                let c = soa.conf_count(chain_idx);
                c >= *lo && c <= *hi
            }
            Self::ConfCountIntervals(ivs) => {
                let c = soa.conf_count(chain_idx);
                ivs.iter().any(|&(lo, hi)| c >= lo && c <= hi)
            }
            Self::AlwaysFalse => false,
        }
    }

    /// Evaluates this predicate across up to 64 contiguous chains starting at `base_chain_idx`
    /// in `soa`, returning a `u64` bitmask (`bit k == 1` iff chain `base_chain_idx + k` matches).
    #[inline]
    #[must_use]
    pub fn evaluate_soa_chunk64(
        &self,
        soa: &SoaStructure3dView<'_>,
        base_chain_idx: usize,
        count: usize,
    ) -> u64 {
        let n = count.min(64);
        if n == 0 {
            return 0;
        }
        let valid_mask = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
        match self {
            Self::U8Range {
                col,
                modality,
                lo,
                hi,
            } => {
                if *col == Structure3dColumnId::LicenseKind && !soa.has_explicit_license_column() {
                    let src_lut = license_range_to_source_lut(*lo, *hi);
                    let col_slice = &soa.u8_column(Structure3dColumnId::SourceKind)
                        [base_chain_idx..base_chain_idx + n];
                    return crate::simd::eval_u8_lut_mask64(col_slice, &src_lut)
                        & modality.source_mask64(soa, base_chain_idx, n)
                        & valid_mask;
                }
                let padded_col = soa.u8_column_padded(*col);
                let simd_len = (padded_col.len().saturating_sub(base_chain_idx))
                    .min(n.next_multiple_of(32).min(64));
                crate::simd::eval_u8_range_mask64(
                    &padded_col[base_chain_idx..base_chain_idx + simd_len],
                    *lo,
                    *hi,
                ) & modality.source_mask64(soa, base_chain_idx, n)
                    & valid_mask
            }
            Self::U8Lut { col, modality, lut } => {
                if *col == Structure3dColumnId::LicenseKind && !soa.has_explicit_license_column() {
                    let src_lut = license_lut_to_source_lut(lut);
                    let col_slice = &soa.u8_column(Structure3dColumnId::SourceKind)
                        [base_chain_idx..base_chain_idx + n];
                    return crate::simd::eval_u8_lut_mask64(col_slice, &src_lut)
                        & modality.source_mask64(soa, base_chain_idx, n)
                        & valid_mask;
                }
                let col_slice = &soa.u8_column(*col)[base_chain_idx..base_chain_idx + n];
                crate::simd::eval_u8_lut_mask64(col_slice, lut)
                    & modality.source_mask64(soa, base_chain_idx, n)
                    & valid_mask
            }
            Self::ResolutionRange {
                lo_hundredths,
                hi_hundredths,
            } => {
                let res_slice = &soa.resolution_hundredths()[base_chain_idx..base_chain_idx + n];
                let lo = (*lo_hundredths).max(1);
                let hi = *hi_hundredths;
                let mut mask = 0u64;
                for (i, &r) in res_slice.iter().enumerate() {
                    if r >= lo && r <= hi {
                        mask |= 1u64 << i;
                    }
                }
                mask
            }
            Self::ResolutionIntervals(ivs) => {
                let res_slice = &soa.resolution_hundredths()[base_chain_idx..base_chain_idx + n];
                let mut mask = 0u64;
                for (i, &r) in res_slice.iter().enumerate() {
                    if r != 0 && ivs.iter().any(|&(lo, hi)| r >= lo && r <= hi) {
                        mask |= 1u64 << i;
                    }
                }
                mask
            }
            Self::ConfCountRange { lo, hi } => {
                let conf_slice = &soa.conf_counts()[base_chain_idx..base_chain_idx + n];
                let mut mask = 0u64;
                for (i, &c) in conf_slice.iter().enumerate() {
                    if c >= *lo && c <= *hi {
                        mask |= 1u64 << i;
                    }
                }
                mask
            }
            Self::ConfCountIntervals(ivs) => {
                let conf_slice = &soa.conf_counts()[base_chain_idx..base_chain_idx + n];
                let mut mask = 0u64;
                for (i, &c) in conf_slice.iter().enumerate() {
                    if ivs.iter().any(|&(lo, hi)| c >= lo && c <= hi) {
                        mask |= 1u64 << i;
                    }
                }
                mask
            }
            Self::AlwaysFalse => 0,
        }
    }
}

/// Zero-copy view over the Section 4 Cofactor & Ligand Contact Sub-Arena (`PV3DCOF1`, `INV-P3D-COFACTOR-CONTACT-INDEX-4`).
#[derive(Copy, Clone, Debug, Default)]
pub struct CofactorSubArenaView<'a> {
    present: bool,
    cofactor_codes: &'a [CofactorCode],
    cofactor_bitmap_offsets: &'a [u32],
    contact_chain_ids: &'a [u32],
    chain_cofactor_offsets: &'a [u32],
    chain_pos_offsets: &'a [u32],
    chain_cofactor_ids: &'a [u16],
    chain_contact_positions: &'a [u16],
    cofactor_bitmap_arena: &'a [u8],
}

impl<'a> CofactorSubArenaView<'a> {
    #[inline]
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            present: false,
            cofactor_codes: &[],
            cofactor_bitmap_offsets: &[],
            contact_chain_ids: &[],
            chain_cofactor_offsets: &[],
            chain_pos_offsets: &[],
            chain_cofactor_ids: &[],
            chain_contact_positions: &[],
            cofactor_bitmap_arena: &[],
        }
    }

    fn take_pod_slice<T: bytemuck::Pod>(
        sub_bytes: &'a [u8],
        cursor: &mut usize,
        count: usize,
    ) -> Option<&'a [T]> {
        let byte_len = count.checked_mul(core::mem::size_of::<T>())?;
        let start = *cursor;
        let end = start.checked_add(byte_len)?;
        *cursor = end;
        let bytes = sub_bytes.get(start..end)?;
        if bytes.is_empty() {
            Some(&[])
        } else {
            bytemuck::try_cast_slice(bytes).ok()
        }
    }

    fn slice_sub_arena(
        sub_bytes: &'a [u8],
    ) -> Option<(Self, &'a RawCofactorSubArenaHeader, usize)> {
        let hdr_size = core::mem::size_of::<RawCofactorSubArenaHeader>();
        let hdr: &RawCofactorSubArenaHeader =
            bytemuck::try_from_bytes(sub_bytes.get(..hdr_size)?).ok()?;
        if hdr.magic != PV3D_COFACTOR_MAGIC {
            return None;
        }

        let num_cofactors = hdr.num_cofactors as usize;
        let num_contact_chains = hdr.num_contact_chains as usize;
        let total_chain_cofactors = hdr.total_chain_cofactors as usize;
        let total_contact_positions = hdr.total_contact_positions as usize;
        let bitmap_arena_byte_len = hdr.bitmap_arena_byte_len as usize;

        let mut cursor = hdr_size;
        let cofactor_codes =
            Self::take_pod_slice::<CofactorCode>(sub_bytes, &mut cursor, num_cofactors)?;
        let cofactor_bitmap_offsets =
            Self::take_pod_slice::<u32>(sub_bytes, &mut cursor, num_cofactors.checked_add(1)?)?;
        let contact_chain_ids =
            Self::take_pod_slice::<u32>(sub_bytes, &mut cursor, num_contact_chains)?;
        let chain_cofactor_offsets = Self::take_pod_slice::<u32>(
            sub_bytes,
            &mut cursor,
            num_contact_chains.checked_add(1)?,
        )?;
        let chain_pos_offsets = Self::take_pod_slice::<u32>(
            sub_bytes,
            &mut cursor,
            num_contact_chains.checked_add(1)?,
        )?;
        let chain_cofactor_ids =
            Self::take_pod_slice::<u16>(sub_bytes, &mut cursor, total_chain_cofactors)?;
        let chain_contact_positions =
            Self::take_pod_slice::<u16>(sub_bytes, &mut cursor, total_contact_positions)?;
        let cofactor_bitmap_arena =
            Self::take_pod_slice::<u8>(sub_bytes, &mut cursor, bitmap_arena_byte_len)?;
        let aligned_cursor = (cursor.checked_add(63)?) & !63;
        if sub_bytes.len() != cursor && sub_bytes.len() != aligned_cursor {
            return None;
        }

        Some((
            Self {
                present: true,
                cofactor_codes,
                cofactor_bitmap_offsets,
                contact_chain_ids,
                chain_cofactor_offsets,
                chain_pos_offsets,
                chain_cofactor_ids,
                chain_contact_positions,
                cofactor_bitmap_arena,
            },
            hdr,
            cursor,
        ))
    }

    fn is_monotonic_offsets(offsets: &[u32], expected_total: u32) -> bool {
        offsets.first().copied() == Some(0)
            && offsets.last().copied() == Some(expected_total)
            && offsets.windows(2).all(|w| w[0] <= w[1])
    }

    /// Zero-copy $O(1)$ slice constructor over a pre-validated `PV3DCOF1` sub-arena (`INV-P3D-VALIDATED-VIEW-O1`).
    #[inline]
    #[must_use]
    pub fn from_validated_sub_slice(
        sub_bytes: &'a [u8],
        expected_num_chains: usize,
    ) -> Option<Self> {
        let (view, _, _) = Self::slice_sub_arena(sub_bytes)?;
        if view
            .contact_chain_ids
            .last()
            .is_some_and(|&max_id| (max_id as usize) >= expected_num_chains)
        {
            return None;
        }
        Some(view)
    }

    #[must_use]
    pub fn from_sub_slice(sub_bytes: &'a [u8], expected_num_chains: usize) -> Option<Self> {
        let (view, hdr, cursor) = Self::slice_sub_arena(sub_bytes)?;
        let num_cofactors = hdr.num_cofactors as usize;
        if !view.cofactor_codes.windows(2).all(|w| w[0] < w[1])
            || !Self::is_monotonic_offsets(view.cofactor_bitmap_offsets, hdr.bitmap_arena_byte_len)
            || !view.contact_chain_ids.windows(2).all(|w| w[0] < w[1])
            || view
                .contact_chain_ids
                .last()
                .is_some_and(|&max_id| (max_id as usize) >= expected_num_chains)
            || !Self::is_monotonic_offsets(view.chain_cofactor_offsets, hdr.total_chain_cofactors)
            || !Self::is_monotonic_offsets(view.chain_pos_offsets, hdr.total_contact_positions)
            || view
                .chain_cofactor_ids
                .iter()
                .any(|&cid| usize::from(cid) >= num_cofactors)
            || !sub_bytes[cursor..].iter().all(|&b| b == 0)
        {
            return None;
        }
        Some(view)
    }

    /// Returns `true` iff a `PV3DCOF1` cofactor contact sub-arena is present in Section 4.
    #[inline]
    #[must_use]
    pub const fn is_present(&self) -> bool {
        self.present
    }

    /// Returns the exact count of chains in `.p3d` with at least one bound cofactor (`<= 4.5 Å`).
    #[inline]
    #[must_use]
    pub const fn num_contact_chains(&self) -> u64 {
        self.contact_chain_ids.len() as u64
    }

    /// Looks up the serialized `RoaringBitmap` byte slice of `P3dChainId`s binding `cofactor` in $O(\log K)$ time.
    #[inline]
    #[must_use]
    pub fn cofactor_bitmap_bytes(&self, cofactor: CofactorCode) -> Option<&'a [u8]> {
        let idx = self.cofactor_codes.binary_search(&cofactor).ok()?;
        let start = self.cofactor_bitmap_offsets[idx] as usize;
        let end = self.cofactor_bitmap_offsets[idx + 1] as usize;
        self.cofactor_bitmap_arena.get(start..end)
    }

    /// Returns the exact zero-allocation chain cardinality (`Some(count)`) for `cofactor` when
    /// `self.is_present()` (`Some(0)` if `cofactor` is absent from the sub-arena dictionary,
    /// `None` if no `PV3DCOF1` sub-arena is present).
    #[inline]
    #[must_use]
    pub fn cofactor_chain_cardinality(&self, cofactor: CofactorCode) -> Option<u64> {
        if !self.present {
            return None;
        }
        let Some(bytes) = self.cofactor_bitmap_bytes(cofactor) else {
            return Some(0);
        };
        if bytes.is_empty() {
            return Some(0);
        }
        crate::column_stats::roaring_serialized_cardinality_header_only(bytes).or_else(|| {
            Some(
                crate::column_stats::estimate_roaring_cardinality_from_byte_len(
                    bytes.len() as u64,
                    u64::MAX,
                ),
            )
        })
    }
}

/// Zero-copy view over the Section 4 Polymer Gap Sub-Arena (`PV3DGAP1`, `INV-PDB-DBREF-SPAN-START-AND-GAP-DOMAIN-4`).
#[derive(Copy, Clone, Debug, Default)]
pub struct PolymerGapSubArenaView<'a> {
    present: bool,
    gap_chain_ids: &'a [u32],
    gap_run_offsets: &'a [u32],
    gap_runs: &'a [PolymerGapRun],
}

impl<'a> PolymerGapSubArenaView<'a> {
    #[inline]
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            present: false,
            gap_chain_ids: &[],
            gap_run_offsets: &[],
            gap_runs: &[],
        }
    }

    fn slice_sub_arena(
        sub_bytes: &'a [u8],
    ) -> Option<(Self, &'a RawPolymerGapSubArenaHeader, usize)> {
        let hdr_size = core::mem::size_of::<RawPolymerGapSubArenaHeader>();
        let hdr: &RawPolymerGapSubArenaHeader =
            bytemuck::try_from_bytes(sub_bytes.get(..hdr_size)?).ok()?;
        if hdr.magic != PV3D_GAP_MAGIC || hdr.reserved != [0; 3] {
            return None;
        }
        let num_gapped = hdr.num_gapped_chains as usize;
        let total_runs = hdr.total_gap_runs as usize;
        let padded_len = hdr.padded_byte_len as usize;
        let mut cursor = hdr_size;
        let gap_chain_ids =
            CofactorSubArenaView::take_pod_slice::<u32>(sub_bytes, &mut cursor, num_gapped)?;
        let gap_run_offsets = CofactorSubArenaView::take_pod_slice::<u32>(
            sub_bytes,
            &mut cursor,
            num_gapped.checked_add(1)?,
        )?;
        let gap_runs = CofactorSubArenaView::take_pod_slice::<PolymerGapRun>(
            sub_bytes,
            &mut cursor,
            total_runs,
        )?;
        let aligned_cursor = (cursor.checked_add(63)?) & !63;
        if padded_len != aligned_cursor || sub_bytes.len() != padded_len {
            return None;
        }
        Some((
            Self {
                present: true,
                gap_chain_ids,
                gap_run_offsets,
                gap_runs,
            },
            hdr,
            cursor,
        ))
    }

    #[inline]
    #[must_use]
    pub fn from_validated_sub_slice(
        sub_bytes: &'a [u8],
        expected_num_chains: usize,
    ) -> Option<Self> {
        let (view, _, _) = Self::slice_sub_arena(sub_bytes)?;
        if view
            .gap_chain_ids
            .last()
            .is_some_and(|&max_id| (max_id as usize) >= expected_num_chains)
        {
            return None;
        }
        Some(view)
    }

    #[must_use]
    pub fn from_sub_slice(sub_bytes: &'a [u8], expected_num_chains: usize) -> Option<Self> {
        let (view, hdr, cursor) = Self::slice_sub_arena(sub_bytes)?;
        if !view.gap_chain_ids.windows(2).all(|w| w[0] < w[1])
            || view
                .gap_chain_ids
                .last()
                .is_some_and(|&max_id| (max_id as usize) >= expected_num_chains)
            || !CofactorSubArenaView::is_monotonic_offsets(view.gap_run_offsets, hdr.total_gap_runs)
            || view.gap_run_offsets.windows(2).any(|w| w[0] >= w[1])
            || !sub_bytes[cursor..].iter().all(|&b| b == 0)
        {
            return None;
        }
        for k in 0..view.gap_chain_ids.len() {
            let s = view.gap_run_offsets[k] as usize;
            let e = view.gap_run_offsets[k + 1] as usize;
            let slice = view.gap_runs.get(s..e)?;
            if slice.first().is_some_and(|g| g.atom_idx == 0)
                || !slice.windows(2).all(|w| w[0].atom_idx < w[1].atom_idx)
            {
                return None;
            }
        }
        Some(view)
    }
}

/// Zero-copy Structure-of-Arrays (`SoA`) view over the structural metadata columns in `.p3d` Section 4 (`INV-P3-SOA-3D`).
#[derive(Copy, Clone, Debug)]
pub struct SoaStructure3dView<'a> {
    num_chains: usize,
    u8_columns: [&'a [u8]; Structure3dColumnId::COUNT],
    u8_columns_padded: [&'a [u8]; Structure3dColumnId::COUNT],
    has_explicit_license_col: bool,
    resolution_hundredths: &'a [u16],
    conf_counts: &'a [u16],
    cofactors: CofactorSubArenaView<'a>,
    polymer_gaps: PolymerGapSubArenaView<'a>,
    column_stats: Option<&'a crate::column_stats::P3dColumnStats>,
}

impl<'a> SoaStructure3dView<'a> {
    /// Returns an empty `SoaStructure3dView` (`num_chains == 0`) with zero-length slices.
    #[inline]
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            num_chains: 0,
            u8_columns: [&[]; Structure3dColumnId::COUNT],
            u8_columns_padded: [&[]; Structure3dColumnId::COUNT],
            has_explicit_license_col: false,
            resolution_hundredths: &[],
            conf_counts: &[],
            cofactors: CofactorSubArenaView::empty(),
            polymer_gaps: PolymerGapSubArenaView::empty(),
            column_stats: None,
        }
    }

    /// Parses and validates a zero-copy [`SoaStructure3dView`] from `section_bytes`.
    ///
    /// Supports the 7-column `SoaStructure3dView` layout (`license_col_offset != 0`),
    /// optional Cofactor Sub-Arena (`cofactor_arena_offset != 0`), and legacy 6-column `.p3d`
    /// vaults (`license_col_offset == 0`) with zero migration.
    #[must_use]
    pub fn from_bytes(section_bytes: &'a [u8], expected_num_chains: usize) -> Option<Self> {
        Self::parse_bytes(section_bytes, expected_num_chains, true)
    }

    /// Zero-copy $O(1)$ constructor over a pre-validated Section 1 / Section 4 `SoaStructure3dView`
    /// byte slice (`INV-P3D-VALIDATED-VIEW-O1`).
    ///
    /// Preserves all $O(1)$ header and column slice bounds checks while skipping the five
    /// $O(N_{\text{contacts}})$ CSR monotonicity and padding scans in [`CofactorSubArenaView`]
    /// that were already verified at `StructureVaultReader::open` time.
    #[inline]
    #[must_use]
    pub fn from_validated_bytes(
        section_bytes: &'a [u8],
        expected_num_chains: usize,
    ) -> Option<Self> {
        Self::parse_bytes(section_bytes, expected_num_chains, false)
    }

    fn parse_bytes(
        section_bytes: &'a [u8],
        expected_num_chains: usize,
        full_cofactor_validation: bool,
    ) -> Option<Self> {
        let hdr_size = core::mem::size_of::<RawSoaStructure3dHeader>();
        if section_bytes.len() < hdr_size {
            return None;
        }
        let hdr: &RawSoaStructure3dHeader =
            bytemuck::try_from_bytes(&section_bytes[..hdr_size]).ok()?;
        if hdr.magic != PV3D_SOA_MAGIC {
            return None;
        }
        if usize::try_from(hdr.num_chains).ok()? != expected_num_chains {
            return None;
        }

        let u8_padded_len = aligned_p3d_u8_col_byte_len(expected_num_chains);
        let mut u8_columns = [&[][..]; Structure3dColumnId::COUNT];
        let mut u8_columns_padded = [&[][..]; Structure3dColumnId::COUNT];
        for (i, &off) in hdr.u8_col_offsets.iter().enumerate() {
            let start = off as usize;
            let end = start.checked_add(expected_num_chains)?;
            let padded_end = start.checked_add(u8_padded_len)?;
            u8_columns[i] = section_bytes.get(start..end)?;
            u8_columns_padded[i] = section_bytes.get(start..padded_end)?;
        }

        let has_explicit_license_col = hdr.license_col_offset != 0;
        let lic_idx = Structure3dColumnId::LicenseKind.as_usize();
        if has_explicit_license_col {
            let start = hdr.license_col_offset as usize;
            let end = start.checked_add(expected_num_chains)?;
            let padded_end = start.checked_add(u8_padded_len)?;
            u8_columns[lic_idx] = section_bytes.get(start..end)?;
            u8_columns_padded[lic_idx] = section_bytes.get(start..padded_end)?;
        }

        let u16_byte_len = expected_num_chains.checked_mul(core::mem::size_of::<u16>())?;
        let res_start = hdr.resolution_offset as usize;
        let res_end = res_start.checked_add(u16_byte_len)?;
        let res_bytes = section_bytes.get(res_start..res_end)?;
        let resolution_hundredths: &[u16] = if res_bytes.is_empty() {
            &[]
        } else {
            bytemuck::try_cast_slice(res_bytes).ok()?
        };

        let conf_start = hdr.conf_count_offset as usize;
        let conf_end = conf_start.checked_add(u16_byte_len)?;
        let conf_bytes = section_bytes.get(conf_start..conf_end)?;
        let conf_counts: &[u16] = if conf_bytes.is_empty() {
            &[]
        } else {
            bytemuck::try_cast_slice(conf_bytes).ok()?
        };

        let stats_size = core::mem::size_of::<RawP3dColumnStats>();
        let (cofactors, polymer_gaps, tail_offset) = Self::parse_optional_sub_arenas(
            section_bytes,
            hdr,
            expected_num_chains,
            has_explicit_license_col,
            full_cofactor_validation,
        )?;
        let tail_len = section_bytes.len().checked_sub(tail_offset)?;
        if !is_valid_soa_section4_tail_len(tail_len) {
            return None;
        }
        let column_stats = if tail_len == stats_size {
            let stats_bytes = section_bytes.get(tail_offset..section_bytes.len())?;
            let raw_stats: &'a RawP3dColumnStats = bytemuck::try_from_bytes(stats_bytes).ok()?;
            Some(&raw_stats.stats)
        } else {
            None
        };

        Some(Self {
            num_chains: expected_num_chains,
            u8_columns,
            u8_columns_padded,
            has_explicit_license_col,
            resolution_hundredths,
            conf_counts,
            cofactors,
            polymer_gaps,
            column_stats,
        })
    }

    fn parse_optional_sub_arenas(
        section_bytes: &'a [u8],
        hdr: &RawSoaStructure3dHeader,
        expected_num_chains: usize,
        has_explicit_license_col: bool,
        full_sub_arena_validation: bool,
    ) -> Option<(CofactorSubArenaView<'a>, PolymerGapSubArenaView<'a>, usize)> {
        let (cofactors, after_cofactor) = if hdr.cofactor_arena_offset != 0 {
            let cof_start = hdr.cofactor_arena_offset as usize;
            let cof_len = hdr.cofactor_index_byte_len as usize;
            let expected_soa_len = expected_soa_structure3d_byte_len(expected_num_chains);
            let cof_end = cof_start.checked_add(cof_len)?;
            if cof_start != expected_soa_len || cof_len == 0 {
                return None;
            }
            let sub_slice = section_bytes.get(cof_start..cof_end)?;
            let view = if full_sub_arena_validation {
                CofactorSubArenaView::from_sub_slice(sub_slice, expected_num_chains)?
            } else {
                CofactorSubArenaView::from_validated_sub_slice(sub_slice, expected_num_chains)?
            };
            (view, cof_end)
        } else {
            if hdr.cofactor_index_byte_len != 0 {
                return None;
            }
            let base_end = if has_explicit_license_col {
                expected_soa_structure3d_byte_len(expected_num_chains)
            } else {
                expected_legacy_soa_structure3d_byte_len(expected_num_chains)
            };
            (CofactorSubArenaView::default(), base_end)
        };

        let (polymer_gaps, tail_offset) = if hdr.gap_arena_offset != 0 {
            let gap_start = hdr.gap_arena_offset as usize;
            if gap_start != after_cofactor || !gap_start.is_multiple_of(64) {
                return None;
            }
            let gap_hdr_size = core::mem::size_of::<RawPolymerGapSubArenaHeader>();
            let gap_hdr: &RawPolymerGapSubArenaHeader =
                bytemuck::try_from_bytes(section_bytes.get(gap_start..gap_start + gap_hdr_size)?)
                    .ok()?;
            let gap_len = gap_hdr.padded_byte_len as usize;
            if gap_len == 0 || !gap_len.is_multiple_of(64) {
                return None;
            }
            let gap_end = gap_start.checked_add(gap_len)?;
            let sub_slice = section_bytes.get(gap_start..gap_end)?;
            let view = if full_sub_arena_validation {
                PolymerGapSubArenaView::from_sub_slice(sub_slice, expected_num_chains)?
            } else {
                PolymerGapSubArenaView::from_validated_sub_slice(sub_slice, expected_num_chains)?
            };
            (view, gap_end)
        } else {
            (PolymerGapSubArenaView::default(), after_cofactor)
        };

        Some((cofactors, polymer_gaps, tail_offset))
    }

    /// Returns the zero-copy persisted [`crate::column_stats::P3dColumnStats`] if present in
    /// `.p3d` Section 4 (`ChainMetadataArena`, `INV-EXACT-INGEST-COLUMN-STATS`).
    #[inline]
    #[must_use]
    pub const fn column_stats(&self) -> Option<&'a crate::column_stats::P3dColumnStats> {
        self.column_stats
    }

    /// Returns `true` when Section 4 contains a `PV3DGAP1` Polymer Gap Sub-Arena.
    #[inline]
    #[must_use]
    pub const fn has_polymer_gap_sub_arena(&self) -> bool {
        self.polymer_gaps.present
    }

    /// Returns the sorted `P3dChainId` (`u32`) list of all chains with internal polymer/peptide breaks.
    #[inline]
    #[must_use]
    pub const fn gap_chain_ids(&self) -> &'a [u32] {
        self.polymer_gaps.gap_chain_ids
    }

    /// Looks up the zero-copy sorted [`PolymerGapRun`] slice for `chain_idx` in $O(\log N_{\text{gapped}})$ time
    /// (`&[]` when `chain_idx` is 100% contiguous).
    #[inline]
    #[must_use]
    pub fn chain_gap_runs(&self, chain_idx: usize) -> &'a [PolymerGapRun] {
        if !self.polymer_gaps.present {
            return &[];
        }
        let Ok(chain_u32) = u32::try_from(chain_idx) else {
            return &[];
        };
        let Ok(pos) = self.polymer_gaps.gap_chain_ids.binary_search(&chain_u32) else {
            return &[];
        };
        let start = self.polymer_gaps.gap_run_offsets[pos] as usize;
        let end = self.polymer_gaps.gap_run_offsets[pos + 1] as usize;
        self.polymer_gaps.gap_runs.get(start..end).unwrap_or(&[])
    }

    /// Returns `true` when Section 4 contains a `PV3DCOF1` Cofactor & Ligand Contact Sub-Arena.
    #[inline]
    #[must_use]
    pub const fn has_cofactor_sub_arena(&self) -> bool {
        self.cofactors.present
    }

    /// Returns the zero-copy [`CofactorSubArenaView`] for Section 4 (`PV3DCOF1`).
    #[inline]
    #[must_use]
    pub const fn cofactor_sub_arena(&self) -> CofactorSubArenaView<'a> {
        self.cofactors
    }

    /// Returns the sorted `P3dChainId` (`u32`) list of all chains that have at least one bound cofactor.
    #[inline]
    #[must_use]
    pub const fn contact_chain_ids(&self) -> &'a [u32] {
        self.cofactors.contact_chain_ids
    }

    /// Returns the sorted dictionary of distinct [`CofactorCode`]s present in the vault.
    #[inline]
    #[must_use]
    pub const fn cofactor_codes(&self) -> &'a [CofactorCode] {
        self.cofactors.cofactor_codes
    }

    /// Looks up the serialized `RoaringBitmap` byte slice of `P3dChainId`s binding `cofactor` in $O(\log K)$ time.
    #[inline]
    #[must_use]
    pub fn cofactor_bitmap_bytes(&self, cofactor: CofactorCode) -> Option<&'a [u8]> {
        self.cofactors.cofactor_bitmap_bytes(cofactor)
    }

    /// Returns the sorted [`CofactorCode`]s bound within `<= 4.5 Å` of `chain_idx`.
    #[inline]
    #[must_use]
    pub fn chain_cofactors(&self, chain_idx: usize) -> Vec<CofactorCode> {
        let Ok(chain_u32) = u32::try_from(chain_idx) else {
            return Vec::new();
        };
        let Ok(pos) = self.cofactors.contact_chain_ids.binary_search(&chain_u32) else {
            return Vec::new();
        };
        let start = self.cofactors.chain_cofactor_offsets[pos] as usize;
        let end = self.cofactors.chain_cofactor_offsets[pos + 1] as usize;
        self.cofactors.chain_cofactor_ids[start..end]
            .iter()
            .filter_map(|&cid| self.cofactors.cofactor_codes.get(usize::from(cid)).copied())
            .collect()
    }

    /// Returns the sorted 0-based chain residue positions within `<= 4.5 Å` of any bound cofactor in `chain_idx`.
    #[inline]
    #[must_use]
    pub fn chain_cofactor_contact_positions(&self, chain_idx: usize) -> &'a [u16] {
        let Ok(chain_u32) = u32::try_from(chain_idx) else {
            return &[];
        };
        let Ok(pos) = self.cofactors.contact_chain_ids.binary_search(&chain_u32) else {
            return &[];
        };
        let start = self.cofactors.chain_pos_offsets[pos] as usize;
        let end = self.cofactors.chain_pos_offsets[pos + 1] as usize;
        &self.cofactors.chain_contact_positions[start..end]
    }

    #[inline]
    #[must_use]
    pub const fn num_chains(&self) -> usize {
        self.num_chains
    }

    /// Returns `true` when Section 4 contains an explicit `LicenseKind` `u8` column (`license_col_offset != 0`).
    #[inline]
    #[must_use]
    pub const fn has_explicit_license_column(&self) -> bool {
        self.has_explicit_license_col
    }

    #[inline]
    #[must_use]
    pub const fn u8_column(&self, id: Structure3dColumnId) -> &'a [u8] {
        self.u8_columns[id.as_usize()]
    }

    #[inline]
    #[must_use]
    pub const fn u8_column_padded(&self, id: Structure3dColumnId) -> &'a [u8] {
        self.u8_columns_padded[id.as_usize()]
    }

    /// Evaluates a conjunction of [`CompiledStructure3dPredicate`]s across up to 64 contiguous chains
    /// starting at `base_chain_idx` using AVX2 32-wide range comparisons (`eval_u8_range_mask64`),
    /// short-circuiting as soon as the 64-chain bitmask becomes `0` (`INV-P3-SOA-3D`).
    #[inline]
    #[must_use]
    pub fn evaluate_chunk64(
        &self,
        preds: &[CompiledStructure3dPredicate],
        base_chain_idx: usize,
        count: usize,
    ) -> u64 {
        let n = count.min(64);
        if n == 0 {
            return 0;
        }
        let mut mask = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
        for cp in preds {
            mask &= cp.evaluate_soa_chunk64(self, base_chain_idx, n);
            if mask == 0 {
                return 0;
            }
        }
        mask
    }

    #[inline]
    #[must_use]
    pub const fn resolution_hundredths(&self) -> &'a [u16] {
        self.resolution_hundredths
    }

    #[inline]
    #[must_use]
    pub const fn conf_counts(&self) -> &'a [u16] {
        self.conf_counts
    }

    #[inline]
    #[must_use]
    pub const fn mean_plddt_q(&self, chain_idx: usize) -> u8 {
        self.u8_columns[Structure3dColumnId::MeanPlddt.as_usize()][chain_idx]
    }

    #[inline]
    #[must_use]
    pub const fn min_plddt_q(&self, chain_idx: usize) -> u8 {
        self.u8_columns[Structure3dColumnId::MinPlddt.as_usize()][chain_idx]
    }

    #[inline]
    #[must_use]
    pub const fn source_kind(&self, chain_idx: usize) -> u8 {
        self.u8_columns[Structure3dColumnId::SourceKind.as_usize()][chain_idx]
    }

    #[inline]
    #[must_use]
    pub const fn source(&self, chain_idx: usize) -> Option<StructureSource> {
        StructureSource::from_u8(self.source_kind(chain_idx))
    }

    /// Returns `Some(mean_plddt)` (`0..=100`) strictly when `chain_idx` belongs to a predicted
    /// dataset (`!src.is_experimental()`) with an annotated `pLDDT` score (`<= 100`).
    #[inline]
    #[must_use]
    pub const fn predicted_mean_plddt_at(&self, chain_idx: usize) -> Option<u8> {
        match self.source(chain_idx) {
            Some(src) if !src.is_experimental() => {
                decode_predicted_plddt_q(self.mean_plddt_q(chain_idx))
            }
            _ => None,
        }
    }

    /// Returns `Some(min_plddt)` (`0..=100`) strictly when `chain_idx` belongs to a predicted
    /// dataset (`!src.is_experimental()`) with an annotated `pLDDT` score (`<= 100`).
    #[inline]
    #[must_use]
    pub const fn predicted_min_plddt_at(&self, chain_idx: usize) -> Option<u8> {
        match self.source(chain_idx) {
            Some(src) if !src.is_experimental() => {
                decode_predicted_plddt_q(self.min_plddt_q(chain_idx))
            }
            _ => None,
        }
    }

    /// Returns `Some(mean_bfactor_h)` (`1..=255` half-steps) strictly when `chain_idx` belongs to
    /// an experimental dataset (`src.is_experimental()`) with positive $B$-factor annotations.
    #[inline]
    #[must_use]
    pub const fn experimental_mean_bfactor_half_at(&self, chain_idx: usize) -> Option<u8> {
        match self.source(chain_idx) {
            Some(src) if src.is_experimental() => {
                let q = self.mean_plddt_q(chain_idx);
                if q == 0 { None } else { Some(q) }
            }
            _ => None,
        }
    }

    /// Returns `Some(max_bfactor_h)` (`1..=255` half-steps) strictly when `chain_idx` belongs to
    /// an experimental dataset (`src.is_experimental()`) with positive $B$-factor annotations.
    #[inline]
    #[must_use]
    pub const fn experimental_max_bfactor_half_at(&self, chain_idx: usize) -> Option<u8> {
        match self.source(chain_idx) {
            Some(src) if src.is_experimental() => {
                let q = self.min_plddt_q(chain_idx);
                if q == 0 { None } else { Some(q) }
            }
            _ => None,
        }
    }

    /// Returns `Some(mean_b_factor_ang_sq)` (`0.5..=127.5 Å²`) strictly on experimental chains
    /// with positive Debye-Waller $B$-factors (`None` on predicted and Solution NMR `0` chains).
    #[inline]
    #[must_use]
    pub fn experimental_mean_bfactor_at(&self, chain_idx: usize) -> Option<f32> {
        self.experimental_mean_bfactor_half_at(chain_idx)
            .and_then(dequantize_experimental_bfactor_half)
    }

    /// Returns `Some(max_b_factor_ang_sq)` (`0.5..=127.5 Å²`) strictly on experimental chains
    /// with positive Debye-Waller $B$-factors (`None` on predicted and Solution NMR `0` chains).
    #[inline]
    #[must_use]
    pub fn experimental_max_bfactor_at(&self, chain_idx: usize) -> Option<f32> {
        self.experimental_max_bfactor_half_at(chain_idx)
            .and_then(dequantize_experimental_bfactor_half)
    }

    /// Aggregates per-source chain counts in a single contiguous byte-array pass over
    /// `Structure3dColumnId::SourceKind`, ordered deterministically by descending `chain_count`
    /// and tie-broken by [`StructureSource::priority_rank`].
    #[must_use]
    pub fn summarize_sources(&self) -> Vec<crate::types::StructureSourceSummaryDto> {
        let mut counts = [0u64; 256];
        for &b in self.u8_columns[Structure3dColumnId::SourceKind.as_usize()] {
            counts[b as usize] += 1;
        }
        let mut out = Vec::new();
        for src in StructureSource::ALL {
            let cnt = counts[src.as_u8() as usize];
            if cnt > 0 {
                out.push((
                    src,
                    crate::types::StructureSourceSummaryDto::from_source(
                        src,
                        src.default_license_kind(),
                        cnt,
                    ),
                ));
            }
        }
        out.sort_by(|(sa, a), (sb, b)| {
            b.chain_count
                .cmp(&a.chain_count)
                .then_with(|| sa.priority_rank().cmp(&sb.priority_rank()))
        });
        out.into_iter().map(|(_, dto)| dto).collect()
    }

    /// Aggregates per-license chain counts in a single contiguous byte-array pass over
    /// `Structure3dColumnId::LicenseKind` (or derives them in $O(1)$ across `StructureSource::ALL`
    /// from [`Self::summarize_sources`] when `has_explicit_license_col` is false).
    #[must_use]
    pub fn summarize_licenses(&self) -> Vec<(LicenseKind, u64)> {
        let mut counts = [0u64; 256];
        if self.has_explicit_license_col {
            let lic_col = self.u8_columns[Structure3dColumnId::LicenseKind.as_usize()];
            let src_col = self.u8_columns[Structure3dColumnId::SourceKind.as_usize()];
            for (&raw_lic, &raw_src) in lic_col.iter().zip(src_col.iter()) {
                let effective = if raw_lic != 0 {
                    raw_lic
                } else {
                    StructureSource::from_u8(raw_src)
                        .unwrap_or(StructureSource::Custom)
                        .default_license_kind()
                        .as_u8()
                };
                counts[usize::from(effective)] += 1;
            }
        } else {
            for dto in self.summarize_sources() {
                counts[usize::from(dto.license_kind.as_u8())] += dto.chain_count;
            }
        }
        let mut out = Vec::new();
        for lic in LicenseKind::ALL {
            let cnt = counts[usize::from(lic.as_u8())];
            if cnt > 0 {
                out.push((lic, cnt));
            }
        }
        out
    }

    /// Returns the raw `LicenseKind` discriminant (`1..=255`) for `chain_idx`, transparently
    /// deriving from `source_kind` on legacy 6-column `.p3d` vaults (`license_col_offset == 0`).
    #[inline]
    #[must_use]
    pub const fn license_kind_raw(&self, chain_idx: usize) -> u8 {
        if self.has_explicit_license_col {
            let raw = self.u8_columns[Structure3dColumnId::LicenseKind.as_usize()][chain_idx];
            if raw != 0 {
                return raw;
            }
        }
        match self.source(chain_idx) {
            Some(src) => src.default_license_kind().as_u8(),
            None => 0,
        }
    }

    #[inline]
    #[must_use]
    pub const fn license_kind(&self, chain_idx: usize) -> Option<LicenseKind> {
        LicenseKind::from_raw(self.license_kind_raw(chain_idx))
    }

    #[inline]
    #[must_use]
    pub const fn helix_pct_q(&self, chain_idx: usize) -> u8 {
        self.u8_columns[Structure3dColumnId::HelixPct.as_usize()][chain_idx]
    }

    #[inline]
    #[must_use]
    pub const fn sheet_pct_q(&self, chain_idx: usize) -> u8 {
        self.u8_columns[Structure3dColumnId::SheetPct.as_usize()][chain_idx]
    }

    #[inline]
    #[must_use]
    pub const fn coil_pct_q(&self, chain_idx: usize) -> u8 {
        self.u8_columns[Structure3dColumnId::CoilPct.as_usize()][chain_idx]
    }

    #[inline]
    #[must_use]
    pub fn secondary_structure_pcts(&self, chain_idx: usize) -> (f32, f32, f32) {
        (
            f32::from(self.helix_pct_q(chain_idx)) * 0.5,
            f32::from(self.sheet_pct_q(chain_idx)) * 0.5,
            f32::from(self.coil_pct_q(chain_idx)) * 0.5,
        )
    }

    #[inline]
    #[must_use]
    pub const fn resolution_hundredths_at(&self, chain_idx: usize) -> u16 {
        self.resolution_hundredths[chain_idx]
    }

    #[inline]
    #[must_use]
    pub const fn resolution(&self, chain_idx: usize) -> Option<ExperimentalResolution> {
        ExperimentalResolution::from_hundredths(self.resolution_hundredths[chain_idx])
    }

    #[inline]
    #[must_use]
    pub const fn conf_count(&self, chain_idx: usize) -> u16 {
        self.conf_counts[chain_idx]
    }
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
        let lo = (len & 0xFFFF) as u16;
        let hi = (len >> 16) as u16;
        let hi_bytes = hi.to_le_bytes();
        (
            lo,
            [hi_bytes[0], hi_bytes[1], license.as_u8(), 0, 0, 0, 0, 0],
        )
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_soa_structure3d_and_cofactor_validated_view_parity() {
        let num_chains = 4usize;
        let cof_hdr = RawCofactorSubArenaHeader {
            magic: PV3D_COFACTOR_MAGIC,
            num_cofactors: 2,
            num_contact_chains: 2,
            total_chain_cofactors: 2,
            total_contact_positions: 2,
            bitmap_arena_byte_len: 0,
            reserved: 0,
        };
        let mut cofactor_raw = Vec::new();
        cofactor_raw.extend_from_slice(bytemuck::bytes_of(&cof_hdr));
        let codes = [
            CofactorCode::from_ascii_trimmed("HEM").expect("HEM"),
            CofactorCode::from_ascii_trimmed("ZN").expect("ZN"),
        ];
        cofactor_raw.extend_from_slice(bytemuck::cast_slice(&codes));
        cofactor_raw.extend_from_slice(bytemuck::cast_slice(&[0u32, 0, 0])); // cofactor_bitmap_offsets
        cofactor_raw.extend_from_slice(bytemuck::cast_slice(&[0u32, 2])); // contact_chain_ids
        cofactor_raw.extend_from_slice(bytemuck::cast_slice(&[0u32, 1, 2])); // chain_cofactor_offsets
        cofactor_raw.extend_from_slice(bytemuck::cast_slice(&[0u32, 1, 2])); // chain_pos_offsets
        cofactor_raw.extend_from_slice(bytemuck::cast_slice(&[1u16, 0])); // chain_cofactor_ids
        cofactor_raw.extend_from_slice(bytemuck::cast_slice(&[10u16, 42])); // chain_contact_positions
        let aligned_cof_len = (cofactor_raw.len() + 63) & !63;
        let mut cof_aligned: Vec<RawSoaStructure3dHeader> =
            vec![bytemuck::Zeroable::zeroed(); aligned_cof_len / 64];
        let cofactor_bytes: &mut [u8] = bytemuck::cast_slice_mut(&mut cof_aligned);
        cofactor_bytes[..cofactor_raw.len()].copy_from_slice(&cofactor_raw);

        let full_cof = CofactorSubArenaView::from_sub_slice(cofactor_bytes, num_chains)
            .expect("valid cofactor sub-arena");
        let fast_cof = CofactorSubArenaView::from_validated_sub_slice(cofactor_bytes, num_chains)
            .expect("valid fast cofactor sub-arena");
        assert_eq!(full_cof.cofactor_codes, fast_cof.cofactor_codes);
        assert_eq!(full_cof.contact_chain_ids, fast_cof.contact_chain_ids);
        assert!(
            CofactorSubArenaView::from_validated_sub_slice(cofactor_bytes, 2).is_none(),
            "Out-of-range contact_chain_id >= expected_num_chains must be rejected"
        );

        let col_stride = aligned_p3d_u8_col_byte_len(num_chains);
        let hdr_len = core::mem::size_of::<RawSoaStructure3dHeader>();
        let u16_stride = aligned_p3d_u16_col_byte_len(num_chains);
        let mut u8_col_offsets = [0u32; Structure3dColumnId::BASE_U8_COL_COUNT];
        for (i, slot) in u8_col_offsets.iter_mut().enumerate() {
            *slot = u32::try_from(hdr_len + i * col_stride).expect("fits");
        }
        let resolution_offset = u32::try_from(hdr_len + 6 * col_stride).expect("fits");
        let conf_count_offset = u32::try_from(hdr_len + 6 * col_stride + u16_stride).expect("fits");
        let license_col_offset =
            u32::try_from(hdr_len + 6 * col_stride + 2 * u16_stride).expect("fits");
        let cof_off = expected_soa_structure3d_byte_len(num_chains);
        let total_len = cof_off + cofactor_bytes.len();
        let mut buf_aligned: Vec<RawSoaStructure3dHeader> =
            vec![bytemuck::Zeroable::zeroed(); total_len.div_ceil(64)];
        let buf: &mut [u8] = &mut bytemuck::cast_slice_mut(&mut buf_aligned)[..total_len];
        let hdr = RawSoaStructure3dHeader {
            magic: PV3D_SOA_MAGIC,
            num_chains: num_chains as u64,
            u8_col_offsets,
            resolution_offset,
            conf_count_offset,
            license_col_offset,
            cofactor_arena_offset: u32::try_from(cof_off).expect("fits"),
            cofactor_index_byte_len: u32::try_from(cofactor_bytes.len()).expect("fits"),
            gap_arena_offset: 0,
        };
        buf[..hdr_len].copy_from_slice(bytemuck::bytes_of(&hdr));
        buf[cof_off..cof_off + cofactor_bytes.len()].copy_from_slice(cofactor_bytes);

        let v_full = SoaStructure3dView::from_bytes(buf, num_chains).expect("from_bytes");
        let v_fast = SoaStructure3dView::from_validated_bytes(buf, num_chains)
            .expect("from_validated_bytes");
        assert_eq!(v_full.num_chains(), v_fast.num_chains());
        assert_eq!(
            v_full.cofactors.contact_chain_ids,
            v_fast.cofactors.contact_chain_ids
        );
        assert_eq!(
            v_full.summarize_licenses(),
            vec![(LicenseKind::Cc0PublicDomain, 4)],
            "Unannotated license column bytes (0) must fall back to source default (WwPdb -> CC0-1.0)"
        );
    }

    fn build_modality_test_soa_fixture() -> (Vec<RawSoaStructure3dHeader>, usize, usize) {
        use crate::column_stats::{ColumnCdf256, P3dColumnStats, p3d_joint_quality_histogram_bins};

        let num_chains = 5usize;
        let col_stride = aligned_p3d_u8_col_byte_len(num_chains);
        let hdr_len = core::mem::size_of::<RawSoaStructure3dHeader>();
        let u16_stride = aligned_p3d_u16_col_byte_len(num_chains);
        let mut u8_col_offsets = [0u32; Structure3dColumnId::BASE_U8_COL_COUNT];
        for (i, slot) in u8_col_offsets.iter_mut().enumerate() {
            *slot = u32::try_from(hdr_len + i * col_stride).expect("fits");
        }
        let resolution_offset = u32::try_from(hdr_len + 6 * col_stride).expect("fits");
        let conf_count_offset = u32::try_from(hdr_len + 6 * col_stride + u16_stride).expect("fits");
        let license_col_offset =
            u32::try_from(hdr_len + 6 * col_stride + 2 * u16_stride).expect("fits");
        let base_soa_len = expected_soa_structure3d_byte_len(num_chains);
        let stats_bytes_len = core::mem::size_of::<RawP3dColumnStats>();
        let full_len = base_soa_len + stats_bytes_len;

        let mut aligned_words: Vec<RawSoaStructure3dHeader> =
            vec![bytemuck::Zeroable::zeroed(); full_len.div_ceil(64)];
        let raw_buf: &mut [u8] = &mut bytemuck::cast_slice_mut(&mut aligned_words)[..full_len];
        let hdr = RawSoaStructure3dHeader {
            magic: PV3D_SOA_MAGIC,
            num_chains: num_chains as u64,
            u8_col_offsets,
            resolution_offset,
            conf_count_offset,
            license_col_offset,
            cofactor_arena_offset: 0,
            cofactor_index_byte_len: 0,
            gap_arena_offset: 0,
        };
        raw_buf[..hdr_len].copy_from_slice(bytemuck::bytes_of(&hdr));
        let col0 = [37u8, 170, 0, 92, UNANNOTATED_PLDDT_SENTINEL];
        let col1 = [90u8, 220, 0, 68, UNANNOTATED_PLDDT_SENTINEL];
        let col2 = [
            StructureSource::WwPdb.as_u8(),
            StructureSource::WwPdb.as_u8(),
            StructureSource::WwPdb.as_u8(),
            StructureSource::AfdbSwissProt.as_u8(),
            StructureSource::Custom.as_u8(),
        ];
        raw_buf[u8_col_offsets[0] as usize..u8_col_offsets[0] as usize + num_chains]
            .copy_from_slice(&col0);
        raw_buf[u8_col_offsets[1] as usize..u8_col_offsets[1] as usize + num_chains]
            .copy_from_slice(&col1);
        raw_buf[u8_col_offsets[2] as usize..u8_col_offsets[2] as usize + num_chains]
            .copy_from_slice(&col2);

        let mut stats = P3dColumnStats::EMPTY;
        let mut mean_plddt_h = [0u16; 256];
        let mut min_plddt_h = [0u16; 256];
        let mut mean_bf_h = [0u16; 256];
        let mut max_bf_h = [0u16; 256];
        let mut helix_h = [0u16; 256];
        for (is_exp, c0, c1, count) in [(true, 40u8, 60u8, 140usize), (false, 90, 75, 860)] {
            let (mp, mnp, mb, mxb) = p3d_joint_quality_histogram_bins(is_exp, c0, c1);
            for _ in 0..count {
                mean_plddt_h[usize::from(mp)] += 1;
                min_plddt_h[usize::from(mnp)] += 1;
                mean_bf_h[usize::from(mb)] += 1;
                max_bf_h[usize::from(mxb)] += 1;
                helix_h[80] += 1;
            }
        }
        stats.u8_col_cdf[0] = ColumnCdf256::from_histogram(&mean_plddt_h);
        stats.u8_col_cdf[1] = ColumnCdf256::from_histogram(&min_plddt_h);
        stats.u8_col_cdf[3] = ColumnCdf256::from_histogram(&helix_h);
        stats.mean_bfactor_cdf = ColumnCdf256::from_histogram(&mean_bf_h);
        stats.max_bfactor_cdf = ColumnCdf256::from_histogram(&max_bf_h);
        raw_buf[base_soa_len..full_len]
            .copy_from_slice(bytemuck::bytes_of(&RawP3dColumnStats::from_stats(stats)));
        (aligned_words, num_chains, base_soa_len)
    }

    #[test]
    fn test_soa_section4_tail_bounds_and_modality_simd_parity() {
        let (aligned_words, num_chains, base_soa_len) = build_modality_test_soa_fixture();
        let full_len = base_soa_len + core::mem::size_of::<RawP3dColumnStats>();
        let raw_buf: &[u8] = &bytemuck::cast_slice(&aligned_words)[..full_len];

        let view_no_tail =
            SoaStructure3dView::from_bytes(&raw_buf[..base_soa_len], num_chains).expect("0 tail");
        assert!(view_no_tail.column_stats().is_none());
        let view_legacy_tail = SoaStructure3dView::from_bytes(
            &raw_buf[..base_soa_len + LEGACY_RAW_P3D_COLUMN_STATS_BYTES],
            num_chains,
        )
        .expect("5184 legacy tail");
        assert!(view_legacy_tail.column_stats().is_none());
        assert!(
            SoaStructure3dView::from_bytes(&raw_buf[..base_soa_len + 64], num_chains).is_none(),
            "Corrupt/unexpected Section 4 tail length must fail closed"
        );

        let view = SoaStructure3dView::from_bytes(raw_buf, num_chains).expect("6208 tail");
        assert!(view.column_stats().is_some());
        assert_eq!(view.predicted_mean_plddt_at(0), None);
        assert_eq!(view.experimental_mean_bfactor_at(0), Some(18.5));
        assert_eq!(view.experimental_mean_bfactor_at(2), None);
        assert_eq!(view.predicted_mean_plddt_at(3), Some(92));
        assert_eq!(view.predicted_mean_plddt_at(4), None);

        let pred_plddt80 = CompiledStructure3dPredicate::from_u8_domain_with_modality(
            Structure3dColumnId::MeanPlddt,
            P3dQualityModality::PredictedOnly,
            0,
            100,
            |q| q >= 80,
        );
        assert_eq!(
            pred_plddt80.evaluate_soa_chunk64(&view, 0, num_chains),
            1u64 << 3
        );
        for i in 0..num_chains {
            assert_eq!(pred_plddt80.evaluate_chain(&view, i), i == 3);
        }

        let pred_bf_le40 = CompiledStructure3dPredicate::from_u8_domain_with_modality(
            Structure3dColumnId::MeanPlddt,
            P3dQualityModality::ExperimentalNonZero,
            1,
            255,
            |q| f32::from(q) * 0.5 <= 40.0,
        );
        assert_eq!(
            pred_bf_le40.evaluate_soa_chunk64(&view, 0, num_chains),
            1u64 << 0
        );
        for i in 0..num_chains {
            assert_eq!(pred_bf_le40.evaluate_chain(&view, i), i == 0);
        }

        let pred_helix =
            CompiledStructure3dPredicate::from_u8_domain(Structure3dColumnId::HelixPct, 200, |q| {
                f32::from(q) * 0.5 >= 20.0
            });
        assert_eq!(pred_bf_le40.est_survival_permille(view.column_stats()), 140);
        assert_eq!(pred_helix.est_survival_permille(view.column_stats()), 1000);
    }

    #[test]
    fn test_polymer_gap_sub_arena_and_canonical_domain_translation() {
        let gaps = [PolymerGapRun::new(56, 14)];
        // Modeled: 25..=80 (r = 0..=55), missing loop 81..=94 (14 aa), 95..=120 (r = 56..=81)
        assert_eq!(polymer_offset_0based_slice(&gaps, 0), 0);
        assert_eq!(polymer_offset_0based_slice(&gaps, 55), 55);
        assert_eq!(polymer_offset_0based_slice(&gaps, 56), 70);
        assert_eq!(polymer_offset_0based_slice(&gaps, 81), 95);
        assert_eq!(polymer_span_len_slice(&gaps, 82), 96);
        assert_eq!(polymer_sep_slice(&gaps, 55, 56), 15);
        assert!(has_gap_run_at_slice(&gaps, 56));
        assert!(!has_gap_run_at_slice(&gaps, 55));

        assert_eq!(
            translate_canonical_1based_exact(24, 82, &gaps, 95, 120),
            Some(56..82)
        );
        assert_eq!(
            translate_canonical_1based_exact(24, 82, &gaps, 95, 106),
            Some(56..68)
        );
        assert_eq!(
            translate_canonical_1based_exact(24, 82, &gaps, 25, 80),
            Some(0..56)
        );
        assert_eq!(
            translate_canonical_1based_exact(24, 82, &gaps, 25, 120),
            None,
            "Domain spanning missing internal loop must not claim exact 1:1 span"
        );
        assert_eq!(
            translate_canonical_1based_modeled_subspan(24, 82, &gaps, 25, 120),
            Some(0..82)
        );
        assert_eq!(
            translate_canonical_1based_modeled_subspan(24, 82, &gaps, 85, 120),
            Some(56..82)
        );
        assert_eq!(
            translate_canonical_1based_modeled_subspan(24, 82, &gaps, 82, 90),
            None
        );
        assert_eq!(
            translate_canonical_1based_modeled_subspan(24, 82, &gaps, 200, 250),
            None
        );

        let mut raw = Vec::new();
        let raw_unpadded_len = core::mem::size_of::<RawPolymerGapSubArenaHeader>() + 4 + 8 + 4;
        let padded_len = (raw_unpadded_len + 63) & !63;
        let gap_hdr = RawPolymerGapSubArenaHeader {
            magic: PV3D_GAP_MAGIC,
            num_gapped_chains: 1,
            total_gap_runs: 1,
            padded_byte_len: u32::try_from(padded_len).expect("fits"),
            reserved: [0; 3],
        };
        raw.extend_from_slice(bytemuck::bytes_of(&gap_hdr));
        raw.extend_from_slice(bytemuck::cast_slice(&[2u32]));
        raw.extend_from_slice(bytemuck::cast_slice(&[0u32, 1]));
        raw.extend_from_slice(bytemuck::cast_slice(&gaps));
        raw.resize(padded_len, 0);
        let mut aligned_words: Vec<RawSoaStructure3dHeader> =
            vec![bytemuck::Zeroable::zeroed(); padded_len / 64];
        bytemuck::cast_slice_mut::<_, u8>(&mut aligned_words).copy_from_slice(&raw);
        let sub_bytes: &[u8] = bytemuck::cast_slice(&aligned_words);
        let gv = PolymerGapSubArenaView::from_sub_slice(sub_bytes, 4).expect("valid gap sub-arena");
        assert!(gv.present);
        assert_eq!(gv.gap_chain_ids, &[2]);
        assert_eq!(gv.gap_runs, &gaps);
        assert!(PolymerGapSubArenaView::from_sub_slice(sub_bytes, 2).is_none());
    }
}
