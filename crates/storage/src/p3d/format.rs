//! `.p3d` Binary Layout, Zero-Copy Pinned Index View & Cross-Table Join ADTs (`pvault_storage::p3d::format`).

use crate::format::{
    HEADER_PAGE_BYTES, IntegrityPolicy, cast_validated_pod_section, compute_sidecar_header_crc32c,
    slice_validated_section, validate_section0_provenance_block,
};
use crate::syncmer_index::SyncmerIndexView;
use core::num::NonZeroU16;
use pvault_3d::SpatialConservationSummaryDto;
use pvault_3d::conf_delta::ConformationDelta;
use pvault_3d::export::ExportTempFactorTrack;
use pvault_3d::hse::PerResidue3dQuality;
use pvault_3d::metrics::FoldSimilarityClass;
use pvault_3d::nerf::AnchoredTorsionFrame;
use pvault_3d::pdb_ingest::{quantize_chain_quality, recompute_quality_scalars_from_slice};
use pvault_codec::tables::FrozenStaticCdfTables;
use pvault_core::packed::packed_5bit_byte_len;
pub use pvault_core::types::RawP3dColumnStats;
use pvault_core::types::{
    Canonical, CanonicalPos1, CanonicalSpan0, CanonicalSpan1, CofactorCode, ConformationStateRole,
    ConstructSpan1, ExperimentalResolution, LicenseKind, ModelAtomSpan1, P3dChainId,
    P3dSectionKind, PROVENANCE_BLOCK_OFFSET, PV3D_SIDECAR_MAGIC, PolymerGapRun, ProvenanceView,
    RawConformationEntry, RawP3dChainEntry, RawSectionDescriptor, Residue,
    STATE3DI_CHECKPOINT_STRIDE, SeqHash64, SequenceTermini, SidecarHeader, SidecarKind,
    SoaStructure3dView, State3Di, StructureSource, TaxId, UNANNOTATED_PLDDT_SENTINEL,
    canonicalize_polymer_gap_runs, dequantize_experimental_bfactor_half,
    expected_legacy_soa_structure3d_byte_len, expected_soa_structure3d_byte_len,
    is_valid_soa_section4_tail_len, polymer_offset_0based_slice, translate_canonical_1based_exact,
    translate_canonical_1based_modeled_subspan,
};
use serde::{Deserialize, Serialize};

/// Stored 3D conformational ensemble for a sequence (`State 0` reference frame + `States 1..M` sparse deltas).
#[derive(Clone, Debug)]
pub struct StoredEnsemble3D {
    pub state0: AnchoredTorsionFrame,
    pub variant_deltas: Vec<ConformationDelta>,
}

impl StoredEnsemble3D {
    /// Materializes the [`AnchoredTorsionFrame`] for 0-based `state_idx` (`0` = `state0`, `1..=M` = `variant_deltas[state_idx - 1]`).
    pub fn materialize_frame(&self, state_idx: u16) -> anyhow::Result<AnchoredTorsionFrame> {
        if state_idx == 0 {
            return Ok(self.state0.clone());
        }
        let delta_idx = (state_idx as usize) - 1;
        let delta = self.variant_deltas.get(delta_idx).ok_or_else(|| {
            anyhow::anyhow!(
                "Conformation state {} out of range (0..={})",
                state_idx,
                self.variant_deltas.len()
            )
        })?;
        delta.apply(&self.state0)
    }
}

/// Validated 1-based canonical residue coordinate pair (`>= 1`) for local `NeRF` 3D contact/distance measurement (`INV-GEOM-PAIRS-1BASED-1`, `INV-GEOM-COORD-PROJECTION-1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResidueContactQuery {
    pub r1: CanonicalPos1,
    pub r2: CanonicalPos1,
}

impl ResidueContactQuery {
    #[inline]
    #[must_use]
    pub const fn new(r1: CanonicalPos1, r2: CanonicalPos1) -> Self {
        Self { r1, r2 }
    }

    /// Constructs a validated `1-based` canonical residue contact query (`r1 >= 1 && r2 >= 1`).
    #[inline]
    #[must_use]
    pub const fn from_1based(r1: u16, r2: u16) -> Option<Self> {
        match (CanonicalPos1::new(r1), CanonicalPos1::new(r2)) {
            (Some(p1), Some(p2)) => Some(Self { r1: p1, r2: p2 }),
            _ => None,
        }
    }
}

/// Local `NeRF` segment distance measurement for a single `1-based` canonical residue pair (`r1, r2`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ResidueContactMeasurementDto {
    pub r1: CanonicalPos1,
    pub r2: CanonicalPos1,
    pub anchor_blocks_decoded: [usize; 2],
    pub ca_ca_angstroms: f32,
    pub cb_cb_angstroms: f32,
    pub contact_8a: bool,
}

/// Conformational hinge comparison between State 0 and State 1 ($O(1)$ scalars only).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ConformationComparisonDto {
    pub compared_states: [usize; 2],
    pub active_hinge_residues: usize,
    pub backbone_rmsd_angstroms: f32,
    #[serde(default)]
    pub superposed_rmsd_angstroms: f32,
    #[serde(default)]
    pub tm_score: f32,
    #[serde(default)]
    pub fold_similarity_class: FoldSimilarityClass,
    #[serde(default)]
    pub global_lddt: f32,
    #[serde(default)]
    pub min_residue_lddt: f32,
}

/// Typed coordinate-projection and selector validation error for 3D geometry evaluation
/// (`INV-GEOM-COORD-PROJECTION-1`).
///
/// Propagates without masking through `VaultService` and short-circuits multi-vault `ByAccession`
/// loops on MCP and REST (`HTTP 400 BadRequest`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GeometryCoordError {
    /// Requested 1-based canonical residue position falls outside `[span_start_1based..=span_end_1based]`.
    OutOfCanonicalSpan {
        requested_1based: u16,
        span_start_1based: u16,
        span_end_1based: u16,
    },
    /// Requested 1-based canonical residue position lies inside an unmodeled missing-density
    /// `PolymerGapRun` `[gap_start_1based..=gap_end_1based]`.
    UnmodeledPolymerGap {
        requested_1based: u16,
        gap_start_1based: u16,
        gap_end_1based: u16,
    },
    /// Requested 1-based residue pair contains an invalid `0` coordinate.
    InvalidPairBounds { r1_1based: u16, r2_1based: u16 },
    /// Invalid or empty `.p3d` chain selector syntax.
    InvalidSelectorSyntax(String),
}

impl core::fmt::Display for GeometryCoordError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::OutOfCanonicalSpan {
                requested_1based,
                span_start_1based,
                span_end_1based,
            } => write!(
                f,
                "1-based canonical residue {requested_1based} is outside modeled canonical span {span_start_1based}..={span_end_1based}"
            ),
            Self::UnmodeledPolymerGap {
                requested_1based,
                gap_start_1based,
                gap_end_1based,
            } => write!(
                f,
                "1-based canonical residue {requested_1based} lies inside unmodeled polymer gap {gap_start_1based}..={gap_end_1based}"
            ),
            Self::InvalidPairBounds {
                r1_1based,
                r2_1based,
            } => write!(
                f,
                "Invalid 1-based residue pair ({r1_1based}, {r2_1based}): positions must be >= 1"
            ),
            Self::InvalidSelectorSyntax(sel) => {
                write!(f, "Invalid or empty .p3d chain selector '{sel}'")
            }
        }
    }
}

impl std::error::Error for GeometryCoordError {}

/// Complete 3D geometry & conformational flexibility report returned by `VaultService::measure_3d_geometry`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Geometry3dReportDto {
    pub seq_id: u32,
    pub accession: String,
    pub seq_len: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub canonical_span: Option<CanonicalSpan1>,
    pub anchor_stride: usize,
    pub pair_distances: Vec<ResidueContactMeasurementDto>,
    pub state3di_prefix_32: String,
    pub conformation_comparison: Option<ConformationComparisonDto>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spatial_conservation: Option<SpatialConservationSummaryDto<Canonical>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub bound_cofactors: Vec<String>,
    /// `1-based` canonical residue positions (`origin_0based + polymer_offset_0based(canon_gap_runs, atom_idx0) + 1`)
    /// on the resolved 3D chain within `<= 4.5 Å` of any bound cofactor (`INV-GEOM-COORD-PROJECTION-1`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cofactor_contact_positions: Vec<CanonicalPos1>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub constellation_matches: Vec<pvault_3d::ConstellationConstraintMatchDto<Canonical>>,
    /// Canonicalized polymer chain-break & missing-density runs (`1 <= atom_idx < seq_len`,
    /// omitted when empty) mapping `ModelAtomIdx0` indices onto polymer offsets (`INV-3D-4SURFACE-PARITY-7`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub polymer_gap_runs: Vec<PolymerGapRun>,
}

/// 8-byte magic signature identifying a `.p3d` v2.0 (`PVAULT32`) Columnar 3D Structural Sidecar (`INV-P3-SOA-3D`).
pub const P3D_MAGIC: [u8; 8] = *b"PVAULT32";

/// Current `.p3d` binary format version (`3`: multi-anchor `AnchoredTorsionFrame` v3 + `PV3DGAP1` sub-arena).
pub const P3D_VERSION: u8 = 3;

/// Byte offset inside Section 0 (`32 KiB`) where `RawP3dHeader` starts immediately after the 64-byte `SidecarHeader`.
pub const P3D_HEADER_OFFSET: usize = core::mem::size_of::<SidecarHeader>();

/// Flag bit 0 in `RawP3dHeader::flags` indicating 5-bit packed `Residue` sequences are available via the companion `core.p1d`.
pub const P3D_FLAG_HAS_PACKED_RESIDUES: u64 = 1 << 0;

/// Section 0 Fixed Header for a `.p3d` Structural Vault (`stored at offset 64 in a 32 KiB 4096B-aligned section`).
///
/// Preserves the exact byte offsets of `section_descriptors[0..6]` (`40..184`) and
/// `global_rans_cdfs` (`184..16696`), appending `syncmer_3di_descriptor` at offset `16696..16720`
/// (`INV-P3D-3DI-SYNCMER-SHORTLIST-1`).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RawP3dHeader {
    pub magic: [u8; 8],
    pub version: u8,
    pub pad: [u8; 7],
    pub flags: u64,
    pub num_chains: u64,
    pub num_conformations: u64,
    pub section_descriptors: [RawSectionDescriptor; P3dSectionKind::PRIMARY_DESCRIPTOR_COUNT],
    pub global_rans_cdfs: FrozenStaticCdfTables,
    pub syncmer_3di_descriptor: RawSectionDescriptor,
}

const _: () =
    assert!(P3D_HEADER_OFFSET + core::mem::size_of::<RawP3dHeader>() <= PROVENANCE_BLOCK_OFFSET);

impl RawP3dHeader {
    /// Byte length of legacy `6`-section `RawP3dHeader` without `syncmer_3di_descriptor`.
    pub const LEGACY_BYTE_LEN: usize =
        core::mem::size_of::<Self>() - core::mem::size_of::<RawSectionDescriptor>();

    #[inline]
    #[must_use]
    pub const fn descriptor(&self, kind: P3dSectionKind) -> &RawSectionDescriptor {
        match kind {
            P3dSectionKind::Syncmer3DiIndex => &self.syncmer_3di_descriptor,
            _ => &self.section_descriptors[kind.as_usize()],
        }
    }

    #[inline]
    pub const fn descriptor_mut(&mut self, kind: P3dSectionKind) -> &mut RawSectionDescriptor {
        match kind {
            P3dSectionKind::Syncmer3DiIndex => &mut self.syncmer_3di_descriptor,
            _ => &mut self.section_descriptors[kind.as_usize()],
        }
    }
}

/// 64-byte Tail Footer appended at the end of a `.p3d` file.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RawP3dFooter {
    pub magic: [u8; 8],
    pub index_total_bytes: u64,
    pub num_chains: u64,
    pub num_conformations: u64,
    pub header_crc32c: u32,
    pub footer_crc32c: u32,
    pub reserved: [u8; 24],
}

const _: () = assert!(core::mem::size_of::<RawP3dFooter>() == 64);

/// Byte prefix length of [`RawP3dFooter`] covered by `footer_crc32c` (`offset_of!(RawP3dFooter, footer_crc32c)`).
pub const RAW_P3D_FOOTER_CRC_BYTES: usize = core::mem::offset_of!(RawP3dFooter, footer_crc32c);
const _: () = assert!(RAW_P3D_FOOTER_CRC_BYTES == 36);

/// Computes the Section 0 Header CRC32C for a `RawP3dHeader` with `section_descriptors[0].crc32c` zeroed.
///
/// Honors `section_descriptors[0].byte_len` when set to `LEGACY_BYTE_LEN` (`16,688` bytes) for
/// backwards compatibility with pre-existing `6`-section `.p3d` vaults.
#[must_use]
pub fn compute_p3d_header_crc32c(header: &RawP3dHeader) -> u32 {
    let mut copy = *header;
    let recorded_len = usize::try_from(copy.descriptor(P3dSectionKind::Header).byte_len).ok();
    copy.descriptor_mut(P3dSectionKind::Header).crc32c = 0;
    let raw_bytes = bytemuck::bytes_of(&copy);
    let active_len = if recorded_len == Some(RawP3dHeader::LEGACY_BYTE_LEN) {
        RawP3dHeader::LEGACY_BYTE_LEN
    } else {
        raw_bytes.len()
    };
    crc32c::crc32c(&raw_bytes[..active_len])
}

/// Closed sum type specifying how a 1D sequence queries the orthogonal `.p3d` Structural Vault.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum CrossTableJoinKey<'a> {
    /// Content-addressed 64-bit sequence hash match (`O(log N)` binary search over `ChainJoinDir`).
    BySeqHash(SeqHash64),
    /// Content-addressed 64-bit sequence hash match restricted to an overlapping `CanonicalSpan0`.
    BySeqHashAndSpan {
        hash: SeqHash64,
        span: CanonicalSpan0,
    },
    /// Front-coded accession lookup (`O(log(N/128))`) via `.p3d` Section 4 (`ChainMetadataArena`).
    ByAccession(&'a str),
}

/// Closed selector for resolving a `.p3d` chain at REST/CLI/service boundaries.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum P3dChainSelector<'a> {
    ByChainId(P3dChainId),
    ByAccession(&'a str),
}

const _: () = assert!(core::mem::size_of::<P3dChainSelector<'_>>() == 16);

impl<'a> P3dChainSelector<'a> {
    /// Parses a borrowed `.p3d` chain selector (`"chain_0"`, `"0"`, `"Q14118"`, `"DAG1_HUMAN/493-596"`).
    #[must_use]
    pub fn parse(raw: &'a str) -> Option<Self> {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.len() > 128 {
            return None;
        }
        let num_str = trimmed
            .strip_prefix("chain_")
            .or_else(|| trimmed.strip_prefix("CHAIN_"))
            .unwrap_or(trimmed);
        if num_str.bytes().all(|b| b.is_ascii_digit()) {
            let raw_id = num_str.parse::<u32>().ok()?;
            let cid = P3dChainId::new(raw_id)?;
            Some(Self::ByChainId(cid))
        } else {
            Some(Self::ByAccession(trimmed))
        }
    }

    /// Returns the raw selector string representation for accession/slice resolution.
    #[inline]
    #[must_use]
    pub const fn as_accession_str(self) -> Option<&'a str> {
        match self {
            Self::ByChainId(_) => None,
            Self::ByAccession(s) => Some(s),
        }
    }
}

/// Returns `true` if `s` ends with a PDB/mmCIF coordinate file extension (`.pdb`, `.cif`,
/// `.mmcif`, `.ent`, or `.gz` wrapping one of them, case-insensitive).
#[must_use]
pub fn has_structure_file_extension(s: &str) -> bool {
    let p = std::path::Path::new(s);
    let Some(ext) = p.extension().and_then(std::ffi::OsStr::to_str) else {
        return false;
    };
    if ext.eq_ignore_ascii_case("pdb")
        || ext.eq_ignore_ascii_case("cif")
        || ext.eq_ignore_ascii_case("mmcif")
        || ext.eq_ignore_ascii_case("ent")
    {
        return true;
    }
    ext.eq_ignore_ascii_case("gz")
        && p.file_stem()
            .and_then(|st| std::path::Path::new(st).extension())
            .and_then(std::ffi::OsStr::to_str)
            .is_some_and(|se| {
                se.eq_ignore_ascii_case("pdb")
                    || se.eq_ignore_ascii_case("cif")
                    || se.eq_ignore_ascii_case("mmcif")
                    || se.eq_ignore_ascii_case("ent")
            })
}

fn write_u16_decimal_stack(buf: &mut [u8], mut n: u16) -> Option<usize> {
    let mut tmp = [0u8; 5];
    let mut len = 0usize;
    if n == 0 {
        tmp[0] = b'0';
        len = 1;
    } else {
        while n > 0 {
            tmp[len] = b'0' + u8::try_from(n % 10).unwrap_or(0);
            n /= 10;
            len += 1;
        }
    }
    if len > buf.len() {
        return None;
    }
    for i in 0..len {
        buf[i] = tmp[len - 1 - i];
    }
    Some(len)
}

/// Zero-allocation stack-only decomposition of an `AlphaFold` DB model selector
/// (`AF-<AC>-F<digits>[-model_v<digits>][/s1-e1]`, `INV-3DI-QUERY-NO-SILENT-ID-FALLBACK-2`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct AfdbModelSelector<'a> {
    pub ac: &'a str,
    pub fragment_num: u16,
    pub domain_range_1based: Option<(NonZeroU16, NonZeroU16)>,
}

impl<'a> AfdbModelSelector<'a> {
    /// Parses `AF-<AC>-F<digits>[-model_v<digits>][/s1-e1]` in $O(|\text{raw}|)$ without regexes
    /// or heap allocation, leaving coordinate file paths (`.pdb`, `.cif`, `.mmcif`, `.ent`, `\\`,
    /// multi-slash paths) untouched (`None`).
    #[must_use]
    pub fn parse(raw: &'a str) -> Option<Self> {
        let trimmed = raw.trim();
        if trimmed.len() < 6
            || trimmed.len() > 128
            || trimmed.contains('\\')
            || has_structure_file_extension(trimmed)
        {
            return None;
        }
        let (stem, domain_range_1based) = match trimmed.rsplit_once('/') {
            Some((prefix, range_str)) => {
                if prefix.contains('/') {
                    return None;
                }
                let (s_str, e_str) = range_str.split_once('-')?;
                let s = s_str.parse::<u16>().ok().and_then(NonZeroU16::new)?;
                let e = e_str.parse::<u16>().ok().and_then(NonZeroU16::new)?;
                if s > e {
                    return None;
                }
                (prefix, Some((s, e)))
            }
            None => (trimmed, None),
        };
        let (has_af_prefix, after_af) =
            if stem.len() >= 6 && stem.as_bytes()[..3].eq_ignore_ascii_case(b"AF-") {
                (true, &stem[3..])
            } else {
                (false, stem)
            };
        let without_model = match after_af.rsplit_once('-') {
            Some((lhs, rhs))
                if rhs.len() > 7
                    && rhs.as_bytes()[..7].eq_ignore_ascii_case(b"model_v")
                    && rhs.as_bytes()[7..].iter().all(u8::is_ascii_digit) =>
            {
                lhs
            }
            _ => after_af,
        };
        let (ac, frag_part) = without_model.rsplit_once('-')?;
        if has_af_prefix {
            if ac.is_empty() || ac.len() > 24 || !ac.bytes().all(|b| b.is_ascii_alphanumeric()) {
                return None;
            }
        } else if !crate::pdom::is_canonical_uniprot_accession(ac) {
            return None;
        }
        if frag_part.len() < 2
            || !matches!(frag_part.as_bytes()[0], b'F' | b'f')
            || !frag_part.as_bytes()[1..].iter().all(u8::is_ascii_digit)
        {
            return None;
        }
        let fragment_num = frag_part[1..].parse::<u16>().ok()?;
        if fragment_num == 0 {
            return None;
        }
        Some(Self {
            ac,
            fragment_num,
            domain_range_1based,
        })
    }

    /// Formats uppercase `"AF-<AC>-F<N>"` into a caller-supplied 32-byte stack buffer.
    #[inline]
    pub fn format_literal_afdb_key(self, buf: &mut [u8; 32]) -> Option<&str> {
        let needed_prefix = 3usize.checked_add(self.ac.len())?.checked_add(2)?;
        if needed_prefix >= buf.len() {
            return None;
        }
        buf[0] = b'A';
        buf[1] = b'F';
        buf[2] = b'-';
        for (dst, src) in buf[3..3 + self.ac.len()].iter_mut().zip(self.ac.bytes()) {
            *dst = src.to_ascii_uppercase();
        }
        buf[3 + self.ac.len()] = b'-';
        buf[4 + self.ac.len()] = b'F';
        let digits_len = write_u16_decimal_stack(&mut buf[needed_prefix..], self.fragment_num)?;
        core::str::from_utf8(&buf[..needed_prefix + digits_len]).ok()
    }

    /// Formats uppercase `"<AC>-F<N>"` into a caller-supplied 32-byte stack buffer for any `N >= 1`.
    #[inline]
    pub fn format_bare_afdb_key(self, buf: &mut [u8; 32]) -> Option<&str> {
        let needed_prefix = self.ac.len().checked_add(2)?;
        if needed_prefix >= buf.len() {
            return None;
        }
        for (dst, src) in buf[..self.ac.len()].iter_mut().zip(self.ac.bytes()) {
            *dst = src.to_ascii_uppercase();
        }
        buf[self.ac.len()] = b'-';
        buf[self.ac.len() + 1] = b'F';
        let digits_len = write_u16_decimal_stack(&mut buf[needed_prefix..], self.fragment_num)?;
        core::str::from_utf8(&buf[..needed_prefix + digits_len]).ok()
    }

    /// Formats uppercase `"<AC>-F<N>"` into a caller-supplied 32-byte stack buffer when `N >= 2`.
    #[inline]
    pub fn format_tile_key(self, buf: &mut [u8; 32]) -> Option<&str> {
        if self.fragment_num < 2 {
            return None;
        }
        self.format_bare_afdb_key(buf)
    }

    /// Formats uppercase `"<AC>"` into a caller-supplied 32-byte stack buffer when `N == 1`.
    #[inline]
    pub fn format_canonical_ac(self, buf: &mut [u8; 32]) -> Option<&str> {
        if self.fragment_num != 1 || self.ac.len() > buf.len() {
            return None;
        }
        for (dst, src) in buf[..self.ac.len()].iter_mut().zip(self.ac.bytes()) {
            *dst = src.to_ascii_uppercase();
        }
        core::str::from_utf8(&buf[..self.ac.len()]).ok()
    }
}

/// Closed sum type identifying where `VaultService` resolved a 3D conformational ensemble (`INV-AUTHENTIC-3D-ONLY`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum EnsembleResolutionSource {
    /// Cross-table join against an orthogonal `.p3d` Structural Vault (`chain_id`).
    LinkedStructureVault { chain_id: P3dChainId },
}

const _: () = assert!(core::mem::size_of::<EnsembleResolutionSource>() == 4);
const _: () = assert!(core::mem::size_of::<Option<EnsembleResolutionSource>>() == 4);

/// Closed filter for `.p3d` structural template origin (`INV-CF-EXP-TEMPLATES-3`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum P3dSourceFilter {
    /// Include all `.p3d` conformations (`WwPdb`, `Scope40`, `AfdbSwissProt`, `AfdbProteome`, etc.).
    #[default]
    AllSources = 0,
    /// Restrict strictly to experimental structural biology entries (`StructureSource::WwPdb` and `StructureSource::Scope40`).
    ExperimentalOnly = 1,
}

impl P3dSourceFilter {
    #[inline]
    #[must_use]
    pub const fn accepts(self, src: Option<StructureSource>) -> bool {
        match self {
            Self::AllSources => true,
            Self::ExperimentalOnly => match src {
                Some(s) => s.is_experimental(),
                None => false,
            },
        }
    }
}

/// Variant conformation state (`States 1..M`) attached to a `P3dChainInput`.
#[derive(Clone, Debug)]
pub struct P3dVariantInput {
    pub delta: ConformationDelta,
    pub condition_dict_id: u16,
    pub source: StructureSource,
    /// Modality-tagged scalar quality matching Section 4 Column `0` (`0..=100` predicted `mean_plddt`,
    /// `255` unannotated predicted, `0` unannotated/NMR experimental, `1..=255` positive `0.5 Å²` `mean_bfactor_h`).
    pub mean_quality_q: u8,
}

/// Complete domain input record for adding a 3D structural chain to [`StructureVaultWriter`].
#[derive(Clone, Debug)]
pub struct P3dChainInput {
    pub accession: String,
    pub secondary_accession: Option<String>,
    pub description: String,
    pub tax_id: Option<TaxId>,
    pub residues: Vec<Residue>,
    pub span: CanonicalSpan0,
    pub resolution: Option<ExperimentalResolution>,
    pub source: StructureSource,
    /// Modality-tagged Section 4 Column `0` scalar (`mean_plddt_q` in `0..=100` or `255` for predicted;
    /// `mean_bfactor_h` in `0..=255` for experimental).
    pub col0_quality_q: u8,
    /// Modality-tagged Section 4 Column `1` worst-case scalar (`min_plddt_q` in `0..=100` or `255` for predicted;
    /// `max_bfactor_h` in `0..=255` for experimental).
    pub col1_worst_quality_q: u8,
    pub states_3di: Vec<State3Di>,
    pub state0_frame: AnchoredTorsionFrame,
    pub variants: Vec<P3dVariantInput>,
    pub bound_cofactors: Vec<CofactorCode>,
    pub cofactor_contact_positions: Vec<u16>,
}

impl P3dChainInput {
    /// Computes the canonical `SeqHash64` for this chain's ungapped `residues`.
    #[inline]
    #[must_use]
    pub fn seq_hash(&self) -> SeqHash64 {
        SeqHash64::compute(&self.residues)
    }
}

/// Decoded metadata and conformational ensemble resolved from a `.p3d` chain (`INV-P3D-PER-RESIDUE-CONFIDENCE`).
#[derive(Clone, Debug)]
pub struct ResolvedP3dChain {
    pub chain_id: P3dChainId,
    pub accession: String,
    pub secondary_accession: Option<String>,
    pub description: String,
    pub tax_id: Option<TaxId>,
    pub seq_hash: SeqHash64,
    pub span: CanonicalSpan0,
    pub full_chain_len: u16,
    /// Biological N/C-terminus intactness resolved from `companion_p1d` (`INV-TERMINUS-PROVENANCE-1`).
    pub termini: SequenceTermini,
    /// Annotated predicted chain `mean_plddt` (`0..=100`); `None` for experimental and coordinate-only (`255`) chains.
    pub mean_plddt: Option<u8>,
    /// Annotated experimental chain `mean_b_factor` ($\text{\AA}^2$); `None` for predicted and Solution NMR (`0`) chains.
    pub mean_b_factor: Option<f32>,
    pub col0_quality_q: u8,
    pub col1_worst_quality_q: u8,
    pub resolution: Option<ExperimentalResolution>,
    pub source: StructureSource,
    pub license: LicenseKind,
    pub residues: Vec<Residue>,
    pub state_roles: Vec<ConformationStateRole>,
    pub states_3di: Vec<State3Di>,
    pub ensemble: StoredEnsemble3D,
    pub bound_cofactors: Vec<CofactorCode>,
    pub cofactor_contact_positions: Vec<u16>,
}

impl ResolvedP3dChain {
    /// Slices this resolved chain to a 0-based sub-range `range`, preserving `full_chain_len`
    /// and recomputing modality-pure domain scalars (`mean_plddt` / `mean_b_factor`) from the
    /// sliced `state0.quality_q` sub-range when present so cropped disordered tails never
    /// contaminate sub-domain summaries (`INV-P3D-PER-RESIDUE-CONFIDENCE`).
    pub fn slice_to_range(&mut self, range: core::ops::Range<usize>) -> bool {
        let full_len = self.span.len();
        if range.start >= range.end || range.end > full_len || self.residues.len() != full_len {
            return false;
        }
        let slice_len = range.end - range.start;

        let Ok((sliced_residues, sliced_state0)) = self
            .ensemble
            .state0
            .slice_domain(&self.residues, range.clone())
        else {
            return false;
        };
        let Ok(len_u16) = u16::try_from(slice_len) else {
            return false;
        };
        let start_offset_u32 = self.ensemble.state0.polymer_offset_0based(range.start);
        let Ok(start_offset_u16) = u16::try_from(start_offset_u32) else {
            return false;
        };
        let Some(start_pos) = self.span.start().get().checked_add(start_offset_u16) else {
            return false;
        };
        let Some(new_span) = CanonicalSpan0::from_raw(start_pos, len_u16) else {
            return false;
        };
        self.termini = self
            .termini
            .slice_subrange(range.start, range.end, full_len);
        self.span = new_span;
        self.residues = sliced_residues;
        if self.states_3di.len() >= range.end {
            self.states_3di = self.states_3di[range.clone()].to_vec();
        }
        let start_u16 = u16::try_from(range.start).unwrap_or(0);
        let end_u16 = u16::try_from(range.end).unwrap_or(0);
        self.cofactor_contact_positions = self
            .cofactor_contact_positions
            .iter()
            .copied()
            .filter(|&pos| pos >= start_u16 && pos < end_u16)
            .map(|pos| pos - start_u16)
            .collect();
        self.ensemble.state0 = sliced_state0;
        if !self.ensemble.state0.quality_q.is_empty() {
            let is_exp = self.source.is_experimental();
            let (dom_plddt, dom_bfactor) =
                recompute_quality_scalars_from_slice(&self.ensemble.state0.quality_q, is_exp);
            self.mean_plddt = dom_plddt;
            self.mean_b_factor = dom_bfactor;
            if is_exp {
                let raw_b: Vec<f32> = self
                    .ensemble
                    .state0
                    .quality_q
                    .iter()
                    .map(|&q| dequantize_experimental_bfactor_half(q).unwrap_or(0.0))
                    .collect();
                let qq = quantize_chain_quality(&raw_b, None, true);
                self.col0_quality_q = qq.col0_mean_q;
                self.col1_worst_quality_q = qq.col1_worst_q;
            } else {
                self.col0_quality_q = dom_plddt.unwrap_or(UNANNOTATED_PLDDT_SENTINEL);
                self.col1_worst_quality_q = self
                    .ensemble
                    .state0
                    .quality_q
                    .iter()
                    .copied()
                    .filter(|&q| q <= 100)
                    .min()
                    .unwrap_or(UNANNOTATED_PLDDT_SENTINEL);
            }
        }
        self.ensemble.variant_deltas.clear();
        self.state_roles.truncate(1);
        if let Some(first_role) = self.state_roles.first_mut() {
            *first_role = ConformationStateRole::ReferenceState0 {
                residue_len: new_span.len_nonzero(),
            };
        }
        true
    }

    /// Rebases `self.span` onto `origin_0based` (preserving `self.span.len()`) so expression-tag-trimmed
    /// chains report tag-free canonical coordinates (`INV-GEOM-COORD-PROJECTION-1`).
    #[inline]
    pub fn set_canonical_origin_0based(&mut self, origin_0based: u16) -> bool {
        let Some(new_span) = CanonicalSpan0::from_raw(origin_0based, self.span.len_u16()) else {
            return false;
        };
        self.span = new_span;
        true
    }

    /// Returns the authentic per-residue `pLDDT` array (`0..=100`) strictly for predicted chains
    /// with persisted `State 0` `quality_q` (`None` for experimental and unannotated chains).
    #[must_use]
    pub fn per_residue_plddt(&self) -> Option<Vec<u8>> {
        if !self.source.is_experimental() && !self.ensemble.state0.quality_q.is_empty() {
            Some(self.ensemble.state0.quality_q.clone())
        } else {
            None
        }
    }

    /// Returns the authentic per-residue Debye-Waller $B$-factor array ($\text{\AA}^2$, with `0.0`
    /// at unrefined `q_i == 0` positions) strictly for experimental chains with persisted `quality_q`
    /// (`None` for predicted and Solution NMR elided chains).
    #[must_use]
    pub fn per_residue_b_factor(&self) -> Option<Vec<f32>> {
        if self.source.is_experimental() && !self.ensemble.state0.quality_q.is_empty() {
            Some(
                self.ensemble
                    .state0
                    .quality_q
                    .iter()
                    .map(|&q| dequantize_experimental_bfactor_half(q).unwrap_or(0.0))
                    .collect(),
            )
        } else {
            None
        }
    }

    /// Borrows the modality-pure [`PerResidue3dQuality`] view over `self.ensemble.state0.quality_q`.
    #[inline]
    #[must_use]
    pub fn quality_track(&self) -> PerResidue3dQuality<'_> {
        PerResidue3dQuality::from_quality_q(
            self.source.is_experimental(),
            &self.ensemble.state0.quality_q,
        )
    }

    /// Builds an [`ExportTempFactorTrack`] for `.pdb` / `.cif` export over `frame`.
    #[inline]
    #[must_use]
    pub fn export_temp_factors<'a>(
        &'a self,
        frame: &'a AnchoredTorsionFrame,
    ) -> ExportTempFactorTrack<'a> {
        ExportTempFactorTrack::from_frame_and_scalars(
            frame,
            self.source.is_experimental(),
            self.mean_plddt,
            self.mean_b_factor,
        )
    }
}

/// Maximum number of linked sibling `.p3d` chains materialized per resolved 3D scene (`INV-P3D-LINKED-CHAINS-BOUNDED`).
pub const MAX_LINKED_P3D_CHAINS: usize = 32;

/// Closed coverage-tier discriminator ranking candidate `.p3d` chains relative to a target or
/// reference protein length (`INV-P3D-COVERAGE-TIER-PRIORITY`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ChainCoverageTier {
    /// Covers `>= 80%` of the target/reference sequence length (`span_len * 5 >= ref_len * 4`),
    /// or no reference length is specified.
    FullOrNearFull = 0,
    /// Covers `[33.3%, 80%)` of the target/reference sequence length (`span_len * 3 >= ref_len`)
    /// and has at least `40` residues when `ref_len >= 80` (representing a folded structural domain).
    FoldedDomain = 1,
    /// Short peptide co-crystal or low-coverage fragment (`< 33.3%` or `< 40` residues when `ref_len >= 80`).
    PeptideFragment = 2,
}

impl ChainCoverageTier {
    /// Classifies `span_len` against an optional reference protein/domain length `ref_len`.
    #[inline]
    #[must_use]
    pub const fn from_lengths(span_len: u16, ref_len: Option<u16>) -> Self {
        match ref_len {
            Some(tl) if tl > 0 => {
                let s = span_len as u32;
                let t = tl as u32;
                if s * 5 >= t * 4 {
                    Self::FullOrNearFull
                } else if s * 3 >= t && (s >= 40 || t < 80) {
                    Self::FoldedDomain
                } else {
                    Self::PeptideFragment
                }
            }
            _ => Self::FullOrNearFull,
        }
    }
}

/// Deterministic, zero-copy lexicographic priority key for `.p3d` candidate ranking (`INV-P3D-COVERAGE-TIER-PRIORITY`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ChainPriorityRankKey {
    /// Coverage tier relative to the target/reference sequence length (`FullOrNearFull < FoldedDomain < PeptideFragment`).
    pub coverage_tier: ChainCoverageTier,
    /// Source priority (`WwPdb (0) < Scope40 (1) < AfdbSwissProt (2) < AfdbProteome (3) < ...`).
    pub source_rank: u8,
    /// `0` when `span_len == ref_len`, `1` otherwise.
    pub exact_len_mismatch: u8,
    /// Primary quality key (`resolution_hundredths` when non-zero or `u16::MAX` for experimental;
    /// `100 - mean_plddt` when `mean_plddt <= 100` or `u16::MAX` for predicted).
    pub quality_key: u16,
    /// Modality-pure secondary quality tie-breaker (`1..=254` lowest positive `mean_bfactor_h` or `255` when `0`
    /// for experimental; `100 - min_plddt_q` or `255` when unannotated for predicted).
    pub secondary_quality_penalty: u8,
    /// Longest span length preferred within the same tier and quality.
    pub neg_span_len: std::cmp::Reverse<u16>,
    /// Deterministic 0-based `P3dChainId` tie-breaker.
    pub chain_id: u32,
}

/// Serializable search hit returned by [`super::StructureVaultReader::search_chains`].
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct P3dChainSearchHitDto {
    pub chain_id: u32,
    pub accession: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub secondary_accession: Option<String>,
    pub description: String,
    pub tax_id: Option<u32>,
    pub span_len: u16,
    pub conf_count: u16,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_plddt: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_b_factor: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resolution_angstroms: Option<f32>,
    pub source: String,
    #[serde(default)]
    pub license: String,
}

/// Closed sum type specifying how a structural `State3Di` search queries a `.p3d` vault.
#[derive(Copy, Clone, Debug)]
pub enum P3dStructuralQueryInput<'a> {
    /// Resolves query `residues`, `states_3di`, and `State 0` `AnchoredTorsionFrame` from a `.p3d` chain selector.
    ByChainSelector(P3dChainSelector<'a>),
    /// Explicit 1D amino acid sequence + `State3Di` structural sequence + optional 3D reference frame.
    BySequenceAnd3Di {
        residues: &'a [Residue],
        states_3di: &'a [State3Di],
        query_frame: Option<&'a AnchoredTorsionFrame>,
    },
    /// 1D amino acid sequence (resolves `states_3di` + `query_frame` via `BySeqHash` in `.p3d` when present,
    /// or synthesizes an ideal structural profile / runs joint search).
    BySequenceOnly { residues: &'a [Residue] },
}

/// Serializable structural homolog search hit returned by [`super::StructureVaultReader::search_3di_homologs`].
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct P3dStructuralSearchHitDto {
    pub chain_id: u32,
    pub accession: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub secondary_accession: Option<String>,
    pub description: String,
    pub tax_id: Option<u32>,
    pub span_len: u16,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_plddt: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_b_factor: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resolution_angstroms: Option<f32>,
    pub source: String,
    #[serde(default)]
    pub license: String,
    pub alignment_score: i32,
    pub bit_score: f32,
    pub e_value: f64,
    pub pct_id_1d: u8,
    pub pct_id_3di: u8,
    pub cov_query: u8,
    pub cov_target: u8,
    pub query_span: ConstructSpan1,
    pub target_span: ModelAtomSpan1,
    #[serde(skip)]
    pub aln_len: u32,
    #[serde(skip)]
    pub matches_1d: u16,
    #[serde(skip)]
    pub mismatches_1d: u16,
    #[serde(skip)]
    pub gap_opens: u16,
    pub cigar: String,
    pub tm_score: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub superposed_rmsd_angstroms: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lddt: Option<f32>,
    pub fold_similarity_class: String,
}

/// Cohesive domain result returned by [`crate::service::VaultService::resolve_sequence_ensemble_3d`]
/// (replacing raw positional tuples).
#[derive(Clone, Debug)]
pub struct ResolvedSequenceEnsemble3D {
    pub source: EnsembleResolutionSource,
    pub structure_source: Option<StructureSource>,
    pub license: Option<LicenseKind>,
    pub chain_residues: Vec<Residue>,
    pub ensemble: StoredEnsemble3D,
    pub states_3di: Option<Vec<State3Di>>,
    pub span: Option<CanonicalSpan0>,
    pub full_chain_len: Option<u16>,
    pub mean_plddt: Option<u8>,
    pub mean_b_factor: Option<f32>,
    pub resolution_angstroms: Option<f32>,
    pub primary_accession: Option<String>,
    pub secondary_accession: Option<String>,
    pub bound_cofactors: Vec<CofactorCode>,
    pub cofactor_contact_positions: Vec<u16>,
}

/// Canonical 0-based coverage span of a `.p3d` chain (`[span_start_0based .. span_start_0based + span_len)`),
/// providing checked translation of 1-based inclusive canonical domains `[s1..=e1]` into chain-local
/// `0`-based `Range<usize>` slices (`INV-P3D-SUBCHAIN-SPAN-START-1`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct P3dCanonicalSpan {
    pub span_start_0based: u16,
    pub span_len: NonZeroU16,
}

impl P3dCanonicalSpan {
    /// Constructs a [`P3dCanonicalSpan`] from raw `RawP3dChainEntry` `(span_start, span_len)` fields.
    #[inline]
    #[must_use]
    pub const fn from_raw(span_start_0based: u16, span_len: u16) -> Option<Self> {
        match NonZeroU16::new(span_len) {
            Some(len) => Some(Self {
                span_start_0based,
                span_len: len,
            }),
            None => None,
        }
    }

    /// Translates a 1-based inclusive canonical domain `[s1..=e1]` into a chain-local `0`-based
    /// half-open range `local_s0..local_e0` within `0..usize::from(self.span_len.get())`, returning
    /// `None` if `e1 < s1`, `s1 - 1 < span_start_0based`, or `local_e0 > span_len`.
    #[inline]
    #[must_use]
    pub fn translate_1based_inclusive(
        self,
        s1: NonZeroU16,
        e1: NonZeroU16,
    ) -> Option<core::ops::Range<usize>> {
        self.translate_1based_inclusive_with_gaps(&[], s1, e1)
    }

    /// Translates a 1-based inclusive canonical domain `[s1..=e1]` into an exact chain-local `0`-based
    /// half-open `ModelAtomIdx0` range `local_s0..local_e0` honoring internal `gap_runs`
    /// (`INV-P3D-GAP-RUN-BIJECTION-4`), returning `None` if `s1` or `e1` falls inside an unmodeled loop.
    #[inline]
    #[must_use]
    pub fn translate_1based_inclusive_with_gaps(
        self,
        gap_runs: &[PolymerGapRun],
        s1: NonZeroU16,
        e1: NonZeroU16,
    ) -> Option<core::ops::Range<usize>> {
        translate_canonical_1based_exact(
            self.span_start_0based,
            usize::from(self.span_len.get()),
            gap_runs,
            usize::from(s1.get()),
            usize::from(e1.get()),
        )
    }

    /// Translates a 1-based inclusive canonical domain `[s1..=e1]` into the modeled `ModelAtomIdx0`
    /// sub-range intersecting `[s1..=e1]` (`INV-P3D-GAP-RUN-BIJECTION-4`), even when `s1` or `e1`
    /// straddles an internal missing-density loop.
    #[inline]
    #[must_use]
    pub fn translate_1based_modeled_subspan_with_gaps(
        self,
        gap_runs: &[PolymerGapRun],
        s1: NonZeroU16,
        e1: NonZeroU16,
    ) -> Option<core::ops::Range<usize>> {
        translate_canonical_1based_modeled_subspan(
            self.span_start_0based,
            usize::from(self.span_len.get()),
            gap_runs,
            usize::from(s1.get()),
            usize::from(e1.get()),
        )
    }
}

impl From<CanonicalSpan0> for P3dCanonicalSpan {
    #[inline]
    fn from(span: CanonicalSpan0) -> Self {
        Self {
            span_start_0based: span.start().get(),
            span_len: span.len_nonzero(),
        }
    }
}

/// Cohesive query parameter struct for cross-vault `.pvault` $\rightarrow$ `.p3d` chain resolution.
#[derive(Copy, Clone, Debug)]
pub struct ChainLookupQuery<'a> {
    pub seq_hash: SeqHash64,
    pub accession: Option<&'a str>,
    pub target_residues: &'a [Residue],
}

/// Maximum N- or C-terminal cloning/expression tag length (`64 aa`, covering His6, TEV, Thrombin,
/// Strep-II, Flag, Myc, and short leader fusions) trimmed when certifying `.pvault <-> .p3d`
/// chain homology (`INV-P3DJOIN-BIJECTIVE-WINDOW-8`).
pub const MAX_EXPRESSION_TAG_TRIM_AA: usize = 64;

/// Compact 16-bit provenance bitmask describing a certified `.pvault <-> .p3d` join window
/// (`P3DJOIN2` v8, `INV-P3DJOIN-BIJECTIVE-WINDOW-8`, `INV-P1-EQUIV`).
///
/// - Bit `0` (`EXACT_1D_EQUIV`): `seq_start_0based == 0`, `chain_atom_len == target_seq.len()`,
///   zero internal gaps, and 100% modeled residue identity (mutually exclusive with bits `1..=3`).
/// - Bit `1` (`HAS_INTERNAL_GAPS`): window contains at least one internal `PolymerGapRun`.
/// - Bit `2` (`NEAR_EXACT_MUTANT`): modeled residue identity `< 100%` (`>= 95%` experimental mutant).
/// - Bit `3` (`PARTIAL_SEQ_SUBSPAN`): `seq_start_0based > 0` or modeled polymer span `< target_seq.len()`.
/// - Bits `4..=15`: reserved (`0`).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, bytemuck::Pod, bytemuck::Zeroable)]
pub struct P3dJoinFlags(pub u16);

impl P3dJoinFlags {
    pub const NONE: Self = Self(0);
    pub const EXACT_1D_EQUIV: Self = Self(1 << 0);
    pub const HAS_INTERNAL_GAPS: Self = Self(1 << 1);
    pub const NEAR_EXACT_MUTANT: Self = Self(1 << 2);
    pub const PARTIAL_SEQ_SUBSPAN: Self = Self(1 << 3);
    pub const VALID_MASK: u16 = 0x000F;

    #[inline]
    #[must_use]
    pub const fn from_raw_checked(raw: u16, seq_start_0based: u16) -> Option<Self> {
        if (raw & !Self::VALID_MASK) != 0 {
            return None;
        }
        let is_exact = (raw & Self::EXACT_1D_EQUIV.0) != 0;
        let has_non_exact_bits = (raw & (Self::VALID_MASK & !Self::EXACT_1D_EQUIV.0)) != 0;
        if is_exact && (has_non_exact_bits || seq_start_0based != 0) {
            return None;
        }
        Some(Self(raw))
    }

    #[inline]
    #[must_use]
    pub const fn raw(self) -> u16 {
        self.0
    }

    #[inline]
    #[must_use]
    pub const fn is_exact_1d_equiv(self) -> bool {
        (self.0 & Self::EXACT_1D_EQUIV.0) != 0
    }

    #[inline]
    #[must_use]
    pub const fn has_internal_gaps(self) -> bool {
        (self.0 & Self::HAS_INTERNAL_GAPS.0) != 0
    }

    #[inline]
    #[must_use]
    pub const fn is_near_exact_mutant(self) -> bool {
        (self.0 & Self::NEAR_EXACT_MUTANT.0) != 0
    }

    #[inline]
    #[must_use]
    pub const fn is_partial_seq_subspan(self) -> bool {
        (self.0 & Self::PARTIAL_SEQ_SUBSPAN.0) != 0
    }
}

/// Certified homologous window mapping a `.pvault` 1D sequence (`target_seq`) onto a `.p3d` 3D chain
/// (`chain_residues`) after stripping N/C expression tags and stepping across internal `PolymerGapRun`s
/// (`INV-P3DJOIN-BIJECTIVE-WINDOW-8`, `INV-P1-EQUIV`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CertifiedChainJoinWindow {
    /// 0-based start offset within `target_seq` (`0..target_seq.len()`).
    pub seq_start_0based: u16,
    /// 0-based start atom index within `chain_residues` (`0..chain_residues.len()`).
    pub chain_start_0based: u16,
    /// Number of modeled chain atoms in the certified window (`> 0`).
    pub chain_atom_len: u16,
    /// Validated `P3dJoinFlags` bitmask describing 1D equivalence, internal gaps, mutants, and subspan coverage.
    pub flags: P3dJoinFlags,
}

impl CertifiedChainJoinWindow {
    /// Computes the tag-free canonical `0-based` origin on the parent protein (`explicit_domain_start_0based + seq_start_0based`).
    #[inline]
    #[must_use]
    pub const fn canonical_origin_0based(self, explicit_domain_start_0based: u16) -> u16 {
        explicit_domain_start_0based.saturating_add(self.seq_start_0based)
    }
}

/// Cohesive domain input for [`certify_homologous_chain_window`].
#[derive(Copy, Clone, Debug)]
pub struct ChainHomologyMatchInput<'a> {
    pub target_seq: &'a [Residue],
    pub explicit_domain_1based: Option<(NonZeroU16, NonZeroU16)>,
    pub chain_residues: &'a [Residue],
    pub chain_span_start_0based: u16,
    pub chain_gap_runs: &'a [PolymerGapRun],
    pub is_experimental: bool,
}

fn collect_candidate_homology_diagonals(
    input: &ChainHomologyMatchInput<'_>,
    poly_offsets: &[i64],
    out_diags: &mut Vec<i64>,
) {
    let target_len = input.target_seq.len();
    let full_len = input.chain_residues.len();
    out_diags.clear();
    let mut push_diag = |d: i64| {
        if !out_diags.contains(&d) {
            out_diags.push(d);
        }
    };

    push_diag(0);
    for &off in poly_offsets
        .iter()
        .take(MAX_EXPRESSION_TAG_TRIM_AA.min(full_len.saturating_sub(1)) + 1)
        .skip(1)
    {
        push_diag(-off);
    }
    if let Some((s1, e1)) = input.explicit_domain_1based
        && let Some(cs) = P3dCanonicalSpan::from_raw(
            input.chain_span_start_0based,
            u16::try_from(full_len).unwrap_or(u16::MAX),
        )
    {
        if let Some(r) = cs.translate_1based_inclusive_with_gaps(input.chain_gap_runs, s1, e1)
            && r.start < full_len
        {
            push_diag(-poly_offsets[r.start]);
        }
        if let Some(r) = cs.translate_1based_modeled_subspan_with_gaps(input.chain_gap_runs, s1, e1)
            && r.start < full_len
        {
            let first_poly = i64::from(input.chain_span_start_0based) + poly_offsets[r.start];
            let dom_s0 = i64::from(s1.get() - 1);
            push_diag((first_poly - dom_s0).max(0) - poly_offsets[r.start]);
        }
    }

    let seed_k = full_len.min(target_len).min(6);
    if seed_k == 0 {
        return;
    }
    let stride = if seed_k >= 6 { 6 } else { 1 };
    let mut k = 0usize;
    while k + seed_k <= full_len {
        let gap_free = (poly_offsets[k + seed_k - 1] - poly_offsets[k])
            == i64::try_from(seed_k - 1).unwrap_or(0);
        if gap_free {
            let needle = &input.chain_residues[k..k + seed_k];
            for (t, win) in input.target_seq.windows(seed_k).enumerate() {
                if win == needle {
                    let d = i64::try_from(t).unwrap_or(0) - poly_offsets[k];
                    push_diag(d);
                }
            }
        }
        k += stride;
    }
}

fn resolve_diagonal_atom_bounds(
    input: &ChainHomologyMatchInput<'_>,
    poly_offsets: &[i64],
    diag: i64,
    min_atoms: usize,
) -> Option<(usize, usize)> {
    let full_len = input.chain_residues.len();
    let target_len_i64 = i64::try_from(input.target_seq.len()).ok()?;
    let k_min = (0..full_len).find(|&k| diag + poly_offsets[k] >= 0)?;
    let k_max = (k_min..full_len)
        .rfind(|&k| diag + poly_offsets[k] < target_len_i64)
        .map(|k| k + 1)?;
    let untrimmed_len = k_max.saturating_sub(k_min);
    if untrimmed_len < min_atoms {
        return None;
    }

    // If `[k_min..k_max)` is an untagged canonical-origin alignment (`k_min == 0 && diag == 0`,
    // covering full-length `target_seq` and zero-tag-shift `ACC/s1-e1` domains such as `M1W` in
    // `UBC_HUMAN/1-76`) that already satisfies the identity threshold, preserve terminal mutations.
    let zero_tag_origin = input
        .explicit_domain_1based
        .is_none_or(|(s1, _)| input.chain_span_start_0based == s1.get() - 1);
    if k_min == 0 && diag == 0 && untrimmed_len == input.target_seq.len() && zero_tag_origin {
        let mut raw_matches = 0usize;
        for (off, &aa) in input.chain_residues[k_min..k_max].iter().enumerate() {
            let t = usize::try_from(diag + poly_offsets[k_min + off]).ok()?;
            if aa == input.target_seq[t] {
                raw_matches += 1;
            }
        }
        let raw_passes = if input.is_experimental {
            raw_matches * 20 >= untrimmed_len * 19
        } else {
            raw_matches == untrimmed_len
        };
        if raw_passes {
            return Some((k_min, k_max));
        }
    }
    let mut c_start = k_min;
    while c_start < k_max && c_start < MAX_EXPRESSION_TAG_TRIM_AA {
        let t = usize::try_from(diag + poly_offsets[c_start]).ok()?;
        if input.chain_residues[c_start] == input.target_seq[t] {
            break;
        }
        c_start += 1;
    }
    let mut c_end = k_max;
    while c_end > c_start && full_len.saturating_sub(c_end) < MAX_EXPRESSION_TAG_TRIM_AA {
        let t = usize::try_from(diag + poly_offsets[c_end - 1]).ok()?;
        if input.chain_residues[c_end - 1] == input.target_seq[t] {
            break;
        }
        c_end -= 1;
    }
    (c_end.saturating_sub(c_start) >= min_atoms).then_some((c_start, c_end))
}

fn evaluate_homology_diagonal(
    input: &ChainHomologyMatchInput<'_>,
    poly_offsets: &[i64],
    canon_gaps: &[PolymerGapRun],
    diag: i64,
) -> Option<(CertifiedChainJoinWindow, usize, i64)> {
    let target_len = input.target_seq.len();
    let full_len = input.chain_residues.len();
    let target_len_i64 = i64::try_from(target_len).ok()?;
    let min_atoms = target_len.min(full_len).min(20);
    let (c_start, c_end) = resolve_diagonal_atom_bounds(input, poly_offsets, diag, min_atoms)?;
    let atom_len = c_end - c_start;

    let seq_start_i64 = diag + poly_offsets[c_start];
    let seq_last_i64 = diag + poly_offsets[c_end - 1];
    if seq_start_i64 < 0 || seq_last_i64 >= target_len_i64 {
        return None;
    }
    let seq_start = usize::try_from(seq_start_i64).ok()?;
    let poly_end = usize::try_from(seq_last_i64 + 1).ok()?;

    if input.explicit_domain_1based.is_some() {
        if !(seq_start == 0 && poly_end == target_len) {
            return None;
        }
    } else {
        let is_chain_in_seq = c_start <= MAX_EXPRESSION_TAG_TRIM_AA
            && full_len.saturating_sub(c_end) <= MAX_EXPRESSION_TAG_TRIM_AA;
        if !(is_chain_in_seq || (seq_start == 0 && poly_end == target_len)) {
            return None;
        }
    }

    let mut matches = 0usize;
    for (k, &chain_aa) in input.chain_residues[c_start..c_end].iter().enumerate() {
        let t = usize::try_from(diag + poly_offsets[c_start + k]).ok()?;
        if chain_aa == input.target_seq[t] {
            matches += 1;
        }
    }
    let passes_identity = if input.is_experimental {
        matches * 20 >= atom_len * 19
    } else {
        matches == atom_len
    };
    if !passes_identity {
        return None;
    }

    let coord_drift = if let Some((s1, _)) = input.explicit_domain_1based {
        let expected_canon0 = i64::from(s1.get() - 1) + seq_start_i64;
        let stored_canon0 = i64::from(input.chain_span_start_0based) + poly_offsets[c_start];
        let diff = stored_canon0 - expected_canon0;
        let max_tag_shift = i64::try_from(c_start.min(MAX_EXPRESSION_TAG_TRIM_AA)).unwrap_or(0);
        let valid_shift = (0 <= diff && diff <= max_tag_shift)
            || (input.chain_span_start_0based == 0 && c_start <= MAX_EXPRESSION_TAG_TRIM_AA);
        if !valid_shift {
            return None;
        }
        diff.abs()
    } else {
        let stored_canon0 = i64::from(input.chain_span_start_0based) + poly_offsets[c_start];
        (stored_canon0 - seq_start_i64).abs()
    };

    let has_internal_gaps = canon_gaps
        .iter()
        .any(|g| usize::from(g.atom_idx) > c_start && usize::from(g.atom_idx) < c_end);
    let is_near_exact_mutant = matches < atom_len;
    let is_partial_seq_subspan = seq_start > 0 || poly_end < target_len || atom_len < target_len;
    let raw_flags = if !has_internal_gaps
        && !is_near_exact_mutant
        && !is_partial_seq_subspan
        && seq_start == 0
        && atom_len == target_len
    {
        P3dJoinFlags::EXACT_1D_EQUIV.0
    } else {
        let mut bits = 0u16;
        if has_internal_gaps {
            bits |= P3dJoinFlags::HAS_INTERNAL_GAPS.0;
        }
        if is_near_exact_mutant {
            bits |= P3dJoinFlags::NEAR_EXACT_MUTANT.0;
        }
        if is_partial_seq_subspan {
            bits |= P3dJoinFlags::PARTIAL_SEQ_SUBSPAN.0;
        }
        bits
    };

    let win = CertifiedChainJoinWindow {
        seq_start_0based: u16::try_from(seq_start).ok()?,
        chain_start_0based: u16::try_from(c_start).ok()?,
        chain_atom_len: u16::try_from(atom_len).ok()?,
        flags: P3dJoinFlags(raw_flags),
    };
    Some((win, matches, coord_drift))
}

/// Certifies a gap-stepped, N/C-expression-tag-trimmed (`0..=64 aa`) homologous alignment window
/// between `input.target_seq` and `input.chain_residues` (`100%` identity for predicted chains,
/// `>= 95%` identity for experimental chains over `>= min(20, min(target_len, chain_len))` modeled
/// residues), returning `None` on non-homologous secondary-accession collisions (`INV-P3DJOIN-BIJECTIVE-WINDOW-8`).
#[must_use]
pub fn certify_homologous_chain_window(
    input: ChainHomologyMatchInput<'_>,
) -> Option<CertifiedChainJoinWindow> {
    let target_len = input.target_seq.len();
    let full_len = input.chain_residues.len();
    if target_len == 0 || full_len == 0 {
        return None;
    }
    let canon_gaps = canonicalize_polymer_gap_runs(input.chain_gap_runs, full_len);
    let poly_offsets: Vec<i64> = (0..full_len)
        .map(|k| {
            i64::try_from(polymer_offset_0based_slice(canon_gaps.as_ref(), k)).unwrap_or(i64::MAX)
        })
        .collect();

    // Fast path: untagged full-length exact 1D match with zero gaps (`span_start == 0` AFDB/SProt common case).
    if input.explicit_domain_1based.is_none()
        && full_len == target_len
        && canon_gaps.is_empty()
        && input.chain_residues == input.target_seq
    {
        return Some(CertifiedChainJoinWindow {
            seq_start_0based: 0,
            chain_start_0based: 0,
            chain_atom_len: u16::try_from(full_len).ok()?,
            flags: P3dJoinFlags::EXACT_1D_EQUIV,
        });
    }

    let mut diags = Vec::with_capacity(32);
    collect_candidate_homology_diagonals(&input, &poly_offsets, &mut diags);

    let mut best: Option<(CertifiedChainJoinWindow, usize, i64)> = None;
    for diag in diags {
        if let Some(cand) =
            evaluate_homology_diagonal(&input, &poly_offsets, canon_gaps.as_ref(), diag)
        {
            let replace = match best {
                None => true,
                Some((prev_w, prev_m, prev_d)) => {
                    let cand_full = !cand.0.flags.is_partial_seq_subspan();
                    let prev_full = !prev_w.flags.is_partial_seq_subspan();
                    if input.explicit_domain_1based.is_some() {
                        (
                            cand_full,
                            core::cmp::Reverse(cand.2),
                            cand.1,
                            core::cmp::Reverse(cand.0.chain_start_0based),
                        ) > (
                            prev_full,
                            core::cmp::Reverse(prev_d),
                            prev_m,
                            core::cmp::Reverse(prev_w.chain_start_0based),
                        )
                    } else {
                        (
                            cand_full,
                            cand.1,
                            core::cmp::Reverse(cand.2),
                            core::cmp::Reverse(cand.0.chain_start_0based),
                        ) > (
                            prev_full,
                            prev_m,
                            core::cmp::Reverse(prev_d),
                            core::cmp::Reverse(prev_w.chain_start_0based),
                        )
                    }
                }
            };
            if replace {
                best = Some(cand);
            }
        }
    }
    best.map(|(w, _, _)| w)
}

/// Zero-allocation borrowed decomposition of a `.pvault` sequence accession (e.g. `"UniRef100_P0A6F5"`,
/// `"P0A6F5_ECOLI/19-524"`, `"CH60_ECOLI/19-524"`, `"P31946.3/5-240"`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct AccessionDomainQuery<'a> {
    pub raw_query: &'a str,
    /// Accession with `/start-end` domain range and `UniRef*_` prefix stripped (e.g. `"CH60_ECOLI"` or `"P0A6F5_ECOLI"`).
    pub stem_without_range: &'a str,
    /// Bare primary accession stem with species suffix `_ECOLI` and `.version` stripped (e.g. `"P0A6F5"` or `"CH60"`).
    pub bare_accession: &'a str,
    /// Optional 1-based inclusive Pfam domain range `(start_1based, end_1based)` parsed from `/start-end`.
    pub domain_range_1based: Option<(NonZeroU16, NonZeroU16)>,
}

impl<'a> AccessionDomainQuery<'a> {
    /// Strips `UniRef*_` or `sp|`/`tr|` prefixes, `.version`, and `_SPECIES` suffixes from a
    /// range-stripped accession slice in $O(|\text{acc}|)$ with zero heap allocation, returning
    /// `(stem_without_range, bare_accession)`.
    #[inline]
    #[must_use]
    pub fn parse_stem_without_range(before_slash: &'a str) -> (&'a str, &'a str) {
        if let Some(after_db) = before_slash
            .strip_prefix("sp|")
            .or_else(|| before_slash.strip_prefix("tr|"))
        {
            if let Some((acc_part, entry_part)) = after_db.split_once('|') {
                let acc_no_ver = acc_part.split_once('.').map_or(acc_part, |(s, _)| s);
                let bare_accession = acc_no_ver.split_once('_').map_or(acc_no_ver, |(b, _)| b);
                let entry_no_ver = entry_part.split_once('.').map_or(entry_part, |(s, _)| s);
                let stem_without_range = if entry_no_ver.is_empty() {
                    bare_accession
                } else {
                    entry_no_ver
                };
                return (stem_without_range, bare_accession);
            }
            let no_version = after_db.split_once('.').map_or(after_db, |(s, _)| s);
            let bare_accession = no_version.split_once('_').map_or(no_version, |(b, _)| b);
            return (no_version, bare_accession);
        }

        let uniref_stripped = before_slash
            .strip_prefix("UniRef100_")
            .or_else(|| before_slash.strip_prefix("UniRef90_"))
            .or_else(|| before_slash.strip_prefix("UniRef50_"))
            .unwrap_or(before_slash);

        let no_version = uniref_stripped
            .split_once('.')
            .map_or(uniref_stripped, |(stem, _ver)| stem);

        let bare_accession = no_version
            .split_once('_')
            .map_or(no_version, |(bare, _species)| bare);

        (no_version, bare_accession)
    }

    /// Decomposes a `.pvault` sequence accession in $O(|\text{acc}|)$ with zero heap allocation.
    #[must_use]
    pub fn parse(raw: &'a str) -> Self {
        let trimmed = raw.trim();
        let (before_slash, domain_range_1based) = match trimmed.rsplit_once('/') {
            Some((prefix, range_str)) => {
                let parsed_range = range_str.split_once('-').and_then(|(s_str, e_str)| {
                    let s = s_str.parse::<u16>().ok().and_then(NonZeroU16::new)?;
                    let e = e_str.parse::<u16>().ok().and_then(NonZeroU16::new)?;
                    (s <= e).then_some((s, e))
                });
                if parsed_range.is_some() {
                    (prefix, parsed_range)
                } else {
                    (trimmed, None)
                }
            }
            None => (trimmed, None),
        };

        let (stem_without_range, bare_accession) = Self::parse_stem_without_range(before_slash);

        Self {
            raw_query: trimmed,
            stem_without_range,
            bare_accession,
            domain_range_1based,
        }
    }

    /// Returns the 4 ordered candidate accession probes (`raw_query`, `stem_without_range`,
    /// `bare_accession`, and `stem_without_range` stripped of any `_SPECIES` suffix) for `.p3d` joins.
    #[inline]
    #[must_use]
    pub fn join_probes(&self) -> [&'a str; 4] {
        let stem_bare = self
            .stem_without_range
            .split_once('_')
            .map_or(self.stem_without_range, |(b, _)| b);
        [
            self.raw_query,
            self.stem_without_range,
            self.bare_accession,
            stem_bare,
        ]
    }
}

/// Resolves the best `.p3d` structure vault inside `dir` following `INV-P3D-DISCOVERY-CANONICAL`:
/// 1. `<dir>/structures.p3d` (canonical unified 3D structure vault)
/// 2. `<dir>/<preferred_stem>.p3d` (exact companion stem match)
/// 3. Largest `.p3d` file in `<dir>` (tie-broken lexicographically by filename)
#[must_use]
pub fn find_best_p3d_in_dir(
    dir: &std::path::Path,
    preferred_stem: Option<&std::ffi::OsStr>,
) -> Option<std::path::PathBuf> {
    let canonical = dir.join("structures.p3d");
    if canonical.is_file() {
        return Some(canonical);
    }
    if let Some(stem) = preferred_stem.filter(|s| !s.is_empty()) {
        let mut file_name = std::ffi::OsString::from(stem);
        file_name.push(".p3d");
        let companion = dir.join(file_name);
        if companion.is_file() {
            return Some(companion);
        }
    }
    let entries = std::fs::read_dir(dir).ok()?;
    let mut best: Option<(u64, std::ffi::OsString, std::path::PathBuf)> = None;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_file()
            && path
                .extension()
                .and_then(std::ffi::OsStr::to_str)
                .is_some_and(|ext| ext.eq_ignore_ascii_case("p3d"))
            && let Ok(meta) = entry.metadata()
        {
            let len = meta.len();
            let fname = entry.file_name();
            let replace = match &best {
                None => true,
                Some((best_len, best_name, _)) => {
                    len > *best_len || (len == *best_len && fname < *best_name)
                }
            };
            if replace {
                best = Some((len, fname, path));
            }
        }
    }
    best.map(|(_, _, p)| p)
}

/// Resolves the companion `.p3d` path for `vault_path` and optional `explicit_p3d` (`INV-P3D-DISCOVERY-CANONICAL`).
#[must_use]
pub fn resolve_companion_p3d_path(
    vault_path: &std::path::Path,
    explicit_p3d: Option<&std::path::Path>,
) -> Option<std::path::PathBuf> {
    let preferred_stem = if vault_path.is_dir() {
        None
    } else {
        vault_path.file_stem()
    };
    if let Some(exp) = explicit_p3d {
        if exp.is_dir() {
            return find_best_p3d_in_dir(exp, preferred_stem);
        }
        return exp.is_file().then(|| exp.to_path_buf());
    }
    if vault_path.is_dir() {
        return find_best_p3d_in_dir(vault_path, None);
    }
    let parent = vault_path.parent()?;
    let parent_dir = if parent.as_os_str().is_empty() {
        std::path::Path::new(".")
    } else {
        parent
    };
    find_best_p3d_in_dir(parent_dir, preferred_stem)
}

/// Maximum number of `.p3d` chains validated via full $O(N_{\text{chains}})$ relational scan
/// under [`IntegrityPolicy::HeaderOnlyFastOpen`] (`INV-P3D-FAST-OPEN-BOUNDARY`).
///
/// Vaults exceeding this threshold execute $O(1)$ boundary validation (`idx = 0` and `idx = last`)
/// on fast open, reserving the full $O(N_{\text{chains}})$ relational walk for
/// [`IntegrityPolicy::VerifyAllCrc32c`] (`StructureVaultReader::verify_checksums`).
pub const MAX_FAST_OPEN_FULL_VALIDATE_CHAINS: usize = 1_024;

/// Zero-copy, bounds-and-CRC32C-verified view over the pinned index region (`Sections 0..=4` + optional `Section 6`)
/// of a `.p3d` container (`PVAULT32`).
#[derive(Copy, Clone)]
pub struct P3dPinnedIndexView<'a> {
    raw: &'a [u8],
    sidecar_header: &'a SidecarHeader,
    header: &'a RawP3dHeader,
    chains: &'a [RawP3dChainEntry],
    confs: &'a [RawConformationEntry],
    state3di_arena: &'a [u8],
    state3di_checkpoints: &'a [u64],
    state3di_data: &'a [u8],
    metadata_arena: &'a [u8],
    soa_3d: SoaStructure3dView<'a>,
    syncmer_3di_index: Option<SyncmerIndexView<'a>>,
}

impl<'a> P3dPinnedIndexView<'a> {
    /// Validates `.p3d` `SidecarHeader`, `PVAULT32` magic, section alignment/bounds, sort order of `ChainJoinDir`,
    /// `State3DiArena` checkpoints, `SoaStructure3dView`, optional `Syncmer3DiIndex` (Section 6), and CRC32C checksums.
    pub fn parse_and_validate(raw: &'a [u8], policy: IntegrityPolicy) -> anyhow::Result<Self> {
        let (sidecar_header, header) = Self::validate_p3d_headers(raw)?;

        let chains: &'a [RawP3dChainEntry] = Self::cast_pod_section(
            raw,
            header,
            P3dSectionKind::ChainJoinDir,
            header.num_chains,
            policy,
        )?;
        let confs: &'a [RawConformationEntry] = Self::cast_pod_section(
            raw,
            header,
            P3dSectionKind::ConformationDir,
            header.num_conformations,
            policy,
        )?;
        let state3di_arena =
            Self::slice_section(raw, header, P3dSectionKind::State3DiArena, policy)?;
        let metadata_arena =
            Self::slice_section(raw, header, P3dSectionKind::ChainMetadataArena, policy)?;

        let num_chains = usize::try_from(header.num_chains)?;
        let (state3di_checkpoints, state3di_data) =
            Self::split_state3di_arena(state3di_arena, num_chains)?;
        let expected_soa_len = expected_soa_structure3d_byte_len(num_chains);
        let expected_legacy_soa_len = expected_legacy_soa_structure3d_byte_len(num_chains);
        let stats_size = core::mem::size_of::<RawP3dColumnStats>();
        let soa_3d =
            SoaStructure3dView::from_bytes(metadata_arena, num_chains).ok_or_else(|| {
                anyhow::anyhow!(
                    "Invalid P3D Section 4 (SoaStructure3dView) header, column offsets, or trailing stats length"
                )
            })?;
        if !soa_3d.has_cofactor_sub_arena() && !soa_3d.has_polymer_gap_sub_arena() {
            let base_soa_len = if soa_3d.has_explicit_license_column() {
                expected_soa_len
            } else {
                expected_legacy_soa_len
            };
            let valid_tail = metadata_arena
                .len()
                .checked_sub(base_soa_len)
                .is_some_and(is_valid_soa_section4_tail_len);
            if !valid_tail {
                anyhow::bail!(
                    "P3D Section 4 (SoaStructure3dArena) byte length {} != expected {base_soa_len} (+{stats_size} or legacy 5184 stats) for {num_chains} chains",
                    metadata_arena.len()
                );
            }
        }

        let syncmer_3di_index = if usize::from(sidecar_header.section_count)
            >= P3dSectionKind::COUNT
            && header.syncmer_3di_descriptor.byte_len > 0
        {
            let syncmer_raw =
                Self::slice_section(raw, header, P3dSectionKind::Syncmer3DiIndex, policy)?;
            SyncmerIndexView::parse_and_validate(syncmer_raw, header.num_chains)?
        } else {
            None
        };

        if policy.should_verify_all() || chains.len() <= MAX_FAST_OPEN_FULL_VALIDATE_CHAINS {
            Self::validate_relational_invariants(
                header,
                chains,
                confs,
                state3di_checkpoints,
                state3di_data,
                &soa_3d,
            )?;
        } else {
            Self::validate_fast_open_boundary_invariants(
                header,
                chains,
                confs,
                state3di_checkpoints,
                state3di_data,
                &soa_3d,
            )?;
        }

        Ok(Self {
            raw,
            sidecar_header,
            header,
            chains,
            confs,
            state3di_arena,
            state3di_checkpoints,
            state3di_data,
            metadata_arena,
            soa_3d,
            syncmer_3di_index,
        })
    }

    fn validate_p3d_headers(
        raw: &'a [u8],
    ) -> anyhow::Result<(&'a SidecarHeader, &'a RawP3dHeader)> {
        let header_size = core::mem::size_of::<RawP3dHeader>();
        if raw.len() < HEADER_PAGE_BYTES {
            anyhow::bail!(
                "P3D index buffer too small ({} bytes < {} bytes)",
                raw.len(),
                HEADER_PAGE_BYTES
            );
        }

        let sidecar_header: &'a SidecarHeader = bytemuck::try_from_bytes(&raw[..P3D_HEADER_OFFSET])
            .map_err(|e| anyhow::anyhow!("Unaligned or invalid P3D SidecarHeader: {e}"))?;
        if sidecar_header.sidecar_magic != PV3D_SIDECAR_MAGIC {
            anyhow::bail!(
                "Invalid .p3d SidecarHeader magic: {:?}",
                sidecar_header.sidecar_magic
            );
        }
        if sidecar_header.sidecar_kind != SidecarKind::Structure3d.as_u16() {
            anyhow::bail!(
                "Invalid .p3d SidecarHeader kind: {} (expected {})",
                sidecar_header.sidecar_kind,
                SidecarKind::Structure3d.as_u16()
            );
        }
        let expected_sidecar_crc = compute_sidecar_header_crc32c(sidecar_header);
        if sidecar_header.header_crc32c != expected_sidecar_crc {
            anyhow::bail!(
                "P3D SidecarHeader CRC32C mismatch: expected 0x{expected_sidecar_crc:08x}, got 0x{:08x}",
                sidecar_header.header_crc32c
            );
        }

        let header: &'a RawP3dHeader =
            bytemuck::try_from_bytes(&raw[P3D_HEADER_OFFSET..P3D_HEADER_OFFSET + header_size])
                .map_err(|e| anyhow::anyhow!("Unaligned or invalid RawP3dHeader: {e}"))?;

        if header.magic != P3D_MAGIC || header.version != P3D_VERSION {
            anyhow::bail!(
                "Invalid or outdated .p3d magic/version: magic={:?}, version={} (expected {:?} v{P3D_VERSION}; rebuild .p3d via `pvault ingest-3d` / `./scripts/run-reingest.sh --raw-p3d p3d`)",
                header.magic,
                header.version,
                P3D_MAGIC
            );
        }
        if u64::from(sidecar_header.expected_num_seqs) != header.num_chains {
            anyhow::bail!(
                "P3D SidecarHeader expected_num_seqs ({}) != RawP3dHeader num_chains ({})",
                sidecar_header.expected_num_seqs,
                header.num_chains
            );
        }

        let sec0 = header.descriptor(P3dSectionKind::Header);
        if sec0.byte_len > 0 {
            let actual_crc = compute_p3d_header_crc32c(header);
            if actual_crc != sec0.crc32c {
                anyhow::bail!(
                    "P3D Section 0 Header CRC32C mismatch: expected 0x{:08x}, got 0x{actual_crc:08x}",
                    sec0.crc32c
                );
            }
            if sidecar_header.payload_crc32c != actual_crc {
                anyhow::bail!(
                    "P3D SidecarHeader payload_crc32c (0x{:08x}) != RawP3dHeader crc32c (0x{actual_crc:08x})",
                    sidecar_header.payload_crc32c
                );
            }
        }
        let _ = validate_section0_provenance_block(raw)?;
        Ok((sidecar_header, header))
    }

    fn split_state3di_arena(
        state3di_arena: &'a [u8],
        num_chains: usize,
    ) -> anyhow::Result<(&'a [u64], &'a [u8])> {
        if num_chains == 0 {
            return Ok((&[], &[]));
        }
        let num_cps = num_chains.div_ceil(STATE3DI_CHECKPOINT_STRIDE);
        let cp_byte_len = num_cps
            .checked_mul(core::mem::size_of::<u64>())
            .ok_or_else(|| anyhow::anyhow!("State3Di checkpoint byte length overflow"))?;
        let cp_aligned_len = (cp_byte_len + 63) & !63;
        if state3di_arena.len() < cp_aligned_len {
            anyhow::bail!(
                "State3DiArena length ({}) < checkpoint table aligned length ({cp_aligned_len})",
                state3di_arena.len()
            );
        }
        let checkpoints: &'a [u64] = bytemuck::try_cast_slice(&state3di_arena[..cp_byte_len])
            .map_err(|e| anyhow::anyhow!("Unaligned State3Di checkpoint table: {e}"))?;
        let data = &state3di_arena[cp_aligned_len..];
        Ok((checkpoints, data))
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "64-bit section offsets and chain ordinals fit in 64-bit host slice indices and u32 chain_ord"
    )]
    fn validate_single_chain_invariants(
        idx: usize,
        chain: &RawP3dChainEntry,
        num_conformations: u64,
        confs: &[RawConformationEntry],
        soa_3d: &SoaStructure3dView<'_>,
    ) -> anyhow::Result<()> {
        if chain.seq_hash().is_none() {
            anyhow::bail!("Chain {idx} has zero SeqHash64");
        }
        if chain.residue_span().is_none() {
            anyhow::bail!("Chain {idx} has invalid canonical span");
        }
        let conf_count = soa_3d.conf_count(idx);
        let conf_start = chain.first_conf_id as usize;
        let conf_end = u64::from(chain.first_conf_id) + u64::from(conf_count);
        if conf_count == 0 || conf_end > num_conformations {
            anyhow::bail!(
                "Chain {idx} conformation range {}..{conf_end} invalid for num_conformations {num_conformations}",
                chain.first_conf_id
            );
        }
        let chain_ord = idx as u32;
        let state0_conf = &confs[conf_start];
        if state0_conf.seq_id != chain_ord || !state0_conf.is_reference_state() {
            anyhow::bail!(
                "Chain {idx} first conformation {} is not a valid ReferenceState0 for chain {chain_ord}",
                chain.first_conf_id
            );
        }
        for var_conf in &confs[conf_start + 1..conf_end as usize] {
            if var_conf.seq_id != chain_ord || var_conf.parent_conf_id != chain.first_conf_id {
                anyhow::bail!(
                    "Chain {idx} variant conformation has invalid seq_id ({}) or parent_conf_id ({})",
                    var_conf.seq_id,
                    var_conf.parent_conf_id
                );
            }
        }
        Ok(())
    }

    /// Validates $O(1)$ boundary relational invariants (`idx = 0`, `idx = chains.len() - 1`,
    /// first/last `state3di_checkpoints`, and global sort order) under `IntegrityPolicy::HeaderOnlyFastOpen`
    /// when `chains.len() > MAX_FAST_OPEN_FULL_VALIDATE_CHAINS` (`INV-P3D-FAST-OPEN-BOUNDARY`).
    #[expect(
        clippy::cast_possible_truncation,
        reason = "64-bit checkpoint offsets fit in 64-bit host slice indices"
    )]
    fn validate_fast_open_boundary_invariants(
        header: &RawP3dHeader,
        chains: &[RawP3dChainEntry],
        confs: &[RawConformationEntry],
        state3di_checkpoints: &[u64],
        state3di_data: &[u8],
        soa_3d: &SoaStructure3dView<'_>,
    ) -> anyhow::Result<()> {
        let Some((first_chain, last_chain)) = chains.first().zip(chains.last()) else {
            return Ok(());
        };
        let last_idx = chains.len() - 1;
        Self::validate_single_chain_invariants(
            0,
            first_chain,
            header.num_conformations,
            confs,
            soa_3d,
        )?;
        let first_cp = state3di_checkpoints
            .first()
            .copied()
            .ok_or_else(|| anyhow::anyhow!("Missing State3Di checkpoint 0 for chain 0"))?
            as usize;
        if first_cp != 0 {
            anyhow::bail!("State3Di checkpoint 0 mismatch: expected 0, got {first_cp}");
        }
        let first_s3di_bytes = packed_5bit_byte_len(first_chain.span_len as usize);
        if first_s3di_bytes > state3di_data.len() {
            anyhow::bail!(
                "Chain 0 State3Di slice end ({first_s3di_bytes}) exceeds State3Di data len {}",
                state3di_data.len()
            );
        }

        if last_idx > 0 {
            Self::validate_single_chain_invariants(
                last_idx,
                last_chain,
                header.num_conformations,
                confs,
                soa_3d,
            )?;
            let last_cp_idx = last_idx / STATE3DI_CHECKPOINT_STRIDE;
            let last_cp_base = last_cp_idx * STATE3DI_CHECKPOINT_STRIDE;
            let mut tail_offset =
                state3di_checkpoints
                    .get(last_cp_idx)
                    .copied()
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "Missing State3Di checkpoint {last_cp_idx} for chain {last_idx}"
                        )
                    })? as usize;
            for c in &chains[last_cp_base..=last_idx] {
                tail_offset = tail_offset.saturating_add(packed_5bit_byte_len(c.span_len as usize));
            }
            if tail_offset > state3di_data.len() {
                anyhow::bail!(
                    "Chain {last_idx} State3Di slice end ({tail_offset}) exceeds State3Di data len {}",
                    state3di_data.len()
                );
            }
            let first_key = (
                first_chain.seq_hash64,
                first_chain.span_start,
                first_chain.span_len,
            );
            let last_key = (
                last_chain.seq_hash64,
                last_chain.span_start,
                last_chain.span_len,
            );
            if last_key < first_key {
                anyhow::bail!(
                    "ChainJoinDir is not sorted between index 0 and {last_idx}: {last_key:?} < {first_key:?}"
                );
            }
        }
        Ok(())
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "64-bit section offsets and chain ordinals fit in 64-bit host slice indices and u32 chain_ord"
    )]
    fn validate_relational_invariants(
        header: &RawP3dHeader,
        chains: &[RawP3dChainEntry],
        confs: &[RawConformationEntry],
        state3di_checkpoints: &[u64],
        state3di_data: &[u8],
        soa_3d: &SoaStructure3dView<'_>,
    ) -> anyhow::Result<()> {
        let mut expected_3di_offset = 0usize;
        for (idx, chain) in chains.iter().enumerate() {
            if idx % STATE3DI_CHECKPOINT_STRIDE == 0 {
                let cp_idx = idx / STATE3DI_CHECKPOINT_STRIDE;
                let cp_val = state3di_checkpoints.get(cp_idx).copied().ok_or_else(|| {
                    anyhow::anyhow!("Missing State3Di checkpoint {cp_idx} for chain {idx}")
                })? as usize;
                if cp_val != expected_3di_offset {
                    anyhow::bail!(
                        "State3Di checkpoint {cp_idx} mismatch: expected {expected_3di_offset}, got {cp_val}"
                    );
                }
            }
            let s3di_bytes = packed_5bit_byte_len(chain.span_len as usize);
            expected_3di_offset = expected_3di_offset.saturating_add(s3di_bytes);
            if expected_3di_offset > state3di_data.len() {
                anyhow::bail!(
                    "Chain {idx} State3Di slice end ({expected_3di_offset}) exceeds State3Di data len {}",
                    state3di_data.len()
                );
            }
            Self::validate_single_chain_invariants(
                idx,
                chain,
                header.num_conformations,
                confs,
                soa_3d,
            )?;
            if idx > 0 {
                let prev = &chains[idx - 1];
                let prev_key = (prev.seq_hash64, prev.span_start, prev.span_len);
                let curr_key = (chain.seq_hash64, chain.span_start, chain.span_len);
                if curr_key < prev_key {
                    anyhow::bail!(
                        "ChainJoinDir is not sorted at index {idx}: {curr_key:?} < {prev_key:?}"
                    );
                }
            }
        }
        Ok(())
    }

    /// Reconstructs a `P3dPinnedIndexView` in $O(1)$ without re-hashing CRC32C from validated index bytes.
    #[must_use]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "64-bit section offsets and SoaStructure3dView header were already verified at open time"
    )]
    pub fn from_validated(raw: &'a [u8]) -> Self {
        let header_size = core::mem::size_of::<RawP3dHeader>();
        let sidecar_header: &'a SidecarHeader = bytemuck::from_bytes(&raw[..P3D_HEADER_OFFSET]);
        let header: &'a RawP3dHeader =
            bytemuck::from_bytes(&raw[P3D_HEADER_OFFSET..P3D_HEADER_OFFSET + header_size]);
        let slice_fast = |kind: P3dSectionKind| -> &'a [u8] {
            let desc = header.descriptor(kind);
            let start = desc.offset as usize;
            let len = desc.byte_len as usize;
            if len == 0 {
                &[]
            } else {
                &raw[start..start + len]
            }
        };

        let chain_bytes = slice_fast(P3dSectionKind::ChainJoinDir);
        let chains: &'a [RawP3dChainEntry] = if chain_bytes.is_empty() {
            &[]
        } else {
            bytemuck::cast_slice(chain_bytes)
        };

        let conf_bytes = slice_fast(P3dSectionKind::ConformationDir);
        let confs: &'a [RawConformationEntry] = if conf_bytes.is_empty() {
            &[]
        } else {
            bytemuck::cast_slice(conf_bytes)
        };

        let state3di_arena = slice_fast(P3dSectionKind::State3DiArena);
        let num_chains = header.num_chains as usize;
        let (state3di_checkpoints, state3di_data) = if num_chains == 0 {
            (&[][..], &[][..])
        } else {
            let num_cps = num_chains.div_ceil(STATE3DI_CHECKPOINT_STRIDE);
            let cp_byte_len = num_cps * core::mem::size_of::<u64>();
            let cp_aligned_len = (cp_byte_len + 63) & !63;
            (
                bytemuck::cast_slice(&state3di_arena[..cp_byte_len]),
                &state3di_arena[cp_aligned_len..],
            )
        };
        let metadata_arena = slice_fast(P3dSectionKind::ChainMetadataArena);
        let soa_3d = SoaStructure3dView::from_validated_bytes(metadata_arena, num_chains)
            .unwrap_or_else(SoaStructure3dView::empty);
        let syncmer_3di_index = if usize::from(sidecar_header.section_count)
            >= P3dSectionKind::COUNT
            && header.syncmer_3di_descriptor.byte_len > 0
        {
            let syncmer_raw = slice_fast(P3dSectionKind::Syncmer3DiIndex);
            SyncmerIndexView::from_validated(syncmer_raw)
        } else {
            None
        };

        Self {
            raw,
            sidecar_header,
            header,
            chains,
            confs,
            state3di_arena,
            state3di_checkpoints,
            state3di_data,
            metadata_arena,
            soa_3d,
            syncmer_3di_index,
        }
    }

    fn slice_section(
        raw: &'a [u8],
        header: &RawP3dHeader,
        kind: P3dSectionKind,
        policy: IntegrityPolicy,
    ) -> anyhow::Result<&'a [u8]> {
        slice_validated_section(
            raw,
            header.descriptor(kind),
            kind.as_usize(),
            kind.name(),
            policy,
        )
    }

    fn cast_pod_section<T: bytemuck::Pod>(
        raw: &'a [u8],
        header: &RawP3dHeader,
        kind: P3dSectionKind,
        expected_count: u64,
        policy: IntegrityPolicy,
    ) -> anyhow::Result<&'a [T]> {
        cast_validated_pod_section(
            raw,
            header.descriptor(kind),
            kind.as_usize(),
            kind.name(),
            expected_count,
            policy,
        )
    }

    #[inline]
    #[must_use]
    pub const fn raw_bytes(&self) -> &'a [u8] {
        self.raw
    }

    #[inline]
    #[must_use]
    pub const fn sidecar_header(&self) -> &'a SidecarHeader {
        self.sidecar_header
    }

    #[inline]
    #[must_use]
    pub const fn header(&self) -> &'a RawP3dHeader {
        self.header
    }

    #[inline]
    #[must_use]
    pub const fn chains(&self) -> &'a [RawP3dChainEntry] {
        self.chains
    }

    #[inline]
    #[must_use]
    pub const fn confs(&self) -> &'a [RawConformationEntry] {
        self.confs
    }

    #[inline]
    #[must_use]
    pub const fn state3di_arena(&self) -> &'a [u8] {
        self.state3di_arena
    }

    #[inline]
    #[must_use]
    pub const fn state3di_checkpoints(&self) -> &'a [u64] {
        self.state3di_checkpoints
    }

    #[inline]
    #[must_use]
    pub const fn state3di_data(&self) -> &'a [u8] {
        self.state3di_data
    }

    /// Returns the relative byte spans (`checkpoints_span`, `state3di_data_span`) inside
    /// `P3dSectionKind::State3DiArena` (`INV-MADVISE-SUBSPAN-LAYOUT-2`).
    #[inline]
    #[must_use]
    pub fn state3di_arena_relative_spans(
        &self,
    ) -> (core::ops::Range<usize>, core::ops::Range<usize>) {
        let sec_len = self.state3di_arena.len();
        let num_chains = usize::try_from(self.header.num_chains).unwrap_or(0);
        if sec_len == 0 || num_chains == 0 {
            return (0..0, 0..0);
        }
        let num_cps = num_chains.div_ceil(STATE3DI_CHECKPOINT_STRIDE);
        let cp_byte_len = num_cps.saturating_mul(core::mem::size_of::<u64>());
        let cp_aligned_len = ((cp_byte_len + 63) & !63).min(sec_len);
        (0..cp_aligned_len, cp_aligned_len..sec_len)
    }

    #[inline]
    #[must_use]
    pub const fn metadata_arena(&self) -> &'a [u8] {
        self.metadata_arena
    }

    #[inline]
    #[must_use]
    pub const fn soa_3d(&self) -> SoaStructure3dView<'a> {
        self.soa_3d
    }

    #[inline]
    #[must_use]
    pub const fn syncmer_3di_index(&self) -> Option<SyncmerIndexView<'a>> {
        self.syncmer_3di_index
    }

    #[inline]
    #[must_use]
    pub fn chain_entry(&self, chain_id: P3dChainId) -> Option<&'a RawP3dChainEntry> {
        self.chains.get(chain_id.get() as usize)
    }

    /// Resolves `chain_idx`'s 5-bit packed `State3Di` byte offset in `state3di_data` in $O(1)$ time
    /// via `state3di_checkpoints` (`64`-chain stride, `INV-P3-3DI-ARENA`).
    #[inline]
    #[must_use]
    pub fn state3di_offset(&self, chain_idx: usize) -> Option<usize> {
        if chain_idx >= self.chains.len() {
            return None;
        }
        let cp_idx = chain_idx / STATE3DI_CHECKPOINT_STRIDE;
        let base_idx = cp_idx * STATE3DI_CHECKPOINT_STRIDE;
        let mut off = usize::try_from(*self.state3di_checkpoints.get(cp_idx)?).ok()?;
        for c in &self.chains[base_idx..chain_idx] {
            off = off.saturating_add(packed_5bit_byte_len(c.span_len as usize));
        }
        Some(off)
    }

    /// Returns the zero-copy 5-bit packed `State3Di` byte slice for `chain_idx` in $O(1)$ time (`INV-P3-3DI-ARENA`).
    #[inline]
    #[must_use]
    pub fn state3di_slice_for_chain(&self, chain_idx: usize) -> Option<&'a [u8]> {
        let chain = self.chains.get(chain_idx)?;
        let byte_len = packed_5bit_byte_len(chain.span_len as usize);
        let off = self.state3di_offset(chain_idx)?;
        self.state3di_data.get(off..off.checked_add(byte_len)?)
    }

    /// Returns the zero-copy 5-bit packed `State3Di` byte slice and residue length for `chain_id`
    /// directly from this pre-validated view in $O(1)$ time (`INV-P3D-VALIDATED-VIEW-O1`).
    #[inline]
    pub fn chain_3di_packed(&self, chain_id: P3dChainId) -> anyhow::Result<(&'a [u8], usize)> {
        let c_idx = chain_id.get() as usize;
        let entry = self
            .chain_entry(chain_id)
            .ok_or_else(|| anyhow::anyhow!("Invalid P3dChainId {}", chain_id.get()))?;
        let len = entry.span_len as usize;
        if len == 0 {
            return Ok((&[], 0));
        }
        let slice = self
            .state3di_slice_for_chain(c_idx)
            .ok_or_else(|| anyhow::anyhow!("P3D State3Di slice out of bounds"))?;
        Ok((slice, len))
    }

    /// Computes the $O(1)$ zero-copy [`ChainPriorityRankKey`] for `cid` directly from this
    /// pre-validated [`P3dPinnedIndexView`] (`INV-P3D-COVERAGE-TIER-PRIORITY`, `INV-P3D-VALIDATED-VIEW-O1`).
    ///
    /// Partitions candidates by [`ChainCoverageTier`] (`FullOrNearFull >= 80%`, `FoldedDomain 33.3%..80% && >= 40 aa`,
    /// `PeptideFragment < 33.3% || < 40 aa`) before ordering experimental chains (`WwPdb` with lowest resolution,
    /// then `Scope40`) ahead of predicted chains (`AfdbSwissProt`, `AfdbProteome`, ..., sorted by highest `mean_plddt`).
    #[inline]
    #[must_use]
    pub fn chain_priority_key(
        &self,
        cid: P3dChainId,
        target_seq_len: Option<u16>,
    ) -> ChainPriorityRankKey {
        let c_idx = cid.get() as usize;
        let src = self
            .soa_3d
            .source(c_idx)
            .unwrap_or(StructureSource::AfdbSwissProt);
        let span_len = self.chains.get(c_idx).map_or(0, |e| e.span_len);
        let coverage_tier = ChainCoverageTier::from_lengths(span_len, target_seq_len);
        let exact_len_mismatch = u8::from(target_seq_len.is_some_and(|tl| span_len != tl));
        let (quality_key, secondary_quality_penalty): (u16, u8) = if src.is_experimental() {
            let r = self.soa_3d.resolution_hundredths_at(c_idx);
            let qk = if r == 0 { u16::MAX } else { r };
            let mean_b_h = self.soa_3d.mean_plddt_q(c_idx);
            let sec = if mean_b_h == 0 {
                255
            } else {
                mean_b_h.min(254)
            };
            (qk, sec)
        } else {
            let mean_p = self.soa_3d.mean_plddt_q(c_idx);
            let qk = if mean_p <= 100 {
                u16::from(100 - mean_p)
            } else {
                u16::MAX
            };
            let min_p = self.soa_3d.min_plddt_q(c_idx);
            let sec = if min_p <= 100 { 100 - min_p } else { 255 };
            (qk, sec)
        };
        ChainPriorityRankKey {
            coverage_tier,
            source_rank: src.priority_rank(),
            exact_len_mismatch,
            quality_key,
            secondary_quality_penalty,
            neg_span_len: std::cmp::Reverse(span_len),
            chain_id: cid.get(),
        }
    }

    /// Returns the zero-copy [`ProvenanceView`] decoded from Section 0 (`31,744..32,768`),
    /// or `None` if the `.p3d` vault is unstamped (`magic == [0u8; 8]`).
    #[inline]
    #[must_use]
    pub fn provenance_view(&self) -> Option<ProvenanceView<'a>> {
        validate_section0_provenance_block(self.raw).ok().flatten()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bytemuck::Zeroable;
    use pvault_core::types::{
        PV3D_SOA_MAGIC, RawSoaStructure3dHeader, ShardId, Structure3dColumnId,
        aligned_p3d_u8_col_byte_len, aligned_p3d_u16_col_byte_len,
    };

    #[repr(C, align(64))]
    #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
    struct AlignedCacheLine([u8; 64]);

    fn populate_synthetic_p3d_soa_section(buf: &mut [u8], soa_offset: usize, num_chains: usize) {
        let u8_col_bytes = aligned_p3d_u8_col_byte_len(num_chains);
        let u16_col_bytes = aligned_p3d_u16_col_byte_len(num_chains);
        let base_off = core::mem::size_of::<RawSoaStructure3dHeader>();
        let mut u8_col_offsets = [0u32; Structure3dColumnId::BASE_U8_COL_COUNT];
        for (i, slot) in u8_col_offsets.iter_mut().enumerate() {
            *slot = u32::try_from(base_off + i * u8_col_bytes).expect("fits in u32");
        }
        let resolution_offset =
            u32::try_from(base_off + Structure3dColumnId::BASE_U8_COL_COUNT * u8_col_bytes)
                .expect("fits in u32");
        let conf_count_offset = u32::try_from(
            base_off + Structure3dColumnId::BASE_U8_COL_COUNT * u8_col_bytes + u16_col_bytes,
        )
        .expect("fits in u32");
        let license_col_offset = u32::try_from(
            base_off + Structure3dColumnId::BASE_U8_COL_COUNT * u8_col_bytes + 2 * u16_col_bytes,
        )
        .expect("fits in u32");
        let soa_hdr = RawSoaStructure3dHeader {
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
        buf[soa_offset..soa_offset + base_off].copy_from_slice(bytemuck::bytes_of(&soa_hdr));
        let conf_count_col_off = soa_offset + (conf_count_offset as usize);
        for idx in 0..num_chains {
            let off = conf_count_col_off + idx * 2;
            buf[off..off + 2].copy_from_slice(&1u16.to_le_bytes());
        }
    }

    fn populate_synthetic_p3d_chain_and_conf_dirs(
        buf: &mut [u8],
        chain_dir_offset: usize,
        conf_dir_offset: usize,
        num_chains: usize,
    ) {
        for idx in 0..num_chains {
            let chain_entry = RawP3dChainEntry {
                seq_hash64: (idx as u64) + 1,
                first_conf_id: u32::try_from(idx).expect("fits in u32"),
                span_start: 0,
                span_len: 16,
            };
            let c_off = chain_dir_offset + idx * core::mem::size_of::<RawP3dChainEntry>();
            buf[c_off..c_off + core::mem::size_of::<RawP3dChainEntry>()]
                .copy_from_slice(bytemuck::bytes_of(&chain_entry));

            let (frame_byte_len, reserved) =
                RawConformationEntry::encode_frame_byte_len_and_license(
                    64,
                    StructureSource::AfdbSwissProt.default_license_kind(),
                );
            let conf_entry = RawConformationEntry {
                seq_id: u32::try_from(idx).expect("fits in u32"),
                parent_conf_id: u32::MAX,
                condition_dict_id: 0,
                source_kind: StructureSource::AfdbSwissProt.as_u8(),
                mean_quality_q: 90,
                frame_shard_id: ShardId::MONOLITHIC.get(),
                frame_byte_len,
                frame_offset: 64,
                reserved,
            };
            let f_off = conf_dir_offset + idx * core::mem::size_of::<RawConformationEntry>();
            buf[f_off..f_off + core::mem::size_of::<RawConformationEntry>()]
                .copy_from_slice(bytemuck::bytes_of(&conf_entry));
        }
    }

    fn build_synthetic_p3d_index_bytes(num_chains: usize) -> Vec<AlignedCacheLine> {
        let chain_dir_offset = HEADER_PAGE_BYTES;
        let chain_dir_bytes = num_chains * core::mem::size_of::<RawP3dChainEntry>();
        let conf_dir_offset = (chain_dir_offset + chain_dir_bytes + 63) & !63;
        let conf_dir_bytes = num_chains * core::mem::size_of::<RawConformationEntry>();
        let s3di_offset = (conf_dir_offset + conf_dir_bytes + 63) & !63;

        let num_cps = num_chains.div_ceil(STATE3DI_CHECKPOINT_STRIDE);
        let cp_byte_len = num_cps * core::mem::size_of::<u64>();
        let cp_aligned_len = (cp_byte_len + 63) & !63;
        let s3di_per_chain = packed_5bit_byte_len(16);
        let s3di_data_len = num_chains * s3di_per_chain;
        let s3di_total_bytes = (cp_aligned_len + s3di_data_len + 63) & !63;

        let soa_offset = (s3di_offset + s3di_total_bytes + 63) & !63;
        let soa_bytes = expected_soa_structure3d_byte_len(num_chains);
        let total_len = (soa_offset + soa_bytes + 4095) & !4095;

        let mut aligned_lines = vec![AlignedCacheLine([0u8; 64]); total_len / 64];
        let buf: &mut [u8] = bytemuck::cast_slice_mut(&mut aligned_lines);

        populate_synthetic_p3d_chain_and_conf_dirs(
            buf,
            chain_dir_offset,
            conf_dir_offset,
            num_chains,
        );

        for cp_idx in 0..num_cps {
            let cp_val = (cp_idx * STATE3DI_CHECKPOINT_STRIDE * s3di_per_chain) as u64;
            let off = s3di_offset + cp_idx * 8;
            buf[off..off + 8].copy_from_slice(&cp_val.to_le_bytes());
        }

        populate_synthetic_p3d_soa_section(buf, soa_offset, num_chains);

        let make_desc = |off: usize, len: usize| RawSectionDescriptor {
            shard_id: ShardId::MONOLITHIC.get(),
            pad: 0,
            crc32c: crc32c::crc32c(&buf[off..off + len]),
            offset: off as u64,
            byte_len: len as u64,
        };

        let mut p3d_hdr = RawP3dHeader {
            magic: P3D_MAGIC,
            version: P3D_VERSION,
            pad: [0; 7],
            flags: P3D_FLAG_HAS_PACKED_RESIDUES,
            num_chains: num_chains as u64,
            num_conformations: num_chains as u64,
            section_descriptors: [
                RawSectionDescriptor {
                    shard_id: ShardId::MONOLITHIC.get(),
                    pad: 0,
                    crc32c: 0,
                    offset: P3D_HEADER_OFFSET as u64,
                    byte_len: core::mem::size_of::<RawP3dHeader>() as u64,
                },
                make_desc(chain_dir_offset, chain_dir_bytes),
                make_desc(conf_dir_offset, conf_dir_bytes),
                make_desc(s3di_offset, s3di_total_bytes),
                make_desc(soa_offset, soa_bytes),
                RawSectionDescriptor {
                    shard_id: ShardId::MONOLITHIC.get(),
                    pad: 0,
                    crc32c: 0,
                    offset: 64,
                    byte_len: 0,
                },
            ],
            global_rans_cdfs: FrozenStaticCdfTables::zeroed(),
            syncmer_3di_descriptor: RawSectionDescriptor {
                shard_id: ShardId::MONOLITHIC.get(),
                pad: 0,
                crc32c: 0,
                offset: 0,
                byte_len: 0,
            },
        };
        let hdr_crc = compute_p3d_header_crc32c(&p3d_hdr);
        p3d_hdr.section_descriptors[0].crc32c = hdr_crc;
        let hdr_end = P3D_HEADER_OFFSET + core::mem::size_of::<RawP3dHeader>();
        buf[P3D_HEADER_OFFSET..hdr_end].copy_from_slice(bytemuck::bytes_of(&p3d_hdr));

        let mut sidecar = SidecarHeader {
            sidecar_magic: PV3D_SIDECAR_MAGIC,
            sidecar_kind: SidecarKind::Structure3d.as_u16(),
            section_count: u16::try_from(P3dSectionKind::PRIMARY_DESCRIPTOR_COUNT)
                .expect("fits in u16"),
            parent_p1d_crc32c: 0,
            parent_dataset_uuid: [0; 16],
            expected_num_seqs: u32::try_from(num_chains).expect("fits in u32"),
            flags: 0,
            payload_crc32c: hdr_crc,
            header_crc32c: 0,
            reserved: [0; 16],
        };
        sidecar.header_crc32c = compute_sidecar_header_crc32c(&sidecar);
        buf[..P3D_HEADER_OFFSET].copy_from_slice(bytemuck::bytes_of(&sidecar));
        aligned_lines
    }

    #[test]
    fn fast_open_boundary_validates_large_vault_and_verify_all_catches_interior_corruption() {
        let num_chains = MAX_FAST_OPEN_FULL_VALIDATE_CHAINS + 16;
        let mut aligned_lines = build_synthetic_p3d_index_bytes(num_chains);
        let buf: &mut [u8] = bytemuck::cast_slice_mut(&mut aligned_lines);

        assert!(
            P3dPinnedIndexView::parse_and_validate(buf, IntegrityPolicy::HeaderOnlyFastOpen)
                .is_ok()
        );
        assert!(
            P3dPinnedIndexView::parse_and_validate(buf, IntegrityPolicy::VerifyAllCrc32c).is_ok()
        );

        // Corrupt the last chain's seq_hash64 -> FastOpen boundary check must reject it in O(1)!
        let last_chain_off =
            HEADER_PAGE_BYTES + (num_chains - 1) * core::mem::size_of::<RawP3dChainEntry>();
        let saved_last = buf[last_chain_off..last_chain_off + 8].to_vec();
        buf[last_chain_off..last_chain_off + 8].fill(0);
        let err_last =
            P3dPinnedIndexView::parse_and_validate(buf, IntegrityPolicy::HeaderOnlyFastOpen)
                .err()
                .expect("corrupted last chain must fail HeaderOnlyFastOpen");
        assert!(err_last.to_string().contains("has zero SeqHash64"));
        buf[last_chain_off..last_chain_off + 8].copy_from_slice(&saved_last);

        // Corrupt an interior chain (idx = 500) and recompute ChainJoinDir CRC32C so section CRC passes:
        // HeaderOnlyFastOpen skips interior chain 500, while VerifyAllCrc32c catches it!
        let mid_chain_off = HEADER_PAGE_BYTES + 500 * core::mem::size_of::<RawP3dChainEntry>();
        buf[mid_chain_off..mid_chain_off + 8].fill(0);
        let chain_dir_bytes = num_chains * core::mem::size_of::<RawP3dChainEntry>();
        let new_chain_crc =
            crc32c::crc32c(&buf[HEADER_PAGE_BYTES..HEADER_PAGE_BYTES + chain_dir_bytes]);
        let hdr_end = P3D_HEADER_OFFSET + core::mem::size_of::<RawP3dHeader>();
        let mut hdr: RawP3dHeader = *bytemuck::from_bytes(&buf[P3D_HEADER_OFFSET..hdr_end]);
        hdr.section_descriptors[1].crc32c = new_chain_crc;
        let new_hdr_crc = compute_p3d_header_crc32c(&hdr);
        hdr.section_descriptors[0].crc32c = new_hdr_crc;
        buf[P3D_HEADER_OFFSET..hdr_end].copy_from_slice(bytemuck::bytes_of(&hdr));
        let mut sidecar: SidecarHeader = *bytemuck::from_bytes(&buf[..P3D_HEADER_OFFSET]);
        sidecar.payload_crc32c = new_hdr_crc;
        sidecar.header_crc32c = compute_sidecar_header_crc32c(&sidecar);
        buf[..P3D_HEADER_OFFSET].copy_from_slice(bytemuck::bytes_of(&sidecar));

        assert!(
            P3dPinnedIndexView::parse_and_validate(buf, IntegrityPolicy::HeaderOnlyFastOpen)
                .is_ok()
        );
        let err_mid = P3dPinnedIndexView::parse_and_validate(buf, IntegrityPolicy::VerifyAllCrc32c)
            .err()
            .expect("VerifyAllCrc32c must catch interior chain 500 corruption");
        assert!(err_mid.to_string().contains("Chain 500 has zero SeqHash64"));
    }

    #[test]
    fn accession_domain_query_parses_uniprot_pipe_and_uniref_prefixes() {
        let sp = AccessionDomainQuery::parse("sp|Q6GZX4|001R_FRG3G");
        assert_eq!(sp.raw_query, "sp|Q6GZX4|001R_FRG3G");
        assert_eq!(sp.stem_without_range, "001R_FRG3G");
        assert_eq!(sp.bare_accession, "Q6GZX4");
        assert_eq!(sp.domain_range_1based, None);
        assert_eq!(
            sp.join_probes(),
            ["sp|Q6GZX4|001R_FRG3G", "001R_FRG3G", "Q6GZX4", "001R"]
        );

        let tr = AccessionDomainQuery::parse("tr|A0A1R0GM38.1|A0A1R0GM38_9FUNG/10-80");
        assert_eq!(tr.stem_without_range, "A0A1R0GM38_9FUNG");
        assert_eq!(tr.bare_accession, "A0A1R0GM38");
        assert_eq!(
            tr.domain_range_1based.map(|(s, e)| (s.get(), e.get())),
            Some((10, 80))
        );
    }

    #[test]
    fn resolve_companion_p3d_path_prefers_structures_p3d() -> anyhow::Result<()> {
        let tmp = tempfile::tempdir()?;
        let dir = tmp.path();
        let vault_path = dir.join("pfam_a.pvault");
        std::fs::write(&vault_path, b"dummy")?;

        let legacy_stem = dir.join("pfam_a.p3d");
        std::fs::write(&legacy_stem, b"1234567890")?;
        let other_large = dir.join("afdb_swissprot.p3d");
        std::fs::write(&other_large, b"12345678901234567890")?;

        // Without structures.p3d, exact <stem>.p3d wins over larger unrelated .p3d
        assert_eq!(
            resolve_companion_p3d_path(&vault_path, None),
            Some(legacy_stem)
        );

        // Once structures.p3d exists, it takes canonical priority
        let canonical = dir.join("structures.p3d");
        std::fs::write(&canonical, b"1234")?;
        assert_eq!(
            resolve_companion_p3d_path(&vault_path, None),
            Some(canonical.clone())
        );
        assert_eq!(
            resolve_companion_p3d_path(&vault_path, Some(dir)),
            Some(canonical)
        );
        Ok(())
    }

    #[test]
    fn afdb_model_selector_zero_copy_16byte_and_file_guard() {
        use super::{AfdbModelSelector, P3dChainSelector, has_structure_file_extension};

        assert_eq!(core::mem::size_of::<P3dChainSelector<'_>>(), 16);

        let f1 = AfdbModelSelector::parse("AF-P04637-F1-model_v4").expect("parse AF v4 F1");
        assert_eq!(f1.ac, "P04637");
        assert_eq!(f1.fragment_num, 1);
        assert_eq!(f1.domain_range_1based, None);
        let mut buf = [0u8; 32];
        assert_eq!(f1.format_literal_afdb_key(&mut buf), Some("AF-P04637-F1"));
        assert_eq!(f1.format_tile_key(&mut buf), None);
        assert_eq!(f1.format_canonical_ac(&mut buf), Some("P04637"));

        let f2_ranged =
            AfdbModelSelector::parse("AF-Q15746-F2-model_v6/1500-1720").expect("parse AF v6 F2");
        assert_eq!(f2_ranged.ac, "Q15746");
        assert_eq!(f2_ranged.fragment_num, 2);
        assert_eq!(
            f2_ranged
                .domain_range_1based
                .map(|(s, e)| (s.get(), e.get())),
            Some((1500, 1720))
        );
        assert_eq!(
            f2_ranged.format_literal_afdb_key(&mut buf),
            Some("AF-Q15746-F2")
        );
        assert_eq!(f2_ranged.format_tile_key(&mut buf), Some("Q15746-F2"));
        assert_eq!(f2_ranged.format_canonical_ac(&mut buf), None);

        // Bare `<AC>-F<N>[-model_v<M>][/s1-e1]` parses iff `<AC>` is a canonical UniProt accession
        let bare_f2 = AfdbModelSelector::parse("Q15746-F2/1500-1560").expect("parse bare tile F2");
        assert_eq!(bare_f2.ac, "Q15746");
        assert_eq!(bare_f2.fragment_num, 2);
        assert_eq!(
            bare_f2.domain_range_1based.map(|(s, e)| (s.get(), e.get())),
            Some((1500, 1560))
        );
        for non_tile in ["P04637-2", "143B_HUMAN", "2J0H_A", "ACDEFGHIKLMNPQRSTVWY"] {
            assert!(
                AfdbModelSelector::parse(non_tile).is_none(),
                "{non_tile} must not parse as AfdbModelSelector"
            );
        }

        // File extensions must never parse as AfdbModelSelector and must trigger file-path guard
        for path_like in [
            "AF-P04637-F1-model_v4.pdb",
            "AF-P04637-F1-model_v4.cif",
            "AF-P04637-F1-model_v4.mmcif.gz",
        ] {
            assert!(has_structure_file_extension(path_like));
            assert!(AfdbModelSelector::parse(path_like).is_none());
        }
        assert!(AfdbModelSelector::parse("AF-P04637-F0-model_v4").is_none());
        assert!(AfdbModelSelector::parse("AF-NOT_UNIPROT-F1").is_none());
        assert!(AfdbModelSelector::parse("AF-P04637-F1-model_v").is_none());
    }
}
