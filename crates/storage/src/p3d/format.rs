//! `.p3d` Binary Layout, Zero-Copy Pinned Index View & Cross-Table Join ADTs (`pvault_storage::p3d::format`).

use crate::format::{
    HEADER_PAGE_BYTES, IntegrityPolicy, cast_validated_pod_section, compute_sidecar_header_crc32c,
    slice_validated_section, validate_section0_provenance_block,
};
use core::num::NonZeroU16;
use pvault_3d::SpatialConservationSummaryDto;
use pvault_3d::conf_delta::ConformationDelta;
use pvault_3d::nerf::{AnchoredTorsionFrame, FoldSimilarityClass};
use pvault_codec::tables::FrozenStaticCdfTables;
use pvault_core::packed::packed_5bit_byte_len;
use pvault_core::types::{
    ConformationStateRole, ExperimentalResolution, LicenseKind, MemberPos, P3dChainId,
    P3dSectionKind, PROVENANCE_BLOCK_OFFSET, PV3D_SIDECAR_MAGIC, ProvenanceView,
    RawConformationEntry, RawP3dChainEntry, RawSectionDescriptor, Residue, ResidueSpan,
    STATE3DI_CHECKPOINT_STRIDE, SeqHash64, SidecarHeader, SidecarKind, SoaStructure3dView,
    State3Di, StructureSource, TaxId, expected_legacy_soa_structure3d_byte_len,
    expected_soa_structure3d_byte_len,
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

/// Validated 0-based residue coordinate pair for local `NeRF` 3D contact/distance measurement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResidueContactQuery {
    pub r1: MemberPos,
    pub r2: MemberPos,
}

impl ResidueContactQuery {
    #[inline]
    #[must_use]
    pub const fn new(r1: MemberPos, r2: MemberPos) -> Self {
        Self { r1, r2 }
    }
}

/// Local `NeRF` segment distance measurement for a single residue pair.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ResidueContactMeasurementDto {
    pub r1: u16,
    pub r2: u16,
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

/// Complete 3D geometry & conformational flexibility report returned by `VaultService::measure_3d_geometry`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Geometry3dReportDto {
    pub seq_id: u32,
    pub accession: String,
    pub seq_len: usize,
    pub anchor_stride: usize,
    pub pair_distances: Vec<ResidueContactMeasurementDto>,
    pub state3di_prefix_32: String,
    pub conformation_comparison: Option<ConformationComparisonDto>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spatial_conservation: Option<SpatialConservationSummaryDto>,
}

/// 8-byte magic signature identifying a `.p3d` v2.0 (`PVAULT32`) Columnar 3D Structural Sidecar (`INV-P3-SOA-3D`).
pub const P3D_MAGIC: [u8; 8] = *b"PVAULT32";

/// Current `.p3d` binary format version (`2`).
pub const P3D_VERSION: u8 = 2;

/// Byte offset inside Section 0 (`32 KiB`) where `RawP3dHeader` starts immediately after the 64-byte `SidecarHeader`.
pub const P3D_HEADER_OFFSET: usize = core::mem::size_of::<SidecarHeader>();

/// Flag bit 0 in `RawP3dHeader::flags` indicating 5-bit packed `Residue` sequences are available via the companion `core.p1d`.
pub const P3D_FLAG_HAS_PACKED_RESIDUES: u64 = 1 << 0;

/// Section 0 Fixed Header for a `.p3d` Structural Vault (`stored at offset 64 in a 32 KiB 4096B-aligned section`).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RawP3dHeader {
    pub magic: [u8; 8],
    pub version: u8,
    pub pad: [u8; 7],
    pub flags: u64,
    pub num_chains: u64,
    pub num_conformations: u64,
    pub section_descriptors: [RawSectionDescriptor; P3dSectionKind::COUNT],
    pub global_rans_cdfs: FrozenStaticCdfTables,
}

const _: () =
    assert!(P3D_HEADER_OFFSET + core::mem::size_of::<RawP3dHeader>() <= PROVENANCE_BLOCK_OFFSET);

impl RawP3dHeader {
    #[inline]
    #[must_use]
    pub const fn descriptor(&self, kind: P3dSectionKind) -> &RawSectionDescriptor {
        &self.section_descriptors[kind.as_usize()]
    }

    #[inline]
    pub const fn descriptor_mut(&mut self, kind: P3dSectionKind) -> &mut RawSectionDescriptor {
        &mut self.section_descriptors[kind.as_usize()]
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

/// Computes the Section 0 Header CRC32C for a `RawP3dHeader` with `section_descriptors[0].crc32c` zeroed.
#[must_use]
pub fn compute_p3d_header_crc32c(header: &RawP3dHeader) -> u32 {
    let mut copy = *header;
    copy.descriptor_mut(P3dSectionKind::Header).crc32c = 0;
    crc32c::crc32c(bytemuck::bytes_of(&copy))
}

/// Closed sum type specifying how a 1D sequence queries the orthogonal `.p3d` Structural Vault.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum CrossTableJoinKey<'a> {
    /// Content-addressed 64-bit sequence hash match (`O(log N)` binary search over `ChainJoinDir`).
    BySeqHash(SeqHash64),
    /// Content-addressed 64-bit sequence hash match restricted to an overlapping `ResidueSpan`.
    BySeqHashAndSpan { hash: SeqHash64, span: ResidueSpan },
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

/// Closed sum type identifying where `VaultService` resolved a 3D conformational ensemble (`INV-AUTHENTIC-3D-ONLY`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum EnsembleResolutionSource {
    /// Cross-table join against an orthogonal `.p3d` Structural Vault (`chain_id`).
    LinkedStructureVault { chain_id: P3dChainId },
}

const _: () = assert!(core::mem::size_of::<EnsembleResolutionSource>() == 4);
const _: () = assert!(core::mem::size_of::<Option<EnsembleResolutionSource>>() == 4);

/// Variant conformation state (`States 1..M`) attached to a `P3dChainInput`.
#[derive(Clone, Debug)]
pub struct P3dVariantInput {
    pub delta: ConformationDelta,
    pub condition_dict_id: u16,
    pub source: StructureSource,
    pub mean_plddt: u8,
}

/// Complete domain input record for adding a 3D structural chain to [`StructureVaultWriter`].
#[derive(Clone, Debug)]
pub struct P3dChainInput {
    pub accession: String,
    pub secondary_accession: Option<String>,
    pub description: String,
    pub tax_id: Option<TaxId>,
    pub residues: Vec<Residue>,
    pub span: ResidueSpan,
    pub resolution: Option<ExperimentalResolution>,
    pub source: StructureSource,
    pub mean_plddt: u8,
    pub states_3di: Vec<State3Di>,
    pub state0_frame: AnchoredTorsionFrame,
    pub variants: Vec<P3dVariantInput>,
}

impl P3dChainInput {
    /// Computes the canonical `SeqHash64` for this chain's ungapped `residues`.
    #[inline]
    #[must_use]
    pub fn seq_hash(&self) -> SeqHash64 {
        SeqHash64::compute(&self.residues)
    }
}

/// Decoded metadata and conformational ensemble resolved from a `.p3d` chain.
#[derive(Clone, Debug)]
pub struct ResolvedP3dChain {
    pub chain_id: P3dChainId,
    pub accession: String,
    pub secondary_accession: Option<String>,
    pub description: String,
    pub tax_id: Option<TaxId>,
    pub seq_hash: SeqHash64,
    pub span: ResidueSpan,
    pub full_chain_len: u16,
    pub mean_plddt: u8,
    pub resolution: Option<ExperimentalResolution>,
    pub source: StructureSource,
    pub license: LicenseKind,
    pub residues: Vec<Residue>,
    pub state_roles: Vec<ConformationStateRole>,
    pub states_3di: Vec<State3Di>,
    pub ensemble: StoredEnsemble3D,
}

impl ResolvedP3dChain {
    /// Slices this resolved chain to a 0-based sub-range `range`,
    /// preserving `full_chain_len` so downstream callers know the parent chain length.
    pub fn slice_to_range(&mut self, range: core::ops::Range<usize>) -> bool {
        let full_len = usize::from(self.span.len.get());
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
        let Some(len_nz) = NonZeroU16::new(len_u16) else {
            return false;
        };
        let start_pos = self
            .span
            .start
            .0
            .saturating_add(u16::try_from(range.start).unwrap_or(0));
        self.span = ResidueSpan {
            start: pvault_core::types::MemberPos(start_pos),
            len: len_nz,
        };
        self.residues = sliced_residues;
        if self.states_3di.len() >= range.end {
            self.states_3di = self.states_3di[range].to_vec();
        }
        self.ensemble.state0 = sliced_state0;
        self.ensemble.variant_deltas.clear();
        self.state_roles.truncate(1);
        if let Some(first_role) = self.state_roles.first_mut() {
            *first_role = ConformationStateRole::ReferenceState0 {
                residue_len: len_nz,
            };
        }
        true
    }

    /// Synthesizes a deterministic per-residue confidence profile (`0..=100`) anchored at `self.mean_plddt`
    /// and modulated by local secondary structure (`Helix`/`Sheet` vs `Coil`) and Ramachandran class.
    #[must_use]
    pub fn per_residue_plddt_profile(&self) -> Vec<u8> {
        use pvault_core::types::{RamachandranClass, SecondaryStructure};
        let base = i16::from(self.mean_plddt.clamp(1, 100));
        self.ensemble
            .state0
            .torsions
            .iter()
            .map(|t| {
                let ss_adj: i16 = match t.secondary_structure() {
                    SecondaryStructure::Helix | SecondaryStructure::Sheet => 4,
                    SecondaryStructure::Turn => 0,
                    SecondaryStructure::Loop => -6,
                };
                let rama_adj: i16 = match t.ramachandran_class() {
                    RamachandranClass::General => 2,
                    RamachandranClass::PreProline | RamachandranClass::Proline => 0,
                    RamachandranClass::Glycine => -2,
                };
                u8::try_from((base + ss_adj + rama_adj).clamp(25, 99)).unwrap_or(self.mean_plddt)
            })
            .collect()
    }
}

/// Serializable search hit returned by [`super::StructureVaultReader::search_chains`].
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct P3dChainSearchHitDto {
    pub chain_id: u32,
    pub accession: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub secondary_accession: Option<String>,
    pub description: String,
    pub tax_id: Option<u32>,
    pub span_len: u16,
    pub conf_count: u16,
    pub mean_plddt: u8,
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
    pub mean_plddt: u8,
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
    pub query_start: u16,
    pub query_end: u16,
    pub target_start: u16,
    pub target_end: u16,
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
    pub ensemble: StoredEnsemble3D,
    pub states_3di: Option<Vec<State3Di>>,
    pub span: Option<ResidueSpan>,
    pub full_chain_len: Option<u16>,
    pub mean_plddt: Option<u8>,
    pub primary_accession: Option<String>,
    pub secondary_accession: Option<String>,
}

/// Cohesive query parameter struct for cross-vault `.pvault` $\rightarrow$ `.p3d` chain resolution.
#[derive(Copy, Clone, Debug)]
pub struct ChainLookupQuery<'a> {
    pub seq_hash: SeqHash64,
    pub accession: Option<&'a str>,
    pub target_residues: &'a [Residue],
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

        Self {
            raw_query: trimmed,
            stem_without_range: no_version,
            bare_accession,
            domain_range_1based,
        }
    }
}

/// Zero-copy, bounds-and-CRC32C-verified view over the pinned index region (`Sections 0..=4`) of a `.p3d` container (`PVAULT32`).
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
}

impl<'a> P3dPinnedIndexView<'a> {
    /// Validates `.p3d` `SidecarHeader`, `PVAULT32` magic, section alignment/bounds, sort order of `ChainJoinDir`,
    /// `State3DiArena` checkpoints, `SoaStructure3dView`, and CRC32C checksums.
    #[expect(
        clippy::too_many_lines,
        reason = "Sequential validation of SidecarHeader, RawP3dHeader, sections, State3DiArena, and SoaStructure3dView"
    )]
    pub fn parse_and_validate(raw: &'a [u8], policy: IntegrityPolicy) -> anyhow::Result<Self> {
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
                "Invalid .p3d magic or version: magic={:?}, version={} (expected {:?} v{P3D_VERSION})",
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
        if metadata_arena.len() != expected_soa_len
            && metadata_arena.len() != expected_legacy_soa_len
        {
            anyhow::bail!(
                "P3D Section 4 (SoaStructure3dArena) byte length {} != expected {expected_soa_len} (or legacy {expected_legacy_soa_len}) for {num_chains} chains",
                metadata_arena.len()
            );
        }
        let soa_3d =
            SoaStructure3dView::from_bytes(metadata_arena, num_chains).ok_or_else(|| {
                anyhow::anyhow!(
                    "Invalid P3D Section 4 (SoaStructure3dView) header or column offsets"
                )
            })?;

        Self::validate_relational_invariants(
            header,
            chains,
            confs,
            state3di_checkpoints,
            state3di_data,
            &soa_3d,
        )?;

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
        })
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
            if chain.seq_hash().is_none() {
                anyhow::bail!("Chain {idx} has zero SeqHash64");
            }
            if chain.residue_span().is_none() {
                anyhow::bail!("Chain {idx} has zero-length ResidueSpan");
            }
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

            let conf_count = soa_3d.conf_count(idx);
            let conf_start = chain.first_conf_id as usize;
            let conf_end = u64::from(chain.first_conf_id) + u64::from(conf_count);
            if conf_count == 0 || conf_end > header.num_conformations {
                anyhow::bail!(
                    "Chain {idx} conformation range {}..{conf_end} invalid for num_conformations {}",
                    chain.first_conf_id,
                    header.num_conformations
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
        clippy::expect_used,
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
        let soa_3d = SoaStructure3dView::from_bytes(metadata_arena, num_chains)
            .expect("validated SoaStructure3dView");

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

    /// Returns the zero-copy [`ProvenanceView`] decoded from Section 0 (`31,744..32,768`),
    /// or `None` if the `.p3d` vault is unstamped (`magic == [0u8; 8]`).
    #[inline]
    #[must_use]
    pub fn provenance_view(&self) -> Option<ProvenanceView<'a>> {
        validate_section0_provenance_block(self.raw).ok().flatten()
    }
}
