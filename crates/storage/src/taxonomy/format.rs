//! `.pvtax` (`PVTAX10\0`) Binary Layout Specification, Niche Types & Query ADTs
//! (`pvault_storage::taxonomy::format`).

use std::fs::File;
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use bytemuck::{Pod, Zeroable};
use memmap2::Mmap;
use pvault_core::types::TaxId;
use pvault_core::types::provenance::PROVENANCE_BLOCK_BYTES;

#[inline]
pub(super) fn map_readonly_file(file: &File) -> Result<Mmap> {
    #[expect(
        unsafe_code,
        reason = "Mmap::map over read-only taxonomy input or immutable .pvtax sidecar snapshot"
    )]
    // SAFETY: `.pvtax` sidecars and MMseqs2 taxonomy files are read-only analytical snapshots.
    let mmap = unsafe { Mmap::map(file)? };
    Ok(mmap)
}

/// 8-byte magic header for `.pvtax` taxonomy side-tables (`"PVTAX10\0"`).
pub const PVTAX_MAGIC: [u8; 8] = *b"PVTAX10\0";

/// Current wire version for `.pvtax` side-tables (`2`, with Section 5 `VaultSuperkingdomBitmaps`).
pub const PVTAX_VERSION: u32 = 2;

/// Section 0 total size: 128-byte `RawPvtaxHeader` + 1024-byte `RawProvenanceBlock` (`1,152` bytes, 18 cache lines).
pub const PVTAX_SECTION0_BYTES: usize = 128 + PROVENANCE_BLOCK_BYTES;

/// 1-based pre-order Euler-tour DFS rank (`1..=N_nodes`, `RM-89`).
///
/// Uses `NonZeroU32` so `size_of::<Option<DfsRank>>() == 4`.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DfsRank(pub NonZeroU32);

const _: () = assert!(std::mem::size_of::<Option<DfsRank>>() == 4);

impl DfsRank {
    /// Creates a 1-based [`DfsRank`] from a raw `u32` (`0` returns `None`).
    #[inline]
    #[must_use]
    pub const fn new(raw: u32) -> Option<Self> {
        match NonZeroU32::new(raw) {
            Some(nz) => Some(Self(nz)),
            None => None,
        }
    }

    /// Returns the raw 1-based `u32` rank.
    #[inline]
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0.get()
    }
}

/// Closed Euler-tour DFS subtree interval `[start, end]` (`8 B`, `RM-89`).
///
/// Any taxon with `dfs_rank` belongs to this clade if and only if
/// `self.contains(dfs_rank)` (`2` integer register comparisons).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct EulerInterval {
    pub start: DfsRank,
    pub end: DfsRank,
}

impl EulerInterval {
    /// Returns `true` iff `rank` lies within `[self.start, self.end]`.
    #[inline]
    #[must_use]
    pub const fn contains(self, rank: DfsRank) -> bool {
        rank.get() >= self.start.get() && rank.get() <= self.end.get()
    }

    /// Number of taxonomy tree nodes contained in this subtree (`>= 1`).
    #[inline]
    #[must_use]
    pub const fn subtree_len(self) -> u32 {
        self.end.get().saturating_sub(self.start.get()) + 1
    }
}

/// 1-based index into Section 1 (`InternalCladeTable`, `RM-89`).
///
/// Uses `NonZeroU32` so `size_of::<Option<CladeNodeIdx>>() == 4`.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CladeNodeIdx(pub NonZeroU32);

const _: () = assert!(std::mem::size_of::<Option<CladeNodeIdx>>() == 4);

impl CladeNodeIdx {
    /// Creates a 1-based [`CladeNodeIdx`] from a raw `u32` (`0` returns `None`).
    #[inline]
    #[must_use]
    pub const fn new(raw: u32) -> Option<Self> {
        match NonZeroU32::new(raw) {
            Some(nz) => Some(Self(nz)),
            None => None,
        }
    }

    /// Returns the 0-based slice index into Section 1.
    #[inline]
    #[must_use]
    pub const fn zero_based(self) -> usize {
        (self.0.get() - 1) as usize
    }
}

/// Canonical taxonomic rank with non-zero discriminants (`size_of::<Option<TaxRankKind>>() == 1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum TaxRankKind {
    Superkingdom = 1,
    Domain = 2,
    Realm = 3,
    Kingdom = 4,
    Subkingdom = 5,
    Superphylum = 6,
    Phylum = 7,
    Subphylum = 8,
    Infraphylum = 9,
    Superclass = 10,
    Class = 11,
    Subclass = 12,
    Infraclass = 13,
    Cohort = 14,
    Superorder = 15,
    Order = 16,
    Suborder = 17,
    Infraorder = 18,
    Parvorder = 19,
    Superfamily = 20,
    Family = 21,
    Subfamily = 22,
    Tribe = 23,
    Subtribe = 24,
    Genus = 25,
    Subgenus = 26,
    SpeciesGroup = 27,
    SpeciesSubgroup = 28,
    Species = 29,
    Subspecies = 30,
    Strain = 31,
    Isolate = 32,
    Serotype = 33,
    Forma = 34,
    Varietas = 35,
    Clade = 36,
    NoRank = 255,
}

const _: () = assert!(std::mem::size_of::<Option<TaxRankKind>>() == 1);

impl TaxRankKind {
    /// Parses an NCBI / `MMseqs2` rank string into a [`TaxRankKind`].
    #[must_use]
    pub fn from_rank_str(s: &str) -> Option<Self> {
        match s.trim() {
            "" => None,
            "superkingdom" | "acellular root" => Some(Self::Superkingdom),
            "domain" => Some(Self::Domain),
            "realm" => Some(Self::Realm),
            "kingdom" => Some(Self::Kingdom),
            "subkingdom" => Some(Self::Subkingdom),
            "superphylum" => Some(Self::Superphylum),
            "phylum" => Some(Self::Phylum),
            "subphylum" => Some(Self::Subphylum),
            "infraphylum" => Some(Self::Infraphylum),
            "superclass" => Some(Self::Superclass),
            "class" => Some(Self::Class),
            "subclass" => Some(Self::Subclass),
            "infraclass" => Some(Self::Infraclass),
            "cohort" | "subcohort" => Some(Self::Cohort),
            "superorder" => Some(Self::Superorder),
            "order" => Some(Self::Order),
            "suborder" => Some(Self::Suborder),
            "infraorder" => Some(Self::Infraorder),
            "parvorder" => Some(Self::Parvorder),
            "superfamily" => Some(Self::Superfamily),
            "family" => Some(Self::Family),
            "subfamily" => Some(Self::Subfamily),
            "tribe" => Some(Self::Tribe),
            "subtribe" => Some(Self::Subtribe),
            "genus" => Some(Self::Genus),
            "subgenus" => Some(Self::Subgenus),
            "species group" => Some(Self::SpeciesGroup),
            "species subgroup" => Some(Self::SpeciesSubgroup),
            "species" => Some(Self::Species),
            "subspecies" => Some(Self::Subspecies),
            "strain" | "biotype" | "pathogroup" => Some(Self::Strain),
            "isolate" => Some(Self::Isolate),
            "serotype" | "serogroup" => Some(Self::Serotype),
            "forma" | "forma specialis" => Some(Self::Forma),
            "varietas" | "morph" => Some(Self::Varietas),
            "clade" | "cellular root" => Some(Self::Clade),
            _ => Some(Self::NoRank),
        }
    }

    /// Encodes `Option<TaxRankKind>` into a single byte (`0` for `None`).
    #[inline]
    #[must_use]
    pub const fn to_raw_u8(opt: Option<Self>) -> u8 {
        match opt {
            Some(k) => k as u8,
            None => 0,
        }
    }

    /// Decodes a raw `u8` into `Option<TaxRankKind>`.
    #[inline]
    #[must_use]
    pub const fn from_raw_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => None,
            1 => Some(Self::Superkingdom),
            2 => Some(Self::Domain),
            3 => Some(Self::Realm),
            4 => Some(Self::Kingdom),
            5 => Some(Self::Subkingdom),
            6 => Some(Self::Superphylum),
            7 => Some(Self::Phylum),
            8 => Some(Self::Subphylum),
            9 => Some(Self::Infraphylum),
            10 => Some(Self::Superclass),
            11 => Some(Self::Class),
            12 => Some(Self::Subclass),
            13 => Some(Self::Infraclass),
            14 => Some(Self::Cohort),
            15 => Some(Self::Superorder),
            16 => Some(Self::Order),
            17 => Some(Self::Suborder),
            18 => Some(Self::Infraorder),
            19 => Some(Self::Parvorder),
            20 => Some(Self::Superfamily),
            21 => Some(Self::Family),
            22 => Some(Self::Subfamily),
            23 => Some(Self::Tribe),
            24 => Some(Self::Subtribe),
            25 => Some(Self::Genus),
            26 => Some(Self::Subgenus),
            27 => Some(Self::SpeciesGroup),
            28 => Some(Self::SpeciesSubgroup),
            29 => Some(Self::Species),
            30 => Some(Self::Subspecies),
            31 => Some(Self::Strain),
            32 => Some(Self::Isolate),
            33 => Some(Self::Serotype),
            34 => Some(Self::Forma),
            35 => Some(Self::Varietas),
            36 => Some(Self::Clade),
            _ => Some(Self::NoRank),
        }
    }

    /// Returns the canonical lowercase rank label.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Superkingdom => "superkingdom",
            Self::Domain => "domain",
            Self::Realm => "realm",
            Self::Kingdom => "kingdom",
            Self::Subkingdom => "subkingdom",
            Self::Superphylum => "superphylum",
            Self::Phylum => "phylum",
            Self::Subphylum => "subphylum",
            Self::Infraphylum => "infraphylum",
            Self::Superclass => "superclass",
            Self::Class => "class",
            Self::Subclass => "subclass",
            Self::Infraclass => "infraclass",
            Self::Cohort => "cohort",
            Self::Superorder => "superorder",
            Self::Order => "order",
            Self::Suborder => "suborder",
            Self::Infraorder => "infraorder",
            Self::Parvorder => "parvorder",
            Self::Superfamily => "superfamily",
            Self::Family => "family",
            Self::Subfamily => "subfamily",
            Self::Tribe => "tribe",
            Self::Subtribe => "subtribe",
            Self::Genus => "genus",
            Self::Subgenus => "subgenus",
            Self::SpeciesGroup => "species group",
            Self::SpeciesSubgroup => "species subgroup",
            Self::Species => "species",
            Self::Subspecies => "subspecies",
            Self::Strain => "strain",
            Self::Isolate => "isolate",
            Self::Serotype => "serotype",
            Self::Forma => "forma",
            Self::Varietas => "varietas",
            Self::Clade => "clade",
            Self::NoRank => "no rank",
        }
    }
}

/// Closed sum type identifying the input source for compiling `tax.pvtax` (`RM-89`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TaxonomyInputSource {
    /// `MMseqs2` `NcbiTaxonomy` binary v2 dump (e.g., `uniref30_2601_db_taxonomy`).
    MmseqsBinaryDump(PathBuf),
    /// Standard NCBI `taxdump` directory containing `nodes.dmp`, `names.dmp`, and optional `merged.dmp`.
    NcbiTaxdumpDir(PathBuf),
    /// Gzipped NCBI `taxdump.tar.gz` / `.tgz` archive containing `nodes.dmp`, `names.dmp`, and optional `merged.dmp`.
    NcbiTaxdumpTarGz(PathBuf),
}

impl TaxonomyInputSource {
    /// Auto-detects whether `path` is an NCBI `taxdump` directory, `.tar.gz` archive, or `MMseqs2` binary `*_taxonomy` file.
    ///
    /// # Errors
    /// Returns an error if `path` does not exist or cannot be classified.
    pub fn detect(path: impl AsRef<Path>) -> Result<Self> {
        let p = path.as_ref();
        ensure!(
            p.exists(),
            "Taxonomy input path {} does not exist",
            p.display()
        );
        if p.is_dir() {
            let nodes = p.join("nodes.dmp");
            if nodes.is_file() {
                return Ok(Self::NcbiTaxdumpDir(p.to_path_buf()));
            }
            for entry in std::fs::read_dir(p)
                .with_context(|| format!("Failed to list directory {}", p.display()))?
            {
                let entry = entry?;
                let name = entry.file_name();
                if name.to_string_lossy().ends_with("_taxonomy") && entry.path().is_file() {
                    return Ok(Self::MmseqsBinaryDump(entry.path()));
                }
            }
            bail!(
                "Directory {} contains neither nodes.dmp nor a *_taxonomy binary dump",
                p.display()
            );
        }
        let has_tgz_ext = p
            .extension()
            .and_then(|s| s.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("tgz") || ext.eq_ignore_ascii_case("gz"));
        if has_tgz_ext {
            return Ok(Self::NcbiTaxdumpTarGz(p.to_path_buf()));
        }
        Ok(Self::MmseqsBinaryDump(p.to_path_buf()))
    }
}

/// Query selector for Tier-0 `clade` / `clade_id` predicates (`RM-89`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum CladeSelector {
    /// Taxonomic clade identified by numeric `TaxId` (`clade_id = 40674` or `clade = '40674'`).
    ByTaxId(TaxId),
    /// Taxonomic clade identified by scientific name (`clade = 'Mammalia'`).
    ByName(String),
}

impl CladeSelector {
    /// Parses a string literal or numeric token into a [`CladeSelector`].
    #[must_use]
    pub fn parse(raw: &str) -> Self {
        let trimmed = raw.trim();
        if let Ok(id) = trimmed.parse::<u32>()
            && let Some(tax_id) = TaxId::new(id)
        {
            return Self::ByTaxId(tax_id);
        }
        Self::ByName(trimmed.to_string())
    }
}

/// Execution plan selected by `MetadataIndex::eval_clade_bitmap` after intersecting a clade's
/// [`EulerInterval`] with the vault's distinct `tax_id_keys` (`RM-89`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CladeEvalPlan {
    /// No taxa in this vault belong to the requested clade.
    Empty,
    /// Exactly one distinct `tax_id_keys` index in this vault belongs to the clade.
    SingleTaxon(usize),
    /// `2..=512` distinct `tax_id_keys` indices in this vault belong to the clade (evaluated via `MultiOps::or`).
    SparseMultiUnion(Vec<usize>),
    /// `> 512` distinct `tax_id_keys` indices in this vault belong to the clade (evaluated via planar `seq_tax_u16`/`u32` scan).
    DensePlanarScan(EulerInterval),
}

/// 128-byte Section 0 header of a `.pvtax` container (`#[repr(C)]`, `Pod`, `Zeroable`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct RawPvtaxHeader {
    pub magic: [u8; 8],
    pub version: u32,
    /// Number of embedded vault superkingdom bitmap tables in Section 5 (`0` if none).
    pub num_vault_sk_tables: u32,
    pub num_nodes: u32,
    pub num_internal_clades: u32,
    pub max_tax_id: u32,
    pub euler_tour_crc32c: u32,
    pub sec1_clades_offset: u64,
    pub sec1_clades_len: u64,
    pub sec2_nodes_offset: u64,
    pub sec2_nodes_len: u64,
    pub sec3_lookup_offset: u64,
    pub sec3_lookup_len: u64,
    pub sec4_names_offset: u64,
    pub sec4_names_len: u64,
    pub sec1_clades_crc32c: u32,
    pub sec2_nodes_crc32c: u32,
    pub sec3_lookup_crc32c: u32,
    pub sec4_names_crc32c: u32,
    /// Section 5 (`VaultSuperkingdomBitmaps`) byte offset divided by 64 (`0` if empty).
    pub sec5_vault_sk_offset_div64: u32,
    /// Section 5 (`VaultSuperkingdomBitmaps`) total byte length (`0` if empty).
    pub sec5_vault_sk_len: u32,
    /// Section 5 (`VaultSuperkingdomBitmaps`) CRC32C checksum (`0` if empty).
    pub sec5_vault_sk_crc32c: u32,
    pub header_crc32c: u32,
}

const _: () = assert!(std::mem::size_of::<RawPvtaxHeader>() == 128);
pub(super) const PVTAX_HEADER_CRC_BYTES: usize =
    core::mem::offset_of!(RawPvtaxHeader, header_crc32c);
const _: () = assert!(PVTAX_HEADER_CRC_BYTES == 124);

/// 24-byte directory header for a single `.pvault` database's pre-materialized superkingdom bitmaps
/// in Section 5 (`VaultSuperkingdomBitmaps`, `#[repr(C)]`, `Pod`, `Zeroable`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct RawPvtaxVaultSkDirEntry {
    pub num_seqs_le: u32,
    pub tax_dir_count_le: u32,
    pub tax_dir_crc32c_le: u32,
    pub num_slots_le: u32,
    pub vault_block_byte_len_le: u32,
    pub block_crc32c_le: u32,
}

const _: () = assert!(std::mem::size_of::<RawPvtaxVaultSkDirEntry>() == 24);

/// 16-byte slot descriptor for a single superkingdom `RoaringBitmap` inside a Section 5 vault block.
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct RawPvtaxSkBitmapEntry {
    pub superkingdom_tax_id_le: u32,
    pub bitmap_rel_offset_le: u32,
    pub bitmap_byte_len_le: u32,
    pub bitmap_crc32c_le: u32,
}

const _: () = assert!(std::mem::size_of::<RawPvtaxSkBitmapEntry>() == 16);

/// 16-byte POD entry in Section 1 (`InternalCladeTable`, 4 entries per 64B cache line).
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct RawCladeNode {
    pub tax_id_le: u32,
    pub dfs_start_le: u32,
    pub dfs_end_le: u32,
    /// Lower 24 bits: 1-based parent `CladeNodeIdx` (`0` = None); upper 8 bits: `TaxRankKind` raw `u8`.
    pub parent_clade_u24_and_rank_u8: u32,
}

const _: () = assert!(std::mem::size_of::<RawCladeNode>() == 16);

impl RawCladeNode {
    /// Decodes the [`EulerInterval`] of this internal clade.
    #[inline]
    #[must_use]
    pub fn euler_interval(self) -> Option<EulerInterval> {
        Some(EulerInterval {
            start: DfsRank::new(u32::from_le(self.dfs_start_le))?,
            end: DfsRank::new(u32::from_le(self.dfs_end_le))?,
        })
    }

    /// Decodes the optional parent [`CladeNodeIdx`].
    #[inline]
    #[must_use]
    pub fn parent_clade_idx(self) -> Option<CladeNodeIdx> {
        let raw = u32::from_le(self.parent_clade_u24_and_rank_u8) & 0x00FF_FFFF;
        CladeNodeIdx::new(raw)
    }

    /// Decodes the optional [`TaxRankKind`].
    #[inline]
    #[must_use]
    pub fn rank(self) -> Option<TaxRankKind> {
        let raw = (u32::from_le(self.parent_clade_u24_and_rank_u8) >> 24) as u8;
        TaxRankKind::from_raw_u8(raw)
    }
}

/// 32-byte POD entry in Section 2 (`TaxNodeTable`, 2 entries per 64B cache line).
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct RawTaxNodeEntry {
    pub tax_id_le: u32,
    pub parent_tax_id_le: u32,
    pub dfs_start_le: u32,
    pub dfs_end_le: u32,
    pub species_tax_id_le: u32,
    pub genus_tax_id_le: u32,
    pub superkingdom_tax_id_le: u32,
    /// Lower 24 bits: 1-based `CladeNodeIdx` (`0` = leaf); upper 8 bits: `TaxRankKind` raw `u8`.
    pub clade_u24_and_rank_u8: u32,
}

const _: () = assert!(std::mem::size_of::<RawTaxNodeEntry>() == 32);

/// Zero-copy decoded view of a single taxonomy node in `TaxPvtaxView`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct TaxNodeView<'a> {
    pub node_idx: usize,
    pub tax_id: TaxId,
    pub parent_tax_id: Option<TaxId>,
    pub euler: EulerInterval,
    pub species_tax_id: Option<TaxId>,
    pub genus_tax_id: Option<TaxId>,
    pub superkingdom_tax_id: Option<TaxId>,
    pub clade_idx: Option<CladeNodeIdx>,
    pub rank: Option<TaxRankKind>,
    pub scientific_name: &'a str,
}

#[derive(Clone, Debug)]
pub(super) struct ParsedTaxNode {
    pub(super) tax_id: u32,
    pub(super) parent_tax_id: u32,
    pub(super) rank: Option<TaxRankKind>,
    pub(super) scientific_name: String,
}

#[inline]
pub(super) const fn align_up_64(offset: usize) -> usize {
    (offset + 63) & !63
}

/// Summary statistics returned by [`TaxPvtaxBuilder::build_to_file`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct TaxPvtaxBuildStats {
    pub num_nodes: u32,
    pub num_internal_clades: u32,
    pub max_tax_id: u32,
    pub num_vault_superkingdom_tables: u32,
    pub total_bytes: u64,
}

#[inline]
pub(super) fn cmp_ascii_case_insensitive_bytes(a: &[u8], b: &[u8]) -> std::cmp::Ordering {
    for (&ba, &bb) in a.iter().zip(b.iter()) {
        let la = ba.to_ascii_lowercase();
        let lb = bb.to_ascii_lowercase();
        match la.cmp(&lb) {
            std::cmp::Ordering::Equal => {}
            non_eq => return non_eq,
        }
    }
    a.len().cmp(&b.len())
}

#[inline]
pub(super) fn cmp_ascii_case_insensitive(a: &str, b: &str) -> std::cmp::Ordering {
    cmp_ascii_case_insensitive_bytes(a.as_bytes(), b.as_bytes())
}
