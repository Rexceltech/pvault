//! Zero-Copy 64-Byte-Aligned NCBI Taxonomy Side-Table (`tax.pvtax`, `RM-89`).
//!
//! Provides an $O(1)$ Euler-tour interval tree, merged `TaxId` redirector, strain-to-species
//! lineage normalizer, and scientific name CSR dictionary over the full `2.85M`-node NCBI
//! taxonomy tree without inflating `.pvault` Section 4.

use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail, ensure};
use bytemuck::{Pod, Zeroable};
use crc32c::crc32c;
use memmap2::Mmap;
use pvault_core::sha256::Sha256Hasher;
use pvault_core::types::TaxId;
use pvault_core::types::provenance::{
    BiologicalContentDigest, DatasetProvenance, OwnedInputArtifact, OwnedInputLineageTopology,
    PROVENANCE_BLOCK_BYTES, ProvenancePreset, ProvenanceView, RawProvenanceBlock,
};

use crate::format::IntegrityPolicy;
use crate::metadata::{MetadataIndex, ZeroCopyStringTable};
use roaring::RoaringBitmap;

#[inline]
fn map_readonly_file(file: &File) -> Result<Mmap> {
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
const PVTAX_HEADER_CRC_BYTES: usize = core::mem::offset_of!(RawPvtaxHeader, header_crc32c);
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
struct ParsedTaxNode {
    tax_id: u32,
    parent_tax_id: u32,
    rank: Option<TaxRankKind>,
    scientific_name: String,
}

#[inline]
const fn align_up_64(offset: usize) -> usize {
    (offset + 63) & !63
}

/// Persists `.pvtax` bytes atomically via a unique sibling `.tmp_<name>.<rand>` file,
/// `sync_data()`, `persist()` (`rename(2)`), and parent directory `fsync`.
fn write_atomic_pvtax(target_path: &Path, bytes: &[u8]) -> Result<()> {
    let parent_dir = match target_path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    let file_name = target_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("tax.pvtax");
    let mut tmp = tempfile::Builder::new()
        .prefix(&format!(".tmp_{file_name}."))
        .tempfile_in(parent_dir)
        .with_context(|| {
            format!(
                "Failed to create staging temp file in {}",
                parent_dir.display()
            )
        })?;
    {
        let mut writer = BufWriter::with_capacity(4 * 1024 * 1024, tmp.as_file_mut());
        writer.write_all(bytes)?;
        writer.flush()?;
    }
    tmp.as_file().sync_data()?;
    tmp.persist(target_path).map_err(|e| {
        anyhow::anyhow!(
            "Failed to atomically swap {} -> {}: {}",
            e.file.path().display(),
            target_path.display(),
            e.error
        )
    })?;
    crate::spool::sync_parent_dir(target_path);
    Ok(())
}

/// Builder that compiles an [`TaxonomyInputSource`] into a 64-byte-aligned `.pvtax` file (`RM-89`).
pub struct TaxPvtaxBuilder;

impl TaxPvtaxBuilder {
    /// Compiles `source` into `output_path` with embedded Section 0 `ProvenancePreset::NcbiTaxonomy`
    /// and auto-discovered sibling `*.pvault` Section 5 superkingdom bitmaps.
    ///
    /// Writes atomically via a sibling `.tmp_<name>` file and renames onto `output_path`.
    ///
    /// # Errors
    /// Returns an error if the input taxonomy source is malformed or cannot be written.
    pub fn build_to_file(
        source: &TaxonomyInputSource,
        output_path: &Path,
        release_version: &str,
    ) -> Result<TaxPvtaxBuildStats> {
        let discovered = Self::discover_sibling_pvault_paths(output_path);
        Self::build_to_file_with_vaults(source, output_path, release_version, &discovered)
    }

    /// Compiles `source` into `output_path` with explicit `.pvault` paths for Section 5
    /// (`VaultSuperkingdomBitmaps`). If `explicit_vaults` is empty, auto-discovers `*.pvault` files
    /// in `output_path.parent()`.
    ///
    /// # Errors
    /// Returns an error if the input taxonomy source is malformed or cannot be written.
    pub fn build_to_file_with_vaults(
        source: &TaxonomyInputSource,
        output_path: &Path,
        release_version: &str,
        explicit_vaults: &[PathBuf],
    ) -> Result<TaxPvtaxBuildStats> {
        let vault_paths = if explicit_vaults.is_empty() {
            Self::discover_sibling_pvault_paths(output_path)
        } else {
            explicit_vaults.to_vec()
        };
        let (nodes, merged_lookup, max_tax_id, artifact) = match source {
            TaxonomyInputSource::MmseqsBinaryDump(p) => Self::parse_mmseqs_binary(p)?,
            TaxonomyInputSource::NcbiTaxdumpDir(p) => Self::parse_ncbi_taxdump_dir(p)?,
            TaxonomyInputSource::NcbiTaxdumpTarGz(p) => Self::parse_ncbi_taxdump_tar_gz(p)?,
        };
        let bytes = Self::compile_bytes(
            &nodes,
            &merged_lookup,
            max_tax_id,
            release_version,
            artifact,
            &vault_paths,
        )?;
        write_atomic_pvtax(output_path, &bytes)?;
        let view = TaxPvtaxView::open(output_path, IntegrityPolicy::VerifyAllCrc32c)?;
        Ok(TaxPvtaxBuildStats {
            num_nodes: view.num_nodes(),
            num_internal_clades: view.num_internal_clades(),
            max_tax_id: view.max_tax_id(),
            num_vault_superkingdom_tables: view.num_vault_superkingdom_tables(),
            total_bytes: bytes.len() as u64,
        })
    }

    /// Rebuilds Section 5 (`VaultSuperkingdomBitmaps`) of an existing `PVTAX10` v2 `.pvtax` file
    /// across `explicit_vaults` (or auto-discovered sibling `*.pvault` files when empty) while
    /// preserving Section 0 (`RawProvenanceBlock`) and Sections 1–4 (`InternalCladeTable`,
    /// `TaxNodeTable`, `TaxIdLookupTable`, `ScientificNameCsr`) and `euler_tour_crc32c` byte-for-byte
    /// (`INV-PVTAX-DFS-IMMUTABLE-REFRESH`).
    ///
    /// Writes atomically via a sibling `.tmp_<name>` file and renames onto `pvtax_path`.
    ///
    /// # Errors
    /// Returns an error if `pvtax_path` cannot be opened/validated or if writing the refreshed file fails.
    pub fn refresh_vault_superkingdom_tables(
        pvtax_path: &Path,
        explicit_vaults: &[PathBuf],
    ) -> Result<TaxPvtaxBuildStats> {
        let vault_paths = if explicit_vaults.is_empty() {
            Self::discover_sibling_pvault_paths(pvtax_path)
        } else {
            explicit_vaults.to_vec()
        };
        let existing_view = TaxPvtaxView::open(pvtax_path, IntegrityPolicy::VerifyAllCrc32c)?;
        let existing_bytes = existing_view.backing.as_bytes();
        let mut hdr = existing_view.header;
        let max_tax_id = existing_view.max_tax_id();

        let lookup: Vec<u32> = existing_view
            .raw_lookup()
            .iter()
            .map(|&v| u32::from_le(v))
            .collect();
        let superkingdom_by_node: Vec<u32> = existing_view
            .raw_nodes()
            .iter()
            .map(|n| u32::from_le(n.superkingdom_tax_id_le))
            .collect();

        let (sec5_bytes, num_vault_sk_tables) = Self::build_sec5_vault_superkingdom_bytes(
            &vault_paths,
            &lookup,
            &superkingdom_by_node,
            max_tax_id,
        )?;
        let sec4_off = usize::try_from(u64::from_le(hdr.sec4_names_offset))
            .context("sec4_names_offset overflow")?;
        let sec4_len =
            usize::try_from(u64::from_le(hdr.sec4_names_len)).context("sec4_names_len overflow")?;
        let sec5_off = align_up_64(
            sec4_off
                .checked_add(sec4_len)
                .context("sec5_off overflow")?,
        );
        ensure!(
            sec5_off <= existing_bytes.len(),
            ".pvtax Section 4 end {sec5_off} exceeds file length {}",
            existing_bytes.len()
        );

        let sec5_slice = &sec5_bytes[..];
        let sec5_crc = if sec5_slice.is_empty() {
            0
        } else {
            crc32c(sec5_slice)
        };
        let sec5_off_div64 = if sec5_slice.is_empty() {
            0u32
        } else {
            u32::try_from(sec5_off / 64).context("sec5_off_div64 overflow")?
        };
        let sec5_len_u32 = u32::try_from(sec5_slice.len()).context("sec5_len overflow")?;
        let total_len = align_up_64(sec5_off + sec5_slice.len());

        hdr.num_vault_sk_tables = num_vault_sk_tables.to_le();
        hdr.sec5_vault_sk_offset_div64 = sec5_off_div64.to_le();
        hdr.sec5_vault_sk_len = sec5_len_u32.to_le();
        hdr.sec5_vault_sk_crc32c = sec5_crc.to_le();
        hdr.header_crc32c = 0;
        let hdr_bytes_pre = bytemuck::bytes_of(&hdr);
        hdr.header_crc32c = crc32c(&hdr_bytes_pre[..PVTAX_HEADER_CRC_BYTES]).to_le();

        let mut out = vec![0u8; total_len];
        out[..sec5_off].copy_from_slice(&existing_bytes[..sec5_off]);
        out[..128].copy_from_slice(bytemuck::bytes_of(&hdr));
        if !sec5_slice.is_empty() {
            out[sec5_off..sec5_off + sec5_slice.len()].copy_from_slice(sec5_slice);
        }
        drop(existing_view);

        write_atomic_pvtax(pvtax_path, &out)?;
        let refreshed_view = TaxPvtaxView::open(pvtax_path, IntegrityPolicy::VerifyAllCrc32c)?;
        Ok(TaxPvtaxBuildStats {
            num_nodes: refreshed_view.num_nodes(),
            num_internal_clades: refreshed_view.num_internal_clades(),
            max_tax_id: refreshed_view.max_tax_id(),
            num_vault_superkingdom_tables: refreshed_view.num_vault_superkingdom_tables(),
            total_bytes: out.len() as u64,
        })
    }

    fn discover_sibling_pvault_paths(output_path: &Path) -> Vec<PathBuf> {
        let Some(parent_dir) = output_path.parent() else {
            return Vec::new();
        };
        let dir = if parent_dir.as_os_str().is_empty() {
            Path::new(".")
        } else {
            parent_dir
        };
        let Ok(entries) = std::fs::read_dir(dir) else {
            return Vec::new();
        };
        let mut paths = Vec::new();
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_file()
                && path
                    .extension()
                    .and_then(|s| s.to_str())
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("pvault"))
                && !path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .is_some_and(|name| name.starts_with('.'))
            {
                paths.push(path);
            }
        }
        paths.sort();
        paths
    }

    /// Compiles `source` directly into an in-memory `.pvtax` buffer (useful for unit tests).
    ///
    /// # Errors
    /// Returns an error if the input source cannot be parsed.
    pub fn build_to_bytes(
        source: &TaxonomyInputSource,
        release_version: &str,
    ) -> Result<Arc<[u8]>> {
        let (nodes, merged_lookup, max_tax_id, artifact) = match source {
            TaxonomyInputSource::MmseqsBinaryDump(p) => Self::parse_mmseqs_binary(p)?,
            TaxonomyInputSource::NcbiTaxdumpDir(p) => Self::parse_ncbi_taxdump_dir(p)?,
            TaxonomyInputSource::NcbiTaxdumpTarGz(p) => Self::parse_ncbi_taxdump_tar_gz(p)?,
        };
        let bytes = Self::compile_bytes(
            &nodes,
            &merged_lookup,
            max_tax_id,
            release_version,
            artifact,
            &[],
        )?;
        Ok(Arc::from(bytes))
    }

    fn parse_mmseqs_binary(
        path: &Path,
    ) -> Result<(Vec<ParsedTaxNode>, Vec<u32>, u32, OwnedInputArtifact)> {
        let file = File::open(path)
            .with_context(|| format!("Failed to open MMseqs2 taxonomy dump {}", path.display()))?;
        let file_len = file.metadata()?.len();
        ensure!(
            file_len >= 32,
            "MMseqs2 taxonomy dump {} is too small ({} B)",
            path.display(),
            file_len
        );
        let mmap = map_readonly_file(&file)?;
        let bytes = &mmap[..];
        let layout = MmseqsTaxDumpLayout::parse(bytes, path)?;
        let str_data = &bytes[layout.off_str_data..layout.off_str_data + layout.byte_cap];
        let str_offsets_bytes = &bytes[layout.off_str_offsets..layout.end_str_offsets];

        let read_cstr = |idx: usize| -> Result<&str> {
            ensure!(
                idx < layout.entry_count,
                "StringBlock index {idx} out of bounds ({})",
                layout.entry_count
            );
            let off_pos = idx * 4;
            let str_off = u32::from_le_bytes([
                str_offsets_bytes[off_pos],
                str_offsets_bytes[off_pos + 1],
                str_offsets_bytes[off_pos + 2],
                str_offsets_bytes[off_pos + 3],
            ]) as usize;
            ensure!(
                str_off < str_data.len(),
                "StringBlock offset {str_off} out of bounds"
            );
            let tail = &str_data[str_off..];
            let nul_pos = tail.iter().position(|&b| b == 0).unwrap_or(tail.len());
            std::str::from_utf8(&tail[..nul_pos]).context("Invalid UTF-8 in MMseqs2 StringBlock")
        };

        let mut parsed_nodes = Vec::with_capacity(layout.n_nodes);
        for i in 0..layout.n_nodes {
            let p = layout.off_nodes + i * 32;
            let tax_id_i32 =
                i32::from_le_bytes([bytes[p + 4], bytes[p + 5], bytes[p + 6], bytes[p + 7]]);
            let parent_i32 =
                i32::from_le_bytes([bytes[p + 8], bytes[p + 9], bytes[p + 10], bytes[p + 11]]);
            let rank_idx = usize::try_from(u64::from_le_bytes([
                bytes[p + 16],
                bytes[p + 17],
                bytes[p + 18],
                bytes[p + 19],
                bytes[p + 20],
                bytes[p + 21],
                bytes[p + 22],
                bytes[p + 23],
            ]))
            .context("rank_idx overflow")?;
            let name_idx = usize::try_from(u64::from_le_bytes([
                bytes[p + 24],
                bytes[p + 25],
                bytes[p + 26],
                bytes[p + 27],
                bytes[p + 28],
                bytes[p + 29],
                bytes[p + 30],
                bytes[p + 31],
            ]))
            .context("name_idx overflow")?;
            let tax_id = u32::try_from(tax_id_i32).unwrap_or(0);
            let parent_tax_id = u32::try_from(parent_i32).unwrap_or(tax_id);
            let rank_str = read_cstr(rank_idx)?;
            let sci_name = read_cstr(name_idx)?;
            parsed_nodes.push(ParsedTaxNode {
                tax_id,
                parent_tax_id,
                rank: TaxRankKind::from_rank_str(rank_str),
                scientific_name: sci_name.to_string(),
            });
        }

        let mut lookup = vec![0u32; layout.d_len];
        let d_slice = &bytes[layout.off_d..layout.off_d + layout.d_bytes];
        for (tid, slot) in lookup.iter_mut().enumerate() {
            let pos = tid * 4;
            let idx = i32::from_le_bytes([
                d_slice[pos],
                d_slice[pos + 1],
                d_slice[pos + 2],
                d_slice[pos + 3],
            ]);
            if let Ok(idx_u32) = u32::try_from(idx)
                && (idx_u32 as usize) < layout.n_nodes
            {
                *slot = idx_u32 + 1;
            }
        }

        let file_name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("taxonomy");
        let head_digest = Sha256Hasher::digest(&bytes[..bytes.len().min(65536)]);
        let artifact = OwnedInputArtifact::new(file_name, file_len, Some(head_digest));
        Ok((parsed_nodes, lookup, layout.max_tax_id, artifact))
    }

    fn parse_ncbi_names_dmp<R: BufRead>(
        reader: R,
    ) -> Result<std::collections::HashMap<u32, String>> {
        let mut sci_names = std::collections::HashMap::<u32, String>::new();
        for line in reader.lines() {
            let line = line?;
            let mut parts = line.split('|').map(str::trim);
            let Some(tid_str) = parts.next() else {
                continue;
            };
            let Some(name_txt) = parts.next() else {
                continue;
            };
            let _unique = parts.next();
            let Some(name_class) = parts.next() else {
                continue;
            };
            if name_class == "scientific name"
                && let Ok(tid) = tid_str.parse::<u32>()
            {
                sci_names.insert(tid, name_txt.to_string());
            }
        }
        Ok(sci_names)
    }

    fn parse_ncbi_taxdump_readers<R1: BufRead, R2: BufRead, R3: BufRead>(
        source_label: &Path,
        nodes_reader: R1,
        names_reader: R2,
        merged_reader: Option<R3>,
        artifact: OwnedInputArtifact,
    ) -> Result<(Vec<ParsedTaxNode>, Vec<u32>, u32, OwnedInputArtifact)> {
        let mut sci_names = Self::parse_ncbi_names_dmp(names_reader)?;
        let mut nodes = Vec::<ParsedTaxNode>::new();
        let mut max_tax_id = 0u32;
        for line in nodes_reader.lines() {
            let line = line?;
            let mut parts = line.split('|').map(str::trim);
            let Some(tid_str) = parts.next() else {
                continue;
            };
            let Some(parent_str) = parts.next() else {
                continue;
            };
            let Some(rank_str) = parts.next() else {
                continue;
            };
            let Ok(tax_id) = tid_str.parse::<u32>() else {
                continue;
            };
            let parent_tax_id = parent_str.parse::<u32>().unwrap_or(tax_id);
            max_tax_id = max_tax_id.max(tax_id);
            let scientific_name = sci_names
                .remove(&tax_id)
                .unwrap_or_else(|| format!("Taxon {tax_id}"));
            nodes.push(ParsedTaxNode {
                tax_id,
                parent_tax_id,
                rank: TaxRankKind::from_rank_str(rank_str),
                scientific_name,
            });
        }
        ensure!(
            !nodes.is_empty(),
            "No taxonomy nodes parsed from {}",
            source_label.display()
        );

        let mut merged_pairs = Vec::<(u32, u32)>::new();
        if let Some(m_reader) = merged_reader {
            for line in m_reader.lines() {
                let line = line?;
                let mut parts = line.split('|').map(str::trim);
                if let (Some(old_s), Some(new_s)) = (parts.next(), parts.next())
                    && let (Ok(old_id), Ok(new_id)) = (old_s.parse::<u32>(), new_s.parse::<u32>())
                {
                    max_tax_id = max_tax_id.max(old_id).max(new_id);
                    merged_pairs.push((old_id, new_id));
                }
            }
        }

        let mut lookup = vec![0u32; (max_tax_id as usize) + 1];
        for (idx, n) in nodes.iter().enumerate() {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "idx < nodes.len() <= u32::MAX - 1"
            )]
            {
                lookup[n.tax_id as usize] = (idx as u32) + 1;
            }
        }
        for (old_id, new_id) in merged_pairs {
            let target = lookup.get(new_id as usize).copied().unwrap_or(0);
            if target != 0 {
                lookup[old_id as usize] = target;
            }
        }
        Ok((nodes, lookup, max_tax_id, artifact))
    }

    fn parse_ncbi_taxdump_dir(
        dir: &Path,
    ) -> Result<(Vec<ParsedTaxNode>, Vec<u32>, u32, OwnedInputArtifact)> {
        let nodes_path = dir.join("nodes.dmp");
        let names_path = dir.join("names.dmp");
        let merged_path = dir.join("merged.dmp");
        ensure!(
            nodes_path.is_file() && names_path.is_file(),
            "NCBI taxdump directory {} must contain nodes.dmp and names.dmp",
            dir.display()
        );
        let nodes_len = std::fs::metadata(&nodes_path)?.len();
        let artifact = OwnedInputArtifact::new("nodes.dmp", nodes_len, None);
        let nodes_reader = BufReader::new(File::open(&nodes_path)?);
        let names_reader = BufReader::new(File::open(&names_path)?);
        let merged_reader = if merged_path.is_file() {
            Some(BufReader::new(File::open(&merged_path)?))
        } else {
            None
        };
        Self::parse_ncbi_taxdump_readers(dir, nodes_reader, names_reader, merged_reader, artifact)
    }

    fn parse_ncbi_taxdump_tar_gz(
        tar_gz_path: &Path,
    ) -> Result<(Vec<ParsedTaxNode>, Vec<u32>, u32, OwnedInputArtifact)> {
        use std::io::Read as _;
        let file = File::open(tar_gz_path)
            .with_context(|| format!("Failed to open {}", tar_gz_path.display()))?;
        let file_len = file.metadata()?.len();
        let mut gz = flate2::read::GzDecoder::new(BufReader::new(file));
        let mut nodes_bytes = Vec::<u8>::new();
        let mut names_bytes = Vec::<u8>::new();
        let mut merged_bytes = Vec::<u8>::new();
        let mut hdr = [0u8; 512];

        loop {
            match gz.read_exact(&mut hdr) {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
                Err(e) => return Err(e.into()),
            }
            if hdr.iter().all(|&b| b == 0) {
                continue;
            }
            let name_end = hdr[..100].iter().position(|&b| b == 0).unwrap_or(100);
            let entry_name = std::str::from_utf8(&hdr[..name_end]).unwrap_or("");
            let base_name = Path::new(entry_name)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or(entry_name);
            let size_end = hdr[124..136]
                .iter()
                .position(|&b| b == 0 || b == b' ')
                .unwrap_or(12);
            let size_str = std::str::from_utf8(&hdr[124..124 + size_end])
                .unwrap_or("0")
                .trim();
            let entry_size = usize::from_str_radix(size_str, 8).unwrap_or(0);
            let padded_size = (entry_size + 511) & !511;

            match base_name {
                "nodes.dmp" => {
                    nodes_bytes.resize(entry_size, 0);
                    gz.read_exact(&mut nodes_bytes)?;
                }
                "names.dmp" => {
                    names_bytes.resize(entry_size, 0);
                    gz.read_exact(&mut names_bytes)?;
                }
                "merged.dmp" => {
                    merged_bytes.resize(entry_size, 0);
                    gz.read_exact(&mut merged_bytes)?;
                }
                _ => {
                    std::io::copy(&mut (&mut gz).take(entry_size as u64), &mut std::io::sink())?;
                }
            }
            let rem_pad = padded_size.saturating_sub(entry_size);
            if rem_pad > 0 {
                std::io::copy(&mut (&mut gz).take(rem_pad as u64), &mut std::io::sink())?;
            }
        }
        ensure!(
            !nodes_bytes.is_empty() && !names_bytes.is_empty(),
            "Archive {} is missing nodes.dmp or names.dmp",
            tar_gz_path.display()
        );
        let file_name = tar_gz_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("taxdump.tar.gz");
        let artifact = OwnedInputArtifact::new(file_name, file_len, None);
        let merged_opt = (!merged_bytes.is_empty()).then(|| std::io::Cursor::new(merged_bytes));
        Self::parse_ncbi_taxdump_readers(
            tar_gz_path,
            std::io::Cursor::new(nodes_bytes),
            std::io::Cursor::new(names_bytes),
            merged_opt,
            artifact,
        )
    }

    fn compute_euler_tour(nodes: &[ParsedTaxNode], lookup: &[u32]) -> Result<EulerTourState> {
        let n_nodes = nodes.len();
        let mut first_child = vec![u32::MAX; n_nodes];
        let mut next_sibling = vec![u32::MAX; n_nodes];
        let mut parent_idx = vec![u32::MAX; n_nodes];
        let mut root_idx = 0usize;

        for (i, node) in nodes.iter().enumerate() {
            if node.tax_id == 1 || node.parent_tax_id == node.tax_id {
                root_idx = i;
            }
        }
        for i in (0..n_nodes).rev() {
            if i == root_idx {
                continue;
            }
            let p_tid = nodes[i].parent_tax_id as usize;
            let p_slot = lookup.get(p_tid).copied().unwrap_or(0);
            let p_idx = if p_slot > 0 && (p_slot as usize - 1) != i {
                (p_slot as usize) - 1
            } else {
                root_idx
            };
            #[expect(clippy::cast_possible_truncation, reason = "n_nodes < 2^24")]
            {
                parent_idx[i] = p_idx as u32;
                next_sibling[i] = first_child[p_idx];
                first_child[p_idx] = i as u32;
            }
        }

        let adj = TaxonomyAdjacency {
            nodes,
            parent_idx: &parent_idx,
            first_child: &first_child,
            next_sibling: &next_sibling,
        };
        let mut tour = EulerTourState::new(n_nodes);
        let mut stack = Vec::<(usize, u32)>::with_capacity(256);

        run_euler_dfs(root_idx, &adj, &mut tour, &mut stack)?;

        for start_u in 0..n_nodes {
            if tour.dfs_start[start_u] != 0 {
                continue;
            }
            run_euler_dfs(start_u, &adj, &mut tour, &mut stack)?;
        }

        for (c_pos, &u) in tour.node_indices_by_clade.iter().enumerate() {
            tour.clade_nodes[c_pos].dfs_end_le = tour.dfs_end[u].to_le();
        }
        Ok(tour)
    }

    fn build_sec4_names_bytes(nodes: &[ParsedTaxNode], tour: &EulerTourState) -> Vec<u8> {
        let n_nodes = nodes.len();
        let mut sec4_bytes = Vec::<u8>::with_capacity(n_nodes * 28);
        sec4_bytes.extend_from_slice(&(n_nodes as u64).to_le_bytes());
        let mut cur_str_off = 0u64;
        for node in nodes {
            sec4_bytes.extend_from_slice(&cur_str_off.to_le_bytes());
            cur_str_off += node.scientific_name.len() as u64;
        }
        sec4_bytes.extend_from_slice(&cur_str_off.to_le_bytes());
        for node in nodes {
            sec4_bytes.extend_from_slice(node.scientific_name.as_bytes());
        }
        while !sec4_bytes.len().is_multiple_of(4) {
            sec4_bytes.push(0);
        }
        #[expect(clippy::cast_possible_truncation, reason = "n_nodes < 2^24")]
        let mut name_order: Vec<u32> = (0..n_nodes as u32).collect();
        name_order.sort_unstable_by(|&a, &b| {
            let ua = a as usize;
            let ub = b as usize;
            let span_a = tour.dfs_end[ua].saturating_sub(tour.dfs_start[ua]);
            let span_b = tour.dfs_end[ub].saturating_sub(tour.dfs_start[ub]);
            cmp_ascii_case_insensitive(&nodes[ua].scientific_name, &nodes[ub].scientific_name)
                .then_with(|| span_b.cmp(&span_a))
                .then_with(|| nodes[ua].tax_id.cmp(&nodes[ub].tax_id))
        });
        for idx in &name_order {
            sec4_bytes.extend_from_slice(&idx.to_le_bytes());
        }
        sec4_bytes
    }

    fn build_sec5_vault_superkingdom_bytes(
        vault_paths: &[PathBuf],
        lookup: &[u32],
        superkingdom_by_node: &[u32],
        max_tax_id: u32,
    ) -> Result<(Vec<u8>, u32)> {
        let mut sec5 = Vec::<u8>::new();
        let mut num_tables = 0u32;
        for vault_path in vault_paths {
            let Some(block_bytes) = Self::build_single_vault_sk_block(
                vault_path,
                lookup,
                superkingdom_by_node,
                max_tax_id,
            )?
            else {
                continue;
            };
            sec5.extend_from_slice(&block_bytes);
            num_tables = num_tables.saturating_add(1);
        }
        Ok((sec5, num_tables))
    }

    fn open_vault_metadata_for_sk_block(vault_path: &Path) -> Option<MetadataIndex> {
        let file = File::open(vault_path).ok()?;
        let mmap_raw = map_readonly_file(&file).ok()?;
        let mmap = Arc::new(mmap_raw);
        let view = crate::format::PinnedIndexView::parse_and_validate(
            &mmap,
            IntegrityPolicy::HeaderOnlyFastOpen,
        )
        .ok()?;
        let meta_desc = view
            .header()
            .descriptor(pvault_core::types::SectionKind::MetadataArena);
        let meta_off = usize::try_from(meta_desc.offset).ok()?;
        let meta_len = usize::try_from(meta_desc.byte_len).ok()?;
        if meta_len == 0 || meta_off.saturating_add(meta_len) > mmap.len() {
            return None;
        }
        let meta_bytes = crate::backend::MmapSliceOwner::slice_bytes(&mmap, meta_off, meta_len);
        let meta = MetadataIndex::from_owned_bytes(meta_bytes).ok()?;
        (meta.tax_count() > 0).then_some(meta)
    }

    fn populate_vault_sk_builders(
        meta: &MetadataIndex,
        slot_by_rank1: &[u8],
        num_slots: usize,
    ) -> Vec<crate::metadata::MonotonicRunBitmap> {
        use roaring::MultiOps;
        let mut builders: Vec<crate::metadata::MonotonicRunBitmap> = (0..num_slots)
            .map(|_| crate::metadata::MonotonicRunBitmap::new())
            .collect();
        if let Some(u16_slice) = meta.seq_tax_u16_raw_slice() {
            for (seq_idx, chunk) in u16_slice.as_chunks::<2>().0.iter().enumerate() {
                let r1 = usize::from(u16::from_le_bytes(*chunk));
                if let Some(&slot) = slot_by_rank1.get(r1)
                    && slot != u8::MAX
                {
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "seq_idx < num_seqs <= u32::MAX"
                    )]
                    builders[slot as usize].push_monotonic(seq_idx as u32);
                }
            }
        } else if let Some(u32_slice) = meta.seq_tax_u32_raw_slice() {
            for (seq_idx, chunk) in u32_slice.as_chunks::<4>().0.iter().enumerate() {
                let r1 = u32::from_le_bytes(*chunk) as usize;
                if let Some(&slot) = slot_by_rank1.get(r1)
                    && slot != u8::MAX
                {
                    #[expect(
                        clippy::cast_possible_truncation,
                        reason = "seq_idx < num_seqs <= u32::MAX"
                    )]
                    builders[slot as usize].push_monotonic(seq_idx as u32);
                }
            }
        } else {
            let n_tax = meta.tax_count();
            let mut slot_bms: Vec<Vec<RoaringBitmap>> = vec![Vec::new(); num_slots];
            for rank_idx in 0..n_tax {
                let slot = slot_by_rank1[rank_idx + 1];
                if slot != u8::MAX
                    && let Some(bm) = meta.bitmap_for_tax_rank(rank_idx)
                {
                    slot_bms[slot as usize].push(bm);
                }
            }
            for (slot_idx, bms) in slot_bms.into_iter().enumerate() {
                let merged = match bms.len() {
                    0 => RoaringBitmap::new(),
                    1 => bms.into_iter().next().unwrap_or_default(),
                    _ => bms.union(),
                };
                builders[slot_idx] = crate::metadata::MonotonicRunBitmap::with_bitmap(merged);
            }
        }
        builders
    }

    fn build_single_vault_sk_block(
        vault_path: &Path,
        lookup: &[u32],
        superkingdom_by_node: &[u32],
        max_tax_id: u32,
    ) -> Result<Option<Vec<u8>>> {
        let Some(meta) = Self::open_vault_metadata_for_sk_block(vault_path) else {
            return Ok(None);
        };
        let n_tax = meta.tax_count();
        let mut sk_ids: Vec<u32> = Vec::with_capacity(8);
        let mut slot_by_rank1 = vec![u8::MAX; n_tax + 1];
        for rank_idx in 0..n_tax {
            let Some((tid, _)) = meta.tax_entry_by_index(rank_idx) else {
                break;
            };
            let raw_tid = tid.get();
            if raw_tid > max_tax_id {
                continue;
            }
            let Some(&node_slot) = lookup.get(raw_tid as usize) else {
                continue;
            };
            if node_slot == 0 {
                continue;
            }
            let sk_raw = superkingdom_by_node
                .get((node_slot as usize) - 1)
                .copied()
                .unwrap_or(0);
            if sk_raw == 0 {
                continue;
            }
            let slot_idx = if let Some(pos) = sk_ids.iter().position(|&id| id == sk_raw) {
                pos
            } else if sk_ids.len() < 8 {
                let pos = sk_ids.len();
                sk_ids.push(sk_raw);
                pos
            } else {
                continue;
            };
            #[expect(clippy::cast_possible_truncation, reason = "slot_idx < 8 fits in u8")]
            {
                slot_by_rank1[rank_idx + 1] = slot_idx as u8;
            }
        }
        if sk_ids.is_empty() {
            return Ok(None);
        }

        let num_slots = sk_ids.len();
        let builders = Self::populate_vault_sk_builders(&meta, &slot_by_rank1, num_slots);
        let dir_and_slots_len = std::mem::size_of::<RawPvtaxVaultSkDirEntry>()
            + num_slots * std::mem::size_of::<RawPvtaxSkBitmapEntry>();
        let mut block = vec![0u8; dir_and_slots_len];
        let mut slot_entries = Vec::<RawPvtaxSkBitmapEntry>::with_capacity(num_slots);

        for (slot_idx, builder) in builders.into_iter().enumerate() {
            let mut bm = builder.into_bitmap();
            bm.remove_run_compression();
            let rel_off = u32::try_from(block.len()).context("vault sk block offset overflow")?;
            bm.serialize_into(&mut block)?;
            let byte_len =
                u32::try_from(block.len() - (rel_off as usize)).context("bitmap len overflow")?;
            let bm_crc = crc32c(&block[rel_off as usize..]);
            slot_entries.push(RawPvtaxSkBitmapEntry {
                superkingdom_tax_id_le: sk_ids[slot_idx].to_le(),
                bitmap_rel_offset_le: rel_off.to_le(),
                bitmap_byte_len_le: byte_len.to_le(),
                bitmap_crc32c_le: bm_crc.to_le(),
            });
        }
        let aligned_block_len = align_up_64(block.len());
        block.resize(aligned_block_len, 0);

        let slots_slice: &[u8] = bytemuck::cast_slice(&slot_entries);
        block[24..dir_and_slots_len].copy_from_slice(slots_slice);

        #[expect(
            clippy::cast_possible_truncation,
            reason = "n_tax <= num_seqs <= u32::MAX and num_slots <= 8"
        )]
        let mut dir_entry = RawPvtaxVaultSkDirEntry {
            num_seqs_le: meta.num_seqs().to_le(),
            tax_dir_count_le: (n_tax as u32).to_le(),
            tax_dir_crc32c_le: meta.tax_dir_crc32c().to_le(),
            num_slots_le: (num_slots as u32).to_le(),
            vault_block_byte_len_le: u32::try_from(aligned_block_len)
                .context("vault_block_byte_len overflow")?
                .to_le(),
            block_crc32c_le: 0,
        };
        block[..24].copy_from_slice(bytemuck::bytes_of(&dir_entry));
        let block_crc = crc32c(&block[24..]);
        dir_entry.block_crc32c_le = block_crc.to_le();
        block[..24].copy_from_slice(bytemuck::bytes_of(&dir_entry));
        Ok(Some(block))
    }

    fn build_raw_provenance_block(
        release_version: &str,
        artifact: OwnedInputArtifact,
        sec1_slice: &[u8],
    ) -> Result<RawProvenanceBlock> {
        let mut prov =
            DatasetProvenance::from_preset(ProvenancePreset::NcbiTaxonomy, release_version);
        prov.ingested_at_unix_secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        let topo = OwnedInputLineageTopology::SingleStream(artifact);
        prov.merkle_root_sha256 = topo.compute_merkle_root();
        prov.topology = Some(topo);

        let sha = Sha256Hasher::digest(sec1_slice);
        let digest_bytes = sha.to_bytes();
        prov.biological_content_digest = Some(
            BiologicalContentDigest::from_bytes_lossless_non_zero(digest_bytes),
        );
        RawProvenanceBlock::encode(&prov)
    }

    fn compile_bytes(
        nodes: &[ParsedTaxNode],
        lookup: &[u32],
        max_tax_id: u32,
        release_version: &str,
        artifact: OwnedInputArtifact,
        vault_paths: &[PathBuf],
    ) -> Result<Vec<u8>> {
        let n_nodes = nodes.len();
        ensure!(
            n_nodes > 0 && n_nodes < (1 << 24),
            "n_nodes={n_nodes} exceeds 24-bit limit"
        );
        let tour = Self::compute_euler_tour(nodes, lookup)?;

        let mut raw_nodes = Vec::<RawTaxNodeEntry>::with_capacity(n_nodes);
        for (i, node) in nodes.iter().enumerate() {
            let rank_u8 = u32::from(TaxRankKind::to_raw_u8(node.rank));
            let c_idx = tour.node_clade_idx[i] & 0x00FF_FFFF;
            raw_nodes.push(RawTaxNodeEntry {
                tax_id_le: node.tax_id.to_le(),
                parent_tax_id_le: node.parent_tax_id.to_le(),
                dfs_start_le: tour.dfs_start[i].to_le(),
                dfs_end_le: tour.dfs_end[i].to_le(),
                species_tax_id_le: tour.species_tax_id[i].to_le(),
                genus_tax_id_le: tour.genus_tax_id[i].to_le(),
                superkingdom_tax_id_le: tour.superkingdom_tax_id[i].to_le(),
                clade_u24_and_rank_u8: (c_idx | (rank_u8 << 24)).to_le(),
            });
        }

        let sec4_bytes = Self::build_sec4_names_bytes(nodes, &tour);
        let (sec5_bytes, num_vault_sk_tables) = Self::build_sec5_vault_superkingdom_bytes(
            vault_paths,
            lookup,
            &tour.superkingdom_tax_id,
            max_tax_id,
        )?;

        let sec1_slice: &[u8] = bytemuck::cast_slice(&tour.clade_nodes);
        let sec2_slice: &[u8] = bytemuck::cast_slice(&raw_nodes);
        let sec3_slice: &[u8] = bytemuck::cast_slice(lookup);
        let sec4_slice: &[u8] = &sec4_bytes;
        let sec5_slice: &[u8] = &sec5_bytes;

        let sec1_crc = crc32c(sec1_slice);
        let sec2_crc = crc32c(sec2_slice);
        let sec3_crc = crc32c(sec3_slice);
        let sec4_crc = crc32c(sec4_slice);
        let sec5_crc = if sec5_slice.is_empty() {
            0
        } else {
            crc32c(sec5_slice)
        };

        let sec1_off = align_up_64(PVTAX_SECTION0_BYTES);
        let sec2_off = align_up_64(sec1_off + sec1_slice.len());
        let sec3_off = align_up_64(sec2_off + sec2_slice.len());
        let sec4_off = align_up_64(sec3_off + sec3_slice.len());
        let sec5_off = align_up_64(sec4_off + sec4_slice.len());
        let total_len = align_up_64(sec5_off + sec5_slice.len());
        let sec5_off_div64 = if sec5_slice.is_empty() {
            0u32
        } else {
            u32::try_from(sec5_off / 64).context("sec5_off_div64 overflow")?
        };
        let sec5_len_u32 = u32::try_from(sec5_slice.len()).context("sec5_len overflow")?;
        let raw_prov = Self::build_raw_provenance_block(release_version, artifact, sec1_slice)?;

        #[expect(
            clippy::cast_possible_truncation,
            reason = "n_nodes and clade_nodes.len() < 2^24"
        )]
        let mut hdr = RawPvtaxHeader {
            magic: PVTAX_MAGIC,
            version: PVTAX_VERSION.to_le(),
            num_vault_sk_tables: num_vault_sk_tables.to_le(),
            num_nodes: (n_nodes as u32).to_le(),
            num_internal_clades: (tour.clade_nodes.len() as u32).to_le(),
            max_tax_id: max_tax_id.to_le(),
            euler_tour_crc32c: sec1_crc.to_le(),
            sec1_clades_offset: (sec1_off as u64).to_le(),
            sec1_clades_len: (sec1_slice.len() as u64).to_le(),
            sec2_nodes_offset: (sec2_off as u64).to_le(),
            sec2_nodes_len: (sec2_slice.len() as u64).to_le(),
            sec3_lookup_offset: (sec3_off as u64).to_le(),
            sec3_lookup_len: (sec3_slice.len() as u64).to_le(),
            sec4_names_offset: (sec4_off as u64).to_le(),
            sec4_names_len: (sec4_slice.len() as u64).to_le(),
            sec1_clades_crc32c: sec1_crc.to_le(),
            sec2_nodes_crc32c: sec2_crc.to_le(),
            sec3_lookup_crc32c: sec3_crc.to_le(),
            sec4_names_crc32c: sec4_crc.to_le(),
            sec5_vault_sk_offset_div64: sec5_off_div64.to_le(),
            sec5_vault_sk_len: sec5_len_u32.to_le(),
            sec5_vault_sk_crc32c: sec5_crc.to_le(),
            header_crc32c: 0,
        };
        let hdr_bytes_pre = bytemuck::bytes_of(&hdr);
        hdr.header_crc32c = crc32c(&hdr_bytes_pre[..PVTAX_HEADER_CRC_BYTES]).to_le();

        let mut out = vec![0u8; total_len];
        out[..128].copy_from_slice(bytemuck::bytes_of(&hdr));
        out[128..PVTAX_SECTION0_BYTES].copy_from_slice(bytemuck::bytes_of(&raw_prov));
        out[sec1_off..sec1_off + sec1_slice.len()].copy_from_slice(sec1_slice);
        out[sec2_off..sec2_off + sec2_slice.len()].copy_from_slice(sec2_slice);
        out[sec3_off..sec3_off + sec3_slice.len()].copy_from_slice(sec3_slice);
        out[sec4_off..sec4_off + sec4_slice.len()].copy_from_slice(sec4_slice);
        if !sec5_slice.is_empty() {
            out[sec5_off..sec5_off + sec5_slice.len()].copy_from_slice(sec5_slice);
        }
        Ok(out)
    }
}

struct MmseqsTaxDumpLayout {
    n_nodes: usize,
    max_tax_id: u32,
    off_nodes: usize,
    off_d: usize,
    d_len: usize,
    d_bytes: usize,
    entry_count: usize,
    off_str_data: usize,
    byte_cap: usize,
    off_str_offsets: usize,
    end_str_offsets: usize,
}

impl MmseqsTaxDumpLayout {
    fn parse(bytes: &[u8], path: &Path) -> Result<Self> {
        let version = i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        ensure!(
            version == 2,
            "Unsupported MMseqs2 taxonomy serialization version {version} in {} (expected 2)",
            path.display()
        );
        let n_nodes_u64 = u64::from_le_bytes([
            bytes[4], bytes[5], bytes[6], bytes[7], bytes[8], bytes[9], bytes[10], bytes[11],
        ]);
        let n_nodes = usize::try_from(n_nodes_u64).context("n_nodes overflow")?;
        let max_tax_id_i32 = i32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
        ensure!(
            n_nodes > 0 && max_tax_id_i32 > 0,
            "Invalid MMseqs2 taxonomy counts (n_nodes={n_nodes}, max_tax_id={max_tax_id_i32})"
        );
        let max_tax_id = u32::try_from(max_tax_id_i32).context("max_tax_id negative")?;

        let off_nodes = 16usize;
        let nodes_bytes = n_nodes.checked_mul(32).context("nodes_bytes overflow")?;
        let off_d = off_nodes
            .checked_add(nodes_bytes)
            .context("off_d overflow")?;
        let d_len = (max_tax_id as usize)
            .checked_add(1)
            .context("d_len overflow")?;
        let d_bytes = d_len.checked_mul(4).context("d_bytes overflow")?;

        let n2 = n_nodes.checked_mul(2).context("2*n_nodes overflow")?;
        let k = (n2.ilog2() as usize) + 1;
        let rmq_ints = n2
            .checked_add(n2)
            .and_then(|v| v.checked_add(n_nodes))
            .and_then(|v| v.checked_add(n2.checked_mul(k)?))
            .context("rmq_ints overflow")?;
        let rmq_bytes = rmq_ints.checked_mul(4).context("rmq_bytes overflow")?;
        let off_sb = off_d
            .checked_add(d_bytes)
            .and_then(|v| v.checked_add(rmq_bytes))
            .context("off_sb overflow")?;
        ensure!(
            off_sb + 16 <= bytes.len(),
            "MMseqs2 taxonomy dump {} truncated before StringBlock (off_sb={off_sb}, len={})",
            path.display(),
            bytes.len()
        );

        let sb_hdr = &bytes[off_sb..off_sb + 16];
        let byte_cap = usize::try_from(u64::from_le_bytes([
            sb_hdr[0], sb_hdr[1], sb_hdr[2], sb_hdr[3], sb_hdr[4], sb_hdr[5], sb_hdr[6], sb_hdr[7],
        ]))
        .context("byte_cap overflow")?;
        let entry_count =
            u32::from_le_bytes([sb_hdr[12], sb_hdr[13], sb_hdr[14], sb_hdr[15]]) as usize;
        let off_str_data = off_sb + 16;
        let off_str_offsets = off_str_data
            .checked_add(byte_cap)
            .context("off_str_offsets overflow")?;
        let end_str_offsets = off_str_offsets
            .checked_add(entry_count.checked_mul(4).context("str_offsets overflow")?)
            .context("end_str_offsets overflow")?;
        ensure!(
            end_str_offsets <= bytes.len(),
            "MMseqs2 StringBlock truncated in {} (expected {end_str_offsets}, len={})",
            path.display(),
            bytes.len()
        );

        Ok(Self {
            n_nodes,
            max_tax_id,
            off_nodes,
            off_d,
            d_len,
            d_bytes,
            entry_count,
            off_str_data,
            byte_cap,
            off_str_offsets,
            end_str_offsets,
        })
    }
}

struct TaxonomyAdjacency<'a> {
    nodes: &'a [ParsedTaxNode],
    parent_idx: &'a [u32],
    first_child: &'a [u32],
    next_sibling: &'a [u32],
}

fn run_euler_dfs(
    start_u: usize,
    adj: &TaxonomyAdjacency<'_>,
    tour: &mut EulerTourState,
    stack: &mut Vec<(usize, u32)>,
) -> Result<()> {
    tour.visit_node(start_u, adj.nodes, adj.parent_idx, adj.first_child);
    stack.clear();
    stack.push((start_u, adj.first_child[start_u]));

    while let Some((u, child_cursor)) = stack.last_mut() {
        let u_val = *u;
        let c = *child_cursor;
        if c == u32::MAX {
            tour.dfs_end[u_val] = tour.dfs_counter;
            stack.pop();
        } else {
            let c_idx = c as usize;
            *child_cursor = adj.next_sibling[c_idx];
            if tour.dfs_start[c_idx] != 0 {
                bail!(
                    "Cycle detected in taxonomy parent links at tax_id={}",
                    adj.nodes[c_idx].tax_id
                );
            }
            tour.visit_node(c_idx, adj.nodes, adj.parent_idx, adj.first_child);
            stack.push((c_idx, adj.first_child[c_idx]));
        }
    }
    Ok(())
}

struct EulerTourState {
    dfs_counter: u32,
    dfs_start: Vec<u32>,
    dfs_end: Vec<u32>,
    species_tax_id: Vec<u32>,
    genus_tax_id: Vec<u32>,
    superkingdom_tax_id: Vec<u32>,
    node_clade_idx: Vec<u32>,
    clade_nodes: Vec<RawCladeNode>,
    node_indices_by_clade: Vec<usize>,
}

impl EulerTourState {
    fn new(n_nodes: usize) -> Self {
        Self {
            dfs_counter: 0,
            dfs_start: vec![0u32; n_nodes],
            dfs_end: vec![0u32; n_nodes],
            species_tax_id: vec![0u32; n_nodes],
            genus_tax_id: vec![0u32; n_nodes],
            superkingdom_tax_id: vec![0u32; n_nodes],
            node_clade_idx: vec![0u32; n_nodes],
            clade_nodes: Vec::new(),
            node_indices_by_clade: Vec::new(),
        }
    }

    fn visit_node(
        &mut self,
        u: usize,
        nodes: &[ParsedTaxNode],
        parent_idx: &[u32],
        first_child: &[u32],
    ) {
        self.dfs_counter += 1;
        self.dfs_start[u] = self.dfs_counter;
        let p = parent_idx[u];
        let (mut sp, mut gn, mut sk) = if p == u32::MAX {
            (0, 0, 0)
        } else {
            let p_idx = p as usize;
            (
                self.species_tax_id[p_idx],
                self.genus_tax_id[p_idx],
                self.superkingdom_tax_id[p_idx],
            )
        };
        match nodes[u].rank {
            Some(TaxRankKind::Species) => sp = nodes[u].tax_id,
            Some(TaxRankKind::Genus) => gn = nodes[u].tax_id,
            Some(TaxRankKind::Superkingdom | TaxRankKind::Domain) => {
                sk = nodes[u].tax_id;
            }
            Some(TaxRankKind::Realm) if sk == 0 => {
                sk = nodes[u].tax_id;
            }
            _ => {}
        }
        self.species_tax_id[u] = sp;
        self.genus_tax_id[u] = gn;
        self.superkingdom_tax_id[u] = sk;

        if first_child[u] != u32::MAX {
            let parent_clade = if p == u32::MAX {
                0
            } else {
                self.node_clade_idx[p as usize]
            };
            let rank_u8 = u32::from(TaxRankKind::to_raw_u8(nodes[u].rank));
            #[expect(
                clippy::cast_possible_truncation,
                reason = "clade_nodes.len() < n_nodes < 2^24"
            )]
            let c_idx_1based = (self.clade_nodes.len() as u32) + 1;
            self.node_clade_idx[u] = c_idx_1based;
            self.node_indices_by_clade.push(u);
            self.clade_nodes.push(RawCladeNode {
                tax_id_le: nodes[u].tax_id.to_le(),
                dfs_start_le: self.dfs_start[u].to_le(),
                dfs_end_le: 0,
                parent_clade_u24_and_rank_u8: ((parent_clade & 0x00FF_FFFF) | (rank_u8 << 24))
                    .to_le(),
            });
        }
    }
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

#[derive(Debug)]
enum PvtaxBacking {
    Mmap(Mmap),
    Owned(Arc<[u8]>),
}

impl PvtaxBacking {
    #[inline]
    fn as_bytes(&self) -> &[u8] {
        match self {
            Self::Mmap(m) => m,
            Self::Owned(b) => b,
        }
    }
}

/// Zero-copy read-only view over a `PVTAX10\0` taxonomy side-table (`RM-89`).
#[derive(Debug)]
pub struct TaxPvtaxView {
    backing: Arc<PvtaxBacking>,
    header: RawPvtaxHeader,
    sec1_range: std::ops::Range<usize>,
    sec2_range: std::ops::Range<usize>,
    sec3_range: std::ops::Range<usize>,
    sci_names: ZeroCopyStringTable,
    name_order_range: std::ops::Range<usize>,
    sec5_range: std::ops::Range<usize>,
}

impl TaxPvtaxView {
    /// Opens and validates a `.pvtax` file from disk.
    ///
    /// # Errors
    /// Returns an error if the file cannot be mapped or fails magic/alignment/CRC32C verification.
    pub fn open(path: impl AsRef<Path>, integrity: IntegrityPolicy) -> Result<Self> {
        let p = path.as_ref();
        let file = File::open(p)
            .with_context(|| format!("Failed to open taxonomy sidecar {}", p.display()))?;
        let mmap = map_readonly_file(&file)?;
        Self::from_backing(Arc::new(PvtaxBacking::Mmap(mmap)), integrity)
    }

    /// Opens and validates a `.pvtax` container from an in-memory buffer.
    ///
    /// # Errors
    /// Returns an error if the buffer fails magic/alignment/CRC32C verification.
    pub fn from_bytes(bytes: Arc<[u8]>, integrity: IntegrityPolicy) -> Result<Self> {
        Self::from_backing(Arc::new(PvtaxBacking::Owned(bytes)), integrity)
    }

    fn from_backing(backing: Arc<PvtaxBacking>, integrity: IntegrityPolicy) -> Result<Self> {
        let bytes = backing.as_bytes();
        let header = Self::validate_section0_header(bytes)?;

        let sec1_range = Self::validate_section_range(
            bytes,
            header.sec1_clades_offset,
            header.sec1_clades_len,
            header.sec1_clades_crc32c,
            "Section 1 (Clades)",
            integrity,
        )?;
        let sec2_range = Self::validate_section_range(
            bytes,
            header.sec2_nodes_offset,
            header.sec2_nodes_len,
            header.sec2_nodes_crc32c,
            "Section 2 (Nodes)",
            integrity,
        )?;
        let sec3_range = Self::validate_section_range(
            bytes,
            header.sec3_lookup_offset,
            header.sec3_lookup_len,
            header.sec3_lookup_crc32c,
            "Section 3 (Lookup)",
            integrity,
        )?;
        let sec4_range = Self::validate_section_range(
            bytes,
            header.sec4_names_offset,
            header.sec4_names_len,
            header.sec4_names_crc32c,
            "Section 4 (Names)",
            integrity,
        )?;

        let sec5_len = u32::from_le(header.sec5_vault_sk_len);
        let sec5_range = if sec5_len == 0 {
            0..0
        } else {
            let off_u64 = u64::from(u32::from_le(header.sec5_vault_sk_offset_div64))
                .checked_mul(64)
                .context(".pvtax Section 5 offset overflow")?;
            Self::validate_section_range(
                bytes,
                off_u64.to_le(),
                u64::from(sec5_len).to_le(),
                header.sec5_vault_sk_crc32c,
                "Section 5 (VaultSuperkingdomBitmaps)",
                integrity,
            )?
        };

        let num_nodes = u32::from_le(header.num_nodes) as usize;
        let num_clades = u32::from_le(header.num_internal_clades) as usize;
        let max_tax_id = u32::from_le(header.max_tax_id) as usize;
        ensure!(
            sec1_range.len() == num_clades * std::mem::size_of::<RawCladeNode>(),
            ".pvtax Section 1 size mismatch"
        );
        ensure!(
            sec2_range.len() == num_nodes * std::mem::size_of::<RawTaxNodeEntry>(),
            ".pvtax Section 2 size mismatch"
        );
        ensure!(
            sec3_range.len() == (max_tax_id + 1) * std::mem::size_of::<u32>(),
            ".pvtax Section 3 size mismatch"
        );

        let (sci_names, name_order_range) = Self::parse_sec4_names(bytes, &sec4_range, num_nodes)?;
        if let PvtaxBacking::Mmap(ref mmap) = *backing {
            Self::advise_mmap_subspans(
                mmap,
                &sec1_range,
                &sec3_range,
                &sci_names,
                &name_order_range,
            );
        }

        Ok(Self {
            backing,
            header,
            sec1_range,
            sec2_range,
            sec3_range,
            sci_names,
            name_order_range,
            sec5_range,
        })
    }

    fn validate_section0_header(bytes: &[u8]) -> Result<RawPvtaxHeader> {
        ensure!(
            bytes.len() >= PVTAX_SECTION0_BYTES,
            "Invalid .pvtax container: length {} < {PVTAX_SECTION0_BYTES}",
            bytes.len()
        );
        let header: RawPvtaxHeader = *bytemuck::from_bytes(&bytes[..128]);
        ensure!(
            header.magic == PVTAX_MAGIC,
            "Invalid .pvtax magic {:?} (expected PVTAX10\\0)",
            header.magic
        );
        let version = u32::from_le(header.version);
        ensure!(
            version == PVTAX_VERSION,
            "Unsupported .pvtax version {version} (expected {PVTAX_VERSION})"
        );
        let expected_hdr_crc = u32::from_le(header.header_crc32c);
        let actual_hdr_crc = crc32c(&bytes[..PVTAX_HEADER_CRC_BYTES]);
        ensure!(
            expected_hdr_crc == actual_hdr_crc,
            ".pvtax Section 0 header CRC32C mismatch (expected {expected_hdr_crc:#010x}, got {actual_hdr_crc:#010x})"
        );
        let raw_prov: &RawProvenanceBlock = bytemuck::from_bytes(&bytes[128..PVTAX_SECTION0_BYTES]);
        let _ = ProvenanceView::parse_and_validate(raw_prov)
            .context(".pvtax Section 0 RawProvenanceBlock validation failed")?;
        Ok(header)
    }

    fn advise_mmap_subspans(
        mmap: &Mmap,
        sec1_range: &std::ops::Range<usize>,
        sec3_range: &std::ops::Range<usize>,
        sci_names: &ZeroCopyStringTable,
        name_order_range: &std::ops::Range<usize>,
    ) {
        let lookup_len = sec3_range.end.saturating_sub(sec1_range.start);
        crate::backend::MmapSliceOwner::advise_hugepage_span(mmap, sec1_range.start, lookup_len);
        if let ZeroCopyStringTable::Csr64 {
            offsets_span,
            bytes_span,
            ..
        } = sci_names
        {
            crate::backend::MmapSliceOwner::advise_hugepage_span(
                mmap,
                offsets_span.start,
                offsets_span.len(),
            );
            crate::backend::MmapSliceOwner::advise_access_pattern_interior_page_safe(
                mmap,
                bytes_span.start,
                bytes_span.end,
                crate::backend::AccessPatternHint::RestoreRandom,
            );
        }
        crate::backend::MmapSliceOwner::advise_hugepage_span(
            mmap,
            name_order_range.start,
            name_order_range.len(),
        );
    }

    fn validate_section_range(
        bytes: &[u8],
        off_le: u64,
        len_le: u64,
        crc_le: u32,
        name: &str,
        integrity: IntegrityPolicy,
    ) -> Result<std::ops::Range<usize>> {
        let off = usize::try_from(u64::from_le(off_le))?;
        let len = usize::try_from(u64::from_le(len_le))?;
        ensure!(
            off.is_multiple_of(64),
            ".pvtax {name} offset {off} is not 64-byte aligned"
        );
        let end = off
            .checked_add(len)
            .context(".pvtax section end overflow")?;
        ensure!(
            end <= bytes.len(),
            ".pvtax {name} range {off}..{end} exceeds file length {}",
            bytes.len()
        );
        if integrity.should_verify_all() {
            let expected = u32::from_le(crc_le);
            let actual = crc32c(&bytes[off..end]);
            ensure!(
                expected == actual,
                ".pvtax {name} CRC32C mismatch (expected {expected:#010x}, got {actual:#010x})"
            );
        }
        Ok(off..end)
    }

    fn parse_sec4_names(
        bytes: &[u8],
        sec4_range: &std::ops::Range<usize>,
        num_nodes: usize,
    ) -> Result<(ZeroCopyStringTable, std::ops::Range<usize>)> {
        let mut cursor = sec4_range.start;
        ensure!(
            cursor + 8 <= sec4_range.end,
            ".pvtax Section 4 truncated at count"
        );
        let str_count = usize::try_from(u64::from_le_bytes(
            bytes[cursor..cursor + 8].try_into().unwrap_or([0; 8]),
        ))?;
        ensure!(
            str_count == num_nodes,
            ".pvtax Section 4 string count {str_count} != num_nodes {num_nodes}"
        );
        cursor += 8;
        let offsets_bytes = (str_count + 1) * 8;
        let offsets_start = cursor;
        let offsets_end = offsets_start + offsets_bytes;
        ensure!(
            offsets_end <= sec4_range.end,
            ".pvtax Section 4 truncated at offsets"
        );
        let last_off_pos = offsets_end - 8;
        let data_len = usize::try_from(u64::from_le_bytes(
            bytes[last_off_pos..offsets_end]
                .try_into()
                .unwrap_or([0; 8]),
        ))?;
        let data_start = offsets_end;
        let data_end = data_start + data_len;
        ensure!(
            data_end <= sec4_range.end,
            ".pvtax Section 4 truncated at string data"
        );
        let sci_names = ZeroCopyStringTable::Csr64 {
            count: str_count,
            offsets_span: offsets_start..offsets_end,
            bytes_span: data_start..data_end,
        };
        let mut order_start = data_end;
        while !(order_start - sec4_range.start).is_multiple_of(4) {
            order_start += 1;
        }
        let order_end = order_start + num_nodes * 4;
        ensure!(
            order_end <= sec4_range.end,
            ".pvtax Section 4 truncated at sorted name index"
        );
        Ok((sci_names, order_start..order_end))
    }

    /// Decodes the embedded Section 0 [`DatasetProvenance`] (`ProvenancePreset::NcbiTaxonomy`).
    ///
    /// # Errors
    /// Returns an error if the provenance block is corrupted.
    pub fn provenance(&self) -> Result<Option<DatasetProvenance>> {
        let bytes = self.backing.as_bytes();
        let raw_prov: &RawProvenanceBlock = bytemuck::from_bytes(&bytes[128..PVTAX_SECTION0_BYTES]);
        Ok(ProvenanceView::parse_and_validate(raw_prov)?.map(ProvenanceView::to_owned_provenance))
    }

    /// Total number of taxonomy tree nodes (`2,852,889` on NCBI `2026_01`).
    #[inline]
    #[must_use]
    pub const fn num_nodes(&self) -> u32 {
        u32::from_le(self.header.num_nodes)
    }

    /// Number of internal (non-leaf) clade nodes in Section 1.
    #[inline]
    #[must_use]
    pub const fn num_internal_clades(&self) -> u32 {
        u32::from_le(self.header.num_internal_clades)
    }

    /// Maximum `TaxId` supported by the $O(1)$ Section 3 lookup table.
    #[inline]
    #[must_use]
    pub const fn max_tax_id(&self) -> u32 {
        u32::from_le(self.header.max_tax_id)
    }

    /// Number of embedded vault superkingdom bitmap tables in Section 5 (`0` if none).
    #[inline]
    #[must_use]
    pub const fn num_vault_superkingdom_tables(&self) -> u32 {
        u32::from_le(self.header.num_vault_sk_tables)
    }

    /// Looks up the pre-materialized Section 5 superkingdom bitmaps for a `.pvault` matching
    /// `(num_seqs, tax_dir_count, tax_dir_crc32c)` in $O(V)$ block header hops (`INV-PVTAX-V2-SUPERKINGDOM-BITMAPS-1`).
    #[must_use]
    pub fn lookup_vault_superkingdom_bitmaps(
        &self,
        num_seqs: u32,
        tax_dir_count: u32,
        tax_dir_crc32c: u32,
    ) -> Option<Vec<(TaxId, Arc<RoaringBitmap>)>> {
        if self.sec5_range.is_empty() {
            return None;
        }
        let sec5 = self.backing.as_bytes().get(self.sec5_range.clone())?;
        let mut cursor = 0usize;
        while cursor + 24 <= sec5.len() {
            let dir: RawPvtaxVaultSkDirEntry = *bytemuck::from_bytes(&sec5[cursor..cursor + 24]);
            let block_len = u32::from_le(dir.vault_block_byte_len_le) as usize;
            if block_len < 24
                || !block_len.is_multiple_of(64)
                || cursor.checked_add(block_len)? > sec5.len()
            {
                break;
            }
            if u32::from_le(dir.num_seqs_le) == num_seqs
                && u32::from_le(dir.tax_dir_count_le) == tax_dir_count
                && u32::from_le(dir.tax_dir_crc32c_le) == tax_dir_crc32c
            {
                let block = &sec5[cursor..cursor + block_len];
                if crc32c(&block[24..]) != u32::from_le(dir.block_crc32c_le) {
                    return None;
                }
                let num_slots = u32::from_le(dir.num_slots_le) as usize;
                let slots_end = 24usize.checked_add(num_slots.checked_mul(16)?)?;
                if slots_end > block.len() {
                    return None;
                }
                let slots: &[RawPvtaxSkBitmapEntry] = bytemuck::cast_slice(&block[24..slots_end]);
                let mut out = Vec::with_capacity(num_slots);
                for slot in slots {
                    let sk_id = TaxId::new(u32::from_le(slot.superkingdom_tax_id_le))?;
                    let rel_off = u32::from_le(slot.bitmap_rel_offset_le) as usize;
                    let byte_len = u32::from_le(slot.bitmap_byte_len_le) as usize;
                    let end = rel_off.checked_add(byte_len)?;
                    let bm_slice = block.get(rel_off..end)?;
                    if crc32c(bm_slice) != u32::from_le(slot.bitmap_crc32c_le) {
                        return None;
                    }
                    let mut bm = RoaringBitmap::deserialize_unchecked_from(bm_slice).ok()?;
                    bm.remove_run_compression();
                    out.push((sk_id, Arc::new(bm)));
                }
                return Some(out);
            }
            cursor += block_len;
        }
        None
    }

    #[inline]
    fn raw_clades(&self) -> &[RawCladeNode] {
        bytemuck::cast_slice(&self.backing.as_bytes()[self.sec1_range.clone()])
    }

    #[inline]
    fn raw_nodes(&self) -> &[RawTaxNodeEntry] {
        bytemuck::cast_slice(&self.backing.as_bytes()[self.sec2_range.clone()])
    }

    #[inline]
    fn raw_lookup(&self) -> &[u32] {
        bytemuck::cast_slice(&self.backing.as_bytes()[self.sec3_range.clone()])
    }

    #[inline]
    fn raw_name_order(&self) -> &[u32] {
        bytemuck::cast_slice(&self.backing.as_bytes()[self.name_order_range.clone()])
    }

    /// Resolves any active or merged `TaxId` in $O(1)$ time to its 0-based `node_idx`.
    #[inline]
    #[must_use]
    pub fn resolve_node_idx(&self, tax_id: TaxId) -> Option<usize> {
        let slot = *self.raw_lookup().get(tax_id.get() as usize)?;
        let nz = NonZeroU32::new(u32::from_le(slot))?;
        Some((nz.get() - 1) as usize)
    }

    /// Decodes a [`TaxNodeView`] at 0-based `node_idx`.
    #[inline]
    #[must_use]
    pub fn node_by_idx(&self, node_idx: usize) -> Option<TaxNodeView<'_>> {
        let raw = *self.raw_nodes().get(node_idx)?;
        let tax_id = TaxId::new(u32::from_le(raw.tax_id_le))?;
        let parent_raw = u32::from_le(raw.parent_tax_id_le);
        let parent_tax_id = if parent_raw == tax_id.get() {
            None
        } else {
            TaxId::new(parent_raw)
        };
        let euler = EulerInterval {
            start: DfsRank::new(u32::from_le(raw.dfs_start_le))?,
            end: DfsRank::new(u32::from_le(raw.dfs_end_le))?,
        };
        let species_tax_id =
            TaxId::new(u32::from_le(raw.species_tax_id_le)).filter(|t| t.get() > 0);
        let genus_tax_id = TaxId::new(u32::from_le(raw.genus_tax_id_le)).filter(|t| t.get() > 0);
        let superkingdom_tax_id =
            TaxId::new(u32::from_le(raw.superkingdom_tax_id_le)).filter(|t| t.get() > 0);
        let packed = u32::from_le(raw.clade_u24_and_rank_u8);
        let clade_idx = CladeNodeIdx::new(packed & 0x00FF_FFFF);
        let rank = TaxRankKind::from_raw_u8((packed >> 24) as u8);
        let scientific_name = self.sci_names.get(self.backing.as_bytes(), node_idx)?;
        Some(TaxNodeView {
            node_idx,
            tax_id,
            parent_tax_id,
            euler,
            species_tax_id,
            genus_tax_id,
            superkingdom_tax_id,
            clade_idx,
            rank,
            scientific_name,
        })
    }

    /// Resolves any active or merged `TaxId` in $O(1)$ time to its [`TaxNodeView`].
    #[inline]
    #[must_use]
    pub fn resolve_tax_id(&self, tax_id: TaxId) -> Option<TaxNodeView<'_>> {
        self.node_by_idx(self.resolve_node_idx(tax_id)?)
    }

    /// Returns the canonical scientific name for `tax_id` in $O(1)$ time.
    #[inline]
    #[must_use]
    pub fn scientific_name(&self, tax_id: TaxId) -> Option<&str> {
        let idx = self.resolve_node_idx(tax_id)?;
        self.sci_names.get(self.backing.as_bytes(), idx)
    }

    /// Returns the 1-based pre-order [`DfsRank`] of `tax_id` in $O(1)$ time.
    #[inline]
    #[must_use]
    pub fn dfs_rank(&self, tax_id: TaxId) -> Option<DfsRank> {
        let idx = self.resolve_node_idx(tax_id)?;
        let raw = self.raw_nodes().get(idx)?;
        DfsRank::new(u32::from_le(raw.dfs_start_le))
    }

    /// Returns the raw 1-based `DfsRank` (`u32`) for `raw_tax_id` in $O(1)$ time (`INV-PVTAX-DFS-RANK-JOIN`).
    #[inline]
    #[must_use]
    pub fn dfs_rank_by_raw(&self, raw_tax_id: u32) -> Option<u32> {
        self.dfs_rank(TaxId::new(raw_tax_id)?).map(DfsRank::get)
    }

    /// Returns the [`EulerInterval`] of `tax_id` in $O(1)$ time.
    #[inline]
    #[must_use]
    pub fn euler_interval(&self, tax_id: TaxId) -> Option<EulerInterval> {
        let idx = self.resolve_node_idx(tax_id)?;
        let raw = self.raw_nodes().get(idx)?;
        Some(EulerInterval {
            start: DfsRank::new(u32::from_le(raw.dfs_start_le))?,
            end: DfsRank::new(u32::from_le(raw.dfs_end_le))?,
        })
    }

    /// Normalizes a strain/subspecies/isolate `TaxId` to its canonical species `TaxId` in $O(1)$ time (`RM-89`).
    #[inline]
    #[must_use]
    pub fn normalize_to_species(&self, tax_id: TaxId) -> Option<TaxId> {
        let idx = self.resolve_node_idx(tax_id)?;
        let raw = self.raw_nodes().get(idx)?;
        TaxId::new(u32::from_le(raw.species_tax_id_le)).filter(|t| t.get() > 0)
    }

    /// Returns the 1-based pre-order [`DfsRank`] of the canonical species ancestor of `tax_id` in $O(1)$ time (`INV-MULTIMER-SPECIES-LUT`).
    #[inline]
    #[must_use]
    pub fn species_dfs_rank(&self, tax_id: TaxId) -> Option<DfsRank> {
        let species_tid = self.normalize_to_species(tax_id)?;
        self.dfs_rank(species_tid)
    }

    /// Normalizes `raw_tax_id` to its canonical species `u32` `TaxId` in $O(1)$ time, or returns `raw_tax_id`
    /// unchanged when `raw_tax_id` is above species rank or absent from `tax.pvtax` (`INV-MULTIMER-SPECIES-LUT`).
    #[inline]
    #[must_use]
    pub fn normalize_raw_to_species_or_self(&self, raw_tax_id: u32) -> u32 {
        TaxId::new(raw_tax_id)
            .and_then(|t| self.normalize_to_species(t))
            .map_or(raw_tax_id, TaxId::get)
    }

    /// Returns the superkingdom/domain `TaxId` (`2` Bacteria, `2157` Archaea, `2759` Eukaryota, `10239` Viruses) for `tax_id`.
    #[inline]
    #[must_use]
    pub fn superkingdom_tax_id(&self, tax_id: TaxId) -> Option<TaxId> {
        let idx = self.resolve_node_idx(tax_id)?;
        let raw = self.raw_nodes().get(idx)?;
        TaxId::new(u32::from_le(raw.superkingdom_tax_id_le)).filter(|t| t.get() > 0)
    }

    /// Returns a zero-copy slice of Section 1 internal clades.
    #[inline]
    #[must_use]
    pub fn internal_clades(&self) -> &[RawCladeNode] {
        self.raw_clades()
    }

    #[inline]
    fn resolve_name_to_node_idx(&self, query_name: &str) -> Option<usize> {
        let target = query_name.trim().as_bytes();
        if target.is_empty() {
            return None;
        }
        let backing = self.backing.as_bytes();
        let order = self.raw_name_order();
        let (mut left, mut right) = (0usize, order.len());
        while left < right {
            let mid = left + (right - left) / 2;
            let node_idx = u32::from_le(order[mid]) as usize;
            let cand = self.sci_names.get_bytes(backing, node_idx).unwrap_or(&[]);
            if cmp_ascii_case_insensitive_bytes(cand, target) == std::cmp::Ordering::Less {
                left = mid + 1;
            } else {
                right = mid;
            }
        }
        let &raw_idx = order.get(left)?;
        let node_idx = u32::from_le(raw_idx) as usize;
        let cand = self.sci_names.get_bytes(backing, node_idx)?;
        if cmp_ascii_case_insensitive_bytes(cand, target) != std::cmp::Ordering::Equal {
            return None;
        }
        Some(node_idx)
    }

    /// Resolves a case-insensitive scientific name (`"Mammalia"`, `"Homo sapiens"`) to its canonical `TaxId` in $O(\log N)$ time.
    ///
    /// When NCBI homonyms share the same scientific name (e.g., `"Bacteria"` for superkingdom `TaxId(2)`
    /// vs. walking-stick genus `TaxId(629395)`), the lower-bound entry in `name_order` is returned,
    /// which deterministically selects the largest clade subtree.
    #[must_use]
    pub fn resolve_name_to_tax_id(&self, query_name: &str) -> Option<TaxId> {
        let node_idx = self.resolve_name_to_node_idx(query_name)?;
        let raw = self.raw_nodes().get(node_idx)?;
        TaxId::new(u32::from_le(raw.tax_id_le))
    }

    /// Resolves a [`CladeSelector`] (`ByTaxId` or `ByName`) into `(canonical_tax_id, EulerInterval, scientific_name)`.
    #[must_use]
    pub fn resolve_clade(&self, selector: &CladeSelector) -> Option<(TaxId, EulerInterval, &str)> {
        let node_idx = match selector {
            CladeSelector::ByTaxId(id) => self.resolve_node_idx(*id)?,
            CladeSelector::ByName(name) => self.resolve_name_to_node_idx(name)?,
        };
        let node = self.node_by_idx(node_idx)?;
        Some((node.tax_id, node.euler, node.scientific_name))
    }

    /// Auto-discovers and memory-maps a companion `tax.pvtax` file located in the same directory
    /// (or parent bundle directory) as `index_path`, sharing the `Arc<TaxPvtaxView>` across all
    /// readers in the process (`RM-89`).
    #[must_use]
    pub fn auto_discover_for_vault_path(index_path: &Path) -> Option<Arc<Self>> {
        type PvtaxCacheKey = (PathBuf, u64, Option<std::time::SystemTime>);
        static PVTAX_CACHE: std::sync::OnceLock<
            parking_lot::Mutex<
                std::collections::HashMap<PvtaxCacheKey, std::sync::Weak<TaxPvtaxView>>,
            >,
        > = std::sync::OnceLock::new();

        let parent = index_path.parent()?;
        let candidate = if parent.join("tax.pvtax").is_file() {
            parent.join("tax.pvtax")
        } else {
            let grand = parent.parent()?;
            let gp_cand = grand.join("tax.pvtax");
            if gp_cand.is_file() {
                gp_cand
            } else {
                return None;
            }
        };

        let meta = std::fs::metadata(&candidate).ok()?;
        let key = (candidate.clone(), meta.len(), meta.modified().ok());
        let cache =
            PVTAX_CACHE.get_or_init(|| parking_lot::Mutex::new(std::collections::HashMap::new()));
        if let Some(weak) = cache.lock().get(&key)
            && let Some(strong) = weak.upgrade()
        {
            return Some(strong);
        }

        let opened = Arc::new(Self::open(&candidate, IntegrityPolicy::HeaderOnlyFastOpen).ok()?);
        {
            let mut guard = cache.lock();
            guard.retain(|_, v| v.strong_count() > 0);
            guard.insert(key, Arc::downgrade(&opened));
        }
        Some(opened)
    }
}

#[inline]
fn cmp_ascii_case_insensitive_bytes(a: &[u8], b: &[u8]) -> std::cmp::Ordering {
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
fn cmp_ascii_case_insensitive(a: &str, b: &str) -> std::cmp::Ordering {
    cmp_ascii_case_insensitive_bytes(a.as_bytes(), b.as_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ncbi_taxdump_and_mmseqs_binary_roundtrip_and_euler_intervals() {
        let tmp = tempfile::tempdir().unwrap();
        let taxdump_dir = tmp.path().join("taxdump");
        std::fs::create_dir_all(&taxdump_dir).unwrap();

        // Build a synthetic taxonomy tree:
        // 1 (root, no rank)
        // ├── 2 (Bacteria, superkingdom)
        // │   └── 562 (Escherichia coli, species)
        // │       └── 83333 (Escherichia coli K-12, strain)
        // └── 2759 (Eukaryota, superkingdom)
        //     └── 40674 (Mammalia, class)
        //         ├── 9606 (Homo sapiens, species)
        //         └── 10090 (Mus musculus, species)
        // Plus merged: 99999 -> 9606
        std::fs::write(
            taxdump_dir.join("nodes.dmp"),
            "1\t|\t1\t|\tno rank\t|\n\
              2\t|\t1\t|\tsuperkingdom\t|\n\
              562\t|\t2\t|\tspecies\t|\n\
              83333\t|\t562\t|\tstrain\t|\n\
              2759\t|\t1\t|\tsuperkingdom\t|\n\
              40674\t|\t2759\t|\tclass\t|\n\
              9606\t|\t40674\t|\tspecies\t|\n\
              10090\t|\t40674\t|\tspecies\t|\n\
              629395\t|\t2759\t|\tgenus\t|\n",
        )
        .unwrap();
        std::fs::write(
            taxdump_dir.join("names.dmp"),
            "1\t|\troot\t|\t\t|\tscientific name\t|\n\
              2\t|\tBacteria\t|\tBacteria <bacteria>\t|\tscientific name\t|\n\
              562\t|\tEscherichia coli\t|\t\t|\tscientific name\t|\n\
              83333\t|\tEscherichia coli K-12\t|\t\t|\tscientific name\t|\n\
              2759\t|\tEukaryota\t|\t\t|\tscientific name\t|\n\
              40674\t|\tMammalia\t|\t\t|\tscientific name\t|\n\
              9606\t|\tHomo sapiens\t|\t\t|\tscientific name\t|\n\
              10090\t|\tMus musculus\t|\t\t|\tscientific name\t|\n\
              629395\t|\tBacteria\t|\tBacteria <walking sticks>\t|\tscientific name\t|\n",
        )
        .unwrap();
        std::fs::write(taxdump_dir.join("merged.dmp"), "99999\t|\t9606\t|\n").unwrap();

        let source = TaxonomyInputSource::detect(&taxdump_dir).unwrap();
        let pvtax_path = tmp.path().join("tax.pvtax");
        let stats = TaxPvtaxBuilder::build_to_file(&source, &pvtax_path, "2026_01").unwrap();
        assert_eq!(stats.num_nodes, 9);
        assert_eq!(stats.num_internal_clades, 5);

        let view = TaxPvtaxView::open(&pvtax_path, IntegrityPolicy::VerifyAllCrc32c).unwrap();
        // Homonym "Bacteria" must resolve to superkingdom TaxId(2), not walking-stick genus TaxId(629395)
        assert_eq!(view.resolve_name_to_tax_id("Bacteria"), TaxId::new(2));
        assert_eq!(view.resolve_name_to_tax_id("bacteria"), TaxId::new(2));
        let prov = view.provenance().unwrap().unwrap();
        assert_eq!(prov.preset, ProvenancePreset::NcbiTaxonomy);
        assert_eq!(prov.release_version, "2026_01");

        // Verify scientific names and merged TaxId redirect
        let hs = TaxId::new(9606).unwrap();
        let merged_hs = TaxId::new(99999).unwrap();
        assert_eq!(view.scientific_name(hs), Some("Homo sapiens"));
        assert_eq!(view.scientific_name(merged_hs), Some("Homo sapiens"));

        // Verify strain-to-species normalization
        let k12 = TaxId::new(83333).unwrap();
        let ecoli = TaxId::new(562).unwrap();
        assert_eq!(view.normalize_to_species(k12), Some(ecoli));
        assert_eq!(view.normalize_to_species(ecoli), Some(ecoli));
        assert_eq!(view.superkingdom_tax_id(k12), TaxId::new(2));
        assert_eq!(view.superkingdom_tax_id(hs), TaxId::new(2759));

        // Verify root / unclassified taxa without species/genus/superkingdom ancestors return None, never Some(TaxId(0))
        let root_tax = TaxId::new(1).unwrap();
        assert_eq!(view.normalize_to_species(root_tax), None);
        assert_eq!(view.superkingdom_tax_id(root_tax), None);
        let root_node = view.resolve_tax_id(root_tax).unwrap();
        assert_eq!(root_node.species_tax_id, None);
        assert_eq!(root_node.genus_tax_id, None);
        assert_eq!(root_node.superkingdom_tax_id, None);

        // Verify Euler-tour interval containment for Mammalia (40674)
        let (mam_id, mam_euler, mam_name) = view
            .resolve_clade(&CladeSelector::ByName("mammalia".to_string()))
            .unwrap();
        assert_eq!(mam_id.get(), 40674);
        assert_eq!(mam_name, "Mammalia");
        assert!(mam_euler.contains(view.dfs_rank(hs).unwrap()));
        assert!(mam_euler.contains(view.dfs_rank(TaxId::new(10090).unwrap()).unwrap()));
        assert!(!mam_euler.contains(view.dfs_rank(k12).unwrap()));
    }

    fn write_synthetic_sk_taxdump(taxdump_dir: &Path) {
        std::fs::create_dir_all(taxdump_dir).unwrap();
        std::fs::write(
            taxdump_dir.join("nodes.dmp"),
            "1\t|\t1\t|\tno rank\t|\n\
              10239\t|\t1\t|\tacellular root\t|\n\
              2731341\t|\t10239\t|\trealm\t|\n\
              10710\t|\t2731341\t|\tspecies\t|\n\
              131567\t|\t1\t|\tcellular root\t|\n\
              2\t|\t131567\t|\tdomain\t|\n\
              562\t|\t2\t|\tspecies\t|\n\
              2759\t|\t131567\t|\tdomain\t|\n\
              9606\t|\t2759\t|\tspecies\t|\n",
        )
        .unwrap();
        std::fs::write(
            taxdump_dir.join("names.dmp"),
            "1\t|\troot\t|\t\t|\tscientific name\t|\n\
              10239\t|\tViruses\t|\t\t|\tscientific name\t|\n\
              2731341\t|\tDuplodnaviria\t|\t\t|\tscientific name\t|\n\
              10710\t|\tEscherichia virus Lambda\t|\t\t|\tscientific name\t|\n\
              131567\t|\tcellular organisms\t|\t\t|\tscientific name\t|\n\
              2\t|\tBacteria\t|\t\t|\tscientific name\t|\n\
              562\t|\tEscherichia coli\t|\t\t|\tscientific name\t|\n\
              2759\t|\tEukaryota\t|\t\t|\tscientific name\t|\n\
              9606\t|\tHomo sapiens\t|\t\t|\tscientific name\t|\n",
        )
        .unwrap();
    }

    #[test]
    fn test_pvtax_v2_sec5_vault_superkingdom_bitmaps_roundtrip() {
        use crate::backend::LocalMmapStorage;
        use crate::reader::VaultReader;
        use crate::writer::{IngestCluster, IngestMember, VaultWriter};
        use pvault_core::types::{EntropyBin, Residue, SequenceDelta, TopologyMode};

        let tmp = tempfile::tempdir().unwrap();
        let taxdump_dir = tmp.path().join("taxdump");
        write_synthetic_sk_taxdump(&taxdump_dir);

        let source = TaxonomyInputSource::detect(&taxdump_dir).unwrap();
        let pvtax_path = tmp.path().join("tax.pvtax");
        // First build tax.pvtax before vault so VaultWriter sorts tax_dir by dfs_rank
        TaxPvtaxBuilder::build_to_file(&source, &pvtax_path, "2026_02").unwrap();

        let vault_path = tmp.path().join("test_sk.pvault");
        let mut writer = VaultWriter::new(TopologyMode::Monolithic);
        let cluster = IngestCluster {
            family_accession: "PF00001".to_string(),
            family_id_name: "FamTest".to_string(),
            centroid: vec![Residue::A; 16],
            col_entropy_bins: vec![EntropyBin::Conserved; 16],
            members: vec![
                IngestMember::centroid(
                    "S0".to_string(),
                    "TaxID=9606".to_string(),
                    TaxId::new(9606),
                    16,
                ),
                IngestMember::aligned_member(
                    "S1".to_string(),
                    "TaxID=562".to_string(),
                    TaxId::new(562),
                    16,
                    100,
                    100,
                    SequenceDelta {
                        start_pos: 0,
                        ops: Vec::new(),
                    },
                ),
                IngestMember::aligned_member(
                    "S2".to_string(),
                    "TaxID=9606".to_string(),
                    TaxId::new(9606),
                    16,
                    100,
                    100,
                    SequenceDelta {
                        start_pos: 0,
                        ops: Vec::new(),
                    },
                ),
                IngestMember::aligned_member(
                    "S3".to_string(),
                    "TaxID=10710".to_string(),
                    TaxId::new(10710),
                    16,
                    100,
                    100,
                    SequenceDelta {
                        start_pos: 0,
                        ops: Vec::new(),
                    },
                ),
            ],
        };
        writer.add_cluster(cluster).unwrap();
        writer.finish(&vault_path).unwrap();

        let stats = TaxPvtaxBuilder::build_to_file(&source, &pvtax_path, "2026_02").unwrap();
        assert_eq!(stats.num_vault_superkingdom_tables, 1);

        let reader = VaultReader::open(LocalMmapStorage::open(&vault_path).unwrap()).unwrap();
        let meta = reader.metadata();
        let pvtax = meta.taxonomy().expect("auto-discovered tax.pvtax");
        assert_eq!(pvtax.num_vault_superkingdom_tables(), 1);
        let sk_bms = meta.superkingdom_bitmaps();
        assert_eq!(sk_bms.len(), 3);
        let euk = sk_bms
            .iter()
            .find(|(tid, _)| tid.get() == 2759)
            .map(|(_, bm)| bm.iter().collect::<Vec<_>>())
            .unwrap();
        let bac = sk_bms
            .iter()
            .find(|(tid, _)| tid.get() == 2)
            .map(|(_, bm)| bm.iter().collect::<Vec<_>>())
            .unwrap();
        let vir = sk_bms
            .iter()
            .find(|(tid, _)| tid.get() == 10239)
            .map(|(_, bm)| bm.iter().collect::<Vec<_>>())
            .unwrap();
        assert_eq!(euk, vec![0, 2]);
        assert_eq!(bac, vec![1]);
        assert_eq!(vir, vec![3]);
    }

    #[test]
    fn test_refresh_vault_superkingdom_tables_preserves_euler_tour() {
        use crate::writer::{IngestCluster, IngestMember, VaultWriter};
        use pvault_core::types::{EntropyBin, Residue, TopologyMode};

        let tmp = tempfile::tempdir().unwrap();
        let taxdump_dir = tmp.path().join("taxdump");
        write_synthetic_sk_taxdump(&taxdump_dir);
        let source = TaxonomyInputSource::detect(&taxdump_dir).unwrap();
        let pvtax_path = tmp.path().join("tax.pvtax");
        let base_stats = TaxPvtaxBuilder::build_to_file(&source, &pvtax_path, "2026_02").unwrap();
        assert_eq!(base_stats.num_vault_superkingdom_tables, 0);

        let before_bytes = std::fs::read(&pvtax_path).unwrap();
        let before_view =
            TaxPvtaxView::open(&pvtax_path, IntegrityPolicy::VerifyAllCrc32c).unwrap();
        let sec4_end = align_up_64(
            usize::try_from(u64::from_le(before_view.header.sec4_names_offset)).unwrap()
                + usize::try_from(u64::from_le(before_view.header.sec4_names_len)).unwrap(),
        );

        let vault_path = tmp.path().join("refresh_sk.pvault");
        let mut writer = VaultWriter::new(TopologyMode::Monolithic);
        writer
            .add_cluster(IngestCluster {
                family_accession: "PF00001".to_string(),
                family_id_name: "FamTest".to_string(),
                centroid: vec![Residue::A; 16],
                col_entropy_bins: vec![EntropyBin::Conserved; 16],
                members: vec![IngestMember::centroid(
                    "S0".to_string(),
                    "TaxID=9606".to_string(),
                    TaxId::new(9606),
                    16,
                )],
            })
            .unwrap();
        writer.finish(&vault_path).unwrap();

        let refreshed_stats = TaxPvtaxBuilder::refresh_vault_superkingdom_tables(
            &pvtax_path,
            std::slice::from_ref(&vault_path),
        )
        .unwrap();
        assert_eq!(refreshed_stats.num_vault_superkingdom_tables, 1);
        let after_bytes = std::fs::read(&pvtax_path).unwrap();
        assert_eq!(&before_bytes[128..sec4_end], &after_bytes[128..sec4_end]);
        let after_view = TaxPvtaxView::open(&pvtax_path, IntegrityPolicy::VerifyAllCrc32c).unwrap();
        assert_eq!(
            before_view.header.euler_tour_crc32c,
            after_view.header.euler_tour_crc32c
        );
    }

    #[test]
    fn test_cyclic_taxonomy_parent_links_fail_closed() {
        let tmp = tempfile::tempdir().unwrap();
        let taxdump_dir = tmp.path().join("cyclic_taxdump");
        std::fs::create_dir_all(&taxdump_dir).unwrap();
        // Root (1 -> 1) plus a 2-node directed cycle (10 -> 20 -> 10).
        std::fs::write(
            taxdump_dir.join("nodes.dmp"),
            "1\t|\t1\t|\tno rank\t|\n\
              10\t|\t20\t|\tgenus\t|\n\
              20\t|\t10\t|\tfamily\t|\n",
        )
        .unwrap();
        std::fs::write(
            taxdump_dir.join("names.dmp"),
            "1\t|\troot\t|\t\t|\tscientific name\t|\n\
              10\t|\tCycleA\t|\t\t|\tscientific name\t|\n\
              20\t|\tCycleB\t|\t\t|\tscientific name\t|\n",
        )
        .unwrap();

        let source = TaxonomyInputSource::detect(&taxdump_dir).unwrap();
        let err = TaxPvtaxBuilder::build_to_bytes(&source, "2026_03")
            .expect_err("cyclic taxonomy parent links must fail closed");
        let msg = err.to_string();
        assert!(
            msg.contains("Cycle detected"),
            "unexpected error message: {msg}"
        );
    }
}
