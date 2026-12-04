//! Domain ADTs, Fixed-Layout 64B-Aligned `PVVSHD01` Wire Records, and IEEE-754 `f16` /
//! Simplex Quantization Helpers (`INV-VEP-PVVSHD01-LAYOUT-1`, `INV-VEP-PRIVILEGED-MASK-1`).

use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

/// 8-byte `PVVSHD01` binary shard magic.
pub const PVVSHD_MAGIC: [u8; 8] = *b"PVVSHD01";
/// Supported `PVVSHD01` binary wire format version.
pub const PVVSHD_VERSION: u32 = 1;
/// Required 64-byte cache-line alignment for header and every CSR section.
pub const PVVSHD_SECTION_ALIGN: usize = 64;
/// Fixed header size in bytes (`1,024 B`, exact multiple of 64).
pub const PVVSHD_HEADER_BYTES: usize = 1_024;
/// Fixed per-record descriptor size in bytes (`192 B = 3 × 64 B`).
pub const PVVSHD_RECORD_BYTES: usize = 192;
/// Fixed section descriptor size in bytes (`24 B`).
pub const PVVSHD_SECTION_DESC_BYTES: usize = 24;
/// Total number of flat 64B-aligned CSR sections in a `PVVSHD01` shard.
pub const PVVSHD_NUM_SECTIONS: usize = 22;

/// Minimum admitted anchor protein sequence length (`INV-VEP-LEN-BOUNDS-1`).
pub const MIN_VEP_SEQ_LEN: u16 = 32;
/// Maximum admitted anchor protein sequence length (`INV-VEP-LEN-BOUNDS-1`).
pub const MAX_VEP_SEQ_LEN: u16 = 2_048;
/// Maximum total experimental conformers stored per `pdb100` cluster (`1` anchor + `<= 3` extra).
pub const MAX_CONFORMERS: usize = 4;
/// Maximum diverse aligned homolog sequences stored per MSA protein (`INV-VEP-GRAPH-EDGES-1`).
pub const MAX_HOMOLOGS: usize = 8;
/// Maximum outgoing APC-MI coevolution partners retained per residue per tier.
pub const TOP_K_APCMI: usize = 32;
/// Maximum highest-entropy polymorphic columns evaluated for pairwise APC-MI per distinct tier.
pub const APC_MI_MAX_ACTIVE_COLS: usize = 384;
/// Number of nested MSA depth tiers (`Shallow <= 16`, `Mid <= 64`, `Full <= 512`).
pub const NUM_DEPTH_TIERS: usize = 3;
/// Number of phylogenetic sequence-identity shells (`Close > 70%`, `Mid 40-70%`, `Deep < 40%`).
pub const NUM_PHYLO_SHELLS: usize = 3;
/// Number of canonical amino acid channels.
pub const NUM_AA_CHANNELS: usize = 20;
/// Number of continuous per-residue auxiliary channels (`rmsf`, `bfactor_z`, `deep_del`, `deep_ins`).
pub const NUM_AUX_CONT_CHANNELS: usize = 4;
/// Number of per-tier scalar channels (`t_jet`, `branch_rate`, `gap_frac`, `ins_rate`).
pub const NUM_TIER_SCALAR_CHANNELS: usize = 4;
/// Number of per-residue cross-kingdom channels (`kingdom_conservation`, `phylo_evol_rate`).
pub const NUM_KINGDOM_RATE_CHANNELS: usize = 2;
/// Number of `PVTOPO01` v2 marginal posterior states.
pub const NUM_PVTOPO_STATES: usize = 13;
/// Number of normalized 3D Half-Sphere Exposure channels (`hse_up`, `hse_down`).
pub const NUM_HSE_CHANNELS: usize = 2;
/// Unmodeled / invalid 5-bit `State3Di-v2` sentinel code packed into `dssp_3di_u8`.
pub const STATE3DI_UNMODELED_CODE: u8 = 21;
/// Number of backbone coordinate scalars per residue (`N, CA, C, O × 3`).
pub const BACKBONE_COORD_FLOATS: usize = 12;
/// Number of deterministic cross-validation folds (`INV-VEP-TRANSITIVE-CV-1`).
pub const NUM_CV_FOLDS: usize = 5;
/// Sentinel value for unmapped `u32` cluster IDs (`u30_cid`, `sprot_cid`).
pub const UNMAPPED_CLUSTER_ID: u32 = u32::MAX;
/// Sentinel value for absent sparse `u64` CSR section offsets.
pub const NO_OFFSET: u64 = u64::MAX;
/// Sentinel byte value for unmapped/absent `tier_dedup_map` slots.
pub const NO_TIER_SLOT: u8 = u8::MAX;
/// Default maximum uncompressed shard target footprint (`512 MiB`).
pub const DEFAULT_MAX_SHARD_BYTES: u64 = 512 * 1024 * 1024;
/// Canonical unknown / gap residue token in `aa_u8` and `homolog_aa_u8`.
pub const UNKNOWN_OR_GAP_AA_U8: u8 = 20;

/// Aligns `offset` upward to the next 64-byte cache-line boundary.
#[inline]
#[must_use]
pub const fn align_up_64(offset: usize) -> usize {
    let mask = PVVSHD_SECTION_ALIGN - 1;
    (offset + mask) & !mask
}

/// Closed corpus sampling stratum discriminant (`1 byte`, non-zero niche).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum VepCorpusStratum {
    /// Experimental `pdb100` clusters (`resolution <= 3.50 Å`, up to 4 conformers).
    Pdb100 = 1,
    /// Non-overlapping `afdb_swissprot` clusters (`mean pLDDT >= 70`).
    AfdbSwissProt = 2,
    /// Pure MSA-only (`No-3D`) viral, disordered, or long-domain clusters.
    MsaOnly = 3,
}

const _: () = assert!(core::mem::size_of::<VepCorpusStratum>() == 1);
const _: () = assert!(core::mem::size_of::<Option<VepCorpusStratum>>() == 1);

impl VepCorpusStratum {
    pub const COUNT: usize = 3;

    #[inline]
    #[must_use]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            1 => Some(Self::Pdb100),
            2 => Some(Self::AfdbSwissProt),
            3 => Some(Self::MsaOnly),
            _ => None,
        }
    }

    #[inline]
    #[must_use]
    pub const fn index(self) -> usize {
        (self as usize) - 1
    }

    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pdb100 => "pdb100",
            Self::AfdbSwissProt => "afdb_swissprot",
            Self::MsaOnly => "msa_only",
        }
    }
}

/// Closed 3D structure modality discriminant (`1 byte`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StructureModality {
    #[default]
    None = 0,
    Experimental = 1,
    AlphaFold = 2,
}

const _: () = assert!(core::mem::size_of::<StructureModality>() == 1);
const _: () = assert!(core::mem::size_of::<Option<StructureModality>>() == 1);

impl StructureModality {
    #[inline]
    #[must_use]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::None),
            1 => Some(Self::Experimental),
            2 => Some(Self::AlphaFold),
            _ => None,
        }
    }
}

/// Closed nested MSA depth tier (`Shallow ⊆ Mid ⊆ Full`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum MsaDepthTier {
    Shallow = 0,
    Mid = 1,
    Full = 2,
}

impl MsaDepthTier {
    pub const ALL: [Self; NUM_DEPTH_TIERS] = [Self::Shallow, Self::Mid, Self::Full];

    #[inline]
    #[must_use]
    pub const fn max_rows(self) -> usize {
        match self {
            Self::Shallow => 16,
            Self::Mid => 64,
            Self::Full => 512,
        }
    }

    #[inline]
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }
}

/// Closed MSA source provenance discriminant (`1 byte`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MsaSourceKind {
    #[default]
    None = 0,
    UniRef30 = 1,
    PfamA = 2,
    UniRef30PlusPfamA = 3,
}

impl MsaSourceKind {
    #[inline]
    #[must_use]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::None),
            1 => Some(Self::UniRef30),
            2 => Some(Self::PfamA),
            3 => Some(Self::UniRef30PlusPfamA),
            _ => None,
        }
    }
}

/// Typed per-record presence bitfield isolating missing vs. confirmed-negative auxiliary targets
/// (`INV-VEP-PRIVILEGED-MASK-1`).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct AuxPresenceFlags(pub u32);

impl AuxPresenceFlags {
    pub const NONE: Self = Self(0);
    /// Record has 3D backbone coordinates (`N/CA/C/O`).
    pub const HAS_3D_COORDS: u32 = 1 << 0;
    /// Record has `>= 2` Kabsch-aligned experimental conformers + per-residue Cα RMSF.
    pub const CONFORMER_RMSF: u32 = 1 << 1;
    /// Record has non-degenerate experimental z-scored B-factors.
    pub const NORM_BFACTOR: u32 = 1 << 2;
    /// Record is a multi-chain `BioAssembly` 1 PDB chain with evaluated oligomer interface contacts.
    pub const BIOASSEMBLY_INTERFACE: u32 = 1 << 3;
    /// Record is a PDB chain with `BioLiP2` biological ligand/metal contact annotations evaluated.
    pub const BIOLIP2_LIGAND_METAL: u32 = 1 << 4;
    /// Record maps to a reviewed Swiss-Prot entry evaluated for `FT ACT_SITE` / `FT BINDING`.
    pub const SPROT_ACTIVE_SITE: u32 = 1 << 5;
    /// Record carries `PVTOPO01` v2 13-state marginal posteriors.
    pub const PVTOPO_V2: u32 = 1 << 6;
    /// Record carries `tax.pvtax` cross-kingdom conservation & phylogenetic evolutionary rate (`N_eff >= 5.0`).
    pub const PHYLO_KINGDOM_RATE: u32 = 1 << 7;
    /// Record carries phylogenetic MSA shells, deep targets, and APC-MI features.
    pub const HAS_MSA: u32 = 1 << 8;
    /// Record carries `>= 1` diverse aligned homolog sequence for Potts pseudolikelihood.
    pub const HAS_HOMOLOGS: u32 = 1 << 9;
    /// Record's `BioAssembly` 1 evaluation observed `>= 1` positive inter-chain contact residue.
    pub const HAS_POSITIVE_INTERFACE: u32 = 1 << 10;
    /// Record's `BioLiP2` evaluation observed `>= 1` positive ligand or metal contact residue.
    pub const HAS_POSITIVE_LIGAND_OR_METAL: u32 = 1 << 11;
    /// Record's Swiss-Prot evaluation observed `>= 1` positive `ACT_SITE` or `BINDING` residue.
    pub const HAS_POSITIVE_SPROT_SITE: u32 = 1 << 12;
    /// Record's Swiss-Prot evaluation observed `>= 1` positive `FT DISULFID` endpoint Cys residue.
    pub const HAS_POSITIVE_SPROT_DISULFID: u32 = 1 << 13;
    /// Record's Swiss-Prot evaluation observed `>= 1` positive `CARBOHYD`/`MOD_RES`/`LIPID` PTM residue.
    pub const HAS_POSITIVE_SPROT_PTM: u32 = 1 << 14;
    /// Record's Swiss-Prot evaluation observed `>= 1` positive `DNA_BIND`/`ZN_FING`/`NP_BIND` residue.
    pub const HAS_POSITIVE_SPROT_NUCLEIC_BIND: u32 = 1 << 15;
    /// Record carries canonical 3D local-geometry tracks (`dssp_3di_u8` + `hse_up_down_f16`).
    pub const HAS_3D_GEOM_TRACKS: u32 = 1 << 16;

    #[inline]
    #[must_use]
    pub const fn contains(self, bit: u32) -> bool {
        (self.0 & bit) == bit
    }

    #[inline]
    pub fn insert(&mut self, bit: u32) {
        self.0 |= bit;
    }

    #[inline]
    #[must_use]
    pub const fn bits(self) -> u32 {
        self.0
    }
}

/// Per-residue binary target (`bits 0..7`) & validity (`bits 8..10`) bitmask packed into
/// `aux_site_flags_u16`.
pub mod residue_aux_bits {
    /// Residue makes an 8.0 Å Cβ–Cβ `BioAssembly` 1 inter-chain contact.
    pub const BIOASSEMBLY_INTERFACE: u16 = 1 << 0;
    /// Residue contacts a `BioLiP2` biological small-molecule/organic ligand.
    pub const BIOLIP2_LIGAND: u16 = 1 << 1;
    /// Residue coordinates a `BioLiP2` biological metal ion.
    pub const BIOLIP2_METAL: u16 = 1 << 2;
    /// Residue is annotated as Swiss-Prot `FT ACT_SITE`.
    pub const SPROT_ACT_SITE: u16 = 1 << 3;
    /// Residue is annotated as Swiss-Prot `FT BINDING`.
    pub const SPROT_BINDING: u16 = 1 << 4;
    /// Residue is a structural disulfide-bonded Cys endpoint (`FT DISULFID`).
    pub const SPROT_DISULFID: u16 = 1 << 5;
    /// Residue carries a Swiss-Prot post-translational modification (`FT CARBOHYD`/`MOD_RES`/`LIPID`).
    pub const SPROT_PTM: u16 = 1 << 6;
    /// Residue lies in a Swiss-Prot nucleic-acid/nucleotide binding motif (`FT DNA_BIND`/`ZN_FING`/`NP_BIND`).
    pub const SPROT_NUCLEIC_BIND: u16 = 1 << 7;
    /// Residue was modeled in `>= 2` Kabsch-aligned conformers (`conformer_rmsf` valid).
    pub const RMSF_VALID: u16 = 1 << 8;
    /// Residue carries a valid experimental z-scored B-factor (`norm_bfactor_z` valid).
    pub const BFACTOR_VALID: u16 = 1 << 9;
    /// Residue column has valid MSA coverage (`>= 2` positively weighted rows in Full tier).
    pub const HAS_MSA_COL: u16 = 1 << 10;
}

/// Packs canonical 2-bit DSSP (`0=None/Unmodeled, 1=Helix, 2=Sheet, 3=Coil`) and 5-bit `State3Di-v2`
/// (`0..=19` canonical states, `20` `State3Di::Unknown`, `21` unmodeled/invalid) into 1 byte.
#[inline]
#[must_use]
pub const fn pack_dssp_3di_u8(dssp_2bit: u8, state3di_5bit: u8) -> u8 {
    (dssp_2bit & 0x03) | ((state3di_5bit & 0x1F) << 2)
}

/// Unpacks `(dssp_2bit, state3di_5bit)` from a packed `dssp_3di_u8` byte.
#[inline]
#[must_use]
pub const fn unpack_dssp_3di_u8(packed: u8) -> (u8, u8) {
    (packed & 0x03, (packed >> 2) & 0x1F)
}

/// Superkingdom breadth bitmask packed into `RawVepRecord::kingdom_breadth_mask`.
pub mod kingdom_bits {
    pub const BACTERIA: u8 = 1 << 0;
    pub const ARCHAEA: u8 = 1 << 1;
    pub const EUKARYOTA: u8 = 1 << 2;
    pub const VIRUSES: u8 = 1 << 3;
}

/// Deterministic canonical cluster identity key used for deduplication and CV tie-breaking.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CanonicalClusterKey {
    UniRef30(u32),
    SwissProt(u32),
    PfamFam(u32),
    Singleton(u64),
}

impl CanonicalClusterKey {
    #[inline]
    #[must_use]
    pub const fn resolve(u30_cid: Option<u32>, sprot_cid: Option<u32>, seq_hash64: u64) -> Self {
        if let Some(c) = u30_cid {
            Self::UniRef30(c)
        } else if let Some(c) = sprot_cid {
            Self::SwissProt(c)
        } else {
            Self::Singleton(seq_hash64)
        }
    }
}

/// Policy governing transitive unseen-fold 5-fold CV and promiscuous hub capping
/// (`INV-VEP-TRANSITIVE-CV-1`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FoldSplitPolicy {
    /// Number of folds (`5`).
    pub num_folds: usize,
    /// Maximum percentage of total corpus clusters a single Pfam clan, Pfam family, or CATH
    /// H-superfamily may transitively link before being hub-capped (default: `2` = `2%`).
    pub max_hub_pct: usize,
    /// Minimum cluster-count floor for the hub cap so small smoke runs do not spuriously cap
    /// ordinary families (default: `25`).
    pub min_hub_cluster_floor: usize,
}

impl Default for FoldSplitPolicy {
    fn default() -> Self {
        Self {
            num_folds: NUM_CV_FOLDS,
            max_hub_pct: 2,
            min_hub_cluster_floor: 25,
        }
    }
}

impl FoldSplitPolicy {
    /// Returns the strict maximum cluster count allowed for a single Pfam clan / family / CATH
    /// H-superfamily before hub-capping engages.
    #[inline]
    #[must_use]
    pub fn hub_cluster_threshold(self, total_clusters: usize) -> usize {
        let pct_cap = total_clusters.saturating_mul(self.max_hub_pct) / 100;
        pct_cap.max(self.min_hub_cluster_floor)
    }
}

/// 24-byte `#[repr(C)]` section descriptor stored in `RawVepShardHeader::sections`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct RawVepSectionDesc {
    pub offset: u64,
    pub byte_len: u64,
    pub crc32c: u32,
    pub elem_size: u32,
}

const _: () = assert!(core::mem::size_of::<RawVepSectionDesc>() == PVVSHD_SECTION_DESC_BYTES);
const _: () = assert!(core::mem::align_of::<RawVepSectionDesc>() == 8);

/// 1,024-byte `#[repr(C)]` 64B-aligned `PVVSHD01` shard file header (`INV-VEP-PVVSHD01-LAYOUT-1`).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct RawVepShardHeader {
    pub magic: [u8; 8],
    pub version: u32,
    pub shard_index: u32,
    pub num_records: u32,
    pub num_sections: u32,
    pub flags: u32,
    pub record_bytes: u32,
    pub total_residues: u64,
    pub total_3d_residues: u64,
    pub total_msa_residues: u64,
    pub total_apc_edges: u64,
    /// SHA-256 digest of all aligned payload bytes `[1024..EOF]` (non-self-referential).
    pub payload_sha256: [u8; 32],
    pub reserved_prefix: [u8; 28],
    /// Castagnoli CRC-32C over the 1,024-byte header with `header_crc32c` zeroed.
    pub header_crc32c: u32,
    pub sections: [RawVepSectionDesc; PVVSHD_NUM_SECTIONS],
    pub reserved_tail: [u8; 368],
}

const _: () = assert!(core::mem::size_of::<RawVepShardHeader>() == PVVSHD_HEADER_BYTES);
const _: () = assert!(PVVSHD_HEADER_BYTES.is_multiple_of(PVVSHD_SECTION_ALIGN));
const _: () = assert!(core::mem::align_of::<RawVepShardHeader>() == 8);

impl RawVepShardHeader {
    /// Computes the Castagnoli CRC-32C over the 1,024-byte header with `header_crc32c` zeroed.
    #[must_use]
    pub fn compute_header_crc32c(&self) -> u32 {
        let mut copy = *self;
        copy.header_crc32c = 0;
        crc32c::crc32c(bytemuck::bytes_of(&copy))
    }
}

/// 192-byte (`3 × 64 B`) `#[repr(C)]` per-protein record header stored in Section 0 (`records`).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct RawVepRecord {
    pub res_offset: u64,
    pub coord_offset: u64,
    pub sec_conf_offset: u64,
    pub msa_res_offset: u64,
    pub shell_block_offset: u64,
    pub tier_scalar_offset: u64,
    pub homolog_offset: u64,
    pub apc_row_offset: u64,
    pub pvtopo_offset: u64,
    pub seq_hash64: u64,
    pub cath_h_key: u64,
    pub u30_cid: u32,
    pub sprot_cid: u32,
    pub pfam_fam_id: u32,
    pub pfam_clan_id: u32,
    pub tax_id: u32,
    pub msa_depth_full: u32,
    pub aux_flags: u32,
    pub seq_len: u16,
    pub resolution_hundredths: u16,
    pub mean_plddt_x100: u16,
    pub shell_present_mask: u16,
    pub n_eff_tier_f16: [u16; NUM_DEPTH_TIERS],
    pub shell_log1p_neff_f16: [u16; NUM_DEPTH_TIERS * NUM_PHYLO_SHELLS],
    pub fold_id: u8,
    pub stratum: u8,
    pub modality: u8,
    pub num_conformers: u8,
    pub num_distinct_tiers: u8,
    pub tier_dedup_map: [u8; NUM_DEPTH_TIERS],
    pub homolog_count: u8,
    pub kingdom_breadth_mask: u8,
    pub coarse_tax: u8,
    pub msa_source: u8,
    pub reserved: [u8; 32],
}

const _: () = assert!(core::mem::size_of::<RawVepRecord>() == PVVSHD_RECORD_BYTES);
const _: () = assert!(PVVSHD_RECORD_BYTES.is_multiple_of(PVVSHD_SECTION_ALIGN));
const _: () = assert!(core::mem::align_of::<RawVepRecord>() == 8);

impl Default for RawVepRecord {
    fn default() -> Self {
        Self {
            res_offset: 0,
            coord_offset: NO_OFFSET,
            sec_conf_offset: NO_OFFSET,
            msa_res_offset: NO_OFFSET,
            shell_block_offset: NO_OFFSET,
            tier_scalar_offset: NO_OFFSET,
            homolog_offset: NO_OFFSET,
            apc_row_offset: NO_OFFSET,
            pvtopo_offset: NO_OFFSET,
            seq_hash64: 0,
            cath_h_key: 0,
            u30_cid: UNMAPPED_CLUSTER_ID,
            sprot_cid: UNMAPPED_CLUSTER_ID,
            pfam_fam_id: 0,
            pfam_clan_id: 0,
            tax_id: 0,
            msa_depth_full: 0,
            aux_flags: 0,
            seq_len: 0,
            resolution_hundredths: 0,
            mean_plddt_x100: 0,
            shell_present_mask: 0,
            n_eff_tier_f16: [0; NUM_DEPTH_TIERS],
            shell_log1p_neff_f16: [0; NUM_DEPTH_TIERS * NUM_PHYLO_SHELLS],
            fold_id: 0,
            stratum: VepCorpusStratum::MsaOnly as u8,
            modality: StructureModality::None as u8,
            num_conformers: 0,
            num_distinct_tiers: 0,
            tier_dedup_map: [NO_TIER_SLOT; NUM_DEPTH_TIERS],
            homolog_count: 0,
            kingdom_breadth_mask: 0,
            coarse_tax: 0,
            msa_source: MsaSourceKind::None as u8,
            reserved: [0; 32],
        }
    }
}

/// Converts a finite `f32` to IEEE-754 binary16 (`u16` bits), clamping overflow to `±65504.0`
/// and mapping any non-finite input defensively to `+0.0` (`0x0000`) so shards never contain
/// NaN or Inf values (`INV-VEP-LEN-BOUNDS-1`).
#[inline]
#[must_use]
pub fn f32_to_f16_bits(val: f32) -> u16 {
    if !val.is_finite() {
        return 0;
    }
    let clamped = val.clamp(-65_504.0, 65_504.0);
    let bits = clamped.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF).cast_signed();
    let frac = bits & 0x007F_FFFF;

    if exp == 0 {
        return sign;
    }
    let half_exp = exp - 127 + 15;
    if half_exp >= 31 {
        // Max finite f16 (`0x7BFF` = 65504.0).
        return sign | 0x7BFF;
    }
    if half_exp <= 0 {
        if half_exp < -10 {
            return sign;
        }
        let mant = frac | 0x0080_0000;
        let shift = (14 - half_exp).cast_unsigned();
        let round_bit = 1u32 << (shift - 1);
        let sticky_mask = round_bit - 1;
        let shifted = mant >> shift;
        let rem = mant & ((1u32 << shift) - 1);
        let round_up = rem > round_bit || (rem == round_bit && (shifted & 1) == 1);
        let mut h_frac = shifted + u32::from(round_up);
        if (mant & sticky_mask) == 0 && rem == round_bit && (shifted & 1) == 0 {
            h_frac = shifted;
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "subnormal f16 mantissa after rounding is strictly <= 1024 (<= 0x0400)"
        )]
        {
            return sign | (h_frac as u16);
        }
    }

    // Normal binary16 with round-to-nearest-even.
    let round_bit = 0x0000_1000u32;
    let rem = frac & 0x0000_1FFF;
    let mut h_mant = frac >> 13;
    let mut h_exp = half_exp.cast_unsigned();
    if rem > round_bit || (rem == round_bit && (h_mant & 1) == 1) {
        h_mant += 1;
        if h_mant == 0x0400 {
            h_mant = 0;
            h_exp += 1;
            if h_exp >= 31 {
                return sign | 0x7BFF;
            }
        }
    }
    #[expect(
        clippy::cast_possible_truncation,
        reason = "h_exp <= 30 and h_mant <= 1023 strictly fit in 15 bits"
    )]
    {
        sign | ((h_exp as u16) << 10) | (h_mant as u16)
    }
}

/// Converts IEEE-754 binary16 (`u16` bits) to `f32` in pure safe Rust.
#[inline]
#[must_use]
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x001F);
    let frac = u32::from(bits & 0x03FF);

    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let mut m = frac;
        let mut e: i32 = -14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        #[expect(
            clippy::cast_sign_loss,
            reason = "subnormal f16 exponent e is in [-24, -15], so e + 127 is strictly in [103, 112]"
        )]
        let f_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f_exp | (m << 13));
    }
    if exp == 31 {
        let f_frac = if frac == 0 {
            0
        } else {
            (frac << 13) | 0x0040_0000
        };
        return f32::from_bits(sign | 0x7F80_0000 | f_frac);
    }
    let f_exp = (exp + 112) << 23;
    f32::from_bits(sign | f_exp | (frac << 13))
}

/// Returns `true` iff `bits` encodes a finite IEEE-754 binary16 value (not NaN or Inf).
#[inline]
#[must_use]
pub const fn f16_bits_is_finite(bits: u16) -> bool {
    (bits & 0x7C00) != 0x7C00
}

/// Quantizes a 20-AA probability distribution `probs` (non-negative, summing to `~1.0`) onto the
/// exact integer simplex `[u8; 20]` summing to exactly `255` via Hamilton largest-remainder
/// apportionment. Returns `[0u8; 20]` when `probs` has zero positive mass.
#[must_use]
pub fn quantize_simplex_20_u8(probs: &[f64; NUM_AA_CHANNELS]) -> [u8; NUM_AA_CHANNELS] {
    let mut sum = 0.0f64;
    for &p in probs {
        if p.is_finite() && p > 0.0 {
            sum += p;
        }
    }
    if sum <= 0.0 || !sum.is_finite() {
        return [0u8; NUM_AA_CHANNELS];
    }
    let scale = 255.0 / sum;
    let mut out = [0u8; NUM_AA_CHANNELS];
    let mut rem = [0.0f64; NUM_AA_CHANNELS];
    let mut total: u16 = 0;

    for i in 0..NUM_AA_CHANNELS {
        let p = if probs[i].is_finite() && probs[i] > 0.0 {
            probs[i]
        } else {
            0.0
        };
        let scaled = (p * scale).clamp(0.0, 255.0);
        let floor_val = scaled.floor();
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "floor_val is strictly clamped to [0.0, 255.0]"
        )]
        let q = floor_val as u8;
        out[i] = q;
        total += u16::from(q);
        rem[i] = scaled - floor_val;
    }

    let deficit = usize::from(255u16.saturating_sub(total));
    if deficit > 0 {
        let mut order: [usize; NUM_AA_CHANNELS] = core::array::from_fn(|i| i);
        order.sort_by(|&a, &b| rem[b].total_cmp(&rem[a]).then_with(|| a.cmp(&b)));
        for &idx in order.iter().take(deficit) {
            out[idx] = out[idx].saturating_add(1);
        }
    }
    out
}

/// Packs a CATH `C.A.T.H` superfamily tuple into a canonical non-zero `u64` key
/// (`(C << 48) | (A << 32) | (T << 16) | H`).
#[inline]
#[must_use]
pub const fn pack_cath_h_key(class: u16, arch: u16, topology: u16, homology: u16) -> u64 {
    ((class as u64) << 48) | ((arch as u64) << 32) | ((topology as u64) << 16) | (homology as u64)
}

/// Parses a `PFxxxxx` (or `PFxxxxx.yy`) Pfam family accession into its non-zero numeric ordinal.
#[inline]
#[must_use]
pub fn parse_pfam_fam_id(raw: &str) -> Option<u32> {
    let trimmed = raw.trim();
    let rest = trimmed
        .strip_prefix("PF")
        .or_else(|| trimmed.strip_prefix("pf"))?;
    let digits = rest.split('.').next()?;
    let id = digits.parse::<u32>().ok()?;
    (id > 0).then_some(id)
}

/// Parses a `CLxxxx` Pfam clan accession into its non-zero numeric ordinal.
#[inline]
#[must_use]
pub fn parse_pfam_clan_id(raw: &str) -> Option<u32> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let rest = trimmed
        .strip_prefix("CL")
        .or_else(|| trimmed.strip_prefix("cl"))?;
    let id = rest.parse::<u32>().ok()?;
    (id > 0).then_some(id)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_roundtrip_and_non_finite_clamping() {
        for &x in &[
            0.0f32, -0.0, 1.0, -1.0, 0.5, 0.0001, 12.345, -42.5, 65_504.0,
        ] {
            let bits = f32_to_f16_bits(x);
            assert!(f16_bits_is_finite(bits));
            let back = f16_bits_to_f32(bits);
            assert!(back.is_finite());
            let tol = (x.abs() * 2e-3).max(1e-4);
            assert!((back - x).abs() <= tol, "x={x} back={back}");
        }
        assert_eq!(f32_to_f16_bits(f32::NAN), 0);
        assert_eq!(f32_to_f16_bits(f32::INFINITY), 0);
        assert_eq!(f32_to_f16_bits(f32::NEG_INFINITY), 0);
        assert_eq!(f16_bits_to_f32(f32_to_f16_bits(100_000.0)), 65_504.0);
        assert_eq!(f16_bits_to_f32(f32_to_f16_bits(-100_000.0)), -65_504.0);
    }

    #[test]
    fn simplex_u8_always_sums_to_255() {
        let uniform = [1.0 / 20.0; 20];
        let q = quantize_simplex_20_u8(&uniform);
        assert_eq!(q.iter().map(|&v| u32::from(v)).sum::<u32>(), 255);

        let mut skewed = [0.0f64; 20];
        skewed[0] = 0.713;
        skewed[5] = 0.184;
        skewed[19] = 0.103;
        let q2 = quantize_simplex_20_u8(&skewed);
        assert_eq!(q2.iter().map(|&v| u32::from(v)).sum::<u32>(), 255);
        assert!(q2[0] > q2[5] && q2[5] > q2[19]);

        assert_eq!(quantize_simplex_20_u8(&[0.0; 20]), [0u8; 20]);
    }

    #[test]
    fn pfam_id_parsers() {
        assert_eq!(parse_pfam_fam_id("PF00001"), Some(1));
        assert_eq!(parse_pfam_fam_id("PF04947.18"), Some(4947));
        assert_eq!(parse_pfam_fam_id("invalid"), None);
        assert_eq!(parse_pfam_clan_id("CL0192"), Some(192));
        assert_eq!(parse_pfam_clan_id(""), None);
    }
}
