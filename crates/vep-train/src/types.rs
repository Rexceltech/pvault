//! Domain ADTs, Fixed-Layout 64B-Aligned `PVVSHD01`/`PVVSHD02` Wire Records, and IEEE-754 `f16` /
//! Simplex Quantization Helpers (`INV-VEP-PVVSHD01-LAYOUT-1`, `INV-VEP-PRIVILEGED-MASK-1`).

use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

/// 8-byte `PVVSHD01` binary shard magic.
pub const PVVSHD_MAGIC: [u8; 8] = *b"PVVSHD01";
/// Supported `PVVSHD01` binary wire format version.
pub const PVVSHD_VERSION: u32 = 1;
/// 8-byte `PVVSHD02` binary shard magic.
pub const PVVSHD02_MAGIC: [u8; 8] = *b"PVVSHD02";
/// Supported `PVVSHD02` binary wire format version.
pub const PVVSHD02_VERSION: u32 = 2;
/// 8-byte `PVVSHD03` binary shard magic.
pub const PVVSHD03_MAGIC: [u8; 8] = *b"PVVSHD03";
/// Supported `PVVSHD03` binary wire format version.
pub const PVVSHD03_VERSION: u32 = 3;
/// 8-byte `PVVSHD04` binary shard magic (`INV-V40-SHARD-V4-2`).
pub const PVVSHD_V4_MAGIC: [u8; 8] = *b"PVVSHD04";
/// Supported `PVVSHD04` binary wire format version.
pub const PVVSHD_V4_VERSION: u32 = 4;
/// Required 64-byte cache-line alignment for header and every CSR section.
pub const PVVSHD_SECTION_ALIGN: usize = 64;
/// Fixed header size in bytes (`1,024 B`, exact multiple of 64; shared across v1, v2, and v3).
pub const PVVSHD_HEADER_BYTES: usize = 1_024;
/// Fixed header size in bytes for `PVVSHD04` (`2,048 B = 32 × 64 B`).
pub const PVVSHD_V4_HEADER_BYTES: usize = 2_048;
/// Fixed per-record descriptor size in bytes for `PVVSHD01` (`192 B = 3 × 64 B`).
pub const PVVSHD_RECORD_BYTES: usize = 192;
/// Fixed per-record descriptor size in bytes for `PVVSHD02` / `PVVSHD03` (`256 B = 4 × 64 B`).
pub const PVVSHD02_RECORD_BYTES: usize = 256;
/// Fixed per-record descriptor size in bytes for `PVVSHD03` (`256 B`, reuses `RawVepRecordV2`).
pub const PVVSHD03_RECORD_BYTES: usize = PVVSHD02_RECORD_BYTES;
/// Fixed per-record descriptor size in bytes for `PVVSHD04` (`320 B = 5 × 64 B`).
pub const PVVSHD_V4_RECORD_BYTES: usize = 320;
/// Fixed section descriptor size in bytes (`24 B`).
pub const PVVSHD_SECTION_DESC_BYTES: usize = 24;
/// Total number of flat 64B-aligned CSR sections in a `PVVSHD01` shard.
pub const PVVSHD_NUM_SECTIONS: usize = 22;
/// Total number of flat 64B-aligned CSR sections in a `PVVSHD02` shard.
pub const PVVSHD02_NUM_SECTIONS: usize = 33;
/// Total number of flat 64B-aligned CSR sections in a `PVVSHD03` shard (`+2` WT-free GEMME sections).
pub const PVVSHD03_NUM_SECTIONS: usize = 35;
/// Total number of flat 64B-aligned CSR sections in a `PVVSHD04` shard (`#0..#43`, `+9` v4.0 sections).
pub const PVVSHD_V4_NUM_SECTIONS: usize = 44;
/// Maximum nearest `BioAssembly` 1 partner backbone residues (`<= 15.0 Å Cα`) retained per record in `PVVSHD02`.
pub const MAX_PARTNER_RESIDUES: usize = 256;
/// Number of affine Durbin indel HMM transition channels (`p_md`, `p_dd`, `p_mi`, `p_ii`).
pub const NUM_INDEL_HMM_CHANNELS: usize = 4;
/// Number of `PV3DCOF2` pocket geometry channels (`min_dist_norm`, `donor_density_norm`).
pub const NUM_COFACTOR_GEOM_CHANNELS: usize = 2;
/// Number of sequence-free 3D closure & H-bond channels (`ca_bridge_dist`, `ca_bridge_excess`, `cv`, `hb_don`, `hb_acc`).
pub const NUM_CLOSURE_3D_CHANNELS: usize = 5;
/// Number of `PVVSHD04` phylogenetic identity shells (`>90%`, `70-90%`, `50-70%`, `30-50%`, `<30%`).
pub const NUM_PHYLO_SHELLS_V4: usize = 5;
/// Number of `PVVSHD04` TKF91 indel persistence channels (`[del_persist, ins_persist, span_gap_open, span_ins_open]`).
pub const NUM_TKF91_INDEL_CHANNELS: usize = 4;
/// Number of `PVVSHD04` bounded GNM spectral dynamics channels (`[gnm_msf, gnm_fast_stiffness, gnm_mean_reff]`).
pub const NUM_GNM_DYNAMICS_CHANNELS: usize = 3;
/// Maximum diverse aligned homolog sequences stored per MSA protein in `PVVSHD04`.
pub const MAX_HOMOLOGS_V4: usize = 32;
/// Fixed byte size of [`pvault_core::epistasis::GaussDcaPairRecord`] (`408 B`).
pub const GAUSS_DCA_PAIR_RECORD_BYTES: usize = pvault_core::epistasis::GAUSS_DCA_PAIR_RECORD_BYTES;

/// Closed binary shard wire-format version selector (`PVVSHD01`, `PVVSHD02`, `PVVSHD03`, `PVVSHD04`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VepShardFormatVersion {
    /// Legacy `PVVSHD01` (`version = 1`, `22` sections, `192 B` record).
    #[default]
    V1 = 1,
    /// Multimodal `PVVSHD02` (`version = 2`, `33` sections, `256 B` record).
    V2 = 2,
    /// Multimodal `PVVSHD03` (`version = 3`, `35` sections, `256 B` record, `+2` WT-free GEMME `f16` sections).
    V3 = 3,
    /// `EvoTowerV4` / `PVVSHD04` (`version = 4`, `2048 B` header, `44` sections, `320 B` record).
    V4 = 4,
}

const _: () = assert!(core::mem::size_of::<VepShardFormatVersion>() == 1);
const _: () = assert!(core::mem::size_of::<Option<VepShardFormatVersion>>() == 1);

impl VepShardFormatVersion {
    #[inline]
    #[must_use]
    pub const fn magic(self) -> [u8; 8] {
        match self {
            Self::V1 => PVVSHD_MAGIC,
            Self::V2 => PVVSHD02_MAGIC,
            Self::V3 => PVVSHD03_MAGIC,
            Self::V4 => PVVSHD_V4_MAGIC,
        }
    }

    #[inline]
    #[must_use]
    pub const fn magic_str(self) -> &'static str {
        match self {
            Self::V1 => "PVVSHD01",
            Self::V2 => "PVVSHD02",
            Self::V3 => "PVVSHD03",
            Self::V4 => "PVVSHD04",
        }
    }

    #[inline]
    #[must_use]
    pub const fn version_u32(self) -> u32 {
        match self {
            Self::V1 => PVVSHD_VERSION,
            Self::V2 => PVVSHD02_VERSION,
            Self::V3 => PVVSHD03_VERSION,
            Self::V4 => PVVSHD_V4_VERSION,
        }
    }

    #[inline]
    #[must_use]
    pub const fn header_bytes(self) -> usize {
        match self {
            Self::V1 | Self::V2 | Self::V3 => PVVSHD_HEADER_BYTES,
            Self::V4 => PVVSHD_V4_HEADER_BYTES,
        }
    }

    #[inline]
    #[must_use]
    pub const fn num_sections(self) -> usize {
        match self {
            Self::V1 => PVVSHD_NUM_SECTIONS,
            Self::V2 => PVVSHD02_NUM_SECTIONS,
            Self::V3 => PVVSHD03_NUM_SECTIONS,
            Self::V4 => PVVSHD_V4_NUM_SECTIONS,
        }
    }

    #[inline]
    #[must_use]
    pub const fn record_bytes(self) -> usize {
        match self {
            Self::V1 => PVVSHD_RECORD_BYTES,
            Self::V2 => PVVSHD02_RECORD_BYTES,
            Self::V3 => PVVSHD03_RECORD_BYTES,
            Self::V4 => PVVSHD_V4_RECORD_BYTES,
        }
    }

    /// Returns `true` for formats carrying the 11 `PVVSHD02` multimodal sections (`V2`, `V3`, `V4`).
    #[inline]
    #[must_use]
    pub const fn has_v2_tracks(self) -> bool {
        matches!(self, Self::V2 | Self::V3 | Self::V4)
    }

    /// Returns `true` for formats carrying the 2 `PVVSHD03` WT-free LOO GEMME `f16` sections (`V3`, `V4`).
    #[inline]
    #[must_use]
    pub const fn has_v3_gemme_wtfree(self) -> bool {
        matches!(self, Self::V3 | Self::V4)
    }

    /// Returns `true` for `PVVSHD04` (`V4`) carrying sections `#35..#43`, 5 shells, and 32 homologs.
    #[inline]
    #[must_use]
    pub const fn has_v4_tracks(self) -> bool {
        matches!(self, Self::V4)
    }

    #[inline]
    #[must_use]
    pub fn from_magic(magic: &[u8]) -> Option<Self> {
        if magic == PVVSHD_MAGIC {
            Some(Self::V1)
        } else if magic == PVVSHD02_MAGIC {
            Some(Self::V2)
        } else if magic == PVVSHD03_MAGIC {
            Some(Self::V3)
        } else if magic == PVVSHD_V4_MAGIC {
            Some(Self::V4)
        } else {
            None
        }
    }
}

/// Minimum admitted anchor protein sequence length (`INV-VEP-LEN-BOUNDS-1`).
pub const MIN_VEP_SEQ_LEN: u16 = 32;
/// Maximum admitted anchor protein sequence length (`INV-VEP-LEN-BOUNDS-1`).
pub const MAX_VEP_SEQ_LEN: u16 = 2_048;
/// Maximum total experimental conformers stored per `pdb100` cluster (`1` anchor + `<= 3` extra).
pub const MAX_CONFORMERS: usize = 4;
/// Maximum diverse aligned homolog sequences stored per MSA protein (`INV-VEP-GRAPH-EDGES-1`).
pub const MAX_HOMOLOGS: usize = 8;
/// Maximum outgoing APC-MI coevolution partners retained per residue per tier and maximum
/// highest-entropy polymorphic columns evaluated (`M_max = 384`, single source of truth).
pub use pvault_query::dms_scoring::vep_features::{
    VEP_APC_MI_MAX_ACTIVE_COLS as APC_MI_MAX_ACTIVE_COLS, VEP_TOP_K_APCMI as TOP_K_APCMI,
};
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
    /// Record carries `>= 1` `BioAssembly` 1 partner backbone residue (`partner_coord_n_ca_c_o_f32` / `partner_meta_u32`, `PVVSHD02`).
    pub const HAS_PARTNER_3D: u32 = 1 << 17;
    /// Record carries `>= 1` AA-agnostic vetted `PV3DCOF2` pocket residue (`cofactor_class_mask_u16` / `cofactor_geom_f16`, `PVVSHD02`).
    pub const HAS_COFACTOR_3D: u32 = 1 << 18;
    /// Record carries non-anchor continuous clade-jump & depth tracks (`evo_clade_jump_u8` / `evo_clade_depth_u8`, `PVVSHD02`).
    pub const HAS_CLADE_JUMP: u32 = 1 << 19;
    /// Record carries `>= 1` valid Full-tier affine Durbin indel HMM column (`indel_hmm_trans_f16` / `indel_hmm_valid_u8` / `indel_ins_aa_u8`, `PVVSHD02`).
    pub const HAS_INDEL_HMM: u32 = 1 << 20;
    /// Record carries non-zero strictly WT-free LOO GEMME tracks (`evo_gemme_epi_f16` / `evo_gemme_ind_f16`, `PVVSHD03`).
    pub const HAS_GEMME_WTFREE: u32 = 1 << 21;
    /// Record carries non-zero Multi-$\beta$ Boltzmann-LOO tracks (`#35..#36`, `PVVSHD04`).
    pub const HAS_BOLTZ_LOO: u32 = 1 << 22;
    /// Record carries flank-spanning TKF91 indel persistence tracks (`#37`, `PVVSHD04`).
    pub const HAS_TKF91_INDEL: u32 = 1 << 23;
    /// Record carries solved homolog-only `GaussDCA(λ=0.8)` direct-contact CSR (`#38..#40`, optional `#41`, `PVVSHD04`).
    pub const HAS_GAUSS_DCA: u32 = 1 << 24;
    /// Record carries bounded pure-Rust GNM spectral dynamics (`#42`, `n_c <= 384`, `PVVSHD04`).
    pub const HAS_GNM_DYNAMICS: u32 = 1 << 25;
    /// Record carries pure-physics side-chain `ΔΔG` (`#43`, `MJ+solv+steric+bb`, `PVVSHD04`).
    pub const HAS_PHYS_DDG: u32 = 1 << 26;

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

pub use pvault_core::biophysics::pvvep::{
    CofactorPocketBits, f16_bits_is_finite, f16_bits_to_f32, f32_to_f16_bits, pack_dssp_3di_u8,
    quantize_simplex_20_u8, unpack_dssp_3di_u8,
};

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

/// 1,024-byte `#[repr(C)]` 64B-aligned `PVVSHD02` shard file header (`33` sections).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct RawVepShardHeaderV2 {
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
    pub sections: [RawVepSectionDesc; PVVSHD02_NUM_SECTIONS],
    pub reserved_tail: [u8; 104],
}

const _: () = assert!(core::mem::size_of::<RawVepShardHeaderV2>() == PVVSHD_HEADER_BYTES);
const _: () = assert!(core::mem::align_of::<RawVepShardHeaderV2>() == 8);
const _: () = assert!(core::mem::offset_of!(RawVepShardHeaderV2, header_crc32c) == 124);
const _: () = assert!(core::mem::offset_of!(RawVepShardHeaderV2, sections) == 128);
const _: () = assert!(core::mem::offset_of!(RawVepShardHeaderV2, reserved_tail) == 920);

impl RawVepShardHeaderV2 {
    /// Computes the Castagnoli CRC-32C over the 1,024-byte header with `header_crc32c` zeroed.
    #[must_use]
    pub fn compute_header_crc32c(&self) -> u32 {
        let mut copy = *self;
        copy.header_crc32c = 0;
        crc32c::crc32c(bytemuck::bytes_of(&copy))
    }
}

/// 1,024-byte `#[repr(C)]` 64B-aligned `PVVSHD03` shard file header (`35` sections).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct RawVepShardHeaderV3 {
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
    pub sections: [RawVepSectionDesc; PVVSHD03_NUM_SECTIONS],
    pub reserved_tail: [u8; 56],
}

const _: () = assert!(core::mem::size_of::<RawVepShardHeaderV3>() == PVVSHD_HEADER_BYTES);
const _: () = assert!(core::mem::align_of::<RawVepShardHeaderV3>() == 8);
const _: () = assert!(core::mem::offset_of!(RawVepShardHeaderV3, header_crc32c) == 124);
const _: () = assert!(core::mem::offset_of!(RawVepShardHeaderV3, sections) == 128);
const _: () = assert!(core::mem::offset_of!(RawVepShardHeaderV3, reserved_tail) == 968);

impl RawVepShardHeaderV3 {
    /// Computes the Castagnoli CRC-32C over the 1,024-byte header with `header_crc32c` zeroed.
    #[must_use]
    pub fn compute_header_crc32c(&self) -> u32 {
        let mut copy = *self;
        copy.header_crc32c = 0;
        crc32c::crc32c(bytemuck::bytes_of(&copy))
    }
}

/// 2,048-byte (`32 × 64 B`) `#[repr(C)]` 64B-aligned `PVVSHD04` shard file header (`44` sections,
/// `#0..#43`; `INV-V40-SHARD-V4-2`).
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct RawVepShardHeaderV4 {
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
    /// SHA-256 digest of all aligned payload bytes `[2048..EOF]` (non-self-referential).
    pub payload_sha256: [u8; 32],
    pub reserved_prefix: [u8; 28],
    /// Castagnoli CRC-32C over the 2,048-byte header with `header_crc32c` zeroed.
    pub header_crc32c: u32,
    pub sections: [RawVepSectionDesc; PVVSHD_V4_NUM_SECTIONS],
    pub reserved_tail: [u8; 864],
}

const _: () = assert!(core::mem::size_of::<RawVepShardHeaderV4>() == PVVSHD_V4_HEADER_BYTES);
const _: () = assert!(PVVSHD_V4_HEADER_BYTES.is_multiple_of(PVVSHD_SECTION_ALIGN));
const _: () = assert!(core::mem::align_of::<RawVepShardHeaderV4>() == 8);
const _: () = assert!(core::mem::offset_of!(RawVepShardHeaderV4, header_crc32c) == 124);
const _: () = assert!(core::mem::offset_of!(RawVepShardHeaderV4, sections) == 128);
const _: () = assert!(core::mem::offset_of!(RawVepShardHeaderV4, reserved_tail) == 1_184);

impl RawVepShardHeaderV4 {
    /// Computes the Castagnoli CRC-32C over the 2,048-byte header with `header_crc32c` zeroed.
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

/// 256-byte (`4 × 64 B`) `#[repr(C)]` per-protein record header stored in Section 0 (`records`)
/// of `PVVSHD02` shards.
///
/// The first 192 bytes (`base`) are bit-for-bit identical in field layout to [`RawVepRecord`].
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct RawVepRecordV2 {
    /// Exact 192-byte `PVVSHD01` prefix (`bytes 0..192`).
    pub base: RawVepRecord,
    /// Starting partner-residue index into sections `#27` (`[P, 12]`) and `#28` (`[P]`), or `NO_OFFSET` (`bytes 192..200`).
    pub partner_offset: u64,
    /// Starting tier-residue index into sections `#22` (`[dt * L, 20]`) and `#23` (`[dt * L, 20]`), or `NO_OFFSET` (`bytes 200..208`).
    pub evo_tier_res_offset: u64,
    /// Number of retained nearest `BioAssembly` 1 partner backbone residues (`0..=256`, `bytes 208..210`).
    pub partner_count: u16,
    /// Explicit zeroed 64B-alignment tail (`bytes 210..256`).
    pub reserved_v2: [u8; 46],
}

const _: () = assert!(core::mem::size_of::<RawVepRecordV2>() == PVVSHD02_RECORD_BYTES);
const _: () = assert!(PVVSHD02_RECORD_BYTES.is_multiple_of(PVVSHD_SECTION_ALIGN));
const _: () = assert!(core::mem::align_of::<RawVepRecordV2>() == 8);
const _: () = assert!(core::mem::offset_of!(RawVepRecordV2, base) == 0);
const _: () = assert!(core::mem::offset_of!(RawVepRecordV2, partner_offset) == 192);
const _: () = assert!(core::mem::offset_of!(RawVepRecordV2, evo_tier_res_offset) == 200);
const _: () = assert!(core::mem::offset_of!(RawVepRecordV2, partner_count) == 208);
const _: () = assert!(core::mem::offset_of!(RawVepRecordV2, reserved_v2) == 210);

impl Default for RawVepRecordV2 {
    fn default() -> Self {
        Self {
            base: RawVepRecord::default(),
            partner_offset: NO_OFFSET,
            evo_tier_res_offset: NO_OFFSET,
            partner_count: 0,
            reserved_v2: [0; 46],
        }
    }
}

impl From<RawVepRecord> for RawVepRecordV2 {
    #[inline]
    fn from(base: RawVepRecord) -> Self {
        Self {
            base,
            ..Self::default()
        }
    }
}

/// 320-byte (`5 × 64 B`) `#[repr(C)]` per-protein record header stored in Section 0 (`records`)
/// of `PVVSHD04` shards (`INV-V40-SHARD-V4-2`).
///
/// Bytes `[0..210)` match [`RawVepRecordV2`] prefix exactly.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct RawVepRecordV4 {
    /// Exact 192-byte `PVVSHD01` prefix (`bytes 0..192`).
    pub base: RawVepRecord,
    /// Starting partner-residue index into sections `#27..#28`, or `NO_OFFSET` (`bytes 192..200`).
    pub partner_offset: u64,
    /// Starting tier-residue index into sections `#22`, `#23`, `#33..#37`, or `NO_OFFSET` (`bytes 200..208`).
    pub evo_tier_res_offset: u64,
    /// Number of retained nearest `BioAssembly` 1 partner backbone residues (`0..=256`, `bytes 208..210`).
    pub partner_count: u16,
    /// Per-`(distinct_tier, shell)` `log1p(shell_neff)` in `f16` bits (`3 × 5 = 15`, `bytes 210..240`).
    pub shell_log1p_neff_v4_f16: [u16; NUM_DEPTH_TIERS * NUM_PHYLO_SHELLS_V4],
    /// Starting CSR row offset index into `#38` (`dt * (L + 1)` entries), or `NO_OFFSET` (`bytes 240..248`).
    pub gauss_dca_row_offset: u64,
    /// Starting pair index into `#41` (`[P_dca * 408 B]`), or `NO_OFFSET` (`bytes 248..256`).
    pub gauss_dca_j_offset: u64,
    /// Count of canonical undirected reciprocal `GaussDcaPairRecord`s for `Full` tier (`bytes 256..260`).
    pub gauss_dca_j_count: u32,
    /// Explicit zeroed 64B-alignment tail (`bytes 260..320`).
    pub reserved_v4: [u8; 60],
}

const _: () = assert!(core::mem::size_of::<RawVepRecordV4>() == PVVSHD_V4_RECORD_BYTES);
const _: () = assert!(PVVSHD_V4_RECORD_BYTES.is_multiple_of(PVVSHD_SECTION_ALIGN));
const _: () = assert!(core::mem::align_of::<RawVepRecordV4>() == 8);
const _: () = assert!(core::mem::offset_of!(RawVepRecordV4, base) == 0);
const _: () = assert!(core::mem::offset_of!(RawVepRecordV4, partner_offset) == 192);
const _: () = assert!(core::mem::offset_of!(RawVepRecordV4, evo_tier_res_offset) == 200);
const _: () = assert!(core::mem::offset_of!(RawVepRecordV4, partner_count) == 208);
const _: () = assert!(core::mem::offset_of!(RawVepRecordV4, shell_log1p_neff_v4_f16) == 210);
const _: () = assert!(core::mem::offset_of!(RawVepRecordV4, gauss_dca_row_offset) == 240);
const _: () = assert!(core::mem::offset_of!(RawVepRecordV4, gauss_dca_j_offset) == 248);
const _: () = assert!(core::mem::offset_of!(RawVepRecordV4, gauss_dca_j_count) == 256);
const _: () = assert!(core::mem::offset_of!(RawVepRecordV4, reserved_v4) == 260);

impl Default for RawVepRecordV4 {
    fn default() -> Self {
        Self {
            base: RawVepRecord::default(),
            partner_offset: NO_OFFSET,
            evo_tier_res_offset: NO_OFFSET,
            partner_count: 0,
            shell_log1p_neff_v4_f16: [0u16; NUM_DEPTH_TIERS * NUM_PHYLO_SHELLS_V4],
            gauss_dca_row_offset: NO_OFFSET,
            gauss_dca_j_offset: NO_OFFSET,
            gauss_dca_j_count: 0,
            reserved_v4: [0u8; 60],
        }
    }
}

impl From<RawVepRecord> for RawVepRecordV4 {
    #[inline]
    fn from(base: RawVepRecord) -> Self {
        Self {
            base,
            ..Self::default()
        }
    }
}

impl From<RawVepRecordV2> for RawVepRecordV4 {
    #[inline]
    fn from(v2: RawVepRecordV2) -> Self {
        Self {
            base: v2.base,
            partner_offset: v2.partner_offset,
            evo_tier_res_offset: v2.evo_tier_res_offset,
            partner_count: v2.partner_count,
            ..Self::default()
        }
    }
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

    #[test]
    fn raw_vep_record_v2_exact_wire_byte_offsets() {
        use core::mem::{offset_of, size_of};
        assert_eq!(size_of::<RawVepShardHeader>(), 1_024);
        assert_eq!(size_of::<RawVepShardHeaderV2>(), 1_024);
        assert_eq!(size_of::<RawVepShardHeaderV3>(), 1_024);
        assert_eq!(offset_of!(RawVepShardHeaderV3, sections), 128);
        assert_eq!(offset_of!(RawVepShardHeaderV3, reserved_tail), 968);
        assert_eq!(size_of::<RawVepRecord>(), 192);
        assert_eq!(size_of::<RawVepRecordV2>(), 256);

        // Verify exact prefix offsets (0..192) on RawVepRecord.
        assert_eq!(offset_of!(RawVepRecord, res_offset), 0);
        assert_eq!(offset_of!(RawVepRecord, coord_offset), 8);
        assert_eq!(offset_of!(RawVepRecord, sec_conf_offset), 16);
        assert_eq!(offset_of!(RawVepRecord, msa_res_offset), 24);
        assert_eq!(offset_of!(RawVepRecord, shell_block_offset), 32);
        assert_eq!(offset_of!(RawVepRecord, tier_scalar_offset), 40);
        assert_eq!(offset_of!(RawVepRecord, homolog_offset), 48);
        assert_eq!(offset_of!(RawVepRecord, apc_row_offset), 56);
        assert_eq!(offset_of!(RawVepRecord, pvtopo_offset), 64);
        assert_eq!(offset_of!(RawVepRecord, seq_hash64), 72);
        assert_eq!(offset_of!(RawVepRecord, cath_h_key), 80);
        assert_eq!(offset_of!(RawVepRecord, u30_cid), 88);
        assert_eq!(offset_of!(RawVepRecord, sprot_cid), 92);
        assert_eq!(offset_of!(RawVepRecord, pfam_fam_id), 96);
        assert_eq!(offset_of!(RawVepRecord, pfam_clan_id), 100);
        assert_eq!(offset_of!(RawVepRecord, tax_id), 104);
        assert_eq!(offset_of!(RawVepRecord, msa_depth_full), 108);
        assert_eq!(offset_of!(RawVepRecord, aux_flags), 112);
        assert_eq!(offset_of!(RawVepRecord, seq_len), 116);
        assert_eq!(offset_of!(RawVepRecord, resolution_hundredths), 118);
        assert_eq!(offset_of!(RawVepRecord, mean_plddt_x100), 120);
        assert_eq!(offset_of!(RawVepRecord, shell_present_mask), 122);
        assert_eq!(offset_of!(RawVepRecord, n_eff_tier_f16), 124);
        assert_eq!(offset_of!(RawVepRecord, shell_log1p_neff_f16), 130);
        assert_eq!(offset_of!(RawVepRecord, fold_id), 148);
        assert_eq!(offset_of!(RawVepRecord, stratum), 149);
        assert_eq!(offset_of!(RawVepRecord, modality), 150);
        assert_eq!(offset_of!(RawVepRecord, num_conformers), 151);
        assert_eq!(offset_of!(RawVepRecord, num_distinct_tiers), 152);
        assert_eq!(offset_of!(RawVepRecord, tier_dedup_map), 153);
        assert_eq!(offset_of!(RawVepRecord, homolog_count), 156);
        assert_eq!(offset_of!(RawVepRecord, kingdom_breadth_mask), 157);
        assert_eq!(offset_of!(RawVepRecord, coarse_tax), 158);
        assert_eq!(offset_of!(RawVepRecord, msa_source), 159);
        assert_eq!(offset_of!(RawVepRecord, reserved), 160);

        // Verify exact V2 extension offsets (192..256).
        assert_eq!(offset_of!(RawVepRecordV2, base), 0);
        assert_eq!(offset_of!(RawVepRecordV2, partner_offset), 192);
        assert_eq!(offset_of!(RawVepRecordV2, evo_tier_res_offset), 200);
        assert_eq!(offset_of!(RawVepRecordV2, partner_count), 208);
        assert_eq!(offset_of!(RawVepRecordV2, reserved_v2), 210);

        // Verify exact PVVSHD04 header (2048 B) and RawVepRecordV4 (320 B) offsets.
        assert_eq!(size_of::<RawVepShardHeaderV4>(), 2_048);
        assert_eq!(offset_of!(RawVepShardHeaderV4, header_crc32c), 124);
        assert_eq!(offset_of!(RawVepShardHeaderV4, sections), 128);
        assert_eq!(offset_of!(RawVepShardHeaderV4, reserved_tail), 1_184);
        assert_eq!(size_of::<RawVepRecordV4>(), 320);
        assert_eq!(offset_of!(RawVepRecordV4, base), 0);
        assert_eq!(offset_of!(RawVepRecordV4, partner_offset), 192);
        assert_eq!(offset_of!(RawVepRecordV4, evo_tier_res_offset), 200);
        assert_eq!(offset_of!(RawVepRecordV4, partner_count), 208);
        assert_eq!(offset_of!(RawVepRecordV4, shell_log1p_neff_v4_f16), 210);
        assert_eq!(offset_of!(RawVepRecordV4, gauss_dca_row_offset), 240);
        assert_eq!(offset_of!(RawVepRecordV4, gauss_dca_j_offset), 248);
        assert_eq!(offset_of!(RawVepRecordV4, gauss_dca_j_count), 256);
        assert_eq!(offset_of!(RawVepRecordV4, reserved_v4), 260);
    }

    #[test]
    fn cofactor_pocket_bits_is_aa_agnostic_and_excludes_coord_valence_verified() {
        use pvault_core::types::{
            CofactorCode, LIGAND_FLAG_COORD_VALENCE_VERIFIED, LIGAND_FLAG_COVALENT_LINK,
            LIGAND_FLAG_HAS_BACKBONE_DONOR, LIGAND_FLAG_INTERCHAIN_BRIDGE, RawLigandChemistryDesc,
        };
        let zn = CofactorCode::from_ascii_trimmed("ZN").expect("ZN");
        // Interchain crystal-packing metal with LIGAND_FLAG_COORD_VALENCE_VERIFIED set MUST still
        // be rejected by AA-agnostic encoder gate (never reads is_coord_valence_verified/cys/his).
        let bridged_zn = RawLigandChemistryDesc {
            donor_atom_count: 3,
            cys_donors: 2,
            his_asp_glu_donors: 1,
            min_dist_tenth_a: 22,
            flags: LIGAND_FLAG_COORD_VALENCE_VERIFIED | LIGAND_FLAG_INTERCHAIN_BRIDGE,
            reserved: 0,
        };
        assert!(!CofactorPocketBits::is_vetted_aa_agnostic_entry(
            zn, bridged_zn
        ));

        // 1-donor metal rejected even if COORD_VALENCE_VERIFIED were set.
        let one_donor_zn = RawLigandChemistryDesc {
            donor_atom_count: 1,
            cys_donors: 1,
            his_asp_glu_donors: 0,
            min_dist_tenth_a: 23,
            flags: LIGAND_FLAG_COORD_VALENCE_VERIFIED,
            reserved: 0,
        };
        assert!(!CofactorPocketBits::is_vetted_aa_agnostic_entry(
            zn,
            one_donor_zn
        ));

        // 2-donor non-bridged metal admitted identically with or without cys/his/COORD_VALENCE_VERIFIED.
        let clean_zn_a = RawLigandChemistryDesc {
            donor_atom_count: 2,
            cys_donors: 0,
            his_asp_glu_donors: 0,
            min_dist_tenth_a: 21,
            flags: LIGAND_FLAG_HAS_BACKBONE_DONOR,
            reserved: 0,
        };
        let clean_zn_b = RawLigandChemistryDesc {
            donor_atom_count: 2,
            cys_donors: 2,
            his_asp_glu_donors: 2,
            min_dist_tenth_a: 21,
            flags: LIGAND_FLAG_HAS_BACKBONE_DONOR | LIGAND_FLAG_COORD_VALENCE_VERIFIED,
            reserved: 0,
        };
        assert!(CofactorPocketBits::is_vetted_aa_agnostic_entry(
            zn, clean_zn_a
        ));
        assert!(CofactorPocketBits::is_vetted_aa_agnostic_entry(
            zn, clean_zn_b
        ));
        let bits_a = CofactorPocketBits::from_vetted_entry(zn, clean_zn_a).bits();
        let bits_b = CofactorPocketBits::from_vetted_entry(zn, clean_zn_b).bits();
        assert_eq!(bits_a, bits_b);
        assert_eq!(bits_a & !CofactorPocketBits::KNOWN_MASK, 0);
        assert_ne!(bits_a & CofactorPocketBits::PROSTHETIC_METAL_OR_REDOX, 0);
        assert_ne!(bits_a & CofactorPocketBits::HAS_BACKBONE_DONOR, 0);

        // Crystal salt SO4 rejected.
        let so4 = CofactorCode::from_ascii_trimmed("SO4").expect("SO4");
        assert!(!CofactorPocketBits::is_vetted_aa_agnostic_entry(
            so4, clean_zn_a
        ));

        // Covalent heme sets PROSTHETIC_METAL_OR_REDOX | PORPHYRIN_HEME | COVALENT_LINK.
        let hec = CofactorCode::from_ascii_trimmed("HEC").expect("HEC");
        let cov_hec = RawLigandChemistryDesc {
            donor_atom_count: 5,
            cys_donors: 2,
            his_asp_glu_donors: 1,
            min_dist_tenth_a: 18,
            flags: LIGAND_FLAG_COVALENT_LINK,
            reserved: 0,
        };
        assert!(CofactorPocketBits::is_vetted_aa_agnostic_entry(
            hec, cov_hec
        ));
        let hbits = CofactorPocketBits::from_vetted_entry(hec, cov_hec).bits();
        assert_ne!(hbits & CofactorPocketBits::PROSTHETIC_METAL_OR_REDOX, 0);
        assert_ne!(hbits & CofactorPocketBits::PORPHYRIN_HEME, 0);
        assert_ne!(hbits & CofactorPocketBits::COVALENT_LINK, 0);
    }
}
