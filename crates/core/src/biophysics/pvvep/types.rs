//! Domain ADTs, Wire Constants, Error Taxonomy, and Canonical IEEE-754 `f16` / Simplex Helpers
//! (`pvault_core::biophysics::pvvep::types`, `INV-VEP-RUST-WIRE-1`).

use crate::types::{CofactorClass, CofactorCode, RawLigandChemistryDesc};
use core::fmt;
use serde::{Deserialize, Serialize};

/// 8-byte `PVVEP01` magic header (`b"PVVEP01\x00"`).
pub const PVVEP_MAGIC: [u8; 8] = *b"PVVEP01\0";
/// Supported `PVVEP01` wire format version (`1`).
pub const PVVEP_VERSION: u32 = 1;
/// Mandatory cache-line alignment in bytes for header, members, and every tensor slab (`64 B`).
pub const PVVEP_ALIGN: usize = 64;
/// Exact fixed wire header size in bytes (`256 B`).
pub const PVVEP_HEADER_BYTES: usize = 256;
/// Maximum supported ensemble members (`5` folds).
pub const PVVEP_MAX_MEMBERS: usize = 5;
/// Default `LayerNorm` epsilon (`1e-5`).
pub const PVVEP_DEFAULT_LN_EPS: f32 = 1.0e-5;
/// Canonical ensemble combination mode tag (`0` = `MEAN_POTTS_PARAMETERS`).
pub const PVVEP_ENSEMBLE_MEAN_POTTS: u32 = 0;

/// Strict upper bounds guarding against malformed header memory-amplification bombs.
pub const PVVEP_MAX_DIM: usize = 4_096;
pub const PVVEP_MAX_LAYERS: usize = 64;
pub const PVVEP_MAX_K_NEIGHBORS: usize = 128;
pub const PVVEP_MAX_NUM_RBF: usize = 128;
pub const PVVEP_MAX_MAX_REL_POS: usize = 256;

/// Fail-closed maximum single-pass sequence length (`INV-VEP-RUST-SEQ-BOUNDS-1`).
pub const MAX_VEP_SEQ_LEN: usize = 2_048;

/// Canonical amino-acid channel count (`A..=Y`).
pub const NUM_AA_CHANNELS: usize = 20;
/// Number of phylogenetic sequence-identity shells (`Close > 70%`, `Mid 40-70%`, `Deep < 40%`).
pub const NUM_PHYLO_SHELLS: usize = 3;
/// Number of per-tier MSA scalar channels (`t_jet`, `branch_rate`, `gap_frac`, `ins_rate`).
pub const NUM_TIER_SCALAR_CHANNELS: usize = 4;
/// Canonical unknown / gap amino-acid token (`20`).
pub const UNKNOWN_OR_GAP_AA_U8: u8 = 20;
/// Unmodeled / invalid 5-bit `State3Di-v2` sentinel code packed into `dssp_3di_u8`.
pub const STATE3DI_UNMODELED_CODE: u8 = 21;

/// Default graph and geometry constants matching `pvault/scripts/vep_train/constants.py`.
pub const VEP_DEFAULT_K_NEIGHBORS: usize = 32;
pub const VEP_DUAL_3D_NEIGHBORS: usize = 24;
pub const VEP_DUAL_APCMI_NEIGHBORS: usize = 8;
pub const VEP_MSA_LOCAL_NEIGHBORS: usize = 12;
pub const VEP_MSA_APCMI_NEIGHBORS: usize = 20;
pub const VEP_DEFAULT_NUM_RBF: usize = 16;
pub const VEP_DEFAULT_MAX_REL_POS: usize = 32;
pub const VEP_RBF_D_MIN: f32 = 2.0;
pub const VEP_RBF_D_MAX: f32 = 22.0;
pub const VEP_NUM_PAIR_ATOMS: usize = 25;
pub const VEP_SE3_EDGE_DIM: usize = 15;
pub const VEP_EDGE_SCALAR_DIM: usize = 4;

/// Strict zero-WT-leakage encoder channel layout: `117` base + `9` backbone torsions = `126`.
pub const VEP_BASE_NODE_DIM: usize = 117;
pub const VEP_TORSION_DIM: usize = 9;
pub const VEP_NODE_IN_DIM: usize = VEP_BASE_NODE_DIM + VEP_TORSION_DIM;
pub const VEP_NUM_INDEL_CHANNELS: usize = 2;

/// Exact edge input width for `(num_rbf, max_rel_pos)` matching `constants.py::compute_vep_edge_in_dim`.
#[inline]
#[must_use]
pub const fn compute_vep_edge_in_dim(num_rbf: usize, max_rel_pos: usize) -> usize {
    VEP_NUM_PAIR_ATOMS * num_rbf + VEP_SE3_EDGE_DIM + (2 * max_rel_pos + 1) + VEP_EDGE_SCALAR_DIM
}

// ---------------------------------------------------------------------------
// Stage 2 `PVVEP02` Independent Dual-Tower Wire & Architecture Constants
// ---------------------------------------------------------------------------

/// 8-byte `PVVEP02` magic header (`b"PVVEP02\x00"`).
pub const PVVEP02_MAGIC: [u8; 8] = *b"PVVEP02\0";
/// Supported `PVVEP02` wire format version (`2`).
pub const PVVEP02_VERSION: u32 = 2;
/// Mandatory cache-line alignment in bytes for `PVVEP02` header, members, and tensor slabs (`64 B`).
pub const PVVEP02_ALIGN: usize = 64;
/// Exact fixed `PVVEP02` wire header size in bytes (`512 B`).
pub const PVVEP02_HEADER_BYTES: usize = 512;
/// Exact reserved tail bytes at `[312..512)` in `RawPvvep02Header` (`200 B`).
pub const PVVEP02_HEADER_RESERVED_BYTES: usize = 200;
/// Maximum supported ensemble members per tower in `PVVEP02` (`5` folds).
pub const PVVEP02_MAX_MEMBERS: usize = 5;

/// `PVVEP02` header flag bit 0: file contains `Struct3dTowerV2` members (`num_members_3d > 0`).
pub const PVVEP02_FLAG_HAS_STRUCT3D: u32 = 1 << 0;
/// `PVVEP02` header flag bit 1: file contains `EvoTowerV2` members (`num_members_evo > 0`).
pub const PVVEP02_FLAG_HAS_EVO: u32 = 1 << 1;
/// `PVVEP02` header flag bit 2: `EvoTowerV2` includes depth- & `t_jet`-gated 3-shell PSSM skip.
pub const PVVEP02_FLAG_EVO_USE_PSSM_SKIP: u32 = 1 << 2;
/// `PVVEP02` header flag bit 3: `EvoTowerV2` includes signed depth- & `t_jet`-gated clade skip.
pub const PVVEP02_FLAG_EVO_USE_CLADE_SKIP: u32 = 1 << 3;
/// `PVVEP02` header flag bit 4: `EvoTowerV2.1` includes depth-adaptive `20x20` BLOSUM62 PSSM skip kernel.
pub const PVVEP02_FLAG_EVO_USE_PSSM_BLOSUM: u32 = 1 << 4;
/// `PVVEP02` header flag bit 5: `EvoTowerV2.1` applies active-tier `N_eff` James–Stein shrinkage to `J_ij`.
pub const PVVEP02_FLAG_EVO_USE_JS_SHRINK: u32 = 1 << 5;
/// `PVVEP02` header flag bit 6: `EvoTowerV3` uses 159-dim input with WT-free LOO GEMME (`E_epi + E_ind`) + `gemme_skip`.
pub const PVVEP02_FLAG_EVO_USE_GEMME_WTFREE: u32 = 1 << 6;
/// `PVVEP02` header flag bit 7: `EvoTowerV3` replaces BLOSUM62 skip kernel with per-site reversible CTMC `exp(t_i Q)`.
pub const PVVEP02_FLAG_EVO_USE_CTMC_PRIOR: u32 = 1 << 7;
/// `PVVEP02` header flag bit 8: `EvoTowerV3` replaces dense `head_j2` with low-rank reciprocal bilinear `U_dc C_ij U_dc^T`.
pub const PVVEP02_FLAG_EVO_USE_LOW_RANK_J: u32 = 1 << 8;
/// Bitmask of all known `PVVEP02` header flags (`bits 0..=8`, `0x1FF`; bits `9..=31` must be 0).
pub const PVVEP02_KNOWN_FLAGS_MASK: u32 = PVVEP02_FLAG_HAS_STRUCT3D
    | PVVEP02_FLAG_HAS_EVO
    | PVVEP02_FLAG_EVO_USE_PSSM_SKIP
    | PVVEP02_FLAG_EVO_USE_CLADE_SKIP
    | PVVEP02_FLAG_EVO_USE_PSSM_BLOSUM
    | PVVEP02_FLAG_EVO_USE_JS_SHRINK
    | PVVEP02_FLAG_EVO_USE_GEMME_WTFREE
    | PVVEP02_FLAG_EVO_USE_CTMC_PRIOR
    | PVVEP02_FLAG_EVO_USE_LOW_RANK_J;

/// Canonical `PVVEP02` late-fusion mode wire tags.
pub const PVVEP02_FUSION_GLOBAL: u32 = 0;
pub const PVVEP02_FUSION_PER_RESIDUE_CONVEX: u32 = 1;
pub const PVVEP02_FUSION_C3D_GATED_ADDITIVE: u32 = 2;
pub const PVVEP02_FUSION_C3D_GATED_ADDITIVE_CONS: u32 = 3;
/// Canonical `PVVEP02` ensemble combination mode tag (`0` = `MEAN_POTTS_PARAMETERS`).
pub const PVVEP02_ENSEMBLE_MEAN_POTTS: u32 = 0;
/// Canonical `PVVEP02` weight dtype tag (`0` = `FP32_BLIS`).
pub const PVVEP02_WEIGHT_DTYPE_FP32_BLIS: u32 = 0;

/// Default `PVVEP02` late-fusion hyperparameters matching `constants.py`.
pub const PVVEP02_DEFAULT_FUSION_WEIGHT: f32 = 2.0;
pub const PVVEP02_DEFAULT_NEFF_RAMP_K: f32 = 8.0;
pub const PVVEP02_DEFAULT_RMS_EPS: f32 = 1.0e-6;
pub const PVVEP02_DEFAULT_RMS_MIN_SCALE: f32 = 1.0e-3;
pub const PVVEP02_DEFAULT_FUSION_CONS_LAMBDA: f32 = 0.5;
pub const PVVEP02_DEFAULT_FUSION_GEMME_ALPHA: f32 = 0.0;

/// `Struct3dTowerV2` exact node & edge channel widths (`67` base + `9` torsions = `76`).
pub const PVVEP02_STRUCT3D_BASE_NODE_DIM: usize = 67;
pub const PVVEP02_STRUCT3D_NODE_IN_DIM: usize = PVVEP02_STRUCT3D_BASE_NODE_DIM + VEP_TORSION_DIM;
pub const PVVEP02_STRUCT3D_EDGE_SCALAR_DIM: usize = 3;

/// `EvoTowerV2` exact node & edge channel widths (`73` shells + `20` jump + `20` depth + `6` pos = `119`),
/// extended in `v3.0` with `+40` WT-free LOO GEMME (`20` `e_epi_wtfree` + `20` `e_ind_wtfree` = `159`).
pub const PVVEP02_EVO_MSA_SHELL_DIM: usize = 73;
pub const PVVEP02_EVO_CLADE_JUMP_DIM: usize = NUM_AA_CHANNELS;
pub const PVVEP02_EVO_CLADE_DEPTH_DIM: usize = NUM_AA_CHANNELS;
pub const PVVEP02_EVO_MSA_ALL_DIM: usize =
    PVVEP02_EVO_MSA_SHELL_DIM + PVVEP02_EVO_CLADE_JUMP_DIM + PVVEP02_EVO_CLADE_DEPTH_DIM;
pub const PVVEP02_EVO_POS_DIM: usize = 6;
pub const PVVEP02_EVO_NODE_IN_DIM: usize = PVVEP02_EVO_MSA_ALL_DIM + PVVEP02_EVO_POS_DIM;
pub const PVVEP02_EVO_GEMME_WTFREE_DIM: usize = 2 * NUM_AA_CHANNELS;
pub const PVVEP02_EVO_NODE_IN_DIM_V3: usize =
    PVVEP02_EVO_NODE_IN_DIM + PVVEP02_EVO_GEMME_WTFREE_DIM;
pub const PVVEP02_EVO_GEMME_CLAMP_ABS: f32 = 20.0;
pub const PVVEP02_EVO_EDGE_SCALAR_DIM: usize = 4;
pub const PVVEP02_EVO_SKIP_GATE_IN_DIM: usize = 6;

/// `PVVEP02` affine Durbin Profile-HMM, pocket, closure, and partner limits matching `constants.py`.
pub const PVVEP02_NUM_INDEL_HMM_CHANNELS: usize = 4;
pub const PVVEP02_NUM_COFACTOR_GEOM_CHANNELS: usize = 2;
pub const PVVEP02_NUM_CLOSURE_3D_CHANNELS: usize = 5;
pub const PVVEP02_INDEL_SS_CLASS_MAX: u8 = 6;
pub const PVVEP02_INDEL_SS_CA_BRIDGE_VALID_BIT: u8 = 0x80;
pub const PVVEP02_MAX_PARTNER_RESIDUES: usize = 256;
pub const PVVEP02_DEFAULT_PARTNER_K_NEIGHBORS: usize = 8;
pub const PVVEP02_DEFAULT_PARTNER_CUTOFF_ANGSTROM: f32 = 22.0;
pub const PVVEP02_DEFAULT_PSSM_SKIP_HIDDEN: usize = 16;
pub const PVVEP02_DEFAULT_PSSM_SKIP_EPS: f32 = 1.0e-3;
pub const PVVEP02_DEFAULT_PSSM_SKIP_MAX_SCALE: f32 = 2.0;
pub const PVVEP02_DEFAULT_PSSM_BLOSUM_K: f32 = 16.0;
pub const PVVEP02_DEFAULT_EVO_CTMC_K: f32 = 16.0;
pub const PVVEP02_DEFAULT_JS_SHRINK_K: f32 = 64.0;
pub const PVVEP02_DEFAULT_CLADE_SKIP_HIDDEN: usize = 16;
pub const PVVEP02_DEFAULT_CLADE_SKIP_MAX_SCALE: f32 = 2.0;
pub const PVVEP02_DEFAULT_GEMME_SKIP_HIDDEN: usize = 16;
pub const PVVEP02_DEFAULT_GEMME_SKIP_MAX_SCALE: f32 = 3.0;
pub const PVVEP02_MAX_PARTNER_K_NEIGHBORS: usize = 64;
pub const PVVEP02_MAX_SKIP_HIDDEN: usize = 256;

/// Computes exact `Struct3dTowerV2` edge input width (`483` at `num_rbf=16, max_rel_pos=32`),
/// matching `constants.py::compute_pvvep02_struct3d_edge_in_dim`.
#[inline]
#[must_use]
pub const fn compute_pvvep02_struct3d_edge_in_dim(num_rbf: usize, max_rel_pos: usize) -> usize {
    VEP_NUM_PAIR_ATOMS * num_rbf
        + VEP_SE3_EDGE_DIM
        + (2 * max_rel_pos + 1)
        + PVVEP02_STRUCT3D_EDGE_SCALAR_DIM
}

/// Computes exact `EvoTowerV2` edge input width (`69` at `max_rel_pos=32`),
/// matching `constants.py::compute_pvvep02_evo_edge_in_dim`.
#[inline]
#[must_use]
pub const fn compute_pvvep02_evo_edge_in_dim(max_rel_pos: usize) -> usize {
    (2 * max_rel_pos + 1) + PVVEP02_EVO_EDGE_SCALAR_DIM
}

/// Typed 10-bit AA-agnostic `PV3DCOF2` pocket bitmask packed into `cofactor_class_mask_u16`
/// (`bits 0..=9`; matches `constants.py::CofactorPocketBits`).
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CofactorPocketBits(pub u16);

impl CofactorPocketBits {
    pub const NONE: Self = Self(0);
    pub const PROSTHETIC_METAL_OR_REDOX: u16 = 1 << 0;
    pub const CATALYTIC_METAL: u16 = 1 << 1;
    pub const PORPHYRIN_HEME: u16 = 1 << 2;
    pub const FE_S_CLUSTER: u16 = 1 << 3;
    pub const FOLDING_ESSENTIAL_LIGAND: u16 = 1 << 4;
    pub const REVERSIBLE_SUBSTRATE: u16 = 1 << 5;
    pub const SMALL_MOLECULE_LIGAND: u16 = 1 << 6;
    pub const COVALENT_LINK: u16 = 1 << 7;
    pub const INTERCHAIN_BRIDGE: u16 = 1 << 8;
    pub const HAS_BACKBONE_DONOR: u16 = 1 << 9;
    /// Mask of all 10 valid wire bits (`0x03FF`).
    pub const KNOWN_MASK: u16 = 0x03FF;

    /// Strictly AA-identity-free admission gate for `PVVSHD02` / `PVVEP02` encoder pocket features.
    ///
    /// Admits an entry iff `!code.is_non_biological_hetatm()` AND (if
    /// `code.is_non_porphyrin_metal_or_cluster()`, `chemistry.donor_atom_count >= 2 && !chemistry.is_interchain_bridge()`).
    /// Explicitly never reads `is_coord_valence_verified()`, `cys_donors`, or `his_asp_glu_donors`.
    #[inline]
    #[must_use]
    pub fn is_vetted_aa_agnostic_entry(
        code: CofactorCode,
        chemistry: RawLigandChemistryDesc,
    ) -> bool {
        if code.is_non_biological_hetatm() {
            return false;
        }
        if code.is_non_porphyrin_metal_or_cluster() {
            return chemistry.donor_atom_count >= 2 && !chemistry.is_interchain_bridge();
        }
        true
    }

    /// Encodes a vetted `PV3DCOF2` entry into its 10-bit AA-agnostic pocket bitmask (`bits 0..=9`).
    #[inline]
    #[must_use]
    pub fn from_vetted_entry(code: CofactorCode, chemistry: RawLigandChemistryDesc) -> Self {
        let mut bits = 0u16;
        match code.classify_cofactor() {
            Some(CofactorClass::ProstheticMetalOrRedox) => {
                bits |= Self::PROSTHETIC_METAL_OR_REDOX;
            }
            Some(CofactorClass::FoldingEssentialLigand) => {
                bits |= Self::FOLDING_ESSENTIAL_LIGAND;
            }
            Some(CofactorClass::ReversibleCatalyticSubstrate) => {
                bits |= Self::REVERSIBLE_SUBSTRATE;
            }
            Some(CofactorClass::SmallMoleculeLigandOrInhibitor) | None => {
                bits |= Self::SMALL_MOLECULE_LIGAND;
            }
        }
        if code.is_structural_transition_metal() {
            bits |= Self::PROSTHETIC_METAL_OR_REDOX;
        }
        if code.is_catalytic_alkaline_earth_cation() {
            bits |= Self::CATALYTIC_METAL;
        }
        if code.is_porphyrin_heme() {
            bits |= Self::PORPHYRIN_HEME;
        }
        if code.is_polynuclear_fe_s_cluster() {
            bits |= Self::FE_S_CLUSTER;
        }
        if chemistry.is_covalent_link() {
            bits |= Self::COVALENT_LINK;
        }
        if chemistry.is_interchain_bridge() {
            bits |= Self::INTERCHAIN_BRIDGE;
        }
        if chemistry.has_backbone_donor() {
            bits |= Self::HAS_BACKBONE_DONOR;
        }
        Self(bits & Self::KNOWN_MASK)
    }

    /// Returns the raw masked 10-bit integer value.
    #[inline]
    #[must_use]
    pub const fn bits(self) -> u16 {
        self.0 & Self::KNOWN_MASK
    }
}

/// Closed `PVVEP02` independent dual-tower late-fusion mode discriminant (`1 byte`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Pvvep02FusionMode {
    /// Global scalar depth-gated linear combination (`ΔE_3d/σ_3d + w*g(N_eff)*ΔE_evo/σ_evo`).
    Global = 0,
    /// Per-residue convex weighting using local 3D confidence (`pLDDT`/`coord_mask`) and local `N_eff`.
    #[default]
    PerResidueConvex = 1,
    /// Protein-normalized `c_3d`-gated additive fusion (`alpha_3d[i] = c_3d[i]/(1+w*g_p)`, uniform `beta_evo = w*g_p/(1+w*g_p)`).
    C3dGatedAdditive = 2,
    /// Conservation-gated additive fusion (`alpha_3d[i] = c_3d[i]/(1+w*g_p)`,
    /// `beta_evo[i] = (w*g_p/(1+w*g_p)) * ((1 - cons_lambda) + cons_lambda * shell_cons[i])`).
    C3dGatedAdditiveCons = 3,
}

const _: () = assert!(core::mem::size_of::<Pvvep02FusionMode>() == 1);
const _: () = assert!(core::mem::size_of::<Option<Pvvep02FusionMode>>() == 1);

impl Pvvep02FusionMode {
    /// Decodes a raw `u32` wire discriminant.
    #[inline]
    #[must_use]
    pub const fn from_u32(raw: u32) -> Option<Self> {
        match raw {
            PVVEP02_FUSION_GLOBAL => Some(Self::Global),
            PVVEP02_FUSION_PER_RESIDUE_CONVEX => Some(Self::PerResidueConvex),
            PVVEP02_FUSION_C3D_GATED_ADDITIVE => Some(Self::C3dGatedAdditive),
            PVVEP02_FUSION_C3D_GATED_ADDITIVE_CONS => Some(Self::C3dGatedAdditiveCons),
            _ => None,
        }
    }

    /// Canonical wire name matching `model_v2.py::V2FusionMode`.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Global => "global",
            Self::PerResidueConvex => "per_residue_convex",
            Self::C3dGatedAdditive => "c3d_gated_additive",
            Self::C3dGatedAdditiveCons => "c3d_gated_additive_cons",
        }
    }
}

/// Closed 3-regime inference & modality-dropout domain discriminant (`1 byte`, niche-optimized).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PvvepModalityRegime {
    /// Both 3D structure and phylogenetic MSA are active (`24` 3D + `8` APC-MI edges).
    Dual3dMsa = 0,
    /// Only 3D structure is active (`32` 3D Cα edges; MSA channels zeroed).
    Struct3dOnly = 1,
    /// Only phylogenetic MSA is active (`12` local seq + `20` APC-MI edges; 3D channels zeroed).
    MsaOnly = 2,
}

const _: () = assert!(core::mem::size_of::<PvvepModalityRegime>() == 1);
const _: () = assert!(core::mem::size_of::<Option<PvvepModalityRegime>>() == 1);

impl PvvepModalityRegime {
    /// Decodes a raw `u8` discriminant.
    #[inline]
    #[must_use]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Dual3dMsa),
            1 => Some(Self::Struct3dOnly),
            2 => Some(Self::MsaOnly),
            _ => None,
        }
    }

    /// Returns `0`, `1`, or `2` matching `modality_emb.weight` row order.
    #[inline]
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Returns `true` iff 3D coordinates and 3D local geometry are active in this regime.
    #[inline]
    #[must_use]
    pub const fn uses_3d(self) -> bool {
        matches!(self, Self::Dual3dMsa | Self::Struct3dOnly)
    }

    /// Returns `true` iff phylogenetic MSA profiles and APC-MI edges are active in this regime.
    #[inline]
    #[must_use]
    pub const fn uses_msa(self) -> bool {
        matches!(self, Self::Dual3dMsa | Self::MsaOnly)
    }

    /// Canonical wire label matching `PVVEP01_GOLDEN_PARITY_V1`.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Dual3dMsa => "DUAL_3D_MSA",
            Self::Struct3dOnly => "STRUCT_3D_ONLY",
            Self::MsaOnly => "MSA_ONLY",
        }
    }
}

/// Closed 3-variant 3D structure provenance discriminant (`1 byte`, niche-optimized).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PvvepStructureModality {
    #[default]
    None = 0,
    Experimental = 1,
    AlphaFold = 2,
}

const _: () = assert!(core::mem::size_of::<PvvepStructureModality>() == 1);
const _: () = assert!(core::mem::size_of::<Option<PvvepStructureModality>>() == 1);

impl PvvepStructureModality {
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

    #[inline]
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }
}

/// Closed ensemble parameter combination mode discriminant (`1 byte`, niche-optimized).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PvvepEnsembleMode {
    /// Average `(h_i, J_ij, indel_logits)` in `f64` across members and cast to `f32`.
    #[default]
    MeanPottsParameters = 0,
}

const _: () = assert!(core::mem::size_of::<PvvepEnsembleMode>() == 1);
const _: () = assert!(core::mem::size_of::<Option<PvvepEnsembleMode>>() == 1);

impl PvvepEnsembleMode {
    #[inline]
    #[must_use]
    pub const fn from_u32(raw: u32) -> Option<Self> {
        match raw {
            PVVEP_ENSEMBLE_MEAN_POTTS => Some(Self::MeanPottsParameters),
            _ => None,
        }
    }
}

/// Borrowed CSR view over per-residue APC-MI coevolution edges (`row_offsets.len() == L + 1`).
#[derive(Copy, Clone, Debug)]
pub struct PvvepApcMiCsr<'a> {
    /// CSR row offsets (relative to `base_offset`), length `>= eff_crop + seq_len + 1`.
    pub row_offsets: &'a [u32],
    /// Base offset subtracted from `row_offsets` entries (`0` for standalone local CSR).
    pub base_offset: u32,
    /// Destination residue indices (in window-local `0..seq_len` coordinates when `is_window_local`,
    /// or full-sequence global coordinates when `!is_window_local`).
    pub edge_dst: &'a [u16],
    /// Positive APC-MI values (`f32`).
    pub edge_val: &'a [f32],
    /// When `true`, `row_offsets` and `edge_dst` are already indexed in window-local `[0..seq_len)`
    /// coordinates even when `crop_start > 0` (e.g., live giant-protein windows `L > 2048`).
    /// When `false`, `crop_start` is applied to both `row_offsets` and `edge_dst` (`PVVSHD01` shards).
    pub is_window_local: bool,
}

/// Borrowed 3D structure inputs aligned to `[0..seq_len)` (`INV-VEP-RUST-ZERO-LEAK-1`).
#[derive(Copy, Clone, Debug)]
pub struct PvvepStruct3dInput<'a> {
    /// Flat `[L * 12]` `f32` backbone coordinates (`N, CA, C, O × 3`).
    pub coord_n_ca_c_o: &'a [f32],
    /// Per-residue finite backbone mask (`len == L`).
    pub coord_mask: &'a [bool],
    /// Packed `DSSP` (`bits 0..2`) | `(State3Di-v2 << 2)` (`bits 2..7`), optional (`len == L` if present).
    pub dssp_3di_u8: Option<&'a [u8]>,
    /// Flat `[L * 2]` normalized `[hse_up, hse_down]`, optional.
    pub hse_up_down: Option<&'a [f32]>,
    /// Per-residue `AlphaFold` `pLDDT` in `[0, 100]` (ignored unless `modality == AlphaFold`).
    pub plddt: Option<&'a [f32]>,
    /// Structure provenance (`Experimental` vs `AlphaFold`).
    pub modality: PvvepStructureModality,
    /// Experimental resolution in hundredths of an Angstrom (`0` if absent/AlphaFold).
    pub resolution_hundredths: u16,
}

/// Borrowed Full-tier phylogenetic MSA inputs aligned to `[0..seq_len)`.
#[derive(Copy, Clone, Debug)]
pub struct PvvepPhyloMsaInput<'a> {
    /// Per-shell `[L * 20]` quantized simplex (`0..=255`) profiles for shells `0` (>70%), `1` (40–70%), `2` (<40%).
    pub shell_profiles_u8: [Option<&'a [u8]>; NUM_PHYLO_SHELLS],
    /// Per-shell `log1p(N_eff_shell)` values for shells `0, 1, 2`.
    pub shell_log1p_neff: [f32; NUM_PHYLO_SHELLS],
    /// Full-tier effective sequence count `N_eff`.
    pub tier_neff: f32,
    /// Flat `[L * 4]` per-residue scalars (`t_jet`, `branch_rate`, `gap_frac`, `ins_rate`).
    pub tier_scalars: Option<&'a [f32]>,
    /// Per-column MSA validity (`>= 2` positively weighted rows; `len == L`).
    pub has_msa_col: &'a [bool],
    /// Optional bounded APC-MI coevolution CSR graph.
    pub apc_mi: Option<PvvepApcMiCsr<'a>>,
}

/// Complete single-protein input to [`crate::biophysics::pvvep::infer_pvvep`].
#[derive(Copy, Clone, Debug)]
pub struct PvvepProteinInput<'a> {
    /// Active sequence window length (`1 <= seq_len <= MAX_VEP_SEQ_LEN`).
    pub seq_len: usize,
    /// Starting 0-based offset within full-length sequence (`0` for uncropped proteins).
    pub crop_start: usize,
    /// Original full-length protein length (`>= crop_start + seq_len`; equals `seq_len` when uncropped).
    pub orig_len: usize,
    /// Optional 3D backbone coordinates and canonical local-geometry tracks.
    pub struct_3d: Option<PvvepStruct3dInput<'a>>,
    /// Optional Full-tier phylogenetic MSA features and APC-MI CSR.
    pub phylo_msa: Option<PvvepPhyloMsaInput<'a>>,
    /// Optional explicit regime override (e.g., `Some(MsaOnly)` for `--msa-only` or ablation parity).
    pub regime_override: Option<PvvepModalityRegime>,
}

/// Borrowed `BioAssembly` 1 static partner-chain backbone residues for `PVVEP02` `Struct3dTowerV2`.
#[derive(Copy, Clone, Debug)]
pub struct Pvvep02PartnerInput<'a> {
    /// Flat `[P * 12]` `f32` backbone coordinates (`N, CA, C, O × 3`).
    pub coords_n_ca_c_o_f32: &'a [f32],
    /// Per-partner-residue validity mask (`len == P`; `!= 0` means valid).
    pub coord_mask_u8: &'a [u8],
    /// Packed `[P]` partner chain/residue metadata (`chain_id = meta & 0xFFFF`, `res_idx = meta >> 16`)
    /// used strictly to guard seam-free intra-chain partner torsions.
    pub partner_meta_u32: &'a [u32],
}

/// Optional `PVVEP02` `Struct3dTowerV2` auxiliary 3D geometric inputs (cofactor pocket, 3D closure,
/// secondary-structure indel class, and static partner chains). All fields are strictly AA-free.
#[derive(Copy, Clone, Debug, Default)]
pub struct Pvvep02Struct3dExtra<'a> {
    /// Per-residue 10-bit `PV3DCOF2` pocket bitmask (`len == L`; see [`CofactorPocketBits`]).
    pub cofactor_class_mask_u16: Option<&'a [u16]>,
    /// Flat `[L * 2]` IEEE-754 binary16 bits for pocket geometry (`[min_dist_norm, donor_density_norm]`).
    pub cofactor_geom_f16: Option<&'a [u16]>,
    /// Flat `[L * 5]` IEEE-754 binary16 bits for sequence-free 3D closure & H-bond features.
    pub closure_3d_f16: Option<&'a [u16]>,
    /// Per-residue packed secondary-structure indel class (`bits 0..=6`, `0..=6`) | `ca_bridge_valid` (`0x80`).
    pub indel_ss_class_u8: Option<&'a [u8]>,
    /// Optional `BioAssembly` 1 static partner-chain residues.
    pub partners: Option<Pvvep02PartnerInput<'a>>,
}

/// Optional `PVVEP02` `EvoTowerV2/V3` phylogenetic clade-jump, clade-depth, and WT-free LOO GEMME inputs.
#[derive(Copy, Clone, Debug, Default)]
pub struct Pvvep02EvoCladeExtra<'a> {
    /// Flat `[L * 20]` quantized `0..=255` evolutionary clade-jump signal per AA.
    pub evo_clade_jump_u8: Option<&'a [u8]>,
    /// Flat `[L * 20]` quantized `0..=255` evolutionary clade-depth signal per AA.
    pub evo_clade_depth_u8: Option<&'a [u8]>,
    /// Flat `[L * 20]` IEEE-754 binary16 bits for strictly WT-free LOO GEMME epistatic potential (`v3.0`).
    pub gemme_epi_wtfree_f16: Option<&'a [u16]>,
    /// Flat `[L * 20]` IEEE-754 binary16 bits for strictly WT-free homolog-only GEMME independent potential (`v3.0`).
    pub gemme_ind_wtfree_f16: Option<&'a [u16]>,
    /// Flat `[L * 20]` row-major Prod Rust GEMME combined `ΔE` (`WT->WT = 0.0`, higher = fitter)
    /// for `v3.1` hybrid `EvoTower` + Prod GEMME late fusion (`fusion_gemme_alpha > 0.0`).
    pub prod_gemme_delta_e: Option<&'a [f32]>,
}

/// Fail-closed validation & inference errors for `PVVEP01`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PvvepError {
    BufferTooShort {
        actual: usize,
        min_required: usize,
    },
    UnalignedBuffer {
        addr: usize,
        required_align: usize,
    },
    InvalidMagic([u8; 8]),
    UnsupportedVersion {
        found: u32,
        expected: u32,
    },
    UnsupportedFlags(u32),
    NonZeroReservedBytes,
    AuxHeadsExportedNotZero(u32),
    UnsupportedEnsembleMode(u32),
    UnsupportedFusionMode(u32),
    UnsupportedWeightDtype(u32),
    TowerNotPresent(&'static str),
    HeaderCrcMismatch {
        stored: u32,
        actual: u32,
    },
    PayloadCrcMismatch {
        stored: u32,
        actual: u32,
    },
    PayloadSha256Mismatch,
    InvalidDimensions(&'static str),
    LengthMismatch {
        actual: usize,
        expected: u64,
    },
    NonZeroTailPadding {
        member_idx: usize,
        tensor_idx: usize,
    },
    NonFiniteWeight {
        member_idx: usize,
        tensor_idx: usize,
        elem_idx: usize,
    },
    ProofMismatch(&'static str),
    EmptySequence,
    SequenceTooLong {
        len: usize,
        max: usize,
    },
    InvalidCropBounds {
        crop_start: usize,
        seq_len: usize,
        orig_len: usize,
    },
    FeatureShapeMismatch {
        field: &'static str,
        actual: usize,
        expected: usize,
    },
}

impl fmt::Display for PvvepError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::BufferTooShort {
                actual,
                min_required,
            } => write!(f, "PVVEP01 buffer too short: {actual} B < {min_required} B"),
            Self::UnalignedBuffer {
                addr,
                required_align,
            } => write!(
                f,
                "PVVEP01 buffer address {addr:#x} is not {required_align}-byte aligned"
            ),
            Self::InvalidMagic(m) => write!(f, "PVVEP01 invalid magic: {m:?}"),
            Self::UnsupportedVersion { found, expected } => {
                write!(
                    f,
                    "PVVEP01 unsupported version {found} (expected {expected})"
                )
            }
            Self::UnsupportedFlags(fl) => write!(f, "PVVEP01 unsupported non-zero flags {fl:#x}"),
            Self::NonZeroReservedBytes => {
                write!(f, "PVVEP01 header reserved[108] bytes must all be zero")
            }
            Self::AuxHeadsExportedNotZero(v) => {
                write!(
                    f,
                    "PVVEP01 invariant violated: aux_heads_exported must be 0, got {v}"
                )
            }
            Self::UnsupportedEnsembleMode(m) => {
                write!(f, "PVVEP unsupported ensemble_combine_mode {m}")
            }
            Self::UnsupportedFusionMode(m) => {
                write!(f, "PVVEP02 unsupported fusion_mode {m}")
            }
            Self::UnsupportedWeightDtype(d) => {
                write!(f, "PVVEP02 unsupported weight_dtype {d}")
            }
            Self::TowerNotPresent(tower) => {
                write!(f, "PVVEP02 model does not contain {tower} tower members")
            }
            Self::HeaderCrcMismatch { stored, actual } => write!(
                f,
                "PVVEP01 header CRC-32C mismatch (stored {stored:#010x}, actual {actual:#010x})"
            ),
            Self::PayloadCrcMismatch { stored, actual } => write!(
                f,
                "PVVEP01 payload CRC-32C mismatch (stored {stored:#010x}, actual {actual:#010x})"
            ),
            Self::PayloadSha256Mismatch => write!(f, "PVVEP01 payload SHA-256 mismatch"),
            Self::InvalidDimensions(msg) => write!(f, "PVVEP01 invalid dimensions: {msg}"),
            Self::LengthMismatch { actual, expected } => write!(
                f,
                "PVVEP01 byte length mismatch: actual {actual} B != expected {expected} B"
            ),
            Self::NonZeroTailPadding {
                member_idx,
                tensor_idx,
            } => write!(
                f,
                "PVVEP01 member {member_idx} tensor {tensor_idx} has non-zero 64B tail padding"
            ),
            Self::NonFiniteWeight {
                member_idx,
                tensor_idx,
                elem_idx,
            } => write!(
                f,
                "PVVEP01 member {member_idx} tensor {tensor_idx} has non-finite weight at element {elem_idx}"
            ),
            Self::ProofMismatch(msg) => write!(f, "PVVEP01 proof mismatch: {msg}"),
            Self::EmptySequence => write!(f, "PVVEP01 sequence length must be >= 1"),
            Self::SequenceTooLong { len, max } => {
                write!(f, "PVVEP01 sequence length {len} exceeds maximum {max}")
            }
            Self::InvalidCropBounds {
                crop_start,
                seq_len,
                orig_len,
            } => write!(
                f,
                "PVVEP01 invalid crop bounds: crop_start={crop_start} + seq_len={seq_len} > orig_len={orig_len}"
            ),
            Self::FeatureShapeMismatch {
                field,
                actual,
                expected,
            } => write!(
                f,
                "PVVEP01 feature '{field}' length mismatch: actual {actual} != expected {expected}"
            ),
        }
    }
}

impl std::error::Error for PvvepError {}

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

/// Converts a finite `f32` to IEEE-754 binary16 (`u16` bits), clamping overflow to `±65504.0`
/// and mapping any non-finite input defensively to `+0.0` (`0x0000`).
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
