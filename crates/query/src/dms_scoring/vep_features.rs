//! Canonical `PVVEP01` Inference Feature Extraction (`pvault_query::dms_scoring::vep_features`):
//! Full-Tier Phylogenetic MSA Summarization (3 Identity Shells + `t_jet`/`branch_rate`/`gap_frac`/
//! `ins_rate` + Bounded `M_max=384` Bitmask APC-MI CSR) and Canonical 3D Structural Geometry Tracks
//! (`DSSP` + `State3Di-v2` + `HSE_up/down` + Modality-Pure `pLDDT`/Resolution).
//!
//! Shared as the single source of truth across `pvault-query` (live vault & standalone `.a2m`/`.pdb`
//! `PVVEP01` inference) and `pvault-vep-train` (`PVVSHD01` training shard extraction), guaranteeing
//! bit-exact training-vs-inference feature parity with zero `tax.pvtax` dependency at inference.

use super::a2m::{A2mColumnWindow, parse_a2m_file_with_summary};
use super::backbone::{ResolvedBackbone, load_standalone_pdb_backbone};
use super::{
    DmsScoreConfig, DmsScoringMode, DmsVaultBundle, ManifestEntry, VaultEpistasisSources,
    load_manifest_standalone_pdb_backbone, resolve_existing_file,
    resolve_p3d_backbone_with_excised_slicing, search_best_pfam_fallback_cluster,
    search_curated_pfam_domain_cluster, select_primary_vault_cluster, stage_vault_sequence_pool,
};
use crate::reader::conservation::compute_ekeberg_weights_and_neff;
use crate::reader::epistasis_pool::{
    EpistasisPoolPass2Policy, ExcisedHostSearchPolicy, POOLED_EPISTASIS_EXCISED_PASS1B_NEFF_FLOOR,
    POOLED_EPISTASIS_MAX_QUERY_LEN, PooledEpistasisParams, StagedSequenceMsaView,
    StagedSequencePool, excised_domain_host_bounds, stage_pooled_sequence_msa_with_env_vaults,
};
use crate::reader::export::{
    MsaPoolingStrategy, compute_henikoff_weights, hhfilter_diff_tile_balanced_select,
};
use crate::service::structure3d::resolve_pv3dasm2_oligomer_context;
use core::ops::ControlFlow;
use pvault_3d::PartnerBackboneContext;
use pvault_3d::dssp::compute_dssp_secondary_structure_with_gaps;
use pvault_3d::hse::{
    PerResidue3dQuality, SiteFusionTrackInput, build_site_fusion_reliability_track,
    compute_circular_variance, compute_hse_up_down_counts,
    overlay_oligomeric_interface_onto_reliability,
};
use pvault_3d::indel_3d::{
    Indel3dProfileInput, build_base_indel_3d_geom_with_hbonds, build_indel_3d_atom_sites,
};
use pvault_3d::math::{dist, is_finite_xyz};
use pvault_3d::nerf::BackboneResidueAtoms;
use pvault_3d::state3di::extract_3di_sequence_with_gaps;
use pvault_codec::delta_codec::{
    CENTROID_GAP_BYTE, DeltaDecodeContext, DeltaOpVisitor, MemberFrameView,
    drive_rans_delta_visitor,
};
use pvault_core::biophysics::pvvep::{
    CofactorPocketBits, MAX_VEP_SEQ_LEN, NUM_AA_CHANNELS, NUM_GNM_DYNAMICS_CHANNELS,
    NUM_PHYLO_SHELLS, NUM_TIER_SCALAR_CHANNELS, PVVEP07_DEFAULT_PARTNER_CUTOFF_ANGSTROM,
    PVVEP07_MAX_PARTNER_RESIDUES, PVVEP07_NUM_CLOSURE_3D_CHANNELS,
    PVVEP07_NUM_COFACTOR_GEOM_CHANNELS, Pvvep07EvoMsaInput, Pvvep07GaussDcaCsr,
    Pvvep07PartnerInput, Pvvep07Struct3dExtra, PvvepApcMiCsr, PvvepPhyloMsaInput,
    PvvepStruct3dInput, PvvepStructureModality, STATE3DI_UNMODELED_CODE,
    compute_bounded_gnm_dynamics, compute_pure_physics_ddg_f16, f16_bits_to_f32, f32_to_f16_bits,
    pack_dssp_3di_u8, quantize_simplex_20_u8,
};
use pvault_core::blosum::decode_sub_rank;
use pvault_core::epistasis::{
    BoltzmannLooParams, ColumnIndelProfile, ColumnInsertionCounts, FLAT_MSA_GAP_BYTE,
    FlatMsaInsertionInput, GaussDcaPairRecord, GemmeDistanceScope, GemmeEpistasisResult,
    Indel3dAtomSite, Indel3dBundle, MI_COVERAGE_DAMPING_KAPPA, MIN_EPISTASIS_SEQ_SEP,
    MIN_GEMME_SAMPLED_ROWS, MIN_POTTS_EFFECTIVE_NEFF, MsaFusionContext, PottsSolvePolicy,
    SampledRowBitmask, TRANS_PEPTIDE_CA_CONTOUR_A, build_tm_helix_mask,
    compute_boltzmann_loo_from_homologs, compute_gemme_epistasis_from_flat_msa,
    compute_homolog_conservation_trace, hoist_column_indel_profiles_from_flat_msa,
    project_seq_mask_to_atoms, solve_homolog_gauss_dca_from_flat_msa,
};
use pvault_core::types::{
    CentroidCol, Construct, ConstructPos0, FrameProjection, LIGAND_MIN_DIST_UNKNOWN,
    LigandContactEntry, P3dChainId, PolymerGapRun, RawClusterMeta, Residue, SecondaryStructure,
    SeqHash64, SeqId, State3Di, SubRank, canonicalize_polymer_gap_runs,
};
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::backend::LocalP3dMmapStorage;
use pvault_storage::p3d::format::{CrossTableJoinKey, ResolvedP3dChain};
use pvault_storage::p3d::reader::StructureVaultReader;
use pvault_storage::reader::VaultReader;
use std::collections::HashMap;
use std::path::Path;

/// Maximum aligned rows materialized for Full-tier `PVVEP01` phylogenetic MSA summarization
/// (Row 0 = anchor + up to 511 homologs; matches `PVVSHD01` `MAX_POOL_ROWS`).
pub const MAX_VEP_POOL_ROWS: usize = 512;

/// Maximum raw aligned rows materialized for `PVVEP07` / `PVVSHD04` `EvoTowerV4` pooling
/// before `HHfilter -diff` compression down to `512` (`INV-V40-POOLING-ORDER-3`).
pub const MAX_VEP_V4_POOL_ROWS: usize = 2_048;

/// Number of phylogenetic sequence-identity shells in `PVVSHD04` / `EvoTowerV4`:
/// `0: >90%` (unpruned vertebrate), `1: 70-90%`, `2: 50-70%`, `3: 30-50%`, `4: <30%`.
pub const NUM_PHYLO_SHELLS_V4: usize = 5;

/// Number of per-residue Boltzmann-weighted MSA flank indel persistence channels
/// (`PVVSHD04` section `#37`: `[del_persist, ins_persist, span_gap_open, span_ins_open]`).
pub const NUM_TKF91_INDEL_CHANNELS: usize = 4;

/// Compressed post-`HHfilter -diff` total row cap (`1` anchor + `511` homologs) for `EvoTowerV4`.
pub const V4_COMPRESSED_POOL_ROWS: usize = MAX_VEP_POOL_ROWS;

/// Compressed post-`HHfilter -diff` homolog cap (`511`) for `EvoTowerV4`.
pub const V4_COMPRESSED_MAX_HOMOLOGS: usize = V4_COMPRESSED_POOL_ROWS - 1;

/// Maximum active columns evaluated for bounded bitmask APC-MI coevolution CSR.
pub const VEP_APC_MI_MAX_ACTIVE_COLS: usize = 384;

/// Maximum outgoing APC-MI CSR edges retained per residue column (matches `PVVSHD01` `TOP_K_APCMI`).
pub const VEP_TOP_K_APCMI: usize = 32;

/// Number of backbone coordinate floats per residue (`N, CA, C, O × 3`).
const BACKBONE_COORD_FLOATS: usize = 12;

/// Fallback normalized pocket contact distance (`4.5 Å / 6.0 Å = 0.75`) when every contacting
/// vetted ligand reports `LIGAND_MIN_DIST_UNKNOWN` (`255`).
const COFACTOR_UNKNOWN_DIST_FALLBACK_NORM: f32 = 0.75;

/// Interface-cropped (`<= 15.0 Å` Cα, capped `<= 256`) `BioAssembly` 1 partner backbone residues in
/// the anchor chain's exact local coordinate frame, ordered deterministically by
/// `(chain_id, orig_res_idx)` (`PVVSHD02` sections `#27..#28`).
#[derive(Clone, Debug, Default)]
pub struct PartnerBackboneCrop {
    /// `[P * 12]` `f32` (`N, CA, C, O × 3`), finite in anchor local frame.
    pub coord_n_ca_c_o_f32: Vec<f32>,
    /// `[P]` `u32` packed `(chain_id as u32) | ((orig_res_idx as u32) << 16)` (`chain_id >= 1`).
    pub meta_u32: Vec<u32>,
}

impl PartnerBackboneCrop {
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.meta_u32.len()
    }

    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.meta_u32.is_empty()
    }

    /// Converts a validated [`PartnerBackboneContext`] into a strictly finite, `<= 256`-capped
    /// [`PartnerBackboneCrop`] ordered deterministically by `(chain_id, orig_res_idx)`.
    #[must_use]
    pub fn from_partner_context(partner: &PartnerBackboneContext) -> Self {
        let n = partner.atoms.len();
        if n == 0 || partner.chain_ids.len() != n || partner.partner_orig_res_idx.len() != n {
            return Self::default();
        }
        let mut entries: Vec<(u16, u16, usize)> =
            Vec::with_capacity(n.min(PVVEP07_MAX_PARTNER_RESIDUES));
        for idx in 0..n {
            if entries.len() >= PVVEP07_MAX_PARTNER_RESIDUES {
                break;
            }
            let chain_id = partner.chain_ids[idx];
            if chain_id == 0 || !backbone_atoms_finite(&partner.atoms[idx]) {
                continue;
            }
            entries.push((chain_id, partner.partner_orig_res_idx[idx], idx));
        }
        if entries.is_empty() {
            return Self::default();
        }
        entries.sort_unstable_by_key(|&(cid, orig_idx, idx)| (cid, orig_idx, idx));

        let p = entries.len();
        let mut coord_n_ca_c_o_f32 = vec![0.0f32; p * BACKBONE_COORD_FLOATS];
        let mut meta_u32 = Vec::with_capacity(p);
        for (out_i, (cid, orig_idx, src_idx)) in entries.into_iter().enumerate() {
            write_backbone_atoms_12(
                &mut coord_n_ca_c_o_f32
                    [out_i * BACKBONE_COORD_FLOATS..(out_i + 1) * BACKBONE_COORD_FLOATS],
                &partner.atoms[src_idx],
            );
            meta_u32.push(u32::from(cid) | (u32::from(orig_idx) << 16));
        }
        Self {
            coord_n_ca_c_o_f32,
            meta_u32,
        }
    }

    /// Retains partner residues whose Cα coordinate lies within `cutoff_angstrom` of at least one
    /// modeled query window residue Cα, preserving deterministic `(chain_id, orig_res_idx)` order
    /// and the `<= 256` cap for giant-protein window projections.
    #[must_use]
    pub fn filter_within_ca_cutoff(
        &self,
        query_coords_n_ca_c_o: &[f32],
        query_mask: &[bool],
        cutoff_angstrom: f32,
    ) -> Self {
        let p_len = self.meta_u32.len();
        if p_len == 0
            || self.coord_n_ca_c_o_f32.len() != p_len * BACKBONE_COORD_FLOATS
            || query_coords_n_ca_c_o.len() < query_mask.len() * BACKBONE_COORD_FLOATS
            || !cutoff_angstrom.is_finite()
            || cutoff_angstrom <= 0.0
        {
            return Self::default();
        }
        let mut q_cas: Vec<[f32; 3]> = Vec::new();
        let mut min_xyz = [f32::INFINITY; 3];
        let mut max_xyz = [f32::NEG_INFINITY; 3];
        for (i, &valid) in query_mask.iter().enumerate() {
            if !valid {
                continue;
            }
            let base = i * BACKBONE_COORD_FLOATS;
            let ca = [
                query_coords_n_ca_c_o[base + 3],
                query_coords_n_ca_c_o[base + 4],
                query_coords_n_ca_c_o[base + 5],
            ];
            if !is_finite_xyz(ca) {
                continue;
            }
            for k in 0..3 {
                min_xyz[k] = min_xyz[k].min(ca[k]);
                max_xyz[k] = max_xyz[k].max(ca[k]);
            }
            q_cas.push(ca);
        }
        if q_cas.is_empty() {
            return Self::default();
        }

        let cutoff_sq = cutoff_angstrom * cutoff_angstrom;
        let lo = [
            min_xyz[0] - cutoff_angstrom,
            min_xyz[1] - cutoff_angstrom,
            min_xyz[2] - cutoff_angstrom,
        ];
        let hi = [
            max_xyz[0] + cutoff_angstrom,
            max_xyz[1] + cutoff_angstrom,
            max_xyz[2] + cutoff_angstrom,
        ];

        let mut coord_n_ca_c_o_f32 = Vec::new();
        let mut meta_u32 = Vec::new();
        for p in 0..p_len {
            let p_base = p * BACKBONE_COORD_FLOATS;
            let p_ca = [
                self.coord_n_ca_c_o_f32[p_base + 3],
                self.coord_n_ca_c_o_f32[p_base + 4],
                self.coord_n_ca_c_o_f32[p_base + 5],
            ];
            if p_ca[0] < lo[0]
                || p_ca[0] > hi[0]
                || p_ca[1] < lo[1]
                || p_ca[1] > hi[1]
                || p_ca[2] < lo[2]
                || p_ca[2] > hi[2]
            {
                continue;
            }
            let near = q_cas.iter().any(|&q_ca| {
                let dx = p_ca[0] - q_ca[0];
                let dy = p_ca[1] - q_ca[1];
                let dz = p_ca[2] - q_ca[2];
                dx * dx + dy * dy + dz * dz <= cutoff_sq
            });
            if near {
                coord_n_ca_c_o_f32.extend_from_slice(
                    &self.coord_n_ca_c_o_f32[p_base..p_base + BACKBONE_COORD_FLOATS],
                );
                meta_u32.push(self.meta_u32[p]);
            }
        }
        Self {
            coord_n_ca_c_o_f32,
            meta_u32,
        }
    }
}

/// Strictly AA-identity-free per-residue `PV3DCOF2` pocket bitmask and continuous geometry track
/// (`PVVSHD02` sections `#29..#30`).
#[derive(Clone, Debug, Default)]
pub struct CofactorPocketTrack {
    /// `[L]` `u16` (`CofactorPocketBits`, `bits 0..=9`).
    pub class_mask_u16: Vec<u16>,
    /// `[L * 2]` `f16` (`min_dist_norm`, `donor_density_norm`).
    pub geom_f16: Vec<u16>,
    /// `true` iff at least one residue carries a non-zero vetted pocket mask.
    pub has_any_cofactor: bool,
}

impl CofactorPocketTrack {
    #[must_use]
    pub fn zeros(l: usize) -> Self {
        Self {
            class_mask_u16: vec![0u16; l],
            geom_f16: vec![0u16; l * PVVEP07_NUM_COFACTOR_GEOM_CHANNELS],
            has_any_cofactor: false,
        }
    }
}

/// Strictly sequence-free (`residues = None` backbone-only Kabsch–Sander) 3D backbone closure,
/// circular variance, H-bond counts, and break-aware `IndelSsClass` (`PVVSHD02` sections `#31..#32`).
#[derive(Clone, Debug, Default)]
pub struct ClosureAndIndelGeomTrack {
    /// `[L * 5]` `f16`: `[ca_bridge_dist_norm, ca_bridge_excess_norm, circular_variance, dssp_hb_donor_norm, dssp_hb_acceptor_norm]`.
    pub closure_3d_f16: Vec<u16>,
    /// `[L]` `u8`: low 7 bits `IndelSsClass` (`0..=6`), bit 7 (`0x80`) = `ca_bridge_valid`; `0` on unmodeled sites.
    pub indel_ss_class_u8: Vec<u8>,
}

/// Explicit 2-variant policy controlling whether anchor row `0` participates in close-homolog
/// `shell 0` (`identity > 0.70`) profile aggregation (`INV-V12-RUST-SHELL0-NO-ANCHOR-1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Shell0AnchorPolicy {
    /// Live inference policy: strictly aggregates non-anchor homolog rows (`r >= 1`) into
    /// `shell 0`, populated iff `rows.len() >= 1` and `shell_neff > 0.0`. Prevents narrow
    /// close-homolog alignments from emitting a synthetic 100% wild-type spike from row `0`.
    ExcludeAnchor = 0,
    /// Legacy `PVVSHD01` shard compatibility policy: includes anchor row `0` in `shell 0`
    /// and requires `rows.len() >= 2` (`anchor + >= 1` close homolog).
    IncludeAnchorForLegacyShards = 1,
}

const _: () = assert!(core::mem::size_of::<Option<Shell0AnchorPolicy>>() == 1);

/// Reusable per-worker bounded APC-MI bitmask scratch (`<= 640 KiB` per worker).
#[derive(Default)]
pub struct BitmaskMiScratch {
    pub col_masks: Vec<[SampledRowBitmask; 21]>,
    pub active_cols: Vec<usize>,
    pub mi_flat: Vec<f32>,
    pub row_sums: Vec<f64>,
}

/// Reusable scratch buffers for `PVVEP01` phylogenetic MSA extraction across Rayon workers.
#[derive(Default)]
pub struct VepPhyloMsaScratch {
    flat_msa: Vec<u8>,
    flat_ins: Vec<u8>,
    col_ins_counts: Vec<ColumnInsertionCounts>,
    tier_msa: Vec<u8>,
    tier_ins: Vec<u8>,
    tier_identities: Vec<f32>,
    mi: BitmaskMiScratch,
}

impl VepPhyloMsaScratch {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Borrows the reusable bounded APC-MI bitmask scratch for `EvoTowerV4` extraction.
    #[inline]
    pub fn mi_scratch_mut(&mut self) -> &mut BitmaskMiScratch {
        &mut self.mi
    }
}

/// Owned Full-tier phylogenetic MSA feature payload ready to borrow into [`PvvepPhyloMsaInput`]
/// for untouched `PVVEP01` inference.
#[derive(Clone, Debug)]
pub struct OwnedPvvepPhyloMsa {
    pub seq_len: usize,
    pub n_eff_full: f32,
    pub shell_log1p_neff: [f32; NUM_PHYLO_SHELLS],
    pub shell_profiles_u8: [Option<Vec<u8>>; NUM_PHYLO_SHELLS],
    pub tier_scalars: Vec<f32>,
    pub has_msa_col: Vec<bool>,
    pub apc_row_offsets: Vec<u32>,
    pub apc_edge_dst: Vec<u16>,
    pub apc_edge_val: Vec<f32>,
    /// `PVVSHD02` / `PVVEP02` strictly non-anchor closest-homolog identity `[L * 20]` (`0..=255`).
    pub evo_clade_jump_u8: Vec<u8>,
    /// `PVVSHD02` / `PVVEP02` Ekeberg-weighted evolutionary depth support `[L * 20]` (`0..=255`).
    pub evo_clade_depth_u8: Vec<u8>,
    /// `PVVSHD03` / `PVVEP02` v3.0 strictly WT-free LOO GEMME epistatic potential `[L * 20]` (`f16` bits).
    pub gemme_epi_wtfree_f16: Vec<u16>,
    /// `PVVSHD03` / `PVVEP02` v3.0 strictly WT-free homolog-only GEMME independent potential `[L * 20]` (`f16` bits).
    pub gemme_ind_wtfree_f16: Vec<u16>,
    /// `PVVEP02` v3.1 Prod Rust GEMME combined `ΔE` `[L * 20]` (row-major `L × 20`, WT->WT = 0.0, higher = fitter).
    pub prod_gemme_delta_e: Vec<f32>,
}

impl OwnedPvvepPhyloMsa {
    /// Borrows this owned MSA feature payload as a zero-copy [`PvvepPhyloMsaInput`].
    #[must_use]
    pub fn as_input(&self) -> PvvepPhyloMsaInput<'_> {
        let apc_mi = (self.apc_row_offsets.len() == self.seq_len + 1
            && self.apc_edge_dst.len() == self.apc_edge_val.len()
            && !self.apc_edge_dst.is_empty())
        .then_some(PvvepApcMiCsr {
            row_offsets: &self.apc_row_offsets,
            edge_dst: &self.apc_edge_dst,
            edge_val: &self.apc_edge_val,
            base_offset: 0,
            is_window_local: true,
        });
        PvvepPhyloMsaInput {
            tier_neff: self.n_eff_full,
            shell_log1p_neff: self.shell_log1p_neff,
            shell_profiles_u8: [
                self.shell_profiles_u8[0].as_deref(),
                self.shell_profiles_u8[1].as_deref(),
                self.shell_profiles_u8[2].as_deref(),
            ],
            tier_scalars: Some(&self.tier_scalars),
            has_msa_col: &self.has_msa_col,
            apc_mi,
        }
    }
}

/// Owned 3D backbone + canonical `DSSP`/`State3Di-v2`/`HSE_up,down` + `PVVEP07` closure/cofactor/
/// partner/GNM/Phys-ΔΔG feature payload ready to borrow into [`PvvepStruct3dInput`] and
/// [`Pvvep07Struct3dExtra`].
#[derive(Clone, Debug)]
pub struct OwnedPvvepStruct3d {
    pub modality: PvvepStructureModality,
    pub resolution_hundredths: u16,
    pub coord_n_ca_c_o: Vec<f32>,
    pub coord_mask: Vec<bool>,
    pub dssp_3di_u8: Vec<u8>,
    pub hse_up_down: Vec<f32>,
    pub plddt: Option<Vec<f32>>,
    /// Sequence-free `[L * 5]` `f16` 3D closure & H-bond tracks (`PVVEP07`).
    pub closure_3d_f16: Vec<u16>,
    /// Sequence-free `[L]` `u8` break-aware `IndelSsClass` | `ca_bridge_valid` (`PVVEP07`).
    pub indel_ss_class_u8: Vec<u8>,
    /// Optional AA-agnostic `[L]` `u16` `PV3DCOF2` pocket bitmask (`PVVEP07`).
    pub cofactor_class_mask_u16: Option<Vec<u16>>,
    /// Optional AA-agnostic `[L * 2]` `f16` `PV3DCOF2` pocket geometry (`PVVEP07`).
    pub cofactor_geom_f16: Option<Vec<u16>>,
    /// Optional `[P * 12]` `f32` `BioAssembly` 1 partner backbone coordinates (`PVVEP07`).
    pub partner_coords_n_ca_c_o_f32: Vec<f32>,
    /// Per-partner-residue validity mask `[P]` (`1u8` for finite partner backbones).
    pub partner_coord_mask_u8: Vec<u8>,
    /// Packed `[P]` partner chain/residue metadata `(chain_id | (orig_res_idx << 16))`.
    pub partner_meta_u32: Vec<u32>,
    /// Optional bounded pure-Rust GNM spectral dynamics `[L * 3]` `f16` bits (`PVVEP07`).
    pub gnm_dynamics_f16: Option<Vec<u16>>,
    /// Optional pure-physics side-chain `ΔΔG` `[L * 20]` `f16` bits (post-neural 3D pillar fusion only;
    /// NEVER fed to neural `Struct3dTowerV3`, `INV-V50-WTFREE-2`).
    pub phys_ddg_f16: Option<Vec<u16>>,
}

impl OwnedPvvepStruct3d {
    /// Borrows this owned 3D feature payload as a zero-copy [`PvvepStruct3dInput`].
    #[must_use]
    pub fn as_input(&self) -> PvvepStruct3dInput<'_> {
        PvvepStruct3dInput {
            modality: self.modality,
            resolution_hundredths: self.resolution_hundredths,
            coord_n_ca_c_o: &self.coord_n_ca_c_o,
            coord_mask: &self.coord_mask,
            dssp_3di_u8: Some(&self.dssp_3di_u8),
            hse_up_down: Some(&self.hse_up_down),
            plddt: self.plddt.as_deref(),
        }
    }

    /// Borrows the `PVVEP07` `Struct3dTowerV3` auxiliary 3D geometric tracks (cofactor pocket,
    /// sequence-free 3D closure/H-bonds, break-aware `IndelSsClass`, `BioAssembly` 1 partner
    /// backbones, bounded GNM dynamics, and post-neural `Phys-ΔΔG`) as [`Pvvep07Struct3dExtra`].
    #[must_use]
    pub fn as_v5_extra(&self) -> Pvvep07Struct3dExtra<'_> {
        let l = self.coord_mask.len();
        let partners = (!self.partner_meta_u32.is_empty()
            && self.partner_coord_mask_u8.len() == self.partner_meta_u32.len()
            && self.partner_coords_n_ca_c_o_f32.len()
                == self.partner_meta_u32.len() * BACKBONE_COORD_FLOATS)
            .then_some(Pvvep07PartnerInput {
                coords_n_ca_c_o_f32: &self.partner_coords_n_ca_c_o_f32,
                coord_mask_u8: &self.partner_coord_mask_u8,
                partner_meta_u32: &self.partner_meta_u32,
            });
        Pvvep07Struct3dExtra {
            cofactor_class_mask_u16: self
                .cofactor_class_mask_u16
                .as_deref()
                .filter(|s| s.len() == l),
            cofactor_geom_f16: self
                .cofactor_geom_f16
                .as_deref()
                .filter(|s| s.len() == l * PVVEP07_NUM_COFACTOR_GEOM_CHANNELS),
            closure_3d_f16: (self.closure_3d_f16.len() == l * PVVEP07_NUM_CLOSURE_3D_CHANNELS)
                .then_some(self.closure_3d_f16.as_slice()),
            indel_ss_class_u8: (self.indel_ss_class_u8.len() == l)
                .then_some(self.indel_ss_class_u8.as_slice()),
            partners,
            gnm_dynamics_f16: self
                .gnm_dynamics_f16
                .as_deref()
                .filter(|s| s.len() == l * NUM_GNM_DYNAMICS_CHANNELS),
            phys_ddg_f16: self
                .phys_ddg_f16
                .as_deref()
                .filter(|s| s.len() == l * NUM_AA_CHANNELS),
        }
    }
}

/// Resolved 3D backbone plus optional `.p3d` chain metadata (`chain_id`, `states_3di`, `resolution`,
/// AA-agnostic `PV3DCOF2` pocket tracks) preserving bit-exact `PVVSHD01`/`PVVSHD02` parity without
/// breaking [`ResolvedBackbone`].
#[derive(Clone, Debug)]
pub struct ResolvedVepBackbone {
    pub backbone: ResolvedBackbone,
    pub p3d_chain_id: Option<P3dChainId>,
    pub states_3di: Option<Vec<State3Di>>,
    pub resolution_hundredths: u16,
    /// Optional chain-indexed AA-agnostic `PV3DCOF2` pocket tracks (populated for experimental `.p3d` chains).
    pub cofactor_pocket: Option<CofactorPocketTrack>,
}

/// Window-scoped Durbin et al. (1998) profile-HMM indel parameters hoisted in-memory in the
/// same single pass as [`OwnedPvvepPhyloMsa`], preserving explicit window-local MSA coverage
/// bounds `[cov_start..cov_end)` so partial-span `.a2m` alignments rebase columns accurately
/// and abstain on uncovered flanks (`INV-VEP-INDEL-HYBRID-1`).
#[derive(Clone, Debug)]
pub struct OwnedVepAnalyticalMsa {
    /// Per-column Durbin profiles covering `window_wt[cov_start..cov_end]`
    /// (`profiles.len() == cov_end - cov_start`).
    pub profiles: Vec<ColumnIndelProfile>,
    /// Inclusive 0-based start offset inside the window (`0 <= cov_start < cov_end <= win_len`).
    pub cov_start: usize,
    /// Exclusive 0-based end offset inside the window.
    pub cov_end: usize,
    /// Smooth MSA evolutionary precision `r_MSA in [0.0, 1.0]`.
    pub r_msa: f64,
}

/// Owned window-scoped 3D structural geometry for normal-length (`L <= MAX_VEP_SEQ_LEN`) hybrid
/// indel scoring (`INV-VEP-INDEL-HYBRID-1`).
#[derive(Clone, Debug)]
pub struct OwnedAnalyticalIndel3d {
    pub sites: Vec<Indel3dAtomSite>,
    pub wt_to_atom: Vec<Option<usize>>,
}

impl OwnedAnalyticalIndel3d {
    #[inline]
    #[must_use]
    pub fn as_bundle(&self) -> Indel3dBundle<'_> {
        Indel3dBundle {
            sites: &self.sites,
            wt_to_atom: &self.wt_to_atom,
        }
    }
}

/// Coherent full-fragment 3D structure with full-chain `DSSP`, `HSE_up/down`, `State3Di`, and
/// modality-pure `pLDDT` / resolution precomputed once at full-fragment scope, paired with a
/// fragment-owned monotonic `wt_to_frag_res` map (`len == wt.len()`).
///
/// Overlapping fragments retain independent coordinate frames and `wt_to_frag_res` tables so
/// disconnected rigid PDB or `.p3d` tiles are never merged into one 3D frame.
#[derive(Clone, Debug)]
pub struct ResolvedVepFragment {
    pub modality: PvvepStructureModality,
    pub resolution_hundredths: u16,
    pub p3d_chain_id: Option<P3dChainId>,
    pub atoms0: Vec<BackboneResidueAtoms>,
    pub atom_valid: Vec<bool>,
    pub dssp_3di_u8: Vec<u8>,
    pub hse_up_down: Vec<f32>,
    pub plddt: Option<Vec<f32>>,
    /// Precomputed full-fragment sequence-free `[n_frag * 5]` `f16` 3D closure & H-bond tracks.
    pub closure_3d_f16: Vec<u16>,
    /// Precomputed full-fragment sequence-free `[n_frag]` `u8` `IndelSsClass` | `ca_bridge_valid`.
    pub indel_ss_class_u8: Vec<u8>,
    /// Optional full-fragment chain-indexed AA-agnostic `PV3DCOF2` pocket tracks.
    pub cofactor_pocket: Option<CofactorPocketTrack>,
    /// Optional `BioAssembly` 1 partner backbone crop in the fragment's local coordinate frame.
    pub partner_crop: PartnerBackboneCrop,
    pub wt_to_frag_res: Vec<Option<u32>>,
    /// Precomputed full-fragment 3D indel geometry (`Some` only when requested for
    /// Legacy `PVVEP01` analytical 3D bundle on indel tracks and `PVVEP07` pure-3D prior bundle).
    pub indel_3d_sites: Option<Vec<Indel3dAtomSite>>,
}

/// Projected giant-protein window 3D payload returned by
/// [`ResolvedGiantVep3d::project_window_struct_3d_and_indel`].
pub struct ProjectedGiantWindow3d<'a> {
    pub struct_3d: OwnedPvvepStruct3d,
    pub p3d_chain_id: Option<P3dChainId>,
    pub indel_3d: Option<(&'a [Indel3dAtomSite], Vec<Option<usize>>)>,
}

/// Assay-level container of independent coherent structural fragments for giant-protein
/// (`wt.len() > MAX_VEP_SEQ_LEN`) window projection in $O(L_{\text{win}})$ time.
#[derive(Clone, Debug, Default)]
pub struct ResolvedGiantVep3d {
    pub fragments: Vec<ResolvedVepFragment>,
}

/// Single-pass delta visitor decoding centroid columns (`0..20` or `CENTROID_GAP_BYTE`) and
/// internal insertion open flags (`0` or `1` after column `c_pos - 1`).
struct ColAndInsVisitor<'a> {
    out_cols: &'a mut [u8],
    out_ins: &'a mut [u8],
    c_len: usize,
}

impl DeltaOpVisitor for ColAndInsVisitor<'_> {
    #[inline]
    fn on_header(
        &mut self,
        start_pos: usize,
        _op_count: usize,
        c_len: usize,
    ) -> anyhow::Result<ControlFlow<()>> {
        let fill_end = start_pos.min(c_len);
        self.out_cols[..fill_end].fill(CENTROID_GAP_BYTE);
        self.out_ins[..c_len].fill(0);
        Ok(ControlFlow::Continue(()))
    }

    #[inline]
    fn on_match(
        &mut self,
        c_pos: usize,
        run_len: usize,
        centroid: &[Residue],
    ) -> anyhow::Result<()> {
        let end = c_pos.saturating_add(run_len);
        let slice = centroid
            .get(c_pos..end)
            .ok_or_else(|| anyhow::anyhow!("Match out of bounds"))?;
        self.out_cols[c_pos..end].copy_from_slice(pvault_core::simd::residue_slice_as_u8(slice));
        Ok(())
    }

    #[inline]
    fn on_sub_step(&mut self, col: usize, ref_aa: Residue, rank: SubRank) -> anyhow::Result<()> {
        if col < self.c_len {
            self.out_cols[col] = decode_sub_rank(ref_aa, rank).as_u8();
        }
        Ok(())
    }

    #[inline]
    fn on_ins_start(&mut self, c_pos: usize, run_len: usize) -> anyhow::Result<()> {
        if run_len > 0 && c_pos > 0 && c_pos < self.c_len {
            self.out_ins[c_pos - 1] = 1;
        }
        Ok(())
    }

    #[inline]
    fn on_ins_step(&mut self, _c_pos: usize, _ins_aa: Residue) -> anyhow::Result<()> {
        Ok(())
    }

    #[inline]
    fn on_del(&mut self, c_pos: usize, run_len: usize, c_len: usize) -> anyhow::Result<()> {
        let end = c_pos.saturating_add(run_len);
        if end > c_len {
            anyhow::bail!("Delete out of bounds");
        }
        self.out_cols[c_pos..end].fill(CENTROID_GAP_BYTE);
        Ok(())
    }

    #[inline]
    fn on_finish(&mut self, final_c_pos: usize, _c_len: usize) -> anyhow::Result<()> {
        if final_c_pos < self.c_len {
            self.out_cols[final_c_pos..self.c_len].fill(CENTROID_GAP_BYTE);
        }
        Ok(())
    }
}

/// Single-pass rANS delta decode into dense centroid AA columns (`0..20` / gap) and insertion flags.
pub fn decode_delta_record_cols_and_ins(
    ctx: &DeltaDecodeContext<'_>,
    record: &[u8],
    out_cols: &mut [u8],
    out_ins: &mut [u8],
) -> anyhow::Result<()> {
    let frame = MemberFrameView::parse_unbounded(record)?;
    let c_len = ctx.centroid.len();
    let mut visitor = ColAndInsVisitor {
        out_cols: &mut out_cols[..c_len],
        out_ins: &mut out_ins[..c_len],
        c_len,
    };
    drive_rans_delta_visitor(ctx, frame.core_delta, &mut visitor)
}

/// Computes fractional amino-acid identity between `anchor_row` and `row` over mutually non-gap columns.
#[inline]
#[must_use]
pub fn compute_row_identity_to_anchor(anchor_row: &[u8], row: &[u8]) -> f32 {
    let mut shared = 0u32;
    let mut matches = 0u32;
    for (&a, &b) in anchor_row.iter().zip(row.iter()) {
        if a < FLAT_MSA_GAP_BYTE && b < FLAT_MSA_GAP_BYTE {
            shared += 1;
            if a == b {
                matches += 1;
            }
        }
    }
    if shared == 0 {
        0.0
    } else {
        (matches as f32) / (shared as f32)
    }
}

/// Deterministic `SplitMix64` PRNG step (Weyl gamma + avalanche) used for order-invariant homolog
/// permutation (`INV-VEP-TRAIN-INF-PARITY`).
#[inline]
#[must_use]
const fn splitmix64_step(x: u64) -> u64 {
    pvault_core::hash::splitmix64(x.wrapping_add(pvault_core::hash::SPLITMIX64_GAMMA))
}

/// Uniformly stride-samples up to `quota` member sequence IDs from `meta`, skipping `skip_seq_id`.
#[must_use]
pub fn stride_sample_member_ids(
    meta: &RawClusterMeta,
    skip_seq_id: Option<SeqId>,
    quota: usize,
) -> Vec<u32> {
    let total = meta.member_count as usize;
    if total == 0 || quota == 0 {
        return Vec::new();
    }
    let skip_raw = skip_seq_id.map(SeqId::get);
    let start_id = meta.first_seq_id;
    let take = total.min(quota.saturating_add(1));
    let mut out = Vec::with_capacity(take);
    for slot in 0..take {
        let rel = if total <= take {
            slot
        } else {
            (slot * total) / take
        };
        let Ok(rel_u32) = u32::try_from(rel) else {
            continue;
        };
        let raw_id = start_id.saturating_add(rel_u32);
        if Some(raw_id) == skip_raw {
            continue;
        }
        out.push(raw_id);
        if out.len() >= quota {
            break;
        }
    }
    out
}

/// Maps each centroid column index to its corresponding 0-based anchor [`ConstructPos0`]
/// (`None` if unmapped; `size_of::<Option<ConstructPos0>>() == 2`).
#[must_use]
pub fn build_centroid_to_anchor_map(
    anchor: &[Residue],
    centroid: &[Residue],
) -> Vec<Option<ConstructPos0>> {
    let mut c_to_q = vec![None; centroid.len()];
    if anchor == centroid {
        for (idx, slot) in c_to_q.iter_mut().enumerate() {
            *slot = ConstructPos0::try_from_usize(idx);
        }
        return c_to_q;
    }
    let proj = FrameProjection::<Construct, CentroidCol>::build(anchor, centroid);
    for q_idx in 0..anchor.len() {
        if let Some(q0) = ConstructPos0::try_from_usize(q_idx)
            && let Some(c0) = proj.project_0based(q0)
            && let Some(slot) = c_to_q.get_mut(usize::from(c0.get()))
        {
            *slot = Some(q0);
        }
    }
    c_to_q
}

/// Builds a deterministic Fisher-Yates permutation of homolog row indices `1..n_rows` seeded by
/// `seq_hash64`, matching `pvault-vep-train::phylo_msa` bit-for-bit.
#[must_use]
pub fn deterministic_homolog_permutation(n_rows: usize, seq_hash64: u64) -> Vec<usize> {
    let mut perm: Vec<usize> = (1..n_rows).collect();
    let mut rng = seq_hash64 ^ 0x517c_c1b7_2722_0a95;
    for i in (1..perm.len()).rev() {
        rng = splitmix64_step(rng);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "i + 1 <= MAX_VEP_POOL_ROWS = 512 fits in usize"
        )]
        let j = (rng as usize) % (i + 1);
        perm.swap(i, j);
    }
    perm
}

/// Populates bitmask column occupancy and selects up to `VEP_APC_MI_MAX_ACTIVE_COLS` active columns
/// sorted by column index (`INV-VEP-GRAPH-EDGES-1`).
pub fn build_active_mi_columns(
    msa: &[u8],
    n_rows: usize,
    l_cols: usize,
    scratch: &mut BitmaskMiScratch,
) {
    scratch.col_masks.clear();
    scratch
        .col_masks
        .resize(l_cols, [SampledRowBitmask::default(); 21]);
    for r in 0..n_rows {
        let row = &msa[r * l_cols..(r + 1) * l_cols];
        for (c, &aa) in row.iter().enumerate() {
            if aa < FLAT_MSA_GAP_BYTE {
                scratch.col_masks[c][usize::from(aa)].set(r);
                scratch.col_masks[c][20].set(r);
            }
        }
    }

    let min_occ = (n_rows / 4).max(4);
    let mut scored_cols: Vec<(f32, usize)> = Vec::new();
    for (c, masks) in scratch.col_masks.iter().enumerate() {
        let ng = masks[20].popcnt() as usize;
        if ng < min_occ {
            continue;
        }
        let mut distinct = 0u32;
        let mut h = 0.0f64;
        let inv_ng = 1.0 / (ng as f64);
        for slot in masks.iter().take(20) {
            let cnt = slot.popcnt();
            if cnt > 0 {
                distinct += 1;
                let p = f64::from(cnt) * inv_ng;
                h -= p * p.log2();
            }
        }
        if distinct >= 2 {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "Shannon entropy over 20 AAs is strictly in [0.0, log2(20) ~ 4.32]"
            )]
            scored_cols.push((h as f32, c));
        }
    }

    if scored_cols.len() > VEP_APC_MI_MAX_ACTIVE_COLS {
        scored_cols.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        scored_cols.truncate(VEP_APC_MI_MAX_ACTIVE_COLS);
    }
    scored_cols.sort_unstable_by_key(|&(_, c)| c);
    scratch.active_cols.clear();
    scratch
        .active_cols
        .extend(scored_cols.iter().map(|&(_, c)| c));
}

/// Evaluates pairwise coverage-damped mutual information across `scratch.active_cols` and returns
/// the global mean MI (`mean_mi`) for Average Product Correction.
pub fn compute_pairwise_damped_mi_matrix(scratch: &mut BitmaskMiScratch) -> f64 {
    let m = scratch.active_cols.len();
    let mut obs_masks: Vec<Vec<SampledRowBitmask>> = Vec::with_capacity(m);
    for &c in &scratch.active_cols {
        let mut v = Vec::with_capacity(8);
        for slot in scratch.col_masks[c].iter().take(20) {
            if !slot.is_empty() {
                v.push(*slot);
            }
        }
        obs_masks.push(v);
    }

    scratch.mi_flat.clear();
    scratch.mi_flat.resize(m * m, 0.0);
    scratch.row_sums.clear();
    scratch.row_sums.resize(m, 0.0);
    let c_log2_c = pvault_core::packed::c_log2_c_f64_lut();
    let lut_mask = c_log2_c.len() - 1;
    let kappa = MI_COVERAGE_DAMPING_KAPPA;
    let mut total_mi = 0.0f64;
    let mut pair_count = 0usize;

    for ia in 0..m {
        let col_a = scratch.active_cols[ia];
        let ng_a = scratch.col_masks[col_a][20];
        let obs_a = &obs_masks[ia];
        for ib in (ia + 1)..m {
            let col_b = scratch.active_cols[ib];
            if col_b - col_a < MIN_EPISTASIS_SEQ_SEP {
                continue;
            }
            let ng_b = scratch.col_masks[col_b][20];
            let n_ij = ng_a.and_popcnt(ng_b);
            if n_ij < 4 {
                continue;
            }
            let obs_b = &obs_masks[ib];
            let mut sum_ca = 0.0f64;
            for ma in obs_a {
                sum_ca += c_log2_c[(ma.and_popcnt(ng_b) as usize) & lut_mask];
            }
            let mut sum_cb = 0.0f64;
            for mb in obs_b {
                sum_cb += c_log2_c[(mb.and_popcnt(ng_a) as usize) & lut_mask];
            }
            let mut sum_cab = 0.0f64;
            for ma in obs_a {
                for mb in obs_b {
                    let cab = ma.and_popcnt(*mb) as usize;
                    if cab > 0 {
                        sum_cab += c_log2_c[cab & lut_mask];
                    }
                }
            }
            let nf = f64::from(n_ij);
            let raw_mi = ((sum_cab - sum_ca - sum_cb) / nf + nf.log2()).max(0.0);
            let damped = raw_mi * (nf / (nf + kappa));
            if damped > 0.0 {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "damped MI in bits is bounded in [0.0, log2(20) ~ 4.32]"
                )]
                let d_f32 = damped as f32;
                scratch.mi_flat[ia * m + ib] = d_f32;
                scratch.mi_flat[ib * m + ia] = d_f32;
                scratch.row_sums[ia] += damped;
                scratch.row_sums[ib] += damped;
                total_mi += damped;
                pair_count += 1;
            }
        }
    }

    let total_pairs = m.saturating_mul(m.saturating_sub(1)) / 2;
    if pair_count > 0 && total_pairs > 0 {
        total_mi / (total_pairs as f64)
    } else {
        0.0
    }
}

/// Appends one tier's top-`VEP_TOP_K_APCMI` APC-MI CSR edges (`f16` bits) into caller-owned buffers.
pub fn append_bitmask_apc_mi_csr(
    msa: &[u8],
    n_rows: usize,
    l_cols: usize,
    scratch: &mut BitmaskMiScratch,
    row_offsets_out: &mut Vec<u32>,
    edge_dst_out: &mut Vec<u16>,
    edge_val_f16_out: &mut Vec<u16>,
) {
    let edge_base = u32::try_from(edge_dst_out.len()).unwrap_or(u32::MAX);
    if n_rows < 4 || l_cols <= MIN_EPISTASIS_SEQ_SEP {
        row_offsets_out.extend(core::iter::repeat_n(edge_base, l_cols + 1));
        return;
    }

    build_active_mi_columns(msa, n_rows, l_cols, scratch);
    if scratch.active_cols.len() < 2 {
        row_offsets_out.extend(core::iter::repeat_n(edge_base, l_cols + 1));
        return;
    }

    let mean_mi = compute_pairwise_damped_mi_matrix(scratch);
    let m = scratch.active_cols.len();
    let inv_m_minus_1 = 1.0 / ((m.saturating_sub(1).max(1)) as f64);
    let mut col_to_active = vec![usize::MAX; l_cols];
    for (idx, &c) in scratch.active_cols.iter().enumerate() {
        col_to_active[c] = idx;
    }

    let mut top_buf: Vec<(f32, u16)> = Vec::with_capacity(m);
    for (c, &ia) in col_to_active.iter().enumerate() {
        let cur_off = u32::try_from(edge_dst_out.len()).unwrap_or(u32::MAX);
        row_offsets_out.push(cur_off);
        if ia == usize::MAX || mean_mi <= 0.0 {
            continue;
        }
        top_buf.clear();
        let mean_i = scratch.row_sums[ia] * inv_m_minus_1;
        for ib in 0..m {
            if ib == ia {
                continue;
            }
            let mi = f64::from(scratch.mi_flat[ia * m + ib]);
            if mi <= 0.0 {
                continue;
            }
            let mean_j = scratch.row_sums[ib] * inv_m_minus_1;
            let apc = mi - (mean_i * mean_j) / mean_mi;
            if apc > 1e-4 {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "APC-MI is bounded in (0, log2(20)] and active column index < 2048 fits in u16"
                )]
                top_buf.push((apc as f32, scratch.active_cols[ib] as u16));
            }
        }
        top_buf.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        top_buf.truncate(VEP_TOP_K_APCMI);
        for &(val, dst) in &top_buf {
            if usize::from(dst) != c && usize::from(dst) < l_cols {
                edge_dst_out.push(dst);
                edge_val_f16_out.push(f32_to_f16_bits(val));
            }
        }
    }
    let final_off = u32::try_from(edge_dst_out.len()).unwrap_or(u32::MAX);
    row_offsets_out.push(final_off);
}

/// Maps each `chain_seq` index onto its aligned `anchor` position (`None` if unaligned).
#[must_use]
pub fn project_chain_to_anchor(anchor: &[Residue], chain_seq: &[Residue]) -> Vec<Option<usize>> {
    let mut map = vec![None; chain_seq.len()];
    if anchor == chain_seq {
        for (i, slot) in map.iter_mut().enumerate() {
            *slot = Some(i);
        }
        return map;
    }
    let proj = FrameProjection::<Construct, Construct>::build(chain_seq, anchor);
    for (c_idx, slot) in map.iter_mut().enumerate().take(chain_seq.len()) {
        if let Some(c0) = ConstructPos0::try_from_usize(c_idx)
            && let Some(a0) = proj.project_0based(c0)
        {
            let ai = usize::from(a0.get());
            if ai < anchor.len() {
                *slot = Some(ai);
            }
        }
    }
    map
}

/// Computes canonical `DSSP` (`2-bit`) | `(State3Di-v2 << 2)` (`5-bit`) and `f16`-quantized
/// normalized `HSE_up`/`HSE_down` (`min(cnt, 32) / 32.0`) projected onto anchor frame `[0..l)`.
#[must_use]
pub fn compute_canonical_dssp_3di_hse_f16(
    l: usize,
    atoms: &[BackboneResidueAtoms],
    chain_residues: &[Residue],
    raw_gap_runs: &[pvault_3d::nerf::PolymerGapRun],
    precomputed_states_3di: Option<&[State3Di]>,
    map: &[Option<usize>],
    coord_mask_u8: &[u8],
) -> (Vec<u8>, Vec<u16>) {
    let gap_runs = canonicalize_polymer_gap_runs(raw_gap_runs, atoms.len());
    let dssp = compute_dssp_secondary_structure_with_gaps(atoms, Some(chain_residues), &gap_runs);
    let hse_up_down = compute_hse_up_down_counts(atoms);
    let computed_3di;
    let states_3di: &[State3Di] = match precomputed_states_3di {
        Some(s) if s.len() == atoms.len() => s,
        _ => {
            computed_3di = extract_3di_sequence_with_gaps(atoms, &gap_runs);
            &computed_3di
        }
    };

    let unmodeled_packed = pack_dssp_3di_u8(0, STATE3DI_UNMODELED_CODE);
    let mut dssp_3di = vec![unmodeled_packed; l];
    let mut hse_f16 = vec![0u16; l * 2];

    for (c_idx, &q_opt) in map.iter().enumerate() {
        let Some(q_idx) = q_opt else {
            continue;
        };
        if coord_mask_u8.get(q_idx).copied().unwrap_or(0) == 0 {
            continue;
        }
        let dssp_2bit = match dssp
            .states
            .get(c_idx)
            .copied()
            .unwrap_or(SecondaryStructure::Loop)
        {
            SecondaryStructure::Helix => 1u8,
            SecondaryStructure::Sheet => 2u8,
            SecondaryStructure::Loop | SecondaryStructure::Turn => 3u8,
        };
        let s3di_5bit = states_3di
            .get(c_idx)
            .map_or(STATE3DI_UNMODELED_CODE, |&s| (s as u8).min(20));
        dssp_3di[q_idx] = pack_dssp_3di_u8(dssp_2bit, s3di_5bit);

        let (up, down) = hse_up_down.get(c_idx).copied().unwrap_or((0, 0));
        let h_base = q_idx * 2;
        hse_f16[h_base] = f32_to_f16_bits(f32::from(up.min(32)) / 32.0);
        hse_f16[h_base + 1] = f32_to_f16_bits(f32::from(down.min(32)) / 32.0);
    }

    (dssp_3di, hse_f16)
}

/// Computes strictly sequence-free (`residues = None` backbone-only Kabsch–Sander) 3D closure,
/// circular variance, donor/acceptor H-bond counts, and break-aware `IndelSsClass` (+ `ca_bridge_valid`
/// bit 7) projected onto anchor frame `[0..l)`.
#[must_use]
pub fn compute_sequence_free_closure_and_indel_geom(
    l: usize,
    atoms: &[BackboneResidueAtoms],
    raw_gap_runs: &[PolymerGapRun],
    map: &[Option<usize>],
    coord_mask_u8: &[u8],
) -> ClosureAndIndelGeomTrack {
    let mut closure_3d_f16 = vec![0u16; l * PVVEP07_NUM_CLOSURE_3D_CHANNELS];
    let mut indel_ss_class_u8 = vec![0u8; l];
    if l == 0 || atoms.is_empty() {
        return ClosureAndIndelGeomTrack {
            closure_3d_f16,
            indel_ss_class_u8,
        };
    }

    // Single strictly sequence-free (`native_residues = None`) backbone-only Kabsch–Sander pass.
    let (base_geom, hbond_counts) = build_base_indel_3d_geom_with_hbonds(atoms, None, raw_gap_runs);
    let circular_variance = compute_circular_variance(atoms);

    for (c_idx, &q_opt) in map.iter().enumerate() {
        let Some(q_idx) = q_opt else {
            continue;
        };
        if q_idx >= l || coord_mask_u8.get(q_idx).copied().unwrap_or(0) == 0 {
            continue;
        }
        let Some(&geom) = base_geom.get(c_idx) else {
            continue;
        };

        let ca_bridge_dist_opt = if c_idx > 0 && c_idx + 1 < base_geom.len() {
            let prev = &base_geom[c_idx - 1];
            let next = &base_geom[c_idx + 1];
            if prev.chain_seg_id == next.chain_seg_id
                && is_finite_xyz(prev.ca_xyz)
                && is_finite_xyz(next.ca_xyz)
            {
                let d = dist(prev.ca_xyz, next.ca_xyz);
                d.is_finite().then_some(d)
            } else {
                None
            }
        } else {
            None
        };

        let (dist_norm, excess_norm, bridge_flag) = match ca_bridge_dist_opt {
            Some(d) => (
                (d / 10.0).clamp(0.0, 1.5),
                ((d - TRANS_PEPTIDE_CA_CONTOUR_A).max(0.0) / 6.0).clamp(0.0, 1.5),
                0x80u8,
            ),
            None => (0.0, 0.0, 0x00u8),
        };
        let cv_i = circular_variance
            .get(c_idx)
            .copied()
            .filter(|v| v.is_finite())
            .unwrap_or(0.0)
            .clamp(0.0, 1.0);
        let hb = hbond_counts.get(c_idx).copied().unwrap_or_default();
        let hb_don = (f32::from(hb.donor) / 2.0).clamp(0.0, 1.0);
        let hb_acc = (f32::from(hb.acceptor) / 2.0).clamp(0.0, 1.0);

        let base = q_idx * PVVEP07_NUM_CLOSURE_3D_CHANNELS;
        closure_3d_f16[base] = f32_to_f16_bits(dist_norm);
        closure_3d_f16[base + 1] = f32_to_f16_bits(excess_norm);
        closure_3d_f16[base + 2] = f32_to_f16_bits(cv_i);
        closure_3d_f16[base + 3] = f32_to_f16_bits(hb_don);
        closure_3d_f16[base + 4] = f32_to_f16_bits(hb_acc);
        indel_ss_class_u8[q_idx] = (geom.ss_class as u8) | bridge_flag;
    }

    ClosureAndIndelGeomTrack {
        closure_3d_f16,
        indel_ss_class_u8,
    }
}

/// Extracts vetted, strictly AA-identity-free `PV3DCOF2` pocket bitmasks and continuous geometry
/// (`min_dist_norm`, `donor_density_norm`) with multi-ligand OR / min-dist / max-donor aggregation.
#[must_use]
pub fn extract_aa_agnostic_cofactor_pocket<'a, I>(
    l: usize,
    entries: I,
    chain_to_anchor: &[Option<usize>],
) -> CofactorPocketTrack
where
    I: IntoIterator<Item = LigandContactEntry<'a>>,
{
    let mut class_mask_u16 = vec![0u16; l];
    let mut best_min_dist: Vec<Option<f32>> = vec![None; l];
    let mut best_donor_density = vec![0.0f32; l];

    for entry in entries {
        if !CofactorPocketBits::is_vetted_aa_agnostic_entry(entry.code, entry.chemistry) {
            continue;
        }
        let bits = CofactorPocketBits::from_vetted_entry(entry.code, entry.chemistry).bits();
        if bits == 0 {
            continue;
        }
        let dist_norm_opt = if entry.chemistry.min_dist_tenth_a == LIGAND_MIN_DIST_UNKNOWN {
            None
        } else {
            Some((f32::from(entry.chemistry.min_dist_tenth_a) / 60.0).clamp(0.0, 1.0))
        };
        let donor_density_norm =
            (f32::from(entry.chemistry.donor_atom_count) / 8.0).clamp(0.0, 1.0);

        for &c_pos in entry.contact_positions {
            if let Some(Some(q_idx)) = chain_to_anchor.get(usize::from(c_pos))
                && *q_idx < l
            {
                let qi = *q_idx;
                class_mask_u16[qi] |= bits;
                if let Some(d) = dist_norm_opt {
                    best_min_dist[qi] = Some(best_min_dist[qi].map_or(d, |cur| cur.min(d)));
                }
                if donor_density_norm > best_donor_density[qi] {
                    best_donor_density[qi] = donor_density_norm;
                }
            }
        }
    }

    let mut geom_f16 = vec![0u16; l * PVVEP07_NUM_COFACTOR_GEOM_CHANNELS];
    let mut has_any_cofactor = false;
    for i in 0..l {
        if class_mask_u16[i] != 0 {
            has_any_cofactor = true;
            let min_dist_norm = best_min_dist[i].unwrap_or(COFACTOR_UNKNOWN_DIST_FALLBACK_NORM);
            geom_f16[i * PVVEP07_NUM_COFACTOR_GEOM_CHANNELS] = f32_to_f16_bits(min_dist_norm);
            geom_f16[i * PVVEP07_NUM_COFACTOR_GEOM_CHANNELS + 1] =
                f32_to_f16_bits(best_donor_density[i]);
        }
    }

    CofactorPocketTrack {
        class_mask_u16,
        geom_f16,
        has_any_cofactor,
    }
}

fn project_cofactor_pocket_onto_anchor(
    l: usize,
    src_opt: Option<&CofactorPocketTrack>,
    map: &[Option<usize>],
) -> (Option<Vec<u16>>, Option<Vec<u16>>) {
    let Some(src) = src_opt else {
        return (None, None);
    };
    if !src.has_any_cofactor
        || src.class_mask_u16.len() < map.len()
        || src.geom_f16.len() < map.len() * PVVEP07_NUM_COFACTOR_GEOM_CHANNELS
    {
        return (None, None);
    }
    let mut class_mask = vec![0u16; l];
    let mut geom_f16 = vec![0u16; l * PVVEP07_NUM_COFACTOR_GEOM_CHANNELS];
    let mut any = false;
    for (c_idx, &q_opt) in map.iter().enumerate() {
        let Some(q_idx) = q_opt else {
            continue;
        };
        if q_idx >= l {
            continue;
        }
        let bits = src.class_mask_u16[c_idx];
        if bits == 0 {
            continue;
        }
        let src_g = c_idx * PVVEP07_NUM_COFACTOR_GEOM_CHANNELS;
        let dst_g = q_idx * PVVEP07_NUM_COFACTOR_GEOM_CHANNELS;
        if class_mask[q_idx] == 0 {
            class_mask[q_idx] = bits;
            geom_f16[dst_g] = src.geom_f16[src_g];
            geom_f16[dst_g + 1] = src.geom_f16[src_g + 1];
        } else {
            class_mask[q_idx] |= bits;
            let cur_d = f16_bits_to_f32(geom_f16[dst_g]);
            let new_d = f16_bits_to_f32(src.geom_f16[src_g]);
            if new_d < cur_d {
                geom_f16[dst_g] = src.geom_f16[src_g];
            }
            let cur_don = f16_bits_to_f32(geom_f16[dst_g + 1]);
            let new_don = f16_bits_to_f32(src.geom_f16[src_g + 1]);
            if new_don > cur_don {
                geom_f16[dst_g + 1] = src.geom_f16[src_g + 1];
            }
        }
        any = true;
    }
    if any {
        (Some(class_mask), Some(geom_f16))
    } else {
        (None, None)
    }
}

#[inline]
fn write_backbone_atoms_12(dst: &mut [f32], atom: &BackboneResidueAtoms) {
    dst[0..3].copy_from_slice(&atom.n);
    dst[3..6].copy_from_slice(&atom.ca);
    dst[6..9].copy_from_slice(&atom.c);
    dst[9..12].copy_from_slice(&atom.o);
}

#[inline]
fn backbone_atoms_finite(bb: &BackboneResidueAtoms) -> bool {
    bb.n.iter().all(|v| v.is_finite())
        && bb.ca.iter().all(|v| v.is_finite())
        && bb.c.iter().all(|v| v.is_finite())
        && bb.o.iter().all(|v| v.is_finite())
}

fn build_indel_3d_sites_for_backbone(
    bb: &ResolvedBackbone,
    wt: &[Residue],
    wt_to_atom: &[Option<usize>],
) -> Vec<Indel3dAtomSite> {
    let quality_track = PerResidue3dQuality::from_quality_q(bb.is_experimental, &bb.quality_q);
    let wt_tm_mask = build_tm_helix_mask(wt);
    let atom_tm_mask =
        project_seq_mask_to_atoms(wt_tm_mask.as_deref(), wt_to_atom, bb.atoms0.len());
    let mut atom_reliability = build_site_fusion_reliability_track(&SiteFusionTrackInput {
        atoms: &bb.atoms0,
        residues: Some(&bb.residues),
        gap_runs: &bb.gap_runs,
        quality: quality_track,
        tm_atom_mask: atom_tm_mask.as_deref(),
        atom_conservation: None,
    });
    if let Some(iface_mask) = bb.oligomer_interface_mask.as_deref() {
        overlay_oligomeric_interface_onto_reliability(iface_mask, &mut atom_reliability);
    }
    build_indel_3d_atom_sites(&Indel3dProfileInput {
        atoms: &bb.atoms0,
        native_residues: Some(&bb.residues),
        gap_runs: &bb.gap_runs,
        reliability: &atom_reliability,
        struct3d_ddg_nats: None,
    })
}

fn compute_v5_gnm_and_phys_ddg_f16(
    anchor: &[Residue],
    coord_n_ca_c_o: &[f32],
    coord_mask_u8: &[u8],
    hse_f16: &[u16],
    dssp_3di_u8: &[u8],
) -> (Option<Vec<u16>>, Option<Vec<u16>>) {
    let gnm_summary = compute_bounded_gnm_dynamics(coord_n_ca_c_o, coord_mask_u8);
    let gnm_dynamics_f16 = gnm_summary
        .has_gnm_dynamics
        .then_some(gnm_summary.gnm_dynamics_f16);
    let (phys_f16, has_phys) =
        compute_pure_physics_ddg_f16(anchor, coord_n_ca_c_o, coord_mask_u8, hse_f16, dssp_3di_u8);
    let phys_ddg_f16 = has_phys.then_some(phys_f16);
    (gnm_dynamics_f16, phys_ddg_f16)
}

struct ProjectedBackboneCoords {
    coord_n_ca_c_o: Vec<f32>,
    coord_mask: Vec<bool>,
    coord_mask_u8: Vec<u8>,
    plddt: Option<Vec<f32>>,
    wt_to_atom: Option<Vec<Option<usize>>>,
}

fn project_backbone_coords_onto_anchor(
    l: usize,
    bb: &ResolvedBackbone,
    map: &[Option<usize>],
    modality: PvvepStructureModality,
    build_indel_3d: bool,
) -> Option<ProjectedBackboneCoords> {
    let mut coord_n_ca_c_o = vec![0.0_f32; l * 12];
    let mut coord_mask = vec![false; l];
    let mut coord_mask_u8 = vec![0u8; l];
    let mut wt_to_atom = build_indel_3d.then(|| vec![None; l]);
    let quality = PerResidue3dQuality::from_quality_q(bb.is_experimental, &bb.quality_q);
    let mut plddt = (modality == PvvepStructureModality::AlphaFold).then(|| vec![0.0_f32; l]);

    let mut modeled_cnt = 0usize;
    for (c_idx, &q_opt) in map.iter().enumerate() {
        let Some(q_idx) = q_opt else {
            continue;
        };
        let atom = &bb.atoms0[c_idx];
        if !backbone_atoms_finite(atom) {
            continue;
        }
        write_backbone_atoms_12(&mut coord_n_ca_c_o[q_idx * 12..(q_idx + 1) * 12], atom);
        coord_mask[q_idx] = true;
        coord_mask_u8[q_idx] = 1;
        modeled_cnt += 1;
        if let Some(ref mut w2a) = wt_to_atom
            && w2a[q_idx].is_none()
        {
            w2a[q_idx] = Some(c_idx);
        }
        if let (Some(p_vec), PerResidue3dQuality::PredictedPlddt(qs)) = (plddt.as_mut(), quality)
            && let Some(&q_byte) = qs.get(c_idx)
        {
            p_vec[q_idx] = f16_bits_to_f32(f32_to_f16_bits(f32::from(q_byte)));
        }
    }
    (modeled_cnt > 0).then_some(ProjectedBackboneCoords {
        coord_n_ca_c_o,
        coord_mask,
        coord_mask_u8,
        plddt,
        wt_to_atom,
    })
}

fn build_vep_struct_3d_inner(
    anchor: &[Residue],
    resolved: &ResolvedVepBackbone,
    build_indel_3d: bool,
) -> Option<(OwnedPvvepStruct3d, Option<OwnedAnalyticalIndel3d>)> {
    let bb = &resolved.backbone;
    let l = anchor.len();
    if l == 0 || bb.atoms0.is_empty() || bb.atoms0.len() != bb.residues.len() {
        return None;
    }

    let map = project_chain_to_anchor(anchor, &bb.residues);
    let modality = if bb.is_experimental {
        PvvepStructureModality::Experimental
    } else {
        PvvepStructureModality::AlphaFold
    };
    let ProjectedBackboneCoords {
        coord_n_ca_c_o,
        coord_mask,
        coord_mask_u8,
        plddt,
        wt_to_atom,
    } = project_backbone_coords_onto_anchor(l, bb, &map, modality, build_indel_3d)?;

    let (dssp_3di_u8, hse_f16) = compute_canonical_dssp_3di_hse_f16(
        l,
        &bb.atoms0,
        &bb.residues,
        &bb.gap_runs,
        resolved.states_3di.as_deref(),
        &map,
        &coord_mask_u8,
    );
    let (gnm_dynamics_f16, phys_ddg_f16) = compute_v5_gnm_and_phys_ddg_f16(
        anchor,
        &coord_n_ca_c_o,
        &coord_mask_u8,
        &hse_f16,
        &dssp_3di_u8,
    );
    let hse_up_down: Vec<f32> = hse_f16.into_iter().map(f16_bits_to_f32).collect();
    let closure_geom = compute_sequence_free_closure_and_indel_geom(
        l,
        &bb.atoms0,
        &bb.gap_runs,
        &map,
        &coord_mask_u8,
    );
    let (cofactor_class_mask_u16, cofactor_geom_f16) =
        project_cofactor_pocket_onto_anchor(l, resolved.cofactor_pocket.as_ref(), &map);
    let partner_crop = bb
        .oligomer_partner_context
        .as_ref()
        .map_or_default(PartnerBackboneCrop::from_partner_context);
    let partner_coord_mask_u8 = vec![1u8; partner_crop.len()];
    let resolution_hundredths = if modality == PvvepStructureModality::Experimental {
        resolved.resolution_hundredths
    } else {
        0
    };
    let analytical_3d = wt_to_atom.map(|w2a| OwnedAnalyticalIndel3d {
        sites: build_indel_3d_sites_for_backbone(bb, anchor, &w2a),
        wt_to_atom: w2a,
    });

    Some((
        OwnedPvvepStruct3d {
            modality,
            resolution_hundredths,
            coord_n_ca_c_o,
            coord_mask,
            dssp_3di_u8,
            hse_up_down,
            plddt,
            closure_3d_f16: closure_geom.closure_3d_f16,
            indel_ss_class_u8: closure_geom.indel_ss_class_u8,
            cofactor_class_mask_u16,
            cofactor_geom_f16,
            partner_coords_n_ca_c_o_f32: partner_crop.coord_n_ca_c_o_f32,
            partner_coord_mask_u8,
            partner_meta_u32: partner_crop.meta_u32,
            gnm_dynamics_f16,
            phys_ddg_f16,
        },
        analytical_3d,
    ))
}

/// Generic precomputed 3D backbone input for [`build_vep_struct_3d_from_precomputed_cluster_3d`],
/// allowing `AuditSvc<S: VaultStorage>` to construct `OwnedPvvepStruct3d` + `OwnedAnalyticalIndel3d`
/// directly from its already-resolved 3D template with zero `LocalMmapStorage` coupling
/// (`INV-VEP-NO-DUP-SEARCH-1`).
#[derive(Clone, Debug)]
pub struct PrecomputedVepBackboneInput<'a> {
    pub residues: &'a [Residue],
    pub atoms0: &'a [BackboneResidueAtoms],
    pub gap_runs: &'a [PolymerGapRun],
    pub is_experimental: bool,
    pub quality_q: &'a [u8],
    pub states_3di: Option<&'a [State3Di]>,
    pub resolution_hundredths: u16,
    pub oligomer_interface_mask: Option<&'a [bool]>,
    pub oligomer_partner_context: Option<&'a PartnerBackboneContext>,
    pub cofactor_pocket: Option<&'a CofactorPocketTrack>,
}

/// Builds [`OwnedPvvepStruct3d`] and optional [`OwnedAnalyticalIndel3d`] directly from an
/// already-resolved 3D backbone without re-opening or re-searching `.p3d` (`INV-VEP-NO-DUP-SEARCH-1`).
#[must_use]
pub fn build_vep_struct_3d_from_precomputed_cluster_3d(
    anchor: &[Residue],
    input: &PrecomputedVepBackboneInput<'_>,
    build_indel_3d: bool,
) -> Option<(OwnedPvvepStruct3d, Option<OwnedAnalyticalIndel3d>)> {
    let resolved = ResolvedVepBackbone {
        backbone: ResolvedBackbone {
            residues: input.residues.to_vec(),
            atoms0: input.atoms0.to_vec(),
            gap_runs: input.gap_runs.to_vec(),
            is_experimental: input.is_experimental,
            quality_q: input.quality_q.to_vec(),
            oligomer_interface_mask: input.oligomer_interface_mask.map(<[bool]>::to_vec),
            oligomer_partner_context: input.oligomer_partner_context.cloned(),
        },
        p3d_chain_id: None,
        states_3di: input.states_3di.map(<[State3Di]>::to_vec),
        resolution_hundredths: input.resolution_hundredths,
        cofactor_pocket: input.cofactor_pocket.cloned(),
    };
    build_vep_struct_3d_inner(anchor, &resolved, build_indel_3d)
}

/// Builds an [`OwnedPvvepStruct3d`] projected onto `anchor` from a [`ResolvedVepBackbone`],
/// preserving modality purity (strictly zeroing `pLDDT` on experimental structures and passing
/// experimental resolution cleanly) and matching `PVVSHD01` `f16` feature quantization bit-for-bit.
#[must_use]
pub fn build_vep_struct_3d_from_backbone(
    anchor: &[Residue],
    resolved: &ResolvedVepBackbone,
) -> Option<OwnedPvvepStruct3d> {
    build_vep_struct_3d_inner(anchor, resolved, false).map(|(s, _)| s)
}

/// Builds both [`OwnedPvvepStruct3d`] and window-scoped [`OwnedAnalyticalIndel3d`] in a single
/// alignment pass for legacy `PVVEP01` hybrid indels and `PVVEP07` pure-3D prior on normal-length (`L <= MAX_VEP_SEQ_LEN`)
/// indel tracks (`INV-VEP-INDEL-HYBRID-1`).
#[must_use]
pub fn build_vep_struct_3d_and_indel_from_backbone(
    anchor: &[Residue],
    resolved: &ResolvedVepBackbone,
) -> Option<(OwnedPvvepStruct3d, OwnedAnalyticalIndel3d)> {
    let (s3d, a3d) = build_vep_struct_3d_inner(anchor, resolved, true)?;
    Some((s3d, a3d?))
}

fn resolved_vep_backbone_from_p3d_chain(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    cid: P3dChainId,
    chain: ResolvedP3dChain,
) -> Option<ResolvedVepBackbone> {
    let atoms0 = chain
        .ensemble
        .state0
        .reconstruct_full(&chain.residues)
        .ok()?;
    let n_res = atoms0.len();
    if n_res != chain.residues.len() {
        return None;
    }
    let resolution_hundredths = chain
        .resolution
        .map_or(0, pvault_core::types::ExperimentalResolution::hundredths);
    let states_3di = (chain.states_3di.len() == n_res).then_some(chain.states_3di);
    let is_experimental = chain.source.is_experimental();

    let (oligomer_interface_mask, oligomer_partner_context, cofactor_pocket) = if is_experimental {
        let max_total_residues = n_res.saturating_add(PVVEP07_MAX_PARTNER_RESIDUES);
        let (iface, partner) =
            match resolve_pv3dasm2_oligomer_context(p3d, cid, &atoms0, max_total_residues) {
                Some(ctx) => (ctx.interface_mask, ctx.partner_context),
                None => (None, None),
            };
        let identity_map: Vec<Option<usize>> = (0..n_res).map(Some).collect();
        let pocket = extract_aa_agnostic_cofactor_pocket(
            n_res,
            p3d.chain_ligand_entries_iter(cid),
            &identity_map,
        );
        (iface, partner, pocket.has_any_cofactor.then_some(pocket))
    } else {
        (None, None, None)
    };

    Some(ResolvedVepBackbone {
        backbone: ResolvedBackbone {
            residues: chain.residues,
            atoms0,
            gap_runs: chain.ensemble.state0.gap_runs,
            is_experimental,
            quality_q: chain.ensemble.state0.quality_q,
            oligomer_interface_mask,
            oligomer_partner_context,
        },
        p3d_chain_id: Some(cid),
        states_3di,
        resolution_hundredths,
        cofactor_pocket,
    })
}

fn chain_covers_anchor_enough(anchor: &[Residue], chain_seq: &[Residue]) -> bool {
    if anchor == chain_seq {
        return true;
    }
    let map = project_chain_to_anchor(anchor, chain_seq);
    let mapped = map.iter().filter(|m| m.is_some()).count();
    let denom = anchor.len().min(chain_seq.len()).max(1);
    mapped * 100 >= denom * 50
}

/// Resolves a `.p3d` backbone chain for `PVVEP01` inference using selector hints (`dms_id`,
/// `uniprot_id`), exact `SeqHash64`, and excised-domain fallback slicing while preserving
/// `P3dChainId`, `states_3di`, and `resolution_hundredths`.
#[must_use]
pub(super) fn resolve_p3d_vep_backbone(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    entry: &ManifestEntry,
    wt: &[Residue],
    max_residues: usize,
) -> Option<ResolvedVepBackbone> {
    if wt.is_empty() {
        return None;
    }
    let try_cid = |cid: P3dChainId, require_cov: bool| -> Option<ResolvedVepBackbone> {
        let chain = p3d.load_chain(cid).ok()?;
        if chain.residues.len() > max_residues {
            return None;
        }
        if require_cov && !chain_covers_anchor_enough(wt, &chain.residues) {
            return None;
        }
        resolved_vep_backbone_from_p3d_chain(p3d, cid, chain)
    };

    // 1. Direct selector match on `dms_id` (e.g., PDB chain ID like `1A7V_A`).
    if let Some(cid) = p3d.resolve_primary_chain_id_for_selector(&entry.dms_id)
        && let Some(res) = try_cid(cid, true)
    {
        return Some(res);
    }

    // 2. Exact `SeqHash64` join sorted by canonical chain priority.
    let target_len = u16::try_from(wt.len()).ok();
    let mut hash_cids = p3d.resolve_join(CrossTableJoinKey::BySeqHash(SeqHash64::compute(wt)));
    if !hash_cids.is_empty() {
        hash_cids.sort_by_key(|&cid| p3d.chain_priority_key(cid, target_len));
        for cid in hash_cids.into_iter().take(4) {
            if let Some(res) = try_cid(cid, false) {
                return Some(res);
            }
        }
    }

    // 3. Direct selector match on `UniProt_ID`.
    if let Some(ref ac) = entry.uniprot_id
        && let Some(cid) = p3d.resolve_primary_chain_id_for_selector(ac)
        && let Some(res) = try_cid(cid, true)
    {
        return Some(res);
    }

    // 4. Companion `.p1d` homology + excised-domain fallback slicing.
    resolve_p3d_backbone_with_excised_slicing(p3d, wt, max_residues).map(|bb| ResolvedVepBackbone {
        backbone: bb,
        p3d_chain_id: None,
        states_3di: None,
        resolution_hundredths: 0,
        cofactor_pocket: None,
    })
}

/// Resolves a standalone `.pdb`/`.cif` or `.p3d` backbone for a `PVVEP01` / `PVVEP02` assay,
/// respecting `skip_3d` (strictly returning `None` without opening any 3D file).
#[must_use]
pub(super) fn resolve_vep_assay_backbone(
    cfg: &DmsScoreConfig,
    vaults: &DmsVaultBundle,
    entry: &ManifestEntry,
    wt: &[Residue],
    max_residues: usize,
    skip_3d: bool,
) -> Option<ResolvedVepBackbone> {
    if skip_3d {
        return None;
    }
    match cfg.mode {
        DmsScoringMode::Standalone => {
            load_manifest_standalone_pdb_backbone(cfg, entry, Some(wt), max_residues).map(|bb| {
                ResolvedVepBackbone {
                    backbone: bb,
                    p3d_chain_id: None,
                    states_3di: None,
                    resolution_hundredths: 0,
                    cofactor_pocket: None,
                }
            })
        }
        DmsScoringMode::Vault => {
            let p3d = vaults.p3d.as_deref()?;
            resolve_p3d_vep_backbone(p3d, entry, wt, max_residues)
        }
    }
}

const GIANT_ALIGN_KMER_LEN: usize = 5;
const GIANT_ALIGN_MAX_KMER_OCC: u16 = 32;
const GIANT_ALIGN_MATCH_SCORE: i32 = 2;
const GIANT_ALIGN_MISMATCH_PENALTY: i32 = 3;
const GIANT_ALIGN_X_DROP: i32 = 12;
const GIANT_ALIGN_MIN_MATCHED_RESIDUES: usize = 16;
const GIANT_ALIGN_MIN_IDENTITY_PCT: usize = 85;
const GIANT_ALIGN_MAX_ANCHORS: usize = 4_096;
const GIANT_ALIGN_CHAIN_LOOKBACK: usize = 64;
const GIANT_ALIGN_TOP_PREDS: usize = 8;
const GIANT_ALIGN_GAP_OPEN_PENALTY: i32 = 8;
const GIANT_ALIGN_MAX_JUNCTION_OVERLAP: usize = 16;
const GIANT_P3D_MAX_FRAGMENTS: usize = 16;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct CollinearAnchor {
    wt_start: usize,
    frag_start: usize,
    len: usize,
    score: i32,
}

impl CollinearAnchor {
    #[inline]
    const fn wt_end(self) -> usize {
        self.wt_start + self.len
    }

    #[inline]
    const fn frag_end(self) -> usize {
        self.frag_start + self.len
    }

    #[inline]
    fn diag(self) -> i64 {
        let w = i64::try_from(self.wt_start).unwrap_or(i64::MAX);
        let f = i64::try_from(self.frag_start).unwrap_or(i64::MAX);
        w - f
    }
}

#[inline]
fn encode_canonical_kmer5(seq: &[Residue], start: usize) -> Option<u32> {
    let mut code = 0u32;
    for r in seq.get(start..start + GIANT_ALIGN_KMER_LEN)? {
        let aa = r.as_u8();
        if aa >= 20 {
            return None;
        }
        code = (code << 5) | u32::from(aa);
    }
    Some(code)
}

fn build_wt_kmer5_index(wt: &[Residue]) -> (HashMap<u32, (u32, u16)>, Vec<u32>) {
    let mut next = vec![u32::MAX; wt.len()];
    let mut index: HashMap<u32, (u32, u16)> = HashMap::with_capacity(wt.len());
    if wt.len() < GIANT_ALIGN_KMER_LEN {
        return (index, next);
    }
    let n_kmers = wt.len() - GIANT_ALIGN_KMER_LEN + 1;
    for (w_pos, next_slot) in next.iter_mut().enumerate().take(n_kmers) {
        let Some(code) = encode_canonical_kmer5(wt, w_pos) else {
            continue;
        };
        let Ok(w_u32) = u32::try_from(w_pos) else {
            break;
        };
        index
            .entry(code)
            .and_modify(|(head, cnt)| {
                if *cnt < GIANT_ALIGN_MAX_KMER_OCC {
                    *next_slot = *head;
                    *head = w_u32;
                    *cnt += 1;
                } else {
                    *cnt = u16::MAX;
                }
            })
            .or_insert((w_u32, 1));
    }
    (index, next)
}

fn extend_ungapped_xdrop_anchor(
    wt: &[Residue],
    frag: &[Residue],
    w_seed: usize,
    f_seed: usize,
    min_f: usize,
) -> CollinearAnchor {
    let mut f = f_seed;
    let mut w = w_seed;
    let mut cur_s = 0i32;
    let mut best_left_s = 0i32;
    let mut best_left = f_seed;
    while f > min_f && w > 0 {
        f -= 1;
        w -= 1;
        if wt[w] == frag[f] && wt[w].as_u8() < 20 {
            cur_s += GIANT_ALIGN_MATCH_SCORE;
            if cur_s > best_left_s {
                best_left_s = cur_s;
                best_left = f;
            }
        } else {
            cur_s -= GIANT_ALIGN_MISMATCH_PENALTY;
            if best_left_s - cur_s > GIANT_ALIGN_X_DROP {
                break;
            }
        }
    }

    let seed_end_f = f_seed + GIANT_ALIGN_KMER_LEN;
    let mut rf = seed_end_f;
    let mut rw = w_seed + GIANT_ALIGN_KMER_LEN;
    cur_s = 0;
    let mut best_right_s = 0i32;
    let mut best_right = seed_end_f;
    while rf < frag.len() && rw < wt.len() {
        if wt[rw] == frag[rf] && wt[rw].as_u8() < 20 {
            cur_s += GIANT_ALIGN_MATCH_SCORE;
            if cur_s > best_right_s {
                best_right_s = cur_s;
                best_right = rf + 1;
            }
        } else {
            cur_s -= GIANT_ALIGN_MISMATCH_PENALTY;
            if best_right_s - cur_s > GIANT_ALIGN_X_DROP {
                break;
            }
        }
        rf += 1;
        rw += 1;
    }

    let wt_start = w_seed - (f_seed - best_left);
    let len = best_right - best_left;
    let seed_score = i32::try_from(GIANT_ALIGN_KMER_LEN).unwrap_or(5) * GIANT_ALIGN_MATCH_SCORE;
    CollinearAnchor {
        wt_start,
        frag_start: best_left,
        len,
        score: seed_score
            .saturating_add(best_left_s)
            .saturating_add(best_right_s),
    }
}

fn extract_collinear_anchors(wt: &[Residue], frag: &[Residue]) -> Vec<CollinearAnchor> {
    if wt.len() < GIANT_ALIGN_KMER_LEN || frag.len() < GIANT_ALIGN_KMER_LEN {
        return Vec::new();
    }
    let (index, next) = build_wt_kmer5_index(wt);
    let mut diag_covered_end: HashMap<i64, usize> = HashMap::new();
    let mut anchors = Vec::new();

    for f_pos in 0..=frag.len() - GIANT_ALIGN_KMER_LEN {
        let Some(code) = encode_canonical_kmer5(frag, f_pos) else {
            continue;
        };
        let Some(&(head, cnt)) = index.get(&code) else {
            continue;
        };
        if cnt == u16::MAX {
            continue;
        }
        let mut w_cur = head;
        while w_cur != u32::MAX {
            let w_pos = w_cur as usize;
            let diag =
                i64::try_from(w_pos).unwrap_or(i64::MAX) - i64::try_from(f_pos).unwrap_or(i64::MAX);
            let covered_end = diag_covered_end.get(&diag).copied().unwrap_or(0);
            if f_pos >= covered_end {
                let anchor = extend_ungapped_xdrop_anchor(wt, frag, w_pos, f_pos, covered_end);
                diag_covered_end.insert(diag, anchor.frag_end());
                anchors.push(anchor);
            }
            w_cur = next[w_pos];
        }
    }

    if anchors.len() > GIANT_ALIGN_MAX_ANCHORS {
        anchors.sort_unstable_by(|a, b| {
            b.score
                .cmp(&a.score)
                .then_with(|| a.frag_start.cmp(&b.frag_start))
                .then_with(|| a.wt_start.cmp(&b.wt_start))
        });
        anchors.truncate(GIANT_ALIGN_MAX_ANCHORS);
    }
    anchors.sort_unstable_by(|a, b| {
        a.frag_start
            .cmp(&b.frag_start)
            .then_with(|| a.wt_start.cmp(&b.wt_start))
            .then_with(|| b.len.cmp(&a.len))
    });
    anchors.dedup_by(|a, b| {
        a.frag_start == b.frag_start && a.wt_start == b.wt_start && a.len == b.len
    });
    anchors
}

fn chain_collinear_anchors(anchors: &[CollinearAnchor]) -> Vec<usize> {
    let m = anchors.len();
    if m == 0 {
        return Vec::new();
    }
    let mut dp = vec![0i32; m];
    let mut prev: Vec<Option<usize>> = vec![None; m];
    let mut top_preds: Vec<(i32, i64, usize)> = Vec::with_capacity(GIANT_ALIGN_TOP_PREDS + 1);

    let consider_pred =
        |j: usize, i: usize, dp_i: i32, best_dp: &mut i32, best_prev: &mut Option<usize>| {
            let a_i = anchors[i];
            let a_j = anchors[j];
            if a_i.frag_start >= a_j.frag_start
                || a_i.wt_start >= a_j.wt_start
                || a_i.frag_end() >= a_j.frag_end()
                || a_i.wt_end() >= a_j.wt_end()
            {
                return;
            }
            let ov_f = a_i.frag_end().saturating_sub(a_j.frag_start);
            let ov_w = a_i.wt_end().saturating_sub(a_j.wt_start);
            let ov = ov_f.max(ov_w);
            if ov > GIANT_ALIGN_MAX_JUNCTION_OVERLAP || ov >= a_j.len || ov >= a_i.len {
                return;
            }
            let trim_pen = i32::try_from(ov)
                .unwrap_or(i32::MAX)
                .saturating_mul(GIANT_ALIGN_MATCH_SCORE);
            let eff_score = a_j.score.saturating_sub(trim_pen);
            if eff_score <= 0 {
                return;
            }
            let delta_diag = a_j.diag().abs_diff(a_i.diag());
            let jump_pen = if delta_diag == 0 {
                0
            } else {
                let log_pen = i32::try_from(delta_diag.ilog2().min(8)).unwrap_or(8);
                GIANT_ALIGN_GAP_OPEN_PENALTY + log_pen
            };
            let cand = dp_i.saturating_add(eff_score).saturating_sub(jump_pen);
            if cand > *best_dp {
                *best_dp = cand;
                *best_prev = Some(i);
            }
        };

    let mut best_end = 0usize;
    let mut best_total = i32::MIN;
    for j in 0..m {
        let mut best_dp = anchors[j].score;
        let mut best_prev = None;
        let lo = j.saturating_sub(GIANT_ALIGN_CHAIN_LOOKBACK);
        for (i, &dp_i) in dp.iter().enumerate().take(j).skip(lo) {
            consider_pred(j, i, dp_i, &mut best_dp, &mut best_prev);
        }
        for &(_, _, i) in &top_preds {
            if i < lo {
                consider_pred(j, i, dp[i], &mut best_dp, &mut best_prev);
            }
        }
        dp[j] = best_dp;
        prev[j] = best_prev;
        if best_dp > best_total {
            best_total = best_dp;
            best_end = j;
        }

        let diag_j = anchors[j].diag();
        if let Some(slot) = top_preds.iter_mut().find(|(_, d, _)| *d == diag_j) {
            if best_dp > slot.0 {
                *slot = (best_dp, diag_j, j);
            }
        } else {
            top_preds.push((best_dp, diag_j, j));
            if top_preds.len() > GIANT_ALIGN_TOP_PREDS {
                top_preds.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.2.cmp(&b.2)));
                top_preds.truncate(GIANT_ALIGN_TOP_PREDS);
            }
        }
    }

    let mut chain = Vec::new();
    let mut cur = Some(best_end);
    while let Some(idx) = cur {
        chain.push(idx);
        cur = prev[idx];
    }
    chain.reverse();
    chain
}

/// Linear-time ($O(L_{\text{wt}} + L_{\text{frag}})$) k-mer-seeded strictly monotonic collinear
/// multi-anchor chainer mapping 0-based `wt` positions onto fragment residue indices, bridging
/// internal missing-density loops (`PolymerGapRun` jumps) and enforcing `>= 0.85` aligned identity
/// and `>= 16` matched residues without $O(L_{\text{wt}} \cdot L_{\text{frag}})$ Gotoh DP.
#[must_use]
pub fn align_fragment_to_wt_collinear(
    wt: &[Residue],
    frag: &[Residue],
) -> Option<Vec<Option<u32>>> {
    if wt.len() < GIANT_ALIGN_MIN_MATCHED_RESIDUES || frag.len() < GIANT_ALIGN_MIN_MATCHED_RESIDUES
    {
        return None;
    }

    // Fast path: exact prefix match (e.g., full-length or N-terminal partial-length AFDB PDBs).
    if frag.len() <= wt.len() && &wt[..frag.len()] == frag {
        let canonical_matches = frag.iter().filter(|r| r.as_u8() < 20).count();
        if canonical_matches >= GIANT_ALIGN_MIN_MATCHED_RESIDUES
            && canonical_matches * 100 >= frag.len() * GIANT_ALIGN_MIN_IDENTITY_PCT
        {
            let mut map = vec![None; wt.len()];
            for (idx, slot) in map.iter_mut().enumerate().take(frag.len()) {
                *slot = u32::try_from(idx).ok();
            }
            return Some(map);
        }
    }

    let anchors = extract_collinear_anchors(wt, frag);
    if anchors.is_empty() {
        return None;
    }
    let chain = chain_collinear_anchors(&anchors);
    if chain.is_empty() {
        return None;
    }

    let mut wt_to_frag = vec![None; wt.len()];
    let mut cursor_wt = 0usize;
    let mut cursor_frag = 0usize;
    let mut aligned_total = 0usize;
    let mut identical_total = 0usize;

    for anchor_idx in chain {
        let anchor = anchors[anchor_idx];
        let skip = cursor_wt
            .saturating_sub(anchor.wt_start)
            .max(cursor_frag.saturating_sub(anchor.frag_start));
        if skip >= anchor.len {
            continue;
        }
        for k in skip..anchor.len {
            let w_i = anchor.wt_start + k;
            let f_i = anchor.frag_start + k;
            let Ok(f_u32) = u32::try_from(f_i) else {
                return None;
            };
            wt_to_frag[w_i] = Some(f_u32);
            aligned_total += 1;
            if wt[w_i] == frag[f_i] && wt[w_i].as_u8() < 20 {
                identical_total += 1;
            }
        }
        cursor_wt = anchor.wt_end();
        cursor_frag = anchor.frag_end();
    }

    if aligned_total < GIANT_ALIGN_MIN_MATCHED_RESIDUES
        || identical_total * 100 < aligned_total * GIANT_ALIGN_MIN_IDENTITY_PCT
    {
        return None;
    }

    Some(wt_to_frag)
}

/// Precomputes full-fragment `DSSP`, `HSE_up/down`, `State3Di`, and modality-pure `pLDDT` /
/// resolution once over a coherent fragment and aligns it onto `wt` via linear-time collinear
/// multi-anchor chaining (`align_fragment_to_wt_collinear`), optionally also precomputing
/// full-fragment [`Indel3dAtomSite`] geometry (`build_indel_3d = true`, used strictly by
/// legacy `PVVEP01` hybrid indels and `PVVEP07` pure-3D prior on indel tracks so giant windows incur zero re-DSSP boundary
/// corruption and substitution tracks incur `0 ms` overhead).
#[must_use]
pub fn build_resolved_vep_fragment_with_indel_3d(
    wt: &[Residue],
    resolved: &ResolvedVepBackbone,
    build_indel_3d: bool,
) -> Option<ResolvedVepFragment> {
    let bb = &resolved.backbone;
    let n_frag = bb.atoms0.len();
    if wt.is_empty() || n_frag == 0 || bb.residues.len() != n_frag {
        return None;
    }

    let wt_to_frag_res = align_fragment_to_wt_collinear(wt, &bb.residues)?;
    let atom_valid: Vec<bool> = bb.atoms0.iter().map(backbone_atoms_finite).collect();
    let has_any_valid = wt_to_frag_res
        .iter()
        .any(|opt| opt.is_some_and(|fi| atom_valid.get(fi as usize).copied().unwrap_or(false)));
    if !has_any_valid {
        return None;
    }

    let modality = if bb.is_experimental {
        PvvepStructureModality::Experimental
    } else {
        PvvepStructureModality::AlphaFold
    };
    let resolution_hundredths = if modality == PvvepStructureModality::Experimental {
        resolved.resolution_hundredths
    } else {
        0
    };

    let atom_valid_u8: Vec<u8> = atom_valid.iter().map(|&v| u8::from(v)).collect();
    let identity_map: Vec<Option<usize>> = (0..n_frag).map(Some).collect();
    let (dssp_3di_u8, hse_f16) = compute_canonical_dssp_3di_hse_f16(
        n_frag,
        &bb.atoms0,
        &bb.residues,
        &bb.gap_runs,
        resolved.states_3di.as_deref(),
        &identity_map,
        &atom_valid_u8,
    );
    let hse_up_down: Vec<f32> = hse_f16.into_iter().map(f16_bits_to_f32).collect();

    let quality = PerResidue3dQuality::from_quality_q(bb.is_experimental, &bb.quality_q);
    let plddt = (modality == PvvepStructureModality::AlphaFold).then(|| {
        let mut p_vec = vec![0.0_f32; n_frag];
        if let PerResidue3dQuality::PredictedPlddt(qs) = quality {
            for (c_idx, dst) in p_vec.iter_mut().enumerate() {
                if atom_valid[c_idx]
                    && let Some(&q_byte) = qs.get(c_idx)
                {
                    *dst = f16_bits_to_f32(f32_to_f16_bits(f32::from(q_byte)));
                }
            }
        }
        p_vec
    });

    let closure_geom = compute_sequence_free_closure_and_indel_geom(
        n_frag,
        &bb.atoms0,
        &bb.gap_runs,
        &identity_map,
        &atom_valid_u8,
    );
    let cofactor_pocket = resolved
        .cofactor_pocket
        .as_ref()
        .filter(|p| {
            p.has_any_cofactor
                && p.class_mask_u16.len() == n_frag
                && p.geom_f16.len() == n_frag * PVVEP07_NUM_COFACTOR_GEOM_CHANNELS
        })
        .cloned();
    let partner_crop = bb
        .oligomer_partner_context
        .as_ref()
        .map_or_default(PartnerBackboneCrop::from_partner_context);

    let indel_3d_sites = build_indel_3d.then(|| {
        let wt_to_atom_full: Vec<Option<usize>> = wt_to_frag_res
            .iter()
            .map(|opt| {
                opt.and_then(|fi| {
                    let i = fi as usize;
                    atom_valid.get(i).copied().unwrap_or(false).then_some(i)
                })
            })
            .collect();
        build_indel_3d_sites_for_backbone(bb, wt, &wt_to_atom_full)
    });

    Some(ResolvedVepFragment {
        modality,
        resolution_hundredths,
        p3d_chain_id: resolved.p3d_chain_id,
        atoms0: bb.atoms0.clone(),
        atom_valid,
        dssp_3di_u8,
        hse_up_down,
        plddt,
        closure_3d_f16: closure_geom.closure_3d_f16,
        indel_ss_class_u8: closure_geom.indel_ss_class_u8,
        cofactor_pocket,
        partner_crop,
        wt_to_frag_res,
        indel_3d_sites,
    })
}

/// Precomputes full-fragment `DSSP`, `HSE_up/down`, `State3Di`, and modality-pure `pLDDT` /
/// resolution once over a coherent fragment and aligns it onto `wt` via linear-time collinear
/// multi-anchor chaining (`align_fragment_to_wt_collinear`).
#[must_use]
pub fn build_resolved_vep_fragment(
    wt: &[Residue],
    resolved: &ResolvedVepBackbone,
) -> Option<ResolvedVepFragment> {
    build_resolved_vep_fragment_with_indel_3d(wt, resolved, false)
}

fn project_fragment_cofactor_window(
    frag_cof_opt: Option<&CofactorPocketTrack>,
    win_map: &[Option<u32>],
    atom_valid: &[bool],
) -> (Option<Vec<u16>>, Option<Vec<u16>>) {
    let Some(src) = frag_cof_opt else {
        return (None, None);
    };
    if !src.has_any_cofactor {
        return (None, None);
    }
    let win_len = win_map.len();
    let mut dst_mask = vec![0u16; win_len];
    let mut dst_geom = vec![0u16; win_len * PVVEP07_NUM_COFACTOR_GEOM_CHANNELS];
    let mut any = false;
    for (local_i, &mapped_opt) in win_map.iter().enumerate() {
        let Some(frag_idx_u32) = mapped_opt else {
            continue;
        };
        let frag_idx = frag_idx_u32 as usize;
        if !atom_valid.get(frag_idx).copied().unwrap_or(false) {
            continue;
        }
        let bits = src.class_mask_u16.get(frag_idx).copied().unwrap_or(0);
        if bits != 0 {
            dst_mask[local_i] = bits;
            let sg = frag_idx * PVVEP07_NUM_COFACTOR_GEOM_CHANNELS;
            let dg = local_i * PVVEP07_NUM_COFACTOR_GEOM_CHANNELS;
            dst_geom[dg] = src.geom_f16[sg];
            dst_geom[dg + 1] = src.geom_f16[sg + 1];
            any = true;
        }
    }
    if any {
        (Some(dst_mask), Some(dst_geom))
    } else {
        (None, None)
    }
}

impl ResolvedGiantVep3d {
    /// Selects the single coherent fragment with maximum valid finite-atom coverage over `[ws..we)`,
    /// breaking ties deterministically by manifest order. Returns `(fragment_index, valid_count)`.
    #[must_use]
    pub fn select_best_fragment_index(&self, ws: usize, we: usize) -> Option<(usize, usize)> {
        if ws >= we {
            return None;
        }
        let mut best: Option<(usize, usize)> = None;
        for (f_idx, frag) in self.fragments.iter().enumerate() {
            if we > frag.wt_to_frag_res.len() {
                continue;
            }
            let cov = frag.wt_to_frag_res[ws..we]
                .iter()
                .filter(|opt| {
                    opt.is_some_and(|fi| frag.atom_valid.get(fi as usize).copied().unwrap_or(false))
                })
                .count();
            if cov > best.map_or(0, |(_, c)| c) {
                best = Some((f_idx, cov));
            }
        }
        best
    }

    /// Projects the single highest-coverage coherent fragment onto giant window `[ws..we)`
    /// (`we - ws <= MAX_VEP_SEQ_LEN`) in $O(L_{\text{win}})$ time directly from precomputed
    /// full-fragment coordinates, `DSSP`, `HSE_up/down`, `State3Di`, and `pLDDT`, optionally also
    /// returning borrowed full-fragment [`Indel3dAtomSite`] geometry + window-local `wt_to_atom`
    /// with zero per-window Gotoh DP and zero truncated-slice DSSP recomputation.
    #[must_use]
    pub fn project_window_struct_3d_and_indel(
        &self,
        ws: usize,
        we: usize,
        win_wt: &[Residue],
    ) -> Option<ProjectedGiantWindow3d<'_>> {
        let win_len = we.checked_sub(ws)?;
        if win_len == 0 || win_len > MAX_VEP_SEQ_LEN || win_wt.len() != win_len {
            return None;
        }
        let (best_idx, _) = self.select_best_fragment_index(ws, we)?;
        let frag = self.fragments.get(best_idx)?;

        let mut coord_n_ca_c_o = vec![0.0_f32; win_len * 12];
        let mut coord_mask = vec![false; win_len];
        let mut dssp_3di_u8 = vec![pack_dssp_3di_u8(0, STATE3DI_UNMODELED_CODE); win_len];
        let mut hse_up_down = vec![0.0_f32; win_len * 2];
        let mut plddt =
            (frag.modality == PvvepStructureModality::AlphaFold).then(|| vec![0.0_f32; win_len]);
        let mut closure_3d_f16 = vec![0u16; win_len * PVVEP07_NUM_CLOSURE_3D_CHANNELS];
        let mut indel_ss_class_u8 = vec![0u8; win_len];
        let mut win_wt_to_atom = frag.indel_3d_sites.is_some().then(|| vec![None; win_len]);

        for (local_i, &mapped_opt) in frag.wt_to_frag_res[ws..we].iter().enumerate() {
            let Some(frag_idx_u32) = mapped_opt else {
                continue;
            };
            let frag_idx = frag_idx_u32 as usize;
            if !frag.atom_valid.get(frag_idx).copied().unwrap_or(false) {
                continue;
            }
            write_backbone_atoms_12(
                &mut coord_n_ca_c_o[local_i * 12..(local_i + 1) * 12],
                &frag.atoms0[frag_idx],
            );
            coord_mask[local_i] = true;
            dssp_3di_u8[local_i] = frag.dssp_3di_u8[frag_idx];
            hse_up_down[local_i * 2] = frag.hse_up_down[frag_idx * 2];
            hse_up_down[local_i * 2 + 1] = frag.hse_up_down[frag_idx * 2 + 1];
            if let (Some(dst_p), Some(src_p)) = (plddt.as_mut(), frag.plddt.as_deref()) {
                dst_p[local_i] = src_p[frag_idx];
            }
            let src_cl = frag_idx * PVVEP07_NUM_CLOSURE_3D_CHANNELS;
            let dst_cl = local_i * PVVEP07_NUM_CLOSURE_3D_CHANNELS;
            if src_cl + PVVEP07_NUM_CLOSURE_3D_CHANNELS <= frag.closure_3d_f16.len() {
                closure_3d_f16[dst_cl..dst_cl + PVVEP07_NUM_CLOSURE_3D_CHANNELS].copy_from_slice(
                    &frag.closure_3d_f16[src_cl..src_cl + PVVEP07_NUM_CLOSURE_3D_CHANNELS],
                );
            }
            if let Some(&ss) = frag.indel_ss_class_u8.get(frag_idx) {
                indel_ss_class_u8[local_i] = ss;
            }
            if let Some(ref mut w2a) = win_wt_to_atom {
                w2a[local_i] = Some(frag_idx);
            }
        }

        let (cofactor_class_mask_u16, cofactor_geom_f16) = project_fragment_cofactor_window(
            frag.cofactor_pocket.as_ref(),
            &frag.wt_to_frag_res[ws..we],
            &frag.atom_valid,
        );
        let win_partners = if frag.partner_crop.is_empty() {
            PartnerBackboneCrop::default()
        } else {
            frag.partner_crop.filter_within_ca_cutoff(
                &coord_n_ca_c_o,
                &coord_mask,
                PVVEP07_DEFAULT_PARTNER_CUTOFF_ANGSTROM,
            )
        };
        let partner_coord_mask_u8 = vec![1u8; win_partners.len()];
        let coord_mask_u8: Vec<u8> = coord_mask.iter().map(|&v| u8::from(v)).collect();
        let hse_f16: Vec<u16> = hse_up_down.iter().map(|&v| f32_to_f16_bits(v)).collect();
        let (gnm_dynamics_f16, phys_ddg_f16) = compute_v5_gnm_and_phys_ddg_f16(
            win_wt,
            &coord_n_ca_c_o,
            &coord_mask_u8,
            &hse_f16,
            &dssp_3di_u8,
        );

        let indel_3d = frag.indel_3d_sites.as_deref().zip(win_wt_to_atom);

        Some(ProjectedGiantWindow3d {
            struct_3d: OwnedPvvepStruct3d {
                modality: frag.modality,
                resolution_hundredths: frag.resolution_hundredths,
                coord_n_ca_c_o,
                coord_mask,
                dssp_3di_u8,
                hse_up_down,
                plddt,
                closure_3d_f16,
                indel_ss_class_u8,
                cofactor_class_mask_u16,
                cofactor_geom_f16,
                partner_coords_n_ca_c_o_f32: win_partners.coord_n_ca_c_o_f32,
                partner_coord_mask_u8,
                partner_meta_u32: win_partners.meta_u32,
                gnm_dynamics_f16,
                phys_ddg_f16,
            },
            p3d_chain_id: frag.p3d_chain_id,
            indel_3d,
        })
    }

    /// Projects the single highest-coverage coherent fragment onto giant window `[ws..we)`
    /// (`we - ws <= MAX_VEP_SEQ_LEN`) in $O(L_{\text{win}})$ time directly from precomputed
    /// full-fragment coordinates, `DSSP`, `HSE_up/down`, `State3Di`, and `pLDDT`, with zero
    /// per-window Gotoh DP and zero truncated-slice feature recomputation.
    #[must_use]
    pub fn project_window_struct_3d(
        &self,
        ws: usize,
        we: usize,
        win_wt: &[Residue],
    ) -> Option<(OwnedPvvepStruct3d, Option<P3dChainId>)> {
        let proj = self.project_window_struct_3d_and_indel(ws, we, win_wt)?;
        Some((proj.struct_3d, proj.p3d_chain_id))
    }
}

fn resolve_standalone_giant_vep_3d(
    pdb_dir: &Path,
    pdb_source: super::backbone::PdbSourcePolicy,
    entry: &ManifestEntry,
    wt: &[Residue],
    build_indel_3d: bool,
) -> Option<ResolvedGiantVep3d> {
    let mut fragments = Vec::new();
    let mut tried_names: Vec<String> = Vec::new();

    if let Some(raw_spec) = entry.pdb_file.as_deref() {
        for token in raw_spec.split('|').map(str::trim).filter(|s| !s.is_empty()) {
            if tried_names.iter().any(|prev| prev == token) {
                continue;
            }
            tried_names.push(token.to_owned());
            if let Some(pdb_path) = resolve_existing_file(pdb_dir, token)
                && let Some(bb) = load_standalone_pdb_backbone(&pdb_path, pdb_source, Some(wt))
            {
                let resolved = ResolvedVepBackbone {
                    backbone: bb,
                    p3d_chain_id: None,
                    states_3di: None,
                    resolution_hundredths: 0,
                    cofactor_pocket: None,
                };
                if let Some(frag) =
                    build_resolved_vep_fragment_with_indel_3d(wt, &resolved, build_indel_3d)
                {
                    fragments.push(frag);
                }
            }
        }
    }

    if fragments.is_empty() {
        let fallback_names: [Option<String>; 2] = [
            entry.uniprot_id.as_ref().map(|u| format!("{u}.pdb")),
            Some(format!("{}.pdb", entry.dms_id)),
        ];
        for name in fallback_names.into_iter().flatten() {
            if tried_names.iter().any(|prev| prev == &name) {
                continue;
            }
            tried_names.push(name.clone());
            if let Some(pdb_path) = resolve_existing_file(pdb_dir, &name)
                && let Some(bb) = load_standalone_pdb_backbone(&pdb_path, pdb_source, Some(wt))
            {
                let resolved = ResolvedVepBackbone {
                    backbone: bb,
                    p3d_chain_id: None,
                    states_3di: None,
                    resolution_hundredths: 0,
                    cofactor_pocket: None,
                };
                if let Some(frag) =
                    build_resolved_vep_fragment_with_indel_3d(wt, &resolved, build_indel_3d)
                {
                    fragments.push(frag);
                    break;
                }
            }
        }
    }

    (!fragments.is_empty()).then_some(ResolvedGiantVep3d { fragments })
}

fn resolve_p3d_giant_vep_3d(
    p3d: &StructureVaultReader<LocalP3dMmapStorage>,
    entry: &ManifestEntry,
    wt: &[Residue],
    build_indel_3d: bool,
) -> Option<ResolvedGiantVep3d> {
    if wt.is_empty() {
        return None;
    }
    let target_len = u16::try_from(wt.len()).ok();
    let seq_len_u16 = target_len.unwrap_or(u16::MAX);
    let view = p3d.index_view();

    let mut candidate_cids: Vec<P3dChainId> = Vec::new();
    let mut covered_spans: Vec<(usize, usize)> = Vec::new();

    let mut push_cid = |cid: P3dChainId, allow_subsumed: bool| -> bool {
        if candidate_cids.len() >= GIANT_P3D_MAX_FRAGMENTS {
            return true;
        }
        if candidate_cids.contains(&cid) {
            return false;
        }
        let span_opt = view.chain_entry(cid).and_then(|e| {
            let len = usize::from(e.span_len);
            (len > 0).then(|| {
                let s = usize::from(e.span_start);
                (s, s.saturating_add(len))
            })
        });
        if !allow_subsumed
            && let Some((s, e)) = span_opt
            && covered_spans
                .iter()
                .any(|&(prev_s, prev_e)| prev_s <= s && prev_e >= e)
        {
            return false;
        }
        candidate_cids.push(cid);
        if let Some(span) = span_opt {
            covered_spans.push(span);
        }
        candidate_cids.len() >= GIANT_P3D_MAX_FRAGMENTS
    };

    // 1. Direct selector match on `dms_id`.
    if let Some(cid) = p3d.resolve_primary_chain_id_for_selector(&entry.dms_id) {
        let _ = push_cid(cid, true);
    }

    // 2. Exact `SeqHash64` join sorted by canonical chain priority.
    let mut hash_cids = p3d.resolve_join(CrossTableJoinKey::BySeqHash(SeqHash64::compute(wt)));
    if !hash_cids.is_empty() {
        hash_cids.sort_by_key(|&cid| p3d.chain_priority_key(cid, target_len));
        for cid in hash_cids.into_iter().take(4) {
            if push_cid(cid, true) {
                break;
            }
        }
    }

    // 3. Direct selector match on `UniProt_ID`.
    if let Some(ref ac) = entry.uniprot_id
        && let Some(cid) = p3d.resolve_primary_chain_id_for_selector(ac)
    {
        let _ = push_cid(cid, true);
    }

    // 4. All matching `.p3d` chains/tiles for `UniProt_ID` and `dms_id` (zero Gotoh DP).
    let mut acc_cids = Vec::new();
    if let Some(ref ac) = entry.uniprot_id {
        acc_cids.extend(p3d.resolve_matching_chain_ids_for_accession(ac, seq_len_u16));
    }
    acc_cids.extend(p3d.resolve_matching_chain_ids_for_accession(&entry.dms_id, seq_len_u16));
    acc_cids.sort_by_key(|&cid| p3d.chain_priority_key(cid, target_len));
    for cid in acc_cids {
        if push_cid(cid, false) {
            break;
        }
    }

    let mut fragments = Vec::new();
    for cid in candidate_cids {
        let Ok(chain) = p3d.load_chain(cid) else {
            continue;
        };
        let Some(resolved) = resolved_vep_backbone_from_p3d_chain(p3d, cid, chain) else {
            continue;
        };
        if let Some(frag) = build_resolved_vep_fragment_with_indel_3d(wt, &resolved, build_indel_3d)
        {
            fragments.push(frag);
        }
    }

    (!fragments.is_empty()).then_some(ResolvedGiantVep3d { fragments })
}

/// Resolves coherent full-fragment 3D structures for a giant-protein (`wt.len() > MAX_VEP_SEQ_LEN`)
/// `PVVEP01` assay in both Standalone (single giant PDB or `|`-delimited multi-PDB manifest) and
/// Vault `.p3d` modes, completely bypassing $O(L_{\text{wt}} \cdot L_{\text{frag}})$ Gotoh DP and
/// precomputing full-fragment `DSSP`/`HSE`/`3Di`/`pLDDT` (and optional `Indel3dAtomSite` when
/// `build_indel_3d = true`) once per fragment.
#[must_use]
pub(super) fn resolve_giant_vep_assay_3d_with_indel(
    cfg: &DmsScoreConfig,
    vaults: &DmsVaultBundle,
    entry: &ManifestEntry,
    wt: &[Residue],
    force_msa_only: bool,
    build_indel_3d: bool,
) -> Option<ResolvedGiantVep3d> {
    if force_msa_only || wt.is_empty() {
        return None;
    }
    match cfg.mode {
        DmsScoringMode::Standalone => {
            let pdb_dir = cfg.pdb_dir.as_deref()?;
            resolve_standalone_giant_vep_3d(pdb_dir, cfg.pdb_source, entry, wt, build_indel_3d)
        }
        DmsScoringMode::Vault => {
            let p3d = vaults.p3d.as_deref()?;
            resolve_p3d_giant_vep_3d(p3d, entry, wt, build_indel_3d)
        }
    }
}

/// Resolves coherent full-fragment 3D structures for a giant-protein (`wt.len() > MAX_VEP_SEQ_LEN`)
/// `PVVEP01` / `PVVEP07` assay without `Indel3dAtomSite` overhead (used on substitutions).
#[must_use]
pub(super) fn resolve_giant_vep_assay_3d(
    cfg: &DmsScoreConfig,
    vaults: &DmsVaultBundle,
    entry: &ManifestEntry,
    wt: &[Residue],
    force_msa_only: bool,
) -> Option<ResolvedGiantVep3d> {
    resolve_giant_vep_assay_3d_with_indel(cfg, vaults, entry, wt, force_msa_only, false)
}

/// Borrowed single-tier aligned homolog pool shared identically between live `PVVEP01`
/// inference (`dms_scoring::vep_features`) and `PVVSHD01` training shard extraction
/// (`pvault-vep-train::phylo_msa`).
#[derive(Copy, Clone)]
pub struct TierPhyloSummaryInput<'a> {
    pub anchor: &'a [Residue],
    pub msa: &'a [u8],
    pub ins: &'a [u8],
    pub identities: &'a [f32],
    pub weights: &'a [f32],
    pub n_rows: usize,
    pub effective_neff: f32,
}

/// Zero-allocation sink receiving populated phylogenetic shells from
/// [`summarize_tier_phylo_shells_into`].
pub trait TierPhyloShellSink {
    /// Invoked once per populated shell (`shell_idx in 0..NUM_PHYLO_SHELLS`) with its IEEE-754
    /// `f16` `log1p(shell_neff)` bits, returning a mutable slice of length `>= profile_bytes`
    /// (`l_cols * NUM_AA_CHANNELS`) to populate in place.
    fn begin_shell(
        &mut self,
        shell_idx: usize,
        log1p_neff_f16: u16,
        profile_bytes: usize,
    ) -> &mut [u8];
}

/// Zero-allocation canonical 3-shell phylogenetic summarization (`> 0.70`, `>= 0.40`, `< 0.40`)
/// enforcing [`Shell0AnchorPolicy`], IEEE-754 `f16` `log1p(shell_neff)` rounding, and
/// [`quantize_simplex_20_u8`] AA-simplex quantization.
///
/// Uses a stack-resident `<= 3 KiB` row-index table (`n_rows <= MAX_VEP_POOL_ROWS`) and writes
/// each populated shell's `l_cols * NUM_AA_CHANNELS` bytes directly into `sink`.
pub fn summarize_tier_phylo_shells_into(
    input: &TierPhyloSummaryInput<'_>,
    anchor_policy: Shell0AnchorPolicy,
    sink: &mut impl TierPhyloShellSink,
) {
    let l_cols = input.anchor.len();
    let take_rows = input.n_rows.min(MAX_VEP_POOL_ROWS);
    let Some(req_cells) = take_rows.checked_mul(l_cols) else {
        return;
    };
    let Some(profile_bytes) = l_cols.checked_mul(NUM_AA_CHANNELS) else {
        return;
    };
    if l_cols == 0
        || take_rows <= 1
        || input.msa.len() < req_cells
        || input.identities.len() < take_rows
    {
        return;
    }

    let mut shell_rows = [[0u16; MAX_VEP_POOL_ROWS]; NUM_PHYLO_SHELLS];
    let mut shell_counts = [0usize; NUM_PHYLO_SHELLS];
    if anchor_policy == Shell0AnchorPolicy::IncludeAnchorForLegacyShards {
        shell_rows[0][0] = 0;
        shell_counts[0] = 1;
    }
    for (r, &id) in input.identities.iter().enumerate().take(take_rows).skip(1) {
        if !id.is_finite() {
            continue;
        }
        let s_idx = if id > 0.70 {
            0
        } else if id >= 0.40 {
            1
        } else {
            2
        };
        let slot = shell_counts[s_idx];
        if slot < MAX_VEP_POOL_ROWS
            && let Ok(r_u16) = u16::try_from(r)
        {
            shell_rows[s_idx][slot] = r_u16;
            shell_counts[s_idx] = slot + 1;
        }
    }

    for s_idx in 0..NUM_PHYLO_SHELLS {
        let rows = &shell_rows[s_idx][..shell_counts[s_idx]];
        let populated =
            if s_idx == 0 && anchor_policy == Shell0AnchorPolicy::IncludeAnchorForLegacyShards {
                rows.len() >= 2
            } else {
                !rows.is_empty()
            };
        if !populated {
            continue;
        }
        let shell_neff: f64 = rows
            .iter()
            .map(|&r| {
                f64::from(
                    input
                        .weights
                        .get(usize::from(r))
                        .copied()
                        .unwrap_or(0.0)
                        .max(0.0),
                )
            })
            .sum();
        if !(shell_neff.is_finite() && shell_neff > 0.0) {
            continue;
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "log1p(shell_neff) for <= 512 rows is strictly in [0.0, 6.3]"
        )]
        let log_neff_f32 = shell_neff.max(0.0).ln_1p() as f32;
        let log_neff_f16 = f32_to_f16_bits(log_neff_f32);
        let dst_buf = sink.begin_shell(s_idx, log_neff_f16, profile_bytes);
        if dst_buf.len() < profile_bytes {
            continue;
        }

        for c in 0..l_cols {
            let mut aa_w = [0.0f64; NUM_AA_CHANNELS];
            for &r_u16 in rows {
                let r = usize::from(r_u16);
                let b = input.msa[r * l_cols + c];
                if b < FLAT_MSA_GAP_BYTE {
                    let w = f64::from(input.weights.get(r).copied().unwrap_or(0.0));
                    if w.is_finite() && w > 0.0 {
                        aa_w[usize::from(b)] += w;
                    }
                }
            }
            let quant = quantize_simplex_20_u8(&aa_w);
            let dst = c * NUM_AA_CHANNELS;
            dst_buf[dst..dst + NUM_AA_CHANNELS].copy_from_slice(&quant);
        }
    }
}

/// Appends per-tier strictly non-anchor (`r >= 1`) closest-homolog identity
/// (`evo_clade_jump_u8`) and Ekeberg-weighted evolutionary depth support (`evo_clade_depth_u8`)
/// (`l_cols * NUM_AA_CHANNELS` bytes each) into caller-owned buffers (`PVVSHD02` / `PVVEP02`).
pub fn append_tier_clade_jump_and_depth(
    input: &TierPhyloSummaryInput<'_>,
    evo_clade_jump_u8_out: &mut Vec<u8>,
    evo_clade_depth_u8_out: &mut Vec<u8>,
) {
    let l_cols = input.anchor.len();
    let base_jump = evo_clade_jump_u8_out.len();
    let base_depth = evo_clade_depth_u8_out.len();
    let Some(n_elems) = l_cols.checked_mul(NUM_AA_CHANNELS) else {
        return;
    };
    evo_clade_jump_u8_out.resize(base_jump + n_elems, 0);
    evo_clade_depth_u8_out.resize(base_depth + n_elems, 0);

    let take_rows = input.n_rows.min(MAX_VEP_POOL_ROWS);
    let Some(req_cells) = take_rows.checked_mul(l_cols) else {
        return;
    };
    if l_cols == 0
        || take_rows <= 1
        || input.msa.len() < req_cells
        || input.identities.len() < take_rows
    {
        return;
    }

    let mut div_w = vec![0.0f64; take_rows];
    let mut total_div_w = 0.0f64;
    for (r, slot) in div_w.iter_mut().enumerate().skip(1) {
        let ew = f64::from(input.weights.get(r).copied().unwrap_or(0.0));
        let id_raw = input.identities.get(r).copied().unwrap_or(0.0);
        if !id_raw.is_finite() {
            continue;
        }
        let id = f64::from(id_raw.clamp(0.0, 1.0));
        if ew.is_finite() && ew > 0.0 {
            let dw = ew * (1.0 - id);
            *slot = dw;
            total_div_w += dw;
        }
    }
    let denom = total_div_w.max(1e-8);

    for c in 0..l_cols {
        let mut seen = [false; NUM_AA_CHANNELS];
        let mut max_id = [0.0f32; NUM_AA_CHANNELS];
        let mut depth_num = [0.0f64; NUM_AA_CHANNELS];

        for r in 1..take_rows {
            let id_raw = input.identities.get(r).copied().unwrap_or(0.0);
            if !id_raw.is_finite() {
                continue;
            }
            let b = input.msa[r * l_cols + c];
            if b < FLAT_MSA_GAP_BYTE {
                let a = usize::from(b);
                let id_r = id_raw.clamp(0.0, 1.0);
                if !seen[a] || id_r > max_id[a] {
                    max_id[a] = id_r;
                }
                seen[a] = true;
                depth_num[a] += div_w[r];
            }
        }

        let dst_jump = base_jump + c * NUM_AA_CHANNELS;
        let dst_depth = base_depth + c * NUM_AA_CHANNELS;
        for a in 0..NUM_AA_CHANNELS {
            if seen[a] {
                #[expect(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss,
                    reason = "clamped to [1.0, 255.0] and [0.0, 255.0] before cast to u8"
                )]
                {
                    // Observed AA is clamped to [1, 255] so distant homologs (id < 0.002)
                    // never collide with the 0 unseen sentinel.
                    evo_clade_jump_u8_out[dst_jump + a] =
                        (max_id[a] * 255.0).round().clamp(1.0, 255.0) as u8;
                    let support = (depth_num[a] / denom).clamp(0.0, 1.0);
                    evo_clade_depth_u8_out[dst_depth + a] =
                        (support * 255.0).round().clamp(0.0, 255.0) as u8;
                }
            } else {
                evo_clade_jump_u8_out[dst_jump + a] = 0;
                evo_clade_depth_u8_out[dst_depth + a] = 0;
            }
        }
    }
}

fn compute_tier_column_scalars_f16(
    input: &TierPhyloSummaryInput<'_>,
    take_rows: usize,
    c: usize,
    gemme_t_jet: Option<&[f32]>,
    inv_log2_20: f64,
) -> ([u16; NUM_TIER_SCALAR_CHANNELS], bool) {
    let l_cols = input.anchor.len();
    let mut eligible_count = 0usize;
    let mut total_w = 0.0f64;
    let mut non_gap_w = 0.0f64;
    let mut ins_w = 0.0f64;
    let mut branch_sub_num = 0.0f64;
    let mut branch_sub_den = 0.0f64;
    let mut aa_w = [0.0f64; NUM_AA_CHANNELS];
    let anchor_aa = input.msa[c];

    for r in 0..take_rows {
        let w = f64::from(input.weights.get(r).copied().unwrap_or(0.0));
        if !(w.is_finite() && w > 0.0) {
            continue;
        }
        eligible_count += 1;
        total_w += w;
        if input.ins[r * l_cols + c] != 0 {
            ins_w += w;
        }
        let b = input.msa[r * l_cols + c];
        if b < FLAT_MSA_GAP_BYTE {
            aa_w[usize::from(b)] += w;
            non_gap_w += w;
            if r > 0
                && anchor_aa < FLAT_MSA_GAP_BYTE
                && let Some(&id) = input.identities.get(r)
                && id.is_finite()
            {
                let div = f64::from((1.0 - id).clamp(0.05, 1.0));
                let bw = w / div;
                branch_sub_den += bw;
                if b != anchor_aa {
                    branch_sub_num += bw;
                }
            }
        }
    }

    let has_col = eligible_count >= 2 && total_w > 0.0;
    let gap_frac = if total_w > 0.0 {
        (1.0 - non_gap_w / total_w).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let ins_rate = if total_w > 0.0 {
        (ins_w / total_w).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let branch_rate = if branch_sub_den > 0.0 {
        (branch_sub_num / branch_sub_den).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let t_jet = if let Some(tj) = gemme_t_jet {
        tj.get(c).copied().unwrap_or(0.0).clamp(0.0, 1.0)
    } else if non_gap_w > 0.0 {
        let inv_ng = 1.0 / non_gap_w;
        let mut h = 0.0f64;
        for &wa in &aa_w {
            if wa > 0.0 {
                let p = wa * inv_ng;
                h -= p * p.log2();
            }
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "1 - normalized Shannon entropy is strictly in [0.0, 1.0]"
        )]
        {
            (1.0 - (h * inv_log2_20).clamp(0.0, 1.0)) as f32
        }
    } else {
        0.0
    };

    #[expect(
        clippy::cast_possible_truncation,
        reason = "branch_rate, gap_frac, and ins_rate are strictly clamped to [0.0, 1.0]"
    )]
    let col_f16 = [
        f32_to_f16_bits(t_jet),
        f32_to_f16_bits(branch_rate as f32),
        f32_to_f16_bits(gap_frac as f32),
        f32_to_f16_bits(ins_rate as f32),
    ];
    (col_f16, has_col)
}

/// Appends `l_cols * NUM_AA_CHANNELS` IEEE-754 `f16` bits for strictly WT-free LOO GEMME
/// epistatic (`evo_gemme_epi_f16_out`) and homolog-only independent (`evo_gemme_ind_f16_out`)
/// potentials (`PVVSHD03` sections `#33..#34`). Emits exact zero `f16` rows whenever `gemme` is
/// `None` or length-mismatched; returns `true` iff any non-zero `f16` value was written.
pub fn append_gemme_wtfree_f16(
    l_cols: usize,
    gemme: Option<&GemmeEpistasisResult>,
    evo_gemme_epi_f16_out: &mut Vec<u16>,
    evo_gemme_ind_f16_out: &mut Vec<u16>,
) -> bool {
    let base_epi = evo_gemme_epi_f16_out.len();
    let base_ind = evo_gemme_ind_f16_out.len();
    let Some(n_elems) = l_cols.checked_mul(NUM_AA_CHANNELS) else {
        return false;
    };
    evo_gemme_epi_f16_out.resize(base_epi + n_elems, 0);
    evo_gemme_ind_f16_out.resize(base_ind + n_elems, 0);

    let Some(g) = gemme else {
        return false;
    };
    if g.e_epi_wtfree.len() != l_cols || g.e_ind_wtfree.len() != l_cols {
        return false;
    }

    let mut any_nonzero = false;
    for c in 0..l_cols {
        let epi_dst = base_epi + c * NUM_AA_CHANNELS;
        let ind_dst = base_ind + c * NUM_AA_CHANNELS;
        let epi_row = &g.e_epi_wtfree[c];
        let ind_row = &g.e_ind_wtfree[c];
        for a in 0..NUM_AA_CHANNELS {
            let eb = f32_to_f16_bits(epi_row[a]);
            let ib = f32_to_f16_bits(ind_row[a]);
            evo_gemme_epi_f16_out[epi_dst + a] = eb;
            evo_gemme_ind_f16_out[ind_dst + a] = ib;
            if (eb & 0x7FFF) != 0 || (ib & 0x7FFF) != 0 {
                any_nonzero = true;
            }
        }
    }
    any_nonzero
}

/// Zero-allocation canonical per-residue phylogenetic scalar summarizer emitting IEEE-754 `f16`
/// `[t_jet, branch_rate, gap_frac, ins_rate]` channels and column validity `has_msa_col` directly
/// to `on_col(col_idx, scalars_f16, has_msa_col)`, returning the already-computed
/// [`GemmeEpistasisResult`] so callers (`PVVSHD03` & live `PVVEP02` v3.0) reuse WT-free LOO GEMME
/// potentials with zero duplicate GEMME passes.
pub fn summarize_tier_per_residue_scalars_with_gemme_into<F>(
    input: &TierPhyloSummaryInput<'_>,
    mut on_col: F,
) -> Option<GemmeEpistasisResult>
where
    F: FnMut(usize, [u16; NUM_TIER_SCALAR_CHANNELS], bool),
{
    let l_cols = input.anchor.len();
    let take_rows = input.n_rows.min(MAX_VEP_POOL_ROWS);
    let req_cells = take_rows.checked_mul(l_cols)?;
    if l_cols == 0
        || take_rows <= 1
        || input.msa.len() < req_cells
        || input.ins.len() < req_cells
        || input.identities.len() < take_rows
    {
        return None;
    }

    let gemme = if take_rows >= MIN_GEMME_SAMPLED_ROWS {
        compute_gemme_epistasis_from_flat_msa(
            input.anchor,
            input.msa,
            take_rows,
            input.effective_neff,
        )
    } else {
        None
    };

    let inv_log2_20 = 1.0f64 / 20.0f64.log2();
    let gemme_t_jet = gemme.as_ref().map(|g| g.t_jet.as_slice());
    for c in 0..l_cols {
        let (col_f16, has_col) =
            compute_tier_column_scalars_f16(input, take_rows, c, gemme_t_jet, inv_log2_20);
        on_col(c, col_f16, has_col);
    }
    gemme
}

/// Zero-allocation canonical per-residue phylogenetic scalar summarizer emitting IEEE-754 `f16`
/// `[t_jet, branch_rate, gap_frac, ins_rate]` channels and column validity `has_msa_col` directly
/// to `on_col(col_idx, scalars_f16, has_msa_col)`.
pub fn summarize_tier_per_residue_scalars_into<F>(input: &TierPhyloSummaryInput<'_>, on_col: F)
where
    F: FnMut(usize, [u16; NUM_TIER_SCALAR_CHANNELS], bool),
{
    let _ = summarize_tier_per_residue_scalars_with_gemme_into(input, on_col);
}

struct OwnedShellSink {
    shell_log1p_neff: [f32; NUM_PHYLO_SHELLS],
    shell_profiles_u8: [Option<Vec<u8>>; NUM_PHYLO_SHELLS],
}

impl TierPhyloShellSink for OwnedShellSink {
    fn begin_shell(
        &mut self,
        shell_idx: usize,
        log1p_neff_f16: u16,
        profile_bytes: usize,
    ) -> &mut [u8] {
        self.shell_log1p_neff[shell_idx] = f16_bits_to_f32(log1p_neff_f16);
        self.shell_profiles_u8[shell_idx]
            .insert(vec![0u8; profile_bytes])
            .as_mut_slice()
    }
}

fn summarize_full_tier_shells(
    input: &TierPhyloSummaryInput<'_>,
    anchor_policy: Shell0AnchorPolicy,
) -> ([f32; NUM_PHYLO_SHELLS], [Option<Vec<u8>>; NUM_PHYLO_SHELLS]) {
    let mut sink = OwnedShellSink {
        shell_log1p_neff: [0.0_f32; NUM_PHYLO_SHELLS],
        shell_profiles_u8: [None, None, None],
    };
    summarize_tier_phylo_shells_into(input, anchor_policy, &mut sink);
    (sink.shell_log1p_neff, sink.shell_profiles_u8)
}

struct FullTierScalarsAndGemme {
    scalars: Vec<f32>,
    has_msa_col: Vec<bool>,
    gemme_epi_wtfree_f16: Vec<u16>,
    gemme_ind_wtfree_f16: Vec<u16>,
    prod_gemme_delta_e: Vec<f32>,
}

fn summarize_full_tier_scalars_and_gemme(
    input: &TierPhyloSummaryInput<'_>,
) -> FullTierScalarsAndGemme {
    let l_cols = input.anchor.len();
    let mut scalars = vec![0.0_f32; l_cols * NUM_TIER_SCALAR_CHANNELS];
    let mut has_msa_col = vec![false; l_cols];
    let gemme = summarize_tier_per_residue_scalars_with_gemme_into(input, |c, col_f16, has_col| {
        has_msa_col[c] = has_col;
        let dst = c * NUM_TIER_SCALAR_CHANNELS;
        for (k, bits) in col_f16.into_iter().enumerate() {
            scalars[dst + k] = f16_bits_to_f32(bits);
        }
    });
    let mut gemme_epi_wtfree_f16 = Vec::with_capacity(l_cols * NUM_AA_CHANNELS);
    let mut gemme_ind_wtfree_f16 = Vec::with_capacity(l_cols * NUM_AA_CHANNELS);
    let _ = append_gemme_wtfree_f16(
        l_cols,
        gemme.as_ref(),
        &mut gemme_epi_wtfree_f16,
        &mut gemme_ind_wtfree_f16,
    );
    let mut prod_gemme_delta_e = vec![0.0_f32; l_cols * NUM_AA_CHANNELS];
    if let Some(ref g) = gemme
        && g.dms_delta_e_combined.len() == l_cols
    {
        for (c, row) in g.dms_delta_e_combined.iter().enumerate() {
            let dst = &mut prod_gemme_delta_e[c * NUM_AA_CHANNELS..(c + 1) * NUM_AA_CHANNELS];
            for (d, &v) in dst.iter_mut().zip(row.iter()) {
                *d = if v.is_finite() { v } else { 0.0_f32 };
            }
        }
    }
    FullTierScalarsAndGemme {
        scalars,
        has_msa_col,
        gemme_epi_wtfree_f16,
        gemme_ind_wtfree_f16,
        prod_gemme_delta_e,
    }
}

#[cfg(test)]
fn summarize_full_tier_scalars_and_col_mask(
    input: &TierPhyloSummaryInput<'_>,
) -> (Vec<f32>, Vec<bool>) {
    let res = summarize_full_tier_scalars_and_gemme(input);
    (res.scalars, res.has_msa_col)
}

#[derive(Copy, Clone)]
struct FullTierPhyloSummaryInput<'a> {
    anchor: &'a [Residue],
    flat_msa: &'a [u8],
    flat_ins: &'a [u8],
    n_rows: usize,
    seq_hash64: u64,
    anchor_policy: Shell0AnchorPolicy,
    analytical_ins: Option<FlatMsaInsertionInput<'a>>,
}

fn permute_full_tier_pool_into_scratch(
    flat_msa: &[u8],
    flat_ins: &[u8],
    l_cols: usize,
    take_rows: usize,
    seq_hash64: u64,
    scratch: &mut VepPhyloMsaScratch,
) {
    let perm = deterministic_homolog_permutation(take_rows, seq_hash64);
    scratch.tier_msa.clear();
    scratch.tier_ins.clear();
    scratch.tier_identities.clear();
    scratch.tier_msa.extend_from_slice(&flat_msa[..l_cols]);
    scratch.tier_ins.extend_from_slice(&flat_ins[..l_cols]);
    scratch.tier_identities.push(1.0);
    for &src_r in &perm {
        let row = &flat_msa[src_r * l_cols..(src_r + 1) * l_cols];
        let ins_row = &flat_ins[src_r * l_cols..(src_r + 1) * l_cols];
        let id = compute_row_identity_to_anchor(&flat_msa[..l_cols], row);
        scratch.tier_msa.extend_from_slice(row);
        scratch.tier_ins.extend_from_slice(ins_row);
        scratch.tier_identities.push(id);
    }
}

fn summarize_full_tier_phylo_msa_inner(
    input: &FullTierPhyloSummaryInput<'_>,
    scratch: &mut VepPhyloMsaScratch,
) -> Option<(OwnedPvvepPhyloMsa, Option<OwnedVepAnalyticalMsa>)> {
    let l_cols = input.anchor.len();
    let take_rows = input.n_rows.min(MAX_VEP_POOL_ROWS);
    if l_cols == 0
        || take_rows <= 1
        || input.flat_msa.len() < take_rows * l_cols
        || input.flat_ins.len() < take_rows * l_cols
    {
        return None;
    }

    permute_full_tier_pool_into_scratch(
        input.flat_msa,
        input.flat_ins,
        l_cols,
        take_rows,
        input.seq_hash64,
        scratch,
    );

    let ekeberg = compute_ekeberg_weights_and_neff(&scratch.tier_msa, take_rows, l_cols);
    let raw_neff = if ekeberg.neff.is_finite() && ekeberg.neff >= 1.0 {
        ekeberg.neff
    } else {
        1.0
    };
    let n_eff_full = f16_bits_to_f32(f32_to_f16_bits(raw_neff));

    let analytical = input.analytical_ins.map(|ins_input| {
        let profiles = hoist_column_indel_profiles_from_flat_msa(
            input.anchor,
            &input.flat_msa[..take_rows * l_cols],
            take_rows,
            ins_input,
            raw_neff,
        );
        let r_msa = f64::from(MsaFusionContext::new_sanitized(raw_neff, 1.0).reliability());
        OwnedVepAnalyticalMsa {
            profiles,
            cov_start: 0,
            cov_end: l_cols,
            r_msa,
        }
    });

    let tier_input = TierPhyloSummaryInput {
        anchor: input.anchor,
        msa: &scratch.tier_msa,
        ins: &scratch.tier_ins,
        identities: &scratch.tier_identities,
        weights: &ekeberg.weights,
        n_rows: take_rows,
        effective_neff: raw_neff,
    };
    let (shell_log1p_neff, shell_profiles_u8) =
        summarize_full_tier_shells(&tier_input, input.anchor_policy);
    let FullTierScalarsAndGemme {
        scalars: tier_scalars,
        has_msa_col,
        gemme_epi_wtfree_f16,
        gemme_ind_wtfree_f16,
        prod_gemme_delta_e,
    } = summarize_full_tier_scalars_and_gemme(&tier_input);
    let mut evo_clade_jump_u8 = Vec::with_capacity(l_cols * NUM_AA_CHANNELS);
    let mut evo_clade_depth_u8 = Vec::with_capacity(l_cols * NUM_AA_CHANNELS);
    append_tier_clade_jump_and_depth(&tier_input, &mut evo_clade_jump_u8, &mut evo_clade_depth_u8);

    let mut apc_row_offsets = Vec::with_capacity(l_cols + 1);
    let mut apc_edge_dst = Vec::new();
    let mut apc_edge_val_f16 = Vec::new();
    append_bitmask_apc_mi_csr(
        &scratch.tier_msa,
        take_rows,
        l_cols,
        &mut scratch.mi,
        &mut apc_row_offsets,
        &mut apc_edge_dst,
        &mut apc_edge_val_f16,
    );
    let apc_edge_val: Vec<f32> = apc_edge_val_f16.into_iter().map(f16_bits_to_f32).collect();

    Some((
        OwnedPvvepPhyloMsa {
            seq_len: l_cols,
            n_eff_full,
            shell_log1p_neff,
            shell_profiles_u8,
            tier_scalars,
            has_msa_col,
            apc_row_offsets,
            apc_edge_dst,
            apc_edge_val,
            evo_clade_jump_u8,
            evo_clade_depth_u8,
            gemme_epi_wtfree_f16,
            gemme_ind_wtfree_f16,
            prod_gemme_delta_e,
        },
        analytical,
    ))
}

/// Summarizes an already-aligned homolog pool (`n_rows × anchor.len()`, Row 0 = anchor) into the
/// exact Full-tier [`OwnedPvvepPhyloMsa`] payload under `anchor_policy`
/// (`INV-V12-RUST-SHELL0-NO-ANCHOR-1`).
#[must_use]
pub fn summarize_full_tier_phylo_msa(
    anchor: &[Residue],
    flat_msa: &[u8],
    flat_ins: &[u8],
    n_rows: usize,
    seq_hash64: u64,
    anchor_policy: Shell0AnchorPolicy,
    scratch: &mut VepPhyloMsaScratch,
) -> Option<OwnedPvvepPhyloMsa> {
    summarize_full_tier_phylo_msa_inner(
        &FullTierPhyloSummaryInput {
            anchor,
            flat_msa,
            flat_ins,
            n_rows,
            seq_hash64,
            anchor_policy,
            analytical_ins: None,
        },
        scratch,
    )
    .map(|(msa, _)| msa)
}

/// Embeds a partial-span [`OwnedPvvepPhyloMsa`] covering `[span_start..span_start + sub.seq_len)`
/// into full target length `full_len`, rebasing APC-MI CSR row offsets & destination indices by
/// `+span_start` and leaving columns outside the span cleanly masked (`has_msa_col = false`).
fn embed_partial_span_phylo_msa(
    sub: OwnedPvvepPhyloMsa,
    span_start: usize,
    full_len: usize,
) -> OwnedPvvepPhyloMsa {
    let sub_len = sub.seq_len;
    if span_start == 0 && sub_len == full_len {
        return sub;
    }
    let span_end = (span_start + sub_len).min(full_len);
    let copy_len = span_end.saturating_sub(span_start);

    let mut shell_profiles_u8: [Option<Vec<u8>>; NUM_PHYLO_SHELLS] = [None, None, None];
    for (s, opt) in sub.shell_profiles_u8.into_iter().enumerate() {
        if let Some(src) = opt {
            let mut dst = vec![0u8; full_len * NUM_AA_CHANNELS];
            dst[span_start * NUM_AA_CHANNELS..span_end * NUM_AA_CHANNELS]
                .copy_from_slice(&src[..copy_len * NUM_AA_CHANNELS]);
            shell_profiles_u8[s] = Some(dst);
        }
    }

    let mut tier_scalars = vec![0.0_f32; full_len * NUM_TIER_SCALAR_CHANNELS];
    tier_scalars[span_start * NUM_TIER_SCALAR_CHANNELS..span_end * NUM_TIER_SCALAR_CHANNELS]
        .copy_from_slice(&sub.tier_scalars[..copy_len * NUM_TIER_SCALAR_CHANNELS]);

    let mut has_msa_col = vec![false; full_len];
    has_msa_col[span_start..span_end].copy_from_slice(&sub.has_msa_col[..copy_len]);

    let mut evo_clade_jump_u8 = vec![0u8; full_len * NUM_AA_CHANNELS];
    if sub.evo_clade_jump_u8.len() >= copy_len * NUM_AA_CHANNELS {
        evo_clade_jump_u8[span_start * NUM_AA_CHANNELS..span_end * NUM_AA_CHANNELS]
            .copy_from_slice(&sub.evo_clade_jump_u8[..copy_len * NUM_AA_CHANNELS]);
    }
    let mut evo_clade_depth_u8 = vec![0u8; full_len * NUM_AA_CHANNELS];
    if sub.evo_clade_depth_u8.len() >= copy_len * NUM_AA_CHANNELS {
        evo_clade_depth_u8[span_start * NUM_AA_CHANNELS..span_end * NUM_AA_CHANNELS]
            .copy_from_slice(&sub.evo_clade_depth_u8[..copy_len * NUM_AA_CHANNELS]);
    }
    let mut gemme_epi_wtfree_f16 = vec![0u16; full_len * NUM_AA_CHANNELS];
    if sub.gemme_epi_wtfree_f16.len() >= copy_len * NUM_AA_CHANNELS {
        gemme_epi_wtfree_f16[span_start * NUM_AA_CHANNELS..span_end * NUM_AA_CHANNELS]
            .copy_from_slice(&sub.gemme_epi_wtfree_f16[..copy_len * NUM_AA_CHANNELS]);
    }
    let mut gemme_ind_wtfree_f16 = vec![0u16; full_len * NUM_AA_CHANNELS];
    if sub.gemme_ind_wtfree_f16.len() >= copy_len * NUM_AA_CHANNELS {
        gemme_ind_wtfree_f16[span_start * NUM_AA_CHANNELS..span_end * NUM_AA_CHANNELS]
            .copy_from_slice(&sub.gemme_ind_wtfree_f16[..copy_len * NUM_AA_CHANNELS]);
    }
    let mut prod_gemme_delta_e = vec![0.0_f32; full_len * NUM_AA_CHANNELS];
    if sub.prod_gemme_delta_e.len() >= copy_len * NUM_AA_CHANNELS {
        prod_gemme_delta_e[span_start * NUM_AA_CHANNELS..span_end * NUM_AA_CHANNELS]
            .copy_from_slice(&sub.prod_gemme_delta_e[..copy_len * NUM_AA_CHANNELS]);
    }

    let mut apc_row_offsets = vec![0u32; full_len + 1];
    let mut apc_edge_dst = Vec::with_capacity(sub.apc_edge_dst.len());
    let mut apc_edge_val = Vec::with_capacity(sub.apc_edge_val.len());
    if sub.apc_row_offsets.len() == sub_len + 1 {
        for (r, off_slot) in apc_row_offsets.iter_mut().enumerate().take(full_len) {
            *off_slot = u32::try_from(apc_edge_dst.len()).unwrap_or(u32::MAX);
            if r >= span_start && r < span_end {
                let lr = r - span_start;
                let s0 = sub.apc_row_offsets[lr] as usize;
                let s1 = sub.apc_row_offsets[lr + 1] as usize;
                for idx in s0..s1.min(sub.apc_edge_dst.len()) {
                    let shifted = usize::from(sub.apc_edge_dst[idx]) + span_start;
                    if let Ok(dst_u16) = u16::try_from(shifted)
                        && shifted < full_len
                    {
                        apc_edge_dst.push(dst_u16);
                        apc_edge_val.push(sub.apc_edge_val[idx]);
                    }
                }
            }
        }
        apc_row_offsets[full_len] = u32::try_from(apc_edge_dst.len()).unwrap_or(u32::MAX);
    }

    OwnedPvvepPhyloMsa {
        seq_len: full_len,
        n_eff_full: sub.n_eff_full,
        shell_log1p_neff: sub.shell_log1p_neff,
        shell_profiles_u8,
        tier_scalars,
        has_msa_col,
        apc_row_offsets,
        apc_edge_dst,
        apc_edge_val,
        evo_clade_jump_u8,
        evo_clade_depth_u8,
        gemme_epi_wtfree_f16,
        gemme_ind_wtfree_f16,
        prod_gemme_delta_e,
    }
}

/// Extracts a Full-tier [`OwnedPvvepPhyloMsa`] from a standalone `.a2m`/`.a3m` file (strictly
/// opening zero `.pvault`/`.p3d` files), handling both full-length and partial-span MSAs cleanly,
/// and optionally hoisting window-framed [`OwnedVepAnalyticalMsa`] Durbin profiles in the same
/// single disk read (`INV-VEP-INDEL-HYBRID-1`).
#[must_use]
pub(super) fn extract_standalone_a2m_phylo_msa_for_vep_with_analytical(
    msa_dir: &Path,
    entry: &ManifestEntry,
    wt: &[Residue],
    window_override: Option<(usize, usize)>,
    hoist_analytical: bool,
    scratch: &mut VepPhyloMsaScratch,
) -> Option<(OwnedPvvepPhyloMsa, Option<OwnedVepAnalyticalMsa>)> {
    let msa_name = entry.msa_filename.as_deref()?;
    let msa_path = resolve_existing_file(msa_dir, msa_name)?;
    let raw_start0 = entry
        .msa_start_1based
        .unwrap_or(1)
        .saturating_sub(1)
        .min(wt.len());
    let raw_end0 = entry
        .msa_end_1based
        .unwrap_or(wt.len())
        .min(wt.len())
        .max(raw_start0);
    if raw_end0 <= raw_start0 {
        return None;
    }

    let (target_start0, target_end0) = window_override.unwrap_or((0, wt.len()));
    let target_len = target_end0.saturating_sub(target_start0);
    if target_len == 0 {
        return None;
    }

    let overlap_s = target_start0.max(raw_start0);
    let overlap_e = target_end0.min(raw_end0);
    if overlap_e <= overlap_s {
        return None;
    }
    let col_win = A2mColumnWindow {
        start_col: overlap_s - raw_start0,
        end_col: overlap_e - raw_start0,
    };
    let span_len = overlap_e - overlap_s;
    let anchor_slice = &wt[overlap_s..overlap_e];
    let summary = parse_a2m_file_with_summary(&msa_path, anchor_slice, col_win).ok()?;
    let mat = summary.matrix;
    let take_rows = mat.n_rows.min(MAX_VEP_POOL_ROWS);
    if take_rows <= 1 || mat.anchor_residues.len() != span_len {
        return None;
    }

    let mut flat_ins = vec![0u8; take_rows * span_len];
    for r in 0..take_rows {
        let off0 = mat.row_ins_offsets.get(r).copied().unwrap_or(0) as usize;
        let off1 = mat.row_ins_offsets.get(r + 1).copied().unwrap_or(0) as usize;
        let row_base = r * span_len;
        for &(col, len) in &mat.row_ins_events[off0..off1.min(mat.row_ins_events.len())] {
            let c = usize::from(col);
            if len > 0 && c < span_len {
                flat_ins[row_base + c] = 1;
            }
        }
    }

    let analytical_ins = hoist_analytical.then_some(FlatMsaInsertionInput::RowCsr {
        row_ins_offsets: &mat.row_ins_offsets,
        row_ins_events: &mat.row_ins_events,
    });
    let seq_hash64 = SeqHash64::compute(anchor_slice).get();
    let (sub, mut analytical) = summarize_full_tier_phylo_msa_inner(
        &FullTierPhyloSummaryInput {
            anchor: anchor_slice,
            flat_msa: &mat.flat_msa[..take_rows * span_len],
            flat_ins: &flat_ins,
            n_rows: take_rows,
            seq_hash64,
            anchor_policy: Shell0AnchorPolicy::ExcludeAnchor,
            analytical_ins,
        },
        scratch,
    )?;

    let embed_start = overlap_s - target_start0;
    if let Some(ref mut a) = analytical {
        a.cov_start = embed_start;
        a.cov_end = (embed_start + span_len).min(target_len);
    }
    Some((
        embed_partial_span_phylo_msa(sub, embed_start, target_len),
        analytical,
    ))
}

fn copy_staged_msa_view_into_scratch_inner(
    view: &StagedSequenceMsaView<'_>,
    record_col_ins_counts: bool,
    scratch: &mut VepPhyloMsaScratch,
) -> usize {
    let l_cols = view.seq_len;
    let total_rows = view.n_rows;
    let Some(expected_cells) = total_rows.checked_mul(l_cols) else {
        return 0;
    };
    if l_cols == 0
        || total_rows <= 1
        || view.flat_msa.len() < expected_cells
        || view.row_ins_offsets.len() <= total_rows
    {
        return 0;
    }

    let take_rows = total_rows.min(MAX_VEP_POOL_ROWS);
    let out_cells = take_rows * l_cols;
    scratch.flat_msa.clear();
    scratch.flat_ins.clear();
    scratch.flat_msa.reserve(out_cells);
    scratch.flat_ins.resize(out_cells, 0);
    scratch.col_ins_counts.clear();
    if record_col_ins_counts {
        scratch
            .col_ins_counts
            .resize(l_cols, ColumnInsertionCounts::default());
    }

    let avail_homologs = total_rows - 1;
    let take_homologs = take_rows - 1;
    for out_r in 0..take_rows {
        let src_r = if out_r == 0 {
            0
        } else if avail_homologs <= take_homologs {
            out_r
        } else {
            1 + ((out_r - 1) * avail_homologs) / take_homologs
        };
        let src_off = src_r * l_cols;
        scratch
            .flat_msa
            .extend_from_slice(&view.flat_msa[src_off..src_off + l_cols]);

        let ins_start = view.row_ins_offsets[src_r] as usize;
        let ins_end = (view.row_ins_offsets[src_r + 1] as usize).min(view.row_ins_events.len());
        if ins_start < ins_end {
            let dst_base = out_r * l_cols;
            for &(col_u16, ins_len) in &view.row_ins_events[ins_start..ins_end] {
                let col = usize::from(col_u16);
                if ins_len > 0 && col < l_cols {
                    scratch.flat_ins[dst_base + col] = 1;
                    if record_col_ins_counts {
                        scratch.col_ins_counts[col].record_event(ins_len);
                    }
                }
            }
        }
    }

    take_rows
}

/// Uniformly stride-samples `<= MAX_VEP_POOL_ROWS` rows (always preserving row `0` anchor) from a
/// read-only [`StagedSequenceMsaView`] into `scratch`'s contiguous flat 1D `flat_msa` and
/// `flat_ins` buffers, decoding real per-row CSR insertion open flags (`row_ins_offsets` /
/// `row_ins_events`) into `flat_ins[out_row * seq_len + col] = 1`
/// (`INV-V12-RUST-MODEB-POOLER-1`).
///
/// Returns the number of materialized rows (`0` if `view` is empty, anchor-only, or malformed).
#[must_use]
pub fn copy_staged_msa_view_into_scratch(
    view: &StagedSequenceMsaView<'_>,
    scratch: &mut VepPhyloMsaScratch,
) -> usize {
    copy_staged_msa_view_into_scratch_inner(view, false, scratch)
}

#[inline]
fn vep_pool_params(
    primary_cluster_id: Option<pvault_core::types::ClusterId>,
    excised_host_policy: ExcisedHostSearchPolicy,
) -> PooledEpistasisParams<'static> {
    PooledEpistasisParams {
        primary_cluster_id,
        potts_policy: PottsSolvePolicy::Skip,
        excised_host_policy,
        ..PooledEpistasisParams::default()
    }
}

fn stage_and_copy_best_vault_pool_into_scratch(
    anchor: &[Residue],
    vaults: &DmsVaultBundle,
    record_col_ins_counts: bool,
    scratch: &mut VepPhyloMsaScratch,
) -> usize {
    let sources = VaultEpistasisSources::from_bundle(vaults);
    let is_excised_query = excised_domain_host_bounds(anchor.len()).is_some();
    let selected = select_primary_vault_cluster(sources, anchor);
    let env_arr: [&VaultReader<LocalMmapStorage>; 1];
    let env_slice: &[&VaultReader<LocalMmapStorage>] = match sources.env {
        Some(env) => {
            env_arr = [env];
            &env_arr
        }
        None => &[],
    };
    let curated_pfam_cid = is_excised_query
        .then(|| {
            sources
                .pfam
                .and_then(|pfam| search_curated_pfam_domain_cluster(pfam, anchor))
        })
        .flatten();
    let excised_host_policy = if curated_pfam_cid.is_some() {
        ExcisedHostSearchPolicy::NativeLengthBoundsOnly
    } else {
        ExcisedHostSearchPolicy::ExpandIfShallow
    };

    let primary_cid = selected.map(|s| s.cluster_id);
    let base_params = vep_pool_params(primary_cid, excised_host_policy);
    let fb_params = vep_pool_params(None, excised_host_policy);
    let exp_params = vep_pool_params(primary_cid, ExcisedHostSearchPolicy::ExpandIfShallow);

    let mut staged = stage_vault_sequence_pool(sources, env_slice, anchor, selected, &base_params)
        .map(|(_, s)| s);

    if staged.as_ref().is_none_or(|s| s.msa_view().n_rows <= 1)
        && let Some((_, fallback)) = sources.fallback
        && selected.is_some_and(|s| !core::ptr::eq(s.vault, fallback))
        && let Some(fb_staged) =
            stage_pooled_sequence_msa_with_env_vaults(fallback, env_slice, anchor, &fb_params)
        && fb_staged.msa_view().n_rows > 1
    {
        staged = Some(fb_staged);
    }

    let mut seq_neff = staged
        .as_ref()
        .filter(|s| s.msa_view().n_rows > 1)
        .map_or(0.0, StagedSequencePool::seq_neff);

    let pfam_cid = (seq_neff < POOLED_EPISTASIS_EXCISED_PASS1B_NEFF_FLOOR)
        .then(|| {
            sources.pfam.and_then(|pfam| {
                curated_pfam_cid.or_else(|| search_best_pfam_fallback_cluster(pfam, anchor))
            })
        })
        .flatten();
    let pfam_params = PooledEpistasisParams {
        primary_cluster_id: pfam_cid,
        max_clusters: 1,
        max_seqs_per_cluster: MAX_VEP_POOL_ROWS - 1,
        potts_policy: PottsSolvePolicy::Skip,
        pass2_policy: EpistasisPoolPass2Policy::Pass1Only,
        ..PooledEpistasisParams::default()
    };
    if let (Some(pfam), Some(_)) = (sources.pfam, pfam_cid)
        && let Some(pfam_staged) =
            stage_pooled_sequence_msa_with_env_vaults(pfam, &[], anchor, &pfam_params)
        && pfam_staged.msa_view().n_rows > 1
        && pfam_staged.seq_neff() > seq_neff
    {
        seq_neff = pfam_staged.seq_neff();
        staged = Some(pfam_staged);
    }

    if curated_pfam_cid.is_some()
        && seq_neff < POOLED_EPISTASIS_EXCISED_PASS1B_NEFF_FLOOR
        && let Some((_, staged_exp)) =
            stage_vault_sequence_pool(sources, env_slice, anchor, selected, &exp_params)
        && staged_exp.msa_view().n_rows > 1
        && staged_exp.seq_neff() > seq_neff
    {
        staged = Some(staged_exp);
    }

    staged.map_or(0, |pool| {
        let msa_view = pool.msa_view();
        copy_staged_msa_view_into_scratch_inner(&msa_view, record_col_ins_counts, scratch)
    })
}

/// Extracts a Full-tier [`OwnedPvvepPhyloMsa`] live from attached `.pvault`s and optionally hoists
/// window-scoped [`OwnedVepAnalyticalMsa`] Durbin profiles in-memory from the exact same staged
/// homolog pool with zero second vault query and zero GEMME execution (`INV-VEP-INDEL-HYBRID-1`).
#[must_use]
pub fn extract_vault_phylo_msa_for_vep_with_analytical(
    anchor: &[Residue],
    _uniprot_id: Option<&str>,
    _anchor_cid: Option<P3dChainId>,
    vaults: &DmsVaultBundle,
    hoist_analytical: bool,
    scratch: &mut VepPhyloMsaScratch,
) -> Option<(OwnedPvvepPhyloMsa, Option<OwnedVepAnalyticalMsa>)> {
    let l_cols = anchor.len();
    if l_cols == 0 || l_cols > POOLED_EPISTASIS_MAX_QUERY_LEN {
        return None;
    }

    let n_rows =
        stage_and_copy_best_vault_pool_into_scratch(anchor, vaults, hoist_analytical, scratch);
    if n_rows <= 1 {
        return None;
    }

    let seq_hash64 = SeqHash64::compute(anchor).get();
    let flat_msa = core::mem::take(&mut scratch.flat_msa);
    let flat_ins = core::mem::take(&mut scratch.flat_ins);
    let col_ins_counts = core::mem::take(&mut scratch.col_ins_counts);
    let analytical_ins =
        hoist_analytical.then_some(FlatMsaInsertionInput::ColumnCounts(&col_ins_counts));
    let res = summarize_full_tier_phylo_msa_inner(
        &FullTierPhyloSummaryInput {
            anchor,
            flat_msa: &flat_msa,
            flat_ins: &flat_ins,
            n_rows,
            seq_hash64,
            anchor_policy: Shell0AnchorPolicy::ExcludeAnchor,
            analytical_ins,
        },
        scratch,
    );
    scratch.flat_msa = flat_msa;
    scratch.flat_ins = flat_ins;
    scratch.col_ins_counts = col_ins_counts;
    res
}

/// Extracts a Full-tier [`OwnedPvvepPhyloMsa`] live from attached `.pvault`s via `dms_scoring`'s
/// canonical sequence-only multi-cluster pooler (`primary_vault`, `fallback_vault`, `env_vault`,
/// and curated/fallback `pfam_vault` on shallow/excised queries), preserving real CSR insertion
/// events and excluding anchor row `0` from `shell 0` (`INV-V12-RUST-MODEB-POOLER-1`,
/// `INV-V12-RUST-SHELL0-NO-ANCHOR-1`).
///
/// Strictly opens zero `.p3d` files, executes zero `State3Di` augmentation, and requires zero
/// `tax.pvtax` metadata.
#[must_use]
pub fn extract_vault_phylo_msa_for_vep(
    anchor: &[Residue],
    uniprot_id: Option<&str>,
    anchor_cid: Option<P3dChainId>,
    vaults: &DmsVaultBundle,
    scratch: &mut VepPhyloMsaScratch,
) -> Option<OwnedPvvepPhyloMsa> {
    extract_vault_phylo_msa_for_vep_with_analytical(
        anchor, uniprot_id, anchor_cid, vaults, false, scratch,
    )
    .map(|(msa, _)| msa)
}

// ---------------------------------------------------------------------------
// PVVEP07 / PVVSHD04 Shared Canonical EvoV4 Feature Extraction (`INV-V40-POOLING-ORDER-3`,
// `INV-V40-LIVE-TRAIN-PARITY-9`) — Strictly Partitioned From Untouched PVVEP01!
// ---------------------------------------------------------------------------

/// Flanking window radius (`±10` columns) used for overhang-safe Boltzmann-weighted MSA flank indel persistence.
const INDEL_PERSIST_FLANK_WINDOW: usize = 10;

/// Inverse-distance Boltzmann temperature ($\beta = 8.0$) for weighted MSA flank indel persistence log-odds.
const INDEL_PERSIST_BOLTZ_BETA: f64 = 8.0;

/// Borrowed raw aligned pool input for canonical single-tier `EvoTowerV4` summarization
/// shared identically between `pvault-vep-train::phylo_msa` (`PVVSHD04`) and live
/// `pvault-query::dms_scoring::vep_features` (`INV-V40-LIVE-TRAIN-PARITY-9`).
#[derive(Copy, Clone)]
pub struct EvoV4RawPoolInput<'a> {
    pub anchor: &'a [Residue],
    /// Row-major `n_raw_rows × anchor.len()` canonical bytes (`0..20` AA, `20` gap); Row 0 = anchor.
    pub raw_msa: &'a [u8],
    /// Row-major `n_raw_rows × anchor.len()` binary insertion-open flags; Row 0 = anchor zeros.
    pub raw_ins: &'a [u8],
    /// Length `n_raw_rows` alignment-time query identities (`identities[0] = 1.0`, `1..` = homologs).
    pub raw_identities: &'a [f32],
    pub n_raw_rows: usize,
    /// When `true`, emit top-8 reciprocal canonical `J_Gauss` blocks (`Full` tier & live inference).
    pub emit_gauss_dca_j_pairs: bool,
    /// Optional inference-only Bayesian WT survival weight (`0.0` strictly during shard extraction).
    pub boltz_wt_gamma0: f32,
}

/// Typed bitflag summary of active `EvoTowerV4` auxiliary feature tracks in a single MSA tier.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct EvoV4TrackPresence(pub u8);

impl EvoV4TrackPresence {
    pub const HAS_BOLTZ_LOO: u8 = 1 << 0;
    pub const HAS_GEMME_WTFREE: u8 = 1 << 1;
    pub const HAS_TKF91_INDEL: u8 = 1 << 2;
    pub const HAS_GAUSS_DCA: u8 = 1 << 3;

    #[inline]
    #[must_use]
    pub const fn has_boltz_loo(self) -> bool {
        (self.0 & Self::HAS_BOLTZ_LOO) != 0
    }

    #[inline]
    #[must_use]
    pub const fn has_gemme_wtfree(self) -> bool {
        (self.0 & Self::HAS_GEMME_WTFREE) != 0
    }

    #[inline]
    #[must_use]
    pub const fn has_tkf91_indel(self) -> bool {
        (self.0 & Self::HAS_TKF91_INDEL) != 0
    }

    #[inline]
    #[must_use]
    pub const fn has_gauss_dca(self) -> bool {
        (self.0 & Self::HAS_GAUSS_DCA) != 0
    }
}

/// Canonical single-tier `EvoTowerV4` feature summary produced by
/// [`summarize_evo_v4_tier_from_raw_pool`] and reused verbatim by `PVVSHD04` extraction and live
/// [`EvoV5FeatureBundle`] inference.
#[derive(Clone, Debug)]
pub struct EvoV4TierSummary {
    pub seq_len: usize,
    pub n_eff: f32,
    pub n_raw_rows: usize,
    pub n_compressed_rows: usize,
    /// 0-based indices into the raw homolog slice (`0..n_raw_homologs`) retained after `HHfilter -diff`.
    pub selected_raw_hom_indices: Vec<usize>,
    /// Homolog-only Ekeberg-80% weights for the compressed homologs (`len == n_compressed_rows - 1`).
    pub comp_hom_weights: Vec<f32>,
    /// Populated 5-shell `log1p(shell_neff)` in IEEE-754 `f16` bits (`0` if shell absent).
    pub shell_log1p_neff_f16: [u16; NUM_PHYLO_SHELLS_V4],
    /// Populated 5-shell AA simplexes (`[L * 20]` `u8`, sum `0` or `255` per column).
    pub shell_profiles_u8: [Option<Vec<u8>>; NUM_PHYLO_SHELLS_V4],
    /// `[L * 4]` `f16` bits: `[t_hom, hom_div_rate, gap_frac, ins_rate]`.
    pub tier_scalars_f16: Vec<u16>,
    /// `[L]` homolog-only column coverage validity mask.
    pub has_msa_col: Vec<bool>,
    /// `[L * 20]` `u8` strictly non-anchor closest-homolog identity.
    pub evo_clade_jump_u8: Vec<u8>,
    /// `[L * 20]` `u8` strictly non-anchor Ekeberg-weighted evolutionary depth support.
    pub evo_clade_depth_u8: Vec<u8>,
    /// `[L * 20]` `f16` bits strictly WT-free LOO minimum-distance GEMME (`#33`).
    pub evo_gemme_epi_f16: Vec<u16>,
    /// `[L * 20]` `f16` bits strictly WT-free homolog-only GEMME independent (`#34`).
    pub evo_gemme_ind_f16: Vec<u16>,
    /// `[L * 20]` `f16` bits Multi-$\beta$ Boltzmann-LOO at $\beta = 4.0$ (`#35`).
    pub evo_boltz_loo_b4_f16: Vec<u16>,
    /// `[L * 20]` `f16` bits Multi-$\beta$ Boltzmann-LOO at $\beta = 16.0$ (`#36`).
    pub evo_boltz_loo_b16_f16: Vec<u16>,
    /// `[L * 4]` `f16` bits Boltzmann-weighted MSA flank indel persistence log-odds
    /// `[del_persist, ins_persist, span_gap_open, span_ins_open]` (`PVVSHD04` section `#37`).
    pub evo_tkf91_indel_f16: Vec<u16>,
    /// Homolog-only bitmask APC-MI CSR (`L + 1` local row offsets).
    pub apc_row_offsets: Vec<u32>,
    pub apc_edge_dst: Vec<u16>,
    pub apc_edge_val_f16: Vec<u16>,
    /// Homolog-only `GaussDCA(λ=0.8)` top-20 long-range (`|i-j| >= 6`) CSR (`L + 1` local row offsets).
    pub gauss_dca_row_offsets: Vec<u32>,
    pub gauss_dca_edge_dst: Vec<u16>,
    pub gauss_dca_edge_frob_f16: Vec<u16>,
    /// Canonical undirected (`src < dst`) top-8 reciprocal `J_Gauss` blocks (`408 B` each).
    pub gauss_dca_j_pairs: Vec<GaussDcaPairRecord>,
    /// Bitmask of active `EvoTowerV4` feature tracks (`Boltzmann-LOO`, `GEMME`, weighted flank indel persistence, `GaussDCA`).
    pub presence: EvoV4TrackPresence,
}

/// Owned Full-tier `PVVEP07` `EvoTowerV4` feature bundle for live standalone and vault inference
/// (`INV-V40-LIVE-TRAIN-PARITY-9`, `INV-V50-FUSION-3`, strictly separate from untouched `PVVEP01`
/// [`OwnedPvvepPhyloMsa`]).
#[derive(Clone, Debug)]
pub struct EvoV5FeatureBundle {
    pub seq_len: usize,
    pub n_eff_full: f32,
    pub msa_depth_raw: u32,
    pub msa_depth_compressed: u32,
    pub shell_log1p_neff: [f32; NUM_PHYLO_SHELLS_V4],
    pub shell_profiles_u8: [Option<Vec<u8>>; NUM_PHYLO_SHELLS_V4],
    pub tier_scalars: Vec<f32>,
    pub has_msa_col: Vec<bool>,
    pub evo_clade_jump_u8: Vec<u8>,
    pub evo_clade_depth_u8: Vec<u8>,
    pub boltz_loo_b4_f16: Vec<u16>,
    pub boltz_loo_b16_f16: Vec<u16>,
    pub e_ind_wtfree_f16: Vec<u16>,
    pub tkf91_indel_f16: Vec<u16>,
    pub has_boltz_loo: bool,
    pub has_tkf91_indel: bool,
    pub apc_row_offsets: Vec<u32>,
    pub apc_edge_dst: Vec<u16>,
    pub apc_edge_val: Vec<f32>,
    pub gauss_dca_row_offsets: Vec<u32>,
    pub gauss_dca_edge_dst: Vec<u16>,
    pub gauss_dca_edge_frob_f16: Vec<u16>,
    pub gauss_dca_j_pairs: Vec<GaussDcaPairRecord>,
    pub has_gauss_dca: bool,
    /// Optional production GEMME combined `ΔE` (`[L][20]`, higher = fitter, WT = 0.0) hoisted
    /// in the same single pass over the fetched `<= 2,048`-row pool for post-neural MSA pillar
    /// fusion (`INV-V50-FUSION-3`). NEVER fed to neural `EvoTowerV4`.
    pub prod_gemme_delta_e: Option<Vec<[f32; NUM_AA_CHANNELS]>>,
}

impl EvoV5FeatureBundle {
    /// Borrows this owned `EvoTowerV4` feature bundle as a zero-copy [`Pvvep07EvoMsaInput`]
    /// (`INV-V40-LIVE-TRAIN-PARITY-9`, `INV-V50-FUSION-3`).
    #[must_use]
    pub fn as_v5_input(&self) -> Pvvep07EvoMsaInput<'_> {
        let expected_aa = self.seq_len * NUM_AA_CHANNELS;
        let apc_mi = (self.apc_row_offsets.len() == self.seq_len + 1
            && self.apc_edge_dst.len() == self.apc_edge_val.len()
            && !self.apc_edge_dst.is_empty())
        .then_some(PvvepApcMiCsr {
            row_offsets: &self.apc_row_offsets,
            base_offset: 0,
            edge_dst: &self.apc_edge_dst,
            edge_val: &self.apc_edge_val,
            is_window_local: true,
        });
        let gauss_dca = (self.has_gauss_dca
            && self.gauss_dca_row_offsets.len() == self.seq_len + 1
            && self.gauss_dca_edge_dst.len() == self.gauss_dca_edge_frob_f16.len()
            && !self.gauss_dca_edge_dst.is_empty())
        .then_some(Pvvep07GaussDcaCsr {
            row_offsets: &self.gauss_dca_row_offsets,
            base_offset: 0,
            edge_dst: &self.gauss_dca_edge_dst,
            edge_frob_f16: &self.gauss_dca_edge_frob_f16,
            is_window_local: true,
        });
        let gauss_dca_j_pairs = (self.has_gauss_dca && !self.gauss_dca_j_pairs.is_empty())
            .then_some(self.gauss_dca_j_pairs.as_slice());
        Pvvep07EvoMsaInput {
            shell_profiles_u8: [
                self.shell_profiles_u8[0].as_deref(),
                self.shell_profiles_u8[1].as_deref(),
                self.shell_profiles_u8[2].as_deref(),
                self.shell_profiles_u8[3].as_deref(),
                self.shell_profiles_u8[4].as_deref(),
            ],
            shell_log1p_neff: self.shell_log1p_neff,
            tier_neff: self.n_eff_full,
            tier_scalars: (self.tier_scalars.len() == self.seq_len * NUM_TIER_SCALAR_CHANNELS)
                .then_some(self.tier_scalars.as_slice()),
            has_msa_col: &self.has_msa_col,
            tkf91_indel_f16: (self.has_tkf91_indel
                && self.tkf91_indel_f16.len() == self.seq_len * NUM_TKF91_INDEL_CHANNELS)
                .then_some(self.tkf91_indel_f16.as_slice()),
            evo_clade_jump_u8: (self.evo_clade_jump_u8.len() == expected_aa)
                .then_some(self.evo_clade_jump_u8.as_slice()),
            evo_clade_depth_u8: (self.evo_clade_depth_u8.len() == expected_aa)
                .then_some(self.evo_clade_depth_u8.as_slice()),
            boltz_loo_b4_f16: (self.has_boltz_loo && self.boltz_loo_b4_f16.len() == expected_aa)
                .then_some(self.boltz_loo_b4_f16.as_slice()),
            boltz_loo_b16_f16: (self.has_boltz_loo && self.boltz_loo_b16_f16.len() == expected_aa)
                .then_some(self.boltz_loo_b16_f16.as_slice()),
            e_ind_wtfree_f16: (self.e_ind_wtfree_f16.len() == expected_aa
                && (self.has_boltz_loo
                    || self.e_ind_wtfree_f16.iter().any(|&b| (b & 0x7FFF) != 0)))
            .then_some(self.e_ind_wtfree_f16.as_slice()),
            apc_mi,
            gauss_dca,
            gauss_dca_j_pairs,
            has_gauss_dca: self.has_gauss_dca,
            prod_gemme_delta_e: self
                .prod_gemme_delta_e
                .as_deref()
                .filter(|s| s.len() == self.seq_len),
        }
    }
}

impl From<EvoV4TierSummary> for EvoV5FeatureBundle {
    fn from(s: EvoV4TierSummary) -> Self {
        let mut shell_log1p_neff = [0.0f32; NUM_PHYLO_SHELLS_V4];
        for (dst, &bits) in shell_log1p_neff
            .iter_mut()
            .zip(s.shell_log1p_neff_f16.iter())
        {
            *dst = f16_bits_to_f32(bits);
        }
        let tier_scalars: Vec<f32> = s
            .tier_scalars_f16
            .into_iter()
            .map(f16_bits_to_f32)
            .collect();
        let apc_edge_val: Vec<f32> = s
            .apc_edge_val_f16
            .into_iter()
            .map(f16_bits_to_f32)
            .collect();
        Self {
            seq_len: s.seq_len,
            n_eff_full: f16_bits_to_f32(f32_to_f16_bits(s.n_eff)),
            msa_depth_raw: u32::try_from(s.n_raw_rows).unwrap_or(u32::MAX),
            msa_depth_compressed: u32::try_from(s.n_compressed_rows).unwrap_or(u32::MAX),
            shell_log1p_neff,
            shell_profiles_u8: s.shell_profiles_u8,
            tier_scalars,
            has_msa_col: s.has_msa_col,
            evo_clade_jump_u8: s.evo_clade_jump_u8,
            evo_clade_depth_u8: s.evo_clade_depth_u8,
            boltz_loo_b4_f16: s.evo_boltz_loo_b4_f16,
            boltz_loo_b16_f16: s.evo_boltz_loo_b16_f16,
            e_ind_wtfree_f16: s.evo_gemme_ind_f16,
            tkf91_indel_f16: s.evo_tkf91_indel_f16,
            has_boltz_loo: s.presence.has_boltz_loo(),
            has_tkf91_indel: s.presence.has_tkf91_indel(),
            apc_row_offsets: s.apc_row_offsets,
            apc_edge_dst: s.apc_edge_dst,
            apc_edge_val,
            gauss_dca_row_offsets: s.gauss_dca_row_offsets,
            gauss_dca_edge_dst: s.gauss_dca_edge_dst,
            gauss_dca_edge_frob_f16: s.gauss_dca_edge_frob_f16,
            gauss_dca_j_pairs: s.gauss_dca_j_pairs,
            has_gauss_dca: s.presence.has_gauss_dca(),
            prod_gemme_delta_e: None,
        }
    }
}

/// Computes strictly homolog-only, overhang-safe Boltzmann-weighted MSA flank indel persistence
/// log-odds tracks `[del_persist, ins_persist, span_gap_open, span_ins_open]` (`[L * 4]` `f16`
/// bits, `PVVSHD04` section `#37`) in $O(N_{\text{hom}} \cdot L)$ (`INV-V40-POOLING-ORDER-3`,
/// `INV-V40-SHARD-V4-2`).
///
/// Uses an empirical inverse-distance Boltzmann weight $\exp(-\beta (1 - \text{id}))$ over
/// homologs possessing non-gap flanking residues within $\pm 10$ columns, scaled by local
/// homolog conservation `t_hom / beta`.
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    reason = "Clamped weighted indel persistence in [-4.0, 4.0] and spanning frequencies in [0.0, 1.0] fit cleanly in f32/f16"
)]
pub fn compute_weighted_indel_persistence_f16(
    hom_msa: &[u8],
    hom_ins: &[u8],
    hom_identities: &[f32],
    t_hom: &[f32],
    n_hom: usize,
    l_cols: usize,
) -> (Vec<u16>, bool) {
    let mut out = vec![0u16; l_cols * NUM_TKF91_INDEL_CHANNELS];
    if n_hom == 0
        || l_cols == 0
        || hom_msa.len() < n_hom * l_cols
        || hom_ins.len() < n_hom * l_cols
        || hom_identities.len() < n_hom
        || t_hom.len() < l_cols
    {
        return (out, false);
    }

    let mut n_span = vec![0u32; l_cols];
    let mut n_del = vec![0u32; l_cols];
    let mut n_ins = vec![0u32; l_cols];
    let mut z_del = vec![0.0f64; l_cols];
    let mut z_nodel = vec![0.0f64; l_cols];
    let mut z_ins = vec![0.0f64; l_cols];
    let mut z_noins = vec![0.0f64; l_cols];
    let mut has_left = vec![false; l_cols];

    for r in 0..n_hom {
        let id = hom_identities[r];
        if !id.is_finite() {
            continue;
        }
        let d_ham = f64::from((1.0 - id).clamp(0.0, 1.0));
        let exp_d = (-INDEL_PERSIST_BOLTZ_BETA * d_ham).exp();
        let row = &hom_msa[r * l_cols..(r + 1) * l_cols];
        let ins_row = &hom_ins[r * l_cols..(r + 1) * l_cols];

        // Forward pass: does row have a non-gap residue within left flank `[c - 10 .. c)`?
        let mut last_ng: Option<usize> = None;
        for (c, &b) in row.iter().enumerate() {
            has_left[c] =
                c == 0 || last_ng.is_some_and(|pos| c - pos <= INDEL_PERSIST_FLANK_WINDOW);
            if b < FLAT_MSA_GAP_BYTE {
                last_ng = Some(c);
            }
        }

        // Backward pass: combine with right flank `(c .. c + 10]` and accumulate weighted sums.
        let mut next_ng: Option<usize> = None;
        for c in (0..l_cols).rev() {
            let right_ok =
                c + 1 == l_cols || next_ng.is_some_and(|pos| pos - c <= INDEL_PERSIST_FLANK_WINDOW);
            if row[c] < FLAT_MSA_GAP_BYTE {
                next_ng = Some(c);
            }
            if has_left[c] && right_ok {
                n_span[c] += 1;
                if row[c] >= FLAT_MSA_GAP_BYTE {
                    n_del[c] += 1;
                    z_del[c] += exp_d;
                } else {
                    z_nodel[c] += exp_d;
                }
                if ins_row[c] != 0 {
                    n_ins[c] += 1;
                    z_ins[c] += exp_d;
                } else {
                    z_noins[c] += exp_d;
                }
            }
        }
    }

    let eps = (-INDEL_PERSIST_BOLTZ_BETA).exp();
    let mut has_any = false;
    for c in 0..l_cols {
        if n_span[c] == 0 {
            continue;
        }
        has_any = true;
        let t_loc = f64::from(t_hom[c].clamp(0.0, 1.0)).max(0.05);
        let scale = t_loc / INDEL_PERSIST_BOLTZ_BETA;
        let del_persist =
            (scale * ((z_del[c] + eps) / (1.0 + z_nodel[c])).ln()).clamp(-4.0, 4.0) as f32;
        let ins_persist =
            (scale * ((z_ins[c] + eps) / (1.0 + z_noins[c])).ln()).clamp(-4.0, 4.0) as f32;
        let inv_span = 1.0 / f64::from(n_span[c]);
        let span_gap_open = (f64::from(n_del[c]) * inv_span).clamp(0.0, 1.0) as f32;
        let span_ins_open = (f64::from(n_ins[c]) * inv_span).clamp(0.0, 1.0) as f32;
        let base = c * NUM_TKF91_INDEL_CHANNELS;
        out[base] = f32_to_f16_bits(del_persist);
        out[base + 1] = f32_to_f16_bits(ins_persist);
        out[base + 2] = f32_to_f16_bits(span_gap_open);
        out[base + 3] = f32_to_f16_bits(span_ins_open);
    }
    (out, has_any)
}

/// Computes the unpruned `>90%` vertebrate shell (`shell 0`) strictly on raw homolog rows using
/// $O(M_{90} \cdot L)$ Henikoff weights (preventing Ekeberg-80% collapse on close vertebrate clades).
#[expect(
    clippy::cast_possible_truncation,
    reason = "log1p(unique_count) for <= 2048 rows fits cleanly in f32/f16"
)]
fn summarize_v4_gt90_shell(
    raw_hom_msa: &[u8],
    raw_hom_ids: &[f32],
    n_raw_hom: usize,
    l_cols: usize,
) -> Option<(u16, Vec<u8>)> {
    let mut gt90_rows: Vec<usize> = Vec::new();
    for (r, &id) in raw_hom_ids.iter().enumerate().take(n_raw_hom) {
        if id.is_finite() && id > 0.90 {
            gt90_rows.push(r);
        }
    }
    if gt90_rows.is_empty() {
        return None;
    }

    let m90 = gt90_rows.len();
    let mut sub_msa = Vec::with_capacity(m90 * l_cols);
    let mut row_hashes: Vec<(u64, usize)> = Vec::with_capacity(m90);
    for (sub_i, &orig_r) in gt90_rows.iter().enumerate() {
        let row = &raw_hom_msa[orig_r * l_cols..(orig_r + 1) * l_cols];
        sub_msa.extend_from_slice(row);
        row_hashes.push((pvault_core::hash::Fnv1a64::hash_bytes(row), sub_i));
    }

    // Count exact unique >90% homologs so shell Neff reflects genuine vertebrate depth without
    // collapsing under Ekeberg-80%.
    row_hashes.sort_unstable_by(|&(ha, ia), &(hb, ib)| {
        ha.cmp(&hb).then_with(|| {
            sub_msa[ia * l_cols..(ia + 1) * l_cols].cmp(&sub_msa[ib * l_cols..(ib + 1) * l_cols])
        })
    });
    let mut unique_cnt = 0usize;
    let mut prev: Option<(u64, usize)> = None;
    for (h, idx) in row_hashes {
        let is_dup = prev.is_some_and(|(ph, pi)| {
            ph == h
                && sub_msa[pi * l_cols..(pi + 1) * l_cols]
                    == sub_msa[idx * l_cols..(idx + 1) * l_cols]
        });
        if !is_dup {
            unique_cnt += 1;
            prev = Some((h, idx));
        }
    }

    let weights = compute_henikoff_weights(&sub_msa, m90, l_cols);
    let log_neff_f16 = f32_to_f16_bits((unique_cnt.max(1) as f64).ln_1p() as f32);
    let mut profile = vec![0u8; l_cols * NUM_AA_CHANNELS];
    for c in 0..l_cols {
        let mut aa_w = [0.0f64; NUM_AA_CHANNELS];
        for (r, &w) in weights.iter().enumerate().take(m90) {
            let b = sub_msa[r * l_cols + c];
            if b < FLAT_MSA_GAP_BYTE && w.is_finite() && w > 0.0 {
                aa_w[usize::from(b)] += w;
            }
        }
        let q = quantize_simplex_20_u8(&aa_w);
        profile[c * NUM_AA_CHANNELS..(c + 1) * NUM_AA_CHANNELS].copy_from_slice(&q);
    }
    Some((log_neff_f16, profile))
}

/// Computes `EvoTowerV4` shells `1..=4` (`70-90%`, `50-70%`, `30-50%`, `<30%`) strictly on
/// compressed homolog rows with homolog-only Ekeberg-80% weights.
#[expect(
    clippy::cast_possible_truncation,
    reason = "log1p(shell_neff) for <= 512 rows fits cleanly in f32/f16"
)]
fn populate_v4_shells_1_to_4(
    comp_hom_msa: &[u8],
    comp_hom_ids: &[f32],
    comp_hom_weights: &[f32],
    n_comp_hom: usize,
    l_cols: usize,
    shell_log1p_neff_f16: &mut [u16; NUM_PHYLO_SHELLS_V4],
    shell_profiles_u8: &mut [Option<Vec<u8>>; NUM_PHYLO_SHELLS_V4],
) {
    let mut bins: [Vec<usize>; 4] = Default::default();
    for (r, &id) in comp_hom_ids.iter().enumerate().take(n_comp_hom) {
        if !id.is_finite() || id > 0.90 {
            continue;
        }
        let b_idx = if id > 0.70 {
            0 // shell 1: (0.70, 0.90]
        } else if id > 0.50 {
            1 // shell 2: (0.50, 0.70]
        } else if id >= 0.30 {
            2 // shell 3: [0.30, 0.50]
        } else {
            3 // shell 4: < 0.30
        };
        bins[b_idx].push(r);
    }

    for (b_idx, rows) in bins.iter().enumerate() {
        if rows.is_empty() {
            continue;
        }
        let shell_idx = b_idx + 1;
        let shell_neff: f64 = rows
            .iter()
            .map(|&r| f64::from(comp_hom_weights.get(r).copied().unwrap_or(0.0).max(0.0)))
            .sum();
        if !(shell_neff.is_finite() && shell_neff > 0.0) {
            continue;
        }
        shell_log1p_neff_f16[shell_idx] = f32_to_f16_bits(shell_neff.ln_1p() as f32);
        let mut prof = vec![0u8; l_cols * NUM_AA_CHANNELS];
        for c in 0..l_cols {
            let mut aa_w = [0.0f64; NUM_AA_CHANNELS];
            for &r in rows {
                let b = comp_hom_msa[r * l_cols + c];
                if b < FLAT_MSA_GAP_BYTE {
                    let w = f64::from(comp_hom_weights[r]);
                    if w.is_finite() && w > 0.0 {
                        aa_w[usize::from(b)] += w;
                    }
                }
            }
            let q = quantize_simplex_20_u8(&aa_w);
            prof[c * NUM_AA_CHANNELS..(c + 1) * NUM_AA_CHANNELS].copy_from_slice(&q);
        }
        shell_profiles_u8[shell_idx] = Some(prof);
    }
}

/// Computes strictly homolog-only per-residue scalar tracks `[t_hom, hom_div_rate, gap_frac, ins_rate]`
/// (`[L * 4]` `f16` bits) and column validity mask `has_msa_col`.
#[expect(
    clippy::cast_possible_truncation,
    reason = "Normalized conservation, entropy, gap, and insertion rates are strictly in [0.0, 1.0]"
)]
fn compute_v4_homolog_tier_scalars_f16(
    comp_hom_msa: &[u8],
    comp_hom_ins: &[u8],
    comp_hom_weights: &[f32],
    t_hom: &[f32],
    n_comp_hom: usize,
    l_cols: usize,
) -> (Vec<u16>, Vec<bool>) {
    let mut scalars = vec![0u16; l_cols * NUM_TIER_SCALAR_CHANNELS];
    let mut has_col = vec![false; l_cols];
    let inv_log2_20 = 1.0f64 / 20.0f64.log2();
    let min_eligible = if n_comp_hom >= 2 { 2usize } else { 1usize };

    for c in 0..l_cols {
        let mut eligible = 0usize;
        let mut total_w = 0.0f64;
        let mut non_gap_w = 0.0f64;
        let mut ins_w = 0.0f64;
        let mut aa_w = [0.0f64; NUM_AA_CHANNELS];

        for r in 0..n_comp_hom {
            let w = f64::from(comp_hom_weights[r]);
            if !(w.is_finite() && w > 0.0) {
                continue;
            }
            eligible += 1;
            total_w += w;
            if comp_hom_ins[r * l_cols + c] != 0 {
                ins_w += w;
            }
            let b = comp_hom_msa[r * l_cols + c];
            if b < FLAT_MSA_GAP_BYTE {
                aa_w[usize::from(b)] += w;
                non_gap_w += w;
            }
        }

        has_col[c] = eligible >= min_eligible && total_w > 0.0 && non_gap_w > 0.0;
        let gap_frac = if total_w > 0.0 {
            (1.0 - non_gap_w / total_w).clamp(0.0, 1.0) as f32
        } else {
            0.0
        };
        let ins_rate = if total_w > 0.0 {
            (ins_w / total_w).clamp(0.0, 1.0) as f32
        } else {
            0.0
        };
        let div_rate = if non_gap_w > 0.0 {
            let inv_ng = 1.0 / non_gap_w;
            let mut h = 0.0f64;
            for &wa in &aa_w {
                if wa > 0.0 {
                    let p = wa * inv_ng;
                    h -= p * p.log2();
                }
            }
            (h * inv_log2_20).clamp(0.0, 1.0) as f32
        } else {
            0.0
        };
        let t_c = t_hom.get(c).copied().unwrap_or(0.0).clamp(0.0, 1.0);
        let dst = c * NUM_TIER_SCALAR_CHANNELS;
        scalars[dst] = f32_to_f16_bits(t_c);
        scalars[dst + 1] = f32_to_f16_bits(div_rate);
        scalars[dst + 2] = f32_to_f16_bits(gap_frac);
        scalars[dst + 3] = f32_to_f16_bits(ins_rate);
    }

    (scalars, has_col)
}

/// Encodes `[L][20]` `f32` potentials into IEEE-754 `f16` bits (`[L * 20]`), returning `true`
/// iff at least one non-zero finite value was written.
fn encode_aa20_potentials_f16(src: &[[f32; NUM_AA_CHANNELS]], l_cols: usize) -> (Vec<u16>, bool) {
    let mut out = vec![0u16; l_cols * NUM_AA_CHANNELS];
    if src.len() != l_cols {
        return (out, false);
    }
    let mut any_nz = false;
    for (c, row) in src.iter().enumerate() {
        let base = c * NUM_AA_CHANNELS;
        for (a, &v) in row.iter().enumerate() {
            let bits = f32_to_f16_bits(if v.is_finite() { v } else { 0.0 });
            out[base + a] = bits;
            if (bits & 0x7FFF) != 0 {
                any_nz = true;
            }
        }
    }
    (out, any_nz)
}

struct EvoV4CompressedHomPool {
    selected_raw_hom_indices: Vec<usize>,
    comp_hom_msa: Vec<u8>,
    comp_hom_ins: Vec<u8>,
    comp_hom_ids: Vec<f32>,
    comp_full_msa: Vec<u8>,
    comp_full_ins: Vec<u8>,
    comp_full_ids: Vec<f32>,
    comp_full_weights: Vec<f32>,
    comp_hom_weights: Vec<f32>,
    n_eff: f32,
}

fn compress_and_weight_v4_pool(
    input: &EvoV4RawPoolInput<'_>,
    n_raw: usize,
    l_cols: usize,
) -> Option<EvoV4CompressedHomPool> {
    let n_raw_hom = n_raw - 1;
    let raw_hom_msa = &input.raw_msa[l_cols..n_raw * l_cols];
    let raw_hom_ins = &input.raw_ins[l_cols..n_raw * l_cols];
    let raw_hom_ids = &input.raw_identities[1..n_raw];

    let selected_raw_hom_indices = if n_raw_hom <= V4_COMPRESSED_MAX_HOMOLOGS {
        (0..n_raw_hom).collect()
    } else {
        let strategy = MsaPoolingStrategy::HhfilterTileBalanced {
            max_id: pvault_core::types::Percentage::new(90)
                .unwrap_or(pvault_core::types::Percentage::FULL),
            target_depth: std::num::NonZeroU16::new(
                u16::try_from(V4_COMPRESSED_MAX_HOMOLOGS).unwrap_or(511),
            )
            .unwrap_or(std::num::NonZeroU16::MIN),
            tile_len: std::num::NonZeroU16::new(32).unwrap_or(std::num::NonZeroU16::MIN),
        };
        hhfilter_diff_tile_balanced_select(raw_hom_msa, n_raw_hom, l_cols, strategy)
    };

    let n_comp_hom = selected_raw_hom_indices.len();
    if n_comp_hom == 0 {
        return None;
    }
    let n_comp_rows = 1 + n_comp_hom;

    let mut comp_hom_msa = Vec::with_capacity(n_comp_hom * l_cols);
    let mut comp_hom_ins = Vec::with_capacity(n_comp_hom * l_cols);
    let mut comp_hom_ids = Vec::with_capacity(n_comp_hom);
    for &hr in &selected_raw_hom_indices {
        comp_hom_msa.extend_from_slice(&raw_hom_msa[hr * l_cols..(hr + 1) * l_cols]);
        comp_hom_ins.extend_from_slice(&raw_hom_ins[hr * l_cols..(hr + 1) * l_cols]);
        comp_hom_ids.push(raw_hom_ids[hr]);
    }

    let ekeberg = compute_ekeberg_weights_and_neff(&comp_hom_msa, n_comp_hom, l_cols);
    let n_eff = if ekeberg.neff.is_finite() && ekeberg.neff >= 1.0 {
        ekeberg.neff
    } else {
        1.0
    };

    let mut comp_full_msa = Vec::with_capacity(n_comp_rows * l_cols);
    comp_full_msa.extend_from_slice(&input.raw_msa[..l_cols]);
    comp_full_msa.extend_from_slice(&comp_hom_msa);
    let mut comp_full_ins = Vec::with_capacity(n_comp_rows * l_cols);
    comp_full_ins.extend_from_slice(&input.raw_ins[..l_cols]);
    comp_full_ins.extend_from_slice(&comp_hom_ins);
    let mut comp_full_ids = Vec::with_capacity(n_comp_rows);
    comp_full_ids.push(1.0f32);
    comp_full_ids.extend_from_slice(&comp_hom_ids);
    let mut comp_full_weights = Vec::with_capacity(n_comp_rows);
    comp_full_weights.push(0.0f32);
    comp_full_weights.extend_from_slice(&ekeberg.weights);

    Some(EvoV4CompressedHomPool {
        selected_raw_hom_indices,
        comp_hom_msa,
        comp_hom_ins,
        comp_hom_ids,
        comp_full_msa,
        comp_full_ins,
        comp_full_ids,
        comp_full_weights,
        comp_hom_weights: ekeberg.weights,
        n_eff,
    })
}

struct EvoV4BoltzAndDcaOutputs {
    evo_boltz_loo_b4_f16: Vec<u16>,
    evo_boltz_loo_b16_f16: Vec<u16>,
    evo_gemme_epi_f16: Vec<u16>,
    evo_gemme_ind_f16: Vec<u16>,
    apc_row_offsets: Vec<u32>,
    apc_edge_dst: Vec<u16>,
    apc_edge_val_f16: Vec<u16>,
    gauss_dca_row_offsets: Vec<u32>,
    gauss_dca_edge_dst: Vec<u16>,
    gauss_dca_edge_frob_f16: Vec<u16>,
    gauss_dca_j_pairs: Vec<GaussDcaPairRecord>,
    presence_bits: u8,
}

fn compute_v4_boltz_apc_and_gauss_dca(
    input: &EvoV4RawPoolInput<'_>,
    pool: &EvoV4CompressedHomPool,
    l_cols: usize,
    mi_scratch: &mut BitmaskMiScratch,
) -> EvoV4BoltzAndDcaOutputs {
    let n_comp_hom = pool.comp_hom_weights.len();
    let n_comp_rows = 1 + n_comp_hom;
    let boltz_opt = compute_boltzmann_loo_from_homologs(
        input.anchor,
        &pool.comp_hom_msa,
        &pool.comp_hom_weights,
        n_comp_hom,
        BoltzmannLooParams {
            distance_scope: GemmeDistanceScope::AlignedDomainColumns,
            wt_gamma0: input.boltz_wt_gamma0,
        },
    );
    let mut presence_bits = 0u8;
    let (evo_boltz_loo_b4_f16, evo_boltz_loo_b16_f16, evo_gemme_epi_f16, evo_gemme_ind_f16) =
        if let Some(b) = boltz_opt {
            let (b4, nz4) = encode_aa20_potentials_f16(&b.phi_b4, l_cols);
            let (b16, nz16) = encode_aa20_potentials_f16(&b.phi_b16, l_cols);
            let (epi, nz_epi) = encode_aa20_potentials_f16(&b.e_epi_wtfree, l_cols);
            let (ind, nz_ind) = encode_aa20_potentials_f16(&b.e_ind_wtfree, l_cols);
            if nz4 || nz16 {
                presence_bits |= EvoV4TrackPresence::HAS_BOLTZ_LOO;
            }
            if nz_epi || nz_ind {
                presence_bits |= EvoV4TrackPresence::HAS_GEMME_WTFREE;
            }
            (b4, b16, epi, ind)
        } else {
            let z = vec![0u16; l_cols * NUM_AA_CHANNELS];
            (z.clone(), z.clone(), z.clone(), z)
        };

    let mut apc_row_offsets = Vec::with_capacity(l_cols + 1);
    let mut apc_edge_dst = Vec::new();
    let mut apc_edge_val_f16 = Vec::new();
    append_bitmask_apc_mi_csr(
        &pool.comp_hom_msa,
        n_comp_hom,
        l_cols,
        mi_scratch,
        &mut apc_row_offsets,
        &mut apc_edge_dst,
        &mut apc_edge_val_f16,
    );

    let (gauss_dca_row_offsets, gauss_dca_edge_dst, gauss_dca_edge_frob_f16, gauss_dca_j_pairs) =
        if pool.n_eff >= MIN_POTTS_EFFECTIVE_NEFF
            && let Some(dca) = solve_homolog_gauss_dca_from_flat_msa(
                &pool.comp_full_msa,
                n_comp_rows,
                l_cols,
                pool.n_eff,
                input.emit_gauss_dca_j_pairs,
            )
        {
            if !dca.edge_dst.is_empty() {
                presence_bits |= EvoV4TrackPresence::HAS_GAUSS_DCA;
            }
            (
                dca.row_offsets,
                dca.edge_dst,
                dca.edge_frob_apc_f16,
                dca.j_pairs,
            )
        } else {
            (vec![0u32; l_cols + 1], Vec::new(), Vec::new(), Vec::new())
        };

    EvoV4BoltzAndDcaOutputs {
        evo_boltz_loo_b4_f16,
        evo_boltz_loo_b16_f16,
        evo_gemme_epi_f16,
        evo_gemme_ind_f16,
        apc_row_offsets,
        apc_edge_dst,
        apc_edge_val_f16,
        gauss_dca_row_offsets,
        gauss_dca_edge_dst,
        gauss_dca_edge_frob_f16,
        gauss_dca_j_pairs,
        presence_bits,
    }
}

/// Canonical single-tier `EvoTowerV4` feature summarizer implementing `INV-V40-POOLING-ORDER-3`
/// and `INV-V40-SHARD-V4-2`, called identically by `PVVSHD04` training extraction (`phylo_msa.rs`)
/// and live `PVVEP07` inference (`vep_features.rs`).
#[must_use]
pub fn summarize_evo_v4_tier_from_raw_pool(
    input: &EvoV4RawPoolInput<'_>,
    mi_scratch: &mut BitmaskMiScratch,
) -> Option<EvoV4TierSummary> {
    let l_cols = input.anchor.len();
    let n_raw = input.n_raw_rows.min(MAX_VEP_V4_POOL_ROWS);
    if l_cols == 0
        || n_raw <= 1
        || input.raw_msa.len() < n_raw * l_cols
        || input.raw_ins.len() < n_raw * l_cols
        || input.raw_identities.len() < n_raw
    {
        return None;
    }

    let n_raw_hom = n_raw - 1;
    let raw_hom_msa = &input.raw_msa[l_cols..n_raw * l_cols];
    let raw_hom_ins = &input.raw_ins[l_cols..n_raw * l_cols];
    let raw_hom_ids = &input.raw_identities[1..n_raw];

    // Step 1 (on unpruned raw homolog pool): unpruned >90% vertebrate shell + weighted flank indel persistence.
    let t_hom_raw = compute_homolog_conservation_trace(raw_hom_msa, n_raw_hom, l_cols);
    let mut shell_log1p_neff_f16 = [0u16; NUM_PHYLO_SHELLS_V4];
    let mut shell_profiles_u8: [Option<Vec<u8>>; NUM_PHYLO_SHELLS_V4] =
        [None, None, None, None, None];
    if let Some((log_neff_90, prof_90)) =
        summarize_v4_gt90_shell(raw_hom_msa, raw_hom_ids, n_raw_hom, l_cols)
    {
        shell_log1p_neff_f16[0] = log_neff_90;
        shell_profiles_u8[0] = Some(prof_90);
    }
    let (evo_tkf91_indel_f16, has_tkf91_indel) = compute_weighted_indel_persistence_f16(
        raw_hom_msa,
        raw_hom_ins,
        raw_hom_ids,
        &t_hom_raw,
        n_raw_hom,
        l_cols,
    );

    // Steps 2-3: INV-V40-POOLING-ORDER-3 compression (>512 -> 512) + homolog-only Ekeberg weights.
    let pool = compress_and_weight_v4_pool(input, n_raw, l_cols)?;
    let n_comp_hom = pool.comp_hom_weights.len();
    let n_comp_rows = 1 + n_comp_hom;

    // Step 4: Shells 1..4 (`70-90%`, `50-70%`, `30-50%`, `<30%`), scalars, and clade-jump/depth.
    populate_v4_shells_1_to_4(
        &pool.comp_hom_msa,
        &pool.comp_hom_ids,
        &pool.comp_hom_weights,
        n_comp_hom,
        l_cols,
        &mut shell_log1p_neff_f16,
        &mut shell_profiles_u8,
    );
    let t_hom_comp = compute_homolog_conservation_trace(&pool.comp_hom_msa, n_comp_hom, l_cols);
    let (tier_scalars_f16, has_msa_col) = compute_v4_homolog_tier_scalars_f16(
        &pool.comp_hom_msa,
        &pool.comp_hom_ins,
        &pool.comp_hom_weights,
        &t_hom_comp,
        n_comp_hom,
        l_cols,
    );
    let mut evo_clade_jump_u8 = Vec::with_capacity(l_cols * NUM_AA_CHANNELS);
    let mut evo_clade_depth_u8 = Vec::with_capacity(l_cols * NUM_AA_CHANNELS);
    append_tier_clade_jump_and_depth(
        &TierPhyloSummaryInput {
            anchor: input.anchor,
            msa: &pool.comp_full_msa,
            ins: &pool.comp_full_ins,
            identities: &pool.comp_full_ids,
            weights: &pool.comp_full_weights,
            n_rows: n_comp_rows,
            effective_neff: pool.n_eff,
        },
        &mut evo_clade_jump_u8,
        &mut evo_clade_depth_u8,
    );

    // Steps 5-7: Homolog-only Boltzmann-LOO (b4, b16), APC-MI CSR, and GaussDCA(lambda=0.8).
    let dca_out = compute_v4_boltz_apc_and_gauss_dca(input, &pool, l_cols, mi_scratch);
    let mut presence_bits = dca_out.presence_bits;
    if has_tkf91_indel {
        presence_bits |= EvoV4TrackPresence::HAS_TKF91_INDEL;
    }

    Some(EvoV4TierSummary {
        seq_len: l_cols,
        n_eff: pool.n_eff,
        n_raw_rows: n_raw,
        n_compressed_rows: n_comp_rows,
        selected_raw_hom_indices: pool.selected_raw_hom_indices,
        comp_hom_weights: pool.comp_hom_weights,
        shell_log1p_neff_f16,
        shell_profiles_u8,
        tier_scalars_f16,
        has_msa_col,
        evo_clade_jump_u8,
        evo_clade_depth_u8,
        evo_gemme_epi_f16: dca_out.evo_gemme_epi_f16,
        evo_gemme_ind_f16: dca_out.evo_gemme_ind_f16,
        evo_boltz_loo_b4_f16: dca_out.evo_boltz_loo_b4_f16,
        evo_boltz_loo_b16_f16: dca_out.evo_boltz_loo_b16_f16,
        evo_tkf91_indel_f16,
        apc_row_offsets: dca_out.apc_row_offsets,
        apc_edge_dst: dca_out.apc_edge_dst,
        apc_edge_val_f16: dca_out.apc_edge_val_f16,
        gauss_dca_row_offsets: dca_out.gauss_dca_row_offsets,
        gauss_dca_edge_dst: dca_out.gauss_dca_edge_dst,
        gauss_dca_edge_frob_f16: dca_out.gauss_dca_edge_frob_f16,
        gauss_dca_j_pairs: dca_out.gauss_dca_j_pairs,
        presence: EvoV4TrackPresence(presence_bits),
    })
}

/// Summarizes a raw aligned homolog pool (`n_rows × anchor.len()`, Row 0 = anchor) directly into
/// a Full-tier [`EvoV5FeatureBundle`] plus optional single-pass [`OwnedVepAnalyticalMsa`] Durbin
/// indel profiles (`INV-V40-POOLING-ORDER-3`, `INV-V40-LIVE-TRAIN-PARITY-9`, `INV-V50-FUSION-3`).
///
/// Computes production GEMME combined `ΔE` (`prod_gemme_delta_e`) in the same pass over the
/// fetched `<= 2,048`-row pool (strictly live-inference only; `pvault-vep-train` calls
/// [`summarize_evo_v4_tier_from_raw_pool`] directly and never runs `prod_gemme`).
#[must_use]
pub fn summarize_evo_v5_from_raw_pool(
    anchor: &[Residue],
    raw_msa: &[u8],
    raw_ins: &[u8],
    n_raw_rows: usize,
    boltz_wt_gamma0: f32,
    analytical_ins: Option<FlatMsaInsertionInput<'_>>,
    mi_scratch: &mut BitmaskMiScratch,
) -> Option<(EvoV5FeatureBundle, Option<OwnedVepAnalyticalMsa>)> {
    let l_cols = anchor.len();
    let take_rows = n_raw_rows.min(MAX_VEP_V4_POOL_ROWS);
    if l_cols == 0
        || take_rows <= 1
        || raw_msa.len() < take_rows * l_cols
        || raw_ins.len() < take_rows * l_cols
    {
        return None;
    }
    let msa_slice = &raw_msa[..take_rows * l_cols];
    let mut raw_identities = Vec::with_capacity(take_rows);
    raw_identities.push(1.0f32);
    for r in 1..take_rows {
        let row = &msa_slice[r * l_cols..(r + 1) * l_cols];
        raw_identities.push(compute_row_identity_to_anchor(&msa_slice[..l_cols], row));
    }
    let summary = summarize_evo_v4_tier_from_raw_pool(
        &EvoV4RawPoolInput {
            anchor,
            raw_msa: msa_slice,
            raw_ins: &raw_ins[..take_rows * l_cols],
            raw_identities: &raw_identities,
            n_raw_rows: take_rows,
            emit_gauss_dca_j_pairs: true,
            boltz_wt_gamma0,
        },
        mi_scratch,
    )?;
    let pool_neff = summary.n_eff;
    let prod_gemme_delta_e = if take_rows >= MIN_GEMME_SAMPLED_ROWS {
        compute_gemme_epistasis_from_flat_msa(anchor, msa_slice, take_rows, pool_neff).and_then(
            |mut g| {
                if g.dms_delta_e_combined.len() != l_cols {
                    return None;
                }
                let mut any_nz = false;
                for row in &mut g.dms_delta_e_combined {
                    for v in row.iter_mut() {
                        if v.is_finite() {
                            if *v != 0.0_f32 {
                                any_nz = true;
                            }
                        } else {
                            *v = 0.0_f32;
                        }
                    }
                }
                any_nz.then_some(g.dms_delta_e_combined)
            },
        )
    } else {
        None
    };

    let analytical = analytical_ins.map(|ins_input| {
        let profiles = hoist_column_indel_profiles_from_flat_msa(
            anchor, msa_slice, take_rows, ins_input, pool_neff,
        );
        let r_msa = f64::from(MsaFusionContext::new_sanitized(pool_neff, 1.0).reliability());
        OwnedVepAnalyticalMsa {
            profiles,
            cov_start: 0,
            cov_end: l_cols,
            r_msa,
        }
    });

    let mut bundle = EvoV5FeatureBundle::from(summary);
    bundle.prod_gemme_delta_e = prod_gemme_delta_e;
    Some((bundle, analytical))
}

fn rebase_csr_for_partial_span<T: Copy>(
    rows: &[u32],
    dst_in: &[u16],
    val_in: &[T],
    sub_len: usize,
    span_start: usize,
    span_end: usize,
    full_len: usize,
) -> (Vec<u32>, Vec<u16>, Vec<T>) {
    let mut out_rows = vec![0u32; full_len + 1];
    let mut out_dst = Vec::with_capacity(dst_in.len());
    let mut out_val = Vec::with_capacity(val_in.len());
    if rows.len() == sub_len + 1 {
        for (r, off_slot) in out_rows.iter_mut().enumerate().take(full_len) {
            *off_slot = u32::try_from(out_dst.len()).unwrap_or(u32::MAX);
            if r >= span_start && r < span_end {
                let lr = r - span_start;
                let s0 = rows[lr] as usize;
                let s1 = rows[lr + 1] as usize;
                for idx in s0..s1.min(dst_in.len()) {
                    let shifted = usize::from(dst_in[idx]) + span_start;
                    if let Ok(dst_u16) = u16::try_from(shifted)
                        && shifted < full_len
                    {
                        out_dst.push(dst_u16);
                        out_val.push(val_in[idx]);
                    }
                }
            }
        }
        out_rows[full_len] = u32::try_from(out_dst.len()).unwrap_or(u32::MAX);
    }
    (out_rows, out_dst, out_val)
}

fn rebase_gauss_dca_j_pairs(
    pairs: Vec<GaussDcaPairRecord>,
    span_start: usize,
    full_len: usize,
) -> Vec<GaussDcaPairRecord> {
    let mut out = Vec::with_capacity(pairs.len());
    for mut rec in pairs {
        let s = usize::from(rec.src) + span_start;
        let d = usize::from(rec.dst) + span_start;
        if let (Ok(su), Ok(du)) = (u16::try_from(s), u16::try_from(d))
            && s < full_len
            && d < full_len
        {
            rec.src = su;
            rec.dst = du;
            out.push(rec);
        }
    }
    out
}

fn embed_partial_span_evo_v5_bundle(
    sub: EvoV5FeatureBundle,
    span_start: usize,
    full_len: usize,
) -> EvoV5FeatureBundle {
    let sub_len = sub.seq_len;
    if span_start == 0 && sub_len == full_len {
        return sub;
    }
    let span_end = (span_start + sub_len).min(full_len);
    let copy_len = span_end.saturating_sub(span_start);

    let mut shell_profiles_u8: [Option<Vec<u8>>; NUM_PHYLO_SHELLS_V4] =
        [None, None, None, None, None];
    for (s, opt) in sub.shell_profiles_u8.into_iter().enumerate() {
        if let Some(src) = opt {
            let mut dst = vec![0u8; full_len * NUM_AA_CHANNELS];
            dst[span_start * NUM_AA_CHANNELS..span_end * NUM_AA_CHANNELS]
                .copy_from_slice(&src[..copy_len * NUM_AA_CHANNELS]);
            shell_profiles_u8[s] = Some(dst);
        }
    }

    let embed_slice = |src: &[u16], width: usize| -> Vec<u16> {
        let mut dst = vec![0u16; full_len * width];
        if src.len() >= copy_len * width {
            dst[span_start * width..span_end * width].copy_from_slice(&src[..copy_len * width]);
        }
        dst
    };
    let embed_u8 = |src: &[u8], width: usize| -> Vec<u8> {
        let mut dst = vec![0u8; full_len * width];
        if src.len() >= copy_len * width {
            dst[span_start * width..span_end * width].copy_from_slice(&src[..copy_len * width]);
        }
        dst
    };

    let mut tier_scalars = vec![0.0_f32; full_len * NUM_TIER_SCALAR_CHANNELS];
    tier_scalars[span_start * NUM_TIER_SCALAR_CHANNELS..span_end * NUM_TIER_SCALAR_CHANNELS]
        .copy_from_slice(&sub.tier_scalars[..copy_len * NUM_TIER_SCALAR_CHANNELS]);
    let mut has_msa_col = vec![false; full_len];
    has_msa_col[span_start..span_end].copy_from_slice(&sub.has_msa_col[..copy_len]);

    let prod_gemme_delta_e = sub.prod_gemme_delta_e.and_then(|src| {
        (src.len() >= copy_len).then(|| {
            let mut dst = vec![[0.0_f32; NUM_AA_CHANNELS]; full_len];
            dst[span_start..span_end].copy_from_slice(&src[..copy_len]);
            dst
        })
    });

    let (apc_row_offsets, apc_edge_dst, apc_edge_val) = rebase_csr_for_partial_span(
        &sub.apc_row_offsets,
        &sub.apc_edge_dst,
        &sub.apc_edge_val,
        sub_len,
        span_start,
        span_end,
        full_len,
    );
    let (gauss_dca_row_offsets, gauss_dca_edge_dst, gauss_dca_edge_frob_f16) =
        rebase_csr_for_partial_span(
            &sub.gauss_dca_row_offsets,
            &sub.gauss_dca_edge_dst,
            &sub.gauss_dca_edge_frob_f16,
            sub_len,
            span_start,
            span_end,
            full_len,
        );

    let gauss_dca_j_pairs = rebase_gauss_dca_j_pairs(sub.gauss_dca_j_pairs, span_start, full_len);

    EvoV5FeatureBundle {
        seq_len: full_len,
        n_eff_full: sub.n_eff_full,
        msa_depth_raw: sub.msa_depth_raw,
        msa_depth_compressed: sub.msa_depth_compressed,
        shell_log1p_neff: sub.shell_log1p_neff,
        shell_profiles_u8,
        tier_scalars,
        has_msa_col,
        evo_clade_jump_u8: embed_u8(&sub.evo_clade_jump_u8, NUM_AA_CHANNELS),
        evo_clade_depth_u8: embed_u8(&sub.evo_clade_depth_u8, NUM_AA_CHANNELS),
        boltz_loo_b4_f16: embed_slice(&sub.boltz_loo_b4_f16, NUM_AA_CHANNELS),
        boltz_loo_b16_f16: embed_slice(&sub.boltz_loo_b16_f16, NUM_AA_CHANNELS),
        e_ind_wtfree_f16: embed_slice(&sub.e_ind_wtfree_f16, NUM_AA_CHANNELS),
        tkf91_indel_f16: embed_slice(&sub.tkf91_indel_f16, NUM_TKF91_INDEL_CHANNELS),
        has_boltz_loo: sub.has_boltz_loo,
        has_tkf91_indel: sub.has_tkf91_indel,
        apc_row_offsets,
        apc_edge_dst,
        apc_edge_val,
        gauss_dca_row_offsets,
        gauss_dca_edge_dst,
        gauss_dca_edge_frob_f16,
        gauss_dca_j_pairs,
        has_gauss_dca: sub.has_gauss_dca,
        prod_gemme_delta_e,
    }
}

/// Standalone `.a2m`/`.a3m` MSA file coordinates for [`extract_standalone_evo_v5_features`].
#[derive(Copy, Clone, Debug)]
pub struct StandaloneEvoV5MsaSpec<'a> {
    pub msa_dir: &'a Path,
    pub msa_filename: &'a str,
    pub msa_start_1based: Option<usize>,
    pub msa_end_1based: Option<usize>,
}

/// Extracts a Full-tier [`EvoV5FeatureBundle`] plus optional single-pass [`OwnedVepAnalyticalMsa`]
/// from a standalone `.a2m`/`.a3m` file (pulling up to `MAX_VEP_V4_POOL_ROWS = 2,048` raw rows,
/// applying `INV-V40-POOLING-ORDER-3`, and hoisting `FlatMsaInsertionInput::RowCsr` Durbin indel
/// profiles with rebased `cov_start`/`cov_end` in one disk read).
#[must_use]
pub fn extract_standalone_evo_v5_features(
    spec: StandaloneEvoV5MsaSpec<'_>,
    wt: &[Residue],
    window_override: Option<(usize, usize)>,
    boltz_wt_gamma0: f32,
    hoist_analytical: bool,
    mi_scratch: &mut BitmaskMiScratch,
) -> Option<(EvoV5FeatureBundle, Option<OwnedVepAnalyticalMsa>)> {
    let msa_path = resolve_existing_file(spec.msa_dir, spec.msa_filename)?;
    let raw_start0 = spec
        .msa_start_1based
        .unwrap_or(1)
        .saturating_sub(1)
        .min(wt.len());
    let raw_end0 = spec
        .msa_end_1based
        .unwrap_or(wt.len())
        .min(wt.len())
        .max(raw_start0);
    if raw_end0 <= raw_start0 {
        return None;
    }

    let (target_start0, target_end0) = window_override.unwrap_or((0, wt.len()));
    let target_len = target_end0.saturating_sub(target_start0);
    if target_len == 0 {
        return None;
    }
    let overlap_s = target_start0.max(raw_start0);
    let overlap_e = target_end0.min(raw_end0);
    if overlap_e <= overlap_s {
        return None;
    }
    let col_win = A2mColumnWindow {
        start_col: overlap_s - raw_start0,
        end_col: overlap_e - raw_start0,
    };
    let span_len = overlap_e - overlap_s;
    let anchor_slice = &wt[overlap_s..overlap_e];
    let summary = parse_a2m_file_with_summary(&msa_path, anchor_slice, col_win).ok()?;
    let mat = summary.matrix;
    let take_rows = mat.n_rows.min(MAX_VEP_V4_POOL_ROWS);
    if take_rows <= 1 || mat.anchor_residues.len() != span_len {
        return None;
    }

    let mut flat_ins = vec![0u8; take_rows * span_len];
    for r in 0..take_rows {
        let off0 = mat.row_ins_offsets.get(r).copied().unwrap_or(0) as usize;
        let off1 = mat.row_ins_offsets.get(r + 1).copied().unwrap_or(0) as usize;
        let row_base = r * span_len;
        for &(col, len) in &mat.row_ins_events[off0..off1.min(mat.row_ins_events.len())] {
            let c = usize::from(col);
            if len > 0 && c < span_len {
                flat_ins[row_base + c] = 1;
            }
        }
    }

    let analytical_ins = (hoist_analytical && mat.row_ins_offsets.len() > take_rows).then_some(
        FlatMsaInsertionInput::RowCsr {
            row_ins_offsets: &mat.row_ins_offsets[..=take_rows],
            row_ins_events: &mat.row_ins_events,
        },
    );
    let (sub, mut analytical) = summarize_evo_v5_from_raw_pool(
        anchor_slice,
        &mat.flat_msa[..take_rows * span_len],
        &flat_ins,
        take_rows,
        boltz_wt_gamma0,
        analytical_ins,
        mi_scratch,
    )?;
    let embed_start = overlap_s - target_start0;
    if let Some(ref mut a) = analytical {
        a.cov_start = embed_start;
        a.cov_end = (embed_start + span_len).min(target_len);
    }
    Some((
        embed_partial_span_evo_v5_bundle(sub, embed_start, target_len),
        analytical,
    ))
}

struct SampledRowInsCsr {
    offsets: Vec<u32>,
    events: Vec<(u16, u32)>,
}

struct CopiedVaultMsaPool {
    flat_msa: Vec<u8>,
    flat_ins: Vec<u8>,
    take_rows: usize,
    /// Strided `RowCsr` alignment built ONLY when `hoist_row_csr && total_rows > take_rows`.
    /// When `total_rows <= take_rows`, callers borrow `&view.row_ins_offsets[..=take_rows]`
    /// and `view.row_ins_events` zero-copy.
    sampled_row_csr: Option<SampledRowInsCsr>,
}

fn copy_staged_msa_view_up_to_cap(
    view: &StagedSequenceMsaView<'_>,
    max_rows: usize,
    hoist_row_csr: bool,
) -> Option<CopiedVaultMsaPool> {
    let l_cols = view.seq_len;
    let total_rows = view.n_rows;
    let expected_cells = total_rows.checked_mul(l_cols)?;
    if l_cols == 0
        || total_rows <= 1
        || view.flat_msa.len() < expected_cells
        || view.row_ins_offsets.len() <= total_rows
    {
        return None;
    }

    let take_rows = total_rows.min(max_rows);
    let out_cells = take_rows * l_cols;
    let mut flat_msa = Vec::with_capacity(out_cells);
    let mut flat_ins = vec![0u8; out_cells];
    let need_strided_csr = hoist_row_csr && total_rows > take_rows;
    let mut sampled_offsets = if need_strided_csr {
        let mut v = Vec::with_capacity(take_rows + 1);
        v.push(0u32);
        v
    } else {
        Vec::new()
    };
    let mut sampled_events = Vec::new();
    let avail_homologs = total_rows - 1;
    let take_homologs = take_rows - 1;
    for out_r in 0..take_rows {
        let src_r = if out_r == 0 {
            0
        } else if avail_homologs <= take_homologs {
            out_r
        } else {
            1 + ((out_r - 1) * avail_homologs) / take_homologs
        };
        let src_off = src_r * l_cols;
        flat_msa.extend_from_slice(&view.flat_msa[src_off..src_off + l_cols]);
        let ins_start = view.row_ins_offsets[src_r] as usize;
        let ins_end = (view.row_ins_offsets[src_r + 1] as usize).min(view.row_ins_events.len());
        if ins_start < ins_end {
            let dst_base = out_r * l_cols;
            for &(col_u16, ins_len) in &view.row_ins_events[ins_start..ins_end] {
                let col = usize::from(col_u16);
                if ins_len > 0 && col < l_cols {
                    flat_ins[dst_base + col] = 1;
                    if need_strided_csr {
                        sampled_events.push((col_u16, ins_len));
                    }
                }
            }
        }
        if need_strided_csr {
            sampled_offsets.push(u32::try_from(sampled_events.len()).unwrap_or(u32::MAX));
        }
    }
    Some(CopiedVaultMsaPool {
        flat_msa,
        flat_ins,
        take_rows,
        sampled_row_csr: need_strided_csr.then_some(SampledRowInsCsr {
            offsets: sampled_offsets,
            events: sampled_events,
        }),
    })
}

fn with_best_vault_sequence_pool<R>(
    anchor: &[Residue],
    vaults: &DmsVaultBundle,
    max_pfam_seqs: usize,
    on_pool: impl FnOnce(&StagedSequencePool<'_>) -> Option<R>,
) -> Option<R> {
    let sources = VaultEpistasisSources::from_bundle(vaults);
    let is_excised_query = excised_domain_host_bounds(anchor.len()).is_some();
    let selected = select_primary_vault_cluster(sources, anchor);
    let env_arr: [&VaultReader<LocalMmapStorage>; 1];
    let env_slice: &[&VaultReader<LocalMmapStorage>] = match sources.env {
        Some(env) => {
            env_arr = [env];
            &env_arr
        }
        None => &[],
    };
    let curated_pfam_cid = is_excised_query
        .then(|| {
            sources
                .pfam
                .and_then(|pfam| search_curated_pfam_domain_cluster(pfam, anchor))
        })
        .flatten();
    let excised_host_policy = if curated_pfam_cid.is_some() {
        ExcisedHostSearchPolicy::NativeLengthBoundsOnly
    } else {
        ExcisedHostSearchPolicy::ExpandIfShallow
    };

    let primary_cid = selected.map(|s| s.cluster_id);
    let base_params = vep_pool_params(primary_cid, excised_host_policy);
    let fb_params = vep_pool_params(None, excised_host_policy);
    let exp_params = vep_pool_params(primary_cid, ExcisedHostSearchPolicy::ExpandIfShallow);

    let mut staged = stage_vault_sequence_pool(sources, env_slice, anchor, selected, &base_params)
        .map(|(_, s)| s);

    if staged.as_ref().is_none_or(|s| s.msa_view().n_rows <= 1)
        && let Some((_, fallback)) = sources.fallback
        && selected.is_some_and(|s| !core::ptr::eq(s.vault, fallback))
        && let Some(fb_staged) =
            stage_pooled_sequence_msa_with_env_vaults(fallback, env_slice, anchor, &fb_params)
        && fb_staged.msa_view().n_rows > 1
    {
        staged = Some(fb_staged);
    }

    let mut seq_neff = staged
        .as_ref()
        .filter(|s| s.msa_view().n_rows > 1)
        .map_or(0.0, StagedSequencePool::seq_neff);

    let pfam_cid = (seq_neff < POOLED_EPISTASIS_EXCISED_PASS1B_NEFF_FLOOR)
        .then(|| {
            sources.pfam.and_then(|pfam| {
                curated_pfam_cid.or_else(|| search_best_pfam_fallback_cluster(pfam, anchor))
            })
        })
        .flatten();
    let pfam_params = PooledEpistasisParams {
        primary_cluster_id: pfam_cid,
        max_clusters: 1,
        max_seqs_per_cluster: max_pfam_seqs,
        potts_policy: PottsSolvePolicy::Skip,
        pass2_policy: EpistasisPoolPass2Policy::Pass1Only,
        ..PooledEpistasisParams::default()
    };
    if let (Some(pfam), Some(_)) = (sources.pfam, pfam_cid)
        && let Some(pfam_staged) =
            stage_pooled_sequence_msa_with_env_vaults(pfam, &[], anchor, &pfam_params)
        && pfam_staged.msa_view().n_rows > 1
        && pfam_staged.seq_neff() > seq_neff
    {
        seq_neff = pfam_staged.seq_neff();
        staged = Some(pfam_staged);
    }

    if curated_pfam_cid.is_some()
        && seq_neff < POOLED_EPISTASIS_EXCISED_PASS1B_NEFF_FLOOR
        && let Some((_, staged_exp)) =
            stage_vault_sequence_pool(sources, env_slice, anchor, selected, &exp_params)
        && staged_exp.msa_view().n_rows > 1
        && staged_exp.seq_neff() > seq_neff
    {
        staged = Some(staged_exp);
    }

    staged.as_ref().and_then(on_pool)
}

/// Summarizes a pre-staged [`StagedSequencePool`] (generic over any `VaultStorage` backend) into a
/// Full-tier [`EvoV5FeatureBundle`] plus optional single-pass [`OwnedVepAnalyticalMsa`]
/// (`INV-VEP-NO-DUP-SEARCH-1`, `INV-V40-POOLING-ORDER-3`).
#[must_use]
pub fn summarize_evo_v5_from_staged_pool(
    anchor: &[Residue],
    pool: &StagedSequencePool<'_>,
    boltz_wt_gamma0: f32,
    hoist_analytical: bool,
    mi_scratch: &mut BitmaskMiScratch,
) -> Option<(EvoV5FeatureBundle, Option<OwnedVepAnalyticalMsa>)> {
    let msa_view = pool.msa_view();
    let copied = copy_staged_msa_view_up_to_cap(&msa_view, MAX_VEP_V4_POOL_ROWS, hoist_analytical)?;
    let analytical_ins = hoist_analytical.then(|| match &copied.sampled_row_csr {
        Some(csr) => FlatMsaInsertionInput::RowCsr {
            row_ins_offsets: &csr.offsets,
            row_ins_events: &csr.events,
        },
        None => FlatMsaInsertionInput::RowCsr {
            row_ins_offsets: &msa_view.row_ins_offsets[..=copied.take_rows],
            row_ins_events: msa_view.row_ins_events,
        },
    });
    summarize_evo_v5_from_raw_pool(
        anchor,
        &copied.flat_msa,
        &copied.flat_ins,
        copied.take_rows,
        boltz_wt_gamma0,
        analytical_ins,
        mi_scratch,
    )
}

/// Summarizes a pre-staged [`StagedSequencePool`] into a legacy `PVVEP01` [`OwnedPvvepPhyloMsa`]
/// plus optional single-pass [`OwnedVepAnalyticalMsa`].
#[must_use]
pub fn summarize_v1_phylo_msa_from_staged_pool(
    anchor: &[Residue],
    pool: &StagedSequencePool<'_>,
    hoist_analytical: bool,
    scratch: &mut VepPhyloMsaScratch,
) -> Option<(OwnedPvvepPhyloMsa, Option<OwnedVepAnalyticalMsa>)> {
    let msa_view = pool.msa_view();
    let take_rows = copy_staged_msa_view_into_scratch_inner(&msa_view, hoist_analytical, scratch);
    if take_rows <= 1 {
        return None;
    }
    let l_cols = anchor.len();
    let seq_hash = SeqHash64::compute(anchor).get();
    let msa_slice = &scratch.flat_msa[..take_rows * l_cols];
    let ins_slice = &scratch.flat_ins[..take_rows * l_cols];
    let analytical = hoist_analytical.then(|| {
        let profiles = hoist_column_indel_profiles_from_flat_msa(
            anchor,
            msa_slice,
            take_rows,
            FlatMsaInsertionInput::ColumnCounts(&scratch.col_ins_counts),
            pool.seq_neff(),
        );
        let r_msa = f64::from(MsaFusionContext::new_sanitized(pool.seq_neff(), 1.0).reliability());
        OwnedVepAnalyticalMsa {
            profiles,
            cov_start: 0,
            cov_end: l_cols,
            r_msa,
        }
    });
    let flat_msa_owned = msa_slice.to_vec();
    let flat_ins_owned = ins_slice.to_vec();
    let phylo = summarize_full_tier_phylo_msa(
        anchor,
        &flat_msa_owned,
        &flat_ins_owned,
        take_rows,
        seq_hash,
        Shell0AnchorPolicy::ExcludeAnchor,
        scratch,
    )?;
    Some((phylo, analytical))
}

/// Extracts a Full-tier [`EvoV5FeatureBundle`] plus optional single-pass [`OwnedVepAnalyticalMsa`]
/// live from attached `.pvault`s (pulling up to `MAX_VEP_V4_POOL_ROWS = 2,048` raw aligned rows,
/// applying `INV-V40-POOLING-ORDER-3` + `INV-V40-LIVE-TRAIN-PARITY-9`, and hoisting row-aligned
/// `FlatMsaInsertionInput::RowCsr` Durbin indel profiles with zero second vault query).
#[must_use]
pub fn extract_vault_evo_v5_features(
    anchor: &[Residue],
    vaults: &DmsVaultBundle,
    boltz_wt_gamma0: f32,
    hoist_analytical: bool,
    mi_scratch: &mut BitmaskMiScratch,
) -> Option<(EvoV5FeatureBundle, Option<OwnedVepAnalyticalMsa>)> {
    let l_cols = anchor.len();
    if l_cols == 0 || l_cols > POOLED_EPISTASIS_MAX_QUERY_LEN {
        return None;
    }
    with_best_vault_sequence_pool(anchor, vaults, MAX_VEP_V4_POOL_ROWS - 1, |pool| {
        summarize_evo_v5_from_staged_pool(
            anchor,
            pool,
            boltz_wt_gamma0,
            hoist_analytical,
            mi_scratch,
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use pvault_core::types::TopologyMode;
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use std::fmt::Write as _;
    use std::io::Cursor;
    use std::sync::Arc;

    fn residues_from_ascii(seq: &str) -> Vec<Residue> {
        seq.bytes()
            .map(|b| Residue::from_ascii(b).expect("canonical residue"))
            .collect()
    }

    fn empty_test_dms_vault_bundle() -> DmsVaultBundle {
        use crate::dms_scoring::{DmsScoringBackend, VepModalityPolicy};
        use crate::service::MappedPvvepModel;
        use pvault_core::biophysics::pvvep::{SyntheticPvvep07Spec, build_synthetic_pvvep07_buf};
        use std::sync::OnceLock;

        static TEST_MODEL: OnceLock<Arc<MappedPvvepModel>> = OnceLock::new();
        let model = Arc::clone(TEST_MODEL.get_or_init(|| {
            let tmp = tempfile::tempdir().expect("tempdir for synthetic pvvep07");
            let path = tmp.path().join("test_stub.pvvep");
            let buf = build_synthetic_pvvep07_buf(SyntheticPvvep07Spec {
                num_members_3d: 1,
                num_members_evo: 1,
                hidden_dim: 16,
                s3d_num_layers: 1,
                evo_num_layers: 1,
                k_neighbors: 4,
                partner_k_neighbors: 2,
                evo_use_gauss_dca_skip: false,
                seed: 0x5EED_0505,
                ..SyntheticPvvep07Spec::default()
            });
            std::fs::write(&path, buf.as_bytes()).expect("write synthetic pvvep07");
            Arc::new(MappedPvvepModel::open(&path).expect("mmap synthetic pvvep07"))
        }));
        DmsVaultBundle::new(DmsScoringBackend::NeuralPvvep {
            model,
            modality: VepModalityPolicy::Auto,
        })
    }

    #[test]
    fn shell0_anchor_policy_excludes_anchor_row0_at_inference() {
        let l = 20usize;
        let anchor: Vec<Residue> = (0..l)
            .map(|i| Residue::from_u8(u8::try_from(i % 20).unwrap_or(0)).expect("aa"))
            .collect();
        // Row 0 = anchor (col 0 = A=0).
        // Rows 1..=3 = close homologs (> 70% id: 18/20 = 90% id) that ALL have C=1 at col 0
        // and vary at col 1 so Ekeberg weights are non-trivial.
        let n_rows = 4usize;
        let mut flat_msa = vec![0u8; n_rows * l];
        let flat_ins = vec![0u8; n_rows * l];
        for c in 0..l {
            flat_msa[c] = anchor[c].as_u8();
        }
        for r in 1..n_rows {
            for c in 0..l {
                flat_msa[r * l + c] = anchor[c].as_u8();
            }
            flat_msa[r * l] = 1; // 'C' at col 0 (different from anchor 'A' = 0)
            flat_msa[r * l + 1] = u8::try_from((1 + r) % 20).unwrap_or(0);
        }

        let mut scratch = VepPhyloMsaScratch::new();
        let excluded = summarize_full_tier_phylo_msa(
            &anchor,
            &flat_msa,
            &flat_ins,
            n_rows,
            12345,
            Shell0AnchorPolicy::ExcludeAnchor,
            &mut scratch,
        )
        .expect("ExcludeAnchor summary");
        let legacy = summarize_full_tier_phylo_msa(
            &anchor,
            &flat_msa,
            &flat_ins,
            n_rows,
            12345,
            Shell0AnchorPolicy::IncludeAnchorForLegacyShards,
            &mut scratch,
        )
        .expect("IncludeAnchorForLegacyShards summary");

        let prof_ex = excluded.shell_profiles_u8[0]
            .as_deref()
            .expect("shell 0 populated by close homologs under ExcludeAnchor");
        let prof_leg = legacy.shell_profiles_u8[0]
            .as_deref()
            .expect("shell 0 populated under IncludeAnchorForLegacyShards");

        // Under ExcludeAnchor, col 0 has 0% weight on anchor 'A' (0) and 100% weight on 'C' (1).
        assert_eq!(prof_ex[0], 0, "anchor WT 'A' must not leak into shell 0");
        assert_eq!(
            prof_ex[1], 255,
            "homolog 'C' must receive 100% shell 0 weight"
        );
        // Under IncludeAnchorForLegacyShards, anchor row 0 injects non-zero weight on 'A'.
        assert!(
            prof_leg[0] > 0,
            "legacy policy includes anchor row 0 in shell 0"
        );
        assert!(
            excluded.shell_log1p_neff[0] < legacy.shell_log1p_neff[0],
            "shell 0 Neff without anchor ({}) must be strictly less than with anchor ({})",
            excluded.shell_log1p_neff[0],
            legacy.shell_log1p_neff[0]
        );

        // When NO homolog has id > 0.70 (only mid/deep rows), shell 0 MUST be None under ExcludeAnchor.
        let mut mid_only_msa = vec![0u8; 3 * l];
        for c in 0..l {
            mid_only_msa[c] = anchor[c].as_u8();
            // 50% identity rows (10/20 match) -> shell 1 only
            mid_only_msa[l + c] = if c < 10 {
                anchor[c].as_u8()
            } else {
                (anchor[c].as_u8() + 1) % 20
            };
            mid_only_msa[2 * l + c] = if c < 10 {
                anchor[c].as_u8()
            } else {
                (anchor[c].as_u8() + 2) % 20
            };
        }
        let mid_only = summarize_full_tier_phylo_msa(
            &anchor,
            &mid_only_msa,
            &vec![0u8; 3 * l],
            3,
            999,
            Shell0AnchorPolicy::ExcludeAnchor,
            &mut scratch,
        )
        .expect("mid-only summary");
        assert!(mid_only.shell_profiles_u8[0].is_none());
        assert_eq!(mid_only.shell_log1p_neff[0], 0.0);
        assert!(mid_only.shell_profiles_u8[1].is_some());
    }

    #[test]
    fn shell0_zero_weight_rows_omit_shell() {
        let l = 20usize;
        let anchor: Vec<Residue> = (0..l)
            .map(|i| Residue::from_u8(u8::try_from(i % 20).unwrap_or(0)).expect("aa"))
            .collect();
        let n_rows = 4usize;
        let flat_msa = vec![0u8; n_rows * l];
        let flat_ins = vec![0u8; n_rows * l];
        let zero_weights = vec![0.0_f32; n_rows];
        let ids = vec![1.0_f32, 0.9, 0.9, 0.9];
        let (log_neff, profs) = summarize_full_tier_shells(
            &TierPhyloSummaryInput {
                anchor: &anchor,
                msa: &flat_msa,
                ins: &flat_ins,
                identities: &ids,
                weights: &zero_weights,
                n_rows,
                effective_neff: 1.0,
            },
            Shell0AnchorPolicy::ExcludeAnchor,
        );
        assert!(profs[0].is_none());
        assert_eq!(log_neff[0], 0.0);
    }

    #[test]
    fn tier_summary_fails_closed_on_degenerate_rows_short_identities_and_nan_identities() {
        let l = 8usize;
        let anchor: Vec<Residue> = (0..l)
            .map(|i| Residue::from_u8(u8::try_from(i % 20).unwrap_or(0)).expect("aa"))
            .collect();
        let flat_msa = vec![0u8; 3 * l];
        let flat_ins = vec![0u8; 3 * l];
        let weights = vec![1.0_f32; 3];

        // 1. n_rows <= 1 and truncated identities slice must no-op without panicking or emitting.
        for (n_rows, ids) in [
            (1usize, vec![1.0_f32]),
            (3usize, vec![1.0_f32]),
            (3usize, Vec::new()),
        ] {
            let inp = TierPhyloSummaryInput {
                anchor: &anchor,
                msa: &flat_msa,
                ins: &flat_ins,
                identities: &ids,
                weights: &weights,
                n_rows,
                effective_neff: 1.0,
            };
            let (log_neff, profs) =
                summarize_full_tier_shells(&inp, Shell0AnchorPolicy::ExcludeAnchor);
            assert_eq!(log_neff, [0.0; NUM_PHYLO_SHELLS]);
            assert!(profs.iter().all(Option::is_none));
            let mut emitted = 0usize;
            summarize_tier_per_residue_scalars_into(&inp, |_, _, _| emitted += 1);
            assert_eq!(emitted, 0);
        }

        // 2. NaN identity row must NOT poison branch_rate or leak into distant shell 2.
        let mut msa_nan = vec![0u8; 3 * l];
        for c in 0..l {
            msa_nan[c] = 0; // anchor 'A'
            msa_nan[l + c] = 1; // valid row 1 differs ('C') -> branch_rate = 1.0
            msa_nan[2 * l + c] = 2; // row 2 has NaN identity -> must be skipped
        }
        let ids_nan = [1.0_f32, 0.85, f32::NAN];
        let inp_nan = TierPhyloSummaryInput {
            anchor: &anchor,
            msa: &msa_nan,
            ins: &flat_ins,
            identities: &ids_nan,
            weights: &weights,
            n_rows: 3,
            effective_neff: 2.0,
        };
        let (_, profs) = summarize_full_tier_shells(&inp_nan, Shell0AnchorPolicy::ExcludeAnchor);
        assert!(profs[0].is_some(), "valid close row 1 populates shell 0");
        assert!(
            profs[2].is_none(),
            "NaN identity row must NOT fall into distant shell 2"
        );
        let (scalars, has_col) = summarize_full_tier_scalars_and_col_mask(&inp_nan);
        assert!(has_col.iter().all(|&h| h));
        for c in 0..l {
            let branch_rate = scalars[c * NUM_TIER_SCALAR_CHANNELS + 1];
            assert!(
                (branch_rate - 1.0).abs() < 1e-3,
                "col {c}: valid row branch_rate must remain 1.0 despite NaN row (got {branch_rate})"
            );
        }
    }

    #[test]
    fn staged_sequence_msa_view_stride_sampling_decodes_csr_insertions_and_handles_empty() {
        let l = 16usize;
        let mut scratch = VepPhyloMsaScratch::new();

        // Empty (n_rows == 0) and anchor-only (n_rows == 1) return 0 cleanly.
        let empty_view = StagedSequenceMsaView {
            flat_msa: &[],
            n_rows: 0,
            seq_len: l,
            row_ins_offsets: &[0],
            row_ins_events: &[],
        };
        assert_eq!(
            copy_staged_msa_view_into_scratch(&empty_view, &mut scratch),
            0
        );
        let anchor_only = StagedSequenceMsaView {
            flat_msa: &vec![0u8; l],
            n_rows: 1,
            seq_len: l,
            row_ins_offsets: &[0, 0],
            row_ins_events: &[],
        };
        assert_eq!(
            copy_staged_msa_view_into_scratch(&anchor_only, &mut scratch),
            0
        );

        // Oversized pool (n_rows = 700 > MAX_VEP_POOL_ROWS = 512) with per-row CSR insertions:
        // row 0 anchor has distinctive pattern; every homolog row r >= 1 carries an insertion
        // at column 5 (len=2) and row-dependent insertion at column 11 when r % 2 == 0, plus
        // an out-of-bounds col and a zero-length event that must both be ignored safely.
        let total_rows = 700usize;
        let mut flat_msa = vec![0u8; total_rows * l];
        let mut row_ins_offsets = Vec::with_capacity(total_rows + 1);
        let mut row_ins_events: Vec<(u16, u32)> = Vec::new();
        row_ins_offsets.push(0);

        for (c, slot) in flat_msa.iter_mut().enumerate().take(l) {
            *slot = u8::try_from(c % 20).unwrap_or(0);
        }
        row_ins_offsets.push(0); // anchor row 0 has no insertions

        for r in 1..total_rows {
            for c in 0..l {
                flat_msa[r * l + c] = u8::try_from((c + r) % 20).unwrap_or(0);
            }
            row_ins_events.push((5u16, 2u32));
            if r % 2 == 0 {
                row_ins_events.push((11u16, 3u32));
            }
            row_ins_events.push((7u16, 0u32)); // zero-length: ignored
            row_ins_events.push((99u16, 4u32)); // out-of-bounds col: ignored
            row_ins_offsets.push(u32::try_from(row_ins_events.len()).unwrap_or(u32::MAX));
        }

        let view = StagedSequenceMsaView {
            flat_msa: &flat_msa,
            n_rows: total_rows,
            seq_len: l,
            row_ins_offsets: &row_ins_offsets,
            row_ins_events: &row_ins_events,
        };
        let n_copied = copy_staged_msa_view_into_scratch(&view, &mut scratch);
        assert_eq!(n_copied, MAX_VEP_POOL_ROWS);
        assert_eq!(scratch.flat_msa.len(), MAX_VEP_POOL_ROWS * l);
        assert_eq!(scratch.flat_ins.len(), MAX_VEP_POOL_ROWS * l);
        // Row 0 anchor preserved verbatim with zero insertions.
        assert_eq!(&scratch.flat_msa[..l], &flat_msa[..l]);
        assert!(scratch.flat_ins[..l].iter().all(|&b| b == 0));

        // Every sampled homolog row MUST have decoded col 5 = 1, col 7 = 0, and exact col 11 parity.
        let avail = total_rows - 1;
        let take = MAX_VEP_POOL_ROWS - 1;
        for out_r in 1..MAX_VEP_POOL_ROWS {
            let expected_src = 1 + ((out_r - 1) * avail) / take;
            assert_eq!(
                &scratch.flat_msa[out_r * l..(out_r + 1) * l],
                &flat_msa[expected_src * l..(expected_src + 1) * l]
            );
            assert_eq!(scratch.flat_ins[out_r * l + 5], 1);
            assert_eq!(scratch.flat_ins[out_r * l + 7], 0);
            assert_eq!(
                scratch.flat_ins[out_r * l + 11],
                u8::from(expected_src.is_multiple_of(2))
            );
        }

        // Summarizing into OwnedPvvepPhyloMsa must propagate decoded insertions into ins_rate (ch 3).
        let anchor: Vec<Residue> = (0..l)
            .map(|i| Residue::from_u8(u8::try_from(i % 20).unwrap_or(0)).expect("aa"))
            .collect();
        let copied_msa = core::mem::take(&mut scratch.flat_msa);
        let copied_ins = core::mem::take(&mut scratch.flat_ins);
        let summary = summarize_full_tier_phylo_msa(
            &anchor,
            &copied_msa,
            &copied_ins,
            n_copied,
            777,
            Shell0AnchorPolicy::ExcludeAnchor,
            &mut scratch,
        )
        .expect("summarized strided pool");
        let ins_rate_col5 = summary.tier_scalars[5 * NUM_TIER_SCALAR_CHANNELS + 3];
        let ins_rate_col7 = summary.tier_scalars[7 * NUM_TIER_SCALAR_CHANNELS + 3];
        assert!(
            ins_rate_col5 > 0.5,
            "decoded CSR insertions at col 5 must produce high ins_rate, got {ins_rate_col5}"
        );
        assert_eq!(
            ins_rate_col7, 0.0,
            "zero-length event at col 7 must yield 0.0 ins_rate"
        );
    }

    #[test]
    fn extract_vault_phylo_msa_for_vep_pools_multi_cluster_with_csr_insertions_and_no_p3d() {
        let base = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQQIAAALEHHHHHH";
        let slen = base.len();
        let mut sto = String::new();
        for c_idx in 0..3usize {
            let _ = writeln!(sto, "# STOCKHOLM 1.0");
            let _ = writeln!(sto, "#=GF AC PF9000{c_idx}.1");
            for m in 0..6usize {
                let mut seq = base.as_bytes().to_vec();
                // Diverge each cluster by ~25-35% from anchor (below Ekeberg 80% clustering
                // threshold) so multi-cluster pooling yields Neff > 2.0.
                for (pos, byte) in seq.iter_mut().enumerate() {
                    if c_idx > 0 && (pos + c_idx) % 3 == 0 {
                        *byte = b"ACDEFGHIKLMNPQRSTVWY"[(pos + c_idx * 7 + m * 3) % 20];
                    } else if m > 0 && (pos + m) % 11 == 0 {
                        *byte = b"ACDEFGHIKLMNPQRSTVWY"[(pos + m * 5) % 20];
                    }
                }
                let raw = std::str::from_utf8(&seq).expect("utf8");
                // Inject real lowercase insertions after match col 19 on homolog rows so CSR
                // insertion events are encoded into the delta stream and decoded by Mode B.
                let with_ins = if m >= 1 {
                    format!("{}gg{}", &raw[..20], &raw[20..])
                } else {
                    format!("{}..{}", &raw[..20], &raw[20..])
                };
                let _ = writeln!(sto, "M{c_idx}_{m} {with_ins}");
            }
            sto.push_str("//\n");
        }

        let tmp = tempfile::tempdir().expect("tempdir");
        let vault_path = tmp.path().join("modeb_vep.pvault");
        let mut writer = VaultWriter::new(TopologyMode::Monolithic);
        parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))
            .expect("ingest stockholm");
        writer.finish(&vault_path).expect("finish vault");

        let reader = Arc::new(
            VaultReader::open(LocalMmapStorage::open(&vault_path).expect("mmap"))
                .expect("open vault"),
        );
        let anchor = residues_from_ascii(base);
        let mut scratch = VepPhyloMsaScratch::new();

        // Empty bundle returns None cleanly.
        assert!(
            extract_vault_phylo_msa_for_vep(
                &anchor,
                None,
                None,
                &empty_test_dms_vault_bundle(),
                &mut scratch
            )
            .is_none()
        );

        // Mode B extraction with zero `.p3d` attached succeeds, pools multiple clusters,
        // and preserves real CSR insertions into `ins_rate` (channel 3).
        let bundle = DmsVaultBundle {
            primary_vault: Some(reader),
            ..empty_test_dms_vault_bundle()
        };
        let phylo = extract_vault_phylo_msa_for_vep(&anchor, None, None, &bundle, &mut scratch)
            .expect("Mode B multi-cluster VEP MSA extraction succeeds");
        assert_eq!(phylo.seq_len, slen);
        assert!(
            phylo.n_eff_full > 1.5,
            "expected multi-cluster pooled Neff > 1.5, got {}",
            phylo.n_eff_full
        );
        let max_ins_rate = (0..slen)
            .map(|c| phylo.tier_scalars[c * NUM_TIER_SCALAR_CHANNELS + 3])
            .fold(0.0_f32, f32::max);
        assert!(
            max_ins_rate > 0.1,
            "Mode B pooler MUST preserve real CSR insertion flags into ins_rate, got max={max_ins_rate}"
        );
    }

    const AA3_TABLE: [&str; 20] = [
        "ALA", "CYS", "ASP", "GLU", "PHE", "GLY", "HIS", "ILE", "LYS", "LEU", "MET", "ASN", "PRO",
        "GLN", "ARG", "SER", "THR", "VAL", "TRP", "TYR",
    ];

    fn synthetic_aperiodic_residues(len: usize, seed: u64) -> Vec<Residue> {
        let mut s = seed;
        (0..len)
            .map(|_| {
                s = splitmix64_step(s);
                let aa = u8::try_from(s % 20).expect("aa in 0..20");
                Residue::from_u8(aa).expect("canonical residue")
            })
            .collect()
    }

    fn shift_atoms(atoms: &[BackboneResidueAtoms], dx: f32) -> Vec<BackboneResidueAtoms> {
        atoms
            .iter()
            .map(|a| BackboneResidueAtoms {
                n: [a.n[0] + dx, a.n[1], a.n[2]],
                ca: [a.ca[0] + dx, a.ca[1], a.ca[2]],
                c: [a.c[0] + dx, a.c[1], a.c[2]],
                o: [a.o[0] + dx, a.o[1], a.o[2]],
                cb: [a.cb[0] + dx, a.cb[1], a.cb[2]],
            })
            .collect()
    }

    fn write_synthetic_pdb(
        path: &Path,
        residues: &[Residue],
        atoms: &[BackboneResidueAtoms],
        resseqs: &[usize],
        bfactor: f32,
    ) {
        assert_eq!(residues.len(), atoms.len());
        assert_eq!(residues.len(), resseqs.len());
        let mut out = String::with_capacity(residues.len() * 320);
        let mut serial = 1usize;
        for ((&res, atom), &resseq) in residues.iter().zip(atoms.iter()).zip(resseqs.iter()) {
            let res3 = AA3_TABLE[usize::from(res.as_u8()).min(19)];
            for (name, elem, xyz) in [
                ("N  ", "N", atom.n),
                ("CA ", "C", atom.ca),
                ("C  ", "C", atom.c),
                ("O  ", "O", atom.o),
            ] {
                let _ = writeln!(
                    out,
                    "ATOM  {:>5}  {name} {res3} A{:>4}    {:>8.3}{:>8.3}{:>8.3}  1.00{:>6.2}           {elem}",
                    serial % 100_000,
                    resseq,
                    xyz[0],
                    xyz[1],
                    xyz[2],
                    bfactor
                );
                serial += 1;
            }
        }
        out.push_str("END\n");
        std::fs::write(path, out).expect("write synthetic pdb");
    }

    fn test_manifest_entry(
        dms_id: &str,
        uniprot_id: Option<&str>,
        pdb_file: Option<&str>,
        wt_residues: &[Residue],
    ) -> ManifestEntry {
        let target_seq: String = wt_residues.iter().map(|r| r.to_char()).collect();
        ManifestEntry {
            dms_id: dms_id.to_owned(),
            dms_filename: format!("{dms_id}.csv"),
            target_seq,
            uniprot_id: uniprot_id.map(str::to_owned),
            msa_filename: None,
            msa_start_1based: None,
            msa_end_1based: None,
            pdb_file: pdb_file.map(str::to_owned),
            mutated_seq_col_override: None,
        }
    }

    fn test_standalone_cfg(pdb_dir: &Path) -> DmsScoreConfig {
        DmsScoreConfig {
            mode: DmsScoringMode::Standalone,
            track: super::super::DmsTrackKind::DmsSubstitutions,
            reference_csv: pdb_dir.join("ref.csv"),
            assays_dir: pdb_dir.to_path_buf(),
            out_dir: pdb_dir.join("out"),
            msa_dir: None,
            pdb_dir: Some(pdb_dir.to_path_buf()),
            pdb_source: super::super::backbone::PdbSourcePolicy::Predicted,
            score_column: "pvault_score".to_owned(),
            limit: None,
            dms_id_filter: None,
        }
    }

    #[test]
    fn giant_partial_length_multidomain_gapped_pdb_resolution_and_window_projection() {
        use pvault_3d::nerf::synthesize_ideal_backbone;

        // BRCA2-scale giant WT (L = 3,418) with a single partial-length 2,832-aa PDB spanning
        // 4 modeled domains separated by 3 internal missing-density loops.
        let wt_len = 3_418usize;
        let wt = synthetic_aperiodic_residues(wt_len, 0xB2CA_2026);
        let spans: [(usize, usize); 4] = [
            (40, 740),      // 700 aa
            (880, 1_680),   // 800 aa (140-aa missing loop before)
            (1_880, 2_580), // 700 aa (200-aa missing loop before)
            (2_760, 3_392), // 632 aa (180-aa missing loop before)
        ];
        let mut frag_res = Vec::with_capacity(2_832);
        let mut frag_resseqs = Vec::with_capacity(2_832);
        for (s, e) in spans {
            frag_res.extend_from_slice(&wt[s..e]);
            frag_resseqs.extend((s + 1)..=e);
        }
        assert_eq!(frag_res.len(), 2_832);
        // Inject 3 isolated point substitutions inside modeled domains to exercise X-drop bridging.
        for &mut_pos in &[120usize, 1_100, 2_400] {
            let cur = frag_res[mut_pos].as_u8();
            frag_res[mut_pos] = Residue::from_u8((cur + 1) % 20).expect("aa");
        }

        let angles = vec![(-1.0_f32, -0.8_f32, core::f32::consts::PI); frag_res.len()];
        let atoms = synthesize_ideal_backbone(&frag_res, &angles);

        let tmp = tempfile::tempdir().expect("tempdir");
        let pdb_path = tmp.path().join("BRCA2_HUMAN.pdb");
        write_synthetic_pdb(&pdb_path, &frag_res, &atoms, &frag_resseqs, 88.0);

        let cfg = test_standalone_cfg(tmp.path());
        let entry = test_manifest_entry(
            "BRCA2_HUMAN_Erwood_2022_HEK293T",
            Some("BRCA2_HUMAN"),
            Some("BRCA2_HUMAN.pdb"),
            &wt,
        );
        let giant =
            resolve_giant_vep_assay_3d(&cfg, &empty_test_dms_vault_bundle(), &entry, &wt, false)
                .expect("giant partial-length multi-domain PDB MUST resolve cleanly");
        assert_eq!(giant.fragments.len(), 1);
        let frag = &giant.fragments[0];
        assert_eq!(frag.wt_to_frag_res.len(), wt_len);

        // Verify exact monotonic mapping across all 4 domains and None on all missing loops.
        let mut expected_f = 0u32;
        for (s, e) in spans {
            for (w, &mapped) in frag.wt_to_frag_res.iter().enumerate().take(e).skip(s) {
                assert_eq!(mapped, Some(expected_f), "WT pos {w} -> frag {expected_f}");
                expected_f += 1;
            }
        }
        assert_eq!(expected_f, 2_832);
        for u in (0..40)
            .chain(740..880)
            .chain(1_680..1_880)
            .chain(2_580..2_760)
            .chain(3_392..wt_len)
        {
            assert!(frag.wt_to_frag_res[u].is_none(), "unmodeled WT pos {u}");
        }

        // Window 0: [0..2048) covers D1 (700) + D2 (800) + D3 prefix (168) = 1668 modeled residues.
        let (win0, cid0) = giant
            .project_window_struct_3d(0, MAX_VEP_SEQ_LEN, &wt[0..MAX_VEP_SEQ_LEN])
            .expect("window 0 projection");
        assert!(cid0.is_none());
        assert_eq!(win0.modality, PvvepStructureModality::AlphaFold);
        assert_eq!(win0.coord_mask.len(), MAX_VEP_SEQ_LEN);
        assert_eq!(
            win0.coord_mask.iter().filter(|&&m| m).count(),
            700 + 800 + (2_048 - 1_880)
        );
        assert!(!win0.coord_mask[10] && win0.coord_mask[40]);
        assert!(!win0.coord_mask[800] && win0.coord_mask[1_900]);
        assert!(
            win0.phys_ddg_f16
                .as_deref()
                .is_some_and(|p| p.len() == MAX_VEP_SEQ_LEN * NUM_AA_CHANNELS),
            "giant window projection must populate Phys-ddG track"
        );

        // Window 1: [1370..3418) covers D2 tail (310) + D3 (700) + D4 (632) = 1642 modeled residues.
        let (win1, _) = giant
            .project_window_struct_3d(1_370, wt_len, &wt[1_370..wt_len])
            .expect("window 1 projection");
        assert_eq!(
            win1.coord_mask.iter().filter(|&&m| m).count(),
            (1_680 - 1_370) + 700 + 632
        );
        assert!(
            win1.coord_mask[0] && !win1.coord_mask[1_750 - 1_370] && win1.coord_mask[3_000 - 1_370]
        );
    }

    #[test]
    fn giant_pipe_delimited_multi_pdb_overlapping_fragments_select_single_coherent_frame() {
        use pvault_3d::nerf::synthesize_ideal_backbone;

        let wt_len = 3_418usize;
        let wt = synthetic_aperiodic_residues(wt_len, 0xF1A6_5EED);
        let tile_specs: [(&str, usize, usize, f32, f32); 3] = [
            ("BRCA2_1-1400.pdb", 0, 1_400, 0.0, 91.0),
            ("BRCA2_900-2500.pdb", 900, 2_500, 500.0, 82.0),
            ("BRCA2_2100-3418.pdb", 2_100, wt_len, 1_000.0, 73.0),
        ];

        let tmp = tempfile::tempdir().expect("tempdir");
        for &(fname, s, e, dx, bfac) in &tile_specs {
            let sub = &wt[s..e];
            let angles = vec![(-1.0_f32, -0.8_f32, core::f32::consts::PI); sub.len()];
            let base_atoms = synthesize_ideal_backbone(sub, &angles);
            let shifted = shift_atoms(&base_atoms, dx);
            let resseqs: Vec<usize> = ((s + 1)..=e).collect();
            write_synthetic_pdb(&tmp.path().join(fname), sub, &shifted, &resseqs, bfac);
        }

        let cfg = test_standalone_cfg(tmp.path());
        let entry = test_manifest_entry(
            "BRCA2_MULTI",
            Some("P51587"),
            Some("BRCA2_1-1400.pdb | BRCA2_900-2500.pdb | BRCA2_2100-3418.pdb"),
            &wt,
        );
        let giant =
            resolve_giant_vep_assay_3d(&cfg, &empty_test_dms_vault_bundle(), &entry, &wt, false)
                .expect("pipe-delimited multi-PDB giant resolution succeeds");
        assert_eq!(giant.fragments.len(), 3);

        // Zero overlap coordinate loss: each fragment retains its full independent WT map.
        for (idx, &(_, s, e, _, _)) in tile_specs.iter().enumerate() {
            let mapped = giant.fragments[idx]
                .wt_to_frag_res
                .iter()
                .filter(|o| o.is_some())
                .count();
            assert_eq!(
                mapped,
                e - s,
                "fragment {idx} must retain full span without overlap loss"
            );
        }

        // Window [0..1800): frag0 covers 1400, frag1 covers 900 -> MUST pick frag0 exclusively
        // and leave [1400..1800) unmasked (never merging frag1's disconnected coordinate frame).
        assert_eq!(giant.select_best_fragment_index(0, 1_800), Some((0, 1_400)));
        let (w0, _) = giant
            .project_window_struct_3d(0, 1_800, &wt[0..1_800])
            .expect("window 0 projection");
        assert_eq!(w0.coord_mask.iter().filter(|&&m| m).count(), 1_400);
        assert!(w0.coord_mask[0..1_400].iter().all(|&m| m));
        assert!(w0.coord_mask[1_400..1_800].iter().all(|&m| !m));
        let p0 = w0.plddt.as_deref().expect("AlphaFold pLDDT");
        assert!((p0[1_000] - 91.0).abs() < 0.5);

        // Window [900..2500): frag1 covers all 1600 residues (spanning both overlap zones
        // [900..1400) and [2100..2500)) with zero overlap coordinate loss.
        assert_eq!(
            giant.select_best_fragment_index(900, 2_500),
            Some((1, 1_600))
        );
        let (w1, _) = giant
            .project_window_struct_3d(900, 2_500, &wt[900..2_500])
            .expect("window 1 projection");
        assert!(w1.coord_mask.iter().all(|&m| m));
        let p1 = w1.plddt.as_deref().expect("AlphaFold pLDDT");
        assert!((p1[0] - 82.0).abs() < 0.5);
        assert!((p1[1_599] - 82.0).abs() < 0.5);

        // Window [1800..3418): frag2 covers 1318 > frag1's 700 -> MUST pick frag2 exclusively.
        assert_eq!(
            giant.select_best_fragment_index(1_800, wt_len),
            Some((2, wt_len - 2_100))
        );
        let (w2, _) = giant
            .project_window_struct_3d(1_800, wt_len, &wt[1_800..wt_len])
            .expect("window 2 projection");
        let p2 = w2.plddt.as_deref().expect("AlphaFold pLDDT");
        assert!((p2[2_200 - 1_800] - 73.0).abs() < 0.5);

        // Tie-breaking: on [1100..1200) both frag0 and frag1 cover 100/100 -> manifest-first frag0 wins.
        assert_eq!(
            giant.select_best_fragment_index(1_100, 1_200),
            Some((0, 100))
        );
    }

    #[test]
    fn giant_vault_p3d_partial_length_resolution_bypasses_gotoh_and_preserves_native_3di() {
        use pvault_3d::nerf::{AnchoredTorsionFrame, synthesize_ideal_backbone};
        use pvault_core::types::{CanonicalSpan0, ExperimentalResolution, StructureSource, TaxId};
        use pvault_storage::p3d::{P3dChainInput, StructureVaultWriter};

        let wt_len = 3_418usize;
        let wt = synthetic_aperiodic_residues(wt_len, 0x93D0_7777);

        // Giant partial-length `.p3d` chain (2,400 aa > MAX_VEP_SEQ_LEN) modeling two domains
        // WT [300..1500) and WT [1620..2820) separated by a 120-aa internal missing loop.
        let mut chain_res = Vec::with_capacity(2_400);
        chain_res.extend_from_slice(&wt[300..1_500]);
        chain_res.extend_from_slice(&wt[1_620..2_820]);
        let angles = vec![(-1.0_f32, -0.8_f32, core::f32::consts::PI); chain_res.len()];
        let atoms = synthesize_ideal_backbone(&chain_res, &angles);
        // Custom deterministic native 3Di states so we can prove `.p3d` native 3Di is preserved.
        let native_3di: Vec<State3Di> = (0..chain_res.len())
            .map(|i| {
                State3Di::from_u8(u8::try_from((i * 3 + 5) % 20).expect("3di")).expect("state")
            })
            .collect();

        let tmp = tempfile::tempdir().expect("tempdir");
        let p3d_path = tmp.path().join("giant_vault.p3d");
        let mut pw = StructureVaultWriter::new().with_spool_dir(tmp.path());
        pw.add_chain(P3dChainInput {
            accession: "P51587".to_owned(),
            secondary_accession: Some("BRCA2_HUMAN".to_owned()),
            description: "giant partial-length experimental structure".to_owned(),
            tax_id: TaxId::new(9606),
            span: CanonicalSpan0::from_raw(300, u16::try_from(chain_res.len()).expect("u16"))
                .expect("span"),
            resolution: ExperimentalResolution::from_angstroms(2.15),
            source: StructureSource::WwPdb,
            col0_quality_q: 25,
            col1_worst_quality_q: 40,
            residues: chain_res.clone(),
            states_3di: native_3di.clone(),
            state0_frame: AnchoredTorsionFrame::from_cartesian(&chain_res, &atoms, None)
                .expect("torsion frame"),
            variants: Vec::new(),
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
        })
        .expect("add giant p3d chain");
        pw.finish(&p3d_path).expect("finish p3d");

        let p3d = Arc::new(
            StructureVaultReader::open(LocalP3dMmapStorage::open(&p3d_path).expect("mmap p3d"))
                .expect("open p3d"),
        );
        let cfg = DmsScoreConfig {
            mode: DmsScoringMode::Vault,
            track: super::super::DmsTrackKind::DmsSubstitutions,
            reference_csv: tmp.path().join("ref.csv"),
            assays_dir: tmp.path().to_path_buf(),
            out_dir: tmp.path().join("out"),
            msa_dir: None,
            pdb_dir: None,
            pdb_source: super::super::backbone::PdbSourcePolicy::Auto,
            score_column: "pvault_score".to_owned(),
            limit: None,
            dms_id_filter: None,
        };
        let bundle = DmsVaultBundle {
            p3d: Some(p3d),
            ..empty_test_dms_vault_bundle()
        };
        let entry = test_manifest_entry("BRCA2_HUMAN_Erwood_2022", Some("P51587"), None, &wt);

        let giant = resolve_giant_vep_assay_3d(&cfg, &bundle, &entry, &wt, false)
            .expect("Vault .p3d giant partial-length chain MUST resolve without Gotoh DP");
        assert_eq!(giant.fragments.len(), 1);
        let (win, cid_opt) = giant
            .project_window_struct_3d(200, 2_248, &wt[200..2_248])
            .expect("window [200..2248) projection");
        assert!(cid_opt.is_some());
        assert_eq!(win.modality, PvvepStructureModality::Experimental);
        assert_eq!(win.resolution_hundredths, 215);
        assert!(
            win.plddt.is_none(),
            "experimental modality must keep pLDDT strictly None"
        );

        // Verify modeled domains + unmodeled 120-aa internal gap + preserved native `.p3d` 3Di!
        assert!(!win.coord_mask[50]); // WT 250 (before domain 1)
        assert!(win.coord_mask[100]); // WT 300 (domain 1 start -> frag 0)
        assert!(!win.coord_mask[1_550 - 200]); // WT 1550 (inside missing loop)
        assert!(win.coord_mask[1_620 - 200]); // WT 1620 (domain 2 start -> frag 1200)

        let decoded_3di_d1 = (win.dssp_3di_u8[100] >> 2) & 0x1F;
        let decoded_3di_d2 = (win.dssp_3di_u8[1_620 - 200] >> 2) & 0x1F;
        assert_eq!(decoded_3di_d1, native_3di[0] as u8);
        assert_eq!(decoded_3di_d2, native_3di[1_200] as u8);
    }

    fn make_nan_resolved_backbone(residues: Vec<Residue>) -> ResolvedVepBackbone {
        let len = residues.len();
        ResolvedVepBackbone {
            backbone: ResolvedBackbone {
                residues,
                atoms0: vec![
                    BackboneResidueAtoms {
                        n: [f32::NAN; 3],
                        ca: [f32::NAN; 3],
                        c: [f32::NAN; 3],
                        o: [f32::NAN; 3],
                        cb: [f32::NAN; 3],
                    };
                    len
                ],
                gap_runs: Vec::new(),
                is_experimental: false,
                quality_q: vec![90; len],
                oligomer_interface_mask: None,
                oligomer_partner_context: None,
            },
            p3d_chain_id: None,
            states_3di: None,
            resolution_hundredths: 0,
            cofactor_pocket: None,
        }
    }

    #[test]
    fn giant_corrupted_and_misaligned_fragments_degrade_gracefully_to_none() {
        use pvault_3d::nerf::synthesize_ideal_backbone;

        let wt = synthetic_aperiodic_residues(2_600, 0xBAD0_C0DE);
        let unrelated = synthetic_aperiodic_residues(400, 0xDEAD_BEEF);

        // 1. Unrelated sequence fails collinear alignment.
        assert!(align_fragment_to_wt_collinear(&wt, &unrelated).is_none());

        // 2. Short 15-aa exact slice (< 16 matched residues) fails threshold.
        assert!(align_fragment_to_wt_collinear(&wt, &wt[100..115]).is_none());

        // 3. Low-identity fragment (~75% ID < 85%) fails threshold.
        let mut low_id = wt[200..400].to_vec();
        for i in (0..low_id.len()).step_by(4) {
            low_id[i] = Residue::from_u8((low_id[i].as_u8() + 1) % 20).expect("aa");
        }
        assert!(align_fragment_to_wt_collinear(&wt, &low_id).is_none());

        // 4. All-NaN coordinates fail fragment construction.
        let nan_bb = make_nan_resolved_backbone(wt[100..200].to_vec());
        assert!(build_resolved_vep_fragment(&wt, &nan_bb).is_none());

        // 5. Standalone manifest with missing + corrupt + unrelated PDB degrades cleanly to None.
        let tmp = tempfile::tempdir().expect("tempdir");
        std::fs::write(tmp.path().join("corrupt.pdb"), "NOT A VALID PDB FILE\n")
            .expect("write corrupt pdb");
        let angles = vec![(-1.0_f32, -0.8_f32, core::f32::consts::PI); unrelated.len()];
        let unrel_atoms = synthesize_ideal_backbone(&unrelated, &angles);
        let unrel_resseqs: Vec<usize> = (1..=unrelated.len()).collect();
        write_synthetic_pdb(
            &tmp.path().join("unrelated.pdb"),
            &unrelated,
            &unrel_atoms,
            &unrel_resseqs,
            85.0,
        );
        let cfg = test_standalone_cfg(tmp.path());
        let bad_entry = test_manifest_entry(
            "BAD_GIANT",
            None,
            Some("missing.pdb|corrupt.pdb|unrelated.pdb"),
            &wt,
        );
        assert!(
            resolve_giant_vep_assay_3d(
                &cfg,
                &empty_test_dms_vault_bundle(),
                &bad_entry,
                &wt,
                false
            )
            .is_none()
        );

        // 6. Valid PDB covering only [0..400) degrades cleanly to None on uncovered window [1000..2600),
        //    and `force_msa_only = true` returns None without loading PDBs.
        let good_sub = &wt[0..400];
        let good_atoms = synthesize_ideal_backbone(
            good_sub,
            &vec![(-1.0_f32, -0.8_f32, core::f32::consts::PI); good_sub.len()],
        );
        let good_resseqs: Vec<usize> = (1..=good_sub.len()).collect();
        write_synthetic_pdb(
            &tmp.path().join("good_nterm.pdb"),
            good_sub,
            &good_atoms,
            &good_resseqs,
            90.0,
        );
        let partial_entry = test_manifest_entry(
            "PARTIAL_GIANT",
            None,
            Some("corrupt.pdb|unrelated.pdb|good_nterm.pdb"),
            &wt,
        );
        assert!(
            resolve_giant_vep_assay_3d(
                &cfg,
                &empty_test_dms_vault_bundle(),
                &partial_entry,
                &wt,
                true
            )
            .is_none(),
            "force_msa_only MUST strictly return None"
        );
        let partial_giant = resolve_giant_vep_assay_3d(
            &cfg,
            &empty_test_dms_vault_bundle(),
            &partial_entry,
            &wt,
            false,
        )
        .expect("valid sibling fragment survives corrupt/unrelated siblings");
        assert!(
            partial_giant
                .project_window_struct_3d(0, 1_000, &wt[0..1_000])
                .is_some()
        );
        assert!(
            partial_giant
                .project_window_struct_3d(1_000, 2_600, &wt[1_000..2_600])
                .is_none(),
            "uncovered giant window must return None cleanly for fallback"
        );
    }

    #[test]
    fn giant_window_projection_preserves_full_chain_boundary_dssp_and_hse() {
        use pvault_3d::nerf::synthesize_ideal_backbone;

        // 2,400-aa continuous ideal alpha-helix spanning across the window boundary at 2,048.
        let len = 2_400usize;
        let wt = synthetic_aperiodic_residues(len, 0x4E11_CB00);
        let phi = -57.0_f32.to_radians();
        let psi = -47.0_f32.to_radians();
        let omega = core::f32::consts::PI;
        let atoms = synthesize_ideal_backbone(&wt, &vec![(phi, psi, omega); len]);
        let quality_q = vec![92u8; len];

        let full_resolved = ResolvedVepBackbone {
            backbone: ResolvedBackbone {
                residues: wt.clone(),
                atoms0: atoms.clone(),
                gap_runs: Vec::new(),
                is_experimental: false,
                quality_q,
                oligomer_interface_mask: None,
                oligomer_partner_context: None,
            },
            p3d_chain_id: None,
            states_3di: None,
            resolution_hundredths: 0,
            cofactor_pocket: None,
        };

        // Reference full-chain canonical DSSP/3Di/HSE over all 2,400 residues.
        let full_map: Vec<Option<usize>> = (0..len).map(Some).collect();
        let full_mask = vec![1u8; len];
        let (ref_dssp_3di, ref_hse_f16) =
            compute_canonical_dssp_3di_hse_f16(len, &atoms, &wt, &[], None, &full_map, &full_mask);
        let ref_hse: Vec<f32> = ref_hse_f16.into_iter().map(f16_bits_to_f32).collect();

        // New giant-chain path: full-fragment precomputation + O(L_win) projection onto [0..2048).
        let frag = build_resolved_vep_fragment(&wt, &full_resolved).expect("giant fragment");
        let giant = ResolvedGiantVep3d {
            fragments: vec![frag],
        };
        let (proj_win, _) = giant
            .project_window_struct_3d(0, MAX_VEP_SEQ_LEN, &wt[0..MAX_VEP_SEQ_LEN])
            .expect("projected giant window");

        // Bit-for-bit equality against full-chain DSSP/3Di and HSE across ALL 2,048 positions,
        // including boundary residues [2040..2048).
        assert_eq!(proj_win.dssp_3di_u8, ref_dssp_3di[..MAX_VEP_SEQ_LEN]);
        assert_eq!(proj_win.hse_up_down, ref_hse[..MAX_VEP_SEQ_LEN * 2]);

        // Confirm that boundary residue 2046 retains Helix (dssp_2bit == 1) and full HSE counts,
        // whereas naive truncated-slice recomputation degrades at the cut boundary.
        let naive_slice = ResolvedVepBackbone {
            backbone: ResolvedBackbone {
                residues: full_resolved.backbone.residues[..MAX_VEP_SEQ_LEN].to_vec(),
                atoms0: full_resolved.backbone.atoms0[..MAX_VEP_SEQ_LEN].to_vec(),
                gap_runs: Vec::new(),
                is_experimental: full_resolved.backbone.is_experimental,
                quality_q: full_resolved.backbone.quality_q[..MAX_VEP_SEQ_LEN].to_vec(),
                oligomer_interface_mask: None,
                oligomer_partner_context: None,
            },
            p3d_chain_id: None,
            states_3di: None,
            resolution_hundredths: full_resolved.resolution_hundredths,
            cofactor_pocket: None,
        };
        let naive_win = build_vep_struct_3d_from_backbone(&wt[..MAX_VEP_SEQ_LEN], &naive_slice)
            .expect("naive 3d");
        let boundary_pos = MAX_VEP_SEQ_LEN - 2; // residue 2046
        assert_eq!(
            proj_win.dssp_3di_u8[boundary_pos] & 0x03,
            1,
            "full-chain precomputation must preserve Helix DSSP state at window boundary"
        );
        let proj_hse_sum =
            proj_win.hse_up_down[boundary_pos * 2] + proj_win.hse_up_down[boundary_pos * 2 + 1];
        let naive_hse_sum =
            naive_win.hse_up_down[boundary_pos * 2] + naive_win.hse_up_down[boundary_pos * 2 + 1];
        assert!(
            proj_hse_sum > naive_hse_sum,
            "full-chain HSE at cut boundary ({proj_hse_sum}) must exceed truncated-slice HSE ({naive_hse_sum})"
        );
    }

    fn assert_embedded_track_eq_and_zero_outside<T: Copy + PartialEq + core::fmt::Debug>(
        embedded: &[T],
        sub_ref: &[T],
        span_start: usize,
        sub_len: usize,
        full_len: usize,
        zero: T,
    ) {
        assert_eq!(embedded.len(), full_len * NUM_AA_CHANNELS);
        let lo = span_start * NUM_AA_CHANNELS;
        let hi = (span_start + sub_len) * NUM_AA_CHANNELS;
        assert_eq!(&embedded[lo..hi], sub_ref);
        assert!(embedded[..lo].iter().all(|&v| v == zero));
        assert!(embedded[hi..].iter().all(|&v| v == zero));
    }

    #[test]
    fn embed_partial_span_phylo_msa_propagates_and_zeros_gemme_wtfree() {
        let sub_len = 24usize;
        let full_len = 40usize;
        let span_start = 7usize;
        let anchor: Vec<Residue> = (0..sub_len)
            .map(|i| Residue::from_u8(u8::try_from(i % 20).expect("aa")).expect("res"))
            .collect();
        let n_rows = 32usize;
        let mut flat_msa = vec![0u8; n_rows * sub_len];
        for c in 0..sub_len {
            flat_msa[c] = anchor[c].as_u8();
        }
        for r in 1..n_rows {
            for c in 0..sub_len {
                flat_msa[r * sub_len + c] = if (r + c) % 4 == 0 {
                    u8::try_from((usize::from(anchor[c].as_u8()) + r) % 20).expect("aa")
                } else {
                    anchor[c].as_u8()
                };
            }
        }
        let flat_ins = vec![0u8; n_rows * sub_len];
        let mut scratch = VepPhyloMsaScratch::new();
        let sub = summarize_full_tier_phylo_msa(
            &anchor,
            &flat_msa,
            &flat_ins,
            n_rows,
            0xBEEF,
            Shell0AnchorPolicy::ExcludeAnchor,
            &mut scratch,
        )
        .expect("sub msa");
        assert_eq!(sub.gemme_epi_wtfree_f16.len(), sub_len * NUM_AA_CHANNELS);
        assert_eq!(sub.gemme_ind_wtfree_f16.len(), sub_len * NUM_AA_CHANNELS);
        assert_eq!(sub.prod_gemme_delta_e.len(), sub_len * NUM_AA_CHANNELS);
        assert!(
            sub.gemme_epi_wtfree_f16.iter().any(|&b| (b & 0x7FFF) != 0)
                && sub.gemme_ind_wtfree_f16.iter().any(|&b| (b & 0x7FFF) != 0)
                && sub
                    .prod_gemme_delta_e
                    .iter()
                    .any(|&v| v.is_finite() && v != 0.0_f32),
            "expected non-zero hoisted WT-free and prod GEMME tracks"
        );
        for (c, res) in anchor.iter().enumerate() {
            assert_eq!(
                sub.prod_gemme_delta_e[c * NUM_AA_CHANNELS + usize::from(res.as_u8())].to_bits(),
                0.0_f32.to_bits()
            );
        }
        assert!(
            sub.prod_gemme_delta_e
                .iter()
                .any(|&v| v.is_finite() && v != 0.0_f32)
        );

        let sub_epi_ref = sub.gemme_epi_wtfree_f16.clone();
        let sub_ind_ref = sub.gemme_ind_wtfree_f16.clone();
        let sub_prod_ref = sub.prod_gemme_delta_e.clone();
        let embedded = embed_partial_span_phylo_msa(sub, span_start, full_len);
        assert_eq!(embedded.seq_len, full_len);
        assert!(
            embedded
                .prod_gemme_delta_e
                .iter()
                .any(|&v| v.is_finite() && v != 0.0_f32)
        );
        assert_embedded_track_eq_and_zero_outside(
            &embedded.gemme_epi_wtfree_f16,
            &sub_epi_ref,
            span_start,
            sub_len,
            full_len,
            0u16,
        );
        assert_embedded_track_eq_and_zero_outside(
            &embedded.gemme_ind_wtfree_f16,
            &sub_ind_ref,
            span_start,
            sub_len,
            full_len,
            0u16,
        );
        assert_embedded_track_eq_and_zero_outside(
            &embedded.prod_gemme_delta_e,
            &sub_prod_ref,
            span_start,
            sub_len,
            full_len,
            0.0_f32,
        );
    }

    fn build_synthetic_evo_v4_pool(
        n_rows: usize,
        l: usize,
    ) -> (Vec<Residue>, Vec<u8>, Vec<u8>, Vec<f32>) {
        let anchor: Vec<Residue> = (0..l)
            .map(|i| Residue::from_u8(u8::try_from(i % 20).expect("aa")).expect("res"))
            .collect();
        let mut raw_msa = vec![0u8; n_rows * l];
        let mut raw_ins = vec![0u8; n_rows * l];
        let mut raw_ids = vec![1.0f32; n_rows];
        for c in 0..l {
            raw_msa[c] = anchor[c].as_u8();
        }
        for r in 1..n_rows {
            let bucket = r % 5;
            for c in 0..l {
                let base = anchor[c].as_u8();
                let h = pvault_core::hash::splitmix64(
                    ((r as u64) << 16) ^ (c as u64) ^ 0x517C_C1B7_2722_0A95,
                );
                let alt = (base + u8::try_from((h % 19) + 1).expect("u8")) % 20;
                raw_msa[r * l + c] = match bucket {
                    0 if c == (r % 20) || c == ((r + 7) % 20) => (base + 1) % 20,
                    1 if c % 5 == 0 => alt,
                    2 if c % 3 == 0 || (c % 7 == 1) => alt,
                    3 if c % 2 == 0 => alt,
                    4 => alt,
                    _ => base,
                };
            }
            if r % 2 == 0 {
                raw_msa[r * l + 15] = FLAT_MSA_GAP_BYTE;
                raw_ins[r * l + 20] = 1;
            }
            let state = u8::try_from(r % 6).expect("aa");
            raw_msa[r * l + 2] = state;
            raw_msa[r * l + 28] = if r % 10 != 0 { state } else { (state + 1) % 6 };
            raw_ids[r] =
                compute_row_identity_to_anchor(&raw_msa[..l], &raw_msa[r * l..(r + 1) * l]);
        }
        (anchor, raw_msa, raw_ins, raw_ids)
    }

    #[test]
    fn evo_v4_pooling_order_5shell_tkf91_boltz_and_wt_invariance() {
        let l = 40usize;
        let n_rows = 600usize;
        let (anchor, raw_msa, raw_ins, raw_ids) = build_synthetic_evo_v4_pool(n_rows, l);

        let mut mi = BitmaskMiScratch::default();
        let base = summarize_evo_v4_tier_from_raw_pool(
            &EvoV4RawPoolInput {
                anchor: &anchor,
                raw_msa: &raw_msa,
                raw_ins: &raw_ins,
                raw_identities: &raw_ids,
                n_raw_rows: n_rows,
                emit_gauss_dca_j_pairs: true,
                boltz_wt_gamma0: 0.0,
            },
            &mut mi,
        )
        .expect("EvoV4 summary");

        assert_eq!(base.n_raw_rows, 600);
        assert_eq!(base.n_compressed_rows, V4_COMPRESSED_POOL_ROWS);
        assert!(
            base.shell_profiles_u8[0].is_some(),
            "unpruned >90% shell must be populated"
        );
        assert!(base.presence.has_boltz_loo());
        assert!(base.presence.has_tkf91_indel());
        assert!(
            base.presence.has_gauss_dca(),
            "deep synthetic pool (Neff >= 64) must solve GaussDCA"
        );
        assert!(!base.gauss_dca_j_pairs.is_empty());

        let site = 10usize;
        let mut mut_anchor = anchor.clone();
        mut_anchor[site] = Residue::from_u8((anchor[site].as_u8() + 5) % 20).expect("res");
        let mut mut_msa = raw_msa.clone();
        mut_msa[site] = mut_anchor[site].as_u8();
        let mutated = summarize_evo_v4_tier_from_raw_pool(
            &EvoV4RawPoolInput {
                anchor: &mut_anchor,
                raw_msa: &mut_msa,
                raw_ins: &raw_ins,
                raw_identities: &raw_ids,
                n_raw_rows: n_rows,
                emit_gauss_dca_j_pairs: true,
                boltz_wt_gamma0: 0.0,
            },
            &mut mi,
        )
        .expect("mutated EvoV4 summary");

        assert_eq!(base.shell_log1p_neff_f16, mutated.shell_log1p_neff_f16);
        assert_eq!(base.shell_profiles_u8, mutated.shell_profiles_u8);
        assert_eq!(base.tier_scalars_f16, mutated.tier_scalars_f16);
        assert_eq!(base.evo_tkf91_indel_f16, mutated.evo_tkf91_indel_f16);
        assert_eq!(base.evo_clade_jump_u8, mutated.evo_clade_jump_u8);
        assert_eq!(base.evo_clade_depth_u8, mutated.evo_clade_depth_u8);
        assert_eq!(base.apc_edge_dst, mutated.apc_edge_dst);
        assert_eq!(base.gauss_dca_edge_dst, mutated.gauss_dca_edge_dst);
        assert_eq!(base.gauss_dca_j_pairs, mutated.gauss_dca_j_pairs);
        let s0 = site * NUM_AA_CHANNELS;
        let s1 = s0 + NUM_AA_CHANNELS;
        assert_eq!(
            base.evo_boltz_loo_b4_f16[s0..s1],
            mutated.evo_boltz_loo_b4_f16[s0..s1]
        );
        assert_eq!(
            base.evo_boltz_loo_b16_f16[s0..s1],
            mutated.evo_boltz_loo_b16_f16[s0..s1]
        );
        assert_eq!(
            base.evo_gemme_ind_f16[s0..s1],
            mutated.evo_gemme_ind_f16[s0..s1]
        );
    }

    #[test]
    fn evo_v5_single_pass_hoists_prod_gemme_and_row_csr_analytical_indels_over_1024_rows() {
        let l = 32usize;
        let n_rows = 1_200usize; // > MAX_EPISTASIS_SAMPLED_ROWS (1024)
        let (anchor, raw_msa, raw_ins, _) = build_synthetic_evo_v4_pool(n_rows, l);

        let mut row_ins_offsets = Vec::with_capacity(n_rows + 1);
        let mut row_ins_events: Vec<(u16, u32)> = Vec::new();
        row_ins_offsets.push(0u32);
        row_ins_offsets.push(0u32); // anchor row 0 has no insertions
        for r in 1..n_rows {
            if r % 2 == 0 {
                row_ins_events.push((20u16, 2u32));
            }
            row_ins_offsets.push(u32::try_from(row_ins_events.len()).expect("u32"));
        }

        let mut mi = BitmaskMiScratch::default();
        let (bundle, analytical_opt) = summarize_evo_v5_from_raw_pool(
            &anchor,
            &raw_msa,
            &raw_ins,
            n_rows,
            0.0,
            Some(FlatMsaInsertionInput::RowCsr {
                row_ins_offsets: &row_ins_offsets,
                row_ins_events: &row_ins_events,
            }),
            &mut mi,
        )
        .expect("EvoV5 summary with RowCsr analytical indels");

        let prod_gemme = bundle
            .prod_gemme_delta_e
            .as_deref()
            .expect("prod_gemme_delta_e must be hoisted in single pass");
        assert_eq!(prod_gemme.len(), l);
        assert!(
            prod_gemme
                .iter()
                .flatten()
                .any(|&v| v.is_finite() && v != 0.0_f32),
            "prod_gemme_delta_e must carry non-zero finite values"
        );
        for (c, res) in anchor.iter().enumerate() {
            assert_eq!(prod_gemme[c][usize::from(res.as_u8())].to_bits(), 0);
        }

        let analytical = analytical_opt.expect("OwnedVepAnalyticalMsa must be hoisted");
        assert_eq!(analytical.cov_start, 0);
        assert_eq!(analytical.cov_end, l);
        assert_eq!(analytical.profiles.len(), l);
        assert!(analytical.r_msa.is_finite() && analytical.r_msa > 0.0);
        // Column 20 has 50% homolog insertions -> insertion open log-odds strictly less negative than col 5.
        assert!(
            analytical.profiles[20].ins_open_bits > analytical.profiles[5].ins_open_bits,
            "RowCsr ins_open_bits at col 20 ({}) must exceed col 5 ({})",
            analytical.profiles[20].ins_open_bits,
            analytical.profiles[5].ins_open_bits
        );

        // Partial-span embedding must zero-fill prod_gemme_delta_e strictly outside [span_start..span_end).
        let full_len = 48usize;
        let span_start = 6usize;
        let ref_gemme = prod_gemme.to_vec();
        let embedded = embed_partial_span_evo_v5_bundle(bundle, span_start, full_len);
        let emb_gemme = embedded
            .prod_gemme_delta_e
            .as_deref()
            .expect("embedded prod_gemme_delta_e");
        assert_eq!(emb_gemme.len(), full_len);
        assert_eq!(&emb_gemme[span_start..span_start + l], ref_gemme.as_slice());
        assert!(
            emb_gemme[..span_start]
                .iter()
                .flatten()
                .all(|&v| v.to_bits() == 0)
        );
        assert!(
            emb_gemme[span_start + l..]
                .iter()
                .flatten()
                .all(|&v| v.to_bits() == 0)
        );
    }

    #[test]
    fn copy_staged_msa_view_up_to_cap_builds_strided_row_csr_over_cap() {
        let l = 16usize;
        let total_rows = 2_400usize; // > MAX_VEP_V4_POOL_ROWS (2048)
        let mut flat_msa = vec![0u8; total_rows * l];
        let mut row_ins_offsets = Vec::with_capacity(total_rows + 1);
        let mut row_ins_events: Vec<(u16, u32)> = Vec::new();
        row_ins_offsets.push(0);
        for (c, slot) in flat_msa.iter_mut().enumerate().take(l) {
            *slot = u8::try_from(c % 20).expect("aa");
        }
        row_ins_offsets.push(0);
        for r in 1..total_rows {
            for c in 0..l {
                flat_msa[r * l + c] = u8::try_from((c + r) % 20).expect("aa");
            }
            if r % 3 == 0 {
                row_ins_events.push((4u16, 2u32));
            }
            row_ins_offsets.push(u32::try_from(row_ins_events.len()).expect("u32"));
        }
        let view = StagedSequenceMsaView {
            flat_msa: &flat_msa,
            n_rows: total_rows,
            seq_len: l,
            row_ins_offsets: &row_ins_offsets,
            row_ins_events: &row_ins_events,
        };
        let copied = copy_staged_msa_view_up_to_cap(&view, MAX_VEP_V4_POOL_ROWS, true)
            .expect("strided copy");
        assert_eq!(copied.take_rows, MAX_VEP_V4_POOL_ROWS);
        let csr = copied
            .sampled_row_csr
            .as_ref()
            .expect("strided copy over cap must emit sampled_row_csr");
        assert_eq!(csr.offsets.len(), copied.take_rows + 1);
        // Every sampled row's RowCsr events must align 1-to-1 with flat_ins[out_r * l + 4].
        for out_r in 0..copied.take_rows {
            let s0 = csr.offsets[out_r] as usize;
            let s1 = csr.offsets[out_r + 1] as usize;
            let has_col4 = csr.events[s0..s1]
                .iter()
                .any(|&(col, len)| col == 4 && len == 2);
            assert_eq!(has_col4, copied.flat_ins[out_r * l + 4] == 1);
        }
    }

    #[test]
    fn evo_v5_live_raw_pool_wt_perturbation_invariance_gauss_dca_and_boltz_loo() {
        // End-to-end live-inference WT-perturbation invariance check through
        // `summarize_evo_v5_from_raw_pool` (including live `compute_row_identity_to_anchor`
        // recomputation): mutating WT residue `i` in BOTH `anchor[i]` and `raw_msa[i]` must
        // leave `gauss_dca_*` (entire protein) and `boltz_loo_*` (at site `i`) bit-exact.
        let l = 40usize;
        let n_rows = 600usize;
        let (anchor, raw_msa, raw_ins, _) = build_synthetic_evo_v4_pool(n_rows, l);

        let mut mi = BitmaskMiScratch::default();
        let (base, _) =
            summarize_evo_v5_from_raw_pool(&anchor, &raw_msa, &raw_ins, n_rows, 0.0, None, &mut mi)
                .expect("baseline live EvoV5 summary");
        assert!(base.has_gauss_dca, "deep pool must solve GaussDCA");
        assert!(
            !base.gauss_dca_j_pairs.is_empty(),
            "deep pool must emit FULL-tier gauss_dca_j_pairs"
        );
        assert!(base.has_boltz_loo, "deep pool must populate evo_boltz_loo");

        for &site in &[3usize, 10, 27] {
            let mut mut_anchor = anchor.clone();
            let alt_aa = (anchor[site].as_u8() + 7) % 20;
            mut_anchor[site] = Residue::from_u8(alt_aa).expect("canonical residue");
            let mut mut_msa = raw_msa.clone();
            mut_msa[site] = alt_aa;

            let (perturbed, _) = summarize_evo_v5_from_raw_pool(
                &mut_anchor,
                &mut_msa,
                &raw_ins,
                n_rows,
                0.0,
                None,
                &mut mi,
            )
            .expect("perturbed live EvoV5 summary");

            assert_eq!(base.gauss_dca_row_offsets, perturbed.gauss_dca_row_offsets);
            assert_eq!(base.gauss_dca_edge_dst, perturbed.gauss_dca_edge_dst);
            assert_eq!(
                base.gauss_dca_edge_frob_f16,
                perturbed.gauss_dca_edge_frob_f16
            );
            assert_eq!(base.gauss_dca_j_pairs, perturbed.gauss_dca_j_pairs);
            assert_eq!(base.apc_row_offsets, perturbed.apc_row_offsets);
            assert_eq!(base.apc_edge_dst, perturbed.apc_edge_dst);
            assert_eq!(base.apc_edge_val, perturbed.apc_edge_val);

            let s0 = site * NUM_AA_CHANNELS;
            let s1 = s0 + NUM_AA_CHANNELS;
            assert_eq!(
                base.boltz_loo_b4_f16[s0..s1],
                perturbed.boltz_loo_b4_f16[s0..s1],
                "boltz_loo_b4_f16 at perturbed site {site} must be bit-exact WT-invariant"
            );
            assert_eq!(
                base.boltz_loo_b16_f16[s0..s1],
                perturbed.boltz_loo_b16_f16[s0..s1],
                "boltz_loo_b16_f16 at perturbed site {site} must be bit-exact WT-invariant"
            );
        }
    }
}
