//! L2-Tiled Pure-Safe-Rust BLIS AVX2 `PVVEP05` Clean-Break Dual-Tower Engine (`Struct3dTowerV3` +
//! `EvoTowerV4`), Discrete-$\Gamma_4$ Heterotachy Reversible CTMC Skip, Global Rank-8 Hopfield/RBM
//! Potts Mode, Optional Arm B Shrunk `GaussDCA` Pairwise Skip, 5-Shell `C3dGatedAdditiveCons`
//! Late Fusion, and Full `S2` Thermodynamic Indel Scorer
//! (`pvault_core::biophysics::pvvep::kernel_v2`).

use super::features::{
    CaKnnCandidate, DualGraphConfig, DualGraphTensors, FRAME_EPS, build_dual_graph, cross3,
    dauparas_virtual_cb_xyz, dihedral_sin_cos, dist_sq3, dot3, nan_to_num, sub3,
    write_edge_3d_rbf_and_se3,
};
use super::format::{PvvepLayerNormView, PvvepLayerView, PvvepLinearView};
use super::format_v2::{
    Pvvep05BoltzSkipView, Pvvep05CladeSkipView, Pvvep05EvoConfig, Pvvep05EvoMemberView,
    Pvvep05FusionConfig, Pvvep05GaussDcaSkipView, Pvvep05HeteroCtmcSkipView, Pvvep05Struct3dConfig,
    Pvvep05Struct3dMemberView, Pvvep05WeightsView,
};
use super::kernel::{
    EDGE_TILE_RESIDUES, OVERSIZED_SCRATCH_SEQ_LEN, RECIP_PAIR_BATCH, add_row_in_place_8,
    add_two_rows_and_gelu_in_place_8, collect_canonical_reciprocal_pairs, fma_gate_val_accum_8,
    log_sigmoid_f64, symmetrize_and_double_center_20x20,
};
use super::struct_physics::NUM_GNM_DYNAMICS_CHANNELS;
use super::types::{
    CofactorPocketBits, IndelRegisterPolicy, MAX_VEP_SEQ_LEN, NUM_AA_CHANNELS, NUM_PHYLO_SHELLS_V4,
    NUM_TIER_SCALAR_CHANNELS, NUM_TKF91_INDEL_CHANNELS, PVVEP05_EVO_BOLTZ_CLAMP_ABS,
    PVVEP05_EVO_CTMC_NUM_GAMMA_RATES, PVVEP05_EVO_EDGE_SCALAR_DIM, PVVEP05_EVO_NODE_IN_DIM,
    PVVEP05_EVO_SKIP_GATE_IN_DIM, PVVEP05_EVO_TKF91_CLAMP_ABS,
    PVVEP05_INDEL_SS_CA_BRIDGE_VALID_BIT, PVVEP05_INDEL_SS_CLASS_MAX,
    PVVEP05_MAX_INDEL_REG_HALF_WIN, PVVEP05_NUM_CLOSURE_3D_CHANNELS,
    PVVEP05_NUM_COFACTOR_GEOM_CHANNELS, PVVEP05_NUM_INDEL_HMM_CHANNELS,
    PVVEP05_STRUCT3D_BASE_NODE_DIM, PVVEP05_STRUCT3D_EDGE_SCALAR_DIM, PVVEP05_STRUCT3D_NODE_IN_DIM,
    Pvvep05DefaultIndelMode, Pvvep05EvoMsaInput, Pvvep05GaussDcaCsr, Pvvep05ProteinInput,
    Pvvep05Struct3dExtra, PvvepApcMiCsr, PvvepError, PvvepModalityRegime, PvvepStructureModality,
    STATE3DI_UNMODELED_CODE, VEP_MSA_LOCAL_NEIGHBORS, VEP_NUM_PAIR_ATOMS, VEP_SE3_EDGE_DIM,
    f16_bits_to_f32, unpack_dssp_3di_u8,
};
use crate::epistasis::{GaussDcaPairRecord, MIN_POTTS_EFFECTIVE_NEFF, POTTS_BLOCK_LEN};
use crate::simd::blis_gemm::{
    GemmEpilogue, GemmOutputMode, gelu_in_place, layer_norm_in_place_eps, layer_norm_into_eps,
    matmul_nt_packed_fused, sigmoid_f32,
};
use std::borrow::Cow;
use std::collections::{BinaryHeap, HashMap};

// Struct3dTowerV3 node feature offsets (`71` base + `9` torsions = `80`)
const S3D_OFF_COORD_MASK: usize = 34;
const S3D_OFF_POS: usize = 35;
const S3D_OFF_COFACTOR: usize = 41;
const S3D_OFF_CLOSURE_SS: usize = 53;
const S3D_OFF_IS_PARTNER: usize = 66;
const S3D_OFF_GNM: usize = 67;
const S3D_COFACTOR_BITS_DIM: usize = 10;
const S3D_SS_CLASS_DIM: usize = (PVVEP05_INDEL_SS_CLASS_MAX as usize) + 1;
const _: () = assert!(S3D_OFF_GNM + 4 == PVVEP05_STRUCT3D_BASE_NODE_DIM);

// EvoTowerV4 238-dim node feature offsets (matches model_v2.py::EVO_V4_OFF_*)
const EVO_V4_OFF_SHELLS: usize = 0; // [0..100) Hellinger 5-shell sqrt(p)
const EVO_V4_OFF_SHELL_PRESENT: usize = 100; // [100..105)
const EVO_V4_OFF_SHELL_NEFF: usize = 105; // [105..110)
const EVO_V4_OFF_TIER_NEFF: usize = 110; // [110]
const EVO_V4_OFF_TIER_SCALARS: usize = 111; // [111..115)
const EVO_V4_OFF_HAS_MSA_COL: usize = 115; // [115]
const EVO_V4_OFF_HAS_MSA_PROT: usize = 116; // [116]
const EVO_V4_OFF_CROSS_JSD: usize = 117; // [117..121)
const EVO_V4_OFF_CROSS_DH: usize = 121; // [121..125)
const EVO_V4_OFF_TKF91: usize = 125; // [125..129)
const EVO_V4_OFF_CLADE_JUMP: usize = 129; // [129..149)
const EVO_V4_OFF_CLADE_DEPTH: usize = 149; // [149..169)
const EVO_V4_OFF_BOLTZ_B4: usize = 169; // [169..189)
const EVO_V4_OFF_BOLTZ_B16: usize = 189; // [189..209)
const EVO_V4_OFF_E_IND: usize = 209; // [209..229)
const EVO_V4_OFF_GAUSS_DCA_SUMMARY: usize = 229; // [229..232)
const EVO_V4_OFF_POS: usize = 232; // [232..238)

/// Global Rank-`R` Hopfield/RBM Potts mode (`INV-V40-HOPFIELD-GAUGE-5`).
///
/// For an ensemble of `M` `EvoTowerV4` members each of rank `r_phy`, `rank = M * r_phy` with
/// member modes concatenated along the rank axis and `gamma_eff` scaled by `1 / M` so quadratic
/// Hopfield energies average exactly across members.
#[derive(Clone, Debug)]
pub struct HopfieldGlobalMode {
    pub seq_len: usize,
    pub rank: usize,
    /// Zero-sum-over-AA factor tensor flattened `[L * 20 * rank]` with index `((i * 20) + a) * rank + m`.
    pub w: Vec<f32>,
    /// Effective positive mode weights `[rank]` (already scaled by `s_j / sqrt(L)` and `1 / M`).
    pub gamma_eff: Vec<f32>,
}

/// Matched canonical Arm B `GaussDCA` reciprocal pair with double-centered `20x20` coupling block.
#[derive(Clone, Debug)]
pub struct MatchedGaussDcaPair {
    pub u: u32,
    pub v: u32,
    pub k_fwd: u16,
    pub k_rev: u16,
    pub j_block: [f32; POTTS_BLOCK_LEN],
}

/// Complete single-tower `PVVEP05` Potts, optional Global Hopfield mode, affine Durbin Profile-HMM,
/// and 20-AA insertion outputs (`f32`).
#[derive(Clone, Debug)]
pub struct Pvvep05TowerOutput {
    pub seq_len: usize,
    pub k_neighbors: usize,
    /// Zero-sum site fields `[L, 20]`.
    pub h_i: Vec<[f32; NUM_AA_CHANNELS]>,
    /// Exact reciprocal-symmetric double-centered zero-sum couplings flattened `[L * K * 400]`.
    pub j_ij: Vec<f32>,
    /// Optional Global Rank-`R` Hopfield/RBM Potts mode (`Some` for `EvoTowerV4`, `None` for `Struct3dTowerV3`).
    pub hopfield: Option<HopfieldGlobalMode>,
    /// 4-state affine Durbin Profile-HMM logits `[L, 4]` = `[M->D, D->D, M->I, I->I]`.
    pub indel_hmm_logits: Vec<[f32; PVVEP05_NUM_INDEL_HMM_CHANNELS]>,
    /// 20-AA insertion emission logits `[L, 20]`.
    pub ins_aa_logits: Vec<[f32; NUM_AA_CHANNELS]>,
    /// Underlying query-only Potts neighbor topology (`K = k_neighbors`, all `nbr_idx < seq_len`).
    pub graph: DualGraphTensors,
}

/// Fused independent dual-tower `PVVEP05` output bundling `Struct3dTowerV3` and `EvoTowerV4`
/// Potts/Hopfield/HMM models, per-tower WT-free RMS scales, hierarchical 3-pillar fused
/// single-mutant scores (`fused_single_de`), per-residue fusion weights `(alpha_3d, beta_evo)`,
/// and `S2` register marginalization policy (`INV-V50-FUSION-3`).
#[derive(Clone, Debug)]
pub struct Pvvep05FusedOutput {
    pub seq_len: usize,
    pub rms_min_scale: f32,
    pub indel_reg_policy: IndelRegisterPolicy,
    pub default_indel_mode: Pvvep05DefaultIndelMode,
    pub struct3d: Option<Pvvep05TowerOutput>,
    pub evo: Option<Pvvep05TowerOutput>,
    pub sigma_3d: Option<f32>,
    pub sigma_evo: Option<f32>,
    pub alpha_3d: Vec<f32>,
    pub beta_evo: Vec<f32>,
    /// Precomputed unit-RMS-normalized unified 3D pillar `[L, 20]` (`Struct3dTowerV3 + Phys-ΔΔG`),
    /// retained with zero extra FLOPs for exact nat-scale `struct3d_delta_e` decomposition and
    /// `ProssVepGuidance` (`INV-VEP-CALIBRATION-UNITS-1`).
    pub s_3d_tilde: Option<Vec<[f32; NUM_AA_CHANNELS]>>,
    /// Precomputed unit-RMS-normalized unified evolutionary pillar `[L, 20]` (`EvoTowerV4 + prod_gemme`),
    /// retained with zero extra FLOPs for exact bit-scale `msa_delta_e` / `evo_total_delta_e`
    /// decomposition (`INV-VEP-CALIBRATION-UNITS-1`).
    pub s_msa_tilde: Option<Vec<[f32; NUM_AA_CHANNELS]>>,
    /// Precomputed hierarchical 3-pillar fused single-mutant `ΔE` matrix `[L, 20]` (`WT -> 0.0`).
    pub fused_single_de: Vec<[f32; NUM_AA_CHANNELS]>,
    /// WT amino-acid sequence `[L]` corresponding to `struct3d_cond_logits` and `evo_cond_logits`.
    pub cached_wt_aa: Vec<u8>,
    /// Cached WT conditional logits `[L, 20]` for `Struct3dTowerV3`, computed once in
    /// [`fuse_pvvep05_towers`] and borrowed zero-allocation across `UnifiedMdi` indel scoring.
    pub struct3d_cond_logits: Option<Vec<[f32; NUM_AA_CHANNELS]>>,
    /// Cached WT conditional logits `[L, 20]` for `EvoTowerV4`, computed once in
    /// [`fuse_pvvep05_towers`] and borrowed zero-allocation across `UnifiedMdi` indel scoring.
    pub evo_cond_logits: Option<Vec<[f32; NUM_AA_CHANNELS]>>,
}

/// Decomposed unit-homogeneous `PVVEP05` variant score bundle (`INV-VEP-CALIBRATION-UNITS-1`).
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct Pvvep05DecomposedVariantScore {
    /// Independent additive fused `ΔE` in wire bit units (`sum(fused_single_de) * scale_bits`).
    pub delta_e_indep_bits: f64,
    /// Epistatic pairwise `J_ij` + Hopfield cross-term `ΔE` in wire bit units.
    pub delta_e_epistatic_bits: f64,
    /// Total fused `ΔE` in wire bit units (`delta_e_indep_bits + delta_e_epistatic_bits`).
    pub delta_e_total_bits: f64,
    /// Independent evolutionary pillar `ΔE` in wire bit units (`None` when `EvoTowerV4` absent).
    pub evo_indep_bits: Option<f64>,
    /// Total evolutionary pillar `ΔE` (indep + evo epistatic) in wire bit units.
    pub evo_total_bits: Option<f64>,
    /// Total 3D structural pillar `ΔE` in raw `Struct3dTowerV3` nat units (`None` when 3D absent).
    pub struct3d_total_nats: Option<f64>,
}

#[derive(Copy, Clone)]
struct TowerDecompView<'a> {
    tilde: Option<&'a [[f32; NUM_AA_CHANNELS]]>,
    tower: Option<&'a Pvvep05TowerOutput>,
    sigma: Option<f32>,
    site_weights: &'a [f32],
    active_mask: Option<&'a [bool]>,
}

impl Pvvep05FusedOutput {
    /// Computes the strictly positive per-protein reference scale `sigma_ref_nats` converting
    /// unit-RMS fused scores back to natural log-odds units (`INV-VEP-CALIBRATION-UNITS-1`).
    #[must_use]
    pub fn sigma_ref_nats(&self) -> f64 {
        let floor = f64::from(self.rms_min_scale).max(1.0e-3);
        let mut num = 0.0_f64;
        let mut den = 0.0_f64;
        for i in 0..self.seq_len {
            let a = f64::from(self.alpha_3d.get(i).copied().unwrap_or(0.0).max(0.0));
            let b = f64::from(self.beta_evo.get(i).copied().unwrap_or(0.0).max(0.0));
            if let Some(s3) = self.sigma_3d
                && s3.is_finite()
                && a > 0.0
            {
                num += a * f64::from(s3.max(self.rms_min_scale));
                den += a;
            }
            if let Some(se) = self.sigma_evo
                && se.is_finite()
                && b > 0.0
            {
                num += b * f64::from(se.max(self.rms_min_scale));
                den += b;
            }
        }
        if den > 0.0 {
            (num / den).max(floor)
        } else if let Some(se) = self.sigma_evo
            && se.is_finite()
        {
            f64::from(se).max(floor)
        } else if let Some(s3) = self.sigma_3d
            && s3.is_finite()
        {
            f64::from(s3).max(floor)
        } else {
            1.0
        }
    }

    /// Strictly positive per-protein scalar converting unit-RMS fused scores into wire bit units
    /// (`sigma_ref_nats * LOG2_E`, preserving 100% rank order across all variants of a protein).
    #[inline]
    #[must_use]
    pub fn scale_bits(&self) -> f64 {
        self.sigma_ref_nats() * core::f64::consts::LOG2_E
    }

    fn dedup_valid_substitutions(
        &self,
        wt_aa_u8: &[u8],
        mutations: &[(usize, u8)],
    ) -> Vec<(usize, u8)> {
        let mut dedup: Vec<(usize, u8)> = Vec::with_capacity(mutations.len());
        for &(pos, aa) in mutations {
            if pos >= self.seq_len
                || usize::from(aa) >= NUM_AA_CHANNELS
                || usize::from(wt_aa_u8.get(pos).copied().unwrap_or(20)) >= NUM_AA_CHANNELS
                || wt_aa_u8[pos] == aa
            {
                continue;
            }
            if let Some(existing) = dedup.iter_mut().find(|(p, _)| *p == pos) {
                existing.1 = aa;
            } else {
                dedup.push((pos, aa));
            }
        }
        dedup
    }

    fn tower_unscaled_nats_decomp(
        &self,
        view: TowerDecompView<'_>,
        wt_aa_u8: &[u8],
        dedup: &[(usize, u8)],
    ) -> Option<(f64, f64)> {
        let (s_tilde, sig) = (view.tilde?, view.sigma?);
        let sig_eff = f64::from(sig.max(self.rms_min_scale));
        let is_active = |pos: usize| -> bool {
            view.site_weights.get(pos).copied().unwrap_or(0.0) > 0.0
                && view
                    .active_mask
                    .is_none_or(|m| m.get(pos).copied().unwrap_or(false))
        };
        if let &[(pos, aa)] = dedup {
            if !is_active(pos) {
                return None;
            }
            let v = f64::from(s_tilde[pos][usize::from(aa)]) * sig_eff;
            return Some((v, v));
        }
        let active: Vec<(usize, u8)> = dedup
            .iter()
            .copied()
            .filter(|&(pos, _)| is_active(pos))
            .collect();
        if active.is_empty() {
            return None;
        }
        let indep_nats: f64 = active
            .iter()
            .map(|&(pos, aa)| f64::from(s_tilde[pos][usize::from(aa)]) * sig_eff)
            .sum();
        let epi_nats = if active.len() >= 2
            && let Some(t) = view.tower
        {
            tower_multi_mutant_epistasis_f64(t, 1.0, 1.0, None, wt_aa_u8, &active)
        } else {
            0.0
        };
        Some((indep_nats, indep_nats + epi_nats))
    }

    /// Evaluates single- or uncapped multi-mutant substitutions with full wire-unit decomposition
    /// (`delta_e_indep_bits`, `delta_e_epistatic_bits`, `delta_e_total_bits`, `evo_indep_bits`,
    /// `evo_total_bits`, and `struct3d_total_nats`; `INV-VEP-CALIBRATION-UNITS-1`).
    #[must_use]
    pub fn score_substitutions_decomposed(
        &self,
        wt_aa_u8: &[u8],
        mutations: &[(usize, u8)],
    ) -> Pvvep05DecomposedVariantScore {
        self.score_substitutions_decomposed_with_masks(wt_aa_u8, mutations, None, None)
    }

    fn site_masked_indep_rms(
        &self,
        pos: usize,
        aa: usize,
        s3d_active: bool,
        evo_active: bool,
    ) -> f64 {
        let a = self.alpha_3d.get(pos).copied().unwrap_or(0.0);
        let b = self.beta_evo.get(pos).copied().unwrap_or(0.0);
        let s3d_masked_out = self.s_3d_tilde.is_some() && a > 0.0 && !s3d_active;
        let evo_masked_out = self.s_msa_tilde.is_some() && b > 0.0 && !evo_active;
        if !s3d_masked_out && !evo_masked_out {
            return f64::from(self.fused_single_de[pos][aa]);
        }
        let mut v = 0.0_f64;
        if s3d_active && let Some(s3) = self.s_3d_tilde.as_deref() {
            v += f64::from(a) * f64::from(s3[pos][aa]);
        }
        if evo_active && let Some(se) = self.s_msa_tilde.as_deref() {
            v += f64::from(b) * f64::from(se[pos][aa]);
        }
        v
    }

    fn masked_fused_epi_rms(
        &self,
        wt_aa_u8: &[u8],
        dedup: &[(usize, u8)],
        struct3d_active_mask: Option<&[bool]>,
        msa_active_mask: Option<&[bool]>,
    ) -> f64 {
        let mut epi_rms = 0.0_f64;
        if dedup.len() < 2 {
            return epi_rms;
        }
        if let (Some(s3d), Some(sig)) = (&self.struct3d, self.sigma_3d) {
            let active_3d: Vec<(usize, u8)> = dedup
                .iter()
                .copied()
                .filter(|&(p, _)| {
                    self.s_3d_tilde.is_some()
                        && self.alpha_3d.get(p).copied().unwrap_or(0.0) > 0.0
                        && struct3d_active_mask.is_none_or(|m| m.get(p).copied().unwrap_or(false))
                })
                .collect();
            if active_3d.len() >= 2 {
                epi_rms += tower_multi_mutant_epistasis_f64(
                    s3d,
                    sig,
                    self.rms_min_scale,
                    Some(&self.alpha_3d),
                    wt_aa_u8,
                    &active_3d,
                );
            }
        }
        if let (Some(evo), Some(sig)) = (&self.evo, self.sigma_evo) {
            let active_evo: Vec<(usize, u8)> = dedup
                .iter()
                .copied()
                .filter(|&(p, _)| {
                    self.s_msa_tilde.is_some()
                        && self.beta_evo.get(p).copied().unwrap_or(0.0) > 0.0
                        && msa_active_mask.is_none_or(|m| m.get(p).copied().unwrap_or(false))
                })
                .collect();
            if active_evo.len() >= 2 {
                epi_rms += tower_multi_mutant_epistasis_f64(
                    evo,
                    sig,
                    self.rms_min_scale,
                    Some(&self.beta_evo),
                    wt_aa_u8,
                    &active_evo,
                );
            }
        }
        epi_rms
    }

    /// Evaluates single- or uncapped multi-mutant substitutions with per-tower active-site masking
    /// (`alpha_3d > 0.0` with optional `struct3d_active_mask` for `Struct3dTowerV3`, and
    /// `beta_evo > 0.0` with optional `msa_active_mask` for `EvoTowerV4`) so unmodeled 3D gaps
    /// and MSA-uncovered overhangs never leak fabricated tower or fused logits
    /// (`INV-VEP-CALIBRATION-UNITS-1`, `INV-SCI-EXTERNAL-ORACLE-1`).
    #[must_use]
    pub fn score_substitutions_decomposed_with_masks(
        &self,
        wt_aa_u8: &[u8],
        mutations: &[(usize, u8)],
        struct3d_active_mask: Option<&[bool]>,
        msa_active_mask: Option<&[bool]>,
    ) -> Pvvep05DecomposedVariantScore {
        let dedup = self.dedup_valid_substitutions(wt_aa_u8, mutations);
        if dedup.is_empty() {
            return Pvvep05DecomposedVariantScore {
                evo_indep_bits: self.s_msa_tilde.as_ref().map(|_| 0.0),
                evo_total_bits: self.s_msa_tilde.as_ref().map(|_| 0.0),
                struct3d_total_nats: self.s_3d_tilde.as_ref().map(|_| 0.0),
                ..Pvvep05DecomposedVariantScore::default()
            };
        }
        let is_3d_active = |pos: usize| -> bool {
            self.s_3d_tilde.is_some()
                && self.alpha_3d.get(pos).copied().unwrap_or(0.0) > 0.0
                && struct3d_active_mask.is_none_or(|m| m.get(pos).copied().unwrap_or(false))
        };
        let is_evo_active = |pos: usize| -> bool {
            self.s_msa_tilde.is_some()
                && self.beta_evo.get(pos).copied().unwrap_or(0.0) > 0.0
                && msa_active_mask.is_none_or(|m| m.get(pos).copied().unwrap_or(false))
        };
        let scale_bits = self.scale_bits();
        let indep_rms: f64 = dedup
            .iter()
            .map(|&(pos, aa)| {
                self.site_masked_indep_rms(
                    pos,
                    usize::from(aa),
                    is_3d_active(pos),
                    is_evo_active(pos),
                )
            })
            .sum();
        let epi_rms =
            self.masked_fused_epi_rms(wt_aa_u8, &dedup, struct3d_active_mask, msa_active_mask);
        let delta_e_indep_bits = indep_rms * scale_bits;
        let delta_e_epistatic_bits = epi_rms * scale_bits;
        let (evo_indep_bits, evo_total_bits) = self
            .tower_unscaled_nats_decomp(
                TowerDecompView {
                    tilde: self.s_msa_tilde.as_deref(),
                    tower: self.evo.as_ref(),
                    sigma: self.sigma_evo,
                    site_weights: &self.beta_evo,
                    active_mask: msa_active_mask,
                },
                wt_aa_u8,
                &dedup,
            )
            .map_or((None, None), |(indep, tot)| {
                (
                    Some(indep * core::f64::consts::LOG2_E),
                    Some(tot * core::f64::consts::LOG2_E),
                )
            });
        let struct3d_total_nats = self
            .tower_unscaled_nats_decomp(
                TowerDecompView {
                    tilde: self.s_3d_tilde.as_deref(),
                    tower: self.struct3d.as_ref(),
                    sigma: self.sigma_3d,
                    site_weights: &self.alpha_3d,
                    active_mask: struct3d_active_mask,
                },
                wt_aa_u8,
                &dedup,
            )
            .map(|(_, tot)| tot);

        Pvvep05DecomposedVariantScore {
            delta_e_indep_bits,
            delta_e_epistatic_bits,
            delta_e_total_bits: delta_e_indep_bits + delta_e_epistatic_bits,
            evo_indep_bits,
            evo_total_bits,
            struct3d_total_nats,
        }
    }

    /// Materializes per-residue raw nat-scale `Struct3dTowerV3` `[L, 20]` ΔΔG matrix
    /// (`s_3d_tilde[i][a] * sigma_3d`, exact nats) for `ProssVepGuidance` and 3D indel info
    /// (`INV-VEP-CALIBRATION-UNITS-1`), zeroing unmodeled/IDR-gated (`alpha_3d[i] <= 0.0`) rows.
    #[must_use]
    pub fn struct3d_single_de_nats(&self) -> Option<Vec<[f32; NUM_AA_CHANNELS]>> {
        self.struct3d_single_de_nats_with_mask(None)
    }

    /// Mask-aware variant of [`Self::struct3d_single_de_nats`] that additionally zeroes rows where
    /// `struct3d_active_mask[i] == false` (covering single-tower `Pvvep3dOnly` unmodeled 3D gaps).
    #[must_use]
    pub fn struct3d_single_de_nats_with_mask(
        &self,
        struct3d_active_mask: Option<&[bool]>,
    ) -> Option<Vec<[f32; NUM_AA_CHANNELS]>> {
        let s3 = self.s_3d_tilde.as_ref()?;
        let sig = self.sigma_3d?.max(self.rms_min_scale);
        let mut out = vec![[0.0_f32; NUM_AA_CHANNELS]; self.seq_len];
        for (i, (dst, src)) in out.iter_mut().zip(s3.iter()).enumerate() {
            if self.alpha_3d.get(i).copied().unwrap_or(0.0) <= 0.0
                || struct3d_active_mask.is_some_and(|m| !m.get(i).copied().unwrap_or(false))
            {
                continue;
            }
            for a in 0..NUM_AA_CHANNELS {
                dst[a] = src[a] * sig;
            }
        }
        Some(out)
    }
}

/// Precomputed tensor input bundle for exact `Struct3dTowerV3` golden parity verification.
#[derive(Copy, Clone, Debug)]
pub struct PrecomputedStruct3dInput<'a> {
    pub query_len: usize,
    pub total_nodes: usize,
    pub base_node_feat: &'a [f32],
    pub coord_n_ca_c_o: &'a [f32],
    pub coord_mask: &'a [bool],
    pub torsion_pair_contig: &'a [bool],
    pub nbr_idx: &'a [u32],
    pub edge_mask: &'a [bool],
    pub has_3d_edge: &'a [bool],
    pub rev_edge_slot: &'a [i16],
    pub same_chain: &'a [bool],
}

/// Precomputed tensor input bundle for exact `EvoTowerV4` golden parity verification (Arm A & Arm B).
#[derive(Clone, Debug)]
pub struct PrecomputedEvoV4Input<'a> {
    pub seq_len: usize,
    pub node_feat: &'a [f32],
    pub graph: DualGraphTensors,
    pub gauss_dca_frob: &'a [f32],
    pub is_local_seq: &'a [bool],
    pub gdca_pairs: &'a [MatchedGaussDcaPair],
}

/// Reusable flat 1D scratch workspace eliminating per-layer jagged allocations across repeated
/// `PVVEP05` `Struct3dTowerV3` and `EvoTowerV4` inferences.
#[derive(Clone, Debug, Default)]
pub struct Pvvep05Scratch {
    // Geometry & graph preparation
    q_cmask: Vec<bool>,
    p_cmask: Vec<bool>,
    all_cmask: Vec<bool>,
    q_ca: Vec<[f32; 3]>,
    p_ca: Vec<[f32; 3]>,
    all_coords: Vec<f32>,
    torsion_pair_contig: Vec<bool>,
    atoms5: Vec<[[f32; 3]; 5]>,
    frames: Vec<[[f32; 3]; 3]>,
    node_in: Vec<f32>,
    rbf_neg_mu_inv_sigma: Vec<f32>,
    edge_tile: Vec<f32>,
    // Struct3d combined [L_q * K_tot] graph buffers
    s3d_nbr_idx: Vec<u32>,
    s3d_edge_mask: Vec<bool>,
    s3d_has_3d_edge: Vec<bool>,
    s3d_rev_edge_slot: Vec<i16>,
    s3d_same_chain: Vec<bool>,
    partner_heap: BinaryHeap<CaKnnCandidate>,
    partner_sorted: Vec<CaKnnCandidate>,
    // EvoV4 graph auxiliary edge arrays & matched Arm B pairs
    evo_gauss_dca_frob: Vec<f32>,
    evo_is_local_seq: Vec<bool>,
    evo_gdca_pairs: Vec<MatchedGaussDcaPair>,
    // MPNN working buffers
    h: Vec<f32>,
    h_partner_tail: Vec<f32>,
    e: Vec<f32>,
    h_n: Vec<f32>,
    dh: Vec<f32>,
    m_self: Vec<f32>,
    m_nbr: Vec<f32>,
    e_n_tile: Vec<f32>,
    m_tile: Vec<f32>,
    m_mid_tile: Vec<f32>,
    m_val_tile: Vec<f32>,
    m_gate_tile: Vec<f32>,
    ffn_hidden: Vec<f32>,
    ctx_buf: Vec<f32>,
    gc1_buf: Vec<f32>,
    gc2_buf: Vec<f32>,
    // Output head buffers
    h_raw_buf: Vec<f32>,
    h_skip_buf: Vec<f32>,
    hop_raw_buf: Vec<f32>,
    indel_hmm_buf: Vec<f32>,
    ins_aa_buf: Vec<f32>,
    skip_gate_in: Vec<f32>,
    skip_gate_mid: Vec<f32>,
    skip_gate_out: Vec<f32>,
    recip_pairs: Vec<(u32, u16, u32, u16)>,
    j_e_batch: Vec<f32>,
    j_mid_batch: Vec<f32>,
    j_raw_batch: Vec<f32>,
    j_pair_plus: Vec<f32>,
    j_pair_minus: Vec<f32>,
    j_c_sym_batch: Vec<f32>,
    j_c_anti_batch: Vec<f32>,
    // Multi-member f64 accumulators (allocated strictly when num_members > 1)
    h_acc: Vec<f64>,
    j_acc: Vec<f64>,
    indel_hmm_acc: Vec<f64>,
    ins_aa_acc: Vec<f64>,
}

impl Pvvep05Scratch {
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Shrinks/releases giant-protein (`L > 512`) working slabs to cap steady-state multi-thread
    /// Rayon worker RSS without perturbing normal `L <= 512` buffer reuse.
    pub fn release_oversized(&mut self, last_seq_len: usize) {
        if last_seq_len <= OVERSIZED_SCRATCH_SEQ_LEN {
            return;
        }
        self.e = Vec::new();
        self.j_acc = Vec::new();
        self.h_acc = Vec::new();
        self.indel_hmm_acc = Vec::new();
        self.ins_aa_acc = Vec::new();
        self.ffn_hidden = Vec::new();
        self.recip_pairs = Vec::new();
        self.node_in = Vec::new();
        self.hop_raw_buf = Vec::new();
        self.evo_gdca_pairs = Vec::new();
    }
}

#[derive(Copy, Clone)]
struct MpnnLayerDims {
    hidden_dim: usize,
    msg_dim: usize,
    ffn_dim: usize,
    j_head_hidden: usize,
    global_ctx_bottleneck: usize,
    ln_eps: f32,
}

#[derive(Copy, Clone)]
struct MpnnGraphSlice<'a> {
    l_q: usize,
    n_tot: usize,
    k_tot: usize,
    nbr_idx: &'a [u32],
    edge_mask: &'a [bool],
}

fn validate_seq_bounds(
    seq_len: usize,
    crop_start: usize,
    orig_len: usize,
) -> Result<(), PvvepError> {
    if seq_len == 0 {
        return Err(PvvepError::EmptySequence);
    }
    if seq_len > MAX_VEP_SEQ_LEN {
        return Err(PvvepError::SequenceTooLong {
            len: seq_len,
            max: MAX_VEP_SEQ_LEN,
        });
    }
    if crop_start
        .checked_add(seq_len)
        .is_none_or(|end| end > orig_len)
    {
        return Err(PvvepError::InvalidCropBounds {
            crop_start,
            seq_len,
            orig_len,
        });
    }
    Ok(())
}

fn check_slice_len(field: &'static str, actual: usize, expected: usize) -> Result<(), PvvepError> {
    if actual != expected {
        return Err(PvvepError::FeatureShapeMismatch {
            field,
            actual,
            expected,
        });
    }
    Ok(())
}

fn validate_s3d_inputs(input: &Pvvep05ProteinInput<'_>) -> Result<(), PvvepError> {
    validate_seq_bounds(input.seq_len, input.crop_start, input.orig_len)?;
    let l = input.seq_len;
    if let Some(s3d) = input.struct_3d {
        check_slice_len("struct_3d.coord_n_ca_c_o", s3d.coord_n_ca_c_o.len(), l * 12)?;
        check_slice_len("struct_3d.coord_mask", s3d.coord_mask.len(), l)?;
        if let Some(d) = s3d.dssp_3di_u8 {
            check_slice_len("struct_3d.dssp_3di_u8", d.len(), l)?;
        }
        if let Some(hse) = s3d.hse_up_down {
            check_slice_len("struct_3d.hse_up_down", hse.len(), l * 2)?;
        }
        if let Some(plddt) = s3d.plddt {
            check_slice_len("struct_3d.plddt", plddt.len(), l)?;
        }
    }
    if let Some(ex) = input.struct_3d_extra {
        if let Some(m) = ex.cofactor_class_mask_u16 {
            check_slice_len("struct_3d_extra.cofactor_class_mask_u16", m.len(), l)?;
        }
        if let Some(g) = ex.cofactor_geom_f16 {
            check_slice_len(
                "struct_3d_extra.cofactor_geom_f16",
                g.len(),
                l * PVVEP05_NUM_COFACTOR_GEOM_CHANNELS,
            )?;
        }
        if let Some(cl) = ex.closure_3d_f16 {
            check_slice_len(
                "struct_3d_extra.closure_3d_f16",
                cl.len(),
                l * PVVEP05_NUM_CLOSURE_3D_CHANNELS,
            )?;
        }
        if let Some(ss) = ex.indel_ss_class_u8 {
            check_slice_len("struct_3d_extra.indel_ss_class_u8", ss.len(), l)?;
        }
        if let Some(gnm) = ex.gnm_dynamics_f16 {
            check_slice_len(
                "struct_3d_extra.gnm_dynamics_f16",
                gnm.len(),
                l * NUM_GNM_DYNAMICS_CHANNELS,
            )?;
        }
        if let Some(phys) = ex.phys_ddg_f16 {
            check_slice_len(
                "struct_3d_extra.phys_ddg_f16",
                phys.len(),
                l * NUM_AA_CHANNELS,
            )?;
        }
        if let Some(p) = ex.partners {
            let p_len = p.partner_meta_u32.len();
            check_slice_len("partners.coord_mask_u8", p.coord_mask_u8.len(), p_len)?;
            check_slice_len(
                "partners.coords_n_ca_c_o_f32",
                p.coords_n_ca_c_o_f32.len(),
                p_len * 12,
            )?;
        }
    }
    Ok(())
}

fn validate_evo_v4_inputs(input: &Pvvep05ProteinInput<'_>) -> Result<(), PvvepError> {
    validate_seq_bounds(input.seq_len, input.crop_start, input.orig_len)?;
    let l = input.seq_len;
    if let Some(msa) = input.evo_msa {
        check_slice_len("evo_msa.has_msa_col", msa.has_msa_col.len(), l)?;
        for prof in msa.shell_profiles_u8.iter().flatten() {
            check_slice_len("evo_msa.shell_profiles_u8", prof.len(), l * NUM_AA_CHANNELS)?;
        }
        if let Some(sc) = msa.tier_scalars {
            check_slice_len(
                "evo_msa.tier_scalars",
                sc.len(),
                l * NUM_TIER_SCALAR_CHANNELS,
            )?;
        }
        if let Some(tkf) = msa.tkf91_indel_f16 {
            check_slice_len(
                "evo_msa.tkf91_indel_f16",
                tkf.len(),
                l * NUM_TKF91_INDEL_CHANNELS,
            )?;
        }
        if let Some(j) = msa.evo_clade_jump_u8 {
            check_slice_len("evo_msa.evo_clade_jump_u8", j.len(), l * NUM_AA_CHANNELS)?;
        }
        if let Some(d) = msa.evo_clade_depth_u8 {
            check_slice_len("evo_msa.evo_clade_depth_u8", d.len(), l * NUM_AA_CHANNELS)?;
        }
        if let Some(b4) = msa.boltz_loo_b4_f16 {
            check_slice_len("evo_msa.boltz_loo_b4_f16", b4.len(), l * NUM_AA_CHANNELS)?;
        }
        if let Some(b16) = msa.boltz_loo_b16_f16 {
            check_slice_len("evo_msa.boltz_loo_b16_f16", b16.len(), l * NUM_AA_CHANNELS)?;
        }
        if let Some(ind) = msa.e_ind_wtfree_f16 {
            check_slice_len("evo_msa.e_ind_wtfree_f16", ind.len(), l * NUM_AA_CHANNELS)?;
        }
        if let Some(gemme) = msa.prod_gemme_delta_e {
            check_slice_len("evo_msa.prod_gemme_delta_e", gemme.len(), l)?;
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Shared Pure-Math Helpers (`apply_boltz_wt_gamma0`, `JSD/ΔH`, `GaussDCA` dequant)
// ---------------------------------------------------------------------------

/// Applies optional inference-time Bayesian WT survival prior `gamma0` to a `f32` Boltzmann-LOO
/// row `[20]` at site `i`, matching `constants.py::apply_boltz_wt_gamma0_numpy` bit-for-bit.
///
/// Exact no-op when `gamma0 <= 0.0` or `wt_aa >= 20`.
#[inline]
pub fn apply_boltz_wt_gamma0_site(
    row: &mut [f32; NUM_AA_CHANNELS],
    wt_aa: u8,
    t_jet: f32,
    beta: f64,
    gamma0: f32,
) {
    let g0 = f64::from(gamma0);
    let w = usize::from(wt_aa);
    if !g0.is_finite() || g0 <= 0.0 || w >= NUM_AA_CHANNELS {
        return;
    }
    let log_g0 = g0.ln();
    let t_clean = if t_jet.is_finite() {
        f64::from(t_jet).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let t_eff = t_clean.max(1.0 / 33.0);
    let s_val = beta / t_eff;
    let z_wt = s_val * f64::from(row[w]);
    let hi = z_wt.max(log_g0);
    let lo = z_wt.min(log_g0);
    let lse = hi + (lo - hi).exp().ln_1p();
    #[expect(
        clippy::cast_possible_truncation,
        reason = "Updated finite Boltzmann-LOO WT potential intentionally stored in f32 matching constants.py"
    )]
    {
        row[w] = (lse / s_val) as f32;
    }
}

/// Computes adjacent 5-shell base-2 JSD `[4]` in `[0, 1]` and `ΔH` `[4]` in `[-1, 1]` for one
/// residue from simplex probabilities `[5][20]` and presence mask `[5]`, matching
/// `constants.py::compute_evo_v4_cross_shell_jsd_dh_numpy` bit-for-bit.
#[must_use]
pub fn compute_evo_v4_cross_shell_jsd_dh_site(
    shell_probs: &[[f32; NUM_AA_CHANNELS]; NUM_PHYLO_SHELLS_V4],
    shell_present: &[bool; NUM_PHYLO_SHELLS_V4],
) -> (
    [f32; NUM_PHYLO_SHELLS_V4 - 1],
    [f32; NUM_PHYLO_SHELLS_V4 - 1],
) {
    let mut p_valid = [false; NUM_PHYLO_SHELLS_V4];
    let mut p_norm = [[0.0_f32; NUM_AA_CHANNELS]; NUM_PHYLO_SHELLS_V4];
    let mut h_norm = [0.0_f32; NUM_PHYLO_SHELLS_V4];
    let inv_log2_20 = (NUM_AA_CHANNELS as f32).log2().recip();

    for s in 0..NUM_PHYLO_SHELLS_V4 {
        if !shell_present[s] {
            continue;
        }
        let mut sum = 0.0_f32;
        for &p_raw in &shell_probs[s] {
            sum += p_raw.max(0.0_f32);
        }
        if sum <= 1.0e-6_f32 {
            continue;
        }
        p_valid[s] = true;
        let inv_sum = sum.recip();
        let mut h_bits = 0.0_f32;
        for a in 0..NUM_AA_CHANNELS {
            let p = shell_probs[s][a].max(0.0_f32) * inv_sum;
            p_norm[s][a] = p;
            if p > 0.0_f32 {
                h_bits -= p * p.max(1.0e-30_f32).log2();
            }
        }
        h_norm[s] = (h_bits * inv_log2_20).clamp(0.0_f32, 1.0_f32);
    }

    let mut jsd_out = [0.0_f32; NUM_PHYLO_SHELLS_V4 - 1];
    let mut dh_out = [0.0_f32; NUM_PHYLO_SHELLS_V4 - 1];
    for s in 0..(NUM_PHYLO_SHELLS_V4 - 1) {
        if !(p_valid[s] && p_valid[s + 1]) {
            continue;
        }
        let mut kl0 = 0.0_f32;
        let mut kl1 = 0.0_f32;
        for a in 0..NUM_AA_CHANNELS {
            let p0 = p_norm[s][a];
            let p1 = p_norm[s + 1][a];
            let m_safe = f32::midpoint(p0, p1).max(1.0e-30_f32);
            if p0 > 0.0_f32 {
                kl0 += p0 * (p0.max(1.0e-30_f32) / m_safe).log2();
            }
            if p1 > 0.0_f32 {
                kl1 += p1 * (p1.max(1.0e-30_f32) / m_safe).log2();
            }
        }
        jsd_out[s] = f32::midpoint(kl0, kl1).clamp(0.0_f32, 1.0_f32);
        dh_out[s] = (h_norm[s + 1] - h_norm[s]).clamp(-1.0_f32, 1.0_f32);
    }
    (jsd_out, dh_out)
}

/// Dequantizes a [`GaussDcaPairRecord`] to a double-centered zero-sum `20x20` `f32` coupling block,
/// matching `constants.py::dequantize_gauss_dca_j_pair` bit-for-bit.
#[must_use]
pub fn dequantize_gauss_dca_j_pair_double_centered(
    rec: &GaussDcaPairRecord,
) -> [f32; POTTS_BLOCK_LEN] {
    let mut j = rec.dequantize();
    let inv_20 = 1.0_f32 / (NUM_AA_CHANNELS as f32);
    // Subtract row means (axis = -1)
    for a in 0..NUM_AA_CHANNELS {
        let row = &mut j[a * NUM_AA_CHANNELS..(a + 1) * NUM_AA_CHANNELS];
        let mean: f32 = row.iter().sum::<f32>() * inv_20;
        for v in row.iter_mut() {
            *v -= mean;
        }
    }
    // Subtract column means (axis = -2)
    for b in 0..NUM_AA_CHANNELS {
        let mut sum = 0.0_f32;
        for a in 0..NUM_AA_CHANNELS {
            sum += j[a * NUM_AA_CHANNELS + b];
        }
        let mean = sum * inv_20;
        for a in 0..NUM_AA_CHANNELS {
            j[a * NUM_AA_CHANNELS + b] -= mean;
        }
    }
    j
}

#[inline]
fn softplus_f32_via_f64(x: f32) -> f32 {
    let x64 = f64::from(x);
    let sp = if x64 > 20.0 { x64 } else { x64.exp().ln_1p() };
    #[expect(
        clippy::cast_possible_truncation,
        reason = "Softplus result intentionally cast to f32 matching export_pvvep.py::_softplus_f32_numpy"
    )]
    {
        sp as f32
    }
}

// ---------------------------------------------------------------------------
// Shared L2-Tiled BLIS MPNN Backbone (`Struct3dTowerV3` & `EvoTowerV4`)
// ---------------------------------------------------------------------------

fn run_mpnn_node_message_tile(
    q0: usize,
    q1: usize,
    layer: &PvvepLayerView<'_>,
    dims: MpnnLayerDims,
    g: MpnnGraphSlice<'_>,
    scratch: &mut Pvvep05Scratch,
) {
    let d = dims.hidden_dim;
    let m = dims.msg_dim;
    let k_tot = g.k_tot;
    let max_node = g.n_tot.saturating_sub(1);
    let tile_edges = (q1 - q0) * k_tot;

    let e_src = &scratch.e[q0 * k_tot * d..q1 * k_tot * d];
    let e_n_buf = &mut scratch.e_n_tile[..tile_edges * d];
    for local_e in 0..tile_edges {
        layer_norm_into_eps(
            &e_src[local_e * d..(local_e + 1) * d],
            &mut e_n_buf[local_e * d..(local_e + 1) * d],
            layer.norm_edge.weight,
            layer.norm_edge.bias,
            dims.ln_eps,
        );
    }

    let m_buf = &mut scratch.m_tile[..tile_edges * m];
    matmul_nt_packed_fused(
        e_n_buf,
        layer.w1_edge.as_packed(),
        None,
        m_buf,
        tile_edges,
        GemmOutputMode::Overwrite,
        GemmEpilogue::None,
    );
    for q in q0..q1 {
        let ms = &scratch.m_self[q * m..(q + 1) * m];
        for s in 0..k_tot {
            let global_e = q * k_tot + s;
            let local_e = (q - q0) * k_tot + s;
            let safe_j = if g.edge_mask[global_e] {
                (g.nbr_idx[global_e] as usize).min(max_node)
            } else {
                0
            };
            let mn = &scratch.m_nbr[safe_j * m..(safe_j + 1) * m];
            add_two_rows_and_gelu_in_place_8(&mut m_buf[local_e * m..(local_e + 1) * m], ms, mn);
        }
    }

    let mid_buf = &mut scratch.m_mid_tile[..tile_edges * m];
    matmul_nt_packed_fused(
        m_buf,
        layer.w2.as_packed(),
        layer.w2.bias,
        mid_buf,
        tile_edges,
        GemmOutputMode::Overwrite,
        GemmEpilogue::GeluExact,
    );

    let val_buf = &mut scratch.m_val_tile[..tile_edges * d];
    let gate_buf = &mut scratch.m_gate_tile[..tile_edges * d];
    matmul_nt_packed_fused(
        mid_buf,
        layer.w3.as_packed(),
        layer.w3.bias,
        val_buf,
        tile_edges,
        GemmOutputMode::Overwrite,
        GemmEpilogue::None,
    );
    matmul_nt_packed_fused(
        mid_buf,
        layer.w_gate.as_packed(),
        layer.w_gate.bias,
        gate_buf,
        tile_edges,
        GemmOutputMode::Overwrite,
        GemmEpilogue::Sigmoid,
    );

    for q in q0..q1 {
        let dh_q = &mut scratch.dh[..d];
        dh_q.fill(0.0_f32);
        let mut deg = 0u32;
        for s in 0..k_tot {
            let global_e = q * k_tot + s;
            if !g.edge_mask[global_e] {
                continue;
            }
            deg += 1;
            let local_e = (q - q0) * k_tot + s;
            fma_gate_val_accum_8(
                dh_q,
                &gate_buf[local_e * d..(local_e + 1) * d],
                &val_buf[local_e * d..(local_e + 1) * d],
            );
        }
        let inv_deg = (deg.max(1) as f32).recip();
        let h_q = &mut scratch.h[q * d..(q + 1) * d];
        for (hv, &dv) in h_q.iter_mut().zip(dh_q.iter()) {
            *hv = dv.mul_add(inv_deg, *hv);
        }
    }
}

fn run_mpnn_node_message(
    layer: &PvvepLayerView<'_>,
    dims: MpnnLayerDims,
    g: MpnnGraphSlice<'_>,
    scratch: &mut Pvvep05Scratch,
) {
    let d = dims.hidden_dim;
    let m = dims.msg_dim;
    let eps = dims.ln_eps;

    scratch.h_n.resize(g.n_tot * d, 0.0_f32);
    for node in 0..g.n_tot {
        layer_norm_into_eps(
            &scratch.h[node * d..(node + 1) * d],
            &mut scratch.h_n[node * d..(node + 1) * d],
            layer.norm_node.weight,
            layer.norm_node.bias,
            eps,
        );
    }

    scratch.m_self.resize(g.l_q * m, 0.0_f32);
    scratch.m_nbr.resize(g.n_tot * m, 0.0_f32);
    matmul_nt_packed_fused(
        &scratch.h_n[..g.l_q * d],
        layer.w1_self.as_packed(),
        layer.w1_self.bias,
        &mut scratch.m_self[..g.l_q * m],
        g.l_q,
        GemmOutputMode::Overwrite,
        GemmEpilogue::None,
    );
    matmul_nt_packed_fused(
        &scratch.h_n[..g.n_tot * d],
        layer.w1_nbr.as_packed(),
        None,
        &mut scratch.m_nbr[..g.n_tot * m],
        g.n_tot,
        GemmOutputMode::Overwrite,
        GemmEpilogue::None,
    );

    let max_tile_edges = EDGE_TILE_RESIDUES.min(g.l_q) * g.k_tot;
    scratch.e_n_tile.resize(max_tile_edges * d, 0.0_f32);
    scratch.m_tile.resize(max_tile_edges * m, 0.0_f32);
    scratch.m_mid_tile.resize(max_tile_edges * m, 0.0_f32);
    scratch.m_val_tile.resize(max_tile_edges * d, 0.0_f32);
    scratch.m_gate_tile.resize(max_tile_edges * d, 0.0_f32);
    scratch.dh.resize(d, 0.0_f32);

    let mut q0 = 0usize;
    while q0 < g.l_q {
        let q1 = (q0 + EDGE_TILE_RESIDUES).min(g.l_q);
        run_mpnn_node_message_tile(q0, q1, layer, dims, g, scratch);
        q0 = q1;
    }
}

fn run_mpnn_global_ctx_and_ffn(
    layer: &PvvepLayerView<'_>,
    dims: MpnnLayerDims,
    l_q: usize,
    n_tot: usize,
    scratch: &mut Pvvep05Scratch,
) {
    let d = dims.hidden_dim;
    let ffn = dims.ffn_dim;
    let gb = dims.global_ctx_bottleneck;
    let eps = dims.ln_eps;

    scratch.ctx_buf.resize(d * 2, 0.0_f32);
    {
        let (mean_s, max_s) = scratch.ctx_buf[..d * 2].split_at_mut(d);
        mean_s.fill(0.0_f32);
        max_s.copy_from_slice(&scratch.h[..d]);
        for q in 0..l_q {
            let h_q = &scratch.h[q * d..(q + 1) * d];
            for c in 0..d {
                mean_s[c] += h_q[c];
                if h_q[c] > max_s[c] {
                    max_s[c] = h_q[c];
                }
            }
        }
        let inv_l = (l_q as f32).recip();
        for v in mean_s.iter_mut() {
            *v *= inv_l;
        }
    }
    scratch.gc1_buf.resize(gb, 0.0_f32);
    scratch.gc2_buf.resize(d * 2, 0.0_f32);
    matmul_nt_packed_fused(
        &scratch.ctx_buf[..d * 2],
        layer.global_ctx_fc1.as_packed(),
        layer.global_ctx_fc1.bias,
        &mut scratch.gc1_buf[..gb],
        1,
        GemmOutputMode::Overwrite,
        GemmEpilogue::None,
    );
    layer_norm_in_place_eps(
        &mut scratch.gc1_buf[..gb],
        layer.global_ctx_ln.weight,
        layer.global_ctx_ln.bias,
        eps,
    );
    gelu_in_place(&mut scratch.gc1_buf[..gb]);
    matmul_nt_packed_fused(
        &scratch.gc1_buf[..gb],
        layer.global_ctx_fc2.as_packed(),
        layer.global_ctx_fc2.bias,
        &mut scratch.gc2_buf[..d * 2],
        1,
        GemmOutputMode::Overwrite,
        GemmEpilogue::None,
    );
    for v in scratch.gc2_buf.iter_mut().take(d) {
        *v = 2.0_f32 * sigmoid_f32(*v);
    }
    let (gamma_s, beta_s) = scratch.gc2_buf[..d * 2].split_at(d);
    for q in 0..l_q {
        let h_q = &mut scratch.h[q * d..(q + 1) * d];
        for c in 0..d {
            h_q[c] = h_q[c].mul_add(gamma_s[c], beta_s[c]);
        }
    }

    scratch.h_n.resize(l_q * d, 0.0_f32);
    for q in 0..l_q {
        layer_norm_into_eps(
            &scratch.h[q * d..(q + 1) * d],
            &mut scratch.h_n[q * d..(q + 1) * d],
            layer.norm_ffn.weight,
            layer.norm_ffn.bias,
            eps,
        );
    }
    scratch.ffn_hidden.resize(l_q * ffn, 0.0_f32);
    matmul_nt_packed_fused(
        &scratch.h_n[..l_q * d],
        layer.ffn1.as_packed(),
        layer.ffn1.bias,
        &mut scratch.ffn_hidden[..l_q * ffn],
        l_q,
        GemmOutputMode::Overwrite,
        GemmEpilogue::GeluExact,
    );
    matmul_nt_packed_fused(
        &scratch.ffn_hidden[..l_q * ffn],
        layer.ffn2.as_packed(),
        layer.ffn2.bias,
        &mut scratch.h[..l_q * d],
        l_q,
        GemmOutputMode::AccumulateWithBias,
        GemmEpilogue::None,
    );

    // Explicitly restore static partner embeddings [l_q..n_tot) BEFORE edge update
    if n_tot > l_q {
        scratch.h[l_q * d..n_tot * d].copy_from_slice(&scratch.h_partner_tail[..(n_tot - l_q) * d]);
    }
}

fn run_mpnn_edge_update(
    layer: &PvvepLayerView<'_>,
    dims: MpnnLayerDims,
    g: MpnnGraphSlice<'_>,
    scratch: &mut Pvvep05Scratch,
) {
    let d = dims.hidden_dim;
    let m = dims.msg_dim;
    let eps = dims.ln_eps;
    let k_tot = g.k_tot;
    let max_node = g.n_tot.saturating_sub(1);

    scratch.h_n.resize(g.n_tot * d, 0.0_f32);
    for node in 0..g.n_tot {
        layer_norm_into_eps(
            &scratch.h[node * d..(node + 1) * d],
            &mut scratch.h_n[node * d..(node + 1) * d],
            layer.norm_edge_node.weight,
            layer.norm_edge_node.bias,
            eps,
        );
    }
    matmul_nt_packed_fused(
        &scratch.h_n[..g.l_q * d],
        layer.e1_self.as_packed(),
        layer.e1_self.bias,
        &mut scratch.m_self[..g.l_q * m],
        g.l_q,
        GemmOutputMode::Overwrite,
        GemmEpilogue::None,
    );
    matmul_nt_packed_fused(
        &scratch.h_n[..g.n_tot * d],
        layer.e1_nbr.as_packed(),
        None,
        &mut scratch.m_nbr[..g.n_tot * m],
        g.n_tot,
        GemmOutputMode::Overwrite,
        GemmEpilogue::None,
    );

    let mut q0 = 0usize;
    while q0 < g.l_q {
        let q1 = (q0 + EDGE_TILE_RESIDUES).min(g.l_q);
        let tile_edges = (q1 - q0) * k_tot;
        let e_src = &scratch.e[q0 * k_tot * d..q1 * k_tot * d];
        let e_n_buf = &mut scratch.e_n_tile[..tile_edges * d];
        for local_e in 0..tile_edges {
            layer_norm_into_eps(
                &e_src[local_e * d..(local_e + 1) * d],
                &mut e_n_buf[local_e * d..(local_e + 1) * d],
                layer.norm_edge.weight,
                layer.norm_edge.bias,
                eps,
            );
        }

        let m_buf = &mut scratch.m_tile[..tile_edges * m];
        matmul_nt_packed_fused(
            e_n_buf,
            layer.e1_edge.as_packed(),
            None,
            m_buf,
            tile_edges,
            GemmOutputMode::Overwrite,
            GemmEpilogue::None,
        );
        for q in q0..q1 {
            let es = &scratch.m_self[q * m..(q + 1) * m];
            for s in 0..k_tot {
                let global_e = q * k_tot + s;
                let local_e = (q - q0) * k_tot + s;
                let safe_j = if g.edge_mask[global_e] {
                    (g.nbr_idx[global_e] as usize).min(max_node)
                } else {
                    0
                };
                let en = &scratch.m_nbr[safe_j * m..(safe_j + 1) * m];
                add_two_rows_and_gelu_in_place_8(
                    &mut m_buf[local_e * m..(local_e + 1) * m],
                    es,
                    en,
                );
            }
        }

        let e_tile = &mut scratch.e[q0 * k_tot * d..q1 * k_tot * d];
        matmul_nt_packed_fused(
            m_buf,
            layer.e2.as_packed(),
            layer.e2.bias,
            e_tile,
            tile_edges,
            GemmOutputMode::AccumulateWithBias,
            GemmEpilogue::None,
        );

        for local_e in 0..tile_edges {
            let global_e = q0 * k_tot + local_e;
            if !g.edge_mask[global_e] {
                e_tile[local_e * d..(local_e + 1) * d].fill(0.0_f32);
            }
        }
        q0 = q1;
    }
}

fn project_recip_edge_nodes(
    layer: &PvvepLayerView<'_>,
    dims: MpnnLayerDims,
    l_q: usize,
    scratch: &mut Pvvep05Scratch,
) {
    let (d, m, eps) = (dims.hidden_dim, dims.msg_dim, dims.ln_eps);
    scratch.h_n.resize(l_q * d, 0.0_f32);
    for node in 0..l_q {
        layer_norm_into_eps(
            &scratch.h[node * d..(node + 1) * d],
            &mut scratch.h_n[node * d..(node + 1) * d],
            layer.norm_edge_node.weight,
            layer.norm_edge_node.bias,
            eps,
        );
    }
    scratch.m_self.resize(l_q * m, 0.0_f32);
    scratch.m_nbr.resize(l_q * m, 0.0_f32);
    matmul_nt_packed_fused(
        &scratch.h_n[..l_q * d],
        layer.e1_self.as_packed(),
        layer.e1_self.bias,
        &mut scratch.m_self[..l_q * m],
        l_q,
        GemmOutputMode::Overwrite,
        GemmEpilogue::None,
    );
    matmul_nt_packed_fused(
        &scratch.h_n[..l_q * d],
        layer.e1_nbr.as_packed(),
        None,
        &mut scratch.m_nbr[..l_q * m],
        l_q,
        GemmOutputMode::Overwrite,
        GemmEpilogue::None,
    );
}

fn run_mpnn_edge_update_recip_only(
    layer: &PvvepLayerView<'_>,
    dims: MpnnLayerDims,
    l_q: usize,
    active_k: usize,
    scratch: &mut Pvvep05Scratch,
) {
    let n_pairs = scratch.recip_pairs.len();
    if n_pairs == 0 {
        return;
    }
    let (d, m, eps) = (dims.hidden_dim, dims.msg_dim, dims.ln_eps);
    project_recip_edge_nodes(layer, dims, l_q, scratch);

    let max_rows = RECIP_PAIR_BATCH.min(n_pairs) * 2;
    if scratch.e_n_tile.len() < max_rows * d {
        scratch.e_n_tile.resize(max_rows * d, 0.0_f32);
    }
    if scratch.m_tile.len() < max_rows * m {
        scratch.m_tile.resize(max_rows * m, 0.0_f32);
    }
    if scratch.m_val_tile.len() < max_rows * d {
        scratch.m_val_tile.resize(max_rows * d, 0.0_f32);
    }

    let mut p0 = 0usize;
    while p0 < n_pairs {
        let p1 = (p0 + RECIP_PAIR_BATCH).min(n_pairs);
        let bp = p1 - p0;
        let rows = bp * 2;
        let e_n_buf = &mut scratch.e_n_tile[..rows * d];
        for idx in 0..bp {
            let (i_u32, s_u16, j_u32, t_u16) = scratch.recip_pairs[p0 + idx];
            let e_fwd = (i_u32 as usize) * active_k + usize::from(s_u16);
            let e_rev = (j_u32 as usize) * active_k + usize::from(t_u16);
            layer_norm_into_eps(
                &scratch.e[e_fwd * d..(e_fwd + 1) * d],
                &mut e_n_buf[(2 * idx) * d..(2 * idx + 1) * d],
                layer.norm_edge.weight,
                layer.norm_edge.bias,
                eps,
            );
            layer_norm_into_eps(
                &scratch.e[e_rev * d..(e_rev + 1) * d],
                &mut e_n_buf[(2 * idx + 1) * d..(2 * idx + 2) * d],
                layer.norm_edge.weight,
                layer.norm_edge.bias,
                eps,
            );
        }

        let m_buf = &mut scratch.m_tile[..rows * m];
        matmul_nt_packed_fused(
            e_n_buf,
            layer.e1_edge.as_packed(),
            None,
            m_buf,
            rows,
            GemmOutputMode::Overwrite,
            GemmEpilogue::None,
        );
        for idx in 0..bp {
            let (i_u32, _, j_u32, _) = scratch.recip_pairs[p0 + idx];
            let (i, j) = (i_u32 as usize, j_u32 as usize);
            add_two_rows_and_gelu_in_place_8(
                &mut m_buf[(2 * idx) * m..(2 * idx + 1) * m],
                &scratch.m_self[i * m..(i + 1) * m],
                &scratch.m_nbr[j * m..(j + 1) * m],
            );
            add_two_rows_and_gelu_in_place_8(
                &mut m_buf[(2 * idx + 1) * m..(2 * idx + 2) * m],
                &scratch.m_self[j * m..(j + 1) * m],
                &scratch.m_nbr[i * m..(i + 1) * m],
            );
        }

        let de_buf = &mut scratch.m_val_tile[..rows * d];
        matmul_nt_packed_fused(
            m_buf,
            layer.e2.as_packed(),
            layer.e2.bias,
            de_buf,
            rows,
            GemmOutputMode::Overwrite,
            GemmEpilogue::None,
        );
        for idx in 0..bp {
            let (i_u32, s_u16, j_u32, t_u16) = scratch.recip_pairs[p0 + idx];
            let e_fwd = (i_u32 as usize) * active_k + usize::from(s_u16);
            let e_rev = (j_u32 as usize) * active_k + usize::from(t_u16);
            add_row_in_place_8(
                &mut scratch.e[e_fwd * d..(e_fwd + 1) * d],
                &de_buf[(2 * idx) * d..(2 * idx + 1) * d],
            );
            add_row_in_place_8(
                &mut scratch.e[e_rev * d..(e_rev + 1) * d],
                &de_buf[(2 * idx + 1) * d..(2 * idx + 2) * d],
            );
        }
        p0 = p1;
    }
}

fn run_mpnn_layers(
    layers: &[PvvepLayerView<'_>],
    dims: MpnnLayerDims,
    g: MpnnGraphSlice<'_>,
    skip_final_edge_update: bool,
    scratch: &mut Pvvep05Scratch,
) {
    let num_layers = layers.len();
    for (layer_idx, layer) in layers.iter().enumerate() {
        run_mpnn_node_message(layer, dims, g, scratch);
        if layer_idx + 1 < num_layers {
            run_mpnn_global_ctx_and_ffn(layer, dims, g.l_q, g.n_tot, scratch);
            run_mpnn_edge_update(layer, dims, g, scratch);
        } else {
            run_mpnn_global_ctx_and_ffn(layer, dims, g.l_q, g.l_q, scratch);
            if !skip_final_edge_update {
                run_mpnn_edge_update_recip_only(layer, dims, g.l_q, g.k_tot, scratch);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Frozen `Struct3dTowerV3` Forward Pass (`76` node / `483` edge, unchanged)
// ---------------------------------------------------------------------------

fn prepare_rbf_grid(num_rbf: usize, d_min: f32, d_max: f32, dst: &mut Vec<f32>) -> f32 {
    dst.clear();
    let span = d_max - d_min;
    let denom = (num_rbf - 1) as f32;
    let inv_sigma = (num_rbf as f32) / span;
    for m in 0..num_rbf {
        let mu = d_min + (m as f32) * (span / denom);
        dst.push(-mu * inv_sigma);
    }
    inv_sigma
}

fn compute_s3d_torsions_and_frames(
    total_nodes: usize,
    all_coords: &[f32],
    all_cmask: &[bool],
    torsion_pair_contig: &[bool],
    atoms5_out: &mut Vec<[[f32; 3]; 5]>,
    frames_out: &mut Vec<[[f32; 3]; 3]>,
    node_in: &mut [f32],
) {
    atoms5_out.clear();
    atoms5_out.resize(total_nodes, [[0.0_f32; 3]; 5]);
    frames_out.clear();
    frames_out.resize(total_nodes, [[0.0_f32; 3]; 3]);

    if !all_cmask.iter().any(|&m| m) {
        return;
    }

    for i in 0..total_nodes {
        if !all_cmask[i] {
            continue;
        }
        let base = i * 12;
        let n = [all_coords[base], all_coords[base + 1], all_coords[base + 2]];
        let ca = [
            all_coords[base + 3],
            all_coords[base + 4],
            all_coords[base + 5],
        ];
        let c = [
            all_coords[base + 6],
            all_coords[base + 7],
            all_coords[base + 8],
        ];
        let o = [
            all_coords[base + 9],
            all_coords[base + 10],
            all_coords[base + 11],
        ];
        let cb = dauparas_virtual_cb_xyz(n, ca, c);
        atoms5_out[i] = [n, ca, c, o, cb];

        let u1 = sub3(c, ca);
        let inv_u1 = (dot3(u1, u1) + FRAME_EPS).sqrt().recip();
        let e1 = [u1[0] * inv_u1, u1[1] * inv_u1, u1[2] * inv_u1];

        let u2 = sub3(n, ca);
        let proj = dot3(u2, e1);
        let v2 = [
            u2[0] - proj * e1[0],
            u2[1] - proj * e1[1],
            u2[2] - proj * e1[2],
        ];
        let inv_v2 = (dot3(v2, v2) + FRAME_EPS).sqrt().recip();
        let e2 = [v2[0] * inv_v2, v2[1] * inv_v2, v2[2] * inv_v2];
        let e3 = cross3(e1, e2);
        frames_out[i] = [e1, e2, e3];
    }

    if total_nodes >= 2 {
        for i in 0..(total_nodes - 1) {
            if !(torsion_pair_contig[i] && all_cmask[i] && all_cmask[i + 1]) {
                continue;
            }
            let a_prev = &atoms5_out[i];
            let a_next = &atoms5_out[i + 1];

            let (s_phi, c_phi) = dihedral_sin_cos(a_prev[2], a_next[0], a_next[1], a_next[2]);
            let next_t = (i + 1) * PVVEP05_STRUCT3D_NODE_IN_DIM + PVVEP05_STRUCT3D_BASE_NODE_DIM;
            node_in[next_t] = s_phi;
            node_in[next_t + 1] = c_phi;
            node_in[next_t + 6] = 1.0_f32;

            let (s_psi, c_psi) = dihedral_sin_cos(a_prev[0], a_prev[1], a_prev[2], a_next[0]);
            let prev_t = i * PVVEP05_STRUCT3D_NODE_IN_DIM + PVVEP05_STRUCT3D_BASE_NODE_DIM;
            node_in[prev_t + 2] = s_psi;
            node_in[prev_t + 3] = c_psi;
            node_in[prev_t + 7] = 1.0_f32;

            let (s_omg, c_omg) = dihedral_sin_cos(a_prev[1], a_prev[2], a_next[0], a_next[1]);
            node_in[next_t + 4] = s_omg;
            node_in[next_t + 5] = c_omg;
            node_in[next_t + 8] = 1.0_f32;
        }
    }
}

fn compute_s3d_edge_tile(
    q_range: core::ops::Range<usize>,
    k_tot: usize,
    total_nodes: usize,
    cfg: Pvvep05Struct3dConfig,
    rbf_inv_sigma: f32,
    scratch: &mut Pvvep05Scratch,
) -> (bool, usize) {
    let q0 = q_range.start;
    let q1 = q_range.end;
    let tile_edges = (q1 - q0) * k_tot;

    let geom_dim = VEP_NUM_PAIR_ATOMS * cfg.num_rbf + VEP_SE3_EDGE_DIM;
    let n_pos_bins = 2 * cfg.max_rel_pos + 1;
    let tail_dim = n_pos_bins + PVVEP05_STRUCT3D_EDGE_SCALAR_DIM;
    let full_dim = geom_dim + tail_dim;

    let tile_has_3d = scratch.s3d_has_3d_edge[q0 * k_tot..q1 * k_tot]
        .iter()
        .any(|&v| v);
    let stride = if tile_has_3d { full_dim } else { tail_dim };
    scratch.edge_tile.clear();
    scratch.edge_tile.resize(tile_edges * stride, 0.0_f32);

    let max_node = total_nodes.saturating_sub(1);
    #[expect(
        clippy::cast_possible_wrap,
        reason = "max_rel_pos <= 256 fits losslessly in isize"
    )]
    let max_rel_isize = cfg.max_rel_pos as isize;

    for q in q0..q1 {
        let a_i = &scratch.atoms5[q];
        let f_i = &scratch.frames[q];
        #[expect(
            clippy::cast_possible_wrap,
            reason = "q < seq_len <= 2048 fits losslessly in isize"
        )]
        let q_isize = q as isize;

        for s in 0..k_tot {
            let global_e = q * k_tot + s;
            let local_e = (q - q0) * k_tot + s;
            let row = &mut scratch.edge_tile[local_e * stride..(local_e + 1) * stride];
            let em = scratch.s3d_edge_mask[global_e];
            let safe_j = if em {
                (scratch.s3d_nbr_idx[global_e] as usize).min(max_node)
            } else {
                0
            };
            let h3d = em && scratch.s3d_has_3d_edge[global_e];

            let tail_off = if tile_has_3d {
                if h3d {
                    write_edge_3d_rbf_and_se3(
                        a_i,
                        f_i,
                        &scratch.atoms5[safe_j],
                        &scratch.frames[safe_j],
                        cfg.num_rbf,
                        &scratch.rbf_neg_mu_inv_sigma,
                        rbf_inv_sigma,
                        row,
                    );
                }
                geom_dim
            } else {
                0usize
            };

            if em {
                let sc = scratch.s3d_same_chain[global_e];
                let bin = if sc {
                    #[expect(
                        clippy::cast_possible_wrap,
                        reason = "safe_j < 2304 fits losslessly in isize"
                    )]
                    let diff = (safe_j as isize - q_isize).clamp(-max_rel_isize, max_rel_isize);
                    #[expect(
                        clippy::cast_sign_loss,
                        reason = "diff + max_rel_isize is strictly in [0, 2*max_rel_pos]"
                    )]
                    {
                        (diff + max_rel_isize) as usize
                    }
                } else {
                    2 * cfg.max_rel_pos
                };
                row[tail_off + bin] = 1.0_f32;

                let sc_off = tail_off + n_pos_bins;
                row[sc_off] = if h3d { 1.0_f32 } else { 0.0_f32 };
                row[sc_off + 1] = if sc && scratch.s3d_rev_edge_slot[global_e] >= 0 {
                    1.0_f32
                } else {
                    0.0_f32
                };
                row[sc_off + 2] = if sc { 1.0_f32 } else { 0.0_f32 };
            }
        }
    }

    (tile_has_3d, stride)
}

fn fill_s3d_query_to_partner_knn(
    l_q: usize,
    p_len: usize,
    k_q: usize,
    k_p: usize,
    cutoff_angstrom: f32,
    scratch: &mut Pvvep05Scratch,
) {
    if k_p == 0
        || p_len == 0
        || !scratch.q_cmask.iter().any(|&m| m)
        || !scratch.p_cmask.iter().any(|&m| m)
    {
        return;
    }
    let k_tot = k_q + k_p;
    let cutoff_sq = cutoff_angstrom * cutoff_angstrom;
    for q in 0..l_q {
        if !scratch.q_cmask[q] {
            continue;
        }
        let ca_q = scratch.q_ca[q];
        scratch.partner_heap.clear();
        for p in 0..p_len {
            if !scratch.p_cmask[p] {
                continue;
            }
            let d2 = dist_sq3(ca_q, scratch.p_ca[p]);
            if d2 > cutoff_sq {
                continue;
            }
            #[expect(
                clippy::cast_possible_truncation,
                reason = "p < 256 fits losslessly in u32"
            )]
            let cand = CaKnnCandidate {
                dist_sq: d2,
                idx: p as u32,
            };
            if scratch.partner_heap.len() < k_p {
                scratch.partner_heap.push(cand);
            } else if let Some(mut worst) = scratch.partner_heap.peek_mut()
                && cand < *worst
            {
                *worst = cand;
            }
        }
        scratch.partner_sorted.clear();
        scratch.partner_sorted.extend(scratch.partner_heap.drain());
        scratch.partner_sorted.sort_unstable();
        let row_off = q * k_tot + k_q;
        for (slot, cand) in scratch.partner_sorted.iter().enumerate() {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "l_q + p <= 2304 fits losslessly in u32"
            )]
            {
                scratch.s3d_nbr_idx[row_off + slot] = (l_q as u32) + cand.idx;
            }
            scratch.s3d_edge_mask[row_off + slot] = true;
            scratch.s3d_has_3d_edge[row_off + slot] = true;
        }
    }
}

fn collect_s3d_coords_and_torsion_mask(
    input: &Pvvep05ProteinInput<'_>,
    cfg: Pvvep05Struct3dConfig,
    scratch: &mut Pvvep05Scratch,
) -> (usize, usize) {
    let l_q = input.seq_len;
    scratch.q_cmask.clear();
    scratch.q_cmask.resize(l_q, false);
    scratch.q_ca.clear();
    scratch.q_ca.resize(l_q, [0.0_f32; 3]);

    if let Some(s3d) = input.struct_3d {
        for i in 0..l_q {
            if !s3d.coord_mask[i] {
                continue;
            }
            let c12 = &s3d.coord_n_ca_c_o[i * 12..(i + 1) * 12];
            if c12.iter().all(|v| v.is_finite()) {
                scratch.q_cmask[i] = true;
                scratch.q_ca[i] = [c12[3], c12[4], c12[5]];
            }
        }
    }

    let partner_opt = if cfg.max_partner_nodes > 0 && cfg.partner_k_neighbors > 0 {
        input
            .struct_3d_extra
            .and_then(|e| e.partners)
            .filter(|p| !p.partner_meta_u32.is_empty())
    } else {
        None
    };
    let p_len = partner_opt.map_or(0, |p| p.partner_meta_u32.len().min(cfg.max_partner_nodes));

    scratch.p_cmask.clear();
    scratch.p_cmask.resize(p_len, false);
    scratch.p_ca.clear();
    scratch.p_ca.resize(p_len, [0.0_f32; 3]);
    if let Some(p_in) = partner_opt {
        for p in 0..p_len {
            if p_in.coord_mask_u8[p] == 0 {
                continue;
            }
            let c12 = &p_in.coords_n_ca_c_o_f32[p * 12..(p + 1) * 12];
            if c12.iter().all(|v| v.is_finite()) {
                scratch.p_cmask[p] = true;
                scratch.p_ca[p] = [c12[3], c12[4], c12[5]];
            }
        }
    }

    let total_nodes = l_q + p_len;
    scratch.all_coords.clear();
    scratch.all_coords.resize(total_nodes * 12, 0.0_f32);
    if let Some(s3d) = input.struct_3d {
        for i in 0..l_q {
            if scratch.q_cmask[i] {
                scratch.all_coords[i * 12..(i + 1) * 12]
                    .copy_from_slice(&s3d.coord_n_ca_c_o[i * 12..(i + 1) * 12]);
            }
        }
    }
    if let Some(p_in) = partner_opt {
        for p in 0..p_len {
            if scratch.p_cmask[p] {
                let dst = (l_q + p) * 12;
                scratch.all_coords[dst..dst + 12]
                    .copy_from_slice(&p_in.coords_n_ca_c_o_f32[p * 12..(p + 1) * 12]);
            }
        }
    }

    scratch.all_cmask.clear();
    scratch.all_cmask.extend_from_slice(&scratch.q_cmask);
    scratch.all_cmask.extend_from_slice(&scratch.p_cmask);

    scratch.torsion_pair_contig.clear();
    scratch
        .torsion_pair_contig
        .resize(total_nodes.saturating_sub(1), false);
    if l_q >= 2 {
        for i in 0..(l_q - 1) {
            scratch.torsion_pair_contig[i] = scratch.q_cmask[i] && scratch.q_cmask[i + 1];
        }
    }
    if let Some(p_in) = partner_opt
        && p_len >= 2
    {
        for p in 0..(p_len - 1) {
            let m0 = p_in.partner_meta_u32[p];
            let m1 = p_in.partner_meta_u32[p + 1];
            let same_ch = (m1 & 0xFFFF) == (m0 & 0xFFFF);
            let next_res = (m1 >> 16) == (m0 >> 16).wrapping_add(1);
            scratch.torsion_pair_contig[l_q + p] =
                same_ch && next_res && scratch.p_cmask[p] && scratch.p_cmask[p + 1];
        }
    }
    (p_len, total_nodes)
}

fn write_s3d_cofactor_and_closure_features(
    l_q: usize,
    ex: &Pvvep05Struct3dExtra<'_>,
    scratch: &mut Pvvep05Scratch,
) {
    if let (Some(cof_mask), Some(cof_geom)) = (ex.cofactor_class_mask_u16, ex.cofactor_geom_f16) {
        for i in 0..l_q {
            if !scratch.q_cmask[i] {
                continue;
            }
            let bits = cof_mask[i] & CofactorPocketBits::KNOWN_MASK;
            if bits == 0 {
                continue;
            }
            let row = &mut scratch.node_in
                [i * PVVEP05_STRUCT3D_NODE_IN_DIM..(i + 1) * PVVEP05_STRUCT3D_NODE_IN_DIM];
            for bit in 0..S3D_COFACTOR_BITS_DIM {
                if ((bits >> bit) & 1) != 0 {
                    row[S3D_OFF_COFACTOR + bit] = 1.0_f32;
                }
            }
            let g0 = nan_to_num(f16_bits_to_f32(cof_geom[i * 2]), 0.0, 1.0, 0.0).clamp(0.0, 1.0);
            let g1 =
                nan_to_num(f16_bits_to_f32(cof_geom[i * 2 + 1]), 0.0, 1.0, 0.0).clamp(0.0, 1.0);
            row[S3D_OFF_COFACTOR + 10] = g0;
            row[S3D_OFF_COFACTOR + 11] = g1;
        }
    }
    if let (Some(cl_f16), Some(ss_u8)) = (ex.closure_3d_f16, ex.indel_ss_class_u8) {
        for i in 0..l_q {
            if !scratch.q_cmask[i] {
                continue;
            }
            let row = &mut scratch.node_in
                [i * PVVEP05_STRUCT3D_NODE_IN_DIM..(i + 1) * PVVEP05_STRUCT3D_NODE_IN_DIM];
            for c in 0..PVVEP05_NUM_CLOSURE_3D_CHANNELS {
                let raw = nan_to_num(f16_bits_to_f32(cl_f16[i * 5 + c]), 0.0, 1.5, 0.0);
                let hi = if c < 2 { 1.5_f32 } else { 1.0_f32 };
                row[S3D_OFF_CLOSURE_SS + c] = raw.clamp(0.0, hi);
            }
            let ss_raw = ss_u8[i];
            let ss_cls = usize::from((ss_raw & 0x7F).min(PVVEP05_INDEL_SS_CLASS_MAX));
            row[S3D_OFF_CLOSURE_SS + PVVEP05_NUM_CLOSURE_3D_CHANNELS + ss_cls] = 1.0_f32;
            if (ss_raw & PVVEP05_INDEL_SS_CA_BRIDGE_VALID_BIT) != 0 {
                row[S3D_OFF_CLOSURE_SS + PVVEP05_NUM_CLOSURE_3D_CHANNELS + S3D_SS_CLASS_DIM] =
                    1.0_f32;
            }
        }
    }
}

/// Writes the exact pinned `[67..71)` sequence-free GNM spectral dynamics block onto query nodes
/// (`INV-V50-FORMAT-1`, `INV-V50-WTFREE-2`). Partner nodes, unmodeled residues, `<16` fragments,
/// and abstaining components (`gnm[i, 1] <= 0.0`) remain strictly `[0.0; 4]`.
fn write_s3d_gnm_features(l_q: usize, ex: &Pvvep05Struct3dExtra<'_>, scratch: &mut Pvvep05Scratch) {
    let Some(gnm) = ex.gnm_dynamics_f16 else {
        return;
    };
    for i in 0..l_q {
        if !scratch.q_cmask[i] {
            continue;
        }
        let base = i * NUM_GNM_DYNAMICS_CHANNELS;
        let g0 = f16_bits_to_f32(gnm[base]);
        let g1 = f16_bits_to_f32(gnm[base + 1]);
        let g2 = f16_bits_to_f32(gnm[base + 2]);
        let site_has_gnm = g0.is_finite() && g1.is_finite() && g2.is_finite() && g1 > 0.0_f32;
        if !site_has_gnm {
            continue;
        }
        let row = &mut scratch.node_in
            [i * PVVEP05_STRUCT3D_NODE_IN_DIM..(i + 1) * PVVEP05_STRUCT3D_NODE_IN_DIM];
        row[S3D_OFF_GNM] = g0.clamp(0.0_f32, 10.0_f32);
        row[S3D_OFF_GNM + 1] = g1.max(0.0_f32).ln_1p().clamp(0.0_f32, 10.0_f32);
        row[S3D_OFF_GNM + 2] = g2.clamp(0.0_f32, 10.0_f32);
        row[S3D_OFF_GNM + 3] = 1.0_f32;
    }
}

fn write_s3d_base_node_features(
    input: &Pvvep05ProteinInput<'_>,
    p_len: usize,
    total_nodes: usize,
    scratch: &mut Pvvep05Scratch,
) -> bool {
    let l_q = input.seq_len;
    scratch.node_in.clear();
    scratch
        .node_in
        .resize(total_nodes * PVVEP05_STRUCT3D_NODE_IN_DIM, 0.0_f32);

    let any_q_3d = scratch.q_cmask.iter().any(|&m| m);
    if any_q_3d && let Some(s3d) = input.struct_3d {
        let mod_idx = s3d.modality.index().min(2);
        let exp_res = if s3d.modality == PvvepStructureModality::Experimental
            && s3d.resolution_hundredths > 0
        {
            (f32::from(s3d.resolution_hundredths) / 400.0_f32).min(1.0_f32)
        } else {
            0.0_f32
        };
        for i in 0..l_q {
            if !scratch.q_cmask[i] {
                continue;
            }
            let row = &mut scratch.node_in
                [i * PVVEP05_STRUCT3D_NODE_IN_DIM..(i + 1) * PVVEP05_STRUCT3D_NODE_IN_DIM];
            let (dssp_code, s3di_code) = if let Some(packed) = s3d.dssp_3di_u8 {
                let (d, s) = unpack_dssp_3di_u8(packed[i]);
                (usize::from(d), usize::from(s.min(STATE3DI_UNMODELED_CODE)))
            } else {
                (0usize, usize::from(STATE3DI_UNMODELED_CODE))
            };
            row[dssp_code] = 1.0_f32;
            row[4 + s3di_code] = 1.0_f32;
            if let Some(hse) = s3d.hse_up_down {
                row[26] = nan_to_num(hse[i * 2], 0.0, 1.0, 0.0).clamp(0.0, 1.0);
                row[27] = nan_to_num(hse[i * 2 + 1], 0.0, 1.0, 0.0).clamp(0.0, 1.0);
            }
            if s3d.modality == PvvepStructureModality::AlphaFold
                && let Some(plddt) = s3d.plddt
            {
                let p = nan_to_num(plddt[i], 0.0, 100.0, 0.0);
                row[28] = (p / 100.0_f32).clamp(0.0, 1.0);
                row[29] = 1.0_f32;
            }
            row[30 + mod_idx] = 1.0_f32;
            row[33] = exp_res;
            row[S3D_OFF_COORD_MASK] = 1.0_f32;
        }
    }

    let denom = (input.orig_len.saturating_sub(1).max(1)) as f32;
    #[expect(
        clippy::cast_possible_truncation,
        reason = "log1p(orig_len)/8 is strictly in [0, 3] and fits in f32"
    )]
    let log_len_feat = ((input.orig_len as f64).ln_1p() / 8.0) as f32;
    for i in 0..l_q {
        let row = &mut scratch.node_in
            [i * PVVEP05_STRUCT3D_NODE_IN_DIM..(i + 1) * PVVEP05_STRUCT3D_NODE_IN_DIM];
        let pos_orig = (input.crop_start + i) as f32;
        let dist_c = denom - pos_orig;
        row[S3D_OFF_POS] = (-pos_orig / 10.0_f32).exp();
        row[S3D_OFF_POS + 1] = (-pos_orig / 40.0_f32).exp();
        row[S3D_OFF_POS + 2] = (-dist_c / 10.0_f32).exp();
        row[S3D_OFF_POS + 3] = (-dist_c / 40.0_f32).exp();
        row[S3D_OFF_POS + 4] = pos_orig / denom;
        row[S3D_OFF_POS + 5] = log_len_feat;
    }

    if any_q_3d && let Some(ex) = input.struct_3d_extra.as_ref() {
        write_s3d_cofactor_and_closure_features(l_q, ex, scratch);
        write_s3d_gnm_features(l_q, ex, scratch);
    }

    for p in 0..p_len {
        if scratch.p_cmask[p] {
            let node = l_q + p;
            let row = &mut scratch.node_in
                [node * PVVEP05_STRUCT3D_NODE_IN_DIM..(node + 1) * PVVEP05_STRUCT3D_NODE_IN_DIM];
            row[S3D_OFF_COORD_MASK] = 1.0_f32;
            row[S3D_OFF_IS_PARTNER] = 1.0_f32;
        }
    }
    any_q_3d
}

fn prepare_s3d_inputs(
    input: &Pvvep05ProteinInput<'_>,
    cfg: Pvvep05Struct3dConfig,
    scratch: &mut Pvvep05Scratch,
) -> (usize, usize, DualGraphTensors) {
    let l_q = input.seq_len;
    let (p_len, total_nodes) = collect_s3d_coords_and_torsion_mask(input, cfg, scratch);
    let any_q_3d = write_s3d_base_node_features(input, p_len, total_nodes, scratch);

    compute_s3d_torsions_and_frames(
        total_nodes,
        &scratch.all_coords,
        &scratch.all_cmask,
        &scratch.torsion_pair_contig,
        &mut scratch.atoms5,
        &mut scratch.frames,
        &mut scratch.node_in,
    );

    let graph_cfg = DualGraphConfig::for_k(cfg.k_neighbors, cfg.num_rbf, cfg.max_rel_pos);
    let ca_opt = any_q_3d.then_some(scratch.q_ca.as_slice());
    let q_graph = build_dual_graph(
        l_q,
        input.crop_start,
        PvvepModalityRegime::Struct3dOnly,
        ca_opt,
        &scratch.q_cmask,
        None,
        graph_cfg,
    );

    let k_q = cfg.k_neighbors;
    let k_p = cfg.partner_k_neighbors;
    let active_k = if p_len > 0 { k_q + k_p } else { k_q };
    if active_k == k_q {
        scratch.s3d_nbr_idx.clear();
        scratch.s3d_nbr_idx.extend_from_slice(&q_graph.nbr_idx);
        scratch.s3d_edge_mask.clear();
        scratch.s3d_edge_mask.extend_from_slice(&q_graph.edge_mask);
        scratch.s3d_has_3d_edge.clear();
        scratch
            .s3d_has_3d_edge
            .extend_from_slice(&q_graph.has_3d_edge);
        scratch.s3d_rev_edge_slot.clear();
        scratch
            .s3d_rev_edge_slot
            .extend_from_slice(&q_graph.rev_edge_slot);
        scratch.s3d_same_chain.clear();
        scratch.s3d_same_chain.extend_from_slice(&q_graph.edge_mask);
    } else {
        let total_edges = l_q * active_k;
        scratch.s3d_nbr_idx.clear();
        scratch.s3d_nbr_idx.resize(total_edges, 0u32);
        scratch.s3d_edge_mask.clear();
        scratch.s3d_edge_mask.resize(total_edges, false);
        scratch.s3d_has_3d_edge.clear();
        scratch.s3d_has_3d_edge.resize(total_edges, false);
        scratch.s3d_rev_edge_slot.clear();
        scratch.s3d_rev_edge_slot.resize(total_edges, -1i16);
        scratch.s3d_same_chain.clear();
        scratch.s3d_same_chain.resize(total_edges, false);

        for q in 0..l_q {
            let dst_off = q * active_k;
            let src_off = q * k_q;
            scratch.s3d_nbr_idx[dst_off..dst_off + k_q]
                .copy_from_slice(&q_graph.nbr_idx[src_off..src_off + k_q]);
            scratch.s3d_edge_mask[dst_off..dst_off + k_q]
                .copy_from_slice(&q_graph.edge_mask[src_off..src_off + k_q]);
            scratch.s3d_has_3d_edge[dst_off..dst_off + k_q]
                .copy_from_slice(&q_graph.has_3d_edge[src_off..src_off + k_q]);
            scratch.s3d_rev_edge_slot[dst_off..dst_off + k_q]
                .copy_from_slice(&q_graph.rev_edge_slot[src_off..src_off + k_q]);
            scratch.s3d_same_chain[dst_off..dst_off + k_q]
                .copy_from_slice(&q_graph.edge_mask[src_off..src_off + k_q]);
        }
        fill_s3d_query_to_partner_knn(l_q, p_len, k_q, k_p, cfg.partner_cutoff_angstrom, scratch);
    }
    (total_nodes, active_k, q_graph)
}

struct TowerOutputBuffers {
    h_i: Vec<[f32; NUM_AA_CHANNELS]>,
    j_ij: Vec<f32>,
    indel_hmm_logits: Vec<[f32; PVVEP05_NUM_INDEL_HMM_CHANNELS]>,
    ins_aa_logits: Vec<[f32; NUM_AA_CHANNELS]>,
    hopfield: Option<HopfieldGlobalMode>,
}

impl TowerOutputBuffers {
    fn new(seq_len: usize, k_q: usize, total_hop_rank: usize) -> Self {
        let hopfield = (total_hop_rank > 0).then(|| HopfieldGlobalMode {
            seq_len,
            rank: total_hop_rank,
            w: vec![0.0_f32; seq_len * NUM_AA_CHANNELS * total_hop_rank],
            gamma_eff: vec![0.0_f32; total_hop_rank],
        });
        Self {
            h_i: vec![[0.0_f32; NUM_AA_CHANNELS]; seq_len],
            j_ij: vec![0.0_f32; seq_len * k_q * 400],
            indel_hmm_logits: vec![[0.0_f32; PVVEP05_NUM_INDEL_HMM_CHANNELS]; seq_len],
            ins_aa_logits: vec![[0.0_f32; NUM_AA_CHANNELS]; seq_len],
            hopfield,
        }
    }
}

fn eval_s3d_dense_reciprocal_j_head(
    member: &Pvvep05Struct3dMemberView<'_>,
    dims: MpnnLayerDims,
    e_row_stride_k: usize,
    out_k: usize,
    accumulate_f64: bool,
    scratch: &mut Pvvep05Scratch,
    j_out_f32: &mut [f32],
) {
    let n_pairs = scratch.recip_pairs.len();
    if n_pairs == 0 {
        return;
    }
    let d = dims.hidden_dim;
    let jh = dims.j_head_hidden;
    let eps = dims.ln_eps;
    let max_rows = RECIP_PAIR_BATCH.min(n_pairs) * 2;
    scratch.j_e_batch.resize(max_rows * d, 0.0_f32);
    scratch.j_mid_batch.resize(max_rows * jh, 0.0_f32);
    scratch.j_raw_batch.resize(max_rows * 400, 0.0_f32);
    let mut sym = [[0.0_f32; 20]; 20];

    let mut p0 = 0usize;
    while p0 < n_pairs {
        let p1 = (p0 + RECIP_PAIR_BATCH).min(n_pairs);
        let bp = p1 - p0;
        let rows = bp * 2;

        for idx in 0..bp {
            let (i_u32, s_u16, j_u32, t_u16) = scratch.recip_pairs[p0 + idx];
            let e_fwd = (i_u32 as usize) * e_row_stride_k + usize::from(s_u16);
            let e_rev = (j_u32 as usize) * e_row_stride_k + usize::from(t_u16);

            layer_norm_into_eps(
                &scratch.e[e_fwd * d..(e_fwd + 1) * d],
                &mut scratch.j_e_batch[(2 * idx) * d..(2 * idx + 1) * d],
                member.out_edge_ln.weight,
                member.out_edge_ln.bias,
                eps,
            );
            layer_norm_into_eps(
                &scratch.e[e_rev * d..(e_rev + 1) * d],
                &mut scratch.j_e_batch[(2 * idx + 1) * d..(2 * idx + 2) * d],
                member.out_edge_ln.weight,
                member.out_edge_ln.bias,
                eps,
            );
        }

        matmul_nt_packed_fused(
            &scratch.j_e_batch[..rows * d],
            member.head_j1.as_packed(),
            member.head_j1.bias,
            &mut scratch.j_mid_batch[..rows * jh],
            rows,
            GemmOutputMode::Overwrite,
            GemmEpilogue::GeluExact,
        );
        matmul_nt_packed_fused(
            &scratch.j_mid_batch[..rows * jh],
            member.head_j2.as_packed(),
            member.head_j2.bias,
            &mut scratch.j_raw_batch[..rows * 400],
            rows,
            GemmOutputMode::Overwrite,
            GemmEpilogue::None,
        );

        for idx in 0..bp {
            let (i_u32, s_u16, j_u32, t_u16) = scratch.recip_pairs[p0 + idx];
            let a_raw = &scratch.j_raw_batch[(2 * idx) * 400..(2 * idx + 1) * 400];
            let b_raw = &scratch.j_raw_batch[(2 * idx + 1) * 400..(2 * idx + 2) * 400];
            symmetrize_and_double_center_20x20(a_raw, b_raw, &mut sym);

            let off_fwd = ((i_u32 as usize) * out_k + usize::from(s_u16)) * 400;
            let off_rev = ((j_u32 as usize) * out_k + usize::from(t_u16)) * 400;
            if accumulate_f64 {
                for a in 0..20 {
                    for b in 0..20 {
                        let v = f64::from(sym[a][b]);
                        scratch.j_acc[off_fwd + a * 20 + b] += v;
                        scratch.j_acc[off_rev + b * 20 + a] += v;
                    }
                }
            } else {
                for a in 0..20 {
                    for b in 0..20 {
                        let v = sym[a][b];
                        j_out_f32[off_fwd + a * 20 + b] = v;
                        j_out_f32[off_rev + b * 20 + a] = v;
                    }
                }
            }
        }
        p0 = p1;
    }
}

fn eval_indel_heads(
    l_q: usize,
    d: usize,
    head_indel_hmm: PvvepLinearView<'_>,
    head_ins_aa: PvvepLinearView<'_>,
    accumulate_f64: bool,
    scratch: &mut Pvvep05Scratch,
    out: &mut TowerOutputBuffers,
) {
    scratch
        .indel_hmm_buf
        .resize(l_q * PVVEP05_NUM_INDEL_HMM_CHANNELS, 0.0_f32);
    matmul_nt_packed_fused(
        &scratch.h[..l_q * d],
        head_indel_hmm.as_packed(),
        head_indel_hmm.bias,
        &mut scratch.indel_hmm_buf[..l_q * PVVEP05_NUM_INDEL_HMM_CHANNELS],
        l_q,
        GemmOutputMode::Overwrite,
        GemmEpilogue::None,
    );
    for (q, dst_row) in out.indel_hmm_logits.iter_mut().enumerate().take(l_q) {
        let base = q * PVVEP05_NUM_INDEL_HMM_CHANNELS;
        let src = &scratch.indel_hmm_buf[base..base + PVVEP05_NUM_INDEL_HMM_CHANNELS];
        if accumulate_f64 {
            for (acc, &sv) in scratch.indel_hmm_acc[base..base + PVVEP05_NUM_INDEL_HMM_CHANNELS]
                .iter_mut()
                .zip(src)
            {
                *acc += f64::from(sv);
            }
        } else {
            dst_row.copy_from_slice(src);
        }
    }

    scratch.ins_aa_buf.resize(l_q * NUM_AA_CHANNELS, 0.0_f32);
    matmul_nt_packed_fused(
        &scratch.h[..l_q * d],
        head_ins_aa.as_packed(),
        head_ins_aa.bias,
        &mut scratch.ins_aa_buf[..l_q * NUM_AA_CHANNELS],
        l_q,
        GemmOutputMode::Overwrite,
        GemmEpilogue::None,
    );
    for (q, dst_row) in out.ins_aa_logits.iter_mut().enumerate().take(l_q) {
        let base = q * NUM_AA_CHANNELS;
        let src = &scratch.ins_aa_buf[base..base + NUM_AA_CHANNELS];
        if accumulate_f64 {
            for (acc, &sv) in scratch.ins_aa_acc[base..base + NUM_AA_CHANNELS]
                .iter_mut()
                .zip(src)
            {
                *acc += f64::from(sv);
            }
        } else {
            dst_row.copy_from_slice(src);
        }
    }
}

fn embed_s3d_member_nodes_and_edges(
    member: &Pvvep05Struct3dMemberView<'_>,
    cfg: Pvvep05Struct3dConfig,
    l_q: usize,
    total_nodes: usize,
    active_k: usize,
    rbf_inv_sigma: f32,
    scratch: &mut Pvvep05Scratch,
) {
    let d = cfg.hidden_dim;
    let eps = cfg.ln_eps;
    let geom_dim = VEP_NUM_PAIR_ATOMS * cfg.num_rbf + VEP_SE3_EDGE_DIM;
    let tail_dim = cfg.edge_in_dim - geom_dim;

    scratch.h.resize(total_nodes * d, 0.0_f32);
    matmul_nt_packed_fused(
        &scratch.node_in[..total_nodes * PVVEP05_STRUCT3D_NODE_IN_DIM],
        member.node_proj.as_packed(),
        member.node_proj.bias,
        &mut scratch.h[..total_nodes * d],
        total_nodes,
        GemmOutputMode::Overwrite,
        GemmEpilogue::None,
    );
    for node in 0..total_nodes {
        layer_norm_in_place_eps(
            &mut scratch.h[node * d..(node + 1) * d],
            member.node_ln.weight,
            member.node_ln.bias,
            eps,
        );
    }
    if total_nodes > l_q {
        let p_floats = (total_nodes - l_q) * d;
        scratch.h_partner_tail.resize(p_floats, 0.0_f32);
        scratch.h_partner_tail[..p_floats].copy_from_slice(&scratch.h[l_q * d..total_nodes * d]);
    }

    scratch.e.resize(l_q * active_k * d, 0.0_f32);
    let mut q0 = 0usize;
    while q0 < l_q {
        let q1 = (q0 + EDGE_TILE_RESIDUES).min(l_q);
        let tile_edges = (q1 - q0) * active_k;
        let (has_3d_tile, stride) =
            compute_s3d_edge_tile(q0..q1, active_k, total_nodes, cfg, rbf_inv_sigma, scratch);
        let packed_w = if has_3d_tile {
            member.edge_proj.as_packed()
        } else {
            member.edge_proj.as_packed_col_block(geom_dim, tail_dim)
        };
        let e_dst = &mut scratch.e[q0 * active_k * d..q1 * active_k * d];
        matmul_nt_packed_fused(
            &scratch.edge_tile[..tile_edges * stride],
            packed_w,
            member.edge_proj.bias,
            e_dst,
            tile_edges,
            GemmOutputMode::Overwrite,
            GemmEpilogue::None,
        );
        for local_e in 0..tile_edges {
            let global_e = q0 * active_k + local_e;
            let row = &mut e_dst[local_e * d..(local_e + 1) * d];
            if scratch.s3d_edge_mask[global_e] {
                layer_norm_in_place_eps(row, member.edge_ln.weight, member.edge_ln.bias, eps);
            } else {
                row.fill(0.0_f32);
            }
        }
        q0 = q1;
    }
}

fn finalize_tower_ensemble(
    seq_len: usize,
    k_q: usize,
    num_members: usize,
    q_graph: DualGraphTensors,
    scratch: &mut Pvvep05Scratch,
    mut out: TowerOutputBuffers,
) -> Pvvep05TowerOutput {
    if num_members > 1 {
        let inv_m = 1.0_f64 / (num_members as f64);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "Averaged finite Potts & HMM parameters cast intentionally from f64 to f32"
        )]
        {
            for q in 0..seq_len {
                for a in 0..NUM_AA_CHANNELS {
                    out.h_i[q][a] = (scratch.h_acc[q * NUM_AA_CHANNELS + a] * inv_m) as f32;
                    out.ins_aa_logits[q][a] =
                        (scratch.ins_aa_acc[q * NUM_AA_CHANNELS + a] * inv_m) as f32;
                }
                for c in 0..PVVEP05_NUM_INDEL_HMM_CHANNELS {
                    out.indel_hmm_logits[q][c] = (scratch.indel_hmm_acc
                        [q * PVVEP05_NUM_INDEL_HMM_CHANNELS + c]
                        * inv_m) as f32;
                }
            }
            for (dst, &acc) in out.j_ij.iter_mut().zip(&scratch.j_acc) {
                *dst = (acc * inv_m) as f32;
            }
        }
    }
    scratch.release_oversized(seq_len);
    Pvvep05TowerOutput {
        seq_len,
        k_neighbors: k_q,
        h_i: out.h_i,
        j_ij: out.j_ij,
        hopfield: out.hopfield,
        indel_hmm_logits: out.indel_hmm_logits,
        ins_aa_logits: out.ins_aa_logits,
        graph: q_graph,
    }
}

fn reset_ensemble_accumulators(l_q: usize, k_q: usize, scratch: &mut Pvvep05Scratch) {
    scratch.h_acc.clear();
    scratch.h_acc.resize(l_q * NUM_AA_CHANNELS, 0.0_f64);
    scratch.j_acc.clear();
    scratch.j_acc.resize(l_q * k_q * 400, 0.0_f64);
    scratch.indel_hmm_acc.clear();
    scratch
        .indel_hmm_acc
        .resize(l_q * PVVEP05_NUM_INDEL_HMM_CHANNELS, 0.0_f64);
    scratch.ins_aa_acc.clear();
    scratch.ins_aa_acc.resize(l_q * NUM_AA_CHANNELS, 0.0_f64);
}

fn eval_s3d_site_fields(
    member: &Pvvep05Struct3dMemberView<'_>,
    cfg: Pvvep05Struct3dConfig,
    l_q: usize,
    accumulate_f64: bool,
    scratch: &mut Pvvep05Scratch,
    h_i: &mut [[f32; NUM_AA_CHANNELS]],
) {
    let d = cfg.hidden_dim;
    let inv_20 = 1.0_f32 / 20.0_f32;
    for q in 0..l_q {
        layer_norm_in_place_eps(
            &mut scratch.h[q * d..(q + 1) * d],
            member.out_node_ln.weight,
            member.out_node_ln.bias,
            cfg.ln_eps,
        );
    }
    scratch.h_raw_buf.resize(l_q * NUM_AA_CHANNELS, 0.0_f32);
    matmul_nt_packed_fused(
        &scratch.h[..l_q * d],
        member.head_h.as_packed(),
        member.head_h.bias,
        &mut scratch.h_raw_buf[..l_q * NUM_AA_CHANNELS],
        l_q,
        GemmOutputMode::Overwrite,
        GemmEpilogue::None,
    );
    for (q, dst_row) in h_i.iter_mut().enumerate().take(l_q) {
        let src = &scratch.h_raw_buf[q * NUM_AA_CHANNELS..(q + 1) * NUM_AA_CHANNELS];
        let mean: f32 = src.iter().sum::<f32>() * inv_20;
        if accumulate_f64 {
            let acc_off = q * NUM_AA_CHANNELS;
            for a in 0..NUM_AA_CHANNELS {
                scratch.h_acc[acc_off + a] += f64::from(src[a] - mean);
            }
        } else {
            for (dst, &sv) in dst_row.iter_mut().zip(src) {
                *dst = sv - mean;
            }
        }
    }
}

fn run_s3d_members_over_prepared(
    weights: &Pvvep05WeightsView<'_>,
    cfg: Pvvep05Struct3dConfig,
    l_q: usize,
    total_nodes: usize,
    active_k: usize,
    q_graph: DualGraphTensors,
    scratch: &mut Pvvep05Scratch,
) -> Result<Pvvep05TowerOutput, PvvepError> {
    let k_q = cfg.k_neighbors;
    let rbf_inv_sigma = prepare_rbf_grid(
        cfg.num_rbf,
        cfg.rbf_d_min,
        cfg.rbf_d_max,
        &mut scratch.rbf_neg_mu_inv_sigma,
    );
    collect_canonical_reciprocal_pairs(&q_graph, &mut scratch.recip_pairs);

    let num_members = cfg.num_members;
    let accumulate_f64 = num_members > 1;
    let mut out = TowerOutputBuffers::new(l_q, k_q, 0);
    if accumulate_f64 {
        reset_ensemble_accumulators(l_q, k_q, scratch);
    }

    let dims = MpnnLayerDims {
        hidden_dim: cfg.hidden_dim,
        msg_dim: cfg.msg_dim,
        ffn_dim: cfg.ffn_dim,
        j_head_hidden: cfg.j_head_hidden,
        global_ctx_bottleneck: cfg.global_ctx_bottleneck,
        ln_eps: cfg.ln_eps,
    };

    for m_idx in 0..num_members {
        let Some(member) = weights.struct3d_member(m_idx) else {
            return Err(PvvepError::InvalidDimensions("missing s3d member view"));
        };
        embed_s3d_member_nodes_and_edges(
            member,
            cfg,
            l_q,
            total_nodes,
            active_k,
            rbf_inv_sigma,
            scratch,
        );

        let nbr_idx = core::mem::take(&mut scratch.s3d_nbr_idx);
        let edge_mask = core::mem::take(&mut scratch.s3d_edge_mask);
        let g_slice = MpnnGraphSlice {
            l_q,
            n_tot: total_nodes,
            k_tot: active_k,
            nbr_idx: &nbr_idx,
            edge_mask: &edge_mask,
        };
        run_mpnn_layers(&member.layers, dims, g_slice, false, scratch);
        scratch.s3d_nbr_idx = nbr_idx;
        scratch.s3d_edge_mask = edge_mask;

        eval_s3d_site_fields(member, cfg, l_q, accumulate_f64, scratch, &mut out.h_i);
        eval_indel_heads(
            l_q,
            cfg.hidden_dim,
            member.head_indel_hmm,
            member.head_ins_aa,
            accumulate_f64,
            scratch,
            &mut out,
        );
        eval_s3d_dense_reciprocal_j_head(
            member,
            dims,
            active_k,
            k_q,
            accumulate_f64,
            scratch,
            &mut out.j_ij,
        );
    }

    Ok(finalize_tower_ensemble(
        l_q,
        k_q,
        num_members,
        q_graph,
        scratch,
        out,
    ))
}

/// Runs deterministic `PVVEP05` frozen `Struct3dTowerV3` multi-member inference.
pub fn run_pvvep05_struct3d_forward(
    weights: &Pvvep05WeightsView<'_>,
    input: &Pvvep05ProteinInput<'_>,
    scratch: &mut Pvvep05Scratch,
) -> Result<Pvvep05TowerOutput, PvvepError> {
    let Some(cfg) = weights.config().struct3d else {
        return Err(PvvepError::TowerNotPresent("Struct3dTowerV3"));
    };
    validate_s3d_inputs(input)?;
    let (total_nodes, active_k, q_graph) = prepare_s3d_inputs(input, cfg, scratch);
    run_s3d_members_over_prepared(
        weights,
        cfg,
        input.seq_len,
        total_nodes,
        active_k,
        q_graph,
        scratch,
    )
}

fn validate_precomputed_s3d_input(
    pre: &PrecomputedStruct3dInput<'_>,
    k_tot: usize,
) -> Result<(), PvvepError> {
    if pre.query_len == 0 {
        return Err(PvvepError::EmptySequence);
    }
    if pre.query_len > MAX_VEP_SEQ_LEN {
        return Err(PvvepError::SequenceTooLong {
            len: pre.query_len,
            max: MAX_VEP_SEQ_LEN,
        });
    }
    if pre.total_nodes < pre.query_len {
        return Err(PvvepError::InvalidDimensions("total_nodes < query_len"));
    }
    check_slice_len(
        "base_node_feat",
        pre.base_node_feat.len(),
        pre.total_nodes * PVVEP05_STRUCT3D_BASE_NODE_DIM,
    )?;
    check_slice_len(
        "coord_n_ca_c_o",
        pre.coord_n_ca_c_o.len(),
        pre.total_nodes * 12,
    )?;
    check_slice_len("coord_mask", pre.coord_mask.len(), pre.total_nodes)?;
    check_slice_len(
        "torsion_pair_contig",
        pre.torsion_pair_contig.len(),
        pre.total_nodes.saturating_sub(1),
    )?;
    let exp_edges = pre.query_len * k_tot;
    check_slice_len("nbr_idx", pre.nbr_idx.len(), exp_edges)?;
    check_slice_len("edge_mask", pre.edge_mask.len(), exp_edges)?;
    check_slice_len("has_3d_edge", pre.has_3d_edge.len(), exp_edges)?;
    check_slice_len("rev_edge_slot", pre.rev_edge_slot.len(), exp_edges)?;
    check_slice_len("same_chain", pre.same_chain.len(), exp_edges)?;
    Ok(())
}

/// Direct tensor-level frozen `Struct3dTowerV3` forward pass for exact golden parity verification.
pub fn run_pvvep05_struct3d_from_precomputed(
    weights: &Pvvep05WeightsView<'_>,
    pre: &PrecomputedStruct3dInput<'_>,
    scratch: &mut Pvvep05Scratch,
) -> Result<Pvvep05TowerOutput, PvvepError> {
    let Some(cfg) = weights.config().struct3d else {
        return Err(PvvepError::TowerNotPresent("Struct3dTowerV3"));
    };
    let k_q = cfg.k_neighbors;
    let k_tot = cfg.total_k_neighbors();
    validate_precomputed_s3d_input(pre, k_tot)?;

    scratch.node_in.clear();
    scratch
        .node_in
        .resize(pre.total_nodes * PVVEP05_STRUCT3D_NODE_IN_DIM, 0.0_f32);
    for n in 0..pre.total_nodes {
        let src = &pre.base_node_feat
            [n * PVVEP05_STRUCT3D_BASE_NODE_DIM..(n + 1) * PVVEP05_STRUCT3D_BASE_NODE_DIM];
        let dst = &mut scratch.node_in[n * PVVEP05_STRUCT3D_NODE_IN_DIM
            ..n * PVVEP05_STRUCT3D_NODE_IN_DIM + PVVEP05_STRUCT3D_BASE_NODE_DIM];
        dst.copy_from_slice(src);
    }
    compute_s3d_torsions_and_frames(
        pre.total_nodes,
        pre.coord_n_ca_c_o,
        pre.coord_mask,
        pre.torsion_pair_contig,
        &mut scratch.atoms5,
        &mut scratch.frames,
        &mut scratch.node_in,
    );

    let has_partner_edges = pre.total_nodes > pre.query_len
        || (k_tot > k_q
            && (0..pre.query_len).any(|q| {
                pre.edge_mask[q * k_tot + k_q..q * k_tot + k_tot]
                    .iter()
                    .any(|&m| m)
            }));
    let active_k = if has_partner_edges { k_tot } else { k_q };
    scratch.s3d_nbr_idx.clear();
    scratch.s3d_edge_mask.clear();
    scratch.s3d_has_3d_edge.clear();
    scratch.s3d_rev_edge_slot.clear();
    scratch.s3d_same_chain.clear();
    for q in 0..pre.query_len {
        let row_off = q * k_tot;
        scratch
            .s3d_nbr_idx
            .extend_from_slice(&pre.nbr_idx[row_off..row_off + active_k]);
        scratch
            .s3d_edge_mask
            .extend_from_slice(&pre.edge_mask[row_off..row_off + active_k]);
        scratch
            .s3d_has_3d_edge
            .extend_from_slice(&pre.has_3d_edge[row_off..row_off + active_k]);
        scratch
            .s3d_rev_edge_slot
            .extend_from_slice(&pre.rev_edge_slot[row_off..row_off + active_k]);
        scratch
            .s3d_same_chain
            .extend_from_slice(&pre.same_chain[row_off..row_off + active_k]);
    }

    let mut q_nbr = vec![0u32; pre.query_len * k_q];
    let mut q_mask = vec![false; pre.query_len * k_q];
    let mut q_h3d = vec![false; pre.query_len * k_q];
    let mut q_rev = vec![-1i16; pre.query_len * k_q];
    for q in 0..pre.query_len {
        for s in 0..k_q {
            let e_tot = q * k_tot + s;
            let e_q = q * k_q + s;
            let n_val = pre.nbr_idx[e_tot] as usize;
            if pre.edge_mask[e_tot] && pre.same_chain[e_tot] && n_val < pre.query_len {
                q_nbr[e_q] = pre.nbr_idx[e_tot];
                q_mask[e_q] = true;
                q_h3d[e_q] = pre.has_3d_edge[e_tot];
                let r = pre.rev_edge_slot[e_tot];
                if r >= 0 && usize::try_from(r).is_ok_and(|ru| ru < k_q) {
                    q_rev[e_q] = r;
                }
            }
        }
    }
    let q_graph = DualGraphTensors {
        seq_len: pre.query_len,
        k_neighbors: k_q,
        nbr_idx: q_nbr,
        edge_mask: q_mask,
        has_3d_edge: q_h3d,
        rev_edge_slot: q_rev,
        apc_mi_val: vec![0.0_f32; pre.query_len * k_q],
    };

    run_s3d_members_over_prepared(
        weights,
        cfg,
        pre.query_len,
        pre.total_nodes,
        active_k,
        q_graph,
        scratch,
    )
}

// ---------------------------------------------------------------------------
// `EvoTowerV4` Graph, 238-dim Features, 71-dim Edges, Skips, Hopfield & Arm B
// ---------------------------------------------------------------------------

fn extract_apc_row_map(
    csr: Option<PvvepApcMiCsr<'_>>,
    local_i: usize,
    crop_start: usize,
    seq_len: usize,
) -> HashMap<usize, f32> {
    let mut out = HashMap::new();
    let Some(c) = csr else {
        return out;
    };
    let eff_crop = if c.is_window_local { 0 } else { crop_start };
    let orig_i = eff_crop + local_i;
    let crop_end = eff_crop + seq_len;
    if orig_i + 1 >= c.row_offsets.len() {
        return out;
    }
    let s0 = c.row_offsets[orig_i].saturating_sub(c.base_offset) as usize;
    let s1 = c.row_offsets[orig_i + 1].saturating_sub(c.base_offset) as usize;
    if s1 <= s0 || s1 > c.edge_dst.len() || s1 > c.edge_val.len() {
        return out;
    }
    for idx in s0..s1 {
        let d_orig = usize::from(c.edge_dst[idx]);
        let v = c.edge_val[idx];
        if d_orig >= eff_crop && d_orig < crop_end {
            let d_loc = d_orig - eff_crop;
            if d_loc != local_i && v.is_finite() && v > 0.0_f32 {
                out.insert(d_loc, v);
            }
        }
    }
    out
}

fn extract_gdca_row_map(
    csr: Option<Pvvep05GaussDcaCsr<'_>>,
    local_i: usize,
    crop_start: usize,
    seq_len: usize,
) -> HashMap<usize, f32> {
    let mut out = HashMap::new();
    let Some(c) = csr else {
        return out;
    };
    let eff_crop = if c.is_window_local { 0 } else { crop_start };
    let orig_i = eff_crop + local_i;
    let crop_end = eff_crop + seq_len;
    if orig_i + 1 >= c.row_offsets.len() {
        return out;
    }
    let s0 = c.row_offsets[orig_i].saturating_sub(c.base_offset) as usize;
    let s1 = c.row_offsets[orig_i + 1].saturating_sub(c.base_offset) as usize;
    if s1 <= s0 || s1 > c.edge_dst.len() || s1 > c.edge_frob_f16.len() {
        return out;
    }
    for idx in s0..s1 {
        let d_orig = usize::from(c.edge_dst[idx]);
        let v = f16_bits_to_f32(c.edge_frob_f16[idx]);
        if d_orig >= eff_crop && d_orig < crop_end {
            let d_loc = d_orig - eff_crop;
            if d_loc != local_i && v.is_finite() && v > 0.0_f32 {
                out.insert(d_loc, v);
            }
        }
    }
    out
}

fn append_top_coev_neighbors(
    chosen: &mut Vec<usize>,
    map: &HashMap<usize, f32>,
    k_neighbors: usize,
) {
    let rem = k_neighbors.saturating_sub(chosen.len());
    if rem == 0 || map.is_empty() {
        return;
    }
    let mut cands: Vec<(f32, usize)> = map
        .iter()
        .filter(|&(&j, _)| !chosen.contains(&j))
        .map(|(&j, &v)| (v, j))
        .collect();
    cands.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    for (_, j) in cands.into_iter().take(rem) {
        chosen.push(j);
    }
}

/// Builds `EvoTowerV4` graph `G_evo_msa` (`12` local + `20` `GaussDCA`-preferred w/ `APC-MI`
/// fallback), matching `model_v2.py::build_evo_v4_graph_numpy` bit-for-bit, and returns per-site
/// `gdca_summary: Vec<[f32; 3]>`.
fn build_evo_v4_graph(
    seq_len: usize,
    crop_start: usize,
    k_neighbors: usize,
    apc_csr: Option<PvvepApcMiCsr<'_>>,
    gdca_csr: Option<Pvvep05GaussDcaCsr<'_>>,
    gdca_active: bool,
    scratch: &mut Pvvep05Scratch,
) -> (DualGraphTensors, Vec<[f32; 3]>) {
    let mut nbr_idx = vec![0u32; seq_len * k_neighbors];
    let mut edge_mask = vec![false; seq_len * k_neighbors];
    let has_3d_edge = vec![false; seq_len * k_neighbors];
    let mut rev_edge_slot = vec![-1i16; seq_len * k_neighbors];
    let mut apc_mi_val = vec![0.0_f32; seq_len * k_neighbors];
    let mut gdca_summary = vec![[0.0_f32; 3]; seq_len];

    scratch.evo_gauss_dca_frob.clear();
    scratch
        .evo_gauss_dca_frob
        .resize(seq_len * k_neighbors, 0.0_f32);
    scratch.evo_is_local_seq.clear();
    scratch
        .evo_is_local_seq
        .resize(seq_len * k_neighbors, false);

    let local_radius = (VEP_MSA_LOCAL_NEIGHBORS / 2).max(1);
    let mut row_slot_maps: Vec<HashMap<usize, usize>> = Vec::with_capacity(seq_len);
    let mut chosen: Vec<usize> = Vec::with_capacity(k_neighbors);

    for (i, summary_slot) in gdca_summary.iter_mut().enumerate().take(seq_len) {
        let apc_map = extract_apc_row_map(apc_csr, i, crop_start, seq_len);
        let gdca_map = if gdca_active {
            extract_gdca_row_map(gdca_csr, i, crop_start, seq_len)
        } else {
            HashMap::new()
        };

        if gdca_active {
            summary_slot[0] = 1.0_f32;
            if !gdca_map.is_empty() {
                let mut vals: Vec<f32> = gdca_map.values().copied().collect();
                vals.sort_by(|a, b| b.total_cmp(a));
                summary_slot[1] = vals[0].min(20.0_f32);
                let top_n = vals.len().min(5);
                let mean_top5: f32 = vals[..top_n].iter().sum::<f32>() / (top_n as f32);
                summary_slot[2] = mean_top5.min(20.0_f32);
            }
        }

        chosen.clear();
        for dist in 1..=local_radius {
            if let Some(left) = i.checked_sub(dist)
                && chosen.len() < k_neighbors
            {
                chosen.push(left);
            }
            let right = i + dist;
            if right < seq_len && chosen.len() < k_neighbors {
                chosen.push(right);
            }
        }
        append_top_coev_neighbors(&mut chosen, &gdca_map, k_neighbors);
        append_top_coev_neighbors(&mut chosen, &apc_map, k_neighbors);

        let mut sm = HashMap::with_capacity(chosen.len());
        for (k_slot, &j) in chosen.iter().enumerate() {
            let e = i * k_neighbors + k_slot;
            #[expect(
                clippy::cast_possible_truncation,
                reason = "j < seq_len <= 2048 fits losslessly in u32"
            )]
            {
                nbr_idx[e] = j as u32;
            }
            edge_mask[e] = true;
            apc_mi_val[e] = apc_map.get(&j).copied().unwrap_or(0.0_f32);
            scratch.evo_gauss_dca_frob[e] = gdca_map.get(&j).copied().unwrap_or(0.0_f32);
            scratch.evo_is_local_seq[e] = i.abs_diff(j) <= local_radius;
            sm.insert(j, k_slot);
        }
        row_slot_maps.push(sm);
    }

    for i in 0..seq_len {
        for k_slot in 0..k_neighbors {
            let e = i * k_neighbors + k_slot;
            if !edge_mask[e] {
                break;
            }
            let j = nbr_idx[e] as usize;
            if let Some(&rev) = row_slot_maps[j].get(&i)
                && let Ok(rev_i16) = i16::try_from(rev)
            {
                rev_edge_slot[e] = rev_i16;
            }
        }
    }

    let graph = DualGraphTensors {
        seq_len,
        k_neighbors,
        nbr_idx,
        edge_mask,
        has_3d_edge,
        rev_edge_slot,
        apc_mi_val,
    };
    (graph, gdca_summary)
}

fn write_evo_v4_msa_site_row(
    row: &mut [f32],
    i: usize,
    msa: &Pvvep05EvoMsaInput<'_>,
    shell_log_scaled: &[f32; NUM_PHYLO_SHELLS_V4],
    tier_log1p_scaled: f32,
    wt_aa_i: u8,
    boltz_wt_gamma0: f32,
) {
    let inv_255 = 1.0_f32 / 255.0_f32;
    let mut shell_probs = [[0.0_f32; NUM_AA_CHANNELS]; NUM_PHYLO_SHELLS_V4];
    let mut shell_pres = [false; NUM_PHYLO_SHELLS_V4];

    for sh in 0..NUM_PHYLO_SHELLS_V4 {
        if let Some(prof) = msa.shell_profiles_u8[sh] {
            let src = &prof[i * NUM_AA_CHANNELS..(i + 1) * NUM_AA_CHANNELS];
            let sum_u32: u32 = src.iter().map(|&b| u32::from(b)).sum();
            if sum_u32 > 0 {
                shell_pres[sh] = true;
                row[EVO_V4_OFF_SHELL_PRESENT + sh] = 1.0_f32;
                let dst_off = EVO_V4_OFF_SHELLS + sh * NUM_AA_CHANNELS;
                for a in 0..NUM_AA_CHANNELS {
                    let p = (f32::from(src[a]) * inv_255).max(0.0_f32);
                    shell_probs[sh][a] = p;
                    row[dst_off + a] = p.sqrt();
                }
            }
        }
        row[EVO_V4_OFF_SHELL_NEFF + sh] = shell_log_scaled[sh];
    }

    row[EVO_V4_OFF_TIER_NEFF] = tier_log1p_scaled;
    let mut t_jet_local = 0.0_f32;
    if let Some(sc) = msa.tier_scalars {
        let base = i * NUM_TIER_SCALAR_CHANNELS;
        for c in 0..NUM_TIER_SCALAR_CHANNELS {
            let v = nan_to_num(sc[base + c], 0.0, 5.0, 0.0).clamp(-5.0_f32, 5.0_f32);
            row[EVO_V4_OFF_TIER_SCALARS + c] = v;
        }
        t_jet_local = row[EVO_V4_OFF_TIER_SCALARS].clamp(0.0_f32, 1.0_f32);
    }
    row[EVO_V4_OFF_HAS_MSA_COL] = 1.0_f32;

    let (jsd4, dh4) = compute_evo_v4_cross_shell_jsd_dh_site(&shell_probs, &shell_pres);
    row[EVO_V4_OFF_CROSS_JSD..EVO_V4_OFF_CROSS_JSD + 4].copy_from_slice(&jsd4);
    row[EVO_V4_OFF_CROSS_DH..EVO_V4_OFF_CROSS_DH + 4].copy_from_slice(&dh4);

    if let Some(tkf) = msa.tkf91_indel_f16 {
        let base = i * NUM_TKF91_INDEL_CHANNELS;
        for c in 0..NUM_TKF91_INDEL_CHANNELS {
            let v = f16_bits_to_f32(tkf[base + c]);
            row[EVO_V4_OFF_TKF91 + c] = if v.is_finite() {
                v.clamp(-PVVEP05_EVO_TKF91_CLAMP_ABS, PVVEP05_EVO_TKF91_CLAMP_ABS)
            } else {
                0.0_f32
            };
        }
    }

    if let Some(jump) = msa.evo_clade_jump_u8 {
        let src = &jump[i * NUM_AA_CHANNELS..(i + 1) * NUM_AA_CHANNELS];
        for a in 0..NUM_AA_CHANNELS {
            row[EVO_V4_OFF_CLADE_JUMP + a] = f32::from(src[a]) * inv_255;
        }
    }
    if let Some(depth) = msa.evo_clade_depth_u8 {
        let src = &depth[i * NUM_AA_CHANNELS..(i + 1) * NUM_AA_CHANNELS];
        for a in 0..NUM_AA_CHANNELS {
            row[EVO_V4_OFF_CLADE_DEPTH + a] = f32::from(src[a]) * inv_255;
        }
    }

    for (src_opt, off, beta_opt) in [
        (msa.boltz_loo_b4_f16, EVO_V4_OFF_BOLTZ_B4, Some(4.0_f64)),
        (msa.boltz_loo_b16_f16, EVO_V4_OFF_BOLTZ_B16, Some(16.0_f64)),
        (msa.e_ind_wtfree_f16, EVO_V4_OFF_E_IND, None),
    ] {
        if let Some(src_all) = src_opt {
            let src = &src_all[i * NUM_AA_CHANNELS..(i + 1) * NUM_AA_CHANNELS];
            let mut vals = [0.0_f32; NUM_AA_CHANNELS];
            for a in 0..NUM_AA_CHANNELS {
                let raw = f16_bits_to_f32(src[a]);
                vals[a] = if raw.is_finite() { raw } else { 0.0_f32 };
            }
            if let Some(beta) = beta_opt
                && boltz_wt_gamma0 > 0.0_f32
            {
                apply_boltz_wt_gamma0_site(&mut vals, wt_aa_i, t_jet_local, beta, boltz_wt_gamma0);
            }
            for a in 0..NUM_AA_CHANNELS {
                row[off + a] =
                    vals[a].clamp(-PVVEP05_EVO_BOLTZ_CLAMP_ABS, PVVEP05_EVO_BOLTZ_CLAMP_ABS);
            }
        }
    }
}

fn match_evo_v4_gauss_dca_pairs(
    input: &Pvvep05ProteinInput<'_>,
    msa: &Pvvep05EvoMsaInput<'_>,
    k: usize,
    graph: &DualGraphTensors,
    scratch: &mut Pvvep05Scratch,
) {
    let Some(jpairs) = msa.gauss_dca_j_pairs else {
        return;
    };
    if jpairs.is_empty() {
        return;
    }
    let l = input.seq_len;
    let mut canon_slots: HashMap<(usize, usize), (u16, u16)> = HashMap::new();
    for i in 0..l {
        if !msa.has_msa_col[i] {
            continue;
        }
        for ks in 0..k {
            let e = i * k + ks;
            if !graph.edge_mask[e] {
                break;
            }
            let j = graph.nbr_idx[e] as usize;
            let rev = graph.rev_edge_slot[e];
            if rev >= 0
                && i < j
                && msa.has_msa_col[j]
                && let (Ok(kf), Ok(kr)) = (u16::try_from(ks), u16::try_from(rev))
            {
                canon_slots.insert((i, j), (kf, kr));
            }
        }
    }
    let is_win_local = msa.gauss_dca.is_none_or(|g| g.is_window_local);
    let eff_crop = if is_win_local { 0 } else { input.crop_start };
    for rec in jpairs {
        let Some(u_loc) = usize::from(rec.src).checked_sub(eff_crop) else {
            continue;
        };
        let Some(v_loc) = usize::from(rec.dst).checked_sub(eff_crop) else {
            continue;
        };
        if let Some(&(k_fwd, k_rev)) = canon_slots.get(&(u_loc, v_loc))
            && let (Ok(u32_u), Ok(u32_v)) = (u32::try_from(u_loc), u32::try_from(v_loc))
        {
            scratch.evo_gdca_pairs.push(MatchedGaussDcaPair {
                u: u32_u,
                v: u32_v,
                k_fwd,
                k_rev,
                j_block: dequantize_gauss_dca_j_pair_double_centered(rec),
            });
        }
    }
}

fn prepare_evo_v4_inputs(
    input: &Pvvep05ProteinInput<'_>,
    wt_aa_u8: Option<&[u8]>,
    cfg: Pvvep05EvoConfig,
    boltz_wt_gamma0: f32,
    scratch: &mut Pvvep05Scratch,
) -> DualGraphTensors {
    let l = input.seq_len;
    scratch.node_in.clear();
    scratch.node_in.resize(l * PVVEP05_EVO_NODE_IN_DIM, 0.0_f32);
    scratch.evo_gdca_pairs.clear();

    let (apc_csr, gdca_csr, gdca_active) = if let Some(ref msa) = input.evo_msa {
        let neff_clean = nan_to_num(msa.tier_neff, 0.0, 1.0e4, 0.0).max(0.0);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "log1p(neff)/6 clamped to [0, 2] fits cleanly in f32"
        )]
        let tier_log1p_scaled = (f64::from(neff_clean).ln_1p() / 6.0).min(2.0) as f32;
        let shell_log_scaled: [f32; NUM_PHYLO_SHELLS_V4] = core::array::from_fn(|sh| {
            let v = nan_to_num(msa.shell_log1p_neff[sh], 0.0, 12.0, 0.0).max(0.0);
            (v / 6.0_f32).min(2.0_f32)
        });
        for i in 0..l {
            let row = &mut scratch.node_in
                [i * PVVEP05_EVO_NODE_IN_DIM..(i + 1) * PVVEP05_EVO_NODE_IN_DIM];
            row[EVO_V4_OFF_HAS_MSA_PROT] = 1.0_f32;
            if !msa.has_msa_col[i] {
                continue;
            }
            let wt_i = wt_aa_u8.and_then(|w| w.get(i).copied()).unwrap_or(20);
            write_evo_v4_msa_site_row(
                row,
                i,
                msa,
                &shell_log_scaled,
                tier_log1p_scaled,
                wt_i,
                boltz_wt_gamma0,
            );
        }
        let active =
            msa.has_gauss_dca && neff_clean >= MIN_POTTS_EFFECTIVE_NEFF && msa.gauss_dca.is_some();
        (msa.apc_mi, msa.gauss_dca, active)
    } else {
        (None, None, false)
    };

    let (graph, gdca_summary) = build_evo_v4_graph(
        l,
        input.crop_start,
        cfg.k_neighbors,
        apc_csr,
        gdca_csr,
        gdca_active,
        scratch,
    );

    if let Some(ref msa) = input.evo_msa {
        for (i, summary) in gdca_summary.iter().enumerate().take(l) {
            if !msa.has_msa_col[i] {
                continue;
            }
            let row = &mut scratch.node_in
                [i * PVVEP05_EVO_NODE_IN_DIM..(i + 1) * PVVEP05_EVO_NODE_IN_DIM];
            row[EVO_V4_OFF_GAUSS_DCA_SUMMARY..EVO_V4_OFF_GAUSS_DCA_SUMMARY + 3]
                .copy_from_slice(summary);
        }
        if cfg.gauss_dca_skip.is_some() && gdca_active {
            match_evo_v4_gauss_dca_pairs(input, msa, cfg.k_neighbors, &graph, scratch);
        }
    }

    // [232..238) 6 positional channels
    let denom = (input.orig_len.saturating_sub(1).max(1)) as f32;
    #[expect(
        clippy::cast_possible_truncation,
        reason = "log1p(orig_len)/8 is strictly in [0, 3] and fits in f32"
    )]
    let log_len_feat = ((input.orig_len as f64).ln_1p() / 8.0) as f32;
    for i in 0..l {
        let row =
            &mut scratch.node_in[i * PVVEP05_EVO_NODE_IN_DIM..(i + 1) * PVVEP05_EVO_NODE_IN_DIM];
        let pos_orig = (input.crop_start + i) as f32;
        let dist_c = denom - pos_orig;
        row[EVO_V4_OFF_POS] = (-pos_orig / 10.0_f32).exp();
        row[EVO_V4_OFF_POS + 1] = (-pos_orig / 40.0_f32).exp();
        row[EVO_V4_OFF_POS + 2] = (-dist_c / 10.0_f32).exp();
        row[EVO_V4_OFF_POS + 3] = (-dist_c / 40.0_f32).exp();
        row[EVO_V4_OFF_POS + 4] = pos_orig / denom;
        row[EVO_V4_OFF_POS + 5] = log_len_feat;
    }

    graph
}

fn compute_evo_v4_edge_tile(
    q_range: core::ops::Range<usize>,
    graph: &DualGraphTensors,
    max_rel_pos: usize,
    scratch: &mut Pvvep05Scratch,
) -> usize {
    let k = graph.k_neighbors;
    let q0 = q_range.start;
    let q1 = q_range.end;
    let tile_edges = (q1 - q0) * k;
    let n_pos_bins = 2 * max_rel_pos + 1;
    let stride = n_pos_bins + PVVEP05_EVO_EDGE_SCALAR_DIM;
    scratch.edge_tile.clear();
    scratch.edge_tile.resize(tile_edges * stride, 0.0_f32);

    #[expect(
        clippy::cast_possible_wrap,
        reason = "max_rel_pos <= 256 fits losslessly in isize"
    )]
    let max_rel_isize = max_rel_pos as isize;

    for q in q0..q1 {
        #[expect(
            clippy::cast_possible_wrap,
            reason = "q < seq_len <= 2048 fits losslessly in isize"
        )]
        let q_isize = q as isize;
        for s in 0..k {
            let global_e = q * k + s;
            let local_e = (q - q0) * k + s;
            let row = &mut scratch.edge_tile[local_e * stride..(local_e + 1) * stride];
            if !graph.edge_mask[global_e] {
                continue;
            }
            let safe_j = graph.nbr_idx[global_e] as usize;
            #[expect(
                clippy::cast_possible_wrap,
                reason = "safe_j < seq_len <= 2048 fits losslessly in isize"
            )]
            let diff = (safe_j as isize - q_isize).clamp(-max_rel_isize, max_rel_isize);
            #[expect(
                clippy::cast_sign_loss,
                reason = "diff + max_rel_isize is strictly in [0, 2*max_rel_pos]"
            )]
            let bin = (diff + max_rel_isize) as usize;
            row[bin] = 1.0_f32;

            let apc = graph.apc_mi_val[global_e];
            let gdca = scratch.evo_gauss_dca_frob[global_e];
            row[n_pos_bins] = apc;
            row[n_pos_bins + 1] = if apc > 0.0_f32 { 1.0_f32 } else { 0.0_f32 };
            row[n_pos_bins + 2] = gdca;
            row[n_pos_bins + 3] = if gdca > 0.0_f32 { 1.0_f32 } else { 0.0_f32 };
            row[n_pos_bins + 4] = if scratch.evo_is_local_seq[global_e] {
                1.0_f32
            } else {
                0.0_f32
            };
            row[n_pos_bins + 5] = if graph.rev_edge_slot[global_e] >= 0 {
                1.0_f32
            } else {
                0.0_f32
            };
        }
    }

    stride
}

#[inline]
fn compute_v4_active_tier_neff_col(nf: &[f32]) -> f32 {
    if nf[EVO_V4_OFF_HAS_MSA_COL] > 0.5_f32 {
        let raw_log = if nf[EVO_V4_OFF_TIER_NEFF].is_finite() {
            nf[EVO_V4_OFF_TIER_NEFF].clamp(0.0_f32, 2.0_f32)
        } else {
            0.0_f32
        };
        (6.0_f32 * raw_log).exp_m1()
    } else {
        0.0_f32
    }
}

#[inline]
fn compute_v4_active_tier_neff_prot(seq_len: usize, node_in: &[f32]) -> f32 {
    let mut neff_prot = 0.0_f32;
    for q in 0..seq_len {
        let nf = &node_in[q * PVVEP05_EVO_NODE_IN_DIM..(q + 1) * PVVEP05_EVO_NODE_IN_DIM];
        let nc = compute_v4_active_tier_neff_col(nf);
        if nc > neff_prot {
            neff_prot = nc;
        }
    }
    neff_prot
}

/// Populates the 10-dim `EvoTowerV4` skip-gate input buffer `[L * 10]`:
/// `[shell_neff(5), tier_neff(1), t_jet(1), gap_frac(1), mean_jsd(1), mean_dh(1)]`.
fn build_evo_v4_skip_gate_inputs(seq_len: usize, scratch: &mut Pvvep05Scratch) {
    scratch
        .skip_gate_in
        .resize(seq_len * PVVEP05_EVO_SKIP_GATE_IN_DIM, 0.0_f32);
    for q in 0..seq_len {
        let nf = &scratch.node_in[q * PVVEP05_EVO_NODE_IN_DIM..(q + 1) * PVVEP05_EVO_NODE_IN_DIM];
        let mut pair_cnt = 0.0_f32;
        let mut jsd_sum = 0.0_f32;
        let mut dh_sum = 0.0_f32;
        for p in 0..(NUM_PHYLO_SHELLS_V4 - 1) {
            if nf[EVO_V4_OFF_SHELL_PRESENT + p] > 0.5_f32
                && nf[EVO_V4_OFF_SHELL_PRESENT + p + 1] > 0.5_f32
            {
                pair_cnt += 1.0_f32;
                jsd_sum += nf[EVO_V4_OFF_CROSS_JSD + p];
                dh_sum += nf[EVO_V4_OFF_CROSS_DH + p];
            }
        }
        let inv_cnt = pair_cnt.max(1.0_f32).recip();
        let gi = &mut scratch.skip_gate_in
            [q * PVVEP05_EVO_SKIP_GATE_IN_DIM..(q + 1) * PVVEP05_EVO_SKIP_GATE_IN_DIM];
        gi[0..5].copy_from_slice(&nf[EVO_V4_OFF_SHELL_NEFF..EVO_V4_OFF_SHELL_NEFF + 5]);
        gi[5] = nf[EVO_V4_OFF_TIER_NEFF];
        gi[6] = nf[EVO_V4_OFF_TIER_SCALARS];
        gi[7] = nf[EVO_V4_OFF_TIER_SCALARS + 2];
        gi[8] = jsd_sum * inv_cnt;
        gi[9] = dh_sum * inv_cnt;
    }
}

fn eval_v4_skip_gate_mlp(
    seq_len: usize,
    hidden: usize,
    out_dim: usize,
    fc1: PvvepLinearView<'_>,
    fc2: PvvepLinearView<'_>,
    scratch: &mut Pvvep05Scratch,
) {
    scratch.skip_gate_mid.resize(seq_len * hidden, 0.0_f32);
    scratch.skip_gate_out.resize(seq_len * out_dim, 0.0_f32);
    matmul_nt_packed_fused(
        &scratch.skip_gate_in[..seq_len * PVVEP05_EVO_SKIP_GATE_IN_DIM],
        fc1.as_packed(),
        fc1.bias,
        &mut scratch.skip_gate_mid[..seq_len * hidden],
        seq_len,
        GemmOutputMode::Overwrite,
        GemmEpilogue::GeluExact,
    );
    matmul_nt_packed_fused(
        &scratch.skip_gate_mid[..seq_len * hidden],
        fc2.as_packed(),
        fc2.bias,
        &mut scratch.skip_gate_out[..seq_len * out_dim],
        seq_len,
        GemmOutputMode::Overwrite,
        GemmEpilogue::None,
    );
}

fn compute_ctmc_blended_profile(
    nf: &[f32],
    pssm_shell_logits: &[f32],
) -> Option<[f32; NUM_AA_CHANNELS]> {
    let mut sh_pres = [false; NUM_PHYLO_SHELLS_V4];
    let mut any_sh = false;
    let mut ml = [-1.0e9_f32; NUM_PHYLO_SHELLS_V4];
    let mut max_l = -1.0e9_f32;
    for sh in 0..NUM_PHYLO_SHELLS_V4 {
        if nf[EVO_V4_OFF_SHELL_PRESENT + sh] > 0.5_f32 {
            sh_pres[sh] = true;
            any_sh = true;
            let l_val = pssm_shell_logits[sh];
            ml[sh] = l_val;
            if l_val > max_l {
                max_l = l_val;
            }
        }
    }
    if !any_sh {
        return None;
    }

    let mut ex = [0.0_f32; NUM_PHYLO_SHELLS_V4];
    let mut ex_sum = 0.0_f32;
    for sh in 0..NUM_PHYLO_SHELLS_V4 {
        let e = (ml[sh] - max_l).exp();
        ex[sh] = e;
        ex_sum += e;
    }
    let mut w_sh = [0.0_f32; NUM_PHYLO_SHELLS_V4];
    let mut w_sum = 0.0_f32;
    for sh in 0..NUM_PHYLO_SHELLS_V4 {
        if sh_pres[sh] {
            let w = ex[sh] / ex_sum;
            w_sh[sh] = w;
            w_sum += w;
        }
    }
    let inv_w = w_sum.max(1.0e-8_f32).recip();
    for w in &mut w_sh {
        *w *= inv_w;
    }

    let mut p_bar = [0.0_f32; NUM_AA_CHANNELS];
    let mut p_sum = 0.0_f32;
    for (a, p_slot) in p_bar.iter_mut().enumerate() {
        let mut v = 0.0_f32;
        for (sh, &w_s) in w_sh.iter().enumerate() {
            let s_val = nf[sh * NUM_AA_CHANNELS + a];
            let p_sh = (s_val * s_val).max(0.0_f32);
            v = p_sh.mul_add(w_s, v);
        }
        let vc = v.max(0.0_f32);
        *p_slot = vc;
        p_sum += vc;
    }
    let mut p_norm = [1.0_f32 / 20.0_f32; NUM_AA_CHANNELS];
    if p_sum > 1.0e-6_f32 {
        let inv_p = p_sum.recip();
        for (dst, &src) in p_norm.iter_mut().zip(&p_bar) {
            *dst = src * inv_p;
        }
    }
    Some(p_norm)
}

/// Evaluates Discrete-$\Gamma_4$ Heterotachy Reversible CTMC skip (`fp64` spectral matvec,
/// matching `export_pvvep.py:5309-5349` bit-for-bit) into `scratch.h_skip_buf`.
fn add_evo_v4_hetero_ctmc_skip(
    seq_len: usize,
    ctmc: Pvvep05HeteroCtmcSkipView<'_>,
    cfg: Pvvep05EvoConfig,
    scratch: &mut Pvvep05Scratch,
) {
    eval_v4_skip_gate_mlp(
        seq_len,
        cfg.pssm_skip_hidden,
        1,
        ctmc.gate_fc1,
        ctmc.gate_fc2,
        scratch,
    );

    let mut pi_sqrt = [0.0_f64; NUM_AA_CHANNELS];
    let mut pi_inv_sqrt = [0.0_f64; NUM_AA_CHANNELS];
    let mut lam64 = [0.0_f64; NUM_AA_CHANNELS];
    for a in 0..NUM_AA_CHANNELS {
        let sq = f64::from(ctmc.ctmc_pi[a]).sqrt();
        pi_sqrt[a] = sq;
        pi_inv_sqrt[a] = sq.recip();
        lam64[a] = f64::from(ctmc.ctmc_lambda[a]);
    }
    let rates64: [f64; PVVEP05_EVO_CTMC_NUM_GAMMA_RATES] =
        core::array::from_fn(|r| f64::from(ctmc.ctmc_gamma_rates[r]));

    let inv_20 = 1.0_f32 / 20.0_f32;
    let eps = cfg.pssm_skip_eps;
    let max_scale = cfg.pssm_skip_max_scale;
    let k_ctmc = cfg.ctmc_k;
    let (tau0, tau1, tau2) = (ctmc.ctmc_tau[0], ctmc.ctmc_tau[1], ctmc.ctmc_tau[2]);

    for q in 0..seq_len {
        let nf = &scratch.node_in[q * PVVEP05_EVO_NODE_IN_DIM..(q + 1) * PVVEP05_EVO_NODE_IN_DIM];
        if nf[EVO_V4_OFF_HAS_MSA_COL] <= 0.5_f32 {
            continue;
        }
        let Some(p_norm) = compute_ctmc_blended_profile(nf, ctmc.pssm_shell_logits) else {
            continue;
        };

        let gap_frac = nf[EVO_V4_OFF_TIER_SCALARS + 2].clamp(0.0_f32, 1.0_f32);
        let neff_site = compute_v4_active_tier_neff_col(nf) * (1.0_f32 - gap_frac);
        let gi = &scratch.skip_gate_in
            [q * PVVEP05_EVO_SKIP_GATE_IN_DIM..(q + 1) * PVVEP05_EVO_SKIP_GATE_IN_DIM];
        let tau_scale = softplus_f32_via_f64(tau0 + tau1 * gi[8] + tau2 * gi[9]);
        let t_i = f64::from((k_ctmc / (neff_site + k_ctmc)) * tau_scale);

        let mut x_tilde = [0.0_f64; NUM_AA_CHANNELS];
        for a in 0..NUM_AA_CHANNELS {
            let xa = f64::from(p_norm[a]) * pi_inv_sqrt[a];
            let v_row = &ctmc.ctmc_v[a * NUM_AA_CHANNELS..(a + 1) * NUM_AA_CHANNELS];
            for k in 0..NUM_AA_CHANNELS {
                x_tilde[k] = xa.mul_add(f64::from(v_row[k]), x_tilde[k]);
            }
        }
        for k in 0..NUM_AA_CHANNELS {
            let lam = lam64[k];
            let mut avg = 0.0_f64;
            for &rq in &rates64 {
                avg += (t_i * rq * lam).exp();
            }
            x_tilde[k] *= 0.25_f64 * avg;
        }

        let mut log_p = [0.0_f32; NUM_AA_CHANNELS];
        let mut log_p_sum = 0.0_f32;
        for b in 0..NUM_AA_CHANNELS {
            let v_row = &ctmc.ctmc_v[b * NUM_AA_CHANNELS..(b + 1) * NUM_AA_CHANNELS];
            let mut yb = 0.0_f64;
            for k in 0..NUM_AA_CHANNELS {
                yb = x_tilde[k].mul_add(f64::from(v_row[k]), yb);
            }
            #[expect(
                clippy::cast_possible_truncation,
                reason = "Smoothed probability in [0, 1] intentionally cast from f64 to f32"
            )]
            let p_smooth = (yb * pi_sqrt[b]).max(0.0_f64) as f32;
            let lp = (p_smooth + eps).ln();
            log_p[b] = lp;
            log_p_sum += lp;
        }
        let log_p_mean = log_p_sum * inv_20;

        let g2 = scratch.skip_gate_out[q].clamp(-60.0_f32, 60.0_f32);
        let gate = max_scale * (1.0_f32 / (1.0_f32 + (-g2).exp()));
        let dst = &mut scratch.h_skip_buf[q * NUM_AA_CHANNELS..(q + 1) * NUM_AA_CHANNELS];
        for a in 0..NUM_AA_CHANNELS {
            dst[a] = gate.mul_add(log_p[a] - log_p_mean, dst[a]);
        }
    }
}

fn add_evo_v4_clade_skip(
    seq_len: usize,
    clade: Pvvep05CladeSkipView<'_>,
    cfg: Pvvep05EvoConfig,
    scratch: &mut Pvvep05Scratch,
) {
    eval_v4_skip_gate_mlp(
        seq_len,
        cfg.clade_skip_hidden,
        2,
        clade.gate_fc1,
        clade.gate_fc2,
        scratch,
    );
    let inv_20 = 1.0_f32 / 20.0_f32;
    let max_scale = cfg.clade_skip_max_scale;
    for q in 0..seq_len {
        let nf = &scratch.node_in[q * PVVEP05_EVO_NODE_IN_DIM..(q + 1) * PVVEP05_EVO_NODE_IN_DIM];
        if nf[EVO_V4_OFF_HAS_MSA_COL] <= 0.5_f32 {
            continue;
        }
        let c_jump = &nf[EVO_V4_OFF_CLADE_JUMP..EVO_V4_OFF_CLADE_JUMP + NUM_AA_CHANNELS];
        let c_depth = &nf[EVO_V4_OFF_CLADE_DEPTH..EVO_V4_OFF_CLADE_DEPTH + NUM_AA_CHANNELS];
        let has_j = c_jump.iter().map(|v| v.abs()).sum::<f32>() > 1.0e-6_f32;
        let has_d = c_depth.iter().map(|v| v.abs()).sum::<f32>() > 1.0e-6_f32;
        if !(has_j || has_d) {
            continue;
        }
        let g_j = max_scale * scratch.skip_gate_out[q * 2].tanh();
        let g_d = max_scale * scratch.skip_gate_out[q * 2 + 1].tanh();
        let dst = &mut scratch.h_skip_buf[q * NUM_AA_CHANNELS..(q + 1) * NUM_AA_CHANNELS];
        if has_j {
            let mean = c_jump.iter().sum::<f32>() * inv_20;
            for a in 0..NUM_AA_CHANNELS {
                dst[a] = g_j.mul_add(c_jump[a] - mean, dst[a]);
            }
        }
        if has_d {
            let mean = c_depth.iter().sum::<f32>() * inv_20;
            for a in 0..NUM_AA_CHANNELS {
                dst[a] = g_d.mul_add(c_depth[a] - mean, dst[a]);
            }
        }
    }
}

fn add_evo_v4_boltz_skip(
    seq_len: usize,
    boltz: Pvvep05BoltzSkipView<'_>,
    cfg: Pvvep05EvoConfig,
    scratch: &mut Pvvep05Scratch,
) {
    eval_v4_skip_gate_mlp(
        seq_len,
        cfg.boltz_skip_hidden,
        3,
        boltz.gate_fc1,
        boltz.gate_fc2,
        scratch,
    );
    let inv_20 = 1.0_f32 / 20.0_f32;
    let max_scale = cfg.boltz_skip_max_scale;
    for q in 0..seq_len {
        let nf = &scratch.node_in[q * PVVEP05_EVO_NODE_IN_DIM..(q + 1) * PVVEP05_EVO_NODE_IN_DIM];
        if nf[EVO_V4_OFF_HAS_MSA_COL] <= 0.5_f32 {
            continue;
        }
        let tracks = [
            &nf[EVO_V4_OFF_BOLTZ_B4..EVO_V4_OFF_BOLTZ_B4 + NUM_AA_CHANNELS],
            &nf[EVO_V4_OFF_BOLTZ_B16..EVO_V4_OFF_BOLTZ_B16 + NUM_AA_CHANNELS],
            &nf[EVO_V4_OFF_E_IND..EVO_V4_OFF_E_IND + NUM_AA_CHANNELS],
        ];
        let dst = &mut scratch.h_skip_buf[q * NUM_AA_CHANNELS..(q + 1) * NUM_AA_CHANNELS];
        for (t_idx, tr) in tracks.iter().enumerate() {
            if tr.iter().map(|v| v.abs()).sum::<f32>() <= 1.0e-6_f32 {
                continue;
            }
            let g_raw = scratch.skip_gate_out[q * 3 + t_idx].clamp(-60.0_f32, 60.0_f32);
            let gate = max_scale * (1.0_f32 / (1.0_f32 + (-g_raw).exp()));
            let mean = tr.iter().sum::<f32>() * inv_20;
            for a in 0..NUM_AA_CHANNELS {
                dst[a] = gate.mul_add(tr[a] - mean, dst[a]);
            }
        }
    }
}

#[derive(Copy, Clone)]
struct EvoMemberHeadCtx {
    m_idx: usize,
    num_members: usize,
    seq_len: usize,
    k: usize,
    s_j: f32,
    accumulate_f64: bool,
}

fn write_low_rank_j_pair(
    basis: (&[f32], usize),
    coeffs: (&[f32], Option<&[f32]>),
    s_j: f32,
    offs: (usize, usize),
    j_acc: Option<&mut [f64]>,
    j_out_f32: &mut [f32],
) {
    let (u_dc, r) = basis;
    let (c_sym_row, c_anti_row) = coeffs;
    let (off_fwd, off_rev) = offs;
    let mut c_mat = [[0.0_f32; NUM_AA_CHANNELS]; NUM_AA_CHANNELS];
    let mut pos = 0usize;
    for a in 0..r {
        for b in a..r {
            let v = c_sym_row[pos];
            c_mat[a][b] = v;
            c_mat[b][a] = v;
            pos += 1;
        }
    }
    if let Some(anti_row) = c_anti_row {
        let mut pos_a = 0usize;
        for a in 0..r {
            for b in (a + 1)..r {
                let v = anti_row[pos_a];
                c_mat[a][b] += v;
                c_mat[b][a] -= v;
                pos_a += 1;
            }
        }
    }
    for row in c_mat.iter_mut().take(r) {
        for val in row.iter_mut().take(r) {
            *val *= s_j;
        }
    }

    let mut tmp = [[0.0_f32; NUM_AA_CHANNELS]; NUM_AA_CHANNELS];
    for a in 0..NUM_AA_CHANNELS {
        let u_row = &u_dc[a * r..(a + 1) * r];
        for c in 0..r {
            let mut acc = 0.0_f32;
            for m in 0..r {
                acc = u_row[m].mul_add(c_mat[m][c], acc);
            }
            tmp[a][c] = acc;
        }
    }
    match j_acc {
        Some(acc_buf) => {
            for a in 0..NUM_AA_CHANNELS {
                for b in 0..NUM_AA_CHANNELS {
                    let ub = &u_dc[b * r..(b + 1) * r];
                    let mut acc = 0.0_f32;
                    for c in 0..r {
                        acc = tmp[a][c].mul_add(ub[c], acc);
                    }
                    let v = f64::from(acc);
                    acc_buf[off_fwd + a * NUM_AA_CHANNELS + b] += v;
                    acc_buf[off_rev + b * NUM_AA_CHANNELS + a] += v;
                }
            }
        }
        None => {
            for a in 0..NUM_AA_CHANNELS {
                for b in 0..NUM_AA_CHANNELS {
                    let ub = &u_dc[b * r..(b + 1) * r];
                    let mut acc = 0.0_f32;
                    for c in 0..r {
                        acc = tmp[a][c].mul_add(ub[c], acc);
                    }
                    j_out_f32[off_fwd + a * NUM_AA_CHANNELS + b] = acc;
                    j_out_f32[off_rev + b * NUM_AA_CHANNELS + a] = acc;
                }
            }
        }
    }
}

fn gather_and_norm_recip_edge_batch(
    pairs: &[(u32, u16, u32, u16)],
    e_all: &[f32],
    k: usize,
    d: usize,
    ln: PvvepLayerNormView<'_>,
    eps: f32,
    dst_batch: &mut [f32],
) {
    for (idx, &(i_u32, s_u16, j_u32, t_u16)) in pairs.iter().enumerate() {
        let e_fwd = (i_u32 as usize) * k + usize::from(s_u16);
        let e_rev = (j_u32 as usize) * k + usize::from(t_u16);
        layer_norm_into_eps(
            &e_all[e_fwd * d..(e_fwd + 1) * d],
            &mut dst_batch[(2 * idx) * d..(2 * idx + 1) * d],
            ln.weight,
            ln.bias,
            eps,
        );
        layer_norm_into_eps(
            &e_all[e_rev * d..(e_rev + 1) * d],
            &mut dst_batch[(2 * idx + 1) * d..(2 * idx + 2) * d],
            ln.weight,
            ln.bias,
            eps,
        );
    }
}

fn eval_evo_v4_low_rank_j_head(
    member: &Pvvep05EvoMemberView<'_>,
    dims: MpnnLayerDims,
    ctx: EvoMemberHeadCtx,
    scratch: &mut Pvvep05Scratch,
    j_out_f32: &mut [f32],
) {
    let n_pairs = scratch.recip_pairs.len();
    if n_pairs == 0 || ctx.s_j == 0.0_f32 {
        return;
    }
    let (d, jh, eps) = (dims.hidden_dim, dims.j_head_hidden, dims.ln_eps);
    let coupling = member.coupling_head;
    let r = usize::from(coupling.rank.get());
    let (sym_dim, anti_dim) = (r * (r + 1) / 2, r * (r - 1) / 2);

    let max_bp = RECIP_PAIR_BATCH.min(n_pairs);
    scratch.j_e_batch.resize(max_bp * 2 * d, 0.0_f32);
    scratch.j_mid_batch.resize(max_bp * 2 * jh, 0.0_f32);
    scratch.j_pair_plus.resize(max_bp * jh, 0.0_f32);
    scratch.j_c_sym_batch.resize(max_bp * sym_dim, 0.0_f32);
    if anti_dim > 0 {
        scratch.j_pair_minus.resize(max_bp * jh, 0.0_f32);
        scratch.j_c_anti_batch.resize(max_bp * anti_dim, 0.0_f32);
    }

    let mut p0 = 0usize;
    while p0 < n_pairs {
        let p1 = (p0 + RECIP_PAIR_BATCH).min(n_pairs);
        let bp = p1 - p0;
        let rows = bp * 2;
        gather_and_norm_recip_edge_batch(
            &scratch.recip_pairs[p0..p1],
            &scratch.e,
            ctx.k,
            d,
            member.out_edge_ln,
            eps,
            &mut scratch.j_e_batch[..rows * d],
        );

        matmul_nt_packed_fused(
            &scratch.j_e_batch[..rows * d],
            member.head_j1.as_packed(),
            member.head_j1.bias,
            &mut scratch.j_mid_batch[..rows * jh],
            rows,
            GemmOutputMode::Overwrite,
            GemmEpilogue::GeluExact,
        );

        for idx in 0..bp {
            let u_fwd = &scratch.j_mid_batch[(2 * idx) * jh..(2 * idx + 1) * jh];
            let u_rev = &scratch.j_mid_batch[(2 * idx + 1) * jh..(2 * idx + 2) * jh];
            let plus = &mut scratch.j_pair_plus[idx * jh..(idx + 1) * jh];
            for c in 0..jh {
                plus[c] = f32::midpoint(u_fwd[c], u_rev[c]);
            }
            if anti_dim > 0 {
                let minus = &mut scratch.j_pair_minus[idx * jh..(idx + 1) * jh];
                for c in 0..jh {
                    minus[c] = 0.5_f32 * (u_fwd[c] - u_rev[c]);
                }
            }
        }

        matmul_nt_packed_fused(
            &scratch.j_pair_plus[..bp * jh],
            coupling.head_c_sym.as_packed(),
            coupling.head_c_sym.bias,
            &mut scratch.j_c_sym_batch[..bp * sym_dim],
            bp,
            GemmOutputMode::Overwrite,
            GemmEpilogue::None,
        );
        let has_anti = coupling.head_c_anti.is_some() && anti_dim > 0;
        if let Some(c_anti_lin) = coupling.head_c_anti
            && anti_dim > 0
        {
            matmul_nt_packed_fused(
                &scratch.j_pair_minus[..bp * jh],
                c_anti_lin.as_packed(),
                None,
                &mut scratch.j_c_anti_batch[..bp * anti_dim],
                bp,
                GemmOutputMode::Overwrite,
                GemmEpilogue::None,
            );
        }

        for idx in 0..bp {
            let (i_u32, s_u16, j_u32, t_u16) = scratch.recip_pairs[p0 + idx];
            let off_fwd = ((i_u32 as usize) * ctx.k + usize::from(s_u16)) * 400;
            let off_rev = ((j_u32 as usize) * ctx.k + usize::from(t_u16)) * 400;
            let c_sym_row = &scratch.j_c_sym_batch[idx * sym_dim..(idx + 1) * sym_dim];
            let c_anti_row =
                has_anti.then(|| &scratch.j_c_anti_batch[idx * anti_dim..(idx + 1) * anti_dim]);
            write_low_rank_j_pair(
                (coupling.u_dc, r),
                (c_sym_row, c_anti_row),
                ctx.s_j,
                (off_fwd, off_rev),
                ctx.accumulate_f64.then_some(scratch.j_acc.as_mut_slice()),
                j_out_f32,
            );
        }
        p0 = p1;
    }
}

/// Applies optional Arm B gated James–Stein shrunk analytical `J_Gauss` pairwise skip directly
/// onto `j_out_f32` (or `scratch.j_acc` for multi-member ensembles).
fn add_evo_v4_gauss_dca_skip(
    member: &Pvvep05EvoMemberView<'_>,
    cfg: Pvvep05EvoConfig,
    ctx: EvoMemberHeadCtx,
    scratch: &mut Pvvep05Scratch,
    j_out_f32: &mut [f32],
) {
    if scratch.evo_gdca_pairs.is_empty() || ctx.s_j == 0.0_f32 {
        return;
    }
    let (Pvvep05GaussDcaSkipView::Enabled { gate_fc1, gate_fc2 }, Some(gdca_cfg)) =
        (member.gauss_dca_skip, cfg.gauss_dca_skip)
    else {
        return;
    };

    eval_v4_skip_gate_mlp(ctx.seq_len, gdca_cfg.hidden, 1, gate_fc1, gate_fc2, scratch);

    for q in 0..ctx.seq_len {
        let nf = &scratch.node_in[q * PVVEP05_EVO_NODE_IN_DIM..(q + 1) * PVVEP05_EVO_NODE_IN_DIM];
        let active =
            nf[EVO_V4_OFF_HAS_MSA_COL] > 0.5_f32 && nf[EVO_V4_OFF_GAUSS_DCA_SUMMARY] > 0.5_f32;
        if active {
            let g_raw = scratch.skip_gate_out[q].clamp(-60.0_f32, 60.0_f32);
            scratch.skip_gate_out[q] = gdca_cfg.max_scale * (1.0_f32 / (1.0_f32 + (-g_raw).exp()));
        } else {
            scratch.skip_gate_out[q] = 0.0_f32;
        }
    }

    for pair in &scratch.evo_gdca_pairs {
        let u = pair.u as usize;
        let v = pair.v as usize;
        let g_pair = f32::midpoint(scratch.skip_gate_out[u], scratch.skip_gate_out[v]) * ctx.s_j;
        if g_pair == 0.0_f32 {
            continue;
        }
        let off_fwd = (u * ctx.k + usize::from(pair.k_fwd)) * 400;
        let off_rev = (v * ctx.k + usize::from(pair.k_rev)) * 400;
        if ctx.accumulate_f64 {
            for a in 0..NUM_AA_CHANNELS {
                for b in 0..NUM_AA_CHANNELS {
                    let add = f64::from(pair.j_block[a * NUM_AA_CHANNELS + b] * g_pair);
                    scratch.j_acc[off_fwd + a * NUM_AA_CHANNELS + b] += add;
                    scratch.j_acc[off_rev + b * NUM_AA_CHANNELS + a] += add;
                }
            }
        } else {
            for a in 0..NUM_AA_CHANNELS {
                for b in 0..NUM_AA_CHANNELS {
                    let add = pair.j_block[a * NUM_AA_CHANNELS + b] * g_pair;
                    j_out_f32[off_fwd + a * NUM_AA_CHANNELS + b] += add;
                    j_out_f32[off_rev + b * NUM_AA_CHANNELS + a] += add;
                }
            }
        }
    }
}

fn eval_evo_v4_hopfield_head(
    member: &Pvvep05EvoMemberView<'_>,
    d: usize,
    ctx: EvoMemberHeadCtx,
    scratch: &mut Pvvep05Scratch,
    hop_out: &mut HopfieldGlobalMode,
) {
    let r_phy = usize::from(member.hopfield_head.rank.get());
    let out_dim = NUM_AA_CHANNELS * r_phy;
    scratch.hop_raw_buf.resize(ctx.seq_len * out_dim, 0.0_f32);
    matmul_nt_packed_fused(
        &scratch.h[..ctx.seq_len * d],
        member.hopfield_head.head_hopfield.as_packed(),
        member.hopfield_head.head_hopfield.bias,
        &mut scratch.hop_raw_buf[..ctx.seq_len * out_dim],
        ctx.seq_len,
        GemmOutputMode::Overwrite,
        GemmEpilogue::None,
    );

    let inv_20 = 1.0_f32 / (NUM_AA_CHANNELS as f32);
    let total_rank = hop_out.rank;
    let r_off = ctx.m_idx * r_phy;
    for i in 0..ctx.seq_len {
        let src = &scratch.hop_raw_buf[i * out_dim..(i + 1) * out_dim];
        for m in 0..r_phy {
            let mut sum = 0.0_f32;
            for a in 0..NUM_AA_CHANNELS {
                sum += src[a * r_phy + m];
            }
            let mean = sum * inv_20;
            for a in 0..NUM_AA_CHANNELS {
                let dst_idx = (i * NUM_AA_CHANNELS + a) * total_rank + (r_off + m);
                hop_out.w[dst_idx] = src[a * r_phy + m] - mean;
            }
        }
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "Hopfield gamma_eff intentionally stored in f32 matching export_pvvep.py"
    )]
    let scale = (f64::from(ctx.s_j) / (ctx.seq_len.max(1) as f64).sqrt()) as f32;
    let inv_m = 1.0_f64 / (ctx.num_members as f64);
    for m in 0..r_phy {
        let g = member.hopfield_head.hopfield_gamma[m] * scale;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "Averaged Hopfield gamma_eff intentionally stored in f32"
        )]
        {
            hop_out.gamma_eff[r_off + m] = if ctx.num_members > 1 {
                (f64::from(g) * inv_m) as f32
            } else {
                g
            };
        }
    }
}

fn embed_evo_v4_member_nodes_and_edges(
    member: &Pvvep05EvoMemberView<'_>,
    cfg: Pvvep05EvoConfig,
    graph: &DualGraphTensors,
    scratch: &mut Pvvep05Scratch,
) {
    let l = graph.seq_len;
    let k = graph.k_neighbors;
    let d = cfg.hidden_dim;
    let eps = cfg.ln_eps;

    scratch.h.resize(l * d, 0.0_f32);
    matmul_nt_packed_fused(
        &scratch.node_in[..l * PVVEP05_EVO_NODE_IN_DIM],
        member.node_proj.as_packed(),
        member.node_proj.bias,
        &mut scratch.h[..l * d],
        l,
        GemmOutputMode::Overwrite,
        GemmEpilogue::None,
    );
    for q in 0..l {
        layer_norm_in_place_eps(
            &mut scratch.h[q * d..(q + 1) * d],
            member.node_ln.weight,
            member.node_ln.bias,
            eps,
        );
    }

    scratch.e.resize(l * k * d, 0.0_f32);
    let mut q0 = 0usize;
    while q0 < l {
        let q1 = (q0 + EDGE_TILE_RESIDUES).min(l);
        let tile_edges = (q1 - q0) * k;
        let stride = compute_evo_v4_edge_tile(q0..q1, graph, cfg.max_rel_pos, scratch);
        let e_dst = &mut scratch.e[q0 * k * d..q1 * k * d];
        matmul_nt_packed_fused(
            &scratch.edge_tile[..tile_edges * stride],
            member.edge_proj.as_packed(),
            member.edge_proj.bias,
            e_dst,
            tile_edges,
            GemmOutputMode::Overwrite,
            GemmEpilogue::None,
        );
        for local_e in 0..tile_edges {
            let global_e = q0 * k + local_e;
            let row = &mut e_dst[local_e * d..(local_e + 1) * d];
            if graph.edge_mask[global_e] {
                layer_norm_in_place_eps(row, member.edge_ln.weight, member.edge_ln.bias, eps);
            } else {
                row.fill(0.0_f32);
            }
        }
        q0 = q1;
    }
}

fn eval_evo_v4_site_fields_and_skips(
    member: &Pvvep05EvoMemberView<'_>,
    cfg: Pvvep05EvoConfig,
    l: usize,
    accumulate_f64: bool,
    scratch: &mut Pvvep05Scratch,
    h_i: &mut [[f32; NUM_AA_CHANNELS]],
) {
    let d = cfg.hidden_dim;
    let inv_20 = 1.0_f32 / 20.0_f32;
    for q in 0..l {
        layer_norm_in_place_eps(
            &mut scratch.h[q * d..(q + 1) * d],
            member.out_node_ln.weight,
            member.out_node_ln.bias,
            cfg.ln_eps,
        );
    }
    scratch.h_raw_buf.resize(l * NUM_AA_CHANNELS, 0.0_f32);
    matmul_nt_packed_fused(
        &scratch.h[..l * d],
        member.head_h.as_packed(),
        member.head_h.bias,
        &mut scratch.h_raw_buf[..l * NUM_AA_CHANNELS],
        l,
        GemmOutputMode::Overwrite,
        GemmEpilogue::None,
    );
    scratch.h_skip_buf.clear();
    scratch.h_skip_buf.resize(l * NUM_AA_CHANNELS, 0.0_f32);
    add_evo_v4_hetero_ctmc_skip(l, member.hetero_ctmc_skip, cfg, scratch);
    add_evo_v4_clade_skip(l, member.clade_skip, cfg, scratch);
    add_evo_v4_boltz_skip(l, member.boltz_skip, cfg, scratch);

    for (q, dst_row) in h_i.iter_mut().enumerate().take(l) {
        let gnn = &scratch.h_raw_buf[q * NUM_AA_CHANNELS..(q + 1) * NUM_AA_CHANNELS];
        let skp = &scratch.h_skip_buf[q * NUM_AA_CHANNELS..(q + 1) * NUM_AA_CHANNELS];
        let gnn_mean = gnn.iter().sum::<f32>() * inv_20;
        let skp_mean = skp.iter().sum::<f32>() * inv_20;
        if accumulate_f64 {
            let acc_off = q * NUM_AA_CHANNELS;
            for a in 0..NUM_AA_CHANNELS {
                scratch.h_acc[acc_off + a] += f64::from((gnn[a] - gnn_mean) + (skp[a] - skp_mean));
            }
        } else {
            for a in 0..NUM_AA_CHANNELS {
                dst_row[a] = (gnn[a] - gnn_mean) + (skp[a] - skp_mean);
            }
        }
    }
}

fn run_evo_v4_members_over_prepared(
    weights: &Pvvep05WeightsView<'_>,
    cfg: Pvvep05EvoConfig,
    graph: DualGraphTensors,
    scratch: &mut Pvvep05Scratch,
) -> Result<Pvvep05TowerOutput, PvvepError> {
    let l = graph.seq_len;
    let k = graph.k_neighbors;
    let d = cfg.hidden_dim;
    collect_canonical_reciprocal_pairs(&graph, &mut scratch.recip_pairs);
    build_evo_v4_skip_gate_inputs(l, scratch);

    let neff_prot = compute_v4_active_tier_neff_prot(l, &scratch.node_in);
    #[expect(
        clippy::cast_possible_truncation,
        reason = "James-Stein shrinkage factor s_j in [0, 1] intentionally stored in f32"
    )]
    let s_j: f32 = if neff_prot <= 0.0_f32 {
        0.0_f32
    } else {
        (f64::from(neff_prot) / (f64::from(neff_prot) + f64::from(cfg.js_shrink_k))) as f32
    };

    let num_members = cfg.num_members;
    let accumulate_f64 = num_members > 1;
    let total_hop_rank = num_members * usize::from(cfg.hopfield_rank.get());
    let mut out = TowerOutputBuffers::new(l, k, total_hop_rank);
    if accumulate_f64 {
        reset_ensemble_accumulators(l, k, scratch);
    }

    let dims = MpnnLayerDims {
        hidden_dim: cfg.hidden_dim,
        msg_dim: cfg.msg_dim,
        ffn_dim: cfg.ffn_dim,
        j_head_hidden: cfg.j_head_hidden,
        global_ctx_bottleneck: cfg.global_ctx_bottleneck,
        ln_eps: cfg.ln_eps,
    };
    let g_slice = MpnnGraphSlice {
        l_q: l,
        n_tot: l,
        k_tot: k,
        nbr_idx: &graph.nbr_idx,
        edge_mask: &graph.edge_mask,
    };

    for m_idx in 0..num_members {
        let Some(member) = weights.evo_member(m_idx) else {
            return Err(PvvepError::InvalidDimensions("missing evo member view"));
        };
        let head_ctx = EvoMemberHeadCtx {
            m_idx,
            num_members,
            seq_len: l,
            k,
            s_j,
            accumulate_f64,
        };
        embed_evo_v4_member_nodes_and_edges(member, cfg, &graph, scratch);
        run_mpnn_layers(&member.layers, dims, g_slice, s_j == 0.0_f32, scratch);
        eval_evo_v4_site_fields_and_skips(member, cfg, l, accumulate_f64, scratch, &mut out.h_i);
        eval_evo_v4_low_rank_j_head(member, dims, head_ctx, scratch, &mut out.j_ij);
        add_evo_v4_gauss_dca_skip(member, cfg, head_ctx, scratch, &mut out.j_ij);
        if let Some(hop_out) = out.hopfield.as_mut() {
            eval_evo_v4_hopfield_head(member, d, head_ctx, scratch, hop_out);
        }
        eval_indel_heads(
            l,
            d,
            member.head_indel_hmm,
            member.head_ins_aa,
            accumulate_f64,
            scratch,
            &mut out,
        );
    }

    Ok(finalize_tower_ensemble(
        l,
        k,
        num_members,
        graph,
        scratch,
        out,
    ))
}

/// Runs deterministic `PVVEP05` `EvoTowerV4` multi-member inference (zero 3D contact, 238-dim
/// 5-shell Hellinger / cross-shell `JSD`+`ΔH` / `Boltzmann-LOO` / `TKF91` / `GaussDCA` features,
/// Discrete-$\Gamma_4$ CTMC skip, Global Rank-8 Hopfield mode, and optional Arm B `GaussDCA` skip).
///
/// Applies `weights.config().fusion.boltz_wt_gamma0` post-hoc onto the `f16`-rounded `b4`/`b16`
/// tracks whenever `boltz_wt_gamma0 > 0.0` (strictly WT-free when `0.0`).
pub fn run_pvvep05_evo_forward(
    weights: &Pvvep05WeightsView<'_>,
    input: &Pvvep05ProteinInput<'_>,
    wt_aa_u8: Option<&[u8]>,
    scratch: &mut Pvvep05Scratch,
) -> Result<Pvvep05TowerOutput, PvvepError> {
    let Some(cfg) = weights.config().evo else {
        return Err(PvvepError::TowerNotPresent("EvoTowerV4"));
    };
    validate_evo_v4_inputs(input)?;
    let graph = prepare_evo_v4_inputs(
        input,
        wt_aa_u8,
        cfg,
        weights.config().fusion.boltz_wt_gamma0,
        scratch,
    );
    run_evo_v4_members_over_prepared(weights, cfg, graph, scratch)
}

/// Direct tensor-level `EvoTowerV4` forward pass from precomputed `node_feat [L * 238]`, `graph`,
/// `gauss_dca_frob [L * K]`, `is_local_seq [L * K]`, and optional Arm B `gdca_pairs` (for exact
/// PyTorch↔NumPy↔Rust golden parity verification).
pub fn run_pvvep05_evo_from_precomputed(
    weights: &Pvvep05WeightsView<'_>,
    pre: PrecomputedEvoV4Input<'_>,
    scratch: &mut Pvvep05Scratch,
) -> Result<Pvvep05TowerOutput, PvvepError> {
    let Some(cfg) = weights.config().evo else {
        return Err(PvvepError::TowerNotPresent("EvoTowerV4"));
    };
    if pre.seq_len == 0 {
        return Err(PvvepError::EmptySequence);
    }
    if pre.seq_len > MAX_VEP_SEQ_LEN {
        return Err(PvvepError::SequenceTooLong {
            len: pre.seq_len,
            max: MAX_VEP_SEQ_LEN,
        });
    }
    check_slice_len(
        "node_feat",
        pre.node_feat.len(),
        pre.seq_len * cfg.node_in_dim,
    )?;
    if pre.graph.seq_len != pre.seq_len || pre.graph.k_neighbors != cfg.k_neighbors {
        return Err(PvvepError::InvalidDimensions(
            "evo graph shape does not match model config",
        ));
    }
    check_slice_len(
        "gauss_dca_frob",
        pre.gauss_dca_frob.len(),
        pre.seq_len * cfg.k_neighbors,
    )?;
    check_slice_len(
        "is_local_seq",
        pre.is_local_seq.len(),
        pre.seq_len * cfg.k_neighbors,
    )?;

    scratch.node_in.clear();
    scratch.node_in.extend_from_slice(pre.node_feat);
    scratch.evo_gauss_dca_frob.clear();
    scratch
        .evo_gauss_dca_frob
        .extend_from_slice(pre.gauss_dca_frob);
    scratch.evo_is_local_seq.clear();
    scratch.evo_is_local_seq.extend_from_slice(pre.is_local_seq);
    scratch.evo_gdca_pairs.clear();
    scratch.evo_gdca_pairs.extend_from_slice(pre.gdca_pairs);

    run_evo_v4_members_over_prepared(weights, cfg, pre.graph, scratch)
}

// ---------------------------------------------------------------------------
// Conditional Logits (Local J + Global Hopfield), RMS Scale & Late Fusion
// ---------------------------------------------------------------------------

/// Computes exact per-site conditional logits `[L, 20]` for one `PVVEP05` tower including both
/// local reciprocal Potts `J_ij` AND Global Rank-`R` Hopfield/RBM mode (`INV-V40-HOPFIELD-GAUGE-5`).
#[must_use]
pub fn compute_pvvep05_tower_cond_logits(
    tower: &Pvvep05TowerOutput,
    wt_aa_u8: &[u8],
) -> Vec<[f32; NUM_AA_CHANNELS]> {
    let l = tower.seq_len;
    let k = tower.k_neighbors;
    let mut cond = tower.h_i.clone();
    if l == 0 {
        return cond;
    }

    for (i, cond_row) in cond.iter_mut().enumerate().take(l) {
        let row_e = i * k;
        for s in 0..k {
            let g_e = row_e + s;
            if !tower.graph.edge_mask[g_e] {
                continue;
            }
            let rev = tower.graph.rev_edge_slot[g_e];
            if rev < 0 {
                continue;
            }
            let j = tower.graph.nbr_idx[g_e] as usize;
            let wt_j = wt_aa_u8.get(j).copied().unwrap_or(20);
            if usize::from(wt_j) >= NUM_AA_CHANNELS {
                continue;
            }
            let wj = usize::from(wt_j);
            #[expect(clippy::cast_sign_loss, reason = "rev >= 0 checked immediately above")]
            let rev_e = j * k + (rev as usize);
            let row_start = rev_e * 400 + wj * NUM_AA_CHANNELS;
            if let Some(j_row) = tower.j_ij.get(row_start..row_start + NUM_AA_CHANNELS) {
                for (dst, &jv) in cond_row.iter_mut().zip(j_row) {
                    *dst += jv;
                }
            }
        }
    }

    if let Some(hop) = &tower.hopfield {
        let r = hop.rank;
        let mut s_tot = vec![0.0_f32; r];
        for i in 0..l {
            let wt_i = wt_aa_u8.get(i).copied().unwrap_or(20);
            if usize::from(wt_i) >= NUM_AA_CHANNELS {
                continue;
            }
            let base = (i * NUM_AA_CHANNELS + usize::from(wt_i)) * r;
            for m in 0..r {
                s_tot[m] += hop.w[base + m];
            }
        }
        let mut s_minus = vec![0.0_f32; r];
        for (i, cond_row) in cond.iter_mut().enumerate().take(l) {
            let wt_i = wt_aa_u8.get(i).copied().unwrap_or(20);
            if usize::from(wt_i) < NUM_AA_CHANNELS {
                let base = (i * NUM_AA_CHANNELS + usize::from(wt_i)) * r;
                for m in 0..r {
                    s_minus[m] = (s_tot[m] - hop.w[base + m]) * hop.gamma_eff[m];
                }
            } else {
                for m in 0..r {
                    s_minus[m] = s_tot[m] * hop.gamma_eff[m];
                }
            }
            for (a, dst) in cond_row.iter_mut().enumerate() {
                let base = (i * NUM_AA_CHANNELS + a) * r;
                let mut acc = 0.0_f32;
                for m in 0..r {
                    acc = hop.w[base + m].mul_add(s_minus[m], acc);
                }
                *dst += acc;
            }
        }
    }

    cond
}

/// Computes exact canonical row-centered weighted RMS scale and variance indicator
/// `(sigma, has_nonzero_var)` (`INV-V50-FUSION-3`):
/// - Skips any row containing non-finite entries from BOTH weighted and unweighted denominators
///   (matching `export_pvvep.py::numpy_pvvep05_row_centered_rms` bit-for-bit).
/// - `z_c(i, a) = x(i, a) - mean_b x(i, b)`, `sigma = max(sqrt(weighted_mean(z_c^2) + rms_eps), rms_min_scale)`.
/// - `has_nonzero_var = (mean_sq > 0.0) && (sigma > rms_min_scale)`.
///
/// Falls back cleanly to unweighted mean across finite rows if `site_weights` is `None` or sums to `0.0`.
#[must_use]
pub fn compute_row_centered_weighted_rms_scale_with_var(
    mat: &[[f32; NUM_AA_CHANNELS]],
    rms_eps: f32,
    rms_min_scale: f32,
    site_weights: Option<&[f32]>,
) -> (f32, bool) {
    if mat.is_empty() {
        return (rms_min_scale, false);
    }
    let inv_20 = 1.0_f64 / 20.0_f64;
    let mut valid_rows = 0usize;
    let mut u_sq_total = 0.0_f64;
    let mut w_sq_total = 0.0_f64;
    let mut w_sum = 0.0_f64;
    for (i, row) in mat.iter().enumerate() {
        if !row.iter().all(|v| v.is_finite()) {
            continue;
        }
        valid_rows += 1;
        let mut sum_a = 0.0_f64;
        for &v in row {
            sum_a += f64::from(v);
        }
        let mean_a = sum_a * inv_20;
        let mut site_sq = 0.0_f64;
        for &v in row {
            let d = f64::from(v) - mean_a;
            site_sq += d * d;
        }
        let site_mean_sq = site_sq * inv_20;
        u_sq_total += site_mean_sq;
        if let Some(sw) = site_weights {
            let raw_w = sw.get(i).copied().unwrap_or(0.0_f32);
            let w = if raw_w.is_finite() {
                f64::from(raw_w.max(0.0_f32))
            } else {
                0.0_f64
            };
            w_sum += w;
            w_sq_total += site_mean_sq * w;
        }
    }
    if valid_rows == 0 {
        return (rms_min_scale, false);
    }
    let mean_sq = if site_weights.is_some() && w_sum > 0.0_f64 {
        w_sq_total / w_sum
    } else {
        u_sq_total / (valid_rows as f64)
    };
    let min_scale_f64 = f64::from(rms_min_scale);
    let sigma_f64 = (mean_sq + f64::from(rms_eps)).sqrt().max(min_scale_f64);
    let has_nonzero_var = (mean_sq > 0.0_f64) && (sigma_f64 > min_scale_f64);
    #[expect(
        clippy::cast_possible_truncation,
        reason = "Positive finite RMS scale intentionally returned in f32 matching export_pvvep.py"
    )]
    (sigma_f64 as f32, has_nonzero_var)
}

/// Computes exact canonical row-centered weighted RMS scale (`INV-V50-FUSION-3`):
/// `z_c(i, a) = x(i, a) - mean_b x(i, b)`, `sigma = max(sqrt(weighted_mean(z_c^2) + rms_eps), rms_min_scale)`.
///
/// Falls back cleanly to unweighted mean across finite rows if `site_weights` is `None` or sums to `0.0`.
#[must_use]
pub fn compute_row_centered_weighted_rms_scale(
    mat: &[[f32; NUM_AA_CHANNELS]],
    rms_eps: f32,
    rms_min_scale: f32,
    site_weights: Option<&[f32]>,
) -> f32 {
    compute_row_centered_weighted_rms_scale_with_var(mat, rms_eps, rms_min_scale, site_weights).0
}

/// Computes exact per-protein WT-free centered conditional-logit RMS scale matching
/// `export_pvvep.py::numpy_pvvep05_tower_rms_scale`.
#[must_use]
pub fn compute_pvvep05_tower_rms_scale(
    tower: &Pvvep05TowerOutput,
    wt_aa_u8: &[u8],
    rms_eps: f32,
    rms_min_scale: f32,
    site_weights: Option<&[f32]>,
) -> f32 {
    if tower.seq_len == 0 {
        return rms_min_scale;
    }
    let cond = compute_pvvep05_tower_cond_logits(tower, wt_aa_u8);
    compute_row_centered_weighted_rms_scale(&cond, rms_eps, rms_min_scale, site_weights)
}

/// Parameter-free depth gate `g_p = neff / (neff + k)` with exact `g(0) == 0.0`.
#[inline]
#[must_use]
pub fn compute_v5_neff_gate(n_eff_full: f32, has_msa: bool, neff_ramp_k: f32) -> f32 {
    if !has_msa || !n_eff_full.is_finite() || n_eff_full <= 0.0_f32 {
        return 0.0_f32;
    }
    let neff = f64::from(n_eff_full);
    let k = f64::from(neff_ramp_k);
    #[expect(
        clippy::cast_possible_truncation,
        reason = "neff / (neff + k) is strictly in (0, 1] and fits losslessly in f32"
    )]
    {
        (neff / (neff + k)) as f32
    }
}

/// Computes strictly WT-free per-residue 5-shell conservation
/// `shell_cons[i] = clamp(1.0 - H(p_bar_i) / ln(20), 0.0, 1.0)` matching
/// `constants.py::compute_evo_v4_shell_conservation_from_node_feat_numpy` bit-for-bit.
#[must_use]
pub fn compute_v5_shell_conservation(
    seq_len: usize,
    msa: Option<&Pvvep05EvoMsaInput<'_>>,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; seq_len];
    let Some(msa) = msa else {
        return out;
    };
    if seq_len == 0 {
        return out;
    }

    let sh_neff_w: [f32; NUM_PHYLO_SHELLS_V4] = core::array::from_fn(|sh| {
        let raw_log = nan_to_num(msa.shell_log1p_neff[sh], 0.0, 12.0, 0.0).clamp(0.0_f32, 12.0_f32);
        raw_log.exp_m1()
    });
    let inv_255 = 1.0_f32 / 255.0_f32;
    let inv_ln20 = (NUM_AA_CHANNELS as f32).ln().recip();

    for (i, dst) in out.iter_mut().enumerate().take(seq_len) {
        if !msa.has_msa_col.get(i).copied().unwrap_or(false) {
            continue;
        }
        let mut sh_pres = [false; NUM_PHYLO_SHELLS_V4];
        let mut w_sh = [0.0_f32; NUM_PHYLO_SHELLS_V4];
        let mut w_sum = 0.0_f32;
        let mut pres_cnt = 0u32;
        for sh in 0..NUM_PHYLO_SHELLS_V4 {
            if let Some(prof) = msa.shell_profiles_u8[sh]
                && let Some(slice) = prof.get(i * NUM_AA_CHANNELS..(i + 1) * NUM_AA_CHANNELS)
                && slice.iter().map(|&b| u32::from(b)).sum::<u32>() > 0
            {
                sh_pres[sh] = true;
                w_sh[sh] = sh_neff_w[sh];
                w_sum += sh_neff_w[sh];
                pres_cnt += 1;
            }
        }
        if pres_cnt == 0 {
            continue;
        }
        let eff_w: [f32; NUM_PHYLO_SHELLS_V4] = if w_sum > 1.0e-6_f32 {
            let inv_w = w_sum.recip();
            core::array::from_fn(|sh| {
                if sh_pres[sh] {
                    w_sh[sh] * inv_w
                } else {
                    0.0_f32
                }
            })
        } else {
            let inv_cnt = (pres_cnt as f32).recip();
            core::array::from_fn(|sh| if sh_pres[sh] { inv_cnt } else { 0.0_f32 })
        };

        let mut p_bar = [0.0_f32; NUM_AA_CHANNELS];
        let mut p_sum = 0.0_f32;
        for a in 0..NUM_AA_CHANNELS {
            let mut val = 0.0_f32;
            for sh in 0..NUM_PHYLO_SHELLS_V4 {
                if sh_pres[sh]
                    && let Some(prof) = msa.shell_profiles_u8[sh]
                {
                    let p = f32::from(prof[i * NUM_AA_CHANNELS + a]) * inv_255;
                    val = p.mul_add(eff_w[sh], val);
                }
            }
            let vc = val.max(0.0_f32);
            p_bar[a] = vc;
            p_sum += vc;
        }
        if p_sum <= 1.0e-6_f32 {
            continue;
        }
        let inv_p = p_sum.recip();
        let mut ent = 0.0_f32;
        for &pv in &p_bar {
            let pn = pv * inv_p;
            if pn > 0.0_f32 {
                ent -= pn * pn.max(1.0e-30_f32).ln();
            }
        }
        *dst = (1.0_f32 - ent * inv_ln20).clamp(0.0_f32, 1.0_f32);
    }
    out
}

/// Non-local Cα contact cutoff squared (`10.0 Å * 10.0 Å = 100.0`) for AF2 IDR packing gate.
const AFDB_PACK_CUTOFF_SQ_A2: f32 = 100.0;
/// Minimum sequence separation `|i - j| >= 6` for non-local AF2 packing contacts (`INV-V50-FUSION-3`).
const AFDB_PACK_MIN_SEQ_SEP: usize = 6;

pub(super) fn compute_s3d_c3d_site_weights(
    seq_len: usize,
    input: &Pvvep05ProteinInput<'_>,
    fusion_afdb_pack_k: f32,
) -> (Vec<f32>, Vec<bool>) {
    let Some(s3d) = input.struct_3d else {
        return (vec![0.0_f32; seq_len], vec![false; seq_len]);
    };
    let mut valid = vec![false; seq_len];
    let mut ca = vec![[0.0_f32; 3]; seq_len];
    for i in 0..seq_len {
        let cm = s3d.coord_mask.get(i).copied().unwrap_or(false)
            && s3d.coord_n_ca_c_o.len() >= (i + 1) * 12
            && s3d.coord_n_ca_c_o[i * 12..(i + 1) * 12]
                .iter()
                .all(|v| v.is_finite());
        if cm {
            valid[i] = true;
            let b = i * 12;
            ca[i] = [
                s3d.coord_n_ca_c_o[b + 3],
                s3d.coord_n_ca_c_o[b + 4],
                s3d.coord_n_ca_c_o[b + 5],
            ];
        }
    }

    let use_pack_gate = s3d.modality == PvvepStructureModality::AlphaFold
        && fusion_afdb_pack_k.is_finite()
        && fusion_afdb_pack_k > 0.0_f32;
    let mut non_local_contacts = if use_pack_gate {
        vec![0u32; seq_len]
    } else {
        Vec::new()
    };
    if use_pack_gate {
        for i in 0..seq_len {
            if !valid[i] {
                continue;
            }
            let ca_i = ca[i];
            let j_start = i.saturating_add(AFDB_PACK_MIN_SEQ_SEP);
            for j in j_start..seq_len {
                if valid[j] && dist_sq3(ca_i, ca[j]) <= AFDB_PACK_CUTOFF_SQ_A2 {
                    non_local_contacts[i] += 1;
                    non_local_contacts[j] += 1;
                }
            }
        }
    }

    let k_pack = f64::from(fusion_afdb_pack_k);
    let mut c_3d = Vec::with_capacity(seq_len);
    for (i, &is_valid) in valid.iter().enumerate() {
        let w = if is_valid {
            match s3d.modality {
                PvvepStructureModality::Experimental => 1.0_f32,
                PvvepStructureModality::AlphaFold => {
                    let plddt_w = s3d
                        .plddt
                        .and_then(|p_slice| p_slice.get(i).copied())
                        .map_or(1.0_f32, |raw_p| {
                            (nan_to_num(raw_p, 0.0, 100.0, 0.0) / 100.0_f32).clamp(0.0, 1.0)
                        });
                    if use_pack_gate {
                        let n_nl = f64::from(non_local_contacts[i]);
                        #[expect(
                            clippy::cast_possible_truncation,
                            reason = "Packing factor n_nl / (n_nl + k_pack) is strictly in [0, 1] and fits losslessly in f32"
                        )]
                        let pack_factor = (n_nl / (n_nl + k_pack)) as f32;
                        plddt_w * pack_factor
                    } else {
                        plddt_w
                    }
                }
                PvvepStructureModality::None => 0.0_f32,
            }
        } else {
            0.0_f32
        };
        c_3d.push(w);
    }
    (c_3d, valid)
}

/// Computes `PVVEP05` 5-shell `C3dGatedAdditiveCons` per-residue fusion weights `(alpha_3d, beta_evo)`
/// with NaN-safe MSA information-content gating (`fusion_msa_ic_floor`) and AF2 IDR dual-zero guard
/// (`INV-V50-FUSION-3`).
#[must_use]
pub fn compute_v5_c3d_gated_additive_cons_weights(
    seq_len: usize,
    c_3d: &[f32],
    shell_cons: &[f32],
    has_msa_col: Option<&[bool]>,
    n_eff_full: f32,
    has_msa: bool,
    fusion_cfg: Pvvep05FusionConfig,
) -> (Vec<f32>, Vec<f32>) {
    let mut valid_cnt = 0usize;
    let mut cons_sum = 0.0_f64;
    for i in 0..seq_len {
        let is_valid = has_msa_col.map_or(has_msa, |m| m.get(i).copied().unwrap_or(false));
        if is_valid {
            let raw = shell_cons.get(i).copied().unwrap_or(0.0_f32);
            let clean = nan_to_num(raw, 0.0, 1.0, 0.0).clamp(0.0_f32, 1.0_f32);
            cons_sum += f64::from(clean);
            valid_cnt += 1;
        }
    }
    let mean_shell_cons = if valid_cnt > 0 {
        (cons_sum / (valid_cnt as f64)).clamp(0.0, 1.0)
    } else {
        0.0_f64
    };
    let ic_floor = if fusion_cfg.fusion_msa_ic_floor.is_finite() {
        f64::from(fusion_cfg.fusion_msa_ic_floor).clamp(0.0, 1.0)
    } else {
        1.0_f64
    };
    let ic_factor = mean_shell_cons.max(ic_floor).clamp(0.0, 1.0);
    let g_p = compute_v5_neff_gate(n_eff_full, has_msa, fusion_cfg.neff_ramp_k);
    let w_eff = if fusion_cfg.fusion_weight.is_finite() && fusion_cfg.fusion_weight > 0.0_f32 {
        f64::from(fusion_cfg.fusion_weight) * f64::from(g_p) * ic_factor
    } else {
        0.0_f64
    };

    if w_eff <= 0.0_f64 {
        let has_pos_c3d = (0..seq_len).any(|i| {
            c_3d.get(i)
                .copied()
                .is_some_and(|v| v.is_finite() && v > 0.0_f32)
        });
        let alpha_3d = if has_pos_c3d {
            (0..seq_len)
                .map(|i| {
                    c_3d.get(i).copied().map_or(0.0_f32, |raw| {
                        nan_to_num(raw, 0.0, 1.0, 0.0).clamp(0.0_f32, 1.0_f32)
                    })
                })
                .collect()
        } else {
            vec![1.0_f32; seq_len]
        };
        return (alpha_3d, vec![0.0_f32; seq_len]);
    }

    let denom_f64 = 1.0_f64 + w_eff;
    #[expect(
        clippy::cast_possible_truncation,
        reason = "denom = 1 + w_eff and beta_base in (0, 1) intentionally stored in f32"
    )]
    let denom = denom_f64 as f32;
    #[expect(
        clippy::cast_possible_truncation,
        reason = "beta_base = w_eff / denom in (0, 1) intentionally stored in f32"
    )]
    let beta_base = (w_eff / denom_f64) as f32;
    let lam = if fusion_cfg.fusion_cons_lambda.is_finite() {
        fusion_cfg.fusion_cons_lambda.clamp(0.0_f32, 1.0_f32)
    } else {
        0.0_f32
    };
    let one_minus_lam = 1.0_f32 - lam;

    let mut alpha_3d = Vec::with_capacity(seq_len);
    let mut beta_evo = Vec::with_capacity(seq_len);
    for i in 0..seq_len {
        let c = c_3d.get(i).copied().map_or(0.0_f32, |raw| {
            nan_to_num(raw, 0.0, 1.0, 0.0).clamp(0.0_f32, 1.0_f32)
        });
        alpha_3d.push(c / denom);
        let cons = shell_cons.get(i).copied().map_or(0.0_f32, |raw| {
            nan_to_num(raw, 0.0, 1.0, 0.0).clamp(0.0_f32, 1.0_f32)
        });
        let mut b_i = beta_base * lam.mul_add(cons, one_minus_lam);
        let site_has_msa = has_msa_col.map_or(has_msa, |m| m.get(i).copied().unwrap_or(false));
        if has_msa && c == 0.0_f32 && site_has_msa && b_i <= 0.0_f32 {
            b_i = beta_base * 1.0e-3_f32;
        }
        beta_evo.push(b_i);
    }
    (alpha_3d, beta_evo)
}

fn build_unified_3d_pillar(
    cond_3d: &[[f32; NUM_AA_CHANNELS]],
    sigma_3d: f32,
    wt_aa_u8: &[u8],
    c_3d: &[f32],
    coord_valid: &[bool],
    input: &Pvvep05ProteinInput<'_>,
    fusion_cfg: Pvvep05FusionConfig,
) -> Vec<[f32; NUM_AA_CHANNELS]> {
    let seq_len = cond_3d.len();
    let de_3d = single_delta_e_from_cond_logits(cond_3d, wt_aa_u8);
    let inv_s3d = sigma_3d.max(fusion_cfg.rms_min_scale).recip();
    let mut s_3d_nn = vec![[0.0_f32; NUM_AA_CHANNELS]; seq_len];
    for i in 0..seq_len {
        for a in 0..NUM_AA_CHANNELS {
            s_3d_nn[i][a] = de_3d[i][a] * inv_s3d;
        }
    }

    let alpha_phys = if fusion_cfg.fusion_phys_ddg_alpha.is_finite() {
        fusion_cfg.fusion_phys_ddg_alpha.clamp(0.0_f32, 1.0_f32)
    } else {
        0.0_f32
    };
    let Some(phys_f16) = input
        .struct_3d_extra
        .and_then(|e| e.phys_ddg_f16)
        .filter(|s| alpha_phys > 0.0_f32 && s.len() == seq_len * NUM_AA_CHANNELS)
    else {
        return s_3d_nn;
    };

    let mut phys_mat = vec![[0.0_f32; NUM_AA_CHANNELS]; seq_len];
    let mut site_has_phys = vec![false; seq_len];
    let mut any_phys = false;
    for i in 0..seq_len {
        if !coord_valid.get(i).copied().unwrap_or(false) {
            continue;
        }
        let base = i * NUM_AA_CHANNELS;
        let mut row_nz = false;
        for a in 0..NUM_AA_CHANNELS {
            let v = f16_bits_to_f32(phys_f16[base + a]);
            if v.is_finite() {
                phys_mat[i][a] = v;
                if v != 0.0_f32 {
                    row_nz = true;
                }
            }
        }
        if row_nz {
            site_has_phys[i] = true;
            any_phys = true;
        }
    }
    if !any_phys {
        return s_3d_nn;
    }

    let mut phys_weights: Vec<f32> = (0..seq_len)
        .map(|i| if site_has_phys[i] { c_3d[i] } else { 0.0_f32 })
        .collect();
    if phys_weights.iter().all(|&w| w <= 0.0_f32) {
        for (dst, &active) in phys_weights.iter_mut().zip(&site_has_phys) {
            *dst = if active { 1.0_f32 } else { 0.0_f32 };
        }
    }
    let (sigma_phys, has_phys_var) = compute_row_centered_weighted_rms_scale_with_var(
        &phys_mat,
        fusion_cfg.rms_eps,
        fusion_cfg.rms_min_scale,
        Some(&phys_weights),
    );
    if !has_phys_var {
        return s_3d_nn;
    }

    let inv_sphys = sigma_phys.recip();
    let mut u_3d = vec![[0.0_f32; NUM_AA_CHANNELS]; seq_len];
    for i in 0..seq_len {
        if site_has_phys[i] {
            let one_minus_a = 1.0_f32 - alpha_phys;
            for a in 0..NUM_AA_CHANNELS {
                u_3d[i][a] =
                    one_minus_a.mul_add(s_3d_nn[i][a], alpha_phys * (phys_mat[i][a] * inv_sphys));
            }
        } else {
            u_3d[i] = s_3d_nn[i];
        }
    }
    let (sigma_u3d, has_u3d_var) = compute_row_centered_weighted_rms_scale_with_var(
        &u_3d,
        fusion_cfg.rms_eps,
        fusion_cfg.rms_min_scale,
        Some(c_3d),
    );
    if !has_u3d_var {
        return s_3d_nn;
    }
    let inv_u3d = sigma_u3d.recip();
    for row in &mut u_3d {
        for v in row.iter_mut() {
            *v *= inv_u3d;
        }
    }
    u_3d
}

fn sanitize_prod_gemme_matrix(
    seq_len: usize,
    msa: &Pvvep05EvoMsaInput<'_>,
) -> Option<(Vec<[f32; NUM_AA_CHANNELS]>, Vec<bool>)> {
    let gemme_raw = msa.prod_gemme_delta_e.filter(|g| g.len() == seq_len)?;
    let mut gemme_mat = vec![[0.0_f32; NUM_AA_CHANNELS]; seq_len];
    let mut site_has_gemme = vec![false; seq_len];
    let mut any_gemme = false;
    for i in 0..seq_len {
        if !msa.has_msa_col.get(i).copied().unwrap_or(false) {
            continue;
        }
        let mut row_nz = false;
        for a in 0..NUM_AA_CHANNELS {
            let v = gemme_raw[i][a];
            if v.is_finite() {
                gemme_mat[i][a] = v;
                if v != 0.0_f32 {
                    row_nz = true;
                }
            }
        }
        if row_nz {
            site_has_gemme[i] = true;
            any_gemme = true;
        }
    }
    any_gemme.then_some((gemme_mat, site_has_gemme))
}

fn build_unified_msa_pillar(
    cond_evo: &[[f32; NUM_AA_CHANNELS]],
    sigma_evo: f32,
    wt_aa_u8: &[u8],
    evo_site_weights: &[f32],
    input: &Pvvep05ProteinInput<'_>,
    fusion_cfg: Pvvep05FusionConfig,
) -> Vec<[f32; NUM_AA_CHANNELS]> {
    let seq_len = cond_evo.len();
    let de_evo = single_delta_e_from_cond_logits(cond_evo, wt_aa_u8);
    let inv_sevo = sigma_evo.max(fusion_cfg.rms_min_scale).recip();
    let mut s_evo = vec![[0.0_f32; NUM_AA_CHANNELS]; seq_len];
    for i in 0..seq_len {
        for a in 0..NUM_AA_CHANNELS {
            s_evo[i][a] = de_evo[i][a] * inv_sevo;
        }
    }

    let alpha_max = if fusion_cfg.fusion_gemme_alpha_max.is_finite() {
        f64::from(fusion_cfg.fusion_gemme_alpha_max).clamp(0.0, 1.0)
    } else {
        0.0_f64
    };
    let Some(msa) = input
        .evo_msa
        .filter(|m| alpha_max > 0.0_f64 && m.tier_neff.is_finite() && m.tier_neff > 0.0_f32)
    else {
        return s_evo;
    };
    let Some((gemme_mat, site_has_gemme)) = sanitize_prod_gemme_matrix(seq_len, &msa) else {
        return s_evo;
    };

    let gemme_weights: Vec<f32> = site_has_gemme
        .iter()
        .map(|&active| if active { 1.0_f32 } else { 0.0_f32 })
        .collect();
    let (sigma_gemme, has_gemme_var) = compute_row_centered_weighted_rms_scale_with_var(
        &gemme_mat,
        fusion_cfg.rms_eps,
        fusion_cfg.rms_min_scale,
        Some(&gemme_weights),
    );
    if !has_gemme_var {
        return s_evo;
    }

    let neff = f64::from(msa.tier_neff);
    let neff_mid = f64::from(fusion_cfg.fusion_gemme_neff_mid).max(1.0e-12_f64);
    let depth_factor = neff / (neff + neff_mid);
    let p_gap = if fusion_cfg.fusion_gemme_gap_power.is_finite() {
        f64::from(fusion_cfg.fusion_gemme_gap_power)
    } else {
        0.0_f64
    };
    let inv_sgemme = sigma_gemme.recip();

    let mut u_msa = vec![[0.0_f32; NUM_AA_CHANNELS]; seq_len];
    for i in 0..seq_len {
        if site_has_gemme[i] {
            let g_i = msa
                .tier_scalars
                .and_then(|sc| sc.get(i * NUM_TIER_SCALAR_CHANNELS + 2).copied())
                .filter(|v| v.is_finite())
                .map_or(0.0_f64, |v| f64::from(v.clamp(0.0_f32, 1.0_f32)));
            let gap_factor = if p_gap <= 0.0_f64 {
                1.0_f64
            } else {
                (1.0_f64 - g_i).powf(p_gap)
            };
            #[expect(
                clippy::cast_possible_truncation,
                reason = "a_gemme is clamped to [0.0, 1.0] before casting to f32"
            )]
            let a_gemme = (alpha_max * depth_factor * gap_factor).clamp(0.0, 1.0) as f32;
            let one_minus_a = 1.0_f32 - a_gemme;
            for a in 0..NUM_AA_CHANNELS {
                u_msa[i][a] =
                    one_minus_a.mul_add(s_evo[i][a], a_gemme * (gemme_mat[i][a] * inv_sgemme));
            }
        } else {
            u_msa[i] = s_evo[i];
        }
    }

    let (sigma_umsa, has_umsa_var) = compute_row_centered_weighted_rms_scale_with_var(
        &u_msa,
        fusion_cfg.rms_eps,
        fusion_cfg.rms_min_scale,
        Some(evo_site_weights),
    );
    if !has_umsa_var {
        return s_evo;
    }
    let inv_umsa = sigma_umsa.recip();
    for row in &mut u_msa {
        for v in row.iter_mut() {
            *v *= inv_umsa;
        }
    }
    u_msa
}

fn resolve_fused_seq_len(
    struct3d: Option<&Pvvep05TowerOutput>,
    evo: Option<&Pvvep05TowerOutput>,
) -> Result<usize, PvvepError> {
    match (struct3d, evo) {
        (Some(s), Some(e)) => {
            if s.seq_len != e.seq_len {
                return Err(PvvepError::InvalidDimensions(
                    "struct3d and evo tower seq_len mismatch",
                ));
            }
            Ok(s.seq_len)
        }
        (Some(s), None) => Ok(s.seq_len),
        (None, Some(e)) => Ok(e.seq_len),
        (None, None) => Err(PvvepError::TowerNotPresent(
            "at least one of Struct3dTowerV3 or EvoTowerV4",
        )),
    }
}

fn combine_unified_pillars(
    seq_len: usize,
    s_3d_tilde: Option<&[[f32; NUM_AA_CHANNELS]]>,
    s_msa_tilde: Option<&[[f32; NUM_AA_CHANNELS]]>,
    alpha_3d: &[f32],
    beta_evo: &[f32],
) -> Vec<[f32; NUM_AA_CHANNELS]> {
    let mut fused_single_de = vec![[0.0_f32; NUM_AA_CHANNELS]; seq_len];
    if let Some(s3) = s_3d_tilde {
        for i in 0..seq_len {
            let a_w = alpha_3d[i];
            if a_w == 0.0_f32 {
                continue;
            }
            for a in 0..NUM_AA_CHANNELS {
                fused_single_de[i][a] = a_w.mul_add(s3[i][a], fused_single_de[i][a]);
            }
        }
    }
    if let Some(sm) = s_msa_tilde {
        for i in 0..seq_len {
            let b_w = beta_evo[i];
            if b_w == 0.0_f32 {
                continue;
            }
            for a in 0..NUM_AA_CHANNELS {
                fused_single_de[i][a] = b_w.mul_add(sm[i][a], fused_single_de[i][a]);
            }
        }
    }
    fused_single_de
}

/// Fuses optional `Struct3dTowerV3` (+ analytical `Phys ΔΔG`) and `EvoTowerV4` (+ analytical
/// `prod_gemme`) outputs via canonical row-centered unit-RMS 3-pillar fusion and NaN-safe AF2
/// packing + MSA IC gating (`INV-V50-FUSION-3`).
pub fn fuse_pvvep05_towers(
    struct3d: Option<Pvvep05TowerOutput>,
    evo: Option<Pvvep05TowerOutput>,
    wt_aa_u8: &[u8],
    input: &Pvvep05ProteinInput<'_>,
    fusion_cfg: Pvvep05FusionConfig,
) -> Result<Pvvep05FusedOutput, PvvepError> {
    let seq_len = resolve_fused_seq_len(struct3d.as_ref(), evo.as_ref())?;
    let (c_3d, coord_valid) =
        compute_s3d_c3d_site_weights(seq_len, input, fusion_cfg.fusion_afdb_pack_k);
    let evo_site_weights: Vec<f32> = input.evo_msa.map_or_else(
        || vec![0.0_f32; seq_len],
        |m| {
            (0..seq_len)
                .map(|i| {
                    if m.has_msa_col.get(i).copied().unwrap_or(false) {
                        1.0_f32
                    } else {
                        0.0_f32
                    }
                })
                .collect()
        },
    );

    let struct3d_cond_logits = struct3d
        .as_ref()
        .map(|s| compute_pvvep05_tower_cond_logits(s, wt_aa_u8));
    let evo_cond_logits = evo
        .as_ref()
        .map(|e| compute_pvvep05_tower_cond_logits(e, wt_aa_u8));

    let sigma_3d = struct3d_cond_logits.as_deref().map(|cond| {
        compute_row_centered_weighted_rms_scale(
            cond,
            fusion_cfg.rms_eps,
            fusion_cfg.rms_min_scale,
            Some(&c_3d),
        )
    });
    let sigma_evo = evo_cond_logits.as_deref().map(|cond| {
        compute_row_centered_weighted_rms_scale(
            cond,
            fusion_cfg.rms_eps,
            fusion_cfg.rms_min_scale,
            Some(&evo_site_weights),
        )
    });

    let (alpha_3d, beta_evo) = match (&struct3d, &evo) {
        (Some(_), None) => (vec![1.0_f32; seq_len], vec![0.0_f32; seq_len]),
        (None, Some(_)) => (vec![0.0_f32; seq_len], vec![1.0_f32; seq_len]),
        (Some(_), Some(_)) => {
            let (has_msa, n_eff_full, has_msa_col) =
                input.evo_msa.map_or((false, 0.0_f32, None), |m| {
                    let has_any_msa = m.tier_neff.is_finite()
                        && m.tier_neff > 0.0_f32
                        && m.has_msa_col.iter().any(|&v| v);
                    (has_any_msa, m.tier_neff, Some(m.has_msa_col))
                });
            let shell_cons = compute_v5_shell_conservation(seq_len, input.evo_msa.as_ref());
            compute_v5_c3d_gated_additive_cons_weights(
                seq_len,
                &c_3d,
                &shell_cons,
                has_msa_col,
                n_eff_full,
                has_msa,
                fusion_cfg,
            )
        }
        (None, None) => unreachable!(),
    };

    let s_3d_tilde = struct3d_cond_logits
        .as_deref()
        .zip(sigma_3d)
        .map(|(cond, sig)| {
            build_unified_3d_pillar(cond, sig, wt_aa_u8, &c_3d, &coord_valid, input, fusion_cfg)
        });
    let s_msa_tilde = evo_cond_logits
        .as_deref()
        .zip(sigma_evo)
        .map(|(cond, sig)| {
            build_unified_msa_pillar(cond, sig, wt_aa_u8, &evo_site_weights, input, fusion_cfg)
        });
    let fused_single_de = combine_unified_pillars(
        seq_len,
        s_3d_tilde.as_deref(),
        s_msa_tilde.as_deref(),
        &alpha_3d,
        &beta_evo,
    );

    Ok(Pvvep05FusedOutput {
        seq_len,
        rms_min_scale: fusion_cfg.rms_min_scale,
        indel_reg_policy: fusion_cfg.indel_reg_policy,
        default_indel_mode: fusion_cfg.default_indel_mode,
        struct3d,
        evo,
        sigma_3d,
        sigma_evo,
        alpha_3d,
        beta_evo,
        s_3d_tilde,
        s_msa_tilde,
        fused_single_de,
        cached_wt_aa: wt_aa_u8.to_vec(),
        struct3d_cond_logits,
        evo_cond_logits,
    })
}

/// High-level one-call `PVVEP05` dual-tower inference & 5-shell `C3dGatedAdditiveCons` late fusion.
pub fn infer_pvvep05(
    weights: &Pvvep05WeightsView<'_>,
    input: &Pvvep05ProteinInput<'_>,
    wt_aa_u8: &[u8],
    scratch: &mut Pvvep05Scratch,
) -> Result<Pvvep05FusedOutput, PvvepError> {
    let cfg = weights.config();
    let has_3d_input = input
        .struct_3d
        .is_some_and(|s| s.coord_mask.iter().any(|&m| m));
    let has_msa_input = input
        .evo_msa
        .is_some_and(|m| m.tier_neff.is_finite() && m.tier_neff > 0.0_f32);

    let (want_3d, want_evo) = match input.regime_override {
        Some(PvvepModalityRegime::Struct3dOnly) => (cfg.has_struct3d(), false),
        Some(PvvepModalityRegime::MsaOnly) => (false, cfg.has_evo()),
        Some(PvvepModalityRegime::Dual3dMsa) => (cfg.has_struct3d(), cfg.has_evo()),
        None => {
            let run_3d = cfg.has_struct3d() && (has_3d_input || !cfg.has_evo());
            let run_evo = cfg.has_evo() && (has_msa_input || !run_3d);
            (run_3d, run_evo)
        }
    };

    let s3d_out = if want_3d {
        Some(run_pvvep05_struct3d_forward(weights, input, scratch)?)
    } else {
        None
    };
    let evo_out = if want_evo {
        Some(run_pvvep05_evo_forward(
            weights,
            input,
            Some(wt_aa_u8),
            scratch,
        )?)
    } else {
        None
    };

    fuse_pvvep05_towers(s3d_out, evo_out, wt_aa_u8, input, cfg.fusion)
}

// ---------------------------------------------------------------------------
// Single-Mutant, Exact Multi-Mutant (Local J + Hopfield) & S2 Indel Scorer
// ---------------------------------------------------------------------------

fn single_delta_e_from_cond_logits(
    cond: &[[f32; NUM_AA_CHANNELS]],
    wt_aa_u8: &[u8],
) -> Vec<[f32; NUM_AA_CHANNELS]> {
    let l = cond.len();
    let mut delta_e = vec![[0.0_f32; NUM_AA_CHANNELS]; l];
    for (i, (de_row, c_row)) in delta_e.iter_mut().zip(cond).enumerate().take(l) {
        let wt_i = wt_aa_u8.get(i).copied().unwrap_or(20);
        if usize::from(wt_i) >= NUM_AA_CHANNELS {
            continue;
        }
        let wt_val = c_row[usize::from(wt_i)];
        for a in 0..NUM_AA_CHANNELS {
            de_row[a] = c_row[a] - wt_val;
        }
    }
    delta_e
}

/// Exact single-tower single-mutant `ΔE[i, a] = cond[i, a] - cond[i, wt_i]` including local
/// `J_ij` AND Global Rank-8 Hopfield mode (`delta_e[i, wt_i] == 0.0`).
#[must_use]
pub fn score_pvvep05_tower_single_delta_e(
    tower: &Pvvep05TowerOutput,
    wt_aa_u8: &[u8],
) -> Vec<[f32; NUM_AA_CHANNELS]> {
    let cond = compute_pvvep05_tower_cond_logits(tower, wt_aa_u8);
    single_delta_e_from_cond_logits(&cond, wt_aa_u8)
}

/// Returns a zero-copy borrow of the precomputed hierarchical 3-pillar fused single-mutant score
/// matrix `[L, 20]` (`INV-V50-FUSION-3`).
#[inline]
#[must_use]
pub fn score_pvvep05_single_mutant(fused: &Pvvep05FusedOutput) -> &[[f32; NUM_AA_CHANNELS]] {
    &fused.fused_single_de
}

fn tower_multi_mutant_epistasis_f64(
    tower: &Pvvep05TowerOutput,
    sigma: f32,
    rms_min_scale: f32,
    site_weights: Option<&[f32]>,
    wt_aa_u8: &[u8],
    dedup: &[(usize, u8)],
) -> f64 {
    let k = tower.k_neighbors;
    let inv_sigma = 1.0_f64 / f64::from(sigma.max(rms_min_scale));
    let weight_at = |pos: usize| site_weights.map_or(1.0_f64, |w| f64::from(w[pos]));
    let mut epistasis = 0.0_f64;

    // Local Potts pairwise epistasis (symmetric midpoint weight w_ij = 0.5*(w_i + w_j))
    for &(pos_i, m_i_u8) in dedup {
        let w_i_u8 = wt_aa_u8.get(pos_i).copied().unwrap_or(20);
        if usize::from(w_i_u8) >= NUM_AA_CHANNELS {
            continue;
        }
        let w_i = usize::from(w_i_u8);
        let m_i = usize::from(m_i_u8);
        let alpha_i = weight_at(pos_i);
        let row_e = pos_i * k;
        for s in 0..k {
            if !tower.graph.edge_mask[row_e + s] {
                continue;
            }
            let pos_j = tower.graph.nbr_idx[row_e + s] as usize;
            let Some(&(_, m_j_u8)) = dedup.iter().find(|&&(p, _)| p == pos_j) else {
                continue;
            };
            let w_j_u8 = wt_aa_u8.get(pos_j).copied().unwrap_or(20);
            if usize::from(w_j_u8) >= NUM_AA_CHANNELS {
                continue;
            }
            let w_j = usize::from(w_j_u8);
            let m_j = usize::from(m_j_u8);
            let w_ij = f64::midpoint(alpha_i, weight_at(pos_j));
            if w_ij == 0.0_f64 {
                continue;
            }
            let j_base = (row_e + s) * 400;
            let d_ep = f64::from(tower.j_ij[j_base + m_i * 20 + m_j])
                - f64::from(tower.j_ij[j_base + m_i * 20 + w_j])
                - f64::from(tower.j_ij[j_base + w_i * 20 + m_j])
                + f64::from(tower.j_ij[j_base + w_i * 20 + w_j]);
            epistasis += w_ij * (d_ep * inv_sigma);
        }
    }
    let mut total = 0.5_f64 * epistasis;

    // Exact O(|M| * R) weighted Global Hopfield pairwise epistasis:
    // sum_{p<q} 0.5*(w_p+w_q) * sum_m gamma_m * dW_p * dW_q
    // = 0.5 * sum_m gamma_m * [ (sum_p w_p dW_p)(sum_q dW_q) - sum_p w_p dW_p^2 ]
    if let Some(hop) = &tower.hopfield
        && dedup.len() >= 2
    {
        let r = hop.rank;
        let mut hop_epi = 0.0_f64;
        for m in 0..r {
            let mut dw_sum = 0.0_f64;
            let mut w_dw_sum = 0.0_f64;
            let mut w_dw_sq_sum = 0.0_f64;
            for &(pos, alt_u8) in dedup {
                let wt_u8 = wt_aa_u8.get(pos).copied().unwrap_or(20);
                if usize::from(wt_u8) >= NUM_AA_CHANNELS || usize::from(alt_u8) >= NUM_AA_CHANNELS {
                    continue;
                }
                let w_p = weight_at(pos);
                let dw = f64::from(hop.w[(pos * NUM_AA_CHANNELS + usize::from(alt_u8)) * r + m])
                    - f64::from(hop.w[(pos * NUM_AA_CHANNELS + usize::from(wt_u8)) * r + m]);
                dw_sum += dw;
                w_dw_sum += w_p * dw;
                w_dw_sq_sum += w_p * dw * dw;
            }
            hop_epi += f64::from(hop.gamma_eff[m]) * (w_dw_sum * dw_sum - w_dw_sq_sum);
        }
        total += 0.5_f64 * hop_epi * inv_sigma;
    }

    total
}

/// Exact single-tower unscaled multi-mutant `ΔE` (local `J_ij` + exact `O(|M| * R)` Global Hopfield)
/// matching `export_pvvep.py::numpy_pvvep05_multi_mutant_delta_e` bit-for-bit.
#[must_use]
pub fn score_pvvep05_tower_multi_mutant_unscaled(
    tower: &Pvvep05TowerOutput,
    wt_aa_u8: &[u8],
    mutations: &[(usize, u8)],
) -> f64 {
    if mutations.is_empty() {
        return 0.0;
    }
    let mut dedup: Vec<(usize, u8)> = Vec::with_capacity(mutations.len());
    for &(pos, aa) in mutations {
        if pos >= tower.seq_len
            || usize::from(aa) >= NUM_AA_CHANNELS
            || usize::from(wt_aa_u8.get(pos).copied().unwrap_or(20)) >= NUM_AA_CHANNELS
            || wt_aa_u8[pos] == aa
        {
            continue;
        }
        if let Some(existing) = dedup.iter_mut().find(|(p, _)| *p == pos) {
            existing.1 = aa;
        } else {
            dedup.push((pos, aa));
        }
    }
    if dedup.is_empty() {
        return 0.0;
    }
    let cond = compute_pvvep05_tower_cond_logits(tower, wt_aa_u8);
    let mut total = 0.0_f64;
    for &(pos, aa) in &dedup {
        total += f64::from(cond[pos][usize::from(aa)])
            - f64::from(cond[pos][usize::from(wt_aa_u8[pos])]);
    }
    if dedup.len() == 1 {
        return total;
    }
    total + tower_multi_mutant_epistasis_f64(tower, 1.0_f32, 1.0_f32, None, wt_aa_u8, &dedup)
}

/// Exact fused multi-mutant Potts + Global Hopfield scorer for arbitrary `D1, D2, D3, D4, D5+`
/// edits (`INV-V50-FUSION-3`): sums `fused.fused_single_de[pos][alt]` PLUS un-diluted Potts
/// pairwise cross-terms from `J_ij^{3D}` (weighted by `alpha_3d / sigma_3d`) and `J_ij^{evo}`
/// (weighted by `beta_evo / sigma_evo`).
#[must_use]
pub fn score_pvvep05_multi_mutant(
    fused: &Pvvep05FusedOutput,
    wt_aa_u8: &[u8],
    mutations: &[(usize, u8)],
) -> f64 {
    if mutations.is_empty() {
        return 0.0;
    }
    let mut dedup: Vec<(usize, u8)> = Vec::with_capacity(mutations.len());
    for &(pos, aa) in mutations {
        if pos >= fused.seq_len
            || usize::from(aa) >= NUM_AA_CHANNELS
            || usize::from(wt_aa_u8.get(pos).copied().unwrap_or(20)) >= NUM_AA_CHANNELS
            || wt_aa_u8[pos] == aa
        {
            continue;
        }
        if let Some(existing) = dedup.iter_mut().find(|(p, _)| *p == pos) {
            existing.1 = aa;
        } else {
            dedup.push((pos, aa));
        }
    }
    if dedup.is_empty() {
        return 0.0;
    }

    let mut total = 0.0_f64;
    for &(pos, aa) in &dedup {
        total += f64::from(fused.fused_single_de[pos][usize::from(aa)]);
    }
    if dedup.len() == 1 {
        return total;
    }

    if let (Some(s3d), Some(sig)) = (&fused.struct3d, fused.sigma_3d) {
        total += tower_multi_mutant_epistasis_f64(
            s3d,
            sig,
            fused.rms_min_scale,
            Some(&fused.alpha_3d),
            wt_aa_u8,
            &dedup,
        );
    }
    if let (Some(evo), Some(sig)) = (&fused.evo, fused.sigma_evo) {
        total += tower_multi_mutant_epistasis_f64(
            evo,
            sig,
            fused.rms_min_scale,
            Some(&fused.beta_evo),
            wt_aa_u8,
            &dedup,
        );
    }
    total
}

#[inline]
fn log_softmax_20_f64(logits: &[f32; NUM_AA_CHANNELS]) -> [f64; NUM_AA_CHANNELS] {
    let mut max_v = f64::NEG_INFINITY;
    for &x in logits {
        let xf = f64::from(x);
        if xf > max_v {
            max_v = xf;
        }
    }
    if !max_v.is_finite() {
        return [-(NUM_AA_CHANNELS as f64).ln(); NUM_AA_CHANNELS];
    }
    let mut sum_exp = 0.0_f64;
    for &x in logits {
        sum_exp += (f64::from(x) - max_v).exp();
    }
    let lse = max_v + sum_exp.ln();
    let mut out = [0.0_f64; NUM_AA_CHANNELS];
    for a in 0..NUM_AA_CHANNELS {
        out[a] = f64::from(logits[a]) - lse;
    }
    out
}

#[derive(Copy, Clone)]
struct S2TowerSpanCtx<'a> {
    tower: &'a Pvvep05TowerOutput,
    sigma: f32,
    rms_min_scale: f32,
    site_weights: &'a [f32],
    wt_aa_u8: &'a [u8],
}

/// `S2` exact weighted deletion span score with `D->M` close & exact `O(|D|*R)` Hopfield span
/// removal (`export_pvvep.py::_score_pvvep05_tower_deletion_span`).
fn score_tower_deletion_span_s2_f64(
    ctx: S2TowerSpanCtx<'_>,
    hop_s_tot: Option<&[f64]>,
    del_s: usize,
    del_e: usize,
) -> f64 {
    let tower = ctx.tower;
    let seq_len = tower.seq_len;
    let k = tower.k_neighbors;
    let inv_sigma = 1.0_f64 / f64::from(ctx.sigma.max(ctx.rms_min_scale));
    let mut del_hmm_ll = 0.0_f64;
    let mut potts_e_sum = 0.0_f64;
    let mut internal_j_sum = 0.0_f64;

    for i in del_s..del_e {
        let w_i = f64::from(ctx.site_weights[i]);
        if w_i != 0.0_f64 {
            let hmm_logit = if i == del_s {
                f64::from(tower.indel_hmm_logits[i][0])
            } else {
                f64::from(tower.indel_hmm_logits[i][1])
            };
            del_hmm_ll += w_i * log_sigmoid_f64(hmm_logit);
        }

        let wt_i = ctx.wt_aa_u8.get(i).copied().unwrap_or(20);
        if usize::from(wt_i) >= NUM_AA_CHANNELS {
            continue;
        }
        let wi = usize::from(wt_i);
        potts_e_sum += w_i * f64::from(tower.h_i[i][wi]);
        let row_e = i * k;
        for s in 0..k {
            if !tower.graph.edge_mask[row_e + s] {
                continue;
            }
            let j = tower.graph.nbr_idx[row_e + s] as usize;
            if j >= seq_len {
                continue;
            }
            let wt_j = ctx.wt_aa_u8.get(j).copied().unwrap_or(20);
            if usize::from(wt_j) >= NUM_AA_CHANNELS {
                continue;
            }
            let j_val = f64::from(tower.j_ij[(row_e + s) * 400 + wi * 20 + usize::from(wt_j)]);
            if j >= del_s && j < del_e {
                let w_ij = f64::midpoint(w_i, f64::from(ctx.site_weights[j]));
                potts_e_sum += w_ij * j_val;
                internal_j_sum += w_ij * j_val;
            } else {
                potts_e_sum += w_i * j_val;
            }
        }
    }

    if del_e < seq_len {
        let w_e = f64::from(ctx.site_weights[del_e]);
        if w_e != 0.0_f64 {
            del_hmm_ll += w_e * log_sigmoid_f64(-f64::from(tower.indel_hmm_logits[del_e][1]));
        }
    }

    let mut hop_rem = 0.0_f64;
    if let (Some(hop), Some(s_tot)) = (&tower.hopfield, hop_s_tot) {
        let r = hop.rank;
        for (m, &s_m) in s_tot.iter().enumerate().take(r) {
            let mut d_m = 0.0_f64;
            let mut wd_m = 0.0_f64;
            let mut qw_m = 0.0_f64;
            for i in del_s..del_e {
                let wt_i = ctx.wt_aa_u8.get(i).copied().unwrap_or(20);
                if usize::from(wt_i) >= NUM_AA_CHANNELS {
                    continue;
                }
                let wi = f64::from(hop.w[(i * NUM_AA_CHANNELS + usize::from(wt_i)) * r + m]);
                let sw = f64::from(ctx.site_weights[i]);
                d_m += wi;
                wd_m += sw * wi;
                qw_m += sw * wi * wi;
            }
            hop_rem +=
                f64::from(hop.gamma_eff[m]) * (wd_m * s_m - 0.5_f64 * wd_m * d_m - 0.5_f64 * qw_m);
        }
    }

    del_hmm_ll - (potts_e_sum - 0.5_f64 * internal_j_sum + hop_rem) * inv_sigma
}

/// `S2` insertion span score with exact zero-sum centered insertion log-odds & junction WT energy
/// (`export_pvvep.py::_score_pvvep05_tower_insertion_span`).
fn score_tower_insertion_span_s2_f64(
    ctx: S2TowerSpanCtx<'_>,
    cond_logits: &[[f32; NUM_AA_CHANNELS]],
    prefix: usize,
    ins_aa: &[u8],
) -> f64 {
    let tower = ctx.tower;
    let l = tower.seq_len;
    let ins_len = ins_aa.len();
    if l == 0 || ins_len == 0 {
        return 0.0;
    }
    let left = prefix.saturating_sub(1).min(l - 1);
    let right = prefix.min(l - 1);
    let w_junc = f64::midpoint(
        f64::from(ctx.site_weights[left]),
        f64::from(ctx.site_weights[right]),
    );
    if w_junc == 0.0_f64 {
        return 0.0;
    }

    let logit_mi = f64::from(tower.indel_hmm_logits[left][2]);
    let logit_ii = f64::from(tower.indel_hmm_logits[left][3]);
    let trans_ll = log_sigmoid_f64(logit_mi)
        + ((ins_len - 1) as f64) * log_sigmoid_f64(logit_ii)
        + log_sigmoid_f64(-logit_ii);

    let log_probs = log_softmax_20_f64(&tower.ins_aa_logits[left]);
    let mean_lp: f64 = log_probs.iter().sum::<f64>() * (1.0_f64 / 20.0_f64);
    let mut emit_ll = 0.0_f64;
    for &a_u8 in ins_aa {
        let a = usize::from(a_u8);
        if a < NUM_AA_CHANNELS {
            emit_ll += log_probs[a] - mean_lp;
        }
    }

    let wt_left = usize::from(ctx.wt_aa_u8.get(left).copied().unwrap_or(20));
    let e_left = if wt_left < NUM_AA_CHANNELS {
        f64::from(cond_logits[left][wt_left])
    } else {
        0.0_f64
    };
    let e_right = if right == left {
        e_left
    } else {
        let wt_right = usize::from(ctx.wt_aa_u8.get(right).copied().unwrap_or(20));
        if wt_right < NUM_AA_CHANNELS {
            f64::from(cond_logits[right][wt_right])
        } else {
            0.0_f64
        }
    };
    let inv_sigma = 1.0_f64 / f64::from(ctx.sigma.max(ctx.rms_min_scale));
    let e_junc_norm = f64::midpoint(e_left, e_right) * inv_sigma;
    w_junc * (trans_ll + emit_ll - e_junc_norm)
}

fn compute_hopfield_s_tot_f64(hop: &HopfieldGlobalMode, wt_aa_u8: &[u8]) -> Vec<f64> {
    let r = hop.rank;
    let mut s_tot = vec![0.0_f64; r];
    for i in 0..hop.seq_len {
        let wt_i = wt_aa_u8.get(i).copied().unwrap_or(20);
        if usize::from(wt_i) >= NUM_AA_CHANNELS {
            continue;
        }
        let base = (i * NUM_AA_CHANNELS + usize::from(wt_i)) * r;
        for m in 0..r {
            s_tot[m] += f64::from(hop.w[base + m]);
        }
    }
    s_tot
}

fn boltzmann_log_mean_exp_f64(cand_scores: &[f64], beta: f64) -> f64 {
    if cand_scores.is_empty() {
        return 0.0;
    }
    let mut m_max = f64::NEG_INFINITY;
    for &s in cand_scores {
        let scaled = beta * s;
        if scaled > m_max {
            m_max = scaled;
        }
    }
    let sum_exp: f64 = cand_scores.iter().map(|&s| (beta * s - m_max).exp()).sum();
    let mean_exp = sum_exp / (cand_scores.len() as f64);
    (m_max + mean_exp.ln()) / beta
}

fn ascii_to_aa_u8(ch: u8) -> u8 {
    crate::types::Residue::from_ascii(ch.to_ascii_uppercase())
        .map_or(20u8, crate::types::Residue::as_u8)
}

struct S2FusedIndelCaches {
    s3d_hop_s: Option<Vec<f64>>,
    evo_hop_s: Option<Vec<f64>>,
    s3d_cond: Option<Vec<[f32; NUM_AA_CHANNELS]>>,
    evo_cond: Option<Vec<[f32; NUM_AA_CHANNELS]>>,
}

impl S2FusedIndelCaches {
    fn build(fused: &Pvvep05FusedOutput, wt_aa_u8: &[u8], need_ins: bool) -> Self {
        Self {
            s3d_hop_s: fused
                .struct3d
                .as_ref()
                .and_then(|t| t.hopfield.as_ref())
                .map(|h| compute_hopfield_s_tot_f64(h, wt_aa_u8)),
            evo_hop_s: fused
                .evo
                .as_ref()
                .and_then(|t| t.hopfield.as_ref())
                .map(|h| compute_hopfield_s_tot_f64(h, wt_aa_u8)),
            s3d_cond: need_ins
                .then(|| {
                    fused
                        .struct3d
                        .as_ref()
                        .map(|t| compute_pvvep05_tower_cond_logits(t, wt_aa_u8))
                })
                .flatten(),
            evo_cond: need_ins
                .then(|| {
                    fused
                        .evo
                        .as_ref()
                        .map(|t| compute_pvvep05_tower_cond_logits(t, wt_aa_u8))
                })
                .flatten(),
        }
    }

    fn eval_del(&self, fused: &Pvvep05FusedOutput, wt_aa_u8: &[u8], ds: usize, de: usize) -> f64 {
        let mut sc = 0.0_f64;
        if let (Some(tower), Some(sigma)) = (&fused.struct3d, fused.sigma_3d) {
            let ctx = S2TowerSpanCtx {
                tower,
                sigma,
                rms_min_scale: fused.rms_min_scale,
                site_weights: &fused.alpha_3d,
                wt_aa_u8,
            };
            sc += score_tower_deletion_span_s2_f64(ctx, self.s3d_hop_s.as_deref(), ds, de);
        }
        if let (Some(tower), Some(sigma)) = (&fused.evo, fused.sigma_evo) {
            let ctx = S2TowerSpanCtx {
                tower,
                sigma,
                rms_min_scale: fused.rms_min_scale,
                site_weights: &fused.beta_evo,
                wt_aa_u8,
            };
            sc += score_tower_deletion_span_s2_f64(ctx, self.evo_hop_s.as_deref(), ds, de);
        }
        sc
    }

    fn eval_ins(
        &self,
        fused: &Pvvep05FusedOutput,
        wt_aa_u8: &[u8],
        pref: usize,
        ins_slice: &[u8],
    ) -> f64 {
        let mut sc = 0.0_f64;
        if let (Some(tower), Some(cond), Some(sigma)) =
            (&fused.struct3d, self.s3d_cond.as_deref(), fused.sigma_3d)
        {
            let ctx = S2TowerSpanCtx {
                tower,
                sigma,
                rms_min_scale: fused.rms_min_scale,
                site_weights: &fused.alpha_3d,
                wt_aa_u8,
            };
            sc += score_tower_insertion_span_s2_f64(ctx, cond, pref, ins_slice);
        }
        if let (Some(tower), Some(cond), Some(sigma)) =
            (&fused.evo, self.evo_cond.as_deref(), fused.sigma_evo)
        {
            let ctx = S2TowerSpanCtx {
                tower,
                sigma,
                rms_min_scale: fused.rms_min_scale,
                site_weights: &fused.beta_evo,
                wt_aa_u8,
            };
            sc += score_tower_insertion_span_s2_f64(ctx, cond, pref, ins_slice);
        }
        sc
    }
}

fn score_s2_deletion_marginalized(
    fused: &Pvvep05FusedOutput,
    caches: &S2FusedIndelCaches,
    wt_aa_u8: &[u8],
    single_delta_e: &[[f32; NUM_AA_CHANNELS]],
    span: (usize, usize),
    reg: (u8, f64),
) -> f64 {
    let (ds0, de0) = span;
    let (half_window, beta) = reg;
    let l = fused.seq_len;
    let radius = isize::from(half_window);
    let mut cand_scores = Vec::with_capacity(usize::from(half_window) * 2 + 1);
    for delta in -radius..=radius {
        let (Some(ds), Some(de)) = (ds0.checked_add_signed(delta), de0.checked_add_signed(delta))
        else {
            continue;
        };
        if de > l {
            continue;
        }
        let mut sub_cost = 0.0_f64;
        if delta > 0 {
            #[expect(clippy::cast_sign_loss, reason = "delta > 0 checked immediately above")]
            let shift = delta as usize;
            for t in 0..shift {
                let pos = ds0 + t;
                let alt_aa = usize::from(wt_aa_u8[de0 + t]);
                if alt_aa < NUM_AA_CHANNELS && usize::from(wt_aa_u8[pos]) != alt_aa {
                    sub_cost += f64::from(single_delta_e[pos][alt_aa]);
                }
            }
        } else if delta < 0 {
            #[expect(
                clippy::cast_sign_loss,
                reason = "-delta > 0 checked immediately above"
            )]
            let k_sh = (-delta) as usize;
            for t in 0..k_sh {
                let pos = de0 - k_sh + t;
                let alt_aa = usize::from(wt_aa_u8[ds0 - k_sh + t]);
                if alt_aa < NUM_AA_CHANNELS && usize::from(wt_aa_u8[pos]) != alt_aa {
                    sub_cost += f64::from(single_delta_e[pos][alt_aa]);
                }
            }
        }
        cand_scores.push(caches.eval_del(fused, wt_aa_u8, ds, de) + sub_cost);
    }
    boltzmann_log_mean_exp_f64(&cand_scores, beta)
}

fn score_s2_insertion_marginalized(
    fused: &Pvvep05FusedOutput,
    caches: &S2FusedIndelCaches,
    wt_aa_u8: &[u8],
    single_delta_e: &[[f32; NUM_AA_CHANNELS]],
    ds0: usize,
    ins_aa: &[u8],
    reg: (u8, f64),
) -> f64 {
    let (half_window, beta) = reg;
    let l = fused.seq_len;
    let ins_len = ins_aa.len();
    let radius = isize::from(half_window);
    let mut mut_aa = Vec::with_capacity(l + ins_len);
    mut_aa.extend_from_slice(&wt_aa_u8[..ds0]);
    mut_aa.extend_from_slice(ins_aa);
    mut_aa.extend_from_slice(&wt_aa_u8[ds0..l]);

    let mut cand_scores = Vec::with_capacity(usize::from(half_window) * 2 + 1);
    for delta in -radius..=radius {
        let Some(p) = ds0.checked_add_signed(delta) else {
            continue;
        };
        if p > l {
            continue;
        }
        let mut sub_cost = 0.0_f64;
        if delta > 0 {
            #[expect(clippy::cast_sign_loss, reason = "delta > 0 checked immediately above")]
            let shift = delta as usize;
            for t in 0..shift {
                let pos = ds0 + t;
                let alt_aa = usize::from(mut_aa[ds0 + t]);
                if alt_aa < NUM_AA_CHANNELS && usize::from(wt_aa_u8[pos]) != alt_aa {
                    sub_cost += f64::from(single_delta_e[pos][alt_aa]);
                }
            }
        } else if delta < 0 {
            #[expect(
                clippy::cast_sign_loss,
                reason = "-delta > 0 checked immediately above"
            )]
            let k_sh = (-delta) as usize;
            for t in 0..k_sh {
                let pos = ds0 - k_sh + t;
                let alt_aa = usize::from(mut_aa[ds0 - k_sh + ins_len + t]);
                if alt_aa < NUM_AA_CHANNELS && usize::from(wt_aa_u8[pos]) != alt_aa {
                    sub_cost += f64::from(single_delta_e[pos][alt_aa]);
                }
            }
        }
        cand_scores.push(caches.eval_ins(fused, wt_aa_u8, p, &mut_aa[p..p + ins_len]) + sub_cost);
    }
    boltzmann_log_mean_exp_f64(&cand_scores, beta)
}

const UNIFIED_MDI_PROB_MIN: f64 = 1.0e-6;
const UNIFIED_MDI_PROB_MAX: f64 = 1.0 - 1.0e-6;

#[inline]
fn clamped_sigmoid_f64(x: f64) -> f64 {
    let p = if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let ex = x.exp();
        ex / (1.0 + ex)
    };
    p.clamp(UNIFIED_MDI_PROB_MIN, UNIFIED_MDI_PROB_MAX)
}

#[inline]
fn zero_sum_wt_margin_scaled_f64(logits: &[f32; NUM_AA_CHANNELS], sigma_t: f64, aa: usize) -> f64 {
    let mut sum = 0.0_f64;
    for &x in logits {
        sum += f64::from(x);
    }
    let mean = sum * (1.0_f64 / (NUM_AA_CHANNELS as f64));
    (f64::from(logits[aa]) - mean) / sigma_t
}

/// `PVVEP06` `UnifiedMdi` exact single-tower deletion span log-odds (`INV-V60-UNIFIED-SCALE-1`).
fn score_tower_deletion_span_unified_mdi_f64(
    ctx: S2TowerSpanCtx<'_>,
    cond_logits: &[[f32; NUM_AA_CHANNELS]],
    del_s: usize,
    del_e: usize,
) -> f64 {
    let tower = ctx.tower;
    let seq_len = tower.seq_len;
    if seq_len == 0 || del_s >= del_e || del_s >= seq_len {
        return 0.0;
    }
    let del_e = del_e.min(seq_len);
    let k = tower.k_neighbors;
    let sigma_t = f64::from(ctx.sigma.max(ctx.rms_min_scale));

    // 1. Site-weighted HMM transition log-odds vs. WT Match path
    let mut delta_trans = 0.0_f64;
    for i in del_s..del_e {
        let w_i = f64::from(ctx.site_weights[i]);
        if w_i == 0.0_f64 {
            continue;
        }
        let p_md_i = clamped_sigmoid_f64(f64::from(tower.indel_hmm_logits[i][0]));
        let p_mm_i = 1.0_f64 - p_md_i;
        if i == del_s {
            delta_trans += w_i * (p_md_i.ln() - p_mm_i.ln());
        } else {
            let p_dd_i = clamped_sigmoid_f64(f64::from(tower.indel_hmm_logits[i][1]));
            delta_trans += w_i * (p_dd_i.ln() - p_mm_i.ln());
        }
    }
    if del_e < seq_len {
        let w_e = f64::from(ctx.site_weights[del_e]);
        if w_e != 0.0_f64 {
            let p_dd_e = clamped_sigmoid_f64(f64::from(tower.indel_hmm_logits[del_e][1]));
            let p_dm_e = 1.0_f64 - p_dd_e;
            let p_md_e = clamped_sigmoid_f64(f64::from(tower.indel_hmm_logits[del_e][0]));
            let p_mm_e = 1.0_f64 - p_md_e;
            delta_trans += w_e * (p_dm_e.ln() - p_mm_e.ln());
        }
    }

    // 2. Unsaturated zero-sum Potts WT-margin removal + internal-pair double-counting correction
    let mut emit_wt_sum = 0.0_f64;
    let mut internal_j_sum = 0.0_f64;
    for i in del_s..del_e {
        let wt_i = ctx.wt_aa_u8.get(i).copied().unwrap_or(20);
        if usize::from(wt_i) >= NUM_AA_CHANNELS {
            continue;
        }
        let wi = usize::from(wt_i);
        let w_i = f64::from(ctx.site_weights[i]);
        if w_i != 0.0_f64 {
            emit_wt_sum += w_i * zero_sum_wt_margin_scaled_f64(&cond_logits[i], sigma_t, wi);
        }
        let row_e = i * k;
        for s in 0..k {
            if !tower.graph.edge_mask[row_e + s] {
                continue;
            }
            let j = tower.graph.nbr_idx[row_e + s] as usize;
            if j < del_s || j >= del_e || j >= seq_len {
                continue;
            }
            let wt_j = ctx.wt_aa_u8.get(j).copied().unwrap_or(20);
            if usize::from(wt_j) >= NUM_AA_CHANNELS {
                continue;
            }
            let w_ij = f64::midpoint(w_i, f64::from(ctx.site_weights[j]));
            if w_ij == 0.0_f64 {
                continue;
            }
            let j_val = f64::from(tower.j_ij[(row_e + s) * 400 + wi * 20 + usize::from(wt_j)]);
            internal_j_sum += w_ij * j_val;
        }
    }

    // Exact internal-span Hopfield double-counting correction (vanishes on 1-site deletions)
    let mut hop_internal = 0.0_f64;
    if let Some(hop) = &tower.hopfield {
        let r = hop.rank;
        for m in 0..r {
            let mut d_m = 0.0_f64;
            let mut wd_m = 0.0_f64;
            let mut qw_m = 0.0_f64;
            for i in del_s..del_e {
                let wt_i = ctx.wt_aa_u8.get(i).copied().unwrap_or(20);
                if usize::from(wt_i) >= NUM_AA_CHANNELS {
                    continue;
                }
                let wi = f64::from(hop.w[(i * NUM_AA_CHANNELS + usize::from(wt_i)) * r + m]);
                let sw = f64::from(ctx.site_weights[i]);
                d_m += wi;
                wd_m += sw * wi;
                qw_m += sw * wi * wi;
            }
            hop_internal += -0.5_f64 * f64::from(hop.gamma_eff[m]) * (wd_m * d_m - qw_m);
        }
    }

    let delta_emit = -emit_wt_sum + (0.5_f64 * internal_j_sum - hop_internal) / sigma_t;
    delta_trans + delta_emit
}

/// `PVVEP06` `UnifiedMdi` exact single-tower insertion span log-odds (`INV-V60-UNIFIED-SCALE-1`).
fn score_tower_insertion_span_unified_mdi_f64(
    ctx: S2TowerSpanCtx<'_>,
    cond_logits: &[[f32; NUM_AA_CHANNELS]],
    prefix: usize,
    ins_len: usize,
    ins_aa_iter: impl Iterator<Item = u8>,
) -> f64 {
    let tower = ctx.tower;
    let l = tower.seq_len;
    if l == 0 || ins_len == 0 {
        return 0.0;
    }
    let left = prefix.saturating_sub(1).min(l - 1);
    let right = prefix.min(l - 1);
    let w_junc = f64::midpoint(
        f64::from(ctx.site_weights[left]),
        f64::from(ctx.site_weights[right]),
    );
    if w_junc == 0.0_f64 {
        return 0.0;
    }

    let p_md_left = clamped_sigmoid_f64(f64::from(tower.indel_hmm_logits[left][0]));
    let p_mm_left = 1.0_f64 - p_md_left;
    let p_mi_left = clamped_sigmoid_f64(f64::from(tower.indel_hmm_logits[left][2]));
    let p_ii_left = clamped_sigmoid_f64(f64::from(tower.indel_hmm_logits[left][3]));
    let p_im_left = 1.0_f64 - p_ii_left;
    let trans_ll =
        p_mi_left.ln() + ((ins_len - 1) as f64) * p_ii_left.ln() + p_im_left.ln() - p_mm_left.ln();

    let log_probs = log_softmax_20_f64(&tower.ins_aa_logits[left]);
    let mean_lp: f64 = log_probs.iter().sum::<f64>() * (1.0_f64 / 20.0_f64);
    let mut emit_ll = 0.0_f64;
    for a_u8 in ins_aa_iter {
        let a = usize::from(a_u8);
        if a < NUM_AA_CHANNELS {
            emit_ll += log_probs[a] - mean_lp;
        }
    }

    let sigma_t = f64::from(ctx.sigma.max(ctx.rms_min_scale));
    let wt_left = usize::from(ctx.wt_aa_u8.get(left).copied().unwrap_or(20));
    let c_left = if wt_left < NUM_AA_CHANNELS {
        zero_sum_wt_margin_scaled_f64(&cond_logits[left], sigma_t, wt_left)
    } else {
        0.0_f64
    };
    let c_right = if right == left {
        c_left
    } else {
        let wt_right = usize::from(ctx.wt_aa_u8.get(right).copied().unwrap_or(20));
        if wt_right < NUM_AA_CHANNELS {
            zero_sum_wt_margin_scaled_f64(&cond_logits[right], sigma_t, wt_right)
        } else {
            0.0_f64
        }
    };
    let c_junc = f64::midpoint(c_left, c_right);
    w_junc * (trans_ll + emit_ll - c_junc)
}

#[inline]
fn borrow_or_compute_tower_cond_logits<'a>(
    cached_wt_aa: &[u8],
    cached_cond: Option<&'a [[f32; NUM_AA_CHANNELS]]>,
    tower: &Pvvep05TowerOutput,
    wt_aa_u8: &[u8],
) -> Cow<'a, [[f32; NUM_AA_CHANNELS]]> {
    if cached_wt_aa == wt_aa_u8
        && let Some(cond) = cached_cond
        && cond.len() == tower.seq_len
    {
        return Cow::Borrowed(cond);
    }
    Cow::Owned(compute_pvvep05_tower_cond_logits(tower, wt_aa_u8))
}

struct UnifiedMdiTowerViews<'a> {
    s3d: Option<(S2TowerSpanCtx<'a>, Cow<'a, [[f32; NUM_AA_CHANNELS]]>)>,
    evo: Option<(S2TowerSpanCtx<'a>, Cow<'a, [[f32; NUM_AA_CHANNELS]]>)>,
}

impl<'a> UnifiedMdiTowerViews<'a> {
    fn build(fused: &'a Pvvep05FusedOutput, wt_aa_u8: &'a [u8]) -> Self {
        let s3d = match (&fused.struct3d, fused.sigma_3d) {
            (Some(tower), Some(sigma)) => {
                let cond = borrow_or_compute_tower_cond_logits(
                    &fused.cached_wt_aa,
                    fused.struct3d_cond_logits.as_deref(),
                    tower,
                    wt_aa_u8,
                );
                let ctx = S2TowerSpanCtx {
                    tower,
                    sigma,
                    rms_min_scale: fused.rms_min_scale,
                    site_weights: &fused.alpha_3d,
                    wt_aa_u8,
                };
                Some((ctx, cond))
            }
            _ => None,
        };
        let evo = match (&fused.evo, fused.sigma_evo) {
            (Some(tower), Some(sigma)) => {
                let cond = borrow_or_compute_tower_cond_logits(
                    &fused.cached_wt_aa,
                    fused.evo_cond_logits.as_deref(),
                    tower,
                    wt_aa_u8,
                );
                let ctx = S2TowerSpanCtx {
                    tower,
                    sigma,
                    rms_min_scale: fused.rms_min_scale,
                    site_weights: &fused.beta_evo,
                    wt_aa_u8,
                };
                Some((ctx, cond))
            }
            _ => None,
        };
        Self { s3d, evo }
    }

    fn eval_del(&self, ds: usize, de: usize) -> f64 {
        let mut sc = 0.0_f64;
        if let Some((ctx, cond)) = &self.s3d {
            sc += score_tower_deletion_span_unified_mdi_f64(*ctx, cond, ds, de);
        }
        if let Some((ctx, cond)) = &self.evo {
            sc += score_tower_deletion_span_unified_mdi_f64(*ctx, cond, ds, de);
        }
        sc
    }

    fn eval_ins<F>(&self, prefix: usize, ins_len: usize, ins_aa_at: F) -> f64
    where
        F: Fn(usize) -> u8,
    {
        let mut sc = 0.0_f64;
        if let Some((ctx, cond)) = &self.s3d {
            sc += score_tower_insertion_span_unified_mdi_f64(
                *ctx,
                cond,
                prefix,
                ins_len,
                (0..ins_len).map(&ins_aa_at),
            );
        }
        if let Some((ctx, cond)) = &self.evo {
            sc += score_tower_insertion_span_unified_mdi_f64(
                *ctx,
                cond,
                prefix,
                ins_len,
                (0..ins_len).map(&ins_aa_at),
            );
        }
        sc
    }
}

fn score_unified_mdi_deletion_marginalized(
    views: &UnifiedMdiTowerViews<'_>,
    wt_aa_u8: &[u8],
    single_delta_e: &[[f32; NUM_AA_CHANNELS]],
    span: (usize, usize),
    reg: (u8, f64),
) -> f64 {
    let (ds0, de0) = span;
    let (half_window, beta) = reg;
    let l = wt_aa_u8.len();
    let clamped_hw = usize::from(half_window).min(PVVEP05_MAX_INDEL_REG_HALF_WIN);
    let radius = isize::try_from(clamped_hw).unwrap_or(0);
    let mut cand_scores = [0.0_f64; PVVEP05_MAX_INDEL_REG_HALF_WIN * 2 + 1];
    let mut n_cands = 0usize;
    for delta in -radius..=radius {
        let (Some(ds), Some(de)) = (ds0.checked_add_signed(delta), de0.checked_add_signed(delta))
        else {
            continue;
        };
        if de > l {
            continue;
        }
        let mut sub_cost = 0.0_f64;
        if delta > 0 {
            #[expect(clippy::cast_sign_loss, reason = "delta > 0 checked immediately above")]
            let shift = delta as usize;
            for t in 0..shift {
                let pos = ds0 + t;
                let alt_aa = usize::from(wt_aa_u8[de0 + t]);
                if alt_aa < NUM_AA_CHANNELS && usize::from(wt_aa_u8[pos]) != alt_aa {
                    sub_cost += f64::from(single_delta_e[pos][alt_aa]);
                }
            }
        } else if delta < 0 {
            #[expect(
                clippy::cast_sign_loss,
                reason = "-delta > 0 checked immediately above"
            )]
            let k_sh = (-delta) as usize;
            for t in 0..k_sh {
                let pos = de0 - k_sh + t;
                let alt_aa = usize::from(wt_aa_u8[ds0 - k_sh + t]);
                if alt_aa < NUM_AA_CHANNELS && usize::from(wt_aa_u8[pos]) != alt_aa {
                    sub_cost += f64::from(single_delta_e[pos][alt_aa]);
                }
            }
        }
        cand_scores[n_cands] = views.eval_del(ds, de) + sub_cost;
        n_cands += 1;
    }
    boltzmann_log_mean_exp_f64(&cand_scores[..n_cands], beta)
}

fn score_unified_mdi_insertion_marginalized(
    views: &UnifiedMdiTowerViews<'_>,
    wt_aa_u8: &[u8],
    single_delta_e: &[[f32; NUM_AA_CHANNELS]],
    ds0: usize,
    ins_ascii: &[u8],
    reg: (u8, f64),
) -> f64 {
    let (half_window, beta) = reg;
    let l = wt_aa_u8.len();
    let ins_len = ins_ascii.len();
    let clamped_hw = usize::from(half_window).min(PVVEP05_MAX_INDEL_REG_HALF_WIN);
    let radius = isize::try_from(clamped_hw).unwrap_or(0);
    let mut_aa_at = |idx: usize| -> u8 {
        if idx < ds0 {
            wt_aa_u8[idx]
        } else if idx < ds0 + ins_len {
            ascii_to_aa_u8(ins_ascii[idx - ds0])
        } else {
            wt_aa_u8[idx - ins_len]
        }
    };
    let mut cand_scores = [0.0_f64; PVVEP05_MAX_INDEL_REG_HALF_WIN * 2 + 1];
    let mut n_cands = 0usize;
    for delta in -radius..=radius {
        let Some(p) = ds0.checked_add_signed(delta) else {
            continue;
        };
        if p > l {
            continue;
        }
        let mut sub_cost = 0.0_f64;
        if delta > 0 {
            #[expect(clippy::cast_sign_loss, reason = "delta > 0 checked immediately above")]
            let shift = delta as usize;
            for t in 0..shift {
                let pos = ds0 + t;
                let alt_aa = usize::from(mut_aa_at(ds0 + t));
                if alt_aa < NUM_AA_CHANNELS && usize::from(wt_aa_u8[pos]) != alt_aa {
                    sub_cost += f64::from(single_delta_e[pos][alt_aa]);
                }
            }
        } else if delta < 0 {
            #[expect(
                clippy::cast_sign_loss,
                reason = "-delta > 0 checked immediately above"
            )]
            let k_sh = (-delta) as usize;
            for t in 0..k_sh {
                let pos = ds0 - k_sh + t;
                let alt_aa = usize::from(mut_aa_at(ds0 - k_sh + ins_len + t));
                if alt_aa < NUM_AA_CHANNELS && usize::from(wt_aa_u8[pos]) != alt_aa {
                    sub_cost += f64::from(single_delta_e[pos][alt_aa]);
                }
            }
        }
        cand_scores[n_cands] =
            views.eval_ins(p, ins_len, |offset| mut_aa_at(p + offset)) + sub_cost;
        n_cands += 1;
    }
    boltzmann_log_mean_exp_f64(&cand_scores[..n_cands], beta)
}

/// Evaluates a fused `PVVEP06` indel edit at an explicit 0-based `[ds0..de0)` WT deletion span
/// with replacement ASCII residues `ins_ascii` under `INV-V60-UNIFIED-SCALE-1` (`UnifiedMdi`).
///
/// - Exact `0.0` on WT identity (`del_len == 0 && ins_len == 0`).
/// - Equal-length replacements (`del_len == ins_len > 0`) dispatch directly to
///   [`score_pvvep05_multi_mutant`].
/// - Pure deletions and pure insertions marginalize over `(2*R + 1)`-point Boltzmann register
///   shifts (`fused.indel_reg_policy`) with unsaturated zero-sum Potts WT margins, exact
///   internal-span `J_ij` / Hopfield double-counting correction, and zero per-variant heap
///   allocations or full-sequence scans (`0` bolt-on analytical bits).
/// - Mixed `delins` (`del_len != ins_len`, both `> 0`) sums unshifted deletion + insertion.
#[must_use]
pub fn score_pvvep05_indel_edit_span_unified_mdi(
    fused: &Pvvep05FusedOutput,
    wt_aa_u8: &[u8],
    del_span: (usize, usize),
    ins_ascii: &[u8],
) -> f64 {
    let l = fused.seq_len;
    if l == 0 || wt_aa_u8.len() != l {
        return 0.0;
    }
    let ds0 = del_span.0.min(l);
    let de0 = del_span.1.max(ds0).min(l);
    let del_len = de0 - ds0;
    let ins_len = ins_ascii.len();
    if del_len == 0 && ins_len == 0 {
        return 0.0;
    }
    if del_len == ins_len {
        let mut muts: Vec<(usize, u8)> = Vec::with_capacity(del_len);
        for (offset, &ch) in ins_ascii.iter().enumerate().take(del_len) {
            let pos = ds0 + offset;
            let aa = ascii_to_aa_u8(ch);
            if usize::from(aa) < NUM_AA_CHANNELS && wt_aa_u8[pos] != aa {
                muts.push((pos, aa));
            }
        }
        return score_pvvep05_multi_mutant(fused, wt_aa_u8, &muts);
    }

    let views = UnifiedMdiTowerViews::build(fused, wt_aa_u8);
    let IndelRegisterPolicy::BoltzmannMarginalized { half_window, beta } = fused.indel_reg_policy;

    if half_window == 0 || (del_len > 0 && ins_len > 0) {
        let mut total = 0.0_f64;
        if del_len > 0 {
            total += views.eval_del(ds0, de0);
        }
        if ins_len > 0 {
            total += views.eval_ins(ds0, ins_len, |offset| ascii_to_aa_u8(ins_ascii[offset]));
        }
        return total;
    }

    if del_len > 0 {
        score_unified_mdi_deletion_marginalized(
            &views,
            wt_aa_u8,
            &fused.fused_single_de,
            (ds0, de0),
            (half_window, beta),
        )
    } else {
        score_unified_mdi_insertion_marginalized(
            &views,
            wt_aa_u8,
            &fused.fused_single_de,
            ds0,
            ins_ascii,
            (half_window, beta),
        )
    }
}

/// Full `S2` / `UnifiedMdi` Thermodynamic Indel Scorer (`INV-V40-INDEL-S2-6`,
/// `INV-V60-UNIFIED-SCALE-1`) for `PVVEP05` / `PVVEP06`, dispatching on `fused.default_indel_mode`.
///
/// - Exact `0.0` on WT identity (`del_len == 0 && ins_len == 0`).
/// - Equal-length edits (`del_len == ins_len > 0`) reduce identically to [`score_pvvep05_multi_mutant`].
/// - Under `UnifiedMdi`: evaluates exact single-scale `M/D/I` + normalized Potts log-odds.
/// - Under `PurePotts` / `HybridS2`: preserves bit-identical `S2` Boltzmann register-shift scoring.
#[must_use]
pub fn score_pvvep05_indel_edit(
    fused: &Pvvep05FusedOutput,
    wt_aa_u8: &[u8],
    wt_ascii: &[u8],
    mut_ascii: &[u8],
) -> f64 {
    score_pvvep05_indel_edit_with_mode(
        fused,
        wt_aa_u8,
        wt_ascii,
        mut_ascii,
        fused.default_indel_mode,
    )
}

/// Explicit-mode variant of [`score_pvvep05_indel_edit`] allowing callers (such as `score-dms
/// --vep-indel-mode`) to override the header's `default_indel_mode` cleanly.
#[must_use]
pub fn score_pvvep05_indel_edit_with_mode(
    fused: &Pvvep05FusedOutput,
    wt_aa_u8: &[u8],
    wt_ascii: &[u8],
    mut_ascii: &[u8],
    mode: Pvvep05DefaultIndelMode,
) -> f64 {
    let l = fused.seq_len;
    if l == 0 || wt_ascii.len() != l {
        return 0.0;
    }
    let min_len = wt_ascii.len().min(mut_ascii.len());
    let mut prefix = 0usize;
    while prefix < min_len && wt_ascii[prefix].eq_ignore_ascii_case(&mut_ascii[prefix]) {
        prefix += 1;
    }
    let max_suffix = (wt_ascii.len() - prefix).min(mut_ascii.len() - prefix);
    let mut suffix = 0usize;
    while suffix < max_suffix
        && wt_ascii[wt_ascii.len() - 1 - suffix]
            .eq_ignore_ascii_case(&mut_ascii[mut_ascii.len() - 1 - suffix])
    {
        suffix += 1;
    }

    let ds0 = prefix.min(l);
    let de0 = wt_ascii.len().saturating_sub(suffix).max(ds0).min(l);
    let ins_end = mut_ascii.len().saturating_sub(suffix).max(prefix);
    score_pvvep05_indel_edit_span_with_mode(
        fused,
        wt_aa_u8,
        (ds0, de0),
        &mut_ascii[prefix..ins_end],
        mode,
    )
}

/// Evaluates a fused `PVVEP05` / `PVVEP06` indel edit at an explicit 0-based `[ds0..de0)` WT
/// deletion span with replacement ASCII residues `ins_ascii`, dispatching on
/// `fused.default_indel_mode` (`Bug 1.6`, `INV-MUTATION-SPEC-SSOT-3`, `INV-V60-UNIFIED-SCALE-1`).
#[must_use]
pub fn score_pvvep05_indel_edit_span(
    fused: &Pvvep05FusedOutput,
    wt_aa_u8: &[u8],
    del_span: (usize, usize),
    ins_ascii: &[u8],
) -> f64 {
    score_pvvep05_indel_edit_span_with_mode(
        fused,
        wt_aa_u8,
        del_span,
        ins_ascii,
        fused.default_indel_mode,
    )
}

/// Explicit-mode variant of [`score_pvvep05_indel_edit_span`].
#[must_use]
pub fn score_pvvep05_indel_edit_span_with_mode(
    fused: &Pvvep05FusedOutput,
    wt_aa_u8: &[u8],
    del_span: (usize, usize),
    ins_ascii: &[u8],
    mode: Pvvep05DefaultIndelMode,
) -> f64 {
    if mode == Pvvep05DefaultIndelMode::UnifiedMdi {
        return score_pvvep05_indel_edit_span_unified_mdi(fused, wt_aa_u8, del_span, ins_ascii);
    }
    let l = fused.seq_len;
    if l == 0 || wt_aa_u8.len() != l {
        return 0.0;
    }
    let ds0 = del_span.0.min(l);
    let de0 = del_span.1.max(ds0).min(l);
    let del_len = de0 - ds0;
    let ins_len = ins_ascii.len();
    if del_len == 0 && ins_len == 0 {
        return 0.0;
    }
    if del_len == ins_len {
        let mut muts: Vec<(usize, u8)> = Vec::with_capacity(del_len);
        for (offset, &ch) in ins_ascii.iter().enumerate().take(del_len) {
            let pos = ds0 + offset;
            let aa = ascii_to_aa_u8(ch);
            if usize::from(aa) < NUM_AA_CHANNELS && wt_aa_u8[pos] != aa {
                muts.push((pos, aa));
            }
        }
        return score_pvvep05_multi_mutant(fused, wt_aa_u8, &muts);
    }

    let single_delta_e = &fused.fused_single_de;
    let ins_aa: Vec<u8> = ins_ascii.iter().map(|&ch| ascii_to_aa_u8(ch)).collect();
    let caches = S2FusedIndelCaches::build(fused, wt_aa_u8, ins_len > 0);
    let IndelRegisterPolicy::BoltzmannMarginalized { half_window, beta } = fused.indel_reg_policy;

    if half_window == 0 || (del_len > 0 && ins_len > 0) {
        let mut sc = 0.0_f64;
        if del_len > 0 {
            sc += caches.eval_del(fused, wt_aa_u8, ds0, de0);
        }
        if ins_len > 0 {
            sc += caches.eval_ins(fused, wt_aa_u8, ds0, &ins_aa);
        }
        return sc;
    }

    if del_len > 0 {
        score_s2_deletion_marginalized(
            fused,
            &caches,
            wt_aa_u8,
            single_delta_e,
            (ds0, de0),
            (half_window, beta),
        )
    } else {
        score_s2_insertion_marginalized(
            fused,
            &caches,
            wt_aa_u8,
            single_delta_e,
            ds0,
            &ins_aa,
            (half_window, beta),
        )
    }
}
