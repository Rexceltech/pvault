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
    DmsScoreConfig, DmsScoringMode, DmsVaultBundle, ManifestEntry, resolve_existing_file,
    resolve_p3d_backbone_with_excised_slicing, search_best_pfam_fallback_cluster,
    search_curated_pfam_domain_cluster, select_primary_vault_cluster, slice_resolved_backbone_span,
    stage_vault_sequence_pool,
};
use crate::reader::conservation::compute_ekeberg_weights_and_neff;
use crate::reader::epistasis_pool::{
    EpistasisPoolPass2Policy, ExcisedHostSearchPolicy, POOLED_EPISTASIS_EXCISED_PASS1B_NEFF_FLOOR,
    POOLED_EPISTASIS_MAX_QUERY_LEN, PooledEpistasisParams, StagedSequenceMsaView,
    StagedSequencePool, excised_domain_host_bounds, stage_pooled_sequence_msa_with_env_vaults,
};
use core::ops::ControlFlow;
use pvault_3d::dssp::compute_dssp_secondary_structure_with_gaps;
use pvault_3d::hse::{PerResidue3dQuality, compute_hse_up_down_counts};
use pvault_3d::nerf::BackboneResidueAtoms;
use pvault_3d::state3di::extract_3di_sequence_with_gaps;
use pvault_codec::delta_codec::{
    CENTROID_GAP_BYTE, DeltaDecodeContext, DeltaOpVisitor, MemberFrameView,
    drive_rans_delta_visitor,
};
use pvault_core::biophysics::pvvep::{
    NUM_AA_CHANNELS, NUM_PHYLO_SHELLS, NUM_TIER_SCALAR_CHANNELS, PvvepApcMiCsr, PvvepPhyloMsaInput,
    PvvepStruct3dInput, PvvepStructureModality, STATE3DI_UNMODELED_CODE, f16_bits_to_f32,
    f32_to_f16_bits, pack_dssp_3di_u8, quantize_simplex_20_u8,
};
use pvault_core::blosum::decode_sub_rank;
use pvault_core::epistasis::{
    FLAT_MSA_GAP_BYTE, MI_COVERAGE_DAMPING_KAPPA, MIN_EPISTASIS_SEQ_SEP, MIN_GEMME_SAMPLED_ROWS,
    PottsSolvePolicy, SampledRowBitmask, compute_gemme_epistasis_from_flat_msa,
};
use pvault_core::types::{
    CentroidCol, Construct, ConstructPos0, FrameProjection, P3dChainId, RawClusterMeta, Residue,
    SecondaryStructure, SeqHash64, SeqId, State3Di, SubRank, canonicalize_polymer_gap_runs,
};
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::backend::LocalP3dMmapStorage;
use pvault_storage::p3d::format::{CrossTableJoinKey, ResolvedP3dChain};
use pvault_storage::p3d::reader::StructureVaultReader;
use pvault_storage::reader::VaultReader;
use std::path::Path;

/// Maximum aligned rows materialized for Full-tier `PVVEP01` phylogenetic MSA summarization
/// (Row 0 = anchor + up to 511 homologs; matches `PVVSHD01` `MAX_POOL_ROWS`).
pub const MAX_VEP_POOL_ROWS: usize = 512;

/// Maximum active columns evaluated for bounded bitmask APC-MI coevolution CSR.
pub const VEP_APC_MI_MAX_ACTIVE_COLS: usize = 384;

/// Maximum outgoing APC-MI CSR edges retained per residue column (matches `PVVSHD01` `TOP_K_APCMI`).
pub const VEP_TOP_K_APCMI: usize = 32;

/// Primary-cluster `N_eff` threshold below which `Pfam-A` supplements primary MSA rows.
pub const VEP_PFAM_FALLBACK_NEFF_THRESHOLD: f32 = 5.0;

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
}

/// Owned Full-tier phylogenetic MSA feature payload ready to borrow into [`PvvepPhyloMsaInput`].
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

/// Owned 3D backbone + canonical `DSSP`/`State3Di-v2`/`HSE_up,down` feature payload ready to
/// borrow into [`PvvepStruct3dInput`].
#[derive(Clone, Debug)]
pub struct OwnedPvvepStruct3d {
    pub modality: PvvepStructureModality,
    pub resolution_hundredths: u16,
    pub coord_n_ca_c_o: Vec<f32>,
    pub coord_mask: Vec<bool>,
    pub dssp_3di_u8: Vec<u8>,
    pub hse_up_down: Vec<f32>,
    pub plddt: Option<Vec<f32>>,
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
}

/// Resolved 3D backbone plus optional `.p3d` chain metadata (`chain_id`, `states_3di`, `resolution`)
/// preserving bit-exact `PVVSHD01` parity without breaking [`ResolvedBackbone`].
#[derive(Clone, Debug)]
pub struct ResolvedVepBackbone {
    pub backbone: ResolvedBackbone,
    pub p3d_chain_id: Option<P3dChainId>,
    pub states_3di: Option<Vec<State3Di>>,
    pub resolution_hundredths: u16,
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

/// Deterministic `SplitMix64` step used for order-invariant homolog permutation.
#[inline]
#[must_use]
pub const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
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

/// Maps each centroid column index to its corresponding anchor column index (`u16::MAX` if unmapped).
#[must_use]
pub fn build_centroid_to_anchor_map(anchor: &[Residue], centroid: &[Residue]) -> Vec<u16> {
    let mut c_to_q = vec![u16::MAX; centroid.len()];
    if anchor == centroid {
        for (idx, slot) in c_to_q.iter_mut().enumerate() {
            if let Ok(q) = u16::try_from(idx) {
                *slot = q;
            }
        }
        return c_to_q;
    }
    let proj = FrameProjection::<Construct, CentroidCol>::build(anchor, centroid);
    for q_idx in 0..anchor.len() {
        if let Some(q0) = ConstructPos0::try_from_usize(q_idx)
            && let Some(c0) = proj.project_0based(q0)
            && let Ok(q_u16) = u16::try_from(q_idx)
            && let Some(slot) = c_to_q.get_mut(usize::from(c0.get()))
        {
            *slot = q_u16;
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
        rng = splitmix64(rng);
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

#[inline]
fn backbone_atoms_finite(bb: &BackboneResidueAtoms) -> bool {
    bb.n.iter().all(|v| v.is_finite())
        && bb.ca.iter().all(|v| v.is_finite())
        && bb.c.iter().all(|v| v.is_finite())
        && bb.o.iter().all(|v| v.is_finite())
}

/// Builds an [`OwnedPvvepStruct3d`] projected onto `anchor` from a [`ResolvedVepBackbone`],
/// preserving modality purity (strictly zeroing `pLDDT` on experimental structures and passing
/// experimental resolution cleanly) and matching `PVVSHD01` `f16` feature quantization bit-for-bit.
#[must_use]
pub fn build_vep_struct_3d_from_backbone(
    anchor: &[Residue],
    resolved: &ResolvedVepBackbone,
) -> Option<OwnedPvvepStruct3d> {
    let bb = &resolved.backbone;
    let l = anchor.len();
    if l == 0 || bb.atoms0.is_empty() || bb.atoms0.len() != bb.residues.len() {
        return None;
    }

    let map = project_chain_to_anchor(anchor, &bb.residues);
    let mut coord_n_ca_c_o = vec![0.0_f32; l * 12];
    let mut coord_mask = vec![false; l];
    let mut coord_mask_u8 = vec![0u8; l];

    let modality = if bb.is_experimental {
        PvvepStructureModality::Experimental
    } else {
        PvvepStructureModality::AlphaFold
    };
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
        let dst = &mut coord_n_ca_c_o[q_idx * 12..(q_idx + 1) * 12];
        dst[0..3].copy_from_slice(&atom.n);
        dst[3..6].copy_from_slice(&atom.ca);
        dst[6..9].copy_from_slice(&atom.c);
        dst[9..12].copy_from_slice(&atom.o);
        coord_mask[q_idx] = true;
        coord_mask_u8[q_idx] = 1;
        modeled_cnt += 1;

        if let (Some(p_vec), PerResidue3dQuality::PredictedPlddt(qs)) = (plddt.as_mut(), quality)
            && let Some(&q_byte) = qs.get(c_idx)
        {
            // Round-trip through f16 bits to match PVVSHD01 storage bit-for-bit.
            p_vec[q_idx] = f16_bits_to_f32(f32_to_f16_bits(f32::from(q_byte)));
        }
    }

    if modeled_cnt == 0 {
        return None;
    }

    let (dssp_3di_u8, hse_f16) = compute_canonical_dssp_3di_hse_f16(
        l,
        &bb.atoms0,
        &bb.residues,
        &bb.gap_runs,
        resolved.states_3di.as_deref(),
        &map,
        &coord_mask_u8,
    );
    let hse_up_down: Vec<f32> = hse_f16.into_iter().map(f16_bits_to_f32).collect();
    let resolution_hundredths = if modality == PvvepStructureModality::Experimental {
        resolved.resolution_hundredths
    } else {
        0
    };

    Some(OwnedPvvepStruct3d {
        modality,
        resolution_hundredths,
        coord_n_ca_c_o,
        coord_mask,
        dssp_3di_u8,
        hse_up_down,
        plddt,
    })
}

fn resolved_vep_backbone_from_p3d_chain(
    cid: P3dChainId,
    chain: ResolvedP3dChain,
) -> Option<ResolvedVepBackbone> {
    let atoms0 = chain
        .ensemble
        .state0
        .reconstruct_full(&chain.residues)
        .ok()?;
    if atoms0.len() != chain.residues.len() {
        return None;
    }
    let resolution_hundredths = chain
        .resolution
        .map_or(0, pvault_core::types::ExperimentalResolution::hundredths);
    let states_3di = (chain.states_3di.len() == atoms0.len()).then_some(chain.states_3di);
    Some(ResolvedVepBackbone {
        backbone: ResolvedBackbone {
            residues: chain.residues,
            atoms0,
            gap_runs: chain.ensemble.state0.gap_runs,
            is_experimental: chain.source.is_experimental(),
            quality_q: chain.ensemble.state0.quality_q,
            oligomer_interface_mask: None,
            oligomer_partner_context: None,
        },
        p3d_chain_id: Some(cid),
        states_3di,
        resolution_hundredths,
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
        resolved_vep_backbone_from_p3d_chain(cid, chain)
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
    })
}

/// Resolves a standalone `.pdb`/`.cif` or `.p3d` backbone for a `PVVEP01` assay, respecting
/// `force_msa_only` (strictly returning `None` without opening any 3D file).
#[must_use]
pub(super) fn resolve_vep_assay_backbone(
    cfg: &DmsScoreConfig,
    vaults: &DmsVaultBundle,
    entry: &ManifestEntry,
    wt: &[Residue],
    max_residues: usize,
    force_msa_only: bool,
) -> Option<ResolvedVepBackbone> {
    if force_msa_only {
        return None;
    }
    match cfg.mode {
        DmsScoringMode::Standalone => {
            let pdb_dir = cfg.pdb_dir.as_deref()?;
            let candidate_names: [Option<String>; 3] = [
                entry.pdb_file.clone(),
                entry.uniprot_id.as_ref().map(|u| format!("{u}.pdb")),
                Some(format!("{}.pdb", entry.dms_id)),
            ];
            for name in candidate_names.into_iter().flatten() {
                if let Some(pdb_path) = resolve_existing_file(pdb_dir, &name)
                    && let Some(bb) = load_standalone_pdb_backbone(&pdb_path, cfg.pdb_source)
                    && bb.residues.len() <= max_residues
                {
                    return Some(ResolvedVepBackbone {
                        backbone: bb,
                        p3d_chain_id: None,
                        states_3di: None,
                        resolution_hundredths: 0,
                    });
                }
            }
            None
        }
        DmsScoringMode::Vault => {
            let p3d = vaults.p3d.as_deref()?;
            resolve_p3d_vep_backbone(p3d, entry, wt, max_residues)
        }
    }
}

/// Slices a [`ResolvedVepBackbone`] onto giant-protein window `[ws..we)` (`<= max_residues`),
/// aligning full-length backbones via `slice_resolved_backbone_span` when `bb.residues.len() == full_wt_len`.
#[must_use]
pub fn slice_vep_backbone_for_window(
    resolved: &ResolvedVepBackbone,
    full_wt_len: usize,
    ws: usize,
    we: usize,
    max_residues: usize,
) -> Option<ResolvedVepBackbone> {
    let n = resolved.backbone.residues.len();
    if n == full_wt_len {
        let sliced = slice_resolved_backbone_span(&resolved.backbone, ws, we, max_residues)?;
        let states_3di = resolved
            .states_3di
            .as_deref()
            .filter(|s| s.len() == n)
            .map(|s| s[ws..we].to_vec());
        return Some(ResolvedVepBackbone {
            backbone: sliced,
            p3d_chain_id: resolved.p3d_chain_id,
            states_3di,
            resolution_hundredths: resolved.resolution_hundredths,
        });
    }
    if n <= max_residues {
        return Some(resolved.clone());
    }
    None
}

fn summarize_full_tier_shells(
    l_cols: usize,
    msa: &[u8],
    identities: &[f32],
    weights: &[f32],
    n_rows: usize,
    anchor_policy: Shell0AnchorPolicy,
) -> ([f32; NUM_PHYLO_SHELLS], [Option<Vec<u8>>; NUM_PHYLO_SHELLS]) {
    let mut shell_rows: [Vec<usize>; NUM_PHYLO_SHELLS] = [Vec::new(), Vec::new(), Vec::new()];
    if anchor_policy == Shell0AnchorPolicy::IncludeAnchorForLegacyShards {
        shell_rows[0].push(0);
    }
    for (r, &id) in identities.iter().enumerate().take(n_rows).skip(1) {
        if id > 0.70 {
            shell_rows[0].push(r);
        } else if id >= 0.40 {
            shell_rows[1].push(r);
        } else {
            shell_rows[2].push(r);
        }
    }

    let mut shell_log1p_neff = [0.0_f32; NUM_PHYLO_SHELLS];
    let mut shell_profiles_u8: [Option<Vec<u8>>; NUM_PHYLO_SHELLS] = [None, None, None];

    for (s_idx, rows) in shell_rows.iter().enumerate() {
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
            .map(|&r| f64::from(weights.get(r).copied().unwrap_or(0.0).max(0.0)))
            .sum();
        if !(shell_neff.is_finite() && shell_neff > 0.0) {
            continue;
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "log1p(shell_neff) for <= 512 rows is strictly in [0.0, 6.3]"
        )]
        let log_neff_f32 = shell_neff.max(0.0).ln_1p() as f32;
        shell_log1p_neff[s_idx] = f16_bits_to_f32(f32_to_f16_bits(log_neff_f32));

        let mut prof = vec![0u8; l_cols * NUM_AA_CHANNELS];
        for c in 0..l_cols {
            let mut aa_w = [0.0f64; NUM_AA_CHANNELS];
            for &r in rows {
                let b = msa[r * l_cols + c];
                if b < FLAT_MSA_GAP_BYTE {
                    let w = f64::from(weights.get(r).copied().unwrap_or(0.0));
                    if w.is_finite() && w > 0.0 {
                        aa_w[usize::from(b)] += w;
                    }
                }
            }
            let quant = quantize_simplex_20_u8(&aa_w);
            let dst = c * NUM_AA_CHANNELS;
            prof[dst..dst + NUM_AA_CHANNELS].copy_from_slice(&quant);
        }
        shell_profiles_u8[s_idx] = Some(prof);
    }

    (shell_log1p_neff, shell_profiles_u8)
}

fn summarize_full_tier_scalars_and_col_mask(
    anchor: &[Residue],
    msa: &[u8],
    ins: &[u8],
    identities: &[f32],
    weights: &[f32],
    n_rows: usize,
    effective_neff: f32,
) -> (Vec<f32>, Vec<bool>) {
    let l_cols = anchor.len();
    let gemme_t_jet = if n_rows >= MIN_GEMME_SAMPLED_ROWS {
        compute_gemme_epistasis_from_flat_msa(anchor, msa, n_rows, effective_neff).map(|g| g.t_jet)
    } else {
        None
    };

    let inv_log2_20 = 1.0f64 / 20.0f64.log2();
    let mut scalars = vec![0.0_f32; l_cols * NUM_TIER_SCALAR_CHANNELS];
    let mut has_msa_col = vec![false; l_cols];

    for c in 0..l_cols {
        let mut eligible_count = 0usize;
        let mut total_w = 0.0f64;
        let mut non_gap_w = 0.0f64;
        let mut ins_w = 0.0f64;
        let mut branch_sub_num = 0.0f64;
        let mut branch_sub_den = 0.0f64;
        let mut aa_w = [0.0f64; NUM_AA_CHANNELS];
        let anchor_aa = msa[c];

        for r in 0..n_rows {
            let w = f64::from(weights.get(r).copied().unwrap_or(0.0));
            if !(w.is_finite() && w > 0.0) {
                continue;
            }
            eligible_count += 1;
            total_w += w;
            if ins[r * l_cols + c] != 0 {
                ins_w += w;
            }
            let b = msa[r * l_cols + c];
            if b < FLAT_MSA_GAP_BYTE {
                aa_w[usize::from(b)] += w;
                non_gap_w += w;
                if r > 0 && anchor_aa < FLAT_MSA_GAP_BYTE {
                    let div = f64::from((1.0 - identities[r]).clamp(0.05, 1.0));
                    let bw = w / div;
                    branch_sub_den += bw;
                    if b != anchor_aa {
                        branch_sub_num += bw;
                    }
                }
            }
        }

        if eligible_count >= 2 && total_w > 0.0 {
            has_msa_col[c] = true;
        }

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
        let t_jet = if let Some(ref tj) = gemme_t_jet {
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

        let dst = c * NUM_TIER_SCALAR_CHANNELS;
        scalars[dst] = f16_bits_to_f32(f32_to_f16_bits(t_jet));
        #[expect(
            clippy::cast_possible_truncation,
            reason = "branch_rate, gap_frac, and ins_rate are strictly clamped to [0.0, 1.0]"
        )]
        {
            scalars[dst + 1] = f16_bits_to_f32(f32_to_f16_bits(branch_rate as f32));
            scalars[dst + 2] = f16_bits_to_f32(f32_to_f16_bits(gap_frac as f32));
            scalars[dst + 3] = f16_bits_to_f32(f32_to_f16_bits(ins_rate as f32));
        }
    }

    (scalars, has_msa_col)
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
    let l_cols = anchor.len();
    let take_rows = n_rows.min(MAX_VEP_POOL_ROWS);
    if l_cols == 0
        || take_rows <= 1
        || flat_msa.len() < take_rows * l_cols
        || flat_ins.len() < take_rows * l_cols
    {
        return None;
    }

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

    let ekeberg = compute_ekeberg_weights_and_neff(&scratch.tier_msa, take_rows, l_cols);
    let raw_neff = if ekeberg.neff.is_finite() && ekeberg.neff >= 1.0 {
        ekeberg.neff
    } else {
        1.0
    };
    let n_eff_full = f16_bits_to_f32(f32_to_f16_bits(raw_neff));

    let (shell_log1p_neff, shell_profiles_u8) = summarize_full_tier_shells(
        l_cols,
        &scratch.tier_msa,
        &scratch.tier_identities,
        &ekeberg.weights,
        take_rows,
        anchor_policy,
    );
    let (tier_scalars, has_msa_col) = summarize_full_tier_scalars_and_col_mask(
        anchor,
        &scratch.tier_msa,
        &scratch.tier_ins,
        &scratch.tier_identities,
        &ekeberg.weights,
        take_rows,
        raw_neff,
    );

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

    Some(OwnedPvvepPhyloMsa {
        seq_len: l_cols,
        n_eff_full,
        shell_log1p_neff,
        shell_profiles_u8,
        tier_scalars,
        has_msa_col,
        apc_row_offsets,
        apc_edge_dst,
        apc_edge_val,
    })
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
    }
}

/// Extracts a Full-tier [`OwnedPvvepPhyloMsa`] from a standalone `.a2m`/`.a3m` file (strictly
/// opening zero `.pvault`/`.p3d` files), handling both full-length and partial-span MSAs cleanly.
#[must_use]
pub(super) fn extract_standalone_a2m_phylo_msa_for_vep(
    msa_dir: &Path,
    entry: &ManifestEntry,
    wt: &[Residue],
    window_override: Option<(usize, usize)>,
    scratch: &mut VepPhyloMsaScratch,
) -> Option<OwnedPvvepPhyloMsa> {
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

    let seq_hash64 = SeqHash64::compute(anchor_slice).get();
    let sub = summarize_full_tier_phylo_msa(
        anchor_slice,
        &mat.flat_msa[..take_rows * span_len],
        &flat_ins,
        take_rows,
        seq_hash64,
        Shell0AnchorPolicy::ExcludeAnchor,
        scratch,
    )?;

    let embed_start = overlap_s - target_start0;
    Some(embed_partial_span_phylo_msa(sub, embed_start, target_len))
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
                }
            }
        }
    }

    take_rows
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
    scratch: &mut VepPhyloMsaScratch,
) -> usize {
    let is_excised_query = excised_domain_host_bounds(anchor.len()).is_some();
    let selected = select_primary_vault_cluster(vaults, anchor, is_excised_query);
    let env_arr: [&VaultReader<LocalMmapStorage>; 1];
    let env_slice: &[&VaultReader<LocalMmapStorage>] = match vaults.env_vault.as_deref() {
        Some(env) => {
            env_arr = [env];
            &env_arr
        }
        None => &[],
    };
    let curated_pfam_cid = is_excised_query
        .then(|| {
            vaults
                .pfam_vault
                .as_deref()
                .and_then(|pfam| search_curated_pfam_domain_cluster(pfam, anchor))
        })
        .flatten();
    let excised_host_policy = if curated_pfam_cid.is_some() {
        ExcisedHostSearchPolicy::NativeLengthBoundsOnly
    } else {
        ExcisedHostSearchPolicy::ExpandIfShallow
    };

    let primary_cid = selected.map(|(_, cid)| cid);
    let base_params = vep_pool_params(primary_cid, excised_host_policy);
    let fb_params = vep_pool_params(None, excised_host_policy);
    let exp_params = vep_pool_params(primary_cid, ExcisedHostSearchPolicy::ExpandIfShallow);

    let mut staged = stage_vault_sequence_pool(
        vaults,
        env_slice,
        anchor,
        selected,
        selected.is_some(),
        &base_params,
    );

    if staged.as_ref().is_none_or(|s| s.msa_view().n_rows <= 1)
        && let Some(fallback) = vaults.fallback_vault.as_deref()
        && selected.is_some_and(|(v, _)| !core::ptr::eq(v, fallback))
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
            vaults.pfam_vault.as_deref().and_then(|pfam| {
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
    if let (Some(pfam), Some(_)) = (vaults.pfam_vault.as_deref(), pfam_cid)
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
        && let Some(staged_exp) = stage_vault_sequence_pool(
            vaults,
            env_slice,
            anchor,
            selected,
            selected.is_some(),
            &exp_params,
        )
        && staged_exp.msa_view().n_rows > 1
        && staged_exp.seq_neff() > seq_neff
    {
        staged = Some(staged_exp);
    }

    staged.map_or(0, |pool| {
        let msa_view = pool.msa_view();
        copy_staged_msa_view_into_scratch(&msa_view, scratch)
    })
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
    _uniprot_id: Option<&str>,
    _anchor_cid: Option<P3dChainId>,
    vaults: &DmsVaultBundle,
    scratch: &mut VepPhyloMsaScratch,
) -> Option<OwnedPvvepPhyloMsa> {
    let l_cols = anchor.len();
    if l_cols == 0 || l_cols > POOLED_EPISTASIS_MAX_QUERY_LEN {
        return None;
    }

    let n_rows = stage_and_copy_best_vault_pool_into_scratch(anchor, vaults, scratch);
    if n_rows <= 1 {
        return None;
    }

    let seq_hash64 = SeqHash64::compute(anchor).get();
    let flat_msa = core::mem::take(&mut scratch.flat_msa);
    let flat_ins = core::mem::take(&mut scratch.flat_ins);
    let res = summarize_full_tier_phylo_msa(
        anchor,
        &flat_msa,
        &flat_ins,
        n_rows,
        seq_hash64,
        Shell0AnchorPolicy::ExcludeAnchor,
        scratch,
    );
    scratch.flat_msa = flat_msa;
    scratch.flat_ins = flat_ins;
    res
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

        // Zero shell_neff guard: if all shell 0 rows have weight 0.0, shell 0 MUST stay None.
        let zero_weights = vec![0.0_f32; n_rows];
        let ids = vec![1.0_f32, 0.9, 0.9, 0.9];
        let (log_neff, profs) = summarize_full_tier_shells(
            l,
            &flat_msa,
            &ids,
            &zero_weights,
            n_rows,
            Shell0AnchorPolicy::ExcludeAnchor,
        );
        assert!(profs[0].is_none());
        assert_eq!(log_neff[0], 0.0);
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
                &DmsVaultBundle::default(),
                &mut scratch
            )
            .is_none()
        );

        // Mode B extraction with zero `.p3d` attached succeeds, pools multiple clusters,
        // and preserves real CSR insertions into `ins_rate` (channel 3).
        let bundle = DmsVaultBundle {
            primary_vault: Some(reader),
            ..DmsVaultBundle::default()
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
}
