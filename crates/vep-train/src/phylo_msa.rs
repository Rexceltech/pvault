//! Single-Decode Nested 3-Tier Phylogenetic MSA, Coevolution (Bounded APC-MI CSR),
//! Clade-Balanced Deep Targets (`q_phylo` + Indel Rates), Cross-Kingdom Conservation,
//! and Diverse Homolog Sampling (`INV-VEP-PHYLO-MSA-1`, `INV-VEP-GRAPH-EDGES-1`).

use crate::types::{
    APC_MI_MAX_ACTIVE_COLS, AuxPresenceFlags, MAX_HOMOLOGS, MsaDepthTier, MsaSourceKind,
    NUM_AA_CHANNELS, NUM_DEPTH_TIERS, NUM_KINGDOM_RATE_CHANNELS, NUM_PHYLO_SHELLS,
    NUM_TIER_SCALAR_CHANNELS, TOP_K_APCMI, UNKNOWN_OR_GAP_AA_U8, f32_to_f16_bits, kingdom_bits,
    quantize_simplex_20_u8,
};
use core::ops::ControlFlow;
use pvault_codec::delta_codec::{
    CENTROID_GAP_BYTE, DeltaDecodeContext, DeltaOpVisitor, MemberFrameView,
    drive_rans_delta_visitor,
};
use pvault_core::biophysics::pvtopo::PVTOPO_MSA_CHANNELS;
use pvault_core::blosum::decode_sub_rank;
use pvault_core::epistasis::{
    FLAT_MSA_GAP_BYTE, MI_COVERAGE_DAMPING_KAPPA, MIN_EPISTASIS_SEQ_SEP, MIN_GEMME_SAMPLED_ROWS,
    SampledRowBitmask, compute_gemme_epistasis_from_flat_msa,
};
use pvault_core::types::{
    CentroidCol, ClusterId, ClusterMemberRole, Construct, ConstructPos0, FrameProjection,
    RawClusterMeta, Residue, SeqId, SubRank, TaxId,
};
use pvault_query::reader::conservation::compute_ekeberg_weights_and_neff;
use pvault_storage::backend::VaultStorage;
use pvault_storage::reader::VaultReader;
use pvault_storage::taxonomy::TaxPvtaxView;
use std::collections::HashMap;

/// Maximum aligned rows materialized per protein (Row 0 = anchor + up to 511 homologs).
pub const MAX_POOL_ROWS: usize = 512;
/// `N_eff` threshold below which `pfam_a` fallback supplements `uniref30_2601`.
pub const PFAM_FALLBACK_NEFF_THRESHOLD: f32 = 5.0;
/// NCBI Taxonomy IDs for the 4 domains of life (`INV-VEP-PRIVILEGED-MASK-1`).
const NCBI_BACTERIA: u32 = 2;
const NCBI_ARCHAEA: u32 = 2_157;
const NCBI_EUKARYOTA: u32 = 2_759;
const NCBI_VIRUSES: u32 = 10_239;

/// Reusable per-worker APC-MI bitmask scratch buffers (`<= 640 KiB` per worker).
#[derive(Default)]
struct BitmaskMiScratch {
    col_masks: Vec<[SampledRowBitmask; 21]>,
    active_cols: Vec<usize>,
    mi_flat: Vec<f32>,
    row_sums: Vec<f64>,
}

/// Reusable per-worker scratch buffers eliminating per-protein heap churn across Rayon waves.
#[derive(Default)]
pub struct PhyloMsaScratch {
    flat_msa: Vec<u8>,
    flat_ins: Vec<u8>,
    row_tax_ids: Vec<u32>,
    row_identities: Vec<f32>,
    col_buf: Vec<u8>,
    ins_buf: Vec<u8>,
    proj_buf: Vec<u8>,
    proj_ins_buf: Vec<u8>,
    tier_msa: Vec<u8>,
    tier_ins: Vec<u8>,
    tier_tax_ids: Vec<u32>,
    tier_identities: Vec<f32>,
    mi: BitmaskMiScratch,
}

impl PhyloMsaScratch {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

/// Complete phylogenetic MSA, coevolution CSR, deep clade-balanced target, and diverse homolog
/// output for one anchor protein.
#[derive(Clone, Debug, Default)]
pub struct ExtractedPhyloMsa {
    pub has_msa: bool,
    pub msa_source: MsaSourceKind,
    pub msa_depth_full: u32,
    pub num_distinct_tiers: u8,
    pub tier_dedup_map: [u8; NUM_DEPTH_TIERS],
    pub n_eff_tier_f16: [u16; NUM_DEPTH_TIERS],
    pub shell_present_mask: u16,
    pub shell_log1p_neff_f16: [u16; NUM_DEPTH_TIERS * NUM_PHYLO_SHELLS],
    /// Populated `(distinct_tier, shell)` blocks in popcount bit order (`popcnt * L * 20` bytes).
    pub phylo_shells_u8: Vec<u8>,
    /// `[num_distinct_tiers * L * 4]` `f16` bits (`t_jet`, `branch_rate`, `gap_frac`, `ins_rate`).
    pub phylo_tier_scalars_f16: Vec<u16>,
    /// `[L * 20]` `f16` bits clade-balanced deep AA target distribution $q_{\text{phylo}}(i, a)$.
    pub deep_aa_target_f16: Vec<u16>,
    /// `[L]` `f16` clade-balanced deep deletion probability in `[0, 1]`.
    pub deep_del_prob_f16: Vec<u16>,
    /// `[L]` `f16` clade-balanced deep insertion probability in `[0, 1]`.
    pub deep_ins_prob_f16: Vec<u16>,
    /// `[L]` per-column MSA validity flag (`>= 2` positively weighted rows in Full tier).
    pub has_msa_col: Vec<bool>,
    /// `[L * 2]` `f16` bits (`kingdom_conservation`, `phylo_evol_rate`).
    pub phylo_kingdom_rate_f16: Vec<u16>,
    pub kingdom_breadth_mask: u8,
    pub has_phylo_kingdom_rate: bool,
    /// `[homolog_count * L]` canonical `0..20` or gap `20`.
    pub homolog_aa_u8: Vec<u8>,
    pub homolog_count: u8,
    /// Per distinct tier: `L + 1` local offsets into `apc_edge_dst_u16` / `apc_edge_val_f16`.
    pub apc_local_row_offsets: Vec<u32>,
    pub apc_edge_dst_u16: Vec<u16>,
    pub apc_edge_val_f16: Vec<u16>,
    /// 22-channel Ekeberg MSA profile (`[L * 22]` `f32`) for `PVTOPO01` v2 tri-modal inference.
    pub pvtopo_msa_profile_f32: Vec<f32>,
}

impl ExtractedPhyloMsa {
    /// Applies MSA-derived flags onto `aux_flags`.
    pub fn apply_aux_flags(&self, aux_flags: &mut AuxPresenceFlags) {
        if self.has_msa {
            aux_flags.insert(AuxPresenceFlags::HAS_MSA);
        }
        if self.homolog_count > 0 {
            aux_flags.insert(AuxPresenceFlags::HAS_HOMOLOGS);
        }
        if self.has_phylo_kingdom_rate {
            aux_flags.insert(AuxPresenceFlags::PHYLO_KINGDOM_RATE);
        }
    }
}

/// Vault inputs for single-decode MSA extraction.
pub struct PhyloMsaInputs<'a, S: VaultStorage> {
    pub anchor: &'a [Residue],
    pub anchor_tax_id: u32,
    pub seq_hash64: u64,
    pub u30_reader: &'a VaultReader<S>,
    pub u30_cid: Option<u32>,
    pub u30_seq_id: Option<SeqId>,
    pub pfam_reader: Option<&'a VaultReader<S>>,
    pub pfam_cid: Option<u32>,
    pub tax_view: &'a TaxPvtaxView,
}

/// Single-pass delta visitor decoding both centroid columns (`0..20` or `CENTROID_GAP_BYTE`)
/// and internal insertion open flags (`0` or `1` after column `c_pos - 1`).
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

fn decode_record_cols_and_ins(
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

/// Extracts all nested phylogenetic MSA tiers, shells, clade-balanced deep AA + indel targets,
/// bounded APC-MI CSR edges, cross-kingdom conservation, and diverse homologs in one decode pass.
#[must_use]
pub fn extract_phylo_msa<S: VaultStorage>(
    inputs: &PhyloMsaInputs<'_, S>,
    scratch: &mut PhyloMsaScratch,
) -> ExtractedPhyloMsa {
    let l_cols = inputs.anchor.len();
    if l_cols == 0 {
        return ExtractedPhyloMsa::default();
    }

    reset_pool_with_anchor(inputs.anchor, inputs.anchor_tax_id, scratch);
    let mut used_u30 = false;
    let mut used_pfam = false;

    if let Some(cid_raw) = inputs.u30_cid
        && let Some(cid) = ClusterId::new(cid_raw)
    {
        let before = scratch.row_tax_ids.len();
        append_cluster_rows(
            inputs.u30_reader,
            inputs.anchor,
            cid,
            inputs.u30_seq_id,
            MAX_POOL_ROWS.saturating_sub(before),
            scratch,
        );
        used_u30 = scratch.row_tax_ids.len() > before;
    }

    let primary_neff = if scratch.row_tax_ids.len() <= 1 {
        1.0
    } else {
        compute_ekeberg_weights_and_neff(&scratch.flat_msa, scratch.row_tax_ids.len(), l_cols).neff
    };

    if primary_neff < PFAM_FALLBACK_NEFF_THRESHOLD
        && scratch.row_tax_ids.len() < MAX_POOL_ROWS
        && let Some(pfam_reader) = inputs.pfam_reader
        && let Some(pfam_cid_raw) = inputs.pfam_cid
        && let Some(pfam_cid) = ClusterId::new(pfam_cid_raw)
    {
        let before = scratch.row_tax_ids.len();
        append_cluster_rows(
            pfam_reader,
            inputs.anchor,
            pfam_cid,
            None,
            MAX_POOL_ROWS.saturating_sub(before),
            scratch,
        );
        used_pfam = scratch.row_tax_ids.len() > before;
    }

    let msa_source = match (used_u30, used_pfam) {
        (false, false) => MsaSourceKind::None,
        (true, false) => MsaSourceKind::UniRef30,
        (false, true) => MsaSourceKind::PfamA,
        (true, true) => MsaSourceKind::UniRef30PlusPfamA,
    };

    summarize_pool_into_phylo_msa(
        inputs.anchor,
        inputs.seq_hash64,
        msa_source,
        inputs.tax_view,
        scratch,
    )
}

/// Pure computational entry point summarizing an already-materialized aligned homolog pool
/// (`n_rows × l_cols`, anchor at Row 0) — directly unit-testable without vault files.
#[must_use]
pub fn summarize_aligned_pool_for_test(
    anchor: &[Residue],
    flat_msa: &[u8],
    flat_ins: &[u8],
    row_tax_ids: &[u32],
    seq_hash64: u64,
    tax_view: Option<&TaxPvtaxView>,
) -> ExtractedPhyloMsa {
    let mut scratch = PhyloMsaScratch::new();
    let l_cols = anchor.len();
    let n_rows = row_tax_ids.len();
    scratch.flat_msa.extend_from_slice(flat_msa);
    scratch.flat_ins.extend_from_slice(flat_ins);
    scratch.row_tax_ids.extend_from_slice(row_tax_ids);
    scratch.row_identities.clear();
    for r in 0..n_rows {
        let row = &flat_msa[r * l_cols..(r + 1) * l_cols];
        let id = if r == 0 {
            1.0
        } else {
            compute_row_identity_to_anchor(&flat_msa[..l_cols], row)
        };
        scratch.row_identities.push(id);
    }
    let src = if n_rows > 1 {
        MsaSourceKind::UniRef30
    } else {
        MsaSourceKind::None
    };
    summarize_pool_with_opt_tax(anchor, seq_hash64, src, tax_view, &mut scratch)
}

fn reset_pool_with_anchor(anchor: &[Residue], anchor_tax_id: u32, scratch: &mut PhyloMsaScratch) {
    let l_cols = anchor.len();
    scratch.flat_msa.clear();
    scratch.flat_ins.clear();
    scratch.row_tax_ids.clear();
    scratch.row_identities.clear();

    for &r in anchor {
        let idx = r.as_usize();
        scratch.flat_msa.push(if idx < 20 {
            u8::try_from(idx).unwrap_or(FLAT_MSA_GAP_BYTE)
        } else {
            FLAT_MSA_GAP_BYTE
        });
    }
    scratch.flat_ins.resize(l_cols, 0);
    scratch.row_tax_ids.push(anchor_tax_id);
    scratch.row_identities.push(1.0);
}

fn append_cluster_rows<S: VaultStorage>(
    reader: &VaultReader<S>,
    anchor: &[Residue],
    cluster_id: ClusterId,
    skip_seq_id: Option<SeqId>,
    quota: usize,
    scratch: &mut PhyloMsaScratch,
) {
    if quota == 0 || scratch.row_tax_ids.len() >= MAX_POOL_ROWS {
        return;
    }
    let view = reader.index_view();
    let Some(meta) = view.cluster_meta(cluster_id) else {
        return;
    };
    let Ok(profile) = reader.unpack_centroid_profile(cluster_id) else {
        return;
    };
    let c_len = profile.residues.len();
    if c_len == 0 {
        return;
    }

    let c_to_q = build_centroid_to_anchor_map(anchor, &profile.residues);
    let sampled_ids = stride_sample_member_ids(&meta, skip_seq_id, quota);
    if sampled_ids.is_empty() {
        return;
    }

    let block_bytes = if meta.member_count > 1 {
        let Some(extent) = meta.delta_extent() else {
            return;
        };
        let Ok(bytes) = reader.storage().fetch_extent(extent) else {
            return;
        };
        bytes
    } else {
        bytes::Bytes::new()
    };

    let centroid_u8 = pvault_core::simd::residue_slice_as_u8(&profile.residues);
    scratch.col_buf.resize(c_len, CENTROID_GAP_BYTE);
    scratch.ins_buf.resize(c_len, 0);
    scratch.proj_buf.resize(anchor.len(), FLAT_MSA_GAP_BYTE);
    scratch.proj_ins_buf.resize(anchor.len(), 0);

    let ctx = ClusterMemberDecodeCtx {
        reader,
        cluster_id,
        meta: &meta,
        centroid_residues: &profile.residues,
        entropy_bins: &profile.entropy_bins,
        centroid_u8,
        block_bytes: &block_bytes,
        c_to_q: &c_to_q,
        anchor_row_len: anchor.len(),
    };
    for raw_id in sampled_ids {
        if scratch.row_tax_ids.len() >= MAX_POOL_ROWS {
            break;
        }
        decode_and_push_member_row(&ctx, raw_id, scratch);
    }
}

struct ClusterMemberDecodeCtx<'a, S: VaultStorage> {
    reader: &'a VaultReader<S>,
    cluster_id: ClusterId,
    meta: &'a RawClusterMeta,
    centroid_residues: &'a [Residue],
    entropy_bins: &'a [pvault_core::types::EntropyBin],
    centroid_u8: &'a [u8],
    block_bytes: &'a [u8],
    c_to_q: &'a [u16],
    anchor_row_len: usize,
}

fn decode_and_push_member_row<S: VaultStorage>(
    dctx: &ClusterMemberDecodeCtx<'_, S>,
    raw_id: u32,
    scratch: &mut PhyloMsaScratch,
) {
    let reader = dctx.reader;
    let c_len = dctx.centroid_residues.len();
    let Some(seq_id) = SeqId::new(raw_id) else {
        return;
    };
    let view = reader.index_view();
    let Some((entry, role)) = view.resolve_cluster_member(dctx.cluster_id, dctx.meta, seq_id)
    else {
        return;
    };
    let ok = match role {
        ClusterMemberRole::Centroid => {
            scratch.col_buf[..c_len].copy_from_slice(dctx.centroid_u8);
            scratch.ins_buf[..c_len].fill(0);
            true
        }
        ClusterMemberRole::DeltaRecord { .. } => {
            if let Some(rec) = role.slice_from_block(dctx.block_bytes) {
                let ctx = DeltaDecodeContext {
                    tables: &view.header().global_rans_cdfs,
                    luts: reader.decode_luts(),
                    centroid: dctx.centroid_residues,
                    col_entropy_bins: dctx.entropy_bins,
                    pct_id_to_centroid: entry.pct_id_to_centroid,
                };
                decode_record_cols_and_ins(&ctx, rec, &mut scratch.col_buf, &mut scratch.ins_buf)
                    .is_ok()
            } else {
                false
            }
        }
    };
    if !ok {
        return;
    }

    let anchor_row_len = dctx.anchor_row_len;
    scratch.proj_buf[..anchor_row_len].fill(FLAT_MSA_GAP_BYTE);
    scratch.proj_ins_buf[..anchor_row_len].fill(0);
    let mut has_canonical = false;
    for (c_col, &q_col) in dctx.c_to_q.iter().enumerate().take(c_len) {
        if q_col == u16::MAX {
            continue;
        }
        let qi = usize::from(q_col);
        let aa = scratch.col_buf[c_col];
        if aa < 20 {
            scratch.proj_buf[qi] = aa;
            has_canonical = true;
        }
        if scratch.ins_buf[c_col] != 0 {
            scratch.proj_ins_buf[qi] = 1;
        }
    }
    if !has_canonical {
        return;
    }

    let id = compute_row_identity_to_anchor(
        &scratch.flat_msa[..anchor_row_len],
        &scratch.proj_buf[..anchor_row_len],
    );
    let tid = reader.metadata().seq_tax_id(seq_id).map_or(0, TaxId::get);
    scratch
        .flat_msa
        .extend_from_slice(&scratch.proj_buf[..anchor_row_len]);
    scratch
        .flat_ins
        .extend_from_slice(&scratch.proj_ins_buf[..anchor_row_len]);
    scratch.row_tax_ids.push(tid);
    scratch.row_identities.push(id);
}

fn build_centroid_to_anchor_map(anchor: &[Residue], centroid: &[Residue]) -> Vec<u16> {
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

fn stride_sample_member_ids(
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

#[inline]
fn compute_row_identity_to_anchor(anchor_row: &[u8], row: &[u8]) -> f32 {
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

#[inline]
const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

fn summarize_pool_into_phylo_msa(
    anchor: &[Residue],
    seq_hash64: u64,
    msa_source: MsaSourceKind,
    tax_view: &TaxPvtaxView,
    scratch: &mut PhyloMsaScratch,
) -> ExtractedPhyloMsa {
    summarize_pool_with_opt_tax(anchor, seq_hash64, msa_source, Some(tax_view), scratch)
}

fn permute_pool_deterministically(
    l_cols: usize,
    n_rows: usize,
    seq_hash64: u64,
    scratch: &mut PhyloMsaScratch,
) {
    let mut perm: Vec<usize> = (1..n_rows).collect();
    let mut rng = seq_hash64 ^ 0x517c_c1b7_2722_0a95;
    for i in (1..perm.len()).rev() {
        rng = splitmix64(rng);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "i + 1 <= MAX_POOL_ROWS = 512 fits in usize"
        )]
        let j = (rng as usize) % (i + 1);
        perm.swap(i, j);
    }

    scratch.tier_msa.clear();
    scratch.tier_ins.clear();
    scratch.tier_tax_ids.clear();
    scratch.tier_identities.clear();
    scratch
        .tier_msa
        .extend_from_slice(&scratch.flat_msa[..l_cols]);
    scratch
        .tier_ins
        .extend_from_slice(&scratch.flat_ins[..l_cols]);
    scratch.tier_tax_ids.push(scratch.row_tax_ids[0]);
    scratch.tier_identities.push(1.0);
    for &src_r in &perm {
        scratch
            .tier_msa
            .extend_from_slice(&scratch.flat_msa[src_r * l_cols..(src_r + 1) * l_cols]);
        scratch
            .tier_ins
            .extend_from_slice(&scratch.flat_ins[src_r * l_cols..(src_r + 1) * l_cols]);
        scratch.tier_tax_ids.push(scratch.row_tax_ids[src_r]);
        scratch.tier_identities.push(scratch.row_identities[src_r]);
    }
}

fn build_dedup_tier_schedule(n_rows: usize) -> (Vec<usize>, [u8; NUM_DEPTH_TIERS]) {
    let shallow_n = n_rows.min(MsaDepthTier::Shallow.max_rows());
    let mid_n = n_rows.min(MsaDepthTier::Mid.max_rows());
    let full_n = n_rows.min(MsaDepthTier::Full.max_rows());
    let mut distinct_counts = vec![shallow_n];
    let mut tier_dedup_map = [0u8; NUM_DEPTH_TIERS];
    if mid_n > shallow_n {
        tier_dedup_map[1] = u8::try_from(distinct_counts.len()).unwrap_or(0);
        distinct_counts.push(mid_n);
    }
    if full_n > mid_n {
        tier_dedup_map[2] = u8::try_from(distinct_counts.len()).unwrap_or(0);
        distinct_counts.push(full_n);
    } else {
        tier_dedup_map[2] = tier_dedup_map[1];
    }
    (distinct_counts, tier_dedup_map)
}

fn summarize_pool_with_opt_tax(
    anchor: &[Residue],
    seq_hash64: u64,
    msa_source: MsaSourceKind,
    tax_view: Option<&TaxPvtaxView>,
    scratch: &mut PhyloMsaScratch,
) -> ExtractedPhyloMsa {
    let l_cols = anchor.len();
    let n_rows = scratch.row_tax_ids.len();
    if n_rows <= 1 {
        return ExtractedPhyloMsa {
            has_msa: false,
            msa_source: MsaSourceKind::None,
            msa_depth_full: u32::try_from(n_rows).unwrap_or(1),
            tier_dedup_map: [crate::types::NO_TIER_SLOT; NUM_DEPTH_TIERS],
            has_msa_col: vec![false; l_cols],
            pvtopo_msa_profile_f32: vec![0.0; l_cols * PVTOPO_MSA_CHANNELS],
            ..ExtractedPhyloMsa::default()
        };
    }

    permute_pool_deterministically(l_cols, n_rows, seq_hash64, scratch);
    let (distinct_counts, tier_dedup_map) = build_dedup_tier_schedule(n_rows);
    let full_n = distinct_counts[distinct_counts.len() - 1];

    let mut out = ExtractedPhyloMsa {
        has_msa: true,
        msa_source,
        msa_depth_full: u32::try_from(full_n).unwrap_or(u32::MAX),
        num_distinct_tiers: u8::try_from(distinct_counts.len()).unwrap_or(1),
        tier_dedup_map,
        has_msa_col: vec![false; l_cols],
        deep_aa_target_f16: vec![0u16; l_cols * NUM_AA_CHANNELS],
        deep_del_prob_f16: vec![0u16; l_cols],
        deep_ins_prob_f16: vec![0u16; l_cols],
        phylo_kingdom_rate_f16: vec![0u16; l_cols * NUM_KINGDOM_RATE_CHANNELS],
        pvtopo_msa_profile_f32: vec![0.0; l_cols * PVTOPO_MSA_CHANNELS],
        ..ExtractedPhyloMsa::default()
    };

    let mut distinct_neff = [1.0f32; NUM_DEPTH_TIERS];
    let mut full_ekeberg_weights: Vec<f32> = Vec::new();

    for (dt_idx, &tier_n) in distinct_counts.iter().enumerate() {
        let msa_slice = &scratch.tier_msa[..tier_n * l_cols];
        let ins_slice = &scratch.tier_ins[..tier_n * l_cols];
        let id_slice = &scratch.tier_identities[..tier_n];
        let ekeberg = compute_ekeberg_weights_and_neff(msa_slice, tier_n, l_cols);
        let neff = if ekeberg.neff.is_finite() && ekeberg.neff >= 1.0 {
            ekeberg.neff
        } else {
            1.0
        };
        distinct_neff[dt_idx] = neff;

        extract_tier_shells_and_scalars(
            &TierShellInput {
                anchor,
                msa: msa_slice,
                ins: ins_slice,
                identities: id_slice,
                weights: &ekeberg.weights,
                n_rows: tier_n,
                effective_neff: neff,
                dt_idx,
            },
            &mut out,
        );
        append_tier_apc_mi_csr(msa_slice, tier_n, l_cols, &mut scratch.mi, &mut out);

        if dt_idx + 1 == distinct_counts.len() {
            full_ekeberg_weights = ekeberg.weights;
        }
    }

    for logical_t in 0..NUM_DEPTH_TIERS {
        let dt = usize::from(tier_dedup_map[logical_t]);
        out.n_eff_tier_f16[logical_t] = f32_to_f16_bits(distinct_neff[dt]);
    }

    let full_neff = distinct_neff[distinct_counts.len() - 1];
    compute_clade_balanced_deep_targets_and_kingdom_rate(
        &DeepTargetInput {
            msa: &scratch.tier_msa[..full_n * l_cols],
            ins: &scratch.tier_ins[..full_n * l_cols],
            tax_ids: &scratch.tier_tax_ids[..full_n],
            ekeberg_weights: &full_ekeberg_weights,
            n_rows: full_n,
            l_cols,
            full_neff,
            tax_view,
        },
        &mut out,
    );
    sample_diverse_homologs(
        &scratch.tier_msa[..full_n * l_cols],
        &scratch.tier_identities[..full_n],
        full_n,
        l_cols,
        &mut out,
    );

    out
}

struct TierShellInput<'a> {
    anchor: &'a [Residue],
    msa: &'a [u8],
    ins: &'a [u8],
    identities: &'a [f32],
    weights: &'a [f32],
    n_rows: usize,
    effective_neff: f32,
    dt_idx: usize,
}

fn extract_tier_shells_and_scalars(inp: &TierShellInput<'_>, out: &mut ExtractedPhyloMsa) {
    append_tier_phylo_shells(inp, out);
    append_tier_per_residue_scalars(inp, out);
}

fn append_tier_phylo_shells(inp: &TierShellInput<'_>, out: &mut ExtractedPhyloMsa) {
    let l_cols = inp.anchor.len();
    let mut shell_rows: [Vec<usize>; NUM_PHYLO_SHELLS] = [Vec::new(), Vec::new(), Vec::new()];
    shell_rows[0].push(0);
    for (r, &id) in inp.identities.iter().enumerate().take(inp.n_rows).skip(1) {
        if id > 0.70 {
            shell_rows[0].push(r);
        } else if id >= 0.40 {
            shell_rows[1].push(r);
        } else {
            shell_rows[2].push(r);
        }
    }

    for (s_idx, rows) in shell_rows.iter().enumerate() {
        let populated = if s_idx == 0 {
            rows.len() >= 2
        } else {
            !rows.is_empty()
        };
        if !populated {
            continue;
        }
        let bit_idx = inp.dt_idx * NUM_PHYLO_SHELLS + s_idx;
        out.shell_present_mask |= 1u16 << bit_idx;
        let shell_neff: f64 = rows
            .iter()
            .map(|&r| f64::from(inp.weights.get(r).copied().unwrap_or(0.0).max(0.0)))
            .sum();
        #[expect(
            clippy::cast_possible_truncation,
            reason = "log1p(shell_neff) for <= 512 rows is strictly in [0.0, 6.3]"
        )]
        let log_neff_f32 = shell_neff.max(0.0).ln_1p() as f32;
        out.shell_log1p_neff_f16[bit_idx] = f32_to_f16_bits(log_neff_f32);

        let base_len = out.phylo_shells_u8.len();
        out.phylo_shells_u8
            .resize(base_len + l_cols * NUM_AA_CHANNELS, 0);
        for c in 0..l_cols {
            let mut aa_w = [0.0f64; NUM_AA_CHANNELS];
            for &r in rows {
                let b = inp.msa[r * l_cols + c];
                if b < FLAT_MSA_GAP_BYTE {
                    let w = f64::from(inp.weights.get(r).copied().unwrap_or(0.0));
                    if w.is_finite() && w > 0.0 {
                        aa_w[usize::from(b)] += w;
                    }
                }
            }
            let quant = quantize_simplex_20_u8(&aa_w);
            let dst = base_len + c * NUM_AA_CHANNELS;
            out.phylo_shells_u8[dst..dst + NUM_AA_CHANNELS].copy_from_slice(&quant);
        }
    }
}

fn append_tier_per_residue_scalars(inp: &TierShellInput<'_>, out: &mut ExtractedPhyloMsa) {
    let l_cols = inp.anchor.len();
    let gemme_t_jet = if inp.n_rows >= MIN_GEMME_SAMPLED_ROWS {
        compute_gemme_epistasis_from_flat_msa(inp.anchor, inp.msa, inp.n_rows, inp.effective_neff)
            .map(|g| g.t_jet)
    } else {
        None
    };

    let inv_log2_20 = 1.0f64 / 20.0f64.log2();
    let scalar_base = out.phylo_tier_scalars_f16.len();
    out.phylo_tier_scalars_f16
        .resize(scalar_base + l_cols * NUM_TIER_SCALAR_CHANNELS, 0);

    for c in 0..l_cols {
        let mut total_w = 0.0f64;
        let mut non_gap_w = 0.0f64;
        let mut ins_w = 0.0f64;
        let mut branch_sub_num = 0.0f64;
        let mut branch_sub_den = 0.0f64;
        let mut aa_w = [0.0f64; NUM_AA_CHANNELS];
        let anchor_aa = inp.msa[c];

        for r in 0..inp.n_rows {
            let w = f64::from(inp.weights.get(r).copied().unwrap_or(0.0));
            if !(w.is_finite() && w > 0.0) {
                continue;
            }
            total_w += w;
            if inp.ins[r * l_cols + c] != 0 {
                ins_w += w;
            }
            let b = inp.msa[r * l_cols + c];
            if b < FLAT_MSA_GAP_BYTE {
                aa_w[usize::from(b)] += w;
                non_gap_w += w;
                if r > 0 && anchor_aa < FLAT_MSA_GAP_BYTE {
                    let div = f64::from((1.0 - inp.identities[r]).clamp(0.05, 1.0));
                    let bw = w / div;
                    branch_sub_den += bw;
                    if b != anchor_aa {
                        branch_sub_num += bw;
                    }
                }
            }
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

        let dst = scalar_base + c * NUM_TIER_SCALAR_CHANNELS;
        out.phylo_tier_scalars_f16[dst] = f32_to_f16_bits(t_jet);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "branch_rate, gap_frac, and ins_rate are strictly clamped to [0.0, 1.0]"
        )]
        {
            out.phylo_tier_scalars_f16[dst + 1] = f32_to_f16_bits(branch_rate as f32);
            out.phylo_tier_scalars_f16[dst + 2] = f32_to_f16_bits(gap_frac as f32);
            out.phylo_tier_scalars_f16[dst + 3] = f32_to_f16_bits(ins_rate as f32);
        }
    }
}

/// Bounded `M_max = 384` active-column coverage-damped bitmask APC-MI CSR builder reusing
/// `SampledRowBitmask` and `pvault_core::packed::c_log2_c_f64_lut()` (`INV-VEP-GRAPH-EDGES-1`).
fn append_tier_apc_mi_csr(
    msa: &[u8],
    n_rows: usize,
    l_cols: usize,
    scratch: &mut BitmaskMiScratch,
    out: &mut ExtractedPhyloMsa,
) {
    let edge_base = u32::try_from(out.apc_edge_dst_u16.len()).unwrap_or(u32::MAX);
    if n_rows < 4 || l_cols <= MIN_EPISTASIS_SEQ_SEP {
        out.apc_local_row_offsets
            .extend(core::iter::repeat_n(edge_base, l_cols + 1));
        return;
    }

    build_active_mi_columns(msa, n_rows, l_cols, scratch);
    if scratch.active_cols.len() < 2 {
        out.apc_local_row_offsets
            .extend(core::iter::repeat_n(edge_base, l_cols + 1));
        return;
    }

    let mean_mi = compute_pairwise_damped_mi_matrix(scratch);
    emit_top_k_apc_edges(l_cols, mean_mi, scratch, out);
}

fn build_active_mi_columns(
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

    if scored_cols.len() > APC_MI_MAX_ACTIVE_COLS {
        scored_cols.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        scored_cols.truncate(APC_MI_MAX_ACTIVE_COLS);
    }
    scored_cols.sort_unstable_by_key(|&(_, c)| c);
    scratch.active_cols.clear();
    scratch
        .active_cols
        .extend(scored_cols.iter().map(|&(_, c)| c));
}

fn compute_pairwise_damped_mi_matrix(scratch: &mut BitmaskMiScratch) -> f64 {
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

fn emit_top_k_apc_edges(
    l_cols: usize,
    mean_mi: f64,
    scratch: &BitmaskMiScratch,
    out: &mut ExtractedPhyloMsa,
) {
    let m = scratch.active_cols.len();
    let inv_m_minus_1 = 1.0 / ((m.saturating_sub(1).max(1)) as f64);
    let mut col_to_active = vec![usize::MAX; l_cols];
    for (idx, &c) in scratch.active_cols.iter().enumerate() {
        col_to_active[c] = idx;
    }

    let mut top_buf: Vec<(f32, u16)> = Vec::with_capacity(m);
    for (c, &ia) in col_to_active.iter().enumerate() {
        let cur_off = u32::try_from(out.apc_edge_dst_u16.len()).unwrap_or(u32::MAX);
        out.apc_local_row_offsets.push(cur_off);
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
        top_buf.truncate(TOP_K_APCMI);
        for &(val, dst) in &top_buf {
            if usize::from(dst) != c && usize::from(dst) < l_cols {
                out.apc_edge_dst_u16.push(dst);
                out.apc_edge_val_f16.push(f32_to_f16_bits(val));
            }
        }
    }
    let final_off = u32::try_from(out.apc_edge_dst_u16.len()).unwrap_or(u32::MAX);
    out.apc_local_row_offsets.push(final_off);
}

struct DeepTargetInput<'a> {
    msa: &'a [u8],
    ins: &'a [u8],
    tax_ids: &'a [u32],
    ekeberg_weights: &'a [f32],
    n_rows: usize,
    l_cols: usize,
    full_neff: f32,
    tax_view: Option<&'a TaxPvtaxView>,
}

fn resolve_clade_weights_and_kingdoms(
    tax_ids: &[u32],
    ekeberg_weights: &[f32],
    tax_view: Option<&TaxPvtaxView>,
) -> (Vec<f64>, Vec<u8>, u8) {
    let n_rows = tax_ids.len();
    let mut clade_keys = vec![0u32; n_rows];
    let mut row_kingdom = vec![0u8; n_rows];
    let mut clade_counts: HashMap<u32, u32> = HashMap::new();
    let mut kingdom_mask = 0u8;

    if let Some(tv) = tax_view {
        for r in 0..n_rows {
            let raw_tid = tax_ids[r];
            let Some(tid) = TaxId::new(raw_tid) else {
                continue;
            };
            if let Some(sk) = tv.superkingdom_tax_id(tid) {
                let kbit = match sk.get() {
                    NCBI_BACTERIA => kingdom_bits::BACTERIA,
                    NCBI_ARCHAEA => kingdom_bits::ARCHAEA,
                    NCBI_EUKARYOTA => kingdom_bits::EUKARYOTA,
                    NCBI_VIRUSES => kingdom_bits::VIRUSES,
                    _ => 0,
                };
                row_kingdom[r] = kbit;
                kingdom_mask |= kbit;
            }
            let clade = tv.normalize_to_species(tid).map_or(raw_tid, TaxId::get);
            clade_keys[r] = clade;
            *clade_counts.entry(clade).or_insert(0) += 1;
        }
    }

    let mut clade_w = vec![0.0f64; n_rows];
    for r in 0..n_rows {
        let ew = f64::from(ekeberg_weights.get(r).copied().unwrap_or(0.0));
        if !(ew.is_finite() && ew > 0.0) {
            continue;
        }
        let c_key = clade_keys[r];
        let factor = if c_key != 0 {
            let cnt = f64::from(clade_counts.get(&c_key).copied().unwrap_or(1).max(1));
            1.0 / cnt.sqrt()
        } else {
            1.0
        };
        clade_w[r] = ew * factor;
    }
    (clade_w, row_kingdom, kingdom_mask)
}

fn compute_clade_balanced_deep_targets_and_kingdom_rate(
    inp: &DeepTargetInput<'_>,
    out: &mut ExtractedPhyloMsa,
) {
    let (clade_w, row_kingdom, kingdom_mask) =
        resolve_clade_weights_and_kingdoms(inp.tax_ids, inp.ekeberg_weights, inp.tax_view);
    out.kingdom_breadth_mask = kingdom_mask;
    out.has_phylo_kingdom_rate =
        inp.tax_view.is_some() && inp.full_neff >= 5.0 && kingdom_mask != 0;

    for c in 0..inp.l_cols {
        summarize_deep_target_column(c, inp, &clade_w, &row_kingdom, out);
    }
}

fn summarize_deep_target_column(
    c: usize,
    inp: &DeepTargetInput<'_>,
    clade_w: &[f64],
    row_kingdom: &[u8],
    out: &mut ExtractedPhyloMsa,
) {
    let l_cols = inp.l_cols;
    let inv_log2_20 = 1.0f64 / 20.0f64.log2();
    let mut eligible_count = 0usize;
    let mut ew_total = 0.0f64;
    let mut ew_non_gap = 0.0f64;
    let mut ew_aa = [0.0f64; NUM_AA_CHANNELS];
    let mut cw_total = 0.0f64;
    let mut cw_non_gap = 0.0f64;
    let mut cw_ins = 0.0f64;
    let mut cw_aa = [0.0f64; NUM_AA_CHANNELS];
    let mut cw_diff = 0.0f64;
    let mut k_present = [0u32; 4];
    let mut k_match = [0u32; 4];
    let anchor_aa = inp.msa[c];

    for r in 0..inp.n_rows {
        let ew = f64::from(inp.ekeberg_weights.get(r).copied().unwrap_or(0.0));
        let cw = clade_w[r];
        if !(ew.is_finite() && ew > 0.0 && cw.is_finite() && cw > 0.0) {
            continue;
        }
        eligible_count += 1;
        ew_total += ew;
        cw_total += cw;
        if inp.ins[r * l_cols + c] != 0 {
            cw_ins += cw;
        }
        let b = inp.msa[r * l_cols + c];
        if b < FLAT_MSA_GAP_BYTE {
            let bi = usize::from(b);
            ew_aa[bi] += ew;
            ew_non_gap += ew;
            cw_aa[bi] += cw;
            cw_non_gap += cw;
            if anchor_aa < FLAT_MSA_GAP_BYTE && b != anchor_aa {
                cw_diff += cw;
            }
            let kb = row_kingdom[r];
            if kb != 0 {
                let k_idx = usize::try_from(kb.trailing_zeros()).unwrap_or(0);
                if k_idx < 4 {
                    k_present[k_idx] += 1;
                    if b == anchor_aa {
                        k_match[k_idx] += 1;
                    }
                }
            }
        }
    }

    if eligible_count < 2 || ew_total <= 0.0 || cw_total <= 0.0 {
        return;
    }
    out.has_msa_col[c] = true;

    write_pvtopo_msa_col(c, ew_total, ew_non_gap, &ew_aa, inv_log2_20, out);
    write_clade_deep_target_col(
        c, cw_total, cw_non_gap, cw_ins, cw_diff, &cw_aa, &k_present, &k_match, out,
    );
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "gap fraction, AA probabilities, and normalized entropy are strictly in [0.0, 1.0]"
)]
fn write_pvtopo_msa_col(
    c: usize,
    ew_total: f64,
    ew_non_gap: f64,
    ew_aa: &[f64; NUM_AA_CHANNELS],
    inv_log2_20: f64,
    out: &mut ExtractedPhyloMsa,
) {
    let p_base = c * PVTOPO_MSA_CHANNELS;
    out.pvtopo_msa_profile_f32[p_base + 20] = (1.0 - ew_non_gap / ew_total).clamp(0.0, 1.0) as f32;
    if ew_non_gap > 0.0 {
        let inv_ng = 1.0 / ew_non_gap;
        let mut h = 0.0f64;
        for (a, &wa) in ew_aa.iter().enumerate() {
            if wa > 0.0 {
                let p = (wa * inv_ng).clamp(0.0, 1.0);
                out.pvtopo_msa_profile_f32[p_base + a] = p as f32;
                h -= p * p.log2();
            }
        }
        out.pvtopo_msa_profile_f32[p_base + 21] = (h * inv_log2_20).clamp(0.0, 1.0) as f32;
    } else {
        out.pvtopo_msa_profile_f32[p_base + 20] = 1.0;
        out.pvtopo_msa_profile_f32[p_base + 21] = 1.0;
    }
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::too_many_arguments,
    reason = "column summary writes clamped [0.0, 1.0] probabilities and rates to f16"
)]
fn write_clade_deep_target_col(
    c: usize,
    cw_total: f64,
    cw_non_gap: f64,
    cw_ins: f64,
    cw_diff: f64,
    cw_aa: &[f64; NUM_AA_CHANNELS],
    k_present: &[u32; 4],
    k_match: &[u32; 4],
    out: &mut ExtractedPhyloMsa,
) {
    let q_base = c * NUM_AA_CHANNELS;
    if cw_non_gap > 0.0 {
        let inv_ng = 1.0 / cw_non_gap;
        for (a, &wa) in cw_aa.iter().enumerate() {
            let p = (wa * inv_ng).clamp(0.0, 1.0) as f32;
            out.deep_aa_target_f16[q_base + a] = f32_to_f16_bits(p);
        }
    } else {
        out.deep_aa_target_f16[q_base..q_base + NUM_AA_CHANNELS].fill(f32_to_f16_bits(0.05));
    }

    out.deep_del_prob_f16[c] =
        f32_to_f16_bits((1.0 - cw_non_gap / cw_total).clamp(0.0, 1.0) as f32);
    out.deep_ins_prob_f16[c] = f32_to_f16_bits((cw_ins / cw_total).clamp(0.0, 1.0) as f32);

    if out.has_phylo_kingdom_rate {
        let mut k_obs = 0u32;
        let mut k_cons_sum = 0.0f64;
        for k in 0..4 {
            if k_present[k] > 0 {
                k_obs += 1;
                k_cons_sum += f64::from(k_match[k]) / f64::from(k_present[k]);
            }
        }
        let k_cons = if k_obs > 0 {
            (k_cons_sum / f64::from(k_obs)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let evol_rate = if cw_non_gap > 0.0 {
            (cw_diff / cw_non_gap).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let kb_base = c * NUM_KINGDOM_RATE_CHANNELS;
        out.phylo_kingdom_rate_f16[kb_base] = f32_to_f16_bits(k_cons as f32);
        out.phylo_kingdom_rate_f16[kb_base + 1] = f32_to_f16_bits(evol_rate as f32);
    }
}

/// Greedily samples up to `MAX_HOMOLOGS = 8` diverse aligned homologs in `[30%, 85%]` identity
/// and `>= 50%` anchor coverage maximizing minimum pairwise Hamming distance (`INV-VEP-GRAPH-EDGES-1`).
fn sample_diverse_homologs(
    msa: &[u8],
    identities: &[f32],
    n_rows: usize,
    l_cols: usize,
    out: &mut ExtractedPhyloMsa,
) {
    if n_rows <= 1 || l_cols == 0 {
        return;
    }
    let min_cov = l_cols.div_ceil(2);
    let mut eligible: Vec<usize> = Vec::new();
    for r in 1..n_rows {
        let id = identities[r];
        if !(0.30..=0.85).contains(&id) {
            continue;
        }
        let row = &msa[r * l_cols..(r + 1) * l_cols];
        let cov = row.iter().filter(|&&b| b < FLAT_MSA_GAP_BYTE).count();
        if cov >= min_cov {
            eligible.push(r);
        }
    }
    if eligible.is_empty() {
        // Fallback: relax identity band to [20%, 95%] with >= 50% coverage if strict band empty.
        for r in 1..n_rows {
            let id = identities[r];
            if !(0.20..=0.95).contains(&id) {
                continue;
            }
            let row = &msa[r * l_cols..(r + 1) * l_cols];
            let cov = row.iter().filter(|&&b| b < FLAT_MSA_GAP_BYTE).count();
            if cov >= min_cov {
                eligible.push(r);
            }
        }
    }
    if eligible.is_empty() {
        return;
    }

    let mut chosen: Vec<usize> = Vec::with_capacity(MAX_HOMOLOGS);
    let mut min_dist = vec![usize::MAX; eligible.len()];
    // Seed with candidate closest to 55% identity (sweet spot for Potts pseudolikelihood).
    let first_idx = eligible
        .iter()
        .enumerate()
        .min_by(|&(_, &ra), &(_, &rb)| {
            (identities[ra] - 0.55)
                .abs()
                .total_cmp(&(identities[rb] - 0.55).abs())
                .then_with(|| ra.cmp(&rb))
        })
        .map_or(0, |(idx, _)| idx);

    let mut picked = vec![false; eligible.len()];
    let mut last_idx = first_idx;
    while chosen.len() < MAX_HOMOLOGS {
        picked[last_idx] = true;
        let last_row_id = eligible[last_idx];
        chosen.push(last_row_id);
        if chosen.len() >= MAX_HOMOLOGS || chosen.len() >= eligible.len() {
            break;
        }
        let last_slice = &msa[last_row_id * l_cols..(last_row_id + 1) * l_cols];
        let mut best_next = None;
        let mut best_d = 0usize;
        for (i, &cand_row_id) in eligible.iter().enumerate() {
            if picked[i] {
                continue;
            }
            let cand_slice = &msa[cand_row_id * l_cols..(cand_row_id + 1) * l_cols];
            let d = last_slice
                .iter()
                .zip(cand_slice.iter())
                .filter(|&(&a, &b)| a != b)
                .count();
            if d < min_dist[i] {
                min_dist[i] = d;
            }
            if best_next.is_none() || min_dist[i] > best_d {
                best_d = min_dist[i];
                best_next = Some(i);
            }
        }
        let Some(next_i) = best_next else {
            break;
        };
        last_idx = next_i;
    }

    out.homolog_count = u8::try_from(chosen.len()).unwrap_or(0);
    out.homolog_aa_u8.reserve(chosen.len() * l_cols);
    for r in chosen {
        let row = &msa[r * l_cols..(r + 1) * l_cols];
        for &b in row {
            out.homolog_aa_u8
                .push(if b < 20 { b } else { UNKNOWN_OR_GAP_AA_U8 });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::f16_bits_to_f32;

    #[test]
    fn nested_tiers_shells_apc_mi_deep_targets_and_homologs() {
        let l = 40;
        let anchor: Vec<Residue> = (0..l)
            .map(|i| Residue::from_u8(u8::try_from(i % 20).unwrap_or(0)).unwrap_or(Residue::A))
            .collect();
        let n_rows = 80;
        let mut flat_msa = vec![0u8; n_rows * l];
        let mut flat_ins = vec![0u8; n_rows * l];
        let mut tax_ids = vec![0u32; n_rows];

        for c in 0..l {
            flat_msa[c] = anchor[c].as_u8();
        }
        // Build correlated columns 2 and 25 + varying identity shells.
        for r in 1..n_rows {
            tax_ids[r] = u32::try_from(1000 + (r % 10)).unwrap_or(1000);
            let mut_rate = if r < 20 {
                5 // >70% close shell
            } else if r < 50 {
                2 // 40-70% mid shell
            } else {
                1 // <40% deep shell
            };
            for c in 0..l {
                let base = anchor[c].as_u8();
                flat_msa[r * l + c] = if (c + r) % mut_rate == 0 && c != 2 && c != 25 {
                    u8::try_from((usize::from(base) + r) % 20).unwrap_or(0)
                } else {
                    base
                };
            }
            // Strong coevolution coupling between columns 2 and 25.
            let coupled_aa = u8::try_from(r % 4).unwrap_or(0);
            flat_msa[r * l + 2] = coupled_aa;
            flat_msa[r * l + 25] = coupled_aa + 4;
            if r % 4 == 0 {
                flat_ins[r * l + 10] = 1;
            }
        }

        let res =
            summarize_aligned_pool_for_test(&anchor, &flat_msa, &flat_ins, &tax_ids, 42, None);
        assert!(res.has_msa);
        assert_eq!(res.num_distinct_tiers, 3);
        assert_eq!(res.tier_dedup_map, [0, 1, 2]);
        assert!(res.shell_present_mask != 0);
        // Every populated shell block must sum to 255 per residue.
        let pop_shells = res.shell_present_mask.count_ones() as usize;
        assert_eq!(res.phylo_shells_u8.len(), pop_shells * l * 20);
        for blk in 0..pop_shells {
            for c in 0..l {
                let off = (blk * l + c) * 20;
                let s: u32 = res.phylo_shells_u8[off..off + 20]
                    .iter()
                    .map(|&v| u32::from(v))
                    .sum();
                assert_eq!(s, 255);
            }
        }
        // Deep target distribution normalized to ~1.0 everywhere has_msa_col == true.
        for c in 0..l {
            assert!(res.has_msa_col[c]);
            let sum: f32 = (0..20)
                .map(|a| f16_bits_to_f32(res.deep_aa_target_f16[c * 20 + a]))
                .sum();
            assert!((sum - 1.0).abs() <= 2e-2, "col {c} sum={sum}");
        }
        // Insertion rate at column 10 must be > 0.
        assert!(f16_bits_to_f32(res.deep_ins_prob_f16[10]) > 0.1);
        // Diverse homologs sampled.
        assert!((1..=8).contains(&res.homolog_count));
        assert_eq!(res.homolog_aa_u8.len(), usize::from(res.homolog_count) * l);
        // Full-tier APC-MI must detect the coupled pair (2, 25).
        let full_row_base = 2 * (l + 1);
        let s2 = res.apc_local_row_offsets[full_row_base + 2] as usize;
        let e2 = res.apc_local_row_offsets[full_row_base + 3] as usize;
        assert!(
            res.apc_edge_dst_u16[s2..e2].contains(&25),
            "expected coupled partner 25 in {:?}",
            &res.apc_edge_dst_u16[s2..e2]
        );
    }
}
