//! Single-Decode Nested 3-Tier Phylogenetic MSA, Coevolution (Bounded APC-MI CSR),
//! Clade-Balanced Deep Targets (`q_phylo` + Indel Rates), Cross-Kingdom Conservation,
//! and Diverse Homolog Sampling (`INV-VEP-PHYLO-MSA-1`, `INV-VEP-GRAPH-EDGES-1`).

use crate::types::{
    AuxPresenceFlags, MAX_HOMOLOGS, MsaDepthTier, MsaSourceKind, NUM_AA_CHANNELS, NUM_DEPTH_TIERS,
    NUM_KINGDOM_RATE_CHANNELS, NUM_PHYLO_SHELLS, NUM_TIER_SCALAR_CHANNELS, UNKNOWN_OR_GAP_AA_U8,
    f32_to_f16_bits, kingdom_bits,
};
use pvault_codec::delta_codec::{CENTROID_GAP_BYTE, DeltaDecodeContext};
use pvault_core::biophysics::pvtopo::PVTOPO_MSA_CHANNELS;
use pvault_core::epistasis::FLAT_MSA_GAP_BYTE;
use pvault_core::types::{
    ClusterId, ClusterMemberRole, ConstructPos0, RawClusterMeta, Residue, SeqId, TaxId,
};
use pvault_query::dms_scoring::vep_features::{
    BitmaskMiScratch, Shell0AnchorPolicy, TierPhyloShellSink, TierPhyloSummaryInput,
    append_bitmask_apc_mi_csr, build_centroid_to_anchor_map, compute_row_identity_to_anchor,
    decode_delta_record_cols_and_ins, deterministic_homolog_permutation, stride_sample_member_ids,
    summarize_tier_per_residue_scalars_into, summarize_tier_phylo_shells_into,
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
    c_to_q: &'a [Option<ConstructPos0>],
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
                decode_delta_record_cols_and_ins(
                    &ctx,
                    rec,
                    &mut scratch.col_buf,
                    &mut scratch.ins_buf,
                )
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
        let Some(q0) = q_col else {
            continue;
        };
        let qi = q0.as_usize();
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
    let perm = deterministic_homolog_permutation(n_rows, seq_hash64);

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

struct ExtractedPhyloShellSink<'a> {
    dt_idx: usize,
    out: &'a mut ExtractedPhyloMsa,
}

impl TierPhyloShellSink for ExtractedPhyloShellSink<'_> {
    fn begin_shell(
        &mut self,
        shell_idx: usize,
        log1p_neff_f16: u16,
        profile_bytes: usize,
    ) -> &mut [u8] {
        let bit_idx = self.dt_idx * NUM_PHYLO_SHELLS + shell_idx;
        self.out.shell_present_mask |= 1u16 << bit_idx;
        self.out.shell_log1p_neff_f16[bit_idx] = log1p_neff_f16;
        let base_len = self.out.phylo_shells_u8.len();
        self.out.phylo_shells_u8.resize(base_len + profile_bytes, 0);
        &mut self.out.phylo_shells_u8[base_len..]
    }
}

fn extract_tier_shells_and_scalars(inp: &TierShellInput<'_>, out: &mut ExtractedPhyloMsa) {
    let summary_in = TierPhyloSummaryInput {
        anchor: inp.anchor,
        msa: inp.msa,
        ins: inp.ins,
        identities: inp.identities,
        weights: inp.weights,
        n_rows: inp.n_rows,
        effective_neff: inp.effective_neff,
    };
    let mut shell_sink = ExtractedPhyloShellSink {
        dt_idx: inp.dt_idx,
        out,
    };
    summarize_tier_phylo_shells_into(
        &summary_in,
        Shell0AnchorPolicy::IncludeAnchorForLegacyShards,
        &mut shell_sink,
    );

    let l_cols = inp.anchor.len();
    let scalar_base = out.phylo_tier_scalars_f16.len();
    out.phylo_tier_scalars_f16
        .resize(scalar_base + l_cols * NUM_TIER_SCALAR_CHANNELS, 0);
    summarize_tier_per_residue_scalars_into(&summary_in, |c, col_f16, _has_col| {
        let dst = scalar_base + c * NUM_TIER_SCALAR_CHANNELS;
        out.phylo_tier_scalars_f16[dst..dst + NUM_TIER_SCALAR_CHANNELS].copy_from_slice(&col_f16);
    });
}

/// Bounded `M_max = 384` active-column coverage-damped bitmask APC-MI CSR builder reusing
/// `pvault_query::dms_scoring::vep_features::append_bitmask_apc_mi_csr` (`INV-VEP-GRAPH-EDGES-1`).
fn append_tier_apc_mi_csr(
    msa: &[u8],
    n_rows: usize,
    l_cols: usize,
    scratch: &mut BitmaskMiScratch,
    out: &mut ExtractedPhyloMsa,
) {
    append_bitmask_apc_mi_csr(
        msa,
        n_rows,
        l_cols,
        scratch,
        &mut out.apc_local_row_offsets,
        &mut out.apc_edge_dst_u16,
        &mut out.apc_edge_val_f16,
    );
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
        &CladeDeepTargetColStats {
            col: c,
            cw_total,
            cw_non_gap,
            cw_ins,
            cw_diff,
            cw_aa: &cw_aa,
            k_present: &k_present,
            k_match: &k_match,
        },
        out,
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

#[derive(Copy, Clone)]
struct CladeDeepTargetColStats<'a> {
    col: usize,
    cw_total: f64,
    cw_non_gap: f64,
    cw_ins: f64,
    cw_diff: f64,
    cw_aa: &'a [f64; NUM_AA_CHANNELS],
    k_present: &'a [u32; 4],
    k_match: &'a [u32; 4],
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "column summary writes clamped [0.0, 1.0] probabilities and rates to f16"
)]
fn write_clade_deep_target_col(stats: &CladeDeepTargetColStats<'_>, out: &mut ExtractedPhyloMsa) {
    let c = stats.col;
    let q_base = c * NUM_AA_CHANNELS;
    if stats.cw_non_gap > 0.0 {
        let inv_ng = 1.0 / stats.cw_non_gap;
        for (a, &wa) in stats.cw_aa.iter().enumerate() {
            let p = (wa * inv_ng).clamp(0.0, 1.0) as f32;
            out.deep_aa_target_f16[q_base + a] = f32_to_f16_bits(p);
        }
    } else {
        out.deep_aa_target_f16[q_base..q_base + NUM_AA_CHANNELS].fill(f32_to_f16_bits(0.05));
    }

    out.deep_del_prob_f16[c] =
        f32_to_f16_bits((1.0 - stats.cw_non_gap / stats.cw_total).clamp(0.0, 1.0) as f32);
    out.deep_ins_prob_f16[c] =
        f32_to_f16_bits((stats.cw_ins / stats.cw_total).clamp(0.0, 1.0) as f32);

    if out.has_phylo_kingdom_rate {
        let mut k_obs = 0u32;
        let mut k_cons_sum = 0.0f64;
        for k in 0..4 {
            if stats.k_present[k] > 0 {
                k_obs += 1;
                k_cons_sum += f64::from(stats.k_match[k]) / f64::from(stats.k_present[k]);
            }
        }
        let k_cons = if k_obs > 0 {
            (k_cons_sum / f64::from(k_obs)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let evol_rate = if stats.cw_non_gap > 0.0 {
            (stats.cw_diff / stats.cw_non_gap).clamp(0.0, 1.0)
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

    fn build_multi_shell_parity_pool(
        n_rows: usize,
        l: usize,
    ) -> (Vec<Residue>, Vec<u8>, Vec<u8>, Vec<u32>) {
        let anchor: Vec<Residue> = (0..l)
            .map(|i| Residue::from_u8(u8::try_from(i % 20).unwrap_or(0)).expect("aa"))
            .collect();
        let mut flat_msa = vec![0u8; n_rows * l];
        let mut flat_ins = vec![0u8; n_rows * l];
        let tax_ids = vec![9606u32; n_rows];

        for c in 0..l {
            flat_msa[c] = anchor[c].as_u8();
        }
        for r in 1..n_rows {
            // Partition across close (>0.70), mid (0.40..=0.70), and distant (<0.40) shells.
            let mut_count = match r % 3 {
                0 => 3,  // ~87.5% ID -> shell 0
                1 => 11, // ~54.2% ID -> shell 1
                _ => 18, // ~25.0% ID -> shell 2
            };
            for c in 0..l {
                let base = anchor[c].as_u8();
                flat_msa[r * l + c] = if c < mut_count {
                    if (r + c) % 7 == 0 {
                        FLAT_MSA_GAP_BYTE
                    } else {
                        u8::try_from((usize::from(base) + r + 1) % 20).unwrap_or(0)
                    }
                } else {
                    base
                };
            }
            if r % 2 == 0 {
                flat_ins[r * l + (r % l)] = 1;
            }
        }
        (anchor, flat_msa, flat_ins, tax_ids)
    }

    #[test]
    fn train_vs_inference_full_tier_shells_and_scalars_are_bit_exact() {
        use pvault_query::dms_scoring::vep_features::{
            VepPhyloMsaScratch, summarize_full_tier_phylo_msa,
        };

        // Test both entropy-fallback (`n_rows = 6 < MIN_GEMME_SAMPLED_ROWS`) and full GEMME
        // `t_jet` (`n_rows = 40 >= MIN_GEMME_SAMPLED_ROWS`) across all 3 identity shells, gaps,
        // and insertions.
        for n_rows in [6usize, 40usize] {
            let l = 24usize;
            let (anchor, flat_msa, flat_ins, tax_ids) = build_multi_shell_parity_pool(n_rows, l);

            let seed = 0xCAFE_BABE_1234_5678u64;
            let train_res = summarize_aligned_pool_for_test(
                &anchor, &flat_msa, &flat_ins, &tax_ids, seed, None,
            );
            let mut scratch = VepPhyloMsaScratch::new();
            let inf_res = summarize_full_tier_phylo_msa(
                &anchor,
                &flat_msa,
                &flat_ins,
                n_rows,
                seed,
                Shell0AnchorPolicy::IncludeAnchorForLegacyShards,
                &mut scratch,
            )
            .expect("inference summary");

            // Full tier is always the last distinct tier (`dt_full = num_distinct_tiers - 1`).
            let dt_full = usize::from(train_res.num_distinct_tiers) - 1;
            let full_neff_f16 = train_res.n_eff_tier_f16[MsaDepthTier::Full as usize];
            assert_eq!(
                f32_to_f16_bits(inf_res.n_eff_full),
                full_neff_f16,
                "n_rows={n_rows}: full-tier n_eff f16 bits must match bit-for-bit"
            );

            // Walk populated shell blocks in `train_res.phylo_shells_u8` up to `dt_full`.
            let mut train_block_idx = 0usize;
            for bit in 0..(dt_full * NUM_PHYLO_SHELLS) {
                if (train_res.shell_present_mask & (1u16 << bit)) != 0 {
                    train_block_idx += 1;
                }
            }
            for s_idx in 0..NUM_PHYLO_SHELLS {
                let bit = dt_full * NUM_PHYLO_SHELLS + s_idx;
                let train_present = (train_res.shell_present_mask & (1u16 << bit)) != 0;
                assert_eq!(
                    inf_res.shell_profiles_u8[s_idx].is_some(),
                    train_present,
                    "n_rows={n_rows}, shell={s_idx}: presence mismatch"
                );
                if train_present {
                    assert_eq!(
                        f32_to_f16_bits(inf_res.shell_log1p_neff[s_idx]),
                        train_res.shell_log1p_neff_f16[bit],
                        "n_rows={n_rows}, shell={s_idx}: log1p(neff) f16 bits mismatch"
                    );
                    let off = train_block_idx * l * NUM_AA_CHANNELS;
                    let train_prof = &train_res.phylo_shells_u8[off..off + l * NUM_AA_CHANNELS];
                    let inf_prof = inf_res.shell_profiles_u8[s_idx]
                        .as_deref()
                        .expect("present shell profile");
                    assert_eq!(
                        inf_prof, train_prof,
                        "n_rows={n_rows}, shell={s_idx}: quantized u8 simplex profile mismatch"
                    );
                    train_block_idx += 1;
                }
            }

            // Per-residue scalars must match bit-for-bit in IEEE-754 f16 representation.
            let scalar_base = dt_full * l * NUM_TIER_SCALAR_CHANNELS;
            let train_scalars_f16 = &train_res.phylo_tier_scalars_f16
                [scalar_base..scalar_base + l * NUM_TIER_SCALAR_CHANNELS];
            let inf_scalars_f16: Vec<u16> = inf_res
                .tier_scalars
                .iter()
                .map(|&v| f32_to_f16_bits(v))
                .collect();
            assert_eq!(
                inf_scalars_f16, train_scalars_f16,
                "n_rows={n_rows}: per-residue scalar f16 bits mismatch"
            );
        }
    }
}
