//! Single-Decode Nested 3-Tier Phylogenetic MSA, Coevolution (Bounded APC-MI CSR),
//! Clade-Balanced Deep Targets (`q_phylo` + Indel Rates), Cross-Kingdom Conservation,
//! and Diverse Homolog Sampling (`INV-VEP-PHYLO-MSA-1`, `INV-VEP-GRAPH-EDGES-1`).

use crate::types::{
    AuxPresenceFlags, MAX_HOMOLOGS, MsaDepthTier, MsaSourceKind, NUM_AA_CHANNELS, NUM_DEPTH_TIERS,
    NUM_INDEL_HMM_CHANNELS, NUM_KINGDOM_RATE_CHANNELS, NUM_PHYLO_SHELLS, NUM_TIER_SCALAR_CHANNELS,
    UNKNOWN_OR_GAP_AA_U8, VepShardFormatVersion, f32_to_f16_bits, kingdom_bits,
    quantize_simplex_20_u8,
};
use core::ops::ControlFlow;
use pvault_codec::delta_codec::{
    CENTROID_GAP_BYTE, DeltaDecodeContext, DeltaOpVisitor, MemberFrameView,
    drive_rans_delta_visitor,
};
use pvault_core::biophysics::pvtopo::PVTOPO_MSA_CHANNELS;
use pvault_core::blosum::decode_sub_rank;
use pvault_core::epistasis::FLAT_MSA_GAP_BYTE;
use pvault_core::types::{
    ClusterId, ClusterMemberRole, ConstructPos0, RawClusterMeta, Residue, SeqId, SubRank, TaxId,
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
/// Hard per-homolog cap on staged canonical insertion events (`PVVSHD02` bounded-heap guard).
pub const MAX_INS_EVENTS_PER_ROW: usize = 512;
/// Hard per-protein cap on staged canonical insertion events (`<= 256 KiB` per worker).
pub const MAX_INS_EVENTS_PER_PROTEIN: usize = 65_536;
/// `N_eff` threshold below which `pfam_a` fallback supplements `uniref30_2601`.
pub const PFAM_FALLBACK_NEFF_THRESHOLD: f32 = 5.0;
/// NCBI Taxonomy IDs for the 4 domains of life (`INV-VEP-PRIVILEGED-MASK-1`).
const NCBI_BACTERIA: u32 = 2;
const NCBI_ARCHAEA: u32 = 2_157;
const NCBI_EUKARYOTA: u32 = 2_759;
const NCBI_VIRUSES: u32 = 10_239;

/// Reusable per-worker scratch buffers eliminating per-protein heap churn across Rayon waves.
pub struct PhyloMsaScratch {
    flat_msa: Vec<u8>,
    flat_ins: Vec<u8>,
    row_ins_run_len: Vec<u16>,
    row_ins_events: Vec<(u16, u8)>,
    row_ins_event_offsets: [u32; MAX_POOL_ROWS + 1],
    row_tax_ids: Vec<u32>,
    row_identities: Vec<f32>,
    col_buf: Vec<u8>,
    ins_buf: Vec<u8>,
    ins_run_len_buf: Vec<u16>,
    proj_buf: Vec<u8>,
    proj_ins_buf: Vec<u8>,
    proj_ins_run_len_buf: Vec<u16>,
    tier_msa: Vec<u8>,
    tier_ins: Vec<u8>,
    tier_tax_ids: Vec<u32>,
    tier_identities: Vec<f32>,
    tier_src_row: Vec<usize>,
    mi: BitmaskMiScratch,
}

impl Default for PhyloMsaScratch {
    fn default() -> Self {
        Self {
            flat_msa: Vec::new(),
            flat_ins: Vec::new(),
            row_ins_run_len: Vec::new(),
            row_ins_events: Vec::new(),
            row_ins_event_offsets: [0u32; MAX_POOL_ROWS + 1],
            row_tax_ids: Vec::new(),
            row_identities: Vec::new(),
            col_buf: Vec::new(),
            ins_buf: Vec::new(),
            ins_run_len_buf: Vec::new(),
            proj_buf: Vec::new(),
            proj_ins_buf: Vec::new(),
            proj_ins_run_len_buf: Vec::new(),
            tier_msa: Vec::new(),
            tier_ins: Vec::new(),
            tier_tax_ids: Vec::new(),
            tier_identities: Vec::new(),
            tier_src_row: Vec::new(),
            mi: BitmaskMiScratch::default(),
        }
    }
}

impl PhyloMsaScratch {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

/// Full-tier clade-weighted affine Durbin indel transition targets & 20-AA insertion emissions
/// (`PVVSHD02` sections `#24..#26`, strictly overhang-safe over each homolog's internal span).
#[derive(Clone, Debug, Default)]
pub struct AffineIndelSiteTargets {
    /// `[L * 4]` `f16` bits (`[p_md, p_dd, p_mi, p_ii]`), `0.0` wherever corresponding valid bit is `0`.
    pub trans_f16: Vec<u16>,
    /// `[L]` per-site 4-bit validity mask (`bit 0=p_md`, `bit 1=p_dd`, `bit 2=p_mi`, `bit 3=p_ii`).
    pub valid_u8: Vec<u8>,
    /// `[L * 20]` quantized 20-AA insertion emission simplex (row sum strictly `0` or `255`).
    pub ins_aa_u8: Vec<u8>,
    /// `true` iff at least one residue column has `valid_u8[c] != 0`.
    pub has_any_valid: bool,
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
    /// `PVVSHD02` section `#22`: `[num_distinct_tiers * L * 20]` non-anchor closest-homolog identity
    /// (`0` iff unseen in `1..tier_n`, else `round(max_id * 255).clamp(1, 255)`). Empty in `V1`.
    pub evo_clade_jump_u8: Vec<u8>,
    /// `PVVSHD02` section `#23`: `[num_distinct_tiers * L * 20]` Ekeberg-weighted evolutionary depth
    /// support (`0` whenever `evo_clade_jump_u8 == 0`). Empty in `V1`.
    pub evo_clade_depth_u8: Vec<u8>,
    /// `PVVSHD02` sections `#24..#26`: Full-tier clade-weighted affine Durbin indel targets. Empty in `V1`.
    pub affine_indel: AffineIndelSiteTargets,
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
        if !self.evo_clade_jump_u8.is_empty() {
            aux_flags.insert(AuxPresenceFlags::HAS_CLADE_JUMP);
        }
        if self.affine_indel.has_any_valid {
            aux_flags.insert(AuxPresenceFlags::HAS_INDEL_HMM);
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
///
/// Parameterized by [`VepShardFormatVersion`]:
/// - [`VepShardFormatVersion::V1`]: legacy `PVVSHD01` (`Shell0AnchorPolicy::IncludeAnchorForLegacyShards`).
/// - [`VepShardFormatVersion::V2`]: `PVVSHD02` (`Shell0AnchorPolicy::ExcludeAnchor`, continuous
///   clade-jump/depth tracks, and overhang-safe Full-tier affine Durbin indel targets).
#[must_use]
pub fn extract_phylo_msa<S: VaultStorage>(
    inputs: &PhyloMsaInputs<'_, S>,
    format: VepShardFormatVersion,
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
            format,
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
            format,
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
        format,
        scratch,
    )
}

/// Pure computational entry point summarizing an already-materialized aligned homolog pool
/// (`n_rows × l_cols`, anchor at Row 0) in `PVVSHD01` (`V1`) mode — directly unit-testable
/// without vault files.
#[must_use]
pub fn summarize_aligned_pool_for_test(
    anchor: &[Residue],
    flat_msa: &[u8],
    flat_ins: &[u8],
    row_tax_ids: &[u32],
    seq_hash64: u64,
    tax_view: Option<&TaxPvtaxView>,
) -> ExtractedPhyloMsa {
    summarize_aligned_pool_with_ins_for_test(
        anchor,
        flat_msa,
        flat_ins,
        None,
        None,
        row_tax_ids,
        seq_hash64,
        tax_view,
        VepShardFormatVersion::V1,
    )
}

/// Pure computational entry point summarizing an aligned homolog pool with optional per-row
/// insertion run lengths & `(qi, aa)` CSR events under an explicit [`VepShardFormatVersion`].
#[expect(
    clippy::too_many_arguments,
    reason = "Explicit test helper accepting full synthetic MSA pool and CSR insertion tables"
)]
#[must_use]
pub fn summarize_aligned_pool_with_ins_for_test(
    anchor: &[Residue],
    flat_msa: &[u8],
    flat_ins: &[u8],
    row_ins_run_len: Option<&[u16]>,
    row_ins_events_by_row: Option<&[&[(u16, u8)]]>,
    row_tax_ids: &[u32],
    seq_hash64: u64,
    tax_view: Option<&TaxPvtaxView>,
    format: VepShardFormatVersion,
) -> ExtractedPhyloMsa {
    let mut scratch = PhyloMsaScratch::new();
    let l_cols = anchor.len();
    let n_rows = row_tax_ids.len().min(MAX_POOL_ROWS);
    scratch
        .flat_msa
        .extend_from_slice(&flat_msa[..n_rows * l_cols]);
    scratch
        .flat_ins
        .extend_from_slice(&flat_ins[..n_rows * l_cols]);
    if let Some(runs) = row_ins_run_len {
        scratch
            .row_ins_run_len
            .extend_from_slice(&runs[..n_rows * l_cols]);
    } else {
        scratch
            .row_ins_run_len
            .extend(flat_ins[..n_rows * l_cols].iter().map(|&v| u16::from(v)));
    }
    scratch.row_ins_events.clear();
    scratch.row_ins_event_offsets[0] = 0;
    for r in 0..n_rows {
        if let Some(by_row) = row_ins_events_by_row
            && let Some(evs) = by_row.get(r)
        {
            let mut added = 0usize;
            for &(qi, aa) in *evs {
                if added >= MAX_INS_EVENTS_PER_ROW
                    || scratch.row_ins_events.len() >= MAX_INS_EVENTS_PER_PROTEIN
                {
                    break;
                }
                if usize::from(qi) < l_cols && usize::from(aa) < NUM_AA_CHANNELS {
                    scratch.row_ins_events.push((qi, aa));
                    added += 1;
                }
            }
        }
        scratch.row_ins_event_offsets[r + 1] =
            u32::try_from(scratch.row_ins_events.len()).unwrap_or(u32::MAX);
    }
    scratch
        .row_tax_ids
        .extend_from_slice(&row_tax_ids[..n_rows]);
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
    summarize_pool_with_opt_tax(anchor, seq_hash64, src, tax_view, format, &mut scratch)
}

fn reset_pool_with_anchor(anchor: &[Residue], anchor_tax_id: u32, scratch: &mut PhyloMsaScratch) {
    let l_cols = anchor.len();
    scratch.flat_msa.clear();
    scratch.flat_ins.clear();
    scratch.row_ins_run_len.clear();
    scratch.row_ins_events.clear();
    scratch.row_ins_event_offsets[0] = 0;
    scratch.row_ins_event_offsets[1] = 0;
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
    scratch.row_ins_run_len.resize(l_cols, 0);
    scratch.row_tax_ids.push(anchor_tax_id);
    scratch.row_identities.push(1.0);
}

/// Single-pass rANS delta visitor decoding centroid AA columns, binary insertion flags,
/// exact per-junction insertion run lengths (`u16`), and bounded canonical `(qi, aa)` insertion
/// events directly into [`PhyloMsaScratch`].
struct ColAndInsDetailedVisitor<'a> {
    out_cols: &'a mut [u8],
    out_ins: &'a mut [u8],
    out_ins_run_len: &'a mut [u16],
    c_to_q: &'a [Option<ConstructPos0>],
    row_ins_events: &'a mut Vec<(u16, u8)>,
    row_events_added: usize,
    c_len: usize,
}

impl DeltaOpVisitor for ColAndInsDetailedVisitor<'_> {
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
        self.out_ins_run_len[..c_len].fill(0);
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
            let j = c_pos - 1;
            self.out_ins[j] = 1;
            let add_u16 = u16::try_from(run_len).unwrap_or(u16::MAX);
            self.out_ins_run_len[j] = self.out_ins_run_len[j].saturating_add(add_u16);
        }
        Ok(())
    }

    #[inline]
    fn on_ins_step(&mut self, c_pos: usize, ins_aa: Residue) -> anyhow::Result<()> {
        if c_pos > 0
            && c_pos < self.c_len
            && self.row_events_added < MAX_INS_EVENTS_PER_ROW
            && self.row_ins_events.len() < MAX_INS_EVENTS_PER_PROTEIN
            && let Some(Some(q0)) = self.c_to_q.get(c_pos - 1).copied()
            && ins_aa.as_usize() < NUM_AA_CHANNELS
        {
            self.row_ins_events.push((q0.get(), ins_aa.as_u8()));
            self.row_events_added += 1;
        }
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

fn decode_delta_record_cols_and_ins_v2(
    ctx: &DeltaDecodeContext<'_>,
    record: &[u8],
    c_to_q: &[Option<ConstructPos0>],
    out_cols: &mut [u8],
    out_ins: &mut [u8],
    out_ins_run_len: &mut [u16],
    row_ins_events: &mut Vec<(u16, u8)>,
) -> anyhow::Result<()> {
    let frame = MemberFrameView::parse_unbounded(record)?;
    let c_len = ctx.centroid.len();
    let mut visitor = ColAndInsDetailedVisitor {
        out_cols: &mut out_cols[..c_len],
        out_ins: &mut out_ins[..c_len],
        out_ins_run_len: &mut out_ins_run_len[..c_len],
        c_to_q,
        row_ins_events,
        row_events_added: 0,
        c_len,
    };
    drive_rans_delta_visitor(ctx, frame.core_delta, &mut visitor)
}

fn append_cluster_rows<S: VaultStorage>(
    reader: &VaultReader<S>,
    anchor: &[Residue],
    cluster_id: ClusterId,
    skip_seq_id: Option<SeqId>,
    quota: usize,
    format: VepShardFormatVersion,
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
    scratch.ins_run_len_buf.resize(c_len, 0);
    scratch.proj_buf.resize(anchor.len(), FLAT_MSA_GAP_BYTE);
    scratch.proj_ins_buf.resize(anchor.len(), 0);
    scratch.proj_ins_run_len_buf.resize(anchor.len(), 0);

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
        format,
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
    format: VepShardFormatVersion,
}

fn commit_or_rollback_projected_row(
    c_len: usize,
    c_to_q: &[Option<ConstructPos0>],
    anchor_row_len: usize,
    tid: u32,
    events_mark: usize,
    format: VepShardFormatVersion,
    scratch: &mut PhyloMsaScratch,
) -> bool {
    scratch.proj_buf[..anchor_row_len].fill(FLAT_MSA_GAP_BYTE);
    scratch.proj_ins_buf[..anchor_row_len].fill(0);
    scratch.proj_ins_run_len_buf[..anchor_row_len].fill(0);
    let mut has_canonical = false;
    for (c_col, &q_col) in c_to_q.iter().enumerate().take(c_len) {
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
        if format == VepShardFormatVersion::V2 {
            let rlen = scratch.ins_run_len_buf[c_col];
            if rlen > 0 {
                scratch.proj_ins_run_len_buf[qi] =
                    scratch.proj_ins_run_len_buf[qi].saturating_add(rlen);
            }
        }
    }
    if !has_canonical {
        // Immediately roll back any insertion events staged during delta decode for this rejected row.
        scratch.row_ins_events.truncate(events_mark);
        return false;
    }

    let row_idx = scratch.row_tax_ids.len();
    let id = compute_row_identity_to_anchor(
        &scratch.flat_msa[..anchor_row_len],
        &scratch.proj_buf[..anchor_row_len],
    );
    scratch
        .flat_msa
        .extend_from_slice(&scratch.proj_buf[..anchor_row_len]);
    scratch
        .flat_ins
        .extend_from_slice(&scratch.proj_ins_buf[..anchor_row_len]);
    if format == VepShardFormatVersion::V2 {
        scratch
            .row_ins_run_len
            .extend_from_slice(&scratch.proj_ins_run_len_buf[..anchor_row_len]);
        scratch.row_ins_event_offsets[row_idx + 1] =
            u32::try_from(scratch.row_ins_events.len()).unwrap_or(u32::MAX);
    }
    scratch.row_tax_ids.push(tid);
    scratch.row_identities.push(id);
    true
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
    let events_mark = scratch.row_ins_events.len();
    let ok = match role {
        ClusterMemberRole::Centroid => {
            scratch.col_buf[..c_len].copy_from_slice(dctx.centroid_u8);
            scratch.ins_buf[..c_len].fill(0);
            scratch.ins_run_len_buf[..c_len].fill(0);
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
                match dctx.format {
                    VepShardFormatVersion::V1 => decode_delta_record_cols_and_ins(
                        &ctx,
                        rec,
                        &mut scratch.col_buf,
                        &mut scratch.ins_buf,
                    )
                    .is_ok(),
                    VepShardFormatVersion::V2 => decode_delta_record_cols_and_ins_v2(
                        &ctx,
                        rec,
                        dctx.c_to_q,
                        &mut scratch.col_buf,
                        &mut scratch.ins_buf,
                        &mut scratch.ins_run_len_buf,
                        &mut scratch.row_ins_events,
                    )
                    .is_ok(),
                }
            } else {
                false
            }
        }
    };
    if !ok {
        scratch.row_ins_events.truncate(events_mark);
        return;
    }

    let tid = reader.metadata().seq_tax_id(seq_id).map_or(0, TaxId::get);
    let _ = commit_or_rollback_projected_row(
        c_len,
        dctx.c_to_q,
        dctx.anchor_row_len,
        tid,
        events_mark,
        dctx.format,
        scratch,
    );
}

fn summarize_pool_into_phylo_msa(
    anchor: &[Residue],
    seq_hash64: u64,
    msa_source: MsaSourceKind,
    tax_view: &TaxPvtaxView,
    format: VepShardFormatVersion,
    scratch: &mut PhyloMsaScratch,
) -> ExtractedPhyloMsa {
    summarize_pool_with_opt_tax(
        anchor,
        seq_hash64,
        msa_source,
        Some(tax_view),
        format,
        scratch,
    )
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
    scratch.tier_src_row.clear();
    scratch
        .tier_msa
        .extend_from_slice(&scratch.flat_msa[..l_cols]);
    scratch
        .tier_ins
        .extend_from_slice(&scratch.flat_ins[..l_cols]);
    scratch.tier_tax_ids.push(scratch.row_tax_ids[0]);
    scratch.tier_identities.push(1.0);
    scratch.tier_src_row.push(0);
    for &src_r in &perm {
        scratch
            .tier_msa
            .extend_from_slice(&scratch.flat_msa[src_r * l_cols..(src_r + 1) * l_cols]);
        scratch
            .tier_ins
            .extend_from_slice(&scratch.flat_ins[src_r * l_cols..(src_r + 1) * l_cols]);
        scratch.tier_tax_ids.push(scratch.row_tax_ids[src_r]);
        scratch.tier_identities.push(scratch.row_identities[src_r]);
        scratch.tier_src_row.push(src_r);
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
    format: VepShardFormatVersion,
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
            format,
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
            format,
            tier_src_row: &scratch.tier_src_row[..full_n],
            row_ins_run_len: &scratch.row_ins_run_len,
            row_ins_events: &scratch.row_ins_events,
            row_ins_event_offsets: &scratch.row_ins_event_offsets,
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

fn extract_tier_shells_and_scalars(
    inp: &TierShellInput<'_>,
    format: VepShardFormatVersion,
    out: &mut ExtractedPhyloMsa,
) {
    let anchor_policy = match format {
        VepShardFormatVersion::V1 => Shell0AnchorPolicy::IncludeAnchorForLegacyShards,
        VepShardFormatVersion::V2 => Shell0AnchorPolicy::ExcludeAnchor,
    };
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
    summarize_tier_phylo_shells_into(&summary_in, anchor_policy, &mut shell_sink);

    let l_cols = inp.anchor.len();
    let scalar_base = out.phylo_tier_scalars_f16.len();
    out.phylo_tier_scalars_f16
        .resize(scalar_base + l_cols * NUM_TIER_SCALAR_CHANNELS, 0);
    summarize_tier_per_residue_scalars_into(&summary_in, |c, col_f16, _has_col| {
        let dst = scalar_base + c * NUM_TIER_SCALAR_CHANNELS;
        out.phylo_tier_scalars_f16[dst..dst + NUM_TIER_SCALAR_CHANNELS].copy_from_slice(&col_f16);
    });
    if format == VepShardFormatVersion::V2 {
        append_tier_clade_jump_and_depth(inp, out);
    }
}

/// Appends per-distinct-tier strictly non-anchor (`r >= 1`) closest-homolog identity
/// (`evo_clade_jump_u8`) and Ekeberg-weighted evolutionary depth support (`evo_clade_depth_u8`).
fn append_tier_clade_jump_and_depth(inp: &TierShellInput<'_>, out: &mut ExtractedPhyloMsa) {
    let l_cols = inp.anchor.len();
    let base = out.evo_clade_jump_u8.len();
    let n_elems = l_cols * NUM_AA_CHANNELS;
    out.evo_clade_jump_u8.resize(base + n_elems, 0);
    out.evo_clade_depth_u8.resize(base + n_elems, 0);

    let mut div_w = vec![0.0f64; inp.n_rows];
    let mut total_div_w = 0.0f64;
    for (r, slot) in div_w.iter_mut().enumerate().skip(1) {
        let ew = f64::from(inp.weights.get(r).copied().unwrap_or(0.0));
        let id = f64::from(
            inp.identities
                .get(r)
                .copied()
                .unwrap_or(0.0)
                .clamp(0.0, 1.0),
        );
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

        for r in 1..inp.n_rows {
            let b = inp.msa[r * l_cols + c];
            if b < FLAT_MSA_GAP_BYTE {
                let a = usize::from(b);
                let id_r = inp
                    .identities
                    .get(r)
                    .copied()
                    .unwrap_or(0.0)
                    .clamp(0.0, 1.0);
                if !seen[a] || id_r > max_id[a] {
                    max_id[a] = id_r;
                }
                seen[a] = true;
                depth_num[a] += div_w[r];
            }
        }

        let dst = base + c * NUM_AA_CHANNELS;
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
                    out.evo_clade_jump_u8[dst + a] =
                        (max_id[a] * 255.0).round().clamp(1.0, 255.0) as u8;
                    let support = (depth_num[a] / denom).clamp(0.0, 1.0);
                    out.evo_clade_depth_u8[dst + a] =
                        (support * 255.0).round().clamp(0.0, 255.0) as u8;
                }
            } else {
                out.evo_clade_jump_u8[dst + a] = 0;
                out.evo_clade_depth_u8[dst + a] = 0;
            }
        }
    }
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
    format: VepShardFormatVersion,
    tier_src_row: &'a [usize],
    row_ins_run_len: &'a [u16],
    row_ins_events: &'a [(u16, u8)],
    row_ins_event_offsets: &'a [u32; MAX_POOL_ROWS + 1],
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

    if inp.format == VepShardFormatVersion::V2 {
        out.affine_indel = compute_full_tier_affine_indel_targets(inp, &clade_w);
    }
}

struct AffineIndelAccum {
    match_denom: Vec<f64>,
    md_num: Vec<f64>,
    del_denom: Vec<f64>,
    dd_num: Vec<f64>,
    ins_open_denom: Vec<f64>,
    mi_num: Vec<f64>,
    ii_num: Vec<f64>,
    ins_ext_denom: Vec<f64>,
    ins_aa_w: Vec<[f64; NUM_AA_CHANNELS]>,
}

impl AffineIndelAccum {
    fn new(l_cols: usize) -> Self {
        Self {
            match_denom: vec![0.0; l_cols],
            md_num: vec![0.0; l_cols],
            del_denom: vec![0.0; l_cols],
            dd_num: vec![0.0; l_cols],
            ins_open_denom: vec![0.0; l_cols],
            mi_num: vec![0.0; l_cols],
            ii_num: vec![0.0; l_cols],
            ins_ext_denom: vec![0.0; l_cols],
            ins_aa_w: vec![[0.0; NUM_AA_CHANNELS]; l_cols],
        }
    }

    #[expect(
        clippy::cast_possible_truncation,
        reason = "clamped [0.0, 1.0] probabilities convert cleanly from f64 to f32"
    )]
    fn finalize(self, l_cols: usize) -> AffineIndelSiteTargets {
        let mut trans_f16 = vec![0u16; l_cols * NUM_INDEL_HMM_CHANNELS];
        let mut valid_u8 = vec![0u8; l_cols];
        let mut ins_aa_u8 = vec![0u8; l_cols * NUM_AA_CHANNELS];
        let mut has_any_valid = false;

        for c in 0..l_cols {
            let mut mask = 0u8;
            let base = c * NUM_INDEL_HMM_CHANNELS;
            if self.match_denom[c] > 0.0 {
                mask |= 1 << 0;
                trans_f16[base] =
                    f32_to_f16_bits((self.md_num[c] / self.match_denom[c]).clamp(0.0, 1.0) as f32);
            }
            if self.del_denom[c] > 0.0 {
                mask |= 1 << 1;
                trans_f16[base + 1] =
                    f32_to_f16_bits((self.dd_num[c] / self.del_denom[c]).clamp(0.0, 1.0) as f32);
            }
            if self.ins_open_denom[c] > 0.0 {
                mask |= 1 << 2;
                trans_f16[base + 2] = f32_to_f16_bits(
                    (self.mi_num[c] / self.ins_open_denom[c]).clamp(0.0, 1.0) as f32,
                );
            }
            if self.ins_ext_denom[c] > 0.0 {
                mask |= 1 << 3;
                trans_f16[base + 3] = f32_to_f16_bits(
                    (self.ii_num[c] / self.ins_ext_denom[c]).clamp(0.0, 1.0) as f32,
                );
            }
            valid_u8[c] = mask;
            if mask != 0 {
                has_any_valid = true;
            }
            let q_aa = quantize_simplex_20_u8(&self.ins_aa_w[c]);
            ins_aa_u8[c * NUM_AA_CHANNELS..(c + 1) * NUM_AA_CHANNELS].copy_from_slice(&q_aa);
        }

        AffineIndelSiteTargets {
            trans_f16,
            valid_u8,
            ins_aa_u8,
            has_any_valid,
        }
    }
}

/// Computes overhang-safe Full-tier clade-weighted (`clade_w[r]`, `r in 1..full_n`) affine Durbin
/// transition probabilities (`[p_md, p_dd, p_mi, p_ii]`), 4-bit validity mask, and 20-AA insertion
/// emission simplex strictly inside each homolog row's internal aligned span `[first_match..=last_match]`.
fn compute_full_tier_affine_indel_targets(
    inp: &DeepTargetInput<'_>,
    clade_w: &[f64],
) -> AffineIndelSiteTargets {
    let l_cols = inp.l_cols;
    let mut acc = AffineIndelAccum::new(l_cols);

    for r in 1..inp.n_rows {
        let cw = clade_w.get(r).copied().unwrap_or(0.0);
        if !(cw.is_finite() && cw > 0.0) {
            continue;
        }
        let row = &inp.msa[r * l_cols..(r + 1) * l_cols];
        let Some(first_match) = row.iter().position(|&b| b < FLAT_MSA_GAP_BYTE) else {
            continue;
        };
        let Some(last_match) = row.iter().rposition(|&b| b < FLAT_MSA_GAP_BYTE) else {
            continue;
        };
        // Rows with < 2 matched columns contribute zero transitions (overhang-safe).
        if first_match >= last_match {
            continue;
        }

        // Deletion transitions strictly inside (first_match + 1)..=last_match.
        for c in (first_match + 1)..=last_match {
            if row[c - 1] < FLAT_MSA_GAP_BYTE {
                acc.match_denom[c] += cw;
                if row[c] >= FLAT_MSA_GAP_BYTE {
                    acc.md_num[c] += cw;
                }
            } else {
                acc.del_denom[c] += cw;
                if row[c] >= FLAT_MSA_GAP_BYTE {
                    acc.dd_num[c] += cw;
                }
            }
        }

        // Insertion open/extend transitions & AA emissions strictly over interior junctions first_match..last_match.
        let src_r = inp.tier_src_row.get(r).copied().unwrap_or(r);
        let run_base = src_r.saturating_mul(l_cols);
        if run_base + l_cols <= inp.row_ins_run_len.len() {
            let ins_runs = &inp.row_ins_run_len[run_base..run_base + l_cols];
            for c in first_match..last_match {
                acc.ins_open_denom[c] += cw;
                let run = usize::from(ins_runs[c]);
                if run > 0 {
                    acc.mi_num[c] += cw;
                    acc.ii_num[c] += cw * ((run - 1) as f64);
                    acc.ins_ext_denom[c] += cw * (run as f64);
                }
            }
        }

        if src_r < MAX_POOL_ROWS {
            let ev_s = inp.row_ins_event_offsets[src_r] as usize;
            let ev_e = inp.row_ins_event_offsets[src_r + 1] as usize;
            if ev_s <= ev_e && ev_e <= inp.row_ins_events.len() {
                for &(qi_u16, aa) in &inp.row_ins_events[ev_s..ev_e] {
                    let qi = usize::from(qi_u16);
                    let aa_idx = usize::from(aa);
                    if qi >= first_match && qi < last_match && aa_idx < NUM_AA_CHANNELS {
                        acc.ins_aa_w[qi][aa_idx] += cw;
                    }
                }
            }
        }
    }

    acc.finalize(l_cols)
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
        // and insertions for BOTH V1 (`IncludeAnchorForLegacyShards`) and V2 (`ExcludeAnchor`).
        for (format, policy) in [
            (
                VepShardFormatVersion::V1,
                Shell0AnchorPolicy::IncludeAnchorForLegacyShards,
            ),
            (VepShardFormatVersion::V2, Shell0AnchorPolicy::ExcludeAnchor),
        ] {
            for n_rows in [6usize, 40usize] {
                let l = 24usize;
                let (anchor, flat_msa, flat_ins, tax_ids) =
                    build_multi_shell_parity_pool(n_rows, l);

                let seed = 0xCAFE_BABE_1234_5678u64;
                let train_res = summarize_aligned_pool_with_ins_for_test(
                    &anchor, &flat_msa, &flat_ins, None, None, &tax_ids, seed, None, format,
                );
                let mut scratch = VepPhyloMsaScratch::new();
                let inf_res = summarize_full_tier_phylo_msa(
                    &anchor,
                    &flat_msa,
                    &flat_ins,
                    n_rows,
                    seed,
                    policy,
                    &mut scratch,
                )
                .expect("inference summary");

                // Full tier is always the last distinct tier (`dt_full = num_distinct_tiers - 1`).
                let dt_full = usize::from(train_res.num_distinct_tiers) - 1;
                let full_neff_f16 = train_res.n_eff_tier_f16[MsaDepthTier::Full as usize];
                assert_eq!(
                    f32_to_f16_bits(inf_res.n_eff_full),
                    full_neff_f16,
                    "format={format:?}, n_rows={n_rows}: full-tier n_eff f16 bits must match bit-for-bit"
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
                        "format={format:?}, n_rows={n_rows}, shell={s_idx}: presence mismatch"
                    );
                    if train_present {
                        assert_eq!(
                            f32_to_f16_bits(inf_res.shell_log1p_neff[s_idx]),
                            train_res.shell_log1p_neff_f16[bit],
                            "format={format:?}, n_rows={n_rows}, shell={s_idx}: log1p(neff) f16 bits mismatch"
                        );
                        let off = train_block_idx * l * NUM_AA_CHANNELS;
                        let train_prof = &train_res.phylo_shells_u8[off..off + l * NUM_AA_CHANNELS];
                        let inf_prof = inf_res.shell_profiles_u8[s_idx]
                            .as_deref()
                            .expect("present shell profile");
                        assert_eq!(
                            inf_prof, train_prof,
                            "format={format:?}, n_rows={n_rows}, shell={s_idx}: quantized u8 simplex profile mismatch"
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
                    "format={format:?}, n_rows={n_rows}: per-residue scalar f16 bits mismatch"
                );
            }
        }
    }

    #[test]
    fn v2_anchor_exclusion_and_distant_id_zero_sentinel_clamping() {
        let l = 20;
        // Anchor is all Alanine (0), except position 0 is Tryptophan (18) which appears in ZERO homologs!
        let mut anchor = vec![Residue::A; l];
        anchor[0] = Residue::W;
        let mut flat_msa = vec![0u8; 3 * l];
        for c in 0..l {
            flat_msa[c] = anchor[c].as_u8();
        }
        // Row 1: close homolog (>70% id to anchor), has Cys (1) at col 0, matches anchor at 1..20 (id = 19/20 = 0.95).
        flat_msa[l] = Residue::C.as_u8();
        for c in 1..l {
            flat_msa[l + c] = Residue::A.as_u8();
        }
        // Row 2: completely divergent homolog (0% id to anchor -> id == 0.0 < 0.002!), has Asp (2) at col 0,
        // Val (17) everywhere else (0/20 matches).
        flat_msa[2 * l] = Residue::D.as_u8();
        for c in 1..l {
            flat_msa[2 * l + c] = Residue::V.as_u8();
        }
        let flat_ins = vec![0u8; 3 * l];
        let tax_ids = [9606u32, 9606, 562];

        let v1 = summarize_aligned_pool_with_ins_for_test(
            &anchor,
            &flat_msa,
            &flat_ins,
            None,
            None,
            &tax_ids,
            77,
            None,
            VepShardFormatVersion::V1,
        );
        let v2 = summarize_aligned_pool_with_ins_for_test(
            &anchor,
            &flat_msa,
            &flat_ins,
            None,
            None,
            &tax_ids,
            77,
            None,
            VepShardFormatVersion::V2,
        );

        // V1 includes anchor in shell 0, so W (18) is non-zero in shell 0 at col 0.
        assert!(v1.evo_clade_jump_u8.is_empty());
        assert!(v1.phylo_shells_u8[Residue::W.as_usize()] > 0);

        // V2 excludes anchor in shell 0 AND clade jump/depth: W (18) is strictly 0 everywhere at col 0!
        assert_eq!(v2.phylo_shells_u8[Residue::W.as_usize()], 0);
        assert_eq!(v2.evo_clade_jump_u8[Residue::W.as_usize()], 0);
        assert_eq!(v2.evo_clade_depth_u8[Residue::W.as_usize()], 0);

        // Row 1 (id=0.95) contributed Cys (1) at col 0: jump ~ round(0.95 * 255) = 242.
        let cys_jump = v2.evo_clade_jump_u8[Residue::C.as_usize()];
        assert!(
            (240..=245).contains(&cys_jump),
            "expected close-homolog Cys jump ~242, got {cys_jump}"
        );

        // Row 2 (id=0.0 < 0.002) contributed Asp (2) at col 0: MUST clamp to >= 1 (never 0 sentinel!),
        // and carries high depth support (1 - id = 1.0).
        let asp_jump = v2.evo_clade_jump_u8[Residue::D.as_usize()];
        let asp_depth = v2.evo_clade_depth_u8[Residue::D.as_usize()];
        assert_eq!(
            asp_jump, 1,
            "observed distant AA with id=0.0 must clamp to 1"
        );
        assert!(
            asp_depth > 200,
            "divergent homolog must carry high depth support, got {asp_depth}"
        );

        // Unobserved amino acids MUST have jump == 0 AND depth == 0.
        for a in 0..NUM_AA_CHANNELS {
            if v2.evo_clade_jump_u8[a] == 0 {
                assert_eq!(v2.evo_clade_depth_u8[a], 0);
            }
        }
    }

    #[test]
    fn v2_overhang_safe_affine_durbin_transitions_and_insertion_simplex() {
        let l = 10;
        let anchor = vec![Residue::A; l];
        // 4 rows: row 0 = anchor, row 1 = internal span [2..=7] with internal deletion at 4..=5 and run=4 ins at junction 6,
        // row 2 = internal span [2..=7] with no deletion and no insertion,
        // row 3 = single-match fragment (only col 5 matched) -> MUST contribute zero transitions!
        let mut flat_msa = vec![FLAT_MSA_GAP_BYTE; 4 * l];
        flat_msa[..l].fill(0); // anchor
        // Row 1: match at 2, 3, gap at 4, 5, match at 6, 7. Overhangs at 0, 1, 8, 9!
        for c in [2, 3, 6, 7] {
            flat_msa[l + c] = 0;
        }
        // Row 2: match at 2, 3, 4, 5, 6, 7. Overhangs at 0, 1, 8, 9!
        for c in 2..=7 {
            flat_msa[2 * l + c] = 0;
        }
        // Row 3: only 1 match at col 5 -> < 2 matches, ignored!
        flat_msa[3 * l + 5] = 0;

        let mut flat_ins = vec![0u8; 4 * l];
        let mut ins_runs = vec![0u16; 4 * l];
        // Put a decoy overhang insertion at junction 1 (outside [2..7]) and a real run=4 insertion at junction 6 on row 1.
        flat_ins[l + 1] = 1;
        ins_runs[l + 1] = 3;
        flat_ins[l + 6] = 1;
        ins_runs[l + 6] = 4;

        let ev_row1: &[(u16, u8)] = &[
            (1, 5), // outside internal span -> MUST be ignored!
            (6, 3), // Glu x3
            (6, 3),
            (6, 3),
            (6, 7), // Gly x1
        ];
        let ev_empty: &[(u16, u8)] = &[];
        let ev_by_row: [&[(u16, u8)]; 4] = [ev_empty, ev_row1, ev_empty, ev_empty];
        let tax_ids = [0u32; 4];

        let v2 = summarize_aligned_pool_with_ins_for_test(
            &anchor,
            &flat_msa,
            &flat_ins,
            Some(&ins_runs),
            Some(&ev_by_row),
            &tax_ids,
            123,
            None,
            VepShardFormatVersion::V2,
        );
        let aff = &v2.affine_indel;
        assert!(aff.has_any_valid);
        assert_eq!(aff.trans_f16.len(), l * 4);
        assert_eq!(aff.valid_u8.len(), l);
        assert_eq!(aff.ins_aa_u8.len(), l * 20);

        // Overhang columns 0, 1, 8, 9 MUST have zero valid bits and exact 0.0 transitions & 0 insertion AA sum!
        for &c in &[0usize, 1, 8, 9] {
            assert_eq!(
                aff.valid_u8[c], 0,
                "overhang col {c} must have valid_u8 == 0"
            );
            assert_eq!(&aff.trans_f16[c * 4..(c + 1) * 4], &[0, 0, 0, 0]);
            let aa_sum: u32 = aff.ins_aa_u8[c * 20..(c + 1) * 20]
                .iter()
                .map(|&v| u32::from(v))
                .sum();
            assert_eq!(
                aa_sum, 0,
                "overhang col {c} must have zero insertion AA simplex"
            );
        }
        // Col 2 is first_match: no deletion transition (bits 0,1 == 0), but interior junction 2 in 2..7 has ins_open (bit 2 == 1).
        assert_eq!(aff.valid_u8[2] & 0b0011, 0);
        assert_ne!(aff.valid_u8[2] & 0b0100, 0);
        // Col 4: both rows had match at col 3, row 1 opened deletion -> p_md valid & > 0; del_denom == 0 -> bit 1 == 0.
        assert_ne!(aff.valid_u8[4] & 0b0001, 0);
        assert_eq!(aff.valid_u8[4] & 0b0010, 0);
        assert!(f16_bits_to_f32(aff.trans_f16[4 * 4]) > 0.0);
        // Col 5: row 1 extended deletion from col 4 -> p_dd valid & == 1.0!
        assert_ne!(aff.valid_u8[5] & 0b0010, 0);
        assert!((f16_bits_to_f32(aff.trans_f16[5 * 4 + 1]) - 1.0).abs() < 1e-2);
        // Junction 6: run=4 on row 1 -> p_mi > 0, and exact geometric MLE p_ii = (4 - 1) / 4 = 0.75!
        assert_eq!(aff.valid_u8[6] & 0b1100, 0b1100);
        assert!(f16_bits_to_f32(aff.trans_f16[6 * 4 + 2]) > 0.0);
        assert!(
            (f16_bits_to_f32(aff.trans_f16[6 * 4 + 3]) - 0.75).abs() < 1e-2,
            "expected p_ii == 0.75, got {}",
            f16_bits_to_f32(aff.trans_f16[6 * 4 + 3])
        );
        // Insertion AA simplex at junction 6 sums to 255 with 75% AA=3 and 25% AA=7.
        let j6 = &aff.ins_aa_u8[6 * 20..7 * 20];
        assert_eq!(j6.iter().map(|&v| u32::from(v)).sum::<u32>(), 255);
        assert!(j6[3] > j6[7] && j6[7] > 0);
    }

    #[test]
    fn v2_non_canonical_row_truncates_staged_insertion_events_immediately() {
        let anchor = vec![Residue::A; 8];
        let mut scratch = PhyloMsaScratch::new();
        reset_pool_with_anchor(&anchor, 9606, &mut scratch);
        scratch.col_buf = vec![CENTROID_GAP_BYTE; 8];
        scratch.ins_buf = vec![0u8; 8];
        scratch.ins_run_len_buf = vec![0u16; 8];
        scratch.proj_buf = vec![FLAT_MSA_GAP_BYTE; 8];
        scratch.proj_ins_buf = vec![0u8; 8];
        scratch.proj_ins_run_len_buf = vec![0u16; 8];
        let c_to_q: Vec<Option<ConstructPos0>> = (0..8u16).map(ConstructPos0::new).collect();

        // First push a valid row with 2 staged insertion events.
        let mark1 = scratch.row_ins_events.len();
        scratch.col_buf[0] = 0;
        scratch.ins_run_len_buf[2] = 2;
        scratch.row_ins_events.push((2, 4));
        scratch.row_ins_events.push((2, 5));
        assert!(commit_or_rollback_projected_row(
            8,
            &c_to_q,
            8,
            562,
            mark1,
            VepShardFormatVersion::V2,
            &mut scratch
        ));
        assert_eq!(scratch.row_tax_ids.len(), 2);
        assert_eq!(scratch.row_ins_events.len(), 2);
        assert_eq!(scratch.row_ins_event_offsets[2], 2);

        // Next stage an all-gap (!has_canonical) row with 5 insertion events -> MUST roll back immediately!
        let mark2 = scratch.row_ins_events.len();
        scratch.col_buf.fill(CENTROID_GAP_BYTE);
        scratch.ins_run_len_buf[3] = 5;
        for _ in 0..5 {
            scratch.row_ins_events.push((3, 1));
        }
        assert!(!commit_or_rollback_projected_row(
            8,
            &c_to_q,
            8,
            562,
            mark2,
            VepShardFormatVersion::V2,
            &mut scratch
        ));
        assert_eq!(scratch.row_tax_ids.len(), 2);
        assert_eq!(
            scratch.row_ins_events.len(),
            2,
            "rejected row events must be truncated"
        );
        assert_eq!(scratch.row_ins_run_len.len(), 2 * 8);
    }
}
