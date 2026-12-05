//! Alignment Interval Geometry, Micro-Island Pruning, Greedy Domain Cover & Bounded Cluster
//! Parent Scanning (`pvault_audit::chain_eval::domain_cover::intervals`).

use super::parent_scope::detect_synthetic_initiator_m1_vs_ref;
use super::{
    MIN_DOMAIN_SCOPED_SPAN_AA, MIN_PARENT_FITNESS_IDENTITY_PCT, MIN_UNCOVERED_DOMAIN_SEGMENT_LEN,
};
use crate::linkers_orthologs::PreDomakPdomResult;
use crate::structural_model::{DomainResidueMap, DomainTopologySpan};
use pvault_core::biophysics::TopologySpanDto;
use pvault_core::epistasis::{PairwiseIndelIdentity, compute_pairwise_indel_consistent_identity};
use pvault_core::types::{
    CentroidCol0, ClusterId, ConstructSpan1, DeltaOp, ReferenceAccessionTier, Residue, SeqId,
};
use pvault_query::reader::search::TransitiveClusterHit;
use pvault_storage::backend::VaultStorage;

/// Band-1 exact-length cluster member probe cap (`INV-W4A-2`).
const MAX_EXACT_LEN_PARENT_PROBES: usize = 64;
/// Band-2 fuzzy-length (`1..=max(6, L/20)`) cluster member probe cap (`INV-W4A-2`).
const MAX_FUZZY_LEN_PARENT_PROBES: usize = 32;
const MAX_AUDITED_DOMAIN_HITS: usize = 8;
/// Maximum number of uncovered segments searched during Pass-2 bounded iterative multi-domain
/// cover enrichment (`INV-W2A-PASS2-BOUNDED-2`, `P0-4`).
const MAX_PASS2_UNCOVERED_SEGMENTS: usize = 3;
/// Minimum cargo sequence length (`100 aa`) required before Pass-2 multi-domain cover search
/// can activate (`INV-W2A-PASS2-BOUNDED-2`).
const MIN_SEQ_LEN_FOR_PASS2_DOMAIN_COVER: usize = 100;

/// Cohesive Stage 2 per-domain cover segment binding a non-overlapping homolog hit, its
/// effective [`DomainTopologySpan`], flat [`DomainResidueMap`] bijection, primary flag, and
/// guaranteed non-empty domain label (`INV-PR4-DOMAIN-ARCH-SSOT-4`, `INV-STAGE23-DOMAIN-MAP-TOTALITY`).
pub(crate) struct DomainCoverSegment<'a> {
    pub(crate) hit: &'a TransitiveClusterHit,
    pub(crate) topology: DomainTopologySpan,
    pub(crate) residue_map: DomainResidueMap,
    pub(crate) is_primary: bool,
}

/// Stage 2 single-source-of-truth domain architecture constructed once per chain immediately after
/// cover + `.pdom` resolution (`INV-PR4-DOMAIN-ARCH-SSOT-4`).
pub(crate) struct ChainDomainArchitecture<'a> {
    primary_cluster_id: Option<ClusterId>,
    domain_cover: Vec<&'a TransitiveClusterHit>,
    segments: Vec<DomainCoverSegment<'a>>,
    pre_domak_pdom: PreDomakPdomResult,
}

impl<'a> ChainDomainArchitecture<'a> {
    #[inline]
    pub(super) const fn primary_cluster_id(&self) -> Option<ClusterId> {
        self.primary_cluster_id
    }

    #[inline]
    pub(in crate::chain_eval) fn domain_cover(&self) -> &[&'a TransitiveClusterHit] {
        &self.domain_cover
    }

    #[inline]
    pub(crate) fn segments(&self) -> &[DomainCoverSegment<'a>] {
        &self.segments
    }

    #[inline]
    pub(in crate::chain_eval) const fn pre_domak_pdom(&self) -> &PreDomakPdomResult {
        &self.pre_domak_pdom
    }

    /// Yields 0-based half-open `[s0, e0)` annotated globular `.pdom` spans with width
    /// `>= MIN_DOMAIN_SCOPED_SPAN_AA` (`50 aa`) for `RW-12` domain-scoped fitness admission.
    pub(super) fn annotated_globular_pdom_spans(
        &self,
    ) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.pre_domak_pdom.spans.iter().filter_map(|dom| {
            let s0 = usize::from(dom.span.start_1based().saturating_sub(1));
            let e0 = usize::from(dom.span.end_1based());
            (e0.saturating_sub(s0) >= MIN_DOMAIN_SCOPED_SPAN_AA).then_some((s0, e0))
        })
    }
}

/// Result of prioritized exact-first bounded cluster parent lookup (`INV-W4A-2`,
/// `INV-W3B-SINGLE-CLUSTER-MULTIDOMAIN-3`, `INV-W3B-STARVATION-FREE-BAND1-4`).
pub(in crate::chain_eval) enum ClusterParentMatch {
    ExactMember {
        seq_id: Option<SeqId>,
        accession: Option<String>,
        in_cluster: bool,
    },
    HighIdentityMember {
        seq_id: SeqId,
        accession: Option<String>,
        residues: Vec<Residue>,
        pct_id: f32,
        uncovered_mature_residues: usize,
    },
    CentroidOnly {
        pct_id: f32,
    },
}

enum ExactLengthBandScan {
    ExactMatch {
        seq_id: SeqId,
        accession: Option<String>,
    },
    BestHighIdentity(Option<(usize, SeqId, Vec<Residue>)>),
}

impl ClusterParentMatch {
    #[inline]
    pub(in crate::chain_eval) const fn is_exact(&self) -> bool {
        matches!(self, Self::ExactMember { .. })
    }

    /// Returns `Some(seq_id)` when this parent match resolved a concrete member residing inside
    /// `primary_cid` suitable for deterministic MSA row pinning (`INV-W3B-MSA-PINNED-SEQID-5`).
    #[inline]
    pub(super) const fn pinned_seq_id_in_cluster(&self) -> Option<SeqId> {
        match *self {
            Self::ExactMember {
                seq_id,
                in_cluster: true,
                ..
            } => seq_id,
            Self::HighIdentityMember { seq_id, .. } => Some(seq_id),
            Self::ExactMember {
                in_cluster: false, ..
            }
            | Self::CentroidOnly { .. } => None,
        }
    }

    /// Returns `true` iff this match proves a full-length single-cluster parent inside
    /// `primary_cid` whose centroid MSA frame covers `>= 75%` of `mature_len` (`INV-W3B-SINGLE-CLUSTER-MULTIDOMAIN-3`).
    ///
    /// Strictly rejects cross-cluster chimeras, synthetic tandem repeats, asymmetric short-centroid
    /// clusters, and cross-cluster fragment-guarded exact anchors (`in_cluster == false`).
    #[inline]
    pub(super) const fn is_full_length_single_cluster_anchor(
        &self,
        centroid_len: usize,
        mature_len: usize,
    ) -> bool {
        if mature_len == 0 || centroid_len.saturating_mul(4) < mature_len.saturating_mul(3) {
            return false;
        }
        match *self {
            Self::ExactMember {
                in_cluster: true, ..
            } => true,
            Self::HighIdentityMember {
                uncovered_mature_residues,
                ..
            } => uncovered_mature_residues < MIN_UNCOVERED_DOMAIN_SEGMENT_LEN,
            Self::ExactMember {
                in_cluster: false, ..
            }
            | Self::CentroidOnly { .. } => false,
        }
    }
}

/// Deterministic, bounded `O(cap)` strided-thinning candidate pool for Band-1 exact-length scans
/// (`INV-W3B-STARVATION-FREE-BAND1-4`). Holds `<= 2 * cap` `SeqId`s (`<= 512 B` at `cap = 64`),
/// compacting in-place by retaining every second element and doubling its stride whenever full,
/// eliminating raw disk-order bias across giant clusters without RNG or unbounded heap growth.
struct BoundedStridedSeqPool {
    cap: usize,
    step: usize,
    seen: usize,
    items: Vec<SeqId>,
}

impl BoundedStridedSeqPool {
    #[inline]
    fn new(cap: usize) -> Self {
        Self {
            cap: cap.max(1),
            step: 1,
            seen: 0,
            items: Vec::with_capacity(cap.min(64)),
        }
    }

    #[inline]
    fn push(&mut self, sid: SeqId) {
        let idx = self.seen;
        self.seen = self.seen.saturating_add(1);
        if !idx.is_multiple_of(self.step) {
            return;
        }
        self.items.push(sid);
        if self.items.len() >= self.cap.saturating_mul(2) {
            let mut write = 0usize;
            let len = self.items.len();
            let mut read = 0usize;
            while read < len {
                self.items[write] = self.items[read];
                write += 1;
                read += 2;
            }
            self.items.truncate(write);
            self.step = self.step.saturating_mul(2).max(1);
        }
    }

    fn into_strided(mut self, max_items: usize) -> Vec<SeqId> {
        let limit = max_items.min(self.cap);
        if self.items.len() <= limit {
            return self.items;
        }
        let n = self.items.len();
        let mut out = Vec::with_capacity(limit);
        for s in 0..limit {
            out.push(self.items[(s * n) / limit]);
        }
        self.items.clear();
        out
    }
}

/// Cohesive input specification for [`AuditSvc::resolve_cluster_parent_match`]
/// (`INV-W4A-2`, `INV-W3B-STARVATION-FREE-BAND1-4`).
#[derive(Copy, Clone)]
pub(in crate::chain_eval) struct ClusterParentMatchSpec<'a> {
    pub(in crate::chain_eval) cid: ClusterId,
    pub(in crate::chain_eval) centroid: &'a [Residue],
    pub(in crate::chain_eval) mature_residues: &'a [Residue],
    pub(in crate::chain_eval) full_residues: &'a [Residue],
    pub(in crate::chain_eval) exact_member_anchor: Option<crate::ExactMemberAnchor>,
    pub(in crate::chain_eval) hinted_member_sid: Option<SeqId>,
    pub(in crate::chain_eval) filtered_seqs: Option<&'a roaring::RoaringBitmap>,
    pub(in crate::chain_eval) starts_at_expressed_pos0: bool,
    pub(in crate::chain_eval) is_user_explicit_pin: bool,
    pub(in crate::chain_eval) n_p1_prime_scar: pvault_core::biophysics::NProteaseP1PrimeScar,
}

/// Closed 1-byte topology-span filter scope for exact set-union non-globular overhang detection.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum NonGlobularTopologyScope {
    /// `LowComplexityIdr` + `SignalPeptide` only (excludes `TransmembraneHelix` so folded
    /// multi-pass transmembrane domains retain `FullAdaptive` Pass-2 pooling; `INV-POOL-PASS2-POLICY-1`).
    IdrOrSpOnly = 0,
    /// `LowComplexityIdr` + `SignalPeptide` + `TransmembraneHelix` (flank overhang / unaudited segment gating; `P0-4`).
    IdrSpOrTm = 1,
}

impl NonGlobularTopologyScope {
    #[inline]
    const fn matches_kind(self, kind: pvault_core::biophysics::TopologySpanKind) -> bool {
        match self {
            Self::IdrOrSpOnly => matches!(
                kind,
                pvault_core::biophysics::TopologySpanKind::LowComplexityIdr
                    | pvault_core::biophysics::TopologySpanKind::SignalPeptide
            ),
            Self::IdrSpOrTm => matches!(
                kind,
                pvault_core::biophysics::TopologySpanKind::LowComplexityIdr
                    | pvault_core::biophysics::TopologySpanKind::SignalPeptide
                    | pvault_core::biophysics::TopologySpanKind::TransmembraneHelix
            ),
        }
    }
}

/// Computes the exact set-union length of topology spans matching `scope` clipped to
/// `[seg_s0, seg_e0)`, sorting and merging clipped intervals so overlapping spans never
/// double-count and the result is strictly in `[0, seg_e0 - seg_s0]` and permutation-invariant.
fn topology_union_coverage_len(
    seg_s0: usize,
    seg_e0: usize,
    topology_spans: &[pvault_core::biophysics::TopologySpanDto],
    scope: NonGlobularTopologyScope,
) -> usize {
    let mut clipped: Vec<(usize, usize)> = Vec::new();
    for ts in topology_spans {
        if !scope.matches_kind(ts.kind) {
            continue;
        }
        let ts_s0 = usize::from(ts.span.start_1based().saturating_sub(1));
        let ts_e0 = usize::from(ts.span.end_1based());
        let ov_s = seg_s0.max(ts_s0);
        let ov_e = seg_e0.min(ts_e0);
        if ov_e > ov_s {
            clipped.push((ov_s, ov_e));
        }
    }
    if clipped.is_empty() {
        return 0;
    }
    clipped.sort_unstable_by_key(|&(s, e)| (s, e));
    let mut covered = 0usize;
    let mut cur_s = clipped[0].0;
    let mut cur_e = clipped[0].1;
    for &(s, e) in &clipped[1..] {
        if s <= cur_e {
            cur_e = cur_e.max(e);
        } else {
            covered = covered.saturating_add(cur_e.saturating_sub(cur_s));
            cur_s = s;
            cur_e = e;
        }
    }
    covered.saturating_add(cur_e.saturating_sub(cur_s))
}

fn is_subsegment_non_globular_overhang(
    residues: &[Residue],
    seg_s0: usize,
    seg_e0: usize,
    topology_spans: &[pvault_core::biophysics::TopologySpanDto],
    scope: NonGlobularTopologyScope,
) -> bool {
    let seg_len = seg_e0.saturating_sub(seg_s0);
    if seg_len == 0 || seg_e0 > residues.len() {
        return true;
    }
    if pvault_core::biophysics::is_extreme_low_complexity_homopolymer(&residues[seg_s0..seg_e0]) {
        return true;
    }
    let union_covered = topology_union_coverage_len(seg_s0, seg_e0, topology_spans, scope);
    union_covered.saturating_mul(10) >= seg_len.saturating_mul(7)
}

/// Returns `true` iff every contiguous sub-segment of `residue_map` is predominantly (`>= 70%`
/// exact interval-union coverage) `LowComplexityIdr` / `SignalPeptide` or an extreme homopolymer
/// (`INV-POOL-PASS2-POLICY-1`). Explicitly excludes `TransmembraneHelix` so folded multi-pass
/// transmembrane domains retain `FullAdaptive` Pass-2 pooling.
pub(crate) fn is_segment_non_globular_idr_or_sp_overhang(
    residues: &[Residue],
    residue_map: &DomainResidueMap,
    topology_spans: &[pvault_core::biophysics::TopologySpanDto],
) -> bool {
    let segs = residue_map.segments();
    if segs.is_empty() {
        return true;
    }
    segs.iter().all(|s| {
        is_subsegment_non_globular_overhang(
            residues,
            s.construct_start0,
            s.construct_end0(),
            topology_spans,
            NonGlobularTopologyScope::IdrOrSpOnly,
        )
    })
}

#[inline]
pub(super) fn mature_overlap_len(
    residue_map: &DomainResidueMap,
    mature_bounds: (usize, usize),
) -> usize {
    let (mat_s0, mat_e0) = mature_bounds;
    residue_map
        .segments()
        .iter()
        .map(|s| {
            s.construct_end0()
                .min(mat_e0)
                .saturating_sub(s.construct_start0.max(mat_s0))
        })
        .sum()
}

/// Minimum solid-block length (`15 aa`) below which isolated SW micro-islands flanked by large
/// query insertions are stripped during [`extract_effective_domain_topology`] (`RW-4`).
const MICRO_ISLAND_MIN_SOLID_BLOCK_LEN: usize = 15;
/// Minimum flanking query-insertion gap (`10 aa` on BOTH sides) required to strip an interior
/// `< 15 aa` SW micro-island (`ADRB2-T4L` ICL3 insertion recovery).
const MICRO_ISLAND_INTERIOR_GAP_MIN: usize = 10;
/// Minimum query-insertion gap (`25 aa`) separating a terminal `< 15 aa` micro-island from its
/// sole neighbor block (`GFP-KRAS` `4867775` trailing 1-aa dots, while preserving legitimate
/// `10..=14 aa` terminal helices/strands across `10..=24 aa` loops).
const MICRO_ISLAND_TERMINAL_GAP_MIN: usize = 25;

#[inline]
fn clamp_span_to_seq_len(span: ConstructSpan1, seq_len: usize) -> ConstructSpan1 {
    if seq_len == 0 {
        return span;
    }
    let max_u16 = u16::try_from(seq_len).unwrap_or(u16::MAX);
    let s1 = span.start_1based().min(max_u16).max(1);
    let e1 = span.end_1based().min(max_u16).max(s1);
    ConstructSpan1::from_raw_1based(s1, e1).unwrap_or(span)
}

/// Sub-twilight-zone local identity ceiling (`< 25%`; `Rost 1999`) for stripping spurious
/// Smith-Waterman over-extension blocks separated by large gaps from a `>= 50%`-identity core.
const SW_OVEREXTENSION_SUB_TWILIGHT_ID_PCT: usize = 25;
/// Minimum core block length (`>= 45 aa`) and exact local identity (`>= 50%`) required before
/// sub-twilight-zone over-extension stripping can engage (preserving genuine uniform remote homologs).
const SW_CORE_BLOCK_MIN_LEN: usize = 45;
const SW_CORE_BLOCK_MIN_ID_PCT: usize = 50;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct AlignedQueryBlock {
    pub(crate) s0: usize,
    pub(crate) e0: usize,
    pub(crate) exact_matches: usize,
}

impl AlignedQueryBlock {
    #[inline]
    const fn len(self) -> usize {
        self.e0.saturating_sub(self.s0)
    }

    #[inline]
    const fn is_high_identity_core(self) -> bool {
        let n = self.len();
        n >= SW_CORE_BLOCK_MIN_LEN
            && self.exact_matches.saturating_mul(100) >= n.saturating_mul(SW_CORE_BLOCK_MIN_ID_PCT)
    }

    #[inline]
    const fn is_sub_twilight_overextension(self) -> bool {
        let n = self.len();
        n > 0
            && self.exact_matches.saturating_mul(100)
                < n.saturating_mul(SW_OVEREXTENSION_SUB_TWILIGHT_ID_PCT)
    }
}

fn collect_aligned_query_blocks(
    ops: &[DeltaOp],
    start_pos: u16,
    seq_len: usize,
) -> Vec<AlignedQueryBlock> {
    let mut blocks: Vec<AlignedQueryBlock> = Vec::new();
    let mut q_cursor = usize::from(start_pos);
    let mut cur_run: Option<AlignedQueryBlock> = None;
    let push_run = |blocks: &mut Vec<AlignedQueryBlock>, run: AlignedQueryBlock| {
        if let Some(prev) = blocks.last_mut()
            && run.s0.saturating_sub(prev.e0) < MICRO_ISLAND_INTERIOR_GAP_MIN
        {
            prev.e0 = prev.e0.max(run.e0);
            prev.exact_matches = prev.exact_matches.saturating_add(run.exact_matches);
        } else {
            blocks.push(run);
        }
    };
    for op in ops {
        match op {
            DeltaOp::Match { len } => {
                let n = usize::from(len.get());
                let s0 = q_cursor.min(seq_len);
                let e0 = q_cursor.saturating_add(n).min(seq_len);
                let clamped = e0.saturating_sub(s0);
                if clamped > 0 {
                    cur_run = Some(match cur_run {
                        Some(mut r) => {
                            r.e0 = e0;
                            r.exact_matches = r.exact_matches.saturating_add(clamped);
                            r
                        }
                        None => AlignedQueryBlock {
                            s0,
                            e0,
                            exact_matches: clamped,
                        },
                    });
                }
                q_cursor = q_cursor.saturating_add(n);
            }
            DeltaOp::Substitute { ranks } => {
                let n = ranks.len();
                let s0 = q_cursor.min(seq_len);
                let e0 = q_cursor.saturating_add(n).min(seq_len);
                if e0 > s0 {
                    cur_run = Some(match cur_run {
                        Some(mut r) => {
                            r.e0 = e0;
                            r
                        }
                        None => AlignedQueryBlock {
                            s0,
                            e0,
                            exact_matches: 0,
                        },
                    });
                }
                q_cursor = q_cursor.saturating_add(n);
            }
            DeltaOp::Insert { .. } => {}
            DeltaOp::Delete { len } => {
                if let Some(run) = cur_run.take() {
                    push_run(&mut blocks, run);
                }
                q_cursor = q_cursor.saturating_add(usize::from(len.get()));
            }
        }
    }
    if let Some(run) = cur_run {
        push_run(&mut blocks, run);
    }
    blocks
}

/// Maximum length (`24 aa`) and maximum exact identity (`< 45%`) for a strictly interior
/// Smith-Waterman micro-island stripped inside a large chimeric insertion (`INV-PR3-INTERIOR-ISLAND-7`,
/// `RW-13`, e.g., `2RH1_A` `ADRB2–T4L` 16-aa spurious interior block `296..=311`).
const INTERIOR_SPURIOUS_ISLAND_MAX_LEN: usize = 24;
const INTERIOR_SPURIOUS_ISLAND_MAX_ID_PCT: usize = 45;
const INTERIOR_SPURIOUS_ISLAND_WIDE_GAP_MIN: usize = 40;
const INTERIOR_SPURIOUS_ISLAND_ASYM_GAP_MIN: usize = 25;
const INTERIOR_SPURIOUS_ISLAND_SUM_GAP_MIN: usize = 80;

pub(crate) fn strip_micro_islands_fixed_point(blocks: &mut Vec<AlignedQueryBlock>) {
    let has_high_id_core = blocks.iter().any(|b| b.is_high_identity_core());
    loop {
        let n = blocks.len();
        if n <= 1 {
            break;
        }
        let mut next: Vec<AlignedQueryBlock> = Vec::with_capacity(n);
        for (i, &blk) in blocks.iter().enumerate() {
            let block_len = blk.len();
            let is_candidate_noise = block_len < MICRO_ISLAND_MIN_SOLID_BLOCK_LEN
                || (has_high_id_core && blk.is_sub_twilight_overextension());
            let is_spurious_interior_island = has_high_id_core
                && i > 0
                && i + 1 < n
                && block_len <= INTERIOR_SPURIOUS_ISLAND_MAX_LEN
                && blk.exact_matches.saturating_mul(100)
                    < block_len.saturating_mul(INTERIOR_SPURIOUS_ISLAND_MAX_ID_PCT);
            let drop_block = if i == 0 {
                is_candidate_noise
                    && blocks[1].s0.saturating_sub(blk.e0) >= MICRO_ISLAND_TERMINAL_GAP_MIN
            } else if i + 1 == n {
                is_candidate_noise
                    && blk.s0.saturating_sub(blocks[n - 2].e0) >= MICRO_ISLAND_TERMINAL_GAP_MIN
            } else {
                let left_gap = blk.s0.saturating_sub(blocks[i - 1].e0);
                let right_gap = blocks[i + 1].s0.saturating_sub(blk.e0);
                let noise_drop = is_candidate_noise
                    && left_gap >= MICRO_ISLAND_INTERIOR_GAP_MIN
                    && right_gap >= MICRO_ISLAND_INTERIOR_GAP_MIN;
                let island_drop = is_spurious_interior_island
                    && ((left_gap >= INTERIOR_SPURIOUS_ISLAND_WIDE_GAP_MIN
                        && right_gap >= INTERIOR_SPURIOUS_ISLAND_WIDE_GAP_MIN)
                        || (left_gap >= INTERIOR_SPURIOUS_ISLAND_ASYM_GAP_MIN
                            && right_gap >= INTERIOR_SPURIOUS_ISLAND_ASYM_GAP_MIN
                            && left_gap.saturating_add(right_gap)
                                >= INTERIOR_SPURIOUS_ISLAND_SUM_GAP_MIN));
                noise_drop || island_drop
            };
            if !drop_block {
                next.push(blk);
            }
        }
        if next.len() == n {
            break;
        }
        *blocks = next;
    }
}

/// Exact necessary non-match query-position floor (`ceil(0.75 * 45) = 34`) required for any
/// `>= 45 aa` terminal overhang to fall strictly below the `25%` Rost (1999) sub-twilight identity
/// ceiling (`INV-W3-RW2-BIMODAL-TRIM-3`). Guarantees a lossless scale-invariant fast-skip up to
/// `MAX_SEQ_LEN = 16,384`.
const BIMODAL_OVEREXT_MIN_NON_MATCH_AA: usize = 34;

/// Builds a flat query-indexed exact-match indicator (`true` = `DeltaOp::Match`, `false` =
/// `DeltaOp::Substitute` or `DeltaOp::Delete`; `DeltaOp::Insert` consumes 0 query residues)
/// covering `[0..seq_len)` for bimodal sub-twilight over-extension trimming.
fn build_query_match_flags(ops: &[DeltaOp], start_pos: u16, seq_len: usize) -> Vec<bool> {
    let mut flags = vec![false; seq_len];
    let mut q_cursor = usize::from(start_pos);
    for op in ops {
        match op {
            DeltaOp::Match { len } => {
                let n = usize::from(len.get());
                let s0 = q_cursor.min(seq_len);
                let e0 = q_cursor.saturating_add(n).min(seq_len);
                flags[s0..e0].fill(true);
                q_cursor = q_cursor.saturating_add(n);
            }
            DeltaOp::Substitute { ranks } => {
                q_cursor = q_cursor.saturating_add(ranks.len());
            }
            DeltaOp::Delete { len } => {
                q_cursor = q_cursor.saturating_add(usize::from(len.get()));
            }
            DeltaOp::Insert { .. } => {}
        }
    }
    flags
}

/// Mirror-symmetric per-segment Karlin-Altschul / Rost (1999) bimodal sub-twilight over-extension
/// trimmer (`INV-W3-RW2-BIMODAL-TRIM-3`): scores query-advancing positions (`+3` exact match,
/// `-1` mismatch or intra-segment `< 45 aa` query insertion, `0` centroid insertion) and trims a
/// terminal prefix or suffix of length `>= 45 aa` with `< 25%` exact identity strictly when the
/// retained core has length `>= 45 aa` and `>= 50%` exact identity.
///
/// Exact N/C mirror symmetry under `rev(ops)` is guaranteed by taking the convex hull of all
/// shortest-width subarrays attaining the global maximum excess-identity gain `M`.
fn trim_bimodal_sub_twilight_segment(
    seg_s0: usize,
    seg_e0: usize,
    match_flags: &[bool],
) -> (usize, usize) {
    let seg_len = seg_e0.saturating_sub(seg_s0);
    if seg_len < MIN_UNCOVERED_DOMAIN_SEGMENT_LEN * 2 {
        return (seg_s0, seg_e0);
    }
    let slice = &match_flags[seg_s0..seg_e0];
    let mut prefix_score: Vec<i32> = Vec::with_capacity(seg_len + 1);
    let mut prefix_matches: Vec<usize> = Vec::with_capacity(seg_len + 1);
    prefix_score.push(0);
    prefix_matches.push(0);
    let mut running_score = 0i32;
    let mut running_matches = 0usize;
    for &is_match in slice {
        if is_match {
            running_score = running_score.saturating_add(3);
            running_matches += 1;
        } else {
            running_score = running_score.saturating_sub(1);
        }
        prefix_score.push(running_score);
        prefix_matches.push(running_matches);
    }

    // Pass 1: exact global maximum excess-identity gain M = max_{0 <= s <= e <= L} (P[e] - P[s]).
    let mut min_p = 0i32;
    let mut max_gain = 0i32;
    for &p in &prefix_score {
        if p < min_p {
            min_p = p;
        }
        let gain = p.saturating_sub(min_p);
        if gain > max_gain {
            max_gain = gain;
        }
    }
    if max_gain <= 0 {
        return (seg_s0, seg_e0);
    }

    // Pass 2: convex hull of all shortest-width (s, e) attaining P[e] - P[s] == max_gain.
    // Updating `min_p_idx` on `p <= min_p` picks the rightmost minimum `s` for every `e`, and
    // selecting minimal width `e - s` picks the leftmost maximum `e`, guaranteeing strict
    // invariance under sequence reversal `rev(ops)`.
    let mut cur_min_p = 0i32;
    let mut cur_min_idx = 0usize;
    let mut best_width = usize::MAX;
    let mut hull_s = 0usize;
    let mut hull_e = seg_len;
    for (e, &p) in prefix_score.iter().enumerate() {
        if p <= cur_min_p {
            cur_min_p = p;
            cur_min_idx = e;
        }
        if p.saturating_sub(cur_min_p) == max_gain {
            let width = e.saturating_sub(cur_min_idx);
            if width < best_width {
                best_width = width;
                hull_s = cur_min_idx;
                hull_e = e;
            } else if width == best_width {
                hull_s = hull_s.min(cur_min_idx);
                hull_e = hull_e.max(e);
            }
        }
    }
    if best_width == usize::MAX || hull_e <= hull_s {
        return (seg_s0, seg_e0);
    }

    let core_len = hull_e - hull_s;
    let core_exact = prefix_matches[hull_e] - prefix_matches[hull_s];
    if core_len < SW_CORE_BLOCK_MIN_LEN
        || core_exact.saturating_mul(100) < core_len.saturating_mul(SW_CORE_BLOCK_MIN_ID_PCT)
    {
        return (seg_s0, seg_e0);
    }

    let left_len = hull_s;
    let left_exact = prefix_matches[hull_s];
    let trim_left = left_len >= MIN_UNCOVERED_DOMAIN_SEGMENT_LEN
        && left_exact.saturating_mul(100)
            < left_len.saturating_mul(SW_OVEREXTENSION_SUB_TWILIGHT_ID_PCT);

    let right_len = seg_len - hull_e;
    let right_exact = prefix_matches[seg_len] - prefix_matches[hull_e];
    let trim_right = right_len >= MIN_UNCOVERED_DOMAIN_SEGMENT_LEN
        && right_exact.saturating_mul(100)
            < right_len.saturating_mul(SW_OVEREXTENSION_SUB_TWILIGHT_ID_PCT);

    let new_s0 = if trim_left { seg_s0 + hull_s } else { seg_s0 };
    let new_e0 = if trim_right { seg_s0 + hull_e } else { seg_e0 };
    (new_s0, new_e0)
}

/// Extracts the effective [`DomainTopologySpan`] for `hit` inside a construct of length `seq_len`
/// (`RW-2`, `RW-4`, `INV-W3-RW2-BIMODAL-TRIM-3`), separating `>= 45 aa` internal query insertions
/// (e.g., `ADRB2-T4L` ICL3 insertion chimeras), collapsing spurious Smith-Waterman micro-islands,
/// and trimming contiguous bimodal sub-twilight-zone (`< 25%` ID, `>= 45 aa`) over-extensions off
/// `>= 50%`-ID cores (e.g., `UniRef30` `GFP+HaloTag` / `CKAP5+GFP` centroids on `eGFP-(GGGGS)2-CAH2`
/// and `CAH2-(GGGGS)2-eGFP`).
///
/// Uses a lossless zero-allocation fast-skip whenever `total_query_insertions < 45` AND
/// (`query_span.len() < 90` OR `total_non_match_query_positions < 34`).
#[must_use]
pub(crate) fn extract_effective_domain_topology(
    hit: &TransitiveClusterHit,
    seq_len: usize,
) -> DomainTopologySpan {
    let fallback = clamp_span_to_seq_len(hit.query_span, seq_len);
    if seq_len == 0 || hit.query_to_centroid.ops.is_empty() {
        return DomainTopologySpan::Contiguous(fallback);
    }
    let mut total_query_insertions = 0usize;
    let mut total_non_match_query_positions = 0usize;
    for op in &hit.query_to_centroid.ops {
        match op {
            DeltaOp::Delete { len } => {
                let n = usize::from(len.get());
                total_query_insertions = total_query_insertions.saturating_add(n);
                total_non_match_query_positions = total_non_match_query_positions.saturating_add(n);
            }
            DeltaOp::Substitute { ranks } => {
                total_non_match_query_positions =
                    total_non_match_query_positions.saturating_add(ranks.len());
            }
            DeltaOp::Match { .. } | DeltaOp::Insert { .. } => {}
        }
    }
    if total_query_insertions < MIN_UNCOVERED_DOMAIN_SEGMENT_LEN
        && (fallback.len() < MIN_UNCOVERED_DOMAIN_SEGMENT_LEN * 2
            || total_non_match_query_positions < BIMODAL_OVEREXT_MIN_NON_MATCH_AA)
    {
        return DomainTopologySpan::Contiguous(fallback);
    }

    let mut blocks = collect_aligned_query_blocks(
        &hit.query_to_centroid.ops,
        hit.query_to_centroid.start_pos,
        seq_len,
    );
    strip_micro_islands_fixed_point(&mut blocks);
    if blocks.is_empty() {
        return DomainTopologySpan::Contiguous(fallback);
    }

    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(blocks.len());
    for blk in blocks {
        if let Some(prev) = merged.last_mut()
            && blk.s0.saturating_sub(prev.1) < MIN_UNCOVERED_DOMAIN_SEGMENT_LEN
        {
            prev.1 = prev.1.max(blk.e0);
        } else {
            merged.push((blk.s0, blk.e0));
        }
    }
    if merged.len() >= 2 {
        merged.retain(|&(s0, e0)| e0.saturating_sub(s0) >= MICRO_ISLAND_MIN_SOLID_BLOCK_LEN);
    }
    if total_non_match_query_positions >= BIMODAL_OVEREXT_MIN_NON_MATCH_AA
        && merged
            .iter()
            .any(|&(s0, e0)| e0.saturating_sub(s0) >= MIN_UNCOVERED_DOMAIN_SEGMENT_LEN * 2)
    {
        let match_flags = build_query_match_flags(
            &hit.query_to_centroid.ops,
            hit.query_to_centroid.start_pos,
            seq_len,
        );
        for seg in &mut merged {
            *seg = trim_bimodal_sub_twilight_segment(seg.0, seg.1, &match_flags);
        }
    }
    DomainTopologySpan::from_segments_0based(&merged, seq_len)
        .unwrap_or(DomainTopologySpan::Contiguous(fallback))
}

fn extend_greedy_non_overlapping_cover(
    cluster_hits: &[TransitiveClusterHit],
    seq_len: usize,
    cover_indices: &mut Vec<usize>,
    cover_topos: &mut Vec<DomainTopologySpan>,
) {
    for (idx, hit) in cluster_hits.iter().enumerate().skip(1) {
        if cover_indices.len() >= MAX_AUDITED_DOMAIN_HITS {
            break;
        }
        let cand_topo = extract_effective_domain_topology(hit, seq_len);
        if cand_topo.total_len() < MICRO_ISLAND_MIN_SOLID_BLOCK_LEN {
            continue;
        }
        if !cover_topos.iter().any(|c| c.overlaps(&cand_topo, 10)) {
            cover_indices.push(idx);
            cover_topos.push(cand_topo);
        }
    }
}

pub(crate) fn select_non_overlapping_domain_cover(
    cluster_hits: &[TransitiveClusterHit],
    seq_len: usize,
) -> Vec<&TransitiveClusterHit> {
    let Some(first) = cluster_hits.first() else {
        return Vec::new();
    };
    let cap = cluster_hits.len().min(MAX_AUDITED_DOMAIN_HITS);
    let mut cover_indices = Vec::with_capacity(cap);
    let mut cover_topos = Vec::with_capacity(cap);
    cover_indices.push(0);
    cover_topos.push(extract_effective_domain_topology(first, seq_len));
    extend_greedy_non_overlapping_cover(
        cluster_hits,
        seq_len,
        &mut cover_indices,
        &mut cover_topos,
    );
    cover_indices
        .into_iter()
        .map(|i| &cluster_hits[i])
        .collect()
}

/// Pure $O(K \log K)$ interval complement computing 0-based half-open uncovered gaps `[s0, e0)`
/// inside `0..seq_len` relative to a non-overlapping domain cover (`Chvátal 1979`;
/// `Finn et al. 2011`; `INV-W2A-COVER-INTERVALS-1`), respecting discontinuous `>= 45 aa` internal
/// insertion gaps while preserving a zero-allocation $O(1)$ fast path for contiguous monomers.
pub(crate) fn find_uncovered_domain_segments(
    cover: &[&TransitiveClusterHit],
    seq_len: usize,
    min_segment_len: usize,
    max_segments: usize,
) -> Vec<(usize, usize)> {
    if seq_len == 0 || max_segments == 0 || min_segment_len > seq_len {
        return Vec::new();
    }
    let min_gap = min_segment_len.max(1);
    if cover.is_empty() {
        return if seq_len >= min_gap {
            vec![(0, seq_len)]
        } else {
            Vec::new()
        };
    }
    if cover.len() == 1 {
        let topo = extract_effective_domain_topology(cover[0], seq_len);
        if let DomainTopologySpan::Contiguous(sp) = topo {
            let s0 = usize::from(sp.start_1based().saturating_sub(1)).min(seq_len);
            let e0 = usize::from(sp.end_1based()).min(seq_len).max(s0);
            let left_len = s0;
            let right_len = seq_len.saturating_sub(e0);
            if left_len < min_gap && right_len < min_gap {
                return Vec::new();
            }
            let mut gaps = Vec::with_capacity(2);
            if left_len >= min_gap {
                gaps.push((0, s0));
            }
            if right_len >= min_gap {
                gaps.push((e0, seq_len));
            }
            gaps.sort_unstable_by(|a, b| (b.1 - b.0).cmp(&(a.1 - a.0)).then_with(|| a.0.cmp(&b.0)));
            gaps.truncate(max_segments);
            return gaps;
        }
        let mut intervals = Vec::with_capacity(topo.segments().len());
        topo.push_intervals_0based(seq_len, &mut intervals);
        return complement_sorted_intervals(&mut intervals, seq_len, min_gap, max_segments);
    }

    let mut intervals: Vec<(usize, usize)> = Vec::with_capacity(cover.len());
    for hit in cover {
        let topo = extract_effective_domain_topology(hit, seq_len);
        topo.push_intervals_0based(seq_len, &mut intervals);
    }
    complement_sorted_intervals(&mut intervals, seq_len, min_gap, max_segments)
}

fn complement_sorted_intervals(
    intervals: &mut [(usize, usize)],
    seq_len: usize,
    min_gap: usize,
    max_segments: usize,
) -> Vec<(usize, usize)> {
    if intervals.is_empty() {
        return if seq_len >= min_gap {
            vec![(0, seq_len)]
        } else {
            Vec::new()
        };
    }
    intervals.sort_unstable_by_key(|&(s0, e0)| (s0, e0));
    let mut gaps: Vec<(usize, usize)> = Vec::with_capacity(intervals.len() + 1);
    let mut cursor = 0usize;
    for &(s0, e0) in intervals.iter() {
        if s0 > cursor && s0 - cursor >= min_gap {
            gaps.push((cursor, s0));
        }
        cursor = cursor.max(e0);
    }
    if seq_len > cursor && seq_len - cursor >= min_gap {
        gaps.push((cursor, seq_len));
    }
    gaps.sort_unstable_by(|a, b| (b.1 - b.0).cmp(&(a.1 - a.0)).then_with(|| a.0.cmp(&b.0)));
    gaps.truncate(max_segments);
    gaps
}

/// Computes Pass-1 non-overlapping cover indices, effective topologies, and uncovered domain
/// segments in a single entry point, short-circuiting with zero heap allocations on covered
/// contiguous monomers (`INV-W2A-COVER-INTERVALS-1`, `INV-W2A-PASS2-BOUNDED-2`).
#[must_use]
pub(crate) fn collect_pass1_cover_indices_and_uncovered(
    cluster_hits: &[TransitiveClusterHit],
    seq_len: usize,
) -> Option<crate::Pass1CoverUncoveredPlan> {
    let first = cluster_hits.first()?;
    if seq_len < MIN_SEQ_LEN_FOR_PASS2_DOMAIN_COVER {
        return None;
    }
    let first_topo = extract_effective_domain_topology(first, seq_len);
    // Exact zero-allocation O(1) monomer fast path: `cover[0] == cluster_hits[0]` always holds,
    // so if `first_topo` is `Contiguous` and leaves `< MIN_UNCOVERED_DOMAIN_SEGMENT_LEN` on both
    // flanks, the union of any non-overlapping cover provably leaves zero qualifying uncovered gaps.
    if let DomainTopologySpan::Contiguous(sp) = first_topo {
        let first_s0 = usize::from(sp.start_1based().saturating_sub(1)).min(seq_len);
        let first_e0 = usize::from(sp.end_1based()).min(seq_len).max(first_s0);
        if first_s0 < MIN_UNCOVERED_DOMAIN_SEGMENT_LEN
            && seq_len.saturating_sub(first_e0) < MIN_UNCOVERED_DOMAIN_SEGMENT_LEN
        {
            return None;
        }
    }

    let cap = cluster_hits.len().min(MAX_AUDITED_DOMAIN_HITS);
    let mut cover_indices = Vec::with_capacity(cap);
    let mut cover_topologies = Vec::with_capacity(cap);
    cover_indices.push(0);
    cover_topologies.push(first_topo);
    extend_greedy_non_overlapping_cover(
        cluster_hits,
        seq_len,
        &mut cover_indices,
        &mut cover_topologies,
    );
    let mut intervals: Vec<(usize, usize)> = Vec::with_capacity(cover_topologies.len() + 2);
    for topo in &cover_topologies {
        topo.push_intervals_0based(seq_len, &mut intervals);
    }
    let uncovered_segments = complement_sorted_intervals(
        &mut intervals,
        seq_len,
        MIN_UNCOVERED_DOMAIN_SEGMENT_LEN,
        MAX_PASS2_UNCOVERED_SEGMENTS,
    );
    (!uncovered_segments.is_empty()).then_some(crate::Pass1CoverUncoveredPlan {
        cover_indices,
        cover_topologies,
        uncovered_segments,
    })
}

/// Returns `true` iff the uncovered flank `[seg_s0, seg_e0)` is predominantly (`>= 70%` exact
/// interval-union coverage) covered by 1D low-complexity/IDR, signal-peptide, or transmembrane
/// topology spans or is an extreme low-complexity homopolymer (`P0-4`), allowing both bounded
/// iterative flank search and `UNAUDITED_UNALIGNED_SEGMENT` reporting to skip non-globular
/// overhangs without overlapping-span double-counting.
#[must_use]
pub(crate) fn is_flank_idr_or_sp_tm_overhang(
    residues: &[Residue],
    seg_s0: usize,
    seg_e0: usize,
    topology_spans: &[pvault_core::biophysics::TopologySpanDto],
) -> bool {
    is_subsegment_non_globular_overhang(
        residues,
        seg_s0,
        seg_e0,
        topology_spans,
        NonGlobularTopologyScope::IdrSpOrTm,
    )
}

/// Computes the honest aligned 1-based envelope and any remaining `>= 45 aa` unaudited non-tag
/// globular flanks as the exact set-difference `mature_bounds \ ⋃ covered_intervals` (`RW-2`,
/// `P0-4`), reusing Stage 1 `topology_spans` when provided to avoid redundant 1D crop scans.
pub(crate) fn compute_aligned_span_and_unaudited_segments_with_topology(
    residues: &[Residue],
    mature_bounds: Option<(usize, usize)>,
    covered_intervals: &[(usize, usize)],
    stage1_topology_spans: Option<&[TopologySpanDto]>,
) -> (
    Option<pvault_core::types::ConstructSpan1>,
    Vec<pvault_core::types::ConstructSpan1>,
) {
    let seq_len = residues.len();
    if seq_len == 0 || covered_intervals.is_empty() {
        return (None, Vec::new());
    }
    let mut sorted: Vec<(usize, usize)> = covered_intervals
        .iter()
        .copied()
        .filter(|&(s, e)| e > s && s < seq_len)
        .map(|(s, e)| (s, e.min(seq_len)))
        .collect();
    if sorted.is_empty() {
        return (None, Vec::new());
    }
    sorted.sort_unstable();
    let min_s0 = sorted[0].0;
    let max_e0 = sorted.iter().map(|&(_, e)| e).max().unwrap_or(min_s0);
    let aligned_span = pvault_core::types::ConstructSpan1::from_raw_1based(
        u16::try_from(min_s0.saturating_add(1)).unwrap_or(u16::MAX),
        u16::try_from(max_e0).unwrap_or(u16::MAX),
    );

    // Search for uncovered non-tag globular flanks (`>= MIN_UNCOVERED_DOMAIN_SEGMENT_LEN`) within
    // the non-tag core bounds so affinity tags never emit `UNAUDITED_UNALIGNED_SEGMENT`.
    let (core_s0, core_e0) = mature_bounds.unwrap_or((0, seq_len));
    let core_s0 = core_s0.min(seq_len);
    let core_e0 = core_e0.min(seq_len).max(core_s0);
    let mut raw_gaps: Vec<(usize, usize)> = Vec::new();
    let mut cursor = core_s0;
    for (s0, e0) in sorted {
        let cs0 = s0.clamp(core_s0, core_e0);
        let ce0 = e0.clamp(core_s0, core_e0);
        if cs0 > cursor && cs0 - cursor >= MIN_UNCOVERED_DOMAIN_SEGMENT_LEN {
            raw_gaps.push((cursor, cs0));
        }
        cursor = cursor.max(ce0);
    }
    if core_e0 > cursor && core_e0 - cursor >= MIN_UNCOVERED_DOMAIN_SEGMENT_LEN {
        raw_gaps.push((cursor, core_e0));
    }
    if raw_gaps.is_empty() {
        return (aligned_span, Vec::new());
    }
    let owned_topo;
    let topo: &[TopologySpanDto] = if let Some(pre) = stage1_topology_spans {
        pre
    } else {
        owned_topo = pvault_core::biophysics::compute_soluble_core_crop(
            pvault_core::types::PolypeptideSlice::full_length(residues),
        )
        .topology_spans;
        &owned_topo
    };
    // Complement gaps over sorted non-empty `[s0, e0)` intervals are strictly sorted and separated
    // by >= 1 covered residue (`gap_{k+1}.0 >= gap_k.1 + 1`), so 1-based spans are already disjoint.
    let unaudited: Vec<pvault_core::types::ConstructSpan1> = raw_gaps
        .into_iter()
        .filter(|&(gs0, ge0)| !is_flank_idr_or_sp_tm_overhang(residues, gs0, ge0, topo))
        .filter_map(|(gs0, ge0)| {
            pvault_core::types::ConstructSpan1::from_raw_1based(
                u16::try_from(gs0.saturating_add(1)).unwrap_or(u16::MAX),
                u16::try_from(ge0).unwrap_or(u16::MAX),
            )
        })
        .collect();
    (aligned_span, unaudited)
}

/// Extracts maximal 0-based half-open covered construct intervals `[s0, e0)` from domain-local
/// per-residue centroid column alignments mapped through `residue_map`, splitting strictly at
/// every excision-seam segment boundary as well as any internal contiguous `None` run of length
/// `>= min_split_gap` (`MIN_UNCOVERED_DOMAIN_SEGMENT_LEN = 45 aa`, `INV-PR4-FITNESS-SCOPE-1`,
/// `INV-STAGE23-DOMAIN-MAP-TOTALITY`).
pub(crate) fn aligned_intervals_from_cols_with_map(
    cols: Option<&[Option<CentroidCol0>]>,
    residue_map: &DomainResidueMap,
    min_split_gap: usize,
) -> Vec<(usize, usize)> {
    let Some(cols) = cols else {
        return Vec::new();
    };
    let mut intervals = Vec::new();
    for seg in residue_map.segments() {
        let mut cur_start: Option<usize> = None;
        let mut cur_last_aligned: usize = 0;
        let mut none_run: usize = 0;
        let local_end = seg.local_end0().min(cols.len());
        for (rel, col) in cols
            .get(seg.local_start0..local_end)
            .unwrap_or(&[])
            .iter()
            .enumerate()
        {
            if col.is_some() {
                if let Some(s) = cur_start {
                    if none_run >= min_split_gap {
                        intervals.push((
                            seg.construct_start0 + s,
                            seg.construct_start0 + cur_last_aligned + 1,
                        ));
                        cur_start = Some(rel);
                    }
                } else {
                    cur_start = Some(rel);
                }
                cur_last_aligned = rel;
                none_run = 0;
            } else if cur_start.is_some() {
                none_run += 1;
            }
        }
        if let Some(s) = cur_start {
            intervals.push((
                seg.construct_start0 + s,
                seg.construct_start0 + cur_last_aligned + 1,
            ));
        }
    }
    intervals
}

/// Extracts maximal 0-based half-open covered intervals `[s0, e0)` from per-residue centroid
/// column alignments on a contiguous window starting at `offset0`, splitting whenever an internal
/// contiguous `None` run has length `>= min_split_gap`.
pub(crate) fn aligned_intervals_from_cols(
    cols: Option<&[Option<CentroidCol0>]>,
    offset0: usize,
    min_split_gap: usize,
) -> Vec<(usize, usize)> {
    let Some(cols) = cols else {
        return Vec::new();
    };
    let map = DomainResidueMap::contiguous(offset0, offset0.saturating_add(cols.len()));
    aligned_intervals_from_cols_with_map(Some(cols), &map, min_split_gap)
}

const MAX_DOMAIN_WINDOW_FLANK_SLACK: usize = 4;

#[derive(Copy, Clone)]
struct FlattenedCoverSeg {
    domain_idx: usize,
    s0: usize,
    e0: usize,
    left_slack: usize,
    right_slack: usize,
}

/// Computes globally flattened, strictly pairwise-disjoint [`DomainTopologySpan`] and
/// [`DomainResidueMap`] pairs for every domain in `cover` (`RW-4`,
/// `INV-STAGE23-DOMAIN-MAP-TOTALITY`).
///
/// Applies `<= 4 aa` (`MAX_DOMAIN_WINDOW_FLANK_SLACK`) flank slack strictly to exterior domain
/// boundaries (`seg_idx == 0` left, `seg_idx == last` right; zero internal excision slack) and
/// clamps every consecutive flattened segment pair at its midpoint.
pub(crate) fn compute_domain_cover_topologies(
    cover: &[&TransitiveClusterHit],
    seq_len: usize,
) -> Vec<(DomainTopologySpan, DomainResidueMap)> {
    if cover.is_empty() {
        return Vec::new();
    }
    let raw_topos: Vec<DomainTopologySpan> = cover
        .iter()
        .map(|h| extract_effective_domain_topology(h, seq_len))
        .collect();
    let mut flat: Vec<FlattenedCoverSeg> = Vec::with_capacity(cover.len() + 2);
    for (domain_idx, (hit, topo)) in cover.iter().zip(raw_topos.iter()).enumerate() {
        let segs = topo.segments();
        let raw_left_slack = usize::from(hit.centroid_span.start_1based().saturating_sub(1))
            .min(MAX_DOMAIN_WINDOW_FLANK_SLACK);
        let raw_right_slack = usize::from(
            hit.centroid_len
                .saturating_sub(hit.centroid_span.end_1based()),
        )
        .min(MAX_DOMAIN_WINDOW_FLANK_SLACK);
        for (seg_idx, &sp) in segs.iter().enumerate() {
            let s0 = usize::from(sp.start_1based().saturating_sub(1)).min(seq_len);
            let e0 = usize::from(sp.end_1based()).min(seq_len).max(s0);
            if e0 <= s0 {
                continue;
            }
            flat.push(FlattenedCoverSeg {
                domain_idx,
                s0,
                e0,
                left_slack: if seg_idx == 0 { raw_left_slack } else { 0 },
                right_slack: if seg_idx + 1 == segs.len() {
                    raw_right_slack
                } else {
                    0
                },
            });
        }
    }
    flat.sort_unstable_by_key(|seg| (seg.s0, seg.e0, seg.domain_idx));

    let m = flat.len();
    let mut cuts = vec![0usize; m + 1];
    cuts[m] = seq_len;
    for i in 1..m {
        let prev = flat[i - 1];
        let next = flat[i];
        let lo = prev.s0.min(next.e0);
        let hi = prev.e0.max(next.s0).max(lo);
        let mid = usize::midpoint(prev.e0, next.s0);
        cuts[i] = mid.clamp(lo, hi).max(cuts[i - 1]).min(seq_len);
    }

    let mut per_domain: Vec<Vec<(usize, usize)>> = vec![Vec::new(); cover.len()];
    for (i, seg) in flat.into_iter().enumerate() {
        let left_bound = cuts[i];
        let right_bound = cuts[i + 1];
        let win_s0 = seg
            .s0
            .saturating_sub(seg.left_slack)
            .clamp(left_bound, right_bound);
        let win_e0 = seg
            .e0
            .saturating_add(seg.right_slack)
            .clamp(win_s0, right_bound);
        if win_e0 > win_s0 {
            per_domain[seg.domain_idx].push((win_s0, win_e0));
        }
    }

    raw_topos
        .into_iter()
        .zip(per_domain)
        .map(|(fallback_topo, segs)| {
            let map = DomainResidueMap::from_segments_0based(&segs, seq_len);
            let topo = map.to_topology_span(seq_len).unwrap_or(fallback_topo);
            (topo, map)
        })
        .collect()
}

pub(in crate::chain_eval) fn expand_window_cols_to_construct(
    win_cols_opt: Option<Vec<Option<CentroidCol0>>>,
    residue_map: &DomainResidueMap,
    full_seq_len: usize,
) -> Option<Vec<Option<CentroidCol0>>> {
    win_cols_opt.map(|local_cols| {
        let mut full = vec![None; full_seq_len];
        for (rel_i, col_opt) in local_cols.into_iter().enumerate() {
            if let Some(q0) = residue_map.local_to_construct0(rel_i)
                && let Some(slot) = full.get_mut(q0)
            {
                *slot = col_opt;
            }
        }
        full
    })
}

pub(in crate::chain_eval) fn compute_window_aligned_identity_counts(
    window_res: &[Residue],
    centroid_res: &[Residue],
    cols_opt: Option<&[Option<CentroidCol0>]>,
) -> (usize, usize) {
    let min_seq_len = window_res.len().min(centroid_res.len());
    let Some(cols) = cols_opt else {
        if window_res == centroid_res && !window_res.is_empty() {
            return (window_res.len(), window_res.len());
        }
        return (0, min_seq_len.max(1));
    };
    let mut aligned = 0usize;
    let mut exact = 0usize;
    for (q_idx, &opt_col) in cols.iter().enumerate() {
        if let Some(col) = opt_col {
            aligned += 1;
            if window_res.get(q_idx) == centroid_res.get(col.as_usize()) {
                exact += 1;
            }
        }
    }
    let denom = aligned.max(min_seq_len.div_ceil(2)).max(1);
    (exact, denom)
}

pub(super) fn aligned_identity_pct_from_counts(exact: usize, denom: usize) -> f32 {
    if denom == 0 {
        0.0
    } else {
        (exact as f32) * 100.0 / (denom as f32)
    }
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    /// Constructs the Stage 2 single-source-of-truth [`ChainDomainArchitecture`] once per chain
    /// immediately after cover + `.pdom` resolution (`INV-PR4-DOMAIN-ARCH-SSOT-4`).
    pub(in crate::chain_eval) fn build_chain_domain_architecture(
        primary_cluster_id: Option<ClusterId>,
        domain_cover: Vec<&TransitiveClusterHit>,
        pre_domak_pdom: PreDomakPdomResult,
        seq_len: usize,
    ) -> ChainDomainArchitecture<'_> {
        let topos_and_maps = compute_domain_cover_topologies(&domain_cover, seq_len);
        let segments = domain_cover
            .iter()
            .zip(topos_and_maps)
            .enumerate()
            .map(|(k, (&hit, (topology, residue_map)))| DomainCoverSegment {
                hit,
                topology,
                residue_map,
                is_primary: k == 0,
            })
            .collect();
        ChainDomainArchitecture {
            primary_cluster_id,
            domain_cover,
            segments,
            pre_domak_pdom,
        }
    }

    fn lookup_cluster_centroid_accession(self, cluster_id: ClusterId) -> Option<String> {
        self.lookup_allowed_cluster_centroid_accession(cluster_id, None)
    }

    pub(super) fn lookup_allowed_cluster_centroid_accession(
        self,
        cluster_id: ClusterId,
        filtered_seqs: Option<&roaring::RoaringBitmap>,
    ) -> Option<String> {
        let meta = self.reader().cluster_meta(cluster_id)?;
        if filtered_seqs.is_some_and(|bm| !bm.contains(meta.first_seq_id)) {
            return None;
        }
        let centroid_sid = pvault_core::types::SeqId::new(meta.first_seq_id)?;
        self.reader().metadata().get_accession(centroid_sid).ok()
    }

    /// Collects up to `MAX_EXACT_LEN_PARENT_PROBES` exact-length candidates across the ENTIRE
    /// `seq_range.skip(1)` without raw-offset starvation, prioritizing all `ReviewedSwissProt`
    /// members ahead of `UnreviewedTrEMBL` and `UniParcOrOther`, honoring `filtered_seqs` tenant
    /// isolation and reusing a single `acc_buf` (`0` per-member heap allocations,
    /// `INV-W3B-STARVATION-FREE-BAND1-4`).
    fn collect_starvation_free_exact_len_candidates(
        self,
        seq_range: std::ops::Range<u32>,
        mature_len: usize,
        filtered_seqs: Option<&roaring::RoaringBitmap>,
        skip_sid: Option<SeqId>,
        max_probes: usize,
    ) -> Vec<(ReferenceAccessionTier, SeqId)> {
        if max_probes == 0 {
            return Vec::new();
        }
        let reader = self.reader();
        let view = reader.index_view();
        let meta = reader.metadata();
        let mut reviewed = BoundedStridedSeqPool::new(max_probes);
        let mut unreviewed = BoundedStridedSeqPool::new(max_probes);
        let mut uniparc = BoundedStridedSeqPool::new(max_probes);
        let mut acc_buf = String::with_capacity(32);

        for raw_id in seq_range.skip(1) {
            if filtered_seqs.is_some_and(|bm| !bm.contains(raw_id)) {
                continue;
            }
            let Some(sid) = SeqId::new(raw_id) else {
                continue;
            };
            if skip_sid == Some(sid) {
                continue;
            }
            if view
                .seq_entry(sid)
                .is_none_or(|e| usize::from(e.seq_len) != mature_len)
            {
                continue;
            }
            let acc_opt = meta
                .get_accession_into(sid, &mut acc_buf)
                .then_some(acc_buf.as_str());
            match ReferenceAccessionTier::classify(acc_opt) {
                ReferenceAccessionTier::ReviewedSwissProt => reviewed.push(sid),
                ReferenceAccessionTier::TrEmbl => unreviewed.push(sid),
                ReferenceAccessionTier::UniParcUpi => uniparc.push(sid),
            }
        }

        let mut out = Vec::with_capacity(max_probes);
        for (tier, pool) in [
            (ReferenceAccessionTier::ReviewedSwissProt, reviewed),
            (ReferenceAccessionTier::TrEmbl, unreviewed),
            (ReferenceAccessionTier::UniParcUpi, uniparc),
        ] {
            let rem = max_probes.saturating_sub(out.len());
            if rem == 0 {
                break;
            }
            for sid in pool.into_strided(rem) {
                out.push((tier, sid));
            }
        }
        out
    }

    fn scan_exact_length_parent_band(
        self,
        spec: &ClusterParentMatchSpec<'_>,
        seq_range: std::ops::Range<u32>,
        scratch: &mut Vec<Residue>,
    ) -> ExactLengthBandScan {
        let reader = self.reader();
        let view = reader.index_view();
        let meta = reader.metadata();
        let mature_residues = spec.mature_residues;
        let mature_len = mature_residues.len();
        let mut cluster_cache = None;
        let mut best: Option<(usize, ReferenceAccessionTier, SeqId, Vec<Residue>)> = None;
        let mut acc_buf = String::with_capacity(32);

        let mut probe_candidate =
            |sid: SeqId,
             tier_opt: Option<ReferenceAccessionTier>,
             best: &mut Option<(usize, ReferenceAccessionTier, SeqId, Vec<Residue>)>|
             -> std::ops::ControlFlow<ExactLengthBandScan, ()> {
                if reader
                    .decode_sequence_with_cluster_cache(sid, &mut cluster_cache, scratch)
                    .is_err()
                    || scratch.len() != mature_len
                {
                    return std::ops::ControlFlow::Continue(());
                }
                if scratch.as_slice() == mature_residues {
                    return std::ops::ControlFlow::Break(ExactLengthBandScan::ExactMatch {
                        seq_id: sid,
                        accession: meta.get_accession(sid).ok(),
                    });
                }
                let exact = mature_residues
                    .iter()
                    .zip(scratch.iter())
                    .filter(|&(a, b)| a == b)
                    .count();
                if exact.saturating_mul(100) >= mature_len.saturating_mul(90) {
                    let tier = tier_opt.unwrap_or_else(|| {
                        ReferenceAccessionTier::classify(
                            meta.get_accession_into(sid, &mut acc_buf)
                                .then_some(acc_buf.as_str()),
                        )
                    });
                    if best
                        .as_ref()
                        .is_none_or(|&(prev_ex, prev_tier, prev_sid, _)| {
                            exact > prev_ex
                                || (exact == prev_ex
                                    && (tier < prev_tier || (tier == prev_tier && sid < prev_sid)))
                        })
                    {
                        *best = Some((exact, tier, sid, scratch.clone()));
                    }
                }
                std::ops::ControlFlow::Continue(())
            };

        // Step 0: O(1) hinted member fast-path (header/seeded member inside cluster & filter).
        let mut decoded_hint: Option<SeqId> = None;
        if let Some(hint_sid) = spec.hinted_member_sid
            && seq_range.contains(&hint_sid.get())
            && hint_sid.get() != seq_range.start
            && spec
                .filtered_seqs
                .is_none_or(|bm| bm.contains(hint_sid.get()))
            && view
                .seq_entry(hint_sid)
                .is_some_and(|e| usize::from(e.seq_len) == mature_len)
        {
            decoded_hint = Some(hint_sid);
            if let std::ops::ControlFlow::Break(exact) = probe_candidate(hint_sid, None, &mut best)
            {
                return exact;
            }
        }

        let remaining_budget =
            MAX_EXACT_LEN_PARENT_PROBES.saturating_sub(usize::from(decoded_hint.is_some()));
        let candidates = self.collect_starvation_free_exact_len_candidates(
            seq_range,
            mature_len,
            spec.filtered_seqs,
            decoded_hint,
            remaining_budget,
        );
        for (tier, sid) in candidates {
            if let std::ops::ControlFlow::Break(exact) = probe_candidate(sid, Some(tier), &mut best)
            {
                return exact;
            }
        }
        ExactLengthBandScan::BestHighIdentity(best.map(|(ex, _, sid, seq)| (ex, sid, seq)))
    }

    fn scan_fuzzy_length_parent_band(
        self,
        spec: &ClusterParentMatchSpec<'_>,
        seq_range: std::ops::Range<u32>,
        centroid_pair: Option<PairwiseIndelIdentity>,
        scratch: &mut Vec<Residue>,
    ) -> ClusterParentMatch {
        let reader = self.reader();
        let view = reader.index_view();
        let meta = reader.metadata();
        let mature_residues = spec.mature_residues;
        let mature_len = mature_residues.len();
        let max_len_diff = (mature_len / 20).max(6);
        let mut cluster_cache = None;
        let mut acc_buf = String::with_capacity(32);
        let mut best_fuzzy: Option<(f32, u16, usize, ReferenceAccessionTier, SeqId, Vec<Residue>)> =
            None;
        let mut checked = 0usize;
        for raw_id in seq_range.skip(1) {
            if checked >= MAX_FUZZY_LEN_PARENT_PROBES {
                break;
            }
            if spec.filtered_seqs.is_some_and(|bm| !bm.contains(raw_id)) {
                continue;
            }
            let Some(sid) = SeqId::new(raw_id) else {
                continue;
            };
            let Some(e_len) = view.seq_entry(sid).map(|e| usize::from(e.seq_len)) else {
                continue;
            };
            let diff = e_len.abs_diff(mature_len);
            if diff == 0 || diff > max_len_diff {
                continue;
            }
            checked += 1;
            if reader
                .decode_sequence_with_cluster_cache(sid, &mut cluster_cache, scratch)
                .is_err()
            {
                continue;
            }
            let pair = compute_pairwise_indel_consistent_identity(mature_residues, scratch);
            // Enforce symmetric `INV-W1C-2` (`>= 75%` pairwise aligned coverage) so a short
            // semi-global motif/substring overlap can never hijack parent anchoring.
            let max_len = mature_len.max(scratch.len());
            if usize::from(pair.aligned_positions).saturating_mul(4) < max_len.saturating_mul(3) {
                continue;
            }
            let pct = pair.pct_id();
            if pct >= MIN_PARENT_FITNESS_IDENTITY_PCT {
                let uncovered = mature_len.saturating_sub(usize::from(pair.aligned_positions));
                let tier = ReferenceAccessionTier::classify(
                    meta.get_accession_into(sid, &mut acc_buf)
                        .then_some(acc_buf.as_str()),
                );
                if best_fuzzy.as_ref().is_none_or(
                    |&(prev_pct, prev_indels, _, prev_tier, prev_sid, _)| {
                        pct.total_cmp(&prev_pct)
                            .then_with(|| prev_indels.cmp(&pair.internal_indel_positions))
                            .then_with(|| prev_tier.cmp(&tier))
                            .then_with(|| prev_sid.cmp(&sid))
                            .is_gt()
                    },
                ) {
                    best_fuzzy = Some((
                        pct,
                        pair.internal_indel_positions,
                        uncovered,
                        tier,
                        sid,
                        scratch.clone(),
                    ));
                }
            }
        }
        if let Some((best_pct, best_indels, uncovered, _, best_sid, best_seq)) = best_fuzzy
            && centroid_pair.is_none_or(|cp| {
                let centroid_pct = cp.pct_id();
                centroid_pct < MIN_PARENT_FITNESS_IDENTITY_PCT
                    || best_pct > centroid_pct + 0.05
                    || (best_indels < cp.internal_indel_positions
                        && best_pct >= centroid_pct - 0.05)
            })
        {
            ClusterParentMatch::HighIdentityMember {
                seq_id: best_sid,
                accession: meta.get_accession(best_sid).ok(),
                residues: best_seq,
                pct_id: best_pct,
                uncovered_mature_residues: uncovered,
            }
        } else {
            ClusterParentMatch::CentroidOnly {
                pct_id: centroid_pair.map_or(0.0, PairwiseIndelIdentity::pct_id),
            }
        }
    }

    fn try_resolve_exact_member_anchor(
        self,
        spec: &ClusterParentMatchSpec<'_>,
        seq_range: &std::ops::Range<u32>,
        mature_subslice_of_full: bool,
        scratch: &mut Vec<Residue>,
    ) -> Option<ClusterParentMatch> {
        let anchor = spec.exact_member_anchor?;
        if spec
            .filtered_seqs
            .is_some_and(|bm| !bm.contains(anchor.seq_id.get()))
        {
            return None;
        }
        let anchor_in_cluster = seq_range.contains(&anchor.seq_id.get());
        let cross_cluster_wt = anchor.scope
            == crate::ExactAnchorClusterScope::CrossClusterFragmentGuarded
            && !spec.is_user_explicit_pin;
        if !anchor_in_cluster && !cross_cluster_wt {
            return None;
        }
        let full_verbatim = anchor.match_frame == crate::ExactMemberMatchFrame::FullLengthVerbatim
            && mature_subslice_of_full;
        let reader = self.reader();
        let mut anchor_cache = None;
        if full_verbatim
            || (reader
                .decode_sequence_with_cluster_cache(anchor.seq_id, &mut anchor_cache, scratch)
                .is_ok()
                && (scratch.as_slice() == spec.mature_residues
                    || (mature_subslice_of_full && scratch.as_slice() == spec.full_residues)))
        {
            return Some(ClusterParentMatch::ExactMember {
                seq_id: Some(anchor.seq_id),
                accession: reader.metadata().get_accession(anchor.seq_id).ok(),
                in_cluster: anchor_in_cluster,
            });
        }
        None
    }

    /// Prioritized exact-first, tenant-isolated bounded cluster parent lookup (`INV-W4A-2`,
    /// `INV-W3B-STARVATION-FREE-BAND1-4`):
    /// 1. Instant empty-filter short-circuit (`0` decodes).
    /// 2. $O(1)$ centroid exact check and pre-resolved `exact_member_anchor` check (honoring
    ///    `filtered_seqs`).
    /// 3. Band 1: header-hinted $O(1)$ fast-path + starvation-free exact-length scan across the
    ///    entire `seq_range` prioritizing all `ReviewedSwissProt` members (`<= 64` decodes).
    /// 4. Band 2: fuzzy-length members (`1 <= |member_len - mature_len| <= max(6, L/20)`, `<= 32`
    ///    decodes) ONLY when Band 1 found neither an exact nor `>= 90.0%`-id member AND the
    ///    centroid has `< 90.0%` indel-consistent identity or internal indels.
    #[inline]
    fn eval_mature_against_centroid<'a>(
        mature_residues: &'a [Residue],
        centroid: &[Residue],
        starts_at_expressed_pos0: bool,
    ) -> &'a [Residue] {
        if detect_synthetic_initiator_m1_vs_ref(mature_residues, centroid, starts_at_expressed_pos0)
            .is_exempt()
        {
            &mature_residues[1..]
        } else {
            mature_residues
        }
    }

    fn resolve_band1_or_band2_parent_match(
        self,
        spec: &ClusterParentMatchSpec<'_>,
        seq_range: std::ops::Range<u32>,
        centroid_pair: Option<PairwiseIndelIdentity>,
        band1: ExactLengthBandScan,
        scratch: &mut Vec<Residue>,
    ) -> ClusterParentMatch {
        if let ExactLengthBandScan::BestHighIdentity(Some((best_ex, best_sid, best_seq))) = band1 {
            let best_pct = (best_ex as f32) * 100.0 / (spec.mature_residues.len() as f32);
            let beats_centroid = centroid_pair.is_none_or(|cp| {
                let centroid_pct = cp.pct_id();
                centroid_pct < MIN_PARENT_FITNESS_IDENTITY_PCT
                    || best_pct > centroid_pct + 0.05
                    || (cp.internal_indel_positions > 0 && best_pct >= centroid_pct - 0.05)
            });
            if beats_centroid {
                return ClusterParentMatch::HighIdentityMember {
                    seq_id: best_sid,
                    accession: self.reader().metadata().get_accession(best_sid).ok(),
                    residues: best_seq,
                    pct_id: best_pct,
                    uncovered_mature_residues: 0,
                };
            }
            return ClusterParentMatch::CentroidOnly {
                pct_id: centroid_pair.map_or(0.0, PairwiseIndelIdentity::pct_id),
            };
        }

        if let Some(cp) = centroid_pair
            && cp.pct_id() >= MIN_PARENT_FITNESS_IDENTITY_PCT
            && cp.internal_indel_positions == 0
        {
            return ClusterParentMatch::CentroidOnly {
                pct_id: cp.pct_id(),
            };
        }
        self.scan_fuzzy_length_parent_band(spec, seq_range, centroid_pair, scratch)
    }

    pub(in crate::chain_eval) fn resolve_cluster_parent_match(
        self,
        spec: &ClusterParentMatchSpec<'_>,
    ) -> ClusterParentMatch {
        let verbatim = self.resolve_cluster_parent_match_verbatim(spec);
        if matches!(verbatim, ClusterParentMatch::ExactMember { .. })
            || !Self::should_probe_1aa_n_scar(spec.n_p1_prime_scar, spec.mature_residues)
        {
            return verbatim;
        }
        let trimmed_spec = ClusterParentMatchSpec {
            mature_residues: &spec.mature_residues[1..],
            starts_at_expressed_pos0: false,
            n_p1_prime_scar: pvault_core::biophysics::NProteaseP1PrimeScar::None,
            ..*spec
        };
        let trimmed = self.resolve_cluster_parent_match_verbatim(&trimmed_spec);
        if cluster_parent_match_strictly_better(&trimmed, &verbatim) {
            trimmed
        } else {
            verbatim
        }
    }

    fn resolve_cluster_parent_match_verbatim(
        self,
        spec: &ClusterParentMatchSpec<'_>,
    ) -> ClusterParentMatch {
        let ClusterParentMatchSpec {
            cid,
            centroid,
            mature_residues,
            starts_at_expressed_pos0,
            ..
        } = *spec;
        if mature_residues.is_empty()
            || spec
                .filtered_seqs
                .is_some_and(roaring::RoaringBitmap::is_empty)
        {
            return ClusterParentMatch::CentroidOnly { pct_id: 0.0 };
        }
        let reader = self.reader();
        let meta_opt = reader.index_view().cluster_meta(cid);
        let centroid_allowed = meta_opt.is_none_or(|meta| {
            spec.filtered_seqs
                .is_none_or(|bm| bm.contains(meta.first_seq_id))
        });
        let mature_subslice_of_full = mature_residues.len() <= spec.full_residues.len()
            && (mature_residues.len() == spec.full_residues.len()
                || spec
                    .full_residues
                    .windows(mature_residues.len())
                    .any(|w| w == mature_residues));
        if centroid_allowed
            && (mature_residues == centroid
                || (spec.full_residues == centroid && mature_subslice_of_full))
        {
            return ClusterParentMatch::ExactMember {
                seq_id: meta_opt.and_then(|m| SeqId::new(m.first_seq_id)),
                accession: self.lookup_cluster_centroid_accession(cid),
                in_cluster: true,
            };
        }
        let Some(meta) = meta_opt else {
            let eval_res = Self::eval_mature_against_centroid(
                mature_residues,
                centroid,
                starts_at_expressed_pos0,
            );
            return ClusterParentMatch::CentroidOnly {
                pct_id: compute_pairwise_indel_consistent_identity(eval_res, centroid).pct_id(),
            };
        };
        let seq_range = meta.seq_id_range();
        let mut scratch = Vec::new();
        if let Some(exact) = self.try_resolve_exact_member_anchor(
            spec,
            &seq_range,
            mature_subslice_of_full,
            &mut scratch,
        ) {
            return exact;
        }

        // Run Band-1 exact-length scan BEFORE pairwise centroid DP so exact WT members found in
        // Band 1 pay zero Smith-Waterman alignment overhead.
        let band1 = self.scan_exact_length_parent_band(spec, seq_range.clone(), &mut scratch);
        if let ExactLengthBandScan::ExactMatch { seq_id, accession } = band1 {
            return ClusterParentMatch::ExactMember {
                seq_id: Some(seq_id),
                accession,
                in_cluster: true,
            };
        }

        // Only evaluate the cluster centroid as a competing baseline when `filtered_seqs` admits
        // it (`INV-W3B-STARVATION-FREE-BAND1-4`); an excluded centroid must never preempt allowed
        // Band-1/Band-2 members or supply a `>= 90%` ΔE baseline.
        let centroid_pair = centroid_allowed.then(|| {
            let eval_centroid_res = Self::eval_mature_against_centroid(
                mature_residues,
                centroid,
                starts_at_expressed_pos0,
            );
            compute_pairwise_indel_consistent_identity(eval_centroid_res, centroid)
        });
        self.resolve_band1_or_band2_parent_match(
            spec,
            seq_range,
            centroid_pair,
            band1,
            &mut scratch,
        )
    }
}

/// Returns `true` iff `cand` (from 1-aa `P1'`-scar-trimmed probe) strictly improves over `base`
/// (from verbatim probe) under `INV-4`:
/// - `ExactMember` strictly beats any non-exact match.
/// - `HighIdentityMember` strictly beats `CentroidOnly`, and beats a verbatim `HighIdentityMember`
///   when it achieves a higher `pct_id` (or equal `pct_id` with fewer `uncovered_mature_residues`).
fn cluster_parent_match_strictly_better(
    cand: &ClusterParentMatch,
    base: &ClusterParentMatch,
) -> bool {
    match (cand, base) {
        (ClusterParentMatch::ExactMember { .. }, ClusterParentMatch::ExactMember { .. }) => false,
        (ClusterParentMatch::ExactMember { .. }, _)
        | (
            ClusterParentMatch::HighIdentityMember { .. },
            ClusterParentMatch::CentroidOnly { .. },
        ) => true,
        (
            ClusterParentMatch::HighIdentityMember {
                pct_id: c_pct,
                uncovered_mature_residues: c_uncov,
                ..
            },
            ClusterParentMatch::HighIdentityMember {
                pct_id: b_pct,
                uncovered_mature_residues: b_uncov,
                ..
            },
        ) => *c_pct > *b_pct + 0.05 || ((*c_pct - *b_pct).abs() <= 0.05 && *c_uncov < *b_uncov),
        _ => false,
    }
}
