//! Monomorphized [`DeltaOpVisitor`] implementations for the 6 sequence delta decode projections.

use super::{
    DeltaDecodeContext, DeltaOpVisitor, MemberFrameView, drive_rans_delta_visitor,
    resolve_decode_luts,
};
use crate::tables::FrozenStaticCdfTables;
use core::num::NonZeroU16;
use core::ops::ControlFlow;
use pvault_core::biophysics::AaComposition;
use pvault_core::blosum::{decode_sub_rank, decode_sub_rank_ascii_upper};
use pvault_core::packed::{
    accumulate_packed_5bit_into_aa_composition, append_unpacked_residues_5bit_into,
    unpack_5bit_residue_at,
};
use pvault_core::types::{
    AlignedCoreSpan, CentroidColSpan0, DeltaOp, EmittedRowSpan, EntropyBin, InsertJunction,
    QueryCol, QueryColSpan0, Residue, SequenceDelta, SubRank,
};

#[inline]
fn compute_emitted_row_span(
    n_prefix_len: u16,
    pre_window_residues: usize,
    emitted_residues: usize,
) -> EmittedRowSpan {
    if emitted_residues == 0 {
        return EmittedRowSpan::EMPTY;
    }
    let start = usize::from(n_prefix_len)
        .saturating_add(pre_window_residues)
        .saturating_add(1);
    EmittedRowSpan {
        member_start_1based: u16::try_from(start).unwrap_or(u16::MAX),
        emitted_non_gap_len: u16::try_from(emitted_residues).unwrap_or(u16::MAX),
    }
}

#[inline]
fn resolve_frame_aligned_span(
    frame: &MemberFrameView<'_>,
    observed_core_len: Option<usize>,
) -> AlignedCoreSpan {
    if frame.aligned_span.end_1based > 0 || frame.aligned_span.start_1based == 0 {
        return frame.aligned_span;
    }
    if let Some(core_len) = observed_core_len {
        if core_len == 0 {
            AlignedCoreSpan {
                start_1based: 0,
                end_1based: 0,
            }
        } else {
            let core_u16 = u16::try_from(core_len).unwrap_or(u16::MAX);
            AlignedCoreSpan {
                start_1based: frame.n_prefix_len.saturating_add(1),
                end_1based: frame.n_prefix_len.saturating_add(core_u16),
            }
        }
    } else {
        frame.aligned_span
    }
}

// ============================================================================
// Visitor 1: SequenceDelta AST Decoder (`VecDeltaVisitor`)
// ============================================================================

struct VecDeltaVisitor {
    start_pos: u16,
    ops: Vec<DeltaOp>,
    cur_ranks: Vec<SubRank>,
    cur_ins: Vec<Residue>,
}

impl VecDeltaVisitor {
    #[inline]
    fn checked_nonzero_len(run_len: usize) -> anyhow::Result<NonZeroU16> {
        let len_u16 = u16::try_from(run_len).map_err(|_| anyhow::anyhow!("run_len overflow"))?;
        NonZeroU16::new(len_u16)
            .ok_or_else(|| anyhow::anyhow!("Invalid zero run_len in delta record"))
    }
}

impl DeltaOpVisitor for VecDeltaVisitor {
    #[inline]
    fn on_header(
        &mut self,
        start_pos: usize,
        op_count: usize,
        _c_len: usize,
    ) -> anyhow::Result<ControlFlow<()>> {
        self.start_pos = u16::try_from(start_pos).unwrap_or(u16::MAX);
        if op_count == 0 {
            return Ok(ControlFlow::Break(()));
        }
        self.ops.reserve(op_count);
        Ok(ControlFlow::Continue(()))
    }

    #[inline]
    fn on_match(
        &mut self,
        _c_pos: usize,
        run_len: usize,
        _centroid: &[Residue],
    ) -> anyhow::Result<()> {
        let len = Self::checked_nonzero_len(run_len)?;
        self.ops.push(DeltaOp::Match { len });
        Ok(())
    }

    #[inline]
    fn on_sub_start(&mut self, _c_pos: usize, run_len: usize) -> anyhow::Result<()> {
        let _ = Self::checked_nonzero_len(run_len)?;
        self.cur_ranks = Vec::with_capacity(run_len);
        Ok(())
    }

    #[inline]
    fn resolve_sub_ref(&self, col: usize, centroid: &[Residue]) -> anyhow::Result<Residue> {
        centroid
            .get(col)
            .copied()
            .ok_or_else(super::sub_out_of_bounds_err)
    }

    #[inline]
    fn on_sub_step(&mut self, _col: usize, _ref_aa: Residue, rank: SubRank) -> anyhow::Result<()> {
        self.cur_ranks.push(rank);
        Ok(())
    }

    #[inline]
    fn on_sub_end(&mut self) {
        let ranks = core::mem::take(&mut self.cur_ranks);
        self.ops.push(DeltaOp::Substitute { ranks });
    }

    #[inline]
    fn on_ins_start(&mut self, _c_pos: usize, run_len: usize) -> anyhow::Result<()> {
        let _ = Self::checked_nonzero_len(run_len)?;
        self.cur_ins = Vec::with_capacity(run_len);
        Ok(())
    }

    #[inline]
    fn on_ins_step(&mut self, _c_pos: usize, ins_aa: Residue) -> anyhow::Result<()> {
        self.cur_ins.push(ins_aa);
        Ok(())
    }

    #[inline]
    fn on_ins_end(&mut self) {
        let residues = core::mem::take(&mut self.cur_ins);
        self.ops.push(DeltaOp::Insert { residues });
    }

    #[inline]
    fn on_del(&mut self, _c_pos: usize, run_len: usize, _c_len: usize) -> anyhow::Result<()> {
        let len = Self::checked_nonzero_len(run_len)?;
        self.ops.push(DeltaOp::Delete { len });
        Ok(())
    }
}

/// Decodes a `SequenceDelta` from a headerless rANS record in a single forward pass (`0 -> L-1`).
pub fn decode_delta_record(
    tables: &FrozenStaticCdfTables,
    centroid: &[Residue],
    col_entropy_bins: &[EntropyBin],
    pct_id_to_centroid: u8,
    record: &[u8],
) -> anyhow::Result<SequenceDelta> {
    let luts = resolve_decode_luts(tables);
    let ctx = DeltaDecodeContext::new(
        tables,
        &luts,
        centroid,
        col_entropy_bins,
        pct_id_to_centroid,
    );
    decode_delta_record_with_lut(&ctx, record)
}

/// Decodes a `SequenceDelta` from a `PVPACK11` member frame using precomputed $O(1)$ 12-bit LUTs.
pub fn decode_delta_record_with_lut(
    ctx: &DeltaDecodeContext<'_>,
    record: &[u8],
) -> anyhow::Result<SequenceDelta> {
    let frame = MemberFrameView::parse_unbounded(record)?;
    let mut visitor = VecDeltaVisitor {
        start_pos: 0,
        ops: Vec::new(),
        cur_ranks: Vec::new(),
        cur_ins: Vec::new(),
    };
    drive_rans_delta_visitor(ctx, frame.core_delta, &mut visitor)?;
    Ok(SequenceDelta {
        start_pos: visitor.start_pos,
        ops: visitor.ops,
    })
}

// ============================================================================
// Visitor 2: Streaming Unaligned Sequence Decoder (`SequenceVisitor`)
// ============================================================================

struct SequenceVisitor<'a> {
    out: &'a mut Vec<Residue>,
}

impl DeltaOpVisitor for SequenceVisitor<'_> {
    #[inline]
    fn on_header(
        &mut self,
        _start_pos: usize,
        op_count: usize,
        _c_len: usize,
    ) -> anyhow::Result<ControlFlow<()>> {
        if op_count == 0 {
            Ok(ControlFlow::Break(()))
        } else {
            Ok(ControlFlow::Continue(()))
        }
    }

    #[inline]
    fn on_match(
        &mut self,
        c_pos: usize,
        run_len: usize,
        centroid: &[Residue],
    ) -> anyhow::Result<()> {
        let slice = centroid
            .get(c_pos..c_pos + run_len)
            .ok_or_else(|| anyhow::anyhow!("Match out of bounds in streaming decode"))?;
        self.out.extend_from_slice(slice);
        Ok(())
    }

    #[inline]
    fn on_sub_step(&mut self, _col: usize, ref_aa: Residue, rank: SubRank) -> anyhow::Result<()> {
        self.out.push(decode_sub_rank(ref_aa, rank));
        Ok(())
    }

    #[inline]
    fn on_ins_step(&mut self, _c_pos: usize, ins_aa: Residue) -> anyhow::Result<()> {
        self.out.push(ins_aa);
        Ok(())
    }

    #[inline]
    fn on_del(&mut self, _c_pos: usize, _run_len: usize, _c_len: usize) -> anyhow::Result<()> {
        Ok(())
    }
}

#[inline]
fn decode_frame_to_sequence_with_lut_into(
    ctx: &DeltaDecodeContext<'_>,
    frame: MemberFrameView<'_>,
    out: &mut Vec<Residue>,
) -> anyhow::Result<()> {
    out.clear();
    if !append_unpacked_residues_5bit_into(
        frame.n_prefix_5bit,
        usize::from(frame.n_prefix_len),
        out,
    ) {
        anyhow::bail!("Invalid 5-bit residue in PVPACK11 n_prefix_5bit");
    }
    let mut visitor = SequenceVisitor { out };
    drive_rans_delta_visitor(ctx, frame.core_delta, &mut visitor)?;
    if !append_unpacked_residues_5bit_into(
        frame.c_suffix_5bit,
        usize::from(frame.c_suffix_len),
        out,
    ) {
        out.clear();
        anyhow::bail!("Invalid 5-bit residue in PVPACK11 c_suffix_5bit");
    }
    Ok(())
}

/// Zero-intermediate-allocation streaming sequence decoder: decodes a full-length member sequence
/// `[n_prefix | aligned_core | c_suffix]` from its `PVPACK11` frame into `out`.
pub fn decode_record_to_sequence_into(
    tables: &FrozenStaticCdfTables,
    centroid: &[Residue],
    col_entropy_bins: &[EntropyBin],
    pct_id_to_centroid: u8,
    record: &[u8],
    out: &mut Vec<Residue>,
) -> anyhow::Result<()> {
    let luts = resolve_decode_luts(tables);
    let ctx = DeltaDecodeContext::new(
        tables,
        &luts,
        centroid,
        col_entropy_bins,
        pct_id_to_centroid,
    );
    decode_record_to_sequence_with_lut_into(&ctx, record, out)
}

/// Zero-intermediate-allocation streaming sequence decoder using precomputed $O(1)$ 12-bit LUTs.
pub fn decode_record_to_sequence_with_lut_into(
    ctx: &DeltaDecodeContext<'_>,
    record: &[u8],
    out: &mut Vec<Residue>,
) -> anyhow::Result<()> {
    let frame = MemberFrameView::parse_unbounded(record)?;
    decode_frame_to_sequence_with_lut_into(ctx, frame, out)
}

/// Decodes a full-length member sequence into `out`, validating `out.len() == expected_seq_len`
/// and returning its $O(1)$ [`AlignedCoreSpan`] in a single forward pass.
pub fn decode_record_to_sequence_and_span_with_lut_into(
    ctx: &DeltaDecodeContext<'_>,
    record: &[u8],
    expected_seq_len: u16,
    out: &mut Vec<Residue>,
) -> anyhow::Result<AlignedCoreSpan> {
    let frame = MemberFrameView::parse(record, expected_seq_len)?;
    decode_frame_to_sequence_with_lut_into(ctx, frame, out)?;
    if out.len() != usize::from(expected_seq_len) {
        anyhow::bail!(
            "Decoded member length {} != expected_seq_len {}",
            out.len(),
            expected_seq_len
        );
    }
    Ok(frame.aligned_span)
}

/// Outcome of a single-pass centroid-span-aware member sequence decode (`B4`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum MemberMotifDecodeOutcome {
    /// The centroid match interval `[c_start, c_end_exclusive)` was preserved verbatim across
    /// `OP_MATCH` operations (zero interior insertions, substitutions, or deletions), allowing
    /// the rANS decode loop to terminate early without materializing `c_suffix_5bit` or trailing ops.
    PreservedCentroidMatch,
    /// The centroid match interval was mutated (or not covered), so `out` has been populated
    /// with the complete full-length member sequence `[n_prefix | core | c_suffix]` in one pass.
    DecodedFullSequence,
}

struct SpanPreservingSequenceVisitor<'a> {
    out: &'a mut Vec<Residue>,
    c_start: usize,
    c_end_exclusive: usize,
    span_intact: bool,
    preserved_early_exit: bool,
}

impl DeltaOpVisitor for SpanPreservingSequenceVisitor<'_> {
    #[inline]
    fn on_header(
        &mut self,
        start_pos: usize,
        op_count: usize,
        _c_len: usize,
    ) -> anyhow::Result<ControlFlow<()>> {
        if start_pos > self.c_start || self.c_start >= self.c_end_exclusive {
            self.span_intact = false;
        }
        if op_count == 0 {
            Ok(ControlFlow::Break(()))
        } else {
            Ok(ControlFlow::Continue(()))
        }
    }

    #[inline]
    fn should_continue(&mut self, _c_pos: usize) -> ControlFlow<()> {
        if self.preserved_early_exit {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    }

    #[inline]
    fn on_match(
        &mut self,
        c_pos: usize,
        run_len: usize,
        centroid: &[Residue],
    ) -> anyhow::Result<()> {
        let slice = centroid
            .get(c_pos..c_pos + run_len)
            .ok_or_else(|| anyhow::anyhow!("Match out of bounds in streaming decode"))?;
        if self.span_intact && c_pos + run_len >= self.c_end_exclusive {
            self.preserved_early_exit = true;
            return Ok(());
        }
        self.out.extend_from_slice(slice);
        Ok(())
    }

    #[inline]
    fn on_sub_start(&mut self, c_pos: usize, run_len: usize) -> anyhow::Result<()> {
        if self.span_intact && c_pos < self.c_end_exclusive && c_pos + run_len > self.c_start {
            self.span_intact = false;
        }
        Ok(())
    }

    #[inline]
    fn on_sub_step(&mut self, _col: usize, ref_aa: Residue, rank: SubRank) -> anyhow::Result<()> {
        self.out.push(decode_sub_rank(ref_aa, rank));
        Ok(())
    }

    #[inline]
    fn on_ins_start(&mut self, c_pos: usize, _run_len: usize) -> anyhow::Result<()> {
        if self.span_intact && c_pos > self.c_start && c_pos < self.c_end_exclusive {
            self.span_intact = false;
        }
        Ok(())
    }

    #[inline]
    fn on_ins_step(&mut self, _c_pos: usize, ins_aa: Residue) -> anyhow::Result<()> {
        self.out.push(ins_aa);
        Ok(())
    }

    #[inline]
    fn on_del(&mut self, c_pos: usize, run_len: usize, _c_len: usize) -> anyhow::Result<()> {
        if self.span_intact && c_pos < self.c_end_exclusive && c_pos + run_len > self.c_start {
            self.span_intact = false;
        }
        Ok(())
    }
}

/// Single-pass member sequence decoder that monitors whether a known positive unanchored centroid
/// match interval `centroid_match_span_0based = (c_start, c_end_exclusive)` is preserved verbatim:
/// - If `[c_start, c_end_exclusive)` is covered purely by `OP_MATCH` operations with zero interior
///   insertions (`c_pos in (c_start, c_end_exclusive)`), substitutions, or deletions, returns
///   [`MemberMotifDecodeOutcome::PreservedCentroidMatch`] immediately once `c_pos + run_len >= c_end_exclusive`
///   without unpacking `c_suffix_5bit`.
/// - Otherwise continues populating `out` (`[n_prefix | core | c_suffix]`) seamlessly in the same
///   forward pass and returns [`MemberMotifDecodeOutcome::DecodedFullSequence`].
pub fn decode_record_to_sequence_or_preserve_span_with_lut_into(
    ctx: &DeltaDecodeContext<'_>,
    record: &[u8],
    centroid_match_span_0based: (usize, usize),
    out: &mut Vec<Residue>,
) -> anyhow::Result<MemberMotifDecodeOutcome> {
    let frame = MemberFrameView::parse_unbounded(record)?;
    out.clear();
    if !append_unpacked_residues_5bit_into(
        frame.n_prefix_5bit,
        usize::from(frame.n_prefix_len),
        out,
    ) {
        anyhow::bail!("Invalid 5-bit residue in PVPACK11 n_prefix_5bit");
    }
    let (c_start, c_end_exclusive) = centroid_match_span_0based;
    let preserved = {
        let mut visitor = SpanPreservingSequenceVisitor {
            out,
            c_start,
            c_end_exclusive,
            span_intact: c_start < c_end_exclusive,
            preserved_early_exit: false,
        };
        drive_rans_delta_visitor(ctx, frame.core_delta, &mut visitor)?;
        visitor.preserved_early_exit
    };
    if preserved {
        Ok(MemberMotifDecodeOutcome::PreservedCentroidMatch)
    } else {
        if !append_unpacked_residues_5bit_into(
            frame.c_suffix_5bit,
            usize::from(frame.c_suffix_len),
            out,
        ) {
            out.clear();
            anyhow::bail!("Invalid 5-bit residue in PVPACK11 c_suffix_5bit");
        }
        Ok(MemberMotifDecodeOutcome::DecodedFullSequence)
    }
}

// ============================================================================
// Visitor 3: Streaming Full `.a3m` Transcoder (`A3mVisitor`)
// ============================================================================

struct A3mVisitor<'a> {
    emitted_residues: usize,
    out: &'a mut Vec<u8>,
}

impl DeltaOpVisitor for A3mVisitor<'_> {
    #[inline]
    fn on_header(
        &mut self,
        start_pos: usize,
        op_count: usize,
        c_len: usize,
    ) -> anyhow::Result<ControlFlow<()>> {
        if start_pos > c_len {
            anyhow::bail!("start_pos exceeds centroid len");
        }
        if start_pos > 0 {
            self.out.resize(self.out.len() + start_pos, b'-');
        }
        if op_count == 0 {
            Ok(ControlFlow::Break(()))
        } else {
            Ok(ControlFlow::Continue(()))
        }
    }

    #[inline]
    fn on_match(
        &mut self,
        c_pos: usize,
        run_len: usize,
        centroid: &[Residue],
    ) -> anyhow::Result<()> {
        let slice = centroid
            .get(c_pos..c_pos + run_len)
            .ok_or_else(|| anyhow::anyhow!("Match out of bounds"))?;
        pvault_core::simd::extend_residues_ascii_upper(self.out, slice);
        self.emitted_residues += run_len;
        Ok(())
    }

    #[inline]
    fn on_sub_step(&mut self, _col: usize, ref_aa: Residue, rank: SubRank) -> anyhow::Result<()> {
        self.out.push(decode_sub_rank_ascii_upper(ref_aa, rank));
        self.emitted_residues += 1;
        Ok(())
    }

    #[inline]
    fn on_ins_step(&mut self, _c_pos: usize, ins_aa: Residue) -> anyhow::Result<()> {
        self.out.push(ins_aa.to_ascii_lower());
        self.emitted_residues += 1;
        Ok(())
    }

    #[inline]
    fn on_del(&mut self, _c_pos: usize, run_len: usize, _c_len: usize) -> anyhow::Result<()> {
        self.out.resize(self.out.len() + run_len, b'-');
        Ok(())
    }

    #[inline]
    fn on_finish(&mut self, final_c_pos: usize, c_len: usize) -> anyhow::Result<()> {
        if final_c_pos < c_len {
            self.out
                .resize(self.out.len() + (c_len - final_c_pos), b'-');
        }
        Ok(())
    }
}

/// Decodes a pre-parsed [`MemberFrameView`] into a core-aligned `.a3m` row, returning
/// `(AlignedCoreSpan, EmittedRowSpan)` in the same single pass with `0` extra reads.
pub fn decode_frame_to_a3m_with_lut_into(
    ctx: &DeltaDecodeContext<'_>,
    frame: MemberFrameView<'_>,
    out: &mut Vec<u8>,
) -> anyhow::Result<(AlignedCoreSpan, EmittedRowSpan)> {
    let mut visitor = A3mVisitor {
        emitted_residues: 0,
        out,
    };
    drive_rans_delta_visitor(ctx, frame.core_delta, &mut visitor)?;
    let aligned_span = resolve_frame_aligned_span(&frame, Some(visitor.emitted_residues));
    let row_span = compute_emitted_row_span(frame.n_prefix_len, 0, visitor.emitted_residues);
    Ok((aligned_span, row_span))
}

/// Zero-intermediate-allocation streaming `.a3m` transcoder: decodes a core-aligned member `.a3m`
/// row directly from its `PVPACK11` frame `record` into `out` and returns `(AlignedCoreSpan, EmittedRowSpan)`.
pub fn decode_record_to_a3m_into(
    tables: &FrozenStaticCdfTables,
    centroid: &[Residue],
    col_entropy_bins: &[EntropyBin],
    pct_id_to_centroid: u8,
    record: &[u8],
    expected_seq_len: u16,
    out: &mut Vec<u8>,
) -> anyhow::Result<(AlignedCoreSpan, EmittedRowSpan)> {
    let luts = resolve_decode_luts(tables);
    let ctx = DeltaDecodeContext::new(
        tables,
        &luts,
        centroid,
        col_entropy_bins,
        pct_id_to_centroid,
    );
    decode_record_to_a3m_with_lut_into(&ctx, record, expected_seq_len, out)
}

/// Zero-intermediate-allocation streaming `.a3m` transcoder using precomputed $O(1)$ 12-bit LUTs.
pub fn decode_record_to_a3m_with_lut_into(
    ctx: &DeltaDecodeContext<'_>,
    record: &[u8],
    expected_seq_len: u16,
    out: &mut Vec<u8>,
) -> anyhow::Result<(AlignedCoreSpan, EmittedRowSpan)> {
    let frame = MemberFrameView::parse(record, expected_seq_len)?;
    let (aligned_span, row_span) = decode_frame_to_a3m_with_lut_into(ctx, frame, out)?;
    let total = u32::from(frame.n_prefix_len)
        + u32::from(row_span.emitted_non_gap_len)
        + u32::from(frame.c_suffix_len);
    if total != u32::from(expected_seq_len) {
        anyhow::bail!(
            "Decoded A3M member length ({} + {} + {} = {}) != expected_seq_len {}",
            frame.n_prefix_len,
            row_span.emitted_non_gap_len,
            frame.c_suffix_len,
            total,
            expected_seq_len
        );
    }
    Ok((aligned_span, row_span))
}

// ============================================================================
// Visitor 4: Differential Column-Frequency Accumulator (`ColumnCountVisitor`)
// ============================================================================

struct ColumnCountVisitor<'a> {
    centroid_match_diff: &'a mut [i32],
    sub_counts: &'a mut [[u32; Residue::COUNT]],
}

impl DeltaOpVisitor for ColumnCountVisitor<'_> {
    #[inline]
    fn on_header(
        &mut self,
        start_pos: usize,
        op_count: usize,
        c_len: usize,
    ) -> anyhow::Result<ControlFlow<()>> {
        if self.centroid_match_diff.len() <= c_len || self.sub_counts.len() < c_len {
            anyhow::bail!("Accumulator buffers smaller than centroid length {c_len}");
        }
        if start_pos > c_len {
            anyhow::bail!("start_pos {start_pos} exceeds centroid len {c_len}");
        }
        if op_count == 0 {
            Ok(ControlFlow::Break(()))
        } else {
            Ok(ControlFlow::Continue(()))
        }
    }

    #[inline]
    fn on_match(
        &mut self,
        c_pos: usize,
        run_len: usize,
        centroid: &[Residue],
    ) -> anyhow::Result<()> {
        let end = c_pos + run_len;
        if end > centroid.len() {
            anyhow::bail!("Match out of bounds in column count accumulator");
        }
        self.centroid_match_diff[c_pos] += 1;
        self.centroid_match_diff[end] -= 1;
        Ok(())
    }

    #[inline]
    fn on_sub_step(&mut self, col: usize, ref_aa: Residue, rank: SubRank) -> anyhow::Result<()> {
        let mut_aa = decode_sub_rank(ref_aa, rank);
        self.sub_counts[col][mut_aa.as_usize()] += 1;
        Ok(())
    }

    #[inline]
    fn on_ins_step(&mut self, _c_pos: usize, _ins_aa: Residue) -> anyhow::Result<()> {
        Ok(())
    }

    #[inline]
    fn on_del(&mut self, c_pos: usize, run_len: usize, c_len: usize) -> anyhow::Result<()> {
        if c_pos + run_len > c_len {
            anyhow::bail!("Delete out of bounds in column count accumulator");
        }
        Ok(())
    }
}

/// Zero-allocation differential column-frequency accumulator for The Construct & Homolog Workbench.
pub fn accumulate_record_column_counts(
    tables: &FrozenStaticCdfTables,
    centroid: &[Residue],
    col_entropy_bins: &[EntropyBin],
    pct_id_to_centroid: u8,
    record: &[u8],
    centroid_match_diff: &mut [i32],
    sub_counts: &mut [[u32; Residue::COUNT]],
) -> anyhow::Result<()> {
    let luts = resolve_decode_luts(tables);
    let ctx = DeltaDecodeContext::new(
        tables,
        &luts,
        centroid,
        col_entropy_bins,
        pct_id_to_centroid,
    );
    accumulate_record_column_counts_with_lut(&ctx, record, centroid_match_diff, sub_counts)
}

/// Zero-allocation differential column-frequency accumulator using precomputed $O(1)$ 12-bit LUTs.
pub fn accumulate_record_column_counts_with_lut(
    ctx: &DeltaDecodeContext<'_>,
    record: &[u8],
    centroid_match_diff: &mut [i32],
    sub_counts: &mut [[u32; Residue::COUNT]],
) -> anyhow::Result<()> {
    let frame = MemberFrameView::parse_unbounded(record)?;
    let mut visitor = ColumnCountVisitor {
        centroid_match_diff,
        sub_counts,
    };
    drive_rans_delta_visitor(ctx, frame.core_delta, &mut visitor)
}

// ============================================================================
// Visitor 5: Column-Sliced Streaming `.a3m` Transcoder (`SlicedA3mVisitor`)
// ============================================================================

struct SlicedA3mVisitor<'a> {
    win: core::ops::Range<usize>,
    start_pos: usize,
    final_c_pos: usize,
    pre_window_dels: usize,
    pre_window_ins: usize,
    emitted_gaps: usize,
    out: &'a mut Vec<u8>,
}

impl DeltaOpVisitor for SlicedA3mVisitor<'_> {
    #[inline]
    fn on_header(
        &mut self,
        start_pos: usize,
        op_count: usize,
        c_len: usize,
    ) -> anyhow::Result<ControlFlow<()>> {
        if start_pos > c_len {
            anyhow::bail!("start_pos exceeds centroid len");
        }
        self.start_pos = start_pos;
        if start_pos > self.win.start {
            let gaps = start_pos.min(self.win.end) - self.win.start;
            self.emitted_gaps += gaps;
            self.out.resize(self.out.len() + gaps, b'-');
        }
        if op_count == 0 || start_pos > self.win.end {
            Ok(ControlFlow::Break(()))
        } else {
            Ok(ControlFlow::Continue(()))
        }
    }

    #[inline]
    fn should_continue(&mut self, c_pos: usize) -> ControlFlow<()> {
        if c_pos > self.win.end {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    }

    #[inline]
    fn on_match(
        &mut self,
        c_pos: usize,
        run_len: usize,
        centroid: &[Residue],
    ) -> anyhow::Result<()> {
        let end = c_pos + run_len;
        if end > centroid.len() {
            anyhow::bail!("Match out of bounds");
        }
        let ov_start = c_pos.max(self.win.start);
        let ov_end = end.min(self.win.end);
        if ov_start < ov_end {
            pvault_core::simd::extend_residues_ascii_upper(self.out, &centroid[ov_start..ov_end]);
        }
        Ok(())
    }

    #[inline]
    fn on_sub_step(&mut self, col: usize, ref_aa: Residue, rank: SubRank) -> anyhow::Result<()> {
        if col >= self.win.start && col < self.win.end {
            self.out.push(decode_sub_rank_ascii_upper(ref_aa, rank));
        }
        Ok(())
    }

    #[inline]
    fn on_ins_start(&mut self, c_pos: usize, run_len: usize) -> anyhow::Result<()> {
        if !((c_pos == 0 && self.win.start == 0) || c_pos > self.win.start) {
            self.pre_window_ins += run_len;
        }
        Ok(())
    }

    #[inline]
    fn on_ins_step(&mut self, c_pos: usize, ins_aa: Residue) -> anyhow::Result<()> {
        if (c_pos == 0 && self.win.start == 0) || (c_pos > self.win.start && c_pos <= self.win.end)
        {
            self.out.push(ins_aa.to_ascii_lower());
        }
        Ok(())
    }

    #[inline]
    fn on_del(&mut self, c_pos: usize, run_len: usize, _c_len: usize) -> anyhow::Result<()> {
        let end = c_pos + run_len;
        let pre_end = end.min(self.win.start);
        if c_pos < pre_end {
            self.pre_window_dels += pre_end - c_pos;
        }
        let ov_start = c_pos.max(self.win.start);
        let ov_end = end.min(self.win.end);
        if ov_start < ov_end {
            let gaps = ov_end - ov_start;
            self.emitted_gaps += gaps;
            self.out.resize(self.out.len() + gaps, b'-');
        }
        Ok(())
    }

    #[inline]
    fn on_finish(&mut self, final_c_pos: usize, _c_len: usize) -> anyhow::Result<()> {
        self.final_c_pos = final_c_pos;
        if final_c_pos < self.win.end {
            let gap_start = final_c_pos.max(self.win.start);
            let gaps = self.win.end - gap_start;
            self.emitted_gaps += gaps;
            self.out.resize(self.out.len() + gaps, b'-');
        }
        Ok(())
    }
}

/// Column-sliced streaming `.a3m` decoder on a pre-parsed [`MemberFrameView`].
pub fn decode_frame_to_a3m_sliced_with_lut_into(
    ctx: &DeltaDecodeContext<'_>,
    frame: MemberFrameView<'_>,
    window: CentroidColSpan0,
    out: &mut Vec<u8>,
) -> anyhow::Result<(AlignedCoreSpan, EmittedRowSpan)> {
    let c_len = ctx.centroid.len();
    let win = window.clamp_to_len(c_len);
    if win.start == 0 && win.end >= c_len {
        return decode_frame_to_a3m_with_lut_into(ctx, frame, out);
    }
    if win.is_empty() {
        return Ok((frame.aligned_span, EmittedRowSpan::EMPTY));
    }
    let win_start = win.start;
    let out_start_len = out.len();
    let mut visitor = SlicedA3mVisitor {
        win,
        start_pos: 0,
        final_c_pos: 0,
        pre_window_dels: 0,
        pre_window_ins: 0,
        emitted_gaps: 0,
        out,
    };
    drive_rans_delta_visitor(ctx, frame.core_delta, &mut visitor)?;
    let emitted_residues = (visitor.out.len() - out_start_len) - visitor.emitted_gaps;
    let pre_window_cols = visitor
        .final_c_pos
        .min(win_start)
        .saturating_sub(visitor.start_pos);
    let pre_window_residues = (pre_window_cols - visitor.pre_window_dels) + visitor.pre_window_ins;
    let row_span =
        compute_emitted_row_span(frame.n_prefix_len, pre_window_residues, emitted_residues);
    Ok((frame.aligned_span, row_span))
}

/// Column-sliced streaming `.a3m` decoder (`window: CentroidColSpan0` on `[0..centroid.len())`).
pub fn decode_record_to_a3m_sliced_into(
    tables: &FrozenStaticCdfTables,
    centroid: &[Residue],
    col_entropy_bins: &[EntropyBin],
    pct_id_to_centroid: u8,
    frame: MemberFrameView<'_>,
    window: CentroidColSpan0,
    out: &mut Vec<u8>,
) -> anyhow::Result<(AlignedCoreSpan, EmittedRowSpan)> {
    let luts = resolve_decode_luts(tables);
    let ctx = DeltaDecodeContext::new(
        tables,
        &luts,
        centroid,
        col_entropy_bins,
        pct_id_to_centroid,
    );
    decode_frame_to_a3m_sliced_with_lut_into(&ctx, frame, window, out)
}

/// Column-sliced streaming `.a3m` decoder using precomputed $O(1)$ 12-bit LUTs.
pub fn decode_record_to_a3m_sliced_with_lut_into(
    ctx: &DeltaDecodeContext<'_>,
    record: &[u8],
    expected_seq_len: u16,
    window: CentroidColSpan0,
    out: &mut Vec<u8>,
) -> anyhow::Result<(AlignedCoreSpan, EmittedRowSpan)> {
    let frame = MemberFrameView::parse(record, expected_seq_len)?;
    decode_frame_to_a3m_sliced_with_lut_into(ctx, frame, window, out)
}

// ============================================================================
// Visitor 6: Centroid-Column Projection Decoder (`CentroidColVisitor`)
// ============================================================================

/// Sentinel byte representing a deletion/gap (`'-'`) on the centroid coordinate axis (`0..L_C`).
pub const CENTROID_GAP_BYTE: u8 = 0xFF;

struct CentroidColVisitor<'a> {
    out_cols: &'a mut [u8],
    horizon: usize,
}

impl DeltaOpVisitor for CentroidColVisitor<'_> {
    #[inline]
    fn on_header(
        &mut self,
        start_pos: usize,
        op_count: usize,
        c_len: usize,
    ) -> anyhow::Result<ControlFlow<()>> {
        if start_pos > c_len {
            anyhow::bail!("start_pos {start_pos} exceeds centroid len {c_len}");
        }
        let gap_end = start_pos.min(self.horizon);
        self.out_cols[..gap_end].fill(CENTROID_GAP_BYTE);
        if op_count == 0 || start_pos >= self.horizon {
            Ok(ControlFlow::Break(()))
        } else {
            Ok(ControlFlow::Continue(()))
        }
    }

    #[inline]
    fn should_continue(&mut self, c_pos: usize) -> ControlFlow<()> {
        if c_pos >= self.horizon {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    }

    #[inline]
    fn on_match(
        &mut self,
        c_pos: usize,
        run_len: usize,
        centroid: &[Residue],
    ) -> anyhow::Result<()> {
        let end = c_pos + run_len;
        let slice = centroid
            .get(c_pos..end)
            .ok_or_else(|| anyhow::anyhow!("Match out of bounds"))?;
        let copy_end = end.min(self.horizon);
        if c_pos < copy_end {
            let copy_len = copy_end - c_pos;
            self.out_cols[c_pos..copy_end]
                .copy_from_slice(pvault_core::simd::residue_slice_as_u8(&slice[..copy_len]));
        }
        Ok(())
    }

    #[inline]
    fn on_sub_step(&mut self, col: usize, ref_aa: Residue, rank: SubRank) -> anyhow::Result<()> {
        if col < self.horizon {
            self.out_cols[col] = decode_sub_rank(ref_aa, rank).as_u8();
        }
        Ok(())
    }

    #[inline]
    fn on_ins_step(&mut self, _c_pos: usize, _ins_aa: Residue) -> anyhow::Result<()> {
        Ok(())
    }

    #[inline]
    fn on_del(&mut self, c_pos: usize, run_len: usize, c_len: usize) -> anyhow::Result<()> {
        let end = c_pos + run_len;
        if end > c_len {
            anyhow::bail!("Delete out of bounds");
        }
        let fill_end = end.min(self.horizon);
        if c_pos < fill_end {
            self.out_cols[c_pos..fill_end].fill(CENTROID_GAP_BYTE);
        }
        Ok(())
    }

    #[inline]
    fn on_finish(&mut self, final_c_pos: usize, _c_len: usize) -> anyhow::Result<()> {
        if final_c_pos < self.horizon {
            self.out_cols[final_c_pos..self.horizon].fill(CENTROID_GAP_BYTE);
        }
        Ok(())
    }
}

/// Horizon-bounded streaming centroid-column projection decoder (`[0..=max_col_inclusive]`).
///
/// Terminates rANS symbol decoding as soon as the centroid cursor reaches
/// `horizon = (max_col_inclusive + 1).min(ctx.centroid.len())`.
pub fn decode_record_to_centroid_columns_prefix_with_lut_into(
    ctx: &DeltaDecodeContext<'_>,
    record: &[u8],
    out_cols: &mut [u8],
    max_col_inclusive: usize,
) -> anyhow::Result<()> {
    let frame = MemberFrameView::parse_unbounded(record)?;
    let c_len = ctx.centroid.len();
    let horizon = if c_len == 0 {
        0
    } else {
        max_col_inclusive.saturating_add(1).min(c_len)
    };
    if out_cols.len() < horizon {
        anyhow::bail!(
            "out_cols buffer length {} < required horizon {horizon}",
            out_cols.len()
        );
    }
    let mut visitor = CentroidColVisitor {
        out_cols: &mut out_cols[..horizon],
        horizon,
    };
    drive_rans_delta_visitor(ctx, frame.core_delta, &mut visitor)
}

/// Zero-allocation streaming centroid-column projection decoder.
pub fn decode_record_to_centroid_columns_with_lut_into(
    ctx: &DeltaDecodeContext<'_>,
    record: &[u8],
    out_cols: &mut [u8],
) -> anyhow::Result<()> {
    let c_len = ctx.centroid.len();
    if out_cols.len() < c_len {
        anyhow::bail!(
            "out_cols buffer length {} < centroid length {c_len}",
            out_cols.len()
        );
    }
    decode_record_to_centroid_columns_prefix_with_lut_into(
        ctx,
        record,
        out_cols,
        c_len.saturating_sub(1),
    )
}

// ============================================================================
// Visitor 7: Stack-Only 1D Biophysical Composition Decoder (`AaCompositionVisitor`)
// ============================================================================

struct AaCompositionVisitor<'a> {
    centroid: &'a [Residue],
    comp: AaComposition,
    first_core: Option<Residue>,
    last_core: Option<Residue>,
}

impl DeltaOpVisitor for AaCompositionVisitor<'_> {
    #[inline]
    fn on_header(
        &mut self,
        start_pos: usize,
        op_count: usize,
        c_len: usize,
    ) -> anyhow::Result<ControlFlow<()>> {
        let leading = self
            .centroid
            .get(..start_pos)
            .ok_or_else(|| anyhow::anyhow!("start_pos {start_pos} exceeds centroid len {c_len}"))?;
        self.comp.remove_slice(leading);
        if op_count == 0 {
            Ok(ControlFlow::Break(()))
        } else {
            Ok(ControlFlow::Continue(()))
        }
    }

    #[inline]
    fn on_match(
        &mut self,
        c_pos: usize,
        run_len: usize,
        centroid: &[Residue],
    ) -> anyhow::Result<()> {
        let end = c_pos.saturating_add(run_len);
        if end > centroid.len() {
            anyhow::bail!("Match out of bounds in AaCompositionVisitor");
        }
        if run_len > 0 {
            if self.first_core.is_none() {
                self.first_core = Some(centroid[c_pos]);
            }
            self.last_core = Some(centroid[end - 1]);
        }
        Ok(())
    }

    #[inline]
    fn on_sub_step(&mut self, _col: usize, ref_aa: Residue, rank: SubRank) -> anyhow::Result<()> {
        let sub_aa = decode_sub_rank(ref_aa, rank);
        self.comp.apply_substitution(ref_aa, sub_aa);
        if self.first_core.is_none() {
            self.first_core = Some(sub_aa);
        }
        self.last_core = Some(sub_aa);
        Ok(())
    }

    #[inline]
    fn on_ins_step(&mut self, _c_pos: usize, ins_aa: Residue) -> anyhow::Result<()> {
        self.comp.add_residue(ins_aa);
        if self.first_core.is_none() {
            self.first_core = Some(ins_aa);
        }
        self.last_core = Some(ins_aa);
        Ok(())
    }

    #[inline]
    fn on_del(&mut self, c_pos: usize, run_len: usize, _c_len: usize) -> anyhow::Result<()> {
        let deleted = self
            .centroid
            .get(c_pos..c_pos.saturating_add(run_len))
            .ok_or_else(|| anyhow::anyhow!("Delete out of bounds in AaCompositionVisitor"))?;
        self.comp.remove_slice(deleted);
        Ok(())
    }

    #[inline]
    fn on_finish(&mut self, final_c_pos: usize, c_len: usize) -> anyhow::Result<()> {
        if final_c_pos < c_len {
            let trailing = self
                .centroid
                .get(final_c_pos..c_len)
                .ok_or_else(|| anyhow::anyhow!("Trailing slice out of bounds"))?;
            self.comp.remove_slice(trailing);
        }
        Ok(())
    }
}

/// Reconstructs a full-length member's 1D [`AaComposition`] in a single forward pass without
/// allocating a sequence buffer, accumulating 5-bit N/C overhangs alongside differential core ops.
pub fn decode_record_to_aa_composition(
    tables: &FrozenStaticCdfTables,
    centroid: &[Residue],
    centroid_comp: AaComposition,
    col_entropy_bins: &[EntropyBin],
    pct_id_to_centroid: u8,
    record: &[u8],
) -> anyhow::Result<AaComposition> {
    let luts = resolve_decode_luts(tables);
    let ctx = DeltaDecodeContext::new(
        tables,
        &luts,
        centroid,
        col_entropy_bins,
        pct_id_to_centroid,
    );
    decode_record_to_aa_composition_with_lut(&ctx, centroid_comp, record)
}

/// Reconstructs a full-length member's 1D [`AaComposition`] using precomputed $O(1)$ 12-bit rANS LUTs,
/// tracking exact first/last emitted terminal residues across `[n_prefix ++ core_delta ++ c_suffix]`
/// for 100% `BjellqvistPi-v2` parity with full-sequence decoding.
pub fn decode_record_to_aa_composition_with_lut(
    ctx: &DeltaDecodeContext<'_>,
    centroid_comp: AaComposition,
    record: &[u8],
) -> anyhow::Result<AaComposition> {
    let frame = MemberFrameView::parse_unbounded(record)?;
    let mut comp = centroid_comp;
    let n_prefix_len = usize::from(frame.n_prefix_len);
    let c_suffix_len = usize::from(frame.c_suffix_len);
    if !accumulate_packed_5bit_into_aa_composition(frame.n_prefix_5bit, n_prefix_len, &mut comp) {
        anyhow::bail!("Invalid 5-bit residue in PVPACK11 n_prefix_5bit");
    }
    if !accumulate_packed_5bit_into_aa_composition(frame.c_suffix_5bit, c_suffix_len, &mut comp) {
        anyhow::bail!("Invalid 5-bit residue in PVPACK11 c_suffix_5bit");
    }
    let (n_prefix_first, n_prefix_last) = if n_prefix_len > 0 {
        (
            unpack_5bit_residue_at(frame.n_prefix_5bit, 0),
            unpack_5bit_residue_at(frame.n_prefix_5bit, n_prefix_len - 1),
        )
    } else {
        (None, None)
    };
    let (c_suffix_first, c_suffix_last) = if c_suffix_len > 0 {
        (
            unpack_5bit_residue_at(frame.c_suffix_5bit, 0),
            unpack_5bit_residue_at(frame.c_suffix_5bit, c_suffix_len - 1),
        )
    } else {
        (None, None)
    };
    let mut visitor = AaCompositionVisitor {
        centroid: ctx.centroid,
        comp,
        first_core: None,
        last_core: None,
    };
    drive_rans_delta_visitor(ctx, frame.core_delta, &mut visitor)?;
    let final_n_term = n_prefix_first.or(visitor.first_core).or(c_suffix_first);
    let final_c_term = c_suffix_last.or(visitor.last_core).or(n_prefix_last);
    visitor.comp.set_termini(final_n_term, final_c_term);
    Ok(visitor.comp)
}

// ============================================================================
// Visitor 8: Single-Pass Fused Transitive Query `.a3m` Projector (`TransitiveA3mDecodeVisitor`)
// ============================================================================

#[derive(Copy, Clone, Debug)]
enum QcRunKind {
    MatchOrSub { rem: usize },
    Insert { rem: usize },
}

struct TransitiveA3mDecodeVisitor<'a> {
    query_len: usize,
    c_len: usize,
    q_start: usize,
    q_pos: usize,
    win_start: usize,
    win_end: usize,
    qc_ops: &'a [DeltaOp],
    qc_op_idx: usize,
    qc_sub_idx: usize,
    pre_window_residues: usize,
    emitted_residues: usize,
    out: &'a mut Vec<u8>,
}

impl TransitiveA3mDecodeVisitor<'_> {
    #[inline]
    fn emit_query_gaps(&mut self, len: usize) -> anyhow::Result<()> {
        let q_end = self.q_pos + len;
        if q_end > self.query_len {
            anyhow::bail!(
                "q_to_c Delete exceeds query length {} at {}",
                self.query_len,
                self.q_pos
            );
        }
        let s = self.q_pos.max(self.win_start);
        let e = q_end.min(self.win_end);
        self.q_pos = q_end;
        if s < e {
            self.out.resize(self.out.len() + (e - s), b'-');
        }
        Ok(())
    }

    #[inline]
    fn drain_qc_deletes(&mut self) -> anyhow::Result<()> {
        while let Some(DeltaOp::Delete { len }) = self.qc_ops.get(self.qc_op_idx) {
            let del_len = (len.get() as usize) - self.qc_sub_idx;
            self.qc_op_idx += 1;
            self.qc_sub_idx = 0;
            self.emit_query_gaps(del_len)?;
        }
        Ok(())
    }

    #[inline]
    fn peek_qc_centroid_run(&self, c_pos: usize, c_len: usize) -> anyhow::Result<QcRunKind> {
        match self.qc_ops.get(self.qc_op_idx) {
            Some(DeltaOp::Match { len }) => Ok(QcRunKind::MatchOrSub {
                rem: (len.get() as usize) - self.qc_sub_idx,
            }),
            Some(DeltaOp::Substitute { ranks }) => Ok(QcRunKind::MatchOrSub {
                rem: ranks.len() - self.qc_sub_idx,
            }),
            Some(DeltaOp::Insert { residues }) => Ok(QcRunKind::Insert {
                rem: residues.len() - self.qc_sub_idx,
            }),
            Some(DeltaOp::Delete { .. }) => unreachable!("handled by drain_qc_deletes"),
            None => anyhow::bail!("q_to_c ended after {c_pos} centroid residues, expected {c_len}"),
        }
    }

    #[inline]
    fn advance_qc_by(&mut self, step: usize) {
        if let Some(op) = self.qc_ops.get(self.qc_op_idx) {
            let len = match op {
                DeltaOp::Match { len } | DeltaOp::Delete { len } => len.get() as usize,
                DeltaOp::Substitute { ranks } => ranks.len(),
                DeltaOp::Insert { residues } => residues.len(),
            };
            self.qc_sub_idx += step;
            if self.qc_sub_idx >= len {
                self.qc_op_idx += 1;
                self.qc_sub_idx = 0;
            }
        }
    }

    #[inline]
    fn advance_query_pos(&mut self, step: usize) -> anyhow::Result<()> {
        let q_end = self.q_pos + step;
        if q_end > self.query_len {
            anyhow::bail!(
                "q_to_c Match/Sub exceeds query length {} at {}",
                self.query_len,
                self.q_pos
            );
        }
        self.q_pos = q_end;
        Ok(())
    }

    #[inline]
    fn should_emit_insertion(&self) -> bool {
        InsertJunction::<QueryCol>::from_emitted_match_cols(self.q_pos)
            .is_some_and(|j| j.in_half_open_window(self.win_start, self.win_end))
    }

    #[inline]
    fn consume_deleted_centroid_span(
        &mut self,
        mut c_pos: usize,
        run_len: usize,
        c_len: usize,
    ) -> anyhow::Result<()> {
        if c_pos.saturating_add(run_len) > c_len {
            anyhow::bail!("Delete out of bounds in TransitiveA3mDecodeVisitor");
        }
        let mut rem = run_len;
        while rem > 0 {
            self.drain_qc_deletes()?;
            let qc_run = self.peek_qc_centroid_run(c_pos, c_len)?;
            let step = match qc_run {
                QcRunKind::MatchOrSub { rem: qc_rem } => {
                    let s = rem.min(qc_rem);
                    self.emit_query_gaps(s)?;
                    s
                }
                QcRunKind::Insert { rem: qc_rem } => rem.min(qc_rem),
            };
            self.advance_qc_by(step);
            c_pos += step;
            rem -= step;
        }
        Ok(())
    }
}

impl DeltaOpVisitor for TransitiveA3mDecodeVisitor<'_> {
    #[inline]
    fn on_header(
        &mut self,
        start_pos: usize,
        op_count: usize,
        c_len: usize,
    ) -> anyhow::Result<ControlFlow<()>> {
        self.c_len = c_len;
        if start_pos > c_len {
            anyhow::bail!("start_pos {start_pos} exceeds centroid len {c_len}");
        }
        if self.q_start > 0 {
            self.emit_query_gaps(self.q_start)?;
        }
        if start_pos > 0 {
            self.consume_deleted_centroid_span(0, start_pos, c_len)?;
        }
        if op_count == 0 || (self.win_end < self.query_len && self.q_pos > self.win_end) {
            Ok(ControlFlow::Break(()))
        } else {
            Ok(ControlFlow::Continue(()))
        }
    }

    #[inline]
    fn should_continue(&mut self, _c_pos: usize) -> ControlFlow<()> {
        if self.win_end < self.query_len && self.q_pos > self.win_end {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    }

    #[inline]
    fn on_match(
        &mut self,
        mut c_pos: usize,
        run_len: usize,
        centroid: &[Residue],
    ) -> anyhow::Result<()> {
        let c_len = centroid.len();
        if c_pos.saturating_add(run_len) > c_len {
            anyhow::bail!("Match out of bounds in TransitiveA3mDecodeVisitor");
        }
        let mut rem = run_len;
        while rem > 0 {
            self.drain_qc_deletes()?;
            let qc_run = self.peek_qc_centroid_run(c_pos, c_len)?;
            let step = match qc_run {
                QcRunKind::MatchOrSub { rem: qc_rem } => {
                    let s = rem.min(qc_rem);
                    let old_q = self.q_pos;
                    self.advance_query_pos(s)?;
                    let pre_end = (old_q + s).min(self.win_start);
                    if old_q < pre_end {
                        self.pre_window_residues += pre_end - old_q;
                    }
                    let qs = old_q.max(self.win_start);
                    let qe = (old_q + s).min(self.win_end);
                    if qs < qe {
                        pvault_core::simd::extend_residues_ascii_upper(
                            self.out,
                            &centroid[c_pos + (qs - old_q)..c_pos + (qe - old_q)],
                        );
                        self.emitted_residues += qe - qs;
                    }
                    s
                }
                QcRunKind::Insert { rem: qc_rem } => {
                    let s = rem.min(qc_rem);
                    if self.should_emit_insertion() {
                        pvault_core::simd::extend_residues_ascii_lower(
                            self.out,
                            &centroid[c_pos..c_pos + s],
                        );
                        self.emitted_residues += s;
                    } else if self.q_pos <= self.win_start {
                        self.pre_window_residues += s;
                    }
                    s
                }
            };
            self.advance_qc_by(step);
            c_pos += step;
            rem -= step;
        }
        Ok(())
    }

    #[inline]
    fn on_sub_step(&mut self, col: usize, ref_aa: Residue, rank: SubRank) -> anyhow::Result<()> {
        self.drain_qc_deletes()?;
        let qc_run = self.peek_qc_centroid_run(col, self.c_len)?;
        match qc_run {
            QcRunKind::MatchOrSub { rem } => {
                let old_q = self.q_pos;
                self.advance_query_pos(1)?;
                if old_q < self.win_start {
                    self.pre_window_residues += 1;
                } else if old_q < self.win_end {
                    self.out.push(decode_sub_rank_ascii_upper(ref_aa, rank));
                    self.emitted_residues += 1;
                }
                if rem > 1 {
                    self.qc_sub_idx += 1;
                } else {
                    self.qc_op_idx += 1;
                    self.qc_sub_idx = 0;
                }
            }
            QcRunKind::Insert { rem } => {
                if self.should_emit_insertion() {
                    self.out
                        .push(decode_sub_rank(ref_aa, rank).to_ascii_lower());
                    self.emitted_residues += 1;
                } else if self.q_pos <= self.win_start {
                    self.pre_window_residues += 1;
                }
                if rem > 1 {
                    self.qc_sub_idx += 1;
                } else {
                    self.qc_op_idx += 1;
                    self.qc_sub_idx = 0;
                }
            }
        }
        Ok(())
    }

    #[inline]
    fn on_ins_step(&mut self, _c_pos: usize, ins_aa: Residue) -> anyhow::Result<()> {
        if self.should_emit_insertion() {
            self.out.push(ins_aa.to_ascii_lower());
            self.emitted_residues += 1;
        } else if self.q_pos <= self.win_start {
            self.pre_window_residues += 1;
        }
        Ok(())
    }

    #[inline]
    fn on_del(&mut self, c_pos: usize, run_len: usize, c_len: usize) -> anyhow::Result<()> {
        self.consume_deleted_centroid_span(c_pos, run_len, c_len)
    }

    #[inline]
    fn on_finish(&mut self, final_c_pos: usize, c_len: usize) -> anyhow::Result<()> {
        if self.win_end < self.query_len && self.q_pos > self.win_end {
            return Ok(());
        }
        if final_c_pos < c_len {
            self.consume_deleted_centroid_span(final_c_pos, c_len - final_c_pos, c_len)?;
        }
        self.drain_qc_deletes()?;
        if self.qc_op_idx < self.qc_ops.len() {
            anyhow::bail!("Unexpected extra centroid-producing op in q_to_c after centroid end");
        }
        if self.q_pos < self.query_len {
            self.emit_query_gaps(self.query_len - self.q_pos)?;
        }
        Ok(())
    }
}

/// Single-pass transitive `.a3m` projector on a pre-parsed [`MemberFrameView`].
pub fn decode_frame_to_transitive_query_a3m_with_lut_into(
    ctx: &DeltaDecodeContext<'_>,
    frame: MemberFrameView<'_>,
    query_len: usize,
    q_to_c: &SequenceDelta,
    out: &mut Vec<u8>,
) -> anyhow::Result<(AlignedCoreSpan, EmittedRowSpan)> {
    let q_start = usize::from(q_to_c.start_pos).min(query_len);
    let mut visitor = TransitiveA3mDecodeVisitor {
        query_len,
        c_len: ctx.centroid.len(),
        q_start,
        q_pos: 0,
        win_start: 0,
        win_end: query_len,
        qc_ops: &q_to_c.ops,
        qc_op_idx: 0,
        qc_sub_idx: 0,
        pre_window_residues: 0,
        emitted_residues: 0,
        out,
    };
    drive_rans_delta_visitor(ctx, frame.core_delta, &mut visitor)?;
    let aligned_span = resolve_frame_aligned_span(&frame, Some(visitor.emitted_residues));
    let row_span = compute_emitted_row_span(
        frame.n_prefix_len,
        visitor.pre_window_residues,
        visitor.emitted_residues,
    );
    Ok((aligned_span, row_span))
}

/// Single-pass zero-intermediate-allocation transitive `.a3m` projector using precomputed $O(1)$ 12-bit rANS LUTs.
pub fn decode_record_to_transitive_query_a3m_with_lut_into(
    ctx: &DeltaDecodeContext<'_>,
    record: &[u8],
    expected_seq_len: u16,
    query_len: usize,
    q_to_c: &SequenceDelta,
    out: &mut Vec<u8>,
) -> anyhow::Result<(AlignedCoreSpan, EmittedRowSpan)> {
    let frame = MemberFrameView::parse(record, expected_seq_len)?;
    decode_frame_to_transitive_query_a3m_with_lut_into(ctx, frame, query_len, q_to_c, out)
}

/// Single-pass viewport-sliced transitive `.a3m` projector on a pre-parsed [`MemberFrameView`].
pub fn decode_frame_to_transitive_query_a3m_sliced_with_lut_into(
    ctx: &DeltaDecodeContext<'_>,
    frame: MemberFrameView<'_>,
    query_len: usize,
    q_to_c: &SequenceDelta,
    window: QueryColSpan0,
    out: &mut Vec<u8>,
) -> anyhow::Result<(AlignedCoreSpan, EmittedRowSpan)> {
    let q_start = usize::from(q_to_c.start_pos).min(query_len);
    let win = window.clamp_to_len(query_len);
    let win_start = win.start;
    let win_end = win.end;
    let mut visitor = TransitiveA3mDecodeVisitor {
        query_len,
        c_len: ctx.centroid.len(),
        q_start,
        q_pos: 0,
        win_start,
        win_end,
        qc_ops: &q_to_c.ops,
        qc_op_idx: 0,
        qc_sub_idx: 0,
        pre_window_residues: 0,
        emitted_residues: 0,
        out,
    };
    drive_rans_delta_visitor(ctx, frame.core_delta, &mut visitor)?;
    let row_span = compute_emitted_row_span(
        frame.n_prefix_len,
        visitor.pre_window_residues,
        visitor.emitted_residues,
    );
    Ok((frame.aligned_span, row_span))
}

/// Single-pass zero-intermediate-allocation viewport-sliced transitive `.a3m` projector using
/// precomputed $O(1)$ 12-bit rANS LUTs.
pub fn decode_record_to_transitive_query_a3m_sliced_with_lut_into(
    ctx: &DeltaDecodeContext<'_>,
    record: &[u8],
    expected_seq_len: u16,
    query_len: usize,
    q_to_c: &SequenceDelta,
    window: QueryColSpan0,
    out: &mut Vec<u8>,
) -> anyhow::Result<(AlignedCoreSpan, EmittedRowSpan)> {
    let frame = MemberFrameView::parse(record, expected_seq_len)?;
    decode_frame_to_transitive_query_a3m_sliced_with_lut_into(
        ctx, frame, query_len, q_to_c, window, out,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::delta_codec::try_encode_delta_record;

    #[test]
    fn prefix_centroid_column_decoder_matches_full_across_all_horizons() -> anyhow::Result<()> {
        let tables = FrozenStaticCdfTables::default_biological_ref();
        let luts = FrozenStaticCdfTables::default_decode_luts();
        let centroid = [
            Residue::A,
            Residue::C,
            Residue::D,
            Residue::E,
            Residue::F,
            Residue::G,
            Residue::H,
            Residue::I,
            Residue::K,
            Residue::L,
            Residue::M,
            Residue::N,
        ];
        let bins = [EntropyBin::Low; 12];
        let delta = SequenceDelta {
            start_pos: 2,
            ops: vec![
                DeltaOp::Match {
                    len: NonZeroU16::new(3).ok_or_else(|| anyhow::anyhow!("nz"))?,
                },
                DeltaOp::Insert {
                    residues: vec![Residue::W, Residue::Y],
                },
                DeltaOp::Substitute {
                    ranks: vec![
                        SubRank::from_u8(0).ok_or_else(|| anyhow::anyhow!("r0"))?,
                        SubRank::from_u8(2).ok_or_else(|| anyhow::anyhow!("r2"))?,
                    ],
                },
                DeltaOp::Delete {
                    len: NonZeroU16::new(2).ok_or_else(|| anyhow::anyhow!("nz"))?,
                },
                DeltaOp::Match {
                    len: NonZeroU16::new(1).ok_or_else(|| anyhow::anyhow!("nz"))?,
                },
            ],
        };
        let record = try_encode_delta_record(tables, &centroid, &bins, 80, &delta)?;
        let ctx = DeltaDecodeContext::new(tables, luts, &centroid, &bins, 80);

        let mut full_cols = vec![0u8; centroid.len()];
        decode_record_to_centroid_columns_with_lut_into(&ctx, &record, &mut full_cols)?;

        for max_col in 0..centroid.len() {
            let horizon = max_col + 1;
            let mut prefix_cols = vec![0xAAu8; horizon];
            decode_record_to_centroid_columns_prefix_with_lut_into(
                &ctx,
                &record,
                &mut prefix_cols,
                max_col,
            )?;
            assert_eq!(&prefix_cols[..], &full_cols[..horizon]);
        }

        let mut short_buf = vec![0u8; 3];
        assert!(
            decode_record_to_centroid_columns_prefix_with_lut_into(
                &ctx,
                &record,
                &mut short_buf,
                3,
            )
            .is_err()
        );
        assert!(
            decode_record_to_centroid_columns_with_lut_into(&ctx, &record, &mut short_buf).is_err()
        );
        Ok(())
    }

    #[test]
    fn sliced_a3m_straddling_sub_run_and_boundary_insertions_match_across_windows()
    -> anyhow::Result<()> {
        let tables = FrozenStaticCdfTables::default_biological_ref();
        let luts = FrozenStaticCdfTables::default_decode_luts();
        let centroid = [
            Residue::A,
            Residue::C,
            Residue::D,
            Residue::E,
            Residue::F,
            Residue::G,
            Residue::H,
            Residue::I,
            Residue::K,
            Residue::L,
        ];
        let bins = [EntropyBin::Medium; 10];
        let delta = SequenceDelta {
            start_pos: 1,
            ops: vec![
                DeltaOp::Substitute {
                    ranks: vec![
                        SubRank::R0,
                        SubRank::R1,
                        SubRank::R2,
                        SubRank::R3,
                        SubRank::R4,
                        SubRank::R5,
                    ],
                },
                DeltaOp::Insert {
                    residues: vec![Residue::W, Residue::Y],
                },
                DeltaOp::Substitute {
                    ranks: vec![SubRank::R0, SubRank::R1],
                },
            ],
        };
        let record = try_encode_delta_record(tables, &centroid, &bins, 75, &delta)?;
        let ctx = DeltaDecodeContext::new(tables, luts, &centroid, &bins, 75);
        let seq_len = 10u16; // 6 subs + 2 inserts + 2 subs

        let mut full_a3m = Vec::new();
        let (full_core_span, full_row_span) =
            decode_record_to_a3m_with_lut_into(&ctx, &record, seq_len, &mut full_a3m)?;
        assert_eq!(
            full_core_span,
            AlignedCoreSpan {
                start_1based: 1,
                end_1based: 10
            }
        );
        assert_eq!(
            full_row_span,
            EmittedRowSpan {
                member_start_1based: 1,
                emitted_non_gap_len: 10
            }
        );
        let mut sliced_full = Vec::new();
        let full_win = CentroidColSpan0::from_raw(0, u16::try_from(centroid.len())?)
            .ok_or_else(|| anyhow::anyhow!("non-zero centroid len"))?;
        decode_record_to_a3m_sliced_with_lut_into(
            &ctx,
            &record,
            seq_len,
            full_win,
            &mut sliced_full,
        )?;
        assert_eq!(sliced_full, full_a3m);

        // Verify every sub-window inside and straddling the 6-residue substitution run (cols 1..7)
        for end in 1..=centroid.len() {
            let mut out = Vec::new();
            let win = CentroidColSpan0::from_raw(0, u16::try_from(end)?)
                .ok_or_else(|| anyhow::anyhow!("non-zero window end"))?;
            let (_, row_span) =
                decode_record_to_a3m_sliced_with_lut_into(&ctx, &record, seq_len, win, &mut out)?;
            let non_gap = out.iter().filter(|&&b| b != b'-').count();
            assert_eq!(usize::from(row_span.emitted_non_gap_len), non_gap);
            let upper_or_gap_count = out
                .iter()
                .filter(|&&b| b == b'-' || b.is_ascii_uppercase())
                .count();
            assert_eq!(upper_or_gap_count, end);
            if end == 7 {
                // Window [0..7) ends right at the Insert at c_pos == 7, so 'wy' must be included
                assert!(out.ends_with(b"wy"));
            } else if end < 7 {
                // Straddling inside the OP_SUB run (cols 1..7) stops before the Insert at c_pos == 7
                assert!(!out.iter().any(u8::is_ascii_lowercase));
            }
        }
        Ok(())
    }

    fn assert_transitive_member_case(
        ctx: &DeltaDecodeContext<'_>,
        query: &[Residue],
        centroid: &[Residue],
        q_to_c: &SequenceDelta,
        c_to_m: &SequenceDelta,
    ) -> anyhow::Result<()> {
        let record =
            try_encode_delta_record(ctx.tables, centroid, ctx.col_entropy_bins, 80, c_to_m)?;
        let mut seq_buf = Vec::new();
        decode_record_to_sequence_with_lut_into(ctx, &record, &mut seq_buf)?;
        let seq_len = u16::try_from(seq_buf.len())?;
        let decoded_c_to_m = decode_delta_record_with_lut(ctx, &record)?;
        let composed = pvault_core::delta::compose_delta(query, centroid, q_to_c, &decoded_c_to_m)?;
        let mut expected = Vec::new();
        pvault_core::delta::transcode_to_a3m_into(query, &composed, &mut expected)?;

        let mut actual = Vec::new();
        decode_record_to_transitive_query_a3m_with_lut_into(
            ctx,
            &record,
            seq_len,
            query.len(),
            q_to_c,
            &mut actual,
        )?;
        assert_eq!(actual, expected);

        for start in 0..query.len() {
            for len in 1..=(query.len() - start) {
                let Some(win) = QueryColSpan0::from_raw(u16::try_from(start)?, u16::try_from(len)?)
                else {
                    continue;
                };
                let mut sliced_actual = Vec::new();
                let (_, row_span) = decode_record_to_transitive_query_a3m_sliced_with_lut_into(
                    ctx,
                    &record,
                    seq_len,
                    query.len(),
                    q_to_c,
                    win,
                    &mut sliced_actual,
                )?;
                let sliced_expected = slice_ref_window(&expected, start, start + len);
                assert_eq!(sliced_actual, sliced_expected);
                let non_gap = sliced_actual.iter().filter(|&&b| b != b'-').count();
                assert_eq!(usize::from(row_span.emitted_non_gap_len), non_gap);
            }
        }
        Ok(())
    }

    #[test]
    fn transitive_query_a3m_visitor_matches_compose_delta_plus_transcode_to_a3m()
    -> anyhow::Result<()> {
        use Residue::{A, C, D, E, F, G, H, I, K, L, M, N, P, Q, R, S, T, V, W, Y};
        let tables = FrozenStaticCdfTables::default_biological_ref();
        let luts = FrozenStaticCdfTables::default_decode_luts();
        let query = [M, A, C, D, E, F, G, H, I, K, L, N, P, Q, R];
        let centroid = [A, C, W, Y, E, F, G, H, I, K, L, M];
        let bins = [EntropyBin::Low; 12];
        let nz = |v: u16| NonZeroU16::new(v).ok_or_else(|| anyhow::anyhow!("nz"));

        let q_to_c = SequenceDelta {
            start_pos: 1,
            ops: vec![
                DeltaOp::Match { len: nz(2)? },
                DeltaOp::Delete { len: nz(1)? },
                DeltaOp::Insert {
                    residues: vec![W, Y],
                },
                DeltaOp::Substitute {
                    ranks: vec![SubRank::R0, SubRank::R1],
                },
                DeltaOp::Match { len: nz(4)? },
                DeltaOp::Delete { len: nz(2)? },
                DeltaOp::Substitute {
                    ranks: vec![SubRank::R2, SubRank::R3],
                },
                DeltaOp::Delete { len: nz(1)? },
            ],
        };

        let member_deltas = [
            SequenceDelta {
                start_pos: 0,
                ops: vec![
                    DeltaOp::Insert {
                        residues: vec![S, T],
                    },
                    DeltaOp::Match { len: nz(5)? },
                    DeltaOp::Substitute {
                        ranks: vec![SubRank::R0, SubRank::R2],
                    },
                    DeltaOp::Delete { len: nz(2)? },
                    DeltaOp::Insert { residues: vec![V] },
                    DeltaOp::Match { len: nz(3)? },
                    DeltaOp::Insert { residues: vec![R] },
                ],
            },
            SequenceDelta {
                start_pos: 3,
                ops: vec![
                    DeltaOp::Insert { residues: vec![Q] },
                    DeltaOp::Substitute {
                        ranks: vec![SubRank::R1, SubRank::R3, SubRank::R4],
                    },
                    DeltaOp::Delete { len: nz(3)? },
                    DeltaOp::Match { len: nz(2)? },
                ],
            },
            SequenceDelta {
                start_pos: 2,
                ops: Vec::new(),
            },
        ];

        let ctx = DeltaDecodeContext::new(tables, luts, &centroid, &bins, 80);
        for c_to_m in &member_deltas {
            assert_transitive_member_case(&ctx, &query, &centroid, &q_to_c, c_to_m)?;
        }
        Ok(())
    }

    fn slice_ref_window(a3m_ascii: &[u8], start: usize, end: usize) -> Vec<u8> {
        let mut out = Vec::new();
        let mut ref_col = 0usize;
        for &b in a3m_ascii {
            if b.is_ascii_lowercase() {
                if InsertJunction::<QueryCol>::from_emitted_match_cols(ref_col)
                    .is_some_and(|j| j.in_half_open_window(start, end))
                {
                    out.push(b);
                }
            } else {
                if ref_col >= start && ref_col < end {
                    out.push(b);
                }
                ref_col += 1;
            }
        }
        out
    }

    #[test]
    fn transitive_query_a3m_preserves_leading_i0_insertions_at_origin() -> anyhow::Result<()> {
        use Residue::{A, C, F, G, K, M, W};
        let tables = FrozenStaticCdfTables::default_biological_ref();
        let luts = FrozenStaticCdfTables::default_decode_luts();
        let nz = |v: u16| NonZeroU16::new(v).ok_or_else(|| anyhow::anyhow!("nz"));

        // Q = "AC", C = "MKAC" (2 leading I_0 residues on C), S_k = "GMKACw" (leading 'g' + 'mk' + "AC" + trailing 'w')
        let query = [A, C];
        let centroid = [M, K, A, C];
        let bins = [EntropyBin::Low; 4];
        let q_to_c = SequenceDelta {
            start_pos: 0,
            ops: vec![
                DeltaOp::Insert {
                    residues: vec![M, K],
                },
                DeltaOp::Match { len: nz(2)? },
            ],
        };
        let member_deltas = [
            // Match + leading member insert + trailing member insert -> "gmkACw"
            SequenceDelta {
                start_pos: 0,
                ops: vec![
                    DeltaOp::Insert { residues: vec![G] },
                    DeltaOp::Match { len: nz(4)? },
                    DeltaOp::Insert { residues: vec![W] },
                ],
            },
            // Substitute inside C's leading insert -> "gfkAC"
            SequenceDelta {
                start_pos: 0,
                ops: vec![
                    DeltaOp::Insert { residues: vec![G] },
                    DeltaOp::Substitute {
                        ranks: vec![
                            pvault_core::blosum::encode_sub_rank(M, F)
                                .ok_or_else(|| anyhow::anyhow!("sub_rank"))?,
                        ],
                    },
                    DeltaOp::Match { len: nz(3)? },
                ],
            },
        ];

        let ctx = DeltaDecodeContext::new(tables, luts, &centroid, &bins, 80);
        for c_to_m in &member_deltas {
            let record = try_encode_delta_record(tables, &centroid, &bins, 80, c_to_m)?;
            let mut seq_buf = Vec::new();
            decode_record_to_sequence_with_lut_into(&ctx, &record, &mut seq_buf)?;
            let seq_len = u16::try_from(seq_buf.len())?;
            let decoded_c_to_m = decode_delta_record_with_lut(&ctx, &record)?;
            let composed =
                pvault_core::delta::compose_delta(&query, &centroid, &q_to_c, &decoded_c_to_m)?;
            let mut expected = Vec::new();
            pvault_core::delta::transcode_to_a3m_into(&query, &composed, &mut expected)?;

            let mut actual = Vec::new();
            decode_record_to_transitive_query_a3m_with_lut_into(
                &ctx,
                &record,
                seq_len,
                query.len(),
                &q_to_c,
                &mut actual,
            )?;
            assert_eq!(actual, expected);

            for start in 0..query.len() {
                for len in 1..=(query.len() - start) {
                    let win = QueryColSpan0::from_raw(u16::try_from(start)?, u16::try_from(len)?)
                        .ok_or_else(|| anyhow::anyhow!("valid query window"))?;
                    let mut sliced_actual = Vec::new();
                    decode_record_to_transitive_query_a3m_sliced_with_lut_into(
                        &ctx,
                        &record,
                        seq_len,
                        query.len(),
                        &q_to_c,
                        win,
                        &mut sliced_actual,
                    )?;
                    assert_eq!(
                        sliced_actual,
                        slice_ref_window(&expected, start, start + len)
                    );
                }
            }
        }
        assert_eq!(
            slice_ref_window(b"gmkACw", 0, 2),
            b"gmkACw",
            "win_start == 0 must preserve leading I_0"
        );
        assert_eq!(
            slice_ref_window(b"gmkACw", 1, 2),
            b"Cw",
            "win_start == 1 must exclude leading I_0"
        );
        Ok(())
    }

    #[test]
    fn test_decode_record_to_sequence_or_preserve_span_with_lut_into() -> anyhow::Result<()> {
        use Residue::{A, C, D, E, F, G, H, I, K, L, M, N};
        let nz = |v: u16| NonZeroU16::new(v).ok_or_else(|| anyhow::anyhow!("zero run_len"));
        let tables = FrozenStaticCdfTables::default_biological_ref();
        let luts = FrozenStaticCdfTables::default_decode_luts();
        let centroid = [A, C, D, E, F, G, H, I, K, L, M, N];
        let bins = [EntropyBin::Medium; 12];
        let ctx = DeltaDecodeContext::new(tables, luts, &centroid, &bins, 85);

        // 1. Span [2..6) preserved across OP_MATCH runs and boundary insertions (at c_pos == 2 and c_pos == 6).
        let preserved_delta = SequenceDelta {
            start_pos: 0,
            ops: vec![
                DeltaOp::Match { len: nz(2)? },
                DeltaOp::Insert { residues: vec![K] },
                DeltaOp::Match { len: nz(4)? },
                DeltaOp::Insert { residues: vec![L] },
                DeltaOp::Substitute {
                    ranks: vec![SubRank::R1, SubRank::R2],
                },
                DeltaOp::Match { len: nz(4)? },
            ],
        };
        let rec_preserved =
            try_encode_delta_record(tables, &centroid, &bins, 85, &preserved_delta)?;
        let mut out = Vec::new();
        let outcome = decode_record_to_sequence_or_preserve_span_with_lut_into(
            &ctx,
            &rec_preserved,
            (2, 6),
            &mut out,
        )?;
        assert_eq!(outcome, MemberMotifDecodeOutcome::PreservedCentroidMatch);

        // 2. Interior insertion at c_pos == 4 inside (2, 6) invalidates span and decodes full sequence.
        let ins_mutated_delta = SequenceDelta {
            start_pos: 0,
            ops: vec![
                DeltaOp::Match { len: nz(4)? },
                DeltaOp::Insert { residues: vec![K] },
                DeltaOp::Match { len: nz(8)? },
            ],
        };
        let rec_ins = try_encode_delta_record(tables, &centroid, &bins, 85, &ins_mutated_delta)?;
        let mut expected = Vec::new();
        decode_record_to_sequence_with_lut_into(&ctx, &rec_ins, &mut expected)?;
        let outcome_ins = decode_record_to_sequence_or_preserve_span_with_lut_into(
            &ctx,
            &rec_ins,
            (2, 6),
            &mut out,
        )?;
        assert_eq!(outcome_ins, MemberMotifDecodeOutcome::DecodedFullSequence);
        assert_eq!(out, expected);

        // 3. Substitution overlapping [2, 6) invalidates span and decodes full sequence.
        let sub_mutated_delta = SequenceDelta {
            start_pos: 0,
            ops: vec![
                DeltaOp::Match { len: nz(5)? },
                DeltaOp::Substitute {
                    ranks: vec![SubRank::R0],
                },
                DeltaOp::Match { len: nz(6)? },
            ],
        };
        let rec_sub = try_encode_delta_record(tables, &centroid, &bins, 85, &sub_mutated_delta)?;
        decode_record_to_sequence_with_lut_into(&ctx, &rec_sub, &mut expected)?;
        let outcome_sub = decode_record_to_sequence_or_preserve_span_with_lut_into(
            &ctx,
            &rec_sub,
            (2, 6),
            &mut out,
        )?;
        assert_eq!(outcome_sub, MemberMotifDecodeOutcome::DecodedFullSequence);
        assert_eq!(out, expected);
        Ok(())
    }

    #[test]
    fn pvpack11_overhang_frame_and_adversarial_validation() -> anyhow::Result<()> {
        use crate::delta_codec::encode_member_frame;
        use Residue::{A, C, D, E, F, G, H, I, K, L, M, W, Y};

        let nz = |v: u16| NonZeroU16::new(v).ok_or_else(|| anyhow::anyhow!("nz"));
        let tables = FrozenStaticCdfTables::default_biological_ref();
        let luts = FrozenStaticCdfTables::default_decode_luts();
        let centroid = [A, C, D, E, F, G, H, I];
        let centroid_comp = AaComposition::from_residues(&centroid);
        let bins = [EntropyBin::Low; 8];
        let ctx = DeltaDecodeContext::new(tables, luts, &centroid, &bins, 85);

        let n_prefix: Vec<Residue> = (0..300usize).map(|k| Residue::ALL[k % 20]).collect();
        let c_suffix: Vec<Residue> = (0..260usize).map(|k| Residue::ALL[(k * 3) % 20]).collect();
        let delta = SequenceDelta {
            start_pos: 1,
            ops: vec![
                DeltaOp::Match { len: nz(4)? },
                DeltaOp::Insert {
                    residues: vec![W, Y],
                },
                DeltaOp::Substitute {
                    ranks: vec![SubRank::R0],
                },
            ],
        };
        let frame_bytes =
            encode_member_frame(tables, &centroid, &bins, 85, &n_prefix, &c_suffix, &delta)?;
        // Core produces 4 + 2 + 1 = 7 residues; total = 300 + 7 + 260 = 567.
        let expected_seq_len = 567u16;

        let mut seq_out = Vec::new();
        let span = decode_record_to_sequence_and_span_with_lut_into(
            &ctx,
            &frame_bytes,
            expected_seq_len,
            &mut seq_out,
        )?;
        assert_eq!(
            span,
            AlignedCoreSpan {
                start_1based: 301,
                end_1based: 307
            }
        );
        assert_eq!(seq_out.len(), usize::from(expected_seq_len));
        assert_eq!(&seq_out[..300], n_prefix.as_slice());
        assert_eq!(&seq_out[307..], c_suffix.as_slice());
        assert_eq!(
            &seq_out[300..307],
            &[C, D, E, F, W, Y, decode_sub_rank(G, SubRank::R0)]
        );

        // AaCompositionVisitor exact parity with full-sequence AaComposition::from_residues.
        let comp = decode_record_to_aa_composition_with_lut(&ctx, centroid_comp, &frame_bytes)?;
        assert_eq!(comp, AaComposition::from_residues(&seq_out));

        // Full A3M emits only core (7 non-gap residues starting at 301).
        let mut a3m_out = Vec::new();
        let (a3m_core_span, a3m_row_span) =
            decode_record_to_a3m_with_lut_into(&ctx, &frame_bytes, expected_seq_len, &mut a3m_out)?;
        assert_eq!(a3m_core_span, span);
        assert_eq!(
            a3m_row_span,
            EmittedRowSpan {
                member_start_1based: 301,
                emitted_non_gap_len: 7
            }
        );

        // SpanPreservingSequenceVisitor skips c_suffix_5bit unpack on PreservedCentroidMatch!
        let mut corrupted_suffix = frame_bytes.clone();
        // header is 1 (tag) + 2 (n_len=300) + 2 (c_len=260) = 5 bytes, n_prefix_5bit = 188 bytes.
        // Corrupt the first byte of c_suffix_5bit at offset 5 + 188 = 193 with 0xFF (code 31 >= 26).
        corrupted_suffix[193] = 0xFF;
        let mut motif_buf = Vec::new();
        let preserved = decode_record_to_sequence_or_preserve_span_with_lut_into(
            &ctx,
            &corrupted_suffix,
            (1, 5),
            &mut motif_buf,
        )?;
        assert_eq!(preserved, MemberMotifDecodeOutcome::PreservedCentroidMatch);
        // When span is NOT preserved (e.g. (4, 6) overlaps Insert + Sub), c_suffix_5bit IS unpacked and rejected!
        assert!(
            decode_record_to_sequence_or_preserve_span_with_lut_into(
                &ctx,
                &corrupted_suffix,
                (4, 6),
                &mut motif_buf,
            )
            .is_err()
        );
        // With valid frame_bytes, mutated span produces full [n_prefix | core | c_suffix] (M/K/L etc.).
        let mutated_valid = decode_record_to_sequence_or_preserve_span_with_lut_into(
            &ctx,
            &frame_bytes,
            (4, 6),
            &mut motif_buf,
        )?;
        assert_eq!(mutated_valid, MemberMotifDecodeOutcome::DecodedFullSequence);
        assert_eq!(motif_buf, seq_out);

        // Corrupt frame rejections: reserved tag bits, width code 3, overhang sum > expected_seq_len.
        assert!(MemberFrameView::parse_unbounded(&[]).is_err());
        assert!(MemberFrameView::parse_unbounded(&[0x10, 0, 0, 0, 0]).is_err());
        assert!(MemberFrameView::parse_unbounded(&[0x03, 0, 0, 0, 0]).is_err());
        assert!(MemberFrameView::parse_unbounded(&[0x0C, 0, 0, 0, 0]).is_err());
        assert!(MemberFrameView::parse(&frame_bytes, 559).is_err());
        let _ = (K, L, M);
        Ok(())
    }

    #[test]
    fn vec_delta_visitor_resolve_sub_ref_rejects_oob_column() {
        let visitor = VecDeltaVisitor {
            start_pos: 0,
            ops: Vec::new(),
            cur_ranks: Vec::new(),
            cur_ins: Vec::new(),
        };
        let centroid = [Residue::A, Residue::C];
        assert_eq!(visitor.resolve_sub_ref(0, &centroid).unwrap(), Residue::A);
        assert_eq!(visitor.resolve_sub_ref(1, &centroid).unwrap(), Residue::C);
        assert!(visitor.resolve_sub_ref(2, &centroid).is_err());
        assert!(visitor.resolve_sub_ref(100, &centroid).is_err());
    }

    #[test]
    fn aa_composition_visitor_tracks_exact_termini_across_overhangs_deletes_and_empty_core()
    -> anyhow::Result<()> {
        use crate::delta_codec::{DeltaDecodeContext, encode_member_frame, resolve_decode_luts};
        use crate::tables::FrozenStaticCdfTables;
        use Residue::{A, C, D, E, G, K, M, P, T};
        type TerminiCase<'a> = (&'a [Residue], &'a [Residue], u16, Vec<DeltaOp>, u16);

        let tables = FrozenStaticCdfTables::default_biological();
        let luts = resolve_decode_luts(&tables);
        let centroid = vec![A, C, D, E, G, K];
        let bins = vec![EntropyBin::Conserved; centroid.len()];
        let centroid_comp = AaComposition::from_residues(&centroid);
        let ctx = DeltaDecodeContext::new(&tables, &luts, &centroid, &bins, 85);

        let cases: &[TerminiCase<'_>] = &[
            (&[P, A, E], &[], 0, vec![], 3),
            (&[], &[T, G, D], 0, vec![], 3),
            (&[M], &[E], 2, vec![], 2),
            (
                &[],
                &[],
                1,
                vec![
                    DeltaOp::Insert { residues: vec![P] },
                    DeltaOp::Match {
                        len: NonZeroU16::new(2).unwrap(),
                    },
                    DeltaOp::Delete {
                        len: NonZeroU16::new(1).unwrap(),
                    },
                    DeltaOp::Substitute {
                        ranks: vec![SubRank::R0],
                    },
                ],
                4,
            ),
            (
                &[T],
                &[D],
                1,
                vec![DeltaOp::Match {
                    len: NonZeroU16::new(3).unwrap(),
                }],
                5,
            ),
            (&[], &[], 0, vec![], 0),
        ];

        for (n_prefix, c_suffix, start_pos, ops, expected_len) in cases {
            let delta = SequenceDelta {
                start_pos: *start_pos,
                ops: ops.clone(),
            };
            let frame_bytes =
                encode_member_frame(&tables, &centroid, &bins, 85, n_prefix, c_suffix, &delta)?;
            let mut full_seq = Vec::new();
            let _ = decode_record_to_sequence_and_span_with_lut_into(
                &ctx,
                &frame_bytes,
                *expected_len,
                &mut full_seq,
            )?;
            let via_visitor =
                decode_record_to_aa_composition_with_lut(&ctx, centroid_comp, &frame_bytes)?;
            let via_full = AaComposition::from_residues(&full_seq);
            assert_eq!(via_visitor, via_full);
            assert_eq!(via_visitor.n_term(), full_seq.first().copied());
            assert_eq!(via_visitor.c_term(), full_seq.last().copied());
            assert_eq!(
                via_visitor.isoelectric_point().to_bits(),
                via_full.isoelectric_point().to_bits()
            );
        }
        Ok(())
    }
}
