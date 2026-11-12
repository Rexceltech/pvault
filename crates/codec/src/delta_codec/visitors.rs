//! Monomorphized [`DeltaOpVisitor`] implementations for the 6 sequence delta decode projections.

use super::{DeltaDecodeContext, DeltaOpVisitor, drive_rans_delta_visitor, resolve_decode_luts};
use crate::tables::FrozenStaticCdfTables;
use core::num::NonZeroU16;
use core::ops::ControlFlow;
use pvault_core::biophysics::AaComposition;
use pvault_core::blosum::{decode_sub_rank, decode_sub_rank_ascii_upper};
use pvault_core::types::{
    CentroidPos, ColumnWindow, DeltaOp, EntropyBin, InsertJunction, QueryCol, Residue,
    SequenceDelta, SubRank,
};

// ============================================================================
// Visitor 1: SequenceDelta AST Decoder (`VecDeltaVisitor`)
// ============================================================================

struct VecDeltaVisitor {
    start_pos: CentroidPos,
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
        self.start_pos = CentroidPos(u16::try_from(start_pos).unwrap_or(u16::MAX));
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
        Ok(centroid.get(col).copied().unwrap_or(Residue::A))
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

/// Decodes a `SequenceDelta` from a headerless rANS record using precomputed $O(1)$ 12-bit LUTs.
pub fn decode_delta_record_with_lut(
    ctx: &DeltaDecodeContext<'_>,
    record: &[u8],
) -> anyhow::Result<SequenceDelta> {
    let mut visitor = VecDeltaVisitor {
        start_pos: CentroidPos(0),
        ops: Vec::new(),
        cur_ranks: Vec::new(),
        cur_ins: Vec::new(),
    };
    drive_rans_delta_visitor(ctx, record, &mut visitor)?;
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
        self.out.clear();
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

/// Zero-intermediate-allocation streaming sequence decoder: decodes a member sequence `S_i`
/// directly from its rANS bitstream `record` into `out` without allocating `Vec<DeltaOp>`.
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
    out.clear();
    let mut visitor = SequenceVisitor { out };
    drive_rans_delta_visitor(ctx, record, &mut visitor)
}

/// Outcome of a single-pass centroid-span-aware member sequence decode (`B4`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum MemberMotifDecodeOutcome {
    /// The centroid match interval `[c_start, c_end_exclusive)` was preserved verbatim across
    /// `OP_MATCH` operations (zero interior insertions, substitutions, or deletions), allowing
    /// the rANS decode loop to terminate early without materializing the remainder of `out`.
    PreservedCentroidMatch,
    /// The centroid match interval was mutated (or not covered), so `out` has been populated
    /// with the complete unaligned member sequence in a single forward pass.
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
        self.out.clear();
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
///   [`MemberMotifDecodeOutcome::PreservedCentroidMatch`] immediately once `c_pos + run_len >= c_end_exclusive`.
/// - Otherwise continues populating `out` seamlessly in the same forward pass and returns
///   [`MemberMotifDecodeOutcome::DecodedFullSequence`].
pub fn decode_record_to_sequence_or_preserve_span_with_lut_into(
    ctx: &DeltaDecodeContext<'_>,
    record: &[u8],
    centroid_match_span_0based: (usize, usize),
    out: &mut Vec<Residue>,
) -> anyhow::Result<MemberMotifDecodeOutcome> {
    out.clear();
    let (c_start, c_end_exclusive) = centroid_match_span_0based;
    let mut visitor = SpanPreservingSequenceVisitor {
        out,
        c_start,
        c_end_exclusive,
        span_intact: c_start < c_end_exclusive,
        preserved_early_exit: false,
    };
    drive_rans_delta_visitor(ctx, record, &mut visitor)?;
    if visitor.preserved_early_exit {
        Ok(MemberMotifDecodeOutcome::PreservedCentroidMatch)
    } else {
        Ok(MemberMotifDecodeOutcome::DecodedFullSequence)
    }
}

// ============================================================================
// Visitor 3: Streaming Full `.a3m` Transcoder (`A3mVisitor`)
// ============================================================================

struct A3mVisitor<'a> {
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
        Ok(())
    }

    #[inline]
    fn on_sub_step(&mut self, _col: usize, ref_aa: Residue, rank: SubRank) -> anyhow::Result<()> {
        self.out.push(decode_sub_rank_ascii_upper(ref_aa, rank));
        Ok(())
    }

    #[inline]
    fn on_ins_step(&mut self, _c_pos: usize, ins_aa: Residue) -> anyhow::Result<()> {
        self.out.push(ins_aa.to_ascii_lower());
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

/// Zero-intermediate-allocation streaming `.a3m` transcoder: decodes a member `.a3m` row
/// directly from its rANS bitstream `record` into `out` without allocating `Vec<DeltaOp>`.
pub fn decode_record_to_a3m_into(
    tables: &FrozenStaticCdfTables,
    centroid: &[Residue],
    col_entropy_bins: &[EntropyBin],
    pct_id_to_centroid: u8,
    record: &[u8],
    out: &mut Vec<u8>,
) -> anyhow::Result<()> {
    let luts = resolve_decode_luts(tables);
    let ctx = DeltaDecodeContext::new(
        tables,
        &luts,
        centroid,
        col_entropy_bins,
        pct_id_to_centroid,
    );
    decode_record_to_a3m_with_lut_into(&ctx, record, out)
}

/// Zero-intermediate-allocation streaming `.a3m` transcoder using precomputed $O(1)$ 12-bit LUTs.
pub fn decode_record_to_a3m_with_lut_into(
    ctx: &DeltaDecodeContext<'_>,
    record: &[u8],
    out: &mut Vec<u8>,
) -> anyhow::Result<()> {
    let mut visitor = A3mVisitor { out };
    drive_rans_delta_visitor(ctx, record, &mut visitor)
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
    let mut visitor = ColumnCountVisitor {
        centroid_match_diff,
        sub_counts,
    };
    drive_rans_delta_visitor(ctx, record, &mut visitor)
}

// ============================================================================
// Visitor 5: Column-Sliced Streaming `.a3m` Transcoder (`SlicedA3mVisitor`)
// ============================================================================

struct SlicedA3mVisitor<'a> {
    win: core::ops::Range<usize>,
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
        if start_pos > self.win.start {
            let gap_end = start_pos.min(self.win.end);
            self.out
                .resize(self.out.len() + (gap_end - self.win.start), b'-');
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
        if self.win.contains(&col) {
            self.out.push(decode_sub_rank_ascii_upper(ref_aa, rank));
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
        let ov_start = c_pos.max(self.win.start);
        let ov_end = end.min(self.win.end);
        if ov_start < ov_end {
            self.out.resize(self.out.len() + (ov_end - ov_start), b'-');
        }
        Ok(())
    }

    #[inline]
    fn on_finish(&mut self, final_c_pos: usize, _c_len: usize) -> anyhow::Result<()> {
        if final_c_pos < self.win.end {
            let gap_start = final_c_pos.max(self.win.start);
            self.out
                .resize(self.out.len() + (self.win.end - gap_start), b'-');
        }
        Ok(())
    }
}

/// Column-sliced streaming `.a3m` decoder (`window: ColumnWindow` on `[0..centroid.len())`).
pub fn decode_record_to_a3m_sliced_into(
    tables: &FrozenStaticCdfTables,
    centroid: &[Residue],
    col_entropy_bins: &[EntropyBin],
    pct_id_to_centroid: u8,
    record: &[u8],
    window: ColumnWindow,
    out: &mut Vec<u8>,
) -> anyhow::Result<()> {
    let luts = resolve_decode_luts(tables);
    let ctx = DeltaDecodeContext::new(
        tables,
        &luts,
        centroid,
        col_entropy_bins,
        pct_id_to_centroid,
    );
    decode_record_to_a3m_sliced_with_lut_into(&ctx, record, window, out)
}

/// Column-sliced streaming `.a3m` decoder using precomputed $O(1)$ 12-bit LUTs.
pub fn decode_record_to_a3m_sliced_with_lut_into(
    ctx: &DeltaDecodeContext<'_>,
    record: &[u8],
    window: ColumnWindow,
    out: &mut Vec<u8>,
) -> anyhow::Result<()> {
    let c_len = ctx.centroid.len();
    let win = window.clamp_to_centroid(c_len);
    if win.start == 0 && win.end >= c_len {
        return decode_record_to_a3m_with_lut_into(ctx, record, out);
    }
    if record.len() < 4 {
        anyhow::bail!("Delta record too short (< 4 bytes)");
    }
    if win.is_empty() {
        return Ok(());
    }
    let mut visitor = SlicedA3mVisitor { win, out };
    drive_rans_delta_visitor(ctx, record, &mut visitor)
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
    drive_rans_delta_visitor(ctx, record, &mut visitor)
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
        if c_pos.saturating_add(run_len) > centroid.len() {
            anyhow::bail!("Match out of bounds in AaCompositionVisitor");
        }
        Ok(())
    }

    #[inline]
    fn on_sub_step(&mut self, _col: usize, ref_aa: Residue, rank: SubRank) -> anyhow::Result<()> {
        self.comp
            .apply_substitution(ref_aa, decode_sub_rank(ref_aa, rank));
        Ok(())
    }

    #[inline]
    fn on_ins_step(&mut self, _c_pos: usize, ins_aa: Residue) -> anyhow::Result<()> {
        self.comp.add_residue(ins_aa);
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

/// Reconstructs a member's 1D [`AaComposition`] in a single forward rANS pass without allocating
/// a sequence buffer, starting from the precomputed `centroid_comp` and applying only deletions,
/// substitutions, and insertions ($O(\Delta)$ instead of $O(L)$).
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

/// Reconstructs a member's 1D [`AaComposition`] using precomputed $O(1)$ 12-bit rANS LUTs.
pub fn decode_record_to_aa_composition_with_lut(
    ctx: &DeltaDecodeContext<'_>,
    centroid_comp: AaComposition,
    record: &[u8],
) -> anyhow::Result<AaComposition> {
    let mut visitor = AaCompositionVisitor {
        centroid: ctx.centroid,
        comp: centroid_comp,
    };
    drive_rans_delta_visitor(ctx, record, &mut visitor)?;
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
                    let qs = old_q.max(self.win_start);
                    let qe = (old_q + s).min(self.win_end);
                    if qs < qe {
                        pvault_core::simd::extend_residues_ascii_upper(
                            self.out,
                            &centroid[c_pos + (qs - old_q)..c_pos + (qe - old_q)],
                        );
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
                if old_q >= self.win_start && old_q < self.win_end {
                    self.out.push(decode_sub_rank_ascii_upper(ref_aa, rank));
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

/// Single-pass zero-intermediate-allocation transitive `.a3m` projector using precomputed $O(1)$ 12-bit rANS LUTs.
pub fn decode_record_to_transitive_query_a3m_with_lut_into(
    ctx: &DeltaDecodeContext<'_>,
    record: &[u8],
    query_len: usize,
    q_to_c: &SequenceDelta,
    out: &mut Vec<u8>,
) -> anyhow::Result<()> {
    let q_start = (q_to_c.start_pos.0 as usize).min(query_len);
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
        out,
    };
    drive_rans_delta_visitor(ctx, record, &mut visitor)
}

/// Single-pass zero-intermediate-allocation viewport-sliced transitive `.a3m` projector using
/// precomputed $O(1)$ 12-bit rANS LUTs.
pub fn decode_record_to_transitive_query_a3m_sliced_with_lut_into(
    ctx: &DeltaDecodeContext<'_>,
    record: &[u8],
    query_len: usize,
    q_to_c: &SequenceDelta,
    window: ColumnWindow,
    out: &mut Vec<u8>,
) -> anyhow::Result<()> {
    let q_start = (q_to_c.start_pos.0 as usize).min(query_len);
    let win_start = (window.start.0 as usize).min(query_len);
    let win_end = usize::from(window.end_exclusive()).min(query_len);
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
        out,
    };
    drive_rans_delta_visitor(ctx, record, &mut visitor)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::delta_codec::encode_delta_record;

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
            start_pos: CentroidPos(2),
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
        let record = encode_delta_record(tables, &centroid, &bins, 80, &delta);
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
            start_pos: CentroidPos(1),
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
        let record = encode_delta_record(tables, &centroid, &bins, 75, &delta);
        let ctx = DeltaDecodeContext::new(tables, luts, &centroid, &bins, 75);

        let mut full_a3m = Vec::new();
        decode_record_to_a3m_with_lut_into(&ctx, &record, &mut full_a3m)?;
        let mut sliced_full = Vec::new();
        let full_count = NonZeroU16::new(u16::try_from(centroid.len())?)
            .ok_or_else(|| anyhow::anyhow!("non-zero centroid len"))?;
        decode_record_to_a3m_sliced_with_lut_into(
            &ctx,
            &record,
            ColumnWindow::new(CentroidPos(0), full_count),
            &mut sliced_full,
        )?;
        assert_eq!(sliced_full, full_a3m);

        // Verify every sub-window inside and straddling the 6-residue substitution run (cols 1..7)
        for end in 1..=centroid.len() {
            let mut out = Vec::new();
            let count = NonZeroU16::new(u16::try_from(end)?)
                .ok_or_else(|| anyhow::anyhow!("non-zero window end"))?;
            decode_record_to_a3m_sliced_with_lut_into(
                &ctx,
                &record,
                ColumnWindow::new(CentroidPos(0), count),
                &mut out,
            )?;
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
            start_pos: CentroidPos(1),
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
                start_pos: CentroidPos(0),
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
                start_pos: CentroidPos(3),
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
                start_pos: CentroidPos(2),
                ops: Vec::new(),
            },
        ];

        let ctx = DeltaDecodeContext::new(tables, luts, &centroid, &bins, 80);
        for c_to_m in &member_deltas {
            let record = encode_delta_record(tables, &centroid, &bins, 80, c_to_m);
            let decoded_c_to_m = decode_delta_record_with_lut(&ctx, &record)?;
            let composed =
                pvault_core::delta::compose_delta(&query, &centroid, &q_to_c, &decoded_c_to_m)?;
            let mut expected = Vec::new();
            pvault_core::delta::transcode_to_a3m_into(&query, &composed, &mut expected)?;

            let mut actual = Vec::new();
            decode_record_to_transitive_query_a3m_with_lut_into(
                &ctx,
                &record,
                query.len(),
                &q_to_c,
                &mut actual,
            )?;
            assert_eq!(actual, expected);

            for start in 0..query.len() {
                for len in 1..=(query.len() - start) {
                    let Some(win) = ColumnWindow::from_raw(
                        CentroidPos(u16::try_from(start)?),
                        u16::try_from(len)?,
                    ) else {
                        continue;
                    };
                    let mut sliced_actual = Vec::new();
                    decode_record_to_transitive_query_a3m_sliced_with_lut_into(
                        &ctx,
                        &record,
                        query.len(),
                        &q_to_c,
                        win,
                        &mut sliced_actual,
                    )?;
                    let sliced_expected = slice_ref_window(&expected, start, start + len);
                    assert_eq!(sliced_actual, sliced_expected);
                }
            }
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
            start_pos: CentroidPos(0),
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
                start_pos: CentroidPos(0),
                ops: vec![
                    DeltaOp::Insert { residues: vec![G] },
                    DeltaOp::Match { len: nz(4)? },
                    DeltaOp::Insert { residues: vec![W] },
                ],
            },
            // Substitute inside C's leading insert -> "gfkAC"
            SequenceDelta {
                start_pos: CentroidPos(0),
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
            let record = encode_delta_record(tables, &centroid, &bins, 80, c_to_m);
            let decoded_c_to_m = decode_delta_record_with_lut(&ctx, &record)?;
            let composed =
                pvault_core::delta::compose_delta(&query, &centroid, &q_to_c, &decoded_c_to_m)?;
            let mut expected = Vec::new();
            pvault_core::delta::transcode_to_a3m_into(&query, &composed, &mut expected)?;

            let mut actual = Vec::new();
            decode_record_to_transitive_query_a3m_with_lut_into(
                &ctx,
                &record,
                query.len(),
                &q_to_c,
                &mut actual,
            )?;
            assert_eq!(actual, expected);

            for start in 0..query.len() {
                for len in 1..=(query.len() - start) {
                    let win = ColumnWindow::new(
                        CentroidPos(u16::try_from(start)?),
                        nz(u16::try_from(len)?)?,
                    );
                    let mut sliced_actual = Vec::new();
                    decode_record_to_transitive_query_a3m_sliced_with_lut_into(
                        &ctx,
                        &record,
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
            start_pos: CentroidPos(0),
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
        let rec_preserved = encode_delta_record(tables, &centroid, &bins, 85, &preserved_delta);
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
            start_pos: CentroidPos(0),
            ops: vec![
                DeltaOp::Match { len: nz(4)? },
                DeltaOp::Insert { residues: vec![K] },
                DeltaOp::Match { len: nz(8)? },
            ],
        };
        let rec_ins = encode_delta_record(tables, &centroid, &bins, 85, &ins_mutated_delta);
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
            start_pos: CentroidPos(0),
            ops: vec![
                DeltaOp::Match { len: nz(5)? },
                DeltaOp::Substitute {
                    ranks: vec![SubRank::R0],
                },
                DeltaOp::Match { len: nz(6)? },
            ],
        };
        let rec_sub = encode_delta_record(tables, &centroid, &bins, 85, &sub_mutated_delta);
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
}
