//! Headerless Per-Record Context-Conditioned rANS Sequence Delta Codec (`pvault_codec::delta_codec`).
//!
//! Architecture & Invariants://! - Every sequence delta record `Delta(C_k -> S_i)` is independently decodable from its exact byte
//!   offset (O(1) random access, zero cross-record state dependency) with zero per-record frequency-table headers.
//! - Uses Reverse-Encode / Forward-Decode stack discipline (`L-1 -> 0` during ingestion so query-time
//!   decoding streams forward `0 -> L-1` in a single linear pass).
//! - Unifies all 6 forward rANS delta decode projections through a single monomorphized
//!   `#[inline(always)]` [`drive_rans_delta_visitor`] driver over [`DeltaOpVisitor`].

#[cfg(test)]
mod proptest_slicing;
mod visitors;

pub use visitors::{
    CENTROID_GAP_BYTE, MemberMotifDecodeOutcome, accumulate_record_column_counts,
    accumulate_record_column_counts_with_lut, decode_delta_record, decode_delta_record_with_lut,
    decode_frame_to_a3m_sliced_with_lut_into, decode_frame_to_a3m_with_lut_into,
    decode_frame_to_transitive_query_a3m_sliced_with_lut_into,
    decode_frame_to_transitive_query_a3m_with_lut_into, decode_record_to_a3m_into,
    decode_record_to_a3m_sliced_into, decode_record_to_a3m_sliced_with_lut_into,
    decode_record_to_a3m_with_lut_into, decode_record_to_aa_composition,
    decode_record_to_aa_composition_with_lut,
    decode_record_to_centroid_columns_prefix_with_lut_into,
    decode_record_to_centroid_columns_with_lut_into,
    decode_record_to_sequence_and_span_with_lut_into, decode_record_to_sequence_into,
    decode_record_to_sequence_or_preserve_span_with_lut_into,
    decode_record_to_sequence_with_lut_into,
    decode_record_to_transitive_query_a3m_sliced_with_lut_into,
    decode_record_to_transitive_query_a3m_with_lut_into,
};

use crate::rans::{RANS_L, RansDecoder, RansEncoder};
use crate::tables::{
    FrozenStaticCdfTables, OP_DEL, OP_INS, OP_MATCH, OP_SUB, StaticDecodeLutTables,
};
use core::ops::ControlFlow;
use pvault_core::delta::{CompactDeltaOp, CompactDeltaOpKind, DeltaOpArena};
use pvault_core::packed::{pack_residues_5bit_into, packed_5bit_byte_len};
use pvault_core::types::{
    AlignedCoreSpan, DeltaOp, EntropyBin, RawSeqEntry, Residue, SequenceDelta, SubRank,
};
use std::borrow::Cow;

/// Validated core rANS sequence delta payload (`>= 4` bytes) unwrapped from a `PVPACK11`
/// [`MemberFrameView`].
///
/// The private inner slice guarantees at compile time that every [`drive_rans_delta_visitor`]
/// entrypoint has unwrapped the `1..=5` byte overhang frame header first.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CoreDeltaBytes<'a>(&'a [u8]);

impl<'a> CoreDeltaBytes<'a> {
    #[inline]
    #[must_use]
    pub const fn as_bytes(&self) -> &'a [u8] {
        self.0
    }

    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.0.len()
    }

    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    #[inline]
    #[must_use]
    pub fn start_pos(&self) -> u16 {
        u16::from_le_bytes([self.0[0], self.0[1]])
    }

    #[inline]
    #[must_use]
    pub fn op_count(&self) -> u16 {
        u16::from_le_bytes([self.0[2], self.0[3]])
    }
}

/// Pre-packed 5-bit N- and C-terminal unaligned overhangs for zero-copy `PVPACK11` frame emission.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct PackedOverhangSlices<'a> {
    pub n_prefix_len: u16,
    pub n_prefix_5bit: &'a [u8],
    pub c_suffix_len: u16,
    pub c_suffix_5bit: &'a [u8],
}

impl PackedOverhangSlices<'_> {
    pub const EMPTY: Self = Self {
        n_prefix_len: 0,
        n_prefix_5bit: &[],
        c_suffix_len: 0,
        c_suffix_5bit: &[],
    };
}

/// Zero-copy parsed view over a `PVPACK11` member frame:
/// `[tag: u8][n_prefix_len LE (0|1|2 B)][c_suffix_len LE (0|1|2 B)][n_prefix_5bit][c_suffix_5bit][core_delta]`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct MemberFrameView<'a> {
    pub n_prefix_len: u16,
    pub c_suffix_len: u16,
    pub aligned_span: AlignedCoreSpan,
    pub n_prefix_5bit: &'a [u8],
    pub c_suffix_5bit: &'a [u8],
    pub core_delta: CoreDeltaBytes<'a>,
}

impl<'a> MemberFrameView<'a> {
    #[inline]
    fn read_overhang_len(bytes: &[u8], cursor: &mut usize, width_code: u8) -> anyhow::Result<u16> {
        match width_code {
            0 => Ok(0),
            1 => {
                let b = *bytes
                    .get(*cursor)
                    .ok_or_else(|| anyhow::anyhow!("Truncated 1-byte overhang length in frame"))?;
                *cursor += 1;
                Ok(u16::from(b))
            }
            2 => {
                let slice = bytes
                    .get(*cursor..*cursor + 2)
                    .ok_or_else(|| anyhow::anyhow!("Truncated 2-byte overhang length in frame"))?;
                *cursor += 2;
                Ok(u16::from_le_bytes([slice[0], slice[1]]))
            }
            _ => anyhow::bail!("Invalid overhang width code {width_code} in PVPACK11 frame tag"),
        }
    }

    /// Parses the `PVPACK11` frame header and slices `(n_prefix_5bit, c_suffix_5bit, core_delta)`
    /// without requiring an `expected_seq_len` bound (used by core-only projections).
    #[inline]
    pub fn parse_unbounded(bytes: &'a [u8]) -> anyhow::Result<Self> {
        let &tag = bytes
            .first()
            .ok_or_else(|| anyhow::anyhow!("Empty PVPACK11 member frame"))?;
        if (tag & 0xF0) != 0 {
            anyhow::bail!("Non-zero reserved bits in PVPACK11 frame tag 0x{tag:02X}");
        }
        let mut cursor = 1usize;
        let n_prefix_len = Self::read_overhang_len(bytes, &mut cursor, tag & 0x03)?;
        let c_suffix_len = Self::read_overhang_len(bytes, &mut cursor, (tag >> 2) & 0x03)?;
        let n_bytes = packed_5bit_byte_len(usize::from(n_prefix_len));
        let c_bytes = packed_5bit_byte_len(usize::from(c_suffix_len));

        let n_end = cursor
            .checked_add(n_bytes)
            .ok_or_else(|| anyhow::anyhow!("n_prefix_5bit offset overflow"))?;
        let c_end = n_end
            .checked_add(c_bytes)
            .ok_or_else(|| anyhow::anyhow!("c_suffix_5bit offset overflow"))?;
        let n_prefix_5bit = bytes
            .get(cursor..n_end)
            .ok_or_else(|| anyhow::anyhow!("Truncated n_prefix_5bit payload in PVPACK11 frame"))?;
        let c_suffix_5bit = bytes
            .get(n_end..c_end)
            .ok_or_else(|| anyhow::anyhow!("Truncated c_suffix_5bit payload in PVPACK11 frame"))?;
        let core_slice = bytes
            .get(c_end..)
            .ok_or_else(|| anyhow::anyhow!("Missing core delta payload in PVPACK11 frame"))?;
        if core_slice.len() < 4 {
            anyhow::bail!(
                "Core delta payload too short (< 4 bytes, got {})",
                core_slice.len()
            );
        }
        Ok(Self {
            n_prefix_len,
            c_suffix_len,
            aligned_span: AlignedCoreSpan {
                start_1based: n_prefix_len.saturating_add(1),
                end_1based: 0,
            },
            n_prefix_5bit,
            c_suffix_5bit,
            core_delta: CoreDeltaBytes(core_slice),
        })
    }

    /// Parses a `PVPACK11` member frame against its expected full-length residue count
    /// `expected_seq_len`, validating `n_prefix_len + c_suffix_len <= expected_seq_len` and
    /// computing `aligned_span` in $O(1)$.
    #[inline]
    pub fn parse(bytes: &'a [u8], expected_seq_len: u16) -> anyhow::Result<Self> {
        let mut frame = Self::parse_unbounded(bytes)?;
        let overhang_sum = u32::from(frame.n_prefix_len) + u32::from(frame.c_suffix_len);
        if overhang_sum > u32::from(expected_seq_len) {
            anyhow::bail!(
                "Overhang lengths ({} + {} = {}) exceed expected_seq_len {}",
                frame.n_prefix_len,
                frame.c_suffix_len,
                overhang_sum,
                expected_seq_len
            );
        }
        let core_len = expected_seq_len - frame.n_prefix_len - frame.c_suffix_len;
        frame.aligned_span = if core_len == 0 {
            AlignedCoreSpan {
                start_1based: 0,
                end_1based: 0,
            }
        } else {
            AlignedCoreSpan {
                start_1based: frame.n_prefix_len + 1,
                end_1based: expected_seq_len - frame.c_suffix_len,
            }
        };
        Ok(frame)
    }
}

#[inline]
const fn overhang_width_code(len: u16) -> u8 {
    if len == 0 {
        0
    } else if len <= 0x00FF {
        1
    } else {
        2
    }
}

#[inline]
#[expect(
    clippy::cast_possible_truncation,
    reason = "len <= 0x00FF branch fits losslessly in u8"
)]
fn write_overhang_header(n_prefix_len: u16, c_suffix_len: u16, out: &mut Vec<u8>) {
    let n_code = overhang_width_code(n_prefix_len);
    let c_code = overhang_width_code(c_suffix_len);
    out.push(n_code | (c_code << 2));
    match n_code {
        1 => out.push(n_prefix_len as u8),
        2 => out.extend_from_slice(&n_prefix_len.to_le_bytes()),
        _ => {}
    }
    match c_code {
        1 => out.push(c_suffix_len as u8),
        2 => out.extend_from_slice(&c_suffix_len.to_le_bytes()),
        _ => {}
    }
}

/// Writes the `1..=5 B` `PVPACK11` overhang header and pre-packed 5-bit overhang slices into `out`.
#[inline]
pub fn try_write_packed_member_frame_prefix(
    overhangs: PackedOverhangSlices<'_>,
    out: &mut Vec<u8>,
) -> anyhow::Result<()> {
    let expected_n = packed_5bit_byte_len(usize::from(overhangs.n_prefix_len));
    let expected_c = packed_5bit_byte_len(usize::from(overhangs.c_suffix_len));
    if overhangs.n_prefix_5bit.len() != expected_n {
        anyhow::bail!(
            "n_prefix_5bit byte length {} != expected {} for {} residues",
            overhangs.n_prefix_5bit.len(),
            expected_n,
            overhangs.n_prefix_len
        );
    }
    if overhangs.c_suffix_5bit.len() != expected_c {
        anyhow::bail!(
            "c_suffix_5bit byte length {} != expected {} for {} residues",
            overhangs.c_suffix_5bit.len(),
            expected_c,
            overhangs.c_suffix_len
        );
    }
    write_overhang_header(overhangs.n_prefix_len, overhangs.c_suffix_len, out);
    if !overhangs.n_prefix_5bit.is_empty() {
        out.extend_from_slice(overhangs.n_prefix_5bit);
    }
    if !overhangs.c_suffix_5bit.is_empty() {
        out.extend_from_slice(overhangs.c_suffix_5bit);
    }
    Ok(())
}

/// Writes the `1..=5 B` `PVPACK11` overhang header and packs `n_prefix` and `c_suffix` directly
/// into `out` without intermediate heap allocations.
#[inline]
pub fn try_write_unpacked_member_frame_prefix(
    n_prefix: &[Residue],
    c_suffix: &[Residue],
    out: &mut Vec<u8>,
) -> anyhow::Result<()> {
    let n_len = u16::try_from(n_prefix.len())
        .map_err(|_| anyhow::anyhow!("n_prefix length {} exceeds u16::MAX", n_prefix.len()))?;
    let c_len = u16::try_from(c_suffix.len())
        .map_err(|_| anyhow::anyhow!("c_suffix length {} exceeds u16::MAX", c_suffix.len()))?;
    write_overhang_header(n_len, c_len, out);
    let n_bytes = packed_5bit_byte_len(n_prefix.len());
    if n_bytes > 0 {
        let base = out.len();
        out.resize(base + n_bytes, 0);
        pack_residues_5bit_into(n_prefix, &mut out[base..base + n_bytes]);
    }
    let c_bytes = packed_5bit_byte_len(c_suffix.len());
    if c_bytes > 0 {
        let base = out.len();
        out.resize(base + c_bytes, 0);
        pack_residues_5bit_into(c_suffix, &mut out[base..base + c_bytes]);
    }
    Ok(())
}

/// Resolves the 12-bit rANS decode slot lookup tables for `tables`, borrowing the process-wide
/// static singleton when `tables` matches [`FrozenStaticCdfTables::default_biological_ref`].
#[inline]
#[must_use]
pub fn resolve_decode_luts(tables: &FrozenStaticCdfTables) -> Cow<'static, StaticDecodeLutTables> {
    let default_tables = FrozenStaticCdfTables::default_biological_ref();
    if std::ptr::eq(tables, default_tables) || tables == default_tables {
        Cow::Borrowed(FrozenStaticCdfTables::default_decode_luts())
    } else {
        Cow::Owned(*tables.build_decode_luts())
    }
}

/// Shared biological context and precomputed 12-bit rANS decode LUTs for zero-allocation record decoding.
#[derive(Copy, Clone, Debug)]
pub struct DeltaDecodeContext<'a> {
    pub tables: &'a FrozenStaticCdfTables,
    pub luts: &'a StaticDecodeLutTables,
    pub centroid: &'a [Residue],
    pub col_entropy_bins: &'a [EntropyBin],
    pub pct_id_to_centroid: u8,
}

impl<'a> DeltaDecodeContext<'a> {
    #[inline]
    #[must_use]
    pub const fn new(
        tables: &'a FrozenStaticCdfTables,
        luts: &'a StaticDecodeLutTables,
        centroid: &'a [Residue],
        col_entropy_bins: &'a [EntropyBin],
        pct_id_to_centroid: u8,
    ) -> Self {
        Self {
            tables,
            luts,
            centroid,
            col_entropy_bins,
            pct_id_to_centroid,
        }
    }
}

#[derive(Copy, Clone, Debug)]
struct OpMeta {
    c_pos: u32,
    op_idx: u32,
    payload_off: u32,
    run_len: u16,
    prev_op: u8,
    op_tag: u8,
}

const _: () = assert!(core::mem::size_of::<OpMeta>() == 16);

#[inline]
fn sub_rank_from_sym(sym: usize) -> anyhow::Result<SubRank> {
    u8::try_from(sym)
        .ok()
        .and_then(SubRank::from_u8)
        .ok_or_else(|| anyhow::anyhow!("Invalid SubRank symbol {sym}"))
}

#[inline]
fn residue_from_sym(sym: usize) -> anyhow::Result<Residue> {
    u8::try_from(sym)
        .ok()
        .and_then(Residue::from_u8)
        .ok_or_else(|| anyhow::anyhow!("Invalid Residue symbol {sym}"))
}

/// Zero-cost monomorphized visitor trait for single-pass forward rANS delta decoding.
pub trait DeltaOpVisitor {
    /// Invoked once after parsing `(start_pos, op_count)` from the 4-byte record header and before
    /// initializing the rANS decoder. Returns `ControlFlow::Break(())` if no rANS operations need to be decoded.
    fn on_header(
        &mut self,
        start_pos: usize,
        op_count: usize,
        c_len: usize,
    ) -> anyhow::Result<ControlFlow<()>>;

    /// Invoked before decoding the next operation at `c_pos`. Returning `ControlFlow::Break(())`
    /// terminates the rANS decode loop early (used by `SlicedA3mVisitor` once `c_pos >= win.end`).
    #[inline]
    fn should_continue(&mut self, _c_pos: usize) -> ControlFlow<()> {
        ControlFlow::Continue(())
    }

    /// Invoked on `OP_MATCH` spanning centroid columns `[c_pos..c_pos + run_len)`.
    fn on_match(
        &mut self,
        c_pos: usize,
        run_len: usize,
        centroid: &[Residue],
    ) -> anyhow::Result<()>;

    /// Invoked at the start of an `OP_SUB` run of length `run_len` starting at `c_pos`.
    #[inline]
    fn on_sub_start(&mut self, _c_pos: usize, _run_len: usize) -> anyhow::Result<()> {
        Ok(())
    }

    /// Resolves the reference centroid residue at `col` for `OP_SUB` rANS context lookup.
    #[inline]
    fn resolve_sub_ref(&self, col: usize, centroid: &[Residue]) -> anyhow::Result<Residue> {
        centroid
            .get(col)
            .copied()
            .ok_or_else(|| anyhow::anyhow!("Sub out of bounds"))
    }

    /// Invoked for each substituted column `col` in an `OP_SUB` run.
    fn on_sub_step(&mut self, col: usize, ref_aa: Residue, rank: SubRank) -> anyhow::Result<()>;

    /// Invoked at the end of an `OP_SUB` run.
    #[inline]
    fn on_sub_end(&mut self) {}

    /// Invoked at the start of an `OP_INS` run of length `run_len` anchored at `c_pos`.
    #[inline]
    fn on_ins_start(&mut self, _c_pos: usize, _run_len: usize) -> anyhow::Result<()> {
        Ok(())
    }

    /// Invoked for each inserted residue `ins_aa` in an `OP_INS` run anchored at `c_pos`.
    fn on_ins_step(&mut self, c_pos: usize, ins_aa: Residue) -> anyhow::Result<()>;

    /// Invoked at the end of an `OP_INS` run.
    #[inline]
    fn on_ins_end(&mut self) {}

    /// Invoked on `OP_DEL` spanning centroid columns `[c_pos..c_pos + run_len)`.
    fn on_del(&mut self, c_pos: usize, run_len: usize, c_len: usize) -> anyhow::Result<()>;

    /// Invoked once after the rANS operation loop finishes at `final_c_pos`.
    #[inline]
    fn on_finish(&mut self, _final_c_pos: usize, _c_len: usize) -> anyhow::Result<()> {
        Ok(())
    }
}

/// Drives any [`DeltaOpVisitor`] over an unwrapped [`CoreDeltaBytes`] payload in a single monomorphized forward pass (`0 -> L-1`).
#[expect(
    clippy::inline_always,
    reason = "monomorphize hot rANS visitor state machine into each specialized decoder"
)]
#[inline(always)]
pub fn drive_rans_delta_visitor<V: DeltaOpVisitor>(
    ctx: &DeltaDecodeContext<'_>,
    core_delta: CoreDeltaBytes<'_>,
    visitor: &mut V,
) -> anyhow::Result<()> {
    let record = core_delta.as_bytes();
    if record.len() < 4 {
        anyhow::bail!("Delta record too short (< 4 bytes)");
    }
    let start_pos = u16::from_le_bytes([record[0], record[1]]) as usize;
    let op_count = u16::from_le_bytes([record[2], record[3]]) as usize;
    let centroid = ctx.centroid;
    let c_len = centroid.len();

    if visitor.on_header(start_pos, op_count, c_len)?.is_break() {
        return visitor.on_finish(start_pos, c_len);
    }

    let mut c_pos = start_pos;
    if op_count > 0 && visitor.should_continue(c_pos).is_continue() {
        let tables = ctx.tables;
        let luts = ctx.luts;
        let col_entropy_bins = ctx.col_entropy_bins;
        let id_bucket = RawSeqEntry::pct_id_to_bucket(ctx.pct_id_to_centroid);
        let mut dec = RansDecoder::new(&record[4..])?;
        let mut varint_tail = record.len();
        let mut prev_op = OP_MATCH;

        for _ in 0..op_count {
            if visitor.should_continue(c_pos).is_break() {
                break;
            }
            let (op_tag, run_len) = decode_next_op_header(
                &mut dec,
                tables,
                luts,
                prev_op,
                id_bucket,
                record,
                &mut varint_tail,
            )?;

            match op_tag {
                OP_MATCH => {
                    visitor.on_match(c_pos, run_len, centroid)?;
                    c_pos += run_len;
                }
                OP_SUB => {
                    visitor.on_sub_start(c_pos, run_len)?;
                    for _ in 0..run_len {
                        if visitor.should_continue(c_pos).is_break() {
                            break;
                        }
                        let ref_aa = visitor.resolve_sub_ref(c_pos, centroid)?;
                        let ent_bin = col_entropy_bins
                            .get(c_pos)
                            .copied()
                            .unwrap_or(EntropyBin::Conserved)
                            .as_u8() as usize;
                        let aa_idx = ref_aa.as_usize();
                        let rank_sym = dec.get_with_lut(
                            &tables.cdf_sub_rank[aa_idx][ent_bin],
                            &luts.lut_sub_rank[aa_idx][ent_bin],
                        )?;
                        let rank = sub_rank_from_sym(rank_sym)?;
                        visitor.on_sub_step(c_pos, ref_aa, rank)?;
                        c_pos += 1;
                    }
                    visitor.on_sub_end();
                }
                OP_INS => {
                    visitor.on_ins_start(c_pos, run_len)?;
                    let mut prev_aa = if c_pos > 0 {
                        centroid.get(c_pos - 1).copied().unwrap_or(Residue::A)
                    } else {
                        centroid.first().copied().unwrap_or(Residue::A)
                    };
                    for _ in 0..run_len {
                        let prev_idx = prev_aa.as_usize();
                        let aa_sym = dec.get_with_lut(
                            &tables.cdf_ins_aa[prev_idx],
                            &luts.lut_ins_aa[prev_idx],
                        )?;
                        let res = residue_from_sym(aa_sym)?;
                        visitor.on_ins_step(c_pos, res)?;
                        prev_aa = res;
                    }
                    visitor.on_ins_end();
                }
                OP_DEL => {
                    visitor.on_del(c_pos, run_len, c_len)?;
                    c_pos += run_len;
                }
                _ => anyhow::bail!("Invalid op_tag {op_tag}"),
            }

            prev_op = op_tag;
        }
    }

    visitor.on_finish(c_pos, c_len)
}

#[inline]
fn decode_next_op_header(
    dec: &mut RansDecoder<'_>,
    tables: &FrozenStaticCdfTables,
    luts: &StaticDecodeLutTables,
    prev_op: usize,
    id_bucket: usize,
    record: &[u8],
    varint_tail: &mut usize,
) -> anyhow::Result<(usize, usize)> {
    let op_tag = dec.get_with_lut(
        &tables.cdf_op_transition[prev_op][id_bucket],
        &luts.lut_op_transition[prev_op][id_bucket],
    )?;
    let len_sym = dec.get_with_lut(
        &tables.cdf_run_len[op_tag][id_bucket],
        &luts.lut_run_len[op_tag][id_bucket],
    )?;
    let run_len = if len_sym == 63 {
        let excess = read_varint_u16_from_tail(record, varint_tail)?;
        63usize + (excess as usize)
    } else {
        len_sym + 1
    };
    Ok((op_tag, run_len))
}

/// Encodes a single `SequenceDelta` (`(u16, &[DeltaOp])`) into a self-contained, headerless
/// rANS record:
/// `[start_pos_on_centroid: u16 LE][op_count: u16 LE][rANS bitstream][reversed overflow varints]`
#[must_use]
pub fn encode_delta_record(
    tables: &FrozenStaticCdfTables,
    centroid: &[Residue],
    col_entropy_bins: &[EntropyBin],
    pct_id_to_centroid: u8,
    delta: &SequenceDelta,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(16 + delta.ops.len() * 2);
    encode_delta_record_into(
        tables,
        centroid,
        col_entropy_bins,
        pct_id_to_centroid,
        delta,
        &mut out,
    );
    out
}

/// Fallible counterpart to [`encode_delta_record`] returning `Err` if emitted rANS operations
/// exceed `u16::MAX` (`65,535`, `INV-DELTA-RUN-CHUNK-65535`).
pub fn try_encode_delta_record(
    tables: &FrozenStaticCdfTables,
    centroid: &[Residue],
    col_entropy_bins: &[EntropyBin],
    pct_id_to_centroid: u8,
    delta: &SequenceDelta,
) -> anyhow::Result<Vec<u8>> {
    let mut out = Vec::with_capacity(16 + delta.ops.len() * 2);
    try_encode_delta_record_into(
        tables,
        centroid,
        col_entropy_bins,
        pct_id_to_centroid,
        delta,
        &mut out,
    )?;
    Ok(out)
}

/// Reusable per-worker scratch buffers for zero-allocation rANS delta encoding.
#[derive(Clone, Debug, Default)]
pub struct DeltaEncodeScratch {
    metas: Vec<OpMeta>,
    overflow_rev: Vec<u8>,
    words_rev: Vec<u16>,
}

impl DeltaEncodeScratch {
    #[inline]
    #[must_use]
    pub fn with_capacity(op_cap: usize) -> Self {
        Self {
            metas: Vec::with_capacity(op_cap),
            overflow_rev: Vec::with_capacity(16),
            words_rev: Vec::with_capacity(op_cap * 2),
        }
    }
}

/// Borrowed biological context for encoding a sequence delta against its cluster centroid.
#[derive(Copy, Clone, Debug)]
pub struct DeltaEncodeContext<'a> {
    pub tables: &'a FrozenStaticCdfTables,
    pub centroid: &'a [Residue],
    pub col_entropy_bins: &'a [EntropyBin],
    pub pct_id_to_centroid: u8,
}

#[cold]
#[expect(
    clippy::cast_possible_truncation,
    reason = "chunk <= u16::MAX fits in u16"
)]
fn push_chunked_payload_metas_slow(
    scratch: &mut DeltaEncodeScratch,
    op_idx: u32,
    op_tag: u8,
    total_len: usize,
    advance_c_pos: bool,
    c_pos: &mut u32,
    prev_op: &mut u8,
) {
    let mut off = 0usize;
    while off < total_len {
        let chunk = (total_len - off).min(usize::from(u16::MAX));
        let run_len = chunk as u16;
        if run_len >= 63 {
            write_varint_u16_rev(&mut scratch.overflow_rev, run_len - 63);
        }
        scratch.metas.push(OpMeta {
            c_pos: *c_pos,
            op_idx,
            payload_off: u32::try_from(off).unwrap_or(u32::MAX),
            run_len,
            prev_op: *prev_op,
            op_tag,
        });
        if advance_c_pos {
            *c_pos = c_pos.saturating_add(u32::from(run_len));
        }
        off += chunk;
        *prev_op = op_tag;
    }
}

#[inline]
fn push_chunked_payload_metas(
    scratch: &mut DeltaEncodeScratch,
    op_idx: u32,
    op_tag: u8,
    total_len: usize,
    advance_c_pos: bool,
    c_pos: &mut u32,
    prev_op: &mut u8,
) {
    if total_len == 0 {
        return;
    }
    if let Ok(run_len) = u16::try_from(total_len) {
        if run_len >= 63 {
            write_varint_u16_rev(&mut scratch.overflow_rev, run_len - 63);
        }
        scratch.metas.push(OpMeta {
            c_pos: *c_pos,
            op_idx,
            payload_off: 0,
            run_len,
            prev_op: *prev_op,
            op_tag,
        });
        if advance_c_pos {
            *c_pos = c_pos.saturating_add(u32::from(run_len));
        }
        *prev_op = op_tag;
        return;
    }
    push_chunked_payload_metas_slow(
        scratch,
        op_idx,
        op_tag,
        total_len,
        advance_c_pos,
        c_pos,
        prev_op,
    );
}

#[inline]
#[expect(
    clippy::cast_possible_truncation,
    reason = "OP_* constants are 0..=3 (fit in u8)"
)]
fn populate_op_metas(start_pos: u16, ops: &[DeltaOp], scratch: &mut DeltaEncodeScratch) {
    scratch.metas.clear();
    scratch.overflow_rev.clear();
    scratch.words_rev.clear();
    let mut prev_op = OP_MATCH as u8;
    let mut c_pos = u32::from(start_pos);

    for (idx, op) in ops.iter().enumerate() {
        let op_idx = u32::try_from(idx).unwrap_or(u32::MAX);
        match op {
            DeltaOp::Match { len } => {
                let run_len = len.get();
                let op_tag = OP_MATCH as u8;
                if run_len >= 63 {
                    write_varint_u16_rev(&mut scratch.overflow_rev, run_len - 63);
                }
                scratch.metas.push(OpMeta {
                    c_pos,
                    op_idx,
                    payload_off: 0,
                    run_len,
                    prev_op,
                    op_tag,
                });
                c_pos = c_pos.saturating_add(u32::from(run_len));
                prev_op = op_tag;
            }
            DeltaOp::Delete { len } => {
                let run_len = len.get();
                let op_tag = OP_DEL as u8;
                if run_len >= 63 {
                    write_varint_u16_rev(&mut scratch.overflow_rev, run_len - 63);
                }
                scratch.metas.push(OpMeta {
                    c_pos,
                    op_idx,
                    payload_off: 0,
                    run_len,
                    prev_op,
                    op_tag,
                });
                c_pos = c_pos.saturating_add(u32::from(run_len));
                prev_op = op_tag;
            }
            DeltaOp::Substitute { ranks } => {
                push_chunked_payload_metas(
                    scratch,
                    op_idx,
                    OP_SUB as u8,
                    ranks.len(),
                    true,
                    &mut c_pos,
                    &mut prev_op,
                );
            }
            DeltaOp::Insert { residues } => {
                push_chunked_payload_metas(
                    scratch,
                    op_idx,
                    OP_INS as u8,
                    residues.len(),
                    false,
                    &mut c_pos,
                    &mut prev_op,
                );
            }
        }
    }
}

#[inline]
fn encode_populated_metas_into(
    ctx: &DeltaEncodeContext<'_>,
    ops: &[DeltaOp],
    scratch: &mut DeltaEncodeScratch,
    out: &mut Vec<u8>,
) {
    let id_bucket = RawSeqEntry::pct_id_to_bucket(ctx.pct_id_to_centroid);
    let tables = ctx.tables;
    let centroid = ctx.centroid;
    let col_entropy_bins = ctx.col_entropy_bins;
    let mut state = RANS_L;
    let words_rev = &mut scratch.words_rev;

    for meta in scratch.metas.iter().rev() {
        let op_tag = usize::from(meta.op_tag);
        let prev_op = usize::from(meta.prev_op);
        let base_c_pos = meta.c_pos as usize;
        let run_len = usize::from(meta.run_len);

        match &ops[meta.op_idx as usize] {
            DeltaOp::Match { .. } | DeltaOp::Delete { .. } => {}
            DeltaOp::Substitute { ranks } => {
                let pay_off = meta.payload_off as usize;
                let sub_slice = &ranks[pay_off..pay_off + run_len];
                for (k, &rank) in sub_slice.iter().enumerate().rev() {
                    let pos = base_c_pos + k;
                    let ref_aa = centroid.get(pos).copied().unwrap_or(Residue::A);
                    let ent_bin = col_entropy_bins
                        .get(pos)
                        .copied()
                        .unwrap_or(EntropyBin::Conserved)
                        .as_u8() as usize;
                    let model = &tables.cdf_sub_rank[ref_aa.as_usize()][ent_bin];
                    RansEncoder::put_with_scratch(&mut state, words_rev, model, rank.as_usize());
                }
            }
            DeltaOp::Insert { residues } => {
                let pay_off = meta.payload_off as usize;
                let ins_slice = &residues[pay_off..pay_off + run_len];
                let anchor_aa = if base_c_pos > 0 {
                    centroid.get(base_c_pos - 1).copied().unwrap_or(Residue::A)
                } else {
                    centroid.first().copied().unwrap_or(Residue::A)
                };
                for (k, &res) in ins_slice.iter().enumerate().rev() {
                    let prev_aa = if k == 0 { anchor_aa } else { ins_slice[k - 1] };
                    let model = &tables.cdf_ins_aa[prev_aa.as_usize()];
                    RansEncoder::put_with_scratch(&mut state, words_rev, model, res.as_usize());
                }
            }
        }

        let len_sym = if meta.run_len >= 63 { 63 } else { run_len - 1 };
        RansEncoder::put_with_scratch(
            &mut state,
            words_rev,
            &tables.cdf_run_len[op_tag][id_bucket],
            len_sym,
        );
        RansEncoder::put_with_scratch(
            &mut state,
            words_rev,
            &tables.cdf_op_transition[prev_op][id_bucket],
            op_tag,
        );
    }

    RansEncoder::finish_scratch_into(state, words_rev, out);
    if !scratch.overflow_rev.is_empty() {
        for &b in scratch.overflow_rev.iter().rev() {
            out.push(b);
        }
    }
}

fn try_encode_core_delta_ops_with_scratch(
    ctx: &DeltaEncodeContext<'_>,
    start_pos: u16,
    ops: &[DeltaOp],
    scratch: &mut DeltaEncodeScratch,
    out: &mut Vec<u8>,
) -> anyhow::Result<()> {
    if ops.is_empty() {
        out.extend_from_slice(&start_pos.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        return Ok(());
    }
    populate_op_metas(start_pos, ops, scratch);
    let op_count = u16::try_from(scratch.metas.len()).map_err(|_| {
        anyhow::anyhow!(
            "Encoded delta operation count {} exceeds u16::MAX",
            scratch.metas.len()
        )
    })?;
    out.extend_from_slice(&start_pos.to_le_bytes());
    out.extend_from_slice(&op_count.to_le_bytes());
    if op_count == 0 {
        return Ok(());
    }
    encode_populated_metas_into(ctx, ops, scratch, out);
    Ok(())
}

fn encode_core_delta_ops_with_scratch(
    ctx: &DeltaEncodeContext<'_>,
    start_pos: u16,
    ops: &[DeltaOp],
    scratch: &mut DeltaEncodeScratch,
    out: &mut Vec<u8>,
) {
    if ops.is_empty() {
        out.extend_from_slice(&start_pos.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        return;
    }
    populate_op_metas(start_pos, ops, scratch);
    let op_count = if let Ok(c) = u16::try_from(scratch.metas.len()) {
        c
    } else {
        scratch.metas.truncate(usize::from(u16::MAX));
        scratch.overflow_rev.clear();
        for meta in &scratch.metas {
            if meta.run_len >= 63 {
                write_varint_u16_rev(&mut scratch.overflow_rev, meta.run_len - 63);
            }
        }
        u16::MAX
    };
    out.extend_from_slice(&start_pos.to_le_bytes());
    out.extend_from_slice(&op_count.to_le_bytes());
    if op_count == 0 {
        return;
    }
    encode_populated_metas_into(ctx, ops, scratch, out);
}

/// Fallible encoder for a 0-overhang `PVPACK11` member frame starting at `start_pos`, returning
/// `Err` if the chunk-expanded operation count exceeds `u16::MAX` (`65,535`, `INV-DELTA-RUN-CHUNK-65535`).
pub fn try_encode_delta_ops_with_scratch(
    ctx: &DeltaEncodeContext<'_>,
    start_pos: u16,
    ops: &[DeltaOp],
    scratch: &mut DeltaEncodeScratch,
    out: &mut Vec<u8>,
) -> anyhow::Result<()> {
    let base_len = out.len();
    out.push(0x00);
    if let Err(err) = try_encode_core_delta_ops_with_scratch(ctx, start_pos, ops, scratch, out) {
        out.truncate(base_len);
        return Err(err);
    }
    Ok(())
}

/// Encodes a 0-overhang `PVPACK11` member frame starting at `start_pos` into `out` using reusable
/// `scratch` buffers (`0` heap allocations once `scratch` is warmed up).
pub fn encode_delta_ops_with_scratch(
    ctx: &DeltaEncodeContext<'_>,
    start_pos: u16,
    ops: &[DeltaOp],
    scratch: &mut DeltaEncodeScratch,
    out: &mut Vec<u8>,
) {
    out.push(0x00);
    encode_core_delta_ops_with_scratch(ctx, start_pos, ops, scratch, out);
}

/// Fallible encoder for a full `PVPACK11` member frame with unpacked N- and C-terminal overhangs.
pub fn try_encode_member_frame_with_scratch(
    ctx: &DeltaEncodeContext<'_>,
    n_prefix: &[Residue],
    c_suffix: &[Residue],
    delta: &SequenceDelta,
    scratch: &mut DeltaEncodeScratch,
    out: &mut Vec<u8>,
) -> anyhow::Result<()> {
    let base_len = out.len();
    if let Err(err) =
        try_write_unpacked_member_frame_prefix(n_prefix, c_suffix, out).and_then(|()| {
            try_encode_core_delta_ops_with_scratch(ctx, delta.start_pos, &delta.ops, scratch, out)
        })
    {
        out.truncate(base_len);
        return Err(err);
    }
    Ok(())
}

/// Convenience allocator-backed encoder for a full `PVPACK11` member frame with unpacked overhangs.
pub fn encode_member_frame(
    tables: &FrozenStaticCdfTables,
    centroid: &[Residue],
    col_entropy_bins: &[EntropyBin],
    pct_id_to_centroid: u8,
    n_prefix: &[Residue],
    c_suffix: &[Residue],
    delta: &SequenceDelta,
) -> anyhow::Result<Vec<u8>> {
    let mut scratch = DeltaEncodeScratch::with_capacity(delta.ops.len());
    let mut out = Vec::with_capacity(
        16 + packed_5bit_byte_len(n_prefix.len())
            + packed_5bit_byte_len(c_suffix.len())
            + delta.ops.len() * 2,
    );
    try_encode_member_frame_with_scratch(
        &DeltaEncodeContext {
            tables,
            centroid,
            col_entropy_bins,
            pct_id_to_centroid,
        },
        n_prefix,
        c_suffix,
        delta,
        &mut scratch,
        &mut out,
    )?;
    Ok(out)
}

/// Fallible encoder for a full `PVPACK11` member frame from pre-packed 5-bit overhangs and
/// `CompactDeltaOp` slices (`INV-INGEST-W2-COMPACT-DELTA-1`).
pub fn try_encode_packed_compact_member_frame_with_scratch(
    ctx: &DeltaEncodeContext<'_>,
    overhangs: PackedOverhangSlices<'_>,
    start_pos: u16,
    ops: &[CompactDeltaOp],
    arena: &DeltaOpArena,
    scratch: &mut DeltaEncodeScratch,
    out: &mut Vec<u8>,
) -> anyhow::Result<()> {
    if u16::try_from(ops.len()).is_err() {
        anyhow::bail!(
            "Compact delta operation count {} exceeds u16::MAX",
            ops.len()
        );
    }
    try_write_packed_member_frame_prefix(overhangs, out)?;
    encode_core_compact_delta_ops_with_scratch(ctx, start_pos, ops, arena, scratch, out);
    Ok(())
}

/// Fallible counterpart to [`encode_compact_delta_ops_with_scratch`], returning `Err` if
/// `ops.len() > 65,535` (`INV-DELTA-RUN-CHUNK-65535`).
pub fn try_encode_compact_delta_ops_with_scratch(
    ctx: &DeltaEncodeContext<'_>,
    start_pos: u16,
    ops: &[CompactDeltaOp],
    arena: &DeltaOpArena,
    scratch: &mut DeltaEncodeScratch,
    out: &mut Vec<u8>,
) -> anyhow::Result<()> {
    try_encode_packed_compact_member_frame_with_scratch(
        ctx,
        PackedOverhangSlices::EMPTY,
        start_pos,
        ops,
        arena,
        scratch,
        out,
    )
}

/// Encodes a 0-overhang `PVPACK11` member frame of `CompactDeltaOp`s backed by `arena` into `out`
/// using reusable `scratch` buffers with zero `OpMeta` pre-pass (`INV-INGEST-W2-COMPACT-DELTA-1`).
pub fn encode_compact_delta_ops_with_scratch(
    ctx: &DeltaEncodeContext<'_>,
    start_pos: u16,
    ops: &[CompactDeltaOp],
    arena: &DeltaOpArena,
    scratch: &mut DeltaEncodeScratch,
    out: &mut Vec<u8>,
) {
    out.push(0x00);
    encode_core_compact_delta_ops_with_scratch(ctx, start_pos, ops, arena, scratch, out);
}

fn encode_core_compact_delta_ops_with_scratch(
    ctx: &DeltaEncodeContext<'_>,
    start_pos: u16,
    ops: &[CompactDeltaOp],
    arena: &DeltaOpArena,
    scratch: &mut DeltaEncodeScratch,
    out: &mut Vec<u8>,
) {
    let op_count = u16::try_from(ops.len()).unwrap_or(u16::MAX);
    let ops = &ops[..usize::from(op_count)];
    out.extend_from_slice(&start_pos.to_le_bytes());
    out.extend_from_slice(&op_count.to_le_bytes());

    if op_count == 0 {
        return;
    }

    let id_bucket = RawSeqEntry::pct_id_to_bucket(ctx.pct_id_to_centroid);
    scratch.overflow_rev.clear();
    scratch.words_rev.clear();

    let tables = ctx.tables;
    let centroid = ctx.centroid;
    let col_entropy_bins = ctx.col_entropy_bins;
    let mut state = RANS_L;
    let words_rev = &mut scratch.words_rev;

    for op in ops.iter().rev() {
        let op_tag = op.kind.as_usize();
        let prev_op = op.prev_op.as_usize();
        let run_len = op.run_len.get();
        let base_c_pos = usize::from(op.c_pos);

        if op.kind == CompactDeltaOpKind::Substitute {
            let pay_start = op.payload_offset as usize;
            let ranks = &arena.sub_ranks[pay_start..pay_start + usize::from(run_len)];
            for (k, &rank) in ranks.iter().enumerate().rev() {
                let pos = base_c_pos + k;
                let ref_aa = centroid.get(pos).copied().unwrap_or(Residue::A);
                let ent_bin = col_entropy_bins
                    .get(pos)
                    .copied()
                    .unwrap_or(EntropyBin::Conserved)
                    .as_u8() as usize;
                let model = &tables.cdf_sub_rank[ref_aa.as_usize()][ent_bin];
                RansEncoder::put_with_scratch(&mut state, words_rev, model, rank.as_usize());
            }
        } else if op.kind == CompactDeltaOpKind::Insert {
            let pay_start = op.payload_offset as usize;
            let residues = &arena.ins_residues[pay_start..pay_start + usize::from(run_len)];
            let anchor_aa = if base_c_pos > 0 {
                centroid.get(base_c_pos - 1).copied().unwrap_or(Residue::A)
            } else {
                centroid.first().copied().unwrap_or(Residue::A)
            };
            for (k, &res) in residues.iter().enumerate().rev() {
                let prev_aa = if k == 0 { anchor_aa } else { residues[k - 1] };
                let model = &tables.cdf_ins_aa[prev_aa.as_usize()];
                RansEncoder::put_with_scratch(&mut state, words_rev, model, res.as_usize());
            }
        }

        let len_sym = if run_len >= 63 {
            63
        } else {
            (run_len - 1) as usize
        };
        RansEncoder::put_with_scratch(
            &mut state,
            words_rev,
            &tables.cdf_run_len[op_tag][id_bucket],
            len_sym,
        );
        RansEncoder::put_with_scratch(
            &mut state,
            words_rev,
            &tables.cdf_op_transition[prev_op][id_bucket],
            op_tag,
        );
    }

    RansEncoder::finish_scratch_into(state, words_rev, out);
    for op in ops {
        let run_len = op.run_len.get();
        if run_len >= 63 {
            write_varint_u16_rev(&mut scratch.overflow_rev, run_len - 63);
        }
    }
    if !scratch.overflow_rev.is_empty() {
        for &b in scratch.overflow_rev.iter().rev() {
            out.push(b);
        }
    }
}

/// Appends the encoded rANS record for `delta` into `out` using reusable `scratch` buffers.
#[inline]
pub fn encode_delta_record_with_scratch(
    tables: &FrozenStaticCdfTables,
    centroid: &[Residue],
    col_entropy_bins: &[EntropyBin],
    pct_id_to_centroid: u8,
    delta: &SequenceDelta,
    scratch: &mut DeltaEncodeScratch,
    out: &mut Vec<u8>,
) {
    encode_delta_ops_with_scratch(
        &DeltaEncodeContext {
            tables,
            centroid,
            col_entropy_bins,
            pct_id_to_centroid,
        },
        delta.start_pos,
        &delta.ops,
        scratch,
        out,
    );
}

/// Fallible counterpart to [`encode_delta_record_with_scratch`], returning `Err` if emitted rANS
/// operations exceed `u16::MAX` (`65,535`, `INV-DELTA-RUN-CHUNK-65535`).
#[inline]
pub fn try_encode_delta_record_with_scratch(
    tables: &FrozenStaticCdfTables,
    centroid: &[Residue],
    col_entropy_bins: &[EntropyBin],
    pct_id_to_centroid: u8,
    delta: &SequenceDelta,
    scratch: &mut DeltaEncodeScratch,
    out: &mut Vec<u8>,
) -> anyhow::Result<()> {
    try_encode_delta_ops_with_scratch(
        &DeltaEncodeContext {
            tables,
            centroid,
            col_entropy_bins,
            pct_id_to_centroid,
        },
        delta.start_pos,
        &delta.ops,
        scratch,
        out,
    )
}

/// Appends the encoded rANS record for `delta` into `out`.
pub fn encode_delta_record_into(
    tables: &FrozenStaticCdfTables,
    centroid: &[Residue],
    col_entropy_bins: &[EntropyBin],
    pct_id_to_centroid: u8,
    delta: &SequenceDelta,
    out: &mut Vec<u8>,
) {
    let mut scratch = DeltaEncodeScratch::with_capacity(delta.ops.len());
    encode_delta_record_with_scratch(
        tables,
        centroid,
        col_entropy_bins,
        pct_id_to_centroid,
        delta,
        &mut scratch,
        out,
    );
}

/// Fallible counterpart to [`encode_delta_record_into`], returning `Err` if emitted rANS
/// operations exceed `u16::MAX` (`65,535`, `INV-DELTA-RUN-CHUNK-65535`).
pub fn try_encode_delta_record_into(
    tables: &FrozenStaticCdfTables,
    centroid: &[Residue],
    col_entropy_bins: &[EntropyBin],
    pct_id_to_centroid: u8,
    delta: &SequenceDelta,
    out: &mut Vec<u8>,
) -> anyhow::Result<()> {
    let mut scratch = DeltaEncodeScratch::with_capacity(delta.ops.len());
    try_encode_delta_record_with_scratch(
        tables,
        centroid,
        col_entropy_bins,
        pct_id_to_centroid,
        delta,
        &mut scratch,
        out,
    )
}

/// Baseline byte-aligned delta opcode encoding (used by benchmarks and compression ratio verification
/// to prove `pvault-codec` achieves `>= 2.0x` higher compression than raw byte-aligned opcodes).
#[must_use]
pub fn encode_byte_aligned_opcodes(delta: &SequenceDelta) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 + delta.ops.len() * 4);
    out.extend_from_slice(&delta.start_pos.to_le_bytes());
    let op_count = u16::try_from(delta.ops.len()).unwrap_or(u16::MAX);
    out.extend_from_slice(&op_count.to_le_bytes());
    for op in &delta.ops {
        match op {
            DeltaOp::Match { len } => {
                out.push(0);
                out.extend_from_slice(&len.get().to_le_bytes());
            }
            DeltaOp::Substitute { ranks } => {
                out.push(1);
                let r_len = u16::try_from(ranks.len()).unwrap_or(u16::MAX);
                out.extend_from_slice(&r_len.to_le_bytes());
                for &r in ranks {
                    out.push(r.as_u8());
                }
            }
            DeltaOp::Insert { residues } => {
                out.push(2);
                let i_len = u16::try_from(residues.len()).unwrap_or(u16::MAX);
                out.extend_from_slice(&i_len.to_le_bytes());
                for &res in residues {
                    out.push(res.as_u8());
                }
            }
            DeltaOp::Delete { len } => {
                out.push(3);
                out.extend_from_slice(&len.get().to_le_bytes());
            }
        }
    }
    out
}

/// Appends a backwards-readable LEB128 varint into `out_rev`.
#[inline]
#[expect(
    clippy::cast_possible_truncation,
    reason = "LEB128 varint encodes 7 bits per byte ((val & 0x7F) in 0..=127, and final val < 0x80)"
)]
pub fn write_varint_u16_rev(out_rev: &mut Vec<u8>, mut val: u16) {
    while val >= 0x80 {
        out_rev.push(((val as u8) & 0x7F) | 0x80);
        val >>= 7;
    }
    out_rev.push(val as u8);
}

/// Reads a backwards-encoded LEB128 `u16` varint from the tail of `record` (`*tail_cursor > 4`).
#[inline]
pub fn read_varint_u16_from_tail(record: &[u8], tail_cursor: &mut usize) -> anyhow::Result<u16> {
    let mut result: u16 = 0;
    let mut shift = 0u32;
    loop {
        if *tail_cursor <= 4 {
            anyhow::bail!("Overflow varint underrun in delta record");
        }
        *tail_cursor -= 1;
        let b = record[*tail_cursor];
        result |= u16::from(b & 0x7F) << shift;
        if (b & 0x80) == 0 {
            return Ok(result);
        }
        shift += 7;
        if shift > 16 {
            anyhow::bail!("Overflow varint exceeds u16");
        }
    }
}
