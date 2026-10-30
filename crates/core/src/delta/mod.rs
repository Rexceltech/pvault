//! Alignment-to-Delta Extractor, `.a3m` Linear Transcoder, and Two-Pointer Transitive
//! Alignment Composer (`pvault_core::delta`).
//!
//! Enforces:
//! - `Decode(C_k, Delta(C_k -> S_i)) == S_i` bit-for-bit across all 26 IUPAC residues.
//! - `Delta(C_k -> S_i)` transcodes directly into a valid `.a3m` row in a single linear O(L) pass.
//! - Stripping `-` and uppercasing inline insertions from any emitted `.a3m` row yields `S_i`.
//! - Transitive alignment composition `Delta(Q -> C_k) o Delta(C_k -> S_i)` runs in
//!   `O(L_Q + L_C + |Delta|)` time using a two-pointer state machine over the centroid axis.

mod a3m;

pub use a3m::{
    compose_delta, compute_alignment_stats, compute_delta_stats, decode_sequence,
    decode_sequence_into, extract_delta_from_a3m, strip_a3m_row, transcode_to_a3m,
    transcode_to_a3m_into,
};

use crate::blosum::encode_sub_rank;
use crate::simd::first_residue_mismatch_offset;
use crate::types::{CentroidPos, DeltaOp, EditZoneMask, Residue, SequenceDelta, SubRank};
use core::num::NonZeroU16;

/// 1-byte operation tag matching rANS transition symbol tags (`OP_MATCH = 0..=OP_DEL = 3`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum CompactDeltaOpKind {
    Match = 0,
    Substitute = 1,
    Insert = 2,
    Delete = 3,
}

impl CompactDeltaOpKind {
    #[inline]
    #[must_use]
    pub const fn as_usize(self) -> usize {
        self as usize
    }
}

/// 12-byte `Copy` descriptor for a run-length delta operation backed by a flat [`DeltaOpArena`].
///
/// Precomputes `c_pos` and `prev_op` during CIGAR decoding (`INV-INGEST-W2-COMPACT-DELTA-1`),
/// eliminating per-operation `Vec` heap allocations, `OpMeta` passes, and 4-way enum jump tables.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CompactDeltaOp {
    pub kind: CompactDeltaOpKind,
    pub prev_op: CompactDeltaOpKind,
    pub run_len: NonZeroU16,
    pub c_pos: CentroidPos,
    pub payload_offset: u32,
}

const _: () = assert!(core::mem::size_of::<CompactDeltaOp>() == 12);

/// Reusable flat 1D arena storing `CompactDeltaOp` descriptors alongside contiguous `SubRank`
/// and `Residue` payload buffers across an entire cluster.
#[derive(Clone, Debug, Default)]
pub struct DeltaOpArena {
    pub ops: Vec<CompactDeltaOp>,
    pub sub_ranks: Vec<SubRank>,
    pub ins_residues: Vec<Residue>,
}

impl DeltaOpArena {
    #[inline]
    pub fn clear(&mut self) {
        self.ops.clear();
        self.sub_ranks.clear();
        self.ins_residues.clear();
    }
}

/// Trait abstracting `[u16; 26]` vs `[u32; 26]` MSA column count accumulators.
pub trait ColumnCountSlice {
    fn increment_col(&mut self, col: usize, aa_idx: usize);
}

impl ColumnCountSlice for [[u16; Residue::COUNT]] {
    #[inline]
    fn increment_col(&mut self, col: usize, aa_idx: usize) {
        self[col][aa_idx] = self[col][aa_idx].saturating_add(1);
    }
}

impl ColumnCountSlice for [[u32; Residue::COUNT]] {
    #[inline]
    fn increment_col(&mut self, col: usize, aa_idx: usize) {
        self[col][aa_idx] += 1;
    }
}

/// Closed sum type representing a single run-length operation in an `MMseqs2` `tsv2exprofiledb` CIGAR string.
///
/// Every variant wraps a [`NonZeroU16`], making zero-length CIGAR operations unrepresentable at the type level
/// and enabling Rust's niche optimization so `size_of::<CigarOp>() == size_of::<Option<CigarOp>>() == 4`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum CigarOp {
    /// `M`: Match or substitution run consuming `len` centroid columns and `len` member residues.
    MatchOrSub { len: NonZeroU16 },
    /// `I` (`MMseqs2` query-centric CIGAR): Gap in member / deletion relative to centroid consuming `len` centroid columns.
    CentroidDelete { len: NonZeroU16 },
    /// `D` (`MMseqs2` query-centric CIGAR): Insertion in member relative to centroid consuming `len` member residues.
    MemberInsert { len: NonZeroU16 },
}

const _: () = {
    assert!(core::mem::size_of::<CigarOp>() == 4);
    assert!(core::mem::size_of::<Option<CigarOp>>() == 4);
};

/// Zero-allocation streaming parser over raw CIGAR bytes (`&'a [u8]`) yielding validated [`CigarOp`] runs.
#[derive(Clone, Debug)]
pub struct CigarParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> CigarParser<'a> {
    /// Creates a new zero-allocation parser over a trimmed CIGAR byte slice.
    #[inline]
    #[must_use]
    pub const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }
}

impl Iterator for CigarParser<'_> {
    type Item = anyhow::Result<CigarOp>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.pos >= self.bytes.len() {
            return None;
        }
        let start = self.pos;
        let mut acc: u32 = 0;
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
            acc = acc
                .saturating_mul(10)
                .saturating_add(u32::from(self.bytes[self.pos] - b'0'));
            if acc > u32::from(u16::MAX) {
                return Some(Err(anyhow::anyhow!(
                    "CIGAR run length overflows u16::MAX at byte offset {start}"
                )));
            }
            self.pos += 1;
        }
        if self.pos == start {
            return Some(Err(anyhow::anyhow!(
                "Missing numeric run length in CIGAR before byte '{}' at offset {start}",
                self.bytes[self.pos] as char
            )));
        }
        let Some(acc_u16) = u16::try_from(acc).ok() else {
            return Some(Err(anyhow::anyhow!(
                "CIGAR run length overflows u16::MAX at byte offset {start}"
            )));
        };
        let Some(len) = NonZeroU16::new(acc_u16) else {
            return Some(Err(anyhow::anyhow!(
                "Zero run length '0' is invalid in CIGAR at byte offset {start}"
            )));
        };
        if self.pos >= self.bytes.len() {
            return Some(Err(anyhow::anyhow!(
                "Trailing numeric run length {acc} without opcode at end of CIGAR"
            )));
        }
        let op_byte = self.bytes[self.pos];
        self.pos += 1;
        match op_byte {
            b'M' => Some(Ok(CigarOp::MatchOrSub { len })),
            b'I' => Some(Ok(CigarOp::CentroidDelete { len })),
            b'D' => Some(Ok(CigarOp::MemberInsert { len })),
            other => Some(Err(anyhow::anyhow!(
                "Invalid CIGAR opcode '{}' (0x{other:02x}) at byte offset {}",
                other as char,
                self.pos - 1
            ))),
        }
    }
}

/// Explicit state-machine phase for single-pass [`DeltaEncoder`] progression.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum DeltaEncodingPhase {
    /// Leading N-terminal overhang before the first `MatchOrSub` or `Insert`;
    /// any centroid deletions advance `start_pos` in $O(1)$ without emitting a `DeltaOp::Delete`.
    LeadingOverhang { start_pos: CentroidPos },
    /// Active alignment body anchored at `start_pos`.
    Active { start_pos: CentroidPos },
}

impl DeltaEncodingPhase {
    #[inline]
    #[must_use]
    pub const fn start_pos(self) -> CentroidPos {
        match self {
            Self::LeadingOverhang { start_pos } | Self::Active { start_pos } => start_pos,
        }
    }
}

/// Cohesive output of single-pass member delta encoding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EncodedMemberDelta {
    /// Normalized maximal-run delta `Delta(C_k -> S_i)`.
    pub delta: SequenceDelta,
    /// Unaligned residue length of member sequence `S_i`.
    pub seq_len: u16,
    /// Percentage sequence identity to the centroid in `0..=100`.
    pub pct_id: u8,
    /// Percentage centroid column coverage in `0..=100`.
    pub cov: u8,
}

/// Single-pass, zero-intermediate-allocation state machine that encodes aligned columns or CIGAR runs
/// directly into a normalized [`SequenceDelta`] and alignment summary statistics.
#[derive(Clone, Debug)]
pub struct DeltaEncoder {
    phase: DeltaEncodingPhase,
    ops: Vec<DeltaOp>,
    matches: u16,
    subs: u16,
    seq_len: u16,
}

impl Default for DeltaEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl DeltaEncoder {
    /// Creates a new encoder starting at `CentroidPos(0)`.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            phase: DeltaEncodingPhase::LeadingOverhang {
                start_pos: CentroidPos(0),
            },
            ops: Vec::new(),
            matches: 0,
            subs: 0,
            seq_len: 0,
        }
    }

    /// Creates a new encoder initialized with a leading centroid overhang `q_start` and pre-allocated `ops` capacity.
    #[inline]
    #[must_use]
    pub fn with_leading_overhang(q_start: CentroidPos, op_capacity: usize) -> Self {
        Self {
            phase: DeltaEncodingPhase::LeadingOverhang { start_pos: q_start },
            ops: Vec::with_capacity(op_capacity),
            matches: 0,
            subs: 0,
            seq_len: 0,
        }
    }

    #[inline]
    fn transition_to_active(&mut self) {
        if let DeltaEncodingPhase::LeadingOverhang { start_pos } = self.phase {
            self.phase = DeltaEncodingPhase::Active { start_pos };
        }
    }

    /// Emits a contiguous run of `len` centroid deletions in $O(1)$ time.
    #[inline]
    pub fn emit_delete_run(&mut self, len: NonZeroU16) {
        match &mut self.phase {
            DeltaEncodingPhase::LeadingOverhang { start_pos } => {
                start_pos.0 = start_pos.0.saturating_add(len.get());
            }
            DeltaEncodingPhase::Active { .. } => {
                push_delete(&mut self.ops, len.get());
            }
        }
    }

    /// Emits a single centroid deletion column (`'-'`).
    #[inline]
    pub fn emit_delete_one(&mut self) {
        self.emit_delete_run(NonZeroU16::MIN);
    }

    /// Emits a contiguous slice of member insertions in $O(1)$ slice copy time.
    #[inline]
    pub fn emit_insert_slice(&mut self, residues: &[Residue]) -> anyhow::Result<()> {
        if residues.is_empty() {
            return Ok(());
        }
        self.transition_to_active();
        let add_len = u16::try_from(residues.len())
            .map_err(|_| anyhow::anyhow!("Insert slice length exceeds u16::MAX"))?;
        self.seq_len = self
            .seq_len
            .checked_add(add_len)
            .ok_or_else(|| anyhow::anyhow!("Member sequence length exceeds u16::MAX"))?;
        if let Some(DeltaOp::Insert { residues: existing }) = self.ops.last_mut() {
            existing.extend_from_slice(residues);
        } else {
            self.ops.push(DeltaOp::Insert {
                residues: residues.to_vec(),
            });
        }
        Ok(())
    }

    /// Emits a single inserted residue (`'a'..='z'`).
    #[inline]
    pub fn emit_insert_one(&mut self, target_aa: Residue) -> anyhow::Result<()> {
        self.transition_to_active();
        self.seq_len = self
            .seq_len
            .checked_add(1)
            .ok_or_else(|| anyhow::anyhow!("Member sequence length exceeds u16::MAX"))?;
        push_insert(&mut self.ops, target_aa);
        Ok(())
    }

    /// Emits a contiguous run of `len` matching columns in $O(1)$ time.
    #[inline]
    pub fn emit_match_run(&mut self, len: NonZeroU16) -> anyhow::Result<()> {
        self.transition_to_active();
        let n = len.get();
        self.seq_len = self
            .seq_len
            .checked_add(n)
            .ok_or_else(|| anyhow::anyhow!("Member sequence length exceeds u16::MAX"))?;
        push_match(&mut self.ops, n);
        self.matches = self.matches.saturating_add(n);
        Ok(())
    }

    /// Emits a single aligned match/substitution column (`'A'..='Z'`).
    #[inline]
    pub fn emit_match_or_sub_one(
        &mut self,
        ref_aa: Residue,
        target_aa: Residue,
    ) -> anyhow::Result<()> {
        self.transition_to_active();
        self.seq_len = self
            .seq_len
            .checked_add(1)
            .ok_or_else(|| anyhow::anyhow!("Member sequence length exceeds u16::MAX"))?;
        if ref_aa != target_aa
            && let Some(rank) = encode_sub_rank(ref_aa, target_aa)
        {
            push_substitute(&mut self.ops, rank);
            self.subs = self.subs.saturating_add(1);
        } else {
            push_match(&mut self.ops, 1);
            self.matches = self.matches.saturating_add(1);
        }
        Ok(())
    }

    /// Consumes the encoder and returns the normalized [`SequenceDelta`] directly.
    #[inline]
    #[must_use]
    pub fn into_delta(self) -> SequenceDelta {
        SequenceDelta {
            start_pos: self.phase.start_pos(),
            ops: self.ops,
        }
    }

    /// Emits an aligned `MatchOrSub` slice of length `ref_slice.len()` while updating column amino-acid counts
    /// in a single tight register-coalesced loop.
    #[inline]
    pub fn emit_match_or_sub_slice(
        &mut self,
        ref_slice: &[Residue],
        target_slice: &[Residue],
        col_counts: &mut [[u32; Residue::COUNT]],
        c_offset: usize,
    ) -> anyhow::Result<()> {
        debug_assert_eq!(ref_slice.len(), target_slice.len());
        if ref_slice.is_empty() {
            return Ok(());
        }
        self.transition_to_active();
        let add_len = u16::try_from(ref_slice.len())
            .map_err(|_| anyhow::anyhow!("Match/Sub slice length exceeds u16::MAX"))?;
        self.seq_len = self
            .seq_len
            .checked_add(add_len)
            .ok_or_else(|| anyhow::anyhow!("Member sequence length exceeds u16::MAX"))?;

        let slice_len = ref_slice.len();
        let mut match_run = 0u16;
        let mut pos = 0usize;
        while pos < slice_len {
            let eq_len = first_residue_mismatch_offset(&ref_slice[pos..], &target_slice[pos..]);
            if eq_len > 0 {
                for (c, &aa) in ref_slice[pos..pos + eq_len].iter().enumerate() {
                    col_counts[c_offset + pos + c][aa.as_usize()] += 1;
                }
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "slice_len <= u16::MAX verified above, so eq_len fits in u16"
                )]
                {
                    match_run = match_run.saturating_add(eq_len as u16);
                }
                pos += eq_len;
                if pos >= slice_len {
                    break;
                }
            }
            let ref_aa = ref_slice[pos];
            let target_aa = target_slice[pos];
            col_counts[c_offset + pos][target_aa.as_usize()] += 1;
            if let Some(rank) = encode_sub_rank(ref_aa, target_aa) {
                if match_run > 0 {
                    push_match(&mut self.ops, match_run);
                    self.matches = self.matches.saturating_add(match_run);
                    match_run = 0;
                }
                push_substitute(&mut self.ops, rank);
                self.subs = self.subs.saturating_add(1);
            } else {
                match_run += 1;
            }
            pos += 1;
        }
        if match_run > 0 {
            push_match(&mut self.ops, match_run);
            self.matches = self.matches.saturating_add(match_run);
        }
        Ok(())
    }

    /// Consumes the encoder and computes `(pct_id, cov)` in $O(1)$ arithmetic without rescanning `ops`.
    #[inline]
    #[must_use]
    pub fn finish(self, centroid_len: usize) -> EncodedMemberDelta {
        let matches = usize::from(self.matches);
        let subs = usize::from(self.subs);
        let aligned_cols = matches + subs;
        let (pct_id, cov) = if let Some(cov_raw) = (aligned_cols * 100).checked_div(centroid_len) {
            let pid = (matches * 100)
                .checked_div(aligned_cols)
                .map_or(0, |v| u8::try_from(v.min(100)).unwrap_or(100));
            (pid, u8::try_from(cov_raw.min(100)).unwrap_or(100))
        } else {
            (100, 100)
        };
        EncodedMemberDelta {
            delta: SequenceDelta {
                start_pos: self.phase.start_pos(),
                ops: self.ops,
            },
            seq_len: self.seq_len,
            pct_id,
            cov,
        }
    }
}

/// Summary metadata returned by [`decode_cigar_to_delta_into`] while populating a reusable `Vec<DeltaOp>`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct DecodedCigarStats {
    /// Leading centroid column offset where the alignment starts.
    pub start_pos: CentroidPos,
    /// Unaligned residue length of member sequence `S_i`.
    pub seq_len: u16,
    /// Percentage sequence identity to the centroid in `0..=100`.
    pub pct_id: u8,
    /// Percentage centroid column coverage in `0..=100`.
    pub cov: u8,
}

/// Decodes an `MMseqs2` `tsv2exprofiledb` CIGAR string into a caller-supplied reusable `ops_out` buffer
/// and updates `col_counts` in a single pass with zero `Vec<DeltaOp>` heap allocations once warmed up.
pub fn decode_cigar_to_delta_into(
    centroid: &[Residue],
    member_slice: &[Residue],
    q_start: CentroidPos,
    cigar_bytes: &[u8],
    col_counts: &mut [[u32; Residue::COUNT]],
    ops_out: &mut Vec<DeltaOp>,
) -> anyhow::Result<DecodedCigarStats> {
    ops_out.clear();
    let mut encoder = DeltaEncoder {
        phase: DeltaEncodingPhase::LeadingOverhang { start_pos: q_start },
        ops: core::mem::take(ops_out),
        matches: 0,
        subs: 0,
        seq_len: 0,
    };
    let mut q_idx = usize::from(q_start.0);
    let mut t_idx = 0usize;

    for op_res in CigarParser::new(cigar_bytes) {
        match op_res? {
            CigarOp::MatchOrSub { len } => {
                let count = usize::from(len.get());
                let q_end = q_idx
                    .checked_add(count)
                    .ok_or_else(|| anyhow::anyhow!("CIGAR M q_idx overflow"))?;
                let t_end = t_idx
                    .checked_add(count)
                    .ok_or_else(|| anyhow::anyhow!("CIGAR M t_idx overflow"))?;
                let ref_sub = centroid.get(q_idx..q_end).ok_or_else(|| {
                    anyhow::anyhow!(
                        "CIGAR M q_idx {}..{} exceeds centroid length {}",
                        q_idx,
                        q_end,
                        centroid.len()
                    )
                })?;
                let tgt_sub = member_slice.get(t_idx..t_end).ok_or_else(|| {
                    anyhow::anyhow!(
                        "CIGAR M t_idx {}..{} exceeds member slice length {}",
                        t_idx,
                        t_end,
                        member_slice.len()
                    )
                })?;
                encoder.emit_match_or_sub_slice(ref_sub, tgt_sub, col_counts, q_idx)?;
                q_idx = q_end;
                t_idx = t_end;
            }
            CigarOp::CentroidDelete { len } => {
                let count = usize::from(len.get());
                let q_end = q_idx
                    .checked_add(count)
                    .ok_or_else(|| anyhow::anyhow!("CIGAR I q_idx overflow"))?;
                if q_end > centroid.len() {
                    anyhow::bail!(
                        "CIGAR I q_idx {}..{} exceeds centroid length {}",
                        q_idx,
                        q_end,
                        centroid.len()
                    );
                }
                encoder.emit_delete_run(len);
                q_idx = q_end;
            }
            CigarOp::MemberInsert { len } => {
                let count = usize::from(len.get());
                let t_end = t_idx
                    .checked_add(count)
                    .ok_or_else(|| anyhow::anyhow!("CIGAR D t_idx overflow"))?;
                let ins_sub = member_slice.get(t_idx..t_end).ok_or_else(|| {
                    anyhow::anyhow!(
                        "CIGAR D t_idx {}..{} exceeds member slice length {}",
                        t_idx,
                        t_end,
                        member_slice.len()
                    )
                })?;
                encoder.emit_insert_slice(ins_sub)?;
                t_idx = t_end;
            }
        }
    }

    let encoded = encoder.finish(centroid.len());
    *ops_out = encoded.delta.ops;
    Ok(DecodedCigarStats {
        start_pos: encoded.delta.start_pos,
        seq_len: encoded.seq_len,
        pct_id: encoded.pct_id,
        cov: encoded.cov,
    })
}

/// Summary metadata returned by [`decode_cigar_to_compact_delta_into`] when appending a member's
/// delta operations into a flat [`DeltaOpArena`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct DecodedCompactCigarStats {
    pub ops_start: u32,
    pub ops_end: u32,
    pub start_pos: CentroidPos,
    pub seq_len: u16,
    pub pct_id: u8,
    pub cov: u8,
    pub edit_zone_mask: EditZoneMask,
}

struct CompactDeltaBuilder<'a> {
    arena: &'a mut DeltaOpArena,
    ops_start: usize,
    phase: DeltaEncodingPhase,
    c_pos: u16,
    matches: u16,
    subs: u16,
    seq_len: u16,
    centroid_len: usize,
    edit_mask: EditZoneMask,
}

impl<'a> CompactDeltaBuilder<'a> {
    #[inline]
    fn new(arena: &'a mut DeltaOpArena, q_start: CentroidPos, centroid_len: usize) -> Self {
        let ops_start = arena.ops.len();
        Self {
            arena,
            ops_start,
            phase: DeltaEncodingPhase::LeadingOverhang { start_pos: q_start },
            c_pos: q_start.0,
            matches: 0,
            subs: 0,
            seq_len: 0,
            centroid_len,
            edit_mask: EditZoneMask::NONE,
        }
    }

    #[inline]
    fn transition_to_active(&mut self) {
        if let DeltaEncodingPhase::LeadingOverhang { start_pos } = self.phase {
            self.phase = DeltaEncodingPhase::Active { start_pos };
            self.c_pos = start_pos.0;
            let sp = usize::from(start_pos.0);
            if sp > 0 && self.centroid_len > 0 {
                self.edit_mask = self.edit_mask.union(EditZoneMask::from_col_span(
                    0,
                    (sp - 1).min(self.centroid_len - 1),
                    self.centroid_len,
                ));
            }
        }
    }

    #[inline]
    fn prev_op_kind(&self) -> CompactDeltaOpKind {
        if self.arena.ops.len() > self.ops_start {
            self.arena.ops[self.arena.ops.len() - 1].kind
        } else {
            CompactDeltaOpKind::Match
        }
    }

    #[inline]
    fn push_match(&mut self, count: u16) {
        let Some(nz_count) = NonZeroU16::new(count) else {
            return;
        };
        if self.arena.ops.len() > self.ops_start
            && let Some(last) = self.arena.ops.last_mut()
            && last.kind == CompactDeltaOpKind::Match
            && let Some(new_len) = last.run_len.checked_add(count)
        {
            last.run_len = new_len;
            self.c_pos = self.c_pos.saturating_add(count);
            return;
        }
        let prev_op = self.prev_op_kind();
        self.arena.ops.push(CompactDeltaOp {
            kind: CompactDeltaOpKind::Match,
            prev_op,
            run_len: nz_count,
            c_pos: CentroidPos(self.c_pos),
            payload_offset: 0,
        });
        self.c_pos = self.c_pos.saturating_add(count);
    }

    #[inline]
    fn push_delete(&mut self, count: u16) {
        let Some(nz_count) = NonZeroU16::new(count) else {
            return;
        };
        if self.centroid_len > 0 {
            let col0 = usize::from(self.c_pos);
            let col1 = (col0 + usize::from(count) - 1).min(self.centroid_len - 1);
            self.edit_mask =
                self.edit_mask
                    .union(EditZoneMask::from_col_span(col0, col1, self.centroid_len));
        }
        if self.arena.ops.len() > self.ops_start
            && let Some(last) = self.arena.ops.last_mut()
            && last.kind == CompactDeltaOpKind::Delete
            && let Some(new_len) = last.run_len.checked_add(count)
        {
            last.run_len = new_len;
            self.c_pos = self.c_pos.saturating_add(count);
            return;
        }
        let prev_op = self.prev_op_kind();
        self.arena.ops.push(CompactDeltaOp {
            kind: CompactDeltaOpKind::Delete,
            prev_op,
            run_len: nz_count,
            c_pos: CentroidPos(self.c_pos),
            payload_offset: 0,
        });
        self.c_pos = self.c_pos.saturating_add(count);
    }

    #[inline]
    fn push_substitute(&mut self, rank: SubRank) {
        if self.centroid_len > 0 {
            let col = usize::from(self.c_pos).min(self.centroid_len - 1);
            self.edit_mask =
                self.edit_mask
                    .union(EditZoneMask::from_col_span(col, col, self.centroid_len));
        }
        self.arena.sub_ranks.push(rank);
        if self.arena.ops.len() > self.ops_start
            && let Some(last) = self.arena.ops.last_mut()
            && last.kind == CompactDeltaOpKind::Substitute
            && let Some(new_len) = last.run_len.checked_add(1)
        {
            last.run_len = new_len;
            self.c_pos = self.c_pos.saturating_add(1);
            return;
        }
        let prev_op = self.prev_op_kind();
        let payload_offset = u32::try_from(self.arena.sub_ranks.len() - 1).unwrap_or(u32::MAX);
        self.arena.ops.push(CompactDeltaOp {
            kind: CompactDeltaOpKind::Substitute,
            prev_op,
            run_len: NonZeroU16::MIN,
            c_pos: CentroidPos(self.c_pos),
            payload_offset,
        });
        self.c_pos = self.c_pos.saturating_add(1);
    }

    #[inline]
    fn emit_delete_run(&mut self, len: NonZeroU16) {
        let n = len.get();
        match &mut self.phase {
            DeltaEncodingPhase::LeadingOverhang { start_pos } => {
                start_pos.0 = start_pos.0.saturating_add(n);
                self.c_pos = start_pos.0;
            }
            DeltaEncodingPhase::Active { .. } => {
                self.push_delete(n);
            }
        }
    }

    #[inline]
    fn emit_insert_slice(&mut self, residues: &[Residue]) -> anyhow::Result<()> {
        if residues.is_empty() {
            return Ok(());
        }
        self.transition_to_active();
        let add_len = u16::try_from(residues.len())
            .map_err(|_| anyhow::anyhow!("Insertion run exceeds u16::MAX"))?;
        self.seq_len = self
            .seq_len
            .checked_add(add_len)
            .ok_or_else(|| anyhow::anyhow!("Member sequence length exceeds u16::MAX"))?;
        if self.centroid_len > 0 {
            let cp = usize::from(self.c_pos);
            let left_col = cp.saturating_sub(1).min(self.centroid_len - 1);
            let right_col = cp.min(self.centroid_len - 1);
            self.edit_mask = self.edit_mask.union(EditZoneMask::from_col_span(
                left_col,
                right_col,
                self.centroid_len,
            ));
        }
        let payload_start = u32::try_from(self.arena.ins_residues.len())?;
        self.arena.ins_residues.extend_from_slice(residues);
        if self.arena.ops.len() > self.ops_start
            && let Some(last) = self.arena.ops.last_mut()
            && last.kind == CompactDeltaOpKind::Insert
            && let Some(new_len) = last.run_len.checked_add(add_len)
        {
            last.run_len = new_len;
            return Ok(());
        }
        let prev_op = self.prev_op_kind();
        let Some(nz_len) = NonZeroU16::new(add_len) else {
            return Ok(());
        };
        self.arena.ops.push(CompactDeltaOp {
            kind: CompactDeltaOpKind::Insert,
            prev_op,
            run_len: nz_len,
            c_pos: CentroidPos(self.c_pos),
            payload_offset: payload_start,
        });
        Ok(())
    }

    #[inline]
    fn emit_match_or_sub_slice<C: ColumnCountSlice + ?Sized>(
        &mut self,
        ref_slice: &[Residue],
        target_slice: &[Residue],
        col_counts: &mut C,
        c_offset: usize,
    ) -> anyhow::Result<()> {
        debug_assert_eq!(ref_slice.len(), target_slice.len());
        if ref_slice.is_empty() {
            return Ok(());
        }
        self.transition_to_active();
        let add_len = u16::try_from(ref_slice.len())
            .map_err(|_| anyhow::anyhow!("Match/Sub slice length exceeds u16::MAX"))?;
        self.seq_len = self
            .seq_len
            .checked_add(add_len)
            .ok_or_else(|| anyhow::anyhow!("Member sequence length exceeds u16::MAX"))?;

        let slice_len = ref_slice.len();
        let mut match_run = 0u16;
        let mut pos = 0usize;
        while pos < slice_len {
            let eq_len = first_residue_mismatch_offset(&ref_slice[pos..], &target_slice[pos..]);
            if eq_len > 0 {
                for (c, &aa) in ref_slice[pos..pos + eq_len].iter().enumerate() {
                    col_counts.increment_col(c_offset + pos + c, aa.as_usize());
                }
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "slice_len <= u16::MAX verified above, so eq_len fits in u16"
                )]
                {
                    match_run = match_run.saturating_add(eq_len as u16);
                }
                pos += eq_len;
                if pos >= slice_len {
                    break;
                }
            }
            let ref_aa = ref_slice[pos];
            let target_aa = target_slice[pos];
            col_counts.increment_col(c_offset + pos, target_aa.as_usize());
            if let Some(rank) = encode_sub_rank(ref_aa, target_aa) {
                if match_run > 0 {
                    self.push_match(match_run);
                    self.matches = self.matches.saturating_add(match_run);
                    match_run = 0;
                }
                self.push_substitute(rank);
                self.subs = self.subs.saturating_add(1);
            } else {
                match_run += 1;
            }
            pos += 1;
        }
        if match_run > 0 {
            self.push_match(match_run);
            self.matches = self.matches.saturating_add(match_run);
        }
        Ok(())
    }

    #[inline]
    fn finish(mut self) -> anyhow::Result<DecodedCompactCigarStats> {
        let end_col = usize::from(self.c_pos);
        if self.centroid_len > 0 && end_col < self.centroid_len {
            self.edit_mask = self.edit_mask.union(EditZoneMask::from_col_span(
                end_col,
                self.centroid_len - 1,
                self.centroid_len,
            ));
        }
        let matches = usize::from(self.matches);
        let subs = usize::from(self.subs);
        let aligned_cols = matches + subs;
        let (pct_id, cov) =
            if let Some(cov_raw) = (aligned_cols * 100).checked_div(self.centroid_len) {
                let pid = (matches * 100)
                    .checked_div(aligned_cols)
                    .map_or(0, |v| u8::try_from(v.min(100)).unwrap_or(100));
                (pid, u8::try_from(cov_raw.min(100)).unwrap_or(100))
            } else {
                (100, 100)
            };
        let ops_start = u32::try_from(self.ops_start)?;
        let ops_end = u32::try_from(self.arena.ops.len())?;
        Ok(DecodedCompactCigarStats {
            ops_start,
            ops_end,
            start_pos: self.phase.start_pos(),
            seq_len: self.seq_len,
            pct_id,
            cov,
            edit_zone_mask: self.edit_mask,
        })
    }
}

/// Decodes an `MMseqs2` `tsv2exprofiledb` CIGAR string directly into `arena` (`CompactDeltaOp` + flat
/// `sub_ranks` and `ins_residues` slices) while computing the 16-bit `EditZoneMask` and updating
/// `col_counts` in a single pass with zero per-op heap allocations (`INV-INGEST-W2-COMPACT-DELTA-1`).
pub fn decode_cigar_to_compact_delta_into<C: ColumnCountSlice + ?Sized>(
    centroid: &[Residue],
    member_slice: &[Residue],
    q_start: CentroidPos,
    cigar_bytes: &[u8],
    col_counts: &mut C,
    arena: &mut DeltaOpArena,
) -> anyhow::Result<DecodedCompactCigarStats> {
    let mut builder = CompactDeltaBuilder::new(arena, q_start, centroid.len());
    let mut q_idx = usize::from(q_start.0);
    let mut t_idx = 0usize;

    for op_res in CigarParser::new(cigar_bytes) {
        match op_res? {
            CigarOp::MatchOrSub { len } => {
                let count = usize::from(len.get());
                let q_end = q_idx
                    .checked_add(count)
                    .ok_or_else(|| anyhow::anyhow!("CIGAR M q_idx overflow"))?;
                let t_end = t_idx
                    .checked_add(count)
                    .ok_or_else(|| anyhow::anyhow!("CIGAR M t_idx overflow"))?;
                let ref_sub = centroid.get(q_idx..q_end).ok_or_else(|| {
                    anyhow::anyhow!(
                        "CIGAR M q_idx {}..{} exceeds centroid length {}",
                        q_idx,
                        q_end,
                        centroid.len()
                    )
                })?;
                let tgt_sub = member_slice.get(t_idx..t_end).ok_or_else(|| {
                    anyhow::anyhow!(
                        "CIGAR M t_idx {}..{} exceeds member slice length {}",
                        t_idx,
                        t_end,
                        member_slice.len()
                    )
                })?;
                builder.emit_match_or_sub_slice(ref_sub, tgt_sub, col_counts, q_idx)?;
                q_idx = q_end;
                t_idx = t_end;
            }
            CigarOp::CentroidDelete { len } => {
                let count = usize::from(len.get());
                let q_end = q_idx
                    .checked_add(count)
                    .ok_or_else(|| anyhow::anyhow!("CIGAR I q_idx overflow"))?;
                if q_end > centroid.len() {
                    anyhow::bail!(
                        "CIGAR I q_idx {}..{} exceeds centroid length {}",
                        q_idx,
                        q_end,
                        centroid.len()
                    );
                }
                builder.emit_delete_run(len);
                q_idx = q_end;
            }
            CigarOp::MemberInsert { len } => {
                let count = usize::from(len.get());
                let t_end = t_idx
                    .checked_add(count)
                    .ok_or_else(|| anyhow::anyhow!("CIGAR D t_idx overflow"))?;
                let ins_sub = member_slice.get(t_idx..t_end).ok_or_else(|| {
                    anyhow::anyhow!(
                        "CIGAR D t_idx {}..{} exceeds member slice length {}",
                        t_idx,
                        t_end,
                        member_slice.len()
                    )
                })?;
                builder.emit_insert_slice(ins_sub)?;
                t_idx = t_end;
            }
        }
    }

    builder.finish()
}

/// Decodes an `MMseqs2` `tsv2exprofiledb` CIGAR string directly into an [`EncodedMemberDelta`] and updates
/// `col_counts` in a single pass with zero intermediate `Vec<AlignedCol>` allocations.
pub fn decode_cigar_to_delta(
    centroid: &[Residue],
    member_slice: &[Residue],
    q_start: CentroidPos,
    cigar_bytes: &[u8],
    col_counts: &mut [[u32; Residue::COUNT]],
) -> anyhow::Result<EncodedMemberDelta> {
    let mut ops = Vec::with_capacity(8);
    let stats = decode_cigar_to_delta_into(
        centroid,
        member_slice,
        q_start,
        cigar_bytes,
        col_counts,
        &mut ops,
    )?;
    Ok(EncodedMemberDelta {
        delta: SequenceDelta {
            start_pos: stats.start_pos,
            ops,
        },
        seq_len: stats.seq_len,
        pct_id: stats.pct_id,
        cov: stats.cov,
    })
}

/// Aligned column event between a reference (Centroid `C_k` or Query `Q`) and a target sequence (`S_i`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum AlignedCol {
    /// Both reference and target have a residue at this aligned column.
    MatchOrSub { ref_aa: Residue, target_aa: Residue },
    /// Target has an inserted residue relative to reference (reference has a gap).
    Insert { target_aa: Residue },
    /// Target has a deletion relative to reference (target has a gap `-`).
    Delete { ref_aa: Residue },
}

/// Extracts a normalized, maximal-run `SequenceDelta` (`(CentroidPos, Vec<DeltaOp>)`) from an iterator
/// of `AlignedCol` columns.
pub fn extract_delta<I>(cols: I) -> SequenceDelta
where
    I: IntoIterator<Item = AlignedCol>,
{
    let mut ops: Vec<DeltaOp> = Vec::new();
    let mut start_pos: u16 = 0;
    let mut started = false;

    for col in cols {
        match col {
            AlignedCol::Delete { .. } if !started => {
                start_pos = start_pos.saturating_add(1);
            }
            AlignedCol::Delete { .. } => {
                push_delete(&mut ops, 1);
            }
            AlignedCol::Insert { target_aa } => {
                started = true;
                push_insert(&mut ops, target_aa);
            }
            AlignedCol::MatchOrSub { ref_aa, target_aa } => {
                started = true;
                if let Some(rank) = encode_sub_rank(ref_aa, target_aa) {
                    push_substitute(&mut ops, rank);
                } else {
                    push_match(&mut ops, 1);
                }
            }
        }
    }

    SequenceDelta {
        start_pos: CentroidPos(start_pos),
        ops,
    }
}

#[inline]
pub(super) fn push_match(ops: &mut Vec<DeltaOp>, count: u16) {
    let Some(nz_count) = NonZeroU16::new(count) else {
        return;
    };
    if let Some(DeltaOp::Match { len }) = ops.last_mut()
        && let Some(new_len) = len.checked_add(count)
    {
        *len = new_len;
        return;
    }
    ops.push(DeltaOp::Match { len: nz_count });
}

#[inline]
pub(super) fn push_delete(ops: &mut Vec<DeltaOp>, count: u16) {
    let Some(nz_count) = NonZeroU16::new(count) else {
        return;
    };
    if let Some(DeltaOp::Delete { len }) = ops.last_mut()
        && let Some(new_len) = len.checked_add(count)
    {
        *len = new_len;
        return;
    }
    ops.push(DeltaOp::Delete { len: nz_count });
}

#[inline]
pub(super) fn push_substitute(ops: &mut Vec<DeltaOp>, rank: SubRank) {
    if let Some(DeltaOp::Substitute { ranks }) = ops.last_mut() {
        ranks.push(rank);
        return;
    }
    ops.push(DeltaOp::Substitute { ranks: vec![rank] });
}

#[inline]
pub(super) fn push_insert(ops: &mut Vec<DeltaOp>, res: Residue) {
    if let Some(DeltaOp::Insert { residues }) = ops.last_mut() {
        residues.push(res);
        return;
    }
    ops.push(DeltaOp::Insert {
        residues: vec![res],
    });
}
