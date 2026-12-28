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
    compose_delta, compute_alignment_stats, compute_alignment_stats_with_ref, compute_delta_stats,
    compute_delta_stats_with_centroid, decode_sequence, decode_sequence_into,
    extract_delta_from_a3m, strip_a3m_row, transcode_to_a3m, transcode_to_a3m_into,
};

use crate::blosum::{decode_sub_rank, encode_sub_rank};
use crate::types::{DeltaOp, Residue, SequenceDelta, SubRank};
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
    pub c_pos: u16,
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

impl ColumnCountSlice for Vec<[u16; Residue::COUNT]> {
    #[inline]
    fn increment_col(&mut self, col: usize, aa_idx: usize) {
        self.as_mut_slice().increment_col(col, aa_idx);
    }
}

impl ColumnCountSlice for Vec<[u32; Residue::COUNT]> {
    #[inline]
    fn increment_col(&mut self, col: usize, aa_idx: usize) {
        self.as_mut_slice().increment_col(col, aa_idx);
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
    LeadingOverhang { start_pos: u16 },
    /// Active alignment body anchored at `start_pos`.
    Active { start_pos: u16 },
}

impl DeltaEncodingPhase {
    #[inline]
    #[must_use]
    pub const fn start_pos(self) -> u16 {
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
    matches: u32,
    subs: u32,
    seq_len: u32,
}

impl Default for DeltaEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl DeltaEncoder {
    /// Creates a new encoder starting at `0`.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            phase: DeltaEncodingPhase::LeadingOverhang { start_pos: 0 },
            ops: Vec::new(),
            matches: 0,
            subs: 0,
            seq_len: 0,
        }
    }

    /// Creates a new encoder initialized with a leading centroid overhang `q_start` and pre-allocated `ops` capacity.
    #[inline]
    #[must_use]
    pub fn with_leading_overhang(q_start: u16, op_capacity: usize) -> Self {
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
                *start_pos = start_pos.saturating_add(len.get());
            }
            DeltaEncodingPhase::Active { .. } => {
                push_delete(&mut self.ops, len.get());
            }
        }
    }

    /// Emits `count` centroid deletions, splitting runs `> 65,535` into `u16::MAX` chunks.
    #[inline]
    pub fn emit_delete_usize(&mut self, mut count: usize) {
        while count > 0 {
            let chunk = u16::try_from(count).unwrap_or(u16::MAX);
            if let Some(nz) = NonZeroU16::new(chunk) {
                self.emit_delete_run(nz);
            }
            count -= usize::from(chunk);
        }
    }

    /// Emits a single centroid deletion column (`'-'`).
    #[inline]
    pub fn emit_delete_one(&mut self) {
        self.emit_delete_run(NonZeroU16::MIN);
    }

    /// Emits a contiguous slice of member insertions, chunking runs at `u16::MAX` (`65,535`).
    #[inline]
    pub fn emit_insert_slice(&mut self, residues: &[Residue]) -> anyhow::Result<()> {
        if residues.is_empty() {
            return Ok(());
        }
        self.transition_to_active();
        let add_len = u32::try_from(residues.len())
            .map_err(|_| anyhow::anyhow!("Insert slice length exceeds u32::MAX"))?;
        self.seq_len = self
            .seq_len
            .checked_add(add_len)
            .ok_or_else(|| anyhow::anyhow!("Member sequence length exceeds u32::MAX"))?;
        let max_chunk = usize::from(u16::MAX);
        let mut rest = residues;
        if let Some(DeltaOp::Insert { residues: existing }) = self.ops.last_mut()
            && existing.len() < max_chunk
        {
            let take = (max_chunk - existing.len()).min(rest.len());
            existing.extend_from_slice(&rest[..take]);
            rest = &rest[take..];
        }
        for chunk in rest.chunks(max_chunk) {
            self.ops.push(DeltaOp::Insert {
                residues: chunk.to_vec(),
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
            .ok_or_else(|| anyhow::anyhow!("Member sequence length exceeds u32::MAX"))?;
        push_insert(&mut self.ops, target_aa);
        Ok(())
    }

    /// Emits a contiguous run of `len` matching columns in $O(1)$ time, adding `observed_non_x`
    /// (excluding IUPAC-IUBMB `Residue::X` scaffold-gap matches, `INV-MSA-IUPAC-X-UNOBSERVED-1`)
    /// to `self.matches` while preserving lossless `DeltaOp::Match` run encoding and `seq_len`.
    #[inline]
    pub fn emit_match_run_with_observed(
        &mut self,
        len: NonZeroU16,
        observed_non_x: u16,
    ) -> anyhow::Result<()> {
        self.transition_to_active();
        let n = len.get();
        let n_u32 = u32::from(n);
        self.seq_len = self
            .seq_len
            .checked_add(n_u32)
            .ok_or_else(|| anyhow::anyhow!("Member sequence length exceeds u32::MAX"))?;
        push_match(&mut self.ops, n);
        self.matches = self
            .matches
            .saturating_add(u32::from(observed_non_x.min(n)));
        Ok(())
    }

    /// Emits a contiguous run of `len` matching columns in $O(1)$ time.
    #[inline]
    pub fn emit_match_run(&mut self, len: NonZeroU16) -> anyhow::Result<()> {
        self.emit_match_run_with_observed(len, len.get())
    }

    /// Emits `count` matching columns, splitting runs `> 65,535` into `u16::MAX` chunks.
    #[inline]
    pub fn emit_match_usize(&mut self, mut count: usize) -> anyhow::Result<()> {
        while count > 0 {
            let chunk = u16::try_from(count).unwrap_or(u16::MAX);
            if let Some(nz) = NonZeroU16::new(chunk) {
                self.emit_match_run(nz)?;
            }
            count -= usize::from(chunk);
        }
        Ok(())
    }

    /// Emits a single aligned match/substitution column (`'A'..='Z'`).
    ///
    /// Losslessly encodes `Residue::X` into `DeltaOp` and `seq_len`, while excluding
    /// `target_aa == Residue::X` from `matches`/`subs` (`INV-MSA-IUPAC-X-UNOBSERVED-1`).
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
            .ok_or_else(|| anyhow::anyhow!("Member sequence length exceeds u32::MAX"))?;
        let is_observed = target_aa != Residue::X;
        if ref_aa != target_aa
            && let Some(rank) = encode_sub_rank(ref_aa, target_aa)
        {
            push_substitute(&mut self.ops, rank);
            if is_observed {
                self.subs = self.subs.saturating_add(1);
            }
        } else {
            push_match(&mut self.ops, 1);
            if is_observed {
                self.matches = self.matches.saturating_add(1);
            }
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
    pub fn emit_match_or_sub_slice<C: ColumnCountSlice + ?Sized>(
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
        let add_len = u32::try_from(ref_slice.len())
            .map_err(|_| anyhow::anyhow!("Match/Sub slice length exceeds u32::MAX"))?;
        self.seq_len = self
            .seq_len
            .checked_add(add_len)
            .ok_or_else(|| anyhow::anyhow!("Member sequence length exceeds u32::MAX"))?;

        let mut match_run = 0u16;
        let mut match_observed = 0u16;
        for (c, (&ref_aa, &target_aa)) in ref_slice.iter().zip(target_slice.iter()).enumerate() {
            col_counts.increment_col(c_offset + c, target_aa.as_usize());
            let is_observed = target_aa != Residue::X;
            if ref_aa == target_aa {
                if match_run == u16::MAX {
                    push_match(&mut self.ops, u16::MAX);
                    self.matches = self.matches.saturating_add(u32::from(match_observed));
                    match_run = 0;
                    match_observed = 0;
                }
                match_run += 1;
                if is_observed {
                    match_observed += 1;
                }
            } else if let Some(rank) = encode_sub_rank(ref_aa, target_aa) {
                if match_run > 0 {
                    push_match(&mut self.ops, match_run);
                    self.matches = self.matches.saturating_add(u32::from(match_observed));
                    match_run = 0;
                    match_observed = 0;
                }
                push_substitute(&mut self.ops, rank);
                if is_observed {
                    self.subs = self.subs.saturating_add(1);
                }
            } else {
                if match_run == u16::MAX {
                    push_match(&mut self.ops, u16::MAX);
                    self.matches = self.matches.saturating_add(u32::from(match_observed));
                    match_run = 0;
                    match_observed = 0;
                }
                match_run += 1;
                if is_observed {
                    match_observed += 1;
                }
            }
        }
        if match_run > 0 {
            push_match(&mut self.ops, match_run);
            self.matches = self.matches.saturating_add(u32::from(match_observed));
        }
        Ok(())
    }

    /// Consumes the encoder and computes `(pct_id, cov)` in $O(1)$ arithmetic without rescanning `ops`.
    #[inline]
    #[must_use]
    pub fn finish(self, centroid_len: usize) -> EncodedMemberDelta {
        let matches = usize::try_from(self.matches).unwrap_or(usize::MAX);
        let subs = usize::try_from(self.subs).unwrap_or(usize::MAX);
        let (pct_id, cov) = compute_pct_id_cov(matches, subs, centroid_len);
        EncodedMemberDelta {
            delta: SequenceDelta {
                start_pos: self.phase.start_pos(),
                ops: self.ops,
            },
            seq_len: u16::try_from(self.seq_len).unwrap_or(u16::MAX),
            pct_id,
            cov,
        }
    }
}

#[inline]
fn compute_pct_id_cov(matches: usize, subs: usize, centroid_len: usize) -> (u8, u8) {
    let aligned_cols = matches.saturating_add(subs);
    if let Some(cov_raw) = (aligned_cols * 100).checked_div(centroid_len) {
        let pid = (matches * 100)
            .checked_div(aligned_cols)
            .map_or(0, |v| u8::try_from(v.min(100)).unwrap_or(100));
        (pid, u8::try_from(cov_raw.min(100)).unwrap_or(100))
    } else {
        (100, 100)
    }
}

/// Zero-cost monomorphized sink unifying [`decode_cigar_to_delta_into`] and
/// [`decode_cigar_to_compact_delta_into`] over a single validated CIGAR run-decoding loop.
trait CigarDeltaSink {
    fn emit_match_or_sub_slice<C: ColumnCountSlice + ?Sized>(
        &mut self,
        ref_slice: &[Residue],
        target_slice: &[Residue],
        col_counts: &mut C,
        c_offset: usize,
    ) -> anyhow::Result<()>;

    fn emit_delete_run(&mut self, len: NonZeroU16);

    fn emit_insert_slice(&mut self, residues: &[Residue]) -> anyhow::Result<()>;
}

impl CigarDeltaSink for DeltaEncoder {
    #[inline]
    fn emit_match_or_sub_slice<C: ColumnCountSlice + ?Sized>(
        &mut self,
        ref_slice: &[Residue],
        target_slice: &[Residue],
        col_counts: &mut C,
        c_offset: usize,
    ) -> anyhow::Result<()> {
        Self::emit_match_or_sub_slice(self, ref_slice, target_slice, col_counts, c_offset)
    }

    #[inline]
    fn emit_delete_run(&mut self, len: NonZeroU16) {
        Self::emit_delete_run(self, len);
    }

    #[inline]
    fn emit_insert_slice(&mut self, residues: &[Residue]) -> anyhow::Result<()> {
        Self::emit_insert_slice(self, residues)
    }
}

#[inline]
fn decode_cigar_into_sink<C: ColumnCountSlice + ?Sized, S: CigarDeltaSink>(
    centroid: &[Residue],
    member_slice: &[Residue],
    q_start: u16,
    cigar_bytes: &[u8],
    col_counts: &mut C,
    sink: &mut S,
) -> anyhow::Result<()> {
    let mut q_idx = usize::from(q_start);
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
                sink.emit_match_or_sub_slice(ref_sub, tgt_sub, col_counts, q_idx)?;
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
                sink.emit_delete_run(len);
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
                sink.emit_insert_slice(ins_sub)?;
                t_idx = t_end;
            }
        }
    }
    Ok(())
}

/// Summary metadata returned by [`decode_cigar_to_delta_into`] while populating a reusable `Vec<DeltaOp>`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct DecodedCigarStats {
    /// Leading centroid column offset (`0..=65,535`) where the alignment starts.
    pub start_pos: u16,
    /// Unaligned residue length of member sequence `S_i`.
    pub seq_len: u16,
    /// Percentage sequence identity to the centroid in `0..=100`.
    pub pct_id: u8,
    /// Percentage centroid column coverage in `0..=100`.
    pub cov: u8,
}

/// Decodes an `MMseqs2` `tsv2exprofiledb` CIGAR string into a caller-supplied reusable `ops_out` buffer
/// and updates `col_counts` in a single pass with zero `Vec<DeltaOp>` heap allocations once warmed up.
pub fn decode_cigar_to_delta_into<C: ColumnCountSlice + ?Sized>(
    centroid: &[Residue],
    member_slice: &[Residue],
    q_start: u16,
    cigar_bytes: &[u8],
    col_counts: &mut C,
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
    decode_cigar_into_sink(
        centroid,
        member_slice,
        q_start,
        cigar_bytes,
        col_counts,
        &mut encoder,
    )?;

    if encoder.seq_len > u32::from(u16::MAX) {
        anyhow::bail!("Member sequence length exceeds u16::MAX");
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
    pub start_pos: u16,
    pub seq_len: u16,
    pub pct_id: u8,
    pub cov: u8,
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
}

impl<'a> CompactDeltaBuilder<'a> {
    #[inline]
    fn new(arena: &'a mut DeltaOpArena, q_start: u16, centroid_len: usize) -> Self {
        let ops_start = arena.ops.len();
        Self {
            arena,
            ops_start,
            phase: DeltaEncodingPhase::LeadingOverhang { start_pos: q_start },
            c_pos: q_start,
            matches: 0,
            subs: 0,
            seq_len: 0,
            centroid_len,
        }
    }

    #[inline]
    fn transition_to_active(&mut self) {
        if let DeltaEncodingPhase::LeadingOverhang { start_pos } = self.phase {
            self.phase = DeltaEncodingPhase::Active { start_pos };
            self.c_pos = start_pos;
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
            c_pos: self.c_pos,
            payload_offset: 0,
        });
        self.c_pos = self.c_pos.saturating_add(count);
    }

    #[inline]
    fn push_delete(&mut self, count: u16) {
        let Some(nz_count) = NonZeroU16::new(count) else {
            return;
        };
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
            c_pos: self.c_pos,
            payload_offset: 0,
        });
        self.c_pos = self.c_pos.saturating_add(count);
    }

    #[inline]
    fn push_substitute(&mut self, rank: SubRank) {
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
            c_pos: self.c_pos,
            payload_offset,
        });
        self.c_pos = self.c_pos.saturating_add(1);
    }

    #[inline]
    fn emit_delete_run(&mut self, len: NonZeroU16) {
        let n = len.get();
        match &mut self.phase {
            DeltaEncodingPhase::LeadingOverhang { start_pos } => {
                *start_pos = start_pos.saturating_add(n);
                self.c_pos = *start_pos;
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
            c_pos: self.c_pos,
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

        let mut match_run = 0u16;
        let mut match_observed = 0u16;
        for (c, (&ref_aa, &target_aa)) in ref_slice.iter().zip(target_slice.iter()).enumerate() {
            col_counts.increment_col(c_offset + c, target_aa.as_usize());
            let is_observed = target_aa != Residue::X;
            if ref_aa == target_aa {
                match_run += 1;
                if is_observed {
                    match_observed += 1;
                }
            } else if let Some(rank) = encode_sub_rank(ref_aa, target_aa) {
                if match_run > 0 {
                    self.push_match(match_run);
                    self.matches = self.matches.saturating_add(match_observed);
                    match_run = 0;
                    match_observed = 0;
                }
                self.push_substitute(rank);
                if is_observed {
                    self.subs = self.subs.saturating_add(1);
                }
            } else {
                match_run += 1;
                if is_observed {
                    match_observed += 1;
                }
            }
        }
        if match_run > 0 {
            self.push_match(match_run);
            self.matches = self.matches.saturating_add(match_observed);
        }
        Ok(())
    }

    #[inline]
    fn finish(self) -> anyhow::Result<DecodedCompactCigarStats> {
        let matches = usize::from(self.matches);
        let subs = usize::from(self.subs);
        let (pct_id, cov) = compute_pct_id_cov(matches, subs, self.centroid_len);
        let ops_start = u32::try_from(self.ops_start)?;
        let ops_end = u32::try_from(self.arena.ops.len())?;
        Ok(DecodedCompactCigarStats {
            ops_start,
            ops_end,
            start_pos: self.phase.start_pos(),
            seq_len: self.seq_len,
            pct_id,
            cov,
        })
    }
}

impl CigarDeltaSink for CompactDeltaBuilder<'_> {
    #[inline]
    fn emit_match_or_sub_slice<C: ColumnCountSlice + ?Sized>(
        &mut self,
        ref_slice: &[Residue],
        target_slice: &[Residue],
        col_counts: &mut C,
        c_offset: usize,
    ) -> anyhow::Result<()> {
        Self::emit_match_or_sub_slice(self, ref_slice, target_slice, col_counts, c_offset)
    }

    #[inline]
    fn emit_delete_run(&mut self, len: NonZeroU16) {
        Self::emit_delete_run(self, len);
    }

    #[inline]
    fn emit_insert_slice(&mut self, residues: &[Residue]) -> anyhow::Result<()> {
        Self::emit_insert_slice(self, residues)
    }
}

/// Decodes an `MMseqs2` `tsv2exprofiledb` CIGAR string directly into `arena` (`CompactDeltaOp` + flat
/// `sub_ranks` and `ins_residues` slices) and updates `col_counts` in a single pass with zero per-op
/// heap allocations (`INV-INGEST-W2-COMPACT-DELTA-1`).
pub fn decode_cigar_to_compact_delta_into<C: ColumnCountSlice + ?Sized>(
    centroid: &[Residue],
    member_slice: &[Residue],
    q_start: u16,
    cigar_bytes: &[u8],
    col_counts: &mut C,
    arena: &mut DeltaOpArena,
) -> anyhow::Result<DecodedCompactCigarStats> {
    let mut builder = CompactDeltaBuilder::new(arena, q_start, centroid.len());
    decode_cigar_into_sink(
        centroid,
        member_slice,
        q_start,
        cigar_bytes,
        col_counts,
        &mut builder,
    )?;
    builder.finish()
}

/// Decodes an `MMseqs2` `tsv2exprofiledb` CIGAR string directly into an [`EncodedMemberDelta`] and updates
/// `col_counts` in a single pass with zero intermediate `Vec<AlignedCol>` allocations.
pub fn decode_cigar_to_delta<C: ColumnCountSlice + ?Sized>(
    centroid: &[Residue],
    member_slice: &[Residue],
    q_start: u16,
    cigar_bytes: &[u8],
    col_counts: &mut C,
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

/// Extracts a normalized, maximal-run `SequenceDelta` (`(u16, Vec<DeltaOp>)`) from an iterator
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

    SequenceDelta { start_pos, ops }
}

#[inline]
pub(super) fn push_match(ops: &mut Vec<DeltaOp>, mut count: u16) {
    if count == 0 {
        return;
    }
    if let Some(DeltaOp::Match { len }) = ops.last_mut()
        && len.get() < u16::MAX
    {
        let add = count.min(u16::MAX - len.get());
        if let Some(new_len) = NonZeroU16::new(len.get() + add) {
            *len = new_len;
        }
        count -= add;
    }
    if let Some(nz_count) = NonZeroU16::new(count) {
        ops.push(DeltaOp::Match { len: nz_count });
    }
}

#[inline]
pub(super) fn push_delete(ops: &mut Vec<DeltaOp>, mut count: u16) {
    if count == 0 {
        return;
    }
    if let Some(DeltaOp::Delete { len }) = ops.last_mut()
        && len.get() < u16::MAX
    {
        let add = count.min(u16::MAX - len.get());
        if let Some(new_len) = NonZeroU16::new(len.get() + add) {
            *len = new_len;
        }
        count -= add;
    }
    if let Some(nz_count) = NonZeroU16::new(count) {
        ops.push(DeltaOp::Delete { len: nz_count });
    }
}

#[inline]
pub(super) fn push_substitute(ops: &mut Vec<DeltaOp>, rank: SubRank) {
    if let Some(DeltaOp::Substitute { ranks }) = ops.last_mut()
        && ranks.len() < usize::from(u16::MAX)
    {
        ranks.push(rank);
        return;
    }
    ops.push(DeltaOp::Substitute { ranks: vec![rank] });
}

#[inline]
pub(super) fn push_insert(ops: &mut Vec<DeltaOp>, res: Residue) {
    if let Some(DeltaOp::Insert { residues }) = ops.last_mut()
        && residues.len() < usize::from(u16::MAX)
    {
        residues.push(res);
        return;
    }
    ops.push(DeltaOp::Insert {
        residues: vec![res],
    });
}

/// Projects a member [`SequenceDelta`] onto `0..centroid.len()` column states (`Option<Residue>`)
/// and per-column post-residue insertion lengths (`u16`) in $O(|\text{ops}|)$ time, returning
/// the pre-alignment N-terminal overhang insertion length (`n_term_ins_len`, `I_0`,
/// `INV-DELTA-I0-DISAMBIGUATION`).
pub fn project_delta_columns(
    centroid: &[Residue],
    delta: &SequenceDelta,
    col_residues: &mut [Option<Residue>],
    col_ins_len: &mut [u16],
) -> u16 {
    col_residues.fill(None);
    col_ins_len.fill(0);
    let c_len = centroid.len();
    let mut c_pos = usize::from(delta.start_pos);
    let mut has_aligned_col = false;
    let mut n_term_ins_len = 0u16;

    for op in &delta.ops {
        match op {
            DeltaOp::Match { len } => {
                let n = usize::from(len.get());
                let end = (c_pos + n).min(c_len);
                for col in c_pos..end {
                    col_residues[col] = Some(centroid[col]);
                }
                c_pos = c_pos.saturating_add(n);
                has_aligned_col = true;
            }
            DeltaOp::Substitute { ranks } => {
                for &rank in ranks {
                    if c_pos < c_len {
                        col_residues[c_pos] = Some(decode_sub_rank(centroid[c_pos], rank));
                    }
                    c_pos = c_pos.saturating_add(1);
                }
                if !ranks.is_empty() {
                    has_aligned_col = true;
                }
            }
            DeltaOp::Delete { len } => {
                let n = usize::from(len.get());
                c_pos = c_pos.saturating_add(n);
            }
            DeltaOp::Insert { residues } => {
                let ins_n = u16::try_from(residues.len()).unwrap_or(u16::MAX);
                if !has_aligned_col {
                    n_term_ins_len = n_term_ins_len.saturating_add(ins_n);
                } else if c_pos >= 1 && (c_pos - 1) < c_len {
                    let target_col = c_pos - 1;
                    col_ins_len[target_col] = col_ins_len[target_col].saturating_add(ins_n);
                }
            }
        }
    }
    n_term_ins_len
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn delta_encoder_splits_70k_insert_and_substitute_runs_at_u16_max() {
        let ins_70k = vec![Residue::G; 70_000];
        let mut enc_ins = DeltaEncoder::new();
        enc_ins
            .emit_insert_slice(&ins_70k)
            .expect("70k insert slice");
        let delta_ins = enc_ins.into_delta();
        assert_eq!(delta_ins.ops.len(), 2);
        assert!(matches!(
            &delta_ins.ops[0],
            DeltaOp::Insert { residues } if residues.len() == 65_535
        ));
        assert!(matches!(
            &delta_ins.ops[1],
            DeltaOp::Insert { residues } if residues.len() == 4_465
        ));
        let decoded = decode_sequence(&[], &delta_ins).expect("decode 70k insert");
        assert_eq!(decoded, ins_70k);

        let centroid = vec![Residue::A; 70_000];
        let member = vec![Residue::V; 70_000];
        let mut enc_sub = DeltaEncoder::new();
        for (&r, &t) in centroid.iter().zip(member.iter()) {
            enc_sub.emit_match_or_sub_one(r, t).expect("sub one");
        }
        let delta_sub = enc_sub.into_delta();
        assert_eq!(delta_sub.ops.len(), 2);
        assert!(matches!(
            &delta_sub.ops[0],
            DeltaOp::Substitute { ranks } if ranks.len() == 65_535
        ));
        assert!(matches!(
            &delta_sub.ops[1],
            DeltaOp::Substitute { ranks } if ranks.len() == 4_465
        ));
        let decoded_sub = decode_sequence(&centroid, &delta_sub).expect("decode 70k sub");
        assert_eq!(decoded_sub, member);
    }

    #[test]
    fn project_delta_columns_disambiguates_leading_i0_and_pre_alignment_overhang() {
        let centroid = vec![Residue::M, Residue::K, Residue::L, Residue::A];
        let mut col_res = vec![None; centroid.len()];
        let mut col_ins = vec![0u16; centroid.len()];

        let delta_i0 = extract_delta_from_a3m(&centroid, b"ggMKLA").expect("a3m ggMKLA");
        let n_term_i0 = project_delta_columns(&centroid, &delta_i0, &mut col_res, &mut col_ins);
        assert_eq!(n_term_i0, 2);
        assert_eq!(col_ins, vec![0, 0, 0, 0]);

        let delta_post0 = extract_delta_from_a3m(&centroid, b"MggKLA").expect("a3m MggKLA");
        let n_term_post0 =
            project_delta_columns(&centroid, &delta_post0, &mut col_res, &mut col_ins);
        assert_eq!(n_term_post0, 0);
        assert_eq!(col_ins, vec![2, 0, 0, 0]);

        let delta_both = extract_delta_from_a3m(&centroid, b"aaaMbbKLA").expect("a3m aaaMbbKLA");
        let n_term_both = project_delta_columns(&centroid, &delta_both, &mut col_res, &mut col_ins);
        assert_eq!(n_term_both, 3);
        assert_eq!(col_ins, vec![2, 0, 0, 0]);

        let delta_overhang = extract_delta_from_a3m(&centroid, b"--ggLA").expect("a3m --ggLA");
        assert_eq!(delta_overhang.start_pos, 2);
        let n_term_overhang =
            project_delta_columns(&centroid, &delta_overhang, &mut col_res, &mut col_ins);
        assert_eq!(n_term_overhang, 2);
        assert_eq!(col_ins, vec![0, 0, 0, 0]);
    }

    #[test]
    fn cigar_delta_sink_parity_between_vec_and_compact_arena() {
        let centroid = crate::test_helpers::parse_seq("MKLAFVSTGR");
        let member = crate::test_helpers::parse_seq("KLGGSTVR");
        let cigar = b"1I2M2D2I4M";
        let mut counts_vec = vec![[0u16; Residue::COUNT]; centroid.len()];
        let mut counts_compact = vec![[0u16; Residue::COUNT]; centroid.len()];
        let mut ops_out = Vec::new();
        let mut arena = DeltaOpArena::default();

        let vec_stats =
            decode_cigar_to_delta_into(&centroid, &member, 0, cigar, &mut counts_vec, &mut ops_out)
                .expect("vec decode");
        let compact_stats = decode_cigar_to_compact_delta_into(
            &centroid,
            &member,
            0,
            cigar,
            &mut counts_compact,
            &mut arena,
        )
        .expect("compact decode");

        assert_eq!(vec_stats.start_pos, compact_stats.start_pos);
        assert_eq!(vec_stats.seq_len, compact_stats.seq_len);
        assert_eq!(vec_stats.pct_id, compact_stats.pct_id);
        assert_eq!(vec_stats.cov, compact_stats.cov);
        assert_eq!(counts_vec, counts_compact);
        assert_eq!(
            ops_out.len(),
            (compact_stats.ops_end - compact_stats.ops_start) as usize
        );

        let rebuilt_ops: Vec<DeltaOp> = arena.ops
            [compact_stats.ops_start as usize..compact_stats.ops_end as usize]
            .iter()
            .map(|op| {
                let len = op.run_len.get() as usize;
                let off = op.payload_offset as usize;
                match op.kind {
                    CompactDeltaOpKind::Match => DeltaOp::Match { len: op.run_len },
                    CompactDeltaOpKind::Delete => DeltaOp::Delete { len: op.run_len },
                    CompactDeltaOpKind::Substitute => DeltaOp::Substitute {
                        ranks: arena.sub_ranks[off..off + len].to_vec(),
                    },
                    CompactDeltaOpKind::Insert => DeltaOp::Insert {
                        residues: arena.ins_residues[off..off + len].to_vec(),
                    },
                }
            })
            .collect();
        assert_eq!(ops_out, rebuilt_ops);

        let decoded = decode_sequence(
            &centroid,
            &SequenceDelta {
                start_pos: vec_stats.start_pos,
                ops: ops_out,
            },
        )
        .expect("decode sequence");
        assert_eq!(decoded, member);

        // Bounds error parity across both sinks
        assert!(
            decode_cigar_to_delta_into(
                &centroid,
                &member,
                0,
                b"99M",
                &mut counts_vec,
                &mut Vec::new()
            )
            .is_err()
        );
        assert!(
            decode_cigar_to_compact_delta_into(
                &centroid,
                &member,
                0,
                b"99M",
                &mut counts_compact,
                &mut arena
            )
            .is_err()
        );
    }

    #[test]
    fn delta_encoders_and_ref_stats_exclude_iupac_x_while_preserving_lossless_decode() {
        // 10-aa centroid with 1 X at col 9; member has 4 X scaffold gaps + 5 exact + 1 sub -> 6 observed cols
        let centroid = crate::test_helpers::parse_seq("ACDEFGHIKX");
        let member = crate::test_helpers::parse_seq("ACXXXXHVLX");
        let cigar = b"10M";
        let mut counts_vec = vec![[0u16; Residue::COUNT]; centroid.len()];
        let mut counts_compact = vec![[0u16; Residue::COUNT]; centroid.len()];
        let mut ops_out = Vec::new();
        let mut arena = DeltaOpArena::default();

        let vec_stats =
            decode_cigar_to_delta_into(&centroid, &member, 0, cigar, &mut counts_vec, &mut ops_out)
                .expect("vec decode");
        let compact_stats = decode_cigar_to_compact_delta_into(
            &centroid,
            &member,
            0,
            cigar,
            &mut counts_compact,
            &mut arena,
        )
        .expect("compact decode");

        // Observed non-X target residues: A,C (matches), H (match), V,L (subs against I,K) => 3 matches, 2 subs, 5 observed / 10 centroid
        assert_eq!(vec_stats.cov, 50);
        assert_eq!(vec_stats.pct_id, 60);
        assert_eq!(vec_stats.seq_len, 10);
        assert_eq!(compact_stats.cov, 50);
        assert_eq!(compact_stats.pct_id, 60);
        assert_eq!(compact_stats.seq_len, 10);

        let delta = SequenceDelta {
            start_pos: vec_stats.start_pos,
            ops: ops_out,
        };
        assert_eq!(decode_sequence(&centroid, &delta).expect("decode"), member);
        assert_eq!(
            compute_delta_stats_with_centroid(&centroid, &delta),
            (60, 50)
        );

        // All-X member must yield (0, 0) without divide-by-zero and still decode losslessly
        let all_x = vec![Residue::X; 10];
        let mut enc = DeltaEncoder::new();
        for (&r, &t) in centroid.iter().zip(all_x.iter()) {
            enc.emit_match_or_sub_one(r, t).expect("emit x");
        }
        let encoded_x = enc.finish(centroid.len());
        assert_eq!(encoded_x.cov, 0);
        assert_eq!(encoded_x.pct_id, 0);
        assert_eq!(encoded_x.seq_len, 10);
        assert_eq!(
            decode_sequence(&centroid, &encoded_x.delta).expect("decode all-X"),
            all_x
        );
        assert_eq!(
            compute_delta_stats_with_centroid(&centroid, &encoded_x.delta),
            (0, 0)
        );
    }
}
