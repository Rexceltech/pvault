//! Isomorphic `.a3m` Transcoder, Sequence Decoder, and Two-Pointer Transitive Alignment Composer.

use super::DeltaEncoder;
use crate::blosum::decode_sub_rank;
use crate::types::{CentroidPos, DeltaOp, Residue, SequenceDelta, SubRank};
use core::num::NonZeroU16;

/// Extracts `SequenceDelta` from an `.a3m` row string (`&[u8]`) against a known reference `centroid: &[Residue]`.
pub fn extract_delta_from_a3m(
    centroid: &[Residue],
    a3m_row: &[u8],
) -> anyhow::Result<SequenceDelta> {
    let mut centroid_idx = 0usize;
    let mut encoder = DeltaEncoder::with_leading_overhang(CentroidPos(0), 8);

    for &b in a3m_row {
        match b {
            b'-' => {
                if centroid_idx >= centroid.len() {
                    anyhow::bail!(
                        "A3M deletion '-' exceeds centroid length {} at col {}",
                        centroid.len(),
                        centroid_idx
                    );
                }
                centroid_idx += 1;
                encoder.emit_delete_one();
            }
            b'.' | b' ' | b'\t' | b'\r' | b'\n' => {}
            b'a'..=b'z' => {
                let target_aa = Residue::from_ascii(b).ok_or_else(|| {
                    anyhow::anyhow!("Invalid lowercase residue byte: {}", b as char)
                })?;
                encoder.emit_insert_one(target_aa)?;
            }
            b'A'..=b'Z' => {
                let ref_aa = *centroid.get(centroid_idx).ok_or_else(|| {
                    anyhow::anyhow!(
                        "A3M match column '{}' exceeds centroid length {} at col {}",
                        b as char,
                        centroid.len(),
                        centroid_idx
                    )
                })?;
                let target_aa = Residue::from_ascii(b).ok_or_else(|| {
                    anyhow::anyhow!("Invalid uppercase residue byte: {}", b as char)
                })?;
                centroid_idx += 1;
                encoder.emit_match_or_sub_one(ref_aa, target_aa)?;
            }
            _ => {
                anyhow::bail!("Unexpected byte in A3M row: 0x{b:02x}");
            }
        }
    }

    if centroid_idx != centroid.len() {
        anyhow::bail!(
            "A3M row consumed {} centroid columns, expected {}",
            centroid_idx,
            centroid.len()
        );
    }

    Ok(encoder.finish(centroid.len()).delta)
}

/// Computes `(pct_id_to_centroid, cov_to_centroid)` in `0..=100` directly from a `SequenceDelta` and `centroid_len`.
#[must_use]
pub fn compute_delta_stats(centroid_len: usize, delta: &SequenceDelta) -> (u8, u8) {
    let (pct_id_aligned, cov, _) = compute_alignment_stats(centroid_len, centroid_len, delta);
    (pct_id_aligned, cov)
}

/// Computes `(pct_id_aligned, cov_query, cov_target)` in `0..=100` in a single pass over `delta.ops`.
#[must_use]
pub fn compute_alignment_stats(
    query_len: usize,
    target_len: usize,
    delta: &SequenceDelta,
) -> (u8, u8, u8) {
    let mut matches = 0usize;
    let mut subs = 0usize;
    for op in &delta.ops {
        match op {
            DeltaOp::Match { len } => matches += len.get() as usize,
            DeltaOp::Substitute { ranks } => subs += ranks.len(),
            DeltaOp::Insert { .. } | DeltaOp::Delete { .. } => {}
        }
    }
    let aligned_cols = matches + subs;
    let pct_id_aligned = (matches * 100)
        .checked_div(aligned_cols)
        .map_or(0, |v| u8::try_from(v.min(100)).unwrap_or(100));
    let cov_query = (aligned_cols * 100)
        .checked_div(query_len)
        .map_or(100, |v| u8::try_from(v.min(100)).unwrap_or(100));
    let cov_target = (aligned_cols * 100)
        .checked_div(target_len)
        .map_or(100, |v| u8::try_from(v.min(100)).unwrap_or(100));
    (pct_id_aligned, cov_query, cov_target)
}

/// Decodes a member sequence `S_i` from `centroid` (`C_k`) and `delta` (`Delta(C_k -> S_i)`).
/// Invariant: `Decode(C_k, Delta(C_k -> S_i)) == S_i` in a single O(L) pass.
pub fn decode_sequence(
    centroid: &[Residue],
    delta: &SequenceDelta,
) -> anyhow::Result<Vec<Residue>> {
    let mut out = Vec::with_capacity(centroid.len());
    decode_sequence_into(centroid, delta, &mut out)?;
    Ok(out)
}

/// Decodes `S_i` into a caller-provided `Vec<Residue>` buffer (clearing it first).
pub fn decode_sequence_into(
    centroid: &[Residue],
    delta: &SequenceDelta,
    out: &mut Vec<Residue>,
) -> anyhow::Result<()> {
    out.clear();
    let mut c_pos = delta.start_pos.0 as usize;
    if c_pos > centroid.len() {
        anyhow::bail!(
            "Delta start_pos {} exceeds centroid length {}",
            c_pos,
            centroid.len()
        );
    }

    for op in &delta.ops {
        match op {
            DeltaOp::Match { len } => {
                let n = len.get() as usize;
                let end = c_pos + n;
                let slice = centroid.get(c_pos..end).ok_or_else(|| {
                    anyhow::anyhow!(
                        "Match op out of bounds: {}..{} > {}",
                        c_pos,
                        end,
                        centroid.len()
                    )
                })?;
                out.extend_from_slice(slice);
                c_pos = end;
            }
            DeltaOp::Substitute { ranks } => {
                let n = ranks.len();
                let end = c_pos + n;
                let ref_slice = centroid.get(c_pos..end).ok_or_else(|| {
                    anyhow::anyhow!(
                        "Substitute op out of bounds: {}..{} > {}",
                        c_pos,
                        end,
                        centroid.len()
                    )
                })?;
                for (&ref_aa, &rank) in ref_slice.iter().zip(ranks.iter()) {
                    out.push(decode_sub_rank(ref_aa, rank));
                }
                c_pos = end;
            }
            DeltaOp::Insert { residues } => {
                out.extend_from_slice(residues);
            }
            DeltaOp::Delete { len } => {
                let n = len.get() as usize;
                let end = c_pos + n;
                if end > centroid.len() {
                    anyhow::bail!(
                        "Delete op out of bounds: {}..{} > {}",
                        c_pos,
                        end,
                        centroid.len()
                    );
                }
                c_pos = end;
            }
        }
    }

    Ok(())
}

/// Transcodes `Delta(C_k -> S_i)` directly into a valid `.a3m` row relative to `centroid` (`C_k`)
/// in a single linear O(L) forward pass with ZERO dynamic programming.
pub fn transcode_to_a3m(centroid: &[Residue], delta: &SequenceDelta) -> anyhow::Result<Vec<u8>> {
    let mut out = Vec::with_capacity(centroid.len() + 16);
    transcode_to_a3m_into(centroid, delta, &mut out)?;
    Ok(out)
}

/// Transcodes `Delta(C_k -> S_i)` into a caller-provided `.a3m` byte buffer (appending to `out`).
pub fn transcode_to_a3m_into(
    centroid: &[Residue],
    delta: &SequenceDelta,
    out: &mut Vec<u8>,
) -> anyhow::Result<()> {
    let mut c_pos = delta.start_pos.0 as usize;
    if c_pos > centroid.len() {
        anyhow::bail!(
            "Delta start_pos {} exceeds centroid length {}",
            c_pos,
            centroid.len()
        );
    }

    if c_pos > 0 {
        out.resize(out.len() + c_pos, b'-');
    }

    for op in &delta.ops {
        match op {
            DeltaOp::Match { len } => {
                let n = len.get() as usize;
                let end = c_pos + n;
                let ref_slice = centroid.get(c_pos..end).ok_or_else(|| {
                    anyhow::anyhow!(
                        "Match op out of bounds: {}..{} > {}",
                        c_pos,
                        end,
                        centroid.len()
                    )
                })?;
                for &aa in ref_slice {
                    out.push(aa.to_ascii_upper());
                }
                c_pos = end;
            }
            DeltaOp::Substitute { ranks } => {
                let n = ranks.len();
                let end = c_pos + n;
                let ref_slice = centroid.get(c_pos..end).ok_or_else(|| {
                    anyhow::anyhow!(
                        "Substitute op out of bounds: {}..{} > {}",
                        c_pos,
                        end,
                        centroid.len()
                    )
                })?;
                for (&ref_aa, &rank) in ref_slice.iter().zip(ranks.iter()) {
                    let mut_aa = decode_sub_rank(ref_aa, rank);
                    out.push(mut_aa.to_ascii_upper());
                }
                c_pos = end;
            }
            DeltaOp::Insert { residues } => {
                for &aa in residues {
                    out.push(aa.to_ascii_lower());
                }
            }
            DeltaOp::Delete { len } => {
                let n = len.get() as usize;
                let end = c_pos + n;
                if end > centroid.len() {
                    anyhow::bail!(
                        "Delete op out of bounds: {}..{} > {}",
                        c_pos,
                        end,
                        centroid.len()
                    );
                }
                out.resize(out.len() + n, b'-');
                c_pos = end;
            }
        }
    }

    if c_pos < centroid.len() {
        let rem = centroid.len() - c_pos;
        out.resize(out.len() + rem, b'-');
    }

    Ok(())
}

/// Strips `-` (deletions) and uppercases inline insertions from an `.a3m` row into `Vec<Residue>`.
pub fn strip_a3m_row(a3m_row: &[u8]) -> anyhow::Result<Vec<Residue>> {
    let mut out = Vec::with_capacity(a3m_row.len());
    for &b in a3m_row {
        if b == b'-' || b == b'.' || b.is_ascii_whitespace() {
            continue;
        }
        let res = Residue::from_ascii(b)
            .ok_or_else(|| anyhow::anyhow!("Invalid residue byte in A3M row: {}", b as char))?;
        out.push(res);
    }
    Ok(out)
}

/// Two-Pointer Transitive Alignment Composer:
/// Composes `Delta(Q -> C_k)` and `Delta(C_k -> S_i)` into `Delta(Q -> S_i)` in a single pass
/// over the shared Centroid (`C_k`) coordinate axis using algebraic run-length composition directly
/// into [`DeltaEncoder`] without intermediate `Vec<AlignedCol>` materialization or dynamic programming.
pub fn compose_delta(
    query: &[Residue],
    centroid: &[Residue],
    q_to_c: &SequenceDelta,
    c_to_m: &SequenceDelta,
) -> anyhow::Result<SequenceDelta> {
    let q_start = (q_to_c.start_pos.0 as usize).min(query.len());
    let mut q_pos = q_start;
    let mut encoder = DeltaEncoder::with_leading_overhang(
        CentroidPos(u16::try_from(q_start).unwrap_or(u16::MAX)),
        q_to_c.ops.len() + c_to_m.ops.len(),
    );

    let mut qc_iter = OpCursor::new(&q_to_c.ops);
    let mut cm_iter = OpCursor::new(&c_to_m.ops);
    let mut c_pos = 0usize;
    let cm_start = (c_to_m.start_pos.0 as usize).min(centroid.len());

    loop {
        if c_pos >= cm_start {
            cm_iter.drain_pending_inserts(&mut encoder)?;
        }

        if let Some(del_len) = qc_iter.take_delete_run() {
            let q_end = q_pos + del_len;
            if q_end > query.len() {
                anyhow::bail!(
                    "q_to_c Delete exceeds query length {} at {}",
                    query.len(),
                    q_pos
                );
            }
            q_pos = q_end;
            if let Some(nz) = NonZeroU16::new(u16::try_from(del_len).unwrap_or(u16::MAX)) {
                encoder.emit_delete_run(nz);
            }
            continue;
        }

        if c_pos >= centroid.len() {
            cm_iter.drain_pending_inserts(&mut encoder)?;
            break;
        }

        let qc_run = qc_iter.peek_qc_centroid_run(c_pos, centroid.len())?;
        if c_pos >= cm_start {
            cm_iter.drain_pending_inserts(&mut encoder)?;
        }
        let cm_run = cm_iter.peek_cm_centroid_run(c_pos, cm_start, centroid.len());

        let step = qc_run
            .remaining()
            .min(cm_run.remaining())
            .min(centroid.len() - c_pos);

        compose_centroid_run_segment(
            &mut encoder,
            query,
            centroid,
            &mut q_pos,
            c_pos,
            step,
            qc_run,
            cm_run,
        )?;

        qc_iter.advance_by(step);
        if c_pos >= cm_start {
            cm_iter.advance_by(step);
        }
        c_pos += step;
    }

    drain_trailing_composition(&mut qc_iter, &mut cm_iter, query, &mut q_pos, &mut encoder)?;
    Ok(encoder.into_delta())
}

#[inline]
#[expect(
    clippy::too_many_arguments,
    reason = "Internal run-segment composition kernel operating over borrowed query/centroid slices and cursors"
)]
fn compose_centroid_run_segment(
    encoder: &mut DeltaEncoder,
    query: &[Residue],
    centroid: &[Residue],
    q_pos: &mut usize,
    c_pos: usize,
    step: usize,
    qc_run: QcCentroidRun,
    cm_run: CmCentroidRun<'_>,
) -> anyhow::Result<()> {
    match (qc_run, cm_run) {
        (QcCentroidRun::Insert { .. }, CmCentroidRun::Deleted { .. }) => {}
        (QcCentroidRun::Insert { .. }, CmCentroidRun::Match { .. }) => {
            encoder.emit_insert_slice(&centroid[c_pos..c_pos + step])?;
        }
        (QcCentroidRun::Insert { .. }, CmCentroidRun::Sub { ranks }) => {
            for i in 0..step {
                let m_aa = decode_sub_rank(centroid[c_pos + i], ranks[i]);
                encoder.emit_insert_one(m_aa)?;
            }
        }
        (
            QcCentroidRun::Match { .. } | QcCentroidRun::Sub { .. },
            CmCentroidRun::Deleted { .. },
        ) => {
            let q_end = *q_pos + step;
            if q_end > query.len() {
                anyhow::bail!(
                    "q_to_c Match/Sub exceeds query length {} at {}",
                    query.len(),
                    *q_pos
                );
            }
            *q_pos = q_end;
            if let Some(nz) = NonZeroU16::new(u16::try_from(step).unwrap_or(u16::MAX)) {
                encoder.emit_delete_run(nz);
            }
        }
        (QcCentroidRun::Match { .. }, CmCentroidRun::Match { .. }) => {
            let q_end = *q_pos + step;
            let q_slice = query.get(*q_pos..q_end).ok_or_else(|| {
                anyhow::anyhow!(
                    "q_to_c Match/Sub exceeds query length {} at {}",
                    query.len(),
                    *q_pos
                )
            })?;
            let c_slice = &centroid[c_pos..c_pos + step];
            if q_slice == c_slice {
                if let Some(nz) = NonZeroU16::new(u16::try_from(step).unwrap_or(u16::MAX)) {
                    encoder.emit_match_run(nz)?;
                }
            } else {
                for (&q_aa, &c_aa) in q_slice.iter().zip(c_slice.iter()) {
                    encoder.emit_match_or_sub_one(q_aa, c_aa)?;
                }
            }
            *q_pos = q_end;
        }
        (QcCentroidRun::Sub { .. }, CmCentroidRun::Match { .. }) => {
            let q_end = *q_pos + step;
            let q_slice = query.get(*q_pos..q_end).ok_or_else(|| {
                anyhow::anyhow!(
                    "q_to_c Match/Sub exceeds query length {} at {}",
                    query.len(),
                    *q_pos
                )
            })?;
            let c_slice = &centroid[c_pos..c_pos + step];
            for (&q_aa, &c_aa) in q_slice.iter().zip(c_slice.iter()) {
                encoder.emit_match_or_sub_one(q_aa, c_aa)?;
            }
            *q_pos = q_end;
        }
        (QcCentroidRun::Match { .. } | QcCentroidRun::Sub { .. }, CmCentroidRun::Sub { ranks }) => {
            let q_end = *q_pos + step;
            let q_slice = query.get(*q_pos..q_end).ok_or_else(|| {
                anyhow::anyhow!(
                    "q_to_c Match/Sub exceeds query length {} at {}",
                    query.len(),
                    *q_pos
                )
            })?;
            let c_slice = &centroid[c_pos..c_pos + step];
            for i in 0..step {
                let m_aa = decode_sub_rank(c_slice[i], ranks[i]);
                encoder.emit_match_or_sub_one(q_slice[i], m_aa)?;
            }
            *q_pos = q_end;
        }
    }
    Ok(())
}

#[inline]
fn drain_trailing_composition(
    qc_iter: &mut OpCursor<'_>,
    cm_iter: &mut OpCursor<'_>,
    query: &[Residue],
    q_pos: &mut usize,
    encoder: &mut DeltaEncoder,
) -> anyhow::Result<()> {
    while !qc_iter.is_exhausted() {
        if let Some(del_len) = qc_iter.take_delete_run() {
            let q_end = *q_pos + del_len;
            if q_end > query.len() {
                anyhow::bail!("Trailing q_to_c Delete exceeds query length");
            }
            *q_pos = q_end;
            if let Some(nz) = NonZeroU16::new(u16::try_from(del_len).unwrap_or(u16::MAX)) {
                encoder.emit_delete_run(nz);
            }
        } else {
            anyhow::bail!("Unexpected extra centroid-producing op in q_to_c after centroid end");
        }
    }
    if *q_pos < query.len() {
        let rem = query.len() - *q_pos;
        *q_pos = query.len();
        if let Some(nz) = NonZeroU16::new(u16::try_from(rem).unwrap_or(u16::MAX)) {
            encoder.emit_delete_run(nz);
        }
    }
    cm_iter.drain_pending_inserts(encoder)?;
    Ok(())
}

#[derive(Copy, Clone, Debug)]
enum QcCentroidRun {
    Match { rem: usize },
    Sub { rem: usize },
    Insert { rem: usize },
}

impl QcCentroidRun {
    #[inline]
    const fn remaining(self) -> usize {
        match self {
            Self::Match { rem } | Self::Sub { rem } | Self::Insert { rem } => rem,
        }
    }
}

#[derive(Copy, Clone, Debug)]
enum CmCentroidRun<'a> {
    Deleted { rem: usize },
    Match { rem: usize },
    Sub { ranks: &'a [SubRank] },
}

impl CmCentroidRun<'_> {
    #[inline]
    const fn remaining(self) -> usize {
        match self {
            Self::Deleted { rem } | Self::Match { rem } => rem,
            Self::Sub { ranks } => ranks.len(),
        }
    }
}

/// Zero-allocation cursor over `&[DeltaOp]` yielding contiguous run segments on demand.
struct OpCursor<'a> {
    ops: &'a [DeltaOp],
    op_idx: usize,
    sub_idx: usize,
}

impl<'a> OpCursor<'a> {
    #[inline]
    fn new(ops: &'a [DeltaOp]) -> Self {
        Self {
            ops,
            op_idx: 0,
            sub_idx: 0,
        }
    }

    #[inline]
    const fn is_exhausted(&self) -> bool {
        self.op_idx >= self.ops.len()
    }

    #[inline]
    fn drain_pending_inserts(&mut self, encoder: &mut DeltaEncoder) -> anyhow::Result<()> {
        while let Some(DeltaOp::Insert { residues }) = self.ops.get(self.op_idx) {
            encoder.emit_insert_slice(&residues[self.sub_idx..])?;
            self.op_idx += 1;
            self.sub_idx = 0;
        }
        Ok(())
    }

    #[inline]
    fn take_delete_run(&mut self) -> Option<usize> {
        if let Some(DeltaOp::Delete { len }) = self.ops.get(self.op_idx) {
            let rem = (len.get() as usize) - self.sub_idx;
            self.op_idx += 1;
            self.sub_idx = 0;
            Some(rem)
        } else {
            None
        }
    }

    #[inline]
    fn peek_qc_centroid_run(
        &self,
        c_pos: usize,
        centroid_len: usize,
    ) -> anyhow::Result<QcCentroidRun> {
        match self.ops.get(self.op_idx) {
            Some(DeltaOp::Match { len }) => Ok(QcCentroidRun::Match {
                rem: (len.get() as usize) - self.sub_idx,
            }),
            Some(DeltaOp::Substitute { ranks }) => Ok(QcCentroidRun::Sub {
                rem: ranks.len() - self.sub_idx,
            }),
            Some(DeltaOp::Insert { residues }) => Ok(QcCentroidRun::Insert {
                rem: residues.len() - self.sub_idx,
            }),
            Some(DeltaOp::Delete { .. }) => unreachable!("handled before peek_qc_centroid_run"),
            None => anyhow::bail!(
                "q_to_c ended after {c_pos} centroid residues, expected {centroid_len}"
            ),
        }
    }

    #[inline]
    fn peek_cm_centroid_run(
        &self,
        c_pos: usize,
        cm_start: usize,
        centroid_len: usize,
    ) -> CmCentroidRun<'a> {
        if c_pos < cm_start {
            return CmCentroidRun::Deleted {
                rem: cm_start - c_pos,
            };
        }
        match self.ops.get(self.op_idx) {
            Some(DeltaOp::Match { len }) => CmCentroidRun::Match {
                rem: (len.get() as usize) - self.sub_idx,
            },
            Some(DeltaOp::Substitute { ranks }) => CmCentroidRun::Sub {
                ranks: &ranks[self.sub_idx..],
            },
            Some(DeltaOp::Delete { len }) => CmCentroidRun::Deleted {
                rem: (len.get() as usize) - self.sub_idx,
            },
            Some(DeltaOp::Insert { .. }) => unreachable!("drained before peek_cm_centroid_run"),
            None => CmCentroidRun::Deleted {
                rem: centroid_len - c_pos,
            },
        }
    }

    #[inline]
    fn advance_by(&mut self, step: usize) {
        if let Some(op) = self.ops.get(self.op_idx) {
            let len = match op {
                DeltaOp::Match { len } | DeltaOp::Delete { len } => len.get() as usize,
                DeltaOp::Substitute { ranks } => ranks.len(),
                DeltaOp::Insert { residues } => residues.len(),
            };
            self.sub_idx += step;
            if self.sub_idx >= len {
                self.op_idx += 1;
                self.sub_idx = 0;
            }
        }
    }
}
