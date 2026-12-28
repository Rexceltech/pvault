//! Isomorphic `.a3m` Transcoder, Sequence Decoder, and Two-Pointer Transitive Alignment Composer.

use super::DeltaEncoder;
use crate::blosum::decode_sub_rank;
use crate::types::{DeltaOp, Residue, SequenceDelta, SubRank};

/// Extracts `SequenceDelta` from an `.a3m` row string (`&[u8]`) against a known reference `centroid: &[Residue]`.
pub fn extract_delta_from_a3m(
    centroid: &[Residue],
    a3m_row: &[u8],
) -> anyhow::Result<SequenceDelta> {
    let mut centroid_idx = 0usize;
    let mut encoder = DeltaEncoder::with_leading_overhang(0, 8);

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

/// Computes `(pct_id_to_centroid, cov_to_centroid)` in `0..=100` directly from `centroid` and
/// `delta`, excluding IUPAC-IUBMB `Residue::X` from `aligned_cols` (`INV-MSA-IUPAC-X-UNOBSERVED-1`).
#[must_use]
pub fn compute_delta_stats_with_centroid(centroid: &[Residue], delta: &SequenceDelta) -> (u8, u8) {
    let (pct_id_aligned, cov, _) =
        compute_alignment_stats_with_ref(centroid, centroid.len(), delta);
    (pct_id_aligned, cov)
}

/// Computes `(pct_id_aligned, cov_query, cov_target)` in `0..=100` in a single pass over `delta.ops`,
/// decoding each aligned column against `ref_seq` so IUPAC-IUBMB `Residue::X` target columns are
/// excluded from `aligned_cols` (`INV-MSA-IUPAC-X-UNOBSERVED-1`).
#[must_use]
pub fn compute_alignment_stats_with_ref(
    ref_seq: &[Residue],
    target_len: usize,
    delta: &SequenceDelta,
) -> (u8, u8, u8) {
    let query_len = ref_seq.len();
    let mut c_pos = usize::from(delta.start_pos);
    let mut matches = 0usize;
    let mut subs = 0usize;
    for op in &delta.ops {
        match op {
            DeltaOp::Match { len } => {
                let n = len.get() as usize;
                let end = c_pos.saturating_add(n).min(query_len);
                if c_pos < end {
                    for &aa in &ref_seq[c_pos..end] {
                        if aa != Residue::X {
                            matches += 1;
                        }
                    }
                }
                c_pos = c_pos.saturating_add(n);
            }
            DeltaOp::Substitute { ranks } => {
                for &rank in ranks {
                    if let Some(&ref_aa) = ref_seq.get(c_pos)
                        && decode_sub_rank(ref_aa, rank) != Residue::X
                    {
                        subs += 1;
                    }
                    c_pos = c_pos.saturating_add(1);
                }
            }
            DeltaOp::Delete { len } => {
                c_pos = c_pos.saturating_add(len.get() as usize);
            }
            DeltaOp::Insert { .. } => {}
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
    let mut c_pos = usize::from(delta.start_pos);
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
    let mut c_pos = usize::from(delta.start_pos);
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
    let q_start = usize::from(q_to_c.start_pos).min(query.len());
    let mut composer = A3mRunComposer {
        encoder: DeltaEncoder::with_leading_overhang(
            u16::try_from(q_start).unwrap_or(u16::MAX),
            q_to_c.ops.len() + c_to_m.ops.len(),
        ),
        query,
        centroid,
        q_pos: q_start,
    };

    let mut qc_iter = OpCursor::new(&q_to_c.ops);
    let mut cm_iter = OpCursor::new(&c_to_m.ops);
    let mut c_pos = 0usize;
    let cm_start = usize::from(c_to_m.start_pos).min(centroid.len());

    loop {
        if c_pos >= cm_start {
            cm_iter.drain_pending_inserts(&mut composer.encoder)?;
        }

        if let Some(del_len) = qc_iter.take_delete_run() {
            let q_end = composer.q_pos + del_len;
            if q_end > query.len() {
                anyhow::bail!(
                    "q_to_c Delete exceeds query length {} at {}",
                    query.len(),
                    composer.q_pos
                );
            }
            composer.q_pos = q_end;
            composer.encoder.emit_delete_usize(del_len);
            continue;
        }

        if c_pos >= centroid.len() {
            cm_iter.drain_pending_inserts(&mut composer.encoder)?;
            break;
        }

        let qc_run = qc_iter.peek_qc_centroid_run(c_pos, centroid.len())?;
        if c_pos >= cm_start {
            cm_iter.drain_pending_inserts(&mut composer.encoder)?;
        }
        let cm_run = cm_iter.peek_cm_centroid_run(c_pos, cm_start, centroid.len());

        let step = qc_run
            .remaining()
            .min(cm_run.remaining())
            .min(centroid.len() - c_pos);

        composer.compose_centroid_run_segment(c_pos, step, qc_run, cm_run)?;

        qc_iter.advance_by(step);
        if c_pos >= cm_start {
            cm_iter.advance_by(step);
        }
        c_pos += step;
    }

    drain_trailing_composition(
        &mut qc_iter,
        &mut cm_iter,
        query,
        &mut composer.q_pos,
        &mut composer.encoder,
    )?;
    Ok(composer.encoder.into_delta())
}

struct A3mRunComposer<'a> {
    encoder: DeltaEncoder,
    query: &'a [Residue],
    centroid: &'a [Residue],
    q_pos: usize,
}

impl<'a> A3mRunComposer<'a> {
    #[inline]
    fn advance_query_slice(&mut self, step: usize) -> anyhow::Result<&'a [Residue]> {
        let q_end = self.q_pos + step;
        let q_slice = self.query.get(self.q_pos..q_end).ok_or_else(|| {
            anyhow::anyhow!(
                "q_to_c Match/Sub exceeds query length {} at {}",
                self.query.len(),
                self.q_pos
            )
        })?;
        self.q_pos = q_end;
        Ok(q_slice)
    }

    #[inline]
    fn compose_centroid_run_segment(
        &mut self,
        c_pos: usize,
        step: usize,
        qc_run: QcCentroidRun,
        cm_run: CmCentroidRun<'_>,
    ) -> anyhow::Result<()> {
        match (qc_run, cm_run) {
            (QcCentroidRun::Insert { .. }, CmCentroidRun::Deleted { .. }) => {}
            (QcCentroidRun::Insert { .. }, CmCentroidRun::Match { .. }) => {
                self.encoder
                    .emit_insert_slice(&self.centroid[c_pos..c_pos + step])?;
            }
            (QcCentroidRun::Insert { .. }, CmCentroidRun::Sub { ranks }) => {
                for (i, &rank) in ranks.iter().enumerate().take(step) {
                    let m_aa = decode_sub_rank(self.centroid[c_pos + i], rank);
                    self.encoder.emit_insert_one(m_aa)?;
                }
            }
            (
                QcCentroidRun::Match { .. } | QcCentroidRun::Sub { .. },
                CmCentroidRun::Deleted { .. },
            ) => {
                let _ = self.advance_query_slice(step)?;
                self.encoder.emit_delete_usize(step);
            }
            (QcCentroidRun::Match { .. }, CmCentroidRun::Match { .. }) => {
                let q_slice = self.advance_query_slice(step)?;
                let c_slice = &self.centroid[c_pos..c_pos + step];
                if q_slice == c_slice {
                    self.encoder.emit_match_usize(step)?;
                } else {
                    for (&q_aa, &c_aa) in q_slice.iter().zip(c_slice.iter()) {
                        self.encoder.emit_match_or_sub_one(q_aa, c_aa)?;
                    }
                }
            }
            (QcCentroidRun::Sub { .. }, CmCentroidRun::Match { .. }) => {
                let q_slice = self.advance_query_slice(step)?;
                let c_slice = &self.centroid[c_pos..c_pos + step];
                for (&q_aa, &c_aa) in q_slice.iter().zip(c_slice.iter()) {
                    self.encoder.emit_match_or_sub_one(q_aa, c_aa)?;
                }
            }
            (
                QcCentroidRun::Match { .. } | QcCentroidRun::Sub { .. },
                CmCentroidRun::Sub { ranks },
            ) => {
                let q_slice = self.advance_query_slice(step)?;
                let c_slice = &self.centroid[c_pos..c_pos + step];
                for i in 0..step {
                    let m_aa = decode_sub_rank(c_slice[i], ranks[i]);
                    self.encoder.emit_match_or_sub_one(q_slice[i], m_aa)?;
                }
            }
        }
        Ok(())
    }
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
            encoder.emit_delete_usize(del_len);
        } else {
            anyhow::bail!("Unexpected extra centroid-producing op in q_to_c after centroid end");
        }
    }
    if *q_pos < query.len() {
        let rem = query.len() - *q_pos;
        *q_pos = query.len();
        encoder.emit_delete_usize(rem);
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
