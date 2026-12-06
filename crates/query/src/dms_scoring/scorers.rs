//! Zero-shot substitution and indel scoring engines with 100% mutant row coverage guarantees.

use crate::dms_scoring::backbone::{ResolvedIndel3dBundle, WtMpnnDdgContext};
use pvault_core::blosum::BLOSUM62_SCORES;
use pvault_core::epistasis::{
    BatchEvalOptions, BatchParentPolicy, HoistedClusterEpistasisTable, HoistedWtEpistasisContext,
    MAX_CONSTRUCT_BATCH_SIZE, MpnnEnsembleScale, PreparedBatchEvaluator, WtDeltaMpnnInput,
    canonical_aa_index, mpnn_nats_to_bits,
};
use pvault_core::types::Residue;
use std::io::Write;

/// Streaming window size for parallel forced-parent indel scoring.
pub const INDEL_STREAM_WINDOW_SIZE: usize = 4_096;

/// Parses a single RFC-4180 CSV line supporting quoted commas and escaped double quotes (`""`).
#[must_use]
pub fn parse_csv_line(line: &str) -> Vec<String> {
    let mut fields = Vec::new();
    let mut current = String::new();
    let mut in_quotes = false;
    let bytes = line.trim_end_matches(['\r', '\n']).as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if in_quotes {
            if b == b'"' {
                if bytes.get(i + 1) == Some(&b'"') {
                    current.push('"');
                    i += 2;
                    continue;
                }
                in_quotes = false;
            } else {
                current.push(char::from(b));
            }
        } else if b == b'"' {
            in_quotes = true;
        } else if b == b',' {
            fields.push(core::mem::take(&mut current));
        } else {
            current.push(char::from(b));
        }
        i += 1;
    }
    fields.push(current);
    fields
}

/// Converts an ASCII amino-acid sequence into [`Residue`] values (mapping unknown codes to `X`).
#[must_use]
pub fn seq_str_to_residues(seq: &str) -> Vec<Residue> {
    seq.bytes()
        .filter(|b| !b.is_ascii_whitespace())
        .map(|b| Residue::from_ascii(b.to_ascii_uppercase()).unwrap_or(Residue::X))
        .collect()
}

/// Closed 2-variant wild-type verification policy for [`parse_mutant_spec_with_policy`]
/// (`1 byte`, non-zero niche).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum MutantSpecWtPolicy {
    /// Rejects any substitution whose expected wild-type residue disagrees with `wt[pos0]`.
    Strict = 1,
    /// Softly tolerates WT character mismatch while still enforcing coordinate bounds.
    SoftTolerate = 2,
}

const _: () = assert!(core::mem::size_of::<Option<MutantSpecWtPolicy>>() == 1);

/// Closed 2-variant error categorizing invalid mutant specifications without fabricating scores
/// (`1 byte`, non-zero niche).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum MutantSpecError {
    Malformed = 1,
    WtMismatch = 2,
}

const _: () = assert!(core::mem::size_of::<Option<MutantSpecError>>() == 1);

/// Parses a `:`-delimited substitution spec (e.g. `"A10V:K20E"`) against `wt` under explicit
/// [`MutantSpecWtPolicy`], returning `(0-based substitutions, BLOSUM62 Δscore)` or a typed
/// [`MutantSpecError`].
pub fn parse_mutant_spec_with_policy(
    spec: &str,
    wt: &[Residue],
    policy: MutantSpecWtPolicy,
) -> Result<(Vec<(usize, Residue)>, f64), MutantSpecError> {
    let mut muts = Vec::new();
    let mut blosum_delta = 0.0f64;
    for tok in spec.trim().split(':') {
        let t = tok.trim();
        let bytes = t.as_bytes();
        if bytes.len() < 3 {
            return Err(MutantSpecError::Malformed);
        }
        let wt_char = bytes[0].to_ascii_uppercase();
        let mut_char = bytes[bytes.len() - 1].to_ascii_uppercase();
        let pos_1based: usize = std::str::from_utf8(&bytes[1..bytes.len() - 1])
            .ok()
            .and_then(|s| s.parse().ok())
            .ok_or(MutantSpecError::Malformed)?;
        let pos_0 = pos_1based
            .checked_sub(1)
            .ok_or(MutantSpecError::Malformed)?;
        let expected_wt = Residue::from_ascii(wt_char).ok_or(MutantSpecError::Malformed)?;
        let mut_res = Residue::from_ascii(mut_char).ok_or(MutantSpecError::Malformed)?;
        let actual_wt = *wt.get(pos_0).ok_or(MutantSpecError::WtMismatch)?;
        let ref_aa = if actual_wt == expected_wt {
            actual_wt
        } else {
            match policy {
                MutantSpecWtPolicy::Strict => return Err(MutantSpecError::WtMismatch),
                MutantSpecWtPolicy::SoftTolerate => expected_wt,
            }
        };
        let b_mut = BLOSUM62_SCORES[ref_aa.as_usize()][mut_res.as_usize()];
        let b_wt = BLOSUM62_SCORES[ref_aa.as_usize()][ref_aa.as_usize()];
        blosum_delta += f64::from(b_mut) - f64::from(b_wt);
        muts.push((pos_0, mut_res));
    }
    if muts.is_empty() {
        Err(MutantSpecError::Malformed)
    } else {
        Ok((muts, blosum_delta))
    }
}

/// Parses a `:`-delimited substitution spec (e.g. `"A10V:K20E"`) against `wt`, returning
/// `(0-based substitutions, BLOSUM62 Δscore)`. Softly tolerates WT character mismatch while
/// always verifying bounds.
#[must_use]
pub fn parse_mutant_spec(spec: &str, wt: &[Residue]) -> Option<(Vec<(usize, Residue)>, f64)> {
    parse_mutant_spec_with_policy(spec, wt, MutantSpecWtPolicy::SoftTolerate).ok()
}

/// Sums finite `ProteinMPNN` single-mutant log-odds from raw `(wt_to_atom, ddg_log_odds)` slices
/// converted to base-2 bits via [`mpnn_nats_to_bits`], returning `None` if zero mutated sites
/// mapped onto a finite 3D residue.
#[must_use]
pub fn sum_mpnn_ddg_bits_slices(
    wt_to_atom: &[Option<usize>],
    ddg_log_odds: &[[f32; 20]],
    muts: &[(usize, Residue)],
) -> Option<f64> {
    let mut sum_bits = 0.0f64;
    let mut mapped = 0usize;
    for &(pos0, alt_aa) in muts {
        let Some(atom_idx) = wt_to_atom.get(pos0).copied().flatten() else {
            continue;
        };
        let Some(aa_idx) = canonical_aa_index(alt_aa) else {
            continue;
        };
        if let Some(row) = ddg_log_odds.get(atom_idx) {
            let nats = row[aa_idx];
            if nats.is_finite() {
                sum_bits += f64::from(mpnn_nats_to_bits(nats));
                mapped += 1;
            }
        }
    }
    (mapped > 0).then_some(sum_bits)
}

/// Sums finite `ProteinMPNN` single-mutant log-odds converted to base-2 bits via
/// [`mpnn_nats_to_bits`], returning `None` if zero mutated sites mapped onto a finite 3D residue.
#[must_use]
pub fn sum_mpnn_ddg_bits(mpnn: &WtMpnnDdgContext, muts: &[(usize, Residue)]) -> Option<f64> {
    sum_mpnn_ddg_bits_slices(&mpnn.wt_to_atom, &mpnn.ddg_log_odds, muts)
}

/// Active per-assay substitution scoring engine.
pub enum SubstitutionEngine<'a> {
    MsaPlusMpnn3d {
        table: &'a HoistedClusterEpistasisTable,
        wt_ctx: &'a HoistedWtEpistasisContext,
        mpnn: &'a WtMpnnDdgContext,
        scale: MpnnEnsembleScale,
    },
    MsaOnly {
        table: &'a HoistedClusterEpistasisTable,
        wt_ctx: &'a HoistedWtEpistasisContext,
    },
    Mpnn3dOnly {
        mpnn: &'a WtMpnnDdgContext,
    },
    BlosumFallback,
}

/// Finite score emitted for a single substitution variant
/// (higher = fitter / more benign, `directionality = +1`).
#[derive(Copy, Clone, Debug)]
pub struct SubstitutionVariantScore {
    pub score: f64,
    pub used_fallback: bool,
}

impl SubstitutionEngine<'_> {
    /// Scores one substitution variant with guaranteed finite outputs (`100%` row coverage).
    #[must_use]
    pub fn score_variant(
        &self,
        wt: &[Residue],
        muts: &[(usize, Residue)],
        blosum_delta: f64,
    ) -> SubstitutionVariantScore {
        let safe_blosum = if blosum_delta.is_finite() {
            blosum_delta
        } else {
            0.0
        };
        match self {
            Self::MsaPlusMpnn3d {
                table,
                wt_ctx,
                mpnn,
                scale,
            } => {
                let fit = wt_ctx.evaluate_wt_delta_construct_mutations(table, muts);
                let msa_opt = (fit.mapped_mutations > 0)
                    .then(|| f64::from(fit.delta_e_total))
                    .filter(|v| v.is_finite());
                let mpnn_opt = sum_mpnn_ddg_bits(mpnn, muts).filter(|v| v.is_finite());
                if msa_opt.is_some() || mpnn_opt.is_some() {
                    let (di, de, _) = scale.combine_wt_delta_mutations(
                        &WtDeltaMpnnInput {
                            table,
                            wt_ctx,
                            wt_residues: wt,
                            ref_to_mpnn_atom: &mpnn.wt_to_atom,
                            mpnn_ddg_nats: &mpnn.ddg_log_odds,
                            atom_reliability: Some(&mpnn.atom_reliability),
                        },
                        muts,
                    );
                    let joint_raw = f64::from(di + de);
                    let score = if joint_raw.is_finite() {
                        joint_raw
                    } else {
                        msa_opt.or(mpnn_opt).unwrap_or(safe_blosum)
                    };
                    SubstitutionVariantScore {
                        score,
                        used_fallback: false,
                    }
                } else {
                    SubstitutionVariantScore {
                        score: safe_blosum,
                        used_fallback: true,
                    }
                }
            }
            Self::MsaOnly { table, wt_ctx } => {
                let fit = wt_ctx.evaluate_wt_delta_construct_mutations(table, muts);
                if fit.mapped_mutations > 0 && fit.delta_e_total.is_finite() {
                    SubstitutionVariantScore {
                        score: f64::from(fit.delta_e_total),
                        used_fallback: false,
                    }
                } else {
                    SubstitutionVariantScore {
                        score: safe_blosum,
                        used_fallback: true,
                    }
                }
            }
            Self::Mpnn3dOnly { mpnn } => {
                if let Some(score) = sum_mpnn_ddg_bits(mpnn, muts).filter(|v| v.is_finite()) {
                    SubstitutionVariantScore {
                        score,
                        used_fallback: false,
                    }
                } else {
                    SubstitutionVariantScore {
                        score: safe_blosum,
                        used_fallback: true,
                    }
                }
            }
            Self::BlosumFallback => SubstitutionVariantScore {
                score: safe_blosum,
                used_fallback: true,
            },
        }
    }
}

/// Evaluates a slice of variant sequences through `evaluator`, returning one finite `f64` per
/// input sequence (falling back to `-|len(mut) - len(wt)|` for any variant that cannot be scored).
#[expect(
    clippy::cast_precision_loss,
    reason = "Protein sequence length differences <= 16384 fit losslessly in f64"
)]
#[must_use]
pub fn score_indel_sequences_with_evaluator(
    evaluator: &PreparedBatchEvaluator<'_>,
    wt_len: usize,
    mut_seqs: &[String],
) -> Vec<f64> {
    let mut scores = Vec::with_capacity(mut_seqs.len());
    let flush_cap = if evaluator.is_forced_parent_active() {
        INDEL_STREAM_WINDOW_SIZE
    } else {
        MAX_CONSTRUCT_BATCH_SIZE
    };
    let mut chunk_seqs: Vec<String> = Vec::with_capacity(flush_cap.min(mut_seqs.len()));
    let mut chunk_orig_idx: Vec<usize> = Vec::with_capacity(flush_cap.min(mut_seqs.len()));
    scores.resize(mut_seqs.len(), f64::NAN);

    let flush = |chunk: &mut Vec<String>, orig: &mut Vec<usize>, out: &mut [f64]| {
        if chunk.is_empty() {
            return;
        }
        if evaluator.is_forced_parent_active() {
            let mut tmp = Vec::with_capacity(chunk.len());
            if evaluator
                .evaluate_forced_parent_scores_into(chunk, &mut tmp)
                .is_ok()
                && tmp.len() == chunk.len()
            {
                for (&dst_i, &val) in orig.iter().zip(tmp.iter()) {
                    if val.is_finite() {
                        out[dst_i] = val;
                    }
                }
            }
        } else if let Ok(ranked) = evaluator.evaluate_batch(chunk) {
            for entry in ranked.entries {
                let local = usize::from(entry.construct_idx);
                if let Some(score) = entry.composite_score
                    && score.is_finite()
                    && let Some(&dst_i) = orig.get(local)
                {
                    out[dst_i] = f64::from(score);
                }
            }
        }
        chunk.clear();
        orig.clear();
    };

    for (idx, seq) in mut_seqs.iter().enumerate() {
        if seq.len() < 10 {
            scores[idx] = -(seq.len().abs_diff(wt_len) as f64);
            continue;
        }
        chunk_seqs.push(seq.clone());
        chunk_orig_idx.push(idx);
        if chunk_seqs.len() == flush_cap {
            flush(&mut chunk_seqs, &mut chunk_orig_idx, &mut scores);
        }
    }
    flush(&mut chunk_seqs, &mut chunk_orig_idx, &mut scores);

    for (idx, val) in scores.iter_mut().enumerate() {
        if !val.is_finite() {
            *val = -(mut_seqs[idx].len().abs_diff(wt_len) as f64);
        }
    }
    scores
}

/// Scores a slice of indel variant sequences in a single pass with the configured
/// (`MSA + 3D/MPNN` or pure `MSA-only`) engine (`INV-SCORE-DMS-MODALITY-ISOLATION-1`).
#[must_use]
pub fn score_indel_sequences(
    table: &HoistedClusterEpistasisTable,
    wt: &[Residue],
    indel_3d: Option<&ResolvedIndel3dBundle>,
    mut_seqs: &[String],
) -> Vec<f64> {
    let eval = table.prepare_batch_evaluator(BatchEvalOptions {
        parent_policy: BatchParentPolicy::ForcedVariantParent(wt),
        reference_envelope: None,
        mpnn_context: indel_3d.and_then(ResolvedIndel3dBundle::as_mpnn_context),
        indel_3d_context: indel_3d.map(ResolvedIndel3dBundle::as_indel_3d_context),
        parent_folded_core_cols: None,
        site_track: None,
        invalid_entry_indices: &[],
        expressed_parent_residues: Some(wt),
        ..BatchEvalOptions::default()
    });
    score_indel_sequences_with_evaluator(&eval, wt.len(), mut_seqs)
}

/// Computes the 0-based edit span `[edit_start, edit_end]` on `wt` for one `mut_seq` via
/// case-insensitive ASCII common-prefix and common-suffix matching.
#[must_use]
pub fn find_indel_edit_span(wt: &str, mut_seq: &str) -> (usize, usize) {
    let wb = wt.as_bytes();
    let mb = mut_seq.as_bytes();
    let min_len = wb.len().min(mb.len());
    let mut prefix = 0usize;
    while prefix < min_len && wb[prefix].eq_ignore_ascii_case(&mb[prefix]) {
        prefix += 1;
    }
    let rem_w = wb.len() - prefix;
    let rem_m = mb.len() - prefix;
    let max_suffix = rem_w.min(rem_m);
    let mut suffix = 0usize;
    while suffix < max_suffix
        && wb[wb.len() - 1 - suffix].eq_ignore_ascii_case(&mb[mb.len() - 1 - suffix])
    {
        suffix += 1;
    }
    let edit_end = wb.len().saturating_sub(suffix).max(prefix);
    (prefix, edit_end)
}

/// Zero-allocation window slice of `mut_seq` corresponding to `wt[win_start..win_end]` when its
/// edit falls strictly inside `[win_start..win_end]`.
#[inline]
#[must_use]
pub fn slice_variant_to_window<'a>(
    wt: &str,
    mut_seq: &'a str,
    win_start: usize,
    win_end: usize,
) -> Option<&'a str> {
    let suffix_trim = wt.len().checked_sub(win_end)?;
    if win_start + suffix_trim > mut_seq.len() {
        return None;
    }
    let mut_end = mut_seq.len() - suffix_trim;
    if win_start >= mut_end {
        return None;
    }
    mut_seq.get(win_start..mut_end)
}

/// Partitions indel variants of a giant protein (`wt_str.len() > max_win`) into `<= max_win`
/// windows strictly guaranteeing `ws <= es && ee <= we && we - ws <= max_win` for every
/// admissible edit (`ee - es <= max_win`), skipping oversized edits (`ee - es > max_win`) for
/// deterministic fallback (`INV-VEP-RUST-GIANT-WINDOW-1`).
#[must_use]
pub fn build_giant_indel_windows(
    wt_str: &str,
    mut_seqs: &[String],
    max_win: usize,
) -> Vec<((usize, usize), Vec<usize>)> {
    let wt_len = wt_str.len();
    if wt_len == 0 || max_win == 0 {
        return Vec::new();
    }
    let half = max_win / 2;
    let mut windows: Vec<((usize, usize), Vec<usize>)> = Vec::new();
    for (idx, seq) in mut_seqs.iter().enumerate() {
        let (es, ee) = find_indel_edit_span(wt_str, seq);
        let edit_len = ee.saturating_sub(es);
        if edit_len > max_win {
            // Oversized edit (> max_win deleted WT residues): leave unassigned for deterministic fallback.
            continue;
        }
        let slack = max_win - edit_len;
        let pad = 64usize.min(slack / 2);
        let need_s = es.saturating_sub(pad);
        let need_e = (ee + pad).min(wt_len);
        if let Some((_, members)) = windows
            .iter_mut()
            .find(|((ws, we), _)| *ws <= need_s && need_e <= *we)
        {
            members.push(idx);
            continue;
        }
        let center = usize::midpoint(es, ee);
        let mut ws = center.saturating_sub(half);
        let mut we = (ws + max_win).min(wt_len);
        if we - ws < max_win && wt_len >= max_win {
            ws = we - max_win;
        }
        // Strictly enforce post-clamp containment `ws <= es && ee <= we && we - ws <= max_win`.
        if ws > es {
            ws = es;
            we = (ws + max_win).min(wt_len);
        }
        if we < ee {
            we = ee;
            ws = we.saturating_sub(max_win);
        }
        debug_assert!(ws <= es && ee <= we && we - ws <= max_win && we <= wt_len);
        windows.push(((ws, we), vec![idx]));
    }
    windows
}

/// Writes one strict 2-column CSV score row (`key,score\n`), quoting `key` only if needed.
pub fn write_score_csv_row(out: &mut impl Write, key: &str, score: f64) -> anyhow::Result<()> {
    let s = if score.is_finite() { score } else { 0.0 };
    if key.contains(',') || key.contains('"') {
        let escaped = key.replace('"', "\"\"");
        writeln!(out, "\"{escaped}\",{s:.6}")?;
    } else {
        writeln!(out, "{key},{s:.6}")?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_mutant_spec_with_policy_enforces_strict_vs_soft_wt_semantics() {
        let wt = seq_str_to_residues("ACDEF");
        // Matching multi-mutant succeeds identically under both policies.
        let (strict_muts, strict_blosum) =
            parse_mutant_spec_with_policy("A1G:D3E", &wt, MutantSpecWtPolicy::Strict)
                .expect("matching multi-mutant");
        let (soft_muts, soft_blosum) =
            parse_mutant_spec_with_policy("A1G:D3E", &wt, MutantSpecWtPolicy::SoftTolerate)
                .expect("soft matching multi-mutant");
        assert_eq!(strict_muts, vec![(0, Residue::G), (2, Residue::E)]);
        assert_eq!(strict_muts, soft_muts);
        assert!((strict_blosum - soft_blosum).abs() < 1e-12);

        // WT mismatch rejects under Strict and tolerates under SoftTolerate.
        assert_eq!(
            parse_mutant_spec_with_policy("W1G", &wt, MutantSpecWtPolicy::Strict),
            Err(MutantSpecError::WtMismatch)
        );
        let (soft_mm, _) =
            parse_mutant_spec_with_policy("W1G", &wt, MutantSpecWtPolicy::SoftTolerate)
                .expect("soft tolerates WT mismatch");
        assert_eq!(soft_mm, vec![(0, Residue::G)]);

        // Out-of-bounds rejects under both policies; malformed rejects as Malformed.
        assert_eq!(
            parse_mutant_spec_with_policy("A9G", &wt, MutantSpecWtPolicy::SoftTolerate),
            Err(MutantSpecError::WtMismatch)
        );
        assert_eq!(
            parse_mutant_spec_with_policy("A0G", &wt, MutantSpecWtPolicy::Strict),
            Err(MutantSpecError::Malformed)
        );
        assert_eq!(
            parse_mutant_spec_with_policy("bad", &wt, MutantSpecWtPolicy::Strict),
            Err(MutantSpecError::Malformed)
        );
    }

    #[test]
    fn find_indel_edit_span_is_case_insensitive_and_giant_windows_enforce_containment() {
        let wt = "MAAAAAAAAAACDEFGHIKLMNNNNNNNNNN";
        let mut_lower_del = "maaaaaaaaaacdfghiklmnnnnnnnnnn";
        let (es, ee) = find_indel_edit_span(wt, mut_lower_del);
        assert_eq!((es, ee), (13, 14));
        assert_eq!(
            slice_variant_to_window(wt, mut_lower_del, 5, 25),
            Some("aaaaaacdfghiklmnnnn")
        );

        // Degenerate zero max_win guard
        assert!(build_giant_indel_windows(wt, &[mut_lower_del.to_owned()], 0).is_empty());

        // Strict post-clamp containment and oversized edit skip for custom max_win = 100
        let alphabet = b"ACDEFGHIKLMNPQRSTVWY";
        let giant_wt: String = (0..300)
            .map(|i| alphabet[(i * 7 + (i / 11) * 3) % 20] as char)
            .collect();
        let admissible = format!("{}{}", &giant_wt[..40], &giant_wt[135..]); // 95-aa deletion <= 100
        let oversized = format!("{}{}", &giant_wt[..40], &giant_wt[150..]); // 110-aa deletion > 100
        let windows = build_giant_indel_windows(&giant_wt, &[admissible.clone(), oversized], 100);
        assert_eq!(windows.len(), 1);
        let ((ws, we), members) = &windows[0];
        assert_eq!(members.as_slice(), &[0]);
        let (aes, aee) = find_indel_edit_span(&giant_wt, &admissible);
        assert!(*ws <= aes && aee <= *we && *we - *ws <= 100 && *we <= giant_wt.len());
    }
}
