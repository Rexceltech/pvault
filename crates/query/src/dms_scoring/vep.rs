//! `PVVEP01` Multimodal Neural DMS & Clinical Variant Scoring Driver (`pvault_query::dms_scoring::vep`).
//!
//! Executes pure-Rust zero-copy `PVVEP01` inference across all 4 benchmark tracks (`dms-subs`,
//! `dms-indels`, `clinical-subs`, `clinical-indels`) in both `--mode standalone` and `--mode vault`,
//! enforcing:
//! - Strict modality isolation and `--msa-only` 0-3D execution,
//! - Deterministic zero-modality fallback (`BLOSUM62` / `-|len(mut) - len(wt)|`) with explicit
//!   `fallback_variants` accounting (never evaluating a sequence-blind neural pass),
//! - Giant-protein (`L > 2048`) windowing preserving exact input CSV row order, strict indel
//!   edit-span containment, and additive cross-window multi-mutant decomposition
//!   (`INV-VEP-RUST-GIANT-WINDOW-1`).

use super::scorers::{
    find_indel_edit_span, parse_csv_line, parse_mutant_spec, seq_str_to_residues,
    slice_variant_to_window, write_score_csv_row,
};
use super::vep_features::{
    OwnedPvvepPhyloMsa, OwnedPvvepStruct3d, ResolvedVepBackbone, VepPhyloMsaScratch,
    build_vep_struct_3d_from_backbone, extract_standalone_a2m_phylo_msa_for_vep,
    extract_vault_phylo_msa_for_vep, resolve_vep_assay_backbone, slice_vep_backbone_for_window,
};
use super::{
    AssayScoringDiag, DmsScoreConfig, DmsScoringMode, DmsVaultBundle, ManifestEntry,
    read_indel_variant_sequences,
};
use crate::service::MappedPvvepModel;
use pvault_core::biophysics::pvvep::{
    MAX_VEP_SEQ_LEN, PvvepModalityRegime, PvvepPottsOutput, PvvepProteinInput, PvvepScratch,
    infer_pvvep, resolve_pvvep_regime, score_indel_edit, score_multi_mutant_delta_e,
    score_single_mutant_delta_e,
};
use pvault_core::types::Residue;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;

/// Parsed substitution assay row preserving exact input order and fallback score.
struct ParsedSubRow {
    raw_mutant: String,
    parsed: Option<(Vec<(usize, u8)>, f64)>,
}

/// Output of a single `PVVEP01` window forward pass.
struct WindowPottsResult {
    wt_aa: Vec<u8>,
    potts: PvvepPottsOutput,
    single_de: Vec<[f32; 20]>,
    used_msa: bool,
    used_3d: bool,
    neff: f32,
}

#[inline]
fn residues_to_aa_u8(residues: &[Residue]) -> Vec<u8> {
    residues
        .iter()
        .map(|r| {
            let idx = r.as_usize();
            if idx < 20 {
                u8::try_from(idx).unwrap_or(20)
            } else {
                20
            }
        })
        .collect()
}

fn read_substitution_rows(in_csv: &Path, wt: &[Residue]) -> anyhow::Result<Vec<ParsedSubRow>> {
    let file = File::open(in_csv)?;
    let mut reader = BufReader::with_capacity(64 * 1024, file);
    let mut line = String::new();
    anyhow::ensure!(
        reader.read_line(&mut line)? > 0,
        "Empty assay CSV '{}'",
        in_csv.display()
    );
    let header = parse_csv_line(&line);
    let i_mut = header
        .iter()
        .position(|c| c.trim() == "mutant")
        .ok_or_else(|| anyhow::anyhow!("Missing 'mutant' column in '{}'", in_csv.display()))?;

    let mut rows = Vec::new();
    loop {
        line.clear();
        if reader.read_line(&mut line)? == 0 {
            break;
        }
        if line.trim().is_empty() {
            continue;
        }
        let fields = parse_csv_line(&line);
        let Some(raw_mut) = fields.get(i_mut).map(|s| s.trim()) else {
            continue;
        };
        if raw_mut.is_empty() {
            continue;
        }
        let parsed = parse_mutant_spec(raw_mut, wt).map(|(muts, blosum)| {
            let conv: Vec<(usize, u8)> = muts
                .into_iter()
                .map(|(p, r)| {
                    let idx = r.as_usize();
                    (
                        p,
                        if idx < 20 {
                            u8::try_from(idx).unwrap_or(20)
                        } else {
                            20
                        },
                    )
                })
                .collect();
            (conv, blosum)
        });
        rows.push(ParsedSubRow {
            raw_mutant: raw_mut.to_owned(),
            parsed,
        });
    }
    Ok(rows)
}

fn resolve_window_msa(
    cfg: &DmsScoreConfig,
    vaults: &DmsVaultBundle,
    entry: &ManifestEntry,
    wt: &[Residue],
    window: (usize, usize),
    anchor_cid: Option<pvault_core::types::P3dChainId>,
    msa_scratch: &mut VepPhyloMsaScratch,
) -> Option<OwnedPvvepPhyloMsa> {
    let (ws, we) = window;
    match cfg.mode {
        DmsScoringMode::Standalone => cfg.msa_dir.as_deref().and_then(|d| {
            let win_override = if ws == 0 && we == wt.len() {
                None
            } else {
                Some((ws, we))
            };
            extract_standalone_a2m_phylo_msa_for_vep(d, entry, wt, win_override, msa_scratch)
        }),
        DmsScoringMode::Vault => {
            let win_wt = &wt[ws..we];
            let full_len = ws == 0 && we == wt.len();
            extract_vault_phylo_msa_for_vep(
                win_wt,
                full_len.then_some(entry.uniprot_id.as_deref()).flatten(),
                full_len.then_some(anchor_cid).flatten(),
                vaults,
                msa_scratch,
            )
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "Internal single-window PVVEP01 forward helper sharing reusable scratch buffers"
)]
fn run_window_pvvep(
    cfg: &DmsScoreConfig,
    vaults: &DmsVaultBundle,
    model: &MappedPvvepModel,
    force_msa_only: bool,
    entry: &ManifestEntry,
    wt: &[Residue],
    window: (usize, usize),
    backbone_opt: Option<&ResolvedVepBackbone>,
    msa_scratch: &mut VepPhyloMsaScratch,
    vep_scratch: &mut PvvepScratch,
) -> anyhow::Result<Option<WindowPottsResult>> {
    let (ws, we) = window;
    let win_wt = &wt[ws..we];
    let win_len = win_wt.len();
    if win_len == 0 || win_len > MAX_VEP_SEQ_LEN {
        return Ok(None);
    }

    let struct_3d: Option<OwnedPvvepStruct3d> = if force_msa_only {
        None
    } else {
        backbone_opt.and_then(|bb| build_vep_struct_3d_from_backbone(win_wt, bb))
    };
    let anchor_cid = backbone_opt.and_then(|bb| bb.p3d_chain_id);
    let phylo_msa = resolve_window_msa(cfg, vaults, entry, wt, window, anchor_cid, msa_scratch);

    // Zero-modality fail-safe: NEVER run a sequence-blind neural pass.
    if struct_3d.is_none() && phylo_msa.is_none() {
        return Ok(None);
    }
    if force_msa_only && phylo_msa.is_none() {
        return Ok(None);
    }

    let regime = if force_msa_only {
        PvvepModalityRegime::MsaOnly
    } else {
        resolve_pvvep_regime(struct_3d.is_some(), phylo_msa.is_some(), None)
    };
    let s3d_input = struct_3d.as_ref().map(OwnedPvvepStruct3d::as_input);
    let msa_input = phylo_msa.as_ref().map(OwnedPvvepPhyloMsa::as_input);
    let input = PvvepProteinInput {
        seq_len: win_len,
        crop_start: ws,
        orig_len: wt.len(),
        struct_3d: if regime.uses_3d() { s3d_input } else { None },
        phylo_msa: if regime.uses_msa() { msa_input } else { None },
        regime_override: Some(regime),
    };
    let view = model
        .as_view()
        .map_err(|err| anyhow::anyhow!("PVVEP01 view construction failed: {err}"))?;
    let potts = infer_pvvep(&view, &input, vep_scratch)
        .map_err(|err| anyhow::anyhow!("PVVEP01 inference failed for '{}': {err}", entry.dms_id))?;
    vep_scratch.release_oversized(win_len);

    let wt_aa = residues_to_aa_u8(win_wt);
    let single_de = score_single_mutant_delta_e(&potts, &wt_aa);
    let neff = phylo_msa.as_ref().map_or(0.0, |m| m.n_eff_full);

    Ok(Some(WindowPottsResult {
        wt_aa,
        potts,
        single_de,
        used_msa: regime.uses_msa() && phylo_msa.is_some(),
        used_3d: regime.uses_3d() && struct_3d.is_some(),
        neff,
    }))
}

fn score_mutations_in_window(win: &WindowPottsResult, local_muts: &[(usize, u8)]) -> Option<f64> {
    if local_muts.is_empty() {
        return Some(0.0);
    }
    for &(p, aa) in local_muts {
        if p >= win.wt_aa.len() || aa >= 20 || win.wt_aa[p] >= 20 {
            return None;
        }
    }
    let val = if local_muts.len() == 1 {
        let (p, aa) = local_muts[0];
        f64::from(win.single_de[p][usize::from(aa)])
    } else {
        score_multi_mutant_delta_e(&win.potts, &win.wt_aa, &win.single_de, local_muts)
    };
    val.is_finite().then_some(val)
}

/// Greedily covers mutated 0-based positions and in-span multi-mutants of a giant protein
/// (`wt_len > MAX_VEP_SEQ_LEN`) with minimal `<= MAX_VEP_SEQ_LEN` residue windows
/// (`INV-VEP-RUST-GIANT-WINDOW-1`).
fn build_giant_sub_windows(wt_len: usize, rows: &[ParsedSubRow]) -> Vec<(usize, usize)> {
    let max_win = MAX_VEP_SEQ_LEN;
    let half = max_win / 2;
    let mut windows: Vec<(usize, usize)> = Vec::new();

    // 1. Ensure every in-span multi-mutant (`max_p - min_p < MAX_VEP_SEQ_LEN`) fits jointly in one
    //    window so exact intra-window Potts epistasis is preserved.
    for row in rows {
        let Some((muts, _)) = row.parsed.as_ref() else {
            continue;
        };
        if muts.len() < 2 {
            continue;
        }
        let mut min_p = usize::MAX;
        let mut max_p = 0usize;
        for &(p, _) in muts {
            if p >= wt_len {
                min_p = usize::MAX;
                break;
            }
            min_p = min_p.min(p);
            max_p = max_p.max(p);
        }
        if min_p == usize::MAX {
            continue;
        }
        let span_end = max_p + 1;
        let span_len = span_end - min_p;
        if span_len > max_win {
            continue;
        }
        if windows
            .iter()
            .any(|&(ws, we)| ws <= min_p && span_end <= we)
        {
            continue;
        }
        let center = usize::midpoint(min_p, span_end);
        let mut ws = center.saturating_sub(half);
        let mut we = (ws + max_win).min(wt_len);
        if we - ws < max_win && wt_len >= max_win {
            ws = we - max_win;
        }
        if ws > min_p {
            ws = min_p;
            we = (ws + max_win).min(wt_len);
        }
        if we < span_end {
            we = span_end;
            ws = we.saturating_sub(max_win);
        }
        windows.push((ws, we));
    }

    // 2. Cover all remaining unique mutated positions with padded windows.
    let mut positions: Vec<usize> = rows
        .iter()
        .filter_map(|r| r.parsed.as_ref())
        .flat_map(|(muts, _)| muts.iter().map(|&(p, _)| p))
        .filter(|&p| p < wt_len)
        .collect();
    positions.sort_unstable();
    positions.dedup();

    let pad = 64usize;
    for pos in positions {
        let need_s = pos.saturating_sub(pad);
        let need_e = (pos + 1 + pad).min(wt_len);
        if windows.iter().any(|&(ws, we)| ws <= need_s && need_e <= we) {
            continue;
        }
        let mut ws = pos.saturating_sub(half);
        let mut we = (ws + max_win).min(wt_len);
        if we - ws < max_win && wt_len >= max_win {
            ws = we - max_win;
        }
        we = we.max(need_e).min(wt_len);
        if we - ws > max_win {
            ws = we - max_win;
        }
        windows.push((ws, we));
    }
    windows
}

/// Pre-assigns each parsed substitution row's mutations to window index(es) using only `(ws, we)`
/// coordinates so giant proteins stream one `WindowPottsResult` (`<= 105 MiB`) at a time instead
/// of retaining `O(W × 105 MiB)` concurrently.
type WindowSubAssignments = Vec<Vec<(usize, Vec<(usize, u8)>)>>;

fn assign_rows_to_sub_windows(
    windows: &[(usize, usize)],
    rows: &[ParsedSubRow],
) -> (WindowSubAssignments, Vec<bool>) {
    let mut per_win: WindowSubAssignments = vec![Vec::new(); windows.len()];
    let mut row_failed = vec![false; rows.len()];

    for (row_idx, row) in rows.iter().enumerate() {
        let Some((muts, _)) = row.parsed.as_ref() else {
            row_failed[row_idx] = true;
            continue;
        };
        if muts.is_empty() {
            continue;
        }
        // Fast path: if any single window contains all mutations, score exact joint Potts ΔE.
        if let Some(w_idx) = windows
            .iter()
            .position(|&(ws, we)| muts.iter().all(|&(p, _)| p >= ws && p < we))
        {
            let ws = windows[w_idx].0;
            let local: Vec<(usize, u8)> = muts.iter().map(|&(p, a)| (p - ws, a)).collect();
            per_win[w_idx].push((row_idx, local));
            continue;
        }

        // Cross-window multi-mutant: partition deterministically to the first containing window
        // per mutation (preserving exact intra-window Potts epistasis on each subset).
        let mut buckets: Vec<(usize, Vec<(usize, u8)>)> = Vec::new();
        let mut all_assigned = true;
        for &(p, a) in muts {
            let Some(w_idx) = windows.iter().position(|&(ws, we)| p >= ws && p < we) else {
                all_assigned = false;
                break;
            };
            let local_p = p - windows[w_idx].0;
            if let Some((_, list)) = buckets.iter_mut().find(|(wi, _)| *wi == w_idx) {
                list.push((local_p, a));
            } else {
                buckets.push((w_idx, vec![(local_p, a)]));
            }
        }
        if !all_assigned {
            row_failed[row_idx] = true;
            continue;
        }
        for (w_idx, local) in buckets {
            per_win[w_idx].push((row_idx, local));
        }
    }

    (per_win, row_failed)
}

/// Scores a substitution DMS or Clinical assay (`dms-subs` / `clinical-subs`) using `PVVEP01`,
/// streaming at most one `WindowPottsResult` at a time to bound peak per-worker RSS even on
/// multi-window giant proteins (`L > 2048`).
pub(super) fn score_substitution_assay_vep(
    cfg: &DmsScoreConfig,
    vaults: &DmsVaultBundle,
    model: &MappedPvvepModel,
    force_msa_only: bool,
    entry: &ManifestEntry,
    in_csv: &Path,
    out_csv: &Path,
) -> anyhow::Result<AssayScoringDiag> {
    let wt = seq_str_to_residues(&entry.target_seq);
    let rows = read_substitution_rows(in_csv, &wt)?;
    let mut msa_scratch = VepPhyloMsaScratch::new();
    let mut vep_scratch = PvvepScratch::new();

    let is_giant = wt.len() > MAX_VEP_SEQ_LEN;
    let windows = if is_giant {
        build_giant_sub_windows(wt.len(), &rows)
    } else if wt.is_empty() {
        Vec::new()
    } else {
        vec![(0, wt.len())]
    };
    let (per_win_work, mut row_failed) = assign_rows_to_sub_windows(&windows, &rows);
    let mut scores = vec![0.0_f64; rows.len()];

    let full_bb_opt = if windows.is_empty() {
        None
    } else {
        let max_bb_len = if is_giant { wt.len() } else { MAX_VEP_SEQ_LEN };
        resolve_vep_assay_backbone(cfg, vaults, entry, &wt, max_bb_len, force_msa_only)
    };

    let mut used_msa = false;
    let mut used_3d = false;
    let mut max_neff = 0.0_f32;

    for (w_idx, &(ws, we)) in windows.iter().enumerate() {
        let work = &per_win_work[w_idx];
        if work.is_empty() {
            continue;
        }
        let win_bb = if is_giant {
            full_bb_opt
                .as_ref()
                .and_then(|bb| slice_vep_backbone_for_window(bb, wt.len(), ws, we, MAX_VEP_SEQ_LEN))
        } else {
            full_bb_opt.clone()
        };
        let res_opt = run_window_pvvep(
            cfg,
            vaults,
            model,
            force_msa_only,
            entry,
            &wt,
            (ws, we),
            win_bb.as_ref(),
            &mut msa_scratch,
            &mut vep_scratch,
        )?;
        if let Some(res) = res_opt {
            used_msa |= res.used_msa;
            used_3d |= res.used_3d;
            max_neff = max_neff.max(res.neff);
            for (row_idx, local_muts) in work {
                if row_failed[*row_idx] {
                    continue;
                }
                if let Some(delta) = score_mutations_in_window(&res, local_muts) {
                    scores[*row_idx] += delta;
                } else {
                    row_failed[*row_idx] = true;
                }
            }
            // `res` (and its `j_ij` slab) drops here before the next giant window starts.
        } else {
            for (row_idx, _) in work {
                row_failed[*row_idx] = true;
            }
        }
    }

    let mut out = BufWriter::with_capacity(64 * 1024, File::create(out_csv)?);
    writeln!(out, "mutant,{}", cfg.score_column)?;
    let mut fallback_variants = 0usize;
    for (idx, row) in rows.iter().enumerate() {
        let score = if !row_failed[idx] && scores[idx].is_finite() {
            scores[idx]
        } else {
            fallback_variants += 1;
            row.parsed.as_ref().map_or(0.0, |(_, blosum)| *blosum)
        };
        write_score_csv_row(&mut out, &row.raw_mutant, score)?;
    }
    out.flush()?;

    Ok(AssayScoringDiag {
        dms_id: entry.dms_id.clone(),
        variants_written: rows.len(),
        used_msa,
        used_3d_contacts: used_3d,
        used_mpnn_or_indel_3d: used_3d,
        fallback_variants,
        effective_neff: max_neff,
    })
}

fn score_single_indel_in_potts(
    potts: &PvvepPottsOutput,
    wt_aa: &[u8],
    single_de: &[[f32; 20]],
    wt_str: &str,
    mut_seq: &str,
) -> Option<f64> {
    if wt_str.len() != potts.seq_len || mut_seq.is_empty() {
        return None;
    }
    let s = score_indel_edit(
        potts,
        wt_aa,
        single_de,
        wt_str.as_bytes(),
        mut_seq.as_bytes(),
    );
    s.is_finite().then_some(s)
}

/// Partitions indel variants of a giant protein (`wt_len > MAX_VEP_SEQ_LEN`) into `<= MAX_VEP_SEQ_LEN`
/// windows strictly guaranteeing `ws <= es && ee <= we && we - ws <= MAX_VEP_SEQ_LEN` for every
/// admissible edit (`ee - es <= MAX_VEP_SEQ_LEN`), skipping oversized edits (`ee - es > MAX_VEP_SEQ_LEN`)
/// for deterministic fallback (`INV-VEP-RUST-GIANT-WINDOW-1`).
fn build_giant_vep_indel_windows(
    wt_str: &str,
    mut_seqs: &[String],
) -> Vec<((usize, usize), Vec<usize>)> {
    let wt_len = wt_str.len();
    let max_win = MAX_VEP_SEQ_LEN;
    let half = max_win / 2;
    let mut windows: Vec<((usize, usize), Vec<usize>)> = Vec::new();
    for (idx, seq) in mut_seqs.iter().enumerate() {
        let (es, ee) = find_indel_edit_span(wt_str, seq);
        let edit_len = ee.saturating_sub(es);
        if edit_len > max_win {
            // Oversized edit (> 2048 deleted WT residues): leave unassigned for deterministic fallback.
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
        // Strictly enforce containment `ws <= es && ee <= we && we - ws <= max_win`.
        if ws > es {
            ws = es;
            we = (ws + max_win).min(wt_len);
        }
        if we < ee {
            we = ee;
            ws = we.saturating_sub(max_win);
        }
        debug_assert!(ws <= es && ee <= we && we - ws <= max_win);
        windows.push(((ws, we), vec![idx]));
    }
    windows
}

#[expect(
    clippy::too_many_arguments,
    reason = "Giant-protein indel windowing helper sharing reusable scratch buffers"
)]
fn score_giant_indel_windows_vep(
    cfg: &DmsScoreConfig,
    vaults: &DmsVaultBundle,
    model: &MappedPvvepModel,
    force_msa_only: bool,
    entry: &ManifestEntry,
    wt: &[Residue],
    mut_seqs: &[String],
    msa_scratch: &mut VepPhyloMsaScratch,
    vep_scratch: &mut PvvepScratch,
    scores: &mut [f64],
) -> anyhow::Result<(bool, bool, f32)> {
    let mut used_msa = false;
    let mut used_3d = false;
    let mut max_neff = 0.0_f32;
    let full_bb_opt = resolve_vep_assay_backbone(cfg, vaults, entry, wt, wt.len(), force_msa_only);
    for ((ws, we), member_indices) in build_giant_vep_indel_windows(&entry.target_seq, mut_seqs) {
        let sliced_bb = full_bb_opt
            .as_ref()
            .and_then(|bb| slice_vep_backbone_for_window(bb, wt.len(), ws, we, MAX_VEP_SEQ_LEN));
        let Some(res) = run_window_pvvep(
            cfg,
            vaults,
            model,
            force_msa_only,
            entry,
            wt,
            (ws, we),
            sliced_bb.as_ref(),
            msa_scratch,
            vep_scratch,
        )?
        else {
            continue;
        };
        used_msa |= res.used_msa;
        used_3d |= res.used_3d;
        max_neff = max_neff.max(res.neff);
        let win_wt_str = &entry.target_seq[ws..we];
        for &orig_i in &member_indices {
            let (es, ee) = find_indel_edit_span(&entry.target_seq, &mut_seqs[orig_i]);
            if ws > es || ee > we {
                continue;
            }
            if let Some(sub) = slice_variant_to_window(&entry.target_seq, &mut_seqs[orig_i], ws, we)
                && let Some(sv) = score_single_indel_in_potts(
                    &res.potts,
                    &res.wt_aa,
                    &res.single_de,
                    win_wt_str,
                    &sub,
                )
            {
                scores[orig_i] = sv;
            }
        }
    }
    Ok((used_msa, used_3d, max_neff))
}

/// Scores an indel DMS or Clinical assay (`dms-indels` / `clinical-indels`) using `PVVEP01`.
#[expect(
    clippy::cast_precision_loss,
    reason = "Protein sequence length differences <= 16384 fit losslessly in f64"
)]
pub(super) fn score_indel_assay_vep(
    cfg: &DmsScoreConfig,
    vaults: &DmsVaultBundle,
    model: &MappedPvvepModel,
    force_msa_only: bool,
    entry: &ManifestEntry,
    in_csv: &Path,
    out_csv: &Path,
) -> anyhow::Result<AssayScoringDiag> {
    let wt = seq_str_to_residues(&entry.target_seq);
    let mut_seqs = read_indel_variant_sequences(in_csv, entry.mutated_seq_col_override.as_deref())?;
    let mut scores = vec![f64::NAN; mut_seqs.len()];
    let mut msa_scratch = VepPhyloMsaScratch::new();
    let mut vep_scratch = PvvepScratch::new();

    let (used_msa, used_3d, max_neff) = if wt.len() <= MAX_VEP_SEQ_LEN {
        let backbone_opt =
            resolve_vep_assay_backbone(cfg, vaults, entry, &wt, MAX_VEP_SEQ_LEN, force_msa_only);
        if let Some(res) = run_window_pvvep(
            cfg,
            vaults,
            model,
            force_msa_only,
            entry,
            &wt,
            (0, wt.len()),
            backbone_opt.as_ref(),
            &mut msa_scratch,
            &mut vep_scratch,
        )? {
            for (idx, seq) in mut_seqs.iter().enumerate() {
                if let Some(sv) = score_single_indel_in_potts(
                    &res.potts,
                    &res.wt_aa,
                    &res.single_de,
                    &entry.target_seq,
                    seq,
                ) {
                    scores[idx] = sv;
                }
            }
            (res.used_msa, res.used_3d, res.neff)
        } else {
            (false, false, 0.0_f32)
        }
    } else {
        score_giant_indel_windows_vep(
            cfg,
            vaults,
            model,
            force_msa_only,
            entry,
            &wt,
            &mut_seqs,
            &mut msa_scratch,
            &mut vep_scratch,
            &mut scores,
        )?
    };

    let mut fallbacks = 0usize;
    for (idx, sv) in scores.iter_mut().enumerate() {
        if !sv.is_finite() {
            *sv = -(mut_seqs[idx].len().abs_diff(wt.len()) as f64);
            fallbacks += 1;
        }
    }

    let mut out = BufWriter::with_capacity(64 * 1024, File::create(out_csv)?);
    writeln!(out, "mutated_sequence,{}", cfg.score_column)?;
    for (seq, &sv) in mut_seqs.iter().zip(scores.iter()) {
        write_score_csv_row(&mut out, seq, sv)?;
    }
    out.flush()?;

    Ok(AssayScoringDiag {
        dms_id: entry.dms_id.clone(),
        variants_written: mut_seqs.len(),
        used_msa,
        used_3d_contacts: used_3d,
        used_mpnn_or_indel_3d: used_3d,
        fallback_variants: fallbacks,
        effective_neff: max_neff,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn giant_sub_windowing_covers_in_span_jointly_and_partitions_cross_window() {
        let wt_len = 4_500usize;
        let rows = vec![
            // Row 0: single mutant near start
            ParsedSubRow {
                raw_mutant: "A10V".to_owned(),
                parsed: Some((vec![(9, 17)], -1.0)),
            },
            // Row 1: in-span multi-mutant (span 1900 < 2048) MUST be jointly assigned to 1 window
            ParsedSubRow {
                raw_mutant: "A1100V:A2950G".to_owned(),
                parsed: Some((vec![(1099, 17), (2949, 5)], -2.0)),
            },
            // Row 2: cross-window multi-mutant (span 4400 > 2048) partitioned cleanly across windows
            ParsedSubRow {
                raw_mutant: "A10V:A4410G".to_owned(),
                parsed: Some((vec![(9, 17), (4409, 5)], -2.0)),
            },
            // Row 3: unparseable row marked failed upfront
            ParsedSubRow {
                raw_mutant: "INVALID".to_owned(),
                parsed: None,
            },
        ];
        let windows = build_giant_sub_windows(wt_len, &rows);
        assert!(
            windows
                .iter()
                .all(|&(ws, we)| we > ws && we - ws <= MAX_VEP_SEQ_LEN && we <= wt_len),
            "every giant window must respect 1 <= len <= MAX_VEP_SEQ_LEN"
        );
        let (per_win, failed) = assign_rows_to_sub_windows(&windows, &rows);
        assert!(!failed[0] && !failed[1] && !failed[2] && failed[3]);

        // Row 1 (in-span multi-mutant) appears in exactly one window with both local mutations.
        let r1_hits: Vec<usize> = per_win
            .iter()
            .flat_map(|w| w.iter())
            .filter(|(idx, _)| *idx == 1)
            .map(|(_, m)| m.len())
            .collect();
        assert_eq!(r1_hits, vec![2]);

        // Row 2 (cross-window multi-mutant) is partitioned into two single-mutation window slices.
        let r2_hits: Vec<usize> = per_win
            .iter()
            .flat_map(|w| w.iter())
            .filter(|(idx, _)| *idx == 2)
            .map(|(_, m)| m.len())
            .collect();
        assert_eq!(r2_hits, vec![1, 1]);
    }

    #[test]
    fn giant_indel_windowing_strictly_contains_2000aa_edits_and_skips_oversized() {
        let alphabet = b"ACDEFGHIKLMNPQRSTVWY";
        let wt_len = 3_000usize;
        let wt: String = (0..wt_len)
            .map(|i| alphabet[(i * 7 + (i / 17) * 3 + (i / 251)) % 20] as char)
            .collect();
        // Edit 0: 2000-aa deletion inside [400..2400) -> 1920 < edit_len <= 2048 -> strictly contained
        let del_2000 = format!("{}{}", &wt[..400], &wt[2_400..]);
        // Edit 1: 2100-aa deletion inside [400..2500) -> > 2048 -> skipped for fallback
        let del_2100 = format!("{}{}", &wt[..400], &wt[2_500..]);
        let mut_seqs = vec![del_2000, del_2100];
        let windows = build_giant_vep_indel_windows(&wt, &mut_seqs);
        assert_eq!(windows.len(), 1);
        let ((ws, we), members) = &windows[0];
        assert_eq!(members.as_slice(), &[0]);
        let (es, ee) = find_indel_edit_span(&wt, &mut_seqs[0]);
        assert_eq!(ee - es, 2_000);
        assert!(*ws <= es && ee <= *we && *we - *ws <= MAX_VEP_SEQ_LEN);
    }
}
