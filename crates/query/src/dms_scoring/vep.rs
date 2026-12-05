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
    write_score_csv_row,
};
use super::vep_features::{
    OwnedAnalyticalIndel3d, OwnedPvvepPhyloMsa, OwnedPvvepStruct3d, OwnedVepAnalyticalMsa,
    ResolvedVepBackbone, VepPhyloMsaScratch, build_vep_struct_3d_and_indel_from_backbone,
    build_vep_struct_3d_from_backbone, extract_standalone_a2m_phylo_msa_for_vep_with_analytical,
    extract_vault_phylo_msa_for_vep_with_analytical, resolve_giant_vep_assay_3d,
    resolve_giant_vep_assay_3d_with_indel, resolve_vep_assay_backbone,
};
use super::{
    AssayScoringDiag, DmsScoreConfig, DmsScoringMode, DmsVaultBundle, ManifestEntry,
    VepIndelScoringMode, read_indel_variant_sequences,
};
use crate::service::MappedPvvepModel;
use pvault_core::biophysics::pvvep::{
    MAX_VEP_SEQ_LEN, PvvepModalityRegime, PvvepPottsOutput, PvvepProteinInput, PvvepScratch,
    infer_pvvep, resolve_pvvep_regime, score_indel_edit, score_multi_mutant_delta_e,
    score_single_mutant_delta_e,
};
use pvault_core::epistasis::{Indel3dBundle, score_analytical_indel_edit_bits};
use pvault_core::types::Residue;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;

/// Fixed power-of-two scale factor converting canonical analytical indel bits (`LN_2 * bits`)
/// into `PVVEP01` Potts nat units under [`VepIndelScoringMode::Hybrid`] (`INV-VEP-INDEL-HYBRID-1`).
pub const VEP_HYBRID_INDEL_ANALYTICAL_WEIGHT: f64 = 2.0;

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
    analytical_msa: Option<OwnedVepAnalyticalMsa>,
    analytical_3d: Option<OwnedAnalyticalIndel3d>,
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

#[expect(
    clippy::too_many_arguments,
    reason = "Internal single-window MSA resolver optionally hoisting Durbin profiles in one pass"
)]
fn resolve_window_msa(
    cfg: &DmsScoreConfig,
    vaults: &DmsVaultBundle,
    entry: &ManifestEntry,
    wt: &[Residue],
    window: (usize, usize),
    anchor_cid: Option<pvault_core::types::P3dChainId>,
    hoist_analytical: bool,
    msa_scratch: &mut VepPhyloMsaScratch,
) -> Option<(OwnedPvvepPhyloMsa, Option<OwnedVepAnalyticalMsa>)> {
    let (ws, we) = window;
    match cfg.mode {
        DmsScoringMode::Standalone => cfg.msa_dir.as_deref().and_then(|d| {
            let win_override = if ws == 0 && we == wt.len() {
                None
            } else {
                Some((ws, we))
            };
            extract_standalone_a2m_phylo_msa_for_vep_with_analytical(
                d,
                entry,
                wt,
                win_override,
                hoist_analytical,
                msa_scratch,
            )
        }),
        DmsScoringMode::Vault => {
            let win_wt = &wt[ws..we];
            let full_len = ws == 0 && we == wt.len();
            extract_vault_phylo_msa_for_vep_with_analytical(
                win_wt,
                full_len.then_some(entry.uniprot_id.as_deref()).flatten(),
                full_len.then_some(anchor_cid).flatten(),
                vaults,
                hoist_analytical,
                msa_scratch,
            )
        }
    }
}

/// Per-window 3D input discriminator preserving the exact normal-length (`L <= MAX_VEP_SEQ_LEN`)
/// unwindowed path while allowing giant-protein (`L > MAX_VEP_SEQ_LEN`) windows to consume
/// $O(L_{\text{win}})$ pre-projected single-fragment 3D payloads directly.
enum WindowStruct3dSource<'a> {
    NormalBackbone(Option<&'a ResolvedVepBackbone>),
    GiantPreprojected {
        struct_3d: Option<OwnedPvvepStruct3d>,
        p3d_chain_id: Option<pvault_core::types::P3dChainId>,
    },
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
    hoist_analytical: bool,
    entry: &ManifestEntry,
    wt: &[Residue],
    window: (usize, usize),
    struct_source: WindowStruct3dSource<'_>,
    msa_scratch: &mut VepPhyloMsaScratch,
    vep_scratch: &mut PvvepScratch,
) -> anyhow::Result<Option<WindowPottsResult>> {
    let (ws, we) = window;
    let win_wt = &wt[ws..we];
    let win_len = win_wt.len();
    if win_len == 0 || win_len > MAX_VEP_SEQ_LEN {
        return Ok(None);
    }

    let (struct_3d, anchor_cid, analytical_3d) = if force_msa_only {
        (None, None, None)
    } else {
        match struct_source {
            WindowStruct3dSource::NormalBackbone(bb_opt) => {
                let anchor_cid = bb_opt.and_then(|bb| bb.p3d_chain_id);
                if hoist_analytical {
                    let (s3d, a3d) = bb_opt
                        .and_then(|bb| build_vep_struct_3d_and_indel_from_backbone(win_wt, bb))
                        .map_or((None, None), |(s, a)| (Some(s), Some(a)));
                    (s3d, anchor_cid, a3d)
                } else {
                    (
                        bb_opt.and_then(|bb| build_vep_struct_3d_from_backbone(win_wt, bb)),
                        anchor_cid,
                        None,
                    )
                }
            }
            WindowStruct3dSource::GiantPreprojected {
                struct_3d,
                p3d_chain_id,
            } => (struct_3d, p3d_chain_id, None),
        }
    };
    let (phylo_msa, analytical_msa) = resolve_window_msa(
        cfg,
        vaults,
        entry,
        wt,
        window,
        anchor_cid,
        hoist_analytical,
        msa_scratch,
    )
    .map_or((None, None), |(m, a)| (Some(m), a));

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

    let used_msa = regime.uses_msa() && phylo_msa.is_some();
    let used_3d = regime.uses_3d() && struct_3d.is_some();
    Ok(Some(WindowPottsResult {
        wt_aa,
        potts,
        single_de,
        used_msa,
        used_3d,
        neff,
        analytical_msa: if used_msa { analytical_msa } else { None },
        analytical_3d: if used_3d { analytical_3d } else { None },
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

    let normal_bb_opt = if windows.is_empty() || is_giant {
        None
    } else {
        resolve_vep_assay_backbone(cfg, vaults, entry, &wt, MAX_VEP_SEQ_LEN, force_msa_only)
    };
    let giant_3d_opt = if windows.is_empty() || !is_giant {
        None
    } else {
        resolve_giant_vep_assay_3d(cfg, vaults, entry, &wt, force_msa_only)
    };

    let mut used_msa = false;
    let mut used_3d = false;
    let mut max_neff = 0.0_f32;

    for (w_idx, &(ws, we)) in windows.iter().enumerate() {
        let work = &per_win_work[w_idx];
        if work.is_empty() {
            continue;
        }
        let struct_source = if is_giant {
            let (struct_3d, p3d_chain_id) = giant_3d_opt
                .as_ref()
                .and_then(|g| g.project_window_struct_3d(ws, we))
                .map_or((None, None), |(s, cid)| (Some(s), cid));
            WindowStruct3dSource::GiantPreprojected {
                struct_3d,
                p3d_chain_id,
            }
        } else {
            WindowStruct3dSource::NormalBackbone(normal_bb_opt.as_ref())
        };
        let res_opt = run_window_pvvep(
            cfg,
            vaults,
            model,
            force_msa_only,
            false,
            entry,
            &wt,
            (ws, we),
            struct_source,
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

/// Zero-allocation window slice of `mut_seq` corresponding to `wt[win_start..win_end]`.
#[inline]
fn slice_variant_str_to_window<'a>(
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

#[expect(
    clippy::too_many_arguments,
    reason = "Zero-allocation inner indel scorer sharing precomputed Potts, analytical, and scratch buffers"
)]
fn score_single_indel_in_potts(
    potts: &PvvepPottsOutput,
    wt_aa: &[u8],
    single_de: &[[f32; 20]],
    wt_str: &str,
    wt_residues: &[Residue],
    mut_seq: &str,
    indel_mode: VepIndelScoringMode,
    analytical_msa: Option<&OwnedVepAnalyticalMsa>,
    analytical_3d: Option<&Indel3dBundle<'_>>,
    ins_buf: &mut Vec<Residue>,
) -> Option<f64> {
    if wt_str.len() != potts.seq_len || wt_residues.len() != potts.seq_len || mut_seq.is_empty() {
        return None;
    }
    let wb = wt_str.as_bytes();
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
    let del_start = prefix;
    let del_end = wb.len().saturating_sub(suffix).max(del_start);
    let del_len = del_end - del_start;
    let ins_end = mb.len().saturating_sub(suffix).max(prefix);
    let ins_len = ins_end - prefix;

    // Identity invariant: `mut_seq == wt_seq => 0.0`.
    if del_len == 0 && ins_len == 0 {
        return Some(0.0);
    }

    let score_potts_nats = score_indel_edit(potts, wt_aa, single_de, wb, mb);
    if !score_potts_nats.is_finite() {
        return None;
    }

    // Equal-length substitution (`del_len == ins_len`) bypasses analytical indel penalties completely.
    if indel_mode == VepIndelScoringMode::PurePotts || del_len == ins_len {
        return Some(score_potts_nats);
    }

    ins_buf.clear();
    for &b in &mb[prefix..ins_end] {
        ins_buf.push(Residue::from_ascii(b.to_ascii_uppercase()).unwrap_or(Residue::X));
    }
    let (msa_profiles, r_msa) = match analytical_msa {
        Some(a) => (
            Some((a.profiles.as_slice(), a.cov_start, a.cov_end)),
            a.r_msa,
        ),
        None => (None, 0.0),
    };
    let analytical_bits = score_analytical_indel_edit_bits(
        wt_residues,
        (del_start, del_end),
        ins_buf,
        msa_profiles,
        r_msa,
        analytical_3d,
    );
    let score_hybrid = score_potts_nats
        + VEP_HYBRID_INDEL_ANALYTICAL_WEIGHT * (core::f64::consts::LN_2 * analytical_bits);
    score_hybrid.is_finite().then_some(score_hybrid)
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
    indel_mode: VepIndelScoringMode,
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
    let is_hybrid = indel_mode == VepIndelScoringMode::Hybrid;
    let giant_3d_opt =
        resolve_giant_vep_assay_3d_with_indel(cfg, vaults, entry, wt, force_msa_only, is_hybrid);
    let mut ins_buf: Vec<Residue> = Vec::with_capacity(32);

    for ((ws, we), member_indices) in build_giant_vep_indel_windows(&entry.target_seq, mut_seqs) {
        let (struct_3d, p3d_chain_id, giant_indel_opt) = giant_3d_opt
            .as_ref()
            .and_then(|g| g.project_window_struct_3d_and_indel(ws, we))
            .map_or((None, None, None), |p| {
                (Some(p.struct_3d), p.p3d_chain_id, p.indel_3d)
            });
        let Some(res) = run_window_pvvep(
            cfg,
            vaults,
            model,
            force_msa_only,
            is_hybrid,
            entry,
            wt,
            (ws, we),
            WindowStruct3dSource::GiantPreprojected {
                struct_3d,
                p3d_chain_id,
            },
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
        let win_wt_res = &wt[ws..we];
        let giant_bundle = if res.used_3d {
            giant_indel_opt.as_ref().map(|(sites, w2a)| Indel3dBundle {
                sites,
                wt_to_atom: w2a,
            })
        } else {
            None
        };
        for &orig_i in &member_indices {
            let (es, ee) = find_indel_edit_span(&entry.target_seq, &mut_seqs[orig_i]);
            if ws > es || ee > we {
                continue;
            }
            if let Some(sub) =
                slice_variant_str_to_window(&entry.target_seq, &mut_seqs[orig_i], ws, we)
                && let Some(sv) = score_single_indel_in_potts(
                    &res.potts,
                    &res.wt_aa,
                    &res.single_de,
                    win_wt_str,
                    win_wt_res,
                    sub,
                    indel_mode,
                    res.analytical_msa.as_ref(),
                    giant_bundle.as_ref(),
                    &mut ins_buf,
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
    clippy::too_many_arguments,
    reason = "Protein sequence length differences <= 16384 fit losslessly in f64; internal assay driver"
)]
pub(super) fn score_indel_assay_vep(
    cfg: &DmsScoreConfig,
    vaults: &DmsVaultBundle,
    model: &MappedPvvepModel,
    force_msa_only: bool,
    indel_mode: VepIndelScoringMode,
    entry: &ManifestEntry,
    in_csv: &Path,
    out_csv: &Path,
) -> anyhow::Result<AssayScoringDiag> {
    let wt = seq_str_to_residues(&entry.target_seq);
    let mut_seqs = read_indel_variant_sequences(in_csv, entry.mutated_seq_col_override.as_deref())?;
    let mut scores = vec![f64::NAN; mut_seqs.len()];
    let mut msa_scratch = VepPhyloMsaScratch::new();
    let mut vep_scratch = PvvepScratch::new();
    let is_hybrid = indel_mode == VepIndelScoringMode::Hybrid;

    let (used_msa, used_3d, max_neff) = if wt.len() <= MAX_VEP_SEQ_LEN {
        let backbone_opt =
            resolve_vep_assay_backbone(cfg, vaults, entry, &wt, MAX_VEP_SEQ_LEN, force_msa_only);
        if let Some(res) = run_window_pvvep(
            cfg,
            vaults,
            model,
            force_msa_only,
            is_hybrid,
            entry,
            &wt,
            (0, wt.len()),
            WindowStruct3dSource::NormalBackbone(backbone_opt.as_ref()),
            &mut msa_scratch,
            &mut vep_scratch,
        )? {
            let bundle_opt = res
                .analytical_3d
                .as_ref()
                .map(OwnedAnalyticalIndel3d::as_bundle);
            let mut ins_buf: Vec<Residue> = Vec::with_capacity(32);
            for (idx, seq) in mut_seqs.iter().enumerate() {
                if let Some(sv) = score_single_indel_in_potts(
                    &res.potts,
                    &res.wt_aa,
                    &res.single_de,
                    &entry.target_seq,
                    &wt,
                    seq,
                    indel_mode,
                    res.analytical_msa.as_ref(),
                    bundle_opt.as_ref(),
                    &mut ins_buf,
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
            indel_mode,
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

    fn make_synthetic_potts(seq_len: usize) -> PvvepPottsOutput {
        use pvault_core::biophysics::pvvep::DualGraphTensors;
        let k = 2usize;
        let mut h_i = vec![[0.0_f32; 20]; seq_len];
        for (i, row) in h_i.iter_mut().enumerate() {
            row[i % 20] = 1.5;
        }
        PvvepPottsOutput {
            seq_len,
            k_neighbors: k,
            regime: PvvepModalityRegime::Dual3dMsa,
            h_i,
            j_ij: vec![0.0_f32; seq_len * k * 400],
            indel_logits: vec![[-0.5_f32, -1.0_f32]; seq_len],
            graph: DualGraphTensors {
                seq_len,
                k_neighbors: k,
                nbr_idx: vec![0u32; seq_len * k],
                edge_mask: vec![false; seq_len * k],
                has_3d_edge: vec![false; seq_len * k],
                rev_edge_slot: vec![-1i16; seq_len * k],
                apc_mi_val: vec![0.0_f32; seq_len * k],
            },
        }
    }

    fn make_test_partial_msa_and_sites(
        seq_len: usize,
    ) -> (
        OwnedVepAnalyticalMsa,
        Vec<pvault_core::epistasis::Indel3dAtomSite>,
        Vec<Option<usize>>,
    ) {
        use pvault_core::epistasis::{
            ColumnIndelProfile, Indel3dAtomSite, IndelSsClass, OptionalUnitQ8,
            SiteFusionReliability, SiteMembraneContext, SiteStructuralConfidence,
        };
        let prof = ColumnIndelProfile {
            match_occupancy: 0.95,
            del_open_bits: -4.0,
            del_extend_bits: -0.6,
            del_close_bits: -1.2,
            junction_co_occ: 0.95,
            match_info_bits: 1.8,
            ins_open_bits: -5.0,
            ins_extend_bits: -1.0,
            ins_close_bits: -1.0,
        };
        let partial_msa = OwnedVepAnalyticalMsa {
            profiles: vec![prof; 6],
            cov_start: 6,
            cov_end: 12,
            r_msa: 0.65,
        };
        let sites: Vec<Indel3dAtomSite> = (0..seq_len)
            .map(|i| Indel3dAtomSite {
                ca_xyz: [(i as f32) * 3.8, 0.0, 0.0],
                chain_seg_id: 0,
                reliability: SiteFusionReliability {
                    hse_up: 18,
                    confidence: SiteStructuralConfidence::ExperimentalOrdered,
                    membrane: SiteMembraneContext::SOLUBLE,
                    circular_variance: OptionalUnitQ8::NONE,
                    patch_conservation: OptionalUnitQ8::NONE,
                },
                ss_class: IndelSsClass::HelixInterior,
                mpnn_info_unit: OptionalUnitQ8::NONE,
            })
            .collect();
        let wt_to_atom: Vec<Option<usize>> = (0..seq_len).map(Some).collect();
        (partial_msa, sites, wt_to_atom)
    }

    #[test]
    fn hybrid_indel_identity_sub_bypass_and_partial_span() {
        let wt_str = "ACDEFGHIKLMNPQRS";
        let wt = seq_str_to_residues(wt_str);
        let potts = make_synthetic_potts(wt.len());
        let wt_aa = residues_to_aa_u8(&wt);
        let single_de = score_single_mutant_delta_e(&potts, &wt_aa);
        let (partial_msa, sites, wt_to_atom) = make_test_partial_msa_and_sites(wt.len());
        let bundle = Indel3dBundle {
            sites: &sites,
            wt_to_atom: &wt_to_atom,
        };
        let mut ins_buf = Vec::new();
        let eval = |seq: &str, mode, msa, b3d, buf: &mut Vec<Residue>| {
            score_single_indel_in_potts(
                &potts, &wt_aa, &single_de, wt_str, &wt, seq, mode, msa, b3d, buf,
            )
            .expect("finite score")
        };

        assert_eq!(
            eval(
                wt_str,
                VepIndelScoringMode::Hybrid,
                Some(&partial_msa),
                Some(&bundle),
                &mut ins_buf
            ),
            0.0
        );
        let sub_seq = format!("{}VV{}", &wt_str[..8], &wt_str[10..]);
        let s_sub_pure = eval(
            &sub_seq,
            VepIndelScoringMode::PurePotts,
            Some(&partial_msa),
            Some(&bundle),
            &mut ins_buf,
        );
        let s_sub_hyb = eval(
            &sub_seq,
            VepIndelScoringMode::Hybrid,
            Some(&partial_msa),
            Some(&bundle),
            &mut ins_buf,
        );
        assert_eq!(s_sub_pure.to_bits(), s_sub_hyb.to_bits());

        let del_flank = format!("{}{}", &wt_str[..2], &wt_str[3..]);
        let s_flank_partial = eval(
            &del_flank,
            VepIndelScoringMode::Hybrid,
            Some(&partial_msa),
            Some(&bundle),
            &mut ins_buf,
        );
        let s_flank_3d_only = eval(
            &del_flank,
            VepIndelScoringMode::Hybrid,
            None,
            Some(&bundle),
            &mut ins_buf,
        );
        let s_flank_pure = eval(
            &del_flank,
            VepIndelScoringMode::PurePotts,
            None,
            None,
            &mut ins_buf,
        );
        assert_eq!(s_flank_partial.to_bits(), s_flank_3d_only.to_bits());
        assert!(s_flank_partial < s_flank_pure);
    }

    #[test]
    fn hybrid_indel_giant_window_projection_preserves_full_chain_dssp() {
        use super::super::backbone::ResolvedBackbone;
        use super::super::vep_features::{
            ResolvedGiantVep3d, build_resolved_vep_fragment_with_indel_3d,
        };
        use pvault_3d::nerf::synthesize_ideal_backbone;
        use pvault_core::epistasis::IndelSsClass;

        let giant_len = MAX_VEP_SEQ_LEN + 152;
        let giant_wt_str: String = (0..giant_len).map(|_| 'A').collect();
        let giant_wt = seq_str_to_residues(&giant_wt_str);
        let angles = vec![
            (
                -57.0_f32.to_radians(),
                -47.0_f32.to_radians(),
                core::f32::consts::PI,
            );
            giant_len
        ];
        let atoms0 = synthesize_ideal_backbone(&giant_wt, &angles);
        let resolved_giant_bb = ResolvedVepBackbone {
            backbone: ResolvedBackbone {
                residues: giant_wt.clone(),
                atoms0,
                gap_runs: Vec::new(),
                is_experimental: true,
                quality_q: vec![20u8; giant_len],
                oligomer_interface_mask: None,
                oligomer_partner_context: None,
            },
            p3d_chain_id: None,
            states_3di: None,
            resolution_hundredths: 200,
        };
        let frag = build_resolved_vep_fragment_with_indel_3d(&giant_wt, &resolved_giant_bb, true)
            .expect("giant fragment with indel_3d");
        let full_sites = frag
            .indel_3d_sites
            .as_ref()
            .expect("precomputed full-fragment indel_3d_sites");
        assert_eq!(full_sites[152].ss_class, IndelSsClass::HelixInterior);

        let giant_3d = ResolvedGiantVep3d {
            fragments: vec![frag],
        };
        let ws = 152usize;
        let we = giant_len;
        let proj = giant_3d
            .project_window_struct_3d_and_indel(ws, we)
            .expect("giant window projection");
        let (proj_sites, proj_w2a) = proj.indel_3d.expect("projected giant indel bundle");
        assert_eq!(proj_w2a.len(), we - ws);
        assert_eq!(proj_w2a[0], Some(ws));
        assert_eq!(
            proj_sites[proj_w2a[0].expect("mapped")].ss_class,
            IndelSsClass::HelixInterior
        );

        let win_wt_str = &giant_wt_str[ws..we];
        let win_wt = &giant_wt[ws..we];
        let win_potts = make_synthetic_potts(win_wt.len());
        let win_wt_aa = residues_to_aa_u8(win_wt);
        let win_single_de = score_single_mutant_delta_e(&win_potts, &win_wt_aa);
        let win_bundle = Indel3dBundle {
            sites: proj_sites,
            wt_to_atom: &proj_w2a,
        };
        let mut ins_buf = Vec::new();
        let del_win = format!("{}{}", &win_wt_str[..500], &win_wt_str[503..]);
        let g_pure = score_single_indel_in_potts(
            &win_potts,
            &win_wt_aa,
            &win_single_de,
            win_wt_str,
            win_wt,
            &del_win,
            VepIndelScoringMode::PurePotts,
            None,
            None,
            &mut ins_buf,
        )
        .expect("giant pure");
        let g_hyb = score_single_indel_in_potts(
            &win_potts,
            &win_wt_aa,
            &win_single_de,
            win_wt_str,
            win_wt,
            &del_win,
            VepIndelScoringMode::Hybrid,
            None,
            Some(&win_bundle),
            &mut ins_buf,
        )
        .expect("giant hybrid");
        assert!(
            g_hyb < g_pure - 1.0,
            "giant windowed hybrid deletion in helix interior must add negative 3D penalty: g_hyb={g_hyb}, g_pure={g_pure}"
        );
    }
}
