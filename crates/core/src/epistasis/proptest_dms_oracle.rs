//! Suite 1 (Tier 1): Windowed DMS vs. Batch Differential Oracle (`INV-PROPTEST-AUDIT-6SUITES-3`).
//!
//! Exercises `HoistedClusterEpistasisTable::scan_windowed_dms_with_options` and
//! `scan_windowed_dms_mpnn_3d_only_with_extra_locks` across randomized `(N/C overhang × core
//! point mutations × partial MPNN atom holes × extra cofactor locks × random span)` configurations:
//! 1. Exact column partition (`mutable + locked == window_cols`, `window_cols + unaligned == span.len()`).
//! 2. Disjoint, strictly sorted 1-based `locked_positions` & `unaligned_positions` within `span`.
//! 3. `top_double_mutants` enforces `<= 3` entries per `(pos_i, pos_j)` pair.
//! 4. Differential oracle: every sampled single mutant in `top_single_mutants` agrees within
//!    `<= 1e-4` across ALL 4 axes (`composite_score`, `msa_delta_e`, `delta_e_epistatic`,
//!    `mpnn_3d_delta_e`) with `evaluate_construct_batch_with_options` /
//!    `evaluate_mpnn_3d_only_batch_with_3d_options`, and `delta_mass_da` matches
//!    `monoisotopic_mass_delta_da` exactly.

use super::mpnn_ensemble::{
    BatchMpnnContext, EpistasisSiteSafetyContext, Mpnn3dOnlyOptions, MpnnEnsembleScale,
    MsaFusionContext, evaluate_mpnn_3d_only_batch_with_3d_options,
    scan_windowed_dms_mpnn_3d_only_with_extra_locks,
};
use super::{
    ApcMiInitMode, BatchEvalOptions, BatchParentPolicy, ColumnEpistasisCoupling,
    ColumnEpistasisReport, EpistasisColIndex, EpistasisCoordinateFrame,
    HoistedClusterEpistasisTable, HoistedEpistasisBuildInput, NON_GAP_BITMASK_SLOT,
    SampledRowBitmask, extract_construct_residues_clean,
};
use crate::biophysics::monoisotopic_mass_delta_da;
use crate::types::{CentroidCol0, ClusterId, Residue};
use proptest::prelude::*;
use std::collections::BTreeMap;
use std::sync::OnceLock;

const DMS_CENTROID_STR: &str = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGD";
const OVERHANG_N_POOL: &str = "GSSHMQ";
const OVERHANG_C_POOL: &str = "LEHHHH";

static DMS_ORACLE_TABLE: OnceLock<HoistedClusterEpistasisTable> = OnceLock::new();

fn dms_oracle_table() -> &'static HoistedClusterEpistasisTable {
    DMS_ORACLE_TABLE.get_or_init(|| {
        let centroid = extract_construct_residues_clean(DMS_CENTROID_STR);
        let c_len = centroid.len();
        let mut masks = vec![[SampledRowBitmask::default(); 21]; c_len];
        // Populate 64 synthetic MSA rows with deterministic coupled diversity on pairs
        // (4, 12), (8, 18), (15, 25), (20, 30) and ultra-conservation on columns 2 and 22.
        for r in 0..64 {
            for (c, &wt) in centroid.iter().enumerate() {
                let aa = if c == 2 || c == 22 {
                    wt
                } else if (c == 4 || c == 12) && r >= 32 {
                    Residue::ALL[(wt.as_usize() + 1) % 20]
                } else if (c == 8 || c == 18) && (r % 2 == 0) {
                    Residue::ALL[(wt.as_usize() + 2) % 20]
                } else if (c == 15 || c == 25) && (r % 3 == 0) {
                    Residue::ALL[(wt.as_usize() + 3) % 20]
                } else if r % 5 == (c % 5) {
                    Residue::ALL[(wt.as_usize() + 4) % 20]
                } else {
                    wt
                };
                masks[c][aa.as_usize()].set(r);
                masks[c][NON_GAP_BITMASK_SLOT].set(r);
            }
        }
        let mut dms = vec![[0.0_f32; 20]; c_len];
        for (c, &wt) in centroid.iter().enumerate() {
            for (a, slot) in dms[c].iter_mut().enumerate() {
                if a == wt.as_usize() {
                    *slot = 0.0;
                } else {
                    let val = -0.15 * (((c * 7 + a * 3) % 19 + 1) as f32);
                    *slot = val;
                }
            }
        }
        let mut ultraconserved = vec![false; c_len];
        ultraconserved[2] = true;
        ultraconserved[22] = true;

        let report = ColumnEpistasisReport {
            cluster_id: ClusterId::new(77).expect("nonzero"),
            evaluated_seqs: 64,
            active_columns: 8,
            coordinate_frame: EpistasisCoordinateFrame::Centroid,
            top_couplings: vec![
                ColumnEpistasisCoupling {
                    col_i: EpistasisColIndex::from_centroid_col0(CentroidCol0::new(4).expect("c")),
                    col_j: EpistasisColIndex::from_centroid_col0(CentroidCol0::new(12).expect("c")),
                    raw_mi_bits: 0.95,
                    mi_apc_bits: 0.72,
                    potts_frob_apc: None,
                    distance_angstroms: Some(6.2),
                },
                ColumnEpistasisCoupling {
                    col_i: EpistasisColIndex::from_centroid_col0(CentroidCol0::new(8).expect("c")),
                    col_j: EpistasisColIndex::from_centroid_col0(CentroidCol0::new(18).expect("c")),
                    raw_mi_bits: 0.88,
                    mi_apc_bits: 0.65,
                    potts_frob_apc: None,
                    distance_angstroms: Some(7.4),
                },
                ColumnEpistasisCoupling {
                    col_i: EpistasisColIndex::from_centroid_col0(CentroidCol0::new(15).expect("c")),
                    col_j: EpistasisColIndex::from_centroid_col0(CentroidCol0::new(25).expect("c")),
                    raw_mi_bits: 0.75,
                    mi_apc_bits: 0.51,
                    potts_frob_apc: None,
                    distance_angstroms: Some(8.1),
                },
            ],
        };
        HoistedClusterEpistasisTable::from_input(HoistedEpistasisBuildInput {
            centroid_residues: centroid.clone(),
            sampled_rows: 64,
            effective_neff: 36.0,
            col_residue_masks: masks,
            dms_delta_e: dms,
            ultraconserved_flags: ultraconserved,
            dominant_residues: centroid,
            epistasis_report: report,
            apc_init: ApcMiInitMode::ComputeIfDeep,
        })
    })
}

fn synthetic_mpnn_ddg(ref_seq: &[Residue]) -> Vec<[f32; 20]> {
    ref_seq
        .iter()
        .enumerate()
        .map(|(i, &wt)| {
            let mut row = [0.0_f32; 20];
            for (a, slot) in row.iter_mut().enumerate() {
                let v = -2.2 + 0.18 * (((i * 5 + a * 11) % 23) as f32);
                *slot = v;
            }
            // Mirror ProteinMPNN `score_single_mutants_tied_ddg` (`Q_overlaid`-conditioned)
            // exact zero-point invariant: `ddg_log_odds[atom][wt] == 0.0`.
            let wt_val = row[wt.as_usize()];
            for slot in &mut row {
                *slot -= wt_val;
            }
            row[wt.as_usize()] = 0.0;
            row
        })
        .collect()
}

fn assert_opt_f32_close(
    a: Option<f32>,
    b: Option<f32>,
    tol: f32,
    label: &str,
) -> Result<(), TestCaseError> {
    match (a, b) {
        (None, None) => Ok(()),
        (Some(x), Some(y)) => {
            prop_assert!(
                x.is_finite() && y.is_finite() && (x - y).abs() <= tol,
                "{label}: DMS={x:?} vs Batch={y:?} (diff={}, tol={tol})",
                (x - y).abs()
            );
            Ok(())
        }
        _ => {
            prop_assert!(
                false,
                "{label}: Some/None mismatch DMS={a:?} vs Batch={b:?}"
            );
            Ok(())
        }
    }
}

fn assert_dms_accounting_invariants(
    report: &super::WindowedDmsReport,
    base: &[Residue],
    span_start: u16,
    span_end: u16,
) -> Result<(), TestCaseError> {
    let span_len = usize::from(span_end - span_start + 1);
    prop_assert_eq!(
        report.mutable_columns_count + report.locked_columns_count,
        report.window_cols,
        "mutable + locked must equal window_cols"
    );
    prop_assert_eq!(
        usize::from(report.window_cols) + report.unaligned_positions.len(),
        span_len,
        "window_cols + unaligned must equal span_len"
    );
    // Strictly sorted, in-bounds, disjoint locked & unaligned positions
    for w in report.locked_positions.windows(2) {
        prop_assert!(w[0] < w[1], "locked_positions must be strictly sorted");
    }
    for w in report.unaligned_positions.windows(2) {
        prop_assert!(w[0] < w[1], "unaligned_positions must be strictly sorted");
    }
    for &p in &report.locked_positions {
        prop_assert!(
            (span_start..=span_end).contains(&p),
            "locked pos {p} out of span {span_start}..={span_end}"
        );
        prop_assert!(
            !report.unaligned_positions.contains(&p),
            "locked pos {p} overlaps unaligned_positions"
        );
    }
    for &p in &report.unaligned_positions {
        prop_assert!(
            (span_start..=span_end).contains(&p),
            "unaligned pos {p} out of span {span_start}..={span_end}"
        );
    }
    // Single mutant invariants: strictly stabilizing (> 0.0), finite, <= 3 per site, valid coords
    let mut single_site_counts: BTreeMap<u16, usize> = BTreeMap::new();
    for entry in &report.top_single_mutants {
        prop_assert!(
            entry.composite_score.is_finite() && entry.composite_score > 0.0,
            "top_single_mutants entry {} has non-stabilizing score {}",
            entry.mutation_code,
            entry.composite_score
        );
        let pos1 = entry.construct_pos.expect("construct_pos present").get();
        let site_cnt = single_site_counts.entry(pos1).or_insert(0);
        *site_cnt += 1;
        prop_assert!(
            *site_cnt <= 3,
            "site {pos1} exceeded <= 3 top_single_mutants cap (count={site_cnt})"
        );
        prop_assert!(
            (span_start..=span_end).contains(&pos1),
            "single mutant pos {pos1} outside {span_start}..={span_end}"
        );
        prop_assert!(
            !report.locked_positions.contains(&pos1),
            "locked pos {pos1} leaked into top_single_mutants"
        );
        prop_assert!(
            !report.unaligned_positions.contains(&pos1),
            "unaligned pos {pos1} leaked into top_single_mutants"
        );
        let expected_wt = base[usize::from(pos1) - 1].to_char();
        prop_assert_eq!(entry.wt_aa, expected_wt);
        prop_assert_ne!(entry.mut_aa, expected_wt);
        prop_assert_eq!(
            entry.mutation_code.as_str(),
            format!("{expected_wt}{pos1}{}", entry.mut_aa)
        );
    }
    // Double mutant <= 3 per pair cap
    let mut pair_counts: BTreeMap<(Option<u16>, Option<u16>), usize> = BTreeMap::new();
    for dm in &report.top_double_mutants {
        let key = (
            dm.construct_pos_i.map(crate::types::ConstructPos1::get),
            dm.construct_pos_j.map(crate::types::ConstructPos1::get),
        );
        let cnt = pair_counts.entry(key).or_insert(0);
        *cnt += 1;
        prop_assert!(
            *cnt <= 3,
            "pair {key:?} exceeded <= 3 top_double_mutants cap (count={cnt})"
        );
    }
    Ok(())
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn prop_windowed_dms_msa_plus_mpnn_matches_batch_oracle(
        n_over in 0usize..=5,
        c_over in 0usize..=5,
        core_mut_a in 0usize..42,
        core_mut_b in 0usize..42,
        use_mpnn in any::<bool>(),
        hole_mask in any::<u64>(),
        lock_mask in any::<u64>(),
        span_lo_frac in 0usize..=40,
        span_width in 1usize..=14,
    ) {
        let table = dms_oracle_table();
        let centroid = &table.centroid_residues;
        let mut core = centroid.clone();
        // Inject up to 2 core substitutions (keep high identity to centroid so Gotoh anchors cleanly)
        for idx in [core_mut_a % core.len(), core_mut_b % core.len()] {
            if idx != 2 && idx != 22 {
                core[idx] = Residue::ALL[(core[idx].as_usize() + 5) % 20];
            }
        }
        let mut base: Vec<Residue> = OVERHANG_N_POOL.as_bytes()[..n_over]
            .iter()
            .filter_map(|&b| Residue::from_ascii(b))
            .collect();
        base.extend_from_slice(&core);
        base.extend(
            OVERHANG_C_POOL.as_bytes()[..c_over]
                .iter()
                .filter_map(|&b| Residue::from_ascii(b)),
        );
        let base_len = base.len();
        let span_start_0 = span_lo_frac % base_len;
        let span_end_0 = (span_start_0 + span_width - 1).min(base_len - 1);
        let span_start = u16::try_from(span_start_0 + 1).expect("u16");
        let span_end = u16::try_from(span_end_0 + 1).expect("u16");

        let extra_locks: Vec<bool> = (0..base_len)
            .map(|i| ((lock_mask >> (i % 64)) & 1) == 1 && (i % 4 == 0))
            .collect();

        // Build partial ref_to_mpnn_atom (overhangs + core) and col_to_mpnn_atom with holes
        let ref_to_atom: Vec<Option<usize>> = (0..base_len)
            .map(|r| (((hole_mask >> (r % 64)) & 1) == 0).then_some(r))
            .collect();
        let col_to_atom: Vec<Option<usize>> = (0..centroid.len())
            .map(|c| ref_to_atom[n_over + c])
            .collect();
        let ddg = synthetic_mpnn_ddg(&base);
        let scale = MpnnEnsembleScale {
            sigma_msa: 1.4,
            sigma_mpnn: 1.1,
            alpha: 1.0,
            shared_pairs: 240,
            mapped_positions: col_to_atom.iter().filter(|x| x.is_some()).count(),
            total_aligned_positions: centroid.len(),
            msa_context: MsaFusionContext::new_sanitized(36.0, 0.95),
            gemme_w_epi: 0.0,
        };
        let mpnn_ctx = use_mpnn.then_some(BatchMpnnContext {
            scale,
            col_to_mpnn_atom: &col_to_atom,
            ref_to_mpnn_atom: Some(&ref_to_atom),
            ddg_log_odds: &ddg,
            atom_reliability: None,
            model_label: Some("ProteinMPNN"),
            site_safety: EpistasisSiteSafetyContext::default(),
        });

        let report = table
            .scan_windowed_dms_with_options(
                Some(&base),
                span_start,
                span_end,
                1216,
                Some(&extra_locks),
                mpnn_ctx,
            )
            .expect("scan_windowed_dms_with_options");
        assert_dms_accounting_invariants(&report, &base, span_start, span_end)?;

        // Differential oracle: sample up to 12 single mutants and score via Batch evaluator!
        let sample_n = report.top_single_mutants.len().min(12);
        if sample_n > 0 {
            let mut batch_fasta = Vec::with_capacity(sample_n);
            let mut expected_deltas = Vec::with_capacity(sample_n);
            for entry in report.top_single_mutants.iter().take(sample_n) {
                let pos0 = usize::from(entry.construct_pos.expect("pos").get()) - 1;
                let mut cand = base.clone();
                cand[pos0] = Residue::from_ascii(entry.mut_aa as u8).expect("canonical aa");
                expected_deltas.push(monoisotopic_mass_delta_da(&cand, &base));
                let seq_str: String = cand.iter().map(|r| r.to_char()).collect();
                batch_fasta.push(format!(">{}\n{seq_str}", entry.mutation_code));
            }
            let batch_res = table
                .evaluate_construct_batch_with_options(
                    &batch_fasta,
                    BatchEvalOptions {
                        parent_policy: BatchParentPolicy::ForcedVariantParent(&base),
                        mpnn_context: mpnn_ctx,
                        expressed_parent_residues: Some(&base),
                        ..BatchEvalOptions::default()
                    },
                )
                .expect("batch oracle");
            for (idx, dms_entry) in report.top_single_mutants.iter().take(sample_n).enumerate() {
                let batch_row = batch_res
                    .entries
                    .iter()
                    .find(|e| usize::from(e.construct_idx) == idx)
                    .expect("batch entry");
                assert_opt_f32_close(
                    Some(dms_entry.composite_score),
                    batch_row.composite_score,
                    1e-4,
                    "composite_score",
                )?;
                assert_opt_f32_close(dms_entry.msa_delta_e, batch_row.msa_delta_e, 1e-4, "msa_delta_e")?;
                assert_opt_f32_close(
                    dms_entry.delta_e_epistatic,
                    batch_row.delta_e_epistatic,
                    1e-4,
                    "delta_e_epistatic",
                )?;
                assert_opt_f32_close(
                    dms_entry.mpnn_3d_delta_e,
                    batch_row.mpnn_3d_delta_e,
                    1e-4,
                    "mpnn_3d_delta_e",
                )?;
                match (expected_deltas[idx], batch_row.delta_mass_da) {
                    (Some(exp), Some(got)) => prop_assert!(
                        (exp - got).abs() <= 1e-4,
                        "delta_mass_da mismatch: exp={exp} got={got}"
                    ),
                    _ => prop_assert!(false, "expected finite delta_mass_da on unambiguous mutant"),
                }
            }
        }
    }

    #[test]
    fn prop_windowed_dms_mpnn_3d_only_matches_batch_oracle(
        seq_len in 20usize..=44,
        seq_seed in any::<u64>(),
        hole_mask in any::<u64>(),
        lock_mask in any::<u64>(),
        span_lo_raw in 0usize..=43,
        span_width in 1usize..=12,
    ) {
        let mut s = seq_seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let base: Vec<Residue> = (0..seq_len)
            .map(|_| {
                s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                Residue::ALL[((s >> 32) as usize) % 20]
            })
            .collect();
        let base_to_atom: Vec<Option<usize>> = (0..seq_len)
            .map(|i| (((hole_mask >> (i % 64)) & 1) == 0).then_some(i))
            .collect();
        // Ensure at least 12 mapped positions so batch 3D identity/coverage anchors cleanly
        let mapped_cnt = base_to_atom.iter().filter(|x| x.is_some()).count();
        prop_assume!(mapped_cnt >= 12);
        let base_strip =
            crate::epistasis::strip_non_homologous_terminal_cassette_detailed(&base, &base);
        prop_assume!(!base_strip.stripped_n_cassette && !base_strip.stripped_c_cassette);

        let extra_locks: Vec<bool> = (0..seq_len)
            .map(|i| ((lock_mask >> (i % 64)) & 1) == 1 && (i % 3 == 0))
            .collect();
        let ddg = synthetic_mpnn_ddg(&base);
        let span_start_0 = span_lo_raw % seq_len;
        let span_end_0 = (span_start_0 + span_width - 1).min(seq_len - 1);
        let span_start = u16::try_from(span_start_0 + 1).expect("u16");
        let span_end = u16::try_from(span_end_0 + 1).expect("u16");

        let report = scan_windowed_dms_mpnn_3d_only_with_extra_locks(
            &base,
            &base_to_atom,
            &ddg,
            span_start,
            span_end,
            1216,
            Some(&extra_locks),
        )
        .expect("mpnn3d dms");
        assert_dms_accounting_invariants(&report, &base, span_start, span_end)?;

        let sample_n = report.top_single_mutants.len().min(10);
        if sample_n > 0 {
            let mut batch_fasta = Vec::with_capacity(sample_n);
            for entry in report.top_single_mutants.iter().take(sample_n) {
                let pos0 = usize::from(entry.construct_pos.expect("pos").get()) - 1;
                let mut cand = base.clone();
                cand[pos0] = Residue::from_ascii(entry.mut_aa as u8).expect("canonical aa");
                let seq_str: String = cand.iter().map(|r| r.to_char()).collect();
                batch_fasta.push(format!(">{}\n{seq_str}", entry.mutation_code));
            }
            let batch_res = evaluate_mpnn_3d_only_batch_with_3d_options(
                &base,
                &base_to_atom,
                &ddg,
                &batch_fasta,
                Mpnn3dOnlyOptions {
                    expressed_parent_residues: Some(&base),
                    ..Mpnn3dOnlyOptions::default()
                },
            )
            .expect("mpnn3d batch oracle");
            for (idx, dms_entry) in report.top_single_mutants.iter().take(sample_n).enumerate() {
                let batch_row = batch_res
                    .entries
                    .iter()
                    .find(|e| usize::from(e.construct_idx) == idx)
                    .expect("batch entry");
                assert_opt_f32_close(
                    Some(dms_entry.composite_score),
                    batch_row.composite_score,
                    1e-4,
                    "mpnn3d composite_score",
                )?;
                assert_opt_f32_close(
                    dms_entry.mpnn_3d_delta_e,
                    batch_row.mpnn_3d_delta_e,
                    1e-4,
                    "mpnn3d mpnn_3d_delta_e",
                )?;
                prop_assert!(dms_entry.msa_delta_e.is_none());
                prop_assert!(batch_row.msa_delta_e.is_none());
            }
        }
    }
}

struct OverhangMpnnFixture {
    base: Vec<Residue>,
    ref_to_atom: Vec<Option<usize>>,
    col_to_atom: Vec<Option<usize>>,
    ddg: Vec<[f32; 20]>,
    scale: MpnnEnsembleScale,
    aligned_cand: Residue,
}

fn make_overhang_mpnn_fixture() -> OverhangMpnnFixture {
    let table = dms_oracle_table();
    let core = table.centroid_residues.clone();
    let mut base = vec![Residue::G, Residue::S, Residue::H];
    base.extend_from_slice(&core);
    let aligned_cand = core[0];
    base[3] = if core[0] == Residue::W {
        Residue::A
    } else {
        Residue::W
    };
    let ref_to_atom: Vec<Option<usize>> = (0..base.len()).map(Some).collect();
    let col_to_atom: Vec<Option<usize>> = (0..core.len()).map(|c| Some(c + 3)).collect();
    let mut ddg = vec![[-3.40_f32; 20]; base.len()];
    ddg[3][aligned_cand.as_usize()] = 1.75;
    ddg[0][Residue::W.as_usize()] = 1.75;
    let scale = MpnnEnsembleScale {
        sigma_msa: 1.4,
        sigma_mpnn: 1.1,
        alpha: 1.0,
        shared_pairs: 240,
        mapped_positions: core.len(),
        total_aligned_positions: core.len(),
        msa_context: MsaFusionContext::new_sanitized(36.0, 0.95),
        gemme_w_epi: 0.0,
    };
    OverhangMpnnFixture {
        base,
        ref_to_atom,
        col_to_atom,
        ddg,
        scale,
        aligned_cand,
    }
}

#[test]
fn regression_windowed_dms_and_batch_subtract_nonzero_ref_mpnn_baseline() {
    let table = dms_oracle_table();
    let OverhangMpnnFixture {
        base,
        ref_to_atom,
        col_to_atom,
        ddg,
        scale,
        aligned_cand,
    } = make_overhang_mpnn_fixture();
    let mpnn_ctx = BatchMpnnContext {
        scale,
        col_to_mpnn_atom: &col_to_atom,
        ref_to_mpnn_atom: Some(&ref_to_atom),
        ddg_log_odds: &ddg,
        atom_reliability: None,
        model_label: Some("ProteinMPNN"),
        site_safety: EpistasisSiteSafetyContext::default(),
    };
    let dms_msa_mpnn = table
        .scan_windowed_dms_with_options(Some(&base), 1, 4, 128, None, Some(mpnn_ctx))
        .expect("msa+mpnn dms");

    let mut cand_aligned = base.clone();
    cand_aligned[3] = aligned_cand;
    let mut cand_overhang = base.clone();
    cand_overhang[0] = Residue::W;
    let to_str = |s: &[Residue]| s.iter().map(|r| r.to_char()).collect::<String>();
    let batch_fasta = vec![
        format!(">ALIGNED\n{}", to_str(&cand_aligned)),
        format!(">OVERHANG\n{}", to_str(&cand_overhang)),
    ];
    let batch_res = table
        .evaluate_construct_batch_with_options(
            &batch_fasta,
            BatchEvalOptions {
                parent_policy: BatchParentPolicy::ForcedVariantParent(&base),
                mpnn_context: Some(mpnn_ctx),
                expressed_parent_residues: Some(&base),
                ..BatchEvalOptions::default()
            },
        )
        .expect("batch parity");

    for (label, pos1, cand_aa, b_idx) in [
        ("aligned", 4u16, aligned_cand, 0u16),
        ("overhang", 1u16, Residue::W, 1u16),
    ] {
        let hit = dms_msa_mpnn
            .top_single_mutants
            .iter()
            .find(|e| {
                e.construct_pos.map(crate::types::ConstructPos1::get) == Some(pos1)
                    && e.mut_aa == cand_aa.to_char()
            })
            .expect("dms hit");
        let brow = batch_res
            .entries
            .iter()
            .find(|e| e.construct_idx == b_idx)
            .expect("batch row");
        assert!(
            hit.mpnn_3d_delta_e
                .is_some_and(|v| (v - 5.15).abs() <= 1e-4),
            "{label} DMS must emit relative ΔΔG = +5.15, got {:?}",
            hit.mpnn_3d_delta_e
        );
        assert!(
            brow.mpnn_3d_delta_e
                .is_some_and(|v| (v - 5.15).abs() <= 1e-4),
            "{label} Batch must emit relative ΔΔG = +5.15, got {:?}",
            brow.mpnn_3d_delta_e
        );
        assert!(
            brow.composite_score
                .is_some_and(|v| (v - hit.composite_score).abs() <= 1e-4),
            "{label} DMS vs Batch composite_score mismatch: dms={} batch={:?}",
            hit.composite_score,
            brow.composite_score
        );
    }

    let dms_3d =
        scan_windowed_dms_mpnn_3d_only_with_extra_locks(&base, &ref_to_atom, &ddg, 4, 4, 64, None)
            .expect("mpnn3d dms");
    let hit_3d = dms_3d
        .top_single_mutants
        .iter()
        .find(|e| e.mut_aa == aligned_cand.to_char())
        .expect("target 3d mutant");
    assert!(
        hit_3d
            .mpnn_3d_delta_e
            .is_some_and(|v| (v - 5.15).abs() <= 1e-4),
        "Mpnn3dOnly DMS must emit relative ΔΔG = +5.15, got {:?}",
        hit_3d.mpnn_3d_delta_e
    );
}

#[test]
fn regression_windowed_dms_fails_closed_on_nan_ref_mpnn_baseline() {
    let table = dms_oracle_table();
    let OverhangMpnnFixture {
        base,
        ref_to_atom,
        col_to_atom,
        mut ddg,
        scale,
        ..
    } = make_overhang_mpnn_fixture();
    ddg[3][base[3].as_usize()] = f32::NAN;
    ddg[0][base[0].as_usize()] = f32::NAN;
    let dms_nan = table
        .scan_windowed_dms_with_options(
            Some(&base),
            1,
            4,
            128,
            None,
            Some(BatchMpnnContext {
                scale,
                col_to_mpnn_atom: &col_to_atom,
                ref_to_mpnn_atom: Some(&ref_to_atom),
                ddg_log_odds: &ddg,
                atom_reliability: None,
                model_label: Some("ProteinMPNN"),
                site_safety: EpistasisSiteSafetyContext::default(),
            }),
        )
        .expect("nan fallback dms");
    assert!(
        dms_nan
            .top_single_mutants
            .iter()
            .filter(|e| matches!(
                e.construct_pos.map(crate::types::ConstructPos1::get),
                Some(1 | 4)
            ))
            .all(|e| e.mpnn_3d_delta_e.is_none() && e.composite_score.is_finite())
    );
    let dms_3d_nan =
        scan_windowed_dms_mpnn_3d_only_with_extra_locks(&base, &ref_to_atom, &ddg, 4, 4, 64, None)
            .expect("nan 3d dms");
    assert!(dms_3d_nan.top_single_mutants.is_empty());
}

#[test]
fn regression_windowed_dms_non_canonical_ref_aa_does_not_panic_with_mpnn() {
    let table = dms_oracle_table();
    let OverhangMpnnFixture {
        mut base,
        ref_to_atom,
        col_to_atom,
        ddg,
        scale,
        ..
    } = make_overhang_mpnn_fixture();
    // Place ambiguous X on 3D-only overhang pos 1 and selenocysteine U on MSA-aligned pos 4.
    base[0] = Residue::X;
    base[3] = Residue::U;
    let dms = table
        .scan_windowed_dms_with_options(
            Some(&base),
            1,
            4,
            128,
            None,
            Some(BatchMpnnContext {
                scale,
                col_to_mpnn_atom: &col_to_atom,
                ref_to_mpnn_atom: Some(&ref_to_atom),
                ddg_log_odds: &ddg,
                atom_reliability: None,
                model_label: Some("ProteinMPNN"),
                site_safety: EpistasisSiteSafetyContext::default(),
            }),
        )
        .expect("non-canonical ref_aa DMS must not panic");
    // Overhang X (pos 1) must route to unaligned_positions, preserving exact column accounting.
    assert!(dms.unaligned_positions.contains(&1));
    assert_eq!(
        usize::from(dms.window_cols) + dms.unaligned_positions.len(),
        4
    );
    // Aligned U (pos 4) must fall back cleanly to MSA-only (mpnn_3d_delta_e == None, finite score),
    // evaluating all 20 canonical substitutions while capping stabilizing top_single_mutants at <= 3.
    assert!(dms.evaluated_single_mutants >= 20);
    let pos4_muts: Vec<_> = dms
        .top_single_mutants
        .iter()
        .filter(|e| e.construct_pos.map(crate::types::ConstructPos1::get) == Some(4))
        .collect();
    assert!(pos4_muts.len() <= 3);
    assert!(pos4_muts.iter().all(|e| e.mpnn_3d_delta_e.is_none()
        && e.composite_score.is_finite()
        && e.composite_score > 0.0));
}

#[test]
fn regression_windowed_dms_unmodeled_idr_reports_msa_only_fitness_source() {
    let table = dms_oracle_table();
    let OverhangMpnnFixture {
        base,
        col_to_atom,
        ddg,
        scale,
        ..
    } = make_overhang_mpnn_fixture();
    // Simulate an active 3D model where the scanned window (aligned core positions 4..=10,
    // centroid cols 0..=6) lies in an unmodeled IDR (`col_to_mpnn_atom == None`).
    let mut idr_col_to_atom = col_to_atom.clone();
    for slot in idr_col_to_atom.iter_mut().take(8) {
        *slot = None;
    }
    let idr_ctx = BatchMpnnContext {
        scale,
        col_to_mpnn_atom: &idr_col_to_atom,
        ref_to_mpnn_atom: None,
        ddg_log_odds: &ddg,
        atom_reliability: None,
        model_label: Some("ProteinMPNN"),
        site_safety: EpistasisSiteSafetyContext::default(),
    };
    let dms_idr = table
        .scan_windowed_dms_with_options(Some(&base), 4, 10, 16, None, Some(idr_ctx))
        .expect("unmodeled idr dms");
    assert_eq!(
        dms_idr.fitness_source,
        Some(crate::epistasis::FitnessSource::MsaOnly),
        "Window with zero 3D-mapped columns must report MsaOnly even when mpnn_context is Some"
    );
    assert!(
        dms_idr
            .top_single_mutants
            .iter()
            .all(|m| m.mpnn_3d_delta_e.is_none())
    );

    // Scanning a 3D-mapped region (positions 12..=18, centroid cols 8..=14) reports MsaPlusMpnn3d.
    let dms_folded = table
        .scan_windowed_dms_with_options(Some(&base), 12, 18, 16, None, Some(idr_ctx))
        .expect("folded 3d dms");
    assert_eq!(
        dms_folded.fitness_source,
        Some(crate::epistasis::FitnessSource::MsaPlusMpnn3d),
        "Window with modeled 3D columns must report MsaPlusMpnn3d"
    );
}
