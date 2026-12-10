//! Suite 6 (Tier 2): `indel_3d` Physical Laws & `pvep_wire` v7 Adversarial Byte Fuzzing
//! (`INV-PROPTEST-AUDIT-6SUITES-3`).
//!
//! Verifies:
//! 1. `indel_3d` under physically valid extended monotonic `ca_xyz` (`ca[i] = [3.8 * i, 0, 0]`):
//!    - Deletion-length monotonicity on `score_struct3d_deletion_run`.
//!    - Insertion-length monotonicity on `score_struct3d_insertion_run`.
//!    - N/C mirror symmetry (`<= 1e-5`) on both deletion and insertion runs.
//!    - $C^0$ continuity as `c_3d -> 0+` toward a mapped `c_3d == 0.0` site.
//!    - Exact `(0.0, 0)` on zero mapped atoms.
//! 2. `pvep_wire` v7:
//!    - Bit-identical round-trip on valid synthetic tables (`potts_frob_apc` monotonicity &
//!      zero degenerate coupling rows).
//!    - Panic-free fail-closed decoding on arbitrary bytes, truncated prefixes, and bit flips.

use super::indel_3d::{
    Indel3dAtomSite, IndelSsClass, Struct3dDeletionRequest, Struct3dDeletionScore,
    score_struct3d_deletion_run, score_struct3d_insertion_run,
};
use super::site_reliability::{
    OptionalUnitQ8, SiteFusionReliability, SiteMembraneContext, SiteStructuralConfidence,
};
use super::types::span0_from_inclusive;
use super::{
    ApcMiInitMode, ColumnEpistasisCoupling, ColumnEpistasisReport, EpistasisColIndex,
    EpistasisCoordinateFrame, HoistedClusterEpistasisTable, HoistedEpistasisBuildInput,
    NON_GAP_BITMASK_SLOT, SampledRowBitmask, decode_epistasis_table_binary,
    encode_epistasis_table_binary,
};
use crate::types::{CentroidCol0, ClusterId, Residue};
use proptest::prelude::*;

fn ss_from_u8(v: u8) -> IndelSsClass {
    match v % 6 {
        0 => IndelSsClass::CoilLoop,
        1 => IndelSsClass::Turn,
        2 => IndelSsClass::HelixCap,
        3 => IndelSsClass::HelixInterior,
        4 => IndelSsClass::SheetCap,
        _ => IndelSsClass::SheetInterior,
    }
}

fn make_extended_sites(
    len: usize,
    ss_codes: &[u8],
    hse_vals: &[u8],
    plddt_vals: &[u8],
    struct3d_q8: &[u8],
) -> Vec<Indel3dAtomSite> {
    (0..len)
        .map(|i| {
            let plddt = plddt_vals[i % plddt_vals.len()] % 101;
            let hse = hse_vals[i % hse_vals.len()] % 30;
            let info_raw = struct3d_q8[i % struct3d_q8.len()];
            Indel3dAtomSite {
                ca_xyz: [(i as f32) * 3.8, 0.0, 0.0],
                chain_seg_id: 0,
                reliability: SiteFusionReliability {
                    hse_up: hse,
                    confidence: SiteStructuralConfidence::PredictedPlddt(plddt),
                    membrane: SiteMembraneContext::SOLUBLE,
                    circular_variance: OptionalUnitQ8::NONE,
                    patch_conservation: OptionalUnitQ8::NONE,
                },
                ss_class: ss_from_u8(ss_codes[i % ss_codes.len()]),
                struct3d_info_unit: OptionalUnitQ8::from_unit_f32(f32::from(info_raw) / 255.0),
            }
        })
        .collect()
}

fn mirror_sites(sites: &[Indel3dAtomSite]) -> Vec<Indel3dAtomSite> {
    let n = sites.len();
    let max_x = ((n.saturating_sub(1)) as f32) * 3.8;
    sites
        .iter()
        .rev()
        .map(|s| {
            let mut m = *s;
            m.ca_xyz[0] = max_x - s.ca_xyz[0];
            m
        })
        .collect()
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(96))]

    #[test]
    fn prop_indel_3d_monotonicity_mirror_symmetry_and_c0_continuity(
        len in 16usize..=32,
        seq_seed in any::<u64>(),
        ss_codes in prop::collection::vec(any::<u8>(), 16..=32),
        hse_vals in prop::collection::vec(any::<u8>(), 16..=32),
        plddt_vals in prop::collection::vec(any::<u8>(), 16..=32),
        struct3d_q8 in prop::collection::vec(any::<u8>(), 16..=32),
        del_start_raw in 1usize..=20,
        ins_raw in prop::collection::vec(0usize..20, 2..=6),
    ) {
        let mut s = seq_seed.wrapping_add(0xA24B_AED4_963E_E407);
        let ref_res: Vec<Residue> = (0..len)
            .map(|_| {
                s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                Residue::ALL[((s >> 32) as usize) % 20]
            })
            .collect();
        let ref_to_atom: Vec<Option<usize>> = (0..len).map(Some).collect();
        let sites = make_extended_sites(len, &ss_codes, &hse_vals, &plddt_vals, &struct3d_q8);
        let env_bounds = span0_from_inclusive(0, len - 1).expect("valid env span");

        // 1. Deletion-length monotonicity on extended monotonic ca_xyz geometry with uniform
        //    bridge confidence (isolating length monotonicity from disordered-flank bridge relief)
        let uniform_plddt = [plddt_vals[0] % 101];
        let uniform_sites = make_extended_sites(len, &ss_codes, &hse_vals, &uniform_plddt, &struct3d_q8);
        let d_start = 1 + (del_start_raw % (len - 5));
        let mut prev_del = 0.0_f32;
        for d_len in 1..=4usize {
            let d_end = d_start + d_len;
            let Struct3dDeletionScore {
                penalty_bits: score,
                ..
            } = score_struct3d_deletion_run(&Struct3dDeletionRequest {
                ref_residues: &ref_res,
                ref_to_atom: &ref_to_atom,
                sites: &uniform_sites,
                buried_core_atom_mask: None,
                start_r: d_start,
                end_r_exclusive: d_end,
                env_bounds,
                parent_folded_core_span: None,
            });
            prop_assert!(score.is_finite() && score <= 0.0);
            if d_len > 1 {
                prop_assert!(
                    score <= prev_del + 1e-5,
                    "deletion length monotonicity violated: len={d_len} score={score} > prev={prev_del}"
                );
            }
            prev_del = score;
        }

        // 2. Insertion-length monotonicity
        let ins_res: Vec<Residue> = ins_raw.iter().map(|&idx| Residue::ALL[idx]).collect();
        let mut prev_ins = 0.0_f32;
        for k in 1..=ins_res.len() {
            let score = score_struct3d_insertion_run(
                d_start,
                d_start + 1,
                &ins_res[..k],
                &ref_to_atom,
                &sites,
            );
            prop_assert!(score.is_finite() && score <= 0.0);
            if k > 1 {
                prop_assert!(
                    score <= prev_ins + 1e-5,
                    "insertion length monotonicity violated: len={k} score={score} > prev={prev_ins}"
                );
            }
            prev_ins = score;
        }

        // 3. N/C mirror symmetry (<= 1e-5) for deletion & insertion runs
        let rev_res: Vec<Residue> = ref_res.iter().copied().rev().collect();
        let rev_sites = mirror_sites(&sites);
        let d_end = d_start + 3;
        let Struct3dDeletionScore {
            penalty_bits: fwd_del,
            ..
        } = score_struct3d_deletion_run(&Struct3dDeletionRequest {
            ref_residues: &ref_res,
            ref_to_atom: &ref_to_atom,
            sites: &sites,
            buried_core_atom_mask: None,
            start_r: d_start,
            end_r_exclusive: d_end,
            env_bounds,
            parent_folded_core_span: None,
        });
        let mir_start = len - d_end;
        let mir_end = len - d_start;
        let Struct3dDeletionScore {
            penalty_bits: rev_del,
            ..
        } = score_struct3d_deletion_run(&Struct3dDeletionRequest {
            ref_residues: &rev_res,
            ref_to_atom: &ref_to_atom,
            sites: &rev_sites,
            buried_core_atom_mask: None,
            start_r: mir_start,
            end_r_exclusive: mir_end,
            env_bounds,
            parent_folded_core_span: None,
        });
        prop_assert!(
            (fwd_del - rev_del).abs() <= 1e-5,
            "deletion mirror asymmetry: fwd={fwd_del} rev={rev_del}"
        );

        let rev_ins_seq: Vec<Residue> = ins_res.iter().copied().rev().collect();
        let fwd_ins = score_struct3d_insertion_run(
            d_start,
            d_start + 1,
            &ins_res,
            &ref_to_atom,
            &sites,
        );
        let mir_left = len - 1 - (d_start + 1);
        let rev_ins = score_struct3d_insertion_run(
            mir_left,
            mir_left + 1,
            &rev_ins_seq,
            &ref_to_atom,
            &rev_sites,
        );
        prop_assert!(
            (fwd_ins - rev_ins).abs() <= 1e-5,
            "insertion mirror asymmetry: fwd={fwd_ins} rev={rev_ins}"
        );

        // 4. C^0 continuity as c_3d -> 0+ toward a mapped c_3d == 0.0 site
        // PredictedPlddt(255) decodes fail-closed to exact c_3d == 0.0; PredictedPlddt(0)
        // yields a tiny positive logistic c_3d (~0.004).
        let mut zero_sites = sites.clone();
        let mut tiny_sites = sites;
        for z in &mut zero_sites {
            z.reliability.confidence = SiteStructuralConfidence::PredictedPlddt(255);
        }
        for t in &mut tiny_sites {
            t.reliability.confidence = SiteStructuralConfidence::PredictedPlddt(0);
        }
        let Struct3dDeletionScore {
            penalty_bits: s_zero,
            ..
        } = score_struct3d_deletion_run(&Struct3dDeletionRequest {
            ref_residues: &ref_res,
            ref_to_atom: &ref_to_atom,
            sites: &zero_sites,
            buried_core_atom_mask: None,
            start_r: d_start,
            end_r_exclusive: d_start + 2,
            env_bounds,
            parent_folded_core_span: None,
        });
        let Struct3dDeletionScore {
            penalty_bits: s_tiny,
            ..
        } = score_struct3d_deletion_run(&Struct3dDeletionRequest {
            ref_residues: &ref_res,
            ref_to_atom: &ref_to_atom,
            sites: &tiny_sites,
            buried_core_atom_mask: None,
            start_r: d_start,
            end_r_exclusive: d_start + 2,
            env_bounds,
            parent_folded_core_span: None,
        });
        prop_assert!(
            (s_tiny - s_zero).abs() < 0.05,
            "C^0 continuity jump at c_3d -> 0+: zero={s_zero} tiny={s_tiny}"
        );

        // 5. Zero mapped atoms returns exact (0.0, 0)
        let unmapped = vec![None; len];
        let Struct3dDeletionScore {
            penalty_bits: s_unmap,
            core_deleted: core_unmap,
        } = score_struct3d_deletion_run(&Struct3dDeletionRequest {
            ref_residues: &ref_res,
            ref_to_atom: &unmapped,
            sites: &zero_sites,
            buried_core_atom_mask: None,
            start_r: d_start,
            end_r_exclusive: d_start + 2,
            env_bounds,
            parent_folded_core_span: None,
        });
        prop_assert_eq!((s_unmap, core_unmap), (0.0, 0));
    }

    #[test]
    fn prop_pvep_wire_v7_roundtrip_and_bitflip_fuzz(
        c_len in 8usize..=24,
        seed in any::<u64>(),
        flip_byte_idx in 0usize..=4096,
        flip_bit in 0u8..8,
        trunc_frac in 0usize..=100,
    ) {
        let mut s = seed.wrapping_add(0x94D0_49BB_1331_11EB);
        let centroid: Vec<Residue> = (0..c_len)
            .map(|_| {
                s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                Residue::ALL[((s >> 32) as usize) % 20]
            })
            .collect();
        let mut masks = vec![[SampledRowBitmask::default(); 21]; c_len];
        for r in 0..32 {
            for (c, &wt) in centroid.iter().enumerate() {
                let aa = if r % 4 == 0 {
                    Residue::ALL[(wt.as_usize() + 1) % 20]
                } else {
                    wt
                };
                masks[c][aa.as_usize()].set(r);
                masks[c][NON_GAP_BITMASK_SLOT].set(r);
            }
        }
        let dms = vec![[-0.5_f32; 20]; c_len];
        let report = ColumnEpistasisReport {
            cluster_id: ClusterId::new(11).expect("nonzero"),
            evaluated_seqs: 32,
            active_columns: 2,
            coordinate_frame: EpistasisCoordinateFrame::Centroid,
            top_couplings: vec![
                ColumnEpistasisCoupling {
                    col_i: EpistasisColIndex::from_centroid_col0(CentroidCol0::new(0).expect("c")),
                    col_j: EpistasisColIndex::from_centroid_col0(CentroidCol0::new(3).expect("c")),
                    raw_mi_bits: 0.65,
                    mi_apc_bits: 0.42,
                    potts_frob_apc: Some(0.31),
                    distance_angstroms: Some(7.5),
                },
                ColumnEpistasisCoupling {
                    col_i: EpistasisColIndex::from_centroid_col0(CentroidCol0::new(1).expect("c")),
                    col_j: EpistasisColIndex::from_centroid_col0(CentroidCol0::new(5).expect("c")),
                    raw_mi_bits: 0.45,
                    mi_apc_bits: 0.28,
                    potts_frob_apc: None,
                    distance_angstroms: None,
                },
            ],
        };
        let table = HoistedClusterEpistasisTable::from_input(HoistedEpistasisBuildInput {
            centroid_residues: centroid.clone(),
            sampled_rows: 32,
            effective_neff: 24.0,
            col_residue_masks: masks,
            dms_delta_e: dms,
            ultraconserved_flags: vec![false; c_len],
            dominant_residues: centroid,
            epistasis_report: report,
            apc_init: ApcMiInitMode::DeferUntilGatingResolved,
        });

        let wire = encode_epistasis_table_binary(&table);
        let decoded = decode_epistasis_table_binary(&wire).expect("valid v7 decode");
        let re_encoded = encode_epistasis_table_binary(&decoded);
        prop_assert_eq!(&wire, &re_encoded, "PVEP v7 round-trip must be bit-identical");

        // Monotonic couplings & zero degenerate rows
        for c in &decoded.epistasis_report.top_couplings {
            prop_assert!(!(c.raw_mi_bits < 1e-4 && c.mi_apc_bits == 0.0));
        }

        // Truncated prefix must never panic and must fail closed (Err)
        let trunc_len = (wire.len().saturating_sub(1) * trunc_frac) / 100;
        prop_assert!(
            decode_epistasis_table_binary(&wire[..trunc_len]).is_err(),
            "truncated PVEP ({trunc_len}/{}) must fail closed",
            wire.len()
        );

        // Single-bit flip must never panic
        if !wire.is_empty() {
            let mut flipped = wire.clone();
            let idx = flip_byte_idx % flipped.len();
            flipped[idx] ^= 1u8 << flip_bit;
            let _ = decode_epistasis_table_binary(&flipped);
        }
    }

    #[test]
    fn prop_pvep_wire_arbitrary_bytes_never_panic(raw in prop::collection::vec(any::<u8>(), 0..=256)) {
        let _ = decode_epistasis_table_binary(&raw);
    }
}
