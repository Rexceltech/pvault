//! Suite 3 (Tier 1): `mutation_spec` Multi-Edit Algebra & Adversarial Parser Fuzzing
//! (`INV-PROPTEST-AUDIT-6SUITES-3`).
//!
//! Verifies:
//! 1. Order-permutation invariance across `1..=6` disjoint `sub/del/ins` edits.
//! 2. Exact length conservation (`out.len() == wt.len() - sum_del + sum_ins`).
//! 3. Exact monoisotopic mass conservation via `ElementalFormula`.
//! 4. Clean round-trip materialization into `materialize_mutation_specs` & `batch_frame`.
//! 5. Panic-free fail-closed `Err` on arbitrary strings, overlapping edits, OOB positions,
//!    and mismatched WT residues.

use super::mutation_spec::{
    MutationEditOp, apply_mutation_edits, materialize_mutation_specs, parse_mutation_spec,
};
use crate::biophysics::ElementalFormula;
use crate::types::Residue;
use proptest::prelude::*;

fn format_edit_token(edit: &MutationEditOp) -> String {
    match edit {
        MutationEditOp::Substitution {
            wt,
            pos_1based,
            alt,
        } => format!("{}{pos_1based}{}", wt.to_char(), alt.to_char()),
        MutationEditOp::Deletion {
            start_1based,
            end_1based,
            expected_start_wt,
            expected_end_wt,
        } => {
            let s_wt = expected_start_wt.expect("start wt").to_char();
            if start_1based == end_1based {
                format!("{s_wt}{start_1based}del")
            } else {
                let e_wt = expected_end_wt.expect("end wt").to_char();
                format!("{s_wt}{start_1based}_{e_wt}{end_1based}del")
            }
        }
        MutationEditOp::Insertion {
            after_pos_1based,
            expected_left_wt,
            expected_right_wt,
            inserted,
        } => {
            let ins_str: String = inserted.iter().map(|r| r.to_char()).collect();
            match (expected_left_wt, expected_right_wt) {
                (Some(l_wt), Some(r_wt)) => format!(
                    "{}{after_pos_1based}_{}{}ins{ins_str}",
                    l_wt.to_char(),
                    r_wt.to_char(),
                    after_pos_1based + 1
                ),
                _ => format!("ins{after_pos_1based}{ins_str}"),
            }
        }
        MutationEditOp::Truncation {
            pos_1based,
            expected_wt,
        } => format!("{}{pos_1based}*", expected_wt.to_char()),
    }
}

/// Generates `1..=6` pairwise non-overlapping edits on `wt` using disjoint stride buckets.
fn build_disjoint_edits(
    wt: &[Residue],
    raw_ops: &[(u8, u8, u8)],
) -> (Vec<MutationEditOp>, usize, usize) {
    let n = wt.len();
    let bucket_count = raw_ops.len().clamp(1, 6);
    let stride = n / bucket_count;
    let mut edits = Vec::with_capacity(bucket_count);
    let mut total_del = 0usize;
    let mut total_ins = 0usize;

    for (b, &(kind, alt_raw, len_raw)) in raw_ops.iter().take(bucket_count).enumerate() {
        let lo = b * stride + 1;
        let hi = ((b + 1) * stride).min(n);
        if hi < lo + 2 {
            continue;
        }
        // Keep a 1-aa safety buffer at bucket edges so adjacent insertions/deletions never conflict.
        let pos1 = u16::try_from(lo + 1).expect("u16");
        let pos0 = usize::from(pos1) - 1;
        let wt_aa = wt[pos0];
        match kind % 3 {
            0 => {
                // Substitution
                let mut alt = Residue::ALL[usize::from(alt_raw) % 20];
                if alt == wt_aa {
                    alt = Residue::ALL[(alt.as_usize() + 1) % 20];
                }
                edits.push(MutationEditOp::Substitution {
                    wt: wt_aa,
                    pos_1based: pos1,
                    alt,
                });
            }
            1 => {
                // Deletion of 1..=2 residues strictly inside bucket (leaving at least 1 residue in wt)
                let del_len = usize::from(len_raw % 2) + 1;
                let end_1 = (usize::from(pos1) + del_len - 1).min(hi - 1);
                let actual_del = end_1 - usize::from(pos1) + 1;
                if total_del + actual_del < n {
                    edits.push(MutationEditOp::Deletion {
                        start_1based: pos1,
                        end_1based: u16::try_from(end_1).expect("u16"),
                        expected_start_wt: Some(wt[pos0]),
                        expected_end_wt: Some(wt[end_1 - 1]),
                    });
                    total_del += actual_del;
                }
            }
            _ => {
                // Insertion of 1..=3 residues strictly after pos1 (alternating ins{pos}{seq} and L{pos}_R{pos+1}ins{seq})
                let ins_len = usize::from(len_raw % 3) + 1;
                let inserted: Vec<Residue> = (0..ins_len)
                    .map(|k| Residue::ALL[(usize::from(alt_raw) + k * 7) % 20])
                    .collect();
                total_ins += ins_len;
                let right_wt =
                    (usize::from(pos1) < n && len_raw % 2 == 0).then(|| wt[usize::from(pos1)]);
                edits.push(MutationEditOp::Insertion {
                    after_pos_1based: pos1,
                    expected_left_wt: right_wt.map(|_| wt_aa),
                    expected_right_wt: right_wt,
                    inserted,
                });
            }
        }
    }
    (edits, total_del, total_ins)
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(128))]

    #[test]
    fn prop_mutation_spec_disjoint_permutation_invariance_and_roundtrip(
        wt_len in 24usize..=72,
        wt_seed in any::<u64>(),
        raw_ops in prop::collection::vec((any::<u8>(), any::<u8>(), any::<u8>()), 1..=6),
        sep_idx in 0usize..3,
        perm_seed in any::<u64>(),
    ) {
        let mut s = wt_seed.wrapping_add(0x517C_C1B7_2722_0A95);
        let wt: Vec<Residue> = (0..wt_len)
            .map(|_| {
                s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                Residue::ALL[((s >> 32) as usize) % 20]
            })
            .collect();

        let (edits, total_del, total_ins) = build_disjoint_edits(&wt, &raw_ops);
        prop_assume!(!edits.is_empty());

        let sep = match sep_idx {
            0 => ":",
            1 => "/",
            _ => "+",
        };
        let tokens: Vec<String> = edits.iter().map(format_edit_token).collect();
        let canonical_spec = format!("VAR_A={}", tokens.join(sep));

        // Deterministic permutation of tokens (Fisher-Yates using perm_seed)
        let mut shuffled_tokens = tokens.clone();
        let mut ps = perm_seed;
        for i in (1..shuffled_tokens.len()).rev() {
            ps = ps.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let j = ((ps >> 32) as usize) % (i + 1);
            shuffled_tokens.swap(i, j);
        }
        let permuted_spec = format!("VAR_B={}", shuffled_tokens.join(sep));

        let parsed_a = parse_mutation_spec(&canonical_spec, 0).expect("parse canonical");
        let parsed_b = parse_mutation_spec(&permuted_spec, 1).expect("parse permuted");
        let seq_a = apply_mutation_edits(&parsed_a.edits, &wt, 0).expect("apply canonical");
        let seq_b = apply_mutation_edits(&parsed_b.edits, &wt, 1).expect("apply permuted");

        // 1. Exact order-permutation invariance
        prop_assert_eq!(&seq_a, &seq_b, "permuted edits produced different sequence");

        // 2. Exact length conservation
        prop_assert_eq!(seq_a.len(), wt.len() - total_del + total_ins);

        // 3. Exact analytical monoisotopic mass conservation (wt + inserted - deleted)
        let f_wt = ElementalFormula::from_residues(&wt).expect("wt formula");
        let f_out = ElementalFormula::from_residues(&seq_a).expect("out formula");
        let water_mono = ElementalFormula::WATER.monoisotopic_mass_da();
        let dehydrated_mono = |r: Residue| -> f64 {
            ElementalFormula::from_residues(&[r])
                .expect("single residue")
                .monoisotopic_mass_da()
                - water_mono
        };
        let mut expected_delta = 0.0_f64;
        for edit in &edits {
            match edit {
                MutationEditOp::Substitution {
                    wt: w_aa,
                    alt: a_aa,
                    ..
                } => {
                    expected_delta += dehydrated_mono(*a_aa) - dehydrated_mono(*w_aa);
                }
                MutationEditOp::Deletion {
                    start_1based,
                    end_1based,
                    ..
                } => {
                    let s0 = usize::from(*start_1based) - 1;
                    let e0 = usize::from(*end_1based);
                    for &r in &wt[s0..e0] {
                        expected_delta -= dehydrated_mono(r);
                    }
                }
                MutationEditOp::Insertion { inserted, .. } => {
                    for &r in inserted {
                        expected_delta += dehydrated_mono(r);
                    }
                }
                MutationEditOp::Truncation { pos_1based, .. } => {
                    let s0 = usize::from(*pos_1based) - 1;
                    for &r in &wt[s0..] {
                        expected_delta -= dehydrated_mono(r);
                    }
                }
            }
        }
        let actual_delta = f_out.monoisotopic_mass_da() - f_wt.monoisotopic_mass_da();
        prop_assert!(
            (actual_delta - expected_delta).abs() <= 1e-8,
            "exact mass delta conservation failed: actual={actual_delta} expected={expected_delta}"
        );

        // 4. materialize_mutation_specs round-trip & live batch_frame diff recovery
        let materialized =
            materialize_mutation_specs(&[canonical_spec, permuted_spec], &wt).expect("materialize");
        prop_assert_eq!(materialized.len(), 2);
        let body_a = materialized[0].split_once('\n').expect("fasta").1;
        let body_b = materialized[1].split_once('\n').expect("fasta").1;
        prop_assert_eq!(body_a, body_b);
        let identity_pairs: Vec<(u16, u16)> = (0..wt.len())
            .map(|i| {
                let idx = u16::try_from(i).expect("u16");
                (idx, idx)
            })
            .collect();
        let frame = super::batch_frame::ParentConstructFrame::from_pairs(
            &wt,
            &wt,
            0,
            false,
            false,
            &identity_pairs,
            wt.len(),
        );
        let masks = vec![[super::SampledRowBitmask::default(); 21]; wt.len()];
        let table = super::HoistedClusterEpistasisTable::from_input(super::HoistedEpistasisBuildInput {
            centroid_residues: wt.clone(),
            sampled_rows: 1,
            effective_neff: 1.0,
            col_residue_masks: masks,
            dms_delta_e: vec![[-0.5_f32; 20]; wt.len()],
            ultraconserved_flags: vec![false; wt.len()],
            dominant_residues: wt.clone(),
            epistasis_report: super::ColumnEpistasisReport {
                cluster_id: crate::types::ClusterId::new(1).expect("cid"),
                evaluated_seqs: 1,
                active_columns: 0,
                coordinate_frame: super::EpistasisCoordinateFrame::Centroid,
                top_couplings: Vec::new(),
            },
            apc_init: super::ApcMiInitMode::DeferUntilGatingResolved,
        });
        let outcome = super::batch_frame::analyze_parent_anchored_construct_diff(
            &table,
            super::batch_frame::CandFrameSlices {
                raw: &seq_a,
                stripped: &seq_a,
                stripped_offset0: 0,
                stripped_n: false,
                stripped_c: false,
                rel_indel_delta: 0.0,
                explicit_alignment: None,
            },
            &frame,
            None,
        );
        prop_assert!(
            outcome.mutated_sites > 0,
            "batch_frame must recover >= 1 mutated site for non-identity mutation_spec edits"
        );
    }

    #[test]
    fn prop_mutation_spec_overlapping_and_wrong_wt_fail_closed(
        wt_len in 12usize..=40,
        wt_seed in any::<u64>(),
        pos_raw in 1usize..=40,
    ) {
        let mut s = wt_seed.wrapping_add(0xD1B5_4A32_D192_ED03);
        let wt: Vec<Residue> = (0..wt_len)
            .map(|_| {
                s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                Residue::ALL[((s >> 32) as usize) % 20]
            })
            .collect();
        let pos1 = ((pos_raw - 1) % wt_len) + 1;
        let wt_aa = wt[pos1 - 1];
        let wrong_aa = Residue::ALL[(wt_aa.as_usize() + 1) % 20];
        let alt_a = Residue::ALL[(wt_aa.as_usize() + 2) % 20];
        let alt_b = Residue::ALL[(wt_aa.as_usize() + 3) % 20];

        // Wrong WT residue must fail closed
        let bad_wt = format!("{}{pos1}{}", wrong_aa.to_char(), alt_a.to_char());
        prop_assert!(materialize_mutation_specs(&[bad_wt], &wt).is_err());

        // Overlapping duplicate substitutions at same position must fail closed
        let dup_pos = format!(
            "{}{pos1}{}:{}{pos1}{}",
            wt_aa.to_char(),
            alt_a.to_char(),
            wt_aa.to_char(),
            alt_b.to_char()
        );
        prop_assert!(materialize_mutation_specs(&[dup_pos], &wt).is_err());

        // Out-of-bounds position must fail closed
        let oob = format!("{}{}A", wt_aa.to_char(), wt_len + 1);
        prop_assert!(materialize_mutation_specs(&[oob], &wt).is_err());
    }

    #[test]
    fn prop_mutation_spec_adversarial_strings_never_panic(raw in ".*") {
        let wt = [Residue::M, Residue::A, Residue::K, Residue::V, Residue::L, Residue::D];
        if let Ok(parsed) = parse_mutation_spec(&raw, 0) {
            let _ = apply_mutation_edits(&parsed.edits, &wt, 0);
        }
        let _ = materialize_mutation_specs(&[raw], &wt);
    }
}
