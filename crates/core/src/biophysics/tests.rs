use super::*;
use crate::prosite::{
    extract_curated_structural_metal_clusters, mark_catalytic_and_cofactor_conserved_residues,
};
use crate::types::{ClusterBiophysZone, PolypeptideSlice, SequenceTermini};

use crate::test_helpers::parse_seq_lossy as parse_seq;

fn full(seq: &[Residue]) -> PolypeptideSlice<'_> {
    PolypeptideSlice::full_length(seq)
}

#[test]
fn test_biophysics_basic_peptides() {
    // Poly-Lysine (strongly basic, hydrophilic)
    let poly_k = AaComposition::from_residues(&parse_seq("KKKKKKKKKK"));
    assert!(poly_k.isoelectric_point() > 10.5);
    assert!(poly_k.net_charge_ph74() > 9.5);
    assert!((poly_k.gravy() - (-3.9)).abs() < 1e-4);
    assert_eq!(poly_k.cys_count(), 0);
    assert!(poly_k.shannon_entropy_bits().abs() < 1e-5);

    // Poly-Aspartate (strongly acidic, hydrophilic)
    let poly_d = AaComposition::from_residues(&parse_seq("DDDDDDDDDD"));
    assert!(poly_d.isoelectric_point() < 3.8);
    assert!(poly_d.net_charge_ph74() < -9.5);
    assert!((poly_d.gravy() - (-3.5)).abs() < 1e-4);

    // Hydrophobic aromatic peptide with cysteines
    let pep = AaComposition::from_residues(&parse_seq("ACDEFGHIKLMNPQRSTVWY"));
    assert_eq!(pep.total_len(), 20);
    assert_eq!(pep.cys_count(), 1);
    assert!((pep.cys_pct() - 5.0).abs() < 1e-4);
    assert!((pep.aromatic_pct() - 15.0).abs() < 1e-4);
    assert_eq!(pep.trp_tyr_count(), 2);
    // Uniform 20-AA distribution has maximum Shannon entropy log2(20) = 4.321928 bits
    assert!((pep.shannon_entropy_bits() - 20.0_f32.log2()).abs() < 1e-4);

    // Molecular weight and Ikai (1980) aliphatic index
    assert_eq!(AaComposition::EMPTY.molecular_weight_da(), 0.0);
    assert_eq!(AaComposition::EMPTY.aliphatic_index(), 0.0);
    // Uniform 20-AA peptide: 1 Ala + 1 Val + 1 Ile + 1 Leu over 20 residues -> 100 * (1 + 2.9 + 7.8) / 20 = 58.5
    assert!((pep.aliphatic_index() - 58.5).abs() < 1e-4);
    assert!((pep.molecular_weight_da() - 2395.7136).abs() < 0.05);

    let packed = crate::packed::pack_residues_5bit(&parse_seq("ACDEFGHIKLMNPQRSTVWY"));
    let from_packed = AaComposition::from_packed_5bit(&packed, 20).expect("valid packed");
    assert_eq!(from_packed, pep);
}

#[test]
fn test_inferred_len_bounds_for_mw() {
    let (min_l, max_l) = inferred_len_bounds_for_mw(10_000.0, 20_000.0);
    // 10 kDa / 237.5 Da (Pyrrolysine upper bound) ~ 42.1 -> min_l <= 42
    // 20 kDa / 57.05 Da (Glycine lower bound) ~ 350.2 -> max_l >= 351
    assert!((39..=42).contains(&min_l), "min_l = {min_l}");
    assert!((350..=355).contains(&max_l), "max_l = {max_l}");

    // Pure Glycine, Tryptophan, and Pyrrolysine chains of length 100
    let gly_100 = AaComposition::from_residues(&parse_seq(&"G".repeat(100)));
    let trp_100 = AaComposition::from_residues(&parse_seq(&"W".repeat(100)));
    let pyl_100 = AaComposition::from_residues(&parse_seq(&"O".repeat(100)));
    let mw_gly = gly_100.molecular_weight_da();
    let mw_trp = trp_100.molecular_weight_da();
    let mw_pyl = pyl_100.molecular_weight_da();
    let (g_min, g_max) = inferred_len_bounds_for_mw(mw_gly, mw_gly);
    assert!(
        g_min <= 100 && 100 <= g_max,
        "gly bounds: ({g_min}, {g_max})"
    );
    let (w_min, w_max) = inferred_len_bounds_for_mw(mw_trp, mw_trp);
    assert!(
        w_min <= 100 && 100 <= w_max,
        "trp bounds: ({w_min}, {w_max})"
    );
    let (o_min, o_max) = inferred_len_bounds_for_mw(mw_pyl, mw_pyl);
    assert!(
        o_min <= 100 && 100 <= o_max,
        "pyl bounds: ({o_min}, {o_max}) for mw_pyl={mw_pyl}"
    );

    // Impossible negative or inverted bounds
    let (bad_lo, bad_hi) = inferred_len_bounds_for_mw(30_000.0, 10_000.0);
    assert!(bad_lo > bad_hi);
}

#[test]
fn test_linear_pi_predicate_bit_exact_equivalence() {
    let sample_seqs = [
        "",
        "KKKKKKKKKK",
        "DDDDDDDDDD",
        "ACDEFGHIKLMNPQRSTVWY",
        "MKTIIALSYIFCLVFADYKDDDDK",
        "CCCCCCCCCC",
        "HHHHHH",
        "RRRRRDDDDD",
        "EEEEEKKKKK",
        "YYYYYCCCCC",
        "AGVLI", // no ionizable side chains (only N-term and C-term)
    ];
    let comps: Vec<AaComposition> = sample_seqs
        .iter()
        .map(|s| AaComposition::from_residues(&parse_seq(s)))
        .collect();

    let predicates: Vec<Box<dyn Fn(f32) -> bool>> = vec![
        Box::new(|pi| (5.5..=8.5).contains(&pi)),
        Box::new(|pi| !(5.5..=8.5).contains(&pi)),
        Box::new(|pi| pi >= 6.0 - 1e-5),
        Box::new(|pi| pi <= 7.4 + 1e-5),
        Box::new(|pi| (pi - 5.998_779_3).abs() <= 1e-4),
        Box::new(|pi| (pi - 5.998_779_3).abs() > 1e-4),
        Box::new(|pi| pi > 15.0),
        Box::new(|pi| (0.0..=14.0).contains(&pi)),
    ];

    for pred in &predicates {
        let lin = LinearPiPredicate::from_predicate(pred);
        for comp in &comps {
            let exact = pred(comp.isoelectric_point());
            let fast = lin.matches(comp);
            assert_eq!(fast, exact, "mismatch on comp={comp:?}");
        }
    }

    let impossible = LinearPiPredicate::from_predicate(|pi| pi > 15.0);
    assert!(impossible.is_always_false());
    let tautology = LinearPiPredicate::from_predicate(|pi| (0.0..=14.0).contains(&pi));
    assert!(tautology.is_always_true());
}

#[test]
fn test_packed_5bit_with_max_cys_and_luts() {
    for (i, &kd) in KYTE_DOOLITTLE_HYDROPATHY.iter().enumerate() {
        let from_tenths = f32::from(KYTE_DOOLITTLE_TENTHS[i]) / 10.0;
        assert!(
            (from_tenths - kd).abs() < 1e-6,
            "mismatch at residue {i}: {from_tenths} vs {kd}"
        );
    }

    // Sequence with C in word 0, word 1, and in the < 8 residue tail, plus non-canonical X/B
    let s_word0 = parse_seq("ACDEFGHIKLMNPQRSTVWY");
    let packed_w0 = crate::packed::pack_residues_5bit(&s_word0);
    assert!(AaComposition::from_packed_5bit_with_max_cys(&packed_w0, 20, 0).is_none());
    assert_eq!(
        AaComposition::from_packed_5bit_with_max_cys(&packed_w0, 20, 1),
        Some(AaComposition::from_residues(&s_word0))
    );

    // Sequence with C only in the tail (pos 17 out of 19) and non-canonical residues B, X, Z
    let s_tail = parse_seq("ADEFGHIKLMNPQRSTVCBX");
    let packed_tail = crate::packed::pack_residues_5bit(&s_tail);
    assert!(AaComposition::from_packed_5bit_with_max_cys(&packed_tail, 20, 0).is_none());
    let comp_tail =
        AaComposition::from_packed_5bit_with_max_cys(&packed_tail, 20, 1).expect("1 cys ok");
    assert_eq!(comp_tail, AaComposition::from_residues(&s_tail));
    assert_eq!(comp_tail.total_len(), 20);
    assert_eq!(comp_tail.canonical_len(), 18);

    // Sequence > 4096 residues to exercise the >= 4096 Shannon entropy fallback path
    let mut giant_seq = Vec::with_capacity(5000);
    for _ in 0..4500 {
        giant_seq.push(Residue::A);
    }
    for _ in 0..500 {
        giant_seq.push(Residue::G);
    }
    let giant_comp = AaComposition::from_residues(&giant_seq);
    let p_a = 4500.0_f32 / 5000.0;
    let p_g = 500.0_f32 / 5000.0;
    let expected_h = -(p_a * p_a.log2() + p_g * p_g.log2());
    assert!(
        (giant_comp.shannon_entropy_bits() - expected_h).abs() < 1e-5,
        "giant entropy = {}, expected = {expected_h}",
        giant_comp.shannon_entropy_bits()
    );
}

#[test]
fn test_raw_seq_biophys_zone_map_and_14_metrics() {
    // Soluble construct vs hydrophobic TM-like construct
    let s1 = parse_seq("ACDEFGHIKLMNPQRSTVWY"); // 20 aa, 1 P, 1 C, 1 W, 1 Y, 4 charged (D,E,K,R) -> FCR=0.20
    let s3 = parse_seq("IIIIIIIIIIIIIIIIIIIVVVVV"); // 24 aa, 19-window all I -> max_hydro_19 = 4.5, 0 C, 0 P, 0 W/Y

    let dto1 =
        BiophysicsSummaryDto::from_polypeptide(crate::types::PolypeptideSlice::full_length(&s1));
    assert_eq!(dto1.pro_count, 1);
    assert!((dto1.fcr - 0.20).abs() < 1e-3);
    assert!(dto1.a280_01pct > 2.5);
    assert!((dto1.max_hydro_19 - max_hydropathy_window_19(&s1)).abs() < 1e-3);

    let comp1 = AaComposition::from_residues(&s1);
    let dto1_via_comp = comp1.to_summary_dto_with_max_hydro_19(max_hydropathy_window_19(&s1));
    assert_eq!(dto1, dto1_via_comp);

    let dto3 =
        BiophysicsSummaryDto::from_polypeptide(crate::types::PolypeptideSlice::full_length(&s3));
    assert_eq!(dto3.pro_count, 0);
    assert!((dto3.fcr - 0.0).abs() < 1e-5);
    assert!((dto3.a280_01pct - 0.0).abs() < 1e-5);
    assert!((dto3.max_hydro_19 - 4.5).abs() < 1e-3);

    // Verify per-residue 19-window profile and O(1) point query parity with max_hydropathy_window_19
    for seq in [&s1, &s3] {
        let prof = compute_hydropathy_window_19_profile(seq);
        assert_eq!(prof.len(), seq.len());
        let mut max_prof = f32::NEG_INFINITY;
        for (idx, &val) in prof.iter().enumerate() {
            let pt = hydropathy_window_19_at(seq, idx);
            assert!(
                (val - pt).abs() < 1e-6,
                "profile vs point mismatch at {idx}: {val} vs {pt}"
            );
            if val > max_prof {
                max_prof = val;
            }
        }
        let expected_max = max_hydropathy_window_19(seq);
        assert!(
            (max_prof - expected_max).abs() < 1e-5,
            "max(profile)={max_prof} != max_hydropathy_window_19={expected_max}"
        );
    }
    assert!(compute_hydropathy_window_19_profile(&[]).is_empty());
    assert!((hydropathy_window_19_at(&[], 0) - 0.0).abs() < 1e-6);

    // Verify per-residue physiological charge at pH 7.4 (with and without terminal contributions)
    assert!(residue_charge_ph74(Residue::K, false, false) > 0.99);
    assert!(residue_charge_ph74(Residue::R, false, false) > 0.99);
    assert!(residue_charge_ph74(Residue::H, false, false) > 0.03);
    assert!(residue_charge_ph74(Residue::D, false, false) < -0.99);
    assert!(residue_charge_ph74(Residue::E, false, false) < -0.99);
    assert!((residue_charge_ph74(Residue::A, false, false) - 0.0).abs() < 1e-6);
    assert!(
        residue_charge_ph74(Residue::A, true, false)
            > residue_charge_ph74(Residue::A, false, false)
    );
    assert!(
        residue_charge_ph74(Residue::A, false, true)
            < residue_charge_ph74(Residue::A, false, false)
    );
}

#[test]
fn test_compiled_biophys_zone_and_member_consistency() {
    let s1 = parse_seq("ACDEFGHIKLMNPQRSTVWY");
    let s2 = parse_seq("DEKRDEKRPPWWYYACFGHI");
    let s3 = parse_seq("IIIIIIIIIIIIIIIIIIIVVVVV");

    let b1 = RawSeqBiophys::from_polypeptide(crate::types::PolypeptideSlice::full_length(&s1));
    let b2 = RawSeqBiophys::from_polypeptide(crate::types::PolypeptideSlice::full_length(&s2));
    let b3 = RawSeqBiophys::from_polypeptide(crate::types::PolypeptideSlice::full_length(&s3));
    let entries = [
        RawSeqEntry {
            local_delta_len: 0,
            seq_len: 20,
            pct_id_to_centroid: 100,
            cov_to_centroid: 100,
        },
        RawSeqEntry {
            local_delta_len: 5,
            seq_len: 20,
            pct_id_to_centroid: 85,
            cov_to_centroid: 100,
        },
        RawSeqEntry {
            local_delta_len: 8,
            seq_len: 24,
            pct_id_to_centroid: 70,
            cov_to_centroid: 100,
        },
    ];
    let members = [b1, b2, b3];
    let zone = ClusterBiophysZone::from_members(&s1, &members, &entries);

    // Verify relational envelope soundness across all 14 metrics:
    let test_preds = [
        (
            BiophysicsMetric::IsoelectricPoint,
            CompiledBiophysPredicate::from_predicate(BiophysicsMetric::IsoelectricPoint, |v| {
                (4.0..=10.0).contains(&v)
            }),
        ),
        (
            BiophysicsMetric::CysCount,
            CompiledBiophysPredicate::from_predicate(BiophysicsMetric::CysCount, |v| {
                (v - 1.0).abs() < 1e-4
            }),
        ),
        (
            BiophysicsMetric::ProCount,
            CompiledBiophysPredicate::from_predicate(BiophysicsMetric::ProCount, |v| v >= 1.0),
        ),
        (
            BiophysicsMetric::ProCount,
            CompiledBiophysPredicate::from_predicate(BiophysicsMetric::ProCount, |v| v <= 5.0),
        ),
        (
            BiophysicsMetric::ProCount,
            CompiledBiophysPredicate::from_predicate(BiophysicsMetric::ProCount, |v| v >= 10.0),
        ),
        (
            BiophysicsMetric::Uv280Extinction,
            CompiledBiophysPredicate::from_predicate(BiophysicsMetric::Uv280Extinction, |v| {
                v >= 0.5
            }),
        ),
        (
            BiophysicsMetric::FractionChargedResidues,
            CompiledBiophysPredicate::from_predicate(
                BiophysicsMetric::FractionChargedResidues,
                |v| v >= 0.15,
            ),
        ),
        (
            BiophysicsMetric::MaxHydropathyWindow19,
            CompiledBiophysPredicate::from_predicate(
                BiophysicsMetric::MaxHydropathyWindow19,
                |v| v < 1.6,
            ),
        ),
        (
            BiophysicsMetric::MolecularWeightDa,
            CompiledBiophysPredicate::from_predicate(BiophysicsMetric::MolecularWeightDa, |v| {
                (1500.0..=3500.0).contains(&v)
            }),
        ),
    ];

    for (_m, pred) in &test_preds {
        let zm = pred.evaluate_zone(&zone);
        let matched_count = members
            .iter()
            .zip(entries.iter())
            .filter(|(raw, e)| pred.evaluate_member(raw, e.seq_len, zone.mean_res_mass_q))
            .count();
        match zm {
            ZoneMatch::AllMatch => assert_eq!(matched_count, members.len()),
            ZoneMatch::NoneMatch => assert_eq!(matched_count, 0),
            ZoneMatch::SomeMayMatch => {
                assert!(matched_count > 0 && matched_count < members.len());
            }
        }
    }
}

#[test]
fn test_canonical_and_non_canonical_sliding_window_parity() {
    let canonical = parse_seq("MKTIIALSYIFCLVFADYKDDDDKACDEFGHIKLMNPQRSTVWY");
    // Replacing hydrophobic I (+4.5) inside the peak with X (0.0) strictly dilutes max_hydro_19
    let with_x_in_peak = parse_seq("MKTIIALSYXFCLVFADYKDDDDKACDEFGHIKLMNPQRSTVWY");
    let with_x_late = parse_seq("MKTIIALSYIFCLVFADYKDDDDKXACDEFGHIKLMNPQRSTVWY");

    let profile_max = |seq: &[Residue]| -> f32 {
        compute_hydropathy_window_19_profile(seq)
            .into_iter()
            .fold(f32::NEG_INFINITY, f32::max)
    };
    assert!(
        (max_hydropathy_window_19(&canonical) - profile_max(&canonical)).abs() < 1e-6,
        "canonical max_hydro_19 must match hydropathy profile peak"
    );
    assert!(
        (max_hydropathy_window_19(&with_x_in_peak) - profile_max(&with_x_in_peak)).abs() < 1e-6,
        "with_x_in_peak must score X as 0.0 in place matching hydropathy_window_19_at"
    );
    assert!(
        max_hydropathy_window_19(&with_x_in_peak) < max_hydropathy_window_19(&canonical),
        "replacing hydrophobic I (+4.5) with X (0.0) in the peak must dilute rather than splice around it"
    );
    assert!(
        (max_hydropathy_window_19(&canonical) - max_hydropathy_window_19(&with_x_late)).abs()
            < 1e-6
    );

    // Disjoint hydrophobic runs separated by 15 unknown X residues must NOT splice into +4.50
    let disjoint_i_x_i = parse_seq("IIIIIIIIIXXXXXXXXXXXXXXXIIIIIIIIII");
    let h_disjoint = max_hydropathy_window_19(&disjoint_i_x_i);
    let expected_disjoint = (10.0 * 4.5_f32) / 19.0;
    assert!(
        (h_disjoint - expected_disjoint).abs() < 1e-5,
        "I_9 X_15 I_10 must score {expected_disjoint:.6}, not +4.50 (got {h_disjoint})"
    );
    assert!(
        (h_disjoint - profile_max(&disjoint_i_x_i)).abs() < 1e-6,
        "disjoint I_9 X_15 I_10 must match compute_hydropathy_window_19_profile peak"
    );

    let b_canon =
        RawSeqBiophys::from_polypeptide(crate::types::PolypeptideSlice::full_length(&canonical));
    let b_peak = RawSeqBiophys::from_polypeptide(crate::types::PolypeptideSlice::full_length(
        &with_x_in_peak,
    ));
    let b_late =
        RawSeqBiophys::from_polypeptide(crate::types::PolypeptideSlice::full_length(&with_x_late));
    assert!(b_peak.max_hydro_19_q < b_canon.max_hydro_19_q);
    assert_eq!(b_canon.max_hydro_19_q, b_late.max_hydro_19_q);
    assert_eq!(b_canon.pi_q, b_late.pi_q);
    assert_eq!(b_canon.gravy_q, b_late.gravy_q);

    // Fused RawSeqBiophys path must also agree with standalone max_hydropathy_window_19 on I_9 X_15 I_10
    let b_disjoint = RawSeqBiophys::from_polypeptide(crate::types::PolypeptideSlice::full_length(
        &disjoint_i_x_i,
    ));
    assert_eq!(
        b_disjoint.max_hydro_19_q,
        crate::biophysics::quantize_hydropathy_i8(h_disjoint)
    );
}

#[test]
fn test_member_mw_deca_da_lut_and_inline_round_bit_identity() {
    for q in 0..=u8::MAX {
        let mean_mass = 57.0 + (f32::from(q) / 1.95);
        for seq_len in [
            0u16,
            1,
            2,
            15,
            64,
            127,
            255,
            512,
            1024,
            4096,
            16384,
            u16::MAX,
        ] {
            let expected = if seq_len == 0 {
                0u16
            } else {
                let mw = TERMINAL_WATER_MASS_DA + f32::from(seq_len) * mean_mass;
                #[expect(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss,
                    reason = "clamped to [0.0, 65535.0] in reference test"
                )]
                {
                    (mw * 0.1).round().clamp(0.0, f32::from(u16::MAX)) as u16
                }
            };
            assert_eq!(member_mw_deca_da(seq_len, q), expected);
        }
    }
}

#[test]
fn test_cluster_biophys_zone_bounds_and_contains_member() {
    let min_raw = RawSeqBiophys {
        pi_q: 11,
        gravy_q: -42,
        charge_q: -17,
        entropy_q: 88,
        ai_q: 33,
        cys: 2,
        pro: 4,
        trp_tyr: 3,
        aromatic_pct_q: 19,
        fcr_q: 27,
        a280_q: 54,
        max_hydro_19_q: -9,
        topology_q: crate::types::pack_topology_q(1, 0, false),
        longest_idr: 20,
    };
    let max_raw = RawSeqBiophys {
        pi_q: 211,
        gravy_q: 64,
        charge_q: 35,
        entropy_q: 199,
        ai_q: 144,
        cys: 12,
        pro: 18,
        trp_tyr: 15,
        aromatic_pct_q: 95,
        fcr_q: 110,
        a280_q: 180,
        max_hydro_19_q: 72,
        topology_q: crate::types::pack_topology_q(3, 2, true),
        longest_idr: 45,
    };
    let zone = ClusterBiophysZone::from_bounds(&min_raw, &max_raw, 7, 43, 1200, 4800, 105);
    assert_eq!(
        zone.min_cols[BiophysicsColumnId::IsoelectricPoint.as_usize()],
        11
    );
    assert_eq!(
        zone.max_cols[BiophysicsColumnId::IsoelectricPoint.as_usize()],
        211
    );
    assert_eq!(
        zone.min_cols[BiophysicsColumnId::Gravy.as_usize()],
        i8_to_u8_biased(-42)
    );
    assert_eq!(
        zone.max_cols[BiophysicsColumnId::Gravy.as_usize()],
        i8_to_u8_biased(64)
    );
    assert_eq!(zone.min_cols[BiophysicsColumnId::CysPct.as_usize()], 7);
    assert_eq!(zone.max_cols[BiophysicsColumnId::CysPct.as_usize()], 43);
    assert_eq!(
        zone.min_cols[BiophysicsColumnId::Topology.as_usize()],
        crate::types::pack_topology_q(1, 0, false)
    );
    assert_eq!(
        zone.max_cols[BiophysicsColumnId::Topology.as_usize()],
        crate::types::pack_topology_q(3, 2, true)
    );
    assert_eq!(zone.min_cols[BiophysicsColumnId::LongestIdr.as_usize()], 20);
    assert_eq!(zone.max_cols[BiophysicsColumnId::LongestIdr.as_usize()], 45);
}

#[test]
fn test_soa_biophys_evaluate_chunk64_masked_parity() {
    use crate::types::RawBiophysColumnDesc;

    let num_seqs = 64usize;
    let hdr_len = core::mem::size_of::<RawSoaBiophysHeader>();
    let col_stride = 64usize;
    let zones_off = hdr_len + BiophysicsColumnId::COUNT * col_stride;
    let n_bits_off = crate::types::soa_intact_n_term_bits_offset(num_seqs, 0, 0);
    let c_bits_off = crate::types::soa_intact_c_term_bits_offset(num_seqs, 0, 0);
    let cz_off = crate::types::soa_cluster_termini_zones_offset(num_seqs, 0, 0);
    let total_len = cz_off + crate::types::aligned_cluster_termini_zones_byte_len(0);
    let mut aligned = vec![bytemuck::Zeroable::zeroed(); total_len.div_ceil(hdr_len)];
    let _: &[RawSoaBiophysHeader] = &aligned;
    let buf: &mut [u8] = &mut bytemuck::cast_slice_mut(&mut aligned)[..total_len];
    let mut columns = [RawBiophysColumnDesc::default(); BiophysicsColumnId::COUNT];
    for (i, desc) in columns.iter_mut().enumerate() {
        desc.column_id = u8::try_from(i).expect("fits");
        desc.offset = (hdr_len + i * col_stride) as u64;
        desc.byte_len = u32::try_from(num_seqs).expect("fits");
    }
    let hdr = RawSoaBiophysHeader {
        magic: PVSOA_BIOPHYS_MAGIC,
        num_seqs: num_seqs as u64,
        num_multi_clusters: 0,
        zones_offset: zones_off as u64,
        columns,
        intact_n_term_bits_offset: n_bits_off as u64,
        intact_c_term_bits_offset: c_bits_off as u64,
        cluster_termini_zones_offset: cz_off as u64,
        biophys_algo_fingerprint: crate::types::CURRENT_BIOPHYS_ALGO_FINGERPRINT,
    };
    buf[..hdr_len].copy_from_slice(bytemuck::bytes_of(&hdr));

    // Populate IsoelectricPoint (col 0) and MeanResidueMass (col 13)
    let pi_off = hdr_len;
    let mass_off = hdr_len + (BiophysicsColumnId::MeanResidueMass as usize) * col_stride;
    let mut seq_lens = vec![0u16; num_seqs];
    for k in 0..num_seqs {
        buf[pi_off + k] = u8::try_from((k * 3) % 256).expect("fits");
        buf[mass_off + k] = u8::try_from((k * 5) % 256).expect("fits");
        seq_lens[k] = u16::try_from(80 + k * 4).expect("fits");
    }

    let soa = SoaBiophysView::from_bytes(buf, num_seqs, 0).expect("valid SoaBiophysView");
    let preds = [
        CompiledBiophysPredicate::from_predicate(BiophysicsMetric::IsoelectricPoint, |pi| {
            (4.0..=9.0).contains(&pi)
        }),
        CompiledBiophysPredicate::from_predicate(BiophysicsMetric::MolecularWeightDa, |mw| {
            (12_000.0..=28_000.0).contains(&mw)
        }),
    ];

    let unmasked = soa.evaluate_chunk64(&preds, &seq_lens, 0, num_seqs);
    for active_mask in [
        0u64,
        u64::MAX,
        0x5555_5555_5555_5555,
        0x0000_FFFF_00FF_0F0F,
        1u64 << 37,
    ] {
        let masked = soa.evaluate_chunk64_masked(&preds, &seq_lens, 0, num_seqs, active_mask);
        assert_eq!(masked, unmasked & active_mask);
    }

    let dto =
        BiophysicsSummaryDto::from_soa_quantized(&soa, 0, seq_lens[0]).expect("in-bounds seq_idx");
    assert!((dto.pi - 2.0).abs() < 1e-5);
    assert!(dto.mw_da > 0.0);
    assert!(BiophysicsSummaryDto::from_soa_quantized(&soa, num_seqs, 100).is_none());
    let empty_dto = BiophysicsSummaryDto::from_soa_quantized(&soa, 0, 0).expect("empty seq");
    assert!((empty_dto.pi - 7.0).abs() < 1e-5);
    assert!(empty_dto.mw_da.abs() < 1e-5);
}

#[test]
fn test_eval_terminal_biophysics_packed_and_subwindow_parity_all_bit_alignments() {
    use crate::packed::pack_residues_5bit;

    let empty = eval_terminal_biophysics_packed(
        &[],
        0,
        TerminusKind::NTerm,
        24,
        SequenceTermini::BOTH_INTACT,
    );
    assert_eq!(empty, TerminalBiophysMetrics::default());

    let mut seq = Vec::with_capacity(140);
    for i in 0..140usize {
        let code = u8::try_from((i * 7 + 3) % 21).expect("0..21 fits in u8");
        seq.push(Residue::from_u8(code).expect("valid residue"));
    }

    for len in 1..=140usize {
        let sub_seq = &seq[..len];
        let packed = pack_residues_5bit(sub_seq);
        for w in [8u8, 9, 13, 16, 19, 24, 31, 32, 47, 64] {
            for terminus in [TerminusKind::NTerm, TerminusKind::CTerm] {
                let from_packed = eval_terminal_biophysics_packed(
                    &packed,
                    len,
                    terminus,
                    w,
                    SequenceTermini::BOTH_INTACT,
                );
                let from_res = eval_terminal_biophysics_residues(
                    sub_seq,
                    terminus,
                    w,
                    SequenceTermini::BOTH_INTACT,
                );
                assert_eq!(
                    from_packed.gravy.to_bits(),
                    from_res.gravy.to_bits(),
                    "gravy bit mismatch at len={len}, w={w}, terminus={terminus:?}"
                );
                assert_eq!(
                    from_packed.net_charge_ph74.to_bits(),
                    from_res.net_charge_ph74.to_bits(),
                    "charge bit mismatch at len={len}, w={w}, terminus={terminus:?}"
                );
            }
        }
    }

    // Verify PackedSubwindowSlice across arbitrary sub-chain offsets (`start_0based in 0..16`)
    let full_packed = pack_residues_5bit(&seq);
    for start in 0..16usize {
        for slice_len in [1usize, 7, 8, 15, 24, 37, 64, 95] {
            if start + slice_len > seq.len() {
                continue;
            }
            let slice_res = &seq[start..start + slice_len];
            for w in [8u8, 16, 24, 40, 64] {
                for terminus in [TerminusKind::NTerm, TerminusKind::CTerm] {
                    let got = eval_terminal_biophysics_subwindow(
                        PackedSubwindowSlice {
                            packed_seq: &full_packed,
                            chain_len: seq.len(),
                            start_0based: start,
                            slice_len,
                        },
                        terminus,
                        w,
                        SequenceTermini::BOTH_INTACT,
                    );
                    let expected = eval_terminal_biophysics_residues(
                        slice_res,
                        terminus,
                        w,
                        SequenceTermini::BOTH_INTACT,
                    );
                    assert_eq!(got.gravy.to_bits(), expected.gravy.to_bits());
                    assert_eq!(
                        got.net_charge_ph74.to_bits(),
                        expected.net_charge_ph74.to_bits()
                    );
                }
            }
        }
    }

    // Verify whole-chain equivalence when W >= L on a purely canonical sequence
    let canon_seq: Vec<Residue> = b"MKKLLFAIPLVVPFYSHSTMEVKDDEERRK"
        .iter()
        .filter_map(|&b| Residue::from_ascii(b))
        .collect();
    let canon_packed = pack_residues_5bit(&canon_seq);
    let comp = AaComposition::from_residues(&canon_seq);
    for terminus in [TerminusKind::NTerm, TerminusKind::CTerm] {
        let full_win = eval_terminal_biophysics_packed(
            &canon_packed,
            canon_seq.len(),
            terminus,
            64,
            SequenceTermini::BOTH_INTACT,
        );
        assert!((full_win.gravy - comp.gravy()).abs() < 1e-6);
        assert!((full_win.net_charge_ph74 - comp.net_charge_ph74()).abs() < 1e-5);
    }
}

#[test]
fn test_guruprasad_1990_dipeptide_instability_anagram_sensitivity_and_18x_1i_hydropathy() {
    use crate::packed::pack_residues_5bit;

    // Two anagrams with identical amino acid composition (5 M, 5 H, 5 G, 5 A) but distinct dipeptide orderings:
    // `anagram_unstable` alternates M-H (DIWV[M][H] = 58.28) and G-A (DIWV[G][A] = -7.49),
    // while `anagram_grouped` groups MMMMMHHHHHGGGGGAAAAA.
    let anagram_unstable = parse_seq("MHMHMHMHMHGAGAGAGAGA");
    let anagram_grouped = parse_seq("MMMMMHHHHHGGGGGAAAAA");
    let comp_u = AaComposition::from_residues(&anagram_unstable);
    let comp_g = AaComposition::from_residues(&anagram_grouped);
    assert_eq!(comp_u, comp_g);
    assert!((comp_u.instability_index() - comp_g.instability_index()).abs() < 1e-6);

    let ii_unstable = instability_index_residues(&anagram_unstable);
    let ii_grouped = instability_index_residues(&anagram_grouped);
    assert!(
        (ii_unstable - ii_grouped).abs() > 10.0,
        "Anagrams with distinct dipeptide orderings must produce distinct Guruprasad instability indices: {ii_unstable} vs {ii_grouped}"
    );

    let packed_u = pack_residues_5bit(&anagram_unstable);
    let packed_g = pack_residues_5bit(&anagram_grouped);
    assert!(
        (instability_index_packed_5bit(&packed_u, anagram_unstable.len()) - ii_unstable).abs()
            < 1e-5
    );
    assert!(
        (instability_index_packed_5bit(&packed_g, anagram_grouped.len()) - ii_grouped).abs() < 1e-5
    );

    // 18-X + 1-I window (length 19) must divide by 190.0 (yielding 4.5 / 19.0) rather than 4.5.
    let win_18x_1i = parse_seq("XXXXXXXXXIXXXXXXXXX");
    assert_eq!(win_18x_1i.len(), 19);
    let h_at = hydropathy_window_19_at(&win_18x_1i, 9);
    let expected = 4.5_f32 / 19.0_f32;
    assert!(
        (h_at - expected).abs() < 1e-6,
        "Expected 18-X + 1-I window hydropathy to be 4.5 / 19.0 ({expected}), got {h_at}"
    );
    let prof = compute_hydropathy_window_19_profile(&win_18x_1i);
    assert_eq!(prof.len(), 19);
    for &v in &prof {
        assert!((v - expected).abs() < 1e-6);
    }
}

#[test]
fn test_count_tm_helices_19_residues_and_packed_parity() {
    use crate::packed::pack_residues_5bit;
    use crate::types::{PolypeptideSlice, SequenceTermini};

    // 1. Short peptide (< 19 aa) even if pure Isoleucine -> 0 TM helices
    let short_tm = parse_seq("IIIIIIIIIIIIIIIIII");
    assert_eq!(short_tm.len(), 18);
    assert_eq!(
        count_tm_helices_19(PolypeptideSlice::full_length(&short_tm)),
        0
    );
    let short_packed = pack_residues_5bit(&short_tm);
    assert_eq!(
        count_tm_helices_19_packed(PackedTopologyInput::with_termini(
            &short_packed,
            short_tm.len(),
            SequenceTermini::BOTH_INTACT,
        )),
        0
    );
    let raw_short = RawSeqBiophys::from_polypeptide(PolypeptideSlice::full_length(&short_tm));
    let dto_short_q = BiophysicsSummaryDto::from_raw_seq_biophys_quantized(raw_short, 113, 0, 18);
    assert_eq!(dto_short_q.tm_helices, 0);

    // 2. Soluble cytosolic sequence -> 0 TM helices
    let soluble = parse_seq("ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY");
    assert_eq!(
        count_tm_helices_19(PolypeptideSlice::full_length(&soluble)),
        0
    );
    let sol_packed = pack_residues_5bit(&soluble);
    assert_eq!(
        count_tm_helices_19_packed(PackedTopologyInput::with_termini(
            &sol_packed,
            soluble.len(),
            SequenceTermini::BOTH_INTACT,
        )),
        0
    );
    assert_eq!(
        BiophysicsSummaryDto::from_polypeptide(PolypeptideSlice::full_length(&soluble)).tm_helices,
        0
    );

    // 3. Single-pass 24-residue hydrophobic stretch (overlapping 19-windows in one TM segment) -> 1 TM helix
    let single_tm = parse_seq("DDDDDILVAFILVAFILVAFILVAFVVVVVKKKKK");
    assert_eq!(
        count_tm_helices_19(PolypeptideSlice::full_length(&single_tm)),
        1
    );
    let single_packed = pack_residues_5bit(&single_tm);
    assert_eq!(
        count_tm_helices_19_packed(PackedTopologyInput::with_termini(
            &single_packed,
            single_tm.len(),
            SequenceTermini::BOTH_INTACT,
        )),
        1
    );
    assert_eq!(
        BiophysicsSummaryDto::from_polypeptide(PolypeptideSlice::full_length(&single_tm))
            .tm_helices,
        1
    );

    // 4. Multi-pass (3 TM segments separated by hydrophilic loops) -> 3 TM helices
    let multi_tm = parse_seq(
        "DDDDKILVAFILVAFILVAFILVAFDDDDKLVFIALVFIALVFIALVFIADDDDKVFILAVFILAVFILAVFILADDDD",
    );
    assert_eq!(
        count_tm_helices_19(PolypeptideSlice::full_length(&multi_tm)),
        3
    );
    let multi_packed = pack_residues_5bit(&multi_tm);
    assert_eq!(
        count_tm_helices_19_packed(PackedTopologyInput::with_termini(
            &multi_packed,
            multi_tm.len(),
            SequenceTermini::BOTH_INTACT,
        )),
        3
    );
    let multi_dto =
        BiophysicsSummaryDto::from_polypeptide(PolypeptideSlice::full_length(&multi_tm));
    assert_eq!(multi_dto.tm_helices, 3);
}

#[test]
fn test_signal_peptide_coiled_coils_longest_idr_and_topology_zone_pruning() {
    use crate::packed::pack_residues_5bit;
    use crate::types::SequenceTermini;

    // 1. Signal peptide followed by soluble mature chain:
    let sp_soluble = parse_seq("MKKLLLLLLLLLLLLSSAQADDDDDKKKKKEEEEERRRRRQQQQQNNNNN");
    assert!(sp_soluble.len() >= 35);
    let sp_packed = pack_residues_5bit(&sp_soluble);
    let cleav_res = signal_peptide_cleavage_pos(full(&sp_soluble));
    let cleav_pck = signal_peptide_cleavage_pos_packed(&sp_packed, sp_soluble.len());
    assert_eq!(cleav_res, Some(20));
    assert_eq!(cleav_res, cleav_pck);
    assert_eq!(
        signal_peptide_cleavage_pos(PolypeptideSlice::cropped(&sp_soluble)),
        None
    );
    assert_eq!(count_tm_helices_19(full(&sp_soluble)), 0);
    assert_eq!(
        count_tm_helices_19_packed(PackedTopologyInput::with_termini(
            &sp_packed,
            sp_soluble.len(),
            SequenceTermini::BOTH_INTACT,
        )),
        0
    );
    let topo_sp = eval_construct_topology_residues(full(&sp_soluble));
    assert!(topo_sp.has_signal_peptide);
    assert_eq!(topo_sp.signal_peptide_end, 20);
    assert_eq!(topo_sp.tm_helices, 0);
    assert_eq!(
        topo_sp,
        eval_construct_topology_packed(PackedTopologyInput::with_termini(
            &sp_packed,
            sp_soluble.len(),
            SequenceTermini::BOTH_INTACT,
        ))
    );

    // 1b. von Heijne [-3, -1] weight matrix peak selection & P1' != Pro inhibition:
    let sp_competing = parse_seq("MKKLLLLLLLLLLLSTPAQADDDDDKKKKKEEEEERRRRRQQQQQ");
    let sp_competing_packed = pack_residues_5bit(&sp_competing);
    assert_eq!(signal_peptide_cleavage_pos(full(&sp_competing)), Some(20));
    assert_eq!(
        signal_peptide_cleavage_pos_packed(&sp_competing_packed, sp_competing.len()),
        Some(20)
    );
    let sp_pro_blocked = parse_seq("MKKLLLLLLLLLLLLFFAXAPPPPPDDDDDKKKKKEEEEERRRRR");
    assert_eq!(signal_peptide_cleavage_pos(full(&sp_pro_blocked)), None);
    let sp_long_euk = parse_seq("MRRAAAVVVAAAGGGLLLLLLLLLLLLSSPAQADDDDDKKKKKEEEEERRRRR");
    let sp_long_packed = pack_residues_5bit(&sp_long_euk);
    assert_eq!(signal_peptide_cleavage_pos(full(&sp_long_euk)), Some(33));
    assert_eq!(
        signal_peptide_cleavage_pos_packed(&sp_long_packed, sp_long_euk.len()),
        Some(33)
    );

    // 2. N-terminal TM anchor (22-aa hydrophobic stretch without (-3,-1) small-neutral cleavage):
    let n_anchor = parse_seq("MKKILVLFILVLFILVLFILVLFLLDDDDDKKKKKEEEEERRRRR");
    assert_eq!(signal_peptide_cleavage_pos(full(&n_anchor)), None);
    assert_eq!(count_tm_helices_19(full(&n_anchor)), 1);

    // 3. Canonical GCN4-like leucine-zipper heptad repeat (4 heptads = 28 aa of LKELEKL):
    let cc_seq = parse_seq("AAALKELEKLLKELEKLLKELEKLLKELEKLLKELEKLAAA");
    let cc_packed = pack_residues_5bit(&cc_seq);
    assert_eq!(count_coiled_coils_28(&cc_seq), 1);
    assert_eq!(
        count_coiled_coils_28_packed(PackedTopologyInput::with_termini(
            &cc_packed,
            cc_seq.len(),
            SequenceTermini::NONE,
        )),
        1
    );

    // 4. Low-complexity poly-GS IDR linker (30 residues of GSGS...) flanked by high-complexity globular regions:
    let idr_seq =
        parse_seq("ACDEFGHIKLMNPQRSTVWYGSGSGSGSGSGSGSGSGSGSGSGSGSGSGSACDEFGHIKLMNPQRSTVWY");
    let idr_packed = pack_residues_5bit(&idr_seq);
    let idr_len = longest_idr_seg20(full(&idr_seq));
    assert!(idr_len >= 30, "expected longest_idr >= 30, got {idr_len}");
    assert_eq!(
        idr_len,
        longest_idr_seg20_packed(PackedTopologyInput::with_termini(
            &idr_packed,
            idr_seq.len(),
            SequenceTermini::BOTH_INTACT,
        ))
    );
}

#[test]
fn test_topology_component_mask_zone_pruning_soundness() {
    // 5. Component-wise TopologyComponentMask zone pruning soundness:
    // Member A: (tm=2, cc=0, sp=true), Member B: (tm=0, cc=2, sp=false)
    // Component-wise min = (tm=0, cc=0, sp=false), max = (tm=2, cc=2, sp=true).
    // Even if a naive scalar range checked byte values, TopologyComponentMask evaluates all 3 bitfields independently.
    let z_lo = crate::types::pack_topology_q(0, 0, false);
    let z_hi = crate::types::pack_topology_q(2, 2, true);
    let mask_soluble = TopologyComponentMask {
        tm_mask16: 1 << 0,
        cc_mask8: 1 << 0,
        sp_mask2: 1 << 0,
        require_sp_or_tm: false,
    };
    assert_eq!(
        mask_soluble.evaluate_zone_bounds(z_lo, z_hi),
        ZoneMatch::SomeMayMatch
    );
    let mask_tm5 = TopologyComponentMask {
        tm_mask16: 1 << 5,
        ..TopologyComponentMask::ALL
    };
    assert_eq!(
        mask_tm5.evaluate_zone_bounds(z_lo, z_hi),
        ZoneMatch::NoneMatch
    );
    let mask_tm_le2 = TopologyComponentMask {
        tm_mask16: 0b111,
        cc_mask8: 0b111,
        ..TopologyComponentMask::ALL
    };
    assert_eq!(
        mask_tm_le2.evaluate_zone_bounds(z_lo, z_hi),
        ZoneMatch::AllMatch
    );
}

#[test]
fn test_topology_component_mask_require_sp_or_tm_zone_bounds() {
    let z_zero = crate::types::pack_topology_q(0, 0, false);
    let z_cc_only = crate::types::pack_topology_q(0, 3, false);
    let z_hi = crate::types::pack_topology_q(2, 2, true);
    let z_sp_all = crate::types::pack_topology_q(0, 0, true);
    let z_tm_all = crate::types::pack_topology_q(1, 0, false);
    assert_eq!(
        TopologyComponentMask::REQUIRE_SP_OR_TM.evaluate_zone_bounds(z_zero, z_cc_only),
        ZoneMatch::NoneMatch
    );
    assert_eq!(
        TopologyComponentMask::REQUIRE_SP_OR_TM.evaluate_zone_bounds(z_zero, z_hi),
        ZoneMatch::SomeMayMatch
    );
    assert_eq!(
        TopologyComponentMask::REQUIRE_SP_OR_TM.evaluate_zone_bounds(z_sp_all, z_hi),
        ZoneMatch::AllMatch
    );
    assert_eq!(
        TopologyComponentMask::REQUIRE_SP_OR_TM.evaluate_zone_bounds(z_tm_all, z_hi),
        ZoneMatch::AllMatch
    );
    // Intersecting `REQUIRE_SP_OR_TM` with `sp == false` algebraically simplifies to `tm >= 1 && !sp`:
    let no_sp = TopologyComponentMask {
        sp_mask2: 0b01,
        ..TopologyComponentMask::ALL
    };
    let simplified = TopologyComponentMask::REQUIRE_SP_OR_TM.intersect(no_sp);
    assert!(!simplified.require_sp_or_tm);
    assert_eq!(simplified.tm_mask16, !1u16);
    assert_eq!(simplified.sp_mask2, 0b01);
}

#[test]
fn test_lupas96_core_weighted_coiled_coil_and_harbury_oligomer_stutter_crop() {
    use crate::packed::pack_residues_5bit;
    use crate::types::SequenceTermini;

    // 1. Canonical GCN4 leucine zipper (P03069, 32 aa) -> 1 coiled coil, ParallelDimer (N at a):
    let gcn4 = parse_seq("MKQLEDKVEELLSKNYHLENEVARLKKLVGER");
    let gcn4_packed = pack_residues_5bit(&gcn4);
    assert_eq!(count_coiled_coils_28(&gcn4), 1);
    assert_eq!(
        count_coiled_coils_28_packed(PackedTopologyInput::with_termini(
            &gcn4_packed,
            gcn4.len(),
            SequenceTermini::NONE,
        )),
        1
    );

    // 2. Non-leucine Tropomyosin (P09493, aa 92..126, zero Leucines at a/d, buried N switch at a):
    let tpm1 = parse_seq("RRIQLVEEELDRAQERLATALQKLEEAEKAADESER");
    let tpm1_packed = pack_residues_5bit(&tpm1);
    assert_eq!(count_coiled_coils_28(&tpm1), 1);
    assert_eq!(
        count_coiled_coils_28_packed(PackedTopologyInput::with_termini(
            &tpm1_packed,
            tpm1.len(),
            SequenceTermini::NONE,
        )),
        1
    );

    // 3. Monomeric Alanine-core charged single alpha-helices ((AEEAKKE)_4, (AEEEKKE)_4),
    // coreless N/A or N/C acidic repeats ((NEEAEEE)_4, (NEECEEE)_4), and transmembrane helices
    // MUST score 0 coiled coils under Lupas (1996) 2.5x core weighting:
    let sah_ala_1 = parse_seq("AEEAKKEAEEAKKEAEEAKKEAEEAKKEAEEAKKE");
    let sah_ala_2 = parse_seq("AEEEKKEAEEEKKEAEEEKKEAEEEKKEAEEEKKE");
    let sah_na = parse_seq("NEEAEEENEEAEEENEEAEEENEEAEEENEEAEEE");
    let sah_nc = parse_seq("NEECEEENEECEEENEECEEENEECEEENEECEEE");
    let tm_helix = parse_seq("LVILFAVIGVLLFIVPALIVFLAVLIFV");
    for (idx, neg) in [&sah_ala_1, &sah_ala_2, &sah_na, &sah_nc, &tm_helix]
        .into_iter()
        .enumerate()
    {
        let pck = pack_residues_5bit(neg);
        assert_eq!(count_coiled_coils_28(neg), 0, "failed on neg={idx}");
        assert_eq!(
            count_coiled_coils_28_packed(PackedTopologyInput::with_termini(
                &pck,
                neg.len(),
                SequenceTermini::NONE,
            )),
            0,
            "failed packed on neg={idx}"
        );
    }
}

#[test]
fn test_harbury_oligomer_stutter_and_idr_retention() {
    // 4. Harbury (1993) oligomer state classification (ParallelDimer vs Trimer vs Tetramer):
    // ParallelDimer: I at a, L at d ((IEKLKKE)_4)
    let dimer_seq = parse_seq("IEKLKKEIEKLKKEIEKLKKEIEKLKKE");
    let dimer_crop =
        compute_soluble_core_crop(crate::types::PolypeptideSlice::full_length(&dimer_seq));
    let dimer_cc = dimer_crop
        .topology_spans
        .iter()
        .find(|s| s.kind == TopologySpanKind::CoiledCoil)
        .expect("expected CoiledCoil span on dimer_seq");
    assert_eq!(dimer_cc.heptad_stutters, Some(0));

    // Coiled-coil span detection on I/I and L/I heptads (Harbury oligomer classification retired; INV-WD-CC-5)
    let trimer_seq = parse_seq("IEKIKKEIEKIKKEIEKIKKEIEKIKKE");
    let trimer_crop =
        compute_soluble_core_crop(crate::types::PolypeptideSlice::full_length(&trimer_seq));
    assert!(
        trimer_crop
            .topology_spans
            .iter()
            .any(|s| s.kind == TopologySpanKind::CoiledCoil)
    );

    let tetramer_seq = parse_seq("LEKIKKELEKIKKELEKIKKELEKIKKE");
    let tetramer_crop =
        compute_soluble_core_crop(crate::types::PolypeptideSlice::full_length(&tetramer_seq));
    assert!(
        tetramer_crop
            .topology_spans
            .iter()
            .any(|s| s.kind == TopologySpanKind::CoiledCoil)
    );

    // 5. Internal +4 heptad stutter shift detection (`heptad_stutters >= 1`):
    // 4 heptads of IEKLKKE + 4-residue stutter insert (IEKL) + 6 heptads of IEKLKKE
    let stutter_seq =
        parse_seq("IEKLKKEIEKLKKEIEKLKKEIEKLKKEIEKLIEKLKKEIEKLKKEIEKLKKEIEKLKKEIEKLKKEIEKLKKE");
    let stutter_crop =
        compute_soluble_core_crop(crate::types::PolypeptideSlice::full_length(&stutter_seq));
    let stutter_cc = stutter_crop
        .topology_spans
        .iter()
        .find(|s| s.kind == TopologySpanKind::CoiledCoil)
        .expect("expected merged CoiledCoil span across +4 stutter");
    assert!(
        stutter_cc.heptad_stutters.unwrap_or(0) >= 1,
        "expected >= 1 heptad stutter shift, got {:?}",
        stutter_cc.heptad_stutters
    );

    // 6. Universal 1D IDR Abstention + Coiled-Coil retention (`INV-CC-SOLUBLE-CORE-PROTECT-3`):
    // Without 3D coordinates, 1D `compute_soluble_core_crop` abstains on `LowComplexityIdr` tails
    // (`1..=92`, `crop_applied == false`) while still annotating `CoiledCoil` topology spans.
    let gs_cc_glob = parse_seq(
        "PGPGPGPGPGPGPGPGPGPGPGIEKLKKEIEKLKKEIEKLKKEIEKLKKEIEKLKKEACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQR",
    );
    let crop = compute_soluble_core_crop(crate::types::PolypeptideSlice::full_length(&gs_cc_glob));
    assert_eq!(
        crop.recommended_span,
        crate::types::ConstructSpan1::from_raw_1based(
            1,
            u16::try_from(gs_cc_glob.len()).expect("fits")
        )
    );
    assert!(!crop.crop_applied);
    assert!(
        crop.rationale
            .iter()
            .any(|r| r.contains("Retained intact coiled-coil heptad domain"))
    );
}

#[test]
fn idr_total_interval_subtraction_against_coiled_coil_and_tm_spans() {
    use crate::prosite::scan_sequence_motifs;

    // 1. FLZ1 & FLZ13 C4 ZnF motif recognition remains intact after polar_sticker retirement
    let flz1 = parse_seq(
        "MELSSRKPYFIEEEEEENLASSLSEMEAGFSGNNNNSNNHGNPQNGVVSSSRFSYGRLNS\
         LRNSQSYYYNQYSVSSPRSVVSGRFHDFRFDIQQPHFLDSCFLCKKPLGDNRDIYMYRGD\
         TPFCSEECRQEQIERDEAKEKKQNLSHSVKSAMRRKEQSSPTRSRDYAFHNGTVAAA",
    );
    let flz1_motifs = scan_sequence_motifs(full(&flz1), None, false);
    assert!(
        flz1_motifs.iter().any(|m| m.id == "gata_zinc_finger"),
        "expected C4 ZnF motif match on FLZ1, got {flz1_motifs:?}"
    );

    let flz13 = parse_seq(
        "MILSKRPHLMIRKLSEMLVPRSRSAAIKPEEYTASPRSPLDLNFPSPVHSKRFGSGGVGL\
         GIVAALEETSNGINRHDPVRYSGRFRCPEIDLSDEEYTYVTSPNGPTKVYYNDDGFELSE\
         NDYRRVHKPMVTVDEPPVIERQSVRGPTEFLSSCCLCKKKLQGKDIYMYKGEMGFCSAEC\
         RSVQIMNDERQEQCKTQVSRNADVLSSPYAAGQRLSAGVFVF",
    );
    let flz13_motifs = scan_sequence_motifs(full(&flz13), None, false);
    assert!(
        flz13_motifs.iter().any(|m| m.id == "gata_zinc_finger"),
        "expected C4 ZnF motif match on FLZ13, got {flz13_motifs:?}"
    );

    // 2. GCN4 low-entropy heptad coiled-coil & human alpha-tropomyosin (TPM1_HUMAN, 284 aa):
    // total interval subtraction against CoiledCoil => longest_idr == 0
    let gcn4 = parse_seq("IEKLKKEIEKLKKEIEKLKKEIEKLKKEIEKLKKE");
    let gcn4_crop = compute_soluble_core_crop(full(&gcn4));
    assert_eq!(
        gcn4_crop.max_idr_span_len(),
        0,
        "expected GCN4 coiled-coil longest_idr == 0, got {:?}",
        gcn4_crop.topology_spans
    );

    let tpm1 = parse_seq(
        "MDAIKKKMQMLKLDKENALDRAEQAEADKKAAEDRSKQLEDELVSLQKKLKGTEDELDKY\
         SEALKDAQEKLELAEKKATDAEADVASLNRRIQLVEEELDRAQERLATALQKLEEAEKAA\
         DESERGMKVIESRAQKDEEKMEIQEIQLKEAKHIAEDADRKYEEVARKLVIIESDLERAE\
         ERAELSEGKCAELEEEIKTVTNNLKSLEAQAEKYSQKEDRYEEEIKVLSDKLKEAETRAE\
         FAERSVTKLEKSIDDLEDELYAQKLKYKAISEELDHALNDMTSI",
    );
    let tpm1_crop = compute_soluble_core_crop(full(&tpm1));
    assert_eq!(
        tpm1_crop.max_idr_span_len(),
        0,
        "expected TPM1_HUMAN tropomyosin coiled-coil longest_idr == 0, got {:?}",
        tpm1_crop.topology_spans
    );

    // 3. Poly-Ile transmembrane helix: longest_idr == 0
    let poly_tm = parse_seq("MKIIIIIIIIIIIIIIIIIIIIIIKRSTVWY");
    let poly_tm_crop = compute_soluble_core_crop(full(&poly_tm));
    assert_eq!(poly_tm_crop.max_idr_span_len(), 0);

    // 4. Straddling exclusion split: 36-aa TOP-IDP25 IDR + 35-aa coiled-coil + 36-aa TOP-IDP25 IDR
    let straddle = parse_seq(
        "PPGPGGSSQQEEPPGPGGSSQQEEPPGPGGSSQQEEIEKLKKEIEKLKKEIEKLKKEIEKLKKEIEKLKKEPPGPGGSSQQEEPPGPGGSSQQEEPPGPGGSSQQEE",
    );
    let straddle_crop = compute_soluble_core_crop(full(&straddle));
    let idrs: Vec<(u16, u16)> = straddle_crop
        .topology_spans
        .iter()
        .filter(|s| s.kind == TopologySpanKind::LowComplexityIdr)
        .map(|s| (s.span.start_1based(), s.span.end_1based()))
        .collect();
    let ccs: Vec<(u16, u16)> = straddle_crop
        .topology_spans
        .iter()
        .filter(|s| s.kind == TopologySpanKind::CoiledCoil)
        .map(|s| (s.span.start_1based(), s.span.end_1based()))
        .collect();
    assert!(!ccs.is_empty(), "expected central CoiledCoil span");
    assert_eq!(
        idrs.len(),
        2,
        "expected straddling TOP-IDP25 IDR to split into 2 non-overlapping fragments around CoiledCoil, got {idrs:?} vs {ccs:?}"
    );
    for &(is, ie) in &idrs {
        for &(cs, ce) in &ccs {
            assert!(
                ie < cs || is > ce,
                "IDR fragment {is}..={ie} must not overlap CoiledCoil {cs}..={ce}"
            );
        }
    }
}

#[test]
fn test_amphipathic_helix_and_strand_remain_zero_idr_without_polar_sticker() {
    let parse_seq = |s: &str| -> Vec<Residue> {
        s.bytes()
            .filter(|b| !b.is_ascii_whitespace())
            .filter_map(Residue::from_ascii)
            .collect()
    };
    let amphipathic_helix = parse_seq("DNQRATNLHSNVQRATNHIDRLHQN");
    let helix_crop = compute_soluble_core_crop(crate::types::PolypeptideSlice::full_length(
        &amphipathic_helix,
    ));
    assert_eq!(helix_crop.max_idr_span_len(), 0);
    let amphipathic_strand = parse_seq("PSDTFYDHEDTTTDKLKLTLKLREQ");
    let strand_crop = compute_soluble_core_crop(crate::types::PolypeptideSlice::full_length(
        &amphipathic_strand,
    ));
    assert_eq!(strand_crop.max_idr_span_len(), 0);
}

#[test]
fn test_wave4_core_anchor_union_crop_and_knuckle_extraction() {
    use crate::prosite::extract_curated_structural_metal_clusters;

    let parse_seq = |s: &str| -> Vec<Residue> {
        s.bytes()
            .filter(|b| !b.is_ascii_whitespace())
            .filter_map(Residue::from_ascii)
            .collect()
    };

    // 1. FLZ1_ARATH (177 aa): C2-C2 ZnF (C101, C104, C124, C128) + 6-aa cap => crops cleanly to 68..=134
    let flz1 = parse_seq(
        "MELSSRKPYFIEEEEEENLASSLSEMEAGFSGNNNNSNNHGNPQNGVVSSSRFSYGRLNS\
         LRNSQSYYYNQYSVSSPRSVVSGRFHDFRFDIQQPHFLDSCFLCKKPLGDNRDIYMYRGD\
         TPFCSEECRQEQIERDEAKEKKQNLSHSVKSAMRRKEQSSPTRSRDYAFHNGTVAAA",
    );
    let flz1_clusters = extract_curated_structural_metal_clusters(&flz1);
    assert!(
        flz1_clusters.iter().any(|c| {
            c.motif_id == "gata_zinc_finger"
                && c.n_knuckle_ligands == vec![101, 104]
                && c.c_knuckle_ligands == vec![124, 128]
        }),
        "expected FLZ1 [101, 104] + [124, 128], got {flz1_clusters:?}"
    );
    let flz1_crop = compute_soluble_core_crop(crate::types::PolypeptideSlice::full_length(&flz1));
    assert_eq!(
        (flz1_crop.recommended_span, flz1_crop.crop_applied,),
        (crate::types::ConstructSpan1::from_raw_1based(1, 177), false),
        "expected 1D IDR abstention on FLZ1 without 3D coordinates, got {flz1_crop:?}"
    );

    // 2. FLZ13_ARATH (222 aa): spacer-adjacent C155 inside SSCCLC (candidates {154, 155, 157}, canonical 1D non-vicinal {154, 157}) + GFCSAEC (176, 180)
    let flz13 = parse_seq(
        "MILSKRPHLMIRKLSEMLVPRSRSAAIKPEEYTASPRSPLDLNFPSPVHSKRFGSGGVGL\
         GIVAALEETSNGINRHDPVRYSGRFRCPEIDLSDEEYTYVTSPNGPTKVYYNDDGFELSE\
         NDYRRVHKPMVTVDEPPVIERQSVRGPTEFLSSCCLCKKKLQGKDIYMYKGEMGFCSAEC\
         RSVQIMNDERQEQCKTQVSRNADVLSSPYAAGQRLSAGVFVF",
    );
    let flz13_clusters = extract_curated_structural_metal_clusters(&flz13);
    let flz13_znf = flz13_clusters
        .iter()
        .find(|c| c.motif_id == "gata_zinc_finger")
        .expect("expected gata_zinc_finger on FLZ13");
    assert_eq!(flz13_znf.n_knuckle_candidates, vec![154, 155, 157]);
    assert_eq!(flz13_znf.n_knuckle_ligands, vec![154, 157]);
    assert_eq!(flz13_znf.c_knuckle_ligands, vec![176, 180]);
    let all_ligs: Vec<u16> = flz13_znf.all_ligands().collect();
    assert_eq!(all_ligs.len(), 4);
    assert!(!all_ligs.contains(&155) && !all_ligs.contains(&87) && !all_ligs.contains(&194));
    let flz13_crop = compute_soluble_core_crop(crate::types::PolypeptideSlice::full_length(&flz13));
    assert_eq!(
        (flz13_crop.recommended_span, flz13_crop.crop_applied,),
        (crate::types::ConstructSpan1::from_raw_1based(1, 222), false),
        "expected 1D IDR abstention on FLZ13 without 3D coordinates, got {flz13_crop:?}"
    );

    // 3. Negative controls: Rad50 CPxC hook & Thioredoxin CGPC redox motif are NOT multi-knuckle clusters
    let rad50_hook = parse_seq("KQLEEELRKLEERLKCPVCGRPIDELKKQLEELRKLEERLK");
    let trx_cgpc = parse_seq("MVKQIESKTAFQEALDAAGDKLVVVDFSATWCGPCKMIKPFFHSLSEKYSNVIFLEVDVD");
    assert!(extract_curated_structural_metal_clusters(&rad50_hook).is_empty());
    assert!(extract_curated_structural_metal_clusters(&trx_cgpc).is_empty());
}

#[test]
fn lane_d_myristoylation_n_gly_suppressed_by_sec_spi_signal_peptide() {
    use crate::prosite::scan_sequence_motifs;

    // Cytosolic KINB2 (N-terminal M-G-N-V-N-A-R without Sec/SPI SP) MUST report @myristoylation_n_gly.
    let kinb2 = parse_seq(
        "MGNVNAREEANSNNASAVEDEDAEICSREAMSAASDGNHVAPPELMGQSPPHSPRATQSP\
         LMFAPQVPVLPLQRPDEIHIPNPSWMQSPSSLYEEASNEQGIPTMITWCHGGKEIAVEGS",
    );
    let kinb2_motifs = scan_sequence_motifs(full(&kinb2), None, true);
    assert!(
        kinb2_motifs.iter().any(|m| m.id == "myristoylation_n_gly"),
        "cytosolic KINB2 M-G-... without Sec/SPI must report @myristoylation_n_gly"
    );

    // Cleaved Sec/SPI signal peptide starting with M-G-... MUST suppress @myristoylation_n_gly
    // while leaving @rossmann_gxggxg (GAGPAG) intact!
    let sp_mg_seq = parse_seq("MGLSLLLLLLLLLLLLLLALSVPPRRDYCVLGAGPAGLQMAYFLQRAGRDYAVFEAAAA");
    assert!(
        crate::biophysics::signal_peptide_cleavage_pos(full(&sp_mg_seq)).is_some(),
        "test fixture must trigger 1D Sec/SPI signal peptide detection"
    );
    let sp_mg_motifs = scan_sequence_motifs(full(&sp_mg_seq), None, true);
    assert!(
        !sp_mg_motifs.iter().any(|m| m.id == "myristoylation_n_gly"),
        "Sec/SPI signal peptide starting with M-G-... must suppress @myristoylation_n_gly: {:?}",
        sp_mg_motifs.iter().map(|m| &m.id).collect::<Vec<_>>()
    );
    assert!(
        sp_mg_motifs.iter().any(|m| m.id == "rossmann_gxggxg"),
        "@rossmann_gxggxg must remain untouched when suppressing @myristoylation_n_gly"
    );

    // Defense-in-depth on SolubleCoreCropDto: active signal_peptide_cleavage_pos suppresses
    // myristoylation_n_gly even when topology_spans omits the SignalPeptide span.
    let mut sp_crop_no_span = SolubleCoreCropDto {
        recommended_span: crate::types::ConstructSpan1::from_raw_1based(24, 59),
        crop_applied: true,
        trimmed_n_term_residues: 23,
        trimmed_c_term_residues: 0,
        signal_peptide_cleavage_pos: crate::types::ConstructPos1::new(21),
        topology_spans: Vec::new(),
        rationale: Vec::new(),
        removed_functional_motifs: Vec::new(),
    };
    sp_crop_no_span.populate_removed_functional_motifs(full(&sp_mg_seq));
    assert!(
        !sp_crop_no_span
            .removed_functional_motifs
            .iter()
            .any(|m| m.motif_id == "myristoylation_n_gly"),
        "SolubleCoreCropDto with active signal_peptide_cleavage_pos must suppress myristoylation_n_gly"
    );
}

#[test]
fn test_wave4_dag1_kinb2_preservation_and_kinase_dfg_catalytic_mask() {
    use crate::prosite::{mark_catalytic_and_cofactor_conserved_residues, scan_sequence_motifs};

    let kinb2 = parse_seq(
        "MGNVNAREEANSNNASAVEDEDAEICSREAMSAASDGNHVAPPELMGQSPPHSPRATQSP\
         LMFAPQVPVLPLQRPDEIHIPNPSWMQSPSSLYEEASNEQGIPTMITWCHGGKEIAVEGS\
         WDNWKTRSRLQRSGKDFTIMKVLPSGVYEYRFIVDGQWRHAPELPLARDDAGNTFNILDL\
         QDYVPEDIQSISGFEPPQSPENSYSNLLLGAEDYSKEPPVVPPHLQMTLLNLPAANPDIP\
         SPLPRPQHVILNHLYMQKGKSGPSVVALGSTHRFLAKYVTVVLYKSLQR",
    );
    let mut kinb2_crop = compute_soluble_core_crop(full(&kinb2));
    assert_eq!(
        (kinb2_crop.recommended_span, kinb2_crop.crop_applied),
        (crate::types::ConstructSpan1::from_raw_1based(1, 289), false)
    );
    kinb2_crop.recommended_span = crate::types::ConstructSpan1::from_raw_1based(67, 289);
    kinb2_crop.crop_applied = true;
    kinb2_crop.populate_removed_functional_motifs(full(&kinb2));
    assert!(
        kinb2_crop.removed_functional_motifs.iter().any(|m| {
            m.motif_id == "myristoylation_n_gly"
                && m.span == crate::types::ConstructSpan1::from_raw_1based(1, 7).unwrap()
        }),
        "expected KINB2 Gly2 N-myristoylation motif [1, 7] in removed_functional_motifs, got {:?}",
        kinb2_crop.removed_functional_motifs
    );
    kinb2_crop.populate_removed_functional_motifs(crate::types::PolypeptideSlice::cropped(&kinb2));
    assert!(
        !kinb2_crop
            .removed_functional_motifs
            .iter()
            .any(|m| m.motif_id == "myristoylation_n_gly")
    );

    let dag1 = parse_seq(concat!(
        "MRMSVGLSLLLPLSGRTFLLLLSVVMAQSHWPSEPSEAVRDWENQLEASMHSVLSDLHEA",
        "VPTVVGIPDGTAVVGRSFRVTIPTDLIASSGDIIKVSAAGKEALPSWLHWDSQSHTLEGL",
        "PLDTDKGVHYISVSATRLGANGSHIPQTSSVFSIEVYPEDHSELQSVRTASPDPGEVVSS",
        "ACAADEPVTVLTVILDADLTKMTPKQRIDLLHRMRSFSEVELHNMKLVPVVNNRLFDMSA",
        "FMAGPGNAKKVVENGALLSWKLGCSLNQNSVPDIHGVEAPAREGAMSAQLGYPVVGWHIA",
        "NKKPPLPKRVRRQIHATPTPVTAIGPPTTAIQEPPSRIVPTPTSPAIAPPTETMAPPVRD",
        "PVPGKPTVTIRTRGAIIQTPTLGPIQPTRVSEAGTTVPGQIRPTMTIPGYVEPTAVATPP",
        "TTTTKKPRVSTPKPATPSTDSTTTTTRRPTKKPRTPRPVPRVTTKVSITRLETASPPTRI",
        "RTTTSGVPRGGEPNQRPELKNHIDRVDAWVGTYFEVKIPSDTFYDHEDTTTDKLKLTLKL",
        "REQQLVGEKSWVQFNSNSQLMYGLPDSSHVGKHEYFMHATDKGGLSAVDAFEIHVHRRPQ",
        "GDRAPARFKAKFVGDPALVLNDIHKKIALVKKLAFAFGDRNCSTITLQNITRGSIVVEWT",
        "NNTLPLEPCPKEQIAGLSRRIAEDDGKPRPAFSNALEPDFKATSITVTGSGSCRHLQFIP",
        "VVPPRRVPSEAPPTEVPDRDPEKSSEDDVYLHTVIPAVVVAAILLIAGIIAMICYRKKRK",
        "GKLTLEDQATFIKKGVPIIFADELDDSKPPPSSSMPLILQEEKAPLPPPEYPNQSVPETT",
        "PLNQDTMGEYTPLRDEDPNAPPYQPPPPFTAPMEGKGSRPKNMTPYRSPPPYVPP"
    ));
    let dag1_anchors = [ProtectedCoreAnchor::disulfide_bridge(669, 713, 895)];
    let dag1_crop = compute_soluble_core_crop_with_anchors(full(&dag1), &dag1_anchors);
    assert_eq!(
        dag1_crop.recommended_span,
        crate::types::ConstructSpan1::from_raw_1based(28, 753)
    );

    // 2. Generalized @kinase_dfg matches KIN10_ARATH (`V-K-I-A-D-F-G-L-S`) and marks active-site residues
    // (`VAIK` K48, `HRD` D139/K141/N144, `DFG` D157/F158/G159) while leaving x(5,18) spacer unmarked!
    let kin10 = parse_seq(
        "MDGSGTGSRSGVESILPNYKLGRTLGIGSFGRVKIAEHALTGHKVAIKILNRRKIKNMEM\
         EEKVRREIKILRLFMHPHIIRLYEVIETPTDIYLVMEYVNSGELFDYIVEKGRLQEDEAR\
         NFFQQIISGVEYCHRNMVVHRDLKPENLLLDSKCNVKIADFGLSNIMRDGHFLKTSCGSP\
         NYAAPEVISGKLYAGPEVDVWSCGVILYALLCGTLPFDDENIPNLFKKIKGGIYTLPSHL\
         SPGARDLIPRMLVVDPMKRVTIPEIRQHPWFQAHLPRYLAVPPPDTVQQAKKIDEEILQE\
         VINMGFDRNHLIESLRNRTQNDGTVTYYLILDNRFRASSGYLGAEFQETMEGTPRMHPAE\
         SVASPVSHRLPGLMEYQGVGLRSQYPVERKWALGLQSRAHPREIMTEVLKALQDLNVCWK\
         KIGHYNMKCRWVPNSSADGMLSNSMHDNNYFGDESSIIENEAAVKSPNVVKFEIQLYKTR\
         DDKYLLDLQRVQGPQFLFLDLCAAFLAQLRVL",
    );
    let kin10_motifs = scan_sequence_motifs(
        crate::types::PolypeptideSlice::full_length(&kin10),
        None,
        false,
    );
    assert!(
        kin10_motifs.iter().any(|m| m.id == "kinase_dfg"),
        "expected generalized @kinase_dfg to match KIN10_ARATH KIADFGL, got {kin10_motifs:?}"
    );
    let mut func_mask = vec![false; kin10.len()];
    mark_catalytic_and_cofactor_conserved_residues(&kin10, &mut func_mask);
    assert!(func_mask[47], "VAIK catalytic Lys48 must be marked");
    assert!(
        func_mask[141] && func_mask[143] && func_mask[146],
        "HRDLKPEN catalytic triad (D142/K144/N147) must be marked"
    );
    assert!(
        func_mask[159] && func_mask[160] && func_mask[161],
        "DFG Asp160/Phe161/Gly162 must be marked"
    );
    assert!(
        !func_mask[39],
        "variable x(5,18) spacer residue must not be marked"
    );
}

#[test]
fn test_wave4_hx5h_c2h2_phd_and_35repeat_znf_knuckle_bounds() {
    // 1. Canonical H-x(5)-H `@zinc_finger_c2h2` (`YKCPECGKSFSQSSNLQKHQRTGTH` = 25 aa, `H-Q-R-T-G-T-H` C-knuckle)
    let c2h2_hx5h = parse_seq("AAAYKCPECGKSFSQSSNLQKHQRTGTHAAA");
    let c2h2_spans = extract_curated_structural_metal_clusters(&c2h2_hx5h);
    assert_eq!(
        c2h2_spans.len(),
        1,
        "H-x(5)-H C2H2 finger must be extracted"
    );
    assert_eq!(c2h2_spans[0].n_knuckle_ligands.len(), 2);
    assert_eq!(
        c2h2_spans[0].c_knuckle_ligands.len(),
        2,
        "Both His in H-x(5)-H (`e - 6` and `e`) must be captured: {:?}",
        c2h2_spans[0]
    );

    // 2. `@phd_zinc_finger` with maximal 15-aa C-half (`C-x(4)-C-x(5)-H-x(2)-C`: `[e - 14 ..= e]`)
    let phd_max = parse_seq("AAACICDDEEAAGGKKWFCAAAACAAAAAHKACAAA");
    let phd_spans = extract_curated_structural_metal_clusters(&phd_max);
    let phd = phd_spans
        .iter()
        .find(|s| s.motif_id == "phd_zinc_finger")
        .expect("expected phd_zinc_finger match");
    assert_eq!(phd.n_knuckle_ligands.len(), 2);
    assert_eq!(
        phd.c_knuckle_ligands.len(),
        4,
        "All 4 C-half ligands across 15-aa C-x(4)-C-x(5)-H-x(2)-C must be captured: {phd:?}"
    );

    // 3. 35-repeat tandem C2H2 poly-ZnF (`> MAX_SPANS_PER_MATCHED_MOTIF = 32`): zero truncation!
    let tandem_35_str = "TGEKPYKCPECGKSFSQSSNLQKHQRTHTG".repeat(35);
    let tandem_35 = parse_seq(&tandem_35_str);
    let tandem_spans = extract_curated_structural_metal_clusters(&tandem_35);
    assert_eq!(
        tandem_spans
            .iter()
            .filter(|s| s.motif_id == "zinc_finger_c2h2")
            .count(),
        35,
        "All 35 tandem C2H2 repeats must be extracted without truncation at 32"
    );
    let mut tandem_mask = vec![false; tandem_35.len()];
    mark_catalytic_and_cofactor_conserved_residues(&tandem_35, &mut tandem_mask);
    let last_repeat_base = 34 * 30;
    assert!(
        tandem_mask[last_repeat_base + 7] && tandem_mask[last_repeat_base + 27],
        "35th tandem C2H2 repeat ligands must be marked in active/cofactor conservation mask"
    );
}

#[test]
fn test_wave4_juxta_sp_and_terminal_tm_anchor_bounds() {
    // 1. Juxta-SignalPeptide N-terminal anchor (`sp_end = 27`, `Cys30..Cys49` MetalCluster whose `-6` cap = `24 <= 27`):
    // Signal peptide `MRMSVGLSLLLPLSGRTFLLLLSVVMA` (`1..=27`, `sp_cleave == Some(27)`) followed by `Q28-S29`
    // and a 37-aa polar loop (`30..=66`) anchored at `Cys30..Cys49` + folded core:
    let juxta_sp_seq = parse_seq(concat!(
        "MRMSVGLSLLLPLSGRTFLLLLSVVMAQS",
        "CNNQQNNQQDDQQNNQQNNCNNQQNNQQDDQQNNQQ",
        "AVRDWENQLEASMHSVLSDLHEAVPTVVGIPDGTAVVGRSFRVTIPTDLIASSGDIIKVS"
    ));
    let unanchored_sp_crop =
        compute_soluble_core_crop(crate::types::PolypeptideSlice::full_length(&juxta_sp_seq));
    assert_eq!(
        unanchored_sp_crop
            .signal_peptide_cleavage_pos
            .map(crate::types::ConstructPos1::get),
        Some(27)
    );
    assert_eq!(
        unanchored_sp_crop
            .recommended_span
            .map(|s| s.start_1based()),
        Some(28),
        "1D auto-cropper cleaves SP 1..27 and abstains on post-SP polar loop without 3D coordinates: {unanchored_sp_crop:?}"
    );
    assert!(
        unanchored_sp_crop.removed_functional_motifs.is_empty(),
        "Hydrophobic SP h-region must not emit false-positive NES in removed_functional_motifs: {:?}",
        unanchored_sp_crop.removed_functional_motifs
    );
    let sp_len_u16 = u16::try_from(juxta_sp_seq.len()).unwrap();
    let juxta_sp_crop = compute_soluble_core_crop_with_anchors(
        crate::types::PolypeptideSlice::full_length(&juxta_sp_seq),
        &[ProtectedCoreAnchor::metal_cluster(30, 49, sp_len_u16)],
    );
    assert_eq!(
        juxta_sp_crop
            .signal_peptide_cleavage_pos
            .map(crate::types::ConstructPos1::get),
        Some(27)
    );
    assert_eq!(
        juxta_sp_crop.recommended_span.map(|s| s.start_1based()),
        Some(28),
        "Mature Cys30-Cys49 anchor (raw -6 cap = 24 <= sp_end=27) must clamp to sp_end + 1 = 28, got {juxta_sp_crop:?}"
    );

    // 2. C-terminal TransmembraneHelix (`81..=101`) followed by a short 10-aa cytosolic tail (`102..=111`)
    // containing a proximal `Cys104-Cys109` anchor: trimming the C-terminal TM helix MUST NOT snap back!
    let c_tm_tail_seq = parse_seq(concat!(
        "AVRDWENQLEASMHSVLSDLHEAVPTVVGIPDGTAVVGRSFRVTIPTDLIASSGDIIKVSAAGKEALPSWLHWDSQSHTL",
        "LLLLIIIILLLLIIIILLLLI",
        "RKCAAACRKR"
    ));
    let c_tm_len = u16::try_from(c_tm_tail_seq.len()).unwrap();
    let c_tm_crop = compute_soluble_core_crop_with_anchors(
        crate::types::PolypeptideSlice::full_length(&c_tm_tail_seq),
        &[ProtectedCoreAnchor::disulfide_bridge(104, 109, c_tm_len)],
    );
    let tm_start = c_tm_crop
        .topology_spans
        .iter()
        .find(|s| s.kind == TopologySpanKind::TransmembraneHelix)
        .expect("expected C-terminal TM helix")
        .span
        .start_1based();
    assert!(
        c_tm_crop.recommended_span.unwrap().end_1based() < tm_start,
        "preserve_core_anchor_boundaries must NEVER snap end_pos across a trimmed C-terminal TM helix (tm_start={tm_start}, crop={c_tm_crop:?})"
    );
}

#[test]
fn test_wave6_black_mould_monotonic_curves_sulfonate_escapes_and_met1_guard() {
    use crate::biophysics::{
        AaComposition, BLACK_MOULD_SHIFTED_HYDROPHOBICITY, ConstructCompartmentIntent,
        TerminalCapEvalRequest, evaluate_cleavage_and_mature_profile,
        evaluate_isoelectric_buffer_audit, evaluate_target_core_boundary_caps,
        is_sap_hydrophobic_patch_center,
    };

    // 1. Shifted Black & Mould (1991) scale (`Gly = 0.0`, `[-0.501, +0.499]`) & patch center set
    assert!((BLACK_MOULD_SHIFTED_HYDROPHOBICITY[Residue::G.as_usize()]).abs() < 1e-6);
    assert!(BLACK_MOULD_SHIFTED_HYDROPHOBICITY[Residue::W.as_usize()] > 0.35);
    assert!(BLACK_MOULD_SHIFTED_HYDROPHOBICITY[Residue::Y.as_usize()] > 0.35);
    assert!(BLACK_MOULD_SHIFTED_HYDROPHOBICITY[Residue::K.as_usize()] < -0.20);
    assert!(BLACK_MOULD_SHIFTED_HYDROPHOBICITY[Residue::R.as_usize()] < -0.50);
    assert!(BLACK_MOULD_SHIFTED_HYDROPHOBICITY[Residue::D.as_usize()] < -0.45);
    assert!(is_sap_hydrophobic_patch_center(Residue::F));
    assert!(is_sap_hydrophobic_patch_center(Residue::W));
    assert!(is_sap_hydrophobic_patch_center(Residue::Y));
    assert!(!is_sap_hydrophobic_patch_center(Residue::P));
    assert!(!is_sap_hydrophobic_patch_center(Residue::A));
    assert!(!is_sap_hydrophobic_patch_center(Residue::K));

    // 2. IEEE-754 f64 -> f32 17-point titration curves: L == 0 fails closed (`None`) + strict f64 / non-increasing f32 monotonicity
    assert!(evaluate_isoelectric_buffer_audit(&[]).is_none());

    let flz13 = parse_seq(
        "MILSKRPHLMIRKLSEMLVPRSRSAAIKPEEYTASPRSPLDLNFPSPVHSKRFGSGGVGL\
         GIVAALEETSNGINRHDPVRYSGRFRCPEIDLSDEEYTYVTSPNGPTKVYYNDDGFELSE\
         NDYRRVHKPMVTVDEPPVIERQSVRGPTEFLSSCCLCKKKLQGKDIYMYKGEMGFCSAEC\
         RSVQIMNDERQEQCKTQVSRNADVLSSPYAAGQRLSAGVFVF",
    );
    let flz13_comp = AaComposition::from_residues(&flz13);
    for k in 0..16 {
        let ph_a = 5.50 + 0.25 * f64::from(u8::try_from(k).unwrap());
        let ph_b = ph_a + 0.25;
        assert!(flz13_comp.net_charge_at_ph_f64(ph_b) < flz13_comp.net_charge_at_ph_f64(ph_a));
    }
    let flz13_buf = evaluate_isoelectric_buffer_audit(&flz13).expect("flz13");
    let flz13_curve = flz13_buf.charge_curve_ph55_95.expect("curve populated");
    for k in 0..16 {
        assert!(flz13_curve[k + 1] <= flz13_curve[k]);
    }

    // 3. Crash-checked sulfonate escape selection (pure Bjellqvist |pH - pI| <= 0.50 SSOT):
    //    - Tiny peptide with pI ~ 7.80 clears EPPS pH 8.5 (|8.50 - 7.80| = 0.70 > 0.50)
    //    - Polypeptide with pI in [8.00, 8.50] abstains (`None`) on basic escape (|8.50 - pI| <= 0.50)
    //    - Globular polypeptide with pI in [7.50, 7.90] chooses crash-free EPPS pH 8.5 (not EPPS pH 8.0)
    let pi_78_tiny = parse_seq("MKKKKKEEEECCCCTNGHILNPQSTVWA");
    let pi_78_tiny_buf = evaluate_isoelectric_buffer_audit(&pi_78_tiny).expect("pi_78_tiny");
    assert_eq!(pi_78_tiny_buf.recommended_basic_buffer, Some("EPPS pH 8.5"));

    let pi_83_seq = parse_seq("MKKKKKKEEEECCCCTNGHILNPQSTVWA");
    let pi_83_buf = evaluate_isoelectric_buffer_audit(&pi_83_seq).expect("pi_83");
    assert!(
        (8.00..=8.60).contains(&pi_83_buf.active_pi),
        "expected pI in [8.00, 8.60], got {}",
        pi_83_buf.active_pi
    );
    assert_eq!(pi_83_buf.recommended_basic_buffer, None);

    let pi_78_seq = parse_seq(
        "GKKKKKEEEECCCCTNGHILNPQSTVWAKKKKKEEEEECCCCTNGHILNPQSTVWAKKKKKEEEEECCCCTNGHHILNPQSTVWAA",
    );
    let pi_78_buf = evaluate_isoelectric_buffer_audit(&pi_78_seq).expect("pi_78");
    assert!(
        (7.50..=7.90).contains(&pi_78_buf.active_pi),
        "expected pI in [7.50, 7.90], got {}",
        pi_78_buf.active_pi
    );
    assert_eq!(pi_78_buf.recommended_basic_buffer, Some("EPPS pH 8.5"));
    assert!(pi_78_buf.recommended_basic_charge.is_some());

    // 4. Native Met1 boundary guard on FLZ13 against an N-extended cluster centroid (`LLLL` upstream of `MIL...`):
    let mut n_ext_ref = parse_seq("MKLLLLLL");
    n_ext_ref.extend_from_slice(&flz13[..186]);
    let flz13_slice = crate::types::PolypeptideSlice::with_termini(
        &flz13[..186],
        crate::types::SequenceTermini::INTACT_N,
    );
    let flz13_cleavage =
        evaluate_cleavage_and_mature_profile(flz13_slice, ConstructCompartmentIntent::Cytosolic);
    let flz13_cap = evaluate_target_core_boundary_caps(
        &TerminalCapEvalRequest::new(flz13_slice, &flz13_cleavage).with_reference(Some(&n_ext_ref)),
    );
    assert_eq!(flz13_cap.snapped_span.map(|s| s.start_1based()), Some(1));
    assert!(
        !flz13_cap.cuts_structured_element,
        "Full-length native Met1 must never be flagged as an N-terminal mid-helix truncation: {flz13_cap:?}"
    );
}

#[test]
fn test_wave6_11_metal_motifs_stoichiometry_and_zero_spacer_capture() {
    use crate::prosite::{MetalClusterStoichiometry, extract_curated_structural_metal_clusters};

    // (a) radical_sam_cxxxcyyc (`C-H-C-A-C-H-C-C` -> strictly K = 3 at s, s+4, e; spacer Cys/His excluded)
    let rsam = parse_seq("AAACHCACHCCAAA");
    let rsam_c = extract_curated_structural_metal_clusters(&rsam);
    let rsam_hit = rsam_c
        .iter()
        .find(|c| c.motif_id == "radical_sam_cxxxcyyc")
        .expect("expected radical_sam_cxxxcyyc");
    assert_eq!(
        rsam_hit.stoichiometry,
        MetalClusterStoichiometry::Mononuclear3
    );
    assert_eq!(rsam_hit.n_knuckle_ligands, vec![4]);
    assert_eq!(rsam_hit.c_knuckle_ligands, vec![8, 11]);

    // (b) rieske_2fe2s (`1RIE`-like `CTHLGC...CPCHGS` -> [s, s+2] + [e-3, e], preserving s+5 and e-1 disulfide Cys)
    let rieske = parse_seq("AAVPCTHLGCVVPLAGEEDGGVVCPCHGSAA");
    let rieske_c = extract_curated_structural_metal_clusters(&rieske);
    let rieske_hit = rieske_c
        .iter()
        .find(|c| c.motif_id == "rieske_2fe2s")
        .expect("expected rieske_2fe2s");
    assert_eq!(rieske_hit.n_knuckle_ligands, vec![5, 7]);
    assert_eq!(rieske_hit.c_knuckle_ligands, vec![24, 27]);
    let rieske_all: Vec<u16> = rieske_hit.all_ligands().collect();
    assert!(!rieske_all.contains(&10) && !rieske_all.contains(&26));

    // (c) ring_finger_c3hc4 (`C-x-H-x-[LIVMFY]-C-x(2)-C-[LIVMYA]` -> exact [s, s+2] + [s+5, s+8], zero spacer capture)
    let ring = parse_seq("AAACCHCFCCACIAAA");
    let ring_c = extract_curated_structural_metal_clusters(&ring);
    let ring_hit = ring_c
        .iter()
        .find(|c| c.motif_id == "ring_finger_c3hc4")
        .expect("expected ring_finger_c3hc4");
    assert_eq!(
        ring_hit.stoichiometry,
        MetalClusterStoichiometry::Binuclear8
    );
    assert_eq!(ring_hit.n_knuckle_ligands, vec![4, 6]);
    assert_eq!(ring_hit.c_knuckle_ligands, vec![9, 12]);
    assert!(
        !ring_hit.n_knuckle_ligands.contains(&5)
            && !ring_hit.c_knuckle_ligands.contains(&7)
            && !ring_hit.c_knuckle_ligands.contains(&10)
    );

    // (d) nifq_mofes (`C-[DE]-x-[DE]-x-H-x(3,5)-C-x(13,24)-C` with >= 2 R/K -> asymmetric (3, 1) K = 4)
    let nifq = parse_seq("AAACDEDAHAACCAARAAAARAAAAACAAA");
    let nifq_c = extract_curated_structural_metal_clusters(&nifq);
    let nifq_hit = nifq_c
        .iter()
        .find(|c| c.motif_id == "nifq_mofes")
        .expect("expected nifq_mofes");
    assert_eq!(
        nifq_hit.stoichiometry,
        MetalClusterStoichiometry::Mononuclear4Asymmetric3Plus1
    );
    assert_eq!(nifq_hit.n_knuckle_ligands.len(), 3);
    assert_eq!(nifq_hit.c_knuckle_ligands.len(), 1);
}

#[test]
fn test_wave6_phd_c2h2_ferredoxin_and_flz13_knuckle_merging() {
    use crate::prosite::{MetalClusterStoichiometry, extract_curated_structural_metal_clusters};

    // (e) phd_zinc_finger (`C-x(1,2)-C-x(8,21)-C-x(2,4)-C-x(4,5)-H-x(2)-C` with spacer Cys at 10)
    //     1..=3: AAA, 4:C, 5:A, 6:C, 7..=16: AAACAAAAAA (10 aa spacer with C at 10), 17:C, 18..=19:AA, 20:C, 21..=24:AAAA, 25:H, 26..=27:AA, 28:C
    let phd = parse_seq("AAACACAAACAAAAAACAAACAAAAHAACAAA");
    let phd_c = extract_curated_structural_metal_clusters(&phd);
    let phd_hit = phd_c
        .iter()
        .find(|c| c.motif_id == "phd_zinc_finger")
        .expect("expected phd_zinc_finger");
    assert_eq!(phd_hit.stoichiometry, MetalClusterStoichiometry::Binuclear8);
    assert_eq!(phd_hit.n_knuckle_ligands, vec![4, 6]);
    assert_eq!(phd_hit.c_knuckle_ligands, vec![17, 21, 26, 29]);
    assert!(!phd_hit.c_knuckle_ligands.contains(&10));

    // (f) zinc_finger_c2h2 (`C-x(2,4)-C-x(3)-[LIVMFYWC]-x(8)-H-x(3,5)-H`: Cys-only N, His-only C)
    let c2h2 = parse_seq("AAACHACACAAAFAAAAAACAHAAAHAAA");
    let c2h2_c = extract_curated_structural_metal_clusters(&c2h2);
    let c2h2_hit = c2h2_c
        .iter()
        .find(|c| c.motif_id == "zinc_finger_c2h2")
        .expect("expected zinc_finger_c2h2");
    assert_eq!(c2h2_hit.n_knuckle_ligands, vec![4, 9]);
    assert_eq!(c2h2_hit.c_knuckle_ligands, vec![22, 26]);

    // (g) FLZ13 `SSCCLC...FCSAECR` merges overlapping N-knuckle `{154, 155, 157}` + `{176, 180}`,
    //     while tandem non-overlapping GATA fingers remain 2 distinct sites!
    let flz13 = parse_seq(
        "MILERFEIEIDRVCSGLTIRIRSYVKYGSNTFKRSLVRSDGHSVGIELKLSSSNRGSVNSVDRTLLFPSSPSSSLTFPPPFDRICACSLNLPPLSPPSSSSVPKSLSRSTSMKSASALAPTVASSEETKKPEAPAPAPVVVESKPKVVESKSSCCLCDEVGKVPEESGVILVFCSAECRGPSAGDDDCDSRSRLSAGLGSFGSGSFGRGNSAGVFVF",
    );
    let flz13_gata: Vec<_> = extract_curated_structural_metal_clusters(&flz13)
        .into_iter()
        .filter(|c| c.motif_id == "gata_zinc_finger")
        .collect();
    assert_eq!(flz13_gata.len(), 1);
    assert_eq!(flz13_gata[0].n_knuckle_candidates, vec![154, 155, 157]);
    assert_eq!(flz13_gata[0].n_knuckle_ligands, vec![154, 157]);
    assert_eq!(flz13_gata[0].c_knuckle_ligands, vec![174, 178]);

    let tandem_gata =
        parse_seq("AAACACAAAAAAAAAAAAAAAACAAACAAAAAAAAAAAAAACACAAAAAAAAAAAAAAAACAAACAAA");
    let tandem_hits: Vec<_> = extract_curated_structural_metal_clusters(&tandem_gata)
        .into_iter()
        .filter(|c| c.motif_id == "gata_zinc_finger")
        .collect();
    assert_eq!(tandem_hits.len(), 2);

    // (h) Same-start variable-spacer C-knuckle `[1, 23]` + `[1, 26]` (`C1-A-A-C4-A(15)-C20-A-A-C23-A-A-C26`)
    //     retains interior donor `Cys20` in `c_knuckle_candidates == [20, 23, 26]` and selects `[20, 23]`.
    let triple_c_knuckle = parse_seq("CAACAAAAAAAAAAAAAAACAACAAC");
    assert_eq!(triple_c_knuckle.len(), 26);
    let c20_hits: Vec<_> = extract_curated_structural_metal_clusters(&triple_c_knuckle)
        .into_iter()
        .filter(|c| c.motif_id == "gata_zinc_finger")
        .collect();
    assert_eq!(c20_hits.len(), 1);
    assert_eq!(c20_hits[0].n_knuckle_candidates, vec![1, 4]);
    assert_eq!(c20_hits[0].c_knuckle_candidates, vec![20, 23, 26]);
    assert_eq!(c20_hits[0].n_knuckle_ligands, vec![1, 4]);
    assert_eq!(c20_hits[0].c_knuckle_ligands, vec![20, 23]);
}

#[test]
fn test_termini_gated_topology_egfr_and_internal_slice_parity() {
    use crate::packed::pack_residues_5bit;
    use crate::types::{PolypeptideSlice, SequenceTermini};

    // EGFR (P00533) N-terminal 1-24 secretory signal peptide + soluble ectodomain + single internal TM helix:
    let egfr_like = parse_seq(
        "MRPSGTAGAALLALLAALCPASRALEEKKVCQGTSNKLTQLGTFEDHFLSLQRMFNNCEVVLGNLEITYVQRNYDLSFLKTIQEVAGYVLIALNTVERIPLSIATGMVGALLLLLVVALGIGLFMRRRHIVRKRTLRRLLQERELVEPLTPSGEAPNQ",
    );
    let packed_egfr = pack_residues_5bit(&egfr_like);

    let full_intact = eval_construct_topology_residues(PolypeptideSlice::full_length(&egfr_like));
    assert!(full_intact.has_signal_peptide);
    assert_eq!(full_intact.signal_peptide_end, 24);
    assert_eq!(full_intact.tm_helices, 1);

    // OtsA-like internal PDB slice (e.g. 17-453 where start > 1 => !has_intact_n_term()) whose
    // leading residues would otherwise trigger von Heijne SP excision:
    let internal_crop_topo = eval_construct_topology_residues(PolypeptideSlice::with_termini(
        &egfr_like,
        SequenceTermini::INTACT_C,
    ));
    assert!(!internal_crop_topo.has_signal_peptide);
    assert_eq!(internal_crop_topo.signal_peptide_end, 0);

    for termini in [
        SequenceTermini::NONE,
        SequenceTermini::INTACT_N,
        SequenceTermini::INTACT_C,
        SequenceTermini::BOTH_INTACT,
    ] {
        let slice = PolypeptideSlice::with_termini(&egfr_like, termini);
        let u_topo = eval_construct_topology_residues(slice);
        let packed_input =
            PackedTopologyInput::with_termini(&packed_egfr, egfr_like.len(), termini);
        let p_topo = eval_construct_topology_packed(packed_input);
        assert_eq!(u_topo, p_topo);
        assert_eq!(
            count_tm_helices_19(slice),
            count_tm_helices_19_packed(packed_input)
        );
        assert_eq!(
            longest_idr_seg20(slice),
            longest_idr_seg20_packed(packed_input)
        );
        let raw_bio = RawSeqBiophys::from_polypeptide(slice);
        assert_eq!(raw_bio.has_signal_peptide(), termini.has_intact_n_term());
    }
}

#[test]
fn test_pvsoa21_bitplanes_padding_rejection_and_termini_zones() {
    use crate::types::{
        RawBiophysColumnDesc, SequenceTermini, aligned_cluster_termini_zones_byte_len,
        aligned_soa_column_byte_len, member_termini_zone_bits, soa_biophys_zones_offset,
        soa_cluster_termini_zones_offset, soa_intact_c_term_bits_offset,
        soa_intact_n_term_bits_offset,
    };

    let num_seqs = 70usize; // crosses 64-bit boundary with 6 tail bits -> 58 zeroed padding bits
    let num_clusters = 3usize;
    let multi_end = 50usize;
    let hdr_len = core::mem::size_of::<RawSoaBiophysHeader>();
    let col_stride = aligned_soa_column_byte_len(num_seqs);
    let zones_off = soa_biophys_zones_offset(num_seqs, multi_end);
    let n_bits_off = soa_intact_n_term_bits_offset(num_seqs, num_clusters, multi_end);
    let c_bits_off = soa_intact_c_term_bits_offset(num_seqs, num_clusters, multi_end);
    let cz_off = soa_cluster_termini_zones_offset(num_seqs, num_clusters, multi_end);
    let total_len = cz_off + aligned_cluster_termini_zones_byte_len(num_clusters);

    let mut aligned = vec![bytemuck::Zeroable::zeroed(); total_len.div_ceil(hdr_len)];
    let _: &[RawSoaBiophysHeader] = &aligned;
    let buf: &mut [u8] = &mut bytemuck::cast_slice_mut(&mut aligned)[..total_len];

    let mut columns = [RawBiophysColumnDesc::default(); BiophysicsColumnId::COUNT];
    for (i, desc) in columns.iter_mut().enumerate() {
        desc.column_id = u8::try_from(i).expect("fits");
        if i == BiophysicsColumnId::MeanResidueMass.as_usize() {
            desc.offset = (hdr_len + 15 * col_stride) as u64;
            desc.byte_len = u32::try_from(num_seqs - multi_end).expect("fits");
        } else {
            desc.offset = (hdr_len + i * col_stride) as u64;
            desc.byte_len = u32::try_from(num_seqs).expect("fits");
        }
    }
    let hdr = RawSoaBiophysHeader {
        magic: PVSOA_BIOPHYS_MAGIC,
        num_seqs: num_seqs as u64,
        num_multi_clusters: num_clusters as u64,
        zones_offset: zones_off as u64,
        columns,
        intact_n_term_bits_offset: n_bits_off as u64,
        intact_c_term_bits_offset: c_bits_off as u64,
        cluster_termini_zones_offset: cz_off as u64,
        biophys_algo_fingerprint: crate::types::CURRENT_BIOPHYS_ALGO_FINGERPRINT,
    };
    buf[..hdr_len].copy_from_slice(bytemuck::bytes_of(&hdr));

    // Set intact N on even seq_ids, intact C on multiples of 3:
    for s in 0..num_seqs {
        let w_off = (s >> 6) * 8;
        let bit = 1u64 << (s & 63);
        if s % 2 == 0 {
            let slot = &mut buf[n_bits_off + w_off..n_bits_off + w_off + 8];
            let cur = u64::from_le_bytes(slot.try_into().expect("8B"));
            slot.copy_from_slice(&(cur | bit).to_le_bytes());
        }
        if s % 3 == 0 {
            let slot = &mut buf[c_bits_off + w_off..c_bits_off + w_off + 8];
            let cur = u64::from_le_bytes(slot.try_into().expect("8B"));
            slot.copy_from_slice(&(cur | bit).to_le_bytes());
        }
    }
    // Cluster 0: all BOTH_INTACT; Cluster 1: all NONE; Cluster 2: mixed (BOTH_INTACT | NONE)
    buf[cz_off] = member_termini_zone_bits(SequenceTermini::BOTH_INTACT);
    buf[cz_off + 1] = member_termini_zone_bits(SequenceTermini::NONE);
    buf[cz_off + 2] = member_termini_zone_bits(SequenceTermini::BOTH_INTACT)
        | member_termini_zone_bits(SequenceTermini::NONE);

    let soa = SoaBiophysView::from_bytes(buf, num_seqs, num_clusters).expect("valid PVSOA21");
    assert_eq!(soa.count_intact_n_in_range(0..num_seqs), 35);
    assert_eq!(soa.count_intact_c_in_range(0..num_seqs), 24);
    assert_eq!(soa.count_intact_n_in_range(60..70), 5);
    // Unaligned cross-word termini_mask64_at check at base_seq_idx = 50:
    let mask_at_50 = soa.termini_mask64_at(50, 20, Some(true), Some(true));
    for rel in 0..20usize {
        let abs = 50 + rel;
        assert_eq!(((mask_at_50 >> rel) & 1) != 0, abs % 6 == 0);
    }
    assert_eq!(
        soa.evaluate_cluster_termini_zone(0, Some(true), Some(true)),
        ZoneMatch::AllMatch
    );
    assert_eq!(
        soa.evaluate_cluster_termini_zone(1, Some(true), None),
        ZoneMatch::NoneMatch
    );
    assert_eq!(
        soa.evaluate_cluster_termini_zone(2, Some(true), None),
        ZoneMatch::SomeMayMatch
    );

    // Corrupting a padding bit past num_seqs = 70 (bit 6 of word 1 = seq 70) MUST fail validation:
    let mut bad_tail = buf.to_vec();
    bad_tail[n_bits_off + 8] |= 1 << 6;
    let mut bad_aligned = aligned.clone();
    bytemuck::cast_slice_mut::<_, u8>(&mut bad_aligned)[..total_len].copy_from_slice(&bad_tail);
    let bad_bytes = &bytemuck::cast_slice(&bad_aligned)[..total_len];
    assert!(SoaBiophysView::from_bytes(bad_bytes, num_seqs, num_clusters).is_none());
}

#[test]
#[expect(
    clippy::cast_possible_truncation,
    reason = "Bjellqvist Henderson-Hasselbalch partial charges lie in [-1.0, 1.0] and round to exact f32 constants"
)]
fn test_q74_constants_match_bjellqvist_f64_precision() {
    let checks: [(&str, f32, f64, f64); 9] = [
        ("Q74_N_TERM", Q74_N_TERM, 1.0, 7.50),
        ("Q74_C_TERM", Q74_C_TERM, -1.0, 3.55),
        ("Q74_LYS", Q74_LYS, 1.0, 10.00),
        ("Q74_ARG", Q74_ARG, 1.0, 12.00),
        ("Q74_HIS", Q74_HIS, 1.0, 5.98),
        ("Q74_ASP", Q74_ASP, -1.0, 4.05),
        ("Q74_GLU", Q74_GLU, -1.0, 4.45),
        ("Q74_CYS", Q74_CYS, -1.0, 9.00),
        ("Q74_TYR", Q74_TYR, -1.0, 10.00),
    ];
    for (name, actual, sign, pka) in checks {
        let exact_f64 = sign / (1.0 + 10.0_f64.powf(sign * (7.4 - pka)));
        let expected_f32 = exact_f64 as f32;
        assert_eq!(
            actual.to_bits(),
            expected_f32.to_bits(),
            "{name} diverged from exact f64->f32 rounding: got {actual}, expected {expected_f32}"
        );
    }

    let his_rich = AaComposition::from_residues(&parse_seq("HHHHHHHHHHACDEFGIKLMNPQRSTVWY"));
    let z_fast = his_rich.net_charge_ph74();
    let z_exact = his_rich.net_charge_at_ph_f64(7.4) as f32;
    assert!(
        (z_fast - z_exact).abs() <= 1e-5,
        "net_charge_ph74()={z_fast} vs net_charge_at_ph_f64(7.4)={z_exact}"
    );
}

#[test]
fn test_pvovf1_single_pass_capture_all_nine_sentinels() {
    use crate::biophysics::{
        MW_OVERFLOW_THRESHOLD_DA, SignalPeptideOverride, mw_seq_len_may_overflow,
    };

    assert!(!mw_seq_len_may_overflow(2_761));
    assert!(mw_seq_len_may_overflow(2_762));

    // 1. Cys, Pro, Trp/Tyr + A280, LongestIdr
    let cys_seq = parse_seq(&"C".repeat(300));
    let (cys_raw, cys_ovf) =
        RawSeqBiophys::from_polypeptide_with_overflow(PolypeptideSlice::full_length(&cys_seq));
    assert_eq!(cys_raw.cys, 255);
    assert_eq!(cys_ovf.expect("cys overflow").cys(), Some(300));

    let pro_seq = parse_seq(&"P".repeat(400));
    let (pro_raw, pro_ovf) =
        RawSeqBiophys::from_polypeptide_with_overflow(PolypeptideSlice::full_length(&pro_seq));
    assert_eq!(pro_raw.pro, 255);
    assert_eq!(pro_ovf.expect("pro overflow").pro(), Some(400));

    let trp_seq = parse_seq(&"W".repeat(300));
    let (trp_raw, trp_ovf) =
        RawSeqBiophys::from_polypeptide_with_overflow(PolypeptideSlice::full_length(&trp_seq));
    assert_eq!(trp_raw.trp_tyr, 255);
    assert_eq!(trp_raw.a280_q, 255);
    let trp_ovf = trp_ovf.expect("trp/a280 overflow");
    assert_eq!(trp_ovf.trp_tyr(), Some(300));
    assert!(trp_ovf.a280_x100().expect("a280_x100") > 2_000);

    let idr_seq = parse_seq(&"GGSS".repeat(100));
    let (idr_raw, idr_ovf) =
        RawSeqBiophys::from_polypeptide_with_overflow(PolypeptideSlice::full_length(&idr_seq));
    assert_eq!(idr_raw.longest_idr, 255);
    assert!(
        idr_ovf
            .expect("idr overflow")
            .longest_idr()
            .expect("exact idr")
            >= 300
    );

    // 2. Hessa dG_app TM helices >= 15 (PR 4 parity + curated SP excision)
    let tm_block = "LLLLLLLLLLLLLLLLLLLLLKDKDKDKDKDKD";
    let tm_seq = parse_seq(&tm_block.repeat(16));
    let (tm_raw, tm_ovf) =
        RawSeqBiophys::from_polypeptide_with_overflow(PolypeptideSlice::full_length(&tm_seq));
    assert_eq!(tm_raw.topology_q & 0x0F, 15);
    assert_eq!(tm_ovf.expect("tm overflow").tm_helices(), Some(16));
    let (_, tm_curated_ovf) = RawSeqBiophys::from_polypeptide_with_sp_override_and_overflow(
        PolypeptideSlice::full_length(&tm_seq),
        SignalPeptideOverride::Curated {
            has_signal_peptide: true,
            cleavage_end: core::num::NonZeroU16::new(25),
        },
    );
    assert_eq!(
        tm_curated_ovf.expect("curated sp tm overflow").tm_helices(),
        Some(15)
    );

    // 3. Coiled-coil >= 7
    let cc_unit = format!("{}{}", "LKELEEK".repeat(5), "PPPPPGGGGGPPPPP");
    let cc_seq = parse_seq(&cc_unit.repeat(8));
    let (cc_raw, cc_ovf) =
        RawSeqBiophys::from_polypeptide_with_overflow(PolypeptideSlice::full_length(&cc_seq));
    assert_eq!((cc_raw.topology_q >> 4) & 0x07, 7);
    assert!(
        cc_ovf
            .expect("cc overflow")
            .coiled_coils()
            .expect("exact cc")
            >= 8
    );

    // 4. MW >= 655,350 Da and extreme charge > +3,500.0 (proving i32 zero-truncation beyond i16::MAX)
    let neg_seq = parse_seq(&"D".repeat(150));
    let (neg_raw, neg_ovf) =
        RawSeqBiophys::from_polypeptide_with_overflow(PolypeptideSlice::full_length(&neg_seq));
    assert_eq!(neg_raw.charge_q, -127);
    assert!(neg_ovf.expect("neg charge").charge_x10().expect("exact") <= -1_400);

    let giant_lys = parse_seq(&"K".repeat(4_000));
    let (lys_raw, lys_ovf) =
        RawSeqBiophys::from_polypeptide_with_overflow(PolypeptideSlice::full_length(&giant_lys));
    assert_eq!(lys_raw.charge_q, 127);
    let lys_ovf = lys_ovf.expect("giant lys overflow");
    assert!(lys_ovf.charge_x10().expect("exact charge_x10") > i32::from(i16::MAX));
    assert!(lys_ovf.mw_da().expect("captured mw_da") < MW_OVERFLOW_THRESHOLD_DA);

    let giant_trp = parse_seq(&"W".repeat(3_600));
    let (_, giant_trp_ovf) =
        RawSeqBiophys::from_polypeptide_with_overflow(PolypeptideSlice::full_length(&giant_trp));
    let giant_mw = giant_trp_ovf.expect("giant trp").mw_da().expect("mw_da");
    assert!(giant_mw > MW_OVERFLOW_THRESHOLD_DA);
}

#[test]
fn test_pvovf1_wire_and_view_fail_closed_validation() {
    use crate::biophysics::{BiophysOverflowView, SeqBiophysOverflow};
    use crate::types::{
        BIOPHYS_OVERFLOW_TABLE_COUNT, BiophysOverflowTableId, PVOVF_BIOPHYS_MAGIC,
        RawBiophysOverflowHeader, aligned_overflow_array_byte_len,
        expected_biophys_overflow_byte_len,
    };

    #[repr(C, align(64))]
    #[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
    struct AlignedLine([u8; 64]);

    let sample = SeqBiophysOverflow {
        present_mask: 0x01FF,
        cys: 300,
        pro: 400,
        trp_tyr: 300,
        longest_idr: 400,
        a280_x100: 2_953,
        tm_helices: 16,
        coiled_coils: 8,
        mw_da: 710_000,
        charge_x10: 39_900,
    };
    assert_eq!(
        SeqBiophysOverflow::from_wire_bytes(sample.to_wire_bytes()),
        sample
    );

    let mut counts = [0u32; BIOPHYS_OVERFLOW_TABLE_COUNT];
    counts[BiophysOverflowTableId::Cys.as_usize()] = 2;
    let total_len = expected_biophys_overflow_byte_len(&counts).expect("valid len");
    let mut aligned = vec![AlignedLine([0u8; 64]); total_len / 64];
    let ids_off = 64usize;
    let vals_off = ids_off + aligned_overflow_array_byte_len(2, 4).expect("align");
    {
        let raw_mut: &mut [u8] = bytemuck::cast_slice_mut(&mut aligned);
        let hdr = RawBiophysOverflowHeader {
            magic: PVOVF_BIOPHYS_MAGIC,
            reserved_u32: 0,
            total_byte_len: total_len as u64,
            counts,
            reserved_u64: 0,
        };
        raw_mut[..64].copy_from_slice(bytemuck::bytes_of(&hdr));
        raw_mut[ids_off..ids_off + 8].copy_from_slice(bytemuck::cast_slice(&[2u32, 7u32]));
        raw_mut[vals_off..vals_off + 4].copy_from_slice(bytemuck::cast_slice(&[280u16, 512u16]));
    }
    let raw: &[u8] = bytemuck::cast_slice(&aligned);

    let view = BiophysOverflowView::parse_from_bytes(raw, 10, true).expect("valid PVOVF1");
    assert_eq!(view.lookup_cys(2), Some(280));
    assert_eq!(view.lookup_cys(7), Some(512));
    assert_eq!(view.lookup_cys(5), None);
    assert_eq!(
        view.cys_entries(),
        (&[2u32, 7u32][..], &[280u16, 512u16][..])
    );

    // Fail-closed checks: bad magic, non-zero padding, non-monotonic seq_ids, out-of-range seq_id, truncated tail
    let mut bad = aligned.clone();
    bytemuck::cast_slice_mut::<_, u8>(&mut bad)[0] = b'X';
    assert!(BiophysOverflowView::parse_from_bytes(bytemuck::cast_slice(&bad), 10, true).is_none());

    let mut bad_pad = aligned.clone();
    bytemuck::cast_slice_mut::<_, u8>(&mut bad_pad)[ids_off + 8] = 1;
    assert!(
        BiophysOverflowView::parse_from_bytes(bytemuck::cast_slice(&bad_pad), 10, true).is_none()
    );

    let mut bad_order = aligned.clone();
    bytemuck::cast_slice_mut::<_, u8>(&mut bad_order)[ids_off..ids_off + 8]
        .copy_from_slice(bytemuck::cast_slice(&[7u32, 2u32]));
    assert!(
        BiophysOverflowView::parse_from_bytes(bytemuck::cast_slice(&bad_order), 10, true).is_none()
    );
    assert!(BiophysOverflowView::parse_from_bytes(raw, 7, true).is_none());
    assert!(BiophysOverflowView::parse_from_bytes(&raw[..total_len - 8], 10, true).is_none());
}

#[test]
fn test_x_residue_tm_helices_hessa_parity_across_ingest_dto_and_packed() {
    use crate::packed::pack_residues_5bit;
    use crate::types::{PolypeptideSlice, SequenceTermini, unpack_topology_tm};

    for ascii in [
        "DDDDDDDDDDLLLLLLLLLXLLLLLLLLLLDDDDDDDDDD",
        "EEEEEEEEEEIIIIIIIIXXIIIIIIIIIIDDDDDDDDDD",
        "KKKKKKKKKKXXXXXXXXVVVVVVVVVVVVVVVVVVVVVVKKKKKKKKKK",
    ] {
        let seq = parse_seq(ascii);
        let packed = pack_residues_5bit(&seq);
        let poly = PolypeptideSlice::full_length(&seq);
        let raw = RawSeqBiophys::from_polypeptide(poly);
        let dto = BiophysicsSummaryDto::from_polypeptide(poly);
        let packed_tm = count_tm_helices_19_packed(
            PackedTopologyInput::with_termini(&packed, seq.len(), SequenceTermini::BOTH_INTACT)
                .with_sp_override(SignalPeptideOverride::Predicted),
        );
        assert_eq!(
            unpack_topology_tm(raw.topology_q),
            dto.tm_helices,
            "RawSeqBiophys vs BiophysicsSummaryDto tm_helices mismatch on {ascii}"
        );
        assert_eq!(
            packed_tm, dto.tm_helices,
            "packed vs residue tm_helices mismatch on {ascii}"
        );
    }
}

#[test]
fn test_compile_biophys_hybrid_asymmetric_preimages_and_sentinels() {
    use crate::predicates::{ChargeSentinelSide, CompOp, NumericPredicate, SentinelOverlap};

    // Acidic lower-sentinel pI (`pi = 1.5`) must NOT fold to empty (covers q == 0).
    let pi_low = NumericPredicate::compare(CompOp::Eq, 1.5)
        .compile_biophys_hybrid(BiophysicsMetric::IsoelectricPoint);
    assert!(!pi_low.possible.is_always_false());
    assert!(pi_low.is_narrow_sub_bin);

    // Off-grid pI (`pi = 5.02`) must cover adjacent possible bins.
    let pi_off = NumericPredicate::compare(CompOp::Eq, 5.02)
        .compile_biophys_hybrid(BiophysicsMetric::IsoelectricPoint);
    assert!(!pi_off.possible.is_always_false());
    assert!(pi_off.is_narrow_sub_bin);

    // `charge = 63.25` overlaps both q=+126 and sentinel q=+127 -> Mixed (never SentinelOnly).
    let q_edge = NumericPredicate::compare(CompOp::Eq, 63.25)
        .compile_biophys_hybrid(BiophysicsMetric::NetChargePh74);
    assert_eq!(q_edge.sentinel_overlap, SentinelOverlap::Mixed);
    assert_eq!(q_edge.charge_sentinel_side, ChargeSentinelSide::PosOnly);

    // `charge > 70.0` and `charge < -70.0` are purely above/below saturation -> SentinelOnly.
    let q_pos = NumericPredicate::compare(CompOp::Gt, 70.0)
        .compile_biophys_hybrid(BiophysicsMetric::NetChargePh74);
    assert_eq!(q_pos.sentinel_overlap, SentinelOverlap::SentinelOnly);
    assert_eq!(q_pos.charge_sentinel_side, ChargeSentinelSide::PosOnly);

    let q_neg = NumericPredicate::compare(CompOp::Lt, -70.0)
        .compile_biophys_hybrid(BiophysicsMetric::NetChargePh74);
    assert_eq!(q_neg.sentinel_overlap, SentinelOverlap::SentinelOnly);
    assert_eq!(q_neg.charge_sentinel_side, ChargeSentinelSide::NegOnly);

    // `a280 = 5.09` is Mixed; `a280 > 6.0` is SentinelOnly.
    let a280_edge = NumericPredicate::compare(CompOp::Eq, 5.09)
        .compile_biophys_hybrid(BiophysicsMetric::Uv280Extinction);
    assert_eq!(a280_edge.sentinel_overlap, SentinelOverlap::Mixed);

    let a280_hi = NumericPredicate::compare(CompOp::Gt, 6.0)
        .compile_biophys_hybrid(BiophysicsMetric::Uv280Extinction);
    assert_eq!(a280_hi.sentinel_overlap, SentinelOverlap::SentinelOnly);

    // `mw > 700_000` and `cys > 255` are SentinelOnly and never statically false.
    let mw_hi = NumericPredicate::compare(CompOp::Gt, 700_000.0)
        .compile_biophys_hybrid(BiophysicsMetric::MolecularWeightDa);
    assert_eq!(mw_hi.sentinel_overlap, SentinelOverlap::SentinelOnly);

    let cys_hi = NumericPredicate::compare(CompOp::Gt, 255.0)
        .compile_biophys_hybrid(BiophysicsMetric::CysCount);
    assert_eq!(cys_hi.sentinel_overlap, SentinelOverlap::SentinelOnly);
    assert!(!cys_hi.possible.is_always_false());
}

#[test]
fn test_bjellqvist_masked_cys_analytical_differential_and_cleavage_parity() {
    // 4-Cys zinc-finger-like sequence (inspired by FLZ1/FLZ13) with neutral-alkaline pI.
    let seq = parse_seq("MKELQACGRCGAVWSTHLDPCKKCGYVQNAERLKTGDFIY");
    let full_comp = AaComposition::from_residues(&seq);
    assert_eq!(full_comp.cys_count(), 4);
    let (masked_comp, applied) = full_comp.without_titratable_cys(4);
    assert_eq!(applied, 4);

    // Analytical Bjellqvist (1993) identity: removing m=4 titratable Cys (pKa = 9.00)
    // eliminates negative charge -m / (1 + 10^(9.00 - pH)), so Z_masked(pH) - Z_full(pH) == +4 / (1 + 10^(9.00 - pH)).
    for &ph in &[5.5_f64, 6.5, 7.0, 7.4, 8.0, 8.5, 9.0, 9.5, 10.0] {
        let delta_z = masked_comp.net_charge_at_ph_f64(ph) - full_comp.net_charge_at_ph_f64(ph);
        let expected_delta = 4.0_f64 / (1.0 + 10.0_f64.powf(9.00 - ph));
        assert!(
            (delta_z - expected_delta).abs() < 1e-12,
            "pH={ph}: delta_z={delta_z} != expected={expected_delta}"
        );
    }

    // Cleavage/mature profile must match strictly reduced IsoelectricBufferAuditDto bit-for-bit
    // (`INV-W15A-REDUCED-TIER1-PHYSICS-1`).
    let sp_none = SignalPeptideOverride::Curated {
        has_signal_peptide: false,
        cleavage_end: None,
    };
    let reduced_prof = evaluate_cleavage_and_mature_profile_with_sp(
        full(&seq),
        ConstructCompartmentIntent::Cytosolic,
        sp_none,
    );
    let buf_audit = evaluate_isoelectric_buffer_audit(&seq).expect("reduced seq");

    assert_eq!(
        reduced_prof.mature_pi.expect("mature pi").to_bits(),
        buf_audit.active_pi.to_bits()
    );
    assert_eq!(
        reduced_prof
            .mature_charge_ph74
            .expect("mature z74")
            .to_bits(),
        buf_audit.net_charge_ph74.to_bits()
    );
    assert_eq!(
        reduced_prof
            .expressed_charge_ph74
            .expect("expressed z74")
            .to_bits(),
        buf_audit.net_charge_ph74.to_bits()
    );
    assert_eq!(
        reduced_prof.expressed_pi.expect("expressed pi").to_bits(),
        buf_audit.active_pi.to_bits()
    );
}

#[test]
fn test_soluble_core_crop_contiguous_idr_union_is_permutation_invariant() {
    use crate::types::ConstructSpan1;

    let s1 =
        |start: u16, end: u16| ConstructSpan1::from_raw_1based(start, end).expect("valid span");
    let make_span = |start: u16, end: u16, prov: DisorderSpanProvenance| TopologySpanDto {
        kind: TopologySpanKind::LowComplexityIdr,
        span: s1(start, end),
        peak_score: 1.0,
        heptad_stutters: None,
        provenance: Some(prov),
    };
    let make_crop = |topology_spans: Vec<TopologySpanDto>| SolubleCoreCropDto {
        recommended_span: None,
        crop_applied: false,
        trimmed_n_term_residues: 0,
        trimmed_c_term_residues: 0,
        signal_peptide_cleavage_pos: None,
        topology_spans,
        rationale: Vec::new(),
        removed_functional_motifs: Vec::new(),
    };

    // Mixed provenances separated by <= 3 aa gaps (gap=1 between 10..=39 & 41..=69, gap=3 between 41..=69 & 73..=99)
    // plus a disjoint span separated by 4 aa (104..=120 -> MUST NOT bridge).
    let canonical = vec![
        make_span(10, 39, DisorderSpanProvenance::Confirmed3d),
        make_span(41, 69, DisorderSpanProvenance::Fallback1d),
        make_span(73, 99, DisorderSpanProvenance::Confirmed3d),
        make_span(104, 120, DisorderSpanProvenance::Fallback1d),
        TopologySpanDto {
            kind: TopologySpanKind::CoiledCoil,
            span: s1(130, 190),
            peak_score: 0.9,
            heptad_stutters: None,
            provenance: None,
        },
    ];
    let permuted = vec![
        canonical[3],
        canonical[4],
        canonical[1],
        canonical[2],
        canonical[0],
    ];

    let crop_a = make_crop(canonical);
    let crop_b = make_crop(permuted);

    assert_eq!(
        crop_a.contiguous_idr_union_spans(),
        vec![s1(10, 99), s1(104, 120)]
    );
    assert_eq!(
        crop_b.contiguous_idr_union_spans(),
        vec![s1(10, 99), s1(104, 120)]
    );
    assert_eq!(crop_a.max_idr_span_len(), 90);
    assert_eq!(crop_b.max_idr_span_len(), 90);
    assert_eq!(crop_a.max_idr_span_len_q(), 90);
    assert_eq!(crop_a.longest_idr_span(), Some(s1(10, 99)));
    assert_eq!(crop_b.longest_idr_span(), Some(s1(10, 99)));

    // Empty and >= 255 saturation edge cases.
    let empty = make_crop(Vec::new());
    assert_eq!(empty.max_idr_span_len(), 0);
    assert_eq!(empty.longest_idr_span(), None);

    let huge = make_crop(vec![make_span(1, 320, DisorderSpanProvenance::Confirmed3d)]);
    assert_eq!(huge.max_idr_span_len(), 320);
    assert_eq!(huge.max_idr_span_len_q(), 255);
}

#[test]
fn test_wave_a1_selenocysteine_biophysics_titration_bounds_and_prosite_pruning() {
    use crate::packed::pack_residues_5bit;
    use crate::prosite::{CURATED_MOTIFS, PrositePattern, resolve_named_motif};

    // 1. Exact Selenocysteine (U) mass (150.035 Da), pKa = 5.20, Q74_SEC ≈ -0.99373,
    //    packed 5-bit parity, LinearPiPredicate parity, and scan_composition_and_hydro_w19 parity.
    let pure_u = parse_seq("UUU");
    let comp_u = AaComposition::from_residues(&pure_u);
    assert_eq!(comp_u.canonical_len(), 0);
    assert_eq!(comp_u.total_len(), 3);
    assert_eq!(comp_u.sec_count(), 3);
    assert_eq!(comp_u.non_canonical, 0);
    let expected_mw_u = 18.015_28_f32 + 3.0 * SELENOCYSTEINE_RESIDUE_MASS_DA;
    assert!((comp_u.molecular_weight_da() - expected_mw_u).abs() < 1e-3);
    assert!(
        (residue_charge_ph74(Residue::U, false, false) - Q74_SEC).abs() < 1e-6,
        "residue_charge_ph74(U) must match Q74_SEC"
    );
    assert!((Q74_SEC - (-1.0_f32 / (1.0_f32 + 10.0_f32.powf(5.2_f32 - 7.4_f32)))).abs() < 1e-6);
    assert!((comp_u.net_charge_ph74() - comp_u.net_charge_at_ph(7.4)).abs() < 1e-4);
    let packed_u = pack_residues_5bit(&pure_u);
    assert_eq!(
        AaComposition::from_packed_5bit(&packed_u, u16::try_from(pure_u.len()).unwrap()),
        Some(comp_u)
    );
    let pi_u = comp_u.isoelectric_point();
    assert!(
        pi_u > 3.5 && pi_u < 4.5,
        "pure UUU (pKa_C=3.55, pKa_U=5.20, pKa_N=7.50) must have acidic pI ~4.10, got {pi_u}"
    );
    let pred_lo = LinearPiPredicate::from_predicate(|p| p >= pi_u - 0.05 && p <= pi_u + 0.05);
    assert!(pred_lo.matches(&comp_u));
    let pred_hi = LinearPiPredicate::from_predicate(|p| p >= pi_u + 0.25);
    assert!(!pred_hi.matches(&comp_u));

    // Mixed sequence with U: scan_composition_and_hydro_w19 must match max_hydropathy_window_19 identically
    let mixed_u = parse_seq("MKACDEFGHIKLMNPQRSTVWYUAAVVLLIIU");
    let (comp_m, _total_m, hydro_scan) = scan_composition_and_hydro_w19(&mixed_u);
    assert_eq!(comp_m.sec_count(), 2);
    assert_eq!(comp_m.non_canonical, 0);
    let hydro_direct = max_hydropathy_window_19(&mixed_u);
    assert_eq!(
        hydro_scan.to_bits(),
        hydro_direct.to_bits(),
        "scan_composition_and_hydro_w19 must match max_hydropathy_window_19 when sec_count > 0"
    );
    let packed_m = pack_residues_5bit(&mixed_u);
    assert_eq!(
        AaComposition::from_packed_5bit(&packed_m, u16::try_from(mixed_u.len()).unwrap()),
        Some(comp_m)
    );

    // Two-sided mass bounds for U preserve zero-reingest soundness for legacy (110 Da) and new (150.04 Da) vaults
    assert_eq!(RESIDUE_MASS_TENTHS_FLOOR[23], 1100);
    assert_eq!(RESIDUE_MASS_TENTHS_CEIL[23], 1501);

    // PROSITE 9-rank electrostatic bounds: <U(8) and <{DE}(8) must soundly bound both post-A1 U (pKa=5.2)
    // and legacy-vault neutral-U sequences (zero false negatives on pre-A1 vaults!).
    let u8_seq = parse_seq("UUUUUUUU");
    let u8_comp = AaComposition::from_residues(&u8_seq);
    let u8_legacy_comp = AaComposition::from_raw_parts([0u16; 20], 8);
    for pat in ["<U(8)", "<{DE}(8)"] {
        let compiled = PrositePattern::compile(pat).expect("compile motif");
        assert!(compiled.is_match(full(&u8_seq)));
        let bounds = compiled.synthesized_terminal_bounds();
        for (_term, kind, _win, lb) in &bounds {
            if *kind == TerminalMetricKind::NetChargePh74 {
                assert!(
                    u8_comp.net_charge_ph74() >= *lb - 1e-3,
                    "{pat}: new U charge {} < lb {lb}",
                    u8_comp.net_charge_ph74()
                );
                assert!(
                    u8_legacy_comp.net_charge_ph74() >= *lb - 1e-3,
                    "{pat}: legacy U charge {} < lb {lb}",
                    u8_legacy_comp.net_charge_ph74()
                );
            }
        }
    }

    // 2. Hard-deleted @dibasic_proteolysis and retired @furin_dibasic
    assert!(resolve_named_motif("dibasic_proteolysis").is_err());
    assert!(CURATED_MOTIFS.iter().all(|m| m.id != "dibasic_proteolysis"));
    assert!(resolve_named_motif("furin_dibasic").is_err());
    assert!(CURATED_MOTIFS.iter().all(|m| m.id != "furin_dibasic"));
}

#[test]
fn test_wave_a1_membrane_tm_crop_preservation_and_positive_inside_topology() {
    use crate::types::ConstructSpan1;

    let mk_tm = |s: u16, e: u16| TopologySpanDto {
        kind: TopologySpanKind::TransmembraneHelix,
        span: ConstructSpan1::from_raw_1based(s, e).expect("tm span"),
        peak_score: 2.0,
        heptad_stutters: None,
        provenance: None,
    };

    // Multi-pass membrane protein with N-terminal TM1, internal soluble domain, C-terminal TM2,
    // and disordered/polar flanks: under Membrane intent, ALL detected Hessa TM helices MUST survive!
    let seq = parse_seq(concat!(
        "MKKR",                                             // cytosolic N-tail (4 aa, +3 K/R)
        "LLLLIIIIVVVVLLLLIIIIVVV",                          // TM1 (23 aa)
        "DDEEQQSSNNTTAAKKRREEDDGGAASSTTDDQQEEKKRRGGAAVVDD", // 48-aa loop
        "VVVVLLLLIIIIVVVVLLLLIII",                          // TM2 (23 aa)
        "KKRRDDEEQQ"                                        // C-tail (10 aa)
    ));
    let crop_mem = compute_soluble_core_crop_with_request(
        &SolubleCoreCropRequest::new(full(&seq)).with_intent(ConstructCompartmentIntent::Membrane),
    );
    let tm_spans: Vec<_> = crop_mem
        .topology_spans
        .iter()
        .filter(|s| s.kind == TopologySpanKind::TransmembraneHelix)
        .collect();
    assert!(
        tm_spans.len() >= 2,
        "expected >= 2 TM helices detected, got {:?}",
        crop_mem.topology_spans
    );
    if let Some(span) = crop_mem.recommended_span {
        for tm in &tm_spans {
            assert!(
                span.start_1based() <= tm.span.start_1based()
                    && span.end_1based() >= tm.span.end_1based(),
                "Membrane intent must preserve TM helix {:?} inside crop {:?}",
                tm.span,
                span
            );
        }
    }

    // Positive-inside topology predictor (von Heijne 1986):
    // 1. SP+ always yields LumenalOrPeriplasmicOutside
    assert_eq!(
        predict_membrane_n_term_topology(&seq, &[mk_tm(5, 27)], true),
        MembraneNTermTopology::LumenalOrPeriplasmicOutside
    );
    // 2. Type-II (N-in): K/R enriched on N-side of TM1 (even loop 0) -> CytosolicInside
    let type2 = parse_seq("MKKKRRRAAALLLLIIIIVVVVLLLLIIIIVVVAAADDDDEEEE");
    assert_eq!(
        predict_membrane_n_term_topology(&type2, &[mk_tm(11, 33)], false),
        MembraneNTermTopology::CytosolicInside
    );
    // 3. Type-III (N-out): K/R enriched on C-side of TM1 (odd loop 1) -> LumenalOrPeriplasmicOutside
    let type3 = parse_seq("MDDDDEEEEALLLLIIIIVVVVLLLLIIIIVVVAAAKKKRRRRR");
    assert_eq!(
        predict_membrane_n_term_topology(&type3, &[mk_tm(11, 33)], false),
        MembraneNTermTopology::LumenalOrPeriplasmicOutside
    );
    // 4. Short <= 30 aa internal loop between TM1 & TM2 must NOT double-count K/R
    let short_loop = parse_seq(concat!(
        "MKK",                     // loop 0 (even): 2 K/R
        "LLLLIIIIVVVVLLLLIIIIVVV", // TM1: 4..=26
        "AAKKAA", // loop 1 (odd, len 6 <= 30): 2 K/R (if double-counted -> 4 -> N_out!)
        "LLLLIIIIVVVVLLLLIIIIVVV", // TM2: 33..=55
        "KK"      // loop 2 (even): 2 K/R -> total even = 4 vs odd = 2 -> CytosolicInside
    ));
    assert_eq!(
        predict_membrane_n_term_topology(&short_loop, &[mk_tm(4, 26), mk_tm(33, 55)], false),
        MembraneNTermTopology::CytosolicInside
    );
}

fn build_test_soa_with_ovf_and_fp(
    num_seqs: usize,
    fingerprint: u64,
) -> (Vec<RawSoaBiophysHeader>, usize) {
    use crate::types::{
        BIOPHYS_OVERFLOW_TABLE_COUNT, PVOVF_BIOPHYS_MAGIC, RawBiophysColumnDesc,
        RawBiophysOverflowHeader, RawVaultColumnStats, TOPOLOGY_CC_SENTINEL, TOPOLOGY_IDR_SENTINEL,
        TOPOLOGY_TM_SENTINEL, aligned_cluster_termini_zones_byte_len,
        aligned_overflow_array_byte_len, aligned_soa_column_byte_len,
        expected_biophys_overflow_byte_len, pack_topology_q, soa_biophys_zones_offset,
        soa_cluster_termini_zones_offset, soa_intact_c_term_bits_offset,
        soa_intact_n_term_bits_offset,
    };

    let hdr_len = core::mem::size_of::<RawSoaBiophysHeader>();
    let col_stride = aligned_soa_column_byte_len(num_seqs);
    let zones_off = soa_biophys_zones_offset(num_seqs, 0);
    let n_bits_off = soa_intact_n_term_bits_offset(num_seqs, 0, 0);
    let c_bits_off = soa_intact_c_term_bits_offset(num_seqs, 0, 0);
    let cz_off = soa_cluster_termini_zones_offset(num_seqs, 0, 0);
    let ovf_off = cz_off
        + aligned_cluster_termini_zones_byte_len(0)
        + core::mem::size_of::<RawVaultColumnStats>();

    let mut ovf_counts = [0u32; BIOPHYS_OVERFLOW_TABLE_COUNT];
    ovf_counts[crate::types::BiophysOverflowTableId::LongestIdr.as_usize()] = 1;
    ovf_counts[crate::types::BiophysOverflowTableId::TmHelices.as_usize()] = 1;
    ovf_counts[crate::types::BiophysOverflowTableId::CoiledCoils.as_usize()] = 1;
    let ovf_len = expected_biophys_overflow_byte_len(&ovf_counts).expect("ovf len");
    let total_len = ovf_off + ovf_len;

    let mut aligned: Vec<RawSoaBiophysHeader> =
        vec![bytemuck::Zeroable::zeroed(); total_len.div_ceil(hdr_len)];
    let buf: &mut [u8] = &mut bytemuck::cast_slice_mut(&mut aligned)[..total_len];

    let mut columns = [RawBiophysColumnDesc::default(); BiophysicsColumnId::COUNT];
    for (i, desc) in columns.iter_mut().enumerate() {
        desc.column_id = u8::try_from(i).expect("fits");
        desc.offset = (hdr_len + i * col_stride) as u64;
        desc.byte_len = u32::try_from(num_seqs).expect("fits");
    }
    let hdr = RawSoaBiophysHeader {
        magic: PVSOA_BIOPHYS_MAGIC,
        num_seqs: num_seqs as u64,
        num_multi_clusters: 0,
        zones_offset: zones_off as u64,
        columns,
        intact_n_term_bits_offset: n_bits_off as u64,
        intact_c_term_bits_offset: c_bits_off as u64,
        cluster_termini_zones_offset: cz_off as u64,
        biophys_algo_fingerprint: fingerprint,
    };
    buf[..hdr_len].copy_from_slice(bytemuck::bytes_of(&hdr));

    let topo_off = hdr_len + BiophysicsColumnId::Topology.as_usize() * col_stride;
    let idr_off = hdr_len + BiophysicsColumnId::LongestIdr.as_usize() * col_stride;
    buf[topo_off] = pack_topology_q(3, 2, true);
    buf[idr_off] = 42;
    buf[topo_off + 1] = pack_topology_q(TOPOLOGY_TM_SENTINEL, TOPOLOGY_CC_SENTINEL, false);
    buf[idr_off + 1] = TOPOLOGY_IDR_SENTINEL;

    let ovf_hdr = RawBiophysOverflowHeader {
        magic: PVOVF_BIOPHYS_MAGIC,
        counts: ovf_counts,
        reserved_u32: 0,
        total_byte_len: ovf_len as u64,
        reserved_u64: 0,
    };
    let mut cur = ovf_off;
    buf[cur..cur + 64].copy_from_slice(bytemuck::bytes_of(&ovf_hdr));
    cur += 64;
    let id_stride = aligned_overflow_array_byte_len(1, 4).expect("id stride");
    let u16_stride = aligned_overflow_array_byte_len(1, 2).expect("u16 stride");
    let u8_stride = aligned_overflow_array_byte_len(1, 1).expect("u8 stride");
    buf[cur..cur + 4].copy_from_slice(&1u32.to_le_bytes());
    cur += id_stride;
    buf[cur..cur + 2].copy_from_slice(&310u16.to_le_bytes());
    cur += u16_stride;
    buf[cur..cur + 4].copy_from_slice(&1u32.to_le_bytes());
    cur += id_stride;
    buf[cur] = 17u8;
    cur += u8_stride;
    buf[cur..cur + 4].copy_from_slice(&1u32.to_le_bytes());
    cur += id_stride;
    buf[cur] = 9u8;
    cur += u8_stride;
    assert_eq!(cur, total_len);
    (aligned, total_len)
}

#[test]
fn test_section6_biophys_algo_fingerprint_validation_and_pvovf1_topology() {
    use crate::types::CURRENT_BIOPHYS_ALGO_FINGERPRINT;

    assert_ne!(CURRENT_BIOPHYS_ALGO_FINGERPRINT, 0);
    assert_eq!(core::mem::size_of::<RawSoaBiophysHeader>(), 320);
    assert_eq!(core::mem::align_of::<RawSoaBiophysHeader>(), 64);

    let num_seqs = 4usize;
    let (mut aligned, total_len) =
        build_test_soa_with_ovf_and_fp(num_seqs, CURRENT_BIOPHYS_ALGO_FINGERPRINT);
    let buf: &[u8] = &bytemuck::cast_slice(&aligned)[..total_len];

    assert_eq!(
        SoaBiophysView::read_header_fingerprint(buf),
        Some(CURRENT_BIOPHYS_ALGO_FINGERPRINT)
    );
    let soa = SoaBiophysView::from_bytes(buf, num_seqs, 0).expect("valid fingerprint");
    let soa_val =
        SoaBiophysView::from_validated_bytes(buf, num_seqs, 0).expect("valid from_validated_bytes");
    assert_eq!(
        soa.biophys_algo_fingerprint(),
        CURRENT_BIOPHYS_ALGO_FINGERPRINT
    );
    assert_eq!(
        soa_val.biophys_algo_fingerprint(),
        CURRENT_BIOPHYS_ALGO_FINGERPRINT
    );
    assert_eq!(
        (
            soa.exact_tm_helices(0),
            soa.exact_coiled_coils(0),
            soa.exact_longest_idr(0)
        ),
        (3, 2, 42)
    );
    assert_eq!(
        (
            soa.exact_tm_helices(1),
            soa.exact_coiled_coils(1),
            soa.exact_longest_idr(1)
        ),
        (17, 9, 310)
    );
    assert!(!soa.has_unresolved_topology_sentinel(1));
    assert_eq!(
        soa.exact_topology_metrics(1),
        Some(ConstructTopologyMetrics {
            has_signal_peptide: false,
            signal_peptide_end: 0,
            tm_helices: 17,
            coiled_coils: 9,
            longest_idr: 310,
        })
    );
    assert!(soa.exact_topology_metrics(num_seqs).is_none());

    for bad_fp in [0u64, CURRENT_BIOPHYS_ALGO_FINGERPRINT ^ 1] {
        let (bad_aligned, bad_len) = build_test_soa_with_ovf_and_fp(num_seqs, bad_fp);
        let bad_buf: &[u8] = &bytemuck::cast_slice(&bad_aligned)[..bad_len];
        assert_eq!(
            SoaBiophysView::read_header_fingerprint(bad_buf),
            Some(bad_fp)
        );
        assert!(SoaBiophysView::from_bytes(bad_buf, num_seqs, 0).is_none());
        assert!(SoaBiophysView::from_validated_bytes(bad_buf, num_seqs, 0).is_none());
    }

    assert!(SoaBiophysView::read_header_fingerprint(&buf[..16]).is_none());
    let bad_magic_buf: &mut [u8] = &mut bytemuck::cast_slice_mut(&mut aligned)[..total_len];
    bad_magic_buf[0] ^= 0xFF;
    assert!(SoaBiophysView::read_header_fingerprint(bad_magic_buf).is_none());
}

#[test]
fn test_biophysics_summary_dto_from_polypeptide_with_stored_topology() {
    let seq = parse_seq("ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY");
    let live_dto = BiophysicsSummaryDto::from_polypeptide(full(&seq));
    let stored_dto = BiophysicsSummaryDto::from_polypeptide_with_stored_topology(
        full(&seq),
        ConstructTopologyMetrics {
            has_signal_peptide: true,
            signal_peptide_end: 0,
            tm_helices: 19,
            coiled_coils: 11,
            longest_idr: 400,
        },
        SignalPeptideProvenance::Curated,
    );
    assert_eq!(
        (
            stored_dto.pi,
            stored_dto.gravy,
            stored_dto.mw_da,
            stored_dto.max_hydro_19,
            stored_dto.cys_count,
        ),
        (
            live_dto.pi,
            live_dto.gravy,
            live_dto.mw_da,
            live_dto.max_hydro_19,
            live_dto.cys_count,
        )
    );
    assert_eq!(
        (
            stored_dto.tm_helices,
            stored_dto.coiled_coils,
            stored_dto.longest_idr,
            stored_dto.has_signal_peptide,
        ),
        (19, 11, 400, true)
    );
    assert_eq!(
        stored_dto.signal_peptide_provenance,
        Some(SignalPeptideProvenance::Curated)
    );
}

#[test]
fn test_pyrrolysine_mw_packed_bounds_and_pvovf1() {
    let pyl_100 = vec![Residue::O; 100];
    let comp = AaComposition::from_residues(&pyl_100);
    assert_eq!(comp.pyl_count(), 100);
    assert_eq!(comp.total_len(), 100);
    let expected_mw = TERMINAL_WATER_MASS_DA + 100.0 * PYRROLYSINE_RESIDUE_MASS_DA;
    assert!(
        (comp.molecular_weight_da() - expected_mw).abs() < 0.05,
        "O_100 mw_da={} != expected {expected_mw}",
        comp.molecular_weight_da()
    );
    let packed = crate::packed::pack_residues_5bit(&pyl_100);
    let from_packed = AaComposition::from_packed_5bit(&packed, 100).expect("packed");
    assert_eq!(from_packed, comp);
    let (lo_t, hi_t) = comp.residue_mass_tenths_bounds();
    assert_eq!(lo_t, 100 * 2_372);
    assert_eq!(hi_t, 100 * 2_374);

    // O_3000 has exact MW ~ 711,912 Da > 655,350 Da despite len=3000 < old 3491 threshold
    let pyl_3000 = vec![Residue::O; 3_000];
    let (_raw, ovf) =
        RawSeqBiophys::from_polypeptide_with_overflow(PolypeptideSlice::full_length(&pyl_3000));
    let exact_ovf_mw = ovf
        .expect("O_3000 must emit PVOVF1::MwDa")
        .mw_da()
        .expect("mw_da");
    let expected_3000 = TERMINAL_WATER_MASS_DA + 3_000.0 * PYRROLYSINE_RESIDUE_MASS_DA;
    assert!(
        (f64::from(exact_ovf_mw) - f64::from(expected_3000)).abs() <= 1.0,
        "O_3000 PVOVF1 mw_da={exact_ovf_mw} != {expected_3000}"
    );
}

#[test]
fn test_instability_index_without_replacement_exact_homopolymer_parity() {
    for &res in &Residue::ALL[..20] {
        for len in [2_usize, 5, 20, 100] {
            let seq = vec![res; len];
            let exact = instability_index_residues(&seq);
            let mean_field = AaComposition::from_residues(&seq).instability_index();
            assert!(
                (exact - mean_field).abs() < 1e-3,
                "homopolymer {res:?}x{len}: exact={exact} vs without-replacement mean_field={mean_field}"
            );
        }
    }
    // Single residue has 0 dipeptides -> 0.0
    assert_eq!(
        AaComposition::from_residues(&[Residue::A]).instability_index(),
        0.0
    );
}

#[test]
fn test_coiled_coil_21_to_28_transition_after_proline_preserves_prefix_and_harbury() {
    // Proline breaker at 1-based pos 5 (`GGGGP`), followed by a 6-aa prefix (`KELEEK`, pos 6..=11)
    // and 4 canonical heptads (`LKELEEK` * 4, pos 12..=39). At pos 32, the 21-aa window `12..=32`
    // triggers FIRST (only 27 residues since Proline), then at pos 33 the first Proline-free
    // 28-aa window `6..=33` opens with `window.start_pos (6) < last.span.start_1based() (12)`.
    // `CoiledCoilSpanTracker::emit_active` must extend the span start back to pos 6 (not drop
    // those 6 N-terminal heptad residues) and accumulate Harbury core counts across the prefix.
    let seq = parse_seq(&format!("GGGGPKELEEK{}GGGGGG", "LKELEEK".repeat(4)));
    let crop = compute_soluble_core_crop(full(&seq));
    let cc_spans: Vec<_> = crop
        .topology_spans
        .iter()
        .filter(|s| s.kind == TopologySpanKind::CoiledCoil)
        .collect();
    assert_eq!(cc_spans.len(), 1, "expected 1 merged coiled-coil rod");
    let cc = cc_spans[0];
    assert_eq!(
        cc.span.start_1based(),
        6,
        "21->28 aa merge after Proline must preserve N-terminal heptad prefix back to pos 6 (got {}..={})",
        cc.span.start_1based(),
        cc.span.end_1based()
    );
    assert!(
        cc.span.end_1based() >= 38,
        "windowless HMM coiled-coil span must extend across the heptad core up to the C-terminal Gly cap (got end={})",
        cc.span.end_1based()
    );
}

#[test]
fn test_seg20_unknown_x_and_min_bits_peak_and_top_idp_unit_separation() {
    // 1. Pure X_20 and X_30 must NEVER trigger SEG-20 low-complexity IDR and must score 0.0 continuous deficit
    let x_only = parse_seq(&"X".repeat(30));
    assert_eq!(longest_idr_seg20(full(&x_only)), 0);
    let x_prof = eval_idr_component_profile(full(&x_only));
    assert!(
        x_prof.seg20_score.iter().all(|&s| s == 0.0),
        "pure X_30 must have zero SEG-20 continuous deficit scores"
    );
    assert!(x_prof.seg20_spans.is_empty());

    // 2. Q_10 X_10 (10 canonical Qs >= SEG20_MIN_CANONICAL_RESIDUES, H_canon = 0.0 bits) MUST trigger SEG-20
    let q10_x10 = parse_seq("QQQQQQQQQQXXXXXXXXXX");
    assert_eq!(
        longest_idr_seg20(full(&q10_x10)),
        20,
        "Q_10 X_10 (10 canonical Qs, H=0.0 bits) must be detected as low-complexity IDR"
    );
    let q_prof = eval_idr_component_profile(full(&q10_x10));
    let expected_deficit = 10.0_f32.log2();
    assert!(
        (q_prof.seg20_score[0] - expected_deficit).abs() < 0.02,
        "Q_10 X_10 continuous SEG-20 deficit must equal log2(10)={expected_deficit:.4} (got {})",
        q_prof.seg20_score[0]
    );

    // 3. Hydrophobic L_10 X_10 (10 canonical Ls, KD = +3.8) must remain rejected by proportional KD guard
    //    in both SEG-20 topology spans and continuous SEG-20 disorder scores
    let l10_x10 = parse_seq("LLLLLLLLLLXXXXXXXXXX");
    let l_prof = eval_idr_component_profile(full(&l10_x10));
    assert!(
        l_prof.seg20_spans.is_empty(),
        "hydrophobic L_10 X_10 must be rejected by the proportional KD hydrophobic guard in SEG-20 spans"
    );
    assert!(
        l_prof.seg20_score.iter().all(|&s| s == 0.0),
        "hydrophobic L_10 X_10 must have 0.0 continuous SEG-20 disorder score"
    );

    // 4. Pure SEG-20 poly-Q span flanked by globular sequence must report minimum Shannon bits (0.0),
    //    NOT maximum bits (~2.19)
    let globular = "MKVIFLKDWCEYGHNPQRST";
    let poly_q_with_flanks = parse_seq(&format!("{globular}{}{globular}", "Q".repeat(28)));
    let crop = compute_soluble_core_crop(full(&poly_q_with_flanks));
    let idr_spans: Vec<_> = crop
        .topology_spans
        .iter()
        .filter(|s| s.kind == TopologySpanKind::LowComplexityIdr)
        .collect();
    assert!(!idr_spans.is_empty(), "expected IDR span for poly-Q tract");
    let seg_prof = eval_idr_component_profile(full(&poly_q_with_flanks));
    assert!(!seg_prof.seg20_spans.is_empty());
    assert!(
        seg_prof.seg20_spans[0].peak_score < 0.05,
        "SEG-20 poly-Q span peak_score must reflect minimum Shannon entropy (~0.0 bits), got {}",
        seg_prof.seg20_spans[0].peak_score
    );
}

#[test]
#[expect(
    clippy::cast_possible_truncation,
    reason = "Bjellqvist partial charges lie in [-1.0, 1.0] and round to exact f32 constants"
)]
fn test_wave4b_bjellqvist_v2_q74_luts_and_edge_termini() {
    for (slot, &pka_n) in super::PKA_N_TERM_F64_LUT.iter().enumerate() {
        let expected = (1.0_f64 / (1.0 + 10.0_f64.powf(7.4 - pka_n))) as f32;
        assert_eq!(
            super::Q74_N_TERM_LUT[slot].to_bits(),
            expected.to_bits(),
            "Q74_N_TERM_LUT[{slot}] (pKa={pka_n}) mismatch"
        );
    }
    for (slot, &pka_c) in super::PKA_C_TERM_F64_LUT.iter().enumerate() {
        let expected = (-1.0_f64 / (1.0 + 10.0_f64.powf(pka_c - 7.4))) as f32;
        assert_eq!(
            super::Q74_C_TERM_LUT[slot].to_bits(),
            expected.to_bits(),
            "Q74_C_TERM_LUT[{slot}] (pKa={pka_c}) mismatch"
        );
    }
    assert_eq!(AaComposition::from_residues(&[]).n_term(), None);
    assert_eq!(AaComposition::from_residues(&[]).c_term(), None);
    let single_p = AaComposition::from_residues(&[Residue::P]);
    assert_eq!(single_p.n_term(), Some(Residue::P));
    assert_eq!(single_p.c_term(), Some(Residue::P));
    let mut_seq = [Residue::M, Residue::A, Residue::A, Residue::L];
    let mut_comp = AaComposition::from_residues(&mut_seq)
        .with_substitution_at_pos(0, 4, Residue::M, Residue::P)
        .with_substitution_at_pos(3, 4, Residue::L, Residue::E);
    assert_eq!(
        mut_comp,
        AaComposition::from_residues(&[Residue::P, Residue::A, Residue::A, Residue::E])
    );
}

#[test]
#[expect(
    clippy::cast_possible_truncation,
    reason = "Bounded polypeptide net charge fits finite IEEE-754 f32"
)]
fn test_wave4b_bjellqvist_v2_residue_specific_termini_all_27_pairs_and_cutpoints() {
    use crate::packed::pack_residues_5bit;

    let n_reps = [
        Residue::L,
        Residue::M,
        Residue::G,
        Residue::A,
        Residue::S,
        Residue::T,
        Residue::P,
        Residue::V,
        Residue::E,
    ];
    let c_reps = [Residue::L, Residue::D, Residue::E];
    let pred_mid = LinearPiPredicate::from_predicate(|pi| (4.5..=8.5).contains(&pi));

    for &n_res in &n_reps {
        for &c_res in &c_reps {
            let seq = vec![
                n_res,
                Residue::A,
                Residue::H,
                Residue::K,
                Residue::D,
                Residue::C,
                Residue::Y,
                Residue::I,
                c_res,
            ];
            let comp = AaComposition::from_residues(&seq);
            assert_eq!(comp.n_term(), Some(n_res));
            assert_eq!(comp.c_term(), Some(c_res));
            let packed = pack_residues_5bit(&seq);
            assert_eq!(AaComposition::from_packed_5bit(&packed, 9), Some(comp));
            assert_eq!(scan_composition_and_hydro_w19(&seq).0, comp);

            let z74_fast = comp.net_charge_ph74();
            assert!((z74_fast - comp.net_charge_at_ph_f64(7.4) as f32).abs() <= 1e-5);
            let curve = comp.compute_charge_curve_ph55_95_f64_including_termini();
            for (k, &zk) in curve.iter().enumerate() {
                let ph = 5.50_f64 + 0.25_f64 * f64::from(u8::try_from(k).unwrap());
                assert!((zk - comp.net_charge_at_ph_f64(ph)).abs() < 1e-12);
                if k > 0 {
                    assert!(
                        zk < curve[k - 1],
                        "strict monotonicity violated at knot {k}"
                    );
                }
            }
            let pi = comp.isoelectric_point();
            assert_eq!(pred_mid.matches(&comp), (4.5..=8.5).contains(&pi));
            let pi_q = quantize_pi_q_with_total(&comp, 9);
            if pi_q > 0 && pi_q < 255 {
                let q_center = 2.00_f32 + 0.05_f32 * f32::from(pi_q);
                assert!((pi - q_center).abs() <= 0.03);
            }
            let term_res = eval_terminal_biophysics_residues(
                &seq,
                TerminusKind::NTerm,
                24,
                SequenceTermini::BOTH_INTACT,
            );
            let term_pck = eval_terminal_biophysics_packed(
                &packed,
                seq.len(),
                TerminusKind::NTerm,
                24,
                SequenceTermini::BOTH_INTACT,
            );
            assert!((term_res.net_charge_ph74 - z74_fast).abs() < 1e-4);
            assert!((term_pck.net_charge_ph74 - z74_fast).abs() < 1e-4);
            let (masked, cnt) = comp.without_titratable_cys(1);
            assert_eq!(cnt, 1);
            assert_eq!(masked.n_term(), Some(n_res));
            assert_eq!(masked.c_term(), Some(c_res));
        }
    }
}

#[test]
fn detect_secreted_furin_liability_and_engineered_linker_builder() {
    use crate::types::ConstructSpan1;

    // Furin R-x-[RK]-R-{P}: detected under Secreted when P1' != P, ignored under Cytosolic or P1' == P or C-term
    let seq_ok = parse_seq("AAAARAKRAAAA");
    assert!(
        detect_secreted_furin_liability(&seq_ok, 4, 8, ConstructCompartmentIntent::Secreted)
            .is_some()
    );
    assert!(
        detect_secreted_furin_liability(&seq_ok, 4, 8, ConstructCompartmentIntent::Cytosolic)
            .is_none()
    );
    let seq_pro = parse_seq("AAAARAKRPAAA");
    assert!(
        detect_secreted_furin_liability(&seq_pro, 4, 8, ConstructCompartmentIntent::Secreted)
            .is_none()
    );
    let seq_cterm = parse_seq("AAAARAKR");
    assert!(
        detect_secreted_furin_liability(&seq_cterm, 4, 8, ConstructCompartmentIntent::Secreted)
            .is_none()
    );
    assert!(
        detect_secreted_furin_liability(&seq_ok, 4, 99, ConstructCompartmentIntent::Secreted)
            .is_none()
    );

    // Core synthetic linker motifs
    assert!(contains_core_synthetic_linker_motif(&parse_seq("AAGGGGSA")));
    assert!(contains_core_synthetic_linker_motif(&parse_seq("EAAAK")));
    assert!(!contains_core_synthetic_linker_motif(&parse_seq(
        "ACDEFGHIK"
    )));

    // Engineered linker DTO builder: Zhou (2001) WLC 0.50 (relaxed), 0.75 (boundary), 0.90 (strained),
    // plus OOB and non-finite coordinates
    let seq_lnk = parse_seq("AAAAGGGGSRAKRAAAA");
    let span = ConstructSpan1::from_raw_1based(5, 13).expect("span");
    let contour = TRANS_PEPTIDE_CA_STEP_A * 10.0; // L=9 => L+1 = 10 steps = 38.0 Å; 0.75 * L_c = 28.5 Å
    let relaxed = build_engineered_linker_audit_dto(
        &seq_lnk,
        span,
        LinkerClass::FlexibleGs,
        ConstructCompartmentIntent::Secreted,
        Some(([0.0, 0.0, 0.0], [0.50 * contour, 0.0, 0.0])),
    )
    .expect("relaxed linker");
    assert!(!relaxed.is_geometrically_strained);
    assert_eq!(relaxed.end_to_end_distance_a, Some(19.0));

    let boundary = build_engineered_linker_audit_dto(
        &seq_lnk,
        span,
        LinkerClass::FlexibleGs,
        ConstructCompartmentIntent::Secreted,
        Some(([0.0, 0.0, 0.0], [0.75 * contour, 0.0, 0.0])),
    )
    .expect("boundary linker");
    assert!(boundary.is_geometrically_strained);
    assert_eq!(boundary.end_to_end_distance_a, Some(28.5));

    let strained = build_engineered_linker_audit_dto(
        &seq_lnk,
        span,
        LinkerClass::FlexibleGs,
        ConstructCompartmentIntent::Secreted,
        Some(([0.0, 0.0, 0.0], [0.90 * contour, 0.0, 0.0])),
    )
    .expect("valid linker");
    assert!(strained.is_geometrically_strained);
    assert!(strained.protease_liability.is_some());
    assert_eq!(strained.end_to_end_distance_a, Some(34.2));

    let nan_dist = build_engineered_linker_audit_dto(
        &seq_lnk,
        span,
        LinkerClass::FlexibleGs,
        ConstructCompartmentIntent::Cytosolic,
        Some(([0.0, 0.0, 0.0], [f32::NAN, 0.0, 0.0])),
    )
    .expect("valid linker");
    assert_eq!(nan_dist.end_to_end_distance_a, None);
    assert!(!nan_dist.is_geometrically_strained);
    assert!(nan_dist.protease_liability.is_none());

    let oob_span = ConstructSpan1::from_raw_1based(5, 50).expect("oob");
    assert!(
        build_engineered_linker_audit_dto(
            &seq_lnk,
            oob_span,
            LinkerClass::FlexibleGs,
            ConstructCompartmentIntent::Cytosolic,
            None,
        )
        .is_none()
    );
}

#[test]
fn aa_composition_masked_ph74_pi_and_charge_parity() {
    assert_eq!(
        AaComposition::default().masked_ph74_pi_and_charge(4),
        (7.0, 0.0)
    );

    let seq = parse_seq("MKELQACGRCGAVWSTHLDPCKKCGYVQNAERLKTGDFIY");
    let comp = AaComposition::from_residues(&seq);
    for masked_cys in [0u16, 2, 4, 99] {
        let (pi, z74) = comp.masked_ph74_pi_and_charge(masked_cys);
        let (masked, _) = comp.without_titratable_cys(masked_cys);
        let exp_pi = (masked.isoelectric_point() * 100.0).round() / 100.0;
        let exp_z74 = (masked.net_charge_at_ph_f64(7.40) * 100.0).round() / 100.0;
        assert_eq!(pi, exp_pi);
        assert!((f64::from(z74) - exp_z74).abs() < 1e-5);
    }
}

#[test]
fn gravy_and_aliphatic_index_include_sec_and_non_canonical_in_denominator() {
    // 1. Canonical 20-AA sequence (total_len == canonical_len): direct and fused paths match identically.
    let canon = parse_seq("AAVVILLKKDD");
    let comp_canon = AaComposition::from_residues(&canon);
    assert_eq!(comp_canon.canonical_len(), comp_canon.total_len());
    // KD tenths: 2*18 + 2*42 + 45 + 2*38 + 2*(-39) + 2*(-35) = 36 + 84 + 45 + 76 - 78 - 70 = 93 -> 93 / 110
    assert!((comp_canon.gravy() - (93.0 / 110.0)).abs() < 1e-6);
    // AI: 100 * (2 + 2.9*2 + 3.9*3) / 11 = 100 * 19.5 / 11
    assert!((comp_canon.aliphatic_index() - (1950.0 / 11.0)).abs() < 1e-4);

    // 2. Human GPX4-like Selenocysteine ('U') sequence: ProtParam divides by total_len (incl. U).
    let with_u =
        parse_seq("MCASRDDWRCARSMHEFSAKDIDGHMVNLDKYRGFVCIVTNVASQUGKTEVNYTQLVDLHARYAECGLRILAFPCNQF");
    let comp_u = AaComposition::from_residues(&with_u);
    assert_eq!(comp_u.sec_count(), 1);
    assert_eq!(comp_u.total_len(), comp_u.canonical_len() + 1);
    let (sum_tenths, _canon_len) = comp_u.gravy_tenths_sum();
    let expected_gravy = (sum_tenths as f32) / ((comp_u.total_len() * 10) as f32);
    assert!((comp_u.gravy() - expected_gravy).abs() < 1e-6);
    let fused =
        comp_u.gravy_entropy_a280_and_mw_with_totals(comp_u.canonical_len(), comp_u.total_len());
    assert!((fused.gravy - expected_gravy).abs() < 1e-6);

    let counts = comp_u.canonical_counts();
    let ai_weighted = f32::from(counts[Residue::A.as_usize()])
        + 2.9 * f32::from(counts[Residue::V.as_usize()])
        + 3.9
            * (f32::from(counts[Residue::I.as_usize()]) + f32::from(counts[Residue::L.as_usize()]));
    let expected_ai = (100.0 * ai_weighted) / (comp_u.total_len() as f32);
    assert!((comp_u.aliphatic_index() - expected_ai).abs() < 1e-4);
    assert!((comp_u.aliphatic_index_with_total(comp_u.total_len()) - expected_ai).abs() < 1e-4);

    // 3. Degenerate all-U and empty sequences return 0.0 (never NaN/Inf).
    let only_u = AaComposition::from_residues(&[Residue::U, Residue::U, Residue::U]);
    assert_eq!(only_u.gravy(), 0.0);
    assert_eq!(only_u.aliphatic_index(), 0.0);
    assert_eq!(AaComposition::EMPTY.gravy(), 0.0);
    assert_eq!(AaComposition::EMPTY.aliphatic_index(), 0.0);
}

#[test]
fn wave3b_isoelectric_buffer_strict_pi_polarity_guard() {
    // 1. Acidic proteins (TEM-1/HSA-like, pI ~ 5.5-5.9): MOPS pH 6.8 is ABOVE pI (net negative
    //    charge) and must NOT be emitted as `recommended_acidic_buffer`.
    let acidic_seq = parse_seq("MEEDDDAAAVVVLLLIIIEEEEDDDAAAVVVLLLIIIEEEKKKAAAVVVLLLIIIGGGSSS");
    let acidic = evaluate_isoelectric_buffer_audit(&acidic_seq).expect("acidic");
    assert!(
        acidic.active_pi < 6.0,
        "expected acidic pI < 6.0, got {}",
        acidic.active_pi
    );
    assert_eq!(acidic.recommended_acidic_buffer, None);
    assert_eq!(acidic.recommended_acidic_charge, None);
    assert_eq!(acidic.recommended_basic_buffer, Some("EPPS pH 8.5"));
    assert!(
        acidic.recommended_basic_charge.is_some_and(|z| z < 0.0),
        "basic escape charge must be strictly negative: {:?}",
        acidic.recommended_basic_charge
    );

    // 2. Strongly basic proteins (lysozyme-like, pI > 9.0): EPPS pH 8.5 is BELOW pI (net positive
    //    charge) and must NOT be emitted as `recommended_basic_buffer`.
    let basic_seq = parse_seq("MKKKRRRAAAVVVLLLIIIKKKRRRAAAVVVLLLIIIKKKRRRAAAVVVLLLIIIGGGSSS");
    let basic = evaluate_isoelectric_buffer_audit(&basic_seq).expect("basic");
    assert!(
        basic.active_pi > 9.0,
        "expected basic pI > 9.0, got {}",
        basic.active_pi
    );
    assert_eq!(basic.recommended_acidic_buffer, Some("MES pH 6.0"));
    assert!(
        basic.recommended_acidic_charge.is_some_and(|z| z > 0.0),
        "acidic escape charge must be strictly positive: {:?}",
        basic.recommended_acidic_charge
    );
    assert_eq!(basic.recommended_basic_buffer, None);
    assert_eq!(basic.recommended_basic_charge, None);

    // 3. Neutral precipitation-zone protein (pI ~ 7.40): both below-pI (positive charge) and
    //    above-pI (negative charge) escapes are valid and sign-consistent.
    let neutral_seq = parse_seq("MKKKKEEEEHHHHHHHHHHHHHHHHHHHHAAAVVVLLLIIIGGGSSSTTTNNNQQQ");
    let neutral = evaluate_isoelectric_buffer_audit(&neutral_seq).expect("neutral");
    assert!(
        (6.95..=7.85).contains(&neutral.active_pi),
        "expected neutral pI near 7.4, got {}",
        neutral.active_pi
    );
    assert_eq!(neutral.recommended_acidic_buffer, Some("MES pH 6.0"));
    assert!(neutral.recommended_acidic_charge.is_some_and(|z| z > 0.0));
    assert_eq!(neutral.recommended_basic_buffer, Some("EPPS pH 8.5"));
    assert!(neutral.recommended_basic_charge.is_some_and(|z| z < 0.0));

    // 4. Non-finite active_pi fails closed to (None, None) while preserving in_precipitation_zone.
    let mut nan_buf = neutral;
    nan_buf.active_pi = f32::NAN;
    nan_buf.refresh_precipitation_and_escape_buffers();
    assert!(nan_buf.in_precipitation_zone);
    assert_eq!(nan_buf.recommended_acidic_buffer, None);
    assert_eq!(nan_buf.recommended_basic_buffer, None);
}

#[test]
fn test_wave7_iupac_mass_ssot_and_pyl_bounds_parity() {
    use crate::biophysics::exact_mass::ElementalFormula;
    use crate::types::Residue;

    // 1. Exact IUPAC parity (< 1e-3 Da f64, <= 0.01 Da f32 wire) across canonical + U + O + BRCA2-scale chain
    let brca2_like: Vec<Residue> = parse_seq(
        "MPIGSKERPTFFEIFKTRCNKADLGPISLNWFEELSSEAPPYNSEPAEESEHKNNNYEPNLFKTPQRKPSYNQLASTPIIFKEQGLTLPLYQSPVKELDKFKLDLGRNVPNSRHKSLRTVKTKMDQADDVSCPLLNSCLSESPVVLQCTHVTPQRDKSVVCGSLFHTPKFVKGRQTPKHISESLGAEVDPDMSWSSSLATPPTLSSTVLIVRNEEASETVFPHDTTANVKSYFSNHDESLKKNDRFIASVTDSENTNQREAASHGFGKTSGNSFKVNSCKDHIGKSMPNVLEDEVYETVVDTSEEDSFSLCFSKCRTKNLQKVRTSKTRKKIFHEANADECEKSKNQVKEKYSFVSEVEPNDTDPLDSNVANQKPFESGSDKISKEVVPSLACEWSQLTLSGLNGAQMEKIPLLHISSCDQNISEKDLLDTENKRKKDFLTSENSLPRISSLPKSEKPLNEETVVNKRDEEQHLESHTDCILAVKQAISGTSPVASSFQGIKKSIFRIRESPKETFNASFSGHMTDPNFKKETEASESGLEIHTVCSQKEDSLCPNLIDNGSWPATTTQNSVALKNAGLISTLKKKTNKFIYAIHDETSYKGKKIPKDQKSELINCSAQFEANAFEAPLTFANADSGLLHSSVKRSCSQNDSEEPTLSLTSSFGTILRKCSRNETCSNNTVISQDLDYKEAKCNKEKLQLFITPEADSLSCLQEGQCENDPKSKKVSDIKEEVLAAACHPVQHSKVEYSDTDFQSQKSLLYDHENASTLILTPTSKDVLSNLVMISRGKESYKMSDKLKGNNYESDVELTKNIPMEKNQDVCALNENYKNVELLPPEKYMRVASPSRKVQFNQNTNLRVIQKNQEETTSISKITVNPDSEELFSDNENNFVFQVANERNNLALGNTKELHETDLTCVNEPIFKNSTMVLYGDTGDKQATQVSIKKDLVYVLAEENKNSVKQHIKMTLGQDLKSDISLNIDKIPEKNNDYMNKWAGLLGPISNHSFGGSFRTASNKEIKLSEHNIKKSKMFFKDIEEQYPTSLACVEIVNTLALDNQKKLSKPQSINTVSAHLQSSVVVSDCKNSHITPQMLFSKQDFNSNHNLTPSQKAEITELSTILEESGSQFEFTQFRKPSYILQKSTFEVPENQMTILKTTSEECRDADLHVIMNAPSIGQVDSSKQFEGTVEIKRKFAGLLKNDCNKSASGYLTDENEVGFRGFYSAHGTKLNVSTEALQKAVKLFSDIENISEETSAEVHPISLSSSKCHDSVVSMFKIENHNDKTVSEKNNKCQLILQNNIEMTTGTFVEEITENYKRNTENEDNKYTAASRNSHNLEFDGSDSSKNDTVCIHKDETDLLFTDQHNICLKLSGQFMKEGNTQIKEDLSDLTFLEVAKAQEACHGNTSNKEQLTATKTEQNIKDFETSDTFFQTASGKNISVAKESFNKIVNFFDQKPEELHNFSLNSELHSDIRKNKMDILSYEETDIVKHKILKESVPVGTGNQLVTFQGQPERDEKIKEPTLLGFHTASGKKVKIAKESLDKVKNLFDEKEQGTSEITSFSHQWAKTLKYREACKDLELACETIEITAAPKCKEMQNSLNNDKNLVSIETVVPPKLLSDNLCRQTENLKTSKSIFLKVKVHENVEKETAKSPATCYTNQSPYSVIENSALAFYTSCSRKTSVSQTSLLEAKKWLREGIFDGQPERINTADYVGNYLYENNSNSTIAENDKNHLSEKQDTYLSNSSMSNSYSYHSDEVYNDSGYLSKNKLDSGIEPVLKNVEDQKNTSFSKVISNVKDANAYPQTVNEDICVEELVTSSSPCKNKNAAIKLSISNSNNFEVGPPAFRIASGKIVCVSHETIKKVKDIFTDSFSKVIKENNENKSKICQTKIMAGCYEALDDSEDILHNSLDNDECSTHSHKVFADIQSEEILQHNQNMSGLEKVSKISPCDVSLETSDICKCSIGKLHKSVSSANTCGIFSTASGKSVQVSDASLQNARQVFSEIEDSTKQVFSKVLFKSNEHSDQLTREENTAIRTPEHLISQKGFSYNVVNSSAFSGFSTASGKQVSILESSLHKVKGVLEEFDLIRTEHSLHYSPTSRQNVSKILPRVDKRNPEHCVNSEMEKTCSKEFKLSNNLNVEGGSSENNHSIKVSPYLSQFQQDKQQLVLGTKVSLVENIHVLGKEQASPKNVKMEIGKTETFSDVPVKTNIEVCSTYSKDSENYFETEAVEIAKAFMEDDELTDSKLPSHATHSLFTCPENEEMVLSNSRIGKRRGEPLILVGEPSIKRNLLNEFDRIIENQEKSLKASKSTPDGTIKDRRLFMHHVSLEPITCVPFRTTKERQEIQNPNFTAPGQEFLSKSHLYEHLTLEKSSSNLAVSGHPFYQVSATRNEKMRHLITTGRPTKVFVPPFKTKSHFHRVEQCVRNINLEENRQKQNIDGHGSDDSKNKINDNEIHQFNKNNSNQAVAVTFTKCEEEPLDLITSLQNARDIQDMRIKKKQRQRVFPQPGSLYLAKTSTLPRISLKAAVGGQVPSACSHKQLYTYGVSKHCIKINSKNAESFQFHTEDYFGKESLWTGKGIQLADGGWLIPSNDGKAGKEEFYRALCDTPGVDPKLISRIWVYNHYRWIIWKLAAMECAFPKEFANRCLSPERVLLQLKYRYDTEIDRSRRSAIKKIMERDDTAAKTLVLCVSDIISLSANISETSSNKTSSADTQKVAIIELTDGWYAVKAQLDPPLLAVLKNGRLTVGQKIILHGAELVGSPDACTPLEAPESLMLKISANSTRPARWYTKLGFFPDPRPFPLPLSSLFSDGGNVGCVDVIIQRAYPIQWMEKTSSGLYIFRNEREEEKEAAKYVEAQQKRLEALFTKIQEEFEEHEENTTKPYLPSRALTRQQVRALQDGAELYEAVKNAADPAYLEGYFSEEQLRALNNHRQMLNDKKQAQIQLEIRKAMESAEQKEQGLSRDVTTVWKLRIVSYSKKEKDSVILSIWRPSSDLYSLLTEGKRYRIYHLATSKSKSKSERANIQLAATKKTQYQQLPVSDEILFQIYQPREPLHFSKFLDPDFQPSCSEVDLIGFVVSVVKKTGLAPFVYLSDECYNLLAIKFWIDLNEDIIKPHMLIAASNLQWRPESKSGLLTLFAGDFSVFSASPKEGHFQETFNKMKNTVENIDILCNEAENKLMHILHANDPKWSTPTKDCTSGPYTAQIIPGTGNKLLMSSPNCEIYYQSPLSLCMAKRKSVSTPVSAQMTSKSCKGEKEIDDQKNCKKRRALDFLSRLPLPPPVSPICTFVSPAAQKAFQPPRSCGTKYETPIKKKELNSPQMTPFKKFNEISLLESNSIADEELALINTQALLSGSTGEKQFISVSESTRTAPTSSEDYLRLKRRCTTSLIKEQESSQASTEECEKNKQDTITTKKYI",
    );
    let comp_big = AaComposition::from_residues(&brca2_like);
    let exact_big = ElementalFormula::from_residues(&brca2_like).expect("exact mass");
    let mw_big_f64 = comp_big.molecular_weight_da_f64();
    assert!(
        (mw_big_f64 - exact_big.average_mass_da()).abs() < 1e-3,
        "BRCA2-scale f64 MW parity failed: {mw_big_f64} vs {}",
        exact_big.average_mass_da()
    );

    // 2. Selenocysteine (U) and Pyrrolysine (O) exact parity (both reduced and oxidized)
    let uo_seq = parse_seq("MACUODCGG");
    let uo_comp = AaComposition::from_residues(&uo_seq);
    let exact_uo_red = ElementalFormula::from_residues(&uo_seq).expect("U/O reduced");
    let exact_uo_ox = exact_uo_red
        .with_disulfide_bonds(1, 2)
        .expect("U/O oxidized");
    let mw_uo_red = compute_molecular_weight_da_with_disulfides(
        &uo_comp,
        ConstructCompartmentIntent::Cytosolic,
        0,
    );
    let mw_uo_ox = compute_molecular_weight_da_with_disulfides(
        &uo_comp,
        ConstructCompartmentIntent::Secreted,
        1,
    );
    let expected_red = (exact_uo_red.average_mass_da() * 100.0).round() / 100.0;
    let expected_ox = (exact_uo_ox.average_mass_da() * 100.0).round() / 100.0;
    assert!((f64::from(mw_uo_red) - expected_red).abs() <= 0.01);
    assert!((f64::from(mw_uo_ox) - expected_ox).abs() <= 0.01);
    assert_eq!(RESIDUE_MASS_TENTHS_CEIL[Residue::O.as_usize()], 2374);

    // 3. Ambiguous residues (B/Z/J/X) still return None fail-closed on MolecularFormula
    for amb in ["MAB", "MAZ", "MAJ", "MAX", ""] {
        let s = parse_seq(amb);
        assert!(ElementalFormula::from_residues(&s).is_none());
    }
}

#[test]
fn test_wave7_blocked_protease_target_core_and_ubq_cterm_gg() {
    use crate::biophysics::cassette::scan_terminal_engineering_cassettes;
    use crate::types::{ConstructSpan1, PolypeptideSlice};

    // 1. His6-TEV-P-Ubiquitin (P1' = Pro blocks TEV cleavage): target_core_span == search_cargo_bounds
    let his6_tev_p_ubq = parse_seq(
        "MGSSHHHHHHSSGENLYFQPMQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG",
    );
    let cassette = scan_terminal_engineering_cassettes(&his6_tev_p_ubq, None);
    let cargo_bounds = cassette.search_cargo_bounds(&his6_tev_p_ubq);
    let prof = evaluate_cleavage_and_mature_profile(
        PolypeptideSlice::full_length(&his6_tev_p_ubq),
        ConstructCompartmentIntent::Cytosolic,
    );
    assert_eq!(
        prof.mature_span,
        ConstructSpan1::from_raw_1based(1, u16::try_from(his6_tev_p_ubq.len()).expect("len u16"))
    );
    assert_eq!(
        prof.target_core_span,
        ConstructSpan1::from_raw_1based(
            u16::try_from(cargo_bounds.start + 1).expect("start u16"),
            u16::try_from(cargo_bounds.end).expect("end u16")
        )
    );

    // 2. Ubiquitin-His6: native C-terminal LRLRGG must NOT be clipped into cassette linker!
    let ubq_his6 = parse_seq(
        "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGGHHHHHH",
    );
    let ubq_cass = scan_terminal_engineering_cassettes(&ubq_his6, None);
    assert_eq!(
        ubq_cass.c_synthetic_start, 76,
        "Native Ubiquitin C-terminal GG (pos 75..=76) must remain in cargo, not trimmed as GS spacer"
    );
    // Mixed GS and >=3-aa GGGS linkers still trim before C-term His6
    let ubq_gs_his6 = parse_seq(
        "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGGSHHHHHH",
    );
    let ubq_gs_cass = scan_terminal_engineering_cassettes(&ubq_gs_his6, None);
    assert_eq!(ubq_gs_cass.c_synthetic_start, 74);

    // 3. Low-complexity template admission gate: poly-Ala rejected, coiled-coil & collagen accepted
    let poly_ala = parse_seq("AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA");
    assert!(is_low_complexity_template_region(&poly_ala));
    let coiled_coil = parse_seq("LEDKVEELLSKNYHLENEVARLKKLVGERLEDKVEELLSKNYHLENEVARLKKLVGER");
    assert!(!is_low_complexity_template_region(&coiled_coil));
    let collagen = parse_seq("GPPGPAGPQGPRGDKGETGEQGDRGIKGHRGFSGLQGPPGPPGSPGEQGPSGASGPAGPR");
    assert!(!is_low_complexity_template_region(&collagen));
    let globular = parse_seq("MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQ");
    assert!(!is_low_complexity_template_region(&globular));

    // 4. von Heijne (1986) SPase I (-3, -1) cleavage block detector
    let lyz_wt = parse_seq(
        "MRSLLILVLCFLPLAALGKVFGRCELAAAMKRHGLDNYRGYSLGNWVCAAKFESNFNTQATNRNTDGSTDYGILQINSRWWCNDGRTPGSRNLCNIPCSALLSSDITASVNCAKKIVSDGNGMNAWVAWRNRCKGTDVQAWIRGCRL",
    );
    assert_eq!(detect_spase_i_cleavage_block_at(&lyz_wt, 18), None);
    let mut lyz_g18r = lyz_wt.clone();
    lyz_g18r[17] = crate::types::Residue::R;
    assert_eq!(
        detect_spase_i_cleavage_block_at(&lyz_g18r, 18),
        Some((
            18,
            crate::types::Residue::R,
            SpCleavageBlockSlot::MinusOneP1
        ))
    );
    let mut lyz_a16p = lyz_wt;
    lyz_a16p[15] = crate::types::Residue::P;
    assert_eq!(
        detect_spase_i_cleavage_block_at(&lyz_a16p, 18),
        Some((
            16,
            crate::types::Residue::P,
            SpCleavageBlockSlot::MinusThreeP3
        ))
    );
}

/// Property Test #6 (`INV-W1-BAYES-CALIB-SCOPE-4` & `INV-S1A-BAYES-ADDITIVITY-MONOTONICITY-3`):
/// Any `TmHelixPosterior` (or `LoopSidednessPosterior`) containing an uncalibrated heuristic term
/// (`Membrane3dSlab`, `AfdbMembrane3dSlab`, `GlobularDomainPrior`, `MultiPassCooperative`,
/// `TailAnchoredPrior`) NEVER emits `CalibratedPosterior::Calibrated` and NEVER projects
/// `posterior_probability: Some(...)`. Also verifies full partial-order monotonicity across all
/// `(TmHelixDomainContext, Tm3dSlabEvidence)` disproof transitions with zero 3D double-counting.
mod bayesian_calibration_scope_property_tests {
    use super::super::bayesian::{
        BayesianDecisionTier, CalibratedPosterior, DecisionCostProfile, HeuristicDecisionVerdict,
        LoopEvidenceInput, PVTOPO05_EVIDENCE_SOURCE, TailAnchoredPrior, Tm3dSlabEvidence,
        TmHelixDomainContext, TmHelixEvidenceInput, TmHelixPosterior, TmInsertionContext,
        TmTopologyFusionInput, fuse_single_tm_helix_posterior, fuse_tm_helix_and_loop_sidedness,
        project_tm_helix_diagnostic_evidence,
    };
    use proptest::prelude::*;

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(128))]

        #[test]
        fn proptest_uncalibrated_heuristic_terms_always_abstain_calibration_and_preserve_partial_order(
            dg in -8.0_f32..=8.0_f32,
            dom_idx in 0u8..4,
            slab_idx in 0u8..4,
            ins_idx in 0u8..2,
            cost_idx in 0u8..2,
            type4 in any::<bool>(),
        ) {
            let domain_context = match dom_idx {
                0 => TmHelixDomainContext::None,
                1 => TmHelixDomainContext::InsideGlobularPfam,
                2 => TmHelixDomainContext::Inside3dGlobularFold,
                _ => TmHelixDomainContext::InsidePfamAnd3dGlobular,
            };
            let slab_3d = match slab_idx {
                0 => Tm3dSlabEvidence::Unmodeled,
                1 => Tm3dSlabEvidence::CorroboratedByBundleSlab,
                2 => Tm3dSlabEvidence::CorroboratedByAfdbBundleSlab,
                _ => Tm3dSlabEvidence::DisprovedSolubleNonSlab,
            };
            let insertion_context = if ins_idx == 0 {
                TmInsertionContext::Standalone
            } else {
                TmInsertionContext::MultiPassCooperative
            };
            let cost_profile = if cost_idx == 0 {
                DecisionCostProfile::HighFpCostWarningOrCrop
            } else {
                DecisionCostProfile::LowCostInfoHint
            };

            let input = TmHelixEvidenceInput {
                hessa_dg_kcal: dg,
                domain_context,
                slab_3d,
                insertion_context,
            };
            let post = fuse_single_tm_helix_posterior(input, cost_profile);
            let wire = project_tm_helix_diagnostic_evidence(&post);
            let has_heuristic = post
                .evidence_terms
                .as_slice()
                .iter()
                .any(|t| t.kind.is_uncalibrated_heuristic());

            prop_assert!(
                (post.evidence_terms.sum_log_odds() - post.log_odds).abs() <= 1e-4,
                "Additivity violation: sum={} vs log_odds={}",
                post.evidence_terms.sum_log_odds(),
                post.log_odds
            );

            if has_heuristic {
                prop_assert_eq!(post.calibrated, CalibratedPosterior::Abstained);
                prop_assert_eq!(post.tier, BayesianDecisionTier::AmbiguousAbstain);
                prop_assert!(
                    wire.posterior_probability.is_none(),
                    "Uncalibrated heuristic TM helix leaked posterior_probability={:?}",
                    wire.posterior_probability
                );
            } else {
                let is_cal = matches!(post.calibrated, CalibratedPosterior::Calibrated { .. });
                prop_assert!(is_cal);
                prop_assert!(wire.posterior_probability.is_some());
            }

            // Loop sidedness BP must also abstain calibration whenever any helix or Type-IV prior
            // is heuristic.
            let fused = fuse_tm_helix_and_loop_sidedness(&TmTopologyFusionInput {
                helices: &[input],
                loops: &[LoopEvidenceInput::default(), LoopEvidenceInput::default()],
                sp_posterior: 0.10,
                tail_anchored_prior: if type4 {
                    TailAnchoredPrior::TypeIvTailAnchor
                } else {
                    TailAnchoredPrior::None
                },
                cost_profile,
            });
            if has_heuristic || type4 {
                for lp in &fused.loops {
                    prop_assert_eq!(lp.calibrated, CalibratedPosterior::Abstained);
                    prop_assert_eq!(lp.tier, BayesianDecisionTier::AmbiguousAbstain);
                }
            }

            // Full partial-order monotonicity across `(TmHelixDomainContext, Tm3dSlabEvidence)`
            // disproof transitions + zero 3D globular double-count.
            let eval = |d: TmHelixDomainContext, s: Tm3dSlabEvidence| {
                fuse_single_tm_helix_posterior(
                    TmHelixEvidenceInput {
                        hessa_dg_kcal: dg,
                        domain_context: d,
                        slab_3d: s,
                        insertion_context,
                    },
                    cost_profile,
                )
            };
            let n_u = eval(TmHelixDomainContext::None, Tm3dSlabEvidence::Unmodeled);
            let n_d = eval(TmHelixDomainContext::None, Tm3dSlabEvidence::DisprovedSolubleNonSlab);
            let p_u = eval(TmHelixDomainContext::InsideGlobularPfam, Tm3dSlabEvidence::Unmodeled);
            let p_d = eval(TmHelixDomainContext::InsideGlobularPfam, Tm3dSlabEvidence::DisprovedSolubleNonSlab);
            let g_u = eval(TmHelixDomainContext::Inside3dGlobularFold, Tm3dSlabEvidence::Unmodeled);
            let g_d = eval(TmHelixDomainContext::Inside3dGlobularFold, Tm3dSlabEvidence::DisprovedSolubleNonSlab);
            let b_u = eval(TmHelixDomainContext::InsidePfamAnd3dGlobular, Tm3dSlabEvidence::Unmodeled);
            let b_d = eval(TmHelixDomainContext::InsidePfamAnd3dGlobular, Tm3dSlabEvidence::DisprovedSolubleNonSlab);

            // Lattice monotonicity: adding any disproof never increases log_odds or p_tm.
            for (weaker, stronger) in [
                (n_u, n_d), (n_u, p_u), (n_u, g_u),
                (p_u, p_d), (p_u, b_u),
                (g_u, g_d), (g_u, b_u),
                (n_d, p_d), (n_d, g_d),
                (p_d, b_d), (g_d, b_d),
                (b_u, b_d),
            ] {
                prop_assert!(
                    stronger.log_odds <= weaker.log_odds + 1e-5,
                    "Monotonicity violation: stronger {} > weaker {}",
                    stronger.log_odds,
                    weaker.log_odds
                );
                prop_assert!(stronger.p_tm <= weaker.p_tm + 1e-6);
            }
            // Zero 3D double-count: adding DisprovedSolubleNonSlab on top of 3D globular fold is a no-op.
            prop_assert!((g_d.log_odds - g_u.log_odds).abs() <= 1e-5);
            prop_assert!((b_d.log_odds - b_u.log_odds).abs() <= 1e-5);
            prop_assert!((p_d.log_odds - b_d.log_odds).abs() <= 1e-5);
        }

        #[test]
        fn proptest_pvtopo05_tm_posterior_calibration_and_fail_closed_3d_slab(
            p_crf in 0.0_f32..=1.0_f32,
            slab_idx in 0u8..4,
        ) {
            let slab = match slab_idx {
                0 => Tm3dSlabEvidence::Unmodeled,
                1 => Tm3dSlabEvidence::CorroboratedByBundleSlab,
                2 => Tm3dSlabEvidence::CorroboratedByAfdbBundleSlab,
                _ => Tm3dSlabEvidence::DisprovedSolubleNonSlab,
            };
            let post = TmHelixPosterior::from_pvtopo05(
                p_crf,
                slab,
                DecisionCostProfile::HighFpCostWarningOrCrop,
            );
            prop_assert!(post.is_pvtopo05());
            let wire = project_tm_helix_diagnostic_evidence(&post);
            prop_assert_eq!(wire.evidence_terms[0].source.as_str(), PVTOPO05_EVIDENCE_SOURCE);
            if slab.is_corroborated() {
                prop_assert_eq!(post.calibrated, CalibratedPosterior::Abstained);
                prop_assert_eq!(post.tier, BayesianDecisionTier::AmbiguousAbstain);
                prop_assert!(wire.posterior_probability.is_none());
            } else {
                let is_cal = matches!(post.calibrated, CalibratedPosterior::Calibrated { .. });
                prop_assert!(is_cal);
                let p_wire = wire.posterior_probability.expect("pure PVTOPO05 exposed");
                prop_assert!((p_wire - p_crf).abs() <= 1e-3);
            }

            // Fail-closed contract on uncorroborated `from_3d_slab_only`.
            let slab_only = TmHelixPosterior::from_3d_slab_only(
                slab,
                DecisionCostProfile::HighFpCostWarningOrCrop,
            );
            prop_assert_eq!(slab_only.calibrated, CalibratedPosterior::Abstained);
            prop_assert_eq!(slab_only.tier, BayesianDecisionTier::AmbiguousAbstain);
            if slab.is_corroborated() {
                prop_assert!(slab_only.p_tm.is_finite() && slab_only.p_tm > 0.80);
                prop_assert_eq!(slab_only.heuristic_verdict, HeuristicDecisionVerdict::Likely);
            } else {
                prop_assert!(slab_only.p_tm.is_nan() && slab_only.log_odds.is_nan());
                prop_assert_eq!(slab_only.heuristic_verdict, HeuristicDecisionVerdict::Indeterminate);
            }
            prop_assert!(project_tm_helix_diagnostic_evidence(&slab_only).posterior_probability.is_none());
        }
    }
}
