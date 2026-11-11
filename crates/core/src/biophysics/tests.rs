use super::*;
use crate::prosite::{
    extract_curated_structural_metal_clusters, mark_catalytic_and_cofactor_conserved_residues,
};
use crate::types::ClusterBiophysZone;

fn parse_seq(s: &str) -> Vec<Residue> {
    s.bytes().filter_map(Residue::from_ascii).collect()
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
    // 10 kDa / 186.21 Da ~ 53.6 -> min_l <= 53
    // 20 kDa / 57.05 Da ~ 350.2 -> max_l >= 351
    assert!((50..=54).contains(&min_l), "min_l = {min_l}");
    assert!((350..=355).contains(&max_l), "max_l = {max_l}");

    // Pure Glycine chain of length 100 and pure Tryptophan chain of length 100
    let gly_100 = AaComposition::from_residues(&parse_seq(&"G".repeat(100)));
    let trp_100 = AaComposition::from_residues(&parse_seq(&"W".repeat(100)));
    let mw_gly = gly_100.molecular_weight_da();
    let mw_trp = trp_100.molecular_weight_da();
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

    let dto1 = BiophysicsSummaryDto::from_residues(&s1);
    assert_eq!(dto1.pro_count, 1);
    assert!((dto1.fcr - 0.20).abs() < 1e-3);
    assert!(dto1.a280 > 2.5);
    assert!((dto1.max_hydro_19 - max_hydropathy_window_19(&s1)).abs() < 1e-3);

    let comp1 = AaComposition::from_residues(&s1);
    let dto1_via_comp = comp1.to_summary_dto_with_max_hydro_19(max_hydropathy_window_19(&s1));
    assert_eq!(dto1, dto1_via_comp);

    let dto3 = BiophysicsSummaryDto::from_residues(&s3);
    assert_eq!(dto3.pro_count, 0);
    assert!((dto3.fcr - 0.0).abs() < 1e-5);
    assert!((dto3.a280 - 0.0).abs() < 1e-5);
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

    let b1 = RawSeqBiophys::from_residues(&s1);
    let b2 = RawSeqBiophys::from_residues(&s2);
    let b3 = RawSeqBiophys::from_residues(&s3);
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
    let with_x_early = parse_seq("MKTIIXALSYIFCLVFADYKDDDDKACDEFGHIKLMNPQRSTVWY");
    let with_x_late = parse_seq("MKTIIALSYIFCLVFADYKDDDDKXACDEFGHIKLMNPQRSTVWY");
    assert!(
        (max_hydropathy_window_19(&canonical) - max_hydropathy_window_19(&with_x_early)).abs()
            < 1e-6
    );
    assert!(
        (max_hydropathy_window_19(&canonical) - max_hydropathy_window_19(&with_x_late)).abs()
            < 1e-6
    );
    let b_canon = RawSeqBiophys::from_residues(&canonical);
    let b_early = RawSeqBiophys::from_residues(&with_x_early);
    let b_late = RawSeqBiophys::from_residues(&with_x_late);
    assert_eq!(b_canon.max_hydro_19_q, b_early.max_hydro_19_q);
    assert_eq!(b_canon.max_hydro_19_q, b_late.max_hydro_19_q);
    assert_eq!(b_canon.pi_q, b_early.pi_q);
    assert_eq!(b_canon.gravy_q, b_early.gravy_q);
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
    let total_len = hdr_len + BiophysicsColumnId::COUNT * col_stride;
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
        zones_offset: total_len as u64,
        columns,
        reserved: [0; 32],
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

    let empty = eval_terminal_biophysics_packed(&[], 0, TerminusKind::NTerm, 24);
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
                let from_packed = eval_terminal_biophysics_packed(&packed, len, terminus, w);
                let from_res = eval_terminal_biophysics_residues(sub_seq, terminus, w);
                assert_eq!(
                    from_packed.gravy.to_bits(),
                    from_res.gravy.to_bits(),
                    "gravy bit mismatch at len={len}, w={w}, terminus={terminus:?}"
                );
                assert_eq!(
                    from_packed.net_charge_ph7.to_bits(),
                    from_res.net_charge_ph7.to_bits(),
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
                    );
                    let expected = eval_terminal_biophysics_residues(slice_res, terminus, w);
                    assert_eq!(got.gravy.to_bits(), expected.gravy.to_bits());
                    assert_eq!(
                        got.net_charge_ph7.to_bits(),
                        expected.net_charge_ph7.to_bits()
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
        let full_win =
            eval_terminal_biophysics_packed(&canon_packed, canon_seq.len(), terminus, 64);
        assert!((full_win.gravy - comp.gravy()).abs() < 1e-6);
        assert!((full_win.net_charge_ph7 - comp.net_charge_ph74()).abs() < 1e-5);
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

    // 1. Short peptide (< 19 aa) even if pure Isoleucine -> 0 TM helices
    let short_tm = parse_seq("IIIIIIIIIIIIIIIIII");
    assert_eq!(short_tm.len(), 18);
    assert_eq!(count_tm_helices_19(&short_tm), 0);
    let short_packed = pack_residues_5bit(&short_tm);
    assert_eq!(count_tm_helices_19_packed(&short_packed, short_tm.len()), 0);
    let raw_short = RawSeqBiophys::from_residues(&short_tm);
    let dto_short_q = BiophysicsSummaryDto::from_raw_seq_biophys_quantized(raw_short, 113, 0, 18);
    assert_eq!(dto_short_q.tm_helices, 0);

    // 2. Soluble cytosolic sequence -> 0 TM helices
    let soluble = parse_seq("ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY");
    assert_eq!(count_tm_helices_19(&soluble), 0);
    let sol_packed = pack_residues_5bit(&soluble);
    assert_eq!(count_tm_helices_19_packed(&sol_packed, soluble.len()), 0);
    assert_eq!(BiophysicsSummaryDto::from_residues(&soluble).tm_helices, 0);

    // 3. Single-pass 24-residue hydrophobic stretch (overlapping 19-windows in one TM segment) -> 1 TM helix
    let single_tm = parse_seq("DDDDDIIIIIIIIIIIIIIIIIIIVVVVVKKKKK");
    assert_eq!(count_tm_helices_19(&single_tm), 1);
    let single_packed = pack_residues_5bit(&single_tm);
    assert_eq!(
        count_tm_helices_19_packed(&single_packed, single_tm.len()),
        1
    );
    assert_eq!(
        BiophysicsSummaryDto::from_residues(&single_tm).tm_helices,
        1
    );

    // 4. Multi-pass (3 TM segments separated by hydrophilic loops) -> 3 TM helices
    let multi_tm =
        parse_seq("DDDDKIIIIIIIIIIIIIIIIIIIDDDDDKLLLLLLLLLLLLLLLLLLLDDDDDKVVVVVVVVVVVVVVVVVVVDDDD");
    assert_eq!(count_tm_helices_19(&multi_tm), 3);
    let multi_packed = pack_residues_5bit(&multi_tm);
    assert_eq!(count_tm_helices_19_packed(&multi_packed, multi_tm.len()), 3);
    let multi_dto = BiophysicsSummaryDto::from_residues(&multi_tm);
    assert_eq!(multi_dto.tm_helices, 3);
}

#[test]
fn test_signal_peptide_coiled_coils_longest_idr_and_topology_zone_pruning() {
    use crate::packed::pack_residues_5bit;

    // 1. Signal peptide followed by soluble mature chain:
    // N-region: MKK, H-region: LLLLLLLLLLLL (12 aa), C-region with AXA cleavage motif at pos 18..20,
    // followed by 30 soluble residues -> has_signal_peptide = true, signal_peptide_end = 20, mature tm_helices = 0!
    let sp_soluble = parse_seq("MKKLLLLLLLLLLLLSSAXADDDDDKKKKKEEEEERRRRRQQQQQNNNNN");
    assert!(sp_soluble.len() >= 35);
    let sp_packed = pack_residues_5bit(&sp_soluble);
    let cleav_res = signal_peptide_cleavage_pos(&sp_soluble);
    let cleav_pck = signal_peptide_cleavage_pos_packed(&sp_packed, sp_soluble.len());
    assert_eq!(cleav_res, Some(20));
    assert_eq!(cleav_res, cleav_pck);
    assert_eq!(count_tm_helices_19(&sp_soluble), 0);
    assert_eq!(count_tm_helices_19_packed(&sp_packed, sp_soluble.len()), 0);
    let topo_sp = eval_construct_topology_residues(&sp_soluble);
    assert!(topo_sp.has_signal_peptide);
    assert_eq!(topo_sp.signal_peptide_end, 20);
    assert_eq!(topo_sp.tm_helices, 0);
    assert_eq!(
        topo_sp,
        eval_construct_topology_packed(&sp_packed, sp_soluble.len())
    );

    // 1b. von Heijne [-3, -1] weight matrix peak selection & P1' != Pro inhibition:
    // Sequence has a weak L-S-T motif ending at 18 followed by a canonical P-A-Q-A motif ending at 22;
    // the scorer must pick the higher-scoring A-x-A site (22) rather than stopping at the first boolean hit (18).
    let sp_competing = parse_seq("MKKLLLLLLLLLLLSTPAQADDDDDKKKKKEEEEERRRRRQQQQQ");
    let sp_competing_packed = pack_residues_5bit(&sp_competing);
    assert_eq!(signal_peptide_cleavage_pos(&sp_competing), Some(20));
    assert_eq!(
        signal_peptide_cleavage_pos_packed(&sp_competing_packed, sp_competing.len()),
        Some(20)
    );
    // When P1' (+1 after AXA) is Proline and no upstream motif exists, cleavage is catalytically blocked:
    let sp_pro_blocked = parse_seq("MKKLLLLLLLLLLLLFFAXAPPPPPDDDDDKKKKKEEEEERRRRR");
    assert_eq!(signal_peptide_cleavage_pos(&sp_pro_blocked), None);
    // Longer eukaryotic 32-aa signal peptide (cleavage at pos 32 in 30..=34 window):
    let sp_long_euk = parse_seq("MRRAAAVVVAAAGGGLLLLLLLLLLLLSSPAQADDDDDKKKKKEEEEERRRRR");
    let sp_long_packed = pack_residues_5bit(&sp_long_euk);
    assert_eq!(signal_peptide_cleavage_pos(&sp_long_euk), Some(33));
    assert_eq!(
        signal_peptide_cleavage_pos_packed(&sp_long_packed, sp_long_euk.len()),
        Some(33)
    );

    // 2. N-terminal TM anchor (22-aa hydrophobic stretch followed by charged residues without AXA cleavage):
    let n_anchor = parse_seq("MKKIIIIIIIIIIIIIIIIIIIVVVDDDDDKKKKKEEEEERRRRR");
    assert_eq!(signal_peptide_cleavage_pos(&n_anchor), None);
    assert_eq!(count_tm_helices_19(&n_anchor), 1);

    // 3. Canonical GCN4-like leucine-zipper heptad repeat (4 heptads = 28 aa of LKELEKL):
    let cc_seq = parse_seq("AAALKELEKLLKELEKLLKELEKLLKELEKLLKELEKLAAA");
    let cc_packed = pack_residues_5bit(&cc_seq);
    assert_eq!(count_coiled_coils_28(&cc_seq), 1);
    assert_eq!(count_coiled_coils_28_packed(&cc_packed, cc_seq.len()), 1);

    // 4. Low-complexity poly-GS IDR linker (30 residues of GSGS...) flanked by high-complexity globular regions:
    let idr_seq =
        parse_seq("ACDEFGHIKLMNPQRSTVWYGSGSGSGSGSGSGSGSGSGSGSGSGSGSGSACDEFGHIKLMNPQRSTVWY");
    let idr_packed = pack_residues_5bit(&idr_seq);
    let idr_len = longest_idr_seg20(&idr_seq);
    assert!(idr_len >= 30, "expected longest_idr >= 30, got {idr_len}");
    assert_eq!(
        idr_len,
        longest_idr_seg20_packed(&idr_packed, idr_seq.len())
    );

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
    };
    assert_eq!(
        mask_soluble.evaluate_zone_bounds(z_lo, z_hi),
        ZoneMatch::SomeMayMatch
    );
    let mask_tm5 = TopologyComponentMask {
        tm_mask16: 1 << 5,
        cc_mask8: 0xFF,
        sp_mask2: 0b11,
    };
    assert_eq!(
        mask_tm5.evaluate_zone_bounds(z_lo, z_hi),
        ZoneMatch::NoneMatch
    );
    let mask_tm_le2 = TopologyComponentMask {
        tm_mask16: 0b111,
        cc_mask8: 0b111,
        sp_mask2: 0b11,
    };
    assert_eq!(
        mask_tm_le2.evaluate_zone_bounds(z_lo, z_hi),
        ZoneMatch::AllMatch
    );
}

#[test]
fn test_lupas96_core_weighted_coiled_coil_and_harbury_oligomer_stutter_crop() {
    use crate::packed::pack_residues_5bit;

    // 1. Canonical GCN4 leucine zipper (P03069, 32 aa) -> 1 coiled coil, ParallelDimer (N at a):
    let gcn4 = parse_seq("MKQLEDKVEELLSKNYHLENEVARLKKLVGER");
    let gcn4_packed = pack_residues_5bit(&gcn4);
    assert_eq!(count_coiled_coils_28(&gcn4), 1);
    assert_eq!(count_coiled_coils_28_packed(&gcn4_packed, gcn4.len()), 1);

    // 2. Non-leucine Tropomyosin (P09493, aa 92..126, zero Leucines at a/d, buried N switch at a):
    let tpm1 = parse_seq("RRIQLVEEELDRAQERLATALQKLEEAEKAADESER");
    let tpm1_packed = pack_residues_5bit(&tpm1);
    assert_eq!(count_coiled_coils_28(&tpm1), 1);
    assert_eq!(count_coiled_coils_28_packed(&tpm1_packed, tpm1.len()), 1);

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
            count_coiled_coils_28_packed(&pck, neg.len()),
            0,
            "failed packed on neg={idx}"
        );
    }

    // 4. Harbury (1993) oligomer state classification (ParallelDimer vs Trimer vs Tetramer):
    // ParallelDimer: I at a, L at d ((IEKLKKE)_4)
    let dimer_seq = parse_seq("IEKLKKEIEKLKKEIEKLKKEIEKLKKE");
    let dimer_crop = compute_soluble_core_crop(&dimer_seq);
    let dimer_cc = dimer_crop
        .topology_spans
        .iter()
        .find(|s| s.kind == TopologySpanKind::CoiledCoil)
        .expect("expected CoiledCoil span on dimer_seq");
    assert_eq!(
        dimer_cc.oligomer_state,
        Some(CoiledCoilOligomerState::ParallelDimer)
    );
    assert_eq!(dimer_cc.heptad_stutters, Some(0));

    // Trimer: I at both a and d ((IEKIKKE)_4)
    let trimer_seq = parse_seq("IEKIKKEIEKIKKEIEKIKKEIEKIKKE");
    let trimer_crop = compute_soluble_core_crop(&trimer_seq);
    let trimer_cc = trimer_crop
        .topology_spans
        .iter()
        .find(|s| s.kind == TopologySpanKind::CoiledCoil)
        .expect("expected CoiledCoil span on trimer_seq");
    assert_eq!(
        trimer_cc.oligomer_state,
        Some(CoiledCoilOligomerState::Trimer)
    );

    // Tetramer: L at a, I at d ((LEKIKKE)_4)
    let tetramer_seq = parse_seq("LEKIKKELEKIKKELEKIKKELEKIKKE");
    let tetramer_crop = compute_soluble_core_crop(&tetramer_seq);
    let tetramer_cc = tetramer_crop
        .topology_spans
        .iter()
        .find(|s| s.kind == TopologySpanKind::CoiledCoil)
        .expect("expected CoiledCoil span on tetramer_seq");
    assert_eq!(
        tetramer_cc.oligomer_state,
        Some(CoiledCoilOligomerState::Tetramer)
    );

    // 5. Internal +4 heptad stutter shift detection (`heptad_stutters >= 1`) & phase-aware
    // oligomer state preservation when post-stutter segment is longer than pre-stutter segment:
    // 4 heptads of IEKLKKE + 4-residue stutter insert (IEKL) + 6 heptads of IEKLKKE
    let stutter_seq =
        parse_seq("IEKLKKEIEKLKKEIEKLKKEIEKLKKEIEKLIEKLKKEIEKLKKEIEKLKKEIEKLKKEIEKLKKEIEKLKKE");
    let stutter_crop = compute_soluble_core_crop(&stutter_seq);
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
    assert_eq!(
        stutter_cc.oligomer_state,
        Some(CoiledCoilOligomerState::ParallelDimer)
    );

    // 6. Coiled-coil protection against false SEG-20 IDR truncation (`INV-CC-SOLUBLE-CORE-PROTECT-3`):
    // 22-residue Proline-Glycine disordered leader (`PGPG...`, aa 1..22) followed by a 35-residue
    // low-entropy charged coiled coil ((IEKLKKE)_5, aa 23..57) and a 35-residue globular domain (aa 58..92).
    // Even though (IEKLKKE)_5 has low 3-letter Shannon entropy (triggering SEG-20 LowComplexityIdr
    // across aa 1..57), compute_soluble_core_crop MUST stop trimming at the coiled-coil boundary
    // (`recommended_start_pos <= 23`) rather than truncating the coiled coil at aa 57!
    let gs_cc_glob = parse_seq(
        "PGPGPGPGPGPGPGPGPGPGPGIEKLKKEIEKLKKEIEKLKKEIEKLKKEIEKLKKEACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQR",
    );
    let crop = compute_soluble_core_crop(&gs_cc_glob);
    assert!(
        (17..=23).contains(&crop.recommended_start_pos),
        "expected N-terminal trim to stop at coiled-coil boundary (17..=23), got {}",
        crop.recommended_start_pos
    );
    assert_eq!(
        crop.recommended_end_pos,
        u16::try_from(gs_cc_glob.len()).expect("fits")
    );
    assert!(crop.crop_applied);
    assert!(
        crop.rationale
            .iter()
            .any(|r| r.contains("Retained intact coiled-coil heptad domain"))
    );
}

#[test]
fn wave3_polar_sticker_idr_eisenberg_veto_and_total_interval_subtraction() {
    use crate::prosite::scan_sequence_motifs;

    // 1. FLZ1_ARATH (177 aa) & FLZ13_ARATH (222 aa): polar/polyampholytic/sticker IDRs flank C2-C2 ZnF
    let flz1 = parse_seq(
        "MELSSRKPYFIEEEEEENLASSLSEMEAGFSGNNNNSNNHGNPQNGVVSSSRFSYGRLNS\
         LRNSQSYYYNQYSVSSPRSVVSGRFHDFRFDIQQPHFLDSCFLCKKPLGDNRDIYMYRGD\
         TPFCSEECRQEQIERDEAKEKKQNLSHSVKSAMRRKEQSSPTRSRDYAFHNGTVAAA",
    );
    let flz1_crop = compute_soluble_core_crop(&flz1);
    assert!(
        flz1_crop.max_idr_span_len() >= 45,
        "expected FLZ1 polar/sticker IDR >= 45 aa, got {} ({:?})",
        flz1_crop.max_idr_span_len(),
        flz1_crop.topology_spans
    );
    let flz1_motifs = scan_sequence_motifs(&flz1, None, false);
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
    let flz13_crop = compute_soluble_core_crop(&flz13);
    assert!(
        flz13_crop.max_idr_span_len() >= 45,
        "expected FLZ13 polar/sticker IDR >= 45 aa, got {} ({:?})",
        flz13_crop.max_idr_span_len(),
        flz13_crop.topology_spans
    );
    let flz13_motifs = scan_sequence_motifs(&flz13, None, false);
    assert!(
        flz13_motifs.iter().any(|m| m.id == "gata_zinc_finger"),
        "expected C4 ZnF motif match on FLZ13, got {flz13_motifs:?}"
    );

    // 2. GCN4 low-entropy heptad coiled-coil & human alpha-tropomyosin (TPM1_HUMAN, 284 aa):
    // total interval subtraction against CoiledCoil + Eisenberg 1984 amphipathic helix veto => longest_idr == 0
    let gcn4 = parse_seq("IEKLKKEIEKLKKEIEKLKKEIEKLKKEIEKLKKE");
    let gcn4_crop = compute_soluble_core_crop(&gcn4);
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
    let tpm1_crop = compute_soluble_core_crop(&tpm1);
    assert_eq!(
        tpm1_crop.max_idr_span_len(),
        0,
        "expected TPM1_HUMAN tropomyosin coiled-coil longest_idr == 0, got {:?}",
        tpm1_crop.topology_spans
    );

    // 3. Poly-Ile transmembrane helix: longest_idr == 0
    let poly_tm = parse_seq("MKIIIIIIIIIIIIIIIIIIIIIIKRSTVWY");
    let poly_tm_crop = compute_soluble_core_crop(&poly_tm);
    assert_eq!(poly_tm_crop.max_idr_span_len(), 0);

    // 4. Straddling exclusion split: 36-aa polar IDR + 35-aa coiled-coil + 36-aa polar IDR
    let straddle = parse_seq(
        "NNSNNHGNPQNGVVSSSRFSYGRLNSQSYYPPGPGGIEKLKKEIEKLKKEIEKLKKEIEKLKKEIEKLKKEPPGPGGNNSNNHGNPQNGVVSSSRFSYGRLNSQSYY",
    );
    let straddle_crop = compute_soluble_core_crop(&straddle);
    let idrs: Vec<(u16, u16)> = straddle_crop
        .topology_spans
        .iter()
        .filter(|s| s.kind == TopologySpanKind::LowComplexityIdr)
        .map(|s| (s.start_pos, s.end_pos))
        .collect();
    let ccs: Vec<(u16, u16)> = straddle_crop
        .topology_spans
        .iter()
        .filter(|s| s.kind == TopologySpanKind::CoiledCoil)
        .map(|s| (s.start_pos, s.end_pos))
        .collect();
    assert!(!ccs.is_empty(), "expected central CoiledCoil span");
    assert_eq!(
        idrs.len(),
        2,
        "expected straddling polar IDR to split into 2 non-overlapping fragments around CoiledCoil, got {idrs:?} vs {ccs:?}"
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
fn test_wave3_polar_sticker_rs_ry_idr_retained_while_amphipathic_helix_vetoed() {
    let parse_seq = |s: &str| -> Vec<Residue> {
        s.bytes()
            .filter(|b| !b.is_ascii_whitespace())
            .filter_map(Residue::from_ascii)
            .collect()
    };

    // Eukaryotic RS/RY splicing-factor / phase-separation sticker IDR with period-2 charge/aromatic alternation:
    // must NOT be vetoed by period-2 alternation (longest_idr >= 25).
    let rs_ry_idr = parse_seq("RYSKRTHNRYSKRTHNRYSKRTHNRYSKRT");
    let rs_ry_crop = compute_soluble_core_crop(&rs_ry_idr);
    assert!(
        rs_ry_crop.max_idr_span_len() >= 25,
        "expected RS/RY polar-sticker IDR >= 25 aa, got {} ({:?})",
        rs_ry_crop.max_idr_span_len(),
        rs_ry_crop.topology_spans
    );

    // Single unbroken 25-aa amphipathic alpha-helix (mu_H,100 >= 0.30, {P, G} == 0) and
    // West & Hecht (1995) binary-patterned amphipathic beta-strand (`KLKLTLKL`): both vetoed to 0.
    let amphipathic_helix = parse_seq("DNQRATNLHSNVQRATNHIDRLHQN");
    let helix_crop = compute_soluble_core_crop(&amphipathic_helix);
    assert_eq!(
        helix_crop.max_idr_span_len(),
        0,
        "expected unbroken amphipathic alpha-helix longest_idr == 0, got {:?}",
        helix_crop.topology_spans
    );
    let amphipathic_strand = parse_seq("PSDTFYDHEDTTTDKLKLTLKLREQ");
    let strand_crop = compute_soluble_core_crop(&amphipathic_strand);
    assert_eq!(
        strand_crop.max_idr_span_len(),
        0,
        "expected binary-patterned amphipathic beta-strand longest_idr == 0, got {:?}",
        strand_crop.topology_spans
    );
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
    let flz1_crop = compute_soluble_core_crop(&flz1);
    assert_eq!(
        (
            flz1_crop.recommended_start_pos,
            flz1_crop.recommended_end_pos
        ),
        (68, 134),
        "expected FLZ1 crop 68..=134 protecting C101..C128 + 6-aa cap, got {flz1_crop:?}"
    );
    assert!(flz1_crop.max_idr_span_len() >= 45);

    // 2. FLZ13_ARATH (222 aa): spacer-adjacent C155 inside SSCCLC (154, 155, 157) + GFCSAEC (176, 180)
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
    assert_eq!(flz13_znf.n_knuckle_ligands, vec![154, 155, 157]);
    assert_eq!(flz13_znf.c_knuckle_ligands, vec![176, 180]);
    let all_ligs: Vec<u16> = flz13_znf.all_ligands().collect();
    assert!(!all_ligs.contains(&87) && !all_ligs.contains(&194));
    let flz13_crop = compute_soluble_core_crop(&flz13);
    assert!(
        flz13_crop.recommended_start_pos <= 148 && flz13_crop.recommended_end_pos >= 186,
        "expected FLZ13 ZnF core 148..=186 intact, got {}..={}",
        flz13_crop.recommended_start_pos,
        flz13_crop.recommended_end_pos
    );

    // 3. Negative controls: Rad50 CPxC hook & Thioredoxin CGPC redox motif are NOT multi-knuckle clusters
    let rad50_hook = parse_seq("KQLEEELRKLEERLKCPVCGRPIDELKKQLEELRKLEERLK");
    let trx_cgpc = parse_seq("MVKQIESKTAFQEALDAAGDKLVVVDFSATWCGPCKMIKPFFHSLSEKYSNVIFLEVDVD");
    assert!(extract_curated_structural_metal_clusters(&rad50_hook).is_empty());
    assert!(extract_curated_structural_metal_clusters(&trx_cgpc).is_empty());
}

#[test]
fn test_wave4_dag1_kinb2_preservation_and_kinase_dfg_catalytic_mask() {
    use crate::prosite::{mark_catalytic_and_cofactor_conserved_residues, scan_sequence_motifs};

    let parse_seq = |s: &str| -> Vec<Residue> {
        s.bytes()
            .filter(|b| !b.is_ascii_whitespace())
            .filter_map(Residue::from_ascii)
            .collect()
    };

    // 1. KINB2_ARATH (289 aa -> 67..=289) & DAG1_HUMAN (895 aa -> 30..=718, including 3D disulfide bridge):
    let kinb2 = parse_seq(
        "MGNVNAREEANSNNASAVEDEDAEICSREAMSAASDGNHVAPPELMGQSPPHSPRATQSP\
         LMFAPQVPVLPLQRPDEIHIPNPSWMQSPSSLYEEASNEQGIPTMITWCHGGKEIAVEGS\
         WDNWKTRSRLQRSGKDFTIMKVLPSGVYEYRFIVDGQWRHAPELPLARDDAGNTFNILDL\
         QDYVPEDIQSISGFEPPQSPENSYSNLLLGAEDYSKEPPVVPPHLQMTLLNLPAANPDIP\
         SPLPRPQHVILNHLYMQKGKSGPSVVALGSTHRFLAKYVTVVLYKSLQR",
    );
    let kinb2_crop = compute_soluble_core_crop(&kinb2);
    assert_eq!(
        (
            kinb2_crop.recommended_start_pos,
            kinb2_crop.recommended_end_pos
        ),
        (67, 289)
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
    let dag1_crop = compute_soluble_core_crop_with_anchors(&dag1, &dag1_anchors);
    assert_eq!(
        (
            dag1_crop.recommended_start_pos,
            dag1_crop.recommended_end_pos
        ),
        (30, 718)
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
    let kin10_motifs = scan_sequence_motifs(&kin10, None, false);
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
    let unanchored_sp_crop = compute_soluble_core_crop(&juxta_sp_seq);
    assert_eq!(unanchored_sp_crop.signal_peptide_cleavage_pos, Some(27));
    assert!(
        unanchored_sp_crop.recommended_start_pos > 60,
        "Unanchored polar loop after SP should be cropped: {unanchored_sp_crop:?}"
    );
    let sp_len_u16 = u16::try_from(juxta_sp_seq.len()).unwrap();
    let juxta_sp_crop = compute_soluble_core_crop_with_anchors(
        &juxta_sp_seq,
        &[ProtectedCoreAnchor::metal_cluster(30, 49, sp_len_u16)],
    );
    assert_eq!(juxta_sp_crop.signal_peptide_cleavage_pos, Some(27));
    assert_eq!(
        juxta_sp_crop.recommended_start_pos, 28,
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
        &c_tm_tail_seq,
        &[ProtectedCoreAnchor::disulfide_bridge(104, 109, c_tm_len)],
    );
    let tm_start = c_tm_crop
        .topology_spans
        .iter()
        .find(|s| s.kind == TopologySpanKind::TransmembraneHelix)
        .expect("expected C-terminal TM helix")
        .start_pos;
    assert!(
        c_tm_crop.recommended_end_pos < tm_start,
        "preserve_core_anchor_boundaries must NEVER snap end_pos across a trimmed C-terminal TM helix (tm_start={tm_start}, crop={c_tm_crop:?})"
    );
}
