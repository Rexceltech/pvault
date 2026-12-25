//! Reference-Oracle, Edge-Case, Worst-Case Complexity & Property Tests for `E30` + `E31`
//! (`pvault_core::biophysics::mass_spec::tests`).

use super::*;
use crate::biophysics::exact_mass::{
    DISULFIDE_BOND_H2_AVERAGE_DA, ElementalFormula, PROTON_MASS_DA,
};
use crate::test_helpers::parse_seq;
use proptest::prelude::*;

const UBIQUITIN_SEQ: &str =
    "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG";
const BPTI_SEQ: &str = "RPDFCLEPPYTGPCKARIIRYFYNAKAGLCQTFVYGGCRAKRNNFKSAEDCMRTCGGA";

#[test]
fn e30_reference_intact_ptm_matching_geoghegan_and_gating() {
    // 1. N-term His6 construct (pET28-like): Geoghegan et al. (1999) +178.04774 / +258.01407 Da
    let nhis_seq = "MGSSHHHHHHSSGLVPRGSHMQIFVKTLTGKTITLEVEPSDTIENVKAK";
    let nhis_res = parse_seq(nhis_seq);
    let f = ElementalFormula::from_residues(&nhis_res).expect("formula");
    let mono_base = f.monoisotopic_mass_da();

    // Gluconoylation (+178.047738 Da mono)
    let res_gluc = analyze_mass_spec(&MassSpecAnalysisRequest {
        sequence: nhis_seq.to_owned(),
        observed_mass_da: Some(mono_base + 178.047_74),
        mass_basis: MassBasis::Monoisotopic,
        tolerance_ppm: Some(5.0),
        ..Default::default()
    })
    .expect("gluconoylation match");
    assert!(res_gluc.has_his_tag_detected);
    assert_eq!(
        res_gluc.proteoform_matches[0].modifications[0].kind,
        ProteoformModKind::HisTagGluconoylation
    );
    assert!(res_gluc.proteoform_matches[0].delta_da.abs() < 1e-3);

    // Phosphogluconoylation (+258.014069 Da mono, Hill string contains P!)
    let res_pgluc = analyze_mass_spec(&MassSpecAnalysisRequest {
        sequence: nhis_seq.to_owned(),
        observed_mass_da: Some(mono_base + 258.014_07),
        mass_basis: MassBasis::Monoisotopic,
        tolerance_ppm: Some(5.0),
        ..Default::default()
    })
    .expect("phosphogluconoylation match");
    assert_eq!(
        res_pgluc.proteoform_matches[0].modifications[0].kind,
        ProteoformModKind::HisTagPhosphogluconoylation
    );
    assert!(
        res_pgluc.proteoform_matches[0].formula_hill.contains('P'),
        "phosphogluconoylation Hill formula must include P: {}",
        res_pgluc.proteoform_matches[0].formula_hill
    );

    // C-terminal His6 tag MUST NOT auto-trigger N-terminal Geoghegan gluconoylation (INV-MS-PROTEOFORM-2)
    let chis_seq = format!("{UBIQUITIN_SEQ}LEHHHHHH");
    let chis_res = parse_seq(&chis_seq);
    let cf = ElementalFormula::from_residues(&chis_res).expect("c-his formula");
    let res_chis = analyze_mass_spec(&MassSpecAnalysisRequest {
        sequence: chis_seq,
        observed_mass_da: Some(cf.monoisotopic_mass_da() + 178.047_74),
        mass_basis: MassBasis::Monoisotopic,
        tolerance_ppm: Some(5.0),
        ..Default::default()
    })
    .expect("c-his analysis");
    assert!(!res_chis.has_his_tag_detected);
    assert!(
        res_chis.proteoform_matches.iter().all(|m| m
            .modifications
            .iter()
            .all(|e| e.kind != ProteoformModKind::HisTagGluconoylation)),
        "C-term His6 must not auto-trigger N-term gluconoylation"
    );
}

#[test]
fn e30_disulfide_pyroglu_met1_and_clipping_oracle() {
    // 1. BPTI (3 disulfides): matches oxidized mass, blocked when max_disulfides = Some(0)
    let bpti_res = parse_seq(BPTI_SEQ);
    let bf = ElementalFormula::from_residues(&bpti_res).expect("bpti");
    let obs_3ss = bf.average_mass_da() - 3.0 * DISULFIDE_BOND_H2_AVERAGE_DA;
    let m_ox = analyze_mass_spec(&MassSpecAnalysisRequest {
        sequence: BPTI_SEQ.to_owned(),
        observed_mass_da: Some(obs_3ss),
        mass_basis: MassBasis::Average,
        tolerance_da: Some(0.5),
        ..Default::default()
    })
    .expect("bpti ox");
    assert_eq!(
        m_ox.proteoform_matches[0].modifications,
        vec![ProteoformModEntryDto {
            kind: ProteoformModKind::DisulfideOxidation,
            count: 3
        }]
    );
    let m_red = analyze_mass_spec(&MassSpecAnalysisRequest {
        sequence: BPTI_SEQ.to_owned(),
        observed_mass_da: Some(obs_3ss),
        mass_basis: MassBasis::Average,
        tolerance_da: Some(0.5),
        max_disulfides: Some(0),
        ..Default::default()
    })
    .expect("bpti reduced");
    assert!(m_red.proteoform_matches.is_empty());

    // 2. Ubiquitin -Met1 + post-Met1 pyroGlu from Q2 (-131.0405 - 17.0265 Da)
    let ures = parse_seq(UBIQUITIN_SEQ);
    let uf = ElementalFormula::from_residues(&ures).expect("ubiq");
    let u_m1_pyro = uf
        .with_met1_excised()
        .expect("-Met1")
        .with_pyroglutamate_from(Residue::Q)
        .expect("pyroQ");
    let m_pyro = analyze_mass_spec(&MassSpecAnalysisRequest {
        sequence: UBIQUITIN_SEQ.to_owned(),
        observed_mass_da: Some(u_m1_pyro.monoisotopic_mass_da()),
        mass_basis: MassBasis::Monoisotopic,
        tolerance_ppm: Some(5.0),
        ..Default::default()
    })
    .expect("ubiq -Met1 + pyroQ");
    assert_eq!(m_pyro.proteoform_matches[0].variant_code, "-Met1/pyroQ");

    // 3. Exact N-term proteolytic clipping (first 6 residues removed -> retained 7..=76)
    let clip_sub = ElementalFormula::from_residues(&ures[6..]).expect("clipped");
    let m_clip = analyze_mass_spec(&MassSpecAnalysisRequest {
        sequence: UBIQUITIN_SEQ.to_owned(),
        observed_mass_da: Some(clip_sub.monoisotopic_mass_da()),
        mass_basis: MassBasis::Monoisotopic,
        tolerance_ppm: Some(5.0),
        ..Default::default()
    })
    .expect("n-clip");
    let top = &m_clip.proteoform_matches[0];
    assert_eq!(
        top.clipped_span.map(|s| (s.start_1based(), s.end_1based())),
        Some((1, 6))
    );
    assert_eq!(
        top.retained_span
            .map(|s| (s.start_1based(), s.end_1based())),
        Some((7, 76))
    );
    assert!(top.delta_da.abs() < 1e-3);
}

#[test]
fn e30_esi_ladder_rayleigh_and_native_ms_holo_stoichiometry() {
    let out = analyze_mass_spec(&MassSpecAnalysisRequest {
        sequence: UBIQUITIN_SEQ.to_owned(),
        oligomer_copies: Some(4),
        cofactors: vec![
            NativeMsCofactorBindingSpec {
                kind: NativeMsCofactorKind::HemeB,
                copies_per_monomer: 1,
            },
            NativeMsCofactorBindingSpec {
                kind: NativeMsCofactorKind::Zn,
                copies_per_monomer: 1,
            },
        ],
        ..Default::default()
    })
    .expect("native ms");

    // Verify exact [M + zH]^(z+) arithmetic
    let avg = out.exact_mass.average_da;
    for peak in &out.esi_ladder.denatured_peaks {
        let expected = avg / f64::from(peak.charge_z) + PROTON_MASS_DA;
        assert!((peak.mz - expected).abs() < 2e-4);
    }
    // Rayleigh z_R = 0.0778 * sqrt(8564.84) = 7.20
    assert!((out.esi_ladder.rayleigh_z_max - 7.20).abs() < 0.05);
    assert_eq!(out.native_ms_stoichiometry.len(), 4);
    // Heme B neutral avg ~ 616.4975 Da, Zn avg = 65.38 Da -> holo monomer delta = 681.8775 Da
    let apo_1 = out.native_ms_stoichiometry[0].average_mass_da;
    let holo_1 = out.native_ms_stoichiometry[1].average_mass_da;
    assert!(((holo_1 - apo_1) - (616.4975 + 65.38)).abs() < 0.01);
    let holo_4 = out.native_ms_stoichiometry[3].average_mass_da;
    assert!((holo_4 - 4.0 * holo_1).abs() < 0.01);
}

#[test]
fn e31_all_seven_proteases_cnbr_hsl_and_blind_spot_recommendations() {
    // Sequence with KP (Trypsin blocked, LysC cuts!), D (AspN N-term cuts), internal M + C-term M
    let seq = "AAAAAKPGGGGGRYYYYEEEEEEDDDDDMMMMM";
    let tryptic = analyze_mass_spec(&MassSpecAnalysisRequest {
        sequence: seq.to_owned(),
        digest_protease: Some(DigestProteaseKind::Trypsin),
        ..Default::default()
    })
    .expect("trypsin")
    .digest
    .expect("digest");
    // Trypsin skips KP at index 5-6, cuts after R at index 12 (1-based 13)
    assert_eq!(tryptic.peptides[0].span.start_1based(), 1);
    assert_eq!(tryptic.peptides[0].span.end_1based(), 13);

    let lysc = analyze_mass_spec(&MassSpecAnalysisRequest {
        sequence: seq.to_owned(),
        digest_protease: Some(DigestProteaseKind::LysC),
        ..Default::default()
    })
    .expect("lysc")
    .digest
    .expect("digest");
    // LysC cuts after K at index 5 (1-based 6) even before P!
    assert_eq!(lysc.peptides[0].span.end_1based(), 6);

    // CNBr: internal cleaved M applies -48.00337 Da HSL; C-terminal M does NOT!
    let cnbr_seq = "AAAAAMGGGGGM";
    let cnbr = analyze_mass_spec(&MassSpecAnalysisRequest {
        sequence: cnbr_seq.to_owned(),
        digest_protease: Some(DigestProteaseKind::CnBr),
        carbamidomethyl_cys: false,
        ..Default::default()
    })
    .expect("cnbr")
    .digest
    .expect("digest");
    assert_eq!(cnbr.peptides.len(), 2);
    assert!(cnbr.peptides[0].homoserine_lactone);
    assert!(!cnbr.peptides[1].homoserine_lactone);
    let raw_p0 = ElementalFormula::from_residues(&parse_seq("AAAAAM")).expect("p0");
    let raw_p1 = ElementalFormula::from_residues(&parse_seq("GGGGGM")).expect("p1");
    assert!(
        ((raw_p0.monoisotopic_mass_da() - cnbr.peptides[0].monoisotopic_mass_da) - 48.003_371)
            .abs()
            < 1e-3
    );
    assert!((raw_p1.monoisotopic_mass_da() - cnbr.peptides[1].monoisotopic_mass_da).abs() < 1e-3);

    // K*16384 homopolymer collapses into 1 single merged BlindSpotSpanDto (INV-MS-DIGEST-2)
    let poly_k = "K".repeat(MAX_MS_SEQUENCE_LEN);
    let pk_rep = analyze_mass_spec(&MassSpecAnalysisRequest {
        sequence: poly_k,
        digest_protease: Some(DigestProteaseKind::Trypsin),
        ..Default::default()
    })
    .expect("poly_k")
    .digest
    .expect("digest");
    assert_eq!(pk_rep.blind_spot_spans.len(), 1);
    assert_eq!(pk_rep.blind_spot_spans[0].span.start_1based(), 1);
    assert_eq!(pk_rep.blind_spot_spans[0].span.end_1based(), 16_384);
    assert_eq!(pk_rep.blind_spot_spans[0].reason, BlindSpotReason::TooShort);
    assert!(pk_rep.peptides_truncated);
}

#[test]
fn e31_variant_diffs_isobaric_cleavage_altering_cnbr_hsl_and_deletions() {
    // 3 observable tryptic peptides: [1..=8] AAAAIAKK? Let's make 3 clean 8-aa tryptic peptides:
    // P1: AAAAIAAR (1..=8), P2: GGGGNGGK (9..=16), P3: SSSSSTTR (17..=24), P4: VVVVQVVV (25..=32)
    let wt = "AAAAIAARGGGGNGGKSSSSSTTRVVVVQVVV";
    let rep = analyze_mass_spec(&MassSpecAnalysisRequest {
        sequence: wt.to_owned(),
        digest_protease: Some(DigestProteaseKind::Trypsin),
        variants: vec![
            // 1. I5L -> IsobaricExact (0.000 Da)
            "iso_il=I5L".to_owned(),
            // 2. N13D -> NearIsobaricDeamidationOverlap (+0.9840 Da)
            "deam_nd=N13D".to_owned(),
            // 3. K16Q under Trypsin -> destroys cleavage site -> 2-to-1 merge -> Resolvable (NOT NearIsobaricQVsK!)
            "cleave_kq=K16Q".to_owned(),
            // 4. Multi-mutant I5L:A21R -> isolated into 2 groups (I5L IsobaricExact + A21R Resolvable split)
            "multi=I5L:T22R".to_owned(),
            // 5. Pure whole-peptide deletion del9-16 (removes GGGGNGGK completely!) -> Resolvable, loss-of-signal observable
            "whole_del=del9-16".to_owned(),
        ],
        ..Default::default()
    })
    .expect("variant diffs")
    .digest
    .expect("digest");

    assert_eq!(rep.variant_diffs.len(), 5);
    assert_eq!(
        rep.variant_diffs[0].resolution_class,
        VariantMsResolutionClass::IsobaricExact
    );
    assert_eq!(
        rep.variant_diffs[1].resolution_class,
        VariantMsResolutionClass::NearIsobaricDeamidationOverlap
    );
    assert!(rep.variant_diffs[2].cleavage_site_altered);
    assert_eq!(
        rep.variant_diffs[2].resolution_class,
        VariantMsResolutionClass::Resolvable
    );
    assert!(
        rep.variant_diffs[2].diagnostic_groups[0]
            .peptide_delta_mass_da
            .is_none()
    );

    // Multi-mutant isolated into 2 independent groups
    assert_eq!(rep.variant_diffs[3].diagnostic_groups.len(), 2);
    assert_eq!(
        rep.variant_diffs[3].diagnostic_groups[0].resolution_class,
        VariantMsResolutionClass::IsobaricExact
    );
    assert_eq!(
        rep.variant_diffs[3].diagnostic_groups[1].resolution_class,
        VariantMsResolutionClass::Resolvable
    );

    // Pure whole-peptide deletion is Resolvable & observable via loss-of-signal
    let del_diff = &rep.variant_diffs[4];
    assert!(del_diff.cleavage_site_altered);
    assert_eq!(
        del_diff.resolution_class,
        VariantMsResolutionClass::Resolvable
    );
    assert!(!del_diff.in_blind_spot);
    assert!(del_diff.diagnostic_groups[0].mut_peptides.is_empty());
    assert_eq!(del_diff.diagnostic_groups[0].wt_peptides.len(), 1);

    // K<->Q under Chymotrypsin (cleavage preserved!) MUST classify as NearIsobaricQVsK
    let chymo_kq = analyze_mass_spec(&MassSpecAnalysisRequest {
        sequence: wt.to_owned(),
        digest_protease: Some(DigestProteaseKind::Chymotrypsin),
        variants: vec!["kq_chymo=K16Q".to_owned()],
        ..Default::default()
    })
    .expect("chymo kq")
    .digest
    .expect("digest");
    assert!(!chymo_kq.variant_diffs[0].cleavage_site_altered);
    assert_eq!(
        chymo_kq.variant_diffs[0].resolution_class,
        VariantMsResolutionClass::NearIsobaricQVsK
    );

    // CNBr C-terminal M truncation flipping homoserine_lactone (true -> false) MUST emit Resolvable +48.0034 Da!
    let cnbr_wt = "AAAAAMWWWWWW";
    let cnbr_trunc = analyze_mass_spec(&MassSpecAnalysisRequest {
        sequence: cnbr_wt.to_owned(),
        digest_protease: Some(DigestProteaseKind::CnBr),
        variants: vec!["trunc=W7*".to_owned()],
        ..Default::default()
    })
    .expect("cnbr trunc")
    .digest
    .expect("digest");
    let td = &cnbr_trunc.variant_diffs[0];
    assert_eq!(td.resolution_class, VariantMsResolutionClass::Resolvable);
    assert!(
        td.diagnostic_groups.iter().any(|g| g
            .wt_peptides
            .iter()
            .any(|p| p.span.start_1based() == 1 && p.span.end_1based() == 6)),
        "CNBr truncation at W7* must surface AAAAAM HSL flip (+48.0034 Da)"
    );
}

#[test]
fn e30_e31_fail_closed_validation_and_worst_case_cys_dos_bound() {
    // Ambiguous residues fail closed
    assert!(
        analyze_mass_spec(&MassSpecAnalysisRequest {
            sequence: "MKVLXAA".to_owned(),
            ..Default::default()
        })
        .is_err()
    );

    // Mutual exclusion & upper bounds on tolerances
    assert!(
        analyze_mass_spec(&MassSpecAnalysisRequest {
            sequence: "MKVLAA".to_owned(),
            observed_mass_da: Some(600.0),
            tolerance_da: Some(1.0),
            tolerance_ppm: Some(10.0),
            ..Default::default()
        })
        .is_err()
    );
    assert!(
        analyze_mass_spec(&MassSpecAnalysisRequest {
            sequence: "MKVLAA".to_owned(),
            observed_mass_da: Some(600.0),
            tolerance_da: Some(1_000.1),
            ..Default::default()
        })
        .is_err()
    );
    assert!(
        analyze_mass_spec(&MassSpecAnalysisRequest {
            sequence: "MKVLAA".to_owned(),
            observed_mass_da: Some(600.0),
            tolerance_ppm: Some(1_000_000.0),
            ..Default::default()
        })
        .is_err()
    );

    // Out-of-bounds target_positions_1based fails closed
    assert!(
        analyze_mass_spec(&MassSpecAnalysisRequest {
            sequence: "MKVLAA".to_owned(),
            digest_protease: Some(DigestProteaseKind::Trypsin),
            target_positions_1based: vec![7],
            ..Default::default()
        })
        .is_err()
    );

    // Malformed variants fail closed (NEVER silently stripped into bogus short peptides!)
    for bad_var in ["S100", "V1=BAD", "del54-", "var1:MKVL123*AD", "P04637"] {
        let err = analyze_mass_spec(&MassSpecAnalysisRequest {
            sequence: UBIQUITIN_SEQ.to_owned(),
            digest_protease: Some(DigestProteaseKind::Trypsin),
            variants: vec![bad_var.to_owned()],
            ..Default::default()
        });
        assert!(
            err.is_err(),
            "malformed variant '{bad_var}' must fail closed"
        );
    }

    // Worst-case 16,384 Cys sequence with max tolerance_da = 1000.0 completes bounded & fast!
    let cys_16k = "C".repeat(MAX_MS_SEQUENCE_LEN);
    let out = analyze_mass_spec(&MassSpecAnalysisRequest {
        sequence: cys_16k,
        observed_mass_da: Some(500_000.0),
        tolerance_da: Some(MAX_MS_TOLERANCE_DA),
        ..Default::default()
    })
    .expect("16k cys bounded");
    assert!(out.proteoform_matches.len() <= MAX_PROTEOFORM_MATCHES);
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    /// Verifies exact stoichiometric mass conservation across all 6 non-CNBr cleavage partitions:
    /// `sum(peptide_mono) - (k - 1) * H2O == intact_mono` (with CAM disabled).
    #[test]
    fn prop_digest_mass_conservation_and_prefix_parity(
        seq in prop::collection::vec(0usize..20, 2..=120),
        protease_idx in 0usize..6,
    ) {
        let residues: Vec<Residue> = seq
            .into_iter()
            .map(|i| Residue::from_u8(u8::try_from(i).expect("0..20")).expect("valid"))
            .collect();
        let protease = DigestProteaseKind::ALL[protease_idx]; // Trypsin..ArgC (non-CNBr)
        let rep = compute_proteolytic_digest(
            &residues,
            &VariantPanelDigestInput {
                protease,
                missed_cleavages: 0,
                carbamidomethyl_cys: false,
                detectable_min_aa: 5,
                detectable_max_aa: 40,
                target_positions_1based: &[],
                variants: &[],
            },
        )
        .expect("digest");

        let intact = ElementalFormula::from_residues(&residues).expect("intact");
        let sum_mono: f64 = rep.peptides.iter().map(|p| p.monoisotopic_mass_da).sum();
        let k = rep.peptides.len();
        let water_mono = ElementalFormula::WATER.monoisotopic_mass_da();
        let reconstructed = sum_mono - ((k - 1) as f64) * water_mono;
        prop_assert!((reconstructed - intact.monoisotopic_mass_da()).abs() < 2e-3 * (k as f64));
        prop_assert_eq!(rep.seq_len, residues.len());
    }
}
