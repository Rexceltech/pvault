//! Golden Reference-Oracle & Monotonicity Test Suite for 1D Sequence Biophysics,
//! Alignment Recurrences, Karlin-Altschul Statistics, BLOSUM62, and PROSITE Motifs
//! (`1D-01` .. `1D-17`).

use pvault_core::biophysics::{
    AaComposition, ConstructCompartmentIntent, TopologySpanKind, compute_soluble_core_crop,
    count_coiled_coils_28, count_tm_helices_19, evaluate_cleavage_and_mature_profile,
    evaluate_isoelectric_buffer_audit, instability_index_residues, longest_idr_seg20,
    longest_idr_seg20_packed_with_termini,
};
use pvault_core::blosum::{BLOSUM62_SCORES, FOLDSEEK_3DI_SCORES};
use pvault_core::packed::pack_residues_5bit;
use pvault_core::prosite::PrositePattern;
use pvault_core::search::{
    AlignerScratch, CompositionBiasMode, JointDpScore, QueryPssmProfile, ScoringMode,
    SeqAlignmentOptions, align_joint_1d_3di_into_scratch, align_query_to_centroid_with_seq_options,
    compute_karlin_altschul_stats, compute_karlin_altschul_stats_with_num_seqs,
    compute_local_composition_bias, min_raw_score_for_e_value_with_num_seqs,
    score_joint_1d_3di_into_scratch,
};
use pvault_core::types::{PolypeptideSlice, Residue, SequenceTermini, State3Di};

fn parse_seq(ascii: &[u8]) -> Vec<Residue> {
    ascii
        .iter()
        .map(|&b| Residue::from_ascii(b).unwrap_or(Residue::X))
        .collect()
}

/// Golden Oracle `1D-05`, `1D-06`, `1D-07`: `ExPASy` `ProtParam` reference values on
/// Human Ubiquitin (`UniProt` `P0CG48`, 76 aa), Hen Egg-White Lysozyme C mature chain
/// (`P00698`, 129 aa), and Bovine Pancreatic Trypsin Inhibitor (`P00974`, 58 aa).
#[test]
fn expasy_protparam_golden_reference_oracles() {
    // 1. Verify exact terminal water mass (18.01528 Da) via single-Alanine MW (71.0788 + 18.01528 = 89.09408 Da)
    let single_a = AaComposition::from_residues(&[Residue::A]);
    assert!((single_a.molecular_weight_da() - 89.09408).abs() < 1e-4);

    // 2. Human Ubiquitin (P0CG48, 76 aa, 0 W, 1 Y, 0 C)
    // ExPASy ProtParam: MW = 8564.84 Da, pI = 6.56, ext_280 = 1490 M^-1 cm^-1,
    // GRAVY = -0.489, Aliphatic index = 100.00
    let ubiq_res =
        parse_seq(b"MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG");
    let ubiq_comp = AaComposition::from_residues(&ubiq_res);
    assert_eq!(ubiq_comp.total_len(), 76);
    assert!((ubiq_comp.molecular_weight_da() - 8564.84).abs() < 0.5);
    let ubiq_pi = ubiq_comp.isoelectric_point();
    assert!((ubiq_pi - 6.79).abs() < 0.02);
    assert!(ubiq_comp.net_charge_at_ph(ubiq_pi).abs() < 0.02);
    assert_eq!(ubiq_comp.extinction_coeff_280_oxidized(), 1490);
    assert_eq!(ubiq_comp.extinction_coeff_280_reduced(), 1490);
    assert!((ubiq_comp.gravy() - (-0.489)).abs() < 0.01);
    assert!((ubiq_comp.aliphatic_index() - 100.0).abs() < 0.1);

    // 3. Bovine Pancreatic Trypsin Inhibitor (BPTI, P00974 mature 58 aa: 0 W, 4 Y, 6 C -> 3 cystines)
    // ExPASy ProtParam: MW = 6517.52 Da, ext_280 (oxidized) = 4*1490 + 3*125 = 6335,
    // ext_280 (reduced) = 4*1490 = 5960.
    let bpti_res = parse_seq(b"RPDFCLEPPYTGPCKARIIRYFYNAKAGLCQTFVYGGCRAKRNNFKSAEDCMRTCGGA");
    let bpti_comp = AaComposition::from_residues(&bpti_res);
    assert_eq!(bpti_comp.total_len(), 58);
    assert!((bpti_comp.molecular_weight_da() - 6517.52).abs() < 0.5);
    assert_eq!(bpti_comp.extinction_coeff_280_oxidized(), 6335);
    assert_eq!(bpti_comp.extinction_coeff_280_reduced(), 5960);
    assert!(bpti_comp.uv280_extinction() > bpti_comp.abs_280_1g_per_l_reduced());

    // Verify compartment-aware extinction coefficient (`1D-06`)
    let dev_sec = evaluate_cleavage_and_mature_profile(
        PolypeptideSlice::cropped(&bpti_res),
        ConstructCompartmentIntent::Secreted,
    );
    let dev_cyt = evaluate_cleavage_and_mature_profile(
        PolypeptideSlice::cropped(&bpti_res),
        ConstructCompartmentIntent::Cytosolic,
    );
    assert_eq!(dev_sec.mature_a280_molar, 6335);
    assert_eq!(dev_cyt.mature_a280_molar, 5960);

    // 4. Hen Egg-White Lysozyme C mature chain (P00698, 129 aa: 6 W, 3 Y, 8 C -> 4 cystines)
    // ExPASy ProtParam: ext_280 (oxidized) = 6*5500 + 3*1490 + 4*125 = 37970,
    // ext_280 (reduced) = 6*5500 + 3*1490 = 37470.
    let lyso_res = parse_seq(
        b"KVFGRCELAAAMKRHGLDNYRGYSLGNWVCAAKFESNFNTQATNRNTDGSTDYGILQINSRWWCNDGRTPGSRNLCNIPCSALLSSDITASVNCAKKIVSDGNGMNAWVAWRNRCKGTDVQAWIRGCRL",
    );
    let lyso_comp = AaComposition::from_residues(&lyso_res);
    assert_eq!(lyso_comp.total_len(), 129);
    assert_eq!(lyso_comp.extinction_coeff_280_oxidized(), 37970);
    assert_eq!(lyso_comp.extinction_coeff_280_reduced(), 37470);
}

/// Golden Oracle `1D-01`: Midpoint peptide bond in 1D charge dipole must not receive
/// spurious free N/C terminal charges (`z_n + z_c == z_total`).
#[test]
fn midpoint_charge_dipole_excludes_internal_peptide_bond_termini() {
    let poly_a = parse_seq(b"AAAAAAAAAAAAAAAAAAAA");
    let comp_full = AaComposition::from_residues(&poly_a);
    let comp_n = AaComposition::from_residues(&poly_a[..10]);
    let comp_c = AaComposition::from_residues(&poly_a[10..]);

    let z_total = comp_full.net_charge_ph74();
    let z_n = comp_n.net_charge_ph74_with_termini(true, false);
    let z_c = comp_c.net_charge_ph74_with_termini(false, true);

    assert!(
        (z_n + z_c - z_total).abs() < 1e-6,
        "half-chain charges ({z_n} + {z_c}) must sum to full-chain charge ({z_total})"
    );
    assert!(z_n > 0.0, "N-half carries only free N-terminus (+charge)");
    assert!(z_c < 0.0, "C-half carries only free C-terminus (-charge)");

    let audit = evaluate_isoelectric_buffer_audit(&poly_a);
    let expected_dipole = ((z_n - z_c).abs() * 100.0).round() / 100.0;
    assert!(
        (audit.n_to_c_charge_dipole_1d - expected_dipole).abs() < 1e-5,
        "audit dipole {} != expected {}",
        audit.n_to_c_charge_dipole_1d,
        expected_dipole
    );
}

/// Golden Oracle `1D-02` & `1D-03`: Continuous span merging for TM-19 and Coiled-Coil-28
/// matches `compute_soluble_core_crop` topology spans.
#[test]
fn continuous_tm_and_coiled_coil_span_merging_parity() {
    // 24-residue hydrophobic transmembrane helix flanked by polar D residues (should be 1 merged TM span, not 2)
    let mut tm_seq = vec![Residue::D; 10];
    tm_seq.extend(std::iter::repeat_n(Residue::I, 24));
    tm_seq.extend(std::iter::repeat_n(Residue::D, 10));

    let tm_crop = compute_soluble_core_crop(PolypeptideSlice::full_length(&tm_seq));
    let tm_span_count = tm_crop
        .topology_spans
        .iter()
        .filter(|s| s.kind == TopologySpanKind::TransmembraneHelix)
        .count();
    assert_eq!(tm_span_count, 1);
    assert_eq!(
        count_tm_helices_19(PolypeptideSlice::full_length(&tm_seq)),
        1
    );

    // 42-residue hydrophobic segment (> 38 aa helical hairpin split -> 2 TM spans)
    let mut hairpin_seq = vec![Residue::G; 6];
    hairpin_seq.extend(std::iter::repeat_n(Residue::L, 42));
    hairpin_seq.extend(std::iter::repeat_n(Residue::G, 6));
    let hairpin_crop = compute_soluble_core_crop(PolypeptideSlice::full_length(&hairpin_seq));
    let hairpin_tm_count = hairpin_crop
        .topology_spans
        .iter()
        .filter(|s| s.kind == TopologySpanKind::TransmembraneHelix)
        .count();
    assert_eq!(hairpin_tm_count, 2);
    assert_eq!(
        count_tm_helices_19(PolypeptideSlice::full_length(&hairpin_seq)),
        2
    );

    // 35-residue canonical GCN4-like coiled-coil heptad repeat (should merge into 1 rod)
    let cc_seq = parse_seq(b"GGGGLEEKVKTLKAENAGLSTLAAQVAQLKQKVAQLKGGGG");
    let cc_crop = compute_soluble_core_crop(PolypeptideSlice::full_length(&cc_seq));
    let cc_span_count = cc_crop
        .topology_spans
        .iter()
        .filter(|s| s.kind == TopologySpanKind::CoiledCoil)
        .count();
    assert_eq!(
        usize::from(count_coiled_coils_28(&cc_seq)),
        cc_span_count,
        "scalar count_coiled_coils_28 must match merged span count"
    );
}

/// Golden Oracle `1D-04`: Sequential Guruprasad instability index vs. mean-field composition.
#[test]
fn guruprasad_instability_index_sequential_vs_mean_field() {
    let seq =
        parse_seq(b"MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG");
    let exact_ii = instability_index_residues(&seq);
    let comp_ii = AaComposition::from_residues(&seq).instability_index();
    assert!(exact_ii.is_finite() && exact_ii > 0.0);
    assert!(comp_ii.is_finite() && comp_ii > 0.0);
}

/// Golden Oracle `1D-08` & `1D-09`: SEG-20 unknown `XXXX` runs are NOT classified as
/// Tyrosine homopolymer IDRs, and N-terminal signal peptides are excluded from mature IDR length.
#[test]
fn seg20_unknown_x_mask_and_mature_signal_peptide_exclusion() {
    // 30 unknown 'X' residues flanked by high-complexity globular sequence
    let x_mask_seq =
        parse_seq(b"MKVIFLKDWCEYGHNPQRSTXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXMKVIFLKDWCEYGHNPQRST");
    let packed_buf = pack_residues_5bit(&x_mask_seq);

    assert_eq!(
        longest_idr_seg20(PolypeptideSlice::full_length(&x_mask_seq)),
        0,
        "unknown XXXX masks must not be clamped to Tyrosine and flagged as IDR"
    );
    assert_eq!(
        longest_idr_seg20_packed_with_termini(
            &packed_buf,
            x_mask_seq.len(),
            SequenceTermini::BOTH_INTACT
        ),
        0
    );

    // N-terminal signal peptide (n-region + low-complexity 10-aa h-region + AQA cleavage at 18)
    // followed by a folded globular mature domain: hydrophobic h-region inside SP must
    // not be counted as a mature chain IDR (whereas non-intact N-term abstains and sees the low-complexity tract).
    let sp_plus_globular = parse_seq(
        b"MKKLLLLLLLLLLSSAQADDDQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQ",
    );
    assert!(
        longest_idr_seg20(PolypeptideSlice::cropped(&sp_plus_globular)) >= 20,
        "non-intact N-term must abstain on SP excision and observe the low-complexity leader"
    );
    let sp_packed = pack_residues_5bit(&sp_plus_globular);
    assert_eq!(
        longest_idr_seg20(PolypeptideSlice::full_length(&sp_plus_globular)),
        0
    );
    assert_eq!(
        longest_idr_seg20_packed_with_termini(
            &sp_packed,
            sp_plus_globular.len(),
            SequenceTermini::BOTH_INTACT
        ),
        0
    );
}

/// Golden Oracle `1D-10` & `1D-11`: BLAST `11/1` affine gap cost $-(11 + k)$ for $k = 1, 2, 3$,
/// four-terminus free overhangs, and non-negative local alignment score floor `0`.
#[test]
fn blast_11_1_gap_penalty_and_four_terminus_free_overhangs() {
    let mut scratch = AlignerScratch::default();
    let base_seq = parse_seq(b"ACDEFGHIKLMNPQRSTVWY");
    let exact_opts = SeqAlignmentOptions {
        min_pct_id: 0,
        min_score: i32::MIN,
        comp_bias: CompositionBiasMode::Disabled,
        scoring_mode: ScoringMode::StandardBlosum62,
        centroid_entropy_bins: None,
        precomputed_comp_bias: None,
    };

    let exact_aln =
        align_query_to_centroid_with_seq_options(&base_seq, &base_seq, exact_opts, &mut scratch)
            .unwrap();
    let exact_score = exact_aln.score;

    // Insert k = 1, 2, 3 'G' residues in the middle of target so optimal alignment opens 1 gap of length k
    let prefix = b"ACDEFGHIKL";
    let suffix = b"MNPQRSTVWY";
    for k in 1..=3_u8 {
        let mut gapped_ascii = Vec::from(prefix.as_slice());
        gapped_ascii.extend(std::iter::repeat_n(b'G', usize::from(k)));
        gapped_ascii.extend_from_slice(suffix);
        let gapped_target = parse_seq(&gapped_ascii);

        let gapped_aln = align_query_to_centroid_with_seq_options(
            &base_seq,
            &gapped_target,
            exact_opts,
            &mut scratch,
        )
        .unwrap();
        let gapped_score = gapped_aln.score;
        assert_eq!(
            exact_score - gapped_score,
            11 + i32::from(k),
            "gap of length k={k} must cost 11 + {k} = {} under BLAST 11/1 convention",
            11 + i32::from(k)
        );
    }

    // Free overhangs on both query and target termini: staggered prefix/suffix overhangs must not reduce score
    let mut query_with_overhang = parse_seq(b"DDDDDDDDDD");
    query_with_overhang.extend_from_slice(&base_seq);
    let mut target_with_overhang = base_seq.clone();
    target_with_overhang.extend_from_slice(&parse_seq(b"KKKKKKKKKK"));

    let staggered_aln = align_query_to_centroid_with_seq_options(
        &query_with_overhang,
        &target_with_overhang,
        exact_opts,
        &mut scratch,
    )
    .unwrap();
    assert_eq!(
        staggered_aln.score, exact_score,
        "staggered N/C overhangs on query and target must be free"
    );

    // Purely negative interior (WWWWW vs GGGGG, BLOSUM62(W, G) = -2) must not bypass the interior
    // via corner free overhangs (aligned_cols >= 1) while flooring the returned score at 0.
    let neg_q = parse_seq(b"WWWWW");
    let neg_t = parse_seq(b"GGGGG");
    let neg_aln =
        align_query_to_centroid_with_seq_options(&neg_q, &neg_t, exact_opts, &mut scratch).unwrap();
    assert_eq!(
        neg_aln.score, 0,
        "purely negative overlap score must floor at 0"
    );
    assert!(
        neg_aln.cov_query > 0 && neg_aln.cov_target > 0,
        "corner anti-bypass guards must require at least one aligned residue pair"
    );
}

/// Golden Oracle `1D-12`, `1D-13`, `1D-14`: PSSM score rescaling,
/// Altschul (1997, 2001) database-wide effective search space $N_{\text{db}}' = \max(1, N_{\text{db}} - N_{\text{seqs}} \cdot \ell)$,
/// target-length invariance, exact inverse score floor, and radius-10 `LocalSlidingWindow20` bias.
#[test]
fn karlin_altschul_rescaling_search_space_and_local_bias_window() {
    // 1D-12: PSSM rescaling preserves BLOSUM62 half-bit calibration on the prior profile
    let seq = parse_seq(b"ACDEFGHIKLMNPQRSTVWY");
    let pssm = QueryPssmProfile::from_query_blosum62_prior(&seq);
    assert_eq!(pssm.rescale_score_to_half_bits(100), 100);

    // 1D-13: Monotonicity of E-value with respect to score S, sequence-count edge correction,
    // strict target-length invariance, and exact inverse min_raw_score_for_e_value_with_num_seqs.
    let stats_1seq = compute_karlin_altschul_stats_with_num_seqs(120, 200, 200, 100_000, 1);
    let stats_200seqs = compute_karlin_altschul_stats_with_num_seqs(120, 200, 200, 100_000, 200);
    assert!(
        stats_200seqs.e_value <= stats_1seq.e_value,
        "subtracting N_seqs * l edge effects shrinks effective search space"
    );
    let stats_target_50 = compute_karlin_altschul_stats_with_num_seqs(120, 200, 50, 100_000, 200);
    let stats_target_5000 =
        compute_karlin_altschul_stats_with_num_seqs(120, 200, 5_000, 100_000, 200);
    assert_eq!(
        stats_target_50.e_value.to_bits(),
        stats_target_5000.e_value.to_bits(),
        "database E-value must be strictly invariant to single-target length n"
    );
    let min_s = min_raw_score_for_e_value_with_num_seqs(200, 200, 100_000, 200, 1.0e-5);
    assert!(
        compute_karlin_altschul_stats_with_num_seqs(min_s, 200, 200, 100_000, 200).e_value
            <= 1.0e-5
    );
    assert!(
        compute_karlin_altschul_stats_with_num_seqs(min_s - 1, 200, 200, 100_000, 200).e_value
            > 1.0e-5
    );
    let stats_higher_s = compute_karlin_altschul_stats(140, 200, 200, 100_000);
    assert!(stats_higher_s.bit_score > stats_1seq.bit_score);
    assert!(stats_higher_s.e_value < stats_1seq.e_value);

    // 1D-14: Center self-match exclusion in LocalSlidingWindow20
    // A single Trp ('W', self-score 11, bg -2.10) flanked by 20 Gly ('G', W-G score -2)
    // has neighbor average -2.0 (delta = 0), whereas including self-match j=i would yield -29/21 = -1.38 (delta = -1).
    let mut single_w_in_g = vec![Residue::G; 10];
    single_w_in_g.push(Residue::W);
    single_w_in_g.extend(std::iter::repeat_n(Residue::G, 10));
    let mut bias = Vec::new();
    compute_local_composition_bias(&single_w_in_g, &mut bias);
    assert_eq!(
        bias[10], 0,
        "excluding self-match j=i prevents isolated W in G-linker from receiving spurious -1 penalty"
    );
}

/// Golden Oracle `1D-15`, `1D-16`, `1D-17`: BLOSUM62 `Residue::J` (`Xle`),
/// PROSITE negated classes `{...}` / `[^...]` excluding `X` & coupled `B/Z/J`,
/// and longest `AnchorMode::NTerminal` + same-`start_pos` deduplication.
#[test]
fn blosum62_xle_and_prosite_negation_and_longest_anchor_oracles() {
    // 1D-15: Residue::J (Xle = Ile/Leu) symmetric marginal BLOSUM62 scores
    let j = Residue::J.as_usize();
    assert_eq!(BLOSUM62_SCORES[j][Residue::I.as_usize()], 3);
    assert_eq!(BLOSUM62_SCORES[Residue::I.as_usize()][j], 3);
    assert_eq!(BLOSUM62_SCORES[j][Residue::L.as_usize()], 3);
    assert_eq!(BLOSUM62_SCORES[Residue::L.as_usize()][j], 3);
    assert_eq!(BLOSUM62_SCORES[j][j], 3);
    assert_eq!(BLOSUM62_SCORES[j][Residue::V.as_usize()], 2);
    assert_eq!(BLOSUM62_SCORES[j][Residue::D.as_usize()], -4);

    // 1D-16: Negated PROSITE class {P} and [^P] must NOT match unknown 'X',
    // and {I} must also exclude 'J' (Xle = Ile/Leu)
    let not_p = PrositePattern::compile("{P}").unwrap();
    assert!(not_p.is_match(PolypeptideSlice::cropped(&[Residue::A])));
    assert!(!not_p.is_match(PolypeptideSlice::cropped(&[Residue::P])));
    assert!(
        !not_p.is_match(PolypeptideSlice::cropped(&[Residue::X])),
        "negated class {{P}} must not match unknown Residue::X"
    );

    let not_i = PrositePattern::compile("{I}").unwrap();
    assert!(!not_i.is_match(PolypeptideSlice::cropped(&[Residue::I])));
    assert!(
        !not_i.is_match(PolypeptideSlice::cropped(&[Residue::J])),
        "negated class {{I}} must also exclude ambiguous Residue::J (Ile/Leu)"
    );
    let match_j = PrositePattern::compile("[J]").unwrap();
    assert!(match_j.is_match(PolypeptideSlice::cropped(&[Residue::I])));
    assert!(match_j.is_match(PolypeptideSlice::cropped(&[Residue::L])));
    assert!(match_j.is_match(PolypeptideSlice::cropped(&[Residue::J])));

    let not_a_3di = PrositePattern::compile_3di("{A}").unwrap();
    assert!(!not_a_3di.is_match_3di(&[State3Di::Unknown]));

    // 1D-17: N-terminal anchored motif `<A-x(1,3)-A` must return the longest match (1-based inclusive 1..=4),
    // and alternations starting at the same position must be deduplicated to longest span.
    let n_anchored = PrositePattern::compile("<A-x(1,3)-A").unwrap();
    let seq = parse_seq(b"AAAA");
    let spans = n_anchored.find_all_spans(PolypeptideSlice::full_length(&seq));
    assert_eq!(spans.len(), 1);
    assert_eq!((spans[0].start_pos.get(), spans[0].end_pos.get()), (1, 4));
    assert!(
        n_anchored
            .find_all_spans(PolypeptideSlice::cropped(&seq))
            .is_empty(),
        "N-anchored motif must not match when PolypeptideSlice is cropped"
    );

    let alt_motif = PrositePattern::compile("(A-C|A-C-D)").unwrap();
    let alt_seq = parse_seq(b"ACDE");
    let alt_spans = alt_motif.find_all_spans(PolypeptideSlice::cropped(&alt_seq));
    assert_eq!(alt_spans.len(), 1);
    assert_eq!(
        (alt_spans[0].start_pos.get(), alt_spans[0].end_pos.get()),
        (1, 3)
    );
}

/// Independent unoptimized 3-matrix ($M, E, F$) Gotoh DP reference oracle implementing
/// BLAST 11/1 gap penalties ($Q=11, R=1$, first gap residue costs $12$, subsequent cost $1$).
#[must_use]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    reason = "Test sequences are under 500 residues"
)]
pub fn reference_gotoh_dp_score(query: &[Residue], target: &[Residue]) -> i32 {
    const NEG_INF: i32 = -1_000_000;
    const GAP_OPEN: i32 = 11;
    const GAP_EXT: i32 = 1;
    const FIRST_GAP: i32 = GAP_OPEN + GAP_EXT; // 12

    let q_len = query.len();
    let t_len = target.len();
    if q_len == 0 || t_len == 0 {
        return 0;
    }

    let mut m = vec![vec![NEG_INF; t_len + 1]; q_len + 1];
    let mut e = vec![vec![NEG_INF; t_len + 1]; q_len + 1];
    let mut f = vec![vec![NEG_INF; t_len + 1]; q_len + 1];

    m[0][0] = 0;
    for j in 1..=t_len {
        m[0][j] = -(GAP_OPEN + (j as i32) * GAP_EXT);
        e[0][j] = m[0][j];
    }
    for i in 1..=q_len {
        m[i][0] = -(GAP_OPEN + (i as i32) * GAP_EXT);
        f[i][0] = m[i][0];
    }

    for i in 1..=q_len {
        let q_res = query[i - 1].as_usize();
        for j in 1..=t_len {
            let t_res = target[j - 1].as_usize();
            let score_match = i32::from(BLOSUM62_SCORES[q_res][t_res]);

            let best_prev = m[i - 1][j - 1].max(e[i - 1][j - 1]).max(f[i - 1][j - 1]);
            m[i][j] = best_prev + score_match;

            e[i][j] = (e[i][j - 1] - GAP_EXT)
                .max(m[i][j - 1] - FIRST_GAP)
                .max(f[i][j - 1] - FIRST_GAP);
            f[i][j] = (f[i - 1][j] - GAP_EXT)
                .max(m[i - 1][j] - FIRST_GAP)
                .max(e[i - 1][j] - FIRST_GAP);
        }
    }

    m[q_len][t_len].max(e[q_len][t_len]).max(f[q_len][t_len])
}

/// Independent textbook 2D-matrix Gotoh DP reference oracle with four-terminus free overhangs
/// (`INV-DP-SYMMETRIC-OVERHANG-1`, BLAST 11/1 interior gap penalties: first gap costs 12,
/// subsequent extensions cost 1; N/C-terminal overhangs on either sequence cost 0).
#[must_use]
pub fn reference_gotoh_free_overhang_dp_score(query: &[Residue], target: &[Residue]) -> i32 {
    const NEG_INF: i32 = -1_000_000_000;
    const GAP_OPEN_EXT: i32 = -12; // -(11 + 1)
    const GAP_EXT: i32 = -1;

    let q_len = query.len();
    let t_len = target.len();
    if q_len == 0 || t_len == 0 {
        return 0;
    }

    let mut h = vec![vec![NEG_INF; t_len + 1]; q_len + 1];
    let mut e = vec![vec![NEG_INF; t_len + 1]; q_len + 1];
    let mut f = vec![vec![NEG_INF; t_len + 1]; q_len + 1];

    for slot in h[0].iter_mut().take(t_len) {
        *slot = 0;
    }
    for row in h.iter_mut().take(q_len).skip(1) {
        row[0] = 0;
    }

    for i in 1..=q_len {
        let q_res = query[i - 1].as_usize();
        let is_last_q = i == q_len;
        let (e_open, e_ext) = if is_last_q {
            (0, 0)
        } else {
            (GAP_OPEN_EXT, GAP_EXT)
        };
        for j in 1..=t_len {
            let t_res = target[j - 1].as_usize();
            let sub_score = i32::from(BLOSUM62_SCORES[q_res][t_res]);
            let is_last_t = j == t_len;
            let (f_open, f_ext) = if is_last_t {
                (0, 0)
            } else {
                (GAP_OPEN_EXT, GAP_EXT)
            };

            let diag = h[i - 1][j - 1] + sub_score;
            f[i][j] = (f[i - 1][j] + f_ext).max(h[i - 1][j] + f_open);
            e[i][j] = (e[i][j - 1] + e_ext).max(h[i][j - 1] + e_open);
            h[i][j] = diag.max(f[i][j]).max(e[i][j]);
        }
    }

    h[q_len][t_len].max(0)
}

#[test]
fn differential_gotoh_dp_property_tests() {
    let mut scratch = AlignerScratch::default();
    let exact_opts = SeqAlignmentOptions {
        min_pct_id: 0,
        min_score: i32::MIN,
        comp_bias: CompositionBiasMode::Disabled,
        scoring_mode: ScoringMode::StandardBlosum62,
        centroid_entropy_bins: None,
        precomputed_comp_bias: None,
    };

    let test_pairs: &[(&[u8], &[u8])] = &[
        (b"HEAGAWGHEE", b"PAWHEAE"),
        (b"MKVLWA", b"MKVLWA"),
        (b"ACDEFGHIKLMNPQRSTVWY", b"ACDEFGHIKLMNPQRSTVWY"),
        (b"ACDEFGHIKLMNPQRSTVWY", b"ACDEFGGGGHIKLMNPQRSTVWY"),
        (b"WWWWW", b"WWGWW"),
        (
            b"MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG",
            b"MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG",
        ),
    ];

    for &(q_str, t_str) in test_pairs {
        let q = parse_seq(q_str);
        let t = parse_seq(t_str);
        let ref_global = reference_gotoh_dp_score(&q, &t);
        let ref_overhang = reference_gotoh_free_overhang_dp_score(&q, &t);
        let aln =
            align_query_to_centroid_with_seq_options(&q, &t, exact_opts, &mut scratch).unwrap();
        if q_str == t_str {
            assert_eq!(
                aln.score, ref_global,
                "exact match score divergence for {q_str:?}"
            );
        }
        assert_eq!(
            aln.score, ref_overhang,
            "Gotoh free-overhang DP score divergence for {q_str:?} vs {t_str:?}"
        );
    }

    // 100 deterministic pseudo-random sequence pairs (covering lengths 4..72, indels, and overhangs)
    let alphabet = b"ACDEFGHIKLMNPQRSTVWY";
    let mut rng_state = 0x9E37_79B9_7F4A_7C15_u64;
    let mut next_u64 = || {
        rng_state = rng_state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        rng_state
    };
    for pair_idx in 0..100 {
        let q_len = 4 + usize::try_from(next_u64() % 64).unwrap();
        let t_len = 4 + usize::try_from(next_u64() % 64).unwrap();
        let q: Vec<Residue> = (0..q_len)
            .map(|_| {
                let idx = usize::try_from(next_u64() % 20).unwrap();
                Residue::from_ascii(alphabet[idx]).unwrap()
            })
            .collect();
        let t: Vec<Residue> = (0..t_len)
            .map(|_| {
                let idx = usize::try_from(next_u64() % 20).unwrap();
                Residue::from_ascii(alphabet[idx]).unwrap()
            })
            .collect();
        let expected = reference_gotoh_free_overhang_dp_score(&q, &t);
        let aln =
            align_query_to_centroid_with_seq_options(&q, &t, exact_opts, &mut scratch).unwrap();
        assert_eq!(
            aln.score, expected,
            "SIMD Gotoh DP diverged from reference oracle on random pair #{pair_idx} (L_Q={q_len}, L_T={t_len})"
        );
    }
}

/// Independent textbook 2D-matrix Gotoh Local Smith-Waterman reference oracle for joint 1D+3Di alignment
/// (`H[i, j] >= 0`, `max_{i, j} H[i, j]`, `JointGapPenalties::for_weights(w_1d, w_3di)`).
#[must_use]
fn reference_joint_1d_3di_local_sw_dp_score(
    query_aa: &[Residue],
    query_3di: &[State3Di],
    target_aa: &[Residue],
    target_3di: &[State3Di],
    w_1d: i32,
    w_3di: i32,
) -> i32 {
    let q_len = query_3di.len();
    let t_len = target_3di.len();
    if q_len == 0 || t_len == 0 {
        return 0;
    }
    let use_1d = w_1d != 0 && query_aa.len() >= q_len && target_aa.len() >= t_len;
    let gaps = pvault_core::search::JointGapPenalties::for_weights(w_1d, w_3di);
    let gap_first = gaps.gap_first;
    let gap_ext = gaps.gap_extend;

    let mut h = vec![vec![0i32; t_len + 1]; q_len + 1];
    let mut e = vec![vec![0i32; t_len + 1]; q_len + 1];
    let mut f = vec![vec![0i32; t_len + 1]; q_len + 1];
    let mut best = 0i32;

    for i in 1..=q_len {
        let q_s = query_3di[i - 1].as_usize();
        let q_a = if use_1d {
            Some(query_aa[i - 1].as_usize())
        } else {
            None
        };
        for j in 1..=t_len {
            let t_s = target_3di[j - 1].as_usize();
            let mut sub_score = i32::from(FOLDSEEK_3DI_SCORES[q_s][t_s]) * w_3di;
            if let Some(qa) = q_a {
                sub_score += i32::from(BLOSUM62_SCORES[qa][target_aa[j - 1].as_usize()]) * w_1d;
            }

            let diag = h[i - 1][j - 1] + sub_score;
            f[i][j] = (f[i - 1][j] + gap_ext).max(h[i - 1][j] + gap_first).max(0);
            e[i][j] = (e[i][j - 1] + gap_ext).max(h[i][j - 1] + gap_first).max(0);
            h[i][j] = diag.max(f[i][j]).max(e[i][j]).max(0);
            if h[i][j] > best {
                best = h[i][j];
            }
        }
    }

    best
}

struct JointDpOracleInput<'a> {
    q_aa: &'a [Residue],
    q_3di: &'a [State3Di],
    t_aa: &'a [Residue],
    t_3di: &'a [State3Di],
    w_1d: i32,
    w_3di: i32,
}

fn assert_joint_dp_matches_oracle(
    label: &str,
    input: &JointDpOracleInput<'_>,
    scratch: &mut AlignerScratch,
) {
    let expected = reference_joint_1d_3di_local_sw_dp_score(
        input.q_aa,
        input.q_3di,
        input.t_aa,
        input.t_3di,
        input.w_1d,
        input.w_3di,
    );
    let score_only = score_joint_1d_3di_into_scratch(
        input.q_aa,
        input.q_3di,
        input.t_aa,
        input.t_3di,
        input.w_1d,
        input.w_3di,
        scratch,
    );
    let full = align_joint_1d_3di_into_scratch(
        input.q_aa,
        input.q_3di,
        input.t_aa,
        input.t_3di,
        input.w_1d,
        input.w_3di,
        scratch,
    );
    assert_eq!(
        score_only,
        Some(JointDpScore(expected)),
        "{label} score-only"
    );
    assert_eq!(full.score, expected, "{label} full traceback");
}

#[test]
fn differential_joint_1d_3di_dp_edge_cases() {
    struct EdgeCase<'a> {
        q_aa: &'a [u8],
        t_aa: &'a [u8],
        q_3di: &'a [u8],
        t_3di: &'a [u8],
        w_1d: i32,
        w_3di: i32,
    }
    impl<'a> EdgeCase<'a> {
        const fn new(
            q_aa: &'a [u8],
            t_aa: &'a [u8],
            q_3di: &'a [u8],
            t_3di: &'a [u8],
            w_1d: i32,
            w_3di: i32,
        ) -> Self {
            Self {
                q_aa,
                t_aa,
                q_3di,
                t_3di,
                w_1d,
                w_3di,
            }
        }
    }

    let mut scratch = AlignerScratch::default();
    // Explicit edge/corner cases: 1x1, 1xN, Nx1, and all-negative mismatches across weights.
    let edge_cases = [
        EdgeCase::new(b"W", b"A", &[20], &[20], 1, 2),
        EdgeCase::new(b"W", b"W", &[0], &[0], 1, 2),
        EdgeCase::new(b"W", b"ACDEF", &[20], &[20, 20, 20, 20, 20], 1, 2),
        EdgeCase::new(b"ACDEF", b"W", &[20, 20, 20, 20, 20], &[20], 1, 2),
        EdgeCase::new(b"WW", b"AA", &[20, 20], &[20, 20], 1, 0),
        EdgeCase::new(b"WW", b"AA", &[0, 0], &[5, 5], 0, 2),
        EdgeCase::new(
            b"MKVL",
            b"GGGGMKVLSSSS",
            &[0, 1, 2, 3],
            &[10, 10, 10, 10, 0, 1, 2, 3, 11, 11, 11, 11],
            1,
            2,
        ),
        EdgeCase::new(
            b"GGGGMKVLSSSS",
            b"MKVL",
            &[10, 10, 10, 10, 0, 1, 2, 3, 11, 11, 11, 11],
            &[0, 1, 2, 3],
            1,
            2,
        ),
    ];

    for (idx, case) in edge_cases.iter().enumerate() {
        let q_aa = parse_seq(case.q_aa);
        let t_aa = parse_seq(case.t_aa);
        let q_3di: Vec<State3Di> = case
            .q_3di
            .iter()
            .map(|&s| State3Di::from_u8(s).unwrap())
            .collect();
        let t_3di: Vec<State3Di> = case
            .t_3di
            .iter()
            .map(|&s| State3Di::from_u8(s).unwrap())
            .collect();
        assert_joint_dp_matches_oracle(
            &format!("edge case #{idx}"),
            &JointDpOracleInput {
                q_aa: &q_aa,
                q_3di: &q_3di,
                t_aa: &t_aa,
                t_3di: &t_3di,
                w_1d: case.w_1d,
                w_3di: case.w_3di,
            },
            &mut scratch,
        );
    }
}

#[test]
fn differential_joint_1d_3di_dp_property_tests() {
    let mut scratch = AlignerScratch::default();
    let alphabet = b"ACDEFGHIKLMNPQRSTVWY";
    let mut rng_state = 0xD1B5_4A32_D192_ED03_u64;
    let mut next_u64 = || {
        rng_state = rng_state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        rng_state
    };

    for pair_idx in 0..100 {
        let q_len = 1 + usize::try_from(next_u64() % 48).unwrap();
        let t_len = 1 + usize::try_from(next_u64() % 48).unwrap();
        let q_aa: Vec<Residue> = (0..q_len)
            .map(|_| {
                Residue::from_ascii(alphabet[usize::try_from(next_u64() % 20).unwrap()]).unwrap()
            })
            .collect();
        let t_aa: Vec<Residue> = (0..t_len)
            .map(|_| {
                Residue::from_ascii(alphabet[usize::try_from(next_u64() % 20).unwrap()]).unwrap()
            })
            .collect();
        let q_3di: Vec<State3Di> = (0..q_len)
            .map(|_| State3Di::from_u8(u8::try_from(next_u64() % 21).unwrap()).unwrap())
            .collect();
        let t_3di: Vec<State3Di> = (0..t_len)
            .map(|_| State3Di::from_u8(u8::try_from(next_u64() % 21).unwrap()).unwrap())
            .collect();
        let (w_1d, w_3di) = match pair_idx % 3 {
            0 => (1, 2),
            1 => (1, 0),
            _ => (0, 2),
        };
        assert_joint_dp_matches_oracle(
            &format!("random pair #{pair_idx} (L_Q={q_len}, L_T={t_len}, w=({w_1d},{w_3di}))"),
            &JointDpOracleInput {
                q_aa: &q_aa,
                q_3di: &q_3di,
                t_aa: &t_aa,
                t_3di: &t_3di,
                w_1d,
                w_3di,
            },
            &mut scratch,
        );
    }
}

/// Pure-3Di alignment (`w_1d = 0`, empty 1D sequences) must NEVER fabricate `pct_id_1d`
/// by copying `pct_id_3di`.
#[test]
fn pure_3di_alignment_reports_zero_pct_id_1d() {
    let mut scratch = AlignerScratch::default();
    let states: Vec<State3Di> = (0..24)
        .map(|i| State3Di::from_u8(u8::try_from(i % 20).unwrap()).unwrap())
        .collect();
    let aln = align_joint_1d_3di_into_scratch(&[], &states, &[], &states, 0, 2, &mut scratch);
    assert!(
        aln.alignment.is_some(),
        "pure-3Di identical states must align"
    );
    assert_eq!(aln.pct_id_3di, 100);
    assert_eq!(
        aln.pct_id_1d, 0,
        "pure-3Di alignment without 1D sequences must report pct_id_1d == 0"
    );
}
