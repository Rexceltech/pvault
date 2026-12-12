//! Module-boundary export parity and 5-bit packed vs. `&[Residue]` equivalence tests
//! for `pvault_core::biophysics::composition`.

use crate::biophysics::composition::{
    AaComposition, COILED_COIL_WINDOW, CoiledCoilOligomerState, ConstructTopologyMetrics,
    CoreAnchorKind, DEFAULT_TERMINAL_WINDOW_LEN, HESSA_TM_COOP_THRESHOLD_MCAL,
    HESSA_TM_INIT_THRESHOLD_MCAL, HESSA_TM_MAX_LEN, HESSA_TM_MIN_LEN, MAX_TERMINAL_WINDOW_LEN,
    MIN_SIGNAL_PEPTIDE_SEQ_LEN, MIN_TERMINAL_WINDOW_LEN, PackedSubwindowSlice, PackedTopologyInput,
    ProtectedCoreAnchor, SEG_IDR_WINDOW, SEG20_ENTROPY_DELTA_Q10, SEG20_LOW_COMPLEXITY_SUM_Q10,
    SP_SCAN_WINDOW, SP_UNPACK_WINDOW, SignalPeptideProvenance, SolubleCoreCropDto,
    SolubleCoreCropRequest, TerminalBiophysMetrics, TerminalMetricKind, TerminusKind,
    TopologySpanDto, TopologySpanKind, compute_hydropathy_window_19_profile,
    compute_soluble_core_crop, compute_soluble_core_crop_with_anchors,
    compute_soluble_core_crop_with_request, count_coiled_coils_28, count_coiled_coils_28_packed,
    count_tm_helices_19, count_tm_helices_19_packed, eval_construct_topology_packed,
    eval_construct_topology_residues, eval_terminal_biophysics_packed,
    eval_terminal_biophysics_residues, eval_terminal_biophysics_subwindow, hydropathy_window_19_at,
    inferred_len_bounds_for_mw, instability_index_packed_5bit, instability_index_residues,
    longest_idr_seg20, longest_idr_seg20_packed, max_hydropathy_window_19, residue_charge_ph74,
    signal_peptide_cleavage_pos, signal_peptide_cleavage_pos_packed,
};
use crate::packed::pack_residues_5bit;
use crate::types::{PolypeptideSlice, Residue, SequenceTermini};

use crate::test_helpers::parse_seq_lossy as parse_seq;

#[test]
fn test_three_surface_reexport_parity() {
    assert_eq!(
        DEFAULT_TERMINAL_WINDOW_LEN,
        crate::DEFAULT_TERMINAL_WINDOW_LEN
    );
    assert_eq!(
        MIN_TERMINAL_WINDOW_LEN,
        crate::biophysics::MIN_TERMINAL_WINDOW_LEN
    );
    assert_eq!(MAX_TERMINAL_WINDOW_LEN, crate::MAX_TERMINAL_WINDOW_LEN);
    assert_eq!(
        HESSA_TM_INIT_THRESHOLD_MCAL,
        crate::biophysics::HESSA_TM_INIT_THRESHOLD_MCAL
    );
    assert_eq!(HESSA_TM_COOP_THRESHOLD_MCAL, 2000);
    assert_eq!(HESSA_TM_MIN_LEN, 19);
    assert_eq!(HESSA_TM_MAX_LEN, 23);
    assert_eq!(
        MIN_SIGNAL_PEPTIDE_SEQ_LEN,
        crate::MIN_SIGNAL_PEPTIDE_SEQ_LEN
    );
    assert_eq!(COILED_COIL_WINDOW, crate::COILED_COIL_WINDOW);
    assert_eq!(SEG_IDR_WINDOW, crate::SEG_IDR_WINDOW);
    assert_eq!(
        SEG20_LOW_COMPLEXITY_SUM_Q10,
        crate::SEG20_LOW_COMPLEXITY_SUM_Q10
    );
    assert_eq!(SP_SCAN_WINDOW, 48);
    assert_eq!(SP_UNPACK_WINDOW, 64);
    assert_eq!(core::mem::size_of::<Option<SignalPeptideProvenance>>(), 1);
    assert_eq!(SEG20_ENTROPY_DELTA_Q10[1], 2048);

    // Extreme negative-penalty sequences (all-Pro, all-Trp, all-Cys) must never overflow i32 accumulators
    for ch in ['P', 'W', 'C', 'F'] {
        let extreme = parse_seq(&ch.to_string().repeat(40));
        let packed_ext = pack_residues_5bit(&extreme);
        assert_eq!(count_coiled_coils_28(&extreme), 0);
        assert_eq!(
            count_coiled_coils_28_packed(PackedTopologyInput::with_termini(
                &packed_ext,
                extreme.len(),
                crate::types::SequenceTermini::NONE,
            )),
            0
        );
    }

    let seq = parse_seq("ACDEFGHIKLMNPQRSTVWY");
    let comp_a = AaComposition::from_residues(&seq);
    let comp_b = crate::biophysics::AaComposition::from_residues(&seq);
    let comp_c = crate::AaComposition::from_residues(&seq);
    assert_eq!(comp_a, comp_b);
    assert_eq!(comp_b, comp_c);

    let q = residue_charge_ph74(Residue::K, true, false);
    assert!((q - crate::residue_charge_ph74(Residue::K, true, false)).abs() < f32::EPSILON);

    assert_eq!(core::mem::size_of::<Option<TerminusKind>>(), 1);
    assert_eq!(core::mem::size_of::<Option<TerminalMetricKind>>(), 1);
    assert_eq!(core::mem::size_of::<Option<TopologySpanKind>>(), 1);
    assert_eq!(core::mem::size_of::<Option<CoiledCoilOligomerState>>(), 1);
    assert_eq!(core::mem::size_of::<Option<CoreAnchorKind>>(), 1);
}

#[test]
fn test_packed_vs_residues_equivalence_across_tail_remainders() {
    let template = parse_seq(concat!(
        "MRMSVGLSLLLPLSGRTFLLLLSVVMAQS",
        "AVRDWENQLEASMHSVLSDLHEAVPTVVG",
        "RMKQLEDKVEELLSKNYHLENEVARLKKLVGER",
        "GGGGSSSSGGGGSSSSGGGGSSSS",
        "LLLLIIIILLLLIIIILLLLIXBZ"
    ));

    for len in [
        0usize,
        1,
        2,
        7,
        8,
        9,
        18,
        19,
        20,
        23,
        24,
        25,
        27,
        28,
        34,
        35,
        36,
        63,
        64,
        65,
        127,
        template.len(),
    ] {
        let sub = &template[..len.min(template.len())];
        let packed = pack_residues_5bit(sub);
        let len_u16 = u16::try_from(sub.len()).expect("test len fits in u16");

        let comp_res = AaComposition::from_residues(sub);
        let comp_pck =
            AaComposition::from_packed_5bit(&packed, len_u16).expect("valid packed slice");
        assert_eq!(comp_res, comp_pck, "AaComposition mismatch at len={len}");

        let ii_res = instability_index_residues(sub);
        let ii_pck = instability_index_packed_5bit(&packed, sub.len());
        assert!(
            (ii_res - ii_pck).abs() <= 1e-5,
            "instability_index mismatch at len={len}: {ii_res} vs {ii_pck}"
        );

        let sub_slice = PolypeptideSlice::full_length(sub);
        assert_eq!(
            signal_peptide_cleavage_pos(sub_slice),
            signal_peptide_cleavage_pos_packed(&packed, sub.len()),
            "signal_peptide_cleavage_pos mismatch at len={len}"
        );
        assert_eq!(
            signal_peptide_cleavage_pos(PolypeptideSlice::cropped(sub)),
            None
        );
        assert_eq!(
            count_tm_helices_19(sub_slice),
            count_tm_helices_19_packed(PackedTopologyInput::full_length(&packed, sub.len())),
            "count_tm_helices_19 mismatch at len={len}"
        );
        assert_eq!(
            count_coiled_coils_28(sub),
            count_coiled_coils_28_packed(PackedTopologyInput::with_termini(
                &packed,
                sub.len(),
                SequenceTermini::NONE,
            )),
            "count_coiled_coils_28 mismatch at len={len}"
        );
        assert_eq!(
            longest_idr_seg20(sub_slice),
            longest_idr_seg20_packed(PackedTopologyInput::full_length(&packed, sub.len())),
            "longest_idr_seg20 mismatch at len={len}"
        );
        assert_eq!(
            eval_construct_topology_residues(sub_slice),
            eval_construct_topology_packed(PackedTopologyInput::full_length(&packed, sub.len())),
            "eval_construct_topology mismatch at len={len}"
        );

        assert_terminal_packed_parity(sub, &packed, len);
    }
}

fn assert_terminal_packed_parity(sub: &[Residue], packed: &[u8], len: usize) {
    let both = SequenceTermini::BOTH_INTACT;
    for win in [8u8, 19, 24, 32, 64] {
        for term in [TerminusKind::NTerm, TerminusKind::CTerm] {
            let m_res = eval_terminal_biophysics_residues(sub, term, win, both);
            let m_pck = eval_terminal_biophysics_packed(packed, sub.len(), term, win, both);
            assert!(
                (m_res.gravy - m_pck.gravy).abs() <= 1e-6
                    && (m_res.net_charge_ph74 - m_pck.net_charge_ph74).abs() <= 1e-5,
                "terminal biophysics mismatch at len={len}, win={win}, term={term:?}: {m_res:?} vs {m_pck:?}"
            );
        }
    }
}

#[test]
fn test_subwindow_unaligned_bit_shifts_and_truncated_inputs() {
    let seq = parse_seq("ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY");
    let packed = pack_residues_5bit(&seq);

    for start in 0..8 {
        let slice_len = 31;
        let sub_res = &seq[start..start + slice_len];
        let sub_desc = PackedSubwindowSlice {
            packed_seq: &packed,
            chain_len: seq.len(),
            start_0based: start,
            slice_len,
        };
        for term in [TerminusKind::NTerm, TerminusKind::CTerm] {
            for win in [13u8, 24] {
                let expected = eval_terminal_biophysics_residues(
                    sub_res,
                    term,
                    win,
                    SequenceTermini::BOTH_INTACT,
                );
                let actual = eval_terminal_biophysics_subwindow(
                    sub_desc,
                    term,
                    win,
                    SequenceTermini::BOTH_INTACT,
                );
                assert!(
                    (expected.metric_value(TerminalMetricKind::Gravy)
                        - actual.metric_value(TerminalMetricKind::Gravy))
                    .abs()
                        <= 1e-6
                );
                assert!(
                    (expected.metric_value(TerminalMetricKind::NetChargePh74)
                        - actual.metric_value(TerminalMetricKind::NetChargePh74))
                    .abs()
                        <= 1e-5
                );
            }
        }
    }

    // Truncated buffer & invalid lane 31 checks
    assert!(AaComposition::from_packed_5bit(&packed[..2], 20).is_none());
    assert!(AaComposition::from_packed_5bit_with_max_cys(&packed, 20, 0).is_none());
    let invalid_lane = [0xFFu8; 5];
    assert!(AaComposition::from_packed_5bit(&invalid_lane, 8).is_none());
    assert_eq!(
        eval_terminal_biophysics_packed(
            &packed[..2],
            20,
            TerminusKind::NTerm,
            24,
            SequenceTermini::BOTH_INTACT,
        ),
        TerminalBiophysMetrics::default()
    );
    assert_eq!(instability_index_packed_5bit(&packed[..2], 20), 0.0);
    assert_eq!(
        eval_construct_topology_packed(PackedTopologyInput::full_length(&packed[..2], 40)),
        ConstructTopologyMetrics::default()
    );
}

#[test]
fn test_terminal_charge_terminus_intactness_gating_on_short_truncated_fragments() {
    use super::super::{q74_c_term, q74_n_term};
    // 19 neutral Alanines: sidechain charge is identically 0.0, isolating BjellqvistPi-v2 Ala termini charges.
    let seq = parse_seq("AAAAAAAAAAAAAAAAAAA");
    assert_eq!(seq.len(), 19);
    let q_n_ala = q74_n_term(Some(Residue::A));
    let q_c_ala = q74_c_term(Some(Residue::A));
    let packed = pack_residues_5bit(&seq);
    let sub = PackedSubwindowSlice {
        packed_seq: &packed,
        chain_len: seq.len(),
        start_0based: 0,
        slice_len: seq.len(),
    };

    // C-truncated fragment (`has_intact_n_term = true, has_intact_c_term = false`):
    // `n_term_charge(18)` and `n_term_charge(19)` must both include ONLY `q74_n_term(Ala)` (+0.6077)
    // and never inject a phantom C-terminal `-0.9999` charge when W reaches len.
    let n_only = SequenceTermini::from_flags(true, false);
    for w in [18u8, 19, 24] {
        let m_res = eval_terminal_biophysics_residues(&seq, TerminusKind::NTerm, w, n_only);
        let m_pck =
            eval_terminal_biophysics_packed(&packed, seq.len(), TerminusKind::NTerm, w, n_only);
        let m_sub = eval_terminal_biophysics_subwindow(sub, TerminusKind::NTerm, w, n_only);
        assert!(
            (m_res.net_charge_ph74 - q_n_ala).abs() < 1e-5,
            "w={w}: {m_res:?}"
        );
        assert_eq!(
            m_pck.net_charge_ph74.to_bits(),
            m_res.net_charge_ph74.to_bits()
        );
        assert_eq!(
            m_sub.net_charge_ph74.to_bits(),
            m_res.net_charge_ph74.to_bits()
        );
    }

    // N-truncated fragment (`has_intact_n_term = false, has_intact_c_term = true`):
    // `c_term_charge(18)` and `c_term_charge(19)` must both include ONLY `q74_c_term(Ala)` (-0.9999).
    let c_only = SequenceTermini::from_flags(false, true);
    for w in [18u8, 19, 24] {
        let m_res = eval_terminal_biophysics_residues(&seq, TerminusKind::CTerm, w, c_only);
        let m_pck =
            eval_terminal_biophysics_packed(&packed, seq.len(), TerminusKind::CTerm, w, c_only);
        let m_sub = eval_terminal_biophysics_subwindow(sub, TerminusKind::CTerm, w, c_only);
        assert!(
            (m_res.net_charge_ph74 - q_c_ala).abs() < 1e-5,
            "w={w}: {m_res:?}"
        );
        assert_eq!(
            m_pck.net_charge_ph74.to_bits(),
            m_res.net_charge_ph74.to_bits()
        );
        assert_eq!(
            m_sub.net_charge_ph74.to_bits(),
            m_res.net_charge_ph74.to_bits()
        );
    }

    // Both intact: W = 18 sees only its own terminus, W = 19 spans both termini (`q_n_ala + q_c_ala`).
    let both = SequenceTermini::BOTH_INTACT;
    let m18_n = eval_terminal_biophysics_residues(&seq, TerminusKind::NTerm, 18, both);
    let m19_n = eval_terminal_biophysics_residues(&seq, TerminusKind::NTerm, 19, both);
    assert!((m18_n.net_charge_ph74 - q_n_ala).abs() < 1e-5);
    assert!((m19_n.net_charge_ph74 - (q_n_ala + q_c_ala)).abs() < 1e-5);

    // Neither intact: backbone charge is 0.0 for all windows.
    let none = SequenceTermini::NONE;
    let m_none = eval_terminal_biophysics_residues(&seq, TerminusKind::NTerm, 19, none);
    assert!(m_none.net_charge_ph74.abs() < 1e-5);
}

#[test]
fn test_terminal_gravy_total_len_parity_with_non_canonical_and_all_x_windows() {
    // Mixed canonical + non-canonical (`X`, `U`, `B`, `Z`, `J`, `O`): terminal GRAVY MUST divide
    // by total window length `w_len` (treating non-canonical residues as 0.0 hydropathy, matching
    // `AaComposition::gravy()`, `max_hydropathy_window_19`, and `ExPASy` `ProtParam`).
    let mixed = parse_seq("IIIIXXXXUUUUIIIIXXXXUUUU");
    let mixed_packed = pack_residues_5bit(&mixed);
    let comp_mixed = AaComposition::from_residues(&mixed);
    // 8 Ile (+4.5) and 16 non-canonical (0.0) over 24 total residues -> GRAVY is exactly +1.5.
    assert!((comp_mixed.gravy() - 1.5).abs() < 1e-6);
    for term in [TerminusKind::NTerm, TerminusKind::CTerm] {
        let m_res =
            eval_terminal_biophysics_residues(&mixed, term, 24, SequenceTermini::BOTH_INTACT);
        let m_pck = eval_terminal_biophysics_packed(
            &mixed_packed,
            mixed.len(),
            term,
            24,
            SequenceTermini::BOTH_INTACT,
        );
        assert!(
            (m_res.gravy - comp_mixed.gravy()).abs() < 1e-6,
            "mixed terminal GRAVY {m_res:?} != AaComposition::gravy {}",
            comp_mixed.gravy()
        );
        assert_eq!(m_pck.gravy.to_bits(), m_res.gravy.to_bits());
        assert_eq!(
            m_pck.net_charge_ph74.to_bits(),
            m_res.net_charge_ph74.to_bits()
        );
        assert!(
            (m_res.net_charge_ph74 - comp_mixed.net_charge_ph74()).abs() < 1e-5,
            "mixed terminal charge {m_res:?} != AaComposition::net_charge_ph74 {}",
            comp_mixed.net_charge_ph74()
        );
    }

    // All non-canonical (`X` / `U` / `B` / `Z` / `J` / `O`): canon_count == 0 -> gravy == 0.0 (never NaN).
    let all_noncanon = parse_seq("XXXXXXXXXXXXXXXXXXXXXXXX");
    let all_noncanon_packed = pack_residues_5bit(&all_noncanon);
    let m_res_x = eval_terminal_biophysics_residues(
        &all_noncanon,
        TerminusKind::NTerm,
        24,
        SequenceTermini::BOTH_INTACT,
    );
    let m_pck_x = eval_terminal_biophysics_packed(
        &all_noncanon_packed,
        all_noncanon.len(),
        TerminusKind::NTerm,
        24,
        SequenceTermini::BOTH_INTACT,
    );
    assert_eq!(m_res_x.gravy, 0.0);
    assert_eq!(m_pck_x.gravy, 0.0);
    assert!(m_res_x.gravy.is_finite());
}

#[test]
fn test_min_seq_len_for_coiled_coils_exact_tight_bounds() {
    use super::topology::{
        COILED_COIL_MIN_REPEAT_STEP, COILED_COIL_SHORT_WINDOW, PackedTopologyInput,
        count_coiled_coils_28, count_coiled_coils_28_packed, eval_construct_topology_packed,
        eval_construct_topology_residues, min_seq_len_for_coiled_coils,
    };
    use crate::biophysics::coiled_coil_hmm::COILED_COIL_MIN_SPAN_LEN;

    assert_eq!(COILED_COIL_MIN_SPAN_LEN, 14);
    assert_eq!(COILED_COIL_SHORT_WINDOW, 21);
    assert_eq!(COILED_COIL_MIN_REPEAT_STEP, 15);
    assert_eq!(min_seq_len_for_coiled_coils(0), 0);
    assert_eq!(min_seq_len_for_coiled_coils(1), 14);
    assert_eq!(min_seq_len_for_coiled_coils(2), 29);
    assert_eq!(min_seq_len_for_coiled_coils(3), 44);
    assert_eq!(min_seq_len_for_coiled_coils(255), 3824);

    // 14-aa ideal 2-heptad coiled coil (`L-Q-E-Q-L-Q-Q` x 2) achieves k = 1 at len = 14
    // and eval_construct_topology_* must match count_coiled_coils_28 across len = 14..=20
    let cc14 = parse_seq("LQEQLQQLQEQLQQ");
    assert_eq!(cc14.len(), 14);
    let cc14_packed = pack_residues_5bit(&cc14);
    assert_eq!(count_coiled_coils_28(&cc14), 1);
    assert_eq!(
        count_coiled_coils_28_packed(PackedTopologyInput::with_termini(
            &cc14_packed,
            cc14.len(),
            SequenceTermini::NONE,
        )),
        1
    );
    let topo14_res = eval_construct_topology_residues(PolypeptideSlice::full_length(&cc14));
    let topo14_pck =
        eval_construct_topology_packed(PackedTopologyInput::full_length(&cc14_packed, cc14.len()));
    assert_eq!(topo14_res.coiled_coils, 1);
    assert_eq!(topo14_res, topo14_pck);

    // 29-aa two 14-aa coiled coils separated by a 1-aa proline breaker (`14 + 1 + 14 = 29`)
    // witnesses exact tightness of min_seq_len_for_coiled_coils(2) = 29
    let cc29 = parse_seq("LEQLQKELERLQQEPLEQLQKELERLQQE");
    assert_eq!(cc29.len(), 29);
    let cc29_packed = pack_residues_5bit(&cc29);
    assert_eq!(count_coiled_coils_28(&cc29), 2);
    assert_eq!(
        count_coiled_coils_28_packed(PackedTopologyInput::with_termini(
            &cc29_packed,
            cc29.len(),
            SequenceTermini::NONE,
        )),
        2
    );

    // 21-aa ideal 3-heptad GCN4-like coiled coil (`L-E-E-L-K-E-K` x 3) achieves k = 1
    let cc21 = parse_seq("LEELKEKLEELKEKLEELKEK");
    assert_eq!(cc21.len(), 21);
    let cc21_packed = pack_residues_5bit(&cc21);
    assert_eq!(count_coiled_coils_28(&cc21), 1);
    assert_eq!(
        count_coiled_coils_28_packed(PackedTopologyInput::with_termini(
            &cc21_packed,
            cc21.len(),
            SequenceTermini::NONE,
        )),
        1
    );

    // 43-aa two 21-aa coiled coils separated by a 1-aa proline breaker (`21 + 1 + 21 = 43`) achieve k = 2
    let cc43 = parse_seq("LEELKEKLEELKEKLEELKEKPLEELKEKLEELKEKLEELKEK");
    assert_eq!(cc43.len(), 43);
    let cc43_packed = pack_residues_5bit(&cc43);
    assert_eq!(count_coiled_coils_28(&cc43), 2);
    assert_eq!(
        count_coiled_coils_28_packed(PackedTopologyInput::with_termini(
            &cc43_packed,
            cc43.len(),
            SequenceTermini::NONE,
        )),
        2
    );
}

#[test]
fn test_mw_bounds_hydropathy_profile_and_empty_soluble_crop() {
    assert_eq!(inferred_len_bounds_for_mw(f32::NAN, 1000.0), (1, 0));
    assert_eq!(inferred_len_bounds_for_mw(2000.0, 1000.0), (1, 0));
    assert_eq!(inferred_len_bounds_for_mw(-500.0, -100.0), (1, 0));
    let (_, inf_max) = inferred_len_bounds_for_mw(0.0, f32::INFINITY);
    assert_eq!(inf_max, u16::MAX);

    assert_eq!(max_hydropathy_window_19(&[]), 0.0);
    assert_eq!(hydropathy_window_19_at(&[], 0), 0.0);
    assert!(compute_hydropathy_window_19_profile(&[]).is_empty());

    let empty_crop: SolubleCoreCropDto = compute_soluble_core_crop(PolypeptideSlice::cropped(&[]));
    assert_eq!(empty_crop.recommended_span, None);
    assert!(!empty_crop.crop_applied);

    // Inverted anchor endpoints normalize cleanly and clamp within 1..=seq_len
    let inv_anchor = ProtectedCoreAnchor::metal_cluster(45, 20, 40);
    assert_eq!(inv_anchor.start_pos, 14);
    assert_eq!(inv_anchor.end_pos, 40);
    let seq40 = parse_seq("ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY");
    let anchored = compute_soluble_core_crop_with_anchors(
        PolypeptideSlice::full_length(&seq40),
        &[inv_anchor],
    );
    let spans: &[TopologySpanDto] = &anchored.topology_spans;
    assert!(spans.is_empty());
}

#[test]
fn test_soluble_crop_ignoring_refuted_tm_preserves_cterm_metal_anchor_and_trims_idr_tail() {
    // 60-aa N-core + 19-aa internal hydrophobic segment (61..79) + 45-aa C-core with C-terminal
    // metal anchor (105..118, expanded ±6 -> 99..124) + 30-aa extreme C-terminal poly-GS IDR tail (125..154)
    let raw = concat!(
        "MKVLVTGAGFIGSHVVRLLEAGYTVRGLVRNPEKAAELAKAGVELVVGDLRDPKSLAKAV",
        "AAIVVVAAIVVVAAIVVVA",
        "KDGVHLVHTASPVTDDPEEMRKLNVEGTKNVIDACAKSGLKCCVC",
        "GSGSGSGSGSGSGSGSGSGSGSGSGSGSGS"
    );
    let seq = parse_seq(raw);
    let seq_slice = PolypeptideSlice::full_length(&seq);
    let seq_len = u16::try_from(seq.len()).expect("fits u16");
    let cys_anchor = ProtectedCoreAnchor::metal_cluster(105, 118, seq_len);

    let with_tm = compute_soluble_core_crop_with_anchors(seq_slice, &[cys_anchor]);
    assert!(with_tm.has_any_transmembrane_span());
    assert!(
        with_tm.recommended_span.unwrap().end_1based() <= 60,
        "Unrefuted internal TM partitions before aa 61: {with_tm:?}"
    );

    let ignoring_tm = compute_soluble_core_crop_with_request(
        &SolubleCoreCropRequest::new(seq_slice)
            .with_anchors(&[cys_anchor])
            .ignoring_tm(),
    );
    assert!(
        !ignoring_tm.has_any_transmembrane_span(),
        "Refuted TM mode must suppress TransmembraneHelix spans"
    );
    let ign_span = ignoring_tm.recommended_span.unwrap();
    assert_eq!(ign_span.start_1based(), 1);
    let anchor_end = cys_anchor.end_pos;
    let rationale = &ignoring_tm.rationale;
    assert!(
        ign_span.end_1based() >= anchor_end
            && ign_span.end_1based() == seq_len
            && !ignoring_tm.crop_applied,
        "Refuted TM 1D crop must retain C-terminal metal anchor (..={anchor_end}) and abstain on 1D IDR tail without 3D coordinates (len={seq_len}): {ignoring_tm:?}"
    );
    assert!(
        !rationale
            .iter()
            .any(|r| r.contains("metal-coordination core")),
        "INV-P2-2-METAL-ANCHOR-TRUTHFULNESS: uncropped construct (!crop_applied) must NOT emit stale metal-anchor rationale: {rationale:?}"
    );
    assert!(
        !rationale
            .iter()
            .any(|r| r.to_ascii_lowercase().contains("transmembrane")),
        "Refuted TM crop rationale must not retain stale TM partition text: {rationale:?}"
    );
}

#[test]
fn test_eval_idr_component_profile_matches_soluble_crop_spans_and_scores() {
    let seq_str = "MGGGGGGGGGGGGGGGGGGGGGGGGGEEEPPPSSSQQQNNNDDDKKKRRRTTTSSSQQQMKKVLLIAAGVFLAAI";
    let res: Vec<Residue> = seq_str
        .bytes()
        .map(|b| Residue::from_ascii(b).expect("valid AA"))
        .collect();
    let slice = PolypeptideSlice::full_length(&res);
    let prof = super::eval_idr_component_profile(slice);
    assert_eq!(prof.seg20_score.len(), res.len());
    assert_eq!(prof.top_idp25_score.len(), res.len());
    assert!(prof.seg20_score.iter().all(|v| v.is_finite()));
    assert!(prof.top_idp25_score.iter().all(|v| v.is_finite()));
    assert!(
        !prof.seg20_spans.is_empty(),
        "Poly-Gly tract must trigger SEG-20 span"
    );
    assert!(
        !prof.top_idp25_spans.is_empty(),
        "Charged/proline-rich tract must trigger TOP-IDP25 span"
    );
    assert!(
        prof.seg20_score[5] > prof.seg20_score[res.len() - 5],
        "SEG-20 score must be higher inside poly-Gly low-complexity tract"
    );
}

#[test]
fn test_seg20_hydrophobic_parity_sp_excised_coiled_coil_and_redox_extinction_adt() {
    use super::{ExtinctionRedoxConvention, SignalPeptideOverride, count_coiled_coils_28_with_sp};

    // 1. Hydrophobic poly-Leu (L*25) and L_10 X_10 must return 0 across scalar, packed, topology, and spans
    for seq_str in ["LLLLLLLLLLLLLLLLLLLLLLLLL", "LLLLLLLLLLXXXXXXXXXX"] {
        let seq = parse_seq(seq_str);
        let packed = pack_residues_5bit(&seq);
        let slice = PolypeptideSlice::full_length(&seq);
        assert_eq!(longest_idr_seg20(slice), 0);
        assert_eq!(
            longest_idr_seg20_packed(PackedTopologyInput::full_length(&packed, seq.len())),
            0
        );
        assert_eq!(eval_construct_topology_residues(slice).longest_idr, 0);
        assert_eq!(
            eval_construct_topology_packed(PackedTopologyInput::full_length(&packed, seq.len()))
                .longest_idr,
            0
        );
        let prof = super::eval_idr_component_profile(slice);
        assert!(prof.seg20_spans.is_empty());
        assert!(prof.seg20_score.iter().all(|&s| s == 0.0));
    }

    // 2. SP-aware coiled-coil helpers match eval_construct_topology_* across packed/unpacked & overrides
    let sp_plus_cc = parse_seq("MRMSVGLSLLLPLSGRTFLLLLSVVMAQSLQEQLQQLQEQLQQLEELKEKLEELKEKLEELKEK");
    let packed_cc = pack_residues_5bit(&sp_plus_cc);
    for termini in [SequenceTermini::BOTH_INTACT, SequenceTermini::NONE] {
        let slice = PolypeptideSlice::with_termini(&sp_plus_cc, termini);
        let topo_res = eval_construct_topology_residues(slice);
        let packed_in = PackedTopologyInput::with_termini(&packed_cc, sp_plus_cc.len(), termini);
        let topo_pck = eval_construct_topology_packed(packed_in);
        assert_eq!(topo_res, topo_pck);
        assert_eq!(
            count_coiled_coils_28_with_sp(slice, SignalPeptideOverride::Predicted),
            topo_res.coiled_coils
        );
        assert_eq!(
            count_coiled_coils_28_packed(packed_in),
            topo_res.coiled_coils
        );
        assert_eq!(
            count_coiled_coils_28_packed(
                packed_in.with_sp_override(SignalPeptideOverride::Predicted),
            ),
            topo_res.coiled_coils
        );
        assert_eq!(
            count_coiled_coils_28_packed(PackedTopologyInput::with_sp_hint(
                &packed_cc,
                sp_plus_cc.len(),
                termini.has_intact_n_term(),
            )),
            topo_res.coiled_coils
        );
    }

    // 3. ExtinctionRedoxConvention niche ADT parity + legacy max_hydro_19 >= 1.6 TM heuristic retired
    assert_eq!(core::mem::size_of::<Option<ExtinctionRedoxConvention>>(), 1);
    let cys_rich = parse_seq("ACDEFGHIKLMNPQRSTVWYCCCC");
    let comp = AaComposition::from_residues(&cys_rich);
    assert_eq!(
        comp.extinction_coeff_280(ExtinctionRedoxConvention::OxidizedDisulfides),
        comp.extinction_coeff_280_oxidized()
    );
    assert_eq!(
        comp.extinction_coeff_280(ExtinctionRedoxConvention::ReducedThiols),
        comp.extinction_coeff_280_reduced()
    );
    assert_eq!(
        comp.abs_280_1g_per_l(ExtinctionRedoxConvention::OxidizedDisulfides)
            .to_bits(),
        comp.uv280_extinction().to_bits()
    );
    assert_eq!(
        comp.abs_280_1g_per_l(ExtinctionRedoxConvention::ReducedThiols)
            .to_bits(),
        comp.abs_280_1g_per_l_reduced().to_bits()
    );
    let dto_no_tm = comp.to_summary_dto_with_max_hydro_19(2.5);
    assert_eq!(
        dto_no_tm.tm_helices, 0,
        "to_summary_dto_with_max_hydro_19 must not fabricate tm_helices from legacy max_hydro_19 >= 1.6"
    );
}

#[test]
fn test_hessa_2007_reference_oracle_vectors_and_sbo_island_zero_truncation() {
    use super::hessa_segment_dg_kcal;

    // Exact ElofssonLab/dgpred calc_dG.pl reference vectors (within 0.01 kcal/mol):
    let cases: &[(&str, f32)] = &[
        ("LLLLLLLLLLLLLLLLLLL", -7.497),
        ("LLLLLLLLLLLLLLLLLLLLL", -8.963),
        ("LLLLLLLLLLLLLLLLLLLLLLL", -10.283),
        ("AAAAAAAAAAAAAAAAAAA", 1.465),
        ("WLLLLLLLLLLLLLLLLLW", -7.331),
        ("LLLLLLLLLWLLLLLLLLL", -6.611),
        ("YLLLLLLLLLLLLLLLLLY", -7.063),
        ("LLLLLLLLLYLLLLLLLLL", -6.171),
        ("LLLLLLLLLRLLLLLLLLL", -4.857),
        ("LLLLLLLLLDLLLLLLLLL", -4.673),
        ("WWYLLVVAAFIILLVVAAYWW", -4.844),
        ("LLEELLKKLLEELLKKLLE", 8.500),
        ("ITLIIFGVMAGVIGTILLISY", -1.366),
    ];
    for &(seq_str, expected_kcal) in cases {
        let res = parse_seq(seq_str);
        let got = hessa_segment_dg_kcal(&res).expect("valid 19..=23 window");
        assert!(
            (got - expected_kcal).abs() < 0.01,
            "Hessa dG mismatch on {seq_str}: got {got:.4}, expected {expected_kcal:.4}"
        );
    }

    // Interfacial W/Y stabilization vs center penalty (Hessa et al. 2007 Fig. 2)
    let w_flank = hessa_segment_dg_kcal(&parse_seq("WLLLLLLLLLLLLLLLLLW")).expect("dg");
    let w_mid = hessa_segment_dg_kcal(&parse_seq("LLLLLLLLLWLLLLLLLLL")).expect("dg");
    assert!(
        w_flank < w_mid,
        "Interfacial W must stabilize helix vs central W"
    );

    // Interfacial W/Y TM helix with low Kyte-Doolittle mean (< 1.60) still detected by Hessa
    // even after removing the obsolete RawSeqBiophys max_hydro_19 >= 1.60 gate!
    let wy_tm = parse_seq("DDDDDDDDDDWWYLLVVAAFIILLVVAAYWWDDDDDDDDDD");
    let raw_bio =
        crate::types::RawSeqBiophys::from_polypeptide(PolypeptideSlice::full_length(&wy_tm));
    assert_eq!(crate::types::unpack_topology_tm(raw_bio.topology_q), 1);
    assert_eq!(
        count_tm_helices_19(PolypeptideSlice::full_length(&wy_tm)),
        1
    );

    // Zero-truncation SBO island spill test: 180-aa contiguous multi-residue hydrophobic island (> 64 passing starts!)
    let hydro_180 = parse_seq(&"ILVAF".repeat(36));
    let slice_180 = PolypeptideSlice::full_length(&hydro_180);
    let tm_cnt = count_tm_helices_19(slice_180);
    let crop_180 = compute_soluble_core_crop(slice_180);
    let span_cnt = crop_180
        .topology_spans
        .iter()
        .filter(|s| s.kind == TopologySpanKind::TransmembraneHelix)
        .count();
    assert_eq!(usize::from(tm_cnt), span_cnt);
    assert!(
        tm_cnt >= 7,
        "180-aa hydrophobic island (>64 starts) must spill without truncation: got {tm_cnt}"
    );
}

#[test]
fn test_syn5_tm_per_window_and_core_entropy_floor_tag_invariance() {
    // SYN-5 (`INV-PR3-SYN5-TM-ENTROPY-FLOOR-3`): pure homopolymers and tag-fused homopolymers
    // must report 0 TM helices (tag-invariance via per-window & interior bilayer-core entropy >= 0.50 bits).
    let low_complexity_cases: &[(&str, String)] = &[
        ("PolyC_20", "C".repeat(20)),
        ("PolyC_80", "C".repeat(80)),
        ("PolyL_180", "L".repeat(180)),
        ("PolyX_30", "X".repeat(30)),
        ("His6_PolyC_20", format!("MGSSHHHHHH{}", "C".repeat(20))),
        (
            "His6_TEV_PolyC_20",
            format!("MGSSHHHHHHENLYFQG{}", "C".repeat(20)),
        ),
        (
            "His6_TEV_C80",
            format!("MGSSHHHHHHSSGLVPRGSENLYFQG{}", "C".repeat(80)),
        ),
    ];
    for (label, seq_str) in low_complexity_cases {
        let res = parse_seq(seq_str);
        let packed = pack_residues_5bit(&res);
        assert_eq!(
            count_tm_helices_19(PolypeptideSlice::full_length(&res)),
            0,
            "{label} must report 0 TM helices"
        );
        assert_eq!(
            count_tm_helices_19_packed(PackedTopologyInput::full_length(&packed, res.len())),
            0,
            "{label} packed must report 0 TM helices"
        );
        let crop = compute_soluble_core_crop(PolypeptideSlice::full_length(&res));
        assert!(
            !crop
                .topology_spans
                .iter()
                .any(|s| s.kind == TopologySpanKind::TransmembraneHelix),
            "{label} must emit 0 TransmembraneHelix topology spans"
        );
    }

    // Flank-extension monotonicity: a genuine multi-residue TM helix embedded inside long
    // low-complexity flanks preserves tm_helices == 1 identically.
    let genuine_tm = "ITLIIFGVMAGVIGTILLISY";
    let flanked_1000 = parse_seq(&format!("{}{genuine_tm}", "D".repeat(1000)));
    assert_eq!(
        count_tm_helices_19(PolypeptideSlice::full_length(&flanked_1000)),
        1,
        "D*1000 + genuine TM must preserve 1 TM helix"
    );
    let flanked_max = parse_seq(&format!("{}{genuine_tm}", "D".repeat(65_514)));
    assert_eq!(
        count_tm_helices_19(PolypeptideSlice::full_length(&flanked_max)),
        1,
        "D*65514 + genuine TM must preserve 1 TM helix"
    );
}

#[test]
fn test_sp_boundary_parity_conditional_mle_afdb_v6_and_seqres_header() {
    use super::{SignalPeptideOverride, resolve_signal_peptide_residues};
    use crate::types::{LicenseKind, ProvenancePreset, RawConformationEntry};

    // Packed vs unpacked SP parity across every boundary length 35..=64 (zero over-read on SP_UNPACK_WINDOW = 64)
    let sp_template = "MKKLLLLLLLLLLLLSSAQADDDDDKKKKKEEEEERRRRRQQQQQNNNNNTTTTTSSSSSAAAAAGGGGG";
    for len in 35..=64 {
        let res = parse_seq(&sp_template[..len]);
        let packed = pack_residues_5bit(&res);
        assert_eq!(
            signal_peptide_cleavage_pos(PolypeptideSlice::full_length(&res)),
            signal_peptide_cleavage_pos_packed(&packed, len),
            "SP packed/unpacked mismatch at boundary length {len}"
        );
    }

    // Conditional cleavage-site MLE & unlocalized fallback for Curated SP with cleavage_end == None
    let non_sp_like = parse_seq("MDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDD");
    let mle = resolve_signal_peptide_residues(
        PolypeptideSlice::full_length(&non_sp_like),
        SignalPeptideOverride::curated_flag(true),
    );
    assert!(mle.has_signal_peptide);
    assert_eq!(mle.provenance, SignalPeptideProvenance::Curated);
    assert!(
        (15..=48).contains(&usize::from(mle.cleavage_end)),
        "Conditional MLE must localize valid cleavage site: {mle:?}"
    );

    // All-proline sequence violates P1' != Pro & P2 != Pro everywhere -> stays unlocalized (cleavage_end == 0)
    let all_pro = parse_seq(&"P".repeat(40));
    let unloc = resolve_signal_peptide_residues(
        PolypeptideSlice::full_length(&all_pro),
        SignalPeptideOverride::curated_flag(true),
    );
    assert!(unloc.has_signal_peptide);
    assert_eq!(unloc.cleavage_end, 0);
    assert_eq!(unloc.provenance, SignalPeptideProvenance::Curated);

    // ProvenancePreset::AlphaFoldDbV6 & legacy afdb-v4 + RawConformationEntry seqres helpers
    assert_eq!(
        ProvenancePreset::parse_cli("afdb"),
        Some(ProvenancePreset::AlphaFoldDbV6)
    );
    assert_eq!(
        ProvenancePreset::parse_cli("afdb-v6"),
        Some(ProvenancePreset::AlphaFoldDbV6)
    );
    assert_eq!(
        ProvenancePreset::parse_cli("afdb-v4"),
        Some(ProvenancePreset::AlphaFoldDbV4)
    );
    assert_eq!(
        ProvenancePreset::from_raw(9),
        Some(ProvenancePreset::AlphaFoldDbV6)
    );
    assert_eq!(
        ProvenancePreset::from_raw(6),
        Some(ProvenancePreset::AlphaFoldDbV4)
    );

    let (lo, res_bytes) = RawConformationEntry::encode_frame_byte_len_license_and_seqres(
        1024,
        LicenseKind::Cc0PublicDomain,
        350,
        24,
    );
    let state0 = RawConformationEntry {
        seq_id: 0,
        parent_conf_id: u32::MAX,
        condition_dict_id: 0,
        source_kind: 0,
        mean_quality_q: 0,
        frame_shard_id: 0,
        frame_byte_len: lo,
        frame_offset: 0,
        reserved: res_bytes,
    };
    assert_eq!(state0.seqres_full_len(), 350);
    assert_eq!(state0.seqres_n_lead(), 24);
    let mut delta = state0;
    delta.parent_conf_id = 0;
    assert_eq!(delta.seqres_full_len(), 0);
    assert_eq!(delta.seqres_n_lead(), 0);
}

#[test]
fn test_coiled_coil_dual_window_norm_q8_precedence_parity() {
    // Concrete two-segment coiled-coil & packed/unpacked parity test (`INV-CC-TS-PARITY-4`,
    // `INV-MARCOIL-PAIR-BG-NORM`): two canonical heptad coiled-coil segments separated by a
    // Pro/Gly helix-breaking linker resolve identically to 2 segments in both unpacked and 5-bit
    // packed paths after BG×BG pair-factor normalization.
    let seq = parse_seq("MKQLEDKVEELLSKNYHLENEVARLKKLGGPPGGPPGGPPGGLEELEEKLEELEEKLEELEEKLEELEEK");
    let packed = pack_residues_5bit(&seq);
    assert_eq!(count_coiled_coils_28(&seq), 2);
    assert_eq!(
        count_coiled_coils_28_packed(PackedTopologyInput::with_termini(
            &packed,
            seq.len(),
            SequenceTermini::NONE,
        )),
        2
    );
}

/// Original unoptimized Hessa et al. (2007) reference formula using `f32::hypot` (`libm::hypotf`)
/// for bit-exact regression verification (`INV-RM125-2`, `INV-SCI-EXTERNAL-ORACLE-1`).
fn reference_hessa_window_dg_mcal_hypot(codes: &[u8], start: usize, len: usize) -> i32 {
    use super::topology_luts::{
        HESSA_C0, HESSA_COS_100, HESSA_DG_MCAL, HESSA_LEN_CORR_MCAL, HESSA_SIN_100,
    };
    let l_idx = len - HESSA_TM_MIN_LEN;
    let table = &HESSA_DG_MCAL[l_idx];
    let mut dg_sum = 0i32;
    let mut dg_sin = 0.0f32;
    let mut dg_cos = 0.0f32;
    for (k, &code) in codes[start..start + len].iter().enumerate() {
        let m = table[k][usize::from(code & 0x1F)];
        dg_sum += i32::from(m);
        let mf = f32::from(m);
        dg_sin += mf * HESSA_SIN_100[k];
        dg_cos += mf * HESSA_COS_100[k];
    }
    #[expect(
        clippy::cast_possible_truncation,
        reason = "reference test oracle matches bounded Hessa moment in i32"
    )]
    let mu_mcal = (HESSA_C0 * dg_sin.hypot(dg_cos)).round() as i32;
    dg_sum + mu_mcal + HESSA_LEN_CORR_MCAL[l_idx]
}

fn reference_slice_meets_entropy_floor(sub: &[u8]) -> bool {
    let mut counts = [0u32; 20];
    let mut canon = 0u32;
    for &c in sub {
        let idx = usize::from(c & 0x1F);
        if idx < 20 {
            counts[idx] += 1;
            canon += 1;
        }
    }
    if canon <= 1 {
        return false;
    }
    let n = canon as f32;
    let mut h = 0.0_f32;
    for &cnt in &counts {
        if cnt > 0 {
            let p = (cnt as f32) / n;
            h -= p * p.log2();
        }
    }
    h >= crate::biophysics::SEG_APPLICABILITY_MIN_ENTROPY_BITS
}

fn reference_window_meets_entropy_floor(codes: &[u8], start: usize, len: usize) -> bool {
    let win = &codes[start..start + len];
    reference_slice_meets_entropy_floor(win)
        && reference_slice_meets_entropy_floor(&win[5..len - 5])
}

/// Independent naive 2-pass Hessa reference span detector for single-pass parity testing.
fn reference_hessa_tm_spans_2pass(codes: &[u8]) -> Vec<(usize, usize, i32)> {
    let m = codes.len().min(usize::from(u16::MAX));
    if m < HESSA_TM_MIN_LEN {
        return Vec::new();
    }
    let mut has_primary = false;
    'prim: for s in 0..=(m - HESSA_TM_MIN_LEN) {
        let max_l = HESSA_TM_MAX_LEN.min(m - s);
        for l in HESSA_TM_MIN_LEN..=max_l {
            if reference_hessa_window_dg_mcal_hypot(codes, s, l) <= HESSA_TM_INIT_THRESHOLD_MCAL
                && reference_window_meets_entropy_floor(codes, s, l)
            {
                has_primary = true;
                break 'prim;
            }
        }
    }
    if !has_primary {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut island: Vec<(usize, usize, i32)> = Vec::new();
    let mut island_max_end = 0usize;
    let flush = |isl: &[(usize, usize, i32)], dst: &mut Vec<(usize, usize, i32)>| {
        if isl.is_empty() {
            return;
        }
        let mut active = vec![true; isl.len()];
        let mut picked = Vec::new();
        loop {
            let mut best: Option<(usize, (i32, usize, usize))> = None;
            for (idx, &(s, l, dg)) in isl.iter().enumerate() {
                if !active[idx] {
                    continue;
                }
                let key = (dg, s, l);
                if best.is_none_or(|(_, bk)| key < bk) {
                    best = Some((idx, key));
                }
            }
            let Some((idx, _)) = best else {
                break;
            };
            let (ps, pl, pdg) = isl[idx];
            let pe = ps + pl - 1;
            picked.push((ps, pl, pdg));
            for (k, &(cs, cl, _)) in isl.iter().enumerate() {
                if active[k] && cs <= pe && (cs + cl - 1) >= ps {
                    active[k] = false;
                }
            }
        }
        picked.sort_unstable_by_key(|&(s, _, _)| s);
        dst.extend(picked);
    };
    for s in 0..=(m - HESSA_TM_MIN_LEN) {
        let max_l = HESSA_TM_MAX_LEN.min(m - s);
        let mut best_dg = HESSA_TM_COOP_THRESHOLD_MCAL + 1;
        let mut best_l = 0usize;
        for l in HESSA_TM_MIN_LEN..=max_l {
            let dg = reference_hessa_window_dg_mcal_hypot(codes, s, l);
            if dg <= HESSA_TM_COOP_THRESHOLD_MCAL
                && dg < best_dg
                && reference_window_meets_entropy_floor(codes, s, l)
            {
                best_dg = dg;
                best_l = l;
            }
        }
        if best_l == 0 {
            continue;
        }
        if !island.is_empty() && s > island_max_end + 1 {
            flush(&island, &mut out);
            island.clear();
        }
        let end = s + best_l - 1;
        if island.is_empty() || end > island_max_end {
            island_max_end = end;
        }
        island.push((s, best_l, best_dg));
    }
    flush(&island, &mut out);
    out
}

fn xorshift64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

fn random_biased_codes(rng: &mut u64, len: usize, hydro_pct: u64) -> Vec<u8> {
    const HYDRO: [u8; 8] = [0, 1, 4, 7, 9, 10, 17, 18]; // A, C, F, I, L, M, V, W
    (0..len)
        .map(|_| {
            let r = xorshift64(rng);
            if (r % 100) < hydro_pct {
                let idx = usize::try_from((r >> 8) & 7).expect("0..8 fits in usize");
                HYDRO[idx]
            } else {
                u8::try_from((r >> 8) & 31).expect("0..32 fits in u8")
            }
        })
        .collect()
}

#[test]
fn test_rm125_hessa_sqrt_and_integer_pregate_bit_exact_with_hypot() {
    use super::topology::{hessa_window_dg_mcal, hessa_window_dg_mcal_le};

    let mut rng = 0x51A7_9E37_79B9_7F4A_u64;
    let mut near_neg500 = 0usize;
    let mut near_zero = 0usize;
    let mut near_pos1000 = 0usize;
    let mut near_pos2000 = 0usize;

    // 10,000 sequences x 5 lengths (19..=23) = 50,000 windows across full 5-bit alphabet + hydrophobic mixtures
    for i in 0..10_000usize {
        let hydro_pct = match i % 5 {
            0 => 0,
            1 => 45,
            2 => 65,
            3 => 80,
            _ => 92,
        };
        let codes = random_biased_codes(&mut rng, HESSA_TM_MAX_LEN, hydro_pct);
        for len in HESSA_TM_MIN_LEN..=HESSA_TM_MAX_LEN {
            let expected = reference_hessa_window_dg_mcal_hypot(&codes, 0, len);
            let actual = hessa_window_dg_mcal(&codes, 0, len);
            assert_eq!(
                actual, expected,
                "hessa_window_dg_mcal diverged from hypot reference at i={i}, len={len}"
            );
            if (-600..=-400).contains(&expected) {
                near_neg500 += 1;
            }
            if (-100..=100).contains(&expected) {
                near_zero += 1;
            }
            if (900..=1100).contains(&expected) {
                near_pos1000 += 1;
            }
            if (1900..=2100).contains(&expected) {
                near_pos2000 += 1;
            }
            for thr in [-500, 0, 1000, 2000, expected - 1, expected, expected + 1] {
                let got = hessa_window_dg_mcal_le(&codes, 0, len, thr);
                let want = (expected <= thr).then_some(expected);
                assert_eq!(
                    got, want,
                    "hessa_window_dg_mcal_le mismatch at i={i}, len={len}, thr={thr}, expected={expected}"
                );
            }
        }
    }
    assert!(
        near_neg500 > 20 && near_zero > 20 && near_pos1000 > 20 && near_pos2000 > 20,
        "Expected boundary coverage near -500/0/+1000/+2000 mcal: ({near_neg500}, {near_zero}, {near_pos1000}, {near_pos2000})"
    );
}

#[test]
fn test_rm125_single_pass_hessa_spans_match_2pass_reference() {
    use super::topology::{visit_hessa_tm_spans_codes, visit_hessa_tm_spans_residues};

    // Cooperative helix (+0..+2000 mcal) and primary TM helix (both with H >= 0.50 bits in full window & core)
    let coop = "AAAVAAATAAAVAAATAAA";
    let primary = "ILVAFILVAFILVAFILVAFI";
    let linker = "DDDDDDDDDD";

    // Build edge-case suite:
    // 1. Cooperative-only (no primary -> 0 spans)
    // 2. Cooperative before primary (both emitted in ascending order)
    // 3. >16 cooperative islands before a late primary (exercises PendingTmSpans SBO spill)
    // 4. 180-aa contiguous hydrophobic island (exercises HessaIslandBuf SBO spill)
    // 5. Boundary lengths around 18..=1025
    let mut many_coop_before_primary = String::new();
    for _ in 0..20 {
        many_coop_before_primary.push_str(linker);
        many_coop_before_primary.push_str(coop);
    }
    many_coop_before_primary.push_str(linker);
    many_coop_before_primary.push_str(primary);

    let mut fixtures: Vec<Vec<Residue>> = vec![
        parse_seq(&format!("{linker}{coop}{linker}{coop}{linker}")),
        parse_seq(&format!("{linker}{coop}{linker}{primary}{linker}{coop}")),
        parse_seq(&many_coop_before_primary),
        parse_seq(&"ILVAF".repeat(36)),
        parse_seq(&format!("{}{}", "D".repeat(1005), primary)),
    ];
    let boundary_template = parse_seq(&format!("{primary}{linker}{coop}{linker}{primary}"));
    for len in [0usize, 1, 18, 19, 20, 23, 24, 31, 32, 33, 64] {
        fixtures.push(boundary_template[..len.min(boundary_template.len())].to_vec());
    }

    let mut rng = 0xCAFE_BABE_1234_5678_u64;
    for i in 0..200usize {
        let len = 19 + usize::try_from(xorshift64(&mut rng) % 240).expect("0..240 fits in usize");
        let hydro_pct = 55 + ((i as u64 * 7) % 40);
        let seq: Vec<Residue> = random_biased_codes(&mut rng, len, hydro_pct)
            .into_iter()
            .map(|c| Residue::ALL[(c as usize) % Residue::COUNT])
            .collect();
        fixtures.push(seq);
    }

    let mut saw_spill_case = false;
    for (idx, seq) in fixtures.iter().enumerate() {
        let codes: Vec<u8> = seq.iter().map(|r| r.as_u8() & 0x1F).collect();
        let expected = reference_hessa_tm_spans_2pass(&codes);
        let mut from_codes = Vec::new();
        visit_hessa_tm_spans_codes(&codes, |sp| {
            from_codes.push((sp.start_0based, sp.len, sp.dg_mcal));
        });
        let mut from_residues = Vec::new();
        visit_hessa_tm_spans_residues(seq, |sp| {
            from_residues.push((sp.start_0based, sp.len, sp.dg_mcal));
        });
        assert_eq!(
            from_codes,
            expected,
            "single-pass codes mismatch at fixture {idx} (len={})",
            seq.len()
        );
        assert_eq!(
            from_residues,
            expected,
            "single-pass residues mismatch at fixture {idx} (len={})",
            seq.len()
        );
        if idx == 2 {
            assert!(
                expected.len() >= 21,
                "Expected >16 pre-primary cooperative spans + primary span: got {}",
                expected.len()
            );
            saw_spill_case = true;
        }
    }
    assert!(saw_spill_case);
}

#[test]
fn test_rm125_fused_composition_hessa_pregate_zero_false_negatives() {
    use super::topology::HessaTmGate;
    use crate::biophysics::isoelectric::scan_composition_hydro_and_tm_gate;
    use crate::types::{RawSeqBiophys, unpack_topology_tm};

    let mut rng = 0xDEAD_BEEF_9E37_79B9_u64;
    let mut total_pruned = 0usize;
    let mut total_random_globular = 0usize;

    // Explicit edge cases: len=0, 18, 19-aa TM, 19-aa polar, interfacial W/Y low-KD TM, SP+TM,
    // proline/charged-borderline helices, non-canonical U/X/B/Z/J/O mixed, and len=65_535 fallback.
    let explicit: Vec<Vec<Residue>> = vec![
        Vec::new(),
        parse_seq("LLLLLLLLLLLLLLLLLL"),
        parse_seq("LLLLLLLLLLLLLLLLLLL"),
        parse_seq("DDDDDDDDDDDDDDDDDDD"),
        parse_seq("DDDDDDDDDDWWYLLVVAAFIILLVVAAYWWDDDDDDDDDD"),
        parse_seq("MKKLLLLLLLLLLLLSSAQADDDDDDDDDDIIILLLVVVFFFAAALLLVVVIIIDDDDD"),
        parse_seq("DDDDLLLPIIIVVVFFFLLLIIIVVVDDDD"),
        parse_seq("XUOBZLLLLLLLLLLLLLLLLLLLXUOBZ"),
    ];
    for seq in &explicit {
        let scan = scan_composition_hydro_and_tm_gate(seq);
        let slice_full = PolypeptideSlice::full_length(seq);
        let slice_crop = PolypeptideSlice::cropped(seq);
        let tm_full = count_tm_helices_19(slice_full);
        let tm_crop = count_tm_helices_19(slice_crop);
        if tm_full > 0 || tm_crop > 0 {
            assert_eq!(
                scan.tm_gate,
                HessaTmGate::MayHaveTm,
                "Pre-gate false negative on explicit len={}",
                seq.len()
            );
        }
        let raw = RawSeqBiophys::from_polypeptide(slice_full);
        assert_eq!(unpack_topology_tm(raw.topology_q), tm_full.min(15));
    }

    // 65,535-aa (>= u16::MAX) fallback must conservatively return MayHaveTm
    let mut long_65535 = vec![Residue::D; usize::from(u16::MAX)];
    long_65535[65_500..65_521].copy_from_slice(&parse_seq("ILVAFILVAFILVAFILVAFI"));
    let long_scan = scan_composition_hydro_and_tm_gate(&long_65535);
    assert_eq!(long_scan.tm_gate, HessaTmGate::MayHaveTm);
    assert_eq!(
        unpack_topology_tm(
            RawSeqBiophys::from_polypeptide(PolypeptideSlice::cropped(&long_65535)).topology_q
        ),
        1
    );

    // 5,000 pseudorandom sequences across cytosolic, borderline, hydrophobic, and non-canonical mixes
    for i in 0..5_000usize {
        let len = 19 + usize::try_from(xorshift64(&mut rng) % 220).expect("0..220 fits in usize");
        let hydro_pct = match i % 5 {
            0 => 0,  // uniform random cytosolic
            1 => 25, // mildly hydrophobic globular
            2 => 50, // borderline
            3 => 70, // membrane-rich
            _ => 85, // strongly hydrophobic TM
        };
        let seq: Vec<Residue> = random_biased_codes(&mut rng, len, hydro_pct)
            .into_iter()
            .map(|c| Residue::ALL[(c as usize) % Residue::COUNT])
            .collect();
        let scan = scan_composition_hydro_and_tm_gate(&seq);
        let slice_full = PolypeptideSlice::full_length(&seq);
        let slice_crop = PolypeptideSlice::cropped(&seq);
        let tm_full = count_tm_helices_19(slice_full);
        let tm_crop = count_tm_helices_19(slice_crop);
        if tm_full > 0 || tm_crop > 0 {
            assert_eq!(
                scan.tm_gate,
                HessaTmGate::MayHaveTm,
                "Fused Hessa pre-gate false negative at i={i}, len={len}, tm_full={tm_full}, tm_crop={tm_crop}"
            );
        }
        if i % 5 == 0 {
            total_random_globular += 1;
            if scan.tm_gate == HessaTmGate::ProvenAbsent {
                total_pruned += 1;
            }
        }
        let raw_full = RawSeqBiophys::from_polypeptide(slice_full);
        let topo_ungated = eval_construct_topology_residues(slice_full);
        assert_eq!(raw_full.topology_q, topo_ungated.pack_topology_q());
        assert_eq!(raw_full.longest_idr, topo_ungated.pack_longest_idr_q());
    }
    assert!(
        total_pruned * 2 >= total_random_globular,
        "Expected fused pre-gate to prune >= 50% of uniform cytosolic sequences: pruned {total_pruned}/{total_random_globular}"
    );
}

#[test]
fn seg20_window_driver_and_biophys_saturation_sentinels_hold() {
    use super::topology::for_each_seg20_window;
    use crate::biophysics::{
        BIOPHYS_A280_SENTINEL_U8, BIOPHYS_COUNT_SENTINEL_U8, BIOPHYS_MW_SENTINEL_U16,
        RawSeqBiophys, mw_deca_exact,
    };

    // Short (<20) and empty slices emit zero windows without underflow.
    let mut visited = 0usize;
    for_each_seg20_window::<true, _>(&[], 0, |_| visited += 1);
    for_each_seg20_window::<false, _>(&[Residue::Q; 19], 0, |_| visited += 1);
    assert_eq!(visited, 0);

    // Tracked vs lazy KD predicates agree identically across polar low-complexity, hydrophobic
    // poly-Leu, and poly-X windows.
    let mut seq = vec![Residue::Q; 22];
    seq.extend_from_slice(&[Residue::L; 22]);
    seq.extend_from_slice(&[Residue::X; 22]);
    let mut tracked_flags = Vec::new();
    let mut lazy_flags = Vec::new();
    for_each_seg20_window::<true, _>(&seq, 0, |w| {
        tracked_flags.push(w.is_non_hydrophobic_low_complexity(true));
    });
    for_each_seg20_window::<false, _>(&seq, 0, |w| {
        lazy_flags.push(w.is_non_hydrophobic_low_complexity(false));
    });
    assert_eq!(tracked_flags, lazy_flags);
    assert!(tracked_flags[0], "poly-Q window must trigger SEG20");
    assert!(!tracked_flags[22], "poly-L hydrophobic window must abstain");
    assert!(
        !tracked_flags[44],
        "poly-X window (n_canon=0 < 10) must abstain"
    );

    // RawSeqBiophys saturation sentinel const accessors & mw_deca_exact.
    let exact = RawSeqBiophys {
        cys: 12,
        pro: 40,
        trp_tyr: 18,
        a280_q: 95,
        charge_q: -12,
        ..RawSeqBiophys::default()
    };
    assert_eq!(exact.cys_exact(), Some(12));
    assert_eq!(exact.pro_exact(), Some(40));
    assert_eq!(exact.trp_tyr_exact(), Some(18));
    assert_eq!(exact.a280_q_exact(), Some(95));
    assert!(!exact.has_any_overflow_sentinel());

    let saturated = RawSeqBiophys {
        cys: BIOPHYS_COUNT_SENTINEL_U8,
        pro: BIOPHYS_COUNT_SENTINEL_U8,
        trp_tyr: BIOPHYS_COUNT_SENTINEL_U8,
        a280_q: BIOPHYS_A280_SENTINEL_U8,
        charge_q: -127,
        ..RawSeqBiophys::default()
    };
    assert_eq!(saturated.cys_exact(), None);
    assert_eq!(saturated.pro_exact(), None);
    assert_eq!(saturated.trp_tyr_exact(), None);
    assert_eq!(saturated.a280_q_exact(), None);
    assert!(saturated.is_charge_saturated());
    assert!(saturated.has_any_overflow_sentinel());
    assert_eq!(mw_deca_exact(65_534), Some(65_534));
    assert_eq!(mw_deca_exact(BIOPHYS_MW_SENTINEL_U16), None);
}
