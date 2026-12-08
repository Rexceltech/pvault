use super::*;

#[test]
fn group_indices_by_exact_residues_preserves_first_seen_order_and_splits_met1_deltas() {
    let seqs = [
        vec![Residue::M, Residue::A, Residue::C],
        vec![Residue::A, Residue::C],
        vec![Residue::M, Residue::A, Residue::C],
        vec![Residue::A, Residue::C],
    ];
    let groups = group_indices_by_exact_residues(&[0, 1, 2, 3], |idx| seqs[idx].as_slice());
    assert_eq!(groups, vec![(0, vec![0, 2]), (1, vec![1, 3])]);
}

#[test]
fn best_monotone_block_chain_single_pass_truncates_above_cap_deterministically() {
    let seq = vec![Residue::A; 4000];
    let mut blocks: Vec<GiantAlignBlock> = (0..(MAX_GIANT_CHAIN_BLOCKS + 10))
        .map(|i| {
            let s = i * 20;
            GiantAlignBlock {
                a_start: s,
                a_end: s + 15,
                b_start: s,
                b_end: s + 15,
                matches: if i < 10 { 10 } else { 15 },
            }
        })
        .collect();
    let (m, aln) = best_monotone_block_chain(&seq, &seq, &mut blocks);
    assert_eq!(blocks.len(), MAX_GIANT_CHAIN_BLOCKS);
    assert_eq!(m, MAX_GIANT_CHAIN_BLOCKS * 15);
    assert_eq!(aln, MAX_GIANT_CHAIN_BLOCKS * 15);
}

fn reference_non_x_lcs(seq_a: &[Residue], seq_b: &[Residue]) -> usize {
    let mut dp = vec![0usize; seq_b.len() + 1];
    for &ra in seq_a {
        let mut prev = 0usize;
        for (j, &rb) in seq_b.iter().enumerate() {
            let cur = dp[j + 1];
            if ra != Residue::X && ra == rb {
                dp[j + 1] = prev + 1;
            } else if dp[j] > cur {
                dp[j + 1] = dp[j];
            }
            prev = cur;
        }
    }
    dp[seq_b.len()]
}

fn brute_force_align_pass1_predicate(
    seq_a: &[Residue],
    seq_b: &[Residue],
    scratch: &mut AlignerScratch,
) -> bool {
    if !passes_reciprocal_length_floor(seq_a.len(), seq_b.len()) {
        return false;
    }
    let (canon_a, canon_b) = if (seq_a.len(), seq_a) <= (seq_b.len(), seq_b) {
        (seq_a, seq_b)
    } else {
        (seq_b, seq_a)
    };
    let min_len = canon_a.len();
    if passes_fast_ungapped_shift_identity(canon_a, canon_b) {
        return true;
    }
    let Some(stats) = align_pass1_stats(canon_a, canon_b, scratch) else {
        return false;
    };
    let aligned_cols = usize::from(stats.aligned_cols);
    let pct_id_aligned = (usize::from(stats.matches) * 100)
        .checked_div(aligned_cols)
        .map_or(0, |v| u8::try_from(v.min(100)).unwrap_or(100));
    pct_id_aligned >= 90 && aligned_cols.saturating_mul(100) >= min_len.saturating_mul(75)
}

fn residues_from_str(s: &str) -> Vec<Residue> {
    s.bytes().filter_map(Residue::from_ascii).collect()
}

#[test]
fn lcs_non_x_at_least_matches_textbook_dp_across_word_boundaries_and_x_residues() {
    let alphabet: [Residue; 26] = [
        Residue::A,
        Residue::C,
        Residue::D,
        Residue::E,
        Residue::F,
        Residue::G,
        Residue::H,
        Residue::I,
        Residue::K,
        Residue::L,
        Residue::M,
        Residue::N,
        Residue::P,
        Residue::Q,
        Residue::R,
        Residue::S,
        Residue::T,
        Residue::V,
        Residue::W,
        Residue::Y,
        Residue::B,
        Residue::Z,
        Residue::J,
        Residue::U,
        Residue::O,
        Residue::X,
    ];
    let mut seed = 0x517c_c1b7_2722_0a95u64;
    let mut next_u64 = || {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        seed
    };
    for &len in &[0usize, 1, 2, 63, 64, 65, 127, 128, 129, 255, 256, 257, 513] {
        let seq_a: Vec<Residue> = (0..len)
            .map(|_| alphabet[usize::try_from(next_u64() % 26).unwrap_or(0)])
            .collect();
        let seq_b: Vec<Residue> = (0..len)
            .map(|_| alphabet[usize::try_from(next_u64() % 26).unwrap_or(0)])
            .collect();
        let exact = reference_non_x_lcs(&seq_a, &seq_b);
        assert!(
            lcs_non_x_at_least(&seq_a, &seq_b, exact),
            "len={len}: must return true at exact threshold {exact}"
        );
        assert!(
            !lcs_non_x_at_least(&seq_a, &seq_b, exact + 1),
            "len={len}: must return false at exact + 1 = {}",
            exact + 1
        );
        if exact > 0 {
            assert!(lcs_non_x_at_least(&seq_a, &seq_b, exact - 1));
        }
    }
    // All-X sequences must have non-X LCS == 0.
    let all_x = vec![Residue::X; 130];
    assert!(lcs_non_x_at_least(&all_x, &all_x, 0));
    assert!(!lcs_non_x_at_least(&all_x, &all_x, 1));
    // Ambiguous non-X residues (U/O/B/Z/J) must count as exact matches identically to DP.
    let ambig = vec![Residue::U, Residue::O, Residue::B, Residue::Z, Residue::J];
    assert!(lcs_non_x_at_least(&ambig, &ambig, 5));
    assert!(!lcs_non_x_at_least(&ambig, &ambig, 6));
}

#[test]
fn sequences_share_homologous_entity_adversarial_parity_with_align_pass1_stats() {
    let mut scratch_fast = AlignerScratch::default();
    let mut scratch_ref = AlignerScratch::default();
    let fab_light = residues_from_str(
        "DIQMTQSPSSLSASVGDRVTITCRASQDVNTAVAWYQQKPGKAPKLLIYSASFLYSGVPSRFSGSRSGTDFTLTISSLQPEDFATYYCQQHYTTPPTFGQGTKVEIKRTVAAPSVFIFPPSDEQLKSGTASVVCLLNNFYPREAKVQWKVDNALQSGNSQESVTEQDSKDSTYSLSSTLTLSKADYEKHKVYACEVTHQGLSSPVTKSFNRGEC",
    );
    let fab_heavy = residues_from_str(
        "EVQLVESGGGLVQPGGSLRLSCAASGFNIKDTYIHWVRQAPGKGLEWVARIYPTNGYTRYADSVKGRFTISADTSKNTAYLQMNSLRAEDTAVYYCSRWGGDGFYAMDYWGQGTLVTVSSASTKGPSVFPLAPSSKSTSGGTAALGCLVKDYFPEPVTVSWNSGALTSGVHTFPAVLQSSGLYSLSSVVTVPSSSLGTQTYICNVNHKPSNTKVDKKVEPKSC",
    );
    assert!(!sequences_share_homologous_entity(
        &fab_light,
        &fab_heavy,
        &mut scratch_fast
    ));
    assert!(!brute_force_align_pass1_predicate(
        &fab_light,
        &fab_heavy,
        &mut scratch_ref
    ));

    // Homologous pair with 2 internal deletions + 1 insertion + 6 substitutions (>90% ID).
    let mut mut_heavy = fab_heavy.clone();
    for pos in [12usize, 45, 88, 120, 155, 190] {
        mut_heavy[pos] = if mut_heavy[pos] == Residue::A {
            Residue::G
        } else {
            Residue::A
        };
    }
    mut_heavy.drain(60..64);
    mut_heavy.splice(140..140, [Residue::S, Residue::G, Residue::S]);
    // Add N/C-terminal truncations beyond fast ungapped shift window (>15 aa).
    let truncated_heavy = mut_heavy[20..mut_heavy.len() - 18].to_vec();
    let expected =
        brute_force_align_pass1_predicate(&fab_heavy, &truncated_heavy, &mut scratch_ref);
    let actual = sequences_share_homologous_entity(&fab_heavy, &truncated_heavy, &mut scratch_fast);
    assert_eq!(actual, expected);
    assert!(
        actual,
        "90%+ multi-indel truncated homolog must be accepted"
    );

    // Tandem repeat and selenocysteine/ambiguous pairs.
    let repeat_a = residues_from_str(&"ACDEFGHIKL".repeat(12));
    let mut repeat_b = repeat_a[18..repeat_a.len() - 6].to_vec();
    repeat_b.insert(40, Residue::W);
    assert_eq!(
        sequences_share_homologous_entity(&repeat_a, &repeat_b, &mut scratch_fast),
        brute_force_align_pass1_predicate(&repeat_a, &repeat_b, &mut scratch_ref)
    );

    // Long pair in (MAX_I16_SCORE_ONLY_DP_LEN..=MAX_SIBLING_DP_LEN] exercising the 1D
    // `align_pass1_stats` fallback + multi-word (17..=32 words) LCS rejection path.
    let long_a: Vec<Residue> = fab_heavy.iter().copied().cycle().take(1_100).collect();
    let mut long_b = long_a[20..long_a.len() - 10].to_vec();
    long_b.drain(400..405);
    assert_eq!(
        sequences_share_homologous_entity(&long_a, &long_b, &mut scratch_fast),
        brute_force_align_pass1_predicate(&long_a, &long_b, &mut scratch_ref)
    );
    let long_unrelated: Vec<Residue> = fab_light.iter().copied().cycle().take(1_100).collect();
    assert_eq!(
        sequences_share_homologous_entity(&long_a, &long_unrelated, &mut scratch_fast),
        brute_force_align_pass1_predicate(&long_a, &long_unrelated, &mut scratch_ref)
    );
}

#[test]
fn contact_graph_compact_ca_cache_handles_nan_and_matches_backbone_contacts() {
    let make_chain = |offset_x: f32, with_nan: bool| -> Vec<BackboneResidueAtoms> {
        let mut out: Vec<BackboneResidueAtoms> = (0..12)
            .map(|i| {
                let y = (i as f32) * 3.8;
                BackboneResidueAtoms {
                    n: [offset_x, y, 0.0],
                    ca: [offset_x, y, 0.0],
                    c: [offset_x, y, 0.0],
                    o: [offset_x, y, 0.0],
                    cb: [offset_x, y, 0.0],
                }
            })
            .collect();
        if with_nan {
            out.push(BackboneResidueAtoms {
                n: [f32::NAN; 3],
                ca: [f32::NAN; 3],
                c: [f32::NAN; 3],
                o: [f32::NAN; 3],
                cb: [f32::NAN; 3],
            });
        }
        out
    };
    let a_atoms = make_chain(0.0, true);
    let b_atoms = make_chain(5.0, false);
    let c_atoms = make_chain(50.0, false);
    let ca_a = CachedChainCa::from_backbone(&a_atoms).expect("finite ca");
    let ca_b = CachedChainCa::from_backbone(&b_atoms).expect("finite ca");
    let ca_c = CachedChainCa::from_backbone(&c_atoms).expect("finite ca");
    let mut scratch = Vec::new();
    assert_eq!(
        has_min_interchain_ca_contacts_cached(
            &ca_a,
            &ca_b,
            QUATERNARY_CA_CONTACT_DIST_A,
            MIN_QUATERNARY_CA_CONTACTS,
            &mut scratch,
        ),
        has_min_interchain_ca_contacts(
            &a_atoms,
            &b_atoms,
            QUATERNARY_CA_CONTACT_DIST_A,
            MIN_QUATERNARY_CA_CONTACTS,
        )
    );
    assert!(has_min_interchain_ca_contacts_cached(
        &ca_a,
        &ca_b,
        QUATERNARY_CA_CONTACT_DIST_A,
        MIN_QUATERNARY_CA_CONTACTS,
        &mut scratch,
    ));
    assert!(!has_min_interchain_ca_contacts_cached(
        &ca_a,
        &ca_c,
        QUATERNARY_CA_CONTACT_DIST_A,
        MIN_QUATERNARY_CA_CONTACTS,
        &mut scratch,
    ));
    assert!(!has_min_interchain_ca_contacts_cached(
        &ca_a,
        &ca_b,
        f32::NAN,
        1,
        &mut scratch,
    ));
    assert!(has_min_interchain_ca_contacts_cached(
        &ca_a,
        &ca_c,
        QUATERNARY_CA_CONTACT_DIST_A,
        0,
        &mut scratch,
    ));
    // DisjointSet merges transitive chains identically to BFS.
    let mut uf = DisjointSet::new(4);
    uf.union(0, 1);
    uf.union(1, 2);
    assert_eq!(uf.find(0), uf.find(2));
    assert_ne!(uf.find(0), uf.find(3));
}

#[test]
fn wave7_distinct_residue_quaternary_interface_floor_rejects_terminal_kiss() {
    let mk_chain = |contact_count: usize, y_off: f32, tail_sign: f32| -> CachedChainCa {
        let mut atoms = Vec::with_capacity(40);
        for i in 0..40 {
            let ca = if i < contact_count {
                // Cluster `contact_count` residues tightly within 2.5 A so every pair is <= 8 A.
                [(i as f32) * 0.5, y_off, 0.0]
            } else {
                // Place remaining residues far apart along opposite axes so tails cannot contact.
                [tail_sign * (100.0 + (i as f32) * 3.8), y_off, 0.0]
            };
            atoms.push(BackboneResidueAtoms {
                n: ca,
                ca,
                c: ca,
                o: ca,
                cb: ca,
            });
        }
        CachedChainCa::from_backbone(&atoms).expect("finite")
    };
    let mut scratch = InterfaceContactScratch::default();
    // 5 contacting residues on A vs 9 on B -> 45 pairs (>= 10), but min(5, 9) = 5 < 8 -> rejected!
    let a5 = mk_chain(5, 0.0, 1.0);
    let b9 = mk_chain(9, 4.0, -1.0);
    assert!(!has_quaternary_interface_cached(&a5, &b9, &mut scratch));
    let m59 = measure_interchain_ca_interface_cached(&a5, &b9, 100, 20, &mut scratch);
    assert!(m59.pair_count >= MIN_QUATERNARY_CA_CONTACTS && m59.distinct_min() == 5);

    // 8 contacting residues on both A and B -> >= 10 pairs AND min(8, 8) >= 8 -> accepted!
    let a8 = mk_chain(8, 0.0, 1.0);
    let b8 = mk_chain(8, 4.0, -1.0);
    assert!(has_quaternary_interface_cached(&a8, &b8, &mut scratch));
}

use proptest::prelude::*;

proptest! {
    #![proptest_config(ProptestConfig::with_cases(128))]
    #[test]
    fn proptest_sibling_lcs_filter_exact_parity_with_align_pass1_stats(
        base_idxs in proptest::collection::vec(0usize..26, 20..140),
        sub_positions in proptest::collection::vec(0usize..140, 0..18),
        sub_aas in proptest::collection::vec(0usize..26, 0..18),
        del_start in 0usize..100,
        del_len in 0usize..12,
        ins_pos in 0usize..100,
        ins_aas in proptest::collection::vec(0usize..26, 0..12),
        n_trim in 0usize..24,
        c_trim in 0usize..24,
    ) {
        let alphabet: [Residue; 26] = [
            Residue::A, Residue::C, Residue::D, Residue::E, Residue::F,
            Residue::G, Residue::H, Residue::I, Residue::K, Residue::L,
            Residue::M, Residue::N, Residue::P, Residue::Q, Residue::R,
            Residue::S, Residue::T, Residue::V, Residue::W, Residue::Y,
            Residue::B, Residue::Z, Residue::J, Residue::U, Residue::O,
            Residue::X,
        ];
        let seq_a: Vec<Residue> = base_idxs.iter().map(|&i| alphabet[i]).collect();
        let mut seq_b = seq_a.clone();
        for (&p, &aa) in sub_positions.iter().zip(&sub_aas) {
            if !seq_b.is_empty() {
                let idx = p % seq_b.len();
                seq_b[idx] = alphabet[aa];
            }
        }
        if seq_b.len() > del_len + 4 {
            let s = del_start % (seq_b.len() - del_len);
            seq_b.drain(s..s + del_len);
        }
        if !seq_b.is_empty() && !ins_aas.is_empty() {
            let p = ins_pos % (seq_b.len() + 1);
            seq_b.splice(p..p, ins_aas.iter().map(|&i| alphabet[i]));
        }
        if seq_b.len() > n_trim + c_trim + 4 {
            seq_b = seq_b[n_trim..seq_b.len() - c_trim].to_vec();
        }
        let mut scratch_fast = AlignerScratch::default();
        let mut scratch_ref = AlignerScratch::default();
        let actual = sequences_share_homologous_entity(&seq_a, &seq_b, &mut scratch_fast);
        let expected = brute_force_align_pass1_predicate(&seq_a, &seq_b, &mut scratch_ref);
        prop_assert_eq!(actual, expected);
        // Permutation invariance check.
        let actual_rev = sequences_share_homologous_entity(&seq_b, &seq_a, &mut scratch_fast);
        prop_assert_eq!(actual, actual_rev);
    }
}
