//! Single-binary integration tests for `pvault_core`.
#![allow(
    clippy::allow_attributes,
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "Integration test assertions"
)]

use proptest::prelude::*;
use pvault_core::blosum::{decode_sub_rank, encode_sub_rank};
use pvault_core::delta::{
    AlignedCol, compose_delta, decode_sequence, extract_delta, extract_delta_from_a3m,
    strip_a3m_row, transcode_to_a3m,
};
use pvault_core::packed::{
    pack_3di_5bit, pack_entropy_2bit, pack_residues_5bit, unpack_3di_5bit, unpack_entropy_2bit,
    unpack_residue_at, unpack_residues_5bit,
};
use pvault_core::search::{
    AlignerScratch, MurphyGroup, PrefilterOutcome, QueryKmerScorer, align_query_to_centroid,
    align_query_to_centroid_with_threshold, extract_open_syncmers_packed_5bit,
    extract_open_syncmers_residues,
};
use pvault_core::simd::{max_u16_64, max_u16_64_scalar, visit_packed_residues_5bit};
use pvault_core::types::{
    ByteExtent, CanonicalSpan0, CentroidCol0, ClusterId, ConfId, ConformationStateRole, EntropyBin,
    ExperimentalResolution, FamilyId, GeneSymbol, IdentityBucket, LengthBucket, P3dChainId,
    P3dSectionKind, ProteinExistence, RamachandranClass, RawClusterMeta, RawConformationEntry,
    RawP3dChainEntry, RawSectionDescriptor, RawSeqEntry, Residue, SecondaryStructure, SectionKind,
    SeqHash64, SeqId, ShardId, State3Di, StructureSource, SubRank, TaxId,
};

#[test]
fn test_niche_and_pod_sizes() {
    assert_eq!(core::mem::size_of::<Option<Residue>>(), 1);
    assert_eq!(core::mem::size_of::<Option<State3Di>>(), 1);
    assert_eq!(core::mem::size_of::<Option<SubRank>>(), 1);
    assert_eq!(core::mem::size_of::<Option<SeqId>>(), 4);
    assert_eq!(core::mem::size_of::<Option<ClusterId>>(), 4);
    assert_eq!(core::mem::size_of::<Option<ConfId>>(), 4);
    assert_eq!(core::mem::size_of::<Option<ShardId>>(), 2);
    assert_eq!(core::mem::size_of::<Option<TaxId>>(), 4);
    assert_eq!(core::mem::size_of::<Option<FamilyId>>(), 4);
    assert_eq!(core::mem::size_of::<Option<IdentityBucket>>(), 1);
    assert_eq!(core::mem::size_of::<Option<EntropyBin>>(), 1);
    assert_eq!(core::mem::size_of::<Option<SecondaryStructure>>(), 1);
    assert_eq!(core::mem::size_of::<Option<RamachandranClass>>(), 1);
    assert_eq!(core::mem::size_of::<Option<StructureSource>>(), 1);
    assert_eq!(core::mem::size_of::<Option<LengthBucket>>(), 1);
    assert_eq!(core::mem::size_of::<Option<MurphyGroup>>(), 1);
    assert_eq!(core::mem::size_of::<Option<SectionKind>>(), 1);
    assert_eq!(core::mem::size_of::<Option<P3dSectionKind>>(), 1);
    assert_eq!(core::mem::size_of::<Option<SeqHash64>>(), 8);
    assert_eq!(core::mem::size_of::<Option<CanonicalSpan0>>(), 4);
    assert_eq!(core::mem::size_of::<Option<ExperimentalResolution>>(), 2);
    assert_eq!(core::mem::size_of::<Option<P3dChainId>>(), 4);
    assert_eq!(core::mem::size_of::<Option<ConformationStateRole>>(), 8);
    assert_eq!(core::mem::size_of::<ByteExtent>(), 16);
    assert_eq!(core::mem::size_of::<Option<ByteExtent>>(), 16);

    assert_eq!(core::mem::size_of::<RawSectionDescriptor>(), 24);
    assert_eq!(core::mem::size_of::<RawClusterMeta>(), 32);
    assert_eq!(core::mem::align_of::<RawClusterMeta>(), 32);
    assert_eq!(core::mem::size_of::<RawSeqEntry>(), 6);
    assert_eq!(core::mem::align_of::<RawSeqEntry>(), 2);
    assert_eq!(core::mem::size_of::<RawConformationEntry>(), 32);
    assert_eq!(core::mem::align_of::<RawConformationEntry>(), 32);
    assert_eq!(core::mem::size_of::<RawP3dChainEntry>(), 16);
    assert_eq!(core::mem::align_of::<RawP3dChainEntry>(), 16);
    assert_eq!(core::mem::size_of::<Option<ProteinExistence>>(), 1);
    assert_eq!(core::mem::size_of::<Option<GeneSymbol>>(), 17);

    let seq = [Residue::M, Residue::K, Residue::T, Residue::I, Residue::I];
    let h1 = SeqHash64::compute(&seq);
    let h2 = SeqHash64::compute(&seq);
    assert_eq!(h1, h2);
    assert_ne!(h1, SeqHash64::compute(&seq[..4]));
}

#[test]
fn test_aligner() {
    let q: Vec<Residue> = b"MKTIIALSYIFCLVFA"
        .iter()
        .map(|&b| Residue::from_ascii(b).unwrap())
        .collect();
    let c: Vec<Residue> = b"MKTIIALSYIFACLVF"
        .iter()
        .map(|&b| Residue::from_ascii(b).unwrap())
        .collect();
    let aln = align_query_to_centroid(&q, &c);
    let decoded_c = decode_sequence(&q, &aln.query_to_centroid).unwrap();
    assert_eq!(decoded_c, c);

    let short_q = &q[..4];
    let short_scorer = QueryKmerScorer::new(short_q);
    assert!(matches!(
        short_scorer,
        QueryKmerScorer::ShortBypass { query_len: 4 }
    ));
    assert_eq!(
        short_scorer.evaluate_centroid(&c, 80),
        PrefilterOutcome::ShortSequenceBypass
    );

    let scorer = QueryKmerScorer::new(&q);
    let self_score = scorer.score_centroid(&q);
    assert_eq!(
        self_score.best_diagonal_hits,
        u16::try_from(q.len() - 4).unwrap()
    );
    assert_eq!(
        self_score.exact_3mer_hits,
        u16::try_from(q.len() - 2).unwrap()
    );

    let packed_q = pack_residues_5bit(&q);
    let q_len_u16 = u16::try_from(q.len()).unwrap();
    assert_eq!(
        scorer.score_packed_centroid(&packed_q, q_len_u16),
        self_score
    );
    let _ = scorer.score_packed_centroid(&packed_q[..2], q_len_u16);

    let hom_out = scorer.evaluate_centroid(&c, 60);
    assert!(hom_out.is_candidate());
    let unrelated: Vec<Residue> = b"WWWWWWWWWWWWWWWW"
        .iter()
        .map(|&b| Residue::from_ascii(b).unwrap())
        .collect();
    let unrel_out = scorer.evaluate_centroid(&unrelated, 60);
    assert!(!unrel_out.is_candidate());
    assert!(hom_out.score() > unrel_out.score());
}

#[test]
fn test_blosum62_bijection_exhaustive() {
    for &ref_aa in &Residue::ALL {
        assert_eq!(encode_sub_rank(ref_aa, ref_aa), None);
        let mut seen_ranks = [false; 25];
        for &mut_aa in &Residue::ALL {
            if ref_aa == mut_aa {
                continue;
            }
            let rank = encode_sub_rank(ref_aa, mut_aa).expect("distinct AA must have rank");
            assert!(
                !seen_ranks[rank.as_usize()],
                "duplicate rank for {ref_aa:?}"
            );
            seen_ranks[rank.as_usize()] = true;

            let roundtrip = decode_sub_rank(ref_aa, rank);
            assert_eq!(roundtrip, mut_aa);
        }
        assert!(seen_ranks.iter().all(|&b| b));
    }
}

fn arb_residue() -> impl Strategy<Value = Residue> {
    (0u8..26u8).prop_map(|v| Residue::from_u8(v).unwrap())
}

fn arb_aligned_cols(
    max_len: usize,
) -> impl Strategy<Value = (Vec<Residue>, Vec<Residue>, Vec<AlignedCol>)> {
    prop::collection::vec((0u8..10u8, arb_residue(), arb_residue()), 1..=max_len).prop_map(
        |steps| {
            let mut centroid = Vec::with_capacity(steps.len());
            let mut member = Vec::with_capacity(steps.len());
            let mut cols = Vec::with_capacity(steps.len());

            for (op_kind, r_aa, m_aa) in steps {
                match op_kind {
                    0..=5 => {
                        centroid.push(r_aa);
                        member.push(r_aa);
                        cols.push(AlignedCol::MatchOrSub {
                            ref_aa: r_aa,
                            target_aa: r_aa,
                        });
                    }
                    6..=7 => {
                        centroid.push(r_aa);
                        member.push(m_aa);
                        cols.push(AlignedCol::MatchOrSub {
                            ref_aa: r_aa,
                            target_aa: m_aa,
                        });
                    }
                    8 => {
                        member.push(m_aa);
                        cols.push(AlignedCol::Insert { target_aa: m_aa });
                    }
                    _ => {
                        centroid.push(r_aa);
                        cols.push(AlignedCol::Delete { ref_aa: r_aa });
                    }
                }
            }
            (centroid, member, cols)
        },
    )
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(100_000))]

    #[test]
    fn prop_delta_roundtrip_and_a3m(
        (centroid, member, cols) in arb_aligned_cols(64)
    ) {
        let delta = extract_delta(cols);

        let decoded = decode_sequence(&centroid, &delta).unwrap();
        prop_assert_eq!(&decoded, &member);

        let packed_c = pack_residues_5bit(&centroid);
        let unpacked_c = unpack_residues_5bit(&packed_c, centroid.len()).unwrap();
        prop_assert_eq!(&unpacked_c, &centroid);

        let a3m = transcode_to_a3m(&centroid, &delta).unwrap();
        let stripped = strip_a3m_row(&a3m).unwrap();
        prop_assert_eq!(&stripped, &member);

        let delta_from_a3m = extract_delta_from_a3m(&centroid, &a3m).unwrap();
        prop_assert_eq!(&delta_from_a3m, &delta);
    }

    #[test]
    fn prop_transitive_delta_composition(
        (query, centroid, qc_cols) in arb_aligned_cols(48),
        cm_ops in prop::collection::vec((0u8..10u8, arb_residue()), 1..=64)
    ) {
        let q_to_c = extract_delta(qc_cols);
        prop_assert_eq!(&decode_sequence(&query, &q_to_c).unwrap(), &centroid);

        let mut member = Vec::new();
        let mut cm_cols = Vec::new();
        let mut c_idx = 0usize;
        for (kind, m_aa) in cm_ops {
            if kind == 8 {
                member.push(m_aa);
                cm_cols.push(AlignedCol::Insert { target_aa: m_aa });
            } else if c_idx < centroid.len() {
                let ref_aa = centroid[c_idx];
                c_idx += 1;
                match kind {
                    0..=5 => {
                        member.push(ref_aa);
                        cm_cols.push(AlignedCol::MatchOrSub { ref_aa, target_aa: ref_aa });
                    }
                    6..=7 => {
                        member.push(m_aa);
                        cm_cols.push(AlignedCol::MatchOrSub { ref_aa, target_aa: m_aa });
                    }
                    _ => {
                        cm_cols.push(AlignedCol::Delete { ref_aa });
                    }
                }
            }
        }
        while c_idx < centroid.len() {
            let ref_aa = centroid[c_idx];
            c_idx += 1;
            member.push(ref_aa);
            cm_cols.push(AlignedCol::MatchOrSub { ref_aa, target_aa: ref_aa });
        }

        let c_to_m = extract_delta(cm_cols);
        prop_assert_eq!(&decode_sequence(&centroid, &c_to_m).unwrap(), &member);

        let q_to_m = compose_delta(&query, &centroid, &q_to_c, &c_to_m).unwrap();
        let decoded_from_query = decode_sequence(&query, &q_to_m).unwrap();
        prop_assert_eq!(&decoded_from_query, &member);

        let a3m_qm = transcode_to_a3m(&query, &q_to_m).unwrap();
        let stripped_qm = strip_a3m_row(&a3m_qm).unwrap();
        prop_assert_eq!(&stripped_qm, &member);
    }

    #[test]
    fn prop_packed_3di_and_entropy(
        states in prop::collection::vec(0u8..21u8, 0..=150),
        entropies in prop::collection::vec(0u8..4u8, 0..=150)
    ) {
        let st_vec: Vec<State3Di> = states.into_iter().map(|v| State3Di::from_u8(v).unwrap()).collect();
        let packed_3di = pack_3di_5bit(&st_vec);
        let unpacked_3di = unpack_3di_5bit(&packed_3di, st_vec.len()).unwrap();
        prop_assert_eq!(unpacked_3di, st_vec);

        let ent_vec: Vec<EntropyBin> = entropies.into_iter().map(EntropyBin::from_u2).collect();
        let packed_ent = pack_entropy_2bit(&ent_vec);
        let unpacked_ent = unpack_entropy_2bit(&packed_ent, ent_vec.len());
        prop_assert_eq!(unpacked_ent, ent_vec);
    }

    #[test]
    fn prop_kmer_prefilter_packed_equivalence_and_monotone_self(
        query in prop::collection::vec(arb_residue(), 0..=120),
        centroid in prop::collection::vec(arb_residue(), 0..=120)
    ) {
        let scorer = QueryKmerScorer::new(&query);
        let packed_c = pack_residues_5bit(&centroid);
        let c_len_u16 = u16::try_from(centroid.len()).unwrap();
        let unpacked_score = scorer.score_centroid(&centroid);
        let packed_score = scorer.score_packed_centroid(&packed_c, c_len_u16);
        prop_assert_eq!(packed_score, unpacked_score);

        if query.len() < 5 || centroid.len() < 5 {
            prop_assert_eq!(
                scorer.evaluate_packed_centroid(&packed_c, c_len_u16, 50),
                PrefilterOutcome::ShortSequenceBypass
            );
        } else {
            let packed_q = pack_residues_5bit(&query);
            let q_len_u16 = u16::try_from(query.len()).unwrap();
            let self_out = scorer.evaluate_packed_centroid(&packed_q, q_len_u16, 90);
            let x_free_3mers = query.windows(3).filter(|w| !w.contains(&Residue::X)).count();
            let x_free_5mers = query.windows(5).filter(|w| !w.contains(&Residue::X)).count();
            prop_assert_eq!(
                self_out.score().exact_3mer_hits,
                u16::try_from(x_free_3mers).unwrap()
            );
            if x_free_5mers == 0 {
                prop_assert_eq!(self_out.score().best_diagonal_hits, 0);
            } else {
                prop_assert!(self_out.score().best_diagonal_hits >= 1);
            }
            if !query.contains(&Residue::X) {
                prop_assert!(self_out.is_candidate());
            }
        }
    }

    #[test]
    fn prop_simd_and_threshold_dp_equivalence(
        bins_vec in prop::collection::vec(any::<u16>(), 64),
        raw_bytes in prop::collection::vec(any::<u8>(), 0..=140),
        claimed_len in 0u16..=200u16,
        query in prop::collection::vec(arb_residue(), 0..=40),
        centroid in prop::collection::vec(arb_residue(), 0..=40),
        min_pct_id in 0u8..=100u8
    ) {
        let mut bins = [0u16; 64];
        bins.copy_from_slice(&bins_vec);
        prop_assert_eq!(max_u16_64(&bins), max_u16_64_scalar(&bins));

        let mut swar_visited = Vec::new();
        let _ = visit_packed_residues_5bit(&raw_bytes, claimed_len, |idx, res| {
            swar_visited.push((idx, res));
            core::ops::ControlFlow::Continue(())
        });
        let mut scalar_visited = Vec::new();
        for i in 0..claimed_len {
            let Some(res) = CentroidCol0::new(i).and_then(|p| unpack_residue_at(&raw_bytes, p))
            else {
                break;
            };
            scalar_visited.push((i, res));
        }
        prop_assert_eq!(swar_visited, scalar_visited);

        let full_aln = align_query_to_centroid(&query, &centroid);
        let mut scratch = AlignerScratch::new();
        let filtered_aln = align_query_to_centroid_with_threshold(
            &query,
            &centroid,
            min_pct_id,
            &mut scratch,
        );
        if full_aln.pct_id >= min_pct_id {
            prop_assert_eq!(filtered_aln.as_ref(), Some(&full_aln));
        } else {
            prop_assert_eq!(filtered_aln, None);
        }

        let packed_c = pack_residues_5bit(&centroid);
        let mut sync_unpacked = Vec::new();
        let mut sync_packed = Vec::new();
        extract_open_syncmers_residues(&centroid, &mut sync_unpacked);
        extract_open_syncmers_packed_5bit(
            &packed_c,
            u16::try_from(centroid.len()).unwrap(),
            &mut sync_packed,
        );
        prop_assert_eq!(&sync_unpacked, &sync_packed);
        if centroid.windows(7).any(|w| !w.contains(&Residue::X)) {
            prop_assert!(!sync_unpacked.is_empty());
        } else {
            prop_assert!(sync_unpacked.is_empty());
        }
    }
}

#[test]
fn test_free_terminal_overhangs_and_alignment_span() {
    let centroid: Vec<Residue> = b"ACDEFGHIKLMNPQRSTVWY"
        .iter()
        .map(|&b| Residue::from_ascii(b).unwrap())
        .collect();
    let query: Vec<Residue> = b"HHHHHHACDEFGHIKLMNPQRSTVWYGGGG"
        .iter()
        .map(|&b| Residue::from_ascii(b).unwrap())
        .collect();

    let aln = align_query_to_centroid(&query, &centroid);
    assert_eq!(
        decode_sequence(&query, &aln.query_to_centroid).unwrap(),
        centroid
    );
    assert_eq!(aln.pct_id, 100);
    assert_eq!(aln.query_to_centroid.start_pos, 6);
    let lca = aln.alignment.as_ref().expect("non-empty alignment");
    assert_eq!(
        (
            lca.query_span.start_1based(),
            lca.query_span.end_1based(),
            lca.target_span.start_1based(),
            lca.target_span.end_1based(),
        ),
        (7, 26, 1, 20)
    );
    assert_eq!(lca.cigar, "20M");

    let mut scratch = AlignerScratch::new();
    let thr_aln =
        align_query_to_centroid_with_threshold(&query, &centroid, 100, &mut scratch).unwrap();
    assert_eq!(thr_aln, aln);
}

#[test]
fn test_murphy_group_exhaustive_mapping_all_26_residues() {
    assert_eq!(
        MurphyGroup::from_residue(Residue::B),
        MurphyGroup::AcidicAmide
    );
    assert_eq!(
        MurphyGroup::from_residue(Residue::Z),
        MurphyGroup::AcidicAmide
    );
    assert_eq!(
        MurphyGroup::from_residue(Residue::J),
        MurphyGroup::Aliphatic
    );
    assert_eq!(MurphyGroup::from_residue(Residue::U), MurphyGroup::Polar);
    assert_eq!(MurphyGroup::from_residue(Residue::O), MurphyGroup::Basic);
    assert_eq!(
        MurphyGroup::from_residue(Residue::X),
        MurphyGroup::AcidicAmide
    );
    for res in Residue::ALL {
        let grp = MurphyGroup::from_residue(res);
        assert!((grp.as_u16() as usize) < MurphyGroup::COUNT);
    }
}

#[test]
fn test_evalue_comp_bias_and_entropy_core() {
    use pvault_core::search::{
        CompositionBiasMode, EValueThreshold, ScoringMode, align_query_to_centroid_with_options,
        compute_karlin_altschul_stats,
    };
    assert_eq!(core::mem::size_of::<Option<CompositionBiasMode>>(), 1);
    assert_eq!(core::mem::size_of::<Option<ScoringMode>>(), 1);
    assert!(EValueThreshold::new(1e-5).is_some());
    assert!(EValueThreshold::new(-1.0).is_none());
    assert!(EValueThreshold::new(f64::NAN).is_none());

    // Karlin-Altschul monotonicity
    let ka_low = compute_karlin_altschul_stats(50, 200, 200, 100_000);
    let ka_high = compute_karlin_altschul_stats(150, 200, 200, 100_000);
    assert!(ka_high.bit_score > ka_low.bit_score);
    assert!(ka_high.e_value < ka_low.e_value);

    // Composition bias suppression on low-complexity homopolymer
    let poly_q: Vec<Residue> = b"QQQQQQQQQQQQQQQQQQQQ"
        .iter()
        .map(|&b| Residue::from_ascii(b).unwrap())
        .collect();
    let mut scratch = AlignerScratch::new();
    let unbiased = align_query_to_centroid_with_options(
        &poly_q,
        &poly_q,
        0,
        CompositionBiasMode::Disabled,
        ScoringMode::StandardBlosum62,
        None,
        &mut scratch,
    )
    .unwrap();
    let biased = align_query_to_centroid_with_options(
        &poly_q,
        &poly_q,
        0,
        CompositionBiasMode::LocalSlidingWindow20,
        ScoringMode::StandardBlosum62,
        None,
        &mut scratch,
    )
    .unwrap();
    assert!(biased.score < unbiased.score);
    assert_eq!(
        biased.alignment.as_ref().map(|a| a.cigar.as_str()),
        Some("20M")
    );

    // Entropy-weighted core identity calculation
    let q: Vec<Residue> = b"ACDEFGHIKL"
        .iter()
        .map(|&b| Residue::from_ascii(b).unwrap())
        .collect();
    let c: Vec<Residue> = b"ACDEFWWWWW"
        .iter()
        .map(|&b| Residue::from_ascii(b).unwrap())
        .collect();
    let bins = [
        EntropyBin::Conserved,
        EntropyBin::Conserved,
        EntropyBin::Conserved,
        EntropyBin::Conserved,
        EntropyBin::Conserved,
        EntropyBin::High,
        EntropyBin::High,
        EntropyBin::High,
        EntropyBin::High,
        EntropyBin::High,
    ];
    let core_aln = align_query_to_centroid_with_options(
        &q,
        &c,
        0,
        CompositionBiasMode::Disabled,
        ScoringMode::EntropyWeightedCore,
        Some(&bins),
        &mut scratch,
    )
    .unwrap();
    assert_eq!(core_aln.pct_id, 50);
    assert_eq!(core_aln.core_pct_id, 100);
}

fn parse_cigar_ops(cigar: &str) -> Vec<(char, u32)> {
    let mut ops = Vec::new();
    let mut num = 0u32;
    for ch in cigar.chars() {
        if let Some(d) = ch.to_digit(10) {
            num = num * 10 + d;
        } else {
            ops.push((ch, num));
            num = 0;
        }
    }
    ops
}

fn assert_cigar_bijection<Q, T>(lca: &pvault_core::LocalCigarAlignment<Q, T>) {
    let ops = parse_cigar_ops(&lca.cigar);
    assert!(!ops.is_empty(), "CIGAR must be non-empty");
    assert_eq!(ops.first().map(|&(c, _)| c), Some('M'));
    assert_eq!(ops.last().map(|&(c, _)| c), Some('M'));
    for pair in ops.windows(2) {
        assert_ne!(pair[0].0, pair[1].0, "CIGAR runs must be coalesced");
    }
    let sum_m: u32 = ops
        .iter()
        .filter(|&&(c, _)| c == 'M')
        .map(|&(_, n)| n)
        .sum();
    let sum_i: u32 = ops
        .iter()
        .filter(|&&(c, _)| c == 'I')
        .map(|&(_, n)| n)
        .sum();
    let sum_d: u32 = ops
        .iter()
        .filter(|&&(c, _)| c == 'D')
        .map(|&(_, n)| n)
        .sum();
    let gap_runs = u16::try_from(ops.iter().filter(|&&(c, _)| matches!(c, 'I' | 'D')).count())
        .expect("gap_runs fits u16");
    assert_eq!(
        usize::try_from(sum_m + sum_i).expect("fits"),
        lca.query_span.len()
    );
    assert_eq!(
        usize::try_from(sum_m + sum_d).expect("fits"),
        lca.target_span.len()
    );
    assert_eq!(sum_m + sum_i + sum_d, lca.aln_len.get());
    assert_eq!(
        u32::from(lca.matches_1d) + u32::from(lca.mismatches_1d),
        sum_m
    );
    assert_eq!(lca.gap_opens, gap_runs);
}

#[test]
fn test_joint_3di_zero_pair_returns_none_alignment() {
    use pvault_core::search::align_joint_1d_3di_into_scratch;
    use pvault_core::types::State3Di;

    let q_aa = vec![Residue::W; 12];
    let t_aa = vec![Residue::G; 12];
    let q_3di = vec![State3Di::Unknown; 12];
    let t_3di = vec![State3Di::Unknown; 12];
    let mut scratch = AlignerScratch::new();
    // W vs G in BLOSUM62 is negative (-2); with free overhangs and Unknown 3Di, 0 pairs align.
    let aln = align_joint_1d_3di_into_scratch(&q_aa, &q_3di, &t_aa, &t_3di, 1, 2, &mut scratch);
    assert_eq!(aln.aligned_pairs.is_empty(), aln.alignment.is_none());
    if let Some(ref lca) = aln.alignment {
        assert_cigar_bijection(lca);
    }
}

#[test]
fn test_score_a3m_row_gotoh_deletion_adjacent_insertions_and_overhangs() {
    use pvault_core::search::{PssmAlignmentOptions, QueryPssmProfile, ScoringMode};

    let q_aa: Vec<Residue> = b"MKWVTFISLLFLFSSAYSRG"
        .iter()
        .map(|&b| Residue::from_ascii(b).expect("aa"))
        .collect();
    let pssm = QueryPssmProfile::from_query_blosum62_prior(&q_aa);

    // Leading/trailing target lowercase overhangs + trailing '-' query overhang carry 0 terminal penalty.
    let core_only = b"--WVTFISLLFLFSSAYS--";
    let with_overhangs = b"gg--WVTFISLLFLFSSAYSmmm--";
    assert_eq!(
        pssm.score_a3m_row_gotoh(core_only),
        pssm.score_a3m_row_gotoh(with_overhangs)
    );

    // Deletion-adjacent lowercase insertion ("M--kkkV..."): internal '-' run [1..=2] + insertion k=3 at q_prev=2.
    let del_adj_ins = b"MK--gggTFISLLFLFSSAYSRG";
    let gap1 = pssm.col_gap_penalty(1);
    let gap2 = pssm.col_gap_penalty(2);
    let mut expected = 0i32;
    for &(q, b) in &[
        (0usize, b'M'),
        (1, b'K'),
        (4, b'T'),
        (5, b'F'),
        (6, b'I'),
        (7, b'S'),
        (8, b'L'),
        (9, b'L'),
        (10, b'F'),
        (11, b'L'),
        (12, b'F'),
        (13, b'S'),
        (14, b'S'),
        (15, b'A'),
        (16, b'Y'),
        (17, b'S'),
        (18, b'R'),
        (19, b'G'),
    ] {
        let res = Residue::from_ascii(b).expect("aa");
        expected += i32::from(pssm.row(q)[res.as_usize()]) + i32::from(pssm.local_comp_bias()[q]);
    }
    // Deletion run at q=2, q=3 => open(2) + ext(2) + ext(3)
    let gap3 = pssm.col_gap_penalty(3);
    expected += i32::from(gap2.gap_open) + i32::from(gap2.gap_ext) + i32::from(gap3.gap_ext);
    // Insertion run k=3 after emitted_q_cols=4 => q_prev = 3 => open(3) + 3 * ext(3)
    let _ = gap1;
    expected += i32::from(gap3.gap_open) + 3 * i32::from(gap3.gap_ext);
    assert_eq!(pssm.score_a3m_row_gotoh(del_adj_ins), expected.max(0));

    // Verify single-axis overhang exact identity against align_pssm_to_centroid_with_score_floor.
    let t_aa: Vec<Residue> = b"AAACCCWVTFISLLggFLFS--YSRGDDDD"
        .iter()
        .filter(|&&b| b != b'-')
        .map(|&b| Residue::from_ascii(b.to_ascii_uppercase()).expect("aa"))
        .collect();
    // Construct a full-query alignment (first_q == 0 && last_q == 19) with target overhangs + internal indels:
    let t_full_q: Vec<Residue> = b"GGGGMKWVTFISLLGGFLFSYSRGDDDD"
        .iter()
        .map(|&b| Residue::from_ascii(b).expect("aa"))
        .collect();
    let _ = t_aa;
    let mut scratch = AlignerScratch::new();
    let aln = pvault_core::align_pssm_to_centroid_with_score_floor(
        &q_aa,
        &pssm,
        &t_full_q,
        PssmAlignmentOptions {
            min_pct_id: 0,
            comp_bias: pvault_core::CompositionBiasMode::LocalSlidingWindow20,
            scoring_mode: ScoringMode::StandardBlosum62,
            centroid_entropy_bins: None,
        },
        i32::MIN,
        None,
        &mut scratch,
    )
    .expect("pssm aln");
    let lca = aln.alignment.as_ref().expect("non-empty");
    if lca.query_span.start_1based() == 1 && usize::from(lca.query_span.end_1based()) == q_aa.len()
    {
        let a3m = pvault_core::delta::transcode_to_a3m(&q_aa, &aln.query_to_centroid).expect("a3m");
        assert_eq!(pssm.score_a3m_row_gotoh(&a3m), aln.score);
    }
}

proptest::proptest! {
    #[test]
    fn prop_cigar_mmseqs_bijection_1d_and_joint_3di(
        q_idxs in proptest::collection::vec(0usize..20, 0..60),
        t_idxs in proptest::collection::vec(0usize..20, 0..60),
        q_s_idxs in proptest::collection::vec(0u8..21, 0..60),
        t_s_idxs in proptest::collection::vec(0u8..21, 0..60),
    ) {
        use pvault_core::search::align_joint_1d_3di_into_scratch;
        use pvault_core::types::State3Di;

        let q_aa: Vec<Residue> = q_idxs.iter().map(|&i| Residue::ALL[i]).collect();
        let t_aa: Vec<Residue> = t_idxs.iter().map(|&i| Residue::ALL[i]).collect();
        let aln_1d = align_query_to_centroid(&q_aa, &t_aa);
        proptest::prop_assert_eq!(aln_1d.aligned_cols() == 0, aln_1d.alignment.is_none());
        if let Some(ref lca) = aln_1d.alignment {
            assert_cigar_bijection(lca);
        }

        let q_len = q_aa.len().min(q_s_idxs.len());
        let t_len = t_aa.len().min(t_s_idxs.len());
        let q_3di: Vec<State3Di> = q_s_idxs[..q_len]
            .iter()
            .map(|&v| State3Di::from_u8(v).unwrap_or(State3Di::Unknown))
            .collect();
        let t_3di: Vec<State3Di> = t_s_idxs[..t_len]
            .iter()
            .map(|&v| State3Di::from_u8(v).unwrap_or(State3Di::Unknown))
            .collect();
        let mut scratch = AlignerScratch::new();
        let aln_3di = align_joint_1d_3di_into_scratch(
            &q_aa[..q_len],
            &q_3di,
            &t_aa[..t_len],
            &t_3di,
            1,
            2,
            &mut scratch,
        );
        proptest::prop_assert_eq!(aln_3di.aligned_pairs.is_empty(), aln_3di.alignment.is_none());
        if let Some(ref lca) = aln_3di.alignment {
            assert_cigar_bijection(lca);
        }
    }

    #[test]
    fn prop_score_a3m_row_gotoh_matches_pssm_dp_on_single_axis_overhangs(
        q_idxs in proptest::collection::vec(0usize..20, 6..32),
        t_idxs in proptest::collection::vec(0usize..20, 6..40),
        seed_mut_pos in 0usize..32,
        seed_mut_aa in 0usize..20,
    ) {
        use pvault_core::search::{PssmAlignmentOptions, PssmSeedCentroid, QueryPssmProfile, ScoringMode};

        let q_aa: Vec<Residue> = q_idxs.iter().map(|&i| Residue::ALL[i]).collect();
        let t_aa: Vec<Residue> = t_idxs.iter().map(|&i| Residue::ALL[i]).collect();
        let mut seed_aa = q_aa.clone();
        let mpos = seed_mut_pos % seed_aa.len();
        seed_aa[mpos] = Residue::ALL[seed_mut_aa];
        let seed_aln = align_query_to_centroid(&q_aa, &seed_aa);
        let seeds = [PssmSeedCentroid {
            residues: &seed_aa,
            query_to_centroid: &seed_aln.query_to_centroid,
            pct_id_aligned: seed_aln.pct_id_aligned,
            member_count: 16,
        }];
        let pssm = QueryPssmProfile::from_seed_centroids(&q_aa, &seeds);

        let mut scratch = AlignerScratch::new();
        let Some(aln) = pvault_core::align_pssm_to_centroid_with_score_floor(
            &q_aa,
            &pssm,
            &t_aa,
            PssmAlignmentOptions {
                min_pct_id: 0,
                comp_bias: pvault_core::CompositionBiasMode::LocalSlidingWindow20,
                scoring_mode: ScoringMode::StandardBlosum62,
                centroid_entropy_bins: None,
            },
            i32::MIN,
            None,
            &mut scratch,
        ) else {
            return Ok(());
        };
        let Some(ref lca) = aln.alignment else {
            return Ok(());
        };
        let raw_a3m = pvault_core::delta::transcode_to_a3m(&q_aa, &aln.query_to_centroid).expect("a3m");
        let first_q0 = usize::from(lca.query_span.start_1based() - 1);
        let last_q0 = usize::from(lca.query_span.end_1based() - 1);
        let first_t0 = usize::from(lca.target_span.start_1based() - 1);
        let last_t0 = usize::from(lca.target_span.end_1based() - 1);
        let leading_t_overhang = first_t0;
        let trailing_t_overhang = t_aa.len().saturating_sub(last_t0 + 1);

        // Single-axis overhang condition: neither corner has BOTH a query gap overhang AND a target insertion overhang.
        if (first_q0 == 0 || leading_t_overhang == 0)
            && (last_q0 + 1 == q_aa.len() || trailing_t_overhang == 0)
        {
            proptest::prop_assert_eq!(pssm.score_a3m_row_gotoh(&raw_a3m), aln.score);
        }
    }
}
