use super::super::{MsaHeaderFormat, PairedMsaQuery, ParalogPairingStrategy, VaultReader};
use super::pairing::{
    AccessionSerial, AccessionSerialNamespace, AmbiguousSpeciesCsr, ChainTaxCandidate,
    DEFAULT_OPERON_MAX_RANK_DELTA, WinningParalogSet, append_species_paralog_candidates,
    append_winning_paralog_tuple, extract_accession_numeric_id, extract_accession_serial,
    is_tuple_operon_proximal, resolve_operon_serial,
};
use super::pmi_decode::{
    InterChainPmiModel, compute_leave_pair_out_apc_weights, extract_reference_column_residues,
};
use super::{ChainQuery, PairedMsaSlab};
use crate::reader::search::VaultSearchExt;
use pvault_core::types::{ClusterId, Percentage, Residue, SeqId, TaxId};
use std::num::NonZeroU32;

fn make_operon_cand(seq_id: u32, cid: ClusterId, pct_id: u8, acc_rank: u64) -> ChainTaxCandidate {
    ChainTaxCandidate {
        seq_id: SeqId::new(seq_id).unwrap(),
        cluster_id: cid,
        pct_id,
        operon_ns: Some(AccessionSerialNamespace::NumericSerial),
        acc_rank,
    }
}

#[test]
fn test_operon_proximity_cross_chain_seq_id_deduplication_across_three_chains() {
    let cid = ClusterId::new(0).unwrap();
    let tid = TaxId::new(562).unwrap();
    let c0 = [make_operon_cand(10, cid, 90, 100)];
    // Chain 1 picks SeqId(11) at rank 101
    let c1 = [make_operon_cand(11, cid, 88, 101)];
    // Chain 2 has both SeqId(11) at rank 101 (already used by Chain 1!) and SeqId(12) at rank 102
    let c2 = [
        make_operon_cand(11, cid, 95, 101),
        make_operon_cand(12, cid, 85, 102),
    ];

    let lists: [&[ChainTaxCandidate]; 3] = [&c0, &c1, &c2];
    let mut winning = WinningParalogSet::new(3);
    append_winning_paralog_tuple(
        tid,
        &lists,
        ParalogPairingStrategy::OperonProximity {
            max_rank_delta: NonZeroU32::new(10).unwrap(),
        },
        &mut winning,
    );

    assert_eq!(winning.species.len(), 1);
    let tuple = winning.tuple_slice(0);
    assert_eq!(tuple[0].seq_id.get(), 10);
    assert_eq!(tuple[1].seq_id.get(), 11);
    assert_eq!(
        tuple[2].seq_id.get(),
        12,
        "Chain 2 must not reuse SeqId(11) already assigned to Chain 1"
    );
}

#[test]
fn test_best_identity_ranks_purely_by_pct_id_then_reverse_dist_without_operon_bonus() {
    let cid = ClusterId::new(0).unwrap();
    let tid = TaxId::new(9606).unwrap();
    let c0 = [make_operon_cand(1, cid, 95, 100)];
    // SeqId(2) is operon-proximal (acc_rank 101, dist 1) with pct_id 80;
    // SeqId(3) is distant (acc_rank 500, dist 400) with pct_id 83.
    // Without the old +5 operon bonus, SeqId(3) (83% > 80%) must win under BestIdentity.
    let c1 = [
        make_operon_cand(2, cid, 80, 101),
        make_operon_cand(3, cid, 83, 500),
    ];
    // On a tie in pct_id (both 84%), closer rank distance to Chain 1's rank (500) wins (SeqId(4) at 502 vs SeqId(5) at 900),
    // while SeqId(3) (already used by Chain 1 with 90%) is excluded by cross-chain deduplication.
    let c2 = [
        make_operon_cand(3, cid, 90, 500),
        make_operon_cand(4, cid, 84, 502),
        make_operon_cand(5, cid, 84, 900),
    ];

    let lists: [&[ChainTaxCandidate]; 3] = [&c0, &c1, &c2];
    let mut winning = WinningParalogSet::new(3);
    append_winning_paralog_tuple(
        tid,
        &lists,
        ParalogPairingStrategy::BestIdentity,
        &mut winning,
    );

    assert_eq!(winning.species.len(), 1);
    let tuple = winning.tuple_slice(0);
    assert_eq!(tuple[0].seq_id.get(), 1);
    assert_eq!(tuple[1].seq_id.get(), 3);
    assert_eq!(tuple[2].seq_id.get(), 4);
}

#[test]
fn test_multi_tuple_disjoint_operon_extraction_and_eukaryotic_fallback() {
    let cid = ClusterId::new(0).unwrap();
    let tid_prok = TaxId::new(562).unwrap();
    // Two distinct operons in the same bacterium: (100, 101) and (500, 502).
    let c0 = [
        make_operon_cand(10, cid, 90, 100),
        make_operon_cand(20, cid, 82, 500),
    ];
    let c1 = [
        make_operon_cand(11, cid, 88, 101),
        make_operon_cand(21, cid, 80, 502),
    ];

    let lists: [&[ChainTaxCandidate]; 2] = [&c0, &c1];
    let mut winning = WinningParalogSet::new(2);
    let mut ambiguous = AmbiguousSpeciesCsr::new(2);
    append_species_paralog_candidates(
        tid_prok,
        &lists,
        ParalogPairingStrategy::OperonProximity {
            max_rank_delta: NonZeroU32::new(10).unwrap(),
        },
        None,
        &mut winning,
        &mut ambiguous,
    );
    assert_eq!(winning.species.len(), 2, "Must emit both disjoint operons");
    assert!(ambiguous.is_empty());
    assert_eq!(winning.tuple_slice(0)[0].seq_id.get(), 10);
    assert_eq!(winning.tuple_slice(0)[1].seq_id.get(), 11);
    assert_eq!(winning.tuple_slice(1)[0].seq_id.get(), 20);
    assert_eq!(winning.tuple_slice(1)[1].seq_id.get(), 21);

    // Eukaryotic species with 0 pairs within max_rank_delta = 10 falls back rather than being dropped.
    let tid_euk = TaxId::new(9606).unwrap();
    let euk_c0 = [make_operon_cand(30, cid, 91, 100)];
    let euk_c1 = [make_operon_cand(31, cid, 89, 9_000)];
    let euk_lists: [&[ChainTaxCandidate]; 2] = [&euk_c0, &euk_c1];
    append_species_paralog_candidates(
        tid_euk,
        &euk_lists,
        ParalogPairingStrategy::OperonProximity {
            max_rank_delta: NonZeroU32::new(10).unwrap(),
        },
        None,
        &mut winning,
        &mut ambiguous,
    );
    assert_eq!(
        winning.species.len(),
        3,
        "Eukaryote with 0 operon pairs must fall back to ortholog pairing"
    );
}

#[test]
fn test_inter_chain_pmi_model_favors_coevolving_paralog_pair() {
    let q_a = [Residue::M, Residue::K, Residue::V, Residue::L];
    let q_b = [Residue::D, Residue::E, Residue::F, Residue::Y];
    let chains = [
        ChainQuery {
            chain_id: 0,
            header: "101",
            residues: &q_a,
        },
        ChainQuery {
            chain_id: 1,
            header: "102",
            residues: &q_b,
        },
    ];

    // 8 unambiguous seed rows where Chain A col 1 and Chain B col 0 co-evolve strictly as (K, D) or (E, R).
    let mut seeds = PairedMsaSlab::with_num_chains(2);
    for idx in 0..8u32 {
        let seq: &[u8] = if idx % 2 == 0 {
            b"MKVLDEFY"
        } else {
            b"MEVLRERY"
        };
        let hdr = format!("s{idx}");
        let seq_start = seeds.buf.len();
        seeds.buf.extend_from_slice(seq);
        let hdr_start = seeds.buf.len();
        seeds.buf.extend_from_slice(hdr.as_bytes());
        seeds.member_seq_ids.push(SeqId::new(idx * 2).unwrap());
        seeds.member_seq_ids.push(SeqId::new(idx * 2 + 1).unwrap());
        seeds.row_chain_seq_ends.extend_from_slice(&[4, 8]);
        seeds
            .push_checked_span(
                TaxId::new(100 + idx).unwrap(),
                Percentage::new(85).unwrap(),
                hdr_start,
                hdr.len(),
                seq_start,
                seq.len(),
            )
            .unwrap();
    }

    let model = InterChainPmiModel::from_seed_slab(&chains, &seeds);
    let mut cols_matched = Vec::new();
    let mut cols_mismatched = Vec::new();
    // Co-evolved pair (E at A[1] paired with R at B[0]) vs anti-correlated pair (E at A[1] paired with D at B[0])
    extract_reference_column_residues(b"MEVLRERY", 8, &mut cols_matched);
    extract_reference_column_residues(b"MEVLDEFY", 8, &mut cols_mismatched);

    let score_matched = model.score_concatenated_row(&cols_matched);
    let score_mismatched = model.score_concatenated_row(&cols_mismatched);
    assert!(
        score_matched > score_mismatched,
        "Co-evolving paralog pair score ({score_matched}) must exceed anti-correlated pair ({score_mismatched})"
    );
}

#[test]
fn test_best_identity_lazy_tie_break_and_operon_count_parity() -> anyhow::Result<()> {
    use super::{
        MultimerChainTaxInput, count_paired_species_and_operons_from_hits,
        synthesize_paired_msa_impl,
    };
    use pvault_core::types::TopologyMode;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use std::io::Cursor;
    use std::num::NonZeroU16;

    let seq_a = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK";
    let seq_b = "MDGSGTGSRSGVESLPITFLLPHEKAAKPLDLKLPNLKLRIVAIKILNRRKIKNMEMEEK";
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID FamA\n\
         #=GS WP_012345678.1 DE TaxID=562\nWP_012345678.1 {seq_a}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID FamB\n\
         #=GS WP_099999999.1 DE TaxID=562\nWP_099999999.1 {seq_b}\n\
         #=GS WP_012345679.1 DE TaxID=562\nWP_012345679.1 {seq_b}\n//\n"
    );
    let tmp = tempfile::tempdir()?;
    let vault_path = tmp.path().join("best_id_lazy.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    writer.finish(&vault_path)?;

    let reader = VaultReader::open(LocalMmapStorage::open(&vault_path)?)?;
    let qa: Vec<Residue> = seq_a.bytes().filter_map(Residue::from_ascii).collect();
    let qb: Vec<Residue> = seq_b.bytes().filter_map(Residue::from_ascii).collect();
    let hits_a = reader.search_homologous_clusters(&qa, 50, None);
    let hits_b = reader.search_homologous_clusters(&qb, 50, None);

    let inputs = [
        MultimerChainTaxInput {
            header: "101",
            query_len: u16::try_from(qa.len())?,
            hits: &hits_a,
        },
        MultimerChainTaxInput {
            header: "102",
            query_len: u16::try_from(qb.len())?,
            hits: &hits_b,
        },
    ];

    let summary_best = count_paired_species_and_operons_from_hits(
        &reader,
        &inputs,
        ParalogPairingStrategy::BestIdentity,
    );
    let summary_operon = count_paired_species_and_operons_from_hits(
        &reader,
        &inputs,
        ParalogPairingStrategy::OperonProximity {
            max_rank_delta: NonZeroU32::new(10).expect("10"),
        },
    );
    assert_eq!(summary_best.paired_species_count, 1);
    assert_eq!(summary_best.operon_pair_count, 1);
    assert_eq!(summary_best, summary_operon);

    // Lazy tie-breaking on equal pct_id must pick WP_012345679.1 (delta=1 from WP_012345678.1),
    // identical to OperonProximity.
    let q_chains = [
        ChainQuery {
            chain_id: 0,
            header: "101",
            residues: &qa,
        },
        ChainQuery {
            chain_id: 1,
            header: "102",
            residues: &qb,
        },
    ];
    let paired_best = synthesize_paired_msa_impl(
        &reader,
        &PairedMsaQuery {
            chains: &q_chains,
            min_centroid_pct_id: Percentage::new(50).expect("50"),
            max_clusters_per_chain: NonZeroU16::new(16).expect("16"),
            max_paired_rows: NonZeroU32::new(16).expect("16"),
            strategy: ParalogPairingStrategy::BestIdentity,
            header_format: MsaHeaderFormat::AccessionOnly,
            pass_mode: pvault_core::search::HomologSearchPassMode::TwoPassForced,
        },
    )?;
    assert_eq!(paired_best.slab.len(), 1);
    let hdr = paired_best.slab.row_header(0);
    assert!(
        hdr.contains("WP_012345679.1"),
        "Expected lazy tie-breaker to pick operon-proximal WP_012345679.1, got '{hdr}'"
    );
    Ok(())
}

#[test]
fn test_uniprot_mixed_radix_rollovers_namespaces_isoforms_pipes_and_no_underscore_collision() {
    // 1. Official 10-char TrEMBL rollover: A0A023ZZZ9 -> A0A024A000 (exact abs_diff == 1)
    let t0 = extract_accession_serial("A0A023ZZZ9").expect("A0A023ZZZ9");
    let t1 = extract_accession_serial("A0A024A000").expect("A0A024A000");
    assert_eq!(t0.namespace, AccessionSerialNamespace::UniProt10Trembl);
    assert_eq!(t1.namespace, AccessionSerialNamespace::UniProt10Trembl);
    assert_eq!(t0.distance(t1), Some(1));
    assert_eq!(t1.to_encoded_u64() - t0.to_encoded_u64(), 1);

    // 2. Official 6-char [OPQ] rollover: P00099 -> P000A0 (exact abs_diff == 1)
    let p0 = extract_accession_serial("P00099").expect("P00099");
    let p1 = extract_accession_serial("P000A0").expect("P000A0");
    assert_eq!(p0.namespace, AccessionSerialNamespace::UniProt6Opq);
    assert_eq!(p1.namespace, AccessionSerialNamespace::UniProt6Opq);
    assert_eq!(p0.distance(p1), Some(1));
    assert_eq!(p1.to_encoded_u64() - p0.to_encoded_u64(), 1);

    // 3. Official 6-char [A-NR-Z] rollovers: B0ZZZ9 -> B1A000 and N9ZZZ9 -> R0A000 (exact abs_diff == 1)
    let b0 = extract_accession_serial("B0ZZZ9").expect("B0ZZZ9");
    let b1 = extract_accession_serial("B1A000").expect("B1A000");
    assert_eq!(b0.namespace, AccessionSerialNamespace::UniProt6Standard);
    assert_eq!(b0.distance(b1), Some(1));
    let n9 = extract_accession_serial("N9ZZZ9").expect("N9ZZZ9");
    let r0 = extract_accession_serial("R0A000").expect("R0A000");
    assert_eq!(n9.distance(r0), Some(1));

    // 4. Disjoint namespaces NEVER collide or return Some(distance)
    assert_eq!(p0.distance(b0), None);
    assert_eq!(b0.distance(t0), None);
    let wp = extract_accession_serial("WP_012345678.1").expect("WP");
    assert_eq!(wp.namespace, AccessionSerialNamespace::NumericSerial);
    assert_eq!(wp.to_encoded_u64(), 12_345_678);
    assert_eq!(p0.distance(wp), None);
    let fb = resolve_operon_serial(Some(42), "UNPARSABLE_LABEL").expect("fallback");
    assert_eq!(fb.namespace, AccessionSerialNamespace::FallbackRank);
    assert_eq!(fb.distance(wp), None);
    assert_eq!(fb.to_encoded_u64(), 42);

    // 5. UniProt isoform stripping (-1, -2) & trailing-pipe NCBI headers (gb|AAA12345.1|)
    assert_eq!(
        extract_accession_serial("sp|P12345-2|FOO_ECOLI"),
        extract_accession_serial("P12345")
    );
    assert_eq!(
        extract_accession_serial("UniRef100_A0A023ZZZ9-1/1-200"),
        Some(t0)
    );
    let gb1 = extract_accession_serial("gb|AAA12345.1|").expect("gb1");
    let gb2 = extract_accession_serial("gi|999999|gb|AAA12346.1|").expect("gb2");
    assert_eq!(gb1.distance(gb2), Some(1));

    // 6. Elimination of false-positive `_<digits>` rule: P12345_1 vs Q99999_2 must NOT yield abs_diff == 1!
    let u1 = extract_accession_numeric_id("P12345_1").expect("P12345_1");
    let u2 = extract_accession_numeric_id("Q99999_2").expect("Q99999_2");
    assert!(
        u1.abs_diff(u2) > 100_000,
        "Unrelated genes P12345_1 vs Q99999_2 must never collide via _<digits>, got diff {}",
        u1.abs_diff(u2)
    );
    assert_eq!(extract_accession_numeric_id("UNPARSABLE_1"), None);
}

#[test]
fn test_operon_m3_chain_order_invariance_strategy_delta_and_bridged_component_rejection() {
    let cid = ClusterId::new(0).unwrap();
    let tid = TaxId::new(562).unwrap();

    // 1. Strategy max_rank_delta parity: gap 15 passes at default 20, fails at 10
    let pair_15 = [
        make_operon_cand(1, cid, 90, 100),
        make_operon_cand(2, cid, 88, 115),
    ];
    assert!(is_tuple_operon_proximal(
        &pair_15,
        DEFAULT_OPERON_MAX_RANK_DELTA
    ));
    assert!(!is_tuple_operon_proximal(&pair_15, 10));

    // 2. All 6 permutations of M=3 operon (A@100, B@106, C@112) with max_rank_delta = 10 must succeed identically
    let a = [
        make_operon_cand(10, cid, 90, 100),
        make_operon_cand(19, cid, 95, 500),
    ];
    let b = [
        make_operon_cand(20, cid, 88, 106),
        make_operon_cand(29, cid, 94, 700),
    ];
    let c = [
        make_operon_cand(30, cid, 86, 112),
        make_operon_cand(39, cid, 93, 900),
    ];
    let base: [&[ChainTaxCandidate]; 3] = [&a, &b, &c];
    let expected_ids = [10u32, 20, 30];
    let perms: [[usize; 3]; 6] = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    for perm in perms {
        let lists = [base[perm[0]], base[perm[1]], base[perm[2]]];
        let mut winning = WinningParalogSet::new(3);
        let mut ambiguous = AmbiguousSpeciesCsr::new(3);
        append_species_paralog_candidates(
            tid,
            &lists,
            ParalogPairingStrategy::OperonProximity {
                max_rank_delta: NonZeroU32::new(10).unwrap(),
            },
            None,
            &mut winning,
            &mut ambiguous,
        );
        assert_eq!(winning.species.len(), 1, "perm {perm:?} must find operon");
        assert!(ambiguous.is_empty());
        let tup = winning.tuple_slice(0);
        assert!(is_tuple_operon_proximal(tup, 10));
        for slot in 0..3 {
            assert_eq!(
                tup[slot].seq_id.get(),
                expected_ids[perm[slot]],
                "perm {perm:?} slot {slot} mismatch"
            );
        }
    }
}

#[test]
fn test_operon_bridged_component_rejection_and_cross_namespace_guard() {
    let cid = ClusterId::new(0).unwrap();
    let tid = TaxId::new(562).unwrap();

    // Bridged-component counterexample: A@100, B1@108, B2@116, C@124 with max_rank_delta = 10
    // Forms a single 10-connected pooled component, yet NO 3-tuple has all consecutive sorted gaps <= 10!
    // Must emit 0 operon tuples (falling back cleanly to candidate paralog enumeration).
    let br_a = [make_operon_cand(101, cid, 90, 100)];
    let br_b = [
        make_operon_cand(102, cid, 89, 108),
        make_operon_cand(103, cid, 88, 116),
    ];
    let br_c = [make_operon_cand(104, cid, 87, 124)];
    let br_lists: [&[ChainTaxCandidate]; 3] = [&br_a, &br_b, &br_c];
    let mut br_winning = WinningParalogSet::new(3);
    let mut br_ambiguous = AmbiguousSpeciesCsr::new(3);
    append_species_paralog_candidates(
        tid,
        &br_lists,
        ParalogPairingStrategy::OperonProximity {
            max_rank_delta: NonZeroU32::new(10).unwrap(),
        },
        None,
        &mut br_winning,
        &mut br_ambiguous,
    );
    assert!(
        br_winning.is_empty(),
        "Bridged component with gap 16 > 10 must emit 0 operon tuples"
    );
    assert_eq!(br_ambiguous.species.len(), 1);
    for t_idx in br_ambiguous.tuple_range(0) {
        assert!(!is_tuple_operon_proximal(
            br_ambiguous.tuple_slice(t_idx),
            10
        ));
    }

    // Cross-namespace non-collision in is_tuple_operon_proximal
    let mixed_ns = [
        ChainTaxCandidate {
            seq_id: SeqId::new(1).unwrap(),
            cluster_id: cid,
            pct_id: 90,
            operon_ns: Some(AccessionSerialNamespace::UniProt6Opq),
            acc_rank: 100,
        },
        ChainTaxCandidate {
            seq_id: SeqId::new(2).unwrap(),
            cluster_id: cid,
            pct_id: 90,
            operon_ns: Some(AccessionSerialNamespace::UniProt6Standard),
            acc_rank: 101,
        },
    ];
    assert!(!is_tuple_operon_proximal(&mixed_ns, 20));
    // Duplicate SeqId tuple must NEVER be classified as operon-proximal
    let dup_cand = make_operon_cand(77, cid, 95, 100);
    assert!(!is_tuple_operon_proximal(&[dup_cand, dup_cand], 20));
    let _ = AccessionSerial::new(AccessionSerialNamespace::UniProt6Opq, 100);
}

#[test]
fn test_inter_chain_pmi_zero_floor_rank1_cancellation_and_heterotrimer_0_2_interface() {
    // 1. Leave-pair-out rectangular APC unit verification:
    // (a) Single isolated true contact M[0, 0] = 0.8 in 4x4 zero-background block retains full 0.8 weight,
    //     while all 15 background pairs have exact 0.0 weight (no 0.05 floor!).
    let mut isolated = vec![0.0f32; 16];
    isolated[0] = 0.8;
    let w_iso = compute_leave_pair_out_apc_weights(&isolated, 4, 4);
    assert!((w_iso[0] - 0.8).abs() < 1e-6, "got {}", w_iso[0]);
    for &w in &w_iso[1..] {
        assert_eq!(w, 0.0, "Non-contact background weight must be exact 0.0");
    }

    // (b) Rank-1 phylogenetic background M[i, j] = u[i] * v[j] cancels to exact 0.0 everywhere
    let u = [0.2f32, 0.5, 0.3, 0.7];
    let v = [0.4f32, 0.6, 0.1, 0.9];
    let mut rank1 = Vec::with_capacity(16);
    for &ui in &u {
        for &vj in &v {
            rank1.push(ui * vj);
        }
    }
    let w_rank1 = compute_leave_pair_out_apc_weights(&rank1, 4, 4);
    for &w in &w_rank1 {
        assert!(
            w <= 1e-6,
            "Rank-1 phylogenetic background must cancel to 0.0, got {w}"
        );
    }

    // 2. Heterotrimer (Chain 0, Chain 1, Chain 2) where ONLY Chain 0 col 1 <-> Chain 2 col 0 co-evolves
    //    strictly as (K, D) or (E, R), while Chain 1 is completely invariant (`AAAA`).
    //    Adjacent-only (0,1)+(1,2) had zero signal; all-pairs (0,1)+(1,2)+(0,2) must score matched > mismatched
    //    with exact 0.0 weight on every non-contact background pair!
    let q0 = [Residue::M, Residue::K, Residue::V, Residue::L];
    let q1 = [Residue::A, Residue::A, Residue::A, Residue::A];
    let q2 = [Residue::D, Residue::G, Residue::S, Residue::Y];
    let chains = [
        ChainQuery {
            chain_id: 0,
            header: "101",
            residues: &q0,
        },
        ChainQuery {
            chain_id: 1,
            header: "102",
            residues: &q1,
        },
        ChainQuery {
            chain_id: 2,
            header: "103",
            residues: &q2,
        },
    ];
    let mut seeds = PairedMsaSlab::with_num_chains(3);
    for idx in 0..8u32 {
        let seq: &[u8] = if idx % 2 == 0 {
            b"MKVLAAAADGSY"
        } else {
            b"MEVLAAAARGSY"
        };
        let hdr = format!("t{idx}");
        let seq_start = seeds.buf.len();
        seeds.buf.extend_from_slice(seq);
        let hdr_start = seeds.buf.len();
        seeds.buf.extend_from_slice(hdr.as_bytes());
        seeds.member_seq_ids.push(SeqId::new(idx * 3).unwrap());
        seeds.member_seq_ids.push(SeqId::new(idx * 3 + 1).unwrap());
        seeds.member_seq_ids.push(SeqId::new(idx * 3 + 2).unwrap());
        seeds.row_chain_seq_ends.extend_from_slice(&[4, 8, 12]);
        seeds
            .push_checked_span(
                TaxId::new(200 + idx).unwrap(),
                Percentage::new(85).unwrap(),
                hdr_start,
                hdr.len(),
                seq_start,
                seq.len(),
            )
            .unwrap();
    }

    let model = InterChainPmiModel::from_seed_slab(&chains, &seeds);
    let block_weights = model.pair_block_weights();
    assert_eq!(
        block_weights.len(),
        3,
        "Heterotrimer must build all 3 unordered chain pairs (0,1), (1,2), (0,2)"
    );
    // Blocks (0,1) and (1,2) have invariant Chain 1 -> all exact 0.0 weights
    for &w in block_weights[0].iter().chain(block_weights[1].iter()) {
        assert_eq!(
            w, 0.0,
            "Invariant non-contact chain pairs must have exact 0.0 weight"
        );
    }
    // Block (0,2) has exactly 1 positive co-evolving contact and 15 exact 0.0 background pairs
    let pos_count = block_weights[2].iter().filter(|&&w| w > 0.5).count();
    let zero_count = block_weights[2].iter().filter(|&&w| w == 0.0).count();
    assert_eq!(pos_count, 1);
    assert_eq!(zero_count, 15);

    let mut cols_matched = Vec::new();
    let mut cols_mismatched = Vec::new();
    extract_reference_column_residues(b"MEVLAAAARGSY", 12, &mut cols_matched);
    extract_reference_column_residues(b"MEVLAAAADGSY", 12, &mut cols_mismatched);
    let s_match = model.score_concatenated_row(&cols_matched);
    let s_mismatch = model.score_concatenated_row(&cols_mismatched);
    assert!(
        s_match > s_mismatch,
        "Heterotrimer 0<->2 co-evolving pair ({s_match}) must outscore anti-correlated pair ({s_mismatch})"
    );
}
