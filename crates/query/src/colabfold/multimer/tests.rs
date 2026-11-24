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

const CLADE_PURITY_BASE_NODES: &str = "\
1\t|\t1\t|\tno rank\t|
131567\t|\t1\t|\tclade\t|
2\t|\t131567\t|\tdomain\t|
2157\t|\t131567\t|\tdomain\t|
2759\t|\t131567\t|\tdomain\t|
10239\t|\t1\t|\tsuperkingdom\t|
28384\t|\t1\t|\tno rank\t|
81077\t|\t28384\t|\tno rank\t|
32630\t|\t81077\t|\tspecies\t|
29278\t|\t28384\t|\tspecies\t|
32644\t|\t1\t|\tspecies\t|
33208\t|\t2759\t|\tkingdom\t|
6073\t|\t33208\t|\tphylum\t|
7711\t|\t33208\t|\tphylum\t|
6656\t|\t33208\t|\tphylum\t|
6231\t|\t33208\t|\tphylum\t|
33090\t|\t2759\t|\tkingdom\t|
35493\t|\t33090\t|\tphylum\t|
1224\t|\t2\t|\tphylum\t|
200783\t|\t2\t|\tphylum\t|
562\t|\t1224\t|\tspecies\t|
9606\t|\t7711\t|\tspecies\t|
10090\t|\t7711\t|\tspecies\t|
6100\t|\t6073\t|\tspecies\t|
7227\t|\t6656\t|\tspecies\t|
6239\t|\t6231\t|\tspecies\t|
3702\t|\t35493\t|\tspecies\t|
";

const CLADE_PURITY_BASE_NAMES: &str = "\
1\t|\troot\t|\t\t|\tscientific name\t|
131567\t|\tcellular organisms\t|\t\t|\tscientific name\t|
2\t|\tBacteria\t|\t\t|\tscientific name\t|
2157\t|\tArchaea\t|\t\t|\tscientific name\t|
2759\t|\tEukaryota\t|\t\t|\tscientific name\t|
10239\t|\tViruses\t|\t\t|\tscientific name\t|
28384\t|\tother sequences\t|\t\t|\tscientific name\t|
81077\t|\tartificial sequences\t|\t\t|\tscientific name\t|
32630\t|\tsynthetic construct\t|\t\t|\tscientific name\t|
29278\t|\tExpression vector pET\t|\t\t|\tscientific name\t|
32644\t|\tunidentified\t|\t\t|\tscientific name\t|
33208\t|\tMetazoa\t|\t\t|\tscientific name\t|
6073\t|\tCnidaria\t|\t\t|\tscientific name\t|
7711\t|\tChordata\t|\t\t|\tscientific name\t|
6656\t|\tArthropoda\t|\t\t|\tscientific name\t|
6231\t|\tNematoda\t|\t\t|\tscientific name\t|
33090\t|\tViridiplantae\t|\t\t|\tscientific name\t|
35493\t|\tStreptophyta\t|\t\t|\tscientific name\t|
1224\t|\tPseudomonadota\t|\t\t|\tscientific name\t|
200783\t|\tAquificota\t|\t\t|\tscientific name\t|
562\t|\tEscherichia coli\t|\t\t|\tscientific name\t|
9606\t|\tHomo sapiens\t|\t\t|\tscientific name\t|
10090\t|\tMus musculus\t|\t\t|\tscientific name\t|
6100\t|\tAequorea victoria\t|\t\t|\tscientific name\t|
7227\t|\tDrosophila melanogaster\t|\t\t|\tscientific name\t|
6239\t|\tCaenorhabditis elegans\t|\t\t|\tscientific name\t|
3702\t|\tArabidopsis thaliana\t|\t\t|\tscientific name\t|
";

fn append_synthetic_tax_batch(
    nodes: &mut String,
    names: &mut String,
    base_tid: u32,
    count: u32,
    parent_tid: u32,
    rank: &str,
    prefix: &str,
) {
    use std::fmt::Write as _;
    for i in 0..count {
        let tid = base_tid + i;
        let _ = writeln!(nodes, "{tid}\t|\t{parent_tid}\t|\t{rank}\t|");
        let _ = writeln!(names, "{tid}\t|\t{prefix}{i}\t|\t\t|\tscientific name\t|");
    }
}

fn build_clade_purity_test_pvtax(
    dir: &std::path::Path,
) -> std::sync::Arc<pvault_storage::taxonomy::TaxPvtaxView> {
    use pvault_storage::taxonomy::{TaxPvtaxBuilder, TaxPvtaxView, TaxonomyInputSource};

    let mut nodes = String::from(CLADE_PURITY_BASE_NODES);
    let mut names = String::from(CLADE_PURITY_BASE_NAMES);
    append_synthetic_tax_batch(
        &mut nodes,
        &mut names,
        50_000,
        500,
        6073,
        "species",
        "Cnidaria sp",
    );
    append_synthetic_tax_batch(
        &mut nodes,
        &mut names,
        60_000,
        500,
        7711,
        "species",
        "Chordata sp",
    );
    append_synthetic_tax_batch(
        &mut nodes,
        &mut names,
        70_000,
        5_100,
        1224,
        "species",
        "Bacteria sp",
    );
    append_synthetic_tax_batch(
        &mut nodes, &mut names, 80_000, 30, 1224, "genus", "BacGenus",
    );
    append_synthetic_tax_batch(
        &mut nodes,
        &mut names,
        85_000,
        20,
        2759,
        "species",
        "Protist sp",
    );
    append_synthetic_tax_batch(
        &mut nodes,
        &mut names,
        86_000,
        20,
        33208,
        "species",
        "Metazoa sp",
    );

    let taxdump = dir.join("taxdump");
    std::fs::create_dir_all(&taxdump).expect("mkdir taxdump");
    std::fs::write(taxdump.join("nodes.dmp"), nodes).expect("nodes.dmp");
    std::fs::write(taxdump.join("names.dmp"), names).expect("names.dmp");
    let pvtax_path = dir.join("tax.pvtax");
    let src = TaxonomyInputSource::detect(&taxdump).expect("detect");
    TaxPvtaxBuilder::build_to_file(&src, &pvtax_path, "2026_03").expect("build pvtax");
    std::sync::Arc::new(
        TaxPvtaxView::open(
            &pvtax_path,
            pvault_storage::format::IntegrityPolicy::VerifyAllCrc32c,
        )
        .expect("open pvtax"),
    )
}

#[test]
fn test_clade_purity_layer1_boundaries_and_monotonicity() {
    use super::clade_purity::{
        ChainTaxonCladeProfile, CladeProjectionCache, TAX_ID_OTHER_SEQUENCES_ROOT,
        TAX_ID_SYNTHETIC_CONSTRUCT, TAX_ID_UNIDENTIFIED, TaxonCladeSupport,
    };

    let tmp = tempfile::tempdir().expect("tempdir");
    let pvtax = build_clade_purity_test_pvtax(tmp.path());
    let mut cache = CladeProjectionCache::new(Some(&pvtax));

    let tid = |v: u32| TaxId::new(v).expect("nz");
    let mouse = tid(10090);
    let ecoli = tid(562);
    let vector_pet = tid(29278);

    // 1. Synthetic/vector exclusion (both with and without pvtax)
    let unavail = ChainTaxonCladeProfile::unavailable();
    assert_eq!(
        unavail.classify_with_cache(None, &mut cache, tid(TAX_ID_SYNTHETIC_CONSTRUCT)),
        TaxonCladeSupport::SyntheticOrVectorTaxon
    );
    assert_eq!(
        unavail.classify_with_cache(None, &mut cache, tid(TAX_ID_UNIDENTIFIED)),
        TaxonCladeSupport::SyntheticOrVectorTaxon
    );
    assert_eq!(
        unavail.classify_with_cache(None, &mut cache, tid(TAX_ID_OTHER_SEQUENCES_ROOT)),
        TaxonCladeSupport::SyntheticOrVectorTaxon
    );
    assert_eq!(
        unavail.classify_with_cache(None, &mut cache, mouse),
        TaxonCladeSupport::TaxonomyUnavailable
    );
    assert!(
        unavail
            .classify_with_cache(None, &mut cache, mouse)
            .is_permitted()
    );
    assert_eq!(
        unavail.classify_with_cache(Some(&pvtax), &mut cache, vector_pet),
        TaxonCladeSupport::SyntheticOrVectorTaxon
    );

    // 2. Active N_c = 9 vs N_c = 10 mono-clade singleton threshold (non-vacuous lower bound)
    let mut cni_9_plus_mouse: Vec<TaxId> = (50_000..50_008).map(tid).collect();
    cni_9_plus_mouse.push(mouse);
    cni_9_plus_mouse.sort_unstable();
    let prof_9 = ChainTaxonCladeProfile::from_admitted_sorted_taxa(
        Some(&pvtax),
        &cni_9_plus_mouse,
        &mut cache,
    );
    assert_eq!(
        prof_9.classify_with_cache(Some(&pvtax), &mut cache, mouse),
        TaxonCladeSupport::CongruentClade
    );

    let mut cni_10_plus_mouse: Vec<TaxId> = (50_000..50_009).map(tid).collect();
    cni_10_plus_mouse.push(mouse);
    cni_10_plus_mouse.sort_unstable();
    let prof_10 = ChainTaxonCladeProfile::from_admitted_sorted_taxa(
        Some(&pvtax),
        &cni_10_plus_mouse,
        &mut cache,
    );
    assert!(matches!(
        prof_10.classify_with_cache(Some(&pvtax), &mut cache, mouse),
        TaxonCladeSupport::IsolatedOutlierTaxon {
            dominant_clade_tax_id,
            outlier_clade_fraction,
        } if dominant_clade_tax_id == tid(6073) && (outlier_clade_fraction - 0.1).abs() < 1e-5
    ));

    // 3. Small multi-phylum Swiss-Prot cluster (15 Chordata + 1 Drosophila + 1 C. elegans) preserved
    let mut sprot_17: Vec<TaxId> = (60_000..60_015).map(tid).collect();
    sprot_17.push(tid(7227));
    sprot_17.push(tid(6239));
    sprot_17.sort_unstable();
    let prof_17 =
        ChainTaxonCladeProfile::from_admitted_sorted_taxa(Some(&pvtax), &sprot_17, &mut cache);
    assert_eq!(
        prof_17.classify_with_cache(Some(&pvtax), &mut cache, tid(7227)),
        TaxonCladeSupport::CongruentClade
    );
    assert_eq!(
        prof_17.classify_with_cache(Some(&pvtax), &mut cache, tid(6239)),
        TaxonCladeSupport::CongruentClade
    );

    // 4. Deep-tail monotonicity across n = 2 -> 3 at N_c >= 101
    let mut deep_2_bac: Vec<TaxId> = (60_000..60_100).map(tid).collect();
    deep_2_bac.push(tid(70_000));
    deep_2_bac.push(ecoli);
    deep_2_bac.sort_unstable();
    let prof_deep_2 =
        ChainTaxonCladeProfile::from_admitted_sorted_taxa(Some(&pvtax), &deep_2_bac, &mut cache);
    assert!(
        !prof_deep_2
            .classify_with_cache(Some(&pvtax), &mut cache, ecoli)
            .is_permitted()
    );
    deep_2_bac.push(tid(70_001));
    deep_2_bac.sort_unstable();
    let prof_deep_3 =
        ChainTaxonCladeProfile::from_admitted_sorted_taxa(Some(&pvtax), &deep_2_bac, &mut cache);
    assert_eq!(
        prof_deep_3.classify_with_cache(Some(&pvtax), &mut cache, ecoli),
        TaxonCladeSupport::CongruentClade
    );
}

#[test]
fn test_clade_purity_directional_subtree_mass_ancestor_congruence_and_lca() {
    use super::clade_purity::{ChainTaxonCladeProfile, CladeProjectionCache, TaxonCladeSupport};

    let tmp = tempfile::tempdir().expect("tempdir");
    let pvtax = build_clade_purity_test_pvtax(tmp.path());
    let mut cache = CladeProjectionCache::new(Some(&pvtax));
    let tid = |v: u32| TaxId::new(v).expect("nz");
    let gfp_sp = tid(6100);
    let ecoli = tid(562);

    let mut mixed_anc: Vec<TaxId> = (60_000..60_096).map(tid).collect();
    mixed_anc.extend((85_000..85_003).map(tid));
    mixed_anc.extend((86_000..86_003).map(tid));
    mixed_anc.push(gfp_sp);
    mixed_anc.sort_unstable();
    let prof_anc =
        ChainTaxonCladeProfile::from_admitted_sorted_taxa(Some(&pvtax), &mixed_anc, &mut cache);
    assert_eq!(
        prof_anc.classify_with_cache(Some(&pvtax), &mut cache, tid(33208)),
        TaxonCladeSupport::CongruentClade,
        "Ancestral Kingdom Metazoa inside Chordata cluster must be CongruentClade"
    );
    assert_eq!(
        prof_anc.classify_with_cache(Some(&pvtax), &mut cache, tid(2759)),
        TaxonCladeSupport::CongruentClade,
        "Ancestral Domain Eukaryota inside Chordata cluster must be CongruentClade"
    );
    assert!(
        !prof_anc
            .classify_with_cache(Some(&pvtax), &mut cache, gfp_sp)
            .is_permitted(),
        "Basal Eukaryota/Metazoa fallback taxa must NOT inflate directional subtree mass of Cnidaria"
    );

    let chord_60: Vec<TaxId> = (60_000..60_060).map(tid).collect();
    let bac_lcas_25: Vec<TaxId> = (80_000..80_025).map(tid).collect();
    let prof_lca = ChainTaxonCladeProfile::from_species_and_lca_taxa(
        Some(&pvtax),
        &chord_60,
        &bac_lcas_25,
        &mut cache,
    );
    assert_eq!(
        prof_lca.classify_with_cache(Some(&pvtax), &mut cache, ecoli),
        TaxonCladeSupport::CongruentClade,
        "25 bacterial Genus LCAs must credit Bacteria clade mass and pass Layer 1"
    );
}

#[test]
fn test_clade_purity_layer2_discordance_and_prokaryotic_database_skew_safety() {
    use super::clade_purity::{
        ChainTaxonCladeProfile, CladeProjectionCache, CrossChainDiscordanceMatrix,
    };

    let tmp = tempfile::tempdir().expect("tempdir");
    let pvtax = build_clade_purity_test_pvtax(tmp.path());
    let mut cache = CladeProjectionCache::new(Some(&pvtax));
    let tid = |v: u32| TaxId::new(v).expect("nz");
    let chord_anchor = cache
        .resolve_major_clade(&pvtax, tid(10090))
        .expect("Chordata anchor");
    let bac_anchor = cache
        .resolve_major_clade(&pvtax, tid(562))
        .expect("Bacteria anchor");

    // 1. Multi-host transgenic contamination: GFP (492 Cnidaria + 8 Chordata [1.6%]) vs LYSC (500 Chordata)
    let mut gfp_taxa: Vec<TaxId> = (50_000..50_492).map(tid).collect();
    gfp_taxa.extend((60_000..60_008).map(tid));
    gfp_taxa.sort_unstable();
    let lysc_taxa: Vec<TaxId> = (60_000..60_500).map(tid).collect();
    let gfp_prof =
        ChainTaxonCladeProfile::from_admitted_sorted_taxa(Some(&pvtax), &gfp_taxa, &mut cache);
    let lysc_prof =
        ChainTaxonCladeProfile::from_admitted_sorted_taxa(Some(&pvtax), &lysc_taxa, &mut cache);
    let disc_gfp =
        CrossChainDiscordanceMatrix::from_profiles(&[gfp_prof.clone(), lysc_prof.clone()]);
    assert!(disc_gfp.any_discordant());
    assert_ne!(disc_gfp.partner_mask(0) & (1u16 << 1), 0);
    assert!(
        !gfp_prof.classify_anchor_layer2(chord_anchor).is_permitted(),
        "8 transgenic Chordata species (1.6% <= 16) in Cnidaria GFP must be rejected by Layer 2"
    );
    assert!(
        lysc_prof
            .classify_anchor_layer2(chord_anchor)
            .is_permitted()
    );

    // 2. Multi-host expression-vector contamination: P53 (496 Chordata + 4 Bacteria [0.8%]) vs MBP (500 Bacteria)
    let mut p53_taxa: Vec<TaxId> = (60_000..60_496).map(tid).collect();
    p53_taxa.extend((70_000..70_004).map(tid));
    p53_taxa.sort_unstable();
    let mbp_taxa: Vec<TaxId> = (70_000..70_500).map(tid).collect();
    let p53_prof =
        ChainTaxonCladeProfile::from_admitted_sorted_taxa(Some(&pvtax), &p53_taxa, &mut cache);
    let mbp_prof =
        ChainTaxonCladeProfile::from_admitted_sorted_taxa(Some(&pvtax), &mbp_taxa, &mut cache);
    let disc_p53 = CrossChainDiscordanceMatrix::from_profiles(&[p53_prof.clone(), mbp_prof]);
    assert!(disc_p53.any_discordant());
    assert!(
        !p53_prof.classify_anchor_layer2(bac_anchor).is_permitted(),
        "4 recombinant Bacteria hosts (0.8% <= 16) in Chordata P53 must be rejected by Layer 2"
    );

    // 3. Asymmetric prokaryotic-vs-eukaryotic database skew (HSP70 + BAG1):
    //    Chain A: 5,000 Bacteria + 50 Chordata (0.99% < 2%, YET n = 50 > 16!)
    //    Chain B: 200 Chordata + 0 Bacteria
    //    MUST preserve 100% of Chordata pairs!
    let mut hsp70_taxa: Vec<TaxId> = (70_000..75_000).map(tid).collect();
    hsp70_taxa.extend((60_000..60_050).map(tid));
    hsp70_taxa.sort_unstable();
    let bag1_taxa: Vec<TaxId> = (60_000..60_200).map(tid).collect();
    let hsp70_prof =
        ChainTaxonCladeProfile::from_admitted_sorted_taxa(Some(&pvtax), &hsp70_taxa, &mut cache);
    let bag1_prof =
        ChainTaxonCladeProfile::from_admitted_sorted_taxa(Some(&pvtax), &bag1_taxa, &mut cache);
    assert!(
        hsp70_prof
            .classify_anchor_layer2(chord_anchor)
            .is_permitted(),
        "50 genuine Chordata species inside 5,000-Bacteria HSP70 superfamily must NOT be rejected by Layer 2"
    );
    assert!(
        bag1_prof
            .classify_anchor_layer2(chord_anchor)
            .is_permitted()
    );

    // 4. Concordant universal ribosomal complex (5,000 Bacteria + 100 Chordata on both chains):
    //    any_discordant == false -> zero overhead fast path!
    let disc_ribo = CrossChainDiscordanceMatrix::from_profiles(&[hsp70_prof.clone(), hsp70_prof]);
    assert!(
        !disc_ribo.any_discordant(),
        "Concordant universal multi-kingdom complex must report any_discordant == false"
    );
}
