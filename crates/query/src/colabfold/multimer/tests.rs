use super::super::{MsaHeaderFormat, PairedMsaQuery, ParalogPairingStrategy, VaultReader};
use super::pairing::{
    AccessionSerial, AccessionSerialNamespace, AmbiguousSpeciesCsr, ChainTaxCandidate,
    DEFAULT_OPERON_MAX_RANK_DELTA, OperonTaxonomyEligibility, SpeciesPairingCtx, WinningParalogSet,
    append_species_paralog_candidates, append_winning_paralog_tuple,
    classify_operon_taxonomy_eligibility, extract_accession_numeric_id, extract_accession_serial,
    is_tuple_operon_proximal, resolve_operon_numeric_id, resolve_operon_serial,
};
use super::pmi_decode::{
    InterChainPmiModel, compute_leave_pair_out_apc_weights, extract_reference_column_residues,
    score_projected_a3m_blosum62_bsr,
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
        mem_cov: 100,
        host_span_class: super::pairing::CandidateHostSpanClass::NativeOrFullHost,
        operon_ns: Some(AccessionSerialNamespace::RefSeqNp),
        acc_rank,
    }
}

fn prok_ctx(strategy: ParalogPairingStrategy) -> SpeciesPairingCtx<'static> {
    SpeciesPairingCtx {
        strategy,
        operon_gate: OperonTaxonomyEligibility::ProkaryoticConfirmed,
        lazy_meta: None,
    }
}

fn euk_ctx(strategy: ParalogPairingStrategy) -> SpeciesPairingCtx<'static> {
    SpeciesPairingCtx {
        strategy,
        operon_gate: OperonTaxonomyEligibility::NonProkaryoticForbidden,
        lazy_meta: None,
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
        prok_ctx(ParalogPairingStrategy::OperonProximity {
            max_rank_delta: NonZeroU32::new(10).unwrap(),
        }),
        &mut winning,
    );

    assert_eq!(winning.species.len(), 1);
    let tuple = winning.tuple_slice(0);
    assert_eq!(tuple[0].unwrap().seq_id.get(), 10);
    assert_eq!(tuple[1].unwrap().seq_id.get(), 11);
    assert_eq!(
        tuple[2].unwrap().seq_id.get(),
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
        prok_ctx(ParalogPairingStrategy::BestIdentity),
        &mut winning,
    );

    assert_eq!(winning.species.len(), 1);
    let tuple = winning.tuple_slice(0);
    assert_eq!(tuple[0].unwrap().seq_id.get(), 1);
    assert_eq!(tuple[1].unwrap().seq_id.get(), 3);
    assert_eq!(tuple[2].unwrap().seq_id.get(), 4);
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
        prok_ctx(ParalogPairingStrategy::OperonProximity {
            max_rank_delta: NonZeroU32::new(10).unwrap(),
        }),
        &mut winning,
        &mut ambiguous,
    );
    assert_eq!(winning.species.len(), 2, "Must emit both disjoint operons");
    assert!(ambiguous.is_empty());
    assert_eq!(winning.tuple_slice(0)[0].unwrap().seq_id.get(), 10);
    assert_eq!(winning.tuple_slice(0)[1].unwrap().seq_id.get(), 11);
    assert_eq!(winning.tuple_slice(1)[0].unwrap().seq_id.get(), 20);
    assert_eq!(winning.tuple_slice(1)[1].unwrap().seq_id.get(), 21);

    // Eukaryotic species (NonProkaryoticForbidden) even with adjacent chromosomal ranks (100, 101)
    // must NEVER trigger operon extraction and must fall back cleanly to BestIdentity!
    let tid_euk = TaxId::new(9606).unwrap();
    let euk_c0 = [
        make_operon_cand(30, cid, 91, 100),
        make_operon_cand(32, cid, 80, 500),
    ];
    let euk_c1 = [
        make_operon_cand(31, cid, 89, 101),
        make_operon_cand(33, cid, 95, 9_000),
    ];
    let euk_lists: [&[ChainTaxCandidate]; 2] = [&euk_c0, &euk_c1];
    append_species_paralog_candidates(
        tid_euk,
        &euk_lists,
        euk_ctx(ParalogPairingStrategy::OperonProximity {
            max_rank_delta: NonZeroU32::new(10).unwrap(),
        }),
        &mut winning,
        &mut ambiguous,
    );
    assert_eq!(
        winning.species.len(),
        2,
        "Eukaryote with multiple paralogs must fall back to BestIdentity/ambiguous rather than operon-extracting (30,31)"
    );
    assert_eq!(ambiguous.species.len(), 1);
    let euk_primary = ambiguous.tuple_slice(0);
    assert_eq!(euk_primary[0].unwrap().seq_id.get(), 30);
    assert_eq!(
        euk_primary[1].unwrap().seq_id.get(),
        33,
        "Eukaryote fallback must choose highest-identity SeqId(33) (95%), not operon-adjacent SeqId(31) (89%)"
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

    // 64 unambiguous seed rows (`MIN_PMI_SEED_ROWS = 64`) where Chain A col 1 and Chain B col 0
    // co-evolve strictly as (K, D) or (E, R).
    let mut seeds = PairedMsaSlab::with_num_chains(2);
    for idx in 0..64u32 {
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
        seeds
            .member_seq_ids
            .push(Some(SeqId::new(idx * 2).unwrap()));
        seeds
            .member_seq_ids
            .push(Some(SeqId::new(idx * 2 + 1).unwrap()));
        seeds.row_chain_seq_ends.extend_from_slice(&[4, 8]);
        seeds
            .push_checked_span(super::super::PairedRowSpanInput {
                tax_id: TaxId::new(100 + idx).unwrap(),
                mean_pct_id: Percentage::new(85).unwrap(),
                present_chains: 2,
                present_chain_mask: 0b11,
                header_start: hdr_start,
                header_len: hdr.len(),
                seq_start,
                seq_len: seq.len(),
            })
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

fn assert_operon_fail_closed_without_pvtax(
    vault_path: &std::path::Path,
    qa: &[Residue],
    qb: &[Residue],
) -> anyhow::Result<()> {
    use super::{MultimerChainTaxInput, count_paired_species_and_operons_from_hits};
    use pvault_storage::backend::LocalMmapStorage;

    let reader_no_tax = VaultReader::open(LocalMmapStorage::open(vault_path)?)?;
    let ha = reader_no_tax.search_homologous_clusters(qa, 50, None);
    let hb = reader_no_tax.search_homologous_clusters(qb, 50, None);
    let inp = [
        MultimerChainTaxInput {
            header: "101",
            query_len: u16::try_from(qa.len())?,
            hits: &ha,
        },
        MultimerChainTaxInput {
            header: "102",
            query_len: u16::try_from(qb.len())?,
            hits: &hb,
        },
    ];
    let s = count_paired_species_and_operons_from_hits(
        &reader_no_tax,
        &inp,
        ParalogPairingStrategy::OperonProximity {
            max_rank_delta: NonZeroU32::new(10).expect("10"),
        },
    );
    assert_eq!((s.paired_species_count, s.operon_pair_count), (1, 0));
    Ok(())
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
    // Authentic 1-aa-divergent chromosomal homologs so per-chain ungapped dedup retains the
    // paired species while both Chain-B paralogs retain identical pct_id to trigger operon tie-break.
    let hom_a = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEIQAPILSRVGDGTQDNLSGAEKAVQVKVK";
    let hom_b = "MDGSGTGSRSGVESLPITFLLPHEKAAKPLDLKLPNLKLRIIAIKILNRRKIKNMEMEEK";
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID FamA\n\
         #=GS NP_414542.1 DE TaxID=562\nNP_414542.1 {hom_a}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID FamB\n\
         #=GS NP_499999.1 DE TaxID=562\nNP_499999.1 {hom_b}\n\
         #=GS NP_414543.1 DE TaxID=562\nNP_414543.1 {hom_b}\n//\n"
    );
    let tmp = tempfile::tempdir()?;
    let vault_path = tmp.path().join("best_id_lazy.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    writer.finish(&vault_path)?;

    // Without tax.pvtax attached, B2 fail-closed (`TaxonomyRequiredForOperon`) must emit 0 operons!
    let qa: Vec<Residue> = seq_a.bytes().filter_map(Residue::from_ascii).collect();
    let qb: Vec<Residue> = seq_b.bytes().filter_map(Residue::from_ascii).collect();
    assert_operon_fail_closed_without_pvtax(&vault_path, &qa, &qb)?;

    // Attach companion tax.pvtax (confirming TaxID 562 = E. coli Bacteria): operon pairing activates!
    let _pvtax = build_clade_purity_test_pvtax(tmp.path());
    let reader = VaultReader::open(LocalMmapStorage::open(&vault_path)?)?;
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

    // Lazy tie-breaking on equal pct_id must pick chromosomal NP_414543.1 (delta=1 from NP_414542.1),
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
        super::super::PairedMsaSynthesisOptions::default(),
    )?;
    assert_eq!(paired_best.slab.len(), 1);
    let hdr = paired_best.slab.row_header(0);
    assert!(
        hdr.contains("NP_414543.1"),
        "Expected lazy tie-breaker to pick chromosomal operon-proximal NP_414543.1, got '{hdr}'"
    );
    Ok(())
}

#[test]
fn test_uniprot_mixed_radix_rollovers_namespaces_isoforms_pipes_and_crit07_exclusions() {
    // 1. Official 10-char TrEMBL rollover: A0A023ZZZ9 -> A0A024A000 (exact abs_diff == 1)
    let t0 = extract_accession_serial("A0A023ZZZ9").expect("A0A023ZZZ9");
    let t1 = extract_accession_serial("A0A024A000").expect("A0A024A000");
    assert_eq!(t0.namespace, AccessionSerialNamespace::UniProt10Trembl);
    assert_eq!(t1.namespace, AccessionSerialNamespace::UniProt10Trembl);
    assert_eq!(t0.distance(t1), Some(1));
    assert_eq!(t1.to_encoded_u64() - t0.to_encoded_u64(), 1);

    // 2. Official 6-char [A-NR-Z] rollovers: B0ZZZ9 -> B1A000 and N9ZZZ9 -> R0A000 (exact abs_diff == 1)
    let b0 = extract_accession_serial("B0ZZZ9").expect("B0ZZZ9");
    let b1 = extract_accession_serial("B1A000").expect("B1A000");
    assert_eq!(b0.namespace, AccessionSerialNamespace::UniProt6Standard);
    assert_eq!(b0.distance(b1), Some(1));
    let n9 = extract_accession_serial("N9ZZZ9").expect("N9ZZZ9");
    let r0 = extract_accession_serial("R0A000").expect("R0A000");
    assert_eq!(n9.distance(r0), Some(1));

    // 3. Authentic RefSeq chromosomal NP_ and YP_ namespaces (disjoint from each other)
    let np1 = extract_accession_serial("ref|NP_414542.1|").expect("NP_1");
    let np2 = extract_accession_serial("NP_414543.1").expect("NP_2");
    assert_eq!(np1.namespace, AccessionSerialNamespace::RefSeqNp);
    assert_eq!(np1.distance(np2), Some(1));
    assert_eq!(np2.to_encoded_u64() - np1.to_encoded_u64(), 1);
    let yp1 = extract_accession_serial("YP_414542.1").expect("YP_1");
    let yp2 = extract_accession_serial("YP_414543.1").expect("YP_2");
    assert_eq!(yp1.namespace, AccessionSerialNamespace::RefSeqYp);
    assert_eq!(yp1.distance(yp2), Some(1));
    assert_eq!(np1.distance(yp1), None);
    assert!(
        np1.to_encoded_u64().abs_diff(yp1.to_encoded_u64()) > (1u64 << 55),
        "NP_ and YP_ must remain separated by >= 2^56 - 2^45 in to_encoded_u64"
    );
    // Overflow beyond 2^45 rejected to preserve >= 2^56 - 2^45 cross-namespace gap
    assert_eq!(extract_accession_serial("NP_35184372088832"), None);
    assert_eq!(extract_accession_serial("NP_72057594037927935"), None);

    // 4. INSDC 3+5 and 3+7 chromosomal protein IDs (cross-prefix safe + rollover exact)
    let gb1 = extract_accession_serial("gb|AAA12345.1|").expect("gb1");
    let gb2 = extract_accession_serial("gi|999999|gb|AAA12346.1|").expect("gb2");
    assert_eq!(gb1.namespace, AccessionSerialNamespace::Insdc3Plus5);
    assert_eq!(gb1.distance(gb2), Some(1));
    let roll0 = extract_accession_serial("AAA99999").expect("AAA99999");
    let roll1 = extract_accession_serial("AAB00000").expect("AAB00000");
    assert_eq!(roll0.distance(roll1), Some(1));
    let other_pfx = extract_accession_serial("BBB12346").expect("BBB12346");
    assert!(gb1.distance(other_pfx).expect("same ns") > 1_000_000);
    let wgs1 = extract_accession_serial("KAA1234567.1").expect("wgs1");
    let wgs2 = extract_accession_serial("KAA1234568.1").expect("wgs2");
    assert_eq!(wgs1.namespace, AccessionSerialNamespace::Insdc3Plus7);
    assert_eq!(wgs1.distance(wgs2), Some(1));
    assert_eq!(gb1.distance(wgs1), None);

    // 5. CRIT-07 Explicit Exclusions: WP_, UPI, UniProt6Opq ([OPQ]), XP_, AP_, ZP_, FallbackRank, PF00001
    for excluded in [
        "WP_012345678.1",
        "ref|WP_012345679.1|",
        "UniRef100_WP_012345678",
        "UPI0001234567",
        "UniRef100_UPI0001234567",
        "P12345",
        "sp|P12345|HIS1_ECOLI",
        "sp|P12345-2|FOO_ECOLI",
        "P12345_1",
        "Q9Y6K9",
        "O00123",
        "UniRef90_P12350",
        "XP_012345678.1",
        "AP_000001.1",
        "ZP_000001.1",
        "PF00001",
        "12345",
        "UNPARSABLE_1",
        "UNPARSABLE_LABEL",
    ] {
        assert_eq!(
            extract_accession_serial(excluded),
            None,
            "CRIT-07: non-chromosomal accession '{excluded}' must return None"
        );
        assert_eq!(
            resolve_operon_serial(Some(42), excluded),
            None,
            "CRIT-07: resolve_operon_serial must NEVER fall back to accession_rank for '{excluded}'"
        );
        assert_eq!(
            resolve_operon_numeric_id(Some(42), excluded),
            None,
            "CRIT-07: resolve_operon_numeric_id must NEVER fall back to accession_rank for '{excluded}'"
        );
    }

    // 6. Disjoint authentic chromosomal namespaces NEVER collide
    assert_eq!(b0.distance(t0), None);
    assert_eq!(t0.distance(np1), None);
    assert_eq!(
        extract_accession_serial("UniRef100_A0A023ZZZ9-1/1-200"),
        Some(t0)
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
        DEFAULT_OPERON_MAX_RANK_DELTA.get()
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
            prok_ctx(ParalogPairingStrategy::OperonProximity {
                max_rank_delta: NonZeroU32::new(10).unwrap(),
            }),
            &mut winning,
            &mut ambiguous,
        );
        assert_eq!(winning.species.len(), 1, "perm {perm:?} must find operon");
        assert!(ambiguous.is_empty());
        let tup: Vec<ChainTaxCandidate> = winning
            .tuple_slice(0)
            .iter()
            .map(|c| c.expect("present"))
            .collect();
        assert!(is_tuple_operon_proximal(&tup, 10));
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
        prok_ctx(ParalogPairingStrategy::OperonProximity {
            max_rank_delta: NonZeroU32::new(10).unwrap(),
        }),
        &mut br_winning,
        &mut br_ambiguous,
    );
    assert!(
        br_winning.is_empty(),
        "Bridged component with gap 16 > 10 must emit 0 operon tuples"
    );
    assert_eq!(br_ambiguous.species.len(), 1);
    for t_idx in br_ambiguous.tuple_range(0) {
        let dense: Vec<ChainTaxCandidate> = br_ambiguous
            .tuple_slice(t_idx)
            .iter()
            .map(|c| c.expect("present"))
            .collect();
        assert!(!is_tuple_operon_proximal(&dense, 10));
    }

    // Cross-namespace non-collision in is_tuple_operon_proximal
    let mixed_ns = [
        ChainTaxCandidate {
            seq_id: SeqId::new(1).unwrap(),
            cluster_id: cid,
            pct_id: 90,
            mem_cov: 100,
            host_span_class: super::pairing::CandidateHostSpanClass::NativeOrFullHost,
            operon_ns: Some(AccessionSerialNamespace::RefSeqNp),
            acc_rank: 100,
        },
        ChainTaxCandidate {
            seq_id: SeqId::new(2).unwrap(),
            cluster_id: cid,
            pct_id: 90,
            mem_cov: 100,
            host_span_class: super::pairing::CandidateHostSpanClass::NativeOrFullHost,
            operon_ns: Some(AccessionSerialNamespace::RefSeqYp),
            acc_rank: 101,
        },
    ];
    assert!(!is_tuple_operon_proximal(&mixed_ns, 20));
    // Duplicate SeqId tuple must NEVER be classified as operon-proximal
    let dup_cand = make_operon_cand(77, cid, 95, 100);
    assert!(!is_tuple_operon_proximal(&[dup_cand, dup_cand], 20));
    let _ = AccessionSerial::new(AccessionSerialNamespace::RefSeqNp, 100);

    // Multi-byte UTF-8 inputs across prefix lengths 3/9/10 must return None without panicking
    for non_ascii in [
        "αβ",
        "éé",
        "aαβγδεζ",
        "UniRef100_αβ",
        "NP_αβ123",
        "WP_αβ",
        "αβγ12345",
        "🧬🔬🧪",
    ] {
        assert_eq!(
            extract_accession_serial(non_ascii),
            None,
            "Multi-byte UTF-8 input {non_ascii:?} must fail closed without panicking"
        );
        assert_eq!(extract_accession_numeric_id(non_ascii), None);
        assert_eq!(resolve_operon_numeric_id(Some(42), non_ascii), None);
    }
}

fn push_test_paired_seed_row(
    slab: &mut PairedMsaSlab,
    tax_id: u32,
    header: &str,
    chain_seqs: &[&[u8]],
    present_mask: u32,
    base_seq_id: u32,
) {
    let seq_start = slab.buf.len();
    let mut cum_len = 0u32;
    let mut present_chains = 0u8;
    for (ci, seq) in chain_seqs.iter().enumerate() {
        slab.buf.extend_from_slice(seq);
        cum_len += u32::try_from(seq.len()).expect("seq len");
        slab.row_chain_seq_ends.push(cum_len);
        let is_present = (present_mask & (1u32 << ci)) != 0;
        if is_present {
            present_chains += 1;
            slab.member_seq_ids.push(Some(
                SeqId::new(base_seq_id + u32::try_from(ci).expect("ci")).expect("sid"),
            ));
        } else {
            slab.member_seq_ids.push(None);
        }
    }
    let seq_len = slab.buf.len() - seq_start;
    let hdr_start = slab.buf.len();
    slab.buf.extend_from_slice(header.as_bytes());
    slab.push_checked_span(super::super::PairedRowSpanInput {
        tax_id: TaxId::new(tax_id).expect("tax_id"),
        mean_pct_id: Percentage::new(85).expect("pct"),
        present_chains,
        present_chain_mask: present_mask,
        header_start: hdr_start,
        header_len: header.len(),
        seq_start,
        seq_len,
    })
    .expect("push_checked_span");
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
    let rank1: Vec<f32> = u
        .iter()
        .flat_map(|&ui| v.iter().map(move |&vj| ui * vj))
        .collect();
    for &w in &compute_leave_pair_out_apc_weights(&rank1, 4, 4) {
        assert!(
            w <= 1e-6,
            "Rank-1 phylogenetic background must cancel to 0.0, got {w}"
        );
    }

    // 2. Heterotrimer (Chain 0, Chain 1, Chain 2) where ONLY Chain 0 col 1 <-> Chain 2 col 0 co-evolves
    //    strictly as (K, D) or (E, R), while Chain 1 is completely invariant (`AAAA`).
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
    for idx in 0..64u32 {
        let parts: [&[u8]; 3] = if idx % 2 == 0 {
            [b"MKVL", b"AAAA", b"DGSY"]
        } else {
            [b"MEVL", b"AAAA", b"RGSY"]
        };
        push_test_paired_seed_row(
            &mut seeds,
            200 + idx,
            &format!("t{idx}"),
            &parts,
            0b111,
            idx * 3,
        );
    }

    let model = InterChainPmiModel::from_seed_slab(&chains, &seeds);
    let block_weights = model.pair_block_weights();
    assert_eq!(block_weights.len(), 3);
    // Across the 3 canonical unordered pairs {(AAAA,DGSY), (AAAA,MKVL), (DGSY,MKVL)},
    // the 2 pairs touching invariant Chain 1 must be exact 0.0 everywhere, and the 1 active
    // co-evolving pair (MKVL <-> DGSY) must have exactly 1 positive contact and 15 exact 0.0 pairs.
    let zero_blocks = block_weights
        .iter()
        .filter(|blk| blk.iter().all(|&w| w == 0.0))
        .count();
    let active_blocks: Vec<&&[f32]> = block_weights
        .iter()
        .filter(|blk| blk.iter().any(|&w| w > 0.5))
        .collect();
    assert_eq!(zero_blocks, 2);
    assert_eq!(active_blocks.len(), 1);
    assert_eq!(active_blocks[0].iter().filter(|&&w| w > 0.5).count(), 1);
    assert_eq!(active_blocks[0].iter().filter(|&&w| w == 0.0).count(), 15);

    let mut cols_matched = Vec::new();
    let mut cols_mismatched = Vec::new();
    extract_reference_column_residues(b"MEVLAAAARGSY", 12, &mut cols_matched);
    extract_reference_column_residues(b"MEVLAAAADGSY", 12, &mut cols_mismatched);
    let s_match = model.score_concatenated_row(&cols_matched);
    let s_mismatch = model.score_concatenated_row(&cols_mismatched);
    assert!(s_match > s_mismatch, "{s_match} <= {s_mismatch}");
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
    assert_ne!(disc_gfp.partner_mask(0) & (1u32 << 1), 0);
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

#[test]
fn test_crit07_prokaryotic_taxonomy_gate_end_to_end_with_pvtax() -> anyhow::Result<()> {
    use super::{MultimerChainTaxInput, count_paired_species_and_operons_from_hits};
    use pvault_core::types::TopologyMode;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use std::io::Cursor;

    let tmp = tempfile::tempdir()?;
    let pvtax = build_clade_purity_test_pvtax(tmp.path());
    let tid = |v: u32| TaxId::new(v).expect("nz");

    // 1. Direct taxonomy eligibility classification
    assert_eq!(
        classify_operon_taxonomy_eligibility(Some(&pvtax), tid(562)),
        OperonTaxonomyEligibility::ProkaryoticConfirmed
    );
    assert_eq!(
        classify_operon_taxonomy_eligibility(Some(&pvtax), tid(2_157)),
        OperonTaxonomyEligibility::ProkaryoticConfirmed
    );
    assert_eq!(
        classify_operon_taxonomy_eligibility(Some(&pvtax), tid(9_606)),
        OperonTaxonomyEligibility::NonProkaryoticForbidden
    );
    assert_eq!(
        classify_operon_taxonomy_eligibility(Some(&pvtax), tid(10_239)),
        OperonTaxonomyEligibility::NonProkaryoticForbidden
    );
    assert_eq!(
        classify_operon_taxonomy_eligibility(None, tid(9_606)),
        OperonTaxonomyEligibility::TaxonomyRequiredForOperon
    );
    assert!(!OperonTaxonomyEligibility::TaxonomyRequiredForOperon.is_eligible());

    // 2. End-to-end vault with auto-discovered tax.pvtax containing:
    //    - E. coli (Bacteria, 562) with chromosomal NP_414542.1 / NP_414543.1 -> operon_pair_count += 1
    //    - Bacteria sp0 (70_000) with non-chromosomal WP_012345678.1 / WP_012345679.1 -> 0 operon
    //    - Homo sapiens (Eukaryota, 9606) with adjacent chromosomal NP_000100.1 / NP_000101.1 -> 0 operon (eukaryote blocked!)
    let seq_a = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK";
    let seq_b = "MDGSGTGSRSGVESLPITFLLPHEKAAKPLDLKLPNLKLRIVAIKILNRRKIKNMEMEEK";
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID FamA\n\
         #=GS NP_414542.1 DE TaxID=562\nNP_414542.1 {seq_a}\n\
         #=GS WP_012345678.1 DE TaxID=70000\nWP_012345678.1 {seq_a}\n\
         #=GS NP_000100.1 DE TaxID=9606\nNP_000100.1 {seq_a}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID FamB\n\
         #=GS NP_414543.1 DE TaxID=562\nNP_414543.1 {seq_b}\n\
         #=GS WP_012345679.1 DE TaxID=70000\nWP_012345679.1 {seq_b}\n\
         #=GS NP_000101.1 DE TaxID=9606\nNP_000101.1 {seq_b}\n//\n"
    );
    let vault_path = tmp.path().join("crit07_tax_gate.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    writer.finish(&vault_path)?;

    let reader = VaultReader::open(LocalMmapStorage::open(&vault_path)?)?.with_taxonomy(pvtax);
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

    for strategy in [
        ParalogPairingStrategy::BestIdentity,
        ParalogPairingStrategy::OperonProximity {
            max_rank_delta: NonZeroU32::new(10).expect("10"),
        },
    ] {
        let sum = count_paired_species_and_operons_from_hits(&reader, &inputs, strategy);
        assert_eq!(
            sum.paired_species_count, 3,
            "All 3 species (E. coli, Bacteria sp0, Human) must pair under {strategy:?}"
        );
        assert_eq!(
            sum.operon_pair_count, 1,
            "ONLY prokaryotic chromosomal NP_ pair (E. coli 562) may count as operon under {strategy:?}; WP_ and Eukaryota must be excluded"
        );
    }
    Ok(())
}

fn build_synthetic_multimer_vault(
    dir: &std::path::Path,
    name: &str,
    stockholm: &str,
) -> anyhow::Result<VaultReader<pvault_storage::backend::LocalMmapStorage>> {
    use pvault_core::types::TopologyMode;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use std::io::Cursor;

    let vault_path = dir.join(name);
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(stockholm.as_bytes()), |c| writer.add_cluster(c))?;
    writer.finish(&vault_path)?;
    VaultReader::open(LocalMmapStorage::open(&vault_path)?)
}

fn make_test_paired_query<'a>(chains: &'a [ChainQuery<'a>]) -> PairedMsaQuery<'a> {
    PairedMsaQuery {
        chains,
        min_centroid_pct_id: Percentage::new(20).expect("pct"),
        max_clusters_per_chain: std::num::NonZeroU16::new(8).expect("8"),
        max_paired_rows: NonZeroU32::new(64).expect("64"),
        strategy: ParalogPairingStrategy::BestIdentity,
        header_format: MsaHeaderFormat::Accession,
        pass_mode: pvault_core::search::HomologSearchPassMode::default(),
    }
}

fn make_chain_queries<'a>(seqs: &[&'a [Residue]]) -> Vec<ChainQuery<'a>> {
    seqs.iter()
        .enumerate()
        .map(|(idx, residues)| ChainQuery {
            chain_id: u16::try_from(idx).expect("idx"),
            header: "101",
            residues,
        })
        .collect()
}

fn greedy_filtered_opts() -> crate::colabfold::PairedMsaSynthesisOptions {
    crate::colabfold::PairedMsaSynthesisOptions {
        pair_coverage: crate::colabfold::MultimerPairCoverage::Greedy,
        filter_mode: crate::colabfold::ColabFoldFilterMode::Filtered,
    }
}

#[test]
fn pairgreedy_3chain_subset_ranking_gap_fill_and_2chain_parity() -> anyhow::Result<()> {
    use crate::colabfold::{ColabFoldA3mWireFormat, PairedMsaSynthesisOptions, VaultColabFoldExt};

    let seq_a = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSG";
    let seq_b = "MDGSGTGSRSGVESLPITFLLPHEKAAKPLDLKLPNLKLRIVAIKILNRR";
    let seq_c = "MGSSHHHHHHENLYFQGADEGKLNQRSTVWYGCAADEGKLNQRSTVYGCA";
    // Distinct 98%-ID orthologs per species so Filtered per-chain ungapped dedup retains all 4 species.
    let a101 = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEIQAPILSRVGDGTQDNLSG";
    let a102 = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPVLSRVGDGTQDNLSG";
    let a103 = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSKVGDGTQDNLSG";
    let a105 = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRIGDGTQDNLSG";
    let b101 = "MDGSGTGSRSGVESLPITFLLPHEKAAKPLDLKLPNLKLRIIAIKILNRR";
    let b102 = "MDGSGTGSRSGVESLPITFLLPHEKAAKPLDLKLPNLKLRIVAVKILNRR";
    let b104 = "MDGSGTGSRSGVESLPITFLLPHEKAAKPLDLKLPNLKLRIVAIKVLNRR";
    let c101 = "MGSSHHHHHHENLYFQGADEGKLNQRSTVWYGCAADEGKLNQRSTVFGCA";
    let c103 = "MGSSHHHHHHENLYFQGADEGKLNQRSTVWYGCAADEGKLNQRSTIYGCW";
    let c104 = "MGSSHHHHHHENLYFQGADEGKLNQRSTVWYGCAADEGKLNQKSTVYGCA";
    // S1(101): A,B,C | S2(102): A,B | S3(103): A,C | S4(104): B,C | S5(105): A only
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID FamA\n\
         #=GS A_101 DE TaxID=101\nA_101 {a101}\n#=GS A_102 DE TaxID=102\nA_102 {a102}\n\
         #=GS A_103 DE TaxID=103\nA_103 {a103}\n#=GS A_105 DE TaxID=105\nA_105 {a105}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID FamB\n\
         #=GS B_101 DE TaxID=101\nB_101 {b101}\n#=GS B_102 DE TaxID=102\nB_102 {b102}\n\
         #=GS B_104 DE TaxID=104\nB_104 {b104}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID FamC\n\
         #=GS C_101 DE TaxID=101\nC_101 {c101}\n#=GS C_103 DE TaxID=103\nC_103 {c103}\n\
         #=GS C_104 DE TaxID=104\nC_104 {c104}\n//\n"
    );
    let tmp = tempfile::tempdir()?;
    let reader = build_synthetic_multimer_vault(tmp.path(), "greedy3.pvault", &sto)?;
    let qa: Vec<Residue> = seq_a.bytes().filter_map(Residue::from_ascii).collect();
    let qb: Vec<Residue> = seq_b.bytes().filter_map(Residue::from_ascii).collect();
    let qc: Vec<Residue> = seq_c.bytes().filter_map(Residue::from_ascii).collect();
    let c3 = make_chain_queries(&[&qa, &qb, &qc]);
    let q3 = make_test_paired_query(&c3);

    let comp =
        reader.synthesize_paired_msa_with_options(&q3, PairedMsaSynthesisOptions::default())?;
    assert_eq!(comp.slab.len(), 1);
    assert_eq!(comp.slab.rows[0].tax_id.get(), 101);
    assert_eq!(comp.slab.rows[0].present_chains, 3);
    assert!(comp.slab.is_complete_row(0));

    let greedy = reader.synthesize_paired_msa_with_options(&q3, greedy_filtered_opts())?;
    let taxa: Vec<(u32, u8)> = greedy
        .slab
        .rows
        .iter()
        .map(|r| (r.tax_id.get(), r.present_chains))
        .collect();
    assert_eq!(taxa.len(), 4, "S5 (single chain) must be excluded");
    assert_eq!(taxa[0], (101, 3));
    assert!(taxa[1..].iter().all(|&(_, p)| p == 2));
    let sub_taxa: std::collections::BTreeSet<u32> = taxa[1..].iter().map(|&(t, _)| t).collect();
    assert_eq!(sub_taxa, std::collections::BTreeSet::from([102, 103, 104]));

    for row_idx in 1..greedy.slab.len() {
        assert!(!greedy.slab.is_complete_row(row_idx));
        let ids = greedy.slab.row_member_seq_ids(row_idx);
        assert_eq!(ids.iter().filter(|id| id.is_none()).count(), 1);
        assert!(greedy.slab.row_header(row_idx).contains("dummy"));
        let missing_ci = ids.iter().position(Option::is_none).expect("missing chain");
        let missing_slice = &greedy.slab.row_seq(row_idx)[missing_ci * 50..(missing_ci + 1) * 50];
        assert!(missing_slice.iter().all(|&b| b == b'-'));
    }

    let q2 = make_test_paired_query(&c3[..2]);
    let g2 = reader.synthesize_paired_msa_with_options(&q2, greedy_filtered_opts())?;
    let c2 =
        reader.synthesize_paired_msa_with_options(&q2, PairedMsaSynthesisOptions::default())?;
    for fmt in [
        ColabFoldA3mWireFormat::StandaloneCardinalityA3m,
        ColabFoldA3mWireFormat::ColabFoldTarNulSections,
    ] {
        assert_eq!(g2.to_wire_bytes(fmt), c2.to_wire_bytes(fmt));
    }
    Ok(())
}

#[test]
fn homodimer_and_heterotrimer_self_pairing_and_permutation_invariance() -> anyhow::Result<()> {
    use crate::colabfold::{PairedMsaSynthesisOptions, VaultColabFoldExt};

    let seq_a = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSG";
    let seq_b = "MDGSGTGSRSGVESLPITFLLPHEKAAKPLDLKLPNLKLRIVAIKILNRR";
    let a201 = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEIQAPILSRVGDGTQDNLSG";
    let a202 = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPVLSRVGDGTQDNLSG";
    let b201 = "MDGSGTGSRSGVESLPITFLLPHEKAAKPLDLKLPNLKLRIIAIKILNRR";
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID FamA\n\
         #=GS A_201 DE TaxID=201\nA_201 {a201}\n#=GS A_202 DE TaxID=202\nA_202 {a202}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID FamB\n#=GS B_201 DE TaxID=201\nB_201 {b201}\n//\n"
    );
    let tmp = tempfile::tempdir()?;
    let reader = build_synthetic_multimer_vault(tmp.path(), "homo_hetero.pvault", &sto)?;
    let qa: Vec<Residue> = seq_a.bytes().filter_map(Residue::from_ascii).collect();
    let qb: Vec<Residue> = seq_b.bytes().filter_map(Residue::from_ascii).collect();

    let aa = make_chain_queries(&[&qa, &qa]);
    let aa_res = reader.synthesize_paired_msa_with_options(
        &make_test_paired_query(&aa),
        PairedMsaSynthesisOptions::default(),
    )?;
    assert_eq!(aa_res.slab.len(), 2);
    for row_idx in 0..aa_res.slab.len() {
        let ids = aa_res.slab.row_member_seq_ids(row_idx);
        assert!(ids[0].is_some() && ids[0] == ids[1]);
    }

    let aab = make_chain_queries(&[&qa, &qa, &qb]);
    let baa = make_chain_queries(&[&qb, &qa, &qa]);
    let res_aab = reader.synthesize_paired_msa_with_options(
        &make_test_paired_query(&aab),
        greedy_filtered_opts(),
    )?;
    let res_baa = reader.synthesize_paired_msa_with_options(
        &make_test_paired_query(&baa),
        greedy_filtered_opts(),
    )?;
    let taxa = |res: &super::super::SynthesizedPairedMsa| -> Vec<(u32, u8)> {
        res.slab
            .rows
            .iter()
            .map(|r| (r.tax_id.get(), r.present_chains))
            .collect()
    };
    assert_eq!(taxa(&res_aab), vec![(201, 3), (202, 2)]);
    assert_eq!(taxa(&res_baa), vec![(201, 3), (202, 2)]);
    let ids_aab0 = res_aab.slab.row_member_seq_ids(0);
    assert_eq!(ids_aab0[0], ids_aab0[1]);
    assert_ne!(ids_aab0[0], ids_aab0[2]);
    let ids_baa1 = res_baa.slab.row_member_seq_ids(1);
    assert!(ids_baa1[0].is_none() && ids_baa1[1].is_some() && ids_baa1[1] == ids_baa1[2]);
    Ok(())
}

#[test]
fn inter_chain_pmi_unique_pair_dedup_and_sparse_greedy_anchors() {
    let qa = [Residue::M, Residue::K, Residue::V, Residue::L];
    let qb = [Residue::A, Residue::C, Residue::D, Residue::E];
    let qc = [Residue::F, Residue::G, Residue::H, Residue::I];
    let chains_fwd = make_chain_queries(&[&qa, &qa, &qb, &qc]);
    let mut seeds_fwd = PairedMsaSlab::with_num_chains(4);
    for i in 0..10u32 {
        let a_seq: &[u8] = if i % 2 == 0 { b"MKVL" } else { b"MEVL" };
        let b_seq: &[u8] = if i % 2 == 0 { b"ACDE" } else { b"ACKE" };
        let (c_seq, mask): (&[u8], u32) = if i < 7 {
            (b"----", 0b0111)
        } else if i % 2 == 0 {
            (b"FGHI", 0b1111)
        } else {
            (b"FGRI", 0b1111)
        };
        push_test_paired_seed_row(
            &mut seeds_fwd,
            300 + i,
            &format!("r{i}"),
            &[a_seq, a_seq, b_seq, c_seq],
            mask,
            i * 4,
        );
    }
    let model_fwd = InterChainPmiModel::from_seed_slab(&chains_fwd, &seeds_fwd);
    assert_eq!(model_fwd.pair_block_weights().len(), 3);
    assert!(
        model_fwd.unique_anchor_col_counts()[2] > 0,
        "Chain C omitted in 70% of pairgreedy rows must still select valid anchor columns over present_rows"
    );
}

#[test]
fn inter_chain_pmi_10chain_permutation_invariance() {
    let seqs10: Vec<[Residue; 4]> = (0..10usize)
        .map(|i| {
            [
                Residue::ALL[i],
                Residue::ALL[i + 1],
                Residue::ALL[i + 2],
                Residue::ALL[i + 3],
            ]
        })
        .collect();
    let make_10_model = |rev: bool| -> Vec<Vec<f32>> {
        let order: Vec<usize> = if rev {
            (0..10).rev().collect()
        } else {
            (0..10).collect()
        };
        let slices: Vec<&[Residue]> = order.iter().map(|&si| &seqs10[si][..]).collect();
        let cq = make_chain_queries(&slices);
        let mut slab = PairedMsaSlab::with_num_chains(10);
        for row in 0..6u32 {
            let owned: Vec<[u8; 4]> = order
                .iter()
                .map(|&si| {
                    let mut b = [0u8; 4];
                    for k in 0..4 {
                        let r = seqs10[si][k];
                        let pick = if k == 0 && row % 2 == 1 {
                            Residue::ALL[(r.as_usize() + 5) % 20]
                        } else {
                            r
                        };
                        b[k] = pick.to_ascii_lower().to_ascii_uppercase();
                    }
                    b
                })
                .collect();
            let refs: Vec<&[u8]> = owned.iter().map(|a| &a[..]).collect();
            push_test_paired_seed_row(
                &mut slab,
                400 + row,
                &format!("x{row}"),
                &refs,
                (1u32 << 10) - 1,
                row * 10,
            );
        }
        InterChainPmiModel::from_seed_slab(&cq, &slab)
            .pair_block_weights()
            .into_iter()
            .map(<[f32]>::to_vec)
            .collect()
    };
    let w_fwd = make_10_model(false);
    let w_rev = make_10_model(true);
    assert_eq!(w_fwd.len(), 28);
    assert_eq!(w_fwd, w_rev);
}

#[test]
fn clade_discordance_and_pairing_32_chain_bitmask_boundary() -> anyhow::Result<()> {
    use super::clade_purity::{ChainTaxonCladeProfile, CrossChainDiscordanceMatrix};
    use crate::colabfold::{
        ColabFoldFilterMode, MultimerPairCoverage, PairedMsaSynthesisOptions, VaultColabFoldExt,
    };

    let profiles = vec![ChainTaxonCladeProfile::default(); 32];
    let dm = CrossChainDiscordanceMatrix::from_profiles(&profiles);
    assert_eq!(dm.partner_mask(0), 0);
    assert_eq!(dm.partner_mask(31), 0);

    // 32-chain homomer end-to-end intersection exercises bit 31 without shift overflow.
    let seq_a = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSG";
    let hom_a = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEIQAPILSRVGDGTQDNLSG";
    let sto =
        format!("# STOCKHOLM 1.0\n#=GF ID Homo32\n#=GS H_562 DE TaxID=562\nH_562 {hom_a}\n//\n");
    let tmp = tempfile::tempdir()?;
    let reader = build_synthetic_multimer_vault(tmp.path(), "homo32.pvault", &sto)?;
    let qa: Vec<Residue> = seq_a.bytes().filter_map(Residue::from_ascii).collect();
    let chains: Vec<ChainQuery<'_>> = (0..32u16)
        .map(|ci| ChainQuery {
            chain_id: ci,
            header: "101",
            residues: &qa,
        })
        .collect();
    let res = reader.synthesize_paired_msa_with_options(
        &make_test_paired_query(&chains),
        PairedMsaSynthesisOptions {
            pair_coverage: MultimerPairCoverage::Greedy,
            filter_mode: ColabFoldFilterMode::Filtered,
        },
    )?;
    assert_eq!(res.slab.len(), 1);
    assert_eq!(res.slab.rows[0].present_chains, 32);
    assert_eq!(res.slab.rows[0].present_chain_mask, u32::MAX);
    assert!(res.slab.is_complete_row(0));
    Ok(())
}

#[test]
fn test_blosum62_bsr_monotonicity_core_span_indels_and_degenerate_bounds() {
    let q_str = "KRAHHNALERKRRDHIKDSFHSLRDSVPSLQGEKASRAQILDKATEYIQYMRRKNHTHQQ";
    let q: Vec<Residue> = q_str.bytes().filter_map(Residue::from_ascii).collect();

    // 1. Exact gapless self-match achieves BSR_100 == 100.0 and true_pct_id == 100.
    let (self_bsr, self_id) = score_projected_a3m_blosum62_bsr(&q, q_str.as_bytes());
    assert!((self_bsr - 100.0).abs() < 1e-4, "self_bsr={self_bsr}");
    assert_eq!(self_id, 100);

    // 2. Anti-fragment coverage monotonicity: full-length 85%-id ortholog strictly beats
    // a 55%-coverage 100%-id truncated fragment.
    let mut ortho_bytes = q_str.as_bytes().to_vec();
    for &pos in &[3usize, 10, 18, 25, 33, 41, 48, 54, 58] {
        ortho_bytes[pos] = if ortho_bytes[pos] == b'A' { b'S' } else { b'A' };
    }
    let mut frag_bytes = vec![b'-'; q.len()];
    frag_bytes[..33].copy_from_slice(&q_str.as_bytes()[..33]);
    let (ortho_bsr, ortho_id) = score_projected_a3m_blosum62_bsr(&q, &ortho_bytes);
    let (frag_bsr, frag_id) = score_projected_a3m_blosum62_bsr(&q, &frag_bytes);
    assert!(
        ortho_bsr > frag_bsr + 15.0,
        "Full-length ortholog (bsr={ortho_bsr}, id={ortho_id}) must strictly beat 55% fragment (bsr={frag_bsr}, id={frag_id})"
    );

    // 3. Internal deletion (`first_q < q < last_q`) and internal insertion immediately preceding
    // `last_q` (`first_q < emitted_q_cols <= last_q`) strictly penalize score, whereas terminal gaps do not.
    let mut with_internal_del = q_str.as_bytes().to_vec();
    with_internal_del[20] = b'-';
    let (del_bsr, _) = score_projected_a3m_blosum62_bsr(&q, &with_internal_del);
    assert!(
        del_bsr < self_bsr - 3.0,
        "internal deletion must incur -12 penalty: del_bsr={del_bsr}"
    );

    let mut with_ins_before_last = q_str.as_bytes()[..q.len() - 1].to_vec();
    with_ins_before_last.extend_from_slice(b"aa");
    with_ins_before_last.push(q_str.as_bytes()[q.len() - 1]);
    let (ins_bsr, _) = score_projected_a3m_blosum62_bsr(&q, &with_ins_before_last);
    assert!(
        ins_bsr < self_bsr - 3.0,
        "insertion immediately preceding last_q must incur internal affine penalty: ins_bsr={ins_bsr}"
    );

    let mut with_term_ins = b"aaaa".to_vec();
    with_term_ins.extend_from_slice(q_str.as_bytes());
    with_term_ins.extend_from_slice(b"aaaa");
    let (term_ins_bsr, term_ins_id) = score_projected_a3m_blosum62_bsr(&q, &with_term_ins);
    assert!(
        (term_ins_bsr - self_bsr).abs() < 1e-4 && term_ins_id == 100,
        "terminal insertions outside [first_q..=last_q] must incur 0 penalty"
    );

    // 4. Degenerate bounds: empty query, empty/all-gap A3M, and all-X query stay finite.
    assert_eq!(score_projected_a3m_blosum62_bsr(&[], b"ACDE"), (0.0, 0));
    assert_eq!(score_projected_a3m_blosum62_bsr(&q, b""), (0.0, 0));
    assert_eq!(
        score_projected_a3m_blosum62_bsr(&q, &vec![b'-'; q.len()]),
        (0.0, 0)
    );
    let poly_x = vec![Residue::X; 16];
    let (x_bsr, x_id) = score_projected_a3m_blosum62_bsr(&poly_x, &[b'X'; 16]);
    assert!(x_bsr.is_finite(), "all-X BSR must be finite, got {x_bsr}");
    assert_eq!(
        x_id, 0,
        "non-canonical X must not count as canonical exact identity"
    );
}

#[test]
fn test_stage2_shared_seq_id_permutation_invariance_collision_repair_and_prokaryotic_plateau() {
    let cid = ClusterId::new(0).expect("cid");
    let (tid_euk, tid_prok) = (
        TaxId::new(9606).expect("euk"),
        TaxId::new(562).expect("prok"),
    );
    let cand =
        |id, pct| ChainTaxCandidate::without_operon_serial(SeqId::new(id).expect("id"), cid, pct);

    // Counterexample 1: A = [(s1, 60), (s2, 55)], B = [(s1, 90), (s3, 40)].
    // Optimal disjoint primary is (A=s2, B=s1) = 145 regardless of [A,B] vs [B,A], AND
    // collision-repairing alternatives must preserve s1 in A's candidate pool via (A=s1, B=s3).
    let (a1, b1) = ([cand(1, 60), cand(2, 55)], [cand(1, 90), cand(3, 40)]);
    let (mut win_ab, mut amb_ab) = (WinningParalogSet::new(2), AmbiguousSpeciesCsr::new(2));
    append_species_paralog_candidates(
        tid_euk,
        &[&a1, &b1],
        euk_ctx(ParalogPairingStrategy::BestIdentity),
        &mut win_ab,
        &mut amb_ab,
    );
    let (mut win_ba, mut amb_ba) = (WinningParalogSet::new(2), AmbiguousSpeciesCsr::new(2));
    append_species_paralog_candidates(
        tid_euk,
        &[&b1, &a1],
        euk_ctx(ParalogPairingStrategy::BestIdentity),
        &mut win_ba,
        &mut amb_ba,
    );
    assert_eq!((amb_ab.species.len(), amb_ba.species.len()), (1, 1));
    let (prim_ab, prim_ba) = (amb_ab.tuple_slice(0), amb_ba.tuple_slice(0));
    assert_eq!(
        (
            prim_ab[0].expect("a").seq_id.get(),
            prim_ab[1].expect("b").seq_id.get()
        ),
        (2, 1)
    );
    assert_eq!(
        (
            prim_ba[0].expect("b").seq_id.get(),
            prim_ba[1].expect("a").seq_id.get()
        ),
        (1, 2)
    );
    assert!(
        amb_ab.tuple_range(0).any(|t_idx| {
            let t = amb_ab.tuple_slice(t_idx);
            t[0].expect("a").seq_id.get() == 1 && t[1].expect("b").seq_id.get() == 3
        }),
        "Collision-repaired alternative (A=s1, B=s3) must be preserved in AmbiguousSpeciesCsr"
    );

    // Counterexample 2: A = [(s1, 90), (s2, 50)], B = [(s1, 80)] -> zero silent species drop under [A, B].
    let (a2, b2) = ([cand(1, 90), cand(2, 50)], [cand(1, 80)]);
    let (mut win_c2, mut amb_c2) = (WinningParalogSet::new(2), AmbiguousSpeciesCsr::new(2));
    append_species_paralog_candidates(
        tid_euk,
        &[&a2, &b2],
        euk_ctx(ParalogPairingStrategy::BestIdentity),
        &mut win_c2,
        &mut amb_c2,
    );
    assert_eq!(win_c2.species.len() + amb_c2.species.len(), 1);
    let only_tup = if win_c2.is_empty() {
        amb_c2.tuple_slice(0)
    } else {
        win_c2.tuple_slice(0)
    };
    assert_eq!(
        (
            only_tup[0].expect("a").seq_id.get(),
            only_tup[1].expect("b").seq_id.get()
        ),
        (2, 1)
    );

    // Prokaryotic equal-pct_id plateau retention: 6 paralogs tied at 85% on chain B, where the
    // highest-SeqId candidate (SeqId 60, serial 101) is operon-proximal (delta=1) to chain A (serial 100).
    let pa = [make_operon_cand(10, cid, 90, 100)];
    let pb = [
        make_operon_cand(11, cid, 85, 5_000),
        make_operon_cand(20, cid, 85, 6_000),
        make_operon_cand(30, cid, 85, 7_000),
        make_operon_cand(40, cid, 85, 8_000),
        make_operon_cand(50, cid, 85, 9_000),
        make_operon_cand(60, cid, 85, 101),
    ];
    for (lists, expected_a, expected_b) in
        [([&pa[..], &pb[..]], 10, 60), ([&pb[..], &pa[..]], 60, 10)]
    {
        let (mut pw, mut pa_amb) = (WinningParalogSet::new(2), AmbiguousSpeciesCsr::new(2));
        append_species_paralog_candidates(
            tid_prok,
            &lists,
            prok_ctx(ParalogPairingStrategy::BestIdentity),
            &mut pw,
            &mut pa_amb,
        );
        assert_eq!(pa_amb.species.len(), 1);
        let p0 = pa_amb.tuple_slice(0);
        assert_eq!(
            (
                p0[0].expect("0").seq_id.get(),
                p0[1].expect("1").seq_id.get()
            ),
            (expected_a, expected_b)
        );
    }
}

fn run_paralog_scoring_test_query(
    reader: &VaultReader<pvault_storage::backend::LocalMmapStorage>,
    chains: &[ChainQuery<'_>],
    pair_coverage: super::super::MultimerPairCoverage,
) -> anyhow::Result<super::SynthesizedPairedMsa> {
    use super::super::{ColabFoldFilterMode, PairedMsaSynthesisOptions};
    use std::num::NonZeroU16;
    super::synthesize_paired_msa_impl(
        reader,
        &PairedMsaQuery {
            chains,
            min_centroid_pct_id: Percentage::new(20).expect("20"),
            max_clusters_per_chain: NonZeroU16::new(16).expect("16"),
            max_paired_rows: NonZeroU32::new(64).expect("64"),
            strategy: ParalogPairingStrategy::BestIdentity,
            header_format: MsaHeaderFormat::AccessionOnly,
            pass_mode: pvault_core::search::HomologSearchPassMode::TwoPassForced,
        },
        PairedMsaSynthesisOptions {
            pair_coverage,
            filter_mode: ColabFoldFilterMode::NoFilter,
        },
    )
}

fn chain_q<'a>(chain_id: u16, header: &'a str, residues: &'a [Residue]) -> ChainQuery<'a> {
    ChainQuery {
        chain_id,
        header,
        residues,
    }
}

#[test]
fn test_post_projection_paralog_disambiguation_with_and_without_pmi() -> anyhow::Result<()> {
    use super::super::MultimerPairCoverage;
    use std::fmt::Write as _;

    // Distinct 60-aa domains for Chain A and Chain B.
    let q_a = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK";
    let q_b = "MDGSGTGSRSGVESLPITFLLPHEKAAKPLDLKLPNLKLRIVAIKILNRRKIKNMEMEEK";
    // Wrong paralogs (~67% identity) as centroids (composite_qid ~ 67%).
    let wrong_a = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVAAAAACCCCCDDDDDEEEEE";
    let wrong_b = "MDGSGTGSRSGVESLPITFLLPHEKAAKPLDLKLPNLKLRAAAAACCCCCDDDDDEEEEE";
    // True orthologs (98% domain identity) inside 180-aa multi-domain host clusters
    // where flanking divergence drags full-length mem_id to ~42% (composite_qid ~ 41% << 67%).
    let flank_cent = "WWWWWWWWWWYYYYYYYYYYFFFFFFFFFFPPPPPPPPPPGGGGGGGGGGHHHHHHHHHH\
                      CCCCCCCCCCVVVVVVVVVVIIIIIIIIIILLLLLLLLLLMMMMMMMMMMNNNNNNNNNN";
    let flank_mem = "AAAAAAAAAAQQQQQQQQQQEEEEEEEEEEKKKKKKKKKKRRRRRRRRRRSSSSSSSSSS\
                     TTTTTTTTTTDDDDDDDDDDNNNNNNNNNNCCCCCCCCCCGGGGGGGGGGPPPPPPPPPP";
    let (host_cent_a, host_cent_b) = (format!("{q_a}{flank_cent}"), format!("{q_b}{flank_cent}"));
    let (true_a, true_b) = (
        format!("{}A{flank_mem}", &q_a[..59]),
        format!("{}A{flank_mem}", &q_b[..59]),
    );

    let sto_no_pmi = format!(
        "# STOCKHOLM 1.0\n#=GF ID WrongA\n#=GS WRONG_A_9606 DE TaxID=9606\nWRONG_A_9606 {wrong_a}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID HostA\n#=GS CENT_A_10090 DE TaxID=10090\nCENT_A_10090 {host_cent_a}\n\
         #=GS TRUE_A_9606 DE TaxID=9606\nTRUE_A_9606 {true_a}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID WrongB\n#=GS WRONG_B_9606 DE TaxID=9606\nWRONG_B_9606 {wrong_b}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID HostB\n#=GS CENT_B_10090 DE TaxID=10090\nCENT_B_10090 {host_cent_b}\n\
         #=GS TRUE_B_9606 DE TaxID=9606\nTRUE_B_9606 {true_b}\n//\n"
    );
    let tmp = tempfile::tempdir()?;
    let reader_no_pmi = build_synthetic_multimer_vault(tmp.path(), "no_pmi.pvault", &sto_no_pmi)?;
    let qa_res: Vec<Residue> = q_a.bytes().filter_map(Residue::from_ascii).collect();
    let qb_res: Vec<Residue> = q_b.bytes().filter_map(Residue::from_ascii).collect();

    // Case 1: `pmi_model.is_none()` under both [A, B] and [B, A] orderings.
    for (chains, expect_first, expect_second) in [
        (
            [chain_q(0, "101", &qa_res), chain_q(1, "102", &qb_res)],
            "TRUE_A_9606",
            "TRUE_B_9606",
        ),
        (
            [chain_q(0, "101", &qb_res), chain_q(1, "102", &qa_res)],
            "TRUE_B_9606",
            "TRUE_A_9606",
        ),
    ] {
        let res = run_paralog_scoring_test_query(
            &reader_no_pmi,
            &chains,
            MultimerPairCoverage::Complete,
        )?;
        let row_9606 = (0..res.slab.len())
            .find(|&i| res.slab.rows[i].tax_id.get() == 9606)
            .expect("TaxID=9606 must be paired");
        let hdr = res.slab.row_header(row_9606);
        assert!(
            hdr.contains(expect_first) && hdr.contains(expect_second),
            "got '{hdr}'"
        );
    }

    // Case 2: `pmi_model.is_some()` (>= 6 unambiguous seed species).
    let mut sto_with_pmi = String::from("# STOCKHOLM 1.0\n#=GF ID SeedA\n");
    for s in 0..6u32 {
        let tid = 20_000 + s;
        let mut seq = q_a.as_bytes().to_vec();
        seq[10] = if s % 2 == 0 { b'K' } else { b'E' };
        let seq_s = std::str::from_utf8(&seq).expect("utf8");
        let _ = writeln!(
            sto_with_pmi,
            "#=GS SEEDA_{tid} DE TaxID={tid}\nSEEDA_{tid} {seq_s}"
        );
    }
    sto_with_pmi.push_str("//\n# STOCKHOLM 1.0\n#=GF ID SeedB\n");
    for s in 0..6u32 {
        let tid = 20_000 + s;
        let mut seq = q_b.as_bytes().to_vec();
        seq[10] = if s % 2 == 0 { b'D' } else { b'R' };
        let seq_s = std::str::from_utf8(&seq).expect("utf8");
        let _ = writeln!(
            sto_with_pmi,
            "#=GS SEEDB_{tid} DE TaxID={tid}\nSEEDB_{tid} {seq_s}"
        );
    }
    sto_with_pmi.push_str("//\n");
    sto_with_pmi.push_str(&sto_no_pmi);

    let reader_with_pmi =
        build_synthetic_multimer_vault(tmp.path(), "with_pmi.pvault", &sto_with_pmi)?;
    let chains = [chain_q(0, "101", &qa_res), chain_q(1, "102", &qb_res)];
    let res_pmi =
        run_paralog_scoring_test_query(&reader_with_pmi, &chains, MultimerPairCoverage::Complete)?;
    let row_9606 = (0..res_pmi.slab.len())
        .find(|&i| res_pmi.slab.rows[i].tax_id.get() == 9606)
        .expect("TaxID=9606 must be paired with PMI");
    let hdr_pmi = res_pmi.slab.row_header(row_9606);
    assert!(
        hdr_pmi.contains("TRUE_A_9606") && hdr_pmi.contains("TRUE_B_9606"),
        "got '{hdr_pmi}'"
    );
    Ok(())
}

#[test]
fn test_homomer_aab_and_greedy_partial_coverage_symmetry_with_multi_paralog_scoring()
-> anyhow::Result<()> {
    use super::super::MultimerPairCoverage;

    let q_a = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK";
    let q_b = "MDGSGTGSRSGVESLPITFLLPHEKAAKPLDLKLPNLKLRIVAIKILNRRKIKNMEMEEK";
    let q_c = "ARNDCEQGHILKMFPSTWYVARNDCEQGHILKMFPSTWYVARNDCEQGHILKMFPSTWYV";
    let wrong_b = "MDGSGTGSRSGVESLPITFLLPHEKAAKPLDLKLPNLKLRAAAAACCCCCDDDDDEEEEE";
    let flank_cent = "WWWWWWWWWWYYYYYYYYYYFFFFFFFFFFPPPPPPPPPPGGGGGGGGGGHHHHHHHHHH\
                      CCCCCCCCCCVVVVVVVVVVIIIIIIIIIILLLLLLLLLLMMMMMMMMMMNNNNNNNNNN";
    let flank_mem = "AAAAAAAAAAQQQQQQQQQQEEEEEEEEEEKKKKKKKKKKRRRRRRRRRRSSSSSSSSSS\
                     TTTTTTTTTTDDDDDDDDDDNNNNNNNNNNCCCCCCCCCCGGGGGGGGGGPPPPPPPPPP";
    let (host_cent_b, true_b) = (
        format!("{q_b}{flank_cent}"),
        format!("{}A{flank_mem}", &q_b[..59]),
    );

    // Species 9606 has A + B (missing C -> Greedy 3/4 present on A:A:B:C);
    // Species 7955 has A + B + C (4/4 present), exercising multi-species chunk scratch reuse.
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID FamA\n#=GS A_9606 DE TaxID=9606\nA_9606 {q_a}\n\
         #=GS A_7955 DE TaxID=7955\nA_7955 {q_a}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID WrongB\n#=GS WB_9606 DE TaxID=9606\nWB_9606 {wrong_b}\n\
         #=GS WB_7955 DE TaxID=7955\nWB_7955 {wrong_b}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID HostB\n#=GS CB_10090 DE TaxID=10090\nCB_10090 {host_cent_b}\n\
         #=GS TB_9606 DE TaxID=9606\nTB_9606 {true_b}\n#=GS TB_7955 DE TaxID=7955\nTB_7955 {true_b}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID FamC\n#=GS C_7955 DE TaxID=7955\nC_7955 {q_c}\n//\n"
    );
    let tmp = tempfile::tempdir()?;
    let reader = build_synthetic_multimer_vault(tmp.path(), "aab_greedy.pvault", &sto)?;
    let qa: Vec<Residue> = q_a.bytes().filter_map(Residue::from_ascii).collect();
    let qb: Vec<Residue> = q_b.bytes().filter_map(Residue::from_ascii).collect();
    let qc: Vec<Residue> = q_c.bytes().filter_map(Residue::from_ascii).collect();

    let chains_aabc = [
        chain_q(0, "101", &qa),
        chain_q(1, "102", &qa),
        chain_q(2, "103", &qb),
        chain_q(3, "104", &qc),
    ];
    let chains_cbaa = [
        chain_q(0, "101", &qc),
        chain_q(1, "102", &qb),
        chain_q(2, "103", &qa),
        chain_q(3, "104", &qa),
    ];
    for (chains, expect_b_idx, expect_c_idx) in
        [(&chains_aabc, 2usize, 3usize), (&chains_cbaa, 1, 0)]
    {
        let res = run_paralog_scoring_test_query(&reader, chains, MultimerPairCoverage::Greedy)?;
        let r7955 = (0..res.slab.len())
            .find(|&i| res.slab.rows[i].tax_id.get() == 7955)
            .expect("7955");
        let r9606 = (0..res.slab.len())
            .find(|&i| res.slab.rows[i].tax_id.get() == 9606)
            .expect("9606");
        assert!(res.slab.row_header(r7955).contains("TB_7955"));
        assert!(res.slab.row_header(r9606).contains("TB_9606"));
        assert_eq!(
            (
                res.slab.rows[r7955].present_chains,
                res.slab.rows[r9606].present_chains
            ),
            (4, 3)
        );
        assert!(res.slab.row_member_seq_ids(r9606)[expect_b_idx].is_some());
        assert!(res.slab.row_member_seq_ids(r9606)[expect_c_idx].is_none());
    }
    Ok(())
}

#[test]
fn inter_chain_pmi_anchor_selection_stratifies_across_full_200aa_sequence() {
    const CHAIN_LEN: usize = 200;
    const N_ROWS: u32 = 12;

    let seq_a = vec![Residue::A; CHAIN_LEN];
    let seq_b = vec![Residue::G; CHAIN_LEN];
    let chains = make_chain_queries(&[&seq_a, &seq_b]);
    let mut slab = PairedMsaSlab::with_num_chains(2);

    // Every single column in both 200-aa chains has occ == 1.0 and identical 2-state diversity
    // (worst-case uniform tie that previously collapsed deterministically onto 0..16), plus a
    // co-evolving C-terminal interface pair at A[185] <-> B[185].
    for r in 0..N_ROWS {
        let mut row_a = vec![b'A'; CHAIN_LEN];
        let mut row_b = vec![b'G'; CHAIN_LEN];
        for col in 0..CHAIN_LEN {
            // 2-state 50/50 split at every column (H = 1.0 bit, occ = 1.0)
            let state = (usize::try_from(r).expect("row index") + (col % 3)) % 2;
            row_a[col] = if state == 0 { b'A' } else { b'V' };
            row_b[col] = if state == 0 { b'G' } else { b'L' };
        }
        // Co-evolving C-terminal interface at col 185 (E<->R on even rows, K<->D on odd rows)
        row_a[185] = if r % 2 == 0 { b'E' } else { b'K' };
        row_b[185] = if r % 2 == 0 { b'R' } else { b'D' };

        push_test_paired_seed_row(
            &mut slab,
            1000 + r,
            &format!("sp{r}"),
            &[&row_a, &row_b],
            0b11,
            r * 2,
        );
    }

    let model = InterChainPmiModel::from_seed_slab(&chains, &slab);
    assert_eq!(model.num_unique_anchor_chains(), 2);

    let anchors_a = model.unique_anchor_cols_for(0);
    let anchors_b: Vec<usize> = model
        .unique_anchor_cols_for(1)
        .iter()
        .map(|&c| c - CHAIN_LEN)
        .collect();
    assert_eq!(anchors_a.len(), 16);
    assert_eq!(anchors_b.len(), 16);

    // Selected anchors must span N-terminal (< 50), central (50..150), and C-terminal (>= 150),
    // never collapsing to 0..16.
    for (label, cols) in [("A", anchors_a), ("B", anchors_b.as_slice())] {
        assert!(
            cols.iter().any(|&c| c < 50),
            "chain {label} anchors missing N-terminal region: {cols:?}"
        );
        assert!(
            cols.iter().any(|&c| (50..150).contains(&c)),
            "chain {label} anchors missing central region: {cols:?}"
        );
        assert!(
            cols.iter().any(|&c| c >= 150),
            "chain {label} anchors missing C-terminal region: {cols:?}"
        );
        assert!(
            *cols.last().expect("non-empty") >= 180,
            "chain {label} anchors failed to reach C-terminus: {cols:?}"
        );
    }
}

#[test]
fn test_b2_pmi_small_sample_abstention_and_gamma_poisson_independence_zeros() {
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

    // 1. Small sample (< 64 rows, e.g. 16 rows) MUST cleanly abstain (all weights == 0.0, score == 0.0).
    let mut small_seeds = PairedMsaSlab::with_num_chains(2);
    for idx in 0..16u32 {
        let parts: [&[u8]; 2] = if idx % 2 == 0 {
            [b"MKVL", b"DEFY"]
        } else {
            [b"MEVL", b"RERY"]
        };
        push_test_paired_seed_row(
            &mut small_seeds,
            100 + idx,
            &format!("sm{idx}"),
            &parts,
            0b11,
            idx * 2,
        );
    }
    let small_model = InterChainPmiModel::from_seed_slab(&chains, &small_seeds);
    assert!(
        small_model
            .pair_block_weights()
            .iter()
            .all(|w| w.iter().all(|&v| v == 0.0)),
        "B2: < 64 seed rows must abstain with exact 0.0 weights"
    );
    let mut probe = Vec::new();
    extract_reference_column_residues(b"MEVLRERY", 8, &mut probe);
    assert_eq!(small_model.score_concatenated_row(&probe), 0.0);

    // 2. Statistically independent 64-row table (exact 2x2 product distribution) AND unseen AAs
    //    must produce exact 0.0 PMI under Gamma-Poisson expected-count shrinkage!
    let mut indep_seeds = PairedMsaSlab::with_num_chains(2);
    for idx in 0..64u32 {
        let parts: [&[u8]; 2] = match idx % 4 {
            0 => [b"MKVL", b"DEFY"],
            1 => [b"MKVL", b"RERY"],
            2 => [b"MEVL", b"DEFY"],
            _ => [b"MEVL", b"RERY"],
        };
        push_test_paired_seed_row(
            &mut indep_seeds,
            200 + idx,
            &format!("in{idx}"),
            &parts,
            0b11,
            idx * 2,
        );
    }
    let indep_model = InterChainPmiModel::from_seed_slab(&chains, &indep_seeds);
    assert_eq!(indep_model.score_concatenated_row(&probe), 0.0);
    // Unseen amino acids (W, C) must also score exact 0.0 (never -2.0 saturation!)
    let mut unseen = Vec::new();
    extract_reference_column_residues(b"MWVLCEFY", 8, &mut unseen);
    assert_eq!(indep_model.score_concatenated_row(&unseen), 0.0);
}

#[test]
fn test_pair_a3m_per_chain_dedup_before_cap_and_sparse_fallback() {
    use super::pmi_decode::finalize_paired_slab_order_and_cap;
    use crate::colabfold::{ColabFoldChainPlan, ColabFoldFilterMode};

    let q_a = vec![Residue::A; 20];
    let q_b = vec![Residue::G; 20];
    let chains = make_chain_queries(&[&q_a, &q_b]);
    let plan = ColabFoldChainPlan::from_chain_queries(&chains);
    let alphabet = b"ACDEFGHIKLMNPQRSTVWY";

    // Build 100 rows:
    // - 80 rows with >=50% cov: 70 per-chain unique, 10 duplicating Chain A of row 0 with fresh Chain B
    // - 20 rows with 30% cov (<50%)
    // Under Filtered + cap=70: all 70 per-chain-unique >=50% rows must fill cap (ZERO <50% rows,
    // ZERO Chain-A duplicates, ZERO poisoning of Chain B!).
    let mut slab = PairedMsaSlab::with_num_chains(2);
    let mut seq_a0 = vec![b'A'; 20];
    seq_a0[0] = b'V';
    for i in 0..70u32 {
        let mut sa = vec![b'A'; 20];
        let mut sb = vec![b'G'; 20];
        // Bijective base-19 encoding over positions (0, 1) guarantees 70 pairwise-distinct
        // non-query sequences (skipping A/G self-letters at index 0).
        let hi = usize::try_from(i / 19).expect("hi") + 1;
        let lo = usize::try_from(i % 19).expect("lo") + 1;
        sa[0] = alphabet[hi];
        sa[1] = alphabet[lo];
        if i == 0 {
            sa = seq_a0.clone();
        }
        sb[0] = alphabet[(hi + 5) % 19 + 1];
        sb[1] = alphabet[(lo + 7) % 19 + 1];
        push_test_paired_seed_row(
            &mut slab,
            1000 + i,
            &format!("u{i}"),
            &[&sa, &sb],
            0b11,
            i * 2,
        );
    }
    // 10 rows sharing seq_a0 on chain A, fresh chain B (must be skipped when >=64 unique exist!)
    for i in 0..10u32 {
        let mut sb = vec![b'G'; 20];
        sb[0] = b'W';
        sb[1] = alphabet[usize::try_from(i + 1).expect("k")];
        push_test_paired_seed_row(
            &mut slab,
            2000 + i,
            &format!("dupA{i}"),
            &[&seq_a0, &sb],
            0b11,
            200 + i * 2,
        );
    }
    // 20 rows with 30% canonical cov (6 AAs + 14 gaps) -> must be excluded when >=64 ge50 exist!
    for i in 0..20u32 {
        let mut sa = vec![b'-'; 20];
        let mut sb = vec![b'-'; 20];
        sa[0..6].fill(b'A');
        sa[5] = alphabet[usize::try_from(i % 20).expect("m")];
        sb[0..6].fill(b'G');
        sb[5] = alphabet[usize::try_from((i + 3) % 20).expect("n")];
        push_test_paired_seed_row(
            &mut slab,
            3000 + i,
            &format!("low{i}"),
            &[&sa, &sb],
            0b11,
            400 + i * 2,
        );
    }

    finalize_paired_slab_order_and_cap(
        &chains,
        &plan,
        &mut slab,
        40,
        ColabFoldFilterMode::Filtered,
        70,
    );
    assert_eq!(slab.len(), 70);
    assert!(
        slab.rows.iter().all(|r| r.tax_id.get() < 2000),
        "All 70 cap slots must go to >=50% per-chain unique rows (no Chain-A dupes, no <50% rows)"
    );
}

#[test]
fn test_pair_a3m_sparse_fallback_non_poisoning_and_cap_zero() {
    use super::pmi_decode::finalize_paired_slab_order_and_cap;
    use crate::colabfold::{ColabFoldChainPlan, ColabFoldFilterMode};

    let q_a = vec![Residue::A; 20];
    let q_b = vec![Residue::G; 20];
    let chains = make_chain_queries(&[&q_a, &q_b]);
    let plan = ColabFoldChainPlan::from_chain_queries(&chains);

    let mut sparse = PairedMsaSlab::with_num_chains(2);
    let q_a_bytes = vec![b'A'; 20];
    let q_b_bytes = vec![b'G'; 20];
    push_test_paired_seed_row(&mut sparse, 1, "qdup", &[&q_a_bytes, &q_b_bytes], 0b11, 0);
    let mut p0_a = vec![b'A'; 20];
    p0_a[0] = b'C';
    let mut p0_b = vec![b'G'; 20];
    p0_b[0] = b'D';
    push_test_paired_seed_row(&mut sparse, 2, "p0", &[&p0_a, &p0_b], 0b11, 2);
    push_test_paired_seed_row(&mut sparse, 3, "p0_exact_dup", &[&p0_a, &p0_b], 0b11, 4);
    let mut p1_a = vec![b'A'; 20];
    p1_a[0] = b'E';
    let mut p1_b = vec![b'G'; 20];
    p1_b[0] = b'F';
    push_test_paired_seed_row(&mut sparse, 4, "p1", &[&p1_a, &p1_b], 0b11, 6);
    // Joint-unique (reuses p0_a, fresh p2_b) — also tests non-poisoning: p2_b must NOT block a later row!
    let mut p2_b = vec![b'G'; 20];
    p2_b[0] = b'H';
    push_test_paired_seed_row(&mut sparse, 5, "joint1", &[&p0_a, &p2_b], 0b11, 8);
    // Fresh Chain A + reuses p2_b: because `joint1` did NOT poison `chain_heads[1]`, this row is PerChainUnique!
    let mut p3_a = vec![b'A'; 20];
    p3_a[0] = b'I';
    push_test_paired_seed_row(&mut sparse, 6, "non_poisoned", &[&p3_a, &p2_b], 0b11, 10);
    // Low-cov (30%) row retained strictly under sparse <64 fallback
    let mut low_a = vec![b'-'; 20];
    low_a[0..6].copy_from_slice(b"KLMNPQ");
    let mut low_b = vec![b'-'; 20];
    low_b[0..6].copy_from_slice(b"RSTVWY");
    push_test_paired_seed_row(&mut sparse, 7, "low_sparse", &[&low_a, &low_b], 0b11, 12);

    finalize_paired_slab_order_and_cap(
        &chains,
        &plan,
        &mut sparse,
        40,
        ColabFoldFilterMode::Filtered,
        64,
    );
    let kept_taxa: Vec<u32> = sparse.rows.iter().map(|r| r.tax_id.get()).collect();
    assert!(
        !kept_taxa.contains(&1),
        "Query exact duplicate must be dropped"
    );
    assert!(
        !kept_taxa.contains(&3),
        "Exact duplicate row must be dropped"
    );
    assert_eq!(
        kept_taxa.len(),
        5,
        "Expected 5 surviving sparse rows: {kept_taxa:?}"
    );
    // Primary >=50% per-chain unique rows (2, 4, 6 — including non-poisoned 6!) must precede
    // backfill rows (5 joint-only, 7 low-cov).
    let pos_6 = kept_taxa
        .iter()
        .position(|&t| t == 6)
        .expect("non_poisoned");
    let pos_5 = kept_taxa.iter().position(|&t| t == 5).expect("joint1");
    let pos_7 = kept_taxa.iter().position(|&t| t == 7).expect("low_sparse");
    assert!(
        pos_6 < pos_5 && pos_5 < pos_7,
        "Expected primary < joint_backfill < low_cov: {kept_taxa:?}"
    );

    // cap == 0 must clear rows, member_seq_ids, and row_chain_seq_ends atomically.
    finalize_paired_slab_order_and_cap(
        &chains,
        &plan,
        &mut sparse,
        40,
        ColabFoldFilterMode::Filtered,
        0,
    );
    assert!(sparse.rows.is_empty());
    assert!(sparse.member_seq_ids.is_empty());
    assert!(sparse.row_chain_seq_ends.is_empty());
}

#[test]
fn tar_nul_sections_emits_uniprot_ox_only_on_real_non_dummy_paired_rows() {
    use super::super::{PairedRowSpanInput, SynthesizedPairedMsa};
    use pvault_storage::metadata::SYNTHETIC_MNEMONIC_TAX_ID_BASE;

    let mut slab = PairedMsaSlab::with_num_chains(2);
    let push_row =
        |slab: &mut PairedMsaSlab, raw_tax: u32, hdr: &str, seq_a: &[u8], seq_b: &[u8]| {
            let seq_start = slab.buf.len();
            slab.buf.extend_from_slice(seq_a);
            let rel_end_a = u32::try_from(slab.buf.len() - seq_start).expect("u32");
            slab.row_chain_seq_ends.push(rel_end_a);
            slab.buf.extend_from_slice(seq_b);
            let rel_end_b = u32::try_from(slab.buf.len() - seq_start).expect("u32");
            slab.row_chain_seq_ends.push(rel_end_b);
            let seq_len = slab.buf.len() - seq_start;
            let header_start = slab.buf.len();
            slab.buf.extend_from_slice(hdr.as_bytes());
            let header_len = slab.buf.len() - header_start;
            slab.member_seq_ids.extend_from_slice(&[None, None]);
            slab.push_checked_span(PairedRowSpanInput {
                tax_id: TaxId::new(raw_tax).expect("valid TaxId"),
                mean_pct_id: Percentage::new(85).expect("pct"),
                present_chains: 2,
                present_chain_mask: 0b11,
                header_start,
                header_len,
                seq_start,
                seq_len,
            })
            .expect("push row");
        };

    // Row 0: real NCBI TaxId (9606), both chains present -> both get ` OX=9606`.
    push_row(
        &mut slab,
        9606,
        "UniRef100_P11111/1-6\tUniRef100_Q22222/1-6\tTaxID=9606",
        b"ACDEFG",
        b"HIKLMN",
    );
    // Row 1: real NCBI TaxId (562), chain 1 is `dummy` (`pairgreedy`) -> chain 0 gets ` OX=562`, chain 1 omits `OX=`.
    push_row(
        &mut slab,
        562,
        "UniRef100_P33333/1-6\tdummy\tTaxID=562",
        b"ACDEFG",
        b"------",
    );
    // Row 2: synthetic mnemonic TaxId (>= SYNTHETIC_MNEMONIC_TAX_ID_BASE) -> omit `OX=`.
    push_row(
        &mut slab,
        SYNTHETIC_MNEMONIC_TAX_ID_BASE + 42,
        "UniRef100_P44444/1-6\tUniRef100_Q55555/1-6\tTaxID=100000042",
        b"ACDEFG",
        b"HIKLMN",
    );
    // Row 3: unknown TaxId == 0 -> omit `OX=`.
    push_row(
        &mut slab,
        0,
        "UniRef100_P66666/1-6\tUniRef100_Q77777/1-6\tTaxID=0",
        b"ACDEFG",
        b"HIKLMN",
    );

    let paired = SynthesizedPairedMsa {
        cardinality_header: "#6,6\t1,1".to_owned(),
        chain_query_rows: vec![
            ("101".to_owned(), b"ACDEFG------".to_vec()),
            ("102".to_owned(), b"------HIKLMN".to_vec()),
        ],
        chain_unpadded_queries: vec![b"ACDEFG".to_vec(), b"HIKLMN".to_vec()],
        disjoint_query_ids: vec![101, 102],
        chain_unique_seq_indices: vec![0, 1],
        slab,
    };

    let bytes = paired.to_tar_nul_sections_bytes(&[101, 102]);
    let sections: Vec<&str> = bytes
        .split(|&b| b == 0)
        .filter(|s| !s.is_empty())
        .map(|s| std::str::from_utf8(s).expect("utf8"))
        .collect();
    assert_eq!(sections.len(), 2);

    let hdrs_0: Vec<&str> = sections[0].lines().filter(|l| l.starts_with('>')).collect();
    let hdrs_1: Vec<&str> = sections[1].lines().filter(|l| l.starts_with('>')).collect();
    assert_eq!(
        hdrs_0,
        vec![
            ">101",
            ">UniRef100_P11111/1-6 OX=9606",
            ">UniRef100_P33333/1-6 OX=562",
            ">UniRef100_P44444/1-6",
            ">UniRef100_P66666/1-6",
        ]
    );
    assert_eq!(
        hdrs_1,
        vec![
            ">102",
            ">UniRef100_Q22222/1-6 OX=9606",
            ">dummy",
            ">UniRef100_Q55555/1-6",
            ">UniRef100_Q77777/1-6",
        ]
    );
}

#[test]
fn colabfold_row_ceilings_and_filter_mode_defaults_match_32k_and_65k() {
    use super::super::{
        ColabFoldFilterMode, DEFAULT_MAX_SEQS_PER_CLUSTER, DEFAULT_MAX_TOTAL_SEQS,
        MAX_COLABFOLD_MSA_ROWS, MAX_COLABFOLD_NOFILTER_MSA_ROWS,
    };

    assert_eq!(DEFAULT_MAX_TOTAL_SEQS.get(), 32_768);
    assert_eq!(MAX_COLABFOLD_MSA_ROWS, 32_768);
    assert_eq!(MAX_COLABFOLD_NOFILTER_MSA_ROWS, 65_536);
    assert_eq!(DEFAULT_MAX_SEQS_PER_CLUSTER.get(), 4_096);
    assert_eq!(ColabFoldFilterMode::Filtered.max_msa_rows(), 32_768);
    assert_eq!(
        ColabFoldFilterMode::Filtered.default_max_msa_rows().get(),
        32_768
    );
    assert_eq!(ColabFoldFilterMode::NoFilter.max_msa_rows(), 65_536);
    assert_eq!(
        ColabFoldFilterMode::NoFilter.default_max_msa_rows().get(),
        65_536
    );
}

#[test]
fn stage2_joint_cap_bounds_total_and_reserves_pmi_winning_seeds() {
    use super::pairing::{AmbiguousSpeciesCsr, WinningParalogSet};
    use super::{MIN_PMI_SEED_ROWS, sort_and_cap_stage2_species};

    let cid = ClusterId::new(1).expect("cid");
    let c1 = ChainTaxCandidate::without_operon_serial(SeqId::new(1).expect("s1"), cid, 90);
    let c2 = ChainTaxCandidate::without_operon_serial(SeqId::new(2).expect("s2"), cid, 90);
    let c3 = ChainTaxCandidate::without_operon_serial(SeqId::new(3).expect("s3"), cid, 85);

    // 150 lower-identity unambiguous `winning` species + 300 higher-identity `ambiguous` species
    // capped at joint budget 200 (>= 2 * MIN_PMI_SEED_ROWS = 128).
    let mut winning = WinningParalogSet::new(2);
    let mut ambiguous = AmbiguousSpeciesCsr::new(2);
    for i in 1..=150u32 {
        let tid = TaxId::new(i).expect("tid");
        winning.push_tuple(tid, 40, 2, 0b11, &[Some(c1), Some(c2)]);
    }
    for i in 1001..=1300u32 {
        let tid = TaxId::new(i).expect("tid");
        ambiguous.push_species_flat_tuples(
            tid,
            2,
            0b11,
            &[Some(c1), Some(c2), Some(c1), Some(c3)],
            &[95, 90],
        );
    }

    sort_and_cap_stage2_species(&mut winning, &mut ambiguous, 200);
    assert_eq!(
        winning.species.len() + ambiguous.species.len(),
        200,
        "joint Stage-2 cap must strictly equal budget when total exceeds budget"
    );
    assert_eq!(
        winning.species.len(),
        MIN_PMI_SEED_ROWS * 2,
        "PMI seed reservation must retain 2 * MIN_PMI_SEED_ROWS (128) winning seeds"
    );
    assert_eq!(ambiguous.species.len(), 72);

    // Sub-threshold budget (< 128) falls back cleanly to pure priority merge without underflow.
    let mut win_small = WinningParalogSet::new(2);
    let mut amb_small = AmbiguousSpeciesCsr::new(2);
    for i in 1..=20u32 {
        win_small.push_tuple(
            TaxId::new(i).expect("tid"),
            50,
            2,
            0b11,
            &[Some(c1), Some(c2)],
        );
        amb_small.push_species_flat_tuples(
            TaxId::new(100 + i).expect("tid"),
            2,
            0b11,
            &[Some(c1), Some(c2), Some(c1), Some(c3)],
            &[80, 75],
        );
    }
    sort_and_cap_stage2_species(&mut win_small, &mut amb_small, 10);
    assert_eq!(win_small.species.len(), 0);
    assert_eq!(amb_small.species.len(), 10);
}

#[test]
fn host_span_class_prioritizes_full_host_orthologs_over_partial_fragments_and_is_permutation_invariant()
 {
    use super::pairing::{
        AmbiguousSpeciesCsr, CandidateHostSpanClass, WinningParalogSet,
        append_species_paralog_candidates,
    };

    assert_eq!(
        CandidateHostSpanClass::classify(121, 939, 95),
        CandidateHostSpanClass::NativeOrFullHost
    );
    assert_eq!(
        CandidateHostSpanClass::classify(121, 939, 55),
        CandidateHostSpanClass::PartialHostFragment
    );
    assert_eq!(
        CandidateHostSpanClass::classify(121, 200, 55),
        CandidateHostSpanClass::NativeOrFullHost
    );

    let cid = ClusterId::new(1).expect("cid");
    // Partial host fragment has higher raw pct_id (95%) than full-length host ortholog (72%),
    // yet full-length host ortholog MUST win primary tuple selection across both chain permutations.
    let partial_frag = ChainTaxCandidate::with_host_span_cov(
        SeqId::new(10).expect("s10"),
        cid,
        95,
        CandidateHostSpanClass::PartialHostFragment,
        55,
    );
    let full_ortholog = ChainTaxCandidate::with_host_span_cov(
        SeqId::new(20).expect("s20"),
        cid,
        72,
        CandidateHostSpanClass::NativeOrFullHost,
        96,
    );
    let shared_collision = ChainTaxCandidate::with_host_span_cov(
        SeqId::new(20).expect("s20"),
        cid,
        99,
        CandidateHostSpanClass::NativeOrFullHost,
        98,
    );
    let partner_full_hi_cov = ChainTaxCandidate::with_host_span_cov(
        SeqId::new(30).expect("s30"),
        cid,
        80,
        CandidateHostSpanClass::NativeOrFullHost,
        94,
    );
    let partner_full_lo_cov = ChainTaxCandidate::with_host_span_cov(
        SeqId::new(25).expect("s25"),
        cid,
        80,
        CandidateHostSpanClass::NativeOrFullHost,
        82,
    );

    let tid = TaxId::new(562).expect("tid");
    let ctx = SpeciesPairingCtx {
        strategy: ParalogPairingStrategy::BestIdentity,
        operon_gate: OperonTaxonomyEligibility::NonProkaryoticForbidden,
        lazy_meta: None,
    };

    // Permutation A: (chain0, chain1) with cross-chain SeqId(20) collision forcing PrimaryDisjointSearch
    let mut win_a = WinningParalogSet::new(2);
    let mut amb_a = AmbiguousSpeciesCsr::new(2);
    let c0_list = [partial_frag, full_ortholog];
    let c1_list = [shared_collision, partner_full_lo_cov, partner_full_hi_cov];
    append_species_paralog_candidates(tid, &[&c0_list, &c1_list], ctx, &mut win_a, &mut amb_a);

    // Permutation B: (chain1, chain0)
    let mut win_b = WinningParalogSet::new(2);
    let mut amb_b = AmbiguousSpeciesCsr::new(2);
    append_species_paralog_candidates(tid, &[&c1_list, &c0_list], ctx, &mut win_b, &mut amb_b);

    assert_eq!(amb_a.species.len(), 1);
    assert_eq!(amb_b.species.len(), 1);
    let primary_a = amb_a.tuple_slice(amb_a.tuple_range(0).start);
    let primary_b = amb_b.tuple_slice(amb_b.tuple_range(0).start);

    // Optimal disjoint NativeOrFullHost tuple is (full_ortholog=20, partner_full_hi_cov=30)
    // because picking partial_frag(10) drops weighted_host_slots from 2 -> 1, and between
    // equal-pct partner_full_hi_cov(cov=94) vs partner_full_lo_cov(cov=82), higher mem_cov wins!
    assert_eq!(primary_a[0].expect("c0").seq_id.get(), 20);
    assert_eq!(primary_a[1].expect("c1").seq_id.get(), 30);
    assert_eq!(primary_b[0].expect("c0").seq_id.get(), 30);
    assert_eq!(primary_b[1].expect("c1").seq_id.get(), 20);

    // Partial-only fallback: when NO full-length host member exists, partial fragment still survives.
    let mut win_fb = WinningParalogSet::new(2);
    let mut amb_fb = AmbiguousSpeciesCsr::new(2);
    let p_only = [partial_frag];
    let p_partner = [partner_full_hi_cov];
    append_species_paralog_candidates(tid, &[&p_only, &p_partner], ctx, &mut win_fb, &mut amb_fb);
    assert_eq!(win_fb.species.len(), 1);
    assert_eq!(win_fb.tuple_slice(0)[0].expect("c0").seq_id.get(), 10);
}

#[test]
fn host_span_class_high_arity_alternative_ranking_prefers_full_host() {
    use super::pairing::{
        AmbiguousSpeciesCsr, CandidateHostSpanClass, WinningParalogSet,
        append_species_paralog_candidates,
    };

    let cid = ClusterId::new(1).expect("cid");
    let tid = TaxId::new(562).expect("tid");
    let ctx = SpeciesPairingCtx {
        strategy: ParalogPairingStrategy::BestIdentity,
        operon_gate: OperonTaxonomyEligibility::NonProkaryoticForbidden,
        lazy_meta: None,
    };
    let mk = |id: u32, pct: u8, cls: CandidateHostSpanClass, cov: u8| {
        ChainTaxCandidate::with_host_span_cov(SeqId::new(id).expect("sid"), cid, pct, cls, cov)
    };
    let s0 = [
        mk(101, 90, CandidateHostSpanClass::NativeOrFullHost, 95),
        mk(102, 85, CandidateHostSpanClass::PartialHostFragment, 55),
    ];
    let s1 = [
        mk(201, 90, CandidateHostSpanClass::NativeOrFullHost, 95),
        mk(202, 84, CandidateHostSpanClass::PartialHostFragment, 55),
    ];
    let s2 = [
        mk(301, 90, CandidateHostSpanClass::NativeOrFullHost, 95),
        mk(302, 83, CandidateHostSpanClass::PartialHostFragment, 55),
    ];
    let s3 = [
        mk(401, 90, CandidateHostSpanClass::NativeOrFullHost, 95),
        mk(402, 82, CandidateHostSpanClass::PartialHostFragment, 55),
    ];
    let s4 = [
        mk(501, 90, CandidateHostSpanClass::NativeOrFullHost, 95),
        mk(502, 60, CandidateHostSpanClass::NativeOrFullHost, 92),
    ];
    let mut win_5 = WinningParalogSet::new(5);
    let mut amb_5 = AmbiguousSpeciesCsr::new(5);
    append_species_paralog_candidates(tid, &[&s0, &s1, &s2, &s3, &s4], ctx, &mut win_5, &mut amb_5);
    assert_eq!(amb_5.species.len(), 1);
    let range_5 = amb_5.tuple_range(0);
    assert_eq!(range_5.len(), 5);
    // First alternative tuple (index 1, right after primary) MUST pick slot 4's NativeOrFullHost
    // runner-up (SeqId 502) despite lower pct_id (60% vs 85%) because it preserves all 5 full-host slots!
    let alt_best = amb_5.tuple_slice(range_5.start + 1);
    assert_eq!(alt_best[4].expect("c4").seq_id.get(), 502);
}
