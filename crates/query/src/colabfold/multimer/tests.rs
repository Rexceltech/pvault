use super::super::{MsaHeaderFormat, PairedMsaQuery, ParalogPairingStrategy, VaultReader};
use super::pairing::{
    AmbiguousSpeciesCsr, ChainTaxCandidate, WinningParalogSet, append_species_paralog_candidates,
    append_winning_paralog_tuple,
};
use super::pmi_decode::{InterChainPmiModel, extract_reference_column_residues};
use super::{ChainQuery, PairedMsaSlab};
use crate::reader::search::VaultSearchExt;
use pvault_core::types::{ClusterId, Percentage, Residue, SeqId, TaxId};
use std::num::NonZeroU32;

#[test]
fn test_operon_proximity_cross_chain_seq_id_deduplication_across_three_chains() {
    let cid = ClusterId::new(0).unwrap();
    let tid = TaxId::new(562).unwrap();
    let c0 = [ChainTaxCandidate {
        seq_id: SeqId::new(10).unwrap(),
        cluster_id: cid,
        pct_id: 90,
        has_operon_id: true,
        acc_rank: 100,
    }];
    // Chain 1 picks SeqId(11) at rank 101
    let c1 = [ChainTaxCandidate {
        seq_id: SeqId::new(11).unwrap(),
        cluster_id: cid,
        pct_id: 88,
        has_operon_id: true,
        acc_rank: 101,
    }];
    // Chain 2 has both SeqId(11) at rank 101 (already used by Chain 1!) and SeqId(12) at rank 102
    let c2 = [
        ChainTaxCandidate {
            seq_id: SeqId::new(11).unwrap(),
            cluster_id: cid,
            pct_id: 95,
            has_operon_id: true,
            acc_rank: 101,
        },
        ChainTaxCandidate {
            seq_id: SeqId::new(12).unwrap(),
            cluster_id: cid,
            pct_id: 85,
            has_operon_id: true,
            acc_rank: 102,
        },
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
    let c0 = [ChainTaxCandidate {
        seq_id: SeqId::new(1).unwrap(),
        cluster_id: cid,
        pct_id: 95,
        has_operon_id: true,
        acc_rank: 100,
    }];
    // SeqId(2) is operon-proximal (acc_rank 101, dist 1) with pct_id 80;
    // SeqId(3) is distant (acc_rank 500, dist 400) with pct_id 83.
    // Without the old +5 operon bonus, SeqId(3) (83% > 80%) must win under BestIdentity.
    let c1 = [
        ChainTaxCandidate {
            seq_id: SeqId::new(2).unwrap(),
            cluster_id: cid,
            pct_id: 80,
            has_operon_id: true,
            acc_rank: 101,
        },
        ChainTaxCandidate {
            seq_id: SeqId::new(3).unwrap(),
            cluster_id: cid,
            pct_id: 83,
            has_operon_id: true,
            acc_rank: 500,
        },
    ];
    // On a tie in pct_id (both 84%), closer rank distance to Chain 1's rank (500) wins (SeqId(4) at 502 vs SeqId(5) at 900),
    // while SeqId(3) (already used by Chain 1 with 90%) is excluded by cross-chain deduplication.
    let c2 = [
        ChainTaxCandidate {
            seq_id: SeqId::new(3).unwrap(),
            cluster_id: cid,
            pct_id: 90,
            has_operon_id: true,
            acc_rank: 500,
        },
        ChainTaxCandidate {
            seq_id: SeqId::new(4).unwrap(),
            cluster_id: cid,
            pct_id: 84,
            has_operon_id: true,
            acc_rank: 502,
        },
        ChainTaxCandidate {
            seq_id: SeqId::new(5).unwrap(),
            cluster_id: cid,
            pct_id: 84,
            has_operon_id: true,
            acc_rank: 900,
        },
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
        ChainTaxCandidate {
            seq_id: SeqId::new(10).unwrap(),
            cluster_id: cid,
            pct_id: 90,
            has_operon_id: true,
            acc_rank: 100,
        },
        ChainTaxCandidate {
            seq_id: SeqId::new(20).unwrap(),
            cluster_id: cid,
            pct_id: 82,
            has_operon_id: true,
            acc_rank: 500,
        },
    ];
    let c1 = [
        ChainTaxCandidate {
            seq_id: SeqId::new(11).unwrap(),
            cluster_id: cid,
            pct_id: 88,
            has_operon_id: true,
            acc_rank: 101,
        },
        ChainTaxCandidate {
            seq_id: SeqId::new(21).unwrap(),
            cluster_id: cid,
            pct_id: 80,
            has_operon_id: true,
            acc_rank: 502,
        },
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
    let euk_c0 = [ChainTaxCandidate {
        seq_id: SeqId::new(30).unwrap(),
        cluster_id: cid,
        pct_id: 91,
        has_operon_id: true,
        acc_rank: 100,
    }];
    let euk_c1 = [ChainTaxCandidate {
        seq_id: SeqId::new(31).unwrap(),
        cluster_id: cid,
        pct_id: 89,
        has_operon_id: true,
        acc_rank: 9_000,
    }];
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
