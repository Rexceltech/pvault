use super::projection::{ScoredProjectedRowSpan, dedup_identical_seq_projections};
use super::{
    ColabFoldSearchMode, DEFAULT_OPERON_MAX_RANK_DELTA, ParalogPairingStrategy, SeqId,
    compute_stratified_cluster_quotas, filter_and_stratify_projected_rows, parse_colabfold_fasta,
    select_strided_range_ids, select_strided_slice_ids,
};
use crate::reader::ExportedA3mRow;
use pvault_core::search::{
    QscHalfBitsPerColX10, clip_a3m_terminal_target_overhangs_in_place,
    compute_projected_a3m_metrics_ascii, compute_projected_indel_profile,
};
use pvault_core::types::ConstructSpan1;
use roaring::RoaringBitmap;
use std::num::NonZeroU32;

#[test]
fn test_colabfold_search_mode_from_wire_mode_strict_msa_vs_pair() {
    use super::{ColabFoldEnvMode, ColabFoldFilterMode, ColabFoldWireMode, MultimerPairCoverage};

    assert_eq!(
        ColabFoldSearchMode::from_wire_mode("env", 1),
        ColabFoldSearchMode::UnpairedOnly
    );
    assert_eq!(
        ColabFoldSearchMode::from_wire_mode("env", 2),
        ColabFoldSearchMode::UnpairedOnly,
        "mode=env on multimer /ticket/msa must default to UnpairedOnly"
    );
    assert_eq!(
        ColabFoldSearchMode::from_wire_mode("unpaired", 2),
        ColabFoldSearchMode::UnpairedOnly
    );
    assert_eq!(
        ColabFoldSearchMode::from_wire_mode("paired", 2),
        ColabFoldSearchMode::PairedOnly
    );
    assert_eq!(
        ColabFoldSearchMode::from_wire_mode("all", 2),
        ColabFoldSearchMode::UnpairedOnly,
        "api.colabfold.com mode=all must map strictly to UnpairedOnly + PrimaryOnly + Filtered"
    );
    assert_eq!(
        ColabFoldEnvMode::from_wire_mode("all"),
        ColabFoldEnvMode::PrimaryOnly
    );
    assert_eq!(
        ColabFoldEnvMode::from_wire_mode("env"),
        ColabFoldEnvMode::IncludeEnvDb
    );
    assert_eq!(
        ColabFoldSearchMode::from_wire_mode("unpaired+paired", 2),
        ColabFoldSearchMode::UnpairedAndPaired
    );
    assert_eq!(
        ColabFoldSearchMode::from_wire_mode("unpaired paired", 2),
        ColabFoldSearchMode::UnpairedAndPaired
    );
    let r_all = ColabFoldWireMode::parse("all").unwrap().resolve(2);
    assert_eq!(r_all.search_mode, ColabFoldSearchMode::UnpairedOnly);
    assert_eq!(r_all.env_mode, ColabFoldEnvMode::PrimaryOnly);
    assert_eq!(r_all.filter_mode, ColabFoldFilterMode::Filtered);
    assert_eq!(r_all.pair_coverage, MultimerPairCoverage::Greedy);
}

#[test]
fn test_parse_colabfold_fasta_inline_escaped_newlines() {
    let single = parse_colabfold_fasta(r">101\nACDEFGHIKLMNPQRSTVWY").unwrap();
    assert_eq!(single.len(), 1);
    assert_eq!(single[0].header, "101");
    assert_eq!(single[0].residues.len(), 20);

    let multimer =
        parse_colabfold_fasta(r">chainA desc\r\nACDEF\nGHIKL\n>chainB\nMNPQRSTVWY").unwrap();
    assert_eq!(multimer.len(), 2);
    assert_eq!(multimer[0].header, "chainA");
    assert_eq!(multimer[0].raw_header, "chainA desc");
    assert_eq!(multimer[0].residues.len(), 10);
    assert_eq!(multimer[1].header, "chainB");
    assert_eq!(multimer[1].raw_header, "chainB");
    assert_eq!(multimer[1].residues.len(), 10);
}

#[test]
fn test_paralog_pairing_strategy_wire_aliases() {
    for greedy_alias in [
        "greedy",
        "GREEDY",
        "best",
        "BEST",
        "best_identity",
        "best-identity",
        "  best ",
    ] {
        assert_eq!(
            ParalogPairingStrategy::parse_strict_wire(greedy_alias).expect(greedy_alias),
            ParalogPairingStrategy::BestIdentity
        );
    }
    for operon_alias in ["operon", "OPERON", "operon_proximity", "operon-proximity"] {
        assert_eq!(
            ParalogPairingStrategy::parse_strict_wire(operon_alias).expect(operon_alias),
            ParalogPairingStrategy::OperonProximity {
                max_rank_delta: DEFAULT_OPERON_MAX_RANK_DELTA,
            }
        );
    }
    for (raw, expected) in [
        ("OPERON:35", 35),
        ("operon_proximity:7", 7),
        ("operon-proximity: 12", 12),
    ] {
        assert_eq!(
            ParalogPairingStrategy::parse_strict_wire(raw).expect(raw),
            ParalogPairingStrategy::OperonProximity {
                max_rank_delta: NonZeroU32::new(expected).unwrap(),
            }
        );
    }
    for bad in [
        "",
        "   ",
        "unknown",
        "badstrat",
        "operon:",
        "operon:0",
        "operon:-5",
        "operon:abc",
        "operon:99999999999",
    ] {
        assert!(
            ParalogPairingStrategy::parse_strict_wire(bad).is_err(),
            "expected strict rejection for `{bad}`"
        );
    }
}

#[test]
fn test_stratified_water_filling_cluster_quotas() {
    // 4 clusters with capacities [256, 256, 10, 1] and total budget 100:
    // Base pass: [1, 1, 1, 1] (rem 96) -> water-filled across remaining capacities:
    // Cluster 3 caps at 1, Cluster 2 caps at 10, Clusters 0 and 1 split the rest (45 and 44).
    let quotas = compute_stratified_cluster_quotas(&[256, 256, 10, 1], 100);
    assert_eq!(quotas, vec![45, 44, 10, 1]);
    assert_eq!(quotas.iter().sum::<usize>(), 100);

    // When total budget is smaller than the number of clusters, top-ranked clusters get 1 row each.
    let tight = compute_stratified_cluster_quotas(&[50, 50, 50, 50, 50], 3);
    assert_eq!(tight, vec![1, 1, 1, 0, 0]);
}

#[test]
fn test_strided_range_and_slice_member_selection() {
    let empty_bm = RoaringBitmap::new();
    // Quota 1 always picks the centroid (first_seq_id)
    assert_eq!(select_strided_range_ids(100, 50, 1, &empty_bm), vec![100]);
    // Quota 5 across [100..109) (m = 9): i * 8 / 4 -> offsets 0, 2, 4, 6, 8
    assert_eq!(
        select_strided_range_ids(100, 9, 5, &empty_bm),
        vec![100, 102, 104, 106, 108]
    );
    // Slice variant matches range variant
    let cands: Vec<u32> = (100..109).collect();
    assert_eq!(
        select_strided_slice_ids(&cands, 5),
        vec![100, 102, 104, 106, 108]
    );
}

#[test]
fn test_compute_projected_a3m_metrics_with_insertions_and_gaps() {
    let q = b"ACDEFGHIKL";
    // Exact match with lowercase insertions -> 100% cov, 100% qid
    let m1 = compute_projected_a3m_metrics_ascii(q, b"ACDEvvFGHIKL", None);
    assert_eq!((m1.qcov, m1.qid), (100, 100));
    // 50% coverage (5 aligned, 5 gaps), 3/5 = 60% identity
    let m2 = compute_projected_a3m_metrics_ascii(q, b"ACDPP-----", None);
    assert_eq!((m2.qcov, m2.qid), (50, 60));
    // 30% coverage fragment
    let m3 = compute_projected_a3m_metrics_ascii(q, b"ACD-------", None);
    assert_eq!((m3.qcov, m3.qid), (30, 100));
}

#[test]
fn test_filter_and_stratify_projected_rows_drops_short_fragments_when_full_length_present() {
    let q = b"ACDEFGHIKL";
    let rows = vec![
        ExportedA3mRow {
            seq_id: SeqId::new(1),
            header: ">full1".to_string(),
            a3m_ascii: b"ACDEFGHIKL".to_vec(),
        },
        ExportedA3mRow {
            seq_id: SeqId::new(2),
            header: ">full2".to_string(),
            a3m_ascii: b"ACDEF-----".to_vec(), // 50% cov
        },
        ExportedA3mRow {
            seq_id: SeqId::new(3),
            header: ">frag".to_string(),
            a3m_ascii: b"ACD-------".to_vec(), // 30% cov (< 50% floor, since 2/3 >= 50%)
        },
    ];
    // When max_total = 2, only the two >= 50% coverage rows should be retained
    let filtered = filter_and_stratify_projected_rows(q, rows, 2);
    assert_eq!(filtered.len(), 2);
    assert_eq!(filtered[0].header, ">full1");
    assert_eq!(filtered[1].header, ">full2");
}

#[test]
fn test_filter_and_stratify_projected_rows_front_loads_diverse_lineages() {
    let q = b"ACDEFGHIKL";
    let rows = vec![
        ExportedA3mRow {
            seq_id: SeqId::new(1),
            header: ">rep1_100pct".to_string(),
            a3m_ascii: b"ACDEFGHIKL".to_vec(),
        },
        ExportedA3mRow {
            seq_id: SeqId::new(2),
            header: ">dup1_90pct_to_rep1".to_string(),
            // 9/10 matches to rep1 -> Tier 3 (>= 90% redundant)
            a3m_ascii: b"ACDEFGHIKV".to_vec(),
        },
        ExportedA3mRow {
            seq_id: SeqId::new(3),
            header: ">mod1_80pct_to_rep1".to_string(),
            // 8/10 matches to rep1 -> Tier 2 (80%..90% redundant)
            a3m_ascii: b"ACDEFGHIVW".to_vec(),
        },
        ExportedA3mRow {
            seq_id: SeqId::new(4),
            header: ">rep2_60pct_to_rep1".to_string(),
            // 6/10 matches to rep1 -> Tier 1 (< 80% redundant, new diverse lineage)
            a3m_ascii: b"ACDEFGMNPQ".to_vec(),
        },
        ExportedA3mRow {
            seq_id: SeqId::new(5),
            header: ">rep3_40pct_to_rep1_and_rep2".to_string(),
            // 4/10 matches to rep1 and 4/10 to rep2 -> Tier 1 (< 80% redundant)
            a3m_ascii: b"ACDEQRSTVW".to_vec(),
        },
    ];

    let ordered = filter_and_stratify_projected_rows(q, rows, 10);
    let headers: Vec<&str> = ordered.iter().map(|r| r.header.as_str()).collect();
    assert_eq!(
        headers,
        vec![
            ">rep1_100pct",
            ">rep2_60pct_to_rep1",
            ">rep3_40pct_to_rep1_and_rep2",
            ">mod1_80pct_to_rep1",
            ">dup1_90pct_to_rep1",
        ],
        "Tier 1 (<80% mutually diverse) must precede Tier 2 (80..90%) and Tier 3 (>=90%) without dropping rows"
    );
}

#[test]
fn test_front_load_diverse_projected_indices_demotes_redundant_50pct_fragment() {
    // 40-residue query
    let q = b"ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY";
    let rows = vec![
        ExportedA3mRow {
            seq_id: SeqId::new(1),
            header: ">rep1_full_100pct".to_string(),
            a3m_ascii: b"ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY".to_vec(),
        },
        ExportedA3mRow {
            seq_id: SeqId::new(2),
            header: ">frag1_50pct_cov_100pct_id_to_rep1".to_string(),
            // 20/40 non-gap coverage (50%), 20/20 (100%) overlap identity with rep1 -> Tier 3 redundant!
            a3m_ascii: b"ACDEFGHIKLMNPQRSTVWY--------------------".to_vec(),
        },
        ExportedA3mRow {
            seq_id: SeqId::new(3),
            header: ">rep2_diverse_full".to_string(),
            // 0/40 identity to rep1 -> Tier 1 diverse lineage
            a3m_ascii: b"WWWWWWWWWWWWWWWWWWWWYYYYYYYYYYYYYYYYYYYY".to_vec(),
        },
    ];

    let ordered = filter_and_stratify_projected_rows(q, rows, 10);
    let headers: Vec<&str> = ordered.iter().map(|r| r.header.as_str()).collect();
    assert_eq!(
        headers,
        vec![
            ">rep1_full_100pct",
            ">rep2_diverse_full",
            ">frag1_50pct_cov_100pct_id_to_rep1",
        ],
        "100%-identical 50%-coverage fragment (20 >= 16 shared non-gap columns) must be demoted behind diverse Tier-1 lineages"
    );
}

#[test]
fn test_front_load_diverse_preserves_orthogonal_domains_sharing_17aa_linker_and_dot_gaps() {
    // 200-aa two-domain query:
    // - domA covers [0..100] (100 non-gap cols), sharing a 17-aa identical linker [83..100] with domB
    // - domB covers [83..183] (100 non-gap cols), using '.' dot-gaps outside its domain
    // - dup_domA is an exact copy of domA (100/100 = 100% -> Tier 3)
    // Under Steinegger et al. (2019) min(non_gap_a, non_gap_b) = 100 denominator,
    // domA vs domB identity is 17/100 = 17% (< 80% -> BOTH remain Tier 1!).
    let mut dom_a = vec![b'-'; 200];
    dom_a[..83].fill(b'A');
    dom_a[83..100].fill(b'G'); // 17-aa shared linker

    let mut dom_b = vec![b'.'; 200];
    dom_b[83..100].fill(b'G'); // 17-aa shared linker
    dom_b[100..183].fill(b'W');

    let rows: [&[u8]; 3] = [&dom_a, &dom_a, &dom_b];
    let ordered = super::front_load_diverse_projected_indices(200, |i| rows[i], vec![0, 1, 2]);
    assert_eq!(
        ordered,
        vec![0, 2, 1],
        "Orthogonal-domain homolog domB sharing only a 17-aa linker (17/100=17%) with dot-gaps must stay Tier 1 ahead of duplicate domA"
    );
}

#[test]
fn test_two_domain_500aa_query_retains_100aa_secondary_domain_homologs() -> anyhow::Result<()> {
    use super::{MultiClusterMsaQuery, VaultColabFoldExt};
    use pvault_core::types::{Residue, TopologyMode};
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use std::fmt::Write as _;
    use std::io::Cursor;

    // 500-aa query: 350-aa Domain A (70% global cov) + 50-aa linker + 100-aa Domain B (20% global cov)
    let dom_a_pat = b"MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSG";
    let dom_a: Vec<u8> = dom_a_pat.iter().copied().cycle().take(350).collect();
    let linker: Vec<u8> = b"GGGGS".iter().copied().cycle().take(50).collect();
    let dom_b_pat = b"HPHWFRKCLVNDYTWQSMPCVGHKLMNPQRTWYCFGHIKLMNPQRSTVWY";
    let dom_b: Vec<u8> = dom_b_pat.iter().copied().cycle().take(100).collect();
    let mut query_ascii = Vec::with_capacity(500);
    query_ascii.extend_from_slice(&dom_a);
    query_ascii.extend_from_slice(&linker);
    query_ascii.extend_from_slice(&dom_b);
    assert_eq!(query_ascii.len(), 500);

    // 1) Plan-free `filter_and_stratify_projected_rows`: 70 Domain A homologs + 8 Domain B homologs
    let mut raw_rows = Vec::with_capacity(78);
    for i in 0..70u32 {
        let mut a3m = dom_a.clone();
        a3m[usize::try_from(i).unwrap() % 350] = b'A';
        a3m.resize(500, b'-');
        raw_rows.push(ExportedA3mRow {
            seq_id: SeqId::new(i + 1),
            header: format!(">domA_{i}"),
            a3m_ascii: a3m,
        });
    }
    for j in 0..8u32 {
        let mut a3m = vec![b'-'; 400];
        let mut db = dom_b.clone();
        db[usize::try_from(j).unwrap() % 100] = b'V';
        a3m.extend_from_slice(&db);
        raw_rows.push(ExportedA3mRow {
            seq_id: SeqId::new(100 + j),
            header: format!(">domB_{j}"),
            a3m_ascii: a3m,
        });
    }
    let filtered = filter_and_stratify_projected_rows(&query_ascii, raw_rows, 200);
    let retained_dom_b = filtered
        .iter()
        .filter(|r| r.header.starts_with(">domB_"))
        .count();
    assert_eq!(
        retained_dom_b, 8,
        "All 8 homologs of 100-aa Domain B must survive global >=50% filter on 500-aa query"
    );

    // 2) Full end-to-end `synthesize_query_msa` across a synthetic 2-family `.pvault`
    let mut sto = String::from("# STOCKHOLM 1.0\n#=GF ID DomA_350\n#=GF AC PF20001.1\n");
    let dom_a_str = std::str::from_utf8(&dom_a)?;
    for i in 0..68usize {
        let mut s = dom_a.clone();
        s[i % 350] = b'A';
        let _ = writeln!(sto, "DOMA_{i:02}/1-350 {}", std::str::from_utf8(&s)?);
    }
    let _ = writeln!(sto, "DOMA_WT/1-350 {dom_a_str}\n//");
    sto.push_str("# STOCKHOLM 1.0\n#=GF ID DomB_100\n#=GF AC PF20002.1\n");
    for j in 0..6usize {
        let mut s = dom_b.clone();
        if j > 0 {
            s[j % 100] = b'V';
        }
        let _ = writeln!(sto, "DOMB_{j:02}/1-100 {}", std::str::from_utf8(&s)?);
    }
    sto.push_str("//\n");

    let tmp = tempfile::tempdir()?;
    let vault_path = tmp.path().join("colabfold_2dom.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    writer.finish(&vault_path)?;

    let reader = VaultReader::open(LocalMmapStorage::open(&vault_path)?)?;
    let q_res: Vec<Residue> = query_ascii
        .iter()
        .map(|&b| Residue::from_ascii(b).expect("valid"))
        .collect();
    let bundle = reader.synthesize_query_msa(&MultiClusterMsaQuery::new("101", &q_res))?;
    assert_eq!(bundle.matched_clusters.len(), 2);
    let has_dom_a = bundle
        .member_slab
        .iter_rows()
        .any(|(_, hdr, _)| hdr.contains("DOMA_"));
    let has_dom_b = bundle
        .member_slab
        .iter_rows()
        .any(|(_, hdr, _)| hdr.contains("DOMB_"));
    assert!(
        has_dom_a && has_dom_b,
        "Synthesized MSA must retain both DomA and DomB rows"
    );
    Ok(())
}

#[test]
fn test_dedup_identical_seq_projections_collapses_identical_rescues_and_keeps_disjoint_repeats() {
    let sid = SeqId::new(7).expect("nonzero");
    let full_a3m = b"ACDEFGHIKLMNPQRSTVWY".to_vec();
    let rep1_a3m = b"ACDEFGHIKL----------".to_vec();
    let rep2_a3m = b"----------MNPQRSTVWY".to_vec();
    let mut chunk = crate::reader::A3mChunkSlab::default();
    let mut mk_row = |a3m_ascii: &[u8], qcov: u8, domain_cov: u8, g: u16| {
        chunk
            .push_row_slices(Some(sid), b">m7", a3m_ascii)
            .expect("push_row_slices");
        let span = *chunk.rows.last().expect("pushed");
        let row_len = u16::try_from(a3m_ascii.len()).unwrap_or(u16::MAX);
        ScoredProjectedRowSpan {
            cluster_idx: 0,
            span,
            seq_len: row_len,
            row_span: pvault_core::types::EmittedRowSpan::full_length(row_len),
            qcov,
            qid: 90,
            domain_cov,
            domain_group: Some(g),
            non_gap_cols: 10,
            x_cols: 0,
            aligned_query_span: ConstructSpan1::from_raw_1based(1, 20),
            qsc_gapped: QscHalfBitsPerColX10::MMSEQS_QSC_DEFAULT,
            qsc_mmseqs: QscHalfBitsPerColX10::MMSEQS_QSC_DEFAULT,
        }
    };

    let mut rows = vec![
        mk_row(&full_a3m, 100, 80, 0),
        mk_row(&full_a3m, 100, 95, 1),
        mk_row(&rep1_a3m, 50, 100, 0),
        mk_row(&rep2_a3m, 50, 100, 1),
    ];
    let bufs = [chunk.buf];
    dedup_identical_seq_projections(&mut rows, &bufs);
    assert_eq!(rows.len(), 3);
    assert_eq!(rows[0].domain_cov, 95);
    assert_eq!(rows[1].seq(&bufs), rep1_a3m.as_slice());
    assert_eq!(rows[2].seq(&bufs), rep2_a3m.as_slice());
}

#[test]
fn test_universal_overhang_clipper_strips_trailing_lowercase_before_trailing_gaps_and_rebases_span()
{
    // Leading: "mmm--" (3 lowercase + 2 query gaps before first aligned 'A')
    // Core: "ACgDE" (4 query cols [2..=5] + 1 internal insertion 'g' => 5 non-gap residues)
    // Trailing: "kkk--" (3 lowercase BEFORE 2 trailing query '-' gaps!)
    // Total original non-gap residues = 3 + 5 + 3 = 11, starting at member residue 5 (5..=15).
    let mut buf = b"PREFIXmmm--ACgDEkkk--".to_vec();
    let seq_start = 6;
    let orig_span = pvault_core::types::EmittedRowSpan {
        member_start_1based: 5,
        emitted_non_gap_len: 11,
    };
    let rebased = clip_a3m_terminal_target_overhangs_in_place(&mut buf, seq_start, 8, orig_span);
    assert_eq!(&buf[seq_start..], b"--ACgDE--");
    assert_eq!(rebased.member_start_1based, 8);
    assert_eq!(rebased.emitted_non_gap_len, 5);
    let non_gap_emitted = buf[seq_start..]
        .iter()
        .filter(|&&b| b.is_ascii_alphabetic())
        .count();
    assert_eq!(non_gap_emitted, usize::from(rebased.emitted_non_gap_len));
}

#[test]
fn test_projected_indel_profile_skip_guard_zero_dp_on_gapless_shorter_and_multidomain() {
    // 1) Gapless 70-aa shorter homolog aligned across 70 columns of a 100-aa query -> 0 DP!
    let mut shorter_a3m = vec![b'-'; 15];
    shorter_a3m.extend(core::iter::repeat_n(b'A', 70));
    shorter_a3m.extend(core::iter::repeat_n(b'-', 15));
    let prof_short = compute_projected_indel_profile(100, &shorter_a3m);
    assert_eq!(prof_short.non_gap_cols, 70);
    assert_eq!(prof_short.internal_del_cols, 0);
    assert_eq!(prof_short.internal_ins_residues, 0);
    assert!(
        !prof_short.needs_direct_pssm_realignment(70, 100),
        "Gapless shorter homolog (70 aa on 100 aa query) must skip DP"
    );
    assert!(
        prof_short.needs_direct_pssm_realignment(90, 100),
        "90-aa homolog aligned on only 70 cols must trigger direct PSSM DP"
    );

    // 2) Gapless 400-aa multi-domain homolog clipped to 100 columns of a 100-aa query -> 0 DP!
    let multidom_a3m = vec![b'M'; 100];
    let prof_multi = compute_projected_indel_profile(100, &multidom_a3m);
    assert_eq!(prof_multi.non_gap_cols, 100);
    assert!(
        !prof_multi.needs_direct_pssm_realignment(400, 100),
        "Clipped gapless 400-aa multi-domain homolog covering all 100 query cols must skip DP"
    );
}

#[test]
fn test_resolve_disjoint_colabfold_query_ids_handles_colliding_and_mixed_headers() {
    let mk = |raw: &str| parse_colabfold_fasta(raw).expect("valid fasta");
    assert_eq!(
        super::resolve_disjoint_colabfold_query_ids(&mk(">205\nACDEFG\n>310\nMNPQRS\n")),
        vec![205, 310],
        "Mutually distinct explicit u32 headers must be preserved"
    );
    assert_eq!(
        super::resolve_disjoint_colabfold_query_ids(&mk(">102\nACDEFG\n>chainB\nMNPQRS\n")),
        vec![101, 102],
        "Mixed integer + named headers must normalize request-wide to [101, 102] without colliding on 102"
    );
    assert_eq!(
        super::resolve_disjoint_colabfold_query_ids(&mk(">101\nACDEFG\n>101\nMNPQRS\n")),
        vec![101, 102],
        "Duplicate integer headers must normalize to disjoint [101, 102]"
    );
    assert_eq!(
        super::resolve_disjoint_colabfold_query_ids(&mk(">1GGR_A\nACDEFG\n>1GGR_B\nMNPQRS\n")),
        vec![101, 102],
        "Named PDB chain headers must normalize to [101, 102]"
    );
}

#[test]
fn test_precap_exact_match_dedup_keeps_highest_domain_cov_and_collapses_insertions() {
    let q = b"ACDEFGHIKLMNPQRSTVWY";
    // Same normalized match columns despite different lowercase insertions -> must collapse to 1 row
    // keeping earliest idx when (domain_cov, qcov, qid) tie.
    let rows = vec![
        ExportedA3mRow {
            seq_id: SeqId::new(1),
            header: ">dup_first".to_string(),
            a3m_ascii: b"ACDEFaaGHIKLMNPQRSTVWY".to_vec(),
        },
        ExportedA3mRow {
            seq_id: SeqId::new(2),
            header: ">dup_second".to_string(),
            a3m_ascii: b"ACDEFGHIKLbbMNPQRSTVWY".to_vec(),
        },
        ExportedA3mRow {
            seq_id: SeqId::new(3),
            header: ">distinct_homolog".to_string(),
            a3m_ascii: b"ACDEFGHIKLWWWWWWWWWW".to_vec(),
        },
    ];
    let out = filter_and_stratify_projected_rows(q, rows, 10);
    let headers: Vec<&str> = out.iter().map(|r| r.header.as_str()).collect();
    assert_eq!(
        headers,
        vec![">dup_first", ">distinct_homolog"],
        "Pre-cap exact match-column dedup must collapse rows with identical match columns and keep deterministic earliest winner"
    );
}

#[test]
fn test_overcap_bucket_parallel_pruning_preserves_diverse_lineages_and_domain_floors() {
    // 200-aa two-domain query: 120-aa DomA + 80-aa DomB
    let dom_a_pat = b"MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRV";
    let dom_a: Vec<u8> = dom_a_pat.iter().copied().cycle().take(120).collect();
    let dom_b_pat = b"HPHWFRKCLVNDYTWQSMPCVGHKLMNPQRTWYCFGHIKL";
    let dom_b: Vec<u8> = dom_b_pat.iter().copied().cycle().take(80).collect();
    let mut query_ascii = Vec::with_capacity(200);
    query_ascii.extend_from_slice(&dom_a);
    query_ascii.extend_from_slice(&dom_b);

    let alphabet = b"ACDEFGHIKLMNPQRSTVWY";
    let mut rows = Vec::new();
    // 80 near-duplicate clones of DomA (60% global cov >= 50% floor, leaving DomB low-depth)
    // in the 90..100% bucket (differ at 1 position -> >=90% identical to clone_0).
    for i in 0..80usize {
        let mut s = dom_a.clone();
        s[i % 120] = alphabet[(i + 3) % alphabet.len()];
        s.resize(200, b'-');
        rows.push(ExportedA3mRow {
            seq_id: SeqId::new(u32::try_from(i + 1).expect("u32")),
            header: format!(">clone_{i}"),
            a3m_ascii: s,
        });
    }
    // 12 mutually diverse DomA lineages (<60% pairwise id) in 50..60% bucket
    for d in 0..12usize {
        let mut s = dom_a.clone();
        for pos in (0..120).step_by(2) {
            s[pos] = alphabet[(pos + d * 3 + 1) % alphabet.len()];
        }
        s.resize(200, b'-');
        rows.push(ExportedA3mRow {
            seq_id: SeqId::new(u32::try_from(100 + d).expect("u32")),
            header: format!(">diverse_{d}"),
            a3m_ascii: s,
        });
    }
    // 6 mutually diverse secondary-domain (DomB-only, 40% global cov, 100% DomB cov) rows
    for b_idx in 0..6usize {
        let mut s = vec![b'-'; 120];
        let mut db = dom_b.clone();
        for pos in (0..80).step_by(3) {
            db[pos] = alphabet[(pos + b_idx * 3 + 7) % alphabet.len()];
        }
        s.extend_from_slice(&db);
        rows.push(ExportedA3mRow {
            seq_id: SeqId::new(u32::try_from(200 + b_idx).expect("u32")),
            header: format!(">domB_{b_idx}"),
            a3m_ascii: s,
        });
    }

    // Over-cap budget = 24 (< 98 unique rows): all 12 diverse lineages + secondary-domain floors MUST survive!
    let selected = filter_and_stratify_projected_rows(&query_ascii, rows, 24);
    assert_eq!(selected.len(), 24);
    let diverse_kept = selected
        .iter()
        .filter(|r| r.header.starts_with(">diverse_"))
        .count();
    let dom_b_kept = selected
        .iter()
        .filter(|r| r.header.starts_with(">domB_"))
        .count();
    assert_eq!(
        diverse_kept, 12,
        "Over-cap bucket-parallel <90% pruning must retain all 12 diverse lineages ahead of 80 near-duplicate clones"
    );
    assert!(
        dom_b_kept >= 4,
        "Secondary-domain floors must survive over-cap pruning (kept {dom_b_kept})"
    );
}

#[test]
fn test_build_cluster_expansion_pssm_shallow_member_enrichment_and_facet_filter()
-> anyhow::Result<()> {
    use super::projection::build_cluster_expansion_pssm;
    use crate::reader::ClusterFacetFilter;
    use crate::reader::search::{HomologSearchParams, VaultSearchExt};
    use pvault_core::search::{PssmSeedCentroid, QueryPssmProfile};
    use pvault_core::types::{Residue, TopologyMode};
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use std::fmt::Write as _;
    use std::io::Cursor;

    let centroid = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRV";
    let alphabet = b"ACDEFGHIKLMNPQRSTVWY";
    let mut sto =
        format!("# STOCKHOLM 1.0\n#=GF ID ShallowExp\n#=GF AC PF91001.1\nCENT_0/1-40 {centroid}\n");
    for m in 0..8usize {
        let mut s = centroid.as_bytes().to_vec();
        s[7] = b'W';
        for pos in (0..40).step_by(5) {
            if pos != 7 {
                s[pos] = alphabet[(pos + m * 3 + 2) % alphabet.len()];
            }
        }
        let s_str = std::str::from_utf8(&s)?;
        writeln!(sto, "MEM_{m}/1-40 {s_str}")?;
    }
    sto.push_str("//\n");

    let tmp = tempfile::tempdir()?;
    let vault_path = tmp.path().join("shallow_exp.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    writer.finish(&vault_path)?;

    let reader = VaultReader::open(LocalMmapStorage::open(&vault_path)?)?;
    let query: Vec<Residue> = centroid
        .bytes()
        .map(|b| Residue::from_ascii(b).expect("valid"))
        .collect();
    let hits =
        reader.search_homologous_clusters_with_params(&query, &HomologSearchParams::default());
    assert_eq!(hits.len(), 1);

    let centroid_only_seeds = reader.extract_seed_centroids(&query, &hits, 64);
    let centroid_refs: Vec<PssmSeedCentroid<'_>> = centroid_only_seeds
        .iter()
        .map(|e| PssmSeedCentroid {
            residues: e.residues.as_slice(),
            query_to_centroid: &e.query_to_centroid,
            pct_id_aligned: e.pct_id_aligned,
            member_count: e.member_count,
        })
        .collect();
    let pssm_centroid_only = QueryPssmProfile::from_seed_centroids(&query, &centroid_refs);

    let unconstrained = ClusterFacetFilter::default();
    let pssm_enriched = build_cluster_expansion_pssm(&reader, &query, &hits, &[], &unconstrained)
        .expect("must synthesize PSSM");
    assert!(
        pssm_enriched.row(7)[Residue::W.as_usize()]
            > pssm_centroid_only.row(7)[Residue::W.as_usize()],
        "Shallow-family build_cluster_expansion_pssm must enrich col 7 W ({} vs centroid-only {})",
        pssm_enriched.row(7)[Residue::W.as_usize()],
        pssm_centroid_only.row(7)[Residue::W.as_usize()]
    );

    // Restricting ClusterFacetFilter to a nonexistent taxonomy ID excludes all members ->
    // fails closed to centroid-only PSSM without leaking excluded members.
    let excluded_tax = [pvault_core::types::TaxId::new(999_999).expect("valid tax_id")];
    let restrictive = ClusterFacetFilter {
        tax_ids: &excluded_tax,
        ..ClusterFacetFilter::default()
    };
    let pssm_restricted = build_cluster_expansion_pssm(&reader, &query, &hits, &[], &restrictive)
        .expect("must synthesize PSSM");
    assert_eq!(
        pssm_restricted, pssm_centroid_only,
        "Restrictive ClusterFacetFilter must fail closed and exclude filtered-out members"
    );
    Ok(())
}

#[test]
fn local_sw_projection_and_expandaln_clip_multidomain_flanks_without_bleed() -> anyhow::Result<()> {
    use super::{MultiClusterMsaQuery, VaultColabFoldExt};
    use pvault_core::types::{Residue, TopologyMode};
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use std::io::Cursor;

    // 75-aa query: first 20 aa are N-terminal domain A, last 55 aa are conserved domain B.
    let q_str = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAK";
    let q_bytes = q_str.as_bytes();
    assert_eq!(q_bytes.len(), 75);
    let q_res: Vec<Residue> = q_bytes
        .iter()
        .map(|&b| Residue::from_ascii(b).expect("valid aa"))
        .collect();

    // 450-aa multi-domain host carrying an unrelated 200-aa N-terminal domain, the conserved 55-aa
    // C-terminal domain (`q_str[20..]`) with ~75% identity, and an unrelated 195-aa C-terminal flank.
    let alphabet = b"ACDEFGHIKLMNPQRSTVWY";
    let make_flank = |seed: u64, len: usize| -> String {
        let mut s = seed;
        (0..len)
            .map(|_| {
                s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                alphabet[((s >> 33) as usize) % alphabet.len()] as char
            })
            .collect()
    };
    let n_flank = make_flank(0xCAFE_BABE_0001, 200);
    let c_flank = make_flank(0xDEAD_BEEF_0002, 195);
    let mut cent_dom_b: Vec<u8> = q_bytes[20..].to_vec();
    for (idx, b) in cent_dom_b.iter_mut().enumerate() {
        if idx % 4 == 2 {
            *b = alphabet[(idx * 7 + 3) % alphabet.len()];
        }
    }
    let cent_dom_b_str = std::str::from_utf8(&cent_dom_b)?;
    let centroid_host = format!("{n_flank}{cent_dom_b_str}{c_flank}");

    // Member carries an internal 1-aa deletion inside domain B so `expandaln` realignment triggers.
    let mut mem_dom_b = cent_dom_b.clone();
    mem_dom_b[25] = b'-';
    let mem_dom_b_str = std::str::from_utf8(&mem_dom_b)?;
    let member_host = format!("{n_flank}{mem_dom_b_str}{c_flank}");

    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID HostLocalSw\n#=GF AC PF92001.1\nHOST_CENT/1-450 {centroid_host}\nHOST_MEM1/1-449 {member_host}\n//\n"
    );

    let tmp = tempfile::tempdir()?;
    let vault_path = tmp.path().join("local_sw_proj.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    writer.finish(&vault_path)?;
    let reader = VaultReader::open(LocalMmapStorage::open(&vault_path)?)?;

    let msa = reader.synthesize_query_msa(&MultiClusterMsaQuery::new("101", &q_res))?;

    assert!(
        msa.member_slab.len() >= 2,
        "Adaptive excised host containment + local-SW projection must emit centroid & member (got {} rows)",
        msa.member_slab.len()
    );
    for (_span, _hdr, seq_bytes) in msa.member_slab.iter_rows() {
        let seq = std::str::from_utf8(seq_bytes)?;
        // Terminal overhang invariant: first and last bytes cannot be lowercase insertions.
        assert!(
            !seq.as_bytes().first().is_some_and(u8::is_ascii_lowercase)
                && !seq.as_bytes().last().is_some_and(u8::is_ascii_lowercase),
            "Local-SW projected row must have 0 terminal lowercase overhangs: {seq}"
        );
        // Extract match/gap columns (uppercase or '-') and verify unhomologous N-term cols 0..15
        // are clipped to '-' query gaps rather than semi-globally forcing flanking residues in.
        let match_cols: Vec<u8> = seq
            .bytes()
            .filter(|&b| b == b'-' || b.is_ascii_uppercase())
            .collect();
        assert_eq!(match_cols.len(), 75);
        let n_term_gaps = match_cols[..15]
            .iter()
            .fold(0usize, |acc, &b| acc + usize::from(b == b'-'));
        assert!(
            n_term_gaps >= 12,
            "Local-SW projection must emit leading '-' gaps over unhomologous N-term cols 0..15 instead of jamming flanking domain (gaps={n_term_gaps}/15, row={seq})"
        );
    }
    Ok(())
}

const WIRE_MODE_CASES: &[(
    &str,
    super::ColabFoldWireMode,
    super::ColabFoldSearchMode,
    super::ColabFoldEnvMode,
    super::ColabFoldFilterMode,
    super::MultimerPairCoverage,
)] = &[
    (
        "all",
        super::ColabFoldWireMode::All,
        super::ColabFoldSearchMode::UnpairedOnly,
        super::ColabFoldEnvMode::PrimaryOnly,
        super::ColabFoldFilterMode::Filtered,
        super::MultimerPairCoverage::Greedy,
    ),
    (
        "  ENV ",
        super::ColabFoldWireMode::Env,
        super::ColabFoldSearchMode::UnpairedOnly,
        super::ColabFoldEnvMode::IncludeEnvDb,
        super::ColabFoldFilterMode::Filtered,
        super::MultimerPairCoverage::Greedy,
    ),
    (
        "nofilter",
        super::ColabFoldWireMode::NoFilter,
        super::ColabFoldSearchMode::UnpairedOnly,
        super::ColabFoldEnvMode::PrimaryOnly,
        super::ColabFoldFilterMode::NoFilter,
        super::MultimerPairCoverage::Greedy,
    ),
    (
        "env-nofilter",
        super::ColabFoldWireMode::EnvNoFilter,
        super::ColabFoldSearchMode::UnpairedOnly,
        super::ColabFoldEnvMode::IncludeEnvDb,
        super::ColabFoldFilterMode::NoFilter,
        super::MultimerPairCoverage::Greedy,
    ),
    (
        "pairgreedy",
        super::ColabFoldWireMode::PairGreedy,
        super::ColabFoldSearchMode::PairedOnly,
        super::ColabFoldEnvMode::PrimaryOnly,
        super::ColabFoldFilterMode::Filtered,
        super::MultimerPairCoverage::Greedy,
    ),
    (
        "paircomplete",
        super::ColabFoldWireMode::PairComplete,
        super::ColabFoldSearchMode::PairedOnly,
        super::ColabFoldEnvMode::PrimaryOnly,
        super::ColabFoldFilterMode::Filtered,
        super::MultimerPairCoverage::Complete,
    ),
    (
        "pairgreedy-env",
        super::ColabFoldWireMode::PairGreedyEnv,
        super::ColabFoldSearchMode::PairedOnly,
        super::ColabFoldEnvMode::IncludeEnvDb,
        super::ColabFoldFilterMode::Filtered,
        super::MultimerPairCoverage::Greedy,
    ),
    (
        "paircomplete-env",
        super::ColabFoldWireMode::PairCompleteEnv,
        super::ColabFoldSearchMode::PairedOnly,
        super::ColabFoldEnvMode::IncludeEnvDb,
        super::ColabFoldFilterMode::Filtered,
        super::MultimerPairCoverage::Complete,
    ),
    (
        "unpaired",
        super::ColabFoldWireMode::Unpaired,
        super::ColabFoldSearchMode::UnpairedOnly,
        super::ColabFoldEnvMode::PrimaryOnly,
        super::ColabFoldFilterMode::Filtered,
        super::MultimerPairCoverage::Greedy,
    ),
    (
        "paired",
        super::ColabFoldWireMode::Paired,
        super::ColabFoldSearchMode::PairedOnly,
        super::ColabFoldEnvMode::PrimaryOnly,
        super::ColabFoldFilterMode::Filtered,
        super::MultimerPairCoverage::Greedy,
    ),
    (
        "unpaired+paired",
        super::ColabFoldWireMode::UnpairedAndPaired,
        super::ColabFoldSearchMode::UnpairedAndPaired,
        super::ColabFoldEnvMode::PrimaryOnly,
        super::ColabFoldFilterMode::Filtered,
        super::MultimerPairCoverage::Greedy,
    ),
    (
        "  UNPAIRED   PAIRED ",
        super::ColabFoldWireMode::UnpairedAndPaired,
        super::ColabFoldSearchMode::UnpairedAndPaired,
        super::ColabFoldEnvMode::PrimaryOnly,
        super::ColabFoldFilterMode::Filtered,
        super::MultimerPairCoverage::Greedy,
    ),
];

#[test]
fn colabfold_wire_mode_exhaustive_matrix_and_env_mode_parsing() {
    use super::{ColabFoldEnvMode as E, ColabFoldSearchMode as S, ColabFoldWireMode as W};

    for &(raw, wire, search, env, filter, cov) in WIRE_MODE_CASES {
        assert_eq!(W::parse(raw), Some(wire), "raw={raw:?}");
        let res = wire.resolve(2);
        assert_eq!(res.search_mode, search, "raw={raw:?}");
        assert_eq!(res.env_mode, env, "raw={raw:?}");
        assert_eq!(res.filter_mode, filter, "raw={raw:?}");
        assert_eq!(res.pair_coverage, cov, "raw={raw:?}");
        assert_eq!(E::from_wire_mode(raw), env, "raw={raw:?}");
        assert_eq!(S::from_wire_mode(raw, 2), search);
    }

    assert_eq!(W::parse("invalid_mode"), None);
    assert_eq!(W::resolve_lossy("invalid_mode", 2), W::All.resolve(2));
    assert_eq!(E::from_wire_mode("all"), E::PrimaryOnly);
    assert_eq!(E::from_wire_mode("env"), E::IncludeEnvDb);
}

#[test]
fn colabfold_fasta_trailing_stop_codons_and_32_chain_16384_residue_caps() {
    use super::{MAX_COLABFOLD_CHAINS, MAX_COLABFOLD_QUERY_RESIDUES, parse_colabfold_fasta};
    use std::fmt::Write as _;

    // Trailing `*` / `**` / `*\r\n` stripped cleanly; internal `*` and stop-only rejected.
    let stripped = parse_colabfold_fasta(">101\nMKTAYIAK**\r\n>102\nACDEFGHIK*\n").expect("strip");
    assert_eq!(stripped.len(), 2);
    assert_eq!(stripped[0].residues.len(), 8);
    assert_eq!(stripped[1].residues.len(), 9);
    assert!(parse_colabfold_fasta(">101\nMKT*AYIAK\n").is_err());
    assert!(parse_colabfold_fasta(">101\n***\n").is_err());

    // 32 chains pass, 33 fail.
    let mut f32 = String::new();
    for i in 0..MAX_COLABFOLD_CHAINS {
        let _ = writeln!(f32, ">{}\nMKTAYIAKQR", 101 + i);
    }
    assert_eq!(parse_colabfold_fasta(&f32).expect("32 chains").len(), 32);
    let _ = writeln!(f32, ">200\nMKTAYIAKQR");
    assert!(parse_colabfold_fasta(&f32).is_err());

    // 16,384 residues pass, 16,385 fail.
    let s_max = "A".repeat(MAX_COLABFOLD_QUERY_RESIDUES);
    let ok = parse_colabfold_fasta(&format!(">101\n{s_max}\n")).expect("16384 aa");
    assert_eq!(ok[0].residues.len(), 16_384);
    assert!(parse_colabfold_fasta(&format!(">101\n{s_max}A\n")).is_err());
}

#[test]
fn colabfold_chain_plan_disjoint_qids_and_unique_dedup_ssot() {
    use super::{ColabFoldChainPlan, parse_colabfold_fasta};

    // Zero-indexed Boltz headers `>0`, `>1` MUST be preserved verbatim (`INV-COLABFOLD-TAR-NUL-1`).
    let zero_idx = parse_colabfold_fasta(">0\nMKTAYIAK\n>1\nMKTAYIAK\n").expect("zero_idx");
    let plan0 = ColabFoldChainPlan::from_parsed_chains(&zero_idx);
    let q0: Vec<u32> = (0..plan0.entries().len()).map(|i| plan0.q_id(i)).collect();
    assert_eq!(q0, vec![0, 1]);
    assert_eq!(plan0.unique_chain_count(), 1);
    assert_eq!(plan0.chain_unique_seq_indices(), vec![0, 0]);

    // Duplicate or non-numeric headers fall back deterministically to `101..`.
    let dup =
        parse_colabfold_fasta(">102\nMKTAYIAK\n>chainB\nACDEFGHI\n>102\nMKTAYIAK\n").expect("dup");
    let plan_dup = ColabFoldChainPlan::from_parsed_chains(&dup);
    let qd: Vec<u32> = (0..plan_dup.entries().len())
        .map(|i| plan_dup.q_id(i))
        .collect();
    assert_eq!(qd, vec![101, 102, 103]);
    assert_eq!(plan_dup.unique_chain_count(), 2);
    assert_eq!(plan_dup.chain_unique_seq_indices(), vec![0, 1, 0]);
    assert_eq!(plan_dup.unique_rep_chain_indices(), &[0, 1]);
}

#[test]
fn colabfold_nofilter_mode_retains_pruned_rows_and_honors_32768_ceiling() -> anyhow::Result<()> {
    use super::{ColabFoldFilterMode, MultiClusterMsaQuery, VaultColabFoldExt};
    use pvault_core::types::{Residue, TopologyMode};
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use std::fmt::Write as _;
    use std::io::Cursor;

    let q_str = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSG";
    let q_res: Vec<Residue> = q_str.bytes().filter_map(Residue::from_ascii).collect();

    // Cluster with 12 identical duplicates (Filtered prunes >= 90% id / near-identical duplicates,
    // while NoFilter retains every decoded member up to max_total / 32,768 ceiling).
    let mut sto = String::from("# STOCKHOLM 1.0\n#=GF ID NoFilterFam\n#=GF AC PF93001.1\n");
    for i in 0..12 {
        let _ = writeln!(sto, "DUP_{i:02}/1-50 {q_str}");
    }
    sto.push_str("//\n");

    let tmp = tempfile::tempdir()?;
    let vault_path = tmp.path().join("nofilter.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    writer.finish(&vault_path)?;
    let reader = VaultReader::open(LocalMmapStorage::open(&vault_path)?)?;

    let filtered = reader.synthesize_query_msa(&MultiClusterMsaQuery::new("101", &q_res))?;
    let mut nf_q = MultiClusterMsaQuery::new("101", &q_res);
    nf_q.filter_mode = ColabFoldFilterMode::NoFilter;
    let unfiltered = reader.synthesize_query_msa(&nf_q)?;

    assert!(
        unfiltered.member_slab.len() > filtered.member_slab.len(),
        "NoFilter ({}) must retain near-identical members pruned by Filtered ({})",
        unfiltered.member_slab.len(),
        filtered.member_slab.len()
    );
    assert_eq!(unfiltered.member_slab.len(), 12);
    assert_eq!(super::MAX_COLABFOLD_NOFILTER_MSA_ROWS, 65_536);
    Ok(())
}

#[test]
fn test_colabfold_wire_mode_pair_nofilter_variants_and_operon_ssot() {
    use super::{
        ColabFoldEnvMode, ColabFoldFilterMode, ColabFoldWireMode, DEFAULT_OPERON_MAX_RANK_DELTA,
        MultimerPairCoverage,
    };

    assert_eq!(DEFAULT_OPERON_MAX_RANK_DELTA.get(), 20);

    for (token, expected_mode, expected_env, expected_cov) in [
        (
            "pairgreedy-nofilter",
            ColabFoldWireMode::PairGreedyNoFilter,
            ColabFoldEnvMode::PrimaryOnly,
            MultimerPairCoverage::Greedy,
        ),
        (
            "nofilter-pairgreedy",
            ColabFoldWireMode::PairGreedyNoFilter,
            ColabFoldEnvMode::PrimaryOnly,
            MultimerPairCoverage::Greedy,
        ),
        (
            "paircomplete-nofilter",
            ColabFoldWireMode::PairCompleteNoFilter,
            ColabFoldEnvMode::PrimaryOnly,
            MultimerPairCoverage::Complete,
        ),
        (
            "pairgreedy-env-nofilter",
            ColabFoldWireMode::PairGreedyEnvNoFilter,
            ColabFoldEnvMode::IncludeEnvDb,
            MultimerPairCoverage::Greedy,
        ),
        (
            "paircomplete-env-nofilter",
            ColabFoldWireMode::PairCompleteEnvNoFilter,
            ColabFoldEnvMode::IncludeEnvDb,
            MultimerPairCoverage::Complete,
        ),
        (
            "env-paircomplete-nofilter",
            ColabFoldWireMode::PairCompleteEnvNoFilter,
            ColabFoldEnvMode::IncludeEnvDb,
            MultimerPairCoverage::Complete,
        ),
    ] {
        let parsed = ColabFoldWireMode::parse(token).expect(token);
        assert_eq!(parsed, expected_mode, "wire token {token}");
        let res = parsed.resolve(2);
        assert_eq!(res.search_mode, ColabFoldSearchMode::PairedOnly);
        assert_eq!(res.env_mode, expected_env);
        assert_eq!(res.filter_mode, ColabFoldFilterMode::NoFilter);
        assert_eq!(res.pair_coverage, expected_cov);
    }
    for token in ["nofilter", "all-nofilter", "nofilter-all"] {
        let parsed = ColabFoldWireMode::parse(token).expect(token);
        assert_eq!(parsed, ColabFoldWireMode::NoFilter, "wire token {token}");
        let res = parsed.resolve(1);
        assert_eq!(res.search_mode, ColabFoldSearchMode::UnpairedOnly);
        assert_eq!(res.env_mode, ColabFoldEnvMode::PrimaryOnly);
        assert_eq!(res.filter_mode, ColabFoldFilterMode::NoFilter);
    }
    assert_eq!(
        ColabFoldFilterMode::Filtered.default_max_msa_rows().get(),
        super::DEFAULT_MAX_TOTAL_SEQS.get()
    );
    assert_eq!(
        ColabFoldFilterMode::NoFilter.default_max_msa_rows().get(),
        super::MAX_COLABFOLD_NOFILTER_MSA_ROWS
    );
    assert!(ColabFoldWireMode::parse("invalid-mode").is_none());
}

#[test]
fn test_parse_colabfold_fasta_leading_hash_and_colon_multimer() {
    // Leading `#` cardinality header (as emitted by pvault standalone A3M) before FASTA `>`
    let with_card =
        parse_colabfold_fasta("#10\t1\n>101\nACDEFGHIKL\n").expect("cardinality header");
    assert_eq!(with_card.len(), 1);
    assert_eq!(with_card[0].header, "101");
    assert_eq!(with_card[0].residues.len(), 10);

    // Escaped newlines with leading `#` cardinality header
    let escaped_card =
        parse_colabfold_fasta(r"#10\t1\n>101\nACDEFGHIKL").expect("escaped cardinality");
    assert_eq!(escaped_card.len(), 1);
    assert_eq!(escaped_card[0].header, "101");
    assert_eq!(escaped_card[0].residues.len(), 10);

    // Leading `#` comment before headerless sequence and `:` multimer
    let headerless_hash =
        parse_colabfold_fasta("#5,5\t1,1\nACDEF:GHIKL\n").expect("headerless with hash");
    assert_eq!(headerless_hash.len(), 2);
    assert_eq!(headerless_hash[0].residues.len(), 5);
    assert_eq!(headerless_hash[1].residues.len(), 5);

    // Standard ColabFold multimer FASTA `>complex\nCHAINA:CHAINB` (including wrapped lines around `:`)
    let colon_fasta =
        parse_colabfold_fasta(">complex desc\nACDEF\n:GHIKL:\nMNPQR\n").expect("colon fasta");
    assert_eq!(colon_fasta.len(), 3);
    assert_eq!(colon_fasta[0].header, "complex_1");
    assert_eq!(colon_fasta[0].raw_header, "complex_1 desc");
    assert_eq!(colon_fasta[1].header, "complex_2");
    assert_eq!(colon_fasta[2].header, "complex_3");
    assert_eq!(colon_fasta[0].residues.len(), 5);
    assert_eq!(colon_fasta[1].residues.len(), 5);
    assert_eq!(colon_fasta[2].residues.len(), 5);

    // Mixed multi-record FASTA with `:` inside one record
    let mixed = parse_colabfold_fasta("# header\n>A\nACDEF:GHIKL\n>B\nMNPQR\n").expect("mixed");
    assert_eq!(mixed.len(), 3);
    assert_eq!(mixed[0].header, "A_1");
    assert_eq!(mixed[1].header, "A_2");
    assert_eq!(mixed[2].header, "B");

    // Comment-only input rejected cleanly
    assert!(parse_colabfold_fasta("#76\t1\n# only comments\n").is_err());

    // Empty colon segments rejected cleanly in FASTA and headerless forms
    for bad in [
        ">complex\n:ACDEF",
        ">complex\nACDEF:",
        ">complex\nACDEF::GHIKL",
        ":ACDEF",
        "ACDEF:",
        "ACDEF::GHIKL",
    ] {
        assert!(
            parse_colabfold_fasta(bad).is_err(),
            "expected empty colon segment error for {bad:?}"
        );
    }

    // Exceeding MAX_COLABFOLD_CHAINS rejected eagerly via `:` split
    let too_many_fasta = format!(
        ">complex\n{}",
        vec!["ACDEF"; super::MAX_COLABFOLD_CHAINS + 1].join(":")
    );
    assert!(parse_colabfold_fasta(&too_many_fasta).is_err());
    let too_many_raw = vec!["ACDEF"; super::MAX_COLABFOLD_CHAINS + 1].join(":");
    assert!(parse_colabfold_fasta(&too_many_raw).is_err());
}

#[test]
fn test_unpaired_qsc_gate_scrubs_drifted_rows_and_preserves_clean_collision_winner() {
    // 40-aa query with rich BLOSUM62 signal
    let q = b"ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY";
    let mut rows: Vec<ExportedA3mRow> = Vec::with_capacity(160);

    // 1) Two match-column-identical rows where the earlier row has giant insertions (qsc_gapped < 0)
    // and the later row is clean (qsc_gapped >> 0): ExactDedupWinnerKey must retain the clean row!
    let mut bloated = Vec::new();
    bloated.extend_from_slice(&q[..20]);
    bloated.extend(core::iter::repeat_n(b'a', 300));
    bloated.extend_from_slice(&q[20..]);
    rows.push(ExportedA3mRow {
        seq_id: SeqId::new(1),
        header: ">bloated_match_collision".to_string(),
        a3m_ascii: bloated,
    });
    rows.push(ExportedA3mRow {
        seq_id: SeqId::new(2),
        header: ">clean_match_collision".to_string(),
        a3m_ascii: q.to_vec(),
    });

    // 2) 110 genuine diverse rows (~55% ID, positive high qsc)
    let alts = b"DEKRNQSTVWYAFGHILMP";
    for i in 0..110usize {
        let mut seq = q.to_vec();
        for pos in 0..16 {
            let idx = (pos * 2 + (i % 3)) % seq.len();
            seq[idx] = alts[(i + pos) % alts.len()];
        }
        // Make each row unique while staying high-qsc
        seq[i % 10] = alts[(i / 10) % alts.len()];
        rows.push(ExportedA3mRow {
            seq_id: SeqId::new(u32::try_from(10 + i).expect("id")),
            header: format!(">good_{i}"),
            a3m_ascii: seq,
        });
    }

    // 3) 40 clearly drifted negative-qsc rows (all W/P/D mismatches against query)
    let bad_pool = b"WWWWPPPPDDDDGGGG";
    for i in 0..40usize {
        let mut seq = vec![b'W'; q.len()];
        seq[i % q.len()] = bad_pool[i % bad_pool.len()];
        seq[(i * 3) % q.len()] = bad_pool[(i + 5) % bad_pool.len()];
        rows.push(ExportedA3mRow {
            seq_id: SeqId::new(u32::try_from(200 + i).expect("id")),
            header: format!(">drifted_{i}"),
            a3m_ascii: seq,
        });
    }

    let filtered = filter_and_stratify_projected_rows(q, rows, 500);
    assert!(
        filtered
            .iter()
            .any(|r| r.header == ">clean_match_collision"),
        "ExactDedupWinnerKey must retain clean high-qsc row over earlier insertion-bloated collision"
    );
    assert!(
        !filtered
            .iter()
            .any(|r| r.header == ">bloated_match_collision"),
        "Bloated match-column collision row must be evicted"
    );
    let drifted_kept = filtered
        .iter()
        .filter(|r| r.header.starts_with(">drifted_"))
        .count();
    assert_eq!(
        drifted_kept, 0,
        "All 40 drifted negative-qsc rows must be scrubbed when >= 100 clean rows pass"
    );
}

#[test]
fn test_under_cap_high_id_clone_pruning_prevents_fragment_shadowing_and_keeps_low_id() {
    // 60-aa query
    let q = b"ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY";
    let mut rows: Vec<ExportedA3mRow> = Vec::new();

    // Put a 50%-coverage (30 aa) 100%-identical fragment FIRST (row 0), followed by a 100%-coverage
    // full-length exact homolog (row 1): coverage-descending ordering MUST keep the full-length row
    // and never allow the earlier 50%-cov fragment to shadow and delete it!
    let mut frag = q[..30].to_vec();
    frag.extend(core::iter::repeat_n(b'-', 30));
    rows.push(ExportedA3mRow {
        seq_id: SeqId::new(1),
        header: ">frag_50pct_first".to_string(),
        a3m_ascii: frag,
    });
    rows.push(ExportedA3mRow {
        seq_id: SeqId::new(2),
        header: ">full_100pct_second".to_string(),
        a3m_ascii: q.to_vec(),
    });

    // Add 100 distinct near-duplicate >=96%-ID clones (each differs by 1-2/60 aa = 96.7-98.3% ID)
    // so total unique passing rows >= 100 (`--filter-min-enable 100` active).
    let mut_aa = b"STVWYACDEF";
    for i in 0..100usize {
        let mut clone = q.to_vec();
        let p1 = i % 60;
        let alt1 = mut_aa[(i + 1) % mut_aa.len()];
        clone[p1] = if alt1 == clone[p1] { b'Q' } else { alt1 };
        if i >= 60 {
            let p2 = (i - 60 + 3) % 60;
            let alt2 = mut_aa[(i + 4) % mut_aa.len()];
            clone[p2] = if alt2 == clone[p2] { b'N' } else { alt2 };
        }
        rows.push(ExportedA3mRow {
            seq_id: SeqId::new(u32::try_from(10 + i).expect("id")),
            header: format!(">clone_{i}"),
            a3m_ascii: clone,
        });
    }

    // Add 30 moderate-identity (~50% ID) diverse homologs (bucket 5): MUST NOT be pruned under-cap!
    for i in 0..30usize {
        let mut div = q.to_vec();
        for k in 0..28 {
            let pos = (k * 2 + (i % 2)) % 60;
            div[pos] = if (pos + i).is_multiple_of(2) {
                b'S'
            } else {
                b'T'
            };
        }
        div[i % 60] = b'V';
        div[(i + 7) % 60] = b'L';
        rows.push(ExportedA3mRow {
            seq_id: SeqId::new(u32::try_from(200 + i).expect("id")),
            header: format!(">diverse_{i}"),
            a3m_ascii: div,
        });
    }

    // Add a low-coverage (25% cov) negative-qsc fragment to verify clonal collapse does NOT trigger
    // fallback_raw injection of negative-qsc fragments.
    let mut low_frag = vec![b'-'; 45];
    low_frag.extend(core::iter::repeat_n(b'W', 15));
    rows.push(ExportedA3mRow {
        seq_id: SeqId::new(999),
        header: ">low_cov_bad_frag".to_string(),
        a3m_ascii: low_frag,
    });

    // max_total = 1000 (strictly under-cap)
    let filtered = filter_and_stratify_projected_rows(q, rows, 1_000);
    assert!(
        filtered.iter().any(|r| r.header == ">full_100pct_second"),
        "Full-length 100%-cov homolog MUST survive even when an identical 50%-cov fragment arrived earlier"
    );
    assert!(
        !filtered.iter().any(|r| r.header == ">low_cov_bad_frag"),
        "Low-coverage negative-qsc fragment must NOT leak via fallback_raw"
    );
    let clones_kept = filtered
        .iter()
        .filter(|r| r.header.starts_with(">clone_"))
        .count();
    assert!(
        clones_kept < 10,
        "80 near-duplicate >=96%-ID clones in bucket 9 must be aggressively collapsed under-cap (kept={clones_kept})"
    );
    let diverse_kept = filtered
        .iter()
        .filter(|r| r.header.starts_with(">diverse_"))
        .count();
    assert!(
        diverse_kept >= 25,
        "Diverse <80%-ID homologs must be preserved intact under-cap (kept={diverse_kept})"
    );
}

#[test]
fn test_all_bucket_95pct_clone_pruning_at_1000_rows_collapses_mid_id_clades_without_backfill() {
    // 60-aa query; build 1,050 unique passing rows in bucket 4 (~50% ID to query) consisting of
    // 10 distinct clades, each with 105 near-duplicate >=96%-ID strain isolates (1-2 aa diffs).
    let q = b"ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY";
    let alt_alphabet = b"VILYFWMCHKRQNEDSTAGP";
    let mut rows: Vec<ExportedA3mRow> = Vec::with_capacity(1_050);
    let mut seq_id = 1u32;

    for clade in 0..10usize {
        // Base clade template: keep positions 0..30 identical to query (50% ID, strong positive qsc),
        // diversify positions 30..60 uniquely per clade so clades are <70% identical to each other.
        let mut base = q.to_vec();
        for pos in 30..60 {
            let idx = (pos + clade * 3) % alt_alphabet.len();
            base[pos] = if alt_alphabet[idx] == q[pos] {
                alt_alphabet[(idx + 1) % alt_alphabet.len()]
            } else {
                alt_alphabet[idx]
            };
        }
        // Emit 105 distinct 1-mutation isolates (positions 30..60 x 4 distinct alts = 120 unique
        // sequences): any two isolates within a clade differ by <= 2/60 aa (>= 96.7% ID >= 95%).
        let mut emitted = 0usize;
        'clade_loop: for pos in 30..60 {
            for &alt in alt_alphabet {
                if alt == base[pos] || alt == q[pos] {
                    continue;
                }
                let mut seq = base.clone();
                seq[pos] = alt;
                rows.push(ExportedA3mRow {
                    seq_id: SeqId::new(seq_id),
                    header: format!(">clade{clade}_iso{emitted}"),
                    a3m_ascii: seq,
                });
                seq_id += 1;
                emitted += 1;
                if emitted == 105 {
                    break 'clade_loop;
                }
            }
        }
    }

    // Under-cap (`max_total = 2_000`): all-bucket >=95% pruning MUST activate at >= 1,000 passing
    // rows and collapse all 1,050 mid-ID strain clones down to exactly 10 clade representatives!
    let filtered = filter_and_stratify_projected_rows(q, rows, 2_000);
    assert_eq!(
        filtered.len(),
        10,
        "1,050 mid-ID >=96.7%-ID strain clones across 10 clades must collapse to 10 reps (kept={})",
        filtered.len()
    );
    for clade in 0..10usize {
        let prefix = format!(">clade{clade}_");
        assert!(
            filtered.iter().any(|r| r.header.starts_with(&prefix)),
            "Every distinct mid-ID clade must retain at least one representative (missing clade {clade})"
        );
    }
}

#[test]
fn test_realign_post_guard_enforces_overlap_under_nofilter_and_qsc_under_filtered() {
    use super::projection::{MemberQscFilterPolicy, RealignPostGuard};
    use pvault_core::types::Residue;

    // 60-aa query
    let q_ascii = b"ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY";
    let q_res: Vec<Residue> = q_ascii
        .iter()
        .map(|&b| Residue::from_ascii(b).expect("canonical residue"))
        .collect();

    let guard_filtered = RealignPostGuard::PairedQualityGuard {
        min_gapped_qsc: Some(MemberQscFilterPolicy::PAIRED_DEFAULT.min_gapped_qsc),
    };
    let guard_nofilter = RealignPostGuard::PairedQualityGuard {
        min_gapped_qsc: None,
    };

    // 1. Non-overlapping slice (< 25% of 60 = 15 cols AND < 35 cols; here 10 aligned cols):
    //    MUST be rejected under BOTH Filtered and NoFilter!
    let mut short_non_overlap = q_ascii[..10].to_vec();
    short_non_overlap.extend(core::iter::repeat_n(b'-', 50));
    assert!(
        !guard_filtered.allows_direct_candidate(&q_res, &short_non_overlap),
        "Filtered guard must reject <25% / <35-col non-overlapping direct realignment"
    );
    assert!(
        !guard_nofilter.allows_direct_candidate(&q_res, &short_non_overlap),
        "NoFilter guard must still enforce passes_paired_overlap_guard atomically"
    );

    // 2. Full-length overlapping but strongly drifted negative-qsc slice:
    //    MUST be rejected under Filtered, allowed under NoFilter!
    let drifted_overlap = vec![b'W'; 60];
    assert!(
        !guard_filtered.allows_direct_candidate(&q_res, &drifted_overlap),
        "Filtered guard must reject negative-qsc direct realignment"
    );
    assert!(
        guard_nofilter.allows_direct_candidate(&q_res, &drifted_overlap),
        "NoFilter guard must allow overlapping rows regardless of qsc"
    );

    // 3. Clean overlapping homolog: allowed under both.
    assert!(guard_filtered.allows_direct_candidate(&q_res, q_ascii));
    assert!(guard_nofilter.allows_direct_candidate(&q_res, q_ascii));
}

#[test]
fn test_within_cluster_clonal_collapse_preserves_qsc_gate_and_blocks_fragment_leak() {
    use super::projection::filter_and_stratify_projected_rows_with_cluster_prune;

    // 60-aa query: build 1,000 near-identical full-length clones (all >= 96.7% identical ->
    // within-cluster 90% pruning collapses them to 1 rep!) + 40 full-length drifted negative-qsc
    // rows + 20 low-cov (30%) negative-qsc fragments.
    let q = b"ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY";
    let mut rows: Vec<ExportedA3mRow> = Vec::with_capacity(1_060);
    let mut seq_id = 1u32;

    for i in 0..1_000usize {
        let mut seq = q.to_vec();
        let pos = i % 60;
        let alt = b"STVWYACDEFGHIKLMNPQR"[i % 20];
        seq[pos] = if alt == q[pos] { b'Q' } else { alt };
        rows.push(ExportedA3mRow {
            seq_id: SeqId::new(seq_id),
            header: format!(">clean_clone_{i}"),
            a3m_ascii: seq,
        });
        seq_id += 1;
    }

    // 40 distinct full-length drifted negative-qsc rows
    for i in 0..40usize {
        let mut bad = vec![b'W'; 60];
        bad[i % 60] = b'P';
        bad[(i + 7) % 60] = b'G';
        rows.push(ExportedA3mRow {
            seq_id: SeqId::new(seq_id),
            header: format!(">drifted_bad_{i}"),
            a3m_ascii: bad,
        });
        seq_id += 1;
    }

    // 20 distinct 30%-cov (18 aa) negative-qsc fragments that would leak via fallback_raw or
    // lowered min_cov_floor if pre-within-cluster prune counts were lost
    for i in 0..20usize {
        let mut frag = vec![b'-'; 42];
        let mut tail = vec![b'W'; 18];
        tail[i % 18] = b'P';
        frag.extend(tail);
        rows.push(ExportedA3mRow {
            seq_id: SeqId::new(seq_id),
            header: format!(">low_cov_bad_frag_{i}"),
            a3m_ascii: frag,
        });
        seq_id += 1;
    }

    let filtered = filter_and_stratify_projected_rows_with_cluster_prune(q, &rows, 2_000);
    assert!(
        filtered
            .iter()
            .any(|r| r.header.starts_with(">clean_clone_")),
        "At least one clean clonal representative must survive"
    );
    assert_eq!(
        filtered
            .iter()
            .filter(|r| r.header.starts_with(">drifted_bad_"))
            .count(),
        0,
        "Within-cluster clonal collapse must NOT disable qsc gating and leak drifted rows"
    );
    assert_eq!(
        filtered
            .iter()
            .filter(|r| r.header.starts_with(">low_cov_bad_frag_"))
            .count(),
        0,
        "Within-cluster clonal collapse must NOT trigger fallback_raw or lower min_cov_floor to leak negative-qsc fragments"
    );
}

#[test]
fn select_column_balanced_clusters_preserves_minor_domain_past_max_clusters() {
    use crate::reader::TransitiveClusterHit;
    use crate::reader::search::select_column_balanced_clusters;
    use pvault_core::types::{CentroidColSpan1, ClusterId, ConstructSpan1, SequenceDelta};

    let mk_hit = |cid: u32, s1: u16, e1: u16, members: u32, score: i32| {
        let slen = e1 - s1 + 1;
        TransitiveClusterHit {
            cluster_id: ClusterId::new(cid).expect("cid"),
            centroid_seq_id: SeqId::new(cid + 1).expect("seq_id"),
            alignment_score: score,
            bit_score: 80.0,
            e_value: 1e-12,
            pct_id_to_query: 60,
            pct_id_aligned: 60,
            core_pct_id: 60,
            cov_query: u8::try_from(((usize::from(slen) * 100) / 400).min(100)).unwrap_or(100),
            cov_target: 100,
            query_span: ConstructSpan1::from_raw_1based(s1, e1).expect("span"),
            centroid_span: CentroidColSpan1::from_raw_1based(1, slen).expect("cspan"),
            centroid_len: slen,
            member_count: members,
            aln_len: u32::from(slen),
            matches_1d: slen,
            mismatches_1d: 0,
            gap_opens: 0,
            cigar: format!("{slen}M"),
            query_to_centroid: SequenceDelta {
                start_pos: s1 - 1,
                ops: Vec::new(),
            },
        }
    };

    let mut hits = Vec::new();
    for i in 0..20u32 {
        hits.push(mk_hit(
            i,
            201,
            400,
            500,
            400 - i32::try_from(i).unwrap_or(0),
        ));
    }
    for j in 0..3u32 {
        hits.push(mk_hit(
            100 + j,
            1,
            80,
            400,
            100 - i32::try_from(j).unwrap_or(0),
        ));
    }
    select_column_balanced_clusters(400, &mut hits, 10);
    assert_eq!(hits.len(), 10);
    let minor_kept = hits.iter().filter(|h| h.cluster_id.get() >= 100).count();
    assert_eq!(
        minor_kept, 3,
        "all 3 minor-domain clusters covering under-sampled [1..=80] must survive max_clusters=10 truncation"
    );
}

#[test]
fn per_column_diff_balances_asymmetric_multidomain_depth_and_top512_frontload() {
    let alphabet = b"ACDEFGHIKLMNPQRSTVWY";
    let query_ascii: Vec<u8> = (0..400).map(|i| alphabet[(i * 7 + 3) % 20]).collect();
    let mut rows = Vec::new();
    let mut seq_id = 1u32;

    let mut push_span_rows =
        |prefix: &str, count: usize, s0: usize, e0: usize, step: usize, seed_mul: u64| {
            for k in 0..count {
                let mut s = vec![b'-'; 400];
                s[s0..e0].copy_from_slice(&query_ascii[s0..e0]);
                for p in (s0..e0).step_by(step) {
                    let h = ((k as u64).wrapping_mul(seed_mul))
                        ^ ((p as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                    let aa_idx = usize::try_from((h ^ (h >> 17)) % 20).unwrap_or(0);
                    s[p] = alphabet[aa_idx];
                }
                rows.push(ExportedA3mRow {
                    seq_id: SeqId::new(seq_id),
                    header: format!(">{prefix}_{k}"),
                    a3m_ascii: s,
                });
                seq_id += 1;
            }
        };

    push_span_rows("full", 20, 0, 400, 3, 0x517C_C1B7_2722_0A95);
    push_span_rows("domC", 400, 200, 400, 3, 0x2545_F491_4F6C_DD1D);
    push_span_rows("domA", 150, 0, 80, 3, 0x94D0_49BB_1331_11EB);
    push_span_rows("domB", 150, 100, 180, 3, 0xBF58_476D_1CE4_E5B9);

    let selected = filter_and_stratify_projected_rows(&query_ascii, rows, 300);
    assert_eq!(selected.len(), 300);
    let count_span = |slice: &[ExportedA3mRow], s0: usize, e0: usize| -> usize {
        slice
            .iter()
            .filter(|r| {
                let ng = r.a3m_ascii[s0..e0].iter().filter(|&&b| b != b'-').count();
                ng * 2 >= (e0 - s0)
            })
            .count()
    };
    let (dom_a_full, dom_b_full, dom_c_full) = (
        count_span(&selected, 0, 80),
        count_span(&selected, 100, 180),
        count_span(&selected, 200, 400),
    );
    assert!(
        dom_a_full >= 80 && dom_b_full >= 80 && dom_c_full >= 80,
        "per-column -diff water-filling must balance all 3 domains (got A={dom_a_full}, B={dom_b_full}, C={dom_c_full})"
    );
    let top150 = &selected[..150];
    let (dom_a_top, dom_b_top, dom_c_top) = (
        count_span(top150, 0, 80),
        count_span(top150, 100, 180),
        count_span(top150, 200, 400),
    );
    assert!(
        dom_a_top >= 40 && dom_b_top >= 40 && dom_c_top >= 40,
        "front-loaded top-150 window must preserve all 3 domains evenly (got A={dom_a_top}, B={dom_b_top}, C={dom_c_top})"
    );
}

#[test]
fn test_e59_msa_parity_default_and_column_balanced_multidomain_truncation() {
    use crate::reader::search::{
        CentroidLengthPolicy, ExcisedHostContainmentConfig, HomologSearchParams,
        select_column_balanced_by_span,
    };
    use pvault_core::search::{CompositionBiasMode, HomologSearchPassMode, ScoringMode};
    use pvault_core::types::ConstructSpan1;

    let d = HomologSearchParams::msa_parity_default();
    assert_eq!(d.pass_mode, HomologSearchPassMode::TwoPassForced);
    assert_eq!(d.comp_bias, CompositionBiasMode::LocalSlidingWindow20);
    assert_eq!(d.scoring_mode, ScoringMode::StandardBlosum62);
    assert_eq!(
        d.centroid_len_policy,
        CentroidLengthPolicy::AdaptiveExcisedHostContainment(
            ExcisedHostContainmentConfig::COLABFOLD_DEFAULT
        )
    );
    let custom = d
        .with_min_pct_id(35)
        .with_min_cov(60)
        .with_pass_mode(HomologSearchPassMode::SinglePassFast);
    assert_eq!(custom.min_pct_id, 35);
    assert_eq!(custom.min_cov, 60);
    assert_eq!(custom.pass_mode, HomologSearchPassMode::SinglePassFast);

    // Multi-domain query (200 aa): 1 locked exact anchor at #0, 20 high-abundance Domain A hits
    // (1..=100), and 4 lower-ranked Domain B hits (101..=200). Truncating to 6 must keep the
    // locked anchor at index 0 AND retain Domain B hits instead of filling all 6 with Domain A.
    let mut items: Vec<(&'static str, ConstructSpan1, u32)> = Vec::new();
    items.push((
        "EXACT_ANCHOR",
        ConstructSpan1::from_raw_1based(1, 200).expect("span"),
        50,
    ));
    for _ in 0..20 {
        items.push((
            "DOM_A",
            ConstructSpan1::from_raw_1based(1, 100).expect("span"),
            1_200,
        ));
    }
    for _ in 0..4 {
        items.push((
            "DOM_B",
            ConstructSpan1::from_raw_1based(101, 200).expect("span"),
            150,
        ));
    }
    select_column_balanced_by_span(200, &mut items, 6, 1, |it| it.1);
    assert_eq!(items.len(), 6);
    assert_eq!(items[0].0, "EXACT_ANCHOR");
    let dom_b_kept = items.iter().filter(|it| it.0 == "DOM_B").count();
    assert!(
        dom_b_kept >= 2,
        "column-balanced truncation must retain minor Domain B hits, got {dom_b_kept}"
    );
}

#[test]
fn test_e59_clone_prune_ceiling_monotonicity() {
    use super::ClonePruneCeiling;
    use super::projection::filter_and_stratify_projected_rows_with_ceiling;

    // 100-aa base sequence with close orthologs at 99%, 96%, 92%, 85%, and 70% identity.
    let base: Vec<u8> = b"ACDEFGHIKLMNPQRSTVWY".repeat(5);
    let mutate = |n_mut: usize| -> Vec<u8> {
        let mut s = base.clone();
        for item in s.iter_mut().take(n_mut) {
            *item = if *item == b'A' { b'G' } else { b'A' };
        }
        s
    };
    let rows = vec![
        ExportedA3mRow {
            seq_id: SeqId::new(1),
            header: ">ref_99".to_owned(),
            a3m_ascii: mutate(1),
        },
        ExportedA3mRow {
            seq_id: SeqId::new(2),
            header: ">close_96".to_owned(),
            a3m_ascii: mutate(4),
        },
        ExportedA3mRow {
            seq_id: SeqId::new(3),
            header: ">mid_92".to_owned(),
            a3m_ascii: mutate(8),
        },
        ExportedA3mRow {
            seq_id: SeqId::new(4),
            header: ">div_85".to_owned(),
            a3m_ascii: mutate(15),
        },
        ExportedA3mRow {
            seq_id: SeqId::new(5),
            header: ">far_70".to_owned(),
            a3m_ascii: mutate(30),
        },
    ];

    let mut prev_count = 0usize;
    let mut counts = Vec::new();
    for max_id in [80u8, 90, 94, 98, 100] {
        let ceiling = ClonePruneCeiling::from_max_id(max_id);
        let kept = filter_and_stratify_projected_rows_with_ceiling(&base, &rows, 100, ceiling);
        assert!(
            kept.len() >= prev_count,
            "ClonePruneCeiling monotonicity violated at max_id={max_id}: {} < {prev_count}",
            kept.len()
        );
        prev_count = kept.len();
        counts.push((max_id, kept.len()));
    }
    assert_eq!(counts.last().copied(), Some((100, 5)));
    assert!(
        counts[4].1 > counts[1].1,
        "max_id=100 must preserve close orthologs pruned at max_id=90: {counts:?}"
    );
}

fn build_deferred_header_and_pair_test_vault(
    dir: &std::path::Path,
    seq_a_str: &str,
    seq_b_str: &str,
) -> anyhow::Result<std::path::PathBuf> {
    use pvault_core::types::TopologyMode;
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use std::fmt::Write as _;
    use std::io::Cursor;

    let alphabet = b"ACDEFGHIKLMNPQRSTVWY";
    let mut sto = String::new();
    // Cluster 0 (145 sequences -> spans 2 external `.pvpack` HeaderPages with rich prose descriptions)
    writeln!(sto, "# STOCKHOLM 1.0\n#=GF ID FAM_A\n#=GF AC PF92001.1")?;
    writeln!(
        sto,
        "#=GS CENT_A DE Chain A centroid OS=Homo sapiens OX=9606 GN=GNA0"
    )?;
    writeln!(sto, "CENT_A {seq_a_str}")?;
    for m in 0..144usize {
        let mut s = seq_a_str.as_bytes().to_vec();
        let n_mut = (m % 12) + 1;
        for k in 0..n_mut {
            let pos = (k * 5 + (m % 4)) % s.len();
            s[pos] = alphabet[(pos + k + 1 + (m % 7)) % alphabet.len()];
        }
        let tax = 1000 + m;
        writeln!(
            sto,
            "#=GS UNI_A_{m:03} DE Chain A ortholog {m} OS=Organism {m} OX={tax} TaxID={tax} GN=GNA{m}"
        )?;
        writeln!(sto, "UNI_A_{m:03} {}", std::str::from_utf8(&s)?)?;
    }
    writeln!(sto, "//")?;

    // Cluster 1 (paired partner sharing TaxIDs 1000..1015 with rich prose descriptions)
    writeln!(sto, "# STOCKHOLM 1.0\n#=GF ID FAM_B\n#=GF AC PF92002.1")?;
    writeln!(
        sto,
        "#=GS CENT_B DE Chain B centroid OS=Homo sapiens OX=9606 GN=GNB0"
    )?;
    writeln!(sto, "CENT_B {seq_b_str}")?;
    for m in 0..16usize {
        let mut s = seq_b_str.as_bytes().to_vec();
        let pos = (m * 3 + 2) % s.len();
        s[pos] = alphabet[(pos + 1 + (m % 5)) % alphabet.len()];
        let tax = 1000 + m;
        writeln!(
            sto,
            "#=GS UNI_B_{m:03} DE Chain B ortholog {m} OS=Organism {m} OX={tax} TaxID={tax} GN=GNB{m}"
        )?;
        writeln!(sto, "UNI_B_{m:03} {}", std::str::from_utf8(&s)?)?;
    }
    writeln!(sto, "//")?;

    let vault_path = dir.join("defer_hdr_pair.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    writer.finish(&vault_path)?;
    Ok(vault_path)
}

#[test]
fn test_deferred_header_resolution_bit_identity() -> anyhow::Result<()> {
    use super::{
        ClonePruneCeiling, ColabFoldFilterMode, MsaHeaderFormat, MultiClusterMsaQuery,
        VaultColabFoldExt,
    };
    use pvault_core::types::{Percentage, Residue};
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use std::num::NonZeroU16;

    let seq_a_str = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK";
    let seq_b_str = "MDGSGTGSRSGVESLPITFLLPHEKAAKPLDLKLPNLKLRIVAIKILNRRKIKNMEMEEK";
    let seq_a: Vec<Residue> = seq_a_str.bytes().filter_map(Residue::from_ascii).collect();

    let dir = tempfile::tempdir()?;
    let vault_path = build_deferred_header_and_pair_test_vault(dir.path(), seq_a_str, seq_b_str)?;
    let reader = VaultReader::open(LocalMmapStorage::open(&vault_path)?)?;
    let meta = reader.metadata();

    for (filter_mode, prune) in [
        (
            ColabFoldFilterMode::Filtered,
            ClonePruneCeiling::Default90Within95Bucket,
        ),
        (ColabFoldFilterMode::NoFilter, ClonePruneCeiling::Disabled),
    ] {
        let mut query = MultiClusterMsaQuery::new("101", &seq_a);
        query.min_centroid_pct_id = Percentage::new(30).expect("30");
        query.max_clusters = NonZeroU16::new(8).expect("8");
        query.max_seqs_per_cluster = NonZeroU32::new(128).expect("128");
        query.max_total_seqs = NonZeroU32::new(64).expect("64");
        query.header_format = MsaHeaderFormat::Accession;
        query.filter_mode = filter_mode;
        query.clone_prune_ceiling = prune;

        let bundle = reader.synthesize_query_msa(&query)?;
        assert!(
            !bundle.member_slab.is_empty(),
            "Expected non-empty synthesized MSA for {filter_mode:?}"
        );
        for (idx, (span, emitted_hdr, _seq)) in bundle.member_slab.iter_rows().enumerate() {
            let sid = span.seq_id.expect("synthesized row must carry SeqId");
            let (acc, desc) = meta.get_header(sid)?;
            let expected = if desc.is_empty() {
                acc
            } else {
                format!("{acc} {desc}")
            };
            assert_eq!(
                emitted_hdr, expected,
                "Deferred header mismatch at row {idx} ({filter_mode:?})"
            );
            assert!(
                emitted_hdr.contains("OS="),
                "MsaHeaderFormat::Accession must preserve prose description: {emitted_hdr}"
            );
        }
    }
    Ok(())
}

#[test]
fn test_pair_a3m_accession_only_bit_identity() -> anyhow::Result<()> {
    use super::{
        ChainQuery, ColabFoldA3mWireFormat, MsaHeaderFormat, PairedMsaQuery,
        PairedMsaSynthesisOptions, ParalogPairingStrategy, VaultColabFoldExt,
    };
    use pvault_core::search::HomologSearchPassMode;
    use pvault_core::types::{Percentage, Residue};
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use std::num::NonZeroU16;

    let seq_a_str = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVK";
    let seq_b_str = "MDGSGTGSRSGVESLPITFLLPHEKAAKPLDLKLPNLKLRIVAIKILNRRKIKNMEMEEK";
    let seq_a: Vec<Residue> = seq_a_str.bytes().filter_map(Residue::from_ascii).collect();
    let seq_b: Vec<Residue> = seq_b_str.bytes().filter_map(Residue::from_ascii).collect();

    let dir = tempfile::tempdir()?;
    let vault_path = build_deferred_header_and_pair_test_vault(dir.path(), seq_a_str, seq_b_str)?;
    let reader = VaultReader::open(LocalMmapStorage::open(&vault_path)?)?;

    let pair_chains = [
        ChainQuery {
            chain_id: 1,
            header: "101",
            residues: &seq_a,
        },
        ChainQuery {
            chain_id: 2,
            header: "102",
            residues: &seq_b,
        },
    ];
    let paired_acc = reader.synthesize_paired_msa_with_options(
        &PairedMsaQuery {
            chains: &pair_chains,
            min_centroid_pct_id: Percentage::new(30).expect("30"),
            max_clusters_per_chain: NonZeroU16::new(8).expect("8"),
            max_paired_rows: NonZeroU32::new(64).expect("64"),
            strategy: ParalogPairingStrategy::BestIdentity,
            header_format: MsaHeaderFormat::Accession,
            pass_mode: HomologSearchPassMode::TwoPassForced,
        },
        PairedMsaSynthesisOptions::default(),
    )?;
    let paired_acc_only = reader.synthesize_paired_msa_with_options(
        &PairedMsaQuery {
            chains: &pair_chains,
            min_centroid_pct_id: Percentage::new(30).expect("30"),
            max_clusters_per_chain: NonZeroU16::new(8).expect("8"),
            max_paired_rows: NonZeroU32::new(64).expect("64"),
            strategy: ParalogPairingStrategy::BestIdentity,
            header_format: MsaHeaderFormat::AccessionOnly,
            pass_mode: HomologSearchPassMode::TwoPassForced,
        },
        PairedMsaSynthesisOptions::default(),
    )?;
    assert!(
        paired_acc.slab.len() >= 10,
        "Expected >= 10 paired species rows, got {}",
        paired_acc.slab.len()
    );
    assert_eq!(
        paired_acc.to_wire_bytes(ColabFoldA3mWireFormat::StandaloneCardinalityA3m),
        paired_acc_only.to_wire_bytes(ColabFoldA3mWireFormat::StandaloneCardinalityA3m),
        "pair.a3m must be 100% byte-identical between Accession and AccessionOnly"
    );
    assert_eq!(
        paired_acc.to_wire_bytes(ColabFoldA3mWireFormat::ColabFoldTarNulSections),
        paired_acc_only.to_wire_bytes(ColabFoldA3mWireFormat::ColabFoldTarNulSections),
        "pair.a3m NUL-section wire bytes must be 100% byte-identical"
    );
    Ok(())
}

#[test]
fn test_msa_purity_x_masked_clone_pruning_and_verbatim_preservation() {
    use super::projection::filter_and_stratify_projected_rows;
    use crate::reader::ExportedA3mRow;

    // 100-aa query; one clean 95%-ID homolog + three 95%-ID copies with heavy X-masking (35 X's).
    let query: Vec<u8> = b"ACDEFGHIKLMNPQRSTVWY"
        .iter()
        .cycle()
        .take(100)
        .copied()
        .collect();
    let mut clean_95 = query.clone();
    for pos in [5usize, 15, 25, 35, 45] {
        clean_95[pos] = if clean_95[pos] == b'A' { b'S' } else { b'A' };
    }
    let mut x_copy_1 = clean_95.clone();
    x_copy_1[60..95].fill(b'X');
    let mut x_copy_2 = clean_95.clone();
    x_copy_2[55..90].fill(b'X');

    // Distinct 60%-ID homolog carrying 10 X's (90% canonical cov) must survive with X verbatim!
    let mut distinct_x = query.clone();
    for (i, b) in distinct_x.iter_mut().enumerate().take(40) {
        *b = b"WVYTSRQPNMLKIHGFEDCA"[i % 20];
    }
    distinct_x[85..95].fill(b'X');

    // X-inflated fragment: 35 observed + 55 X's = 35% canonical cov (<50%) -> must be rejected
    // once full-length pool is non-empty!
    let mut x_frag = vec![b'-'; 100];
    x_frag[0..35].copy_from_slice(&clean_95[0..35]);
    x_frag[35..90].fill(b'X');

    let mut rows = vec![
        ExportedA3mRow {
            seq_id: Some(pvault_core::types::SeqId::new(1).expect("s1")),
            header: "X_COPY_1".to_owned(),
            a3m_ascii: x_copy_1,
        },
        ExportedA3mRow {
            seq_id: Some(pvault_core::types::SeqId::new(2).expect("s2")),
            header: "CLEAN_95".to_owned(),
            a3m_ascii: clean_95,
        },
        ExportedA3mRow {
            seq_id: Some(pvault_core::types::SeqId::new(3).expect("s3")),
            header: "X_COPY_2".to_owned(),
            a3m_ascii: x_copy_2,
        },
        ExportedA3mRow {
            seq_id: Some(pvault_core::types::SeqId::new(4).expect("s4")),
            header: "DISTINCT_X".to_owned(),
            a3m_ascii: distinct_x,
        },
        ExportedA3mRow {
            seq_id: Some(pvault_core::types::SeqId::new(5).expect("s5")),
            header: "X_FRAG".to_owned(),
            a3m_ascii: x_frag,
        },
    ];
    // Populate 110 diverse high-ID background rows (87% ID, bucket 8) so
    // `pre_clone_prune_passing_count >= 100` AND `b8 + b9 > 64` activates bucket clone pruning
    // (`INV-CF-HIGH-ID-CLONE-PRUNE-1`) and disables the sparse fragment-only fallback.
    let alphabet = b"ACDEFGHIKLMNPQRSTVWY";
    for i in 0..110u32 {
        let mut bg = query.clone();
        for k in 0..13usize {
            let pos = (k * 7 + (i as usize)) % 100;
            // Shift by 1..=19 (mod 20) so every mutation strictly differs from `query[pos]`.
            bg[pos] = alphabet[(pos + 1 + ((i as usize) % 19)) % 20];
        }
        rows.push(ExportedA3mRow {
            seq_id: Some(pvault_core::types::SeqId::new(100 + i).expect("bg")),
            header: format!("BG_{i}"),
            a3m_ascii: bg,
        });
    }

    let kept = filter_and_stratify_projected_rows(&query, rows, 200);
    let headers: Vec<&str> = kept.iter().map(|r| r.header.as_str()).collect();
    assert!(
        headers.contains(&"CLEAN_95"),
        "Clean 0%-X 95%-ID representative must survive: {headers:?}"
    );
    assert!(
        !headers.contains(&"X_COPY_1") && !headers.contains(&"X_COPY_2"),
        "X-masked 95%-ID copies must collapse against CLEAN_95 under >=90%/95% clone pruning: {headers:?}"
    );
    assert!(
        !headers.contains(&"X_FRAG"),
        "X-inflated 35%-canonical-cov fragment must be rejected: {headers:?}"
    );
    let kept_distinct = kept
        .iter()
        .find(|r| r.header == "DISTINCT_X")
        .expect("Distinct 60%-ID homolog carrying 10 X's must survive");
    assert_eq!(
        kept_distinct
            .a3m_ascii
            .iter()
            .fold(0usize, |acc, &b| acc + usize::from(b == b'X')),
        10,
        "Emitted A3M sequence bytes must preserve X verbatim (never mutating X -> -)"
    );
}

#[test]
fn test_msa_purity_paired_overlap_guard_retires_35aa_bypass_and_excludes_x() {
    use super::passes_paired_overlap_guard;

    // 476-aa rbcL chain: 35 observed aa (7.3%) MUST be rejected (retired 35-aa bypass).
    let mut frag35 = vec![b'-'; 476];
    frag35[100..135].fill(b'A');
    assert!(!passes_paired_overlap_guard(476, &frag35));

    // 119 observed aa on 476 aa = exact 25.0% -> passes.
    let mut cov25 = vec![b'-'; 476];
    cov25[0..119].fill(b'A');
    assert!(passes_paired_overlap_guard(476, &cov25));

    // 118 observed aa + 200 X's on 476 aa = 24.8% canonical -> MUST fail!
    let mut x_inflated = vec![b'-'; 476];
    x_inflated[0..118].fill(b'A');
    x_inflated[118..318].fill(b'X');
    assert!(!passes_paired_overlap_guard(476, &x_inflated));
}

fn build_test_scored_projected_row(
    query: &[u8],
    chunk: &mut crate::reader::A3mChunkSlab,
    sid: u32,
    hdr: &str,
    seq: &[u8],
    domain_span: Option<pvault_core::types::ConstructSpan1>,
    domain_group: Option<u16>,
) -> super::projection::ScoredProjectedRowSpan {
    use pvault_core::search::compute_projected_a3m_metrics_ascii;
    use pvault_core::types::{EmittedRowSpan, SeqId};

    let m = compute_projected_a3m_metrics_ascii(query, seq, domain_span);
    chunk
        .push_row_slices(SeqId::new(sid), hdr.as_bytes(), seq)
        .expect("push row");
    let span = *chunk.rows.last().expect("span");
    let len_u16 = u16::try_from(seq.len()).expect("len");
    super::projection::ScoredProjectedRowSpan {
        cluster_idx: 0,
        span,
        seq_len: len_u16,
        row_span: EmittedRowSpan::full_length(len_u16),
        qcov: m.qcov,
        qid: m.qid,
        domain_cov: m.domain_cov,
        domain_group,
        non_gap_cols: m.non_gap_cols,
        x_cols: m.x_cols,
        aligned_query_span: m.aligned_query_span,
        qsc_gapped: m.qsc_gapped,
        qsc_mmseqs: m.qsc_mmseqs,
    }
}

#[test]
fn test_msa_purity_domain_span_column_deficit_rejects_barcodes() {
    use super::ClonePruneCeiling;
    use super::projection::{WithinClusterPruneStats, select_stratified_and_front_loaded_indices};
    use crate::reader::A3mChunkSlab;
    use pvault_core::types::ConstructSpan1;

    let q_len = 480usize;
    let query: Vec<u8> = b"ACDEFGHIKLMNPQRSTVWY"
        .iter()
        .cycle()
        .take(q_len)
        .copied()
        .collect();
    let alphabet = b"ACDEFGHIKLMNPQRSTVWY";

    let mut chunk_a = A3mChunkSlab::default();
    let mut spans_a = Vec::new();
    let full_span = ConstructSpan1::from_raw_1based(1, 480).expect("full");
    let barcode_span = ConstructSpan1::from_raw_1based(150, 195).expect("barcode");
    for i in 0..160u32 {
        let mut s = query.clone();
        for k in 0..144usize {
            let pos = (k * 3 + (i as usize)) % q_len;
            s[pos] = alphabet[(pos + (i as usize) + 1) % 20];
        }
        spans_a.push(build_test_scored_projected_row(
            &query,
            &mut chunk_a,
            1 + i,
            &format!("FULL_{i}"),
            &s,
            Some(full_span),
            Some(0),
        ));
    }
    for i in 0..40u32 {
        let mut s = vec![b'-'; q_len];
        for (pos, dst) in s.iter_mut().enumerate().take(195).skip(149) {
            *dst = if (pos + (i as usize)).is_multiple_of(4) {
                alphabet[(pos + (i as usize) + 3) % 20]
            } else {
                query[pos]
            };
        }
        spans_a.push(build_test_scored_projected_row(
            &query,
            &mut chunk_a,
            1_000 + i,
            &format!("BARCODE_{i}"),
            &s,
            Some(barcode_span),
            Some(1),
        ));
    }
    let bufs_a = [chunk_a.buf];
    let kept_a = select_stratified_and_front_loaded_indices(
        q_len,
        &mut spans_a,
        &bufs_a,
        150,
        WithinClusterPruneStats::default(),
        ClonePruneCeiling::Default90Within95Bucket,
    );
    let kept_barcodes = kept_a.iter().filter(|&&idx| spans_a[idx].qcov < 50).count();
    assert_eq!(
        kept_barcodes, 0,
        "Barcode fragments overlapping core saturated at >= diff_target (160 >= 150) must be rejected even with domain_span=Some(...)"
    );
    assert!(kept_a.len() >= 100);
}

#[test]
fn test_msa_purity_domain_span_column_deficit_retains_multidomain() {
    use super::ClonePruneCeiling;
    use super::projection::{WithinClusterPruneStats, select_stratified_and_front_loaded_indices};
    use crate::reader::A3mChunkSlab;
    use pvault_core::types::ConstructSpan1;

    let q_len = 480usize;
    let query: Vec<u8> = b"ACDEFGHIKLMNPQRSTVWY"
        .iter()
        .cycle()
        .take(q_len)
        .copied()
        .collect();
    let alphabet = b"ACDEFGHIKLMNPQRSTVWY";

    let mut chunk_b = A3mChunkSlab::default();
    let mut spans_b = Vec::new();
    let dom_a_span = ConstructSpan1::from_raw_1based(1, 260).expect("domA");
    let dom_b_span = ConstructSpan1::from_raw_1based(281, 480).expect("domB");
    for i in 0..160u32 {
        let mut s = vec![b'-'; q_len];
        s[0..260].copy_from_slice(&query[0..260]);
        for k in 0..78usize {
            let pos = (k * 3 + (i as usize)) % 260;
            s[pos] = alphabet[(pos + (i as usize) + 2) % 20];
        }
        spans_b.push(build_test_scored_projected_row(
            &query,
            &mut chunk_b,
            1 + i,
            &format!("DOMA_{i}"),
            &s,
            Some(dom_a_span),
            Some(0),
        ));
    }
    for i in 0..40u32 {
        let mut s = vec![b'-'; q_len];
        s[280..480].copy_from_slice(&query[280..480]);
        for k in 0..60usize {
            let pos = 280 + ((k * 3 + (i as usize)) % 200);
            s[pos] = alphabet[(pos + (i as usize) + 5) % 20];
        }
        spans_b.push(build_test_scored_projected_row(
            &query,
            &mut chunk_b,
            2_000 + i,
            &format!("DOMB_{i}"),
            &s,
            Some(dom_b_span),
            Some(1),
        ));
    }
    let bufs_b = [chunk_b.buf];
    let kept_b = select_stratified_and_front_loaded_indices(
        q_len,
        &mut spans_b,
        &bufs_b,
        200,
        WithinClusterPruneStats::default(),
        ClonePruneCeiling::Default90Within95Bucket,
    );
    let kept_dom_b = kept_b
        .iter()
        .filter(|&&idx| spans_b[idx].domain_group == Some(1))
        .count();
    assert!(
        kept_dom_b >= 20,
        "True secondary Domain B with column deficit MUST be retained (got {kept_dom_b})"
    );
}

#[test]
fn test_msa_purity_pre_decode_quota_suppresses_non_deficit_barcode_clusters_only_when_filtered()
-> anyhow::Result<()> {
    use super::{ColabFoldFilterMode, MsaHeaderFormat, MultiClusterMsaQuery, VaultColabFoldExt};
    use pvault_core::types::{Percentage, Residue, TopologyMode};
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use std::fmt::Write as _;
    use std::io::Cursor;
    use std::num::NonZeroU16;

    // 100-aa query; Cluster 0 = 300 full-length homologs (100% cov >= decode_budget = 300);
    // Cluster 1 = 80 short 44-aa barcode fragments overlapping cols 28..72 (44% cov, ZERO deficit).
    let query_str: String = "ACDEFGHIKLMNPQRSTVWY".repeat(5);
    let query_res: Vec<Residue> = query_str.bytes().filter_map(Residue::from_ascii).collect();
    let alphabet = b"ACDEFGHIKLMNPQRSTVWY";
    let mut sto = String::new();
    writeln!(sto, "# STOCKHOLM 1.0\n#=GF ID FULL_CORE\n#=GF AC PF88001.1")?;
    writeln!(sto, "FULL_CENT {query_str}")?;
    for i in 1..300usize {
        let mut b = query_str.as_bytes().to_vec();
        for k in 0..18usize {
            let pos = (k * 5 + i) % 100;
            b[pos] = alphabet[(pos + i + 1) % 20];
        }
        writeln!(sto, "FULL_{i:03} {}", std::str::from_utf8(&b)?)?;
    }
    writeln!(sto, "//")?;

    // 44-aa short fragment centroid (44% >= 40% search centroid-length ratio, < 50% hit_cov_query)
    // overlapping well-covered cols 28..72 with zero column deficit.
    let frag_cent = &query_str[28..72];
    writeln!(
        sto,
        "# STOCKHOLM 1.0\n#=GF ID BARCODE_FRAG\n#=GF AC PF88002.1"
    )?;
    writeln!(sto, "FRAG_CENT {frag_cent}")?;
    for i in 1..80usize {
        let mut b = frag_cent.as_bytes().to_vec();
        for k in 0..4usize {
            let pos = (k * 7 + i) % 44;
            b[pos] = alphabet[(pos + i + 2) % 20];
        }
        writeln!(sto, "FRAG_{i:03} {}", std::str::from_utf8(&b)?)?;
    }
    writeln!(sto, "//")?;

    let dir = tempfile::tempdir()?;
    let vp = dir.path().join("barcode_quota.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    writer.finish(&vp)?;
    let reader = VaultReader::open(LocalMmapStorage::open(&vp)?)?;

    // Filtered mode suppresses non-deficit short barcode cluster (`decode_budget = 300`,
    // `diff_cap = 6000.min(300) = 300`, full-length Cluster 0 capacity = 300 >= diff_cap)!
    let mut q_filt = MultiClusterMsaQuery::new("101", &query_res);
    q_filt.min_centroid_pct_id = Percentage::new(30).expect("30");
    q_filt.max_clusters = NonZeroU16::new(8).expect("8");
    q_filt.max_total_seqs = NonZeroU32::new(150).expect("150");
    q_filt.max_seqs_per_cluster = NonZeroU32::new(300).expect("300");
    q_filt.header_format = MsaHeaderFormat::AccessionOnly;
    q_filt.filter_mode = ColabFoldFilterMode::Filtered;
    let res_filt = reader.synthesize_query_msa(&q_filt)?;
    let frag_rows_filt = res_filt
        .member_slab
        .iter_rows()
        .filter(|(_, hdr, _)| hdr.starts_with("FRAG_"))
        .count();
    assert_eq!(
        frag_rows_filt, 0,
        "Filtered mode must suppress non-deficit short barcode fragments"
    );

    // NoFilter mode preserves unfiltered recall of short fragment clusters!
    let mut q_nofilt = q_filt;
    q_nofilt.filter_mode = ColabFoldFilterMode::NoFilter;
    let res_nofilt = reader.synthesize_query_msa(&q_nofilt)?;
    let frag_rows_nofilt = res_nofilt
        .member_slab
        .iter_rows()
        .filter(|(_, hdr, _)| hdr.starts_with("FRAG_"))
        .count();
    assert!(
        frag_rows_nofilt > 0,
        "NoFilter mode must still decode short fragment clusters"
    );
    Ok(())
}

#[test]
fn test_multidomain_canonical_diff_retains_standalone_kinase_under_1800_full_length() {
    use super::projection::{
        WithinClusterPruneStats, compute_column_balanced_quotas_for_test,
        select_stratified_and_front_loaded_indices,
    };
    use super::{ClonePruneCeiling, ColabFoldFilterMode};
    use crate::reader::A3mChunkSlab;
    use pvault_core::types::ConstructSpan1;

    // BRAF_766-like multi-domain query (L = 766):
    // 1,800 full-length orthologs (> 512, < 3,000) + 2,000 standalone Kinase (457..=717, 34% cov).
    let q_len = 766usize;
    let full_span = ConstructSpan1::from_raw_1based(1, 766).expect("full");
    let kinase_span = ConstructSpan1::from_raw_1based(457, 717).expect("kinase");

    // 1) Pre-decode: full-length capacity 8,000 (like BRAF_766's 124 vertebrate RAF clusters
    //    before 90% clone pruning!) + 10,000 standalone Kinase at decode_budget = 20,000.
    //    Full-length priority water-fill + surplus MUST still decode all 10,000 Kinase members!
    let quotas = compute_column_balanced_quotas_for_test(
        q_len,
        &[
            (100, Some(full_span), 8_000),
            (34, Some(kinase_span), 10_000),
        ],
        20_000,
        ColabFoldFilterMode::Filtered,
    );
    assert_eq!(quotas[0], 8_000);
    assert_eq!(
        quotas[1], 10_000,
        "Standalone Kinase cluster must retain full decode quota under full-length-priority water-fill when decode_budget remains available"
    );

    // 2) Post-decode: diff_target = MMSEQS_MSA_DIFF = 3,000 at max_total = 10,000.
    // 1,800 full-length rows (< 3,000) + 2,000 standalone Kinase cluster rows => Kinase MUST survive.
    let alphabet = b"ACDEFGHIKLMNPQRSTVWY";
    let query: Vec<u8> = (0..q_len).map(|i| alphabet[(i * 7 + 3) % 20]).collect();
    let mut chunk = A3mChunkSlab::default();
    let mut spans = Vec::with_capacity(3_800);
    for i in 0..1_800u32 {
        let mut s = query.clone();
        for p in (0..q_len).step_by(3) {
            let h = (u64::from(i).wrapping_mul(0x517C_C1B7_2722_0A95))
                ^ ((p as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            s[p] = alphabet[usize::try_from((h ^ (h >> 17)) % 20).unwrap_or(0)];
        }
        spans.push(build_test_scored_projected_row(
            &query,
            &mut chunk,
            1 + i,
            &format!("FL_{i}"),
            &s,
            Some(full_span),
            Some(0),
        ));
    }
    for i in 0..2_000u32 {
        let mut s = vec![b'-'; q_len];
        s[456..717].copy_from_slice(&query[456..717]);
        for p in (456..717).step_by(3) {
            let h = (u64::from(i).wrapping_mul(0x94D0_49BB_1331_11EB))
                ^ ((p as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            s[p] = alphabet[usize::try_from((h ^ (h >> 17)) % 20).unwrap_or(0)];
        }
        spans.push(build_test_scored_projected_row(
            &query,
            &mut chunk,
            10_000 + i,
            &format!("KIN_{i}"),
            &s,
            Some(kinase_span),
            Some(1),
        ));
    }
    let bufs = [chunk.buf];
    let kept = select_stratified_and_front_loaded_indices(
        q_len,
        &mut spans,
        &bufs,
        10_000,
        WithinClusterPruneStats::default(),
        ClonePruneCeiling::Default90Within95Bucket,
    );
    let kept_kinase = kept
        .iter()
        .filter(|&&idx| spans[idx].domain_group == Some(1))
        .count();
    assert_eq!(
        kept_kinase, 1_200,
        "Smooth 5-band --diff 3000 must admit exact Band-3 deficit (3,000 - 1,800 = 1,200) standalone Kinase rows, got {kept_kinase}"
    );
}

fn build_synthetic_full_plus_short_spans(
    query: &[u8],
    n_full: u32,
    n_short: u32,
    short_dom_span: pvault_core::types::ConstructSpan1,
    short_dom_group: u16,
) -> (Vec<u8>, Vec<ScoredProjectedRowSpan>) {
    use crate::reader::A3mChunkSlab;
    use pvault_core::types::ConstructSpan1;

    let q_len = query.len();
    let alphabet = b"ACDEFGHIKLMNPQRSTVWY";
    let full_span =
        ConstructSpan1::from_raw_1based(1, u16::try_from(q_len).expect("len")).expect("full");
    let mut chunk = A3mChunkSlab::default();
    let mut spans = Vec::with_capacity((n_full + n_short) as usize);
    for i in 0..n_full {
        let mut s = query.to_vec();
        for p in (0..q_len).step_by(4) {
            let h = (u64::from(i).wrapping_mul(0x517C_C1B7_2722_0A95))
                ^ ((p as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            s[p] = alphabet[usize::try_from((h ^ (h >> 17)) % 20).unwrap_or(0)];
        }
        spans.push(build_test_scored_projected_row(
            query,
            &mut chunk,
            1 + i,
            &format!("FL_{i}"),
            &s,
            Some(full_span),
            Some(0),
        ));
    }
    for i in 0..n_short {
        let mut s = vec![b'-'; q_len];
        s[149..211].copy_from_slice(&query[149..211]);
        for k in 0..18usize {
            let pos = 149 + ((k * 3 + (i as usize) * 5) % 62);
            s[pos] = alphabet[(pos + (i as usize) + k + 3) % 20];
        }
        spans.push(build_test_scored_projected_row(
            query,
            &mut chunk,
            10_000 + i,
            &format!("SHORT_{i}"),
            &s,
            Some(short_dom_span),
            Some(short_dom_group),
        ));
    }
    (chunk.buf, spans)
}

#[test]
fn test_barcode_flooded_canonical_diff_suppresses_barcode_clusters_and_internal_fragments() {
    use super::projection::{
        WithinClusterPruneStats, compute_column_balanced_quotas_for_test,
        select_stratified_and_front_loaded_indices,
    };
    use super::{ClonePruneCeiling, ColabFoldFilterMode};
    use pvault_core::types::ConstructSpan1;

    // rbcL-like single-domain query (L = 480):
    // 10,000 full-length cluster capacity (>= 6,000 diff_cap) + 500 short 13%-cov barcode clusters.
    let q_len = 480usize;
    let full_span = ConstructSpan1::from_raw_1based(1, 480).expect("full");
    let barcode_span = ConstructSpan1::from_raw_1based(150, 211).expect("barcode 62aa = 13%");

    // 1) Pre-decode: when full-length capacity (25,000) saturates decode_budget (20,000) across
    // the entire single-domain span, full-length-priority water-fill + surplus allocates 100% of
    // decode_budget to full-length clusters (0 quota to barcode clusters), while NoFilter keeps recall.
    let quotas_filt = compute_column_balanced_quotas_for_test(
        q_len,
        &[
            (100, Some(full_span), 25_000),
            (13, Some(barcode_span), 500),
        ],
        20_000,
        ColabFoldFilterMode::Filtered,
    );
    assert_eq!(quotas_filt[0], 20_000);
    assert_eq!(
        quotas_filt[1], 0,
        "Short 13%-cov barcode cluster must receive 0 decode quota when full-length capacity saturates decode_budget"
    );
    let quotas_nofilt = compute_column_balanced_quotas_for_test(
        q_len,
        &[
            (100, Some(full_span), 25_000),
            (13, Some(barcode_span), 500),
        ],
        10_000,
        ColabFoldFilterMode::NoFilter,
    );
    assert!(
        quotas_nofilt[1] > 0,
        "NoFilter mode must preserve short cluster decode quota"
    );

    let alphabet = b"ACDEFGHIKLMNPQRSTVWY";
    let query: Vec<u8> = (0..q_len).map(|i| alphabet[(i * 11 + 5) % 20]).collect();

    // 2a) Internal fragments inside a full-length cluster (`domain_span = full_span`, `domain_cov = 13`)
    // MUST be rejected even when full-length depth is 1,200 (< 3,000).
    let (buf_internal, mut spans_internal) =
        build_synthetic_full_plus_short_spans(&query, 1_200, 200, full_span, 0);
    let bufs_internal = [buf_internal];
    let kept_internal = select_stratified_and_front_loaded_indices(
        q_len,
        &mut spans_internal,
        &bufs_internal,
        10_000,
        WithinClusterPruneStats::default(),
        ClonePruneCeiling::Default90Within95Bucket,
    );
    assert_eq!(
        kept_internal
            .iter()
            .filter(|&&idx| spans_internal[idx].qcov < 50)
            .count(),
        0,
        "Short 13%-cov fragments inside a full-length cluster must be rejected unconditionally"
    );

    // 2b) Standalone barcode clusters (`domain_span = barcode_span`, `domain_cov = 100`) MUST be
    // rejected post-decode when full-length depth is 3,100 (>= MMSEQS_MSA_DIFF = 3,000).
    let (buf_sat, mut spans_sat) =
        build_synthetic_full_plus_short_spans(&query, 3_100, 500, barcode_span, 1);
    let bufs_sat = [buf_sat];
    let kept_sat = select_stratified_and_front_loaded_indices(
        q_len,
        &mut spans_sat,
        &bufs_sat,
        10_000,
        WithinClusterPruneStats::default(),
        ClonePruneCeiling::Default90Within95Bucket,
    );
    assert_eq!(
        kept_sat
            .iter()
            .filter(|&&idx| spans_sat[idx].qcov < 50)
            .count(),
        0,
        "Standalone barcode cluster rows must be rejected post-decode when full-length depth (3,100) >= MMSEQS_MSA_DIFF (3,000)"
    );
}

#[test]
fn test_meff80_full_length_shadow_pruning_rejects_high_id_barcodes_below_diff() {
    use super::ClonePruneCeiling;
    use super::projection::{WithinClusterPruneStats, select_stratified_and_front_loaded_indices};
    use pvault_core::types::ConstructSpan1;

    // Even when full-length depth is 120 (< MMSEQS_MSA_DIFF = 3,000, as on rbcL post-prune),
    // standalone short barcode fragments >= 80% identical to an existing full-length row
    // (`Morcos 2011` `Meff_80` sequence-cluster equivalence) MUST be shadow-pruned!
    let q_len = 480usize;
    let alphabet = b"ACDEFGHIKLMNPQRSTVWY";
    let query: Vec<u8> = (0..q_len).map(|i| alphabet[(i * 11 + 5) % 20]).collect();
    let barcode_span = ConstructSpan1::from_raw_1based(150, 211).expect("barcode 62aa = 13%");
    let (mut buf_shadow, mut spans_shadow) =
        build_synthetic_full_plus_short_spans(&query, 120, 0, barcode_span, 1);
    let mut shadow_chunk = crate::reader::A3mChunkSlab {
        rows: Vec::new(),
        buf: core::mem::take(&mut buf_shadow),
    };
    let ref_full_seq = spans_shadow[0]
        .seq(core::slice::from_ref(&shadow_chunk.buf))
        .to_vec();
    for i in 0..40u32 {
        let mut s = vec![b'-'; q_len];
        // Copy ~92% of `ref_full_seq[149..211]` (5 single-residue mutations -> ~92% ID >= 80%).
        s[149..211].copy_from_slice(&ref_full_seq[149..211]);
        for k in 0..5usize {
            let pos = 149 + ((k * 11 + (i as usize)) % 62);
            s[pos] = alphabet[(pos + (i as usize) + k + 1) % 20];
        }
        spans_shadow.push(build_test_scored_projected_row(
            &query,
            &mut shadow_chunk,
            20_000 + i,
            &format!("SHADOW_BARCODE_{i}"),
            &s,
            Some(barcode_span),
            Some(1),
        ));
    }
    let bufs_shadow = [shadow_chunk.buf];
    let kept_shadow = select_stratified_and_front_loaded_indices(
        q_len,
        &mut spans_shadow,
        &bufs_shadow,
        10_000,
        WithinClusterPruneStats::default(),
        ClonePruneCeiling::Default90Within95Bucket,
    );
    assert_eq!(
        kept_shadow
            .iter()
            .filter(|&&idx| spans_shadow[idx].qcov < 50)
            .count(),
        0,
        "Standalone barcode fragments >= 80% identical to a full-length homolog must be shadow-pruned even below MMSEQS_MSA_DIFF"
    );
}

#[test]
fn test_stage3b_short_surplus_balances_minor_domains_without_starvation() {
    use super::projection::compute_column_balanced_quotas_for_test;
    use pvault_core::types::ConstructSpan1;

    // When raw full-length capacity (8,000) saturates diff_cap = 6,000, rare RBD (155..=227)
    // and CRD (234..=280) short domains MUST NOT be starved by a giant standalone Kinase cluster
    // (20,000) inside the remaining 12,000 surplus.
    let full766 = ConstructSpan1::from_raw_1based(1, 766).expect("full");
    let rbd = ConstructSpan1::from_raw_1based(155, 227).expect("rbd");
    let crd = ConstructSpan1::from_raw_1based(234, 280).expect("crd");
    let kin = ConstructSpan1::from_raw_1based(457, 717).expect("kin");
    let quotas = compute_column_balanced_quotas_for_test(
        766,
        &[
            (100, Some(full766), 8_000),
            (10, Some(rbd), 1_000),
            (6, Some(crd), 1_000),
            (34, Some(kin), 20_000),
        ],
        20_000,
        super::ColabFoldFilterMode::Filtered,
    );
    assert_eq!(quotas[0], 8_000);
    assert_eq!(
        quotas[1], 1_000,
        "Stage 3b must retain full RBD minor domain"
    );
    assert_eq!(
        quotas[2], 1_000,
        "Stage 3b must retain full CRD minor domain"
    );
    assert_eq!(
        quotas[3], 10_000,
        "Stage 3b fills remaining surplus with Kinase"
    );
}

#[test]
fn test_subsumption_preserves_partial_overlap_and_ignores_qsc_failing_decoys() {
    use super::ClonePruneCeiling;
    use super::projection::{WithinClusterPruneStats, select_stratified_and_front_loaded_indices};
    use crate::reader::A3mChunkSlab;
    use pvault_core::types::ConstructSpan1;

    // 2) Axis 4 partial-overlap counterexample (L = 1,000):
    // 120 qcov=70% homologs covering 1..=700 (gaps on 701..=1000) + 10 standalone 400-aa domain
    // rows covering 501..=900 sharing >= 80% identity ONLY on the 200-aa overlap (50% of cand).
    // Canonical `-c 0.8` requires >= 80% coverage of cand => MUST NOT falsely shadow!
    let q_len = 1_000usize;
    let alphabet = b"ACDEFGHIKLMNPQRSTVWY";
    let mut query: Vec<u8> = (0..q_len).map(|i| alphabet[(i * 7 + 3) % 20]).collect();
    // Make cols 0..500 + 900..1000 Aspartate (BLOSUM62(D, W) = -4) so an all-W decoy on those
    // 600 cols strictly fails `MemberQscFilterPolicy::UNPAIRED_DEFAULT` even when matching 500..900.
    query[0..500].fill(b'D');
    query[900..1000].fill(b'D');
    let span_a = ConstructSpan1::from_raw_1based(1, 700).expect("spanA");
    let span_b = ConstructSpan1::from_raw_1based(501, 900).expect("spanB");
    let mut chunk = A3mChunkSlab::default();
    let mut spans = Vec::new();
    for i in 0..120u32 {
        let mut s = vec![b'-'; q_len];
        s[0..700].copy_from_slice(&query[0..700]);
        for p in (0..500).step_by(4) {
            let h = (u64::from(i).wrapping_mul(0x517C_C1B7_2722_0A95))
                ^ ((p as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            s[p] = alphabet[usize::try_from((h ^ (h >> 17)) % 20).unwrap_or(0)];
        }
        spans.push(build_test_scored_projected_row(
            &query,
            &mut chunk,
            1 + i,
            &format!("PART70_{i}"),
            &s,
            Some(span_a),
            Some(0),
        ));
    }
    // 20 qsc-failing full-length decoy rows (all-W on 0..500 and 900..1000 -> negative qsc)
    // that are 100% identical to query on 500..900: MUST be excluded from eligible_full and
    // MUST NOT phantom-shadow valid qsc-passing standalone 501..=900 rows!
    for i in 0..20u32 {
        let mut s = vec![b'W'; q_len];
        s[500..900].copy_from_slice(&query[500..900]);
        s[i as usize] = b'C';
        let row = build_test_scored_projected_row(
            &query,
            &mut chunk,
            500 + i,
            &format!("BAD_QSC_FULL_{i}"),
            &s,
            Some(ConstructSpan1::from_raw_1based(1, 1000).expect("full1k")),
            Some(0),
        );
        assert!(
            !super::projection::MemberQscFilterPolicy::UNPAIRED_DEFAULT
                .passes(row.qsc_mmseqs, row.qsc_gapped),
            "decoy row must fail unpaired qsc gate"
        );
        spans.push(row);
    }
    for i in 0..10u32 {
        let mut s = vec![b'-'; q_len];
        s[500..900].copy_from_slice(&query[500..900]);
        // Identical on 500..700 (50% overlap at 100% ID!), distinct mutations on 700..900
        for p in (700..900).step_by(5) {
            let h = (u64::from(i).wrapping_mul(0x94D0_49BB_1331_11EB))
                ^ ((p as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            s[p] = alphabet[usize::try_from((h ^ (h >> 17)) % 20).unwrap_or(0)];
        }
        spans.push(build_test_scored_projected_row(
            &query,
            &mut chunk,
            1_000 + i,
            &format!("DOM_B_{i}"),
            &s,
            Some(span_b),
            Some(1),
        ));
    }
    let bufs = [chunk.buf];
    let kept = select_stratified_and_front_loaded_indices(
        q_len,
        &mut spans,
        &bufs,
        10_000,
        WithinClusterPruneStats::default(),
        ClonePruneCeiling::Disabled,
    );
    let kept_dom_b = kept
        .iter()
        .filter(|&&idx| spans[idx].domain_group == Some(1))
        .count();
    assert_eq!(
        kept_dom_b, 10,
        "50%-overlapping standalone domain rows must NOT be falsely shadowed by partial 70%-cov homologs or qsc-failing full-length decoys"
    );
}

#[test]
fn test_disjoint_two_domain_shadow_pruning_bounded_work_and_zero_false_drops() {
    use super::ClonePruneCeiling;
    use super::projection::{WithinClusterPruneStats, select_stratified_and_front_loaded_indices};
    use crate::reader::A3mChunkSlab;
    use pvault_core::types::ConstructSpan1;

    // 60% / 40% disjoint two-domain query (L = 500): 2,000 DomA (1..=300) + 2,000 DomB (301..=500)
    // under `ClonePruneCeiling::Disabled` -> O(1) span pre-filter skips 100% of disjoint pairs
    // with zero false drops!
    let q_len = 500usize;
    let alphabet = b"ACDEFGHIKLMNPQRSTVWY";
    let query: Vec<u8> = (0..q_len).map(|i| alphabet[(i * 7 + 3) % 20]).collect();
    let span_a = ConstructSpan1::from_raw_1based(1, 300).expect("domA");
    let span_b = ConstructSpan1::from_raw_1based(301, 500).expect("domB");
    let mut chunk = A3mChunkSlab::default();
    let mut spans = Vec::with_capacity(4_000);
    for i in 0..2_000u32 {
        let mut s = vec![b'-'; q_len];
        s[0..300].copy_from_slice(&query[0..300]);
        for p in (0..300).step_by(4) {
            let h = (u64::from(i).wrapping_mul(0x517C_C1B7_2722_0A95))
                ^ ((p as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            s[p] = alphabet[usize::try_from((h ^ (h >> 17)) % 20).unwrap_or(0)];
        }
        spans.push(build_test_scored_projected_row(
            &query,
            &mut chunk,
            1 + i,
            &format!("DOMA_{i}"),
            &s,
            Some(span_a),
            Some(0),
        ));
    }
    for i in 0..2_000u32 {
        let mut s = vec![b'-'; q_len];
        s[300..500].copy_from_slice(&query[300..500]);
        for p in (300..500).step_by(4) {
            let h = (u64::from(i).wrapping_mul(0x94D0_49BB_1331_11EB))
                ^ ((p as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            s[p] = alphabet[usize::try_from((h ^ (h >> 17)) % 20).unwrap_or(0)];
        }
        spans.push(build_test_scored_projected_row(
            &query,
            &mut chunk,
            10_000 + i,
            &format!("DOMB_{i}"),
            &s,
            Some(span_b),
            Some(1),
        ));
    }
    let bufs = [chunk.buf];
    let kept = select_stratified_and_front_loaded_indices(
        q_len,
        &mut spans,
        &bufs,
        10_000,
        WithinClusterPruneStats::default(),
        ClonePruneCeiling::Disabled,
    );
    let kept_dom_b = kept
        .iter()
        .filter(|&&idx| spans[idx].domain_group == Some(1))
        .count();
    assert_eq!(
        kept_dom_b, 2_000,
        "All 2,000 disjoint Domain B rows must survive shadow-pruning with zero false drops"
    );
}

#[test]
fn test_disjoint_dominant_domain_cannot_starve_shadow_pruning_reps() {
    use super::ClonePruneCeiling;
    use super::projection::{WithinClusterPruneStats, select_stratified_and_front_loaded_indices};
    use crate::reader::A3mChunkSlab;
    use pvault_core::types::ConstructSpan1;

    // Asymmetric 1,000-aa query:
    // - 1,200 diverse 60%-cov Domain A rows (1..=600, > MAX_FRONT_LOADED_DIVERSE_REPS = 1,024!)
    // - 20 55%-cov Domain B-covering rows (451..=1000)
    // - 20 98%-identical barcode fragments on Domain B (701..=850, 15% cov)
    // Because the lossless sub-floor span-union prefix-sum pre-filter eliminates disjoint Domain A
    // rows BEFORE rep selection, the 1,200 Domain A rows MUST NOT starve the 20 Domain B-covering
    // rows out of the 1,024 rep slots => all 20 barcodes on 701..=850 MUST be pruned!
    let q_len = 1_000usize;
    let alphabet = b"ACDEFGHIKLMNPQRSTVWY";
    let query: Vec<u8> = (0..q_len).map(|i| alphabet[(i * 7 + 3) % 20]).collect();
    let span_a = ConstructSpan1::from_raw_1based(1, 600).expect("domA");
    let span_b_full = ConstructSpan1::from_raw_1based(451, 1000).expect("domBFull");
    let span_barcode = ConstructSpan1::from_raw_1based(701, 850).expect("barcode");
    let mut chunk = A3mChunkSlab::default();
    let mut spans = Vec::with_capacity(1_240);
    for i in 0..1_200u32 {
        let mut s = vec![b'-'; q_len];
        s[0..600].copy_from_slice(&query[0..600]);
        for p in (0..600).step_by(3) {
            let h = (u64::from(i).wrapping_mul(0x517C_C1B7_2722_0A95))
                ^ ((p as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            s[p] = alphabet[usize::try_from((h ^ (h >> 17)) % 20).unwrap_or(0)];
        }
        spans.push(build_test_scored_projected_row(
            &query,
            &mut chunk,
            1 + i,
            &format!("DOMA60_{i}"),
            &s,
            Some(span_a),
            Some(0),
        ));
    }
    for i in 0..20u32 {
        let mut s = vec![b'-'; q_len];
        s[450..1000].copy_from_slice(&query[450..1000]);
        s[450 + (i as usize)] = alphabet[(i as usize + 5) % 20];
        spans.push(build_test_scored_projected_row(
            &query,
            &mut chunk,
            5_000 + i,
            &format!("DOMB55_{i}"),
            &s,
            Some(span_b_full),
            Some(1),
        ));
    }
    for i in 0..20u32 {
        let mut s = vec![b'-'; q_len];
        s[700..850].copy_from_slice(&query[700..850]);
        s[700 + (i as usize)] = alphabet[(i as usize + 1) % 20];
        spans.push(build_test_scored_projected_row(
            &query,
            &mut chunk,
            9_000 + i,
            &format!("BARCODE_B_{i}"),
            &s,
            Some(span_barcode),
            Some(2),
        ));
    }
    let bufs = [chunk.buf];
    let kept = select_stratified_and_front_loaded_indices(
        q_len,
        &mut spans,
        &bufs,
        10_000,
        WithinClusterPruneStats::default(),
        ClonePruneCeiling::Disabled,
    );
    let kept_barcodes = kept
        .iter()
        .filter(|&&idx| spans[idx].domain_group == Some(2))
        .count();
    assert_eq!(
        kept_barcodes, 0,
        "1,200 disjoint 60%-cov Domain A rows must NOT starve 55%-cov Domain B-overlapping reps out of shadow-pruning"
    );
}

#[test]
fn test_mmseqs_qsc_gate_rejects_shifted_lrr_deletions_and_protects_shallow_families() {
    // 100-aa query; build shifted LRR-like rows with unbiased ungapped ~0.9 half-bits/col
    // (`>= 0.8` under the retired local heuristic) PLUS 2 internal deletion runs (`-6` open each)
    // so canonical MMseqs2 MsaFilter.cpp (`MMSEQS_BLOSUM62_BIAS_M02`, `PLTY_GAPOPEN=6`,
    // `PLTY_GAPEXTD=1`, `--qsc 0.8`) strictly rejects them when >= 100 rows exist, while leaving
    // shallow (< 100 row) families completely unthinned (`--filter-min-enable 100`).
    let q_pat = b"ALSKDIELVNPQRTGYHFMW";
    let q: Vec<u8> = q_pat.iter().copied().cycle().take(100).collect();

    let make_shifted_row = |i: usize| -> Vec<u8> {
        let mut s = q.clone();
        // Mutate ~75% of positions to conservative/neutral residues so unbiased ungapped sits near
        // ~0.8..0.9 half-bits/col while biased MMseqs2 (-0.2) minus 2 deletion opens (-12) drops < 0.8.
        let mut_pool = b"STVAGDNQEK";
        for p in 0..100 {
            if p % 4 != 0 {
                s[p] = mut_pool[(p + i) % mut_pool.len()];
            }
        }
        // Two 2-aa internal deletion runs (2 * (-6 - 1) = -14 half-bits)
        s[30] = b'-';
        s[31] = b'-';
        s[65] = b'-';
        s[66] = b'-';
        // Make every row uniquely identifiable across 0..30 without altering qsc_mmseqs < 0.8
        s[i] = if s[i] == b'C' { b'H' } else { b'C' };
        s
    };

    let sample_shifted = make_shifted_row(0);
    let m_shifted =
        pvault_core::search::compute_projected_a3m_metrics_ascii(&q, &sample_shifted, None);
    assert!(
        m_shifted.qsc_mmseqs < QscHalfBitsPerColX10::MMSEQS_QSC_DEFAULT,
        "Shifted LRR row must fall below canonical MMseqs2 --qsc 0.8 (got {:?})",
        m_shifted.qsc_mmseqs
    );

    // 1) Shallow family (30 rows < --filter-min-enable 100): MUST keep all shifted rows unthinned.
    let shallow_rows: Vec<ExportedA3mRow> = (0..30usize)
        .map(|i| ExportedA3mRow {
            seq_id: SeqId::new(u32::try_from(i + 1).expect("id")),
            header: format!(">shifted_{i}"),
            a3m_ascii: make_shifted_row(i),
        })
        .collect();
    let shallow_kept = filter_and_stratify_projected_rows(&q, shallow_rows, 500);
    assert_eq!(
        shallow_kept.len(),
        30,
        "Shallow family (< 100 rows) must bypass --qsc 0.8 via --filter-min-enable 100"
    );

    // 2) Deep family (110 clean rows + 30 shifted rows >= 100): MUST reject all 30 shifted rows.
    let mut deep_rows: Vec<ExportedA3mRow> = Vec::with_capacity(140);
    let alt_aa = b"DEKRNQSTVWYAFGHILMP";
    for i in 0..110usize {
        let mut seq = q.clone();
        seq[i % 100] = alt_aa[i % alt_aa.len()];
        seq[(i * 7 + 3) % 100] = alt_aa[(i + 5) % alt_aa.len()];
        deep_rows.push(ExportedA3mRow {
            seq_id: SeqId::new(u32::try_from(i + 1).expect("id")),
            header: format!(">clean_{i}"),
            a3m_ascii: seq,
        });
    }
    for i in 0..30usize {
        deep_rows.push(ExportedA3mRow {
            seq_id: SeqId::new(u32::try_from(200 + i).expect("id")),
            header: format!(">shifted_{i}"),
            a3m_ascii: make_shifted_row(i),
        });
    }
    let deep_kept = filter_and_stratify_projected_rows(&q, deep_rows, 500);
    let shifted_kept = deep_kept
        .iter()
        .filter(|r| r.header.starts_with(">shifted_"))
        .count();
    assert_eq!(
        shifted_kept, 0,
        "All shifted rows failing canonical MMseqs2 --qsc 0.8 must be rejected at >= 100 rows"
    );
}

#[test]
fn test_realign_accepts_cleaner_local_sw_trim_without_dropped_cols_tax() -> anyhow::Result<()> {
    use super::projection::{
        DirectPssmRealignSpec, RealignPostGuard, realign_projected_member_if_beneficial,
    };
    use pvault_core::search::QueryPssmProfile;
    use pvault_core::types::{EmittedRowSpan, Residue, TopologyMode};
    use pvault_storage::backend::{LocalMmapStorage, VaultStorage};
    use pvault_storage::reader::{TransitiveQueryContext, VaultReader};
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use std::io::Cursor;

    // 40-aa query: 34-aa conserved core + 6-aa C-terminal flank (`WWWWWW`).
    let core_seq = b"ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQ";
    let mut query_ascii = Vec::from(core_seq.as_slice());
    query_ascii.extend_from_slice(b"WWWWWW");
    let q_res: Vec<Residue> = query_ascii
        .iter()
        .map(|&b| Residue::from_ascii(b).expect("aa"))
        .collect();
    let pssm = QueryPssmProfile::from_query_blosum62_prior(&q_res);

    // Centroid matches query exactly; member matches the 34-aa core cleanly (with 0 gaps) and has
    // 6 weakly mismatched C-terminal residues (`DDDDDD`, BLOSUM62(W, D) = -4 -> -24 half-bits)
    // plus an artificial transitive deletion in the starting projected A3M row. Under the retired
    // `+2 * dropped_cols` tax, dropping 6 weakly aligned columns required +12 extra half-bits;
    // under canonical Gotoh local SW, ANY strict score improvement (`direct_score > trans_score`)
    // is accepted directly!
    let mut member_seq = Vec::from(core_seq.as_slice());
    member_seq.extend_from_slice(b"DDDDDD");

    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF AC PF99999\nCENTROID/1-40 {}\nMEMBER1/1-40  {}\n//\n",
        std::str::from_utf8(&query_ascii)?,
        std::str::from_utf8(&member_seq)?,
    );
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("realign_test.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    writer.finish(&path)?;

    let storage = LocalMmapStorage::open(&path)?;
    let reader = VaultReader::open(storage)?;
    let cid = pvault_core::types::ClusterId::ZERO;
    let meta = reader
        .index_view()
        .cluster_meta(cid)
        .expect("cluster 0 meta");
    let profile = reader.unpack_centroid_profile(cid)?;
    let block_bytes = reader
        .storage()
        .fetch_extent(meta.delta_extent().expect("extent"))?;
    let q_to_c = pvault_core::types::SequenceDelta {
        start_pos: 0,
        ops: vec![pvault_core::types::DeltaOp::Match {
            len: core::num::NonZeroU16::new(40).expect("nz"),
        }],
    };
    let tctx = TransitiveQueryContext {
        cluster_id: cid,
        meta: &meta,
        profile: &profile,
        query: &q_res,
        q_to_c: &q_to_c,
        block_bytes: &block_bytes,
    };

    // Transitive projection carrying a minor mismatch tail (`AAA` vs `WWW`, -9 half-bits) and a
    // single 1-aa internal deletion (`-12`) so direct Local SW trims the 6-aa non-homologous
    // C-terminal tail and removes the internal gap, yielding direct_score > trans_score.
    let mut seq_buf = b"ACDEFGHIKLMNPQ-STVWYACDEFGHIKLMNPQAAAAAA".to_vec();
    let trans_score_before = pssm.score_a3m_row_gotoh_unbiased(&seq_buf);
    let mut row_span = EmittedRowSpan::full_length(40);
    let mut direct_scratch = Vec::new();
    let member_sid = SeqId::new(meta.first_seq_id + 1).expect("member sid");

    let replaced = realign_projected_member_if_beneficial(
        &DirectPssmRealignSpec {
            reader: &reader,
            tctx: &tctx,
            pssm: &pssm,
            domain_span: None,
            seq_id: member_sid,
            seq_len: 40,
            post_guard: RealignPostGuard::None,
        },
        &mut seq_buf,
        0,
        &mut row_span,
        &mut direct_scratch,
    );
    let direct_score_after = pssm.score_a3m_row_gotoh_unbiased(&seq_buf);
    assert!(
        replaced,
        "Canonical Gotoh realignment must accept cleaner gapless Local SW trim without +2*dropped_cols tax"
    );
    assert!(
        direct_score_after > trans_score_before,
        "Accepted direct alignment score ({direct_score_after}) must strictly beat transitive ({trans_score_before})"
    );
    let prof_after = pvault_core::search::compute_projected_indel_profile(40, &seq_buf);
    assert_eq!(
        prof_after.total_internal_indels(),
        0,
        "Direct Local SW realignment must eliminate the spurious transitive internal deletion"
    );
    Ok(())
}

#[test]
fn test_realign_preserves_homologous_termini_and_replaces_negative_transitive_monotonically()
-> anyhow::Result<()> {
    use super::projection::{
        DirectPssmRealignSpec, RealignPostGuard, realign_projected_member_if_beneficial,
    };
    use pvault_core::search::QueryPssmProfile;
    use pvault_core::types::{DeltaOp, EmittedRowSpan, Residue, SequenceDelta, TopologyMode};
    use pvault_storage::backend::{LocalMmapStorage, VaultStorage};
    use pvault_storage::reader::{TransitiveQueryContext, VaultReader};
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use std::io::Cursor;

    let core_seq = b"ACDEFGHIKLMNPQRSTVWYACDEFGHIKL";
    let mut query_ascii = Vec::from(core_seq.as_slice());
    query_ascii.extend_from_slice(b"AAAAAAAAAA");
    let q_res: Vec<Residue> = query_ascii
        .iter()
        .map(|&b| Residue::from_ascii(b).expect("aa"))
        .collect();
    let pssm = QueryPssmProfile::from_query_blosum62_prior(&q_res);

    // 30-aa conserved core + 10-aa weakly divergent homologous C-terminus (-1.0 half-bit/col).
    let mut member_seq = Vec::from(core_seq.as_slice());
    member_seq.extend_from_slice(b"EEEEEEEEEE");
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF AC PF99998\nCENTROID/1-40 {}\nMEMBER1/1-40  {}\n//\n",
        std::str::from_utf8(&query_ascii)?,
        std::str::from_utf8(&member_seq)?,
    );
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("realign_margin_test.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    writer.finish(&path)?;

    let reader = VaultReader::open(LocalMmapStorage::open(&path)?)?;
    let cid = pvault_core::types::ClusterId::ZERO;
    let meta = reader.index_view().cluster_meta(cid).expect("meta");
    let profile = reader.unpack_centroid_profile(cid)?;
    let block_bytes = reader
        .storage()
        .fetch_extent(meta.delta_extent().expect("extent"))?;
    let q_to_c = SequenceDelta {
        start_pos: 0,
        ops: vec![DeltaOp::Match {
            len: core::num::NonZeroU16::new(40).expect("nz"),
        }],
    };
    let tctx = TransitiveQueryContext {
        cluster_id: cid,
        meta: &meta,
        profile: &profile,
        query: &q_res,
        q_to_c: &q_to_c,
        block_bytes: &block_bytes,
    };
    let spec = DirectPssmRealignSpec {
        reader: &reader,
        tctx: &tctx,
        pssm: &pssm,
        domain_span: None,
        seq_id: SeqId::new(meta.first_seq_id + 1).expect("member sid"),
        seq_len: 40,
        post_guard: RealignPostGuard::None,
    };
    let mut direct_scratch = Vec::new();

    // 1. Weakly divergent homologous C-terminus (-1.0 half-bit/col across 10 cols) must be preserved.
    let mut seq_buf = member_seq;
    seq_buf[0] = b'-';
    let mut row_span = EmittedRowSpan::full_length(40);
    assert!(
        !realign_projected_member_if_beneficial(
            &spec,
            &mut seq_buf,
            0,
            &mut row_span,
            &mut direct_scratch
        ),
        "Local SW trimming a -1.0 half-bit/col homologous terminus must be blocked by +2*dropped_cols"
    );

    // 2. Negative-scoring misaligned transitive projection must be monotonically replaced.
    let mut broken_trans = b"WWWWWWWWWW-WWWWWWWWWW-WWWWWWWWWW-EEEEEEEEE".to_vec();
    broken_trans.truncate(40);
    assert!(pssm.score_a3m_row_gotoh_unbiased_signed(&broken_trans) < 0);
    assert_eq!(pssm.score_a3m_row_gotoh_unbiased(&broken_trans), 0);
    let mut broken_span = EmittedRowSpan::full_length(40);
    assert!(
        realign_projected_member_if_beneficial(
            &spec,
            &mut broken_trans,
            0,
            &mut broken_span,
            &mut direct_scratch
        ),
        "Negative-scoring misaligned transitive projection must be monotonically replaced by positive Local SW"
    );
    assert!(pssm.score_a3m_row_gotoh_unbiased_signed(&broken_trans) > 0);
    Ok(())
}

#[test]
fn test_member_qsc_filter_policy_unpaired_vs_paired_defaults() {
    use super::projection::MemberQscFilterPolicy;
    use pvault_core::search::QscHalfBitsPerColX10;

    // `UNPAIRED_DEFAULT` pairs verbatim `--qsc 0.8` with `0.4` half-bits/col (0.20 nominal bits/col)
    // Gotoh insertion guard while `PAIRED_DEFAULT` stays `0.0`.
    assert!(MemberQscFilterPolicy::UNPAIRED_DEFAULT.passes(
        QscHalfBitsPerColX10::MMSEQS_QSC_DEFAULT,
        QscHalfBitsPerColX10::MMSEQS_GAPPED_FLOOR,
    ));
    assert!(!MemberQscFilterPolicy::UNPAIRED_DEFAULT.passes(
        QscHalfBitsPerColX10::MMSEQS_QSC_DEFAULT,
        QscHalfBitsPerColX10::from_half_bits_x10(3),
    ));
    assert!(!MemberQscFilterPolicy::UNPAIRED_DEFAULT.passes(
        QscHalfBitsPerColX10::from_half_bits_x10(7),
        QscHalfBitsPerColX10::MMSEQS_GAPPED_FLOOR,
    ));
    assert!(
        MemberQscFilterPolicy::PAIRED_DEFAULT
            .passes(QscHalfBitsPerColX10::MIN, QscHalfBitsPerColX10::ZERO)
    );
}

fn count_span_ge50_in_prefix(
    indices: &[usize],
    spans: &[ScoredProjectedRowSpan],
    bufs: &[Vec<u8>],
    s0: usize,
    e0: usize,
) -> usize {
    let min_obs = (e0 - s0).div_ceil(2);
    indices
        .iter()
        .filter(|&&idx| {
            spans[idx].seq(bufs)[s0..e0]
                .iter()
                .filter(|&&b| b != b'-')
                .count()
                >= min_obs
        })
        .count()
}

fn push_mutated_span_rows(
    query: &[u8],
    chunk: &mut crate::reader::A3mChunkSlab,
    spans: &mut Vec<ScoredProjectedRowSpan>,
    spec: (u32, usize, usize, usize, usize, Option<u16>, &str),
) {
    use pvault_core::types::ConstructSpan1;
    let (base_id, count, s0, e0, step, dom_group, prefix) = spec;
    let alphabet = b"ACDEFGHIKLMNPQRSTVWY";
    let span1 = ConstructSpan1::from_raw_1based(
        u16::try_from(s0 + 1).expect("s1"),
        u16::try_from(e0).expect("e1"),
    );
    for i in 0..count {
        let mut s = vec![b'-'; query.len()];
        s[s0..e0].copy_from_slice(&query[s0..e0]);
        let offset = if step >= 6 { i % step } else { 0 };
        for p in ((s0 + offset)..e0).step_by(step) {
            let h = (u64::from(base_id)
                .wrapping_add(i as u64 + 1)
                .wrapping_mul(0x517C_C1B7_2722_0A95))
                ^ ((p as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let c = alphabet[usize::try_from((h ^ (h >> 17)) % 20).unwrap_or(0)];
            s[p] = if step >= 6 && c == query[p] {
                alphabet[(p + i + 1) % 20]
            } else {
                c
            };
        }
        spans.push(build_test_scored_projected_row(
            query,
            chunk,
            base_id + u32::try_from(i).expect("u32"),
            &format!("{prefix}_{i}"),
            &s,
            span1,
            dom_group,
        ));
    }
}

#[test]
fn test_src_like_multidomain_front_load_balances_sh3_sh2_with_58pct_kinase() {
    use super::ClonePruneCeiling;
    use super::projection::{WithinClusterPruneStats, select_stratified_and_front_loaded_indices};
    use crate::reader::A3mChunkSlab;

    // SRC_2SRC geometry (L = 450): SH3 = [0..62], SH2 = [68..165], Kinase = [185..445] (58% >= 50%).
    // ZERO rows have qcov < 50%, yet SH3/SH2 have 150 <80%-ID + 450 80..88%-ID full-length orthologs
    // while Kinase has an additional 2,000 <80%-ID standalone rows.
    let q_len = 450usize;
    let alphabet = b"ACDEFGHIKLMNPQRSTVWY";
    let query: Vec<u8> = (0..q_len).map(|i| alphabet[(i * 7 + 3) % 20]).collect();
    let mut chunk = A3mChunkSlab::default();
    let mut spans = Vec::with_capacity(2_600);
    push_mutated_span_rows(
        &query,
        &mut chunk,
        &mut spans,
        (1, 150, 0, q_len, 3, Some(0), "FL_DIV"),
    );
    push_mutated_span_rows(
        &query,
        &mut chunk,
        &mut spans,
        (1_000, 450, 0, q_len, 7, Some(0), "FL_MOD"),
    );
    push_mutated_span_rows(
        &query,
        &mut chunk,
        &mut spans,
        (5_000, 2_000, 185, 445, 3, Some(0), "KIN"),
    );

    let bufs = [chunk.buf];
    let ordered = select_stratified_and_front_loaded_indices(
        q_len,
        &mut spans,
        &bufs,
        10_000,
        WithinClusterPruneStats::default(),
        ClonePruneCeiling::Disabled,
    );
    assert_eq!(
        ordered.len(),
        spans.len(),
        "Front-loader must be a lossless permutation"
    );
    let top512 = &ordered[..512];
    let sh3_top512 = count_span_ge50_in_prefix(top512, &spans, &bufs, 0, 62);
    let sh2_top512 = count_span_ge50_in_prefix(top512, &spans, &bufs, 68, 165);
    let fl_div_in_top512 = top512.iter().filter(|&&idx| idx < 150).count();
    assert!(
        sh3_top512 >= 450 && sh2_top512 >= 450,
        "SRC_2SRC-like 58%-cov Kinase flood must not starve SH3/SH2 in top512 (sh3={sh3_top512}, sh2={sh2_top512})"
    );
    assert_eq!(
        fl_div_in_top512, 150,
        "All 150 <80%-ID full-length diverse lineages must be preserved in top512 (got {fl_div_in_top512})"
    );
}

#[test]
fn test_braf_like_multidomain_front_load_balances_rbd_crd_and_blocks_tier2_clone_flood() {
    use super::ClonePruneCeiling;
    use super::projection::{WithinClusterPruneStats, select_stratified_and_front_loaded_indices};
    use crate::reader::A3mChunkSlab;
    use pvault_core::types::ConstructSpan1;

    // BRAF_766 geometry (L = 766): RBD [154..227], CRD [233..280], Kinase [456..717] (34% cov).
    // Include 300 <80%-ID full-length + 100 mutually >=96%-ID Tier2 clones + 300 distinct 80..88%-ID
    // full-length + 1,500 <80%-ID standalone Kinase.
    let q_len = 766usize;
    let alphabet = b"ACDEFGHIKLMNPQRSTVWY";
    let query: Vec<u8> = (0..q_len).map(|i| alphabet[(i * 11 + 5) % 20]).collect();
    let full_span = ConstructSpan1::from_raw_1based(1, 766).expect("full");
    let mut chunk = A3mChunkSlab::default();
    let mut spans = Vec::with_capacity(2_200);
    push_mutated_span_rows(
        &query,
        &mut chunk,
        &mut spans,
        (1, 300, 0, q_len, 3, Some(0), "FL_DIV"),
    );

    let mut clone_base = query.clone();
    for p in (0..q_len).step_by(6) {
        clone_base[p] = alphabet[(p + 3) % 20];
    }
    let clone_start = spans.len();
    for i in 0..100u32 {
        let mut s = clone_base.clone();
        let p = (i as usize) * 7 % q_len;
        let cand = alphabet[(p + 11 + (i as usize)) % 20];
        s[p] = if cand == clone_base[p] {
            alphabet[(p + 12 + (i as usize)) % 20]
        } else {
            cand
        };
        spans.push(build_test_scored_projected_row(
            &query,
            &mut chunk,
            500 + i,
            &format!("CLONE_T2_{i}"),
            &s,
            Some(full_span),
            Some(0),
        ));
    }
    let clone_end = spans.len();
    push_mutated_span_rows(
        &query,
        &mut chunk,
        &mut spans,
        (2_000, 300, 0, q_len, 6, Some(0), "FL_MOD"),
    );
    push_mutated_span_rows(
        &query,
        &mut chunk,
        &mut spans,
        (5_000, 1_500, 456, 717, 3, Some(1), "KIN"),
    );

    let bufs = [chunk.buf];
    let ordered = select_stratified_and_front_loaded_indices(
        q_len,
        &mut spans,
        &bufs,
        10_000,
        WithinClusterPruneStats::default(),
        ClonePruneCeiling::Disabled,
    );
    assert_eq!(ordered.len(), spans.len());
    let top512 = &ordered[..512];
    let rbd_top512 = count_span_ge50_in_prefix(top512, &spans, &bufs, 154, 227);
    let crd_top512 = count_span_ge50_in_prefix(top512, &spans, &bufs, 233, 280);
    let clones_in_top512 = top512
        .iter()
        .filter(|&&idx| idx >= clone_start && idx < clone_end)
        .count();
    assert!(
        rbd_top512 >= 470 && crd_top512 >= 470,
        "BRAF_766-like RBD/CRD must be balanced in top512 (rbd={rbd_top512}, crd={crd_top512})"
    );
    assert!(
        clones_in_top512 <= 5,
        "Unified accepted_rep_slots must prevent mutually >=96%-ID Tier2 clones from flooding top512 (got {clones_in_top512})"
    );
}

#[test]
fn test_single_domain_25aa_tail_avoids_ratchet_and_preserves_meff80_top512() {
    use super::ClonePruneCeiling;
    use super::projection::{WithinClusterPruneStats, select_stratified_and_front_loaded_indices};
    use crate::reader::A3mChunkSlab;
    use pvault_core::types::ConstructSpan1;

    // Single-domain 300-aa protein with a 25-aa N-terminal signal peptide [0..25] + 275-aa mature
    // core [25..300] (92% cov). Put 300 88%-ID full-length clones BEFORE 500 <80%-ID diverse
    // mature-core homologs: has_column_depth_imbalance (`min_imbalance_span = 30 > 25`) MUST stay
    // on the single-domain fast path so diverse <80%-ID core homologs fill top512 without ratcheting!
    let q_len = 300usize;
    let alphabet = b"ACDEFGHIKLMNPQRSTVWY";
    let query: Vec<u8> = (0..q_len).map(|i| alphabet[(i * 13 + 7) % 20]).collect();
    let full_span = ConstructSpan1::from_raw_1based(1, 300).expect("full");
    let core_span = ConstructSpan1::from_raw_1based(26, 300).expect("core");
    let mut chunk = A3mChunkSlab::default();
    let mut spans = Vec::with_capacity(801);

    // Query-like anchor row 0
    spans.push(build_test_scored_projected_row(
        &query,
        &mut chunk,
        1,
        "ANCHOR",
        &query,
        Some(full_span),
        Some(0),
    ));
    // 300 full-length 88%-ID near-clones of row 0 (each mutating 30/300 = 10% positions -> 90% ID -> Tier 3)
    for i in 0..300u32 {
        let mut s = query.clone();
        for k in 0..30usize {
            let p = (k * 10 + (i as usize)) % q_len;
            s[p] = alphabet[(p + (i as usize) + 1) % 20];
        }
        spans.push(build_test_scored_projected_row(
            &query,
            &mut chunk,
            10 + i,
            &format!("TAIL_CLONE_{i}"),
            &s,
            Some(full_span),
            Some(0),
        ));
    }
    // 500 <80%-ID diverse mature-core homologs covering [25..300] (275/300 = 91% cov)
    for i in 0..500u32 {
        let mut s = vec![b'-'; q_len];
        s[25..300].copy_from_slice(&query[25..300]);
        for p in (25..300).step_by(3) {
            let h = (u64::from(i + 1_000).wrapping_mul(0x517C_C1B7_2722_0A95))
                ^ ((p as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            s[p] = alphabet[usize::try_from((h ^ (h >> 17)) % 20).unwrap_or(0)];
        }
        spans.push(build_test_scored_projected_row(
            &query,
            &mut chunk,
            1_000 + i,
            &format!("CORE_DIV_{i}"),
            &s,
            Some(core_span),
            Some(0),
        ));
    }

    let bufs = [chunk.buf];
    let ordered = select_stratified_and_front_loaded_indices(
        q_len,
        &mut spans,
        &bufs,
        10_000,
        WithinClusterPruneStats::default(),
        ClonePruneCeiling::Disabled,
    );
    let diverse_core_in_top512 = ordered[..512].iter().filter(|&&idx| idx >= 301).count();
    assert!(
        diverse_core_in_top512 >= 490,
        "25-aa signal-peptide tail must NOT trigger multi-domain ratchet or displace <80%-ID diverse core homologs (got {diverse_core_in_top512}/512)"
    );
}

#[test]
fn test_multidomain_front_load_terminates_cleanly_with_tier3_only_residual_deficit() {
    use super::ClonePruneCeiling;
    use super::projection::{WithinClusterPruneStats, select_stratified_and_front_loaded_indices};
    use crate::reader::A3mChunkSlab;
    use pvault_core::types::ConstructSpan1;

    // Adversarial termination case: 400-aa two-domain query where Domain A [0..120] has ONLY
    // 10 diverse rows + 200 >=95%-ID Tier3 clones (unable to satisfy Pass A or Pass B once depth=10)
    // while Domain B [150..400] has 200 diverse rows. Must terminate cleanly in <= 64 levels
    // and return an exact permutation of all rows!
    let q_len = 400usize;
    let alphabet = b"ACDEFGHIKLMNPQRSTVWY";
    let query: Vec<u8> = (0..q_len).map(|i| alphabet[(i * 7 + 1) % 20]).collect();
    let span_a = ConstructSpan1::from_raw_1based(1, 120).expect("domA");
    let span_b = ConstructSpan1::from_raw_1based(151, 400).expect("domB");
    let mut chunk = A3mChunkSlab::default();
    let mut spans = Vec::with_capacity(410);

    for i in 0..10u32 {
        let mut s = vec![b'-'; q_len];
        s[0..120].copy_from_slice(&query[0..120]);
        for p in (0..120).step_by(3) {
            let h = (u64::from(i + 1).wrapping_mul(0x517C_C1B7_2722_0A95))
                ^ ((p as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            s[p] = alphabet[usize::try_from((h ^ (h >> 17)) % 20).unwrap_or(0)];
        }
        spans.push(build_test_scored_projected_row(
            &query,
            &mut chunk,
            1 + i,
            &format!("DOMA_DIV_{i}"),
            &s,
            Some(span_a),
            Some(1),
        ));
    }
    let clone_ref = spans[0].seq(core::slice::from_ref(&chunk.buf)).to_vec();
    for i in 0..200u32 {
        let mut s = clone_ref.clone();
        let p = (i as usize) % 120;
        let c1 = alphabet[(p + (i as usize) + 3) % 20];
        s[p] = if c1 == clone_ref[p] {
            alphabet[(p + (i as usize) + 4) % 20]
        } else {
            c1
        };
        if i >= 120 {
            let p2 = (p + 17) % 120;
            let c2 = alphabet[(p2 + (i as usize) + 7) % 20];
            s[p2] = if c2 == clone_ref[p2] {
                alphabet[(p2 + (i as usize) + 8) % 20]
            } else {
                c2
            };
        }
        spans.push(build_test_scored_projected_row(
            &query,
            &mut chunk,
            100 + i,
            &format!("DOMA_T3_{i}"),
            &s,
            Some(span_a),
            Some(1),
        ));
    }
    for i in 0..200u32 {
        let mut s = vec![b'-'; q_len];
        s[150..400].copy_from_slice(&query[150..400]);
        for p in (150..400).step_by(3) {
            let h = (u64::from(i + 1_000).wrapping_mul(0x94D0_49BB_1331_11EB))
                ^ ((p as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
            s[p] = alphabet[usize::try_from((h ^ (h >> 19)) % 20).unwrap_or(0)];
        }
        spans.push(build_test_scored_projected_row(
            &query,
            &mut chunk,
            1_000 + i,
            &format!("DOMB_DIV_{i}"),
            &s,
            Some(span_b),
            Some(0),
        ));
    }

    let bufs = [chunk.buf];
    let ordered = select_stratified_and_front_loaded_indices(
        q_len,
        &mut spans,
        &bufs,
        10_000,
        WithinClusterPruneStats::default(),
        ClonePruneCeiling::Disabled,
    );
    assert_eq!(ordered.len(), spans.len());
    let mut sorted = ordered.clone();
    sorted.sort_unstable();
    sorted.dedup();
    assert_eq!(
        sorted.len(),
        spans.len(),
        "Output must be an exact bijection"
    );
}

#[test]
fn test_5band_diff_recovers_braf_kinase_after_post_prune_and_cross_band() {
    use super::ClonePruneCeiling;
    use super::projection::{WithinClusterPruneStats, select_stratified_and_front_loaded_indices};
    use crate::reader::A3mChunkSlab;
    use pvault_core::search::QscHalfBitsPerColX10;
    use pvault_core::types::ConstructSpan1;

    let q_len = 766usize;
    let alphabet = b"ACDEFGHIKLMNPQRSTVWY";
    let query: Vec<u8> = (0..q_len).map(|i| alphabet[(i * 7 + 3) % 20]).collect();
    let full_span = ConstructSpan1::from_raw_1based(1, 766).expect("full");
    let kin_span = ConstructSpan1::from_raw_1based(457, 717).expect("kin");

    let mut chunk = A3mChunkSlab::default();
    let mut spans = Vec::with_capacity(3_900);
    for i in 0..3_200u32 {
        let mut s = query.clone();
        for p in (0..q_len).step_by(8) {
            let h = (u64::from(i).wrapping_mul(0x517C_C1B7_2722_0A95))
                ^ ((p as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            s[p] = alphabet[usize::try_from((h ^ (h >> 17)) % 20).unwrap_or(0)];
        }
        spans.push(build_test_scored_projected_row(
            &query,
            &mut chunk,
            1 + i,
            &format!("FL_B4_{i}"),
            &s,
            Some(full_span),
            Some(0),
        ));
    }
    for i in 0..600u32 {
        let mut s = vec![b'-'; q_len];
        s[456..717].copy_from_slice(&query[456..717]);
        for (off, slot) in s[456..717].iter_mut().enumerate() {
            if off % 3 != 0 {
                let h = (u64::from(i + 1).wrapping_mul(0x94D0_49BB_1331_11EB))
                    ^ ((off as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
                *slot = alphabet[usize::try_from((h ^ (h >> 17)) % 20).unwrap_or(0)];
            }
        }
        let mut row = build_test_scored_projected_row(
            &query,
            &mut chunk,
            10_000 + i,
            &format!("KIN_B1_{i}"),
            &s,
            Some(kin_span),
            Some(1),
        );
        row.qid = 34;
        row.qsc_mmseqs = QscHalfBitsPerColX10::from_half_bits_x10(20);
        row.qsc_gapped = QscHalfBitsPerColX10::from_half_bits_x10(20);
        spans.push(row);
    }
    for i in 0..100u32 {
        let mut s = vec![b'-'; q_len];
        s[456..717].copy_from_slice(&query[456..717]);
        for p in (456..717).step_by(9) {
            let h = (u64::from(i + 77).wrapping_mul(0x2545_F491_4F6C_DD1D))
                ^ ((p as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            s[p] = alphabet[usize::try_from((h ^ (h >> 17)) % 20).unwrap_or(0)];
        }
        spans.push(build_test_scored_projected_row(
            &query,
            &mut chunk,
            20_000 + i,
            &format!("KIN_B4_{i}"),
            &s,
            Some(kin_span),
            Some(2),
        ));
    }

    let bufs = [chunk.buf];
    let kept = select_stratified_and_front_loaded_indices(
        q_len,
        &mut spans,
        &bufs,
        32_768,
        WithinClusterPruneStats::default(),
        ClonePruneCeiling::Default90Within95Bucket,
    );
    let kept_b1_kin = kept
        .iter()
        .filter(|&&idx| spans[idx].domain_group == Some(1))
        .count();
    let kept_b4_kin = kept
        .iter()
        .filter(|&&idx| spans[idx].domain_group == Some(2))
        .count();
    assert!(
        kept_b1_kin >= 500,
        "Band 1 standalone Kinase must survive when Band 4 full-length depth >= 3,000, got {kept_b1_kin}"
    );
    assert_eq!(
        kept_b4_kin, 0,
        "Band 4 short fragments must be suppressed when Band 4 full-length depth >= 3,000, got {kept_b4_kin}"
    );
}

#[test]
fn test_bomb1_repcap_512_prunes_clones_past_256() {
    use super::ClonePruneCeiling;
    use super::projection::filter_and_stratify_projected_rows_with_ceiling;

    let q_len = 120usize;
    let alphabet = b"ACDEFGHIKLMNPQRSTVWY";
    let query: Vec<u8> = (0..q_len).map(|i| alphabet[(i * 7 + 1) % 20]).collect();
    let mut rows = Vec::with_capacity(1_100);
    // 400 mutually diverse lineages (< 85% pairwise ID) + 30 clones (> 98% ID) of lineage #350
    // (strictly past the retired 256 rep cap!). All >= 1,000 rows trigger within-cluster 90% prune.
    let mut lineage_350 = Vec::new();
    for i in 0..400u32 {
        let mut s = query.clone();
        for p in (0..q_len).step_by(3) {
            let h = (u64::from(i).wrapping_mul(0x517C_C1B7_2722_0A95))
                ^ ((p as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            s[p] = alphabet[usize::try_from((h ^ (h >> 17)) % 20).unwrap_or(0)];
        }
        if i == 350 {
            lineage_350.clone_from(&s);
        }
        rows.push(ExportedA3mRow {
            seq_id: SeqId::new(1 + i),
            header: format!(">LIN_{i}"),
            a3m_ascii: s,
        });
    }
    for k in 0..30u32 {
        let mut s = lineage_350.clone();
        let pos = (k as usize) % q_len;
        s[pos] = alphabet[(pos + 3) % 20];
        rows.push(ExportedA3mRow {
            seq_id: SeqId::new(1_000 + k),
            header: format!(">CLONE350_{k}"),
            a3m_ascii: s,
        });
    }
    let kept = filter_and_stratify_projected_rows_with_ceiling(
        &query,
        &rows,
        2_000,
        ClonePruneCeiling::Default90Within95Bucket,
    );
    let leaked_clones = kept
        .iter()
        .filter(|r| r.header.starts_with(">CLONE350_"))
        .count();
    assert_eq!(
        leaked_clones, 0,
        "MAX_BUCKET_PRUNE_REPS=512 must prune 99%-ID clones attached to lineage #350 past old cap 256"
    );
}

#[test]
fn test_bomb2_five_band_waterfill_protects_divergent_domains_at_colabfold_and_mcp_caps() {
    use super::ColabFoldFilterMode;
    use super::projection::compute_column_balanced_quotas_with_id_for_test;
    use pvault_core::types::ConstructSpan1;

    let full766 = ConstructSpan1::from_raw_1based(1, 766).expect("full");
    let kin = ConstructSpan1::from_raw_1based(457, 717).expect("kin");
    let barcode = ConstructSpan1::from_raw_1based(480, 560).expect("barcode");

    // 1) ColabFold scale (decode_budget = 65,536, diff_cap_band = 6,000):
    //    80,000 Band-4 full-length clones MUST NOT starve Band-1 standalone Kinase, while Band-4
    //    barcodes still receive 0 decode quota.
    let q_cf = compute_column_balanced_quotas_with_id_for_test(
        766,
        &[
            (100, 90, Some(full766), 80_000),
            (34, 30, Some(kin), 10_000),
            (11, 90, Some(barcode), 500),
        ],
        65_536,
        ColabFoldFilterMode::Filtered,
    );
    assert_eq!(
        q_cf[1], 6_000,
        "ColabFold Pass-2 must give Band-1 Kinase 6,000 quota"
    );
    assert_eq!(
        q_cf[2], 0,
        "ColabFold Pass-2 must give Band-4 barcode 0 quota"
    );
    assert_eq!(
        q_cf[0],
        65_536 - 6_000,
        "Pass-3a must return remaining surplus to full-length"
    );

    // 2) MCP scale (decode_budget = 2,048, diff_cap_band = 409):
    //    Band-3 + Band-4 full-length clones MUST NOT exhaust decode_budget in Pass 1 and starve
    //    Band-1 standalone Kinase on MCP!
    let q_mcp = compute_column_balanced_quotas_with_id_for_test(
        766,
        &[
            (100, 90, Some(full766), 5_000),
            (100, 75, Some(full766), 5_000),
            (34, 30, Some(kin), 500),
            (11, 90, Some(barcode), 500),
        ],
        2_048,
        ColabFoldFilterMode::Filtered,
    );
    assert!(
        (409..=426).contains(&q_mcp[2]),
        "MCP Pass-2 must give Band-1 Kinase per-band cap (~409, <= 1 step overshoot), got {}",
        q_mcp[2]
    );
    assert_eq!(
        q_mcp[3], 0,
        "MCP Pass-2 must still give Band-4 barcode 0 quota"
    );
    assert_eq!(q_mcp[0] + q_mcp[1] + q_mcp[2], 2_048);
}

#[test]
fn test_bomb4_sparse_barcodes_never_trigger_qsc() {
    use super::ClonePruneCeiling;
    use super::projection::{WithinClusterPruneStats, select_stratified_and_front_loaded_indices};
    use crate::reader::A3mChunkSlab;
    use pvault_core::search::QscHalfBitsPerColX10;
    use pvault_core::types::ConstructSpan1;

    let q_len = 500usize;
    let alphabet = b"ACDEFGHIKLMNPQRSTVWY";
    let mut query: Vec<u8> = (0..q_len).map(|i| alphabet[(i * 7 + 3) % 20]).collect();
    query[0..300].fill(b'D');
    let full_span = ConstructSpan1::from_raw_1based(1, 500).expect("full");
    let bc_span = ConstructSpan1::from_raw_1based(320, 381).expect("bc 62aa = 12%");

    let mut chunk = A3mChunkSlab::default();
    let mut spans = Vec::new();
    for i in 0..30u32 {
        let mut s = query.clone();
        s[(i as usize) % 200] = b'E';
        let mut r = build_test_scored_projected_row(
            &query,
            &mut chunk,
            1 + i,
            &format!("SP_FL_{i}"),
            &s,
            Some(full_span),
            Some(0),
        );
        if i < 5 {
            r.qsc_mmseqs = QscHalfBitsPerColX10::from_half_bits_x10(-5);
            r.qsc_gapped = QscHalfBitsPerColX10::from_half_bits_x10(-5);
        }
        spans.push(r);
    }
    for i in 0..150u32 {
        let mut s = vec![b'-'; q_len];
        s[319..381].copy_from_slice(&query[319..381]);
        s[319 + ((i as usize) % 62)] = alphabet[(i as usize) % 20];
        spans.push(build_test_scored_projected_row(
            &query,
            &mut chunk,
            1_000 + i,
            &format!("SP_BC_{i}"),
            &s,
            Some(bc_span),
            Some(1),
        ));
    }
    let bufs = [chunk.buf];
    let kept = select_stratified_and_front_loaded_indices(
        q_len,
        &mut spans,
        &bufs,
        1_000,
        WithinClusterPruneStats::default(),
        ClonePruneCeiling::Disabled,
    );
    assert_eq!(
        kept.len(),
        30,
        "Rejected barcodes must not trigger --filter-min-enable 100 on 30 sparse full-length rows"
    );
}

#[test]
fn test_bomb4_joint_qsc_transition_prevents_phantom_shadow() {
    use super::ClonePruneCeiling;
    use super::projection::{
        MemberQscFilterPolicy, WithinClusterPruneStats, select_stratified_and_front_loaded_indices,
    };
    use crate::reader::A3mChunkSlab;
    use pvault_core::types::ConstructSpan1;

    let q_len = 500usize;
    let alphabet = b"ACDEFGHIKLMNPQRSTVWY";
    let mut query: Vec<u8> = (0..q_len).map(|i| alphabet[(i * 7 + 3) % 20]).collect();
    query[0..300].fill(b'D');
    let full_span = ConstructSpan1::from_raw_1based(1, 500).expect("full");
    let span_a = ConstructSpan1::from_raw_1based(1, 300).expect("domA");
    let dom_b_span = ConstructSpan1::from_raw_1based(301, 500).expect("domB");

    let mut chunk = A3mChunkSlab::default();
    let mut spans = Vec::new();
    for i in 0..40u32 {
        let mut s = vec![b'-'; q_len];
        s[0..300].copy_from_slice(&query[0..300]);
        s[(i as usize) % 280] = b'E';
        spans.push(build_test_scored_projected_row(
            &query,
            &mut chunk,
            1 + i,
            &format!("GOOD_FL_{i}"),
            &s,
            Some(span_a),
            Some(0),
        ));
    }
    for i in 0..10u32 {
        let mut s = vec![b'W'; q_len];
        s[300..500].copy_from_slice(&query[300..500]);
        s[i as usize] = b'C';
        spans.push(build_test_scored_projected_row(
            &query,
            &mut chunk,
            500 + i,
            &format!("DECOY_FL_{i}"),
            &s,
            Some(full_span),
            Some(0),
        ));
    }
    for i in 0..80u32 {
        let mut s = vec![b'-'; q_len];
        s[300..500].copy_from_slice(&query[300..500]);
        s[300 + ((i as usize) % 190)] = alphabet[(i as usize + 4) % 20];
        spans.push(build_test_scored_projected_row(
            &query,
            &mut chunk,
            2_000 + i,
            &format!("GOOD_DOMB_{i}"),
            &s,
            Some(dom_b_span),
            Some(1),
        ));
    }
    let bufs = [chunk.buf];
    let kept = select_stratified_and_front_loaded_indices(
        q_len,
        &mut spans,
        &bufs,
        1_000,
        WithinClusterPruneStats::default(),
        ClonePruneCeiling::Disabled,
    );
    let kept_good_dom_b = kept
        .iter()
        .filter(|&&idx| spans[idx].domain_group == Some(1))
        .count();
    let kept_decoys = kept
        .iter()
        .filter(|&&idx| {
            !MemberQscFilterPolicy::UNPAIRED_DEFAULT
                .passes(spans[idx].qsc_mmseqs, spans[idx].qsc_gapped)
        })
        .count();
    assert_eq!(
        kept_good_dom_b, 80,
        "qsc-failing full-length decoys must NOT phantom-shadow valid Domain B rows during <100->=100 transition"
    );
    assert_eq!(
        kept_decoys, 0,
        "Joint qsc gate must reject all 10 negative-qsc full-length decoys"
    );
}

#[test]
fn test_bomb5_banded_subsumption_resists_cross_band_starvation() {
    use super::ClonePruneCeiling;
    use super::projection::{WithinClusterPruneStats, select_stratified_and_front_loaded_indices};
    use crate::reader::A3mChunkSlab;
    use pvault_core::search::QscHalfBitsPerColX10;
    use pvault_core::types::ConstructSpan1;

    let q_len = 480usize;
    let alphabet = b"ACDEFGHIKLMNPQRSTVWY";
    let query: Vec<u8> = (0..q_len).map(|i| alphabet[(i * 11 + 5) % 20]).collect();
    let full_span = ConstructSpan1::from_raw_1based(1, 480).expect("full");
    let bc_span = ConstructSpan1::from_raw_1based(150, 211).expect("bc");
    let mut chunk = A3mChunkSlab::default();
    let mut spans = Vec::with_capacity(1_245);
    for i in 0..1_200u32 {
        let mut s = query.clone();
        for (p, slot) in s.iter_mut().enumerate() {
            if p % 3 != 0 {
                let h = (u64::from(i + 1).wrapping_mul(0x517C_C1B7_2722_0A95))
                    ^ ((p as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                *slot = alphabet[usize::try_from((h ^ (h >> 17)) % 20).unwrap_or(0)];
            }
        }
        let mut r = build_test_scored_projected_row(
            &query,
            &mut chunk,
            1 + i,
            &format!("BACT_{i}"),
            &s,
            Some(full_span),
            Some(0),
        );
        r.qid = 32;
        r.qsc_mmseqs = QscHalfBitsPerColX10::from_half_bits_x10(20);
        r.qsc_gapped = QscHalfBitsPerColX10::from_half_bits_x10(20);
        spans.push(r);
    }
    for i in 0..15u32 {
        let mut s = query.clone();
        s[475..480].fill(b'-');
        s[(i as usize) * 5] = alphabet[(i as usize + 2) % 20];
        spans.push(build_test_scored_projected_row(
            &query,
            &mut chunk,
            5_000 + i,
            &format!("PLANT_{i}"),
            &s,
            Some(full_span),
            Some(0),
        ));
    }
    for i in 0..30u32 {
        let mut s = vec![b'-'; q_len];
        s[149..211].copy_from_slice(&query[149..211]);
        s[149 + ((i as usize) % 60)] = alphabet[(i as usize + 7) % 20];
        spans.push(build_test_scored_projected_row(
            &query,
            &mut chunk,
            9_000 + i,
            &format!("PLANT_BC_{i}"),
            &s,
            Some(bc_span),
            Some(1),
        ));
    }
    let bufs = [chunk.buf];
    let kept = select_stratified_and_front_loaded_indices(
        q_len,
        &mut spans,
        &bufs,
        10_000,
        WithinClusterPruneStats::default(),
        ClonePruneCeiling::Disabled,
    );
    assert_eq!(
        kept.iter()
            .filter(|&&idx| spans[idx].domain_group == Some(1))
            .count(),
        0,
        "1,200 Band-1 bacterial homologs must NOT starve Band-4 plant subsumption reps"
    );
}

#[test]
fn test_bomb5_banded_subsumption_handles_heterogeneous_cross_band_domains() {
    use super::ClonePruneCeiling;
    use super::projection::{WithinClusterPruneStats, select_stratified_and_front_loaded_indices};
    use crate::reader::A3mChunkSlab;
    use pvault_core::types::ConstructSpan1;

    let q_len = 500usize;
    let alphabet = b"ACDEFGHIKLMNPQRSTVWY";
    let query: Vec<u8> = (0..q_len).map(|i| alphabet[(i * 7 + 3) % 20]).collect();
    let full = ConstructSpan1::from_raw_1based(1, 500).expect("full");
    let domb = ConstructSpan1::from_raw_1based(401, 500).expect("domb");
    let mut chunk = A3mChunkSlab::default();
    let mut spans = Vec::new();
    for i in 0..20u32 {
        let mut s = query.clone();
        for (p, slot) in s.iter_mut().enumerate().take(400) {
            if p % 7 != 0 {
                *slot = alphabet[(p + (i as usize) + 5) % 20];
            }
        }
        let mut r = build_test_scored_projected_row(
            &query,
            &mut chunk,
            1 + i,
            &format!("HET_FL_{i}"),
            &s,
            Some(full),
            Some(0),
        );
        r.qid = 31;
        spans.push(r);
    }
    for i in 0..15u32 {
        let mut s = vec![b'-'; q_len];
        s[400..500].copy_from_slice(&query[400..500]);
        s[400 + ((i as usize) % 90)] = alphabet[(i as usize + 1) % 20];
        spans.push(build_test_scored_projected_row(
            &query,
            &mut chunk,
            500 + i,
            &format!("HET_FRAG_{i}"),
            &s,
            Some(domb),
            Some(1),
        ));
    }
    let bufs = [chunk.buf];
    let kept = select_stratified_and_front_loaded_indices(
        q_len,
        &mut spans,
        &bufs,
        1_000,
        WithinClusterPruneStats::default(),
        ClonePruneCeiling::Disabled,
    );
    assert_eq!(
        kept.iter()
            .filter(|&&idx| spans[idx].domain_group == Some(1))
            .count(),
        0,
        "Outward cross-band probing must shadow-prune Band-4 fragments identical to Band-1 full-length homologs"
    );
}

#[test]
fn test_bomb3_select_column_balanced_by_span_fastpath_and_small_cap_balance() {
    use crate::reader::search::select_column_balanced_by_span;
    use pvault_core::types::ConstructSpan1;

    // 1) Single-domain O(N + L) fast path: exact rank order preserved for max_items = 50.
    let full = ConstructSpan1::from_raw_1based(1, 500).expect("full");
    let mut single: Vec<(usize, ConstructSpan1)> = (0..300).map(|i| (i, full)).collect();
    select_column_balanced_by_span(500, &mut single, 50, 0, |it| it.1);
    let ids: Vec<usize> = single.into_iter().map(|it| it.0).collect();
    assert_eq!(ids, (0..50).collect::<Vec<_>>());

    // 2) Multi-domain cluster-unit water-fill across caps 4, 50, and 2,000: minor Domain B survives.
    let dom_a = ConstructSpan1::from_raw_1based(1, 250).expect("domA");
    let dom_b = ConstructSpan1::from_raw_1based(251, 500).expect("domB");
    for (n_a, n_b, cap, min_b) in [
        (10usize, 2usize, 4usize, 2usize),
        (150, 15, 50, 15),
        (2_500, 300, 2_000, 300),
    ] {
        let mut items: Vec<(bool, ConstructSpan1)> = Vec::with_capacity(n_a + n_b);
        items.extend((0..n_a).map(|_| (false, dom_a)));
        items.extend((0..n_b).map(|_| (true, dom_b)));
        select_column_balanced_by_span(500, &mut items, cap, 0, |it| it.1);
        assert_eq!(items.len(), cap);
        let kept_b = items.iter().filter(|it| it.0).count();
        assert!(
            kept_b >= min_b,
            "cap={cap}: expected >= {min_b} minor Domain B clusters under weight=1 water-fill, got {kept_b}"
        );
    }
}
