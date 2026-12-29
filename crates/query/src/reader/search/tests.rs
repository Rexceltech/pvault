use super::prefilter::{
    coalesce_and_cap_stage0_votes, push_or_merge_pass2_syncmer_spec, select_frontier_seed_indices,
};
use super::{PackedClusterVote, Stage0ClusterCandidate, select_strided_indices};
use pvault_core::search::SyncmerBucketId;
use pvault_storage::syncmer_index::{SYNCMER_SHORTLIST_GATE, SyncmerBatchQuerySpec};

#[test]
fn test_push_or_merge_pass2_syncmer_spec_deduplicates_identical_buckets_and_bounds() {
    let b0 = [
        SyncmerBucketId::new(10).expect("valid"),
        SyncmerBucketId::new(25).expect("valid"),
    ];
    let b0_dup = [
        SyncmerBucketId::new(10).expect("valid"),
        SyncmerBucketId::new(25).expect("valid"),
    ];
    let b1 = [SyncmerBucketId::new(99).expect("valid")];

    let mut specs = Vec::new();
    let mut weights = Vec::new();

    // Empty buckets are ignored
    push_or_merge_pass2_syncmer_spec(
        &mut specs,
        &mut weights,
        SyncmerBatchQuerySpec {
            buckets: &[],
            query_len: 100,
            centroid_len_bounds: None,
            excluded_clusters: None,
            shortlist_gate: SYNCMER_SHORTLIST_GATE,
        },
        3,
    );
    assert!(specs.is_empty());

    push_or_merge_pass2_syncmer_spec(
        &mut specs,
        &mut weights,
        SyncmerBatchQuerySpec {
            buckets: &b0,
            query_len: 100,
            centroid_len_bounds: None,
            excluded_clusters: None,
            shortlist_gate: SYNCMER_SHORTLIST_GATE,
        },
        3,
    );
    // Identical buckets and query_len bounds -> merges weight (3 + 2 = 5)
    push_or_merge_pass2_syncmer_spec(
        &mut specs,
        &mut weights,
        SyncmerBatchQuerySpec {
            buckets: &b0_dup,
            query_len: 100,
            centroid_len_bounds: None,
            excluded_clusters: None,
            shortlist_gate: SYNCMER_SHORTLIST_GATE,
        },
        2,
    );
    assert_eq!(specs.len(), 1);
    assert_eq!(weights, vec![5]);

    // Different query_len bounds -> kept separate
    push_or_merge_pass2_syncmer_spec(
        &mut specs,
        &mut weights,
        SyncmerBatchQuerySpec {
            buckets: &b0_dup,
            query_len: 300,
            centroid_len_bounds: None,
            excluded_clusters: None,
            shortlist_gate: SYNCMER_SHORTLIST_GATE,
        },
        2,
    );
    // Different buckets -> kept separate
    push_or_merge_pass2_syncmer_spec(
        &mut specs,
        &mut weights,
        SyncmerBatchQuerySpec {
            buckets: &b1,
            query_len: 100,
            centroid_len_bounds: None,
            excluded_clusters: None,
            shortlist_gate: SYNCMER_SHORTLIST_GATE,
        },
        1,
    );
    assert_eq!(specs.len(), 3);
    assert_eq!(weights, vec![5, 2, 1]);
}

#[test]
fn test_select_strided_indices_bounds_and_monotonicity() {
    assert!(select_strided_indices(0, 8).is_empty());
    assert!(select_strided_indices(10, 0).is_empty());
    assert_eq!(select_strided_indices(10, 1), vec![0]);
    assert_eq!(select_strided_indices(4, 8), vec![0, 1, 2, 3]);
    let strided = select_strided_indices(64, 16);
    assert_eq!(strided.len(), 16);
    assert_eq!(strided[0], 0);
    assert_eq!(strided[15], 63);
    for w in strided.windows(2) {
        assert!(w[0] < w[1]);
    }
}

#[test]
fn test_select_frontier_seed_indices_prioritizes_new_pass2_frontier() {
    let pass2_seeds = select_frontier_seed_indices(100, 0);
    assert_eq!(pass2_seeds.len(), 64);
    assert_eq!(pass2_seeds[0], 0);

    let pass3_seeds = select_frontier_seed_indices(120, 40);
    assert_eq!(pass3_seeds.len(), 64);
    // First 48 indices must come from the newly added Pass 2 frontier `[40..120)`
    assert!(
        pass3_seeds[..48]
            .iter()
            .all(|&idx| (40..120).contains(&idx))
    );
    // Remaining 16 indices come from Pass 1 core `[0..40)`
    assert!(pass3_seeds[48..].iter().all(|&idx| idx < 40));
}

#[test]
fn test_coalesce_and_cap_stage0_votes_merges_runs_deterministically() {
    let raw = vec![
        PackedClusterVote::pack(42, 1),
        PackedClusterVote::pack(7, 1),
        PackedClusterVote::pack(42, 2),
        PackedClusterVote::pack(19, 1),
        PackedClusterVote::pack(7, 1),
        PackedClusterVote::pack(100, 1),
    ];
    assert_eq!(raw[0].cluster_id(), 42);
    assert_eq!(raw[0].votes(), 1);
    let coalesced = coalesce_and_cap_stage0_votes(raw);
    assert_eq!(
        coalesced,
        vec![
            Stage0ClusterCandidate {
                cluster_id: 7,
                votes: 2,
            },
            Stage0ClusterCandidate {
                cluster_id: 19,
                votes: 1,
            },
            Stage0ClusterCandidate {
                cluster_id: 42,
                votes: 3,
            },
            Stage0ClusterCandidate {
                cluster_id: 100,
                votes: 1,
            },
        ]
    );
}

#[test]
fn test_tandem_repeat_homolog_search_emits_disjoint_repeat_spans() -> anyhow::Result<()> {
    use super::{HomologSearchParams, VaultSearchExt};
    use pvault_core::delta::decode_sequence;
    use pvault_core::types::{ClusterId, Residue, TopologyMode};
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use std::io::Cursor;

    let repeat_unit = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRS";
    assert_eq!(repeat_unit.len(), 56);
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID WD40_Repeat\n#=GF AC PF00400.1\nREP1_HUMAN/1-56 {repeat_unit}\nREP2_MOUSE/1-56 {repeat_unit}\n//\n"
    );
    let tmp = tempfile::tempdir()?;
    let vault_path = tmp.path().join("tandem_repeat.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    writer.finish(&vault_path)?;

    let reader = VaultReader::open(LocalMmapStorage::open(&vault_path)?)?;
    let linker = "GGGGSGGGGSGG";
    let query_ascii = format!("{repeat_unit}{linker}{repeat_unit}{linker}{repeat_unit}");
    let query: Vec<Residue> = query_ascii
        .bytes()
        .map(|b| Residue::from_ascii(b).expect("valid"))
        .collect();
    let expected_rep: Vec<Residue> = repeat_unit
        .bytes()
        .map(|b| Residue::from_ascii(b).expect("valid"))
        .collect();

    let hits = reader.search_homologous_clusters_with_params(
        &query,
        &HomologSearchParams {
            min_pct_id: 30,
            ..Default::default()
        },
    );
    assert_eq!(
        hits.len(),
        3,
        "3-repeat query must emit 3 disjoint hits against the repeat cluster: {hits:?}"
    );
    for hit in &hits {
        assert_eq!(hit.cluster_id, ClusterId::new(0).expect("cid"));
        assert_eq!(
            decode_sequence(&query, &hit.query_to_centroid)?,
            expected_rep,
            "Rebased query_to_centroid must decode exact repeat centroid from full query"
        );
    }
    let mut spans: Vec<(u16, u16)> = hits
        .iter()
        .map(|h| (h.query_span.start_1based(), h.query_span.end_1based()))
        .collect();
    spans.sort_unstable();
    assert_eq!(spans, vec![(1, 56), (69, 124), (137, 192)]);
    Ok(())
}

#[test]
fn test_two_domain_fusion_homolog_search_recalls_short_secondary_domain() -> anyhow::Result<()> {
    use super::{HomologSearchParams, VaultSearchExt, spans1_overlap};
    use pvault_core::delta::decode_sequence;
    use pvault_core::types::{ClusterId, Residue, TopologyMode};
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use std::io::Cursor;

    // 200-aa Domain A + 60-aa Domain B (60 < 272 / 3 = 90 default min_centroid_len)
    let dom_a = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWDWERVMGDGERQFSTLKSTVEAIWAGIKATEAAVSEEFGLAPFLPDQIHFVHSQELLSRYPDLDAKGRERAIAKDLGAVFLVG";
    let dom_b = "HPHWFRKCLVNDYTWQSMPCVGHKLMNPQRTWYCFGHIKLMNPQRSTVWYHPHWFRKCLV";
    assert_eq!(dom_a.len(), 200);
    assert_eq!(dom_b.len(), 60);
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID DomA_Fam\n#=GF AC PF10001.1\nDOMA_HUMAN/1-200 {dom_a}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID DomB_Fam\n#=GF AC PF10002.1\nDOMB_HUMAN/1-60 {dom_b}\n//\n"
    );
    let tmp = tempfile::tempdir()?;
    let vault_path = tmp.path().join("two_domain_fusion.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    writer.finish(&vault_path)?;

    let reader = VaultReader::open(LocalMmapStorage::open(&vault_path)?)?;
    let linker = "GGGGSGGGGSGG";
    let query_ascii = format!("{dom_a}{linker}{dom_b}");
    let query: Vec<Residue> = query_ascii
        .bytes()
        .map(|b| Residue::from_ascii(b).expect("valid"))
        .collect();

    let hits = reader.search_homologous_clusters_with_params(
        &query,
        &HomologSearchParams {
            min_pct_id: 30,
            ..Default::default()
        },
    );
    assert_eq!(
        hits.len(),
        2,
        "Both DomA and short DomB must be recalled: {hits:?}"
    );
    assert_eq!(hits[0].cluster_id, ClusterId::new(0).expect("cid0"));
    assert_eq!(
        (
            hits[0].query_span.start_1based(),
            hits[0].query_span.end_1based()
        ),
        (1, 200)
    );
    assert_eq!(hits[1].cluster_id, ClusterId::new(1).expect("cid1"));
    assert_eq!(
        (
            hits[1].query_span.start_1based(),
            hits[1].query_span.end_1based()
        ),
        (213, 272)
    );
    assert!(
        !spans1_overlap(hits[0].query_span, hits[1].query_span, 10),
        "DomA and DomB spans must be disjoint"
    );
    assert!(
        hits[1].cov_query <= 25,
        "DomB cov_query ({}) must be normalized against full 272-aa query",
        hits[1].cov_query
    );
    let expected_dom_b: Vec<Residue> = dom_b
        .bytes()
        .map(|b| Residue::from_ascii(b).expect("valid"))
        .collect();
    assert_eq!(
        decode_sequence(&query, &hits[1].query_to_centroid)?,
        expected_dom_b
    );

    let audit_hits = reader.search_audit_homologous_clusters(
        &query,
        None,
        pvault_core::search::HomologSearchPassMode::SinglePassFast,
        None,
    );
    assert_eq!(
        audit_hits.len(),
        2,
        "Audit search must also recall both domains"
    );
    Ok(())
}

fn build_large_gate_test_vault(
    dir: &std::path::Path,
    tiny_target: &[pvault_core::types::Residue],
    short_target: &[pvault_core::types::Residue],
) -> anyhow::Result<std::path::PathBuf> {
    use pvault_core::types::{Residue, TopologyMode};
    use pvault_storage::writer::{IngestCluster, IngestMember, VaultWriter};

    const NUM_CLUSTERS: usize = SYNCMER_SHORTLIST_GATE + 64;
    let alphabet = b"ACDEFGHIKLMNPQRSTVWY";
    let vault_path = dir.join("large_gate_guard.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    for cid in 0..NUM_CLUSTERS {
        let centroid = if cid == 0 {
            tiny_target.to_vec()
        } else if cid == 1 {
            short_target.to_vec()
        } else {
            let mut seq = Vec::with_capacity(24);
            let mut x = (cid as u64)
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            for _ in 0..24 {
                x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                let idx = usize::try_from((x >> 33) % 20).expect("mod 20");
                seq.push(Residue::from_ascii(alphabet[idx]).expect("aa"));
            }
            seq
        };
        let c_len = u16::try_from(centroid.len()).expect("len");
        writer.add_cluster(IngestCluster {
            family_accession: format!("PF{cid:05}"),
            family_id_name: format!("C{cid:05}"),
            col_entropy_bins: vec![pvault_core::types::EntropyBin::Low; centroid.len()],
            centroid,
            members: vec![IngestMember::centroid(
                format!("SEQ{cid:05}"),
                String::new(),
                None,
                c_len,
            )],
        })?;
    }
    writer.finish(&vault_path)?;
    Ok(vault_path)
}

#[test]
fn test_large_vault_short_and_homopolymer_queries_abstain_while_narrowed_bitmap_recalls()
-> anyhow::Result<()> {
    use super::dp_refine::{HitRankingOrder, finalize_multidomain_homolog_hits};
    use super::{HomologSearchParams, VaultSearchExt};
    use pvault_core::search::HomologSearchPassMode;
    use pvault_core::types::Residue;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use roaring::RoaringBitmap;

    let short_target: Vec<Residue> = b"MKTAYIAKQRQISFV"
        .iter()
        .map(|&b| Residue::from_ascii(b).expect("aa"))
        .collect();
    let tiny_target: Vec<Residue> = b"ACDE"
        .iter()
        .map(|&b| Residue::from_ascii(b).expect("aa"))
        .collect();
    let tmp = tempfile::tempdir()?;
    let vault_path = build_large_gate_test_vault(tmp.path(), &tiny_target, &short_target)?;
    let reader = VaultReader::open(LocalMmapStorage::open(&vault_path)?)?;
    assert!(reader.index_view().num_clusters() > SYNCMER_SHORTLIST_GATE);

    // 1. Unfiltered large vault: < 5 aa, 5..15 aa, and 30-aa homopolymer return empty immediately.
    assert!(
        reader
            .search_homologous_clusters(&[Residue::M], 20, None)
            .is_empty()
    );
    assert!(
        reader
            .search_homologous_clusters(&tiny_target, 20, None)
            .is_empty()
    );
    assert!(
        reader
            .search_homologous_clusters(&short_target, 20, None)
            .is_empty()
    );
    let homopolymer = vec![Residue::A; 30];
    assert!(
        reader
            .search_homologous_clusters(&homopolymer, 20, None)
            .is_empty()
    );
    assert!(
        reader
            .search_audit_homologous_clusters(
                &homopolymer,
                None,
                HomologSearchPassMode::TwoPassAdaptive,
                None,
            )
            .is_empty()
    );
    // 2. Narrowed candidate_seqs (`<= SYNCMER_SHORTLIST_GATE`) still recalls exact matches.
    let mut narrowed = RoaringBitmap::new();
    narrowed.insert(0);
    narrowed.insert(1);
    let tiny_hits = reader.search_homologous_clusters(&tiny_target, 20, Some(&narrowed));
    assert!(tiny_hits.iter().any(|h| h.cluster_id.get() == 0));
    let short_hits = reader.search_homologous_clusters(&short_target, 20, Some(&narrowed));
    assert!(short_hits.iter().any(|h| h.cluster_id.get() == 1));

    // 3. Widened-bound fallback runs at most once when `default_bounds.0 > 20`, 0 times otherwise.
    let q_90 = vec![Residue::A; 90];
    let params = HomologSearchParams::default();
    let mut hits_empty = Vec::new();
    let mut calls_wide = 0usize;
    finalize_multidomain_homolog_hits::<LocalMmapStorage, _>(
        None,
        &q_90,
        &params,
        (30, 270),
        HitRankingOrder::Standard,
        &mut hits_empty,
        |_, bounds| {
            calls_wide += 1;
            assert_eq!(bounds, (20, 270));
            Vec::new()
        },
    );
    assert_eq!(calls_wide, 1);

    let mut calls_already_min = 0usize;
    finalize_multidomain_homolog_hits::<LocalMmapStorage, _>(
        None,
        &q_90,
        &params,
        (20, 270),
        HitRankingOrder::Standard,
        &mut hits_empty,
        |_, _| {
            calls_already_min += 1;
            Vec::new()
        },
    );
    assert_eq!(calls_already_min, 0);
    Ok(())
}

#[test]
fn test_member_enriched_pssm_respects_candidate_seqs_tenant_filter_isolation() -> anyhow::Result<()>
{
    use super::{
        LocalSeedClusterMeta, PssmEnrichmentScope, PssmMemberEnrichConfig,
        build_member_enriched_query_pssm,
    };
    use pvault_core::search::{PssmSeedCentroid, QueryPssmProfile, align_query_to_centroid};
    use pvault_core::types::{ClusterId, Residue, TopologyMode};
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use roaring::RoaringBitmap;
    use std::fmt::Write as _;
    use std::io::Cursor;

    let centroid = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY";
    // 8 diverse non-centroid members all substituting col 5 (G -> W) and varying other columns.
    let mut sto =
        format!("# STOCKHOLM 1.0\n#=GF ID TenantIso\n#=GF AC PF90001.1\nCENT_0/1-40 {centroid}\n");
    let alphabet = b"ACDEFGHIKLMNPQRSTVWY";
    for m in 0..8usize {
        let mut s = centroid.as_bytes().to_vec();
        s[5] = b'W';
        for pos in (0..40).step_by(4) {
            if pos != 5 {
                s[pos] = alphabet[(pos + m * 3 + 1) % alphabet.len()];
            }
        }
        let s_str = std::str::from_utf8(&s)?;
        writeln!(sto, "MEM_{m}/1-40 {s_str}")?;
    }
    sto.push_str("//\n");

    let tmp = tempfile::tempdir()?;
    let vault_path = tmp.path().join("tenant_iso.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    writer.finish(&vault_path)?;

    let reader = VaultReader::open(LocalMmapStorage::open(&vault_path)?)?;
    let query: Vec<Residue> = centroid
        .bytes()
        .map(|b| Residue::from_ascii(b).expect("valid"))
        .collect();
    let aln = align_query_to_centroid(&query, &query);
    let cid = ClusterId::new(0).expect("cid 0");
    let meta = reader.index_view().cluster_meta(cid).expect("meta");
    let seed_refs = [PssmSeedCentroid {
        residues: &query,
        query_to_centroid: &aln.query_to_centroid,
        pct_id_aligned: 100,
        member_count: meta.member_count,
    }];
    let local_clusters = [LocalSeedClusterMeta {
        seed_idx: 0,
        cluster_id: cid,
        member_count: meta.member_count,
        centroid_len: meta.centroid_len,
        query_to_centroid: &aln.query_to_centroid,
    }];

    // Allow ONLY the centroid (`first_seq_id`): disallowed W-bearing members MUST NOT leak into PSSM.
    let mut tenant_bm = RoaringBitmap::new();
    tenant_bm.insert(meta.first_seq_id);
    let pssm_filtered = build_member_enriched_query_pssm(
        &reader,
        &query,
        &seed_refs,
        &local_clusters,
        PssmEnrichmentScope::BitmapFilter(Some(&tenant_bm)),
        PssmMemberEnrichConfig::DEFAULT,
    );
    let pssm_centroid_only = QueryPssmProfile::from_seed_centroids(&query, &seed_refs);
    assert_eq!(
        pssm_filtered, pssm_centroid_only,
        "Tenant filter excluding non-centroid members must yield bit-identical centroid-only PSSM"
    );

    // Unconstrained scope enriches from the 8 W-bearing diverse members, lifting W at col 5.
    let pssm_unconstrained = build_member_enriched_query_pssm(
        &reader,
        &query,
        &seed_refs,
        &local_clusters,
        PssmEnrichmentScope::BitmapFilter(None),
        PssmMemberEnrichConfig::DEFAULT,
    );
    assert!(
        pssm_unconstrained.row(5)[Residue::W.as_usize()]
            > pssm_filtered.row(5)[Residue::W.as_usize()],
        "Unconstrained member enrichment must lift col 5 W log-odds ({} vs filtered {})",
        pssm_unconstrained.row(5)[Residue::W.as_usize()],
        pssm_filtered.row(5)[Residue::W.as_usize()]
    );
    Ok(())
}

fn build_dense_64_diverse_clusters_stockholm(
    query_str: &str,
) -> anyhow::Result<(String, Vec<Vec<pvault_core::types::Residue>>)> {
    use pvault_core::types::Residue;
    use std::fmt::Write as _;

    let alphabet = b"ACDEFGHIKLMNPQRSTVWY";
    let mut sto = String::new();
    let mut cluster_seqs: Vec<Vec<Residue>> = Vec::with_capacity(64);
    for c in 0..64usize {
        let mut s = query_str.as_bytes().to_vec();
        for pos in (0..40).step_by(2) {
            if pos != 3 {
                s[pos] = alphabet[(pos + c * 7 + 1) % alphabet.len()];
            }
        }
        let mut m = s.clone();
        m[3] = b'W';
        let s_str = std::str::from_utf8(&s)?;
        let m_str = std::str::from_utf8(&m)?;
        writeln!(
            sto,
            "# STOCKHOLM 1.0\n#=GF ID Dense_{c}\n#=GF AC PF8{c:04}.1\nC{c}/1-40 {s_str}\nM{c}/1-40 {m_str}\n//"
        )?;
        cluster_seqs.push(
            s.iter()
                .map(|&b| Residue::from_ascii(b).expect("valid"))
                .collect(),
        );
    }
    Ok((sto, cluster_seqs))
}

#[test]
fn test_member_enriched_pssm_conditional_gate_dense_skip_and_sparse_rescue() -> anyhow::Result<()> {
    use super::{
        LocalSeedClusterMeta, PssmEnrichmentScope, PssmMemberEnrichConfig,
        build_member_enriched_query_pssm,
    };
    use pvault_core::search::{PssmSeedCentroid, QueryPssmProfile, align_query_to_centroid};
    use pvault_core::types::{ClusterId, Residue, TopologyMode};
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use std::io::Cursor;

    let query_str = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRV";
    let query: Vec<Residue> = query_str
        .bytes()
        .map(|b| Residue::from_ascii(b).expect("valid"))
        .collect();
    let (sto, cluster_seqs) = build_dense_64_diverse_clusters_stockholm(query_str)?;

    let tmp = tempfile::tempdir()?;
    let vault_path = tmp.path().join("dense_gate.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    writer.finish(&vault_path)?;
    let reader = VaultReader::open(LocalMmapStorage::open(&vault_path)?)?;

    let alns: Vec<_> = cluster_seqs
        .iter()
        .map(|s| align_query_to_centroid(&query, s))
        .collect();
    let seed_refs: Vec<PssmSeedCentroid<'_>> = cluster_seqs
        .iter()
        .zip(&alns)
        .map(|(s, a)| PssmSeedCentroid {
            residues: s.as_slice(),
            query_to_centroid: &a.query_to_centroid,
            pct_id_aligned: a.pct_id_aligned,
            member_count: 2,
        })
        .collect();
    let local_clusters: Vec<LocalSeedClusterMeta<'_>> = alns
        .iter()
        .enumerate()
        .map(|(i, a)| LocalSeedClusterMeta {
            seed_idx: i,
            cluster_id: ClusterId::new(u32::try_from(i).expect("u32")).expect("cid"),
            member_count: 2,
            centroid_len: 40,
            query_to_centroid: &a.query_to_centroid,
        })
        .collect();

    assert!(
        QueryPssmProfile::mean_centroid_column_diversity(&query, &seed_refs)
            >= PssmMemberEnrichConfig::DEFAULT.low_diversity_threshold
    );
    let pssm_dense = build_member_enriched_query_pssm(
        &reader,
        &query,
        &seed_refs,
        &local_clusters,
        PssmEnrichmentScope::BitmapFilter(None),
        PssmMemberEnrichConfig::DEFAULT,
    );
    let pssm_dense_centroid_only = QueryPssmProfile::from_seed_centroids(&query, &seed_refs);
    assert_eq!(
        pssm_dense, pssm_dense_centroid_only,
        "Dense >=64 diverse centroids must skip .pvpack enrichment with bit-identical centroid-only PSSM"
    );

    // Sparse subset (first 4 clusters < 64) activates enrichment and lifts W at col 3!
    let pssm_sparse = build_member_enriched_query_pssm(
        &reader,
        &query,
        &seed_refs[..4],
        &local_clusters[..4],
        PssmEnrichmentScope::BitmapFilter(None),
        PssmMemberEnrichConfig::DEFAULT,
    );
    let pssm_sparse_centroid_only = QueryPssmProfile::from_seed_centroids(&query, &seed_refs[..4]);
    assert!(
        pssm_sparse.row(3)[Residue::W.as_usize()]
            > pssm_sparse_centroid_only.row(3)[Residue::W.as_usize()],
        "Sparse <64 multi-member clusters must activate .pvpack enrichment and lift col 3 W ({} vs {})",
        pssm_sparse.row(3)[Residue::W.as_usize()],
        pssm_sparse_centroid_only.row(3)[Residue::W.as_usize()]
    );
    Ok(())
}

#[test]
fn test_sparse_pass2_native_member_seeds_respect_tenant_filter_and_preserve_insertions()
-> anyhow::Result<()> {
    use super::dp_refine::collect_sparse_pass2_native_member_seeds;
    use super::{LocalSeedClusterMeta, PssmEnrichmentScope};
    use pvault_core::search::align_query_to_centroid;
    use pvault_core::types::{ClusterId, Residue, TopologyMode};
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use roaring::RoaringBitmap;
    use std::io::Cursor;

    // Centroid has gap columns `..` where MEM_INS carries a native 3-aa insertion `PQR`.
    let sto = concat!(
        "# STOCKHOLM 1.0\n",
        "#=GF ID NativeStage0\n",
        "#=GF AC PF92001.1\n",
        "CENT_0/1-40  MKTAYIAKQRQISFVKSHFS---RQLEERLGLIEVQAPILSRV\n",
        "MEM_INS/1-43 MKTAYIAKQRQISFVKSHFSPQRRQLEERLGLIEVQAPILSRV\n",
        "MEM_SUB/1-40 MKTAYIAKQRQISWVKSHFS---RQLEERLGLIEWQAPILSRV\n",
        "//\n",
    );
    let tmp = tempfile::tempdir()?;
    let vault_path = tmp.path().join("native_stage0.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    writer.finish(&vault_path)?;
    let reader = VaultReader::open(LocalMmapStorage::open(&vault_path)?)?;

    let cid = ClusterId::new(0).expect("cid 0");
    let meta = reader.index_view().cluster_meta(cid).expect("meta");
    let profile = reader.unpack_centroid_profile(cid)?;
    let aln = align_query_to_centroid(&profile.residues, &profile.residues);
    let local_clusters = [LocalSeedClusterMeta {
        seed_idx: 0,
        cluster_id: cid,
        member_count: meta.member_count,
        centroid_len: meta.centroid_len,
        query_to_centroid: &aln.query_to_centroid,
    }];

    // 1. Unconstrained: decodes both non-centroid members (never the centroid itself) and
    //    preserves MEM_INS's full 43-aa native biological sequence including the `PQR` insertion.
    let seeds = collect_sparse_pass2_native_member_seeds(
        &reader,
        &local_clusters,
        PssmEnrichmentScope::BitmapFilter(None),
        16,
        15,
        u16::MAX,
    );
    assert_eq!(
        seeds.count(),
        2,
        "must decode strictly the 2 non-centroid members"
    );
    let lengths: Vec<usize> = (0..seeds.count()).map(|i| seeds.slice(i).len()).collect();
    assert!(
        lengths.contains(&43),
        "native sequence decode must preserve the 3-aa biological insertion (43 aa), got {lengths:?}"
    );
    assert!(lengths.contains(&40));

    // 2. Tenant-filtered bitmap containing only `first_seq_id`: zero non-centroid members decoded.
    let mut centroid_only_bm = RoaringBitmap::new();
    centroid_only_bm.insert(meta.first_seq_id);
    let filtered = collect_sparse_pass2_native_member_seeds(
        &reader,
        &local_clusters,
        PssmEnrichmentScope::BitmapFilter(Some(&centroid_only_bm)),
        16,
        15,
        u16::MAX,
    );
    assert_eq!(
        filtered.count(),
        0,
        "tenant filter excluding non-centroid members must return 0 extra Stage-0 seeds"
    );

    // Confirm no chimeric gap-stripping occurred on the 43-aa member: `PQR` sits intact at 20..23.
    let ins_seq = (0..seeds.count())
        .map(|i| seeds.slice(i))
        .find(|s| s.len() == 43)
        .expect("43-aa member");
    assert_eq!(&ins_seq[20..23], &[Residue::P, Residue::Q, Residue::R]);
    Ok(())
}

#[test]
fn rw14_audit_tie_band_stabilization_is_permutation_invariant_and_depth_first() {
    use super::TransitiveClusterHit;
    use super::dp_refine::sort_audit_homolog_hits_with_classifier;
    use pvault_core::types::{CentroidColSpan1, ClusterId, ConstructSpan1, SeqId, SequenceDelta};

    let mk_hit = |cid: u32, score: i32, bit_score: f32, members: u32, span: (u16, u16)| {
        TransitiveClusterHit {
            cluster_id: ClusterId::new(cid).expect("cid"),
            centroid_seq_id: SeqId::new(cid).expect("sid"),
            alignment_score: score,
            bit_score,
            e_value: 1e-50,
            pct_id_to_query: 95,
            pct_id_aligned: 95,
            core_pct_id: 95,
            cov_query: 90,
            cov_target: 90,
            query_span: ConstructSpan1::from_raw_1based(span.0, span.1).expect("qspan"),
            centroid_span: CentroidColSpan1::from_raw_1based(1, span.1).expect("cspan"),
            centroid_len: span.1,
            member_count: members,
            aln_len: u32::from(span.1),
            matches_1d: span.1 - 5,
            mismatches_1d: 5,
            gap_opens: 0,
            cigar: String::new(),
            query_to_centroid: SequenceDelta {
                start_pos: 0,
                ops: Vec::new(),
            },
        }
    };

    // 1. Within `<= 2.0%` tie-band: Deep16Plus (cluster 20, 200 members, unreviewed) MUST beat
    //    Shallow2To4 (cluster 10, 4 members, reviewed 6-char accession) even though 10 has +1.0% score.
    let shallow_reviewed = mk_hit(10, 1000, 400.0, 4, (1, 100));
    let deep_unreviewed = mk_hit(20, 990, 396.0, 200, (1, 100));
    let deep_reviewed = mk_hit(30, 985, 394.0, 150, (1, 100));

    // All 6 permutations must yield identical winner: deep_reviewed (30) beats deep_unreviewed (20)
    // within same Deep16Plus tier, and both beat shallow_reviewed (10).
    let perms = [
        [&shallow_reviewed, &deep_unreviewed, &deep_reviewed],
        [&shallow_reviewed, &deep_reviewed, &deep_unreviewed],
        [&deep_unreviewed, &shallow_reviewed, &deep_reviewed],
        [&deep_unreviewed, &deep_reviewed, &shallow_reviewed],
        [&deep_reviewed, &shallow_reviewed, &deep_unreviewed],
        [&deep_reviewed, &deep_unreviewed, &shallow_reviewed],
    ];
    for p in perms {
        let mut hits: Vec<TransitiveClusterHit> = p.iter().map(|h| (*h).clone()).collect();
        sort_audit_homolog_hits_with_classifier(&mut hits, |h| {
            matches!(h.cluster_id.get(), 10 | 30)
        });
        assert_eq!(
            hits[0].cluster_id.get(),
            30,
            "deep reviewed cluster within <= 2% tie-band must win regardless of permutation"
        );
    }

    // Without cluster 30, deep_unreviewed (20) MUST still beat shallow_reviewed (10) (depth > accession!).
    let mut depth_vs_acc = vec![shallow_reviewed.clone(), deep_unreviewed.clone()];
    sort_audit_homolog_hits_with_classifier(&mut depth_vs_acc, |h| h.cluster_id.get() == 10);
    assert_eq!(
        depth_vs_acc[0].cluster_id.get(),
        20,
        "Deep16Plus cluster must never be evicted by a Shallow2To4 cluster with a reviewed accession"
    );

    // 2. Outside `> 2.0%` tie-band: higher-scoring hit stays #1.
    let strong_leader = mk_hit(40, 1000, 400.0, 4, (1, 100));
    let far_deep = mk_hit(50, 970, 388.0, 500, (1, 100));
    let mut outside = vec![far_deep, strong_leader];
    sort_audit_homolog_hits_with_classifier(&mut outside, |h| h.cluster_id.get() == 50);
    assert_eq!(
        outside[0].cluster_id.get(),
        40,
        "hit outside > 2.0% tie-band must not be promoted"
    );

    // 3. Non-overlapping distinct domain within <= 2.0% must never displace leader.
    let domain_a = mk_hit(60, 1000, 400.0, 4, (1, 100));
    let domain_b = mk_hit(70, 995, 398.0, 500, (120, 220));
    let mut disjoint = vec![domain_b, domain_a];
    sort_audit_homolog_hits_with_classifier(&mut disjoint, |h| h.cluster_id.get() == 70);
    assert_eq!(
        disjoint[0].cluster_id.get(),
        60,
        "non-overlapping domain hit must not displace primary domain leader"
    );

    // 4. Non-positive / non-finite bit_score guard skips Phase 2 cleanly.
    let zero_leader = mk_hit(80, 0, 0.0, 2, (1, 100));
    let nan_peer = mk_hit(81, 0, f32::NAN, 500, (1, 100));
    let mut degenerate = vec![nan_peer, zero_leader];
    sort_audit_homolog_hits_with_classifier(&mut degenerate, |_| true);
    assert_eq!(degenerate[0].cluster_id.get(), 80);
}

#[test]
fn local_sw_search_stops_cleanly_at_multidomain_partial_homolog_boundaries() -> anyhow::Result<()> {
    use super::{HomologSearchParams, VaultSearchExt};
    use crate::colabfold::{MultiClusterMsaQuery, VaultColabFoldExt};
    use pvault_core::delta::decode_sequence;
    use pvault_core::search::{CompositionBiasMode, HomologSearchPassMode};
    use pvault_core::types::{Residue, TopologyMode};
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use std::io::Cursor;

    // Query = [Domain A (55 aa) | Domain B (55 aa)] = 110 aa.
    // Target = [Unrelated X (55 aa) | Domain A (55 aa) | Unrelated Y (55 aa)] = 165 aa.
    let domain_a = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAV";
    let domain_b = "WPNCHQDEKMRFYTVLSAGIPKNHWDQCEFMVRLGTAYSPKNDHCEQWFMTYVAS";
    let unrelated_x = "CCWWYYHHPPNNDDQQEECCWWYYHHPPNNDDQQEECCWWYYHHPPNNDDQQEEC";
    let unrelated_y = "HHPPNNCCWWYYDDQQEEHHPPNNCCWWYYDDQQEEHHPPNNCCWWYYDDQQEEH";
    assert_eq!(domain_a.len(), 55);
    assert_eq!(domain_b.len(), 55);
    assert_eq!(unrelated_x.len(), 55);
    assert_eq!(unrelated_y.len(), 55);

    let query_str = format!("{domain_a}{domain_b}");
    let target_str = format!("{unrelated_x}{domain_a}{unrelated_y}");
    let query_res: Vec<Residue> = query_str
        .bytes()
        .map(|b| Residue::from_ascii(b).expect("valid aa"))
        .collect();
    let target_res: Vec<Residue> = target_str
        .bytes()
        .map(|b| Residue::from_ascii(b).expect("valid aa"))
        .collect();

    // Cluster 0: close Domain-A-only seed (55 aa) to anchor Pass-2 PSSM;
    // Cluster 1: multi-domain partial homolog [Unrelated X | Domain A | Unrelated Y] (165 aa).
    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID DomA\n#=GF AC PF92001.1\nSEED_A/1-55 {domain_a}\n//\n\
         # STOCKHOLM 1.0\n#=GF ID MultiDom\n#=GF AC PF92002.1\nTARGET_XAY/1-165 {target_str}\n//\n"
    );
    let tmp = tempfile::tempdir()?;
    let vault_path = tmp.path().join("local_sw_multidom.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    writer.finish(&vault_path)?;
    let storage = LocalMmapStorage::open(&vault_path)?;
    let reader = VaultReader::open(storage)?;

    for pass_mode in [
        HomologSearchPassMode::SinglePassFast,
        HomologSearchPassMode::TwoPassForced,
    ] {
        let params = HomologSearchParams {
            min_pct_id: 20,
            min_cov: 0,
            max_e_value: None,
            comp_bias: CompositionBiasMode::LocalSlidingWindow20,
            pass_mode,
            ..HomologSearchParams::default()
        };
        let hits = reader.search_homologous_clusters_with_params(&query_res, &params);
        let multi_hit = hits
            .iter()
            .find(|h| h.centroid_len == 165)
            .expect("multi-domain partial homolog must be recovered by Local SW");

        // Must align strictly to Domain A (1..=55 on query, 56..=110 on target) without forcing
        // non-homologous Domain B vs Unrelated Y or Unrelated X flanks into the alignment.
        assert_eq!(multi_hit.query_span.start_1based(), 1);
        assert_eq!(multi_hit.query_span.end_1based(), 55);
        assert_eq!(multi_hit.centroid_span.start_1based(), 56);
        assert_eq!(multi_hit.centroid_span.end_1based(), 110);
        assert_eq!(multi_hit.pct_id_aligned, 100);
        assert_eq!(multi_hit.cov_query, 50);
        assert_eq!(multi_hit.cigar, "55M");
        assert_eq!(multi_hit.matches_1d, 55);
        assert_eq!(multi_hit.mismatches_1d, 0);
        assert_eq!(
            decode_sequence(&query_res, &multi_hit.query_to_centroid)?,
            target_res,
            "local SW SequenceDelta must losslessly decode the full 165-aa target centroid"
        );
    }

    // Verify ColabFold A3M projection emits Domain A uppercase and Domain B as `-` with zero
    // terminal target overhang leaks (`INV-COLABFOLD-EXPANDALN-1`).
    let mut msa_query = MultiClusterMsaQuery::new("101", &query_res);
    msa_query.pass_mode = HomologSearchPassMode::TwoPassForced;
    let bundle = reader.synthesize_query_msa(&msa_query)?;
    let a3m = String::from_utf8(
        bundle.to_wire_bytes(crate::colabfold::ColabFoldA3mWireFormat::StandaloneCardinalityA3m),
    )?;
    let member_rows: Vec<&str> = a3m
        .lines()
        .skip(3)
        .filter(|l| !l.starts_with('>'))
        .collect();
    assert!(
        !member_rows.is_empty(),
        "expected projected member rows in synthesized A3M"
    );
    for row in &member_rows {
        assert_eq!(
            row.len(),
            query_str.len(),
            "no terminal lowercase overhang may leak into projected A3M row: {row}"
        );
        assert_eq!(&row[..55], domain_a);
        assert!(
            row[55..].bytes().all(|b| b == b'-'),
            "unaligned Domain B suffix must be emitted strictly as `-` gaps, got: {row}"
        );
    }
    Ok(())
}

#[test]
fn pass2_sparse_tier_syncmer_budgets_widen_strictly_on_sparse_tiers() {
    use super::prefilter::ProfilePassTier;

    let sparse_p2 = ProfilePassTier::Pass2Sparse.pssm_syncmer_expansion_config();
    let sparse_p3 = ProfilePassTier::Pass3FrontierSparse.pssm_syncmer_expansion_config();
    let std_p2 = ProfilePassTier::Pass2Standard.pssm_syncmer_expansion_config();
    let dense_p3 = ProfilePassTier::Pass3FrontierDense.pssm_syncmer_expansion_config();
    assert_eq!(sparse_p2, sparse_p3);
    assert_eq!(std_p2, dense_p3);
    assert!(sparse_p2.max_total_buckets > std_p2.max_total_buckets);
    assert!(sparse_p2.max_mutations_per_window > std_p2.max_mutations_per_window);
    assert!(sparse_p2.min_alt_log_odds < std_p2.min_alt_log_odds);
}

fn pack_test_centroid_meta(
    arena: &mut Vec<u8>,
    seq: &[pvault_core::types::Residue],
) -> pvault_core::types::RawClusterMeta {
    use pvault_core::packed::pack_residues_5bit;

    let mut meta: pvault_core::types::RawClusterMeta = bytemuck::Zeroable::zeroed();
    meta.centroid_data_offset = arena.len() as u64;
    meta.centroid_len = u16::try_from(seq.len()).expect("len fits u16");
    arena.extend_from_slice(&pack_residues_5bit(seq));
    meta
}

#[test]
fn pass2_pssm_3mer_stage1_ranking_and_fail_closed_bounds() -> anyhow::Result<()> {
    use super::prefilter::TwilightAcceptancePolicy;
    use super::{HomologSearchContext, HomologSearchParams};
    use pvault_core::search::{Pssm3MerDiagonalPrefilter, QueryPssmProfile};
    use pvault_core::types::{Residue, TopologyMode};
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use std::io::Cursor;

    let query_str =
        "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQ";
    let query: Vec<Residue> = query_str
        .bytes()
        .map(|b| Residue::from_ascii(b).expect("valid aa"))
        .collect();
    let mut homolog = query.clone();
    for (i, r) in homolog.iter_mut().enumerate() {
        if i % 4 == 1 {
            *r = Residue::ALL[(r.as_usize() + 3) % 20];
        }
    }
    let zero_hit_decoy = vec![Residue::C; query.len()];
    let unrelated: Vec<Residue> =
        b"WWWWCCCCPPPPHHHHYYYYFFFFDDDDNNNNGGGGAAAAKKKKRRRRSSSSSTTTTLLLLVVVVIIIIMMMMWWWWCC"
            .iter()
            .map(|&b| Residue::from_ascii(b).expect("valid aa"))
            .collect();

    let sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID Seed\n#=GF AC PF93001.1\nSEED/1-{} {query_str}\n//\n",
        query_str.len()
    );
    let tmp = tempfile::tempdir()?;
    let vault_path = tmp.path().join("stage1_pssm_rank.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    writer.finish(&vault_path)?;
    let reader = VaultReader::open(LocalMmapStorage::open(&vault_path)?)?;
    let params = HomologSearchParams::default();
    let ctx = HomologSearchContext::new(&reader, &query, &params);
    let prefilter =
        Pssm3MerDiagonalPrefilter::build(&QueryPssmProfile::from_query_blosum62_prior(&query));

    let mut arena = Vec::new();
    let hom_meta = pack_test_centroid_meta(&mut arena, &homolog);
    let zero_meta = pack_test_centroid_meta(&mut arena, &zero_hit_decoy);
    let unrel_meta = pack_test_centroid_meta(&mut arena, &unrelated);

    let score = |pf: &Pssm3MerDiagonalPrefilter,
                 meta: &pvault_core::types::RawClusterMeta,
                 cand: (u32, u8, TwilightAcceptancePolicy)| {
        ctx.score_pass2_candidate_packed(&arena, pf, meta, cand)
    };

    let hom_key = score(
        &prefilter,
        &hom_meta,
        (1, 1, TwilightAcceptancePolicy::StrictKmerPrefilter),
    )
    .expect("homolog must pass Stage-1 PSSM 3-mer prefilter");
    assert!(
        score(
            &prefilter,
            &zero_meta,
            (2, 1, TwilightAcceptancePolicy::StrictKmerPrefilter),
        )
        .is_none()
    );
    let zero_floor_key = score(
        &prefilter,
        &zero_meta,
        (2, 1, TwilightAcceptancePolicy::PssmShortlistFloor),
    )
    .expect("sparse floor keeps Stage-0 candidate");
    assert!(hom_key < zero_floor_key);
    if let Some(unrel_key) = score(
        &prefilter,
        &unrel_meta,
        (3, 1, TwilightAcceptancePolicy::PssmShortlistFloor),
    ) {
        assert!(hom_key < unrel_key);
    }

    let empty_prefilter =
        Pssm3MerDiagonalPrefilter::build(&QueryPssmProfile::from_query_blosum62_prior(&query[..2]));
    assert!(empty_prefilter.is_empty());
    assert!(
        score(
            &empty_prefilter,
            &hom_meta,
            (1, 2, TwilightAcceptancePolicy::StrictKmerPrefilter),
        )
        .is_some()
    );
    let mut bad_meta = hom_meta;
    bad_meta.centroid_data_offset = (arena.len() as u64) + 64;
    assert!(
        score(
            &empty_prefilter,
            &bad_meta,
            (1, 2, TwilightAcceptancePolicy::StrictKmerPrefilter),
        )
        .is_none()
    );
    Ok(())
}

/// Constructs a deterministic 120-aa globular query and a diverged `< 25%` exact-identity homolog
/// engineered to share **zero** exact or BLOSUM62-prior-expanded Murphy-8 7-mer open syncmers with
/// the query while retaining coherent high-BLOSUM62 3-mer diagonal signal (`Pssm3MerDiagonalPrefilter`).
fn make_zero_syncmer_twilight_pair(
    stronger: bool,
) -> (
    Vec<pvault_core::types::Residue>,
    Vec<pvault_core::types::Residue>,
) {
    use pvault_core::search::{
        PssmSyncmerExpansionConfig, QueryPssmProfile, expand_pssm_open_syncmers,
        extract_open_syncmers_residues,
    };
    use pvault_core::types::Residue;

    // 20 varied 6-aa blocks = 120 aa:
    // - Positions (0,1,2): conserved high-BLOSUM62 3-mer cores (1 exact anchor + 2 conservative
    //   substitutions => 20/120 = 16.7% exact identity, +12..+17 per 3-mer).
    // - Positions (3,4,5): cross-Murphy-group neutral/mild swaps (A<->V, S<->N, K<->S, E<->S,
    //   M<->F, R<->Q, H<->N) so every 7-mer window differs at >= 3 Murphy-8 groups (0 exact or
    //   2-step expanded 7-mer syncmers) without destroying Local SW BLOSUM62 alignment score.
    let q_str = concat!(
        "WIVASK", "YLMERH", "FDEAMN", "PKVSQT", "CDIKSA", "HFMENR", "WVIQTS", "YEDKMA", "FLRNSA",
        "PIVKEH", "CFMQAS", "HVLERN", "WDEKST", "YIVQMA", "PKLNSA", "FDVKEH", "HIMQAS", "WLRENS",
        "YVKSTA", "PFDEQM",
    );
    let h_strong_str = concat!(
        "WVLVSQ", "YIMSQN", "FEDVFS", "PRITNA", "CEIVNV", "HYFSQQ", "WIVNAN", "YDESFV", "FIMSKV",
        "PLISQN", "CYFSVA", "HIISQS", "WEDSNA", "YVIFFV", "PRISKV", "FEISQN", "HLFSVA", "WIMSQN",
        "YIRNAV", "PYEDAF",
    );
    let h_weak_str = concat!(
        "WVLVSQ", "YIMSQN", "FEDVFS", "PRITNA", "CEIVNV", "HYFSQQ", "WIVNAN", "YDESFV", "FIMSKV",
        "PLISQN", "CYFSVA", "HIISQS", "WEDSNA", "YVIFFV", "GGGGGG", "AAAAAA", "TTTTTT", "SSSSSS",
        "NNNNNN", "QQQQQQ",
    );
    let parse = |s: &str| -> Vec<Residue> {
        s.bytes()
            .map(|b| Residue::from_ascii(b).expect("valid aa"))
            .collect()
    };
    let query = parse(q_str);
    let homolog = parse(if stronger { h_strong_str } else { h_weak_str });
    assert_eq!(query.len(), 120);
    assert_eq!(homolog.len(), 120);

    let exact_matches = query.iter().zip(&homolog).filter(|(a, b)| a == b).count();
    assert!(
        exact_matches * 100 / query.len() < 25,
        "homolog must be twilight-zone (< 25% exact ID), got {}%",
        exact_matches * 100 / query.len()
    );

    let mut q_buckets = Vec::new();
    extract_open_syncmers_residues(&query, &mut q_buckets);
    let prior = QueryPssmProfile::from_query_blosum62_prior(&query);
    let mut expanded_buckets = Vec::new();
    expand_pssm_open_syncmers(
        &query,
        &prior,
        PssmSyncmerExpansionConfig {
            min_alt_log_odds: 1,
            max_mutations_per_window: 6,
            max_total_buckets: 512,
        },
        &mut expanded_buckets,
    );
    let mut h_buckets = Vec::new();
    extract_open_syncmers_residues(&homolog, &mut h_buckets);
    for hb in &h_buckets {
        assert!(
            !q_buckets.contains(hb) && !expanded_buckets.contains(hb),
            "test homolog must share 0 exact or expanded Murphy-8 open syncmers with query"
        );
    }
    (query, homolog)
}

fn make_random_decoy_seq(seed: u64, len: usize) -> Vec<pvault_core::types::Residue> {
    use pvault_core::types::Residue;
    // Natural Robinson & Robinson (1991) protein background frequencies (100-entry LUT) so random
    // decoys match real BLOSUM62 Karlin-Altschul background statistics without 4x W/C/Y inflation.
    const NATURAL_AA_100: &[u8; 100] =
        b"AAAAAAAAALLLLLLLLLLGGGGGGGVVVVVVVEEEEEEESSSSSSSIIIIIIKKKKKKRRRRRDDDDDTTTTTPPPPPNNNNQQQQFFFFYYYMMHHCW";
    let mut seq = Vec::with_capacity(len);
    let mut x = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    for _ in 0..len {
        x = x
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let idx = usize::try_from((x >> 33) % 100).expect("rem < 100");
        seq.push(Residue::from_ascii(NATURAL_AA_100[idx]).expect("valid aa"));
    }
    seq
}

fn add_test_cluster(
    writer: &mut pvault_storage::writer::VaultWriter,
    idx: usize,
    centroid: Vec<pvault_core::types::Residue>,
    multi_member: bool,
) -> anyhow::Result<()> {
    use pvault_core::types::{DeltaOp, SequenceDelta};
    use pvault_storage::writer::{IngestCluster, IngestMember};
    use std::num::NonZeroU16;

    let c_len = u16::try_from(centroid.len()).expect("len fits u16");
    let mut members = vec![IngestMember::centroid(
        format!("CENT_{idx:05}"),
        String::new(),
        None,
        c_len,
    )];
    if multi_member {
        let delta = SequenceDelta {
            start_pos: 0,
            ops: vec![DeltaOp::Match {
                len: NonZeroU16::new(c_len).expect("non-zero len"),
            }],
        };
        members.push(IngestMember::aligned_member(
            format!("MEM_{idx:05}"),
            String::new(),
            None,
            c_len,
            100,
            100,
            delta,
        ));
    }
    writer.add_cluster(IngestCluster {
        family_accession: format!("PF{idx:05}"),
        family_id_name: format!("FAM_{idx:05}"),
        col_entropy_bins: vec![pvault_core::types::EntropyBin::Low; centroid.len()],
        centroid,
        members,
    })
}

const TEST_ORPHAN_RANGE_A_CLUSTERS: usize = 4_200;
const TEST_ORPHAN_RANGE_B_CLUSTERS: usize = 4_100;
const TEST_ORPHAN_RANGE_B_START_CID: u32 = 4_200;

fn build_orphan_a2_test_vault(
    dir: &std::path::Path,
    range_a_special: &[Vec<pvault_core::types::Residue>],
    range_b_special: &[Vec<pvault_core::types::Residue>],
) -> anyhow::Result<std::path::PathBuf> {
    use pvault_core::types::TopologyMode;
    use pvault_storage::writer::VaultWriter;

    let vault_path = dir.join("orphan_a2_test.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    for idx in 0..TEST_ORPHAN_RANGE_A_CLUSTERS {
        let seq = if idx < range_a_special.len() {
            range_a_special[idx].clone()
        } else {
            make_random_decoy_seq(10_000 + idx as u64, 120)
        };
        add_test_cluster(&mut writer, idx, seq, true)?;
    }
    for b_idx in 0..TEST_ORPHAN_RANGE_B_CLUSTERS {
        let global_idx = TEST_ORPHAN_RANGE_A_CLUSTERS + b_idx;
        let seq = if b_idx < range_b_special.len() {
            range_b_special[b_idx].clone()
        } else {
            make_random_decoy_seq(50_000 + b_idx as u64, 120)
        };
        add_test_cluster(&mut writer, global_idx, seq, false)?;
    }
    writer.finish(&vault_path)?;
    Ok(vault_path)
}

#[test]
fn orphan_a2_rescues_zero_syncmer_range_a_homologs_in_score_order() -> anyhow::Result<()> {
    use super::dp_refine::{
        OrphanFallbackPolicy, OrphanScanCoverage, run_window_homolog_search_with_stats,
    };
    use super::{HomologSearchParams, VaultSearchExt};
    use pvault_core::search::{CompositionBiasMode, HomologSearchPassMode};
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;

    let (query, h_strong) = make_zero_syncmer_twilight_pair(true);
    let (_, h_weak) = make_zero_syncmer_twilight_pair(false);
    // Place weaker homolog at ClusterId 0 and stronger homolog at ClusterId 1 to prove descending
    // score ordering (`INV-A2-DETERMINISM-4`) rather than ascending ClusterId order.
    let tmp = tempfile::tempdir()?;
    let vault_path = build_orphan_a2_test_vault(tmp.path(), &[h_weak, h_strong], &[])?;
    let reader = VaultReader::open(LocalMmapStorage::open(&vault_path)?)?;
    assert!(reader.index_view().num_clusters() > super::SHORTLIST_CAP_SPARSE_QUERY);
    assert_eq!(
        reader.index_view().num_multi_clusters(),
        TEST_ORPHAN_RANGE_A_CLUSTERS
    );

    let fast_params = HomologSearchParams {
        min_pct_id: 20,
        comp_bias: CompositionBiasMode::LocalSlidingWindow20,
        pass_mode: HomologSearchPassMode::SinglePassFast,
        ..HomologSearchParams::default()
    };
    let bounds = fast_params.resolved_centroid_len_bounds(query.len());
    let (fast_hits, fast_stats) = run_window_homolog_search_with_stats(
        &reader,
        &query,
        &fast_params,
        bounds,
        query.len(),
        OrphanFallbackPolicy::Enabled,
    );
    assert!(
        fast_hits.is_empty(),
        "SinglePassFast must miss 0-syncmer homologs"
    );
    assert_eq!(fast_stats.coverage, OrphanScanCoverage::Skipped);

    for pass_mode in [
        HomologSearchPassMode::TwoPassAdaptive,
        HomologSearchPassMode::TwoPassForced,
    ] {
        let params = HomologSearchParams {
            min_pct_id: 20,
            comp_bias: CompositionBiasMode::LocalSlidingWindow20,
            pass_mode,
            ..HomologSearchParams::default()
        };
        let (hits, stats) = run_window_homolog_search_with_stats(
            &reader,
            &query,
            &params,
            bounds,
            query.len(),
            OrphanFallbackPolicy::Enabled,
        );
        assert_eq!(stats.coverage, OrphanScanCoverage::RangeAAndRangeB);
        assert_eq!(stats.range_a_added, 2);
        assert_eq!(stats.range_b_added, 0);
        assert_eq!(
            hits.len(),
            2,
            "must rescue both Range A homologs with 0 decoy FPs"
        );
        assert_eq!(
            hits[0].cluster_id.get(),
            1,
            "higher-scoring Range A homolog (cid=1) must rank first at hits[0]"
        );
        assert_eq!(hits[1].cluster_id.get(), 0);
        assert!(hits[0].alignment_score > hits[1].alignment_score);

        // End-to-end public search_homologous_clusters_with_params matches.
        let pub_hits = reader.search_homologous_clusters_with_params(&query, &params);
        assert_eq!(pub_hits.len(), 2);
        assert_eq!(pub_hits[0].cluster_id.get(), 1);
    }
    Ok(())
}

#[test]
fn orphan_a2_spills_to_range_b_strictly_below_8_hits() -> anyhow::Result<()> {
    use super::HomologSearchParams;
    use super::dp_refine::{
        OrphanFallbackPolicy, OrphanScanCoverage, run_window_homolog_search_with_stats,
    };
    use pvault_core::search::{CompositionBiasMode, HomologSearchPassMode};
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;

    let (query, h_strong) = make_zero_syncmer_twilight_pair(true);
    let params = HomologSearchParams {
        min_pct_id: 20,
        comp_bias: CompositionBiasMode::LocalSlidingWindow20,
        pass_mode: HomologSearchPassMode::TwoPassForced,
        ..HomologSearchParams::default()
    };
    let bounds = params.resolved_centroid_len_bounds(query.len());

    // Case A: 0 Range A homologs (< 8) -> spills into Range B and rescues singleton at cid=2200.
    let tmp_a = tempfile::tempdir()?;
    let vault_a = build_orphan_a2_test_vault(tmp_a.path(), &[], std::slice::from_ref(&h_strong))?;
    let reader_a = VaultReader::open(LocalMmapStorage::open(&vault_a)?)?;
    let (hits_a, stats_a) = run_window_homolog_search_with_stats(
        &reader_a,
        &query,
        &params,
        bounds,
        query.len(),
        OrphanFallbackPolicy::Enabled,
    );
    assert_eq!(stats_a.coverage, OrphanScanCoverage::RangeAAndRangeB);
    assert_eq!(stats_a.range_a_added, 0);
    assert_eq!(stats_a.range_b_added, 1);
    assert_eq!(hits_a.len(), 1);
    assert_eq!(hits_a[0].cluster_id.get(), TEST_ORPHAN_RANGE_B_START_CID);

    // Case B: 8 Range A homologs (>= 8, < 32) -> Stage A2-1 runs (RangeAOnly), Range B NOT scanned.
    // Put a clone of h_strong at cid=RANGE_B_START (rescued by follow-up indexed Syncmer pass!)
    // AND a distinct zero-syncmer homolog `h_alt` at cid=RANGE_B_START+1 (shares 0 syncmers with
    // query AND h_strong) which MUST NOT be found because Stage A2-2 is skipped.
    let mut h_alt = h_strong.clone();
    // Flip positions (3,4,5) in every 6-aa block to a distinct Murphy-8 group (C/P/G/D/K/W) so
    // h_alt shares 0 syncmers with h_strong while keeping identical conserved 3-mer cores (0,1,2).
    let alt_breakers = [
        pvault_core::types::Residue::C,
        pvault_core::types::Residue::P,
        pvault_core::types::Residue::G,
    ];
    for block in h_alt.as_chunks_mut::<6>().0 {
        block[3] = alt_breakers[0];
        block[4] = alt_breakers[1];
        block[5] = alt_breakers[2];
    }
    let eight_range_a = vec![h_strong.clone(); 8];
    let tmp_b = tempfile::tempdir()?;
    let vault_b = build_orphan_a2_test_vault(tmp_b.path(), &eight_range_a, &[h_strong, h_alt])?;
    let reader_b = VaultReader::open(LocalMmapStorage::open(&vault_b)?)?;
    let (hits_b, stats_b) = run_window_homolog_search_with_stats(
        &reader_b,
        &query,
        &params,
        bounds,
        query.len(),
        OrphanFallbackPolicy::Enabled,
    );
    assert_eq!(stats_b.coverage, OrphanScanCoverage::RangeAOnly);
    assert_eq!(stats_b.range_a_added, 8);
    assert_eq!(stats_b.range_b_added, 0);
    assert_eq!(
        stats_b.followup_added, 1,
        "bounded follow-up indexed Syncmer pass should harvest syncmer-connected family members"
    );
    assert!(
        !hits_b
            .iter()
            .any(|h| h.cluster_id.get() == TEST_ORPHAN_RANGE_B_START_CID + 1),
        "distinct zero-syncmer Range B singleton must not be scanned when >= 8 Range A hits exist"
    );
    Ok(())
}

#[test]
fn orphan_a2_respects_candidate_seqs_tenant_isolation() -> anyhow::Result<()> {
    use super::HomologSearchParams;
    use super::dp_refine::{
        OrphanFallbackPolicy, OrphanScanCoverage, run_window_homolog_search_with_stats,
    };
    use pvault_core::search::{CompositionBiasMode, HomologSearchPassMode};
    use pvault_core::types::ClusterId;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use roaring::RoaringBitmap;

    let (query, h_strong) = make_zero_syncmer_twilight_pair(true);
    let tmp = tempfile::tempdir()?;
    let vault_path = build_orphan_a2_test_vault(
        tmp.path(),
        std::slice::from_ref(&h_strong),
        std::slice::from_ref(&h_strong),
    )?;
    let reader = VaultReader::open(LocalMmapStorage::open(&vault_path)?)?;
    let view = reader.index_view();
    let bounds = HomologSearchParams::default().resolved_centroid_len_bounds(query.len());

    // 1. Disallow both cid=0 (Range A) and cid=2200 (Range B), allow only decoy cid=5.
    let mut decoy_only = RoaringBitmap::new();
    let decoy_rng = view.cluster_seq_id_range(ClusterId::new(5).expect("cid"));
    decoy_only.insert_range(decoy_rng);
    let params_excl = HomologSearchParams {
        min_pct_id: 20,
        comp_bias: CompositionBiasMode::LocalSlidingWindow20,
        pass_mode: HomologSearchPassMode::TwoPassForced,
        candidate_seqs: Some(&decoy_only),
        ..HomologSearchParams::default()
    };
    let (hits_excl, stats_excl) = run_window_homolog_search_with_stats(
        &reader,
        &query,
        &params_excl,
        bounds,
        query.len(),
        OrphanFallbackPolicy::Enabled,
    );
    assert!(
        hits_excl.is_empty(),
        "excluded clusters must never be returned by A2"
    );
    assert_eq!(stats_excl.range_a_added, 0);
    assert_eq!(stats_excl.range_b_added, 0);

    // 2. Allow only Range B singleton -> only TEST_ORPHAN_RANGE_B_START_CID returned (cid=0 excluded).
    let mut range_b_only = RoaringBitmap::new();
    range_b_only.insert_range(
        view.cluster_seq_id_range(ClusterId::new(TEST_ORPHAN_RANGE_B_START_CID).expect("cid")),
    );
    let params_rb = HomologSearchParams {
        candidate_seqs: Some(&range_b_only),
        ..params_excl
    };
    let (hits_rb, stats_rb) = run_window_homolog_search_with_stats(
        &reader,
        &query,
        &params_rb,
        bounds,
        query.len(),
        OrphanFallbackPolicy::Enabled,
    );
    assert_eq!(hits_rb.len(), 1);
    assert_eq!(hits_rb[0].cluster_id.get(), TEST_ORPHAN_RANGE_B_START_CID);
    assert_eq!(stats_rb.range_a_added, 0);
    assert_eq!(stats_rb.range_b_added, 1);

    // 3. Empty candidate_seqs short-circuits immediately (`Skipped`).
    let empty_bm = RoaringBitmap::new();
    let params_empty = HomologSearchParams {
        candidate_seqs: Some(&empty_bm),
        ..params_excl
    };
    let (hits_empty, stats_empty) = run_window_homolog_search_with_stats(
        &reader,
        &query,
        &params_empty,
        bounds,
        query.len(),
        OrphanFallbackPolicy::Enabled,
    );
    assert!(hits_empty.is_empty());
    assert_eq!(stats_empty.coverage, OrphanScanCoverage::Skipped);
    Ok(())
}

#[test]
fn orphan_a2_bypasses_fast_deep_high_id_short_and_external_seeds() -> anyhow::Result<()> {
    use super::dp_refine::{
        OrphanFallbackPolicy, OrphanScanCoverage, run_window_homolog_search_with_stats,
    };
    use super::{HomologSearchParams, SeedCentroidEntry};
    use pvault_core::search::{CompositionBiasMode, HomologSearchPassMode};
    use pvault_core::types::{DeltaOp, Residue, SequenceDelta};
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;

    let (query, h_strong) = make_zero_syncmer_twilight_pair(true);
    let base_params = HomologSearchParams {
        min_pct_id: 20,
        comp_bias: CompositionBiasMode::LocalSlidingWindow20,
        pass_mode: HomologSearchPassMode::TwoPassForced,
        ..HomologSearchParams::default()
    };
    let bounds = base_params.resolved_centroid_len_bounds(query.len());

    // 1a. Adaptive mode with `>= 32` hits bypasses A2 completely.
    let tmp_deep = tempfile::tempdir()?;
    let vault_deep = build_orphan_a2_test_vault(tmp_deep.path(), &vec![query.clone(); 32], &[])?;
    let reader_deep = VaultReader::open(LocalMmapStorage::open(&vault_deep)?)?;
    let adaptive_params = HomologSearchParams {
        pass_mode: HomologSearchPassMode::TwoPassAdaptive,
        ..base_params.clone()
    };
    let (adaptive_hits, adaptive_stats) = run_window_homolog_search_with_stats(
        &reader_deep,
        &query,
        &adaptive_params,
        bounds,
        query.len(),
        OrphanFallbackPolicy::Enabled,
    );
    assert!(adaptive_hits.len() >= 32);
    assert_eq!(adaptive_stats.coverage, OrphanScanCoverage::Skipped);

    // 1b. TwoPassForced with `32..256` sparse-member hits (`< 3,000` members) scans Range A ONLY
    // (multi-member centroids), strictly skipping Range B singletons (`hits >= 8`).
    let (sparse_hits, sparse_stats) = run_window_homolog_search_with_stats(
        &reader_deep,
        &query,
        &base_params,
        bounds,
        query.len(),
        OrphanFallbackPolicy::Enabled,
    );
    assert!(sparse_hits.len() >= 32);
    assert_eq!(sparse_stats.coverage, OrphanScanCoverage::RangeAOnly);

    // Shallow vault (1 zero-syncmer homolog) for all remaining bypass checks.
    let tmp_shallow = tempfile::tempdir()?;
    let vault_shallow =
        build_orphan_a2_test_vault(tmp_shallow.path(), std::slice::from_ref(&h_strong), &[])?;
    let reader = VaultReader::open(LocalMmapStorage::open(&vault_shallow)?)?;
    let assert_skipped = |q: &[Residue], p: &HomologSearchParams<'_>, pol: OrphanFallbackPolicy| {
        let b = p.resolved_centroid_len_bounds(q.len());
        let (hits, st) = run_window_homolog_search_with_stats(&reader, q, p, b, q.len(), pol);
        assert_eq!(st.coverage, OrphanScanCoverage::Skipped);
        hits
    };

    // 2. VaultGroup / envdb short-circuit: `>= 32` bridged external_seed_centroids skips A2.
    let dummy_seed = SeedCentroidEntry {
        residues: query.clone(),
        query_to_centroid: SequenceDelta {
            start_pos: 0,
            ops: vec![DeltaOp::Match {
                len: std::num::NonZeroU16::new(u16::try_from(query.len()).expect("len"))
                    .expect("nz"),
            }],
        },
        pct_id_aligned: 100,
        member_count: 2,
    };
    let bridged_seeds = vec![dummy_seed.clone(); 32];
    let p_bridged = HomologSearchParams {
        external_seed_centroids: &bridged_seeds,
        ..base_params.clone()
    };
    assert_skipped(&query, &p_bridged, OrphanFallbackPolicy::Enabled);

    // 3. min_pct_id >= 50 skips A2.
    let p_hi = HomologSearchParams {
        min_pct_id: 50,
        ..base_params.clone()
    };
    assert_skipped(&query, &p_hi, OrphanFallbackPolicy::Enabled);

    // 4. Short query (< 20 aa) skips A2.
    assert_skipped(&query[..19], &base_params, OrphanFallbackPolicy::Enabled);

    // 5. Homopolymer query (`poly-A`, 0 prefilter postings) skips A2 in O(1).
    let poly_hits = assert_skipped(
        &[Residue::A; 40],
        &base_params,
        OrphanFallbackPolicy::Enabled,
    );
    assert!(poly_hits.is_empty());

    // 6. OrphanFallbackPolicy::Disabled (sub-window) skips A2.
    assert_skipped(&query, &base_params, OrphanFallbackPolicy::Disabled);
    Ok(())
}

fn make_synthetic_orphan_hits(
    query_len: usize,
    delta: &pvault_core::types::SequenceDelta,
    count: usize,
    total_members: u32,
) -> Vec<super::TransitiveClusterHit> {
    use pvault_core::types::{CentroidColSpan1, ClusterId, ConstructSpan1, SeqId};
    let count_u32 = u32::try_from(count).expect("count");
    let base_m = total_members / count_u32;
    let rem = total_members % count_u32;
    let q_len_u16 = u16::try_from(query_len).expect("len");
    (0..count)
        .map(|i| {
            let idx_u32 = u32::try_from(i).expect("idx");
            super::TransitiveClusterHit {
                cluster_id: ClusterId::new(idx_u32).expect("valid cid"),
                centroid_seq_id: SeqId::new(idx_u32).expect("valid sid"),
                alignment_score: 100,
                bit_score: 50.0,
                e_value: 1e-10,
                pct_id_to_query: 30,
                pct_id_aligned: 30,
                core_pct_id: 30,
                cov_query: 80,
                cov_target: 80,
                query_span: ConstructSpan1::from_raw_1based(1, q_len_u16).expect("span"),
                centroid_span: CentroidColSpan1::from_raw_1based(1, q_len_u16).expect("cspan"),
                centroid_len: q_len_u16,
                member_count: base_m + u32::from(idx_u32 < rem),
                aln_len: u32::from(q_len_u16),
                matches_1d: 20,
                mismatches_1d: 20,
                gap_opens: 0,
                cigar: String::new(),
                query_to_centroid: delta.clone(),
            }
        })
        .collect()
}

#[test]
fn orphan_a2_sparse_member_and_bridged_seed_boundaries() -> anyhow::Result<()> {
    use super::dp_refine::OrphanFallbackPolicy;
    use super::{HomologSearchContext, HomologSearchParams, SeedCentroidEntry};
    use pvault_core::search::{CompositionBiasMode, HomologSearchPassMode};
    use pvault_core::types::{DeltaOp, SequenceDelta};
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;

    let (query, _) = make_zero_syncmer_twilight_pair(true);
    let base_params = HomologSearchParams {
        min_pct_id: 20,
        comp_bias: CompositionBiasMode::LocalSlidingWindow20,
        pass_mode: HomologSearchPassMode::TwoPassForced,
        ..HomologSearchParams::default()
    };
    let bounds = base_params.resolved_centroid_len_bounds(query.len());
    let tmp_deep = tempfile::tempdir()?;
    let vault_deep = build_orphan_a2_test_vault(tmp_deep.path(), &vec![query.clone(); 32], &[])?;
    let reader_deep = VaultReader::open(LocalMmapStorage::open(&vault_deep)?)?;
    let delta = SequenceDelta {
        start_pos: 0,
        ops: vec![DeltaOp::Match {
            len: std::num::NonZeroU16::new(u16::try_from(query.len()).expect("len")).expect("nz"),
        }],
    };
    let make_seed = |member_count: u32| SeedCentroidEntry {
        residues: query.clone(),
        query_to_centroid: delta.clone(),
        pct_id_aligned: 100,
        member_count,
    };

    for mode in [
        HomologSearchPassMode::TwoPassForced,
        HomologSearchPassMode::ThreePassIterative,
    ] {
        let eval = |ext_seeds: &[SeedCentroidEntry], hit_count: usize, local_members: u32| {
            let p = HomologSearchParams {
                pass_mode: mode,
                external_seed_centroids: ext_seeds,
                ..base_params.clone()
            };
            let ctx = HomologSearchContext::new_with_bounds_and_full_len(
                &reader_deep,
                &query,
                &p,
                bounds,
                query.len(),
            );
            let hits = make_synthetic_orphan_hits(query.len(), &delta, hit_count, local_members);
            ctx.should_run_orphan_centroid_scan(&hits, OrphanFallbackPolicy::Enabled)
        };
        assert!(eval(&[], 32, 2_999));
        assert!(!eval(&[], 32, 3_000));
        assert!(eval(&[], 255, 255));
        assert!(!eval(&[], 256, 256));
        assert!(!eval(&[make_seed(1_500), make_seed(1_500)], 32, 64));
        assert!(eval(&[make_seed(1_467), make_seed(1_467)], 32, 65));
    }
    Ok(())
}

#[test]
fn orphan_a2_zero_false_positives_on_synthetic_orphans() -> anyhow::Result<()> {
    use super::HomologSearchParams;
    use super::dp_refine::{OrphanFallbackPolicy, run_window_homolog_search_with_stats};
    use pvault_core::search::{CompositionBiasMode, HomologSearchPassMode};
    use pvault_core::types::Residue;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;

    let (_, h_strong) = make_zero_syncmer_twilight_pair(true);
    let tmp = tempfile::tempdir()?;
    let vault_path = build_orphan_a2_test_vault(tmp.path(), std::slice::from_ref(&h_strong), &[])?;
    let reader = VaultReader::open(LocalMmapStorage::open(&vault_path)?)?;

    // Synthetic orphans (`SYN_ORPHAN_*` 30 aa & 100 aa) yield 0 false positives under TwoPassForced & ThreePassIterative.
    let syn_orphan_30: Vec<Residue> = b"MDEKRSTVWYACDEFGHIKLMNPQRSTVWY"
        .iter()
        .map(|&b| Residue::from_ascii(b).expect("valid aa"))
        .collect();
    let syn_orphan_100 = make_random_decoy_seq(0xDEAD_BEEF_9999, 100);
    for orphan_q in [&syn_orphan_30, &syn_orphan_100] {
        for pass_mode in [
            HomologSearchPassMode::TwoPassForced,
            HomologSearchPassMode::ThreePassIterative,
        ] {
            let p = HomologSearchParams {
                min_pct_id: 20,
                comp_bias: CompositionBiasMode::LocalSlidingWindow20,
                pass_mode,
                ..HomologSearchParams::default()
            };
            let (orphan_hits, stats) = run_window_homolog_search_with_stats(
                &reader,
                orphan_q,
                &p,
                p.resolved_centroid_len_bounds(orphan_q.len()),
                orphan_q.len(),
                OrphanFallbackPolicy::Enabled,
            );
            assert!(
                orphan_hits.is_empty(),
                "synthetic orphan (len={}, mode={pass_mode:?}) must yield 0 false positives (stats={stats:?}, first_hit={:?})",
                orphan_q.len(),
                orphan_hits.first().map(|h| (
                    h.cluster_id.get(),
                    h.alignment_score,
                    h.e_value,
                    h.pct_id_aligned,
                    h.cov_query,
                    h.cov_target
                ))
            );
        }
    }
    Ok(())
}

#[test]
fn test_explicit_cid_pin_fails_closed_without_unpinned_fallback() -> anyhow::Result<()> {
    use super::VaultSearchExt;
    use pvault_core::search::HomologSearchPassMode;
    use pvault_core::types::{ClusterId, Residue};
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;

    let query: Vec<Residue> = b"MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQQIAAALEHHHHHH"
        .iter()
        .map(|&b| Residue::from_ascii(b).expect("aa"))
        .collect();
    let tiny: Vec<Residue> = b"ACDE"
        .iter()
        .map(|&b| Residue::from_ascii(b).expect("aa"))
        .collect();
    let tmp = tempfile::tempdir()?;
    let vault_path = build_large_gate_test_vault(tmp.path(), &tiny, &query)?;
    let reader = VaultReader::open(LocalMmapStorage::open(&vault_path)?)?;

    // Unpinned search finds the exact cluster #1.
    let unpinned = reader.search_audit_homologous_clusters(
        &query,
        None,
        HomologSearchPassMode::TwoPassAdaptive,
        None,
    );
    assert!(
        unpinned.iter().any(|h| h.cluster_id.get() == 1),
        "unpinned search must discover exact cluster #1"
    );

    // Explicit pin to out-of-range or unrelated cluster MUST fail closed without falling
    // through to unpinned vault discovery (`INV-AUDIT-ADT-TRUST-3`).
    for bad_cid in [2u32, 9999u32] {
        let hits = reader.search_audit_homologous_clusters(
            &query,
            Some(ClusterId::new(bad_cid).expect("valid cluster id")),
            HomologSearchPassMode::TwoPassAdaptive,
            None,
        );
        assert!(
            hits.iter().all(|h| h.cluster_id.get() == bad_cid),
            "explicit_cid={bad_cid} must never fall back to another cluster (got {hits:?})"
        );
    }
    Ok(())
}

fn make_excised_host_cluster_sto(
    ac: &str,
    acc: &str,
    seq: &[pvault_core::types::Residue],
    extra_members: &[(&str, Vec<pvault_core::types::Residue>)],
) -> String {
    use std::fmt::Write as _;
    let seq_str: String = seq.iter().map(|r| r.to_ascii_upper() as char).collect();
    let mut sto = format!(
        "# STOCKHOLM 1.0\n#=GF ID {ac}\n#=GF AC {ac}.1\n{acc}/1-{} {seq_str}\n",
        seq.len()
    );
    for (m_acc, m_seq) in extra_members {
        let m_str: String = m_seq.iter().map(|r| r.to_ascii_upper() as char).collect();
        let _ = writeln!(sto, "{m_acc}/1-{} {m_str}", m_seq.len());
    }
    sto.push_str("//\n");
    sto
}

fn build_excised_host_fixture(
    dir: &std::path::Path,
) -> anyhow::Result<(
    Vec<pvault_core::types::Residue>,
    Vec<pvault_core::types::Residue>,
    std::path::PathBuf,
)> {
    use pvault_core::types::{Residue, TopologyMode};
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use std::io::Cursor;

    let query = make_random_decoy_seq(0x1111_2222_3333_4444, 75);
    let flank_n = make_random_decoy_seq(0xAAAA_0001_0002_0003, 200);
    let flank_c = make_random_decoy_seq(0xBBBB_0004_0005_0006, 225);

    let mut host1 = Vec::with_capacity(500);
    host1.extend_from_slice(&flank_n);
    host1.extend_from_slice(&query);
    host1.extend_from_slice(&flank_c);

    let alt_n = make_random_decoy_seq(0xCCCC_1001_1002_1003, 200);
    let alt_c = make_random_decoy_seq(0xDDDD_2004_2005_2006, 225);
    let mut homolog_dom = query.clone();
    for (idx, r) in homolog_dom.iter_mut().enumerate() {
        if idx % 2 == 1 {
            let next = (r.as_u8() + 1) % 20;
            *r = Residue::from_u8(next).expect("canonical residue");
        }
    }
    let mut host2 = Vec::with_capacity(500);
    host2.extend_from_slice(&alt_n);
    host2.extend_from_slice(&homolog_dom);
    host2.extend_from_slice(&alt_c);

    let unrelated_core = make_random_decoy_seq(0xEEEE_9999_8888_7777, 75);
    let mut flank_decoy = Vec::with_capacity(500);
    flank_decoy.extend_from_slice(&flank_n);
    flank_decoy.extend_from_slice(&unrelated_core);
    flank_decoy.extend_from_slice(&flank_c);

    let sponge = make_random_decoy_seq(0x5555_6666_7777_8888, 1_000);
    let sto = [
        make_excised_host_cluster_sto("PF_H1", "HOST1", &host1, &[]),
        make_excised_host_cluster_sto("PF_H2", "HOST2", &host2, &[]),
        make_excised_host_cluster_sto("PF_DF", "FLANK_DECOY", &flank_decoy, &[]),
        make_excised_host_cluster_sto("PF_SP", "SPONGE1K", &sponge, &[]),
    ]
    .concat();
    let vault_path = dir.join("excised_hosts.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    writer.finish(&vault_path)?;
    Ok((query, flank_n, vault_path))
}

#[test]
fn excised_host_containment_rescues_multidomain_host_slices_seed_syncmers_and_rejects_sponge()
-> anyhow::Result<()> {
    use super::prefilter::aligned_target_slice_for_syncmers;
    use super::{
        CentroidLengthPolicy, ExcisedHostContainmentConfig, HomologSearchParams, VaultSearchExt,
    };
    use pvault_core::search::{
        CompositionBiasMode, HomologSearchPassMode, extract_open_syncmers_residues,
    };
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;

    let tmp = tempfile::tempdir()?;
    let (query, flank_n, vault_path) = build_excised_host_fixture(tmp.path())?;
    let reader = VaultReader::open(LocalMmapStorage::open(&vault_path)?)?;

    // StrictNativeBounds caps at 2*75 = 150 aa, so 500-aa hosts are excluded when explicit bounds apply.
    let strict_explicit = HomologSearchParams {
        min_pct_id: 20,
        comp_bias: CompositionBiasMode::LocalSlidingWindow20,
        pass_mode: HomologSearchPassMode::TwoPassForced,
        centroid_len_policy: CentroidLengthPolicy::ExplicitBounds {
            min_len: 30,
            max_len: 150,
        },
        ..HomologSearchParams::default()
    };
    assert!(
        reader
            .search_homologous_clusters_with_params(&query, &strict_explicit)
            .is_empty(),
        "Native [30..150] bounds must miss 500-aa multi-domain hosts"
    );

    // AdaptiveExcisedHostContainment rescues HOST1 (Pass-1b) & HOST2 (Pass-2), rejecting decoys.
    let adaptive_params = HomologSearchParams {
        min_pct_id: 20,
        comp_bias: CompositionBiasMode::LocalSlidingWindow20,
        pass_mode: HomologSearchPassMode::TwoPassForced,
        centroid_len_policy: CentroidLengthPolicy::AdaptiveExcisedHostContainment(
            ExcisedHostContainmentConfig::COLABFOLD_DEFAULT,
        ),
        ..HomologSearchParams::default()
    };
    let hits = reader.search_homologous_clusters_with_params(&query, &adaptive_params);
    let hit_accs: Vec<String> = hits
        .iter()
        .map(|h| {
            reader
                .metadata()
                .get_accession(h.centroid_seq_id)
                .expect("acc")
        })
        .collect();
    let has_prefix = |p: &str| hit_accs.iter().any(|a| a.starts_with(p));
    assert!(
        has_prefix("HOST1"),
        "Pass-1b must rescue HOST1 (got {hit_accs:?})"
    );
    assert!(
        has_prefix("HOST2"),
        "Pass-2 must discover divergent HOST2 (got {hit_accs:?})"
    );
    assert!(
        !has_prefix("FLANK_DECOY"),
        "Flanking-domain decoy must be rejected (got {hit_accs:?})"
    );
    assert!(
        !has_prefix("SPONGE1K"),
        "Random 1,000-aa sponge decoy must be rejected (got {hit_accs:?})"
    );

    let h1_hit = hits
        .iter()
        .find(|h| {
            reader
                .metadata()
                .get_accession(h.centroid_seq_id)
                .is_ok_and(|a| a.starts_with("HOST1"))
        })
        .expect("HOST1 hit");
    let seeds = reader.extract_seed_centroids(&query, std::slice::from_ref(h1_hit), 1);
    let sliced = aligned_target_slice_for_syncmers(&seeds[0], 150);
    assert_eq!(
        sliced.len(),
        91,
        "75-aa aligned domain + ±8 aa margin must slice 500-aa host to 91 aa"
    );
    let mut sliced_buckets = Vec::new();
    let mut distal_flank_buckets = Vec::new();
    extract_open_syncmers_residues(sliced, &mut sliced_buckets);
    extract_open_syncmers_residues(&flank_n[..150], &mut distal_flank_buckets);
    assert!(
        sliced_buckets
            .iter()
            .all(|b| !distal_flank_buckets.contains(b)),
        "Aligned-span seed slice must not emit syncmers from distal N-terminal flanking domain"
    );
    Ok(())
}

#[test]
fn excised_host_containment_enforces_pass2_evalue_and_simd_floor_on_widened_hosts()
-> anyhow::Result<()> {
    use super::prefilter::TwilightAcceptancePolicy;
    use super::{
        CentroidLengthPolicy, EXCISED_HOST_MAX_E_VALUE, ExcisedHostContainmentConfig,
        HomologSearchContext, HomologSearchParams,
    };
    use pvault_core::search::{
        CompositionBiasMode, HomologSearchPassMode, KarlinAltschulStats,
        min_raw_score_for_e_value_with_num_seqs,
    };
    use pvault_core::types::TopologyMode;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use std::io::Cursor;

    let query = make_random_decoy_seq(0x4242_1337_0001_0002, 65);
    let sto = make_excised_host_cluster_sto("PF_Q", "Q0", &query, &[]);
    let tmp = tempfile::tempdir()?;
    let vault_path = tmp.path().join("ev_gate.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    writer.finish(&vault_path)?;
    let reader = VaultReader::open(LocalMmapStorage::open(&vault_path)?)?;

    let params = HomologSearchParams {
        min_pct_id: 20,
        max_e_value: None,
        comp_bias: CompositionBiasMode::LocalSlidingWindow20,
        pass_mode: HomologSearchPassMode::TwoPassForced,
        centroid_len_policy: CentroidLengthPolicy::AdaptiveExcisedHostContainment(
            ExcisedHostContainmentConfig::COLABFOLD_DEFAULT,
        ),
        ..HomologSearchParams::default()
    };
    let mut ctx = HomologSearchContext::new(&reader, &query, &params);
    // Simulate production UniRef30 DB scale (20M centroids, 7B residues) to verify SIMD score floor.
    ctx.db_num_seqs = 20_000_000;
    ctx.db_total_residues = 7_000_000_000;
    ctx.set_host_containment_window(
        ctx.native_max_centroid_len.saturating_add(1),
        ExcisedHostContainmentConfig::COLABFOLD_DEFAULT.max_host_len,
        ExcisedHostContainmentConfig::COLABFOLD_DEFAULT,
    );

    let expected_floor = min_raw_score_for_e_value_with_num_seqs(
        ctx.full_query_len_u16,
        1_000,
        ctx.db_total_residues,
        ctx.db_num_seqs,
        EXCISED_HOST_MAX_E_VALUE,
    )
    .max(1);
    let min_len_scaled_score = i32::from(ctx.full_query_len_u16 / 3).max(28);
    assert!(
        expected_floor > min_len_scaled_score,
        "sanity check: ev_floor(1e-2)={expected_floor} must exceed min_len_scaled_score={min_len_scaled_score}"
    );
    let ev_policy = ctx.evalue_policy();
    assert_eq!(
        ev_policy.prefilter_min_half_bits(
            super::evalue_policy::SearchEValueStage::Pass2Pssm(
                TwilightAcceptancePolicy::PssmShortlistFloor
            ),
            1_000,
        ),
        expected_floor,
        "Pass2EValuePolicy must enforce ev_floor(1e-2) without min_len_scaled_score clamping on widened hosts"
    );
    assert_eq!(
        ev_policy.prefilter_min_half_bits(
            super::evalue_policy::SearchEValueStage::Pass1Blosum62,
            1_000,
        ),
        expected_floor,
        "Pass2EValuePolicy must enforce ev_floor(1e-2) on widened hosts"
    );

    // High-coverage, >= 0.45 bits/col candidate on 1,000-aa host with E = 0.05 > 1e-2 MUST be rejected.
    let bad_ev_ka = KarlinAltschulStats {
        raw_score: 70,
        bit_score: 35.0,
        e_value: 0.05,
    };
    assert!(
        !ctx.passes_host_containment_gate(1_000, 70, 50, bad_ev_ka),
        "Widened 1,000-aa host with E=0.05 > 1e-2 must be rejected even when max_e_value is None"
    );
    let good_ev_ka = KarlinAltschulStats {
        raw_score: 70,
        bit_score: 35.0,
        e_value: 1e-3,
    };
    assert!(
        ctx.passes_host_containment_gate(1_000, 70, 50, good_ev_ka),
        "Widened 1,000-aa host meeting cov>=50, bits/col>=0.45, E<=1e-2 must be admitted"
    );
    assert!(
        !ctx.passes_host_containment_gate(1_000, 70, 0, good_ev_ka),
        "Zero aligned columns must fail closed"
    );
    Ok(())
}

#[test]
fn excised_host_containment_verified_twilight_clause_enforces_monotonic_evalue_and_density_floor()
-> anyhow::Result<()> {
    use super::{
        CentroidLengthPolicy, ExcisedHostContainmentConfig, HomologSearchContext,
        HomologSearchParams,
    };
    use pvault_core::search::{
        CompositionBiasMode, EValueThreshold, HomologSearchPassMode, KarlinAltschulStats,
    };
    use pvault_core::types::TopologyMode;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use std::io::Cursor;

    let query = make_random_decoy_seq(0xA55A_1234_5678_9ABC, 121);
    let sto = make_excised_host_cluster_sto("PF_TWILIGHT", "seq1", &query, &[]);
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("host_twilight.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    writer.finish(&path)?;
    let reader = VaultReader::open(LocalMmapStorage::open(&path)?)?;

    let params = HomologSearchParams {
        min_pct_id: 20,
        max_e_value: None,
        comp_bias: CompositionBiasMode::LocalSlidingWindow20,
        pass_mode: HomologSearchPassMode::TwoPassForced,
        centroid_len_policy: CentroidLengthPolicy::AdaptiveExcisedHostContainment(
            ExcisedHostContainmentConfig::COLABFOLD_DEFAULT,
        ),
        ..HomologSearchParams::default()
    };
    let mut ctx = HomologSearchContext::new(&reader, &query, &params);
    ctx.set_host_containment_window(
        ctx.native_max_centroid_len.saturating_add(1),
        ExcisedHostContainmentConfig::COLABFOLD_DEFAULT.max_host_len,
        ExcisedHostContainmentConfig::COLABFOLD_DEFAULT,
    );

    let verified_twilight_ka = KarlinAltschulStats {
        raw_score: 110,
        bit_score: 46.38,
        e_value: 2.48e-4,
    };
    assert!(
        ctx.passes_host_containment_gate(939, 96, 121, verified_twilight_ka),
        "Statistically verified twilight host hit (E <= 1e-3, bits/col >= 0.25, cov >= 50%) must pass"
    );
    let marginal_low_density_ka = KarlinAltschulStats {
        raw_score: 85,
        bit_score: 42.35,
        e_value: 5e-3,
    };
    assert!(
        ctx.passes_host_containment_gate(939, 90, 121, marginal_low_density_ka),
        "TwoPassForced verified host hit (E <= 1e-2, bits/col = 0.35 >= 0.25 BLOSUM30 floor, cov >= 50%) must pass"
    );
    let adaptive_params = HomologSearchParams {
        pass_mode: HomologSearchPassMode::TwoPassAdaptive,
        ..params.clone()
    };
    let mut adaptive_ctx = HomologSearchContext::new(&reader, &query, &adaptive_params);
    adaptive_ctx.set_host_containment_window(
        adaptive_ctx.native_max_centroid_len.saturating_add(1),
        ExcisedHostContainmentConfig::COLABFOLD_DEFAULT.max_host_len,
        ExcisedHostContainmentConfig::COLABFOLD_DEFAULT,
    );
    assert!(
        !adaptive_ctx.passes_host_containment_gate(939, 90, 121, marginal_low_density_ka),
        "TwoPassAdaptive marginal 1e-3 < E <= 1e-2 hit below 0.45 bits/col must remain rejected"
    );
    let flat_sponge_ka = KarlinAltschulStats {
        raw_score: 120,
        bit_score: 60.0,
        e_value: 1e-10,
    };
    assert!(
        !ctx.passes_host_containment_gate(1_500, 90, 300, flat_sponge_ka),
        "Low-density (< 0.25 bits/col) sponge on long domain must remain rejected"
    );

    let mut strict_params = params.clone();
    strict_params.max_e_value = Some(EValueThreshold::new(1e-8).expect("ev"));
    let mut strict_ctx = HomologSearchContext::new(&reader, &query, &strict_params);
    strict_ctx.set_host_containment_window(
        strict_ctx.native_max_centroid_len.saturating_add(1),
        ExcisedHostContainmentConfig::COLABFOLD_DEFAULT.max_host_len,
        ExcisedHostContainmentConfig::COLABFOLD_DEFAULT,
    );
    assert!(
        !strict_ctx.passes_host_containment_gate(939, 96, 121, verified_twilight_ka),
        "Caller max_e_value=1e-8 must monotonically reject E=1.09e-6 verified-twilight host hit"
    );
    Ok(())
}

#[test]
fn excised_host_containment_modular_domain_unconditional_forced_vs_adaptive() -> anyhow::Result<()>
{
    use super::{
        CentroidLengthPolicy, ExcisedHostContainmentConfig, HomologSearchContext,
        HomologSearchParams,
    };
    use pvault_core::search::{CompositionBiasMode, HomologSearchPassMode};
    use pvault_core::types::TopologyMode;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use std::io::Cursor;

    let query = make_random_decoy_seq(0xA55A_1234_5678_9ABC, 121);
    let sto = make_excised_host_cluster_sto("PF_MODULAR", "seq1", &query, &[]);
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("modular_domain.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    writer.finish(&path)?;
    let reader = VaultReader::open(LocalMmapStorage::open(&path)?)?;

    let dense_native_hits: Vec<_> = (0..80u32)
        .map(|cid| {
            let mut h = mk_pass3_full_match_hit(cid, 121, 1e-8, 300);
            h.member_count = 100;
            h
        })
        .collect();
    let forced = HomologSearchParams {
        min_pct_id: 20,
        comp_bias: CompositionBiasMode::LocalSlidingWindow20,
        pass_mode: HomologSearchPassMode::TwoPassForced,
        centroid_len_policy: CentroidLengthPolicy::AdaptiveExcisedHostContainment(
            ExcisedHostContainmentConfig::COLABFOLD_DEFAULT,
        ),
        ..HomologSearchParams::default()
    };
    let adaptive = HomologSearchParams {
        pass_mode: HomologSearchPassMode::TwoPassAdaptive,
        ..forced.clone()
    };
    assert!(
        HomologSearchContext::new(&reader, &query, &forced)
            .eligible_host_containment_config(&dense_native_hits)
            .is_some(),
        "TwoPassForced modular domain (L <= 256) must remain eligible for disjoint Phase-B host containment"
    );
    assert!(
        HomologSearchContext::new(&reader, &query, &adaptive)
            .eligible_host_containment_config(&dense_native_hits)
            .is_none(),
        "TwoPassAdaptive must remain strictly sparse-gated on dense native hits"
    );
    Ok(())
}

#[test]
fn excised_host_containment_zero_overhead_guards_on_domain_slice_and_long_queries()
-> anyhow::Result<()> {
    use super::{
        CentroidLengthPolicy, ExcisedHostContainmentConfig, HomologSearchContext,
        HomologSearchParams, VaultSearchExt,
    };
    use pvault_core::search::{CompositionBiasMode, HomologSearchPassMode};
    use pvault_core::types::{TopologyMode, VaultEntityKind};
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use std::io::Cursor;

    let query = make_random_decoy_seq(0x9001_9002_9003_9004, 75);
    let mut host = make_random_decoy_seq(0x8001_8002_8003_8004, 200);
    host.extend_from_slice(&query);
    host.extend_from_slice(&make_random_decoy_seq(0x7001_7002_7003_7004, 225));

    let sto_dom = make_excised_host_cluster_sto("PF_D1", "DOM_HOST", &host, &[]);
    let tmp = tempfile::tempdir()?;
    let dom_path = tmp.path().join("domain_slice.pvault");
    let mut dom_writer =
        VaultWriter::new(TopologyMode::Monolithic).with_entity_kind(VaultEntityKind::DomainSlice);
    parse_stockholm_stream(Cursor::new(sto_dom.as_bytes()), |c| {
        dom_writer.add_cluster(c)
    })?;
    dom_writer.finish(&dom_path)?;
    let dom_reader = VaultReader::open(LocalMmapStorage::open(&dom_path)?)?;
    let adaptive = HomologSearchParams {
        min_pct_id: 20,
        comp_bias: CompositionBiasMode::LocalSlidingWindow20,
        pass_mode: HomologSearchPassMode::SinglePassFast,
        centroid_len_policy: CentroidLengthPolicy::AdaptiveExcisedHostContainment(
            ExcisedHostContainmentConfig::COLABFOLD_DEFAULT,
        ),
        ..HomologSearchParams::default()
    };
    assert!(
        HomologSearchContext::new(&dom_reader, &query, &adaptive)
            .eligible_host_containment_config(&[])
            .is_none(),
        "DomainSlice vault must be ineligible under FullLengthProteinOnly"
    );
    assert!(
        dom_reader
            .search_homologous_clusters_with_params(&query, &adaptive)
            .is_empty(),
        "DomainSlice vault must not trigger Pass-1b host expansion"
    );

    let mid_q = make_random_decoy_seq(0x1234_5678_9ABC_DEF0, 180);
    let max_q = make_random_decoy_seq(0x5678_9ABC_DEF0_1234, 2_048);
    let full_path = tmp.path().join("full_guards.pvault");
    let mut full_writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto_dom.as_bytes()), |c| {
        full_writer.add_cluster(c)
    })?;
    full_writer.finish(&full_path)?;
    let full_reader = VaultReader::open(LocalMmapStorage::open(&full_path)?)?;
    assert!(
        HomologSearchContext::new(&full_reader, &mid_q, &adaptive)
            .eligible_host_containment_config(&[])
            .is_some(),
        "L=180 excised domain (native_max=360 < 4096) must be eligible when sparse"
    );
    assert!(
        HomologSearchContext::new(&full_reader, &max_q, &adaptive)
            .eligible_host_containment_config(&[])
            .is_none(),
        "L=2048 (native_max=4096 == max_host_len) has empty widened window and must be ineligible"
    );
    let sub_ctx = HomologSearchContext::new_with_bounds_and_full_len(
        &full_reader,
        &query[..60],
        &adaptive,
        (24, 120),
        75,
    );
    assert!(sub_ctx.eligible_host_containment_config(&[]).is_none());
    Ok(())
}

#[test]
fn excised_host_containment_small_vault_disjointness_and_audit_singleton_rescue()
-> anyhow::Result<()> {
    use super::VaultSearchExt;
    use pvault_core::search::HomologSearchPassMode;
    use pvault_core::types::TopologyMode;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use std::io::Cursor;

    let query = make_random_decoy_seq(0x9001_9002_9003_9004, 75);
    let mut host = make_random_decoy_seq(0x8001_8002_8003_8004, 200);
    host.extend_from_slice(&query);
    host.extend_from_slice(&make_random_decoy_seq(0x7001_7002_7003_7004, 225));

    let sto_full = [
        make_excised_host_cluster_sto("PF_FRAG", "NAT_SINGLETON", &query, &[]),
        make_excised_host_cluster_sto("PF_PARENT", "HOST_PARENT", &host, &[]),
    ]
    .concat();
    let tmp = tempfile::tempdir()?;
    let full_path = tmp.path().join("audit_rescue.pvault");
    let mut full_writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto_full.as_bytes()), |c| {
        full_writer.add_cluster(c)
    })?;
    full_writer.finish(&full_path)?;
    let full_reader = VaultReader::open(LocalMmapStorage::open(&full_path)?)?;

    let audit_hits = full_reader.search_audit_homologous_clusters(
        &query,
        None,
        HomologSearchPassMode::SinglePassFast,
        None,
    );
    let mut cids: Vec<u32> = audit_hits.iter().map(|h| h.cluster_id.get()).collect();
    let raw_len = cids.len();
    cids.sort_unstable();
    cids.dedup();
    assert_eq!(
        cids.len(),
        raw_len,
        "Pass-1 + Pass-1b must yield 0 duplicate cluster IDs"
    );
    let hit_accs: Vec<String> = audit_hits
        .iter()
        .map(|h| {
            full_reader
                .metadata()
                .get_accession(h.centroid_seq_id)
                .expect("acc")
        })
        .collect();
    assert!(
        hit_accs[0].starts_with("NAT_SINGLETON"),
        "Bidirectional native-length parent must remain ranked first under AuditBidirectional (got {hit_accs:?})"
    );
    assert!(
        hit_accs.iter().any(|a| a.starts_with("HOST_PARENT")),
        "Audit search must not starve Pass-1b host rescue on a singleton native fragment (got {hit_accs:?})"
    );
    Ok(())
}

#[test]
fn excised_host_containment_rescues_177_and_300aa_domains_with_monotonic_dp_budget()
-> anyhow::Result<()> {
    use super::{
        CentroidLengthPolicy, ExcisedHostContainmentConfig, HomologSearchParams, VaultSearchExt,
    };
    use pvault_core::search::{CompositionBiasMode, HomologSearchPassMode};
    use pvault_core::types::TopologyMode;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use std::io::Cursor;

    // 1. 177 aa excised domain (like 5GPY_A) embedded in 439 aa host + 300 aa domain in 900 aa host
    let q177 = make_random_decoy_seq(0x5691_A001_5691_A002, 177);
    let mut host439 = make_random_decoy_seq(0x5691_B001_5691_B002, 130);
    host439.extend_from_slice(&q177);
    host439.extend_from_slice(&make_random_decoy_seq(0x5691_C001_5691_C002, 132));
    assert_eq!(host439.len(), 439);

    let q300 = make_random_decoy_seq(0x3000_A001_3000_A002, 300);
    let mut host900 = make_random_decoy_seq(0x3000_B001_3000_B002, 300);
    host900.extend_from_slice(&q300);
    host900.extend_from_slice(&make_random_decoy_seq(0x3000_C001_3000_C002, 300));
    assert_eq!(host900.len(), 900);

    let sto = [
        make_excised_host_cluster_sto("PF_H439", "TFIIE_HOST439", &host439, &[]),
        make_excised_host_cluster_sto("PF_H900", "KINASE_HOST900", &host900, &[]),
    ]
    .concat();
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("excised_177_300.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    writer.finish(&path)?;
    let reader = VaultReader::open(LocalMmapStorage::open(&path)?)?;

    let adaptive = HomologSearchParams {
        min_pct_id: 20,
        comp_bias: CompositionBiasMode::LocalSlidingWindow20,
        pass_mode: HomologSearchPassMode::SinglePassFast,
        centroid_len_policy: CentroidLengthPolicy::AdaptiveExcisedHostContainment(
            ExcisedHostContainmentConfig::COLABFOLD_DEFAULT,
        ),
        ..HomologSearchParams::default()
    };
    let hits177 = reader.search_homologous_clusters_with_params(&q177, &adaptive);
    assert_eq!(
        hits177.len(),
        1,
        "177 aa excised domain must rescue 439 aa host"
    );
    assert_eq!(hits177[0].centroid_len, 439);

    let hits300 = reader.search_homologous_clusters_with_params(&q300, &adaptive);
    assert_eq!(
        hits300.len(),
        1,
        "300 aa excised domain must rescue 900 aa host"
    );
    assert_eq!(hits300[0].centroid_len, 900);

    // 2. Dense 177 aa family pays zero widened pass (host_439 excluded when native hits >= trigger)
    let mut dense_sto = make_excised_host_cluster_sto("PF_H439", "TFIIE_HOST439", &host439, &[]);
    let extra_names: Vec<String> = (0..18).map(|m| format!("MEM_{m}")).collect();
    let extra_members: Vec<(&str, Vec<pvault_core::types::Residue>)> = extra_names
        .iter()
        .map(|name| (name.as_str(), q177.clone()))
        .collect();
    for idx in 0..16 {
        dense_sto.push_str(&make_excised_host_cluster_sto(
            &format!("PF_N{idx}"),
            &format!("NAT177_{idx}"),
            &q177,
            &extra_members,
        ));
    }
    let dense_path = tmp.path().join("dense_177.pvault");
    let mut dense_writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(dense_sto.as_bytes()), |c| {
        dense_writer.add_cluster(c)
    })?;
    dense_writer.finish(&dense_path)?;
    let dense_reader = VaultReader::open(LocalMmapStorage::open(&dense_path)?)?;
    let dense_params = HomologSearchParams {
        centroid_len_policy: CentroidLengthPolicy::AdaptiveExcisedHostContainment(
            ExcisedHostContainmentConfig::DISCOVERY_AND_AUDIT_DEFAULT,
        ),
        ..adaptive
    };
    let dense_hits = dense_reader.search_homologous_clusters_with_params(&q177, &dense_params);
    assert!(
        dense_hits.iter().all(|h| h.centroid_len == 177),
        "dense 177 aa family must not pay widened Pass-1b host containment"
    );
    Ok(())
}

#[test]
fn widened_host_shortlist_cap_is_monotonic_and_respects_lane_factor() {
    use super::{
        HostShortlistBudget, SHORTLIST_CAP_SINGLE_PASS, SHORTLIST_CAP_SPARSE_QUERY,
        SHORTLIST_CAP_TWO_PASS, WIDENED_HOST_PASS1_CELL_BUDGET,
        WIDENED_HOST_PASS2_SPARSE_CELL_BUDGET, widened_host_shortlist_cap,
    };
    use pvault_core::search::homolog_centroid_len_bounds;

    let mut prev_p1 = usize::MAX;
    let mut prev_p2 = usize::MAX;
    for q_len in [100usize, 177, 300, 600, 1_024, 1_025, 1_500, 2_047] {
        let native_max = homolog_centroid_len_bounds(q_len).1;
        let cap_p1 = widened_host_shortlist_cap(HostShortlistBudget {
            query_len: q_len,
            native_max_centroid_len: native_max,
            max_host_len: 4_096,
            cell_budget: WIDENED_HOST_PASS1_CELL_BUDGET,
            min_cap: SHORTLIST_CAP_SINGLE_PASS,
            native_cap: SHORTLIST_CAP_TWO_PASS,
        });
        let cap_p2 = widened_host_shortlist_cap(HostShortlistBudget {
            query_len: q_len,
            native_max_centroid_len: native_max,
            max_host_len: 4_096,
            cell_budget: WIDENED_HOST_PASS2_SPARSE_CELL_BUDGET,
            min_cap: 512,
            native_cap: SHORTLIST_CAP_SPARSE_QUERY,
        });
        assert!(cap_p1 <= prev_p1 && cap_p1 >= SHORTLIST_CAP_SINGLE_PASS);
        assert!(cap_p2 <= prev_p2 && cap_p2 >= 512);
        prev_p1 = cap_p1;
        prev_p2 = cap_p2;
    }
    assert!(prev_p1 <= 512 && prev_p2 <= 1_024);
}

#[test]
fn certify_primary_self_skip_fails_closed_on_seg20_homopolymer_and_multidomain_linker()
-> anyhow::Result<()> {
    use super::dp_refine::certify_primary_self_skip;
    use super::{HomologSearchContext, HomologSearchParams};
    use pvault_core::search::CompositionBiasMode;
    use pvault_core::types::{ClusterId, Residue, TopologyMode};
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use std::io::Cursor;

    let clean_globular = make_random_decoy_seq(0x1111_2222_3333_4444, 80);
    let homopolymer = vec![Residue::A; 45];
    let mut multidomain_linker = make_random_decoy_seq(0xAAAA_BBBB_CCCC_DDDD, 45);
    multidomain_linker.extend_from_slice(&[Residue::E; 28]);
    multidomain_linker.extend_from_slice(&make_random_decoy_seq(0xEEEE_FFFF_1234_5678, 45));

    let sto = [
        make_excised_host_cluster_sto("PF_CLEAN", "CLEAN_GLOB", &clean_globular, &[]),
        make_excised_host_cluster_sto("PF_POLY", "POLY_A", &homopolymer, &[]),
        make_excised_host_cluster_sto("PF_LINK", "DOM_POLY_DOM", &multidomain_linker, &[]),
    ]
    .concat();
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("self_skip_seg20.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    writer.finish(&path)?;
    let reader = VaultReader::open(LocalMmapStorage::open(&path)?)?;

    let biased_params = HomologSearchParams {
        comp_bias: CompositionBiasMode::LocalSlidingWindow20,
        ..HomologSearchParams::default()
    };

    let c0 = ClusterId::new(0).expect("cid 0");
    let c1 = ClusterId::new(1).expect("cid 1");
    let c2 = ClusterId::new(2).expect("cid 2");

    let ctx_clean = HomologSearchContext::new(&reader, &clean_globular, &biased_params);
    assert_eq!(
        certify_primary_self_skip(&ctx_clean, Some(c0), true),
        Some(c0),
        "clean globular anchor must certify primary self-skip"
    );

    let ctx_poly = HomologSearchContext::new(&reader, &homopolymer, &biased_params);
    assert_eq!(
        certify_primary_self_skip(&ctx_poly, Some(c1), true),
        None,
        "homopolymer anchor must fail closed in certify_primary_self_skip under SEG-20 masking"
    );

    let ctx_linker = HomologSearchContext::new(&reader, &multidomain_linker, &biased_params);
    assert_eq!(
        certify_primary_self_skip(&ctx_linker, Some(c2), true),
        None,
        "multi-domain anchor with internal SEG-20 poly-E linker must fail closed in certify_primary_self_skip"
    );
    Ok(())
}

fn mk_synthetic_cluster_hit(
    cid: u32,
    s1: u16,
    e1: u16,
    q_len: usize,
    members: u32,
) -> super::TransitiveClusterHit {
    use pvault_core::types::{CentroidColSpan1, ClusterId, ConstructSpan1, SeqId, SequenceDelta};
    let slen = e1 - s1 + 1;
    super::TransitiveClusterHit {
        cluster_id: ClusterId::new(cid).expect("cid"),
        centroid_seq_id: SeqId::new(cid + 1).expect("seq_id"),
        alignment_score: 200,
        bit_score: 80.0,
        e_value: 1e-12,
        pct_id_to_query: 60,
        pct_id_aligned: 60,
        core_pct_id: 60,
        cov_query: u8::try_from(((usize::from(slen) * 100) / q_len).min(100)).unwrap_or(100),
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
}

#[test]
fn finalize_multidomain_recalls_shallow_accessory_domain_despite_full_length_ortholog() {
    use super::HomologSearchParams;
    use super::dp_refine::{
        HitRankingOrder, MMSEQS_SEARCH_DIFF, finalize_multidomain_homolog_hits,
    };
    use pvault_core::search::HomologSearchPassMode;
    use pvault_core::types::Residue;
    use pvault_storage::backend::LocalMmapStorage;

    let query = vec![Residue::A; 400];

    // 1) TwoPassForced uses exact MMseqs2 filterresult --diff 1000 cluster units (weight = 1):
    //    - 100 full-length clusters + 1,000 distinct [201..=400] clusters => [1..=200] has 100 < 1,000
    //      clusters while [201..=400] has 1,100 >= 1,000 => triggers length-unconstrained sub-search.
    let mut hits = Vec::with_capacity(1_100);
    for cid in 1..=100u32 {
        hits.push(mk_synthetic_cluster_hit(cid, 1, 400, query.len(), 50));
    }
    for cid in 1_001..=2_000u32 {
        hits.push(mk_synthetic_cluster_hit(cid, 201, 400, query.len(), 1));
    }
    let forced_params = HomologSearchParams {
        pass_mode: HomologSearchPassMode::TwoPassForced,
        ..HomologSearchParams::default()
    };
    let mut searched_segments: Vec<(usize, u16)> = Vec::new();
    finalize_multidomain_homolog_hits::<LocalMmapStorage, _>(
        None,
        &query,
        &forced_params,
        (160, 800),
        HitRankingOrder::Standard,
        &mut hits,
        |sub_q, bounds| {
            searched_segments.push((sub_q.len(), bounds.0));
            vec![mk_synthetic_cluster_hit(9_999, 20, 90, query.len(), 5)]
        },
    );
    assert_eq!(searched_segments, vec![(200, 20)]);
    assert!(hits.iter().any(|h| h.cluster_id.get() == 9_999));

    for n_clusters in [MMSEQS_SEARCH_DIFF + 50, 300] {
        let mut uniform: Vec<_> = (1..=n_clusters)
            .map(|cid| mk_synthetic_cluster_hit(cid, 1, 400, query.len(), 2))
            .collect();
        let mut called = 0usize;
        finalize_multidomain_homolog_hits::<LocalMmapStorage, _>(
            None,
            &query,
            &forced_params,
            (160, 800),
            HitRankingOrder::Standard,
            &mut uniform,
            |_, _| {
                called += 1;
                Vec::new()
            },
        );
        assert_eq!(
            called, 0,
            "uniform single-domain query (clusters={n_clusters}) must incur zero sub-searches"
        );
    }
}

#[test]
fn finalize_multidomain_isolates_two_pass_adaptive_vep_from_cluster_unit_diff() {
    use super::HomologSearchParams;
    use super::dp_refine::{HitRankingOrder, finalize_multidomain_homolog_hits};
    use pvault_core::search::HomologSearchPassMode;
    use pvault_core::types::Residue;
    use pvault_storage::backend::LocalMmapStorage;

    let query = vec![Residue::A; 400];
    let raw_heavy_hits = vec![
        mk_synthetic_cluster_hit(1, 1, 400, query.len(), 100),
        mk_synthetic_cluster_hit(2, 201, 400, query.len(), 5_000),
    ];
    let forced_params = HomologSearchParams {
        pass_mode: HomologSearchPassMode::TwoPassForced,
        ..HomologSearchParams::default()
    };
    let mut forced_heavy = raw_heavy_hits.clone();
    let mut forced_called = 0usize;
    finalize_multidomain_homolog_hits::<LocalMmapStorage, _>(
        None,
        &query,
        &forced_params,
        (160, 800),
        HitRankingOrder::Standard,
        &mut forced_heavy,
        |_, _| {
            forced_called += 1;
            Vec::new()
        },
    );
    assert_eq!(
        forced_called, 0,
        "TwoPassForced must use cluster-unit --diff 1000 (2 clusters < 1,000 must not fire)"
    );

    let adaptive_params = HomologSearchParams {
        pass_mode: HomologSearchPassMode::TwoPassAdaptive,
        ..HomologSearchParams::default()
    };
    let mut adaptive_heavy = raw_heavy_hits;
    let mut adaptive_segments: Vec<(usize, u16)> = Vec::new();
    finalize_multidomain_homolog_hits::<LocalMmapStorage, _>(
        None,
        &query,
        &adaptive_params,
        (160, 800),
        HitRankingOrder::Standard,
        &mut adaptive_heavy,
        |sub_q, bounds| {
            adaptive_segments.push((sub_q.len(), bounds.0));
            Vec::new()
        },
    );
    assert_eq!(
        adaptive_segments,
        vec![(200, 20)],
        "TwoPassAdaptive must preserve strict legacy member-weighted VEP isolation"
    );

    // Frayed single-domain terminus (core=1,050 >= 1,000; N-term [1..=55] has 850 >= 1,050/2)
    // must NOT fire a spurious min_len=20 sub-search under TwoPassForced.
    let mut frayed = Vec::with_capacity(1_050);
    for cid in 1..=850u32 {
        frayed.push(mk_synthetic_cluster_hit(cid, 1, 400, query.len(), 2));
    }
    for cid in 851..=1_050u32 {
        frayed.push(mk_synthetic_cluster_hit(cid, 56, 400, query.len(), 2));
    }
    let mut frayed_called = 0usize;
    finalize_multidomain_homolog_hits::<LocalMmapStorage, _>(
        None,
        &query,
        &forced_params,
        (160, 800),
        HitRankingOrder::Standard,
        &mut frayed,
        |_, _| {
            frayed_called += 1;
            Vec::new()
        },
    );
    assert_eq!(
        frayed_called, 0,
        "Frayed single-domain terminus (850 >= max_depth/2) must not trigger spurious sub-search"
    );
}

fn build_synthetic_pass3_vault(
    dir: &std::path::Path,
    centroids: &[Vec<pvault_core::types::Residue>],
) -> anyhow::Result<std::path::PathBuf> {
    use pvault_core::types::TopologyMode;
    use pvault_storage::writer::VaultWriter;
    let path = dir.join("pass3_test.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    for (idx, seq) in centroids.iter().enumerate() {
        add_test_cluster(&mut writer, idx, seq.clone(), false)?;
    }
    writer.finish(&path)?;
    Ok(path)
}

fn mk_pass3_full_match_hit(
    cid: u32,
    q_len: u16,
    e_value: f64,
    score: i32,
) -> super::TransitiveClusterHit {
    use pvault_core::types::{
        CentroidColSpan1, ClusterId, ConstructSpan1, DeltaOp, SeqId, SequenceDelta,
    };
    let len_nz = std::num::NonZeroU16::new(q_len).expect("nonzero");
    super::TransitiveClusterHit {
        cluster_id: ClusterId::new(cid).expect("cid"),
        centroid_seq_id: SeqId::new(cid).expect("sid"),
        alignment_score: score,
        bit_score: (score as f32) * 0.4,
        e_value,
        pct_id_to_query: 35,
        pct_id_aligned: 35,
        core_pct_id: 35,
        cov_query: 100,
        cov_target: 100,
        query_span: ConstructSpan1::from_raw_1based(1, q_len).expect("span"),
        centroid_span: CentroidColSpan1::from_raw_1based(1, q_len).expect("cspan"),
        centroid_len: q_len,
        member_count: 1,
        aln_len: u32::from(q_len),
        matches_1d: q_len / 3,
        mismatches_1d: q_len - (q_len / 3),
        gap_opens: 0,
        cigar: format!("{q_len}M"),
        query_to_centroid: SequenceDelta {
            start_pos: 0,
            ops: vec![DeltaOp::Match { len: len_nz }],
        },
    }
}

#[test]
fn pass3_trigger_skips_saturated_and_fires_on_shallow_globally() -> anyhow::Result<()> {
    use super::dp_refine::Pass3TriggerDecision;
    use super::{HomologSearchContext, HomologSearchParams};
    use pvault_core::search::HomologSearchPassMode;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;

    // 1. Build a vault with 160 mutually diverse (< 80% ID) centroids of length 160.
    let q_long = make_random_decoy_seq(0x1111_2222_3333_4444, 160);
    let mut centroids: Vec<Vec<pvault_core::types::Residue>> = Vec::with_capacity(160);
    for i in 0..160u64 {
        centroids.push(make_random_decoy_seq(
            0x9E37_79B9_7F4A_7C15u64.wrapping_mul(i + 1),
            160,
        ));
    }
    let tmp = tempfile::tempdir()?;
    let vault_path = build_synthetic_pass3_vault(tmp.path(), &centroids)?;
    let reader = VaultReader::open(LocalMmapStorage::open(&vault_path)?)?;

    let mk_ctx = |q: &[pvault_core::types::Residue], mode: HomologSearchPassMode| {
        let params = HomologSearchParams {
            pass_mode: mode,
            ..HomologSearchParams::default()
        };
        (params, q.to_vec())
    };

    // 1a. SinglePassFast skips in O(1); pass2_added == 0 or marginal-only frontier skips.
    let shallow_hits: Vec<_> = (0..24u32)
        .map(|cid| mk_pass3_full_match_hit(cid, 160, 1e-6, 200 - cid.cast_signed()))
        .collect();
    {
        let (p, q) = mk_ctx(&q_long, HomologSearchPassMode::SinglePassFast);
        let ctx = HomologSearchContext::new(&reader, &q, &p);
        assert_eq!(
            ctx.classify_pass3_trigger(&shallow_hits, 10, 14).0,
            Pass3TriggerDecision::SkipByPassMode
        );
    }
    for mode in [
        HomologSearchPassMode::TwoPassAdaptive,
        HomologSearchPassMode::TwoPassForced,
    ] {
        let (p, q) = mk_ctx(&q_long, mode);
        let ctx = HomologSearchContext::new(&reader, &q, &p);
        assert_eq!(
            ctx.classify_pass3_trigger(&shallow_hits, 24, 0).0,
            Pass3TriggerDecision::SkipNoQualifiedFrontier
        );
        let mut marginal_frontier = shallow_hits.clone();
        for h in &mut marginal_frontier[12..] {
            h.e_value = 5e-2;
        }
        assert_eq!(
            ctx.classify_pass3_trigger(&marginal_frontier, 12, 12).0,
            Pass3TriggerDecision::SkipNoQualifiedFrontier
        );
        // 1b. Shallow hits fire globally on BOTH TwoPassAdaptive & TwoPassForced.
        let (dec, meff) = ctx.classify_pass3_trigger(&shallow_hits, 10, 14);
        assert!(dec.should_run() && dec.is_shallow());
        if mode == HomologSearchPassMode::TwoPassAdaptive {
            assert_eq!(dec, Pass3TriggerDecision::RunShallowMeff);
            assert!(meff < 100.0 && meff > 1.0);
        } else {
            assert_eq!(dec, Pass3TriggerDecision::RunForcedShallowClusters);
        }
    }

    // 1c. Intermediate family (150 diverse centroids, L = 160): TwoPassAdaptive skips
    // (Meff_80 >= 100), while TwoPassForced fires RunForcedShallowClusters (< 512 clusters).
    let mid_hits: Vec<_> = (0..150u32)
        .map(|cid| mk_pass3_full_match_hit(cid, 160, 1e-8, 500 - cid.cast_signed()))
        .collect();
    {
        let (p, q) = mk_ctx(&q_long, HomologSearchPassMode::TwoPassAdaptive);
        let ctx = HomologSearchContext::new(&reader, &q, &p);
        let (dec, meff) = ctx.classify_pass3_trigger(&mid_hits, 50, 100);
        assert_eq!(dec, Pass3TriggerDecision::SkipSaturatedFamily);
        assert!(meff >= 100.0, "expected Meff_80 >= 100, got {meff}");
    }
    {
        let (p, q) = mk_ctx(&q_long, HomologSearchPassMode::TwoPassForced);
        let ctx = HomologSearchContext::new(&reader, &q, &p);
        assert_eq!(
            ctx.classify_pass3_trigger(&mid_hits, 50, 100).0,
            Pass3TriggerDecision::RunForcedShallowClusters
        );
    }
    Ok(())
}

#[test]
fn pass3_trigger_forced_depth_and_short_domain_thresholds() -> anyhow::Result<()> {
    use super::dp_refine::Pass3TriggerDecision;
    use super::{HomologSearchContext, HomologSearchParams};
    use pvault_core::search::HomologSearchPassMode;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;

    let q_long = make_random_decoy_seq(0x1111_2222_3333_4444, 160);
    let q_short = q_long[..90].to_vec();
    let centroids: Vec<Vec<pvault_core::types::Residue>> = (0..540u64)
        .map(|i| make_random_decoy_seq(0x9E37_79B9_7F4A_7C15u64.wrapping_mul(i + 1), 160))
        .collect();
    let tmp = tempfile::tempdir()?;
    let vault_path = build_synthetic_pass3_vault(tmp.path(), &centroids)?;
    let reader = VaultReader::open(LocalMmapStorage::open(&vault_path)?)?;

    // 1. Deep family (540 diverse clusters): TwoPassForced fires RunForcedShallowMembers when
    // member_count = 1 (512 < 10_000), RunForcedUnconvergedFrontier when member_count = 25 and
    // Pass 2 grew the unique qualified family by >= 10% (340/540 = 63%), and SkipSaturatedFamily
    // when converged (20/540 = 3.7% < 10%).
    let mut deep_hits: Vec<_> = (0..540u32)
        .map(|cid| mk_pass3_full_match_hit(cid, 160, 1e-8, 900 - cid.cast_signed()))
        .collect();
    {
        let p = HomologSearchParams {
            pass_mode: HomologSearchPassMode::TwoPassForced,
            ..HomologSearchParams::default()
        };
        let ctx = HomologSearchContext::new(&reader, &q_long, &p);
        let (dec_mem, _) = ctx.classify_pass3_trigger(&deep_hits, 200, 340);
        assert_eq!(dec_mem, Pass3TriggerDecision::RunForcedShallowMembers);
        assert!(!dec_mem.is_shallow());
        for h in &mut deep_hits {
            h.member_count = 25;
        }
        let (dec_unconv, _) = ctx.classify_pass3_trigger(&deep_hits, 200, 340);
        assert_eq!(
            dec_unconv,
            Pass3TriggerDecision::RunForcedUnconvergedFrontier
        );
        assert!(!dec_unconv.is_shallow());
        let (dec_sat, meff_sat) = ctx.classify_pass3_trigger(&deep_hits, 520, 20);
        assert_eq!(dec_sat, Pass3TriggerDecision::SkipSaturatedFamily);
        assert!(meff_sat >= 100.0);

        // Repeat invariance: 8 tandem-repeat hits on 1 new cluster count as 1 unique frontier
        // cluster (1/540 < 10%) and must NOT falsely trigger RunForcedUnconvergedFrontier.
        let mut repeat_hits = deep_hits[..539].to_vec();
        for _ in 0..8 {
            repeat_hits.push(deep_hits[539].clone());
        }
        let (dec_rep, _) = ctx.classify_pass3_trigger(&repeat_hits, 539, 8);
        assert_eq!(
            dec_rep,
            Pass3TriggerDecision::SkipSaturatedFamily,
            "8 tandem repeats on 1 cluster must count as 1 unique new frontier cluster"
        );
    }

    // 1b. Verify effective_pass3_max_e_value smooth 1e-2 -> 1e-3 short-query taper & mode isolation.
    {
        let p_forced = HomologSearchParams {
            pass_mode: HomologSearchPassMode::TwoPassForced,
            ..HomologSearchParams::default()
        };
        let p_adapt = HomologSearchParams {
            pass_mode: HomologSearchPassMode::TwoPassAdaptive,
            ..HomologSearchParams::default()
        };
        let q65 = &q_long[..65];
        let q100 = &q_long[..100];
        let ev_forced_65 =
            HomologSearchContext::new(&reader, q65, &p_forced).effective_pass3_max_e_value();
        let ev_forced_100 =
            HomologSearchContext::new(&reader, q100, &p_forced).effective_pass3_max_e_value();
        let ev_adapt_65 =
            HomologSearchContext::new(&reader, q65, &p_adapt).effective_pass3_max_e_value();
        assert!((ev_forced_65 - 1e-2).abs() < 1e-12);
        assert!((ev_forced_100 - 1e-3).abs() < 1e-12);
        assert!((ev_adapt_65 - 1e-3).abs() < 1e-12);
    }

    // 2. Short domain (L = 90 <= 120) under TwoPassAdaptive: 120 diverse clusters (< 400,
    // Meff_80 ~ 120 < 150) fires RunShallowShortDomain, while 420 diverse clusters skips.
    let short_shallow: Vec<_> = (0..120u32)
        .map(|cid| mk_pass3_full_match_hit(cid, 90, 1e-6, 300 - cid.cast_signed()))
        .collect();
    let short_sat: Vec<_> = (0..420u32)
        .map(|cid| mk_pass3_full_match_hit(cid, 90, 1e-6, 600 - cid.cast_signed()))
        .collect();
    {
        let p = HomologSearchParams {
            pass_mode: HomologSearchPassMode::TwoPassAdaptive,
            ..HomologSearchParams::default()
        };
        let ctx = HomologSearchContext::new(&reader, &q_short, &p);
        let (dec_sh, meff_sh) = ctx.classify_pass3_trigger(&short_shallow, 60, 60);
        assert_eq!(dec_sh, Pass3TriggerDecision::RunShallowShortDomain);
        assert!((100.0..150.0).contains(&meff_sh));
        let (dec_sat, meff_sat) = ctx.classify_pass3_trigger(&short_sat, 200, 220);
        assert_eq!(dec_sat, Pass3TriggerDecision::SkipSaturatedFamily);
        assert!(meff_sat >= 100.0);
    }
    Ok(())
}

#[test]
fn pass3_trigger_clone_dedup_tandem_repeats_and_permutation_invariance() -> anyhow::Result<()> {
    use super::dp_refine::{Pass3TriggerDecision, dedup_and_sort_qualified_hits};
    use super::{HomologSearchContext, HomologSearchParams};
    use pvault_core::search::HomologSearchPassMode;
    use pvault_core::types::{ConstructSpan1, DeltaOp, SequenceDelta};
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;

    let q_long = make_random_decoy_seq(0x1111_2222_3333_4444, 160);
    let centroids: Vec<Vec<pvault_core::types::Residue>> = (0..320u64)
        .map(|i| make_random_decoy_seq(0x9E37_79B9_7F4A_7C15u64.wrapping_mul(i + 1), 160))
        .collect();
    let tmp = tempfile::tempdir()?;
    let vault_path = build_synthetic_pass3_vault(tmp.path(), &centroids)?;
    let reader = VaultReader::open(LocalMmapStorage::open(&vault_path)?)?;

    // 1. Clone-heavy vault (200 identical centroids -> Meff_80 == 1.0) fires Pass 3.
    let tmp_clones = tempfile::tempdir()?;
    let clone_vault = build_synthetic_pass3_vault(tmp_clones.path(), &vec![q_long.clone(); 200])?;
    let clone_reader = VaultReader::open(LocalMmapStorage::open(&clone_vault)?)?;
    let clone_hits: Vec<_> = (0..200u32)
        .map(|cid| mk_pass3_full_match_hit(cid, 160, 1e-10, 400 - cid.cast_signed()))
        .collect();
    {
        let p = HomologSearchParams {
            pass_mode: HomologSearchPassMode::TwoPassAdaptive,
            ..HomologSearchParams::default()
        };
        let ctx = HomologSearchContext::new(&clone_reader, &q_long, &p);
        let (dec, meff) = ctx.classify_pass3_trigger(&clone_hits, 50, 150);
        assert_eq!(dec, Pass3TriggerDecision::RunShallowMeff);
        assert!(
            (meff - 1.0).abs() < 1e-3,
            "200 identical centroids must collapse to Meff_80 = 1.0, got {meff}"
        );
    }

    // 2. Tandem-repeat ClusterId deduplication: 16 distinct clusters x 7 disjoint 20-aa spans = 112 hits
    // must deduplicate to 16 unique clusters (Meff_80 <= 16.0 < 100.0) and fire Pass 3.
    let mut repeat_hits = Vec::with_capacity(112);
    for cid in 0..16u32 {
        for rep in 0..7u16 {
            let s0 = rep * 22;
            let mut h = mk_pass3_full_match_hit(cid, 160, 1e-6, 300 - i32::from(rep));
            h.query_span = ConstructSpan1::from_raw_1based(s0 + 1, s0 + 20).expect("span");
            h.query_to_centroid = SequenceDelta {
                start_pos: s0,
                ops: vec![DeltaOp::Match {
                    len: std::num::NonZeroU16::new(20).expect("20"),
                }],
            };
            repeat_hits.push(h);
        }
    }
    assert_eq!(dedup_and_sort_qualified_hits(&repeat_hits, 1e-3).len(), 16);
    let p_adaptive = HomologSearchParams {
        pass_mode: HomologSearchPassMode::TwoPassAdaptive,
        ..HomologSearchParams::default()
    };
    let ctx = HomologSearchContext::new(&reader, &q_long, &p_adaptive);
    let (dec, meff) = ctx.classify_pass3_trigger(&repeat_hits, 56, 56);
    assert_eq!(dec, Pass3TriggerDecision::RunShallowMeff);
    assert!(
        meff <= 16.0,
        "deduplicated tandem-repeat Meff_80 must be <= 16.0, got {meff}"
    );

    // 3. Permutation invariance for > 256 clusters (300 unique clusters): reversed & rotated slices
    // must yield bit-identical (Pass3TriggerDecision, meff_80.to_bits()) and non-zero Meff_80.
    let hits_300: Vec<_> = (0..300u32)
        .map(|cid| mk_pass3_full_match_hit(cid, 160, 1e-7, 700 - cid.cast_signed()))
        .collect();
    let mut hits_rev = hits_300.clone();
    hits_rev.reverse();
    let mut hits_rot = hits_300.clone();
    hits_rot.rotate_left(137);
    let base = ctx.classify_pass3_trigger(&hits_300, 0, 300);
    let rev = ctx.classify_pass3_trigger(&hits_rev, 0, 300);
    let rot = ctx.classify_pass3_trigger(&hits_rot, 0, 300);
    assert_eq!(base.0, Pass3TriggerDecision::SkipSaturatedFamily);
    assert!(base.1 >= 100.0);
    assert_eq!(base.0, rev.0);
    assert_eq!(base.0, rot.0);
    assert_eq!(base.1.to_bits(), rev.1.to_bits());
    assert_eq!(base.1.to_bits(), rot.1.to_bits());
    Ok(())
}

#[test]
fn pass3_anti_drift_rejects_marginal_evalue_seeds() -> anyhow::Result<()> {
    use super::prefilter::{ProfilePassOrigin, select_qualified_seed_indices};
    use super::{HomologSearchContext, HomologSearchParams};
    use pvault_core::search::HomologSearchPassMode;
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;

    let q = make_random_decoy_seq(0xABCD_1234_5678_90EF, 100);
    let centroids: Vec<_> = (0..80u64)
        .map(|i| make_random_decoy_seq(0x517C_C1B7_2722_0A95u64.wrapping_mul(i + 1), 100))
        .collect();
    let tmp = tempfile::tempdir()?;
    let vault_path = build_synthetic_pass3_vault(tmp.path(), &centroids)?;
    let reader = VaultReader::open(LocalMmapStorage::open(&vault_path)?)?;
    let params = HomologSearchParams {
        pass_mode: HomologSearchPassMode::TwoPassForced,
        ..HomologSearchParams::default()
    };
    let ctx = HomologSearchContext::new(&reader, &q, &params);

    // 1. All-marginal / NaN / negative frontier hits yield 0 seeds under Pass3Frontier & PostA2Followup.
    let mut bad_hits = vec![
        mk_pass3_full_match_hit(0, 100, 1e-10, 200),
        mk_pass3_full_match_hit(1, 100, 5e-2, 120),
        mk_pass3_full_match_hit(2, 100, f64::NAN, 110),
        mk_pass3_full_match_hit(3, 100, -1.0, 105),
    ];
    for origin in [
        ProfilePassOrigin::Pass3Frontier { frontier_offset: 1 },
        ProfilePassOrigin::PostA2Followup { pre_a2_hits: 1 },
    ] {
        assert!(select_qualified_seed_indices(&bad_hits, origin, 1e-3).is_empty());
        let mut cache = std::collections::HashMap::new();
        let collected = ctx.collect_pass2_seed_centroids(&bad_hits, origin, &mut cache);
        assert!(collected.seed_centroids.is_empty());
    }

    // 2. Filter-before-stride: 60 marginal (5e-2) frontier hits followed by 3 qualified (1e-5) hits
    // must retain all 3 qualified frontier hits without striding them away.
    let mut mixed_hits = vec![mk_pass3_full_match_hit(0, 100, 1e-9, 300)];
    for cid in 1..=60u32 {
        mixed_hits.push(mk_pass3_full_match_hit(
            cid,
            100,
            5e-2,
            150 - cid.cast_signed(),
        ));
    }
    for cid in 61..=63u32 {
        mixed_hits.push(mk_pass3_full_match_hit(cid, 100, 1e-5, 80));
    }
    let selected = select_qualified_seed_indices(
        &mixed_hits,
        ProfilePassOrigin::Pass3Frontier { frontier_offset: 1 },
        1e-3,
    );
    let frontier_idxs: Vec<usize> = selected
        .iter()
        .filter(|&&(_, is_f)| is_f)
        .map(|&(i, _)| i)
        .collect();
    assert_eq!(frontier_idxs, vec![61, 62, 63]);

    // 3. Zero-offset frontier (pass1_len == 0 envdb / pre_a2_hits == 0 ultra-orphan):
    // must still enforce E <= 1e-3 AND populate non-empty frontier_seed_positions.
    bad_hits.push(mk_pass3_full_match_hit(4, 100, 1e-6, 140));
    for origin in [
        ProfilePassOrigin::Pass3Frontier { frontier_offset: 0 },
        ProfilePassOrigin::PostA2Followup { pre_a2_hits: 0 },
    ] {
        let mut cache = std::collections::HashMap::new();
        let collected = ctx.collect_pass2_seed_centroids(&bad_hits, origin, &mut cache);
        assert_eq!(
            collected.seed_centroids.len(),
            2,
            "only the 2 E <= 1e-3 hits (cid 0 and cid 4) may seed zero-offset {origin:?}"
        );
        assert_eq!(
            collected.frontier_seed_positions,
            vec![0, 1],
            "zero-offset {origin:?} must mark every qualified local seed as frontier"
        );
    }
    Ok(())
}

#[test]
fn pass3_transitive_intermediate_cluster_discovery_adaptive_and_forced() -> anyhow::Result<()> {
    use super::dp_refine::{OrphanFallbackPolicy, run_window_homolog_search_with_stats};
    use super::{HomologSearchParams, VaultSearchExt};
    use pvault_core::search::{CompositionBiasMode, HomologSearchPassMode};
    use pvault_core::types::{Residue, SeqId};
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use roaring::RoaringBitmap;

    // Construct a 3-hop evolutionary chain on a 90-aa protein where:
    //   - Query -> A (cid 0): ~75% ID (Pass 1 discovers A)
    //   - A -> B (cid 1): shares conserved motif with A (~45% ID to Q, ~60% to A -> Pass 2 discovers B at E <= 1e-3)
    //   - B -> C (cid 2): shares motif with B (~35% ID to Q, ~60% to B -> Pass 3 discovers C via B)
    // Plus 50 unrelated decoys to keep vault non-trivial and test selectivity.
    let q = make_random_decoy_seq(0x2026_1228_CAFE_BABE, 90);
    let mutate_positions =
        |src: &[Residue], start: usize, end: usize, step: usize, shift: usize| {
            let mut out = src.to_vec();
            for pos in (start..end).step_by(step) {
                let idx = (out[pos].as_usize() + shift) % 20;
                out[pos] = Residue::ALL[idx];
            }
            out
        };
    let seq_a = mutate_positions(&q, 0, 90, 4, 3); // 75% ID to Q
    let seq_b = mutate_positions(&seq_a, 1, 90, 3, 5); // ~50% ID to Q, ~67% ID to A
    let seq_c = mutate_positions(&seq_b, 2, 90, 4, 7); // ~38% ID to Q, ~75% ID to B
    let mut centroids = vec![seq_a, seq_b, seq_c];
    for i in 0..40u64 {
        centroids.push(make_random_decoy_seq(
            0xDEAD_BEEF_0000_0001u64.wrapping_add(i * 997),
            90,
        ));
    }
    let tmp = tempfile::tempdir()?;
    let vault_path = build_synthetic_pass3_vault(tmp.path(), &centroids)?;
    let reader = VaultReader::open(LocalMmapStorage::open(&vault_path)?)?;

    // Both TwoPassAdaptive and TwoPassForced recover C (cid 2) with zero decoy false positives.
    for mode in [
        HomologSearchPassMode::TwoPassAdaptive,
        HomologSearchPassMode::TwoPassForced,
    ] {
        let params = HomologSearchParams {
            min_pct_id: 20,
            comp_bias: CompositionBiasMode::LocalSlidingWindow20,
            pass_mode: mode,
            ..HomologSearchParams::default()
        };
        let (hits, _) = run_window_homolog_search_with_stats(
            &reader,
            &q,
            &params,
            params.resolved_centroid_len_bounds(q.len()),
            q.len(),
            OrphanFallbackPolicy::Disabled,
        );
        assert!(
            hits.iter().any(|h| h.cluster_id.get() == 2),
            "{mode:?} must discover transitive cluster C (cid=2), got cids={:?}",
            hits.iter().map(|h| h.cluster_id.get()).collect::<Vec<_>>()
        );
        assert!(
            hits.iter().all(|h| h.cluster_id.get() <= 2),
            "{mode:?} must emit 0 unrelated decoy false positives"
        );
    }

    // Tenant isolation (`candidate_seqs`): masking out cid=2 prevents C from appearing under Pass 3.
    let mut allowed = RoaringBitmap::new();
    let seq_a_id = reader
        .index_view()
        .cluster_meta(pvault_core::types::ClusterId::new(0).expect("c0"))
        .expect("meta0")
        .first_seq_id;
    let seq_b_id = reader
        .index_view()
        .cluster_meta(pvault_core::types::ClusterId::new(1).expect("c1"))
        .expect("meta1")
        .first_seq_id;
    allowed.insert(SeqId::new(seq_a_id).expect("s0").get());
    allowed.insert(SeqId::new(seq_b_id).expect("s1").get());
    let masked_params = HomologSearchParams {
        min_pct_id: 20,
        comp_bias: CompositionBiasMode::LocalSlidingWindow20,
        pass_mode: HomologSearchPassMode::TwoPassAdaptive,
        candidate_seqs: Some(&allowed),
        ..HomologSearchParams::default()
    };
    let masked_hits = reader.search_homologous_clusters_with_params(&q, &masked_params);
    assert!(
        masked_hits.iter().all(|h| h.cluster_id.get() != 2),
        "tenant candidate_seqs mask must strictly exclude cluster C in Pass 3"
    );
    Ok(())
}

fn build_a2_dual_band_test_vault(
    dir: &std::path::Path,
    query: &[pvault_core::types::Residue],
) -> anyhow::Result<std::path::PathBuf> {
    use pvault_core::types::{Residue, TopologyMode};
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use std::io::Cursor;

    let mut diverged = query.to_vec();
    for pos in (0..query.len()).step_by(3) {
        let idx = (diverged[pos].as_usize() + 5) % 20;
        diverged[pos] = Residue::ALL[idx];
    }
    let mut sto = String::new();
    for i in 0..2u64 {
        let mut seq = make_random_decoy_seq(0xA200_0001u64.wrapping_add(i * 31), 90);
        seq.extend_from_slice(&diverged);
        seq.extend_from_slice(&make_random_decoy_seq(
            0xA200_1001u64.wrapping_add(i * 37),
            90,
        ));
        let member_acc = format!("COMPACT_M_{i}");
        sto.push_str(&make_excised_host_cluster_sto(
            &format!("PF_COMPACT_{i}"),
            &format!("COMPACT_{i}"),
            &seq,
            &[(member_acc.as_str(), seq.clone())],
        ));
    }
    for i in 0..10u64 {
        let mut seq = make_random_decoy_seq(0xB200_0001u64.wrapping_add(i * 41), 1_700);
        seq.extend_from_slice(query);
        seq.extend_from_slice(&make_random_decoy_seq(
            0xB200_1001u64.wrapping_add(i * 43),
            1_700,
        ));
        let member_acc = format!("GIANT_M_{i}");
        sto.push_str(&make_excised_host_cluster_sto(
            &format!("PF_GIANT_{i}"),
            &format!("GIANT_{i}"),
            &seq,
            &[(member_acc.as_str(), seq.clone())],
        ));
    }
    let path = dir.join("a2_dual_band.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    writer.finish(&path)?;
    Ok(path)
}

#[test]
fn a2_dual_band_range_a_prevents_giant_host_eviction_of_compact_orthologs() -> anyhow::Result<()> {
    use super::prefilter::{OrphanCentroidRange, OrphanRangeScanSpec};
    use super::{
        CentroidLengthPolicy, ExcisedHostContainmentConfig, HomologSearchContext,
        HomologSearchParams,
    };
    use pvault_core::search::{
        CompositionBiasMode, HomologSearchPassMode, Pssm3MerDiagonalPrefilter, QueryPssmProfile,
    };
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use roaring::RoaringBitmap;

    let query = make_random_decoy_seq(0x2026_1229_A2BB_0001, 100);
    let tmp = tempfile::tempdir()?;
    let path = build_a2_dual_band_test_vault(tmp.path(), &query)?;
    let reader = VaultReader::open(LocalMmapStorage::open(&path)?)?;
    let view = reader.index_view();

    let params = HomologSearchParams {
        min_pct_id: 20,
        comp_bias: CompositionBiasMode::LocalSlidingWindow20,
        pass_mode: HomologSearchPassMode::TwoPassForced,
        centroid_len_policy: CentroidLengthPolicy::AdaptiveExcisedHostContainment(
            ExcisedHostContainmentConfig::COLABFOLD_DEFAULT,
        ),
        ..HomologSearchParams::default()
    };
    let mut ctx = HomologSearchContext::new(&reader, &query, &params);
    ctx.set_host_containment_window(
        ctx.native_max_centroid_len.saturating_add(1),
        ExcisedHostContainmentConfig::COLABFOLD_DEFAULT.max_host_len,
        ExcisedHostContainmentConfig::COLABFOLD_DEFAULT,
    );

    let pssm = QueryPssmProfile::from_query_blosum62_prior(&query);
    let prefilter = Pssm3MerDiagonalPrefilter::build(&pssm);
    let empty_seen = RoaringBitmap::new();
    let num_clusters = view.num_clusters();
    let centroid_lens = view.cluster_dir().centroid_lens();
    let compact_cids: Vec<usize> = (0..num_clusters)
        .filter(|&c| centroid_lens[c] == 280)
        .collect();
    let giant_cids: Vec<usize> = (0..num_clusters)
        .filter(|&c| centroid_lens[c] == 3_500)
        .collect();
    assert_eq!((compact_cids.len(), giant_cids.len()), (2, 10));

    let run_scan = |top_k, compact_upper_len| {
        ctx.scan_orphan_centroid_range(&OrphanRangeScanSpec {
            view: &view,
            pssm_prefilter: &prefilter,
            seen_clusters: &empty_seen,
            range: OrphanCentroidRange::RangeAMultiMember {
                end_cluster: num_clusters,
            },
            min_diag_floor: 1,
            top_k,
            compact_upper_len,
        })
    };

    // 1. Single-band TopK(4): higher-scoring 3,500-aa giants evict both 280-aa orthologs.
    let single_ids = run_scan(4, None);
    assert_eq!(single_ids.len(), 4);
    assert!(compact_cids.iter().all(|c| !single_ids.contains(c)));

    // 2. Dual-band TopK(4) split at 4*L=400: retains BOTH 280-aa orthologs + 2 giants.
    let dual_ids = run_scan(4, Some(400));
    assert_eq!(dual_ids.len(), 4);
    assert!(dual_ids.windows(2).all(|w| w[0] < w[1]));
    assert!(compact_cids.iter().all(|c| dual_ids.contains(c)));
    assert_eq!(
        dual_ids.iter().filter(|c| giant_cids.contains(c)).count(),
        2
    );

    // 3. Degenerate fallbacks (`top_k == 1`, `compact_upper >= max_centroid_len`) degrade cleanly.
    assert_eq!(run_scan(1, Some(400)).len(), 1);
    assert_eq!(run_scan(4, Some(ctx.max_centroid_len)).len(), 4);
    Ok(())
}

#[test]
fn host_containment_preserves_tier1_direct_pass1_ahead_of_sorted_tier2_pssm_hits()
-> anyhow::Result<()> {
    use super::{
        CentroidLengthPolicy, ExcisedHostContainmentConfig, HomologSearchParams, VaultSearchExt,
    };
    use pvault_core::search::{CompositionBiasMode, HomologSearchPassMode};
    use pvault_core::types::{Residue, TopologyMode};
    use pvault_storage::backend::LocalMmapStorage;
    use pvault_storage::reader::VaultReader;
    use pvault_storage::writer::VaultWriter;
    use pvault_test_utils::parse_stockholm_stream;
    use std::io::Cursor;

    // 100-aa query: 1 exact native Pass-1 hit (100 aa), 1 weaker native cluster (100 aa, ~60% ID),
    // and 1 strong multi-domain host (350 aa, ~90% ID embedded domain).
    let query = make_random_decoy_seq(0x2026_1229_71E1_0001, 100);
    let mut weak_native = query.clone();
    for pos in (0..100).step_by(3) {
        weak_native[pos] = Residue::ALL[(weak_native[pos].as_usize() + 4) % 20];
    }
    let mut strong_host_dom = query.clone();
    for pos in (0..100).step_by(10) {
        strong_host_dom[pos] = Residue::ALL[(strong_host_dom[pos].as_usize() + 1) % 20];
    }
    let mut host = make_random_decoy_seq(0x2026_1229_71E2_0001, 125);
    host.extend_from_slice(&strong_host_dom);
    host.extend_from_slice(&make_random_decoy_seq(0x2026_1229_71E3_0001, 125));
    assert_eq!(host.len(), 350);

    let sto = [
        make_excised_host_cluster_sto("PF_EXACT", "EXACT_NAT", &query, &[]),
        make_excised_host_cluster_sto("PF_WEAK", "WEAK_NAT", &weak_native, &[]),
        make_excised_host_cluster_sto("PF_HOST", "STRONG_HOST", &host, &[]),
    ]
    .concat();
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("tier1_tier2_sort.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c))?;
    writer.finish(&path)?;
    let reader = VaultReader::open(LocalMmapStorage::open(&path)?)?;

    let params = HomologSearchParams {
        min_pct_id: 20,
        comp_bias: CompositionBiasMode::LocalSlidingWindow20,
        pass_mode: HomologSearchPassMode::TwoPassForced,
        centroid_len_policy: CentroidLengthPolicy::AdaptiveExcisedHostContainment(
            ExcisedHostContainmentConfig::COLABFOLD_DEFAULT,
        ),
        ..HomologSearchParams::default()
    };
    let hits = reader.search_homologous_clusters_with_params(&query, &params);
    assert_eq!(hits.len(), 3, "all 3 clusters must be recalled");
    let accs: Vec<String> = hits
        .iter()
        .map(|h| {
            reader
                .metadata()
                .get_accession(h.centroid_seq_id)
                .expect("acc")
        })
        .collect();
    assert!(
        accs[0].starts_with("EXACT_NAT"),
        "Exact native Pass-1 hit must rank #1 ahead of host hits, got {accs:?}"
    );
    assert!(
        accs[1].starts_with("STRONG_HOST"),
        "Higher-scoring multi-domain host (90% ID) must rank ahead of weaker 67%-ID native hit, got {accs:?}"
    );
    assert!(
        hits[0].alignment_score >= hits[1].alignment_score
            && hits[1].alignment_score >= hits[2].alignment_score,
        "Canonical score ordering must hold across native and host hits"
    );
    Ok(())
}
