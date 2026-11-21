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
    finalize_multidomain_homolog_hits(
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
    finalize_multidomain_homolog_hits(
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
