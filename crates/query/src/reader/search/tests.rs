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
