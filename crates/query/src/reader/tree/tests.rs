use super::*;
use crate::reader::{VaultConservationExt, VaultEpistasisExt, VaultLookupExt};
use pvault_core::types::TopologyMode;
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::writer::VaultWriter;
use pvault_test_utils::parse_stockholm_stream;
use std::io::Cursor;

fn build_test_phylogeny_vault() -> (tempfile::TempDir, VaultReader<LocalMmapStorage>) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("phylo_test.pvault");
    let stockholm = concat!(
        "# STOCKHOLM 1.0\n",
        "#=GF ID PhyloFam\n",
        "#=GF AC PF00001.1\n",
        "#=GS P00000_TEST/1-12 OS Homo sapiens (OX=9606)\n",
        "#=GS P00001_TEST/1-12 OS Homo sapiens (OX=9606)\n",
        "#=GS P00002_TEST/1-12 OS Mus musculus (OX=10090)\n",
        "#=GS P00003_TEST/1-12 OS Escherichia coli (OX=562)\n",
        "#=GS P00004_TEST/1-12 OS Escherichia coli (OX=562)\n",
        "P00000_TEST/1-12 MKVLWALLVTGA\n",
        "P00001_TEST/1-12 MKVLWALLVTGS\n",
        "P00002_TEST/1-12 MKVLWSLLVTGS\n",
        "P00003_TEST/1-12 MRVIWSIIVTGA\n",
        "P00004_TEST/1-12 MRVIWSIIVTGD\n",
        "//\n"
    );
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(stockholm.as_bytes()), |c| writer.add_cluster(c)).unwrap();
    writer.finish(&path).unwrap();

    let storage = LocalMmapStorage::open(&path).unwrap();
    let reader = VaultReader::open(storage).unwrap();
    (dir, reader)
}

#[test]
fn test_nj_and_upgma_tree_invariants_and_partition_completeness() {
    let (_dir, reader) = build_test_phylogeny_vault();
    let cid = ClusterId::new(0).unwrap();

    // 1. Standard 5-sequence NJ + Kimura tree
    let mut query = TreeBuildQuery::new(cid);
    query.selected_col = CentroidCol0::new(11);
    let nj_tree = reader.compute_cluster_phylogeny(&query).unwrap();
    assert_eq!(nj_tree.total_active_seqs, 5);
    assert_eq!(nj_tree.sampled_leaf_count, 5);
    assert_eq!(nj_tree.nodes.len(), 9);
    assert!(nj_tree.newick.ends_with(';'));
    for node in &nj_tree.nodes {
        assert!(node.branch_length.is_finite() && node.branch_length >= 0.0);
        assert!(node.distance_from_root.is_finite() && node.distance_from_root >= 0.0);
    }
    let root_id = nj_tree.root.unwrap();
    let root_bm = nj_tree.clade_bitmap(root_id).unwrap();
    assert_eq!(root_bm.len(), 5);

    // Verify disjoint child partitions at root
    let root_node = &nj_tree.nodes[root_id.as_usize()];
    let left_bm = nj_tree.clade_bitmap(root_node.left_child.unwrap()).unwrap();
    let right_bm = nj_tree
        .clade_bitmap(root_node.right_child.unwrap())
        .unwrap();
    assert!(left_bm.is_disjoint(&right_bm));
    assert_eq!((&left_bm | &right_bm), root_bm);

    // 2. Stratified sampling when max_leaves = 3 on 5 sequences + pinned construct
    let pinned_seq: Vec<Residue> = b"MKVLWALLVTGA"
        .iter()
        .map(|&b| Residue::from_ascii(b).unwrap())
        .collect();
    let mut strat_q = TreeBuildQuery::new(cid);
    strat_q.algorithm = TreeAlgorithm::Upgma;
    strat_q.metric = EvolutionaryDistanceMetric::UncorrectedP;
    strat_q.max_leaves = TreeLeafLimit::new_clamped(3);
    strat_q.pinned_query = Some(&pinned_seq);

    let upgma_tree = reader.compute_cluster_phylogeny(&strat_q).unwrap();
    assert_eq!(upgma_tree.sampled_leaf_count, 3); // 2 bio leaves + 1 pinned construct
    assert_eq!(upgma_tree.total_active_seqs, 5);
    let u_root = upgma_tree.root.unwrap();
    assert_eq!(upgma_tree.clade_bitmap(u_root).unwrap().len(), 5);

    // 3. Degenerate M = 0, M = 1, M = 2 cases
    let empty_bm = RoaringBitmap::new();
    strat_q.filtered_seqs = Some(&empty_bm);
    strat_q.pinned_query = None;
    let empty_tree = reader.compute_cluster_phylogeny(&strat_q).unwrap();
    assert_eq!(empty_tree.sampled_leaf_count, 0);
    assert!(empty_tree.root.is_none());
    assert!(empty_tree.newick.is_empty());

    let mut single_bm = RoaringBitmap::new();
    single_bm.insert(0);
    strat_q.filtered_seqs = Some(&single_bm);
    let single_tree = reader.compute_cluster_phylogeny(&strat_q).unwrap();
    assert_eq!(single_tree.sampled_leaf_count, 1);
    assert_eq!(single_tree.nodes.len(), 1);
    assert!(single_tree.newick.ends_with(":0.0000;"));

    let mut pair_bm = RoaringBitmap::new();
    pair_bm.insert(0);
    pair_bm.insert(4);
    strat_q.filtered_seqs = Some(&pair_bm);
    let pair_tree = reader.compute_cluster_phylogeny(&strat_q).unwrap();
    assert_eq!(pair_tree.sampled_leaf_count, 2);
    assert_eq!(pair_tree.nodes.len(), 3);
    assert_eq!(
        pair_tree.clade_bitmap(pair_tree.root.unwrap()).unwrap(),
        pair_bm
    );

    // 4. Ancestral Sequence Reconstruction on NJ tree root and internal clades
    let asr_root = nj_tree
        .reconstruct_ancestral_node(root_id, AsrSubstitutionModel::Blosum62Empirical)
        .unwrap();
    assert_eq!(asr_root.columns.len(), 12);
    assert_eq!(asr_root.ancestral_fasta_sequence.len(), 12);
    assert!(asr_root.mean_posterior_prob > 0.5 && asr_root.mean_posterior_prob <= 1.0);
    // Column 0 is invariant 'M' across all 5 leaves
    assert_eq!(asr_root.columns[0].residue, Some(Residue::M));
    assert!(asr_root.columns[0].posterior_prob > 0.90);

    let asr_jc = nj_tree
        .reconstruct_ancestral_node(root_id, AsrSubstitutionModel::UniformJukesCantor)
        .unwrap();
    assert_eq!(asr_jc.columns[0].residue, Some(Residue::M));
}

#[test]
fn test_asr_descendants_epistasis_and_constraints() {
    let (_dir, reader) = build_test_phylogeny_vault();
    let cid = ClusterId::new(0).unwrap();
    let nj_tree = reader
        .compute_cluster_phylogeny(&TreeBuildQuery::new(cid))
        .unwrap();
    let root_id = nj_tree.root.unwrap();
    let root_node = &nj_tree.nodes[root_id.as_usize()];

    // Verify internal descendant clade and leaf ASR via AsrAncestorPath
    for child_nid in [
        root_node.left_child.unwrap(),
        root_node.right_child.unwrap(),
        TreeNodeId::ROOT_ZERO,
    ] {
        let asr_desc = nj_tree
            .reconstruct_ancestral_node(child_nid, AsrSubstitutionModel::Blosum62Empirical)
            .unwrap();
        assert_eq!(asr_desc.columns.len(), 12);
        assert_eq!(asr_desc.ancestral_fasta_sequence.len(), 12);
        assert_eq!(asr_desc.columns[0].residue, Some(Residue::M));
        assert!(asr_desc.columns[0].posterior_prob > 0.90);
    }

    // Verify epistatic fitness bitmask popcnt and constraint early-exit
    let clade_prof = reader.compute_filtered_column_profile(cid, None).unwrap();
    let mutant_seq: Vec<Residue> = b"MRVIWSIIVTGD"
        .iter()
        .map(|&b| Residue::from_ascii(b).unwrap())
        .collect();
    let fit = reader
        .evaluate_construct_fitness(cid, &clade_prof, &mutant_seq)
        .unwrap();
    assert!(fit.mutated_positions >= 4);
    assert!(fit.delta_e_total.is_finite());

    let mut all_cands = RoaringBitmap::new();
    all_cands.insert_range(0..5);
    let rules = crate::reader::lookup::ColumnConstraint::parse_rule_list("2K, 12S").unwrap();
    let filtered = reader
        .filter_cluster_by_column_constraints(cid, &all_cands, &rules)
        .unwrap();
    assert_eq!(filtered.iter().collect::<Vec<u32>>(), vec![0, 1]);

    let oob_rules = crate::reader::lookup::ColumnConstraint::parse_rule_list("99M").unwrap();
    let oob_filtered = reader
        .filter_cluster_by_column_constraints(cid, &all_cands, &oob_rules)
        .unwrap();
    assert!(oob_filtered.is_empty());
}
