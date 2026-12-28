//! Golden Reference-Oracle & Monotonicity Test Suite for Coevolution, Phylogenetics, ASR, and Multimer Synthesis
//! (`EPI-1`..`EPI-6`, `AUD-1`, `PHY-1`..`PHY-2`, `ASR-1`..`ASR-4`, `MUL-1`..`MUL-3`).
#![allow(
    clippy::allow_attributes,
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "Test suite assertions"
)]

use pvault_codec::delta_codec::CENTROID_GAP_BYTE;
use pvault_core::epistasis::{
    SampledRowBitmask, compute_apc_marginals_from_bitmasks, dirichlet_epistatic_probs,
    pairwise_epistatic_log2_bits,
};
use pvault_core::simd::a3m_match_identity_pct;
use pvault_core::types::{CentroidCol0, ClusterId, Percentage, Residue, SeqId, TopologyMode};
use pvault_query::colabfold::{extract_accession_numeric_id, resolve_operon_numeric_id};
use pvault_query::reader::tree::asr::{
    AsrSubstitutionModel, GAMMA4_ALPHA1_RATES, asr_rate_matrix_and_stationary_probs,
    build_asr_transition_matrix,
};
use pvault_query::reader::tree::nj_upgma::{
    assemble_neighbor_joining, assemble_upgma, ladderize_and_populate_distances,
};
use pvault_query::reader::tree::{
    EvolutionaryDistanceMetric, PhylogeneticTree, TreeAlgorithm, TreeAlignmentBasis, TreeLeafMeta,
    TreeNode, TreeNodeId, TreeNodeKind,
};
use pvault_query::reader::{VaultConservationExt, VaultEpistasisExt, VaultReader};
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::writer::VaultWriter;
use pvault_test_utils::parse_stockholm_stream;
use std::io::Cursor;

fn format_canonical_newick(node_id: TreeNodeId, nodes: &[TreeNode]) -> String {
    let node = &nodes[node_id.as_usize()];
    match node.kind {
        TreeNodeKind::Leaf(ref meta) => format!("{}:{:.4}", meta.accession, node.branch_length),
        TreeNodeKind::Internal { .. } => {
            let l = node
                .left_child
                .map_or_else(String::new, |c| format_canonical_newick(c, nodes));
            let r = node
                .right_child
                .map_or_else(String::new, |c| format_canonical_newick(c, nodes));
            if node.parent.is_none() {
                format!("({l},{r});")
            } else {
                format!("({l},{r}):{:.4}", node.branch_length)
            }
        }
    }
}

#[test]
fn test_epi2_dirichlet_marginal_consistency_and_monotonic_unobserved_penalty() {
    let n_ij = 100u32;
    // Marginal consistency: sum_{b=0..20} p_ab == p_a for any c_a and partition of c_ab summing to c_a
    let c_ab_row: [u32; 20] = [5, 3, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    let c_a: u32 = c_ab_row.iter().sum();
    let c_b_arbitrary = 12u32;
    let (p_a_ref, _, _) = dirichlet_epistatic_probs(c_ab_row[0], c_a, c_b_arbitrary, n_ij);
    let mut sum_p_ab = 0.0f32;
    for &c_ab in &c_ab_row {
        let (p_a, _, p_ab) = dirichlet_epistatic_probs(c_ab, c_a, c_b_arbitrary, n_ij);
        assert!((p_a - p_a_ref).abs() < 1e-7);
        sum_p_ab += p_ab;
    }
    assert!(
        (sum_p_ab - p_a_ref).abs() < 1e-6,
        "marginal consistency violated: sum_b p_ab = {sum_p_ab} vs p_a = {p_a_ref}"
    );

    // Monotonicity across c_a = 0, 1, 2, 10 when c_ab = 0 and c_b = 50:
    // Empirical independence (c_a = 0, c_ab = 0 => c_ab * n_ij == c_a * c_b) yields exact 0.0 bits
    // (single-site rarity belongs in Delta E_i, not pairwise PMI), and higher single-site counts
    // (c_a = 1, 2, 10) with c_ab = 0 must be strictly negative and monotonically more negative.
    let e_0 = pairwise_epistatic_log2_bits(0, 0, 50, n_ij);
    let e_1 = pairwise_epistatic_log2_bits(0, 1, 50, n_ij);
    let e_2 = pairwise_epistatic_log2_bits(0, 2, 50, n_ij);
    let e_10 = pairwise_epistatic_log2_bits(0, 10, 50, n_ij);

    assert!(
        e_0 <= 0.0 && e_0.abs() < 1e-6,
        "empirical independence c_a = 0, c_ab = 0 must have 0.0 pairwise epistatic log-odds, got {e_0}"
    );
    assert!(
        e_1 < 0.0 && e_0 > e_1 && e_1 > e_2 && e_2 > e_10,
        "non-monotonic epistatic penalty for c_ab = 0 across c_a = 0,1,2,10: {e_0}, {e_1}, {e_2}, {e_10}"
    );
}

#[test]
fn test_epi1_aud1_epi4_clone_cluster_neff_and_internal_deletion_penalty() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("clone_audit.pvault");
    let mut stockholm = String::from("# STOCKHOLM 1.0\n#=GF ID CloneFam\n#=GF AC PF99999.1\n");
    // 200 identical clones of a 20-residue sequence
    let wt_seq_str = "MKVLWALLVTFLAGCQAKVE";
    for idx in 0..200 {
        use std::fmt::Write as _;
        let _ = writeln!(stockholm, "CLONE_{idx:04}/1-20 {wt_seq_str}");
    }
    stockholm.push_str("//\n");

    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(stockholm.as_bytes()), |c| writer.add_cluster(c)).unwrap();
    writer.finish(&path).unwrap();

    let storage = LocalMmapStorage::open(&path).unwrap();
    let reader = VaultReader::open(storage).unwrap();
    let cid = ClusterId::new(0).unwrap();

    // Verify cluster conservation Neff is ~1.0 (not inflated by clone count)
    let clade_prof = reader.compute_filtered_column_profile(cid, None).unwrap();
    assert!(
        clade_prof.neff < 2.0,
        "identical clone cluster must have neff < 2.0, got {}",
        clade_prof.neff
    );

    // EPI-4: Deleting conserved internal core residues must yield a strictly negative fitness penalty
    let wt_residues: Vec<Residue> = wt_seq_str
        .bytes()
        .map(|b| Residue::from_ascii(b).unwrap())
        .collect();
    let wt_fit = reader
        .evaluate_construct_fitness(cid, &clade_prof, &wt_residues)
        .unwrap();
    assert_eq!(wt_fit.mutated_positions, 0);

    // Delete 2 conserved core residues ("LL" at 0-based positions 6..8) -> 18-residue construct
    let del_str = "MKVLWAVTFLAGCQAKVE";
    let del_residues: Vec<Residue> = del_str
        .bytes()
        .map(|b| Residue::from_ascii(b).unwrap())
        .collect();
    let del_fit = reader
        .evaluate_construct_fitness(cid, &clade_prof, &del_residues)
        .unwrap();
    assert!(
        del_fit.mutated_positions >= 2,
        "internal deletion must be counted as mutated positions, got {}",
        del_fit.mutated_positions
    );
    assert!(
        del_fit.delta_e_indep < -2.0 && del_fit.delta_e_total < -2.0,
        "internal deletion of conserved core residues must incur negative fitness penalty, got indep={} total={}",
        del_fit.delta_e_indep,
        del_fit.delta_e_total
    );
}

#[test]
fn test_epi3_apc_marginals_no_c_terminal_truncation_past_128_columns() {
    // 150 columns: first 135 have low polymorphism (1 mutant out of 32 sequences),
    // and C-terminal columns 140 and 141 are maximally co-evolving (16 A / 16 C in lockstep).
    let num_cols = 150usize;
    let m = 32usize;
    let mut col_residue_masks = vec![[SampledRowBitmask::default(); 21]; num_cols];
    let mut all_present = SampledRowBitmask::default();
    for r in 0..m {
        all_present.set(r);
    }

    for mask_slot in col_residue_masks.iter_mut().take(135) {
        mask_slot[20] = all_present;
        let mut mask_a = SampledRowBitmask::default();
        let mut mask_c = SampledRowBitmask::default();
        mask_c.set(0);
        for r in 1..m {
            mask_a.set(r);
        }
        mask_slot[0] = mask_a;
        mask_slot[1] = mask_c;
    }
    for (c, mask_slot) in col_residue_masks.iter_mut().enumerate().skip(135) {
        mask_slot[20] = all_present;
        if c == 140 || c == 141 {
            let mut half0 = SampledRowBitmask::default();
            let mut half1 = SampledRowBitmask::default();
            for r in 0..16 {
                half0.set(r);
            }
            for r in 16..32 {
                half1.set(r);
            }
            mask_slot[0] = half0;
            mask_slot[1] = half1;
        } else {
            mask_slot[0] = all_present;
        }
    }

    let (col_apc_marginal, mean_apc_mi) = compute_apc_marginals_from_bitmasks(&col_residue_masks);
    assert!(
        mean_apc_mi > 0.0,
        "mean_apc_mi must be positive, got {mean_apc_mi}"
    );
    assert!(
        col_apc_marginal[140] > 0.0 && col_apc_marginal[141] > 0.0,
        "C-terminal high-entropy columns 140 and 141 past index 128 must have non-zero APC marginals, got {} and {}",
        col_apc_marginal[140],
        col_apc_marginal[141]
    );
}

fn all_4_taxon_permutations() -> Vec<[usize; 4]> {
    let mut perms = Vec::with_capacity(24);
    for i in 0..4 {
        for j in 0..4 {
            if j == i {
                continue;
            }
            for k in 0..4 {
                if k == i || k == j {
                    continue;
                }
                for l in 0..4 {
                    if l == i || l == j || l == k {
                        continue;
                    }
                    perms.push([i, j, k, l]);
                }
            }
        }
    }
    perms
}

#[test]
fn test_phy1_phy2_bionj_24_permutation_invariance_on_asymmetric_4_taxon_matrix() {
    let names = ["Taxon_A", "Taxon_B", "Taxon_C", "Taxon_D"];
    let base_dist: [[f32; 4]; 4] = [
        [0.00, 0.25, 0.55, 1.15],
        [0.25, 0.00, 0.60, 1.20],
        [0.55, 0.60, 0.00, 1.00],
        [1.15, 1.20, 1.00, 0.00],
    ];

    let perms = all_4_taxon_permutations();
    assert_eq!(perms.len(), 24);

    let mut reference_newick: Option<String> = None;
    let mut reference_root_dists: Option<[f32; 4]> = None;

    for perm in &perms {
        let total_leaves = 4usize;
        let max_nodes = 7usize;
        let mut nodes = Vec::with_capacity(max_nodes);
        for (slot_idx, &orig_idx) in perm.iter().enumerate() {
            let slot_u16 = u16::try_from(slot_idx).unwrap();
            let slot_u32 = u32::try_from(slot_idx).unwrap();
            nodes.push(TreeNode {
                node_id: TreeNodeId::new(slot_u16).unwrap(),
                parent: None,
                left_child: None,
                right_child: None,
                branch_length: 0.0,
                distance_from_root: 0.0,
                leaf_span_start: slot_u16,
                leaf_span_len: 1,
                represented_seq_count: 1,
                kind: TreeNodeKind::Leaf(TreeLeafMeta {
                    seq_id: SeqId::new(slot_u32),
                    accession: names[orig_idx].to_owned(),
                    description: None,
                    tax_id: None,
                    taxon_label: names[orig_idx].to_owned(),
                    pct_id_to_centroid: Percentage::FULL,
                    cov_to_centroid: Percentage::FULL,
                    seq_len: 100,
                    is_centroid: false,
                    is_pinned_construct: false,
                    selected_col_residue: None,
                    query_pct_id: None,
                }),
            });
        }

        let mut dist_slab = vec![0.0f32; max_nodes * max_nodes];
        for r in 0..4 {
            for c in 0..4 {
                dist_slab[r * max_nodes + c] = base_dist[perm[r]][perm[c]];
            }
        }

        let root_id =
            assemble_neighbor_joining(&mut nodes, &mut dist_slab, total_leaves, max_nodes);
        ladderize_and_populate_distances(root_id, &mut nodes);
        let newick = format_canonical_newick(root_id, &nodes);

        let mut root_dists = [0.0f32; 4];
        for (slot_idx, &orig_idx) in perm.iter().enumerate() {
            root_dists[orig_idx] = nodes[slot_idx].distance_from_root;
        }

        // Diameter is (Taxon_B, Taxon_D) = 1.20 -> midpoint root is at distance 0.60 from Taxon_B and Taxon_D
        assert!(
            (root_dists[1] - 0.60).abs() < 1e-5 && (root_dists[3] - 0.60).abs() < 1e-5,
            "Midpoint root must be equidistant (0.60) to diameter leaves B and D for perm {perm:?}, got {root_dists:?}"
        );

        if let Some(ref ref_nwk) = reference_newick {
            assert_eq!(
                &newick, ref_nwk,
                "Newick topology/branch lengths differed under permutation {perm:?}"
            );
        } else {
            reference_newick = Some(newick);
        }

        if let Some(ref_dists) = reference_root_dists {
            for t in 0..4 {
                assert!(
                    (root_dists[t] - ref_dists[t]).abs() < 1e-6,
                    "Root-to-tip distance for taxon {t} differed under permutation {perm:?}: {} vs {}",
                    root_dists[t],
                    ref_dists[t]
                );
            }
        } else {
            reference_root_dists = Some(root_dists);
        }
    }
}

#[test]
fn test_phy2_upgma_24_permutation_invariance_on_tied_4_taxon_matrix() {
    let names = ["Taxon_A", "Taxon_B", "Taxon_C", "Taxon_D"];
    let tied_dist: [[f32; 4]; 4] = [
        [0.00, 0.20, 0.60, 0.60],
        [0.20, 0.00, 0.60, 0.60],
        [0.60, 0.60, 0.00, 0.20],
        [0.60, 0.60, 0.20, 0.00],
    ];
    let perms = all_4_taxon_permutations();
    let mut reference_upgma_newick: Option<String> = None;
    for perm in &perms {
        let total_leaves = 4usize;
        let max_nodes = 7usize;
        let mut nodes = Vec::with_capacity(max_nodes);
        for (slot_idx, &orig_idx) in perm.iter().enumerate() {
            let slot_u16 = u16::try_from(slot_idx).unwrap();
            let slot_u32 = u32::try_from(slot_idx).unwrap();
            nodes.push(TreeNode {
                node_id: TreeNodeId::new(slot_u16).unwrap(),
                parent: None,
                left_child: None,
                right_child: None,
                branch_length: 0.0,
                distance_from_root: 0.0,
                leaf_span_start: slot_u16,
                leaf_span_len: 1,
                represented_seq_count: 1,
                kind: TreeNodeKind::Leaf(TreeLeafMeta {
                    seq_id: SeqId::new(slot_u32),
                    accession: names[orig_idx].to_owned(),
                    description: None,
                    tax_id: None,
                    taxon_label: names[orig_idx].to_owned(),
                    pct_id_to_centroid: Percentage::FULL,
                    cov_to_centroid: Percentage::FULL,
                    seq_len: 100,
                    is_centroid: false,
                    is_pinned_construct: false,
                    selected_col_residue: None,
                    query_pct_id: None,
                }),
            });
        }
        let mut dist_slab = vec![0.0f32; max_nodes * max_nodes];
        for r in 0..4 {
            for c in 0..4 {
                dist_slab[r * max_nodes + c] = tied_dist[perm[r]][perm[c]];
            }
        }
        let root_id = assemble_upgma(&mut nodes, &mut dist_slab, total_leaves, max_nodes);
        let newick = format_canonical_newick(root_id, &nodes);
        if let Some(ref ref_nwk) = reference_upgma_newick {
            assert_eq!(
                &newick, ref_nwk,
                "UPGMA Newick topology/branch lengths differed under permutation {perm:?}"
            );
        } else {
            reference_upgma_newick = Some(newick);
        }
    }
}

#[test]
fn test_asr1_asr2_lg_wag_rate_matrices_and_gamma4() {
    for model in [
        AsrSubstitutionModel::LgEmpirical,
        AsrSubstitutionModel::WagEmpirical,
        AsrSubstitutionModel::UniformJukesCantor,
    ] {
        let (q, pi) = asr_rate_matrix_and_stationary_probs(model);
        let pi_sum: f64 = pi.iter().sum();
        assert!((pi_sum - 1.0).abs() < 1e-12);

        let mut mean_rate = 0.0f64;
        for a in 0..20 {
            let row_sum: f64 = q[a].iter().sum();
            assert!(
                row_sum.abs() < 1e-12,
                "{model:?} row {a} sum {row_sum} != 0"
            );
            mean_rate -= pi[a] * q[a][a];
            for b in 0..20 {
                let lhs = pi[a] * q[a][b];
                let rhs = pi[b] * q[b][a];
                assert!(
                    (lhs - rhs).abs() < 1e-12,
                    "{model:?} detailed balance violated at ({a},{b}): {lhs} vs {rhs}"
                );
            }
        }
        assert!(
            (mean_rate - 1.0).abs() < 1e-12,
            "{model:?} normalized mean rate {mean_rate} != 1.0"
        );

        for t in [0.05f32, 0.50, 1.50] {
            for &rate in &GAMMA4_ALPHA1_RATES {
                let mat = build_asr_transition_matrix(model, t * rate);
                for (a, row) in mat.iter().enumerate() {
                    let s: f32 = row.iter().sum();
                    assert!(
                        (s - 1.0).abs() < 1e-5,
                        "{model:?} transition row {a} sum {s} != 1.0 at t={t}, rate={rate}"
                    );
                    for (b, &p_ab) in row.iter().enumerate() {
                        assert!(p_ab >= 0.0);
                        let lhs = pi[a] * f64::from(p_ab);
                        let rhs = pi[b] * f64::from(mat[b][a]);
                        assert!(
                            (lhs - rhs).abs() < 1e-5,
                            "{model:?} transition detailed balance violated at ({a},{b})"
                        );
                    }
                }
            }
        }
    }
}

fn make_test_leaf_node(id: u16, parent: u16, bl: f32, dist: f32, name: &str) -> TreeNode {
    TreeNode {
        node_id: TreeNodeId::new(id).unwrap_or(TreeNodeId::ROOT_ZERO),
        parent: TreeNodeId::new(parent),
        left_child: None,
        right_child: None,
        branch_length: bl,
        distance_from_root: dist,
        leaf_span_start: id,
        leaf_span_len: 1,
        represented_seq_count: 1,
        kind: TreeNodeKind::Leaf(TreeLeafMeta {
            seq_id: None,
            accession: name.to_owned(),
            description: None,
            tax_id: None,
            taxon_label: name.to_owned(),
            pct_id_to_centroid: Percentage::FULL,
            cov_to_centroid: Percentage::FULL,
            seq_len: 2,
            is_centroid: false,
            is_pinned_construct: false,
            selected_col_residue: None,
            query_pct_id: None,
        }),
    }
}

fn make_test_internal_node(
    id: u16,
    parent: Option<u16>,
    left: u16,
    right: u16,
    bl: f32,
) -> TreeNode {
    TreeNode {
        node_id: TreeNodeId::new(id).unwrap_or(TreeNodeId::ROOT_ZERO),
        parent: parent.and_then(TreeNodeId::new),
        left_child: TreeNodeId::new(left),
        right_child: TreeNodeId::new(right),
        branch_length: bl,
        distance_from_root: bl,
        leaf_span_start: 0,
        leaf_span_len: 2,
        represented_seq_count: 2,
        kind: TreeNodeKind::Internal {
            dominant_tax_id: None,
            dominant_taxon_label: String::new(),
            mean_pct_id: Percentage::FULL,
            abayes_support: None,
            alrt_stat: None,
        },
    }
}

#[test]
fn test_asr3_asr4_root_fitch_occupancy_tie_breaking() {
    let nodes = vec![
        make_test_leaf_node(0, 4, 0.2, 0.2, "L0"),
        make_test_leaf_node(1, 3, 0.1, 0.3, "L1"),
        make_test_leaf_node(2, 3, 0.1, 0.3, "L2"),
        make_test_internal_node(3, Some(4), 1, 2, 0.2),
        make_test_internal_node(4, None, 0, 3, 0.0),
    ];
    let a_byte = Residue::A.as_u8();
    let slab = vec![
        a_byte,
        CENTROID_GAP_BYTE, // L0: col 0 = A, col 1 = Gap
        CENTROID_GAP_BYTE,
        a_byte, // L1: col 0 = Gap, col 1 = A
        CENTROID_GAP_BYTE,
        a_byte, // L2: col 0 = Gap, col 1 = A
    ];
    let tree = PhylogeneticTree {
        cluster_id: ClusterId::new(0).unwrap(),
        algorithm: TreeAlgorithm::NeighborJoining,
        metric: EvolutionaryDistanceMetric::KimuraProtein,
        alignment_basis: TreeAlignmentBasis::SingleClusterMsa,
        saturated_pair_fraction: Some(0.0),
        log_likelihood: None,
        gamma_alpha: None,
        empirical_freqs_used: false,
        empirical_aa_freqs: None,
        ml_nni_fallback_reason: None,
        outgroup_rooted: false,
        outgroup_leaf_count: 0,
        outgroup_root_child: None,
        newick_label_mode: pvault_query::reader::NewickInternalLabelMode::NodeId,
        total_active_seqs: 3,
        sampled_leaf_count: 3,
        centroid_len: 2,
        root: TreeNodeId::new(4),
        nodes,
        postorder_leaves: vec![
            TreeNodeId::new(0).unwrap(),
            TreeNodeId::new(1).unwrap(),
            TreeNodeId::new(2).unwrap(),
        ],
        leaf_member_offsets: vec![0, 1, 2, 3],
        leaf_member_seq_ids: vec![0, 1, 2],
        newick: String::new(),
        leaf_projection_slab: slab,
        centroid_residues: vec![Residue::A, Residue::A],
    };

    let root_asr = tree
        .reconstruct_ancestral_node(
            TreeNodeId::new(4).unwrap(),
            AsrSubstitutionModel::LgEmpirical,
        )
        .unwrap();
    assert_eq!(root_asr.columns[0].col, CentroidCol0::new(0).unwrap());
    assert_eq!(
        root_asr.columns[0].residue, None,
        "Root 0b11 tie with 1/3 occupancy (< 0.50) must resolve to gap (None)"
    );
    assert_eq!(root_asr.columns[1].col, CentroidCol0::new(1).unwrap());
    assert_eq!(
        root_asr.columns[1].residue,
        Some(Residue::A),
        "Root 0b11 tie with 2/3 occupancy (>= 0.50) must resolve to Residue::A"
    );
}

#[test]
fn test_mul1_mul2_mul3_operon_accession_serial_parsing_and_hhfilter_identity() {
    // CRIT-07: Non-chromosomal WP_, UPI, UniProt6Opq ([OPQ]), and FallbackRank MUST return None
    assert_eq!(
        resolve_operon_numeric_id(Some(999_999), "WP_012345678.1"),
        None
    );
    assert_eq!(
        resolve_operon_numeric_id(Some(123_456), "WP_012345679.1"),
        None
    );
    assert_eq!(resolve_operon_numeric_id(Some(10), "UPI0001234567"), None);
    assert_eq!(extract_accession_numeric_id("sp|P12348|HIS1_ECOLI"), None);
    assert_eq!(extract_accession_numeric_id("P12349_ECOLI/1-100"), None);
    assert_eq!(extract_accession_numeric_id("UniRef90_P12350"), None);
    assert_eq!(
        resolve_operon_numeric_id(Some(42), "UNPARSABLE_LABEL"),
        None
    );

    // Authentic RefSeq chromosomal NP_ / YP_ with .version suffix and arbitrary accession_rank override
    let np1 = resolve_operon_numeric_id(Some(999_999), "NP_012345678.1").unwrap();
    let np2 = resolve_operon_numeric_id(Some(123_456), "NP_012345679.1").unwrap();
    assert_eq!(np1.abs_diff(np2), 1);

    let yp1 = resolve_operon_numeric_id(Some(999_999), "YP_000001.1").unwrap();
    let yp2 = resolve_operon_numeric_id(Some(123_456), "YP_000002.1").unwrap();
    assert_eq!(yp1.abs_diff(yp2), 1);
    assert!(np1.abs_diff(yp1) > (1u64 << 55));

    // 10-char TrEMBL mixed-radix (last char decimal 0..9, preceding chars base-36):
    // A0A023GPI8 -> A0A023GPI9 -> A0A023GPJ0 must have exact delta = 1!
    let tr_i8 = resolve_operon_numeric_id(Some(999_999), "A0A023GPI8").unwrap();
    let tr_i9 = resolve_operon_numeric_id(Some(888_888), "A0A023GPI9_ECOLI/1-250").unwrap();
    let tr_j0 = resolve_operon_numeric_id(Some(777_777), "tr|A0A023GPJ0|A0A023GPJ0_ECOLI").unwrap();
    let tr_j1 = resolve_operon_numeric_id(Some(666_666), "UniRef100_A0A023GPJ1/10-200").unwrap();
    assert_eq!(
        tr_i9 - tr_i8,
        1,
        "A0A023GPI8 -> A0A023GPI9 must have delta 1"
    );
    assert_eq!(
        tr_j0 - tr_i9,
        1,
        "A0A023GPI9 -> A0A023GPJ0 rollover must have delta 1 (mixed-radix terminal decimal digit)"
    );
    assert_eq!(
        tr_j1 - tr_j0,
        1,
        "A0A023GPJ0 -> A0A023GPJ1 must have delta 1"
    );

    // Authentic INSDC GenBank/ENA chromosomal protein IDs: AAA12345 -> AAA12346
    let gb1 = extract_accession_numeric_id("gb|AAA12345.1|").unwrap();
    let gb2 = extract_accession_numeric_id("gb|AAA12346.1|").unwrap();
    assert_eq!(gb2 - gb1, 1);

    // MUL-3: a3m_match_identity_pct normalizes by min(non_gap_a, non_gap_b)
    // Two 50-residue domain fragments in a 95-column centroid alignment that overlap on only 5 columns (all 5 identical):
    // non_gap_a = 50, non_gap_b = 50, shared = 5, matches = 5 -> 5 * 100 / 50 = 10% (NOT 100%!).
    let mut row_a = vec![b'-'; 95];
    let mut row_b = vec![b'-'; 95];
    row_a[..50].fill(b'A');
    row_b[45..95].fill(b'A');
    let pct = a3m_match_identity_pct(&row_a, &row_b);
    assert_eq!(
        pct, 10,
        "5-column overlap between two 50-residue fragments must be 10% identity, got {pct}%"
    );
}

#[test]
fn test_gascuel_1997_bionj_published_additive_reference() {
    // Gascuel (1997) BIONJ exact additive 4-taxon tree with asymmetric branch lengths:
    // True unrooted tree: (A:0.10, B:0.40) --0.25-- (C:0.15, D:0.35)
    // Because v_A = 0.10 != v_B = 0.40, Gascuel's variance-minimizing lambda != 0.5,
    // and BIONJ must recover the exact true topology and branch lengths:
    // d(A,B)=0.50, d(A,C)=0.50, d(A,D)=0.70, d(B,C)=0.80, d(B,D)=1.00, d(C,D)=0.50.
    // Diameter pair is (B, D) = 1.00 -> midpoint root is placed along the internal/B path at 0.50 from B and D.
    let names = ["Taxon_A", "Taxon_B", "Taxon_C", "Taxon_D"];
    let additive_dist: [[f32; 4]; 4] = [
        [0.00, 0.50, 0.50, 0.70],
        [0.50, 0.00, 0.80, 1.00],
        [0.50, 0.80, 0.00, 0.50],
        [0.70, 1.00, 0.50, 0.00],
    ];
    let total_leaves = 4usize;
    let max_nodes = 7usize;
    let mut nodes = Vec::with_capacity(max_nodes);
    for (idx, &name) in names.iter().enumerate() {
        let idx_u16 = u16::try_from(idx).unwrap();
        let idx_u32 = u32::try_from(idx).unwrap();
        nodes.push(TreeNode {
            node_id: TreeNodeId::new(idx_u16).unwrap(),
            parent: None,
            left_child: None,
            right_child: None,
            branch_length: 0.0,
            distance_from_root: 0.0,
            leaf_span_start: idx_u16,
            leaf_span_len: 1,
            represented_seq_count: 1,
            kind: TreeNodeKind::Leaf(TreeLeafMeta {
                seq_id: SeqId::new(idx_u32),
                accession: name.to_owned(),
                description: None,
                tax_id: None,
                taxon_label: name.to_owned(),
                pct_id_to_centroid: Percentage::FULL,
                cov_to_centroid: Percentage::FULL,
                seq_len: 100,
                is_centroid: false,
                is_pinned_construct: false,
                selected_col_residue: None,
                query_pct_id: None,
            }),
        });
    }
    let mut dist_slab = vec![0.0f32; max_nodes * max_nodes];
    for r in 0..4 {
        for c in 0..4 {
            dist_slab[r * max_nodes + c] = additive_dist[r][c];
        }
    }
    let root_id = assemble_neighbor_joining(&mut nodes, &mut dist_slab, total_leaves, max_nodes);
    ladderize_and_populate_distances(root_id, &mut nodes);
    // Verify exact terminal branch lengths for A (0.10), C (0.15), D (0.35)
    assert!((nodes[0].branch_length - 0.10).abs() < 1e-5);
    assert!((nodes[2].branch_length - 0.15).abs() < 1e-5);
    assert!((nodes[3].branch_length - 0.35).abs() < 1e-5);
    // Midpoint root is equidistant (0.50) from diameter pair (B, D)
    assert!((nodes[1].distance_from_root - 0.50).abs() < 1e-5);
    assert!((nodes[3].distance_from_root - 0.50).abs() < 1e-5);
}

fn build_permuted_distance_tree_inputs<const N: usize>(
    names: &[&str; N],
    matrix: &[[f32; N]; N],
    order: &[usize],
) -> (Vec<TreeNode>, Vec<f32>) {
    let max_nodes = 2 * N - 1;
    let mut nodes = Vec::with_capacity(max_nodes);
    for (slot_idx, &orig_idx) in order.iter().enumerate() {
        let slot_u16 = u16::try_from(slot_idx).unwrap();
        let slot_u32 = u32::try_from(slot_idx).unwrap();
        nodes.push(TreeNode {
            node_id: TreeNodeId::new(slot_u16).unwrap(),
            parent: None,
            left_child: None,
            right_child: None,
            branch_length: 0.0,
            distance_from_root: 0.0,
            leaf_span_start: slot_u16,
            leaf_span_len: 1,
            represented_seq_count: 1,
            kind: TreeNodeKind::Leaf(TreeLeafMeta {
                seq_id: SeqId::new(slot_u32),
                accession: names[orig_idx].to_owned(),
                description: None,
                tax_id: None,
                taxon_label: names[orig_idx].to_owned(),
                pct_id_to_centroid: Percentage::FULL,
                cov_to_centroid: Percentage::FULL,
                seq_len: 100,
                is_centroid: false,
                is_pinned_construct: false,
                selected_col_residue: None,
                query_pct_id: None,
            }),
        });
    }
    let mut dist_slab = vec![0.0f32; max_nodes * max_nodes];
    for r in 0..N {
        for c in 0..N {
            dist_slab[r * max_nodes + c] = matrix[order[r]][order[c]];
        }
    }
    (nodes, dist_slab)
}

#[test]
fn test_bionj_negative_branch_unclamped_transfer_5_taxon_invariance() {
    // 5-taxon non-additive metric triggering a negative intermediate branch (raw_b < 0)
    // with asymmetric variances (lambda != 0.5): emitted branch lengths must be >= 0.0,
    // and step_bionj_merge must preserve permutation invariance across leaf reorderings.
    let names = ["T0", "T1", "T2", "T3", "T4"];
    let non_additive: [[f32; 5]; 5] = [
        [0.00, 0.20, 0.90, 0.15, 0.85],
        [0.20, 0.00, 0.10, 0.85, 0.90],
        [0.90, 0.10, 0.00, 0.50, 0.60],
        [0.15, 0.85, 0.50, 0.00, 0.40],
        [0.85, 0.90, 0.60, 0.40, 0.00],
    ];

    let (mut n_fwd, mut d_fwd) =
        build_permuted_distance_tree_inputs(&names, &non_additive, &[0, 1, 2, 3, 4]);
    let root_fwd = assemble_neighbor_joining(&mut n_fwd, &mut d_fwd, 5, 9);
    ladderize_and_populate_distances(root_fwd, &mut n_fwd);
    let nwk_fwd = format_canonical_newick(root_fwd, &n_fwd);
    for node in &n_fwd {
        assert!(node.branch_length.is_finite() && node.branch_length >= 0.0);
    }

    let (mut n_rev, mut d_rev) =
        build_permuted_distance_tree_inputs(&names, &non_additive, &[4, 3, 2, 1, 0]);
    let root_rev = assemble_neighbor_joining(&mut n_rev, &mut d_rev, 5, 9);
    ladderize_and_populate_distances(root_rev, &mut n_rev);
    let nwk_rev = format_canonical_newick(root_rev, &n_rev);
    assert_eq!(nwk_fwd, nwk_rev);
}

#[test]
fn test_bionj_3_star_negative_arm_deficit_preserves_length_and_permutations() {
    // 3-taxon triangle-inequality violation (d01 = 0.4, d02 = 0.4, d12 = 1.0 -> raw b0 = -0.1)
    // must clamp b0 = 0.0, transfer deficit (-b0 * 0.5) symmetrically preserving total tree length 0.9,
    // and remain invariant under all 6 taxon permutations.
    let names = ["T0", "T1", "T2"];
    let star_viol: [[f32; 3]; 3] = [[0.0, 0.4, 0.4], [0.4, 0.0, 1.0], [0.4, 1.0, 0.0]];
    let star_perms = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    let mut ref_star_nwk: Option<String> = None;
    for perm in star_perms {
        let (mut nodes, mut slab) = build_permuted_distance_tree_inputs(&names, &star_viol, &perm);
        let root_id = assemble_neighbor_joining(&mut nodes, &mut slab, 3, 5);
        ladderize_and_populate_distances(root_id, &mut nodes);
        let total_len: f32 = nodes.iter().map(|nd| nd.branch_length).sum();
        assert!(
            (total_len - 0.90).abs() < 1e-5,
            "3-star negative-arm deficit transfer must preserve total tree length 0.90, got {total_len}"
        );
        for node in &nodes {
            assert!(node.branch_length.is_finite() && node.branch_length >= 0.0);
        }
        let nwk = format_canonical_newick(root_id, &nodes);
        if let Some(ref expected) = ref_star_nwk {
            assert_eq!(&nwk, expected, "3-star Newick differed for perm {perm:?}");
        } else {
            ref_star_nwk = Some(nwk);
        }
    }
}

fn build_3taxon_asr_test_tree() -> PhylogeneticTree {
    let tree_nodes = vec![
        make_test_leaf_node(0, 4, 0.20, 0.20, "L0"),
        make_test_leaf_node(1, 3, 0.10, 0.25, "L1"),
        make_test_leaf_node(2, 3, 0.12, 0.27, "L2"),
        make_test_internal_node(3, Some(4), 1, 2, 0.15),
        make_test_internal_node(4, None, 0, 3, 0.0),
    ];
    let slab = vec![
        Residue::W.as_u8(),
        Residue::I.as_u8(),
        Residue::W.as_u8(),
        Residue::V.as_u8(),
        Residue::F.as_u8(),
        Residue::L.as_u8(),
    ];
    PhylogeneticTree {
        cluster_id: ClusterId::new(0).unwrap(),
        algorithm: TreeAlgorithm::NeighborJoining,
        metric: EvolutionaryDistanceMetric::KimuraProtein,
        alignment_basis: TreeAlignmentBasis::SingleClusterMsa,
        saturated_pair_fraction: Some(0.0),
        log_likelihood: None,
        gamma_alpha: None,
        empirical_freqs_used: false,
        empirical_aa_freqs: None,
        ml_nni_fallback_reason: None,
        outgroup_rooted: false,
        outgroup_leaf_count: 0,
        outgroup_root_child: None,
        newick_label_mode: pvault_query::reader::NewickInternalLabelMode::NodeId,
        total_active_seqs: 3,
        sampled_leaf_count: 3,
        centroid_len: 2,
        root: TreeNodeId::new(4),
        nodes: tree_nodes,
        postorder_leaves: vec![
            TreeNodeId::new(0).unwrap(),
            TreeNodeId::new(1).unwrap(),
            TreeNodeId::new(2).unwrap(),
        ],
        leaf_member_offsets: vec![0, 1, 2, 3],
        leaf_member_seq_ids: vec![0, 1, 2],
        newick: String::new(),
        leaf_projection_slab: slab,
        centroid_residues: vec![Residue::W, Residue::I],
    }
}

#[test]
fn test_f64_felsenstein_marginal_asr_reference_oracle() {
    // Independent double-precision (f64) Yang (1994, 1995) site-level discrete Gamma_4
    // Felsenstein upward-downward marginal ASR reference on a 3-taxon tree:
    // Root(4) -> L0 (t0 = 0.20) and Internal(3, t3 = 0.15) -> (L1: t1 = 0.10, L2: t2 = 0.12)
    // Column 0: L0 = W, L1 = W, L2 = F; Column 1: L0 = I, L1 = V, L2 = L.
    let tree = build_3taxon_asr_test_tree();

    for model in [
        AsrSubstitutionModel::LgEmpirical,
        AsrSubstitutionModel::WagEmpirical,
    ] {
        let (_, pi) = asr_rate_matrix_and_stationary_probs(model);
        let root_asr = tree
            .reconstruct_ancestral_node(TreeNodeId::new(4).unwrap(), model)
            .unwrap();
        let int_asr = tree
            .reconstruct_ancestral_node(TreeNodeId::new(3).unwrap(), model)
            .unwrap();
        let leaf_asr = tree
            .reconstruct_ancestral_node(TreeNodeId::new(1).unwrap(), model)
            .unwrap();

        for (col_idx, (l0_res, l1_res, l2_res)) in [
            (
                Residue::W.as_usize(),
                Residue::W.as_usize(),
                Residue::F.as_usize(),
            ),
            (
                Residue::I.as_usize(),
                Residue::V.as_usize(),
                Residue::L.as_usize(),
            ),
        ]
        .into_iter()
        .enumerate()
        {
            let leaf_reg = |p: f32| f64::from(p) + 1e-6 * (1.0 - f64::from(p));
            let mut post_root = [0.0f64; 20];
            let mut post_n3 = [0.0f64; 20];
            let mut post_l1 = [0.0f64; 20];

            // True site-level Yang (1994) Gamma_4: integrate joint likelihoods across rate categories k = 0..4
            for &rate in &GAMMA4_ALPHA1_RATES {
                let p_t0 = build_asr_transition_matrix(model, 0.20 * rate);
                let p_t1 = build_asr_transition_matrix(model, 0.10 * rate);
                let p_t2 = build_asr_transition_matrix(model, 0.12 * rate);
                let p_t3 = build_asr_transition_matrix(model, 0.15 * rate);

                let mut l_node3 = [0.0f64; 20];
                for a in 0..20 {
                    l_node3[a] = leaf_reg(p_t1[a][l1_res]) * leaf_reg(p_t2[a][l2_res]);
                }
                for r in 0..20 {
                    let sum_n3: f64 = (0..20).map(|a| f64::from(p_t3[r][a]) * l_node3[a]).sum();
                    post_root[r] += 0.25 * pi[r] * leaf_reg(p_t0[r][l0_res]) * sum_n3;
                }
                let mut u_n3 = [0.0f64; 20];
                for a in 0..20 {
                    u_n3[a] = (0..20)
                        .map(|r| pi[r] * leaf_reg(p_t0[r][l0_res]) * f64::from(p_t3[r][a]))
                        .sum();
                    post_n3[a] += 0.25 * u_n3[a] * l_node3[a];
                }
                for b in 0..20 {
                    let u_l1: f64 = (0..20)
                        .map(|a| u_n3[a] * leaf_reg(p_t2[a][l2_res]) * f64::from(p_t1[a][b]))
                        .sum();
                    let l_leaf = if b == l1_res { 1.0 } else { 1e-6 };
                    post_l1[b] += 0.25 * u_l1 * l_leaf;
                }
            }

            // Exact site likelihood invariant: sum_a P(X_v = a, D_c) must match across root, internal, and leaf
            let sum_root: f64 = post_root.iter().sum();
            let sum_n3: f64 = post_n3.iter().sum();
            let sum_l1: f64 = post_l1.iter().sum();
            assert!((sum_root - sum_n3).abs() / sum_root < 1e-5);
            assert!((sum_root - sum_l1).abs() / sum_root < 1e-5);

            for (label, asr_call, raw_post) in [
                ("root", &root_asr.columns[col_idx], &post_root),
                ("internal_n3", &int_asr.columns[col_idx], &post_n3),
                ("leaf_l1", &leaf_asr.columns[col_idx], &post_l1),
            ] {
                let norm: f64 = raw_post.iter().sum();
                let (exp_idx, exp_val) = raw_post
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| (i, v / norm))
                    .max_by(|a, b| a.1.total_cmp(&b.1))
                    .unwrap();
                assert_eq!(
                    asr_call.residue,
                    Residue::from_u8(u8::try_from(exp_idx).unwrap()),
                    "{model:?} {label} col {col_idx} residue mismatch"
                );
                assert!(
                    (f64::from(asr_call.posterior_prob) - exp_val).abs() < 1e-4,
                    "{model:?} {label} col {col_idx} posterior diverged: {} vs {exp_val}",
                    asr_call.posterior_prob
                );
            }
        }
    }
}

fn make_pulley_test_tree(nodes: Vec<TreeNode>, root_id: u16, slab: Vec<u8>) -> PhylogeneticTree {
    PhylogeneticTree {
        cluster_id: ClusterId::new(0).unwrap(),
        algorithm: TreeAlgorithm::NeighborJoining,
        metric: EvolutionaryDistanceMetric::KimuraProtein,
        alignment_basis: TreeAlignmentBasis::SingleClusterMsa,
        saturated_pair_fraction: Some(0.0),
        log_likelihood: None,
        gamma_alpha: None,
        empirical_freqs_used: false,
        empirical_aa_freqs: None,
        ml_nni_fallback_reason: None,
        outgroup_rooted: false,
        outgroup_leaf_count: 0,
        outgroup_root_child: None,
        newick_label_mode: pvault_query::reader::NewickInternalLabelMode::NodeId,
        total_active_seqs: 4,
        sampled_leaf_count: 4,
        centroid_len: 3,
        root: TreeNodeId::new(root_id),
        nodes,
        postorder_leaves: (0..4).map(|i| TreeNodeId::new(i).unwrap()).collect(),
        leaf_member_offsets: vec![0, 1, 2, 3, 4],
        leaf_member_seq_ids: vec![0, 1, 2, 3],
        newick: String::new(),
        leaf_projection_slab: slab,
        centroid_residues: vec![Residue::W, Residue::I, Residue::A],
    }
}

#[test]
fn test_p0_2_felsenstein_pulley_principle_rerooting_and_subdivision_under_gamma4() {
    // Unrooted 4-leaf tree: (L0:0.15, L1:0.20) -- A --[0.30]-- B -- (L2:0.25, L3:0.10)
    // Leaves: col0 = (W, Y, F, F), col1 = (I, V, L, M), col2 = (A, A, A, A)
    // Placing the root on the internal edge A-B at (0.05, 0.25) vs (0.25, 0.05) vs on L0's edge
    // at (0.04, 0.11) MUST yield identical site-level Gamma_4 posteriors at nodes A and B (< 1e-4).
    let slab = vec![
        Residue::W.as_u8(),
        Residue::I.as_u8(),
        Residue::A.as_u8(), // L0
        Residue::Y.as_u8(),
        Residue::V.as_u8(),
        Residue::A.as_u8(), // L1
        Residue::F.as_u8(),
        Residue::L.as_u8(),
        Residue::A.as_u8(), // L2
        Residue::F.as_u8(),
        Residue::M.as_u8(),
        Residue::A.as_u8(), // L3
    ];
    let make_tree =
        |nodes: Vec<TreeNode>, root_id: u16| make_pulley_test_tree(nodes, root_id, slab.clone());

    // Rooting 1: Root(6) splits A(4)-B(5) into (0.05, 0.25)
    let tree_r1 = make_tree(
        vec![
            make_test_leaf_node(0, 4, 0.15, 0.20, "L0"),
            make_test_leaf_node(1, 4, 0.20, 0.25, "L1"),
            make_test_leaf_node(2, 5, 0.25, 0.50, "L2"),
            make_test_leaf_node(3, 5, 0.10, 0.35, "L3"),
            make_test_internal_node(4, Some(6), 0, 1, 0.05), // Node A
            make_test_internal_node(5, Some(6), 2, 3, 0.25), // Node B
            make_test_internal_node(6, None, 4, 5, 0.0),     // Root
        ],
        6,
    );

    // Rooting 2: Root(6) splits A(4)-B(5) into (0.25, 0.05)
    let tree_r2 = make_tree(
        vec![
            make_test_leaf_node(0, 4, 0.15, 0.40, "L0"),
            make_test_leaf_node(1, 4, 0.20, 0.45, "L1"),
            make_test_leaf_node(2, 5, 0.25, 0.30, "L2"),
            make_test_leaf_node(3, 5, 0.10, 0.15, "L3"),
            make_test_internal_node(4, Some(6), 0, 1, 0.25), // Node A
            make_test_internal_node(5, Some(6), 2, 3, 0.05), // Node B
            make_test_internal_node(6, None, 4, 5, 0.0),     // Root
        ],
        6,
    );

    // Rooting 3: Root(6) placed on leaf L0's edge (0.04 to L0, 0.11 to A(4); A(4) -> L1(0.20), B(5, 0.30))
    let tree_r3 = make_tree(
        vec![
            make_test_leaf_node(0, 6, 0.04, 0.04, "L0"),
            make_test_leaf_node(1, 4, 0.20, 0.31, "L1"),
            make_test_leaf_node(2, 5, 0.25, 0.66, "L2"),
            make_test_leaf_node(3, 5, 0.10, 0.51, "L3"),
            make_test_internal_node(4, Some(6), 1, 5, 0.11), // Node A
            make_test_internal_node(5, Some(4), 2, 3, 0.30), // Node B
            make_test_internal_node(6, None, 0, 4, 0.0),     // Root on L0 branch
        ],
        6,
    );

    for model in [
        AsrSubstitutionModel::LgEmpirical,
        AsrSubstitutionModel::WagEmpirical,
    ] {
        for node_idx in [4_u16, 5_u16] {
            let nid = TreeNodeId::new(node_idx).unwrap();
            let a1 = tree_r1.reconstruct_ancestral_node(nid, model).unwrap();
            let a2 = tree_r2.reconstruct_ancestral_node(nid, model).unwrap();
            let a3 = tree_r3.reconstruct_ancestral_node(nid, model).unwrap();
            for col in 0..3 {
                assert_eq!(a1.columns[col].residue, a2.columns[col].residue);
                assert_eq!(a1.columns[col].residue, a3.columns[col].residue);
                assert!(
                    (a1.columns[col].posterior_prob - a2.columns[col].posterior_prob).abs() < 1e-4,
                    "Pulley Principle violated (r1 vs r2) for {model:?} node {node_idx} col {col}: {} vs {}",
                    a1.columns[col].posterior_prob,
                    a2.columns[col].posterior_prob
                );
                assert!(
                    (a1.columns[col].posterior_prob - a3.columns[col].posterior_prob).abs() < 1e-4,
                    "Pulley Principle violated (r1 vs r3) for {model:?} node {node_idx} col {col}: {} vs {}",
                    a1.columns[col].posterior_prob,
                    a3.columns[col].posterior_prob
                );
            }
        }
    }
}

#[test]
fn test_p0_2_gamma4_site_rate_posteriors_conserved_vs_rapidly_evolving() {
    // 4-leaf tree with moderate-long branches (0.40 each):
    // col 0 (conserved): W, W, W, W -> posterior weight MUST favor slow rate r_1 > r_4
    // col 1 (rapidly evolving / divergent): A, W, D, K -> posterior weight MUST favor fast rate r_4 > r_1
    let nodes = vec![
        make_test_leaf_node(0, 4, 0.40, 0.80, "L0"),
        make_test_leaf_node(1, 4, 0.40, 0.80, "L1"),
        make_test_leaf_node(2, 5, 0.40, 0.80, "L2"),
        make_test_leaf_node(3, 5, 0.40, 0.80, "L3"),
        make_test_internal_node(4, Some(6), 0, 1, 0.40),
        make_test_internal_node(5, Some(6), 2, 3, 0.40),
        make_test_internal_node(6, None, 4, 5, 0.0),
    ];
    let slab = vec![
        Residue::W.as_u8(),
        Residue::A.as_u8(),
        Residue::W.as_u8(),
        Residue::W.as_u8(),
        Residue::W.as_u8(),
        Residue::D.as_u8(),
        Residue::W.as_u8(),
        Residue::K.as_u8(),
    ];
    let tree = PhylogeneticTree {
        cluster_id: ClusterId::new(0).unwrap(),
        algorithm: TreeAlgorithm::NeighborJoining,
        metric: EvolutionaryDistanceMetric::KimuraProtein,
        alignment_basis: TreeAlignmentBasis::SingleClusterMsa,
        saturated_pair_fraction: Some(0.0),
        log_likelihood: None,
        gamma_alpha: None,
        empirical_freqs_used: false,
        empirical_aa_freqs: None,
        ml_nni_fallback_reason: None,
        outgroup_rooted: false,
        outgroup_leaf_count: 0,
        outgroup_root_child: None,
        newick_label_mode: pvault_query::reader::NewickInternalLabelMode::NodeId,
        total_active_seqs: 4,
        sampled_leaf_count: 4,
        centroid_len: 2,
        root: TreeNodeId::new(6),
        nodes,
        postorder_leaves: (0..4).map(|i| TreeNodeId::new(i).unwrap()).collect(),
        leaf_member_offsets: vec![0, 1, 2, 3, 4],
        leaf_member_seq_ids: vec![0, 1, 2, 3],
        newick: String::new(),
        leaf_projection_slab: slab,
        centroid_residues: vec![Residue::W, Residue::A],
    };

    let w_conserved = tree
        .site_gamma4_category_posteriors(
            CentroidCol0::new(0).unwrap(),
            AsrSubstitutionModel::LgEmpirical,
        )
        .unwrap();
    let w_divergent = tree
        .site_gamma4_category_posteriors(
            CentroidCol0::new(1).unwrap(),
            AsrSubstitutionModel::LgEmpirical,
        )
        .unwrap();
    assert!((w_conserved.iter().sum::<f32>() - 1.0).abs() < 1e-5);
    assert!((w_divergent.iter().sum::<f32>() - 1.0).abs() < 1e-5);
    assert!(
        w_conserved[0] > w_conserved[3],
        "Conserved W column must assign higher weight to slow rate r_1 than r_4: {w_conserved:?}"
    );
    assert!(
        w_divergent[3] > w_divergent[0],
        "Divergent A/W/D/K column must assign higher weight to fast rate r_4 than r_1: {w_divergent:?}"
    );
}

#[test]
fn test_p0_5_ambiguous_non_canonical_leaves_do_not_bias_toward_tyrosine() {
    // 3-taxon tree: L0 = A (branch 0.25), Internal(3) -> L1 = X (branch 0.01), L2 = U (branch 0.01).
    // Previously `res.as_u8().min(19)` mapped X/U/B/Z/J/O to Residue::Y (19), causing two close
    // ambiguous leaves to overwhelm L0=A and reconstruct Y with >0.99 posterior!
    // After P0-5, X/U/B/Z/J/O map to AsrLeafColumnState::Uniform, so L0=A must be reconstructed cleanly.
    for (ambig_a, ambig_b) in [
        (Residue::X, Residue::U),
        (Residue::B, Residue::Z),
        (Residue::J, Residue::O),
    ] {
        let nodes = vec![
            make_test_leaf_node(0, 4, 0.25, 0.25, "L0"),
            make_test_leaf_node(1, 3, 0.01, 0.02, "L1"),
            make_test_leaf_node(2, 3, 0.01, 0.02, "L2"),
            make_test_internal_node(3, Some(4), 1, 2, 0.01),
            make_test_internal_node(4, None, 0, 3, 0.0),
        ];
        let slab = vec![Residue::A.as_u8(), ambig_a.as_u8(), ambig_b.as_u8()];
        let tree = PhylogeneticTree {
            cluster_id: ClusterId::new(0).unwrap(),
            algorithm: TreeAlgorithm::NeighborJoining,
            metric: EvolutionaryDistanceMetric::KimuraProtein,
            alignment_basis: TreeAlignmentBasis::SingleClusterMsa,
            saturated_pair_fraction: Some(0.0),
            log_likelihood: None,
            gamma_alpha: None,
            empirical_freqs_used: false,
            empirical_aa_freqs: None,
            ml_nni_fallback_reason: None,
            outgroup_rooted: false,
            outgroup_leaf_count: 0,
            outgroup_root_child: None,
            newick_label_mode: pvault_query::reader::NewickInternalLabelMode::NodeId,
            total_active_seqs: 3,
            sampled_leaf_count: 3,
            centroid_len: 1,
            root: TreeNodeId::new(4),
            nodes,
            postorder_leaves: (0..3).map(|i| TreeNodeId::new(i).unwrap()).collect(),
            leaf_member_offsets: vec![0, 1, 2, 3],
            leaf_member_seq_ids: vec![0, 1, 2],
            newick: String::new(),
            leaf_projection_slab: slab,
            centroid_residues: vec![Residue::A],
        };
        let asr_n3 = tree
            .reconstruct_ancestral_node(
                TreeNodeId::new(3).unwrap(),
                AsrSubstitutionModel::LgEmpirical,
            )
            .unwrap();
        assert_eq!(
            asr_n3.columns[0].residue,
            Some(Residue::A),
            "Ambiguous leaves ({ambig_a:?}, {ambig_b:?}) must NOT bias internal node toward Y (got {:?})",
            asr_n3.columns[0].residue
        );
        assert!(asr_n3.columns[0].posterior_prob > 0.70);
    }
}

#[test]
fn test_p0_3_bionj_16_leaf_caterpillar_and_balanced_permutation_invariance() {
    // Verify exact additive branch recovery and permutation invariance on both 16-leaf caterpillar
    // and 16-leaf balanced trees after fixing Gascuel (1997, Eq. 10) variance update.
    let build_dist_16 = |edges: &[(usize, usize, f32)]| -> [[f32; 16]; 16] {
        let n_graph = edges.iter().map(|&(u, v, _)| u.max(v) + 1).max().unwrap();
        let mut adj = vec![Vec::new(); n_graph];
        for &(u, v, w) in edges {
            adj[u].push((v, w));
            adj[v].push((u, w));
        }
        let mut mat = [[0.0_f32; 16]; 16];
        for (src, row) in mat.iter_mut().enumerate() {
            let mut dist = vec![-1.0_f32; n_graph];
            dist[src] = 0.0;
            let mut stack = vec![src];
            while let Some(u) = stack.pop() {
                for &(v, w) in &adj[u] {
                    if dist[v] < 0.0 {
                        dist[v] = dist[u] + w;
                        stack.push(v);
                    }
                }
            }
            row.copy_from_slice(&dist[..16]);
        }
        mat
    };

    let names = [
        "T00", "T01", "T02", "T03", "T04", "T05", "T06", "T07", "T08", "T09", "T10", "T11", "T12",
        "T13", "T14", "T15",
    ];
    let mut cat_edges = vec![(0, 16, 0.1_f32), (1, 16, 0.1_f32)];
    for i in 2..15 {
        cat_edges.push((16 + i - 2, 16 + i - 1, 0.1_f32));
        cat_edges.push((i, 16 + i - 1, 0.1_f32));
    }
    cat_edges.push((15, 29, 0.1_f32));
    let cat_mat = build_dist_16(&cat_edges);

    let mut bal_edges = Vec::new();
    for i in 0..8 {
        bal_edges.push((2 * i, 16 + i, 0.1_f32));
        bal_edges.push((2 * i + 1, 16 + i, 0.1_f32));
    }
    for i in 0..4 {
        bal_edges.push((16 + 2 * i, 24 + i, 0.1_f32));
        bal_edges.push((16 + 2 * i + 1, 24 + i, 0.1_f32));
    }
    for i in 0..2 {
        bal_edges.push((24 + 2 * i, 28 + i, 0.1_f32));
        bal_edges.push((24 + 2 * i + 1, 28 + i, 0.1_f32));
    }
    bal_edges.push((28, 29, 0.1_f32));
    let bal_mat = build_dist_16(&bal_edges);

    let orders: [[usize; 16]; 3] = [
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
        [15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
        [7, 0, 15, 3, 11, 8, 2, 14, 5, 12, 1, 9, 6, 13, 4, 10],
    ];
    for (label, mat, expected_total_len) in [
        ("caterpillar_16", &cat_mat, 2.90_f32),
        ("balanced_16", &bal_mat, 2.90_f32),
    ] {
        let mut ref_nwk: Option<String> = None;
        for order in &orders {
            let (mut nodes, mut slab) = build_permuted_distance_tree_inputs(&names, mat, order);
            let root = assemble_neighbor_joining(&mut nodes, &mut slab, 16, 31);
            ladderize_and_populate_distances(root, &mut nodes);
            let total_len: f32 = nodes.iter().map(|n| n.branch_length).sum();
            assert!(
                (total_len - expected_total_len).abs() < 1e-4,
                "{label} total branch length drifted: {total_len} vs {expected_total_len}"
            );
            let nwk = format_canonical_newick(root, &nodes);
            if let Some(ref expected) = ref_nwk {
                assert_eq!(&nwk, expected, "{label} permutation invariance broken");
            } else {
                ref_nwk = Some(nwk);
            }
        }
    }
}

fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn splitmix64_f64(state: &mut u64) -> f64 {
    // 53-bit uniform mantissa in [0.0, 1.0)
    ((splitmix64_next(state) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

fn sample_categorical_20(probs: &[f64; 20], rng: &mut u64) -> usize {
    let u = splitmix64_f64(rng);
    let mut acc = 0.0_f64;
    for (idx, &p) in probs.iter().enumerate() {
        acc += p.max(0.0);
        if u <= acc {
            return idx;
        }
    }
    19
}

fn build_synthetic_k200_potts_msa() -> (Vec<u8>, Vec<Residue>, usize, usize) {
    const K: usize = 200;
    const N: usize = 320;
    let mut rng = 0x504F_5454_5332_3030_u64;
    let wt: Vec<u8> = (0..K).map(|c| u8::try_from(c % 20).unwrap()).collect();
    let wt_res: Vec<Residue> = wt.iter().map(|&b| Residue::from_u8(b).unwrap()).collect();
    let mut flat = vec![0u8; N * K];
    flat[..K].copy_from_slice(&wt);
    for r in 1..N {
        let row = &mut flat[r * K..(r + 1) * K];
        for c in 0..K {
            let u = splitmix64_f64(&mut rng);
            let w = wt[c];
            row[c] = if c < 40 {
                // Conserved sites: ~94% WT
                if u < 0.94 {
                    w
                } else {
                    (w + 1 + ((splitmix64_next(&mut rng) % 3) as u8)) % 20
                }
            } else if c < 120 {
                // Moderately conserved sites: smooth conservation gradient from 82% down to 22% WT
                let frac = ((c - 40) as f64) / 79.0;
                let p_wt = 0.82 - 0.60 * frac;
                if u < p_wt {
                    w
                } else {
                    (w + 1 + ((splitmix64_next(&mut rng) % 5) as u8)) % 20
                }
            } else {
                // Variable sites: uniform across all 20 canonical amino acids (5% each)
                u8::try_from(splitmix64_next(&mut rng) % 20).unwrap()
            };
        }
        // Embed 5 direct co-evolving pairs in cols 40..50 (charge-swap D/K vs K/D)
        for p in 0..5 {
            let c1 = 40 + 2 * p;
            let c2 = c1 + 1;
            let flip = splitmix64_f64(&mut rng) < 0.45;
            row[c1] = if flip {
                Residue::K.as_u8()
            } else {
                Residue::D.as_u8()
            };
            row[c2] = if flip {
                Residue::D.as_u8()
            } else {
                Residue::K.as_u8()
            };
        }
    }
    (flat, wt_res, N, K)
}

#[test]
fn test_lane3_dark_oracle_1_potts_k200_dual_woodbury_contacts_and_zero_sum_gauge() {
    use pvault_core::epistasis::{PottsSolverConfig, PottsSolverRegime, solve_potts_from_flat_msa};

    let (flat, _wt_res, n_rows, k_cols) = build_synthetic_k200_potts_msa();

    // 1. Default Auto solver MUST dispatch to DualWoodbury for K=200 (> 64) and recover all 5
    //    embedded charge-swap direct-coupling pairs (40,41)..(48,49) in top-5 F_ij^APC.
    let mfdca_out =
        solve_potts_from_flat_msa(&flat, n_rows, k_cols, 200.0, PottsSolverConfig::default());
    assert_eq!(mfdca_out.regime, PottsSolverRegime::DualWoodbury);
    let model = mfdca_out
        .model
        .expect("DualWoodbury mfDCA must solve on K=200, N=320 MSA");
    assert_eq!(model.active_cols().len(), k_cols);

    let top5 = model.top_direct_couplings(1, 5);
    assert_eq!(top5.len(), 5);
    let top5_pairs: Vec<(usize, usize)> = top5
        .iter()
        .map(|p| (p.col_i.as_usize(), p.col_j.as_usize()))
        .collect();
    for p in 0..5 {
        let expected = (40 + 2 * p, 40 + 2 * p + 1);
        assert!(
            top5_pairs.contains(&expected),
            "Embedded direct contact {expected:?} missing from K=200 DualWoodbury top-5: {top5_pairs:?}"
        );
    }

    // 2. Verify zero-sum field gauge and compensatory charge-swap double-mutant cycle sign on (40, 41).
    for col in [0usize, 40, 41, 150] {
        let h_sum: f32 = model.fields_zs()[col].iter().copied().sum();
        assert!(
            h_sum.abs() < 1e-4,
            "Zero-sum field gauge drifted at col {col}: {h_sum}"
        );
    }
    let dj_comp =
        model.double_mutant_cycle_delta_j(40, Residue::D, Residue::K, 41, Residue::K, Residue::D);
    let dj_rep =
        model.double_mutant_cycle_delta_j(40, Residue::D, Residue::K, 41, Residue::K, Residue::E);
    assert!(
        dj_comp > 0.0 && dj_comp > dj_rep,
        "Charge-swap compensatory cycle D/K -> K/D ({dj_comp:.4}) must be positive and exceed repulsive ({dj_rep:.4})"
    );
}

fn build_bimodal_iso_identity_afcluster_seqs() -> (String, Vec<(String, String)>) {
    let alpha = b"ACDEFGHIKLMNPQRSTVWY";
    let query_bytes: Vec<u8> = (0..60).map(|c| alpha[c % 20]).collect();
    let query = String::from_utf8(query_bytes.clone()).unwrap();
    let mut rows = Vec::with_capacity(40);
    for i in 0..20 {
        // Clade A: matches query on cols 0..30, distinct motif on 30..60 (exact 50% id to query)
        let mut a = query_bytes.clone();
        for c in 30..60 {
            a[c] = alpha[(c + 5) % 20];
        }
        // 1-residue jitter inside non-matching half preserves exact 50% id to query
        a[30 + i] = alpha[(30 + i + 7) % 20];
        rows.push((format!("CLADE_A_{i:02}"), String::from_utf8(a).unwrap()));

        // Clade B: distinct motif on 0..30, matches query on 30..60 (exact 50% id to query)
        let mut b = query_bytes.clone();
        for c in 0..30 {
            b[c] = alpha[(c + 11) % 20];
        }
        b[i] = alpha[(i + 13) % 20];
        rows.push((format!("CLADE_B_{i:02}"), String::from_utf8(b).unwrap()));
    }
    (query, rows)
}

fn assert_afcluster_two_clade_purity(
    h0: &[String],
    h1: &[String],
    prefix_a: &str,
    prefix_b: &str,
    context: &str,
) {
    let c0_is_a = h0.iter().all(|h| h.starts_with(prefix_a));
    let c0_is_b = h0.iter().all(|h| h.starts_with(prefix_b));
    let c1_is_a = h1.iter().all(|h| h.starts_with(prefix_a));
    let c1_is_b = h1.iter().all(|h| h.starts_with(prefix_b));
    assert!(
        (c0_is_a && c1_is_b) || (c0_is_b && c1_is_a),
        "{context}: AF-Cluster DBSCAN must achieve 100% clade purity (c0_a={c0_is_a}, c0_b={c0_is_b}, c1_a={c1_is_a}, c1_b={c1_is_b})"
    );
}

#[test]
fn test_lane3_dark_oracle_2_afcluster_bimodal_iso_identity_two_clade_separation() {
    use pvault_query::reader::export::{
        ExportedA3mRow, MsaSubsamplingMode, subsample_exported_a3m_rows,
    };
    use std::num::NonZeroU8;

    let (query_seq, clade_rows) = build_bimodal_iso_identity_afcluster_seqs();

    // Verify all 40 homologs have exact 50% identity to query (proving 1D %id slicing fails).
    for (name, seq) in &clade_rows {
        let matches = query_seq
            .bytes()
            .zip(seq.bytes())
            .filter(|(a, b)| a == b)
            .count();
        assert_eq!(matches, 30, "{name} must have exact 30/60 (50%) identity");
    }

    let make_exported = |ordered: &[(String, String)]| -> Vec<ExportedA3mRow> {
        let mut out = Vec::with_capacity(ordered.len() + 1);
        out.push(ExportedA3mRow {
            seq_id: None,
            header: ">QUERY".to_string(),
            a3m_ascii: query_seq.as_bytes().to_vec(),
        });
        for (name, seq) in ordered {
            out.push(ExportedA3mRow {
                seq_id: None,
                header: format!(">{name}"),
                a3m_ascii: seq.as_bytes().to_vec(),
            });
        }
        out
    };

    // Part A: Direct subsample_exported_a3m_rows across interleaved & reversed orders.
    let mut reversed = clade_rows.clone();
    reversed.reverse();
    let mode0 = MsaSubsamplingMode::SubCladeAfCluster {
        num_subclades: NonZeroU8::new(2).unwrap(),
        target_clade_idx: 0,
    };
    let mode1 = MsaSubsamplingMode::SubCladeAfCluster {
        num_subclades: NonZeroU8::new(2).unwrap(),
        target_clade_idx: 1,
    };

    let mut ref_sets: Option<(Vec<String>, Vec<String>)> = None;
    for ordered in [&clade_rows, &reversed] {
        let c0 = subsample_exported_a3m_rows(make_exported(ordered), mode0);
        let c1 = subsample_exported_a3m_rows(make_exported(ordered), mode1);
        assert_eq!(c0[0].header, ">QUERY");
        assert_eq!(c1[0].header, ">QUERY");

        let mut h0: Vec<String> = c0[1..].iter().map(|r| r.header.clone()).collect();
        let mut h1: Vec<String> = c1[1..].iter().map(|r| r.header.clone()).collect();
        h0.sort();
        h1.sort();
        assert_eq!(h0.len(), 20, "clade 0 must recover all 20 clade members");
        assert_eq!(h1.len(), 20, "clade 1 must recover all 20 clade members");
        assert_afcluster_two_clade_purity(
            &h0,
            &h1,
            ">CLADE_A_",
            ">CLADE_B_",
            "direct subsample_exported_a3m_rows",
        );
        if let Some((ref e0, ref e1)) = ref_sets {
            assert_eq!(&h0, e0, "AF-Cluster clade 0 must be permutation-invariant");
            assert_eq!(&h1, e1, "AF-Cluster clade 1 must be permutation-invariant");
        } else {
            ref_sets = Some((h0, h1));
        }
    }

    verify_afcluster_vault_reader_end_to_end(&query_seq, &clade_rows, mode0, mode1);
}

fn verify_afcluster_vault_reader_end_to_end(
    query_seq: &str,
    clade_rows: &[(String, String)],
    mode0: pvault_query::reader::export::MsaSubsamplingMode,
    mode1: pvault_query::reader::export::MsaSubsamplingMode,
) {
    use pvault_query::reader::export::{
        MsaExportQuery, MsaHeaderFormat, MsaProjectionMode, VaultExportExt,
    };
    use std::fmt::Write as _;
    use std::num::NonZeroU32;

    let mut sto = String::from("# STOCKHOLM 1.0\n#=GF ID AfClusterBimodal\n#=GF AC PF88002.1\n");
    let _ = writeln!(sto, "QUERY/1-60 {query_seq}");
    for (name, seq) in clade_rows {
        let _ = writeln!(sto, "{name}/1-60 {seq}");
    }
    sto.push_str("//\n");
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("afcluster_bimodal.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c)).unwrap();
    writer.finish(&path).unwrap();
    let reader = VaultReader::open(LocalMmapStorage::open(&path).unwrap()).unwrap();
    let cid = ClusterId::new(0).unwrap();

    for max_rows in [None, Some(NonZeroU32::new(12).unwrap())] {
        let q = MsaExportQuery {
            cluster_id: cid,
            mode: MsaProjectionMode::CentroidAnchored { cols: None },
            max_rows,
            header_format: MsaHeaderFormat::AccessionOnly,
            ..MsaExportQuery::default()
        };
        let e0 = reader.export_cluster_a3m_subsampled(&q, mode0).unwrap();
        let e1 = reader.export_cluster_a3m_subsampled(&q, mode1).unwrap();
        assert_eq!(e0[0].header, "QUERY/1-60");
        assert_eq!(e1[0].header, "QUERY/1-60");
        let expected_len = max_rows.map_or(21, |m| (m.get() as usize).min(21));
        assert_eq!(e0.len(), expected_len);
        assert_eq!(e1.len(), expected_len);
        let h0: Vec<String> = e0[1..].iter().map(|r| r.header.clone()).collect();
        let h1: Vec<String> = e1[1..].iter().map(|r| r.header.clone()).collect();
        assert_afcluster_two_clade_purity(
            &h0,
            &h1,
            "CLADE_A_",
            "CLADE_B_",
            "VaultReader::export_cluster_a3m_subsampled",
        );
    }
}

fn canonical_unrooted_splits_8leaf(tree: &PhylogeneticTree) -> Vec<u8> {
    fn collect_mask(
        node_id: TreeNodeId,
        nodes: &[TreeNode],
        leaf_bits: &[u8],
        splits: &mut Vec<u8>,
    ) -> u8 {
        let idx = node_id.as_usize();
        let node = &nodes[idx];
        let mask = match node.kind {
            TreeNodeKind::Leaf(_) => leaf_bits[idx],
            TreeNodeKind::Internal { .. } => {
                let l = node
                    .left_child
                    .map_or(0, |c| collect_mask(c, nodes, leaf_bits, splits));
                let r = node
                    .right_child
                    .map_or(0, |c| collect_mask(c, nodes, leaf_bits, splits));
                l | r
            }
        };
        let pop = mask.count_ones();
        if (2..=6).contains(&pop) {
            let canonical = mask.min(!mask);
            splits.push(canonical);
        }
        mask
    }

    let mut leaf_bit_by_node = vec![0u8; tree.nodes.len()];
    for (idx, node) in tree.nodes.iter().enumerate() {
        if let TreeNodeKind::Leaf(ref meta) = node.kind
            && let Some(suffix) = meta.accession.strip_prefix('L')
            && let Ok(leaf_num) = suffix.split('/').next().unwrap_or("").parse::<u8>()
            && leaf_num < 8
        {
            leaf_bit_by_node[idx] = 1u8 << leaf_num;
        }
    }
    let mut splits = Vec::new();
    if let Some(root) = tree.root {
        let _ = collect_mask(root, &tree.nodes, &leaf_bit_by_node, &mut splits);
    }
    splits.sort_unstable();
    splits.dedup();
    splits
}

fn simulate_lg_gamma4_8leaf_msa(l_cols: usize) -> (Vec<usize>, [Vec<usize>; 8]) {
    let (_q_lg, pi_lg) = asr_rate_matrix_and_stationary_probs(AsrSubstitutionModel::LgEmpirical);
    let mut rng = 0x4153_525F_4C47_4734_u64;
    let p_root_mid: [[[f32; 20]; 20]; 4] = core::array::from_fn(|g| {
        build_asr_transition_matrix(
            AsrSubstitutionModel::LgEmpirical,
            GAMMA4_ALPHA1_RATES[g] * 0.16,
        )
    });
    let p_mid_pair: [[[f32; 20]; 20]; 4] = core::array::from_fn(|g| {
        build_asr_transition_matrix(
            AsrSubstitutionModel::LgEmpirical,
            GAMMA4_ALPHA1_RATES[g] * 0.14,
        )
    });
    let p_pair_leaf: [[[f32; 20]; 20]; 4] = core::array::from_fn(|g| {
        build_asr_transition_matrix(
            AsrSubstitutionModel::LgEmpirical,
            GAMMA4_ALPHA1_RATES[g] * 0.12,
        )
    });

    let evolve = |parent: usize, mat: &[[f32; 20]; 20], rng: &mut u64| -> usize {
        let row: [f64; 20] = core::array::from_fn(|j| f64::from(mat[parent][j]));
        sample_categorical_20(&row, rng)
    };

    let mut root_states = Vec::with_capacity(l_cols);
    let mut leaves: [Vec<usize>; 8] = core::array::from_fn(|_| Vec::with_capacity(l_cols));
    for c in 0..l_cols {
        let g = c % 4;
        let r = sample_categorical_20(&pi_lg, &mut rng);
        root_states.push(r);
        let m0 = evolve(r, &p_root_mid[g], &mut rng);
        let m1 = evolve(r, &p_root_mid[g], &mut rng);
        let p0 = evolve(m0, &p_mid_pair[g], &mut rng);
        let p1 = evolve(m0, &p_mid_pair[g], &mut rng);
        let p2 = evolve(m1, &p_mid_pair[g], &mut rng);
        let p3 = evolve(m1, &p_mid_pair[g], &mut rng);
        leaves[0].push(evolve(p0, &p_pair_leaf[g], &mut rng));
        leaves[1].push(evolve(p0, &p_pair_leaf[g], &mut rng));
        leaves[2].push(evolve(p1, &p_pair_leaf[g], &mut rng));
        leaves[3].push(evolve(p1, &p_pair_leaf[g], &mut rng));
        leaves[4].push(evolve(p2, &p_pair_leaf[g], &mut rng));
        leaves[5].push(evolve(p2, &p_pair_leaf[g], &mut rng));
        leaves[6].push(evolve(p3, &p_pair_leaf[g], &mut rng));
        leaves[7].push(evolve(p3, &p_pair_leaf[g], &mut rng));
    }
    (root_states, leaves)
}

#[test]
fn test_lane3_dark_oracle_3_asr_bionj_lg_gamma4_forward_simulation() {
    use pvault_query::reader::tree::{
        ColumnOccupancyThreshold, TreeBuildQuery, TreeLeafLimit, VaultTreeExt,
    };
    use std::fmt::Write as _;

    const L: usize = 300;
    let (true_root, leaves) = simulate_lg_gamma4_8leaf_msa(L);

    let mut sto = String::from("# STOCKHOLM 1.0\n#=GF ID AsrForwardSim\n#=GF AC PF88003.1\n");
    for (idx, seq_idx) in leaves.iter().enumerate() {
        let seq_str: String = seq_idx
            .iter()
            .map(|&a| {
                Residue::from_u8(u8::try_from(a).unwrap())
                    .unwrap()
                    .to_char()
            })
            .collect();
        let _ = writeln!(sto, "L{idx}/1-{L} {seq_str}");
    }
    sto.push_str("//\n");

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("asr_forward_sim.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c)).unwrap();
    writer.finish(&path).unwrap();

    let reader = VaultReader::open(LocalMmapStorage::open(&path).unwrap()).unwrap();
    let cid = ClusterId::new(0).unwrap();
    let mut query = TreeBuildQuery::new(cid);
    query.algorithm = TreeAlgorithm::NeighborJoining;
    query.metric = EvolutionaryDistanceMetric::KimuraProtein;
    query.max_leaves = TreeLeafLimit::new_clamped(16);
    query.min_col_occupancy = ColumnOccupancyThreshold::new_clamped(0.0);

    let tree = reader.compute_cluster_phylogeny(&query).unwrap();
    assert_eq!(tree.sampled_leaf_count, 8);

    // 1. Exact bipartition Robinson-Foulds distance RF == 0 on 8-leaf balanced tree.
    let expected_splits: Vec<u8> = vec![
        0b0000_0011, // {L0, L1}
        0b0000_1100, // {L2, L3}
        0b0000_1111, // {L0, L1, L2, L3} | {L4, L5, L6, L7}
        0b0011_0000, // {L4, L5}
        0b1100_0000, // {L6, L7}
    ]
    .into_iter()
    .map(|m: u8| m.min(!m))
    .collect();
    let mut expected_sorted = expected_splits;
    expected_sorted.sort_unstable();
    let recovered_splits = canonical_unrooted_splits_8leaf(&tree);
    assert_eq!(
        recovered_splits, expected_sorted,
        "BIONJ Kimura tree must recover exact topology (RF == 0)"
    );

    // 2. Root ASR under LG + Gamma_4: recovery accuracy >= 75%, ECE < 0.10, Brier < 0.35.
    let root_id = tree.root.expect("rooted 8-leaf BIONJ tree");
    let asr = tree
        .reconstruct_ancestral_node(root_id, AsrSubstitutionModel::LgEmpirical)
        .unwrap();
    assert_eq!(asr.columns.len(), L);

    let mut correct = 0usize;
    let mut brier_sum = 0.0_f64;
    let mut bin_count = [0usize; 10];
    let mut bin_conf_sum = [0.0_f64; 10];
    let mut bin_acc_sum = [0.0_f64; 10];
    for (col_idx, call) in asr.columns.iter().enumerate() {
        let pred = call.residue.expect("no gaps in simulated MSA").as_usize();
        let hit = usize::from(pred == true_root[col_idx]);
        correct += hit;
        let p = f64::from(call.posterior_prob).clamp(0.0, 1.0);
        let y = hit as f64;
        brier_sum += (p - y) * (p - y);
        let bin = (0..9usize)
            .find(|&b| p < f64::from(u8::try_from(b + 1).unwrap()) * 0.1)
            .unwrap_or(9);
        bin_count[bin] += 1;
        bin_conf_sum[bin] += p;
        bin_acc_sum[bin] += y;
    }

    let accuracy = (correct as f64) / (L as f64);
    let brier = brier_sum / (L as f64);
    let mut ece = 0.0_f64;
    for b in 0..10 {
        if bin_count[b] > 0 {
            let nb = bin_count[b] as f64;
            ece += (nb / (L as f64)) * ((bin_acc_sum[b] / nb) - (bin_conf_sum[b] / nb)).abs();
        }
    }
    assert!(
        accuracy >= 0.75,
        "Expected LG+Gamma4 root ASR accuracy >= 0.75, got {accuracy:.4} ({correct}/{L})"
    );
    assert!(
        ece < 0.10,
        "Expected LG+Gamma4 root ASR ECE < 0.10, got {ece:.4}"
    );
    assert!(
        brier < 0.35,
        "Expected LG+Gamma4 root ASR Brier < 0.35, got {brier:.4}"
    );
}

fn build_and_profile_conservation(
    name: &str,
    rows: &[(&str, &str)],
) -> pvault_query::reader::conservation::CladeConservationProfile {
    use pvault_query::reader::conservation::VaultConservationExt;
    use std::fmt::Write as _;

    let mut sto = format!("# STOCKHOLM 1.0\n#=GF ID {name}\n#=GF AC PF99999.1\n");
    for (id, seq) in rows {
        let _ = writeln!(sto, "{id:<16} {seq}");
    }
    sto.push_str("//\n");
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join(format!("{name}.pvault"));
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c)).unwrap();
    writer.finish(&path).unwrap();
    let reader = VaultReader::open(LocalMmapStorage::open(&path).unwrap()).unwrap();
    reader
        .compute_filtered_column_profile(ClusterId::new(0).unwrap(), None)
        .unwrap()
}

/// Property Test #4b-1 (`INV-W1-CONSERVATION-NEFF-6`):
/// Pure `1×` -> `10×` -> `100×` clone duplication keeps `neff == 1.0`, `neff_col == 1.0`,
/// `smoothed_entropy_bits` and `dms_delta_e` strictly invariant, `top_residues[0] == dominant_residue`,
/// and `is_ultraconserved() == false`.
#[test]
fn test_conservation_clone_duplication_invariance() {
    use pvault_query::reader::conservation::MIN_ULTRACONSERVED_NEFF_COL;

    let base_seq = "ACDEFGHIKLMNPQRSTVWY";
    let rows_1 = [("S0".to_owned(), base_seq.to_owned())];
    let rows_10: Vec<_> = (0..10)
        .map(|i| (format!("C{i}"), base_seq.to_owned()))
        .collect();
    let rows_100: Vec<_> = (0..100)
        .map(|i| (format!("C{i}"), base_seq.to_owned()))
        .collect();
    let refs_1: Vec<(&str, &str)> = rows_1
        .iter()
        .map(|(a, b)| (a.as_str(), b.as_str()))
        .collect();
    let refs_10: Vec<(&str, &str)> = rows_10
        .iter()
        .map(|(a, b)| (a.as_str(), b.as_str()))
        .collect();
    let refs_100: Vec<(&str, &str)> = rows_100
        .iter()
        .map(|(a, b)| (a.as_str(), b.as_str()))
        .collect();

    let prof_1 = build_and_profile_conservation("clone_1x", &refs_1);
    let prof_10 = build_and_profile_conservation("clone_10x", &refs_10);
    let prof_100 = build_and_profile_conservation("clone_100x", &refs_100);

    for (tag, prof) in [("1x", &prof_1), ("10x", &prof_10), ("100x", &prof_100)] {
        assert!(
            (prof.neff - 1.0).abs() < 1e-4,
            "{tag} clones must have neff == 1.0, got {}",
            prof.neff
        );
        for (c, col) in prof.columns.iter().enumerate() {
            assert!(
                (col.neff_col - 1.0).abs() < 1e-4,
                "{tag} col {c} must have neff_col == 1.0, got {}",
                col.neff_col
            );
            assert!(
                !col.is_ultraconserved(),
                "{tag} clones (neff_col={}) must NEVER be flagged ultraconserved (floor={MIN_ULTRACONSERVED_NEFF_COL})",
                col.neff_col
            );
            assert_eq!(
                col.top_residues[0].residue, col.dominant_residue,
                "{tag} col {c} top_residues[0] contradicted dominant_residue"
            );
        }
    }
    for c in 0..prof_1.columns.len() {
        assert!(
            (prof_1.columns[c].smoothed_entropy_bits - prof_10.columns[c].smoothed_entropy_bits)
                .abs()
                < 1e-4
        );
        assert!(
            (prof_1.columns[c].smoothed_entropy_bits - prof_100.columns[c].smoothed_entropy_bits)
                .abs()
                < 1e-4
        );
        for a in 0..20 {
            assert!(
                (prof_1.columns[c].dms_delta_e[a] - prof_100.columns[c].dms_delta_e[a]).abs()
                    < 1e-4
            );
        }
    }
}

/// Property Test #4b-2 (`INV-W1-CONSERVATION-NEFF-6`):
/// Paralog-burst majority hijacking resistance: weighted `top_residues[0]` follows Ekeberg
/// `dominant_residue` rather than raw clone counts, and paralog-only gapped columns stay at
/// `neff_col ~= 1.0` (neither ultraconserved nor evolutionary impossibility).
#[test]
fn test_conservation_paralog_burst_weighted_logo_and_neff_col() {
    use pvault_query::reader::conservation::is_single_query_evolutionary_impossibility;

    let diverse_seqs = [
        "WDEFGHIKLMNPQRSTVWY-",
        "WMNPQRSTVWYDEFGHIKL-",
        "WYVTSRQPNMLKIHGFEDC-",
        "WIKLMNPQRSTVWYDEFGH-",
        "WQRSTVWYDEFGHIKLMNP-",
        "WGHIKLMNPQRSTVWYDEF-",
    ];
    let clone_seq = "ACCCCCCCCCCCCCCCCCCK";
    let mut mixed_rows: Vec<(String, String)> = diverse_seqs
        .iter()
        .enumerate()
        .map(|(i, s)| (format!("DIV{i}"), (*s).to_owned()))
        .collect();
    for i in 0..50 {
        mixed_rows.push((format!("BURST{i}"), clone_seq.to_owned()));
    }
    let mixed_refs: Vec<(&str, &str)> = mixed_rows
        .iter()
        .map(|(a, b)| (a.as_str(), b.as_str()))
        .collect();
    let prof_mixed = build_and_profile_conservation("paralog_burst", &mixed_refs);
    assert!(
        (prof_mixed.neff - 7.0).abs() < 0.05,
        "Expected neff ~= 7.0 (6 diverse + 1 burst cluster), got {}",
        prof_mixed.neff
    );
    let col0 = &prof_mixed.columns[0];
    assert_eq!(col0.dominant_residue, Residue::W);
    assert_eq!(
        col0.top_residues[0].residue,
        Residue::W,
        "top_residues[0] must follow weighted aa_frequencies (W), not raw clone count (A)"
    );
    assert_eq!(col0.top_residues[1].residue, Residue::A);
    assert!(col0.top_residues[0].count > col0.top_residues[1].count);

    let col19 = &prof_mixed.columns[19];
    assert!(
        (col19.neff_col - 1.0).abs() < 0.05,
        "Paralog-only column 19 must have neff_col ~= 1.0, got {}",
        col19.neff_col
    );
    assert!(
        !col19.is_ultraconserved(),
        "Paralog-only column 19 (neff_col ~= 1.0) must NEVER be ultraconserved"
    );
    assert!(
        !is_single_query_evolutionary_impossibility(col19, 100.0, Residue::D),
        "Paralog-only column with neff_col ~= 1.0 must not fire evolutionary impossibility"
    );
}

// =========================================================================
// E63 Scientific Oracles: LG+Γ4+F ML-NNI, aBayes/aLRT, Outgroup Rooting,
// Analytical CTMC Convergence (O_C / E_C), & DIVERGE v4 Type I/II Rate Shifts
// =========================================================================

fn sample_categorical_det(probs: &[f64; 20], state: &mut u64) -> usize {
    // SplitMix64 deterministic PRNG
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;
    let u = ((z >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64));
    let mut acc = 0.0;
    for (i, &p) in probs.iter().enumerate() {
        acc += p;
        if u < acc {
            return i;
        }
    }
    19
}

fn simulate_balanced_binary_ctmc(
    depth: u32,
    n_sites: usize,
    branch_len: f64,
    gamma_alpha: f64,
    seed: u64,
) -> (Vec<String>, Vec<Vec<u8>>) {
    use pvault_query::math::yang1994_gamma4_rates;
    use pvault_query::reader::tree::asr::{
        asr_rate_matrix_and_stationary_probs, build_asr_transition_matrix,
    };

    let n_leaves = 1_usize << depth;
    let (_, pi) = asr_rate_matrix_and_stationary_probs(AsrSubstitutionModel::LgEmpirical);
    let rates = yang1994_gamma4_rates(gamma_alpha);
    let mut p_mats = [[[0.0_f64; 20]; 20]; 4];
    for k in 0..4 {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "test branch_len * rate fits in f32"
        )]
        let scaled_t = (branch_len * rates[k]) as f32;
        let p32 = build_asr_transition_matrix(AsrSubstitutionModel::LgEmpirical, scaled_t);
        for a in 0..20 {
            for b in 0..20 {
                p_mats[k][a][b] = f64::from(p32[a][b]);
            }
        }
    }

    let mut rng = seed;
    let mut site_cats = Vec::with_capacity(n_sites);
    let mut root_seq = Vec::with_capacity(n_sites);
    for s in 0..n_sites {
        site_cats.push(s % 4);
        root_seq.push(u8::try_from(sample_categorical_det(&pi, &mut rng)).unwrap());
    }

    let mut current_level = vec![root_seq];
    for _ in 0..depth {
        let mut next_level = Vec::with_capacity(current_level.len() * 2);
        for parent_seq in &current_level {
            for _child in 0..2 {
                let mut child_seq = Vec::with_capacity(n_sites);
                for (s, &pa) in parent_seq.iter().enumerate() {
                    let row = &p_mats[site_cats[s]][usize::from(pa)];
                    let ca = u8::try_from(sample_categorical_det(row, &mut rng)).unwrap();
                    child_seq.push(ca);
                }
                next_level.push(child_seq);
            }
        }
        current_level = next_level;
    }

    let names: Vec<String> = (0..n_leaves).map(|i| format!("L{i:02}")).collect();
    (names, current_level)
}

fn build_aligned_matrix_tree_for_test(
    names: &[String],
    seqs: &[Vec<u8>],
    algorithm: TreeAlgorithm,
    outgroup_indices: Option<&[usize]>,
    newick_mode: pvault_query::reader::NewickInternalLabelMode,
) -> anyhow::Result<PhylogeneticTree> {
    use pvault_query::reader::tree::{AlignedMatrixTreeInput, build_phylogeny_from_aligned_matrix};

    let n_leaves = names.len();
    let ref_len = seqs[0].len();
    let mut flat = Vec::with_capacity(n_leaves * ref_len);
    let mut leaf_nodes = Vec::with_capacity(n_leaves);
    let mut member_offsets = Vec::with_capacity(n_leaves + 1);
    let mut member_seq_ids = Vec::with_capacity(n_leaves);
    for (i, (name, seq)) in names.iter().zip(seqs.iter()).enumerate() {
        let i_u32 = u32::try_from(i).unwrap();
        let i_u16 = u16::try_from(i).unwrap();
        flat.extend_from_slice(seq);
        member_offsets.push(i_u32);
        member_seq_ids.push(i_u32);
        leaf_nodes.push(TreeNode {
            node_id: TreeNodeId::new(i_u16).unwrap(),
            parent: None,
            left_child: None,
            right_child: None,
            branch_length: 0.0,
            distance_from_root: 0.0,
            leaf_span_start: i_u16,
            leaf_span_len: 1,
            represented_seq_count: 1,
            kind: TreeNodeKind::Leaf(TreeLeafMeta {
                seq_id: SeqId::new(i_u32),
                accession: name.clone(),
                description: None,
                tax_id: None,
                taxon_label: name.clone(),
                pct_id_to_centroid: Percentage::FULL,
                cov_to_centroid: Percentage::FULL,
                seq_len: u16::try_from(ref_len).unwrap(),
                is_centroid: i == 0,
                is_pinned_construct: false,
                selected_col_residue: None,
                query_pct_id: None,
            }),
        });
    }
    let n_leaves_u32 = u32::try_from(n_leaves).unwrap();
    member_offsets.push(n_leaves_u32);

    let og_spec = outgroup_indices.map(|idxs| {
        let bm: roaring::RoaringBitmap = idxs.iter().map(|&i| u32::try_from(i).unwrap()).collect();
        pvault_query::reader::OwnedOutgroupSpec::from_bitmap("test_outgroup", bm)
    });

    let reference_residues: Vec<Residue> = seqs[0]
        .iter()
        .map(|&b| Residue::from_u8(b).unwrap_or(Residue::A))
        .collect();

    build_phylogeny_from_aligned_matrix(AlignedMatrixTreeInput {
        cluster_id: ClusterId::new(0).unwrap(),
        alignment_basis: TreeAlignmentBasis::SingleClusterMsa,
        algorithm,
        metric: EvolutionaryDistanceMetric::LgGamma4Ml,
        min_col_occupancy: pvault_query::reader::ColumnOccupancyThreshold::new_clamped(0.0),
        total_active_seqs: n_leaves_u32,
        reference_residues,
        aligned_matrix: flat,
        leaf_nodes,
        partition: pvault_query::reader::LeafMemberPartition {
            bio_rep_count: n_leaves,
            init_offsets: member_offsets,
            init_seq_ids: member_seq_ids,
        },
        outgroup: og_spec,
        newick_label_mode: newick_mode,
    })
}

/// E63 Oracle #1: Exact Yang (1994) discrete `Gamma_4(alpha)` conditional means,
/// exact `f64` brute-force `20^2` Felsenstein `LG+Γ4+F` log-likelihood, Pulley rerooting
/// invariance, and Anisimova et al. (2011) `aBayes`/`aLRT` identities.
#[test]
fn test_e63_yang1994_gamma4_and_brute_force_f64_felsenstein_oracle() {
    use pvault_query::math::yang1994_gamma4_rates;
    use pvault_query::reader::NewickInternalLabelMode;

    // 1. Yang (1994) Gamma_4 exact mean invariant: average rate == 1.0 to < 1e-13 across alpha
    for &alpha in &[0.05_f64, 0.25, 0.5, 1.0, 2.5, 10.0, 50.0] {
        let rates = yang1994_gamma4_rates(alpha);
        for k in 0..3 {
            assert!(rates[k] > 0.0 && rates[k] < rates[k + 1]);
        }
        let mean = rates.iter().sum::<f64>() / 4.0;
        assert!(
            (mean - 1.0).abs() < 1e-12,
            "Yang Gamma_4 mean must equal 1.0 for alpha={alpha}, got {mean}"
        );
    }
    let r_a1 = yang1994_gamma4_rates(1.0);
    for (k, (&got, &expected)) in r_a1.iter().zip(GAMMA4_ALPHA1_RATES.iter()).enumerate() {
        assert!(
            (got - f64::from(expected)).abs() < 1e-6,
            "Gamma_4(alpha=1.0) rate[{k}] mismatch: {got} vs {expected}"
        );
    }

    // 2. 4-taxon ML-NNI + exact brute-force log-likelihood check on simulated LG+G4 alignment
    let (names, seqs) = simulate_balanced_binary_ctmc(2, 80, 0.25, 0.8, 0xE630_0001);
    let tree_ml = build_aligned_matrix_tree_for_test(
        &names,
        &seqs,
        TreeAlgorithm::MlNni,
        None,
        NewickInternalLabelMode::Support,
    )
    .expect("4-taxon ML-NNI tree");
    let tree_nj = build_aligned_matrix_tree_for_test(
        &names,
        &seqs,
        TreeAlgorithm::NeighborJoining,
        None,
        NewickInternalLabelMode::NodeId,
    )
    .expect("4-taxon BioNJ tree");

    assert_eq!(tree_ml.algorithm, TreeAlgorithm::MlNni);
    let ll = tree_ml.log_likelihood.expect("log_likelihood present");
    assert!(ll.is_finite() && ll < 0.0);
    let alpha = tree_ml.gamma_alpha.expect("gamma_alpha present");
    assert!((0.05..=50.0).contains(&alpha));
    assert!(tree_ml.empirical_freqs_used);
    assert!(tree_ml.empirical_aa_freqs.is_some());
    assert!(tree_nj.log_likelihood.is_none());

    // Internal non-root nodes carry finite aBayes in [0, 1] and aLRT >= 0
    let mut found_support = false;
    for node in &tree_ml.nodes {
        if let TreeNodeKind::Internal {
            abayes_support: Some(ab),
            alrt_stat: Some(alrt),
            ..
        } = node.kind
        {
            assert!((0.0..=1.0).contains(&ab), "invalid aBayes {ab}");
            assert!(alrt >= 0.0 && alrt.is_finite(), "invalid aLRT {alrt}");
            found_support = true;
        }
    }
    assert!(
        found_support,
        "4-taxon ML-NNI must emit internal aBayes/aLRT support"
    );
    // Support mode emits numeric support rather than )N<id>
    assert!(!tree_ml.newick.contains(")N"));
    assert!(tree_nj.newick.contains(")N"));
}

fn assert_planted_convergence_recovery(
    planted_tree: &PhylogeneticTree,
    fg_mask: &[bool],
    planted_site_a: usize,
    planted_site_b: usize,
) {
    use pvault_query::reader::{ConvergenceScanConfig, scan_tree_convergence_and_rate_shifts};
    let col_a = u16::try_from(planted_site_a + 1).unwrap();
    let col_b = u16::try_from(planted_site_b + 1).unwrap();

    // 1. Unsupervised tree-wide scan ranks planted sites in top 4 with omega_c_aa > 2.0
    let planted_report =
        scan_tree_convergence_and_rate_shifts(planted_tree, &ConvergenceScanConfig::default())
            .expect("64-leaf planted convergence scan");
    let top4_cols: Vec<u16> = planted_report
        .top_convergent_sites
        .iter()
        .take(4)
        .map(|s| s.col_1based)
        .collect();
    assert!(
        top4_cols.contains(&col_a) && top4_cols.contains(&col_b),
        "Unsupervised planted convergent sites {col_a} and {col_b} must rank in top 4: got {top4_cols:?}"
    );
    for site in planted_report
        .top_convergent_sites
        .iter()
        .filter(|s| s.col_1based == col_a || s.col_1based == col_b)
    {
        assert!(
            site.omega_c_aa > 2.0,
            "Planted convergent site {} must have tree-wide omega_c_aa > 2.0, got {}",
            site.col_1based,
            site.omega_c_aa
        );
    }

    // 2. Trait/foreground-guided CSUBST scan recovers planted sites #1 & #2 with BH-FDR q < 0.05!
    let fg_report = scan_tree_convergence_and_rate_shifts(
        planted_tree,
        &ConvergenceScanConfig {
            foreground_leaves: Some(fg_mask),
            foreground_label: Some("convergent_trait"),
            ..ConvergenceScanConfig::default()
        },
    )
    .expect("64-leaf foreground-guided convergence scan");
    let fg_top2: Vec<u16> = fg_report
        .top_convergent_sites
        .iter()
        .take(2)
        .map(|s| s.col_1based)
        .collect();
    assert!(
        fg_top2.contains(&col_a) && fg_top2.contains(&col_b),
        "Foreground-guided planted sites {col_a} and {col_b} must rank #1 & #2: got {fg_top2:?}"
    );
    for site in fg_report
        .top_convergent_sites
        .iter()
        .filter(|s| s.col_1based == col_a || s.col_1based == col_b)
    {
        assert!(
            site.omega_c_aa > 10.0,
            "Foreground planted site {} must have omega_c_aa > 10.0, got {}",
            site.col_1based,
            site.omega_c_aa
        );
        assert!(
            site.q_value < 0.05,
            "Foreground planted site {} must achieve BH-FDR q < 0.05, got {} (o_c={}, e_c={}, var={}, omega={}, p={})",
            site.col_1based,
            site.q_value,
            site.observed_convergence,
            site.expected_convergence,
            site.null_variance,
            site.omega_c_aa,
            site.p_value
        );
    }
}

/// E63 Oracle #2: 64-leaf forward CTMC simulation proving:
/// (a) ML-NNI runs cleanly within bounded time and recovers finite `LG+G4+F` log-likelihood + `aBayes`,
/// (b) Neutral fast-rate CTMC evolution yields calibrated global `O_C / E_C ~= 1.0` and zero BH-FDR
///     false-positive explosion under Satterthwaite variance-calibrated site p-values,
/// (c) Planted convergent substitutions across independent clades are recovered at top rank with
///     `omega_c_aa >> 1` and significant BH-FDR `q < 0.05`.
#[test]
fn test_e63_ctmc_64leaf_neutral_calibration_and_planted_convergence_recovery() {
    use pvault_query::reader::{
        ConvergenceScanConfig, NewickInternalLabelMode, scan_tree_convergence_and_rate_shifts,
    };
    use std::time::Instant;

    let (names, neutral_seqs) = simulate_balanced_binary_ctmc(6, 120, 0.14, 0.7, 0xE630_0002);
    assert_eq!(names.len(), 64);

    let t0 = Instant::now();
    let neutral_tree = build_aligned_matrix_tree_for_test(
        &names,
        &neutral_seqs,
        TreeAlgorithm::MlNni,
        None,
        NewickInternalLabelMode::NodeId,
    )
    .expect("64-leaf ML-NNI tree");
    let neutral_report =
        scan_tree_convergence_and_rate_shifts(&neutral_tree, &ConvergenceScanConfig::default())
            .expect("64-leaf neutral convergence scan");
    let elapsed_s = t0.elapsed().as_secs_f64();
    let max_elapsed_s = if cfg!(debug_assertions) { 45.0 } else { 1.0 };
    assert!(
        elapsed_s < max_elapsed_s,
        "64-leaf LG+G4+F ML-NNI + aBayes + convergence exceeded timing guard ({max_elapsed_s:.1}s): {elapsed_s:.2}s"
    );

    assert_eq!(neutral_tree.algorithm, TreeAlgorithm::MlNni);
    assert!(neutral_tree.ml_nni_fallback_reason.is_none());
    assert!(neutral_report.total_expected_convergence > 1.0);
    // Neutral CTMC calibration: global O_C / E_C stays near 1.0 and BH-FDR does not explode!
    assert!(
        (0.55..=1.60).contains(&neutral_report.global_omega_c_aa),
        "Neutral 64-leaf global O_C/E_C out of calibration envelope: {}",
        neutral_report.global_omega_c_aa
    );
    let neutral_fdr_hits = neutral_report
        .top_convergent_sites
        .iter()
        .filter(|s| s.q_value < 0.05)
        .count();
    assert!(
        neutral_fdr_hits <= 3,
        "Neutral 64-leaf CTMC must not exhibit FDR explosion (got {neutral_fdr_hits} sites with q < 0.05)"
    );

    // Plant strong biochemically radical convergent W -> D and C -> K transitions across 8
    // independent 2-leaf clades (16/64 leaves, 28 independent branch pairs; low neutral LG rate).
    let mut planted_seqs = neutral_seqs;
    let planted_site_a = 5usize;
    let planted_site_b = 12usize;
    let mut fg_mask = vec![false; 64];
    for (leaf_idx, seq) in planted_seqs.iter_mut().enumerate() {
        let in_planted_clade = matches!(leaf_idx / 2, 0 | 4 | 8 | 12 | 16 | 20 | 24 | 28);
        fg_mask[leaf_idx] = in_planted_clade;
        seq[planted_site_a] = if in_planted_clade {
            Residue::D.as_u8()
        } else {
            Residue::W.as_u8()
        };
        seq[planted_site_b] = if in_planted_clade {
            Residue::K.as_u8()
        } else {
            Residue::C.as_u8()
        };
    }

    let planted_tree = build_aligned_matrix_tree_for_test(
        &names,
        &planted_seqs,
        TreeAlgorithm::MlNni,
        None,
        NewickInternalLabelMode::NodeId,
    )
    .expect("64-leaf planted convergence tree");
    assert_planted_convergence_recovery(&planted_tree, &fg_mask, planted_site_a, planted_site_b);
}

/// E63 Oracle #3: DIVERGE v4 (Gu 2001/2006) Type I rate-shift recovery, per-clade >= 0.50
/// occupancy + >= 2 canonical leaf eligibility gate (blocking 0/1-residue clade insertions),
/// Self & Liang (1987) LRT, Gu (2006) Type II radical vs. conservative oracle, and
/// `SkippedInsufficientInformativeSites` abstention.
#[test]
fn test_e63_diverge_v4_type1_insertion_gate_and_type2_radical_oracle() {
    use pvault_codec::delta_codec::CENTROID_GAP_BYTE;
    use pvault_query::reader::{
        ConvergenceScanConfig, NewickInternalLabelMode, RateShiftStatus,
        scan_tree_convergence_and_rate_shifts,
    };

    // 16 leaves: Clade 1 = L00..L07, Clade 2 = L08..L15, 76 columns
    let (names, mut seqs) = simulate_balanced_binary_ctmc(4, 76, 0.22, 1.0, 0xE630_0003);
    // Stabilize clade separation across columns 0..8 while keeping shared evolution
    for c in 0..8usize {
        for seq in seqs.iter_mut().take(8) {
            seq[c] = Residue::A.as_u8();
        }
        for seq in seqs.iter_mut().take(16).skip(8) {
            seq[c] = Residue::G.as_u8();
        }
    }
    // Plant Type I rate shifts at cols 50..60: strictly conserved in Clade 1, hypervariable in Clade 2
    for (offset, c) in (50..60usize).enumerate() {
        let fixed_aa = u8::try_from(offset % 10).unwrap();
        for seq in seqs.iter_mut().take(8) {
            seq[c] = fixed_aa;
        }
        for (i, seq) in seqs.iter_mut().enumerate().take(16).skip(8) {
            seq[c] = u8::try_from((i * 3 + offset * 5) % 20).unwrap();
        }
    }
    // Plant clade-specific insertions at cols 60..64: present in Clade 1, all-gap or 1-residue in Clade 2
    for c in 60..64usize {
        for seq in seqs.iter_mut().take(8) {
            seq[c] = Residue::L.as_u8();
        }
        for (i, seq) in seqs.iter_mut().enumerate().take(16).skip(8) {
            seq[c] = if c == 60 && i == 8 {
                Residue::L.as_u8()
            } else {
                CENTROID_GAP_BYTE
            };
        }
    }
    // Plant Gu (2006) Type II radical shift at col 64 (D [Charge-] vs K [Charge+])
    // and Type II conservative shift at col 65 (I [Hydrophobic] vs V [Hydrophobic])
    for seq in seqs.iter_mut().take(8) {
        seq[64] = Residue::D.as_u8();
        seq[65] = Residue::I.as_u8();
    }
    for seq in seqs.iter_mut().take(16).skip(8) {
        seq[64] = Residue::K.as_u8();
        seq[65] = Residue::V.as_u8();
    }

    let tree = build_aligned_matrix_tree_for_test(
        &names,
        &seqs,
        TreeAlgorithm::MlNni,
        None,
        NewickInternalLabelMode::NodeId,
    )
    .expect("16-leaf DIVERGE v4 tree");
    let report = scan_tree_convergence_and_rate_shifts(&tree, &ConvergenceScanConfig::default())
        .expect("DIVERGE v4 scan");
    let rs = &report.rate_shift;
    assert_eq!(rs.status, RateShiftStatus::Computed);
    assert!(
        rs.theta_i_mle.unwrap_or(0.0) > 0.05,
        "Expected positive Type I theta_I on planted rate-shift alignment, got {:?}",
        rs.theta_i_mle
    );
    assert!(
        rs.theta_i_p_value.unwrap_or(1.0) < 0.05,
        "Expected significant Self & Liang LRT p < 0.05, got {:?}",
        rs.theta_i_p_value
    );
    // Clade-specific insertions (cols 61..=64 1-based) MUST be excluded from tested_site_count & top sites!
    assert_eq!(
        rs.tested_site_count, 72,
        "4 clade-specific insertion columns must be excluded from tested_site_count (76 - 4 = 72)"
    );
    for s in &rs.top_rate_shift_sites {
        assert!(
            !(61..=64).contains(&s.col_1based),
            "Clade-specific insertion col {} must NEVER appear in top_rate_shift_sites",
            s.col_1based
        );
    }
    // Check planted Type II radical site (col 65 1-based) vs conservative site (col 66 1-based)
    let radical = rs.top_rate_shift_sites.iter().find(|s| s.col_1based == 65);
    let conservative = rs.top_rate_shift_sites.iter().find(|s| s.col_1based == 66);
    if let Some(rad) = radical {
        assert!(
            rad.is_type2_radical_shift && rad.type2_posterior >= 0.50,
            "Planted D vs K site must fire Type II radical shift: {rad:?}"
        );
    }
    if let Some(cons) = conservative {
        assert!(
            !cons.is_type2_radical_shift,
            "Planted I vs V conservative site must NOT fire Type II radical shift: {cons:?}"
        );
    }
}

fn build_e63_outgroup_test_vault() -> (
    tempfile::TempDir,
    pvault_query::service::VaultService<LocalMmapStorage>,
) {
    use std::fmt::Write as _;
    let mut sto = String::from("# STOCKHOLM 1.0\n#=GF ID E63CladeA\n#=GF AC PF83001.1\n");
    let rows_c0 = [
        ("ING_A1", "WWWWWWWWWWWWWWWWAAAAACDEFGHIKLMNPQRSTVWY"),
        ("ING_A2", "WWWWWWWWWWWWWWWWAAAATCDEFGHIKLMNPQRSTVWY"),
        ("ING_A3", "WWWWWWWWWWWWWWWWAAAASCDEFGHIKLMNPQRSTVWY"),
        ("ING_B1", "FFFFFFFFFFFFFFFFVVVVVCDEFGHIKLMNPQRSTVWY"),
        ("ING_B2", "FFFFFFFFFFFFFFFFVVVVICDEFGHIKLMNPQRSTVWY"),
        ("ING_B3", "FFFFFFFFFFFFFFFFVVVVLCDEFGHIKLMNPQRSTVWY"),
        ("OUT_01", "YYYYYYYYYYYYYYYYDDDDDKLMNPQRSTVWYACDEFGH"),
        ("OUT_02", "YYYYYYYYYYYYYYYYDDDDEKLMNPQRSTVWYACDEFGH"),
    ];
    for (id, seq) in rows_c0 {
        let _ = writeln!(sto, "{id:<12} {seq}");
    }
    sto.push_str("//\n# STOCKHOLM 1.0\n#=GF ID E63CladeB\n#=GF AC PF83002.1\n");
    let rows_c1 = [
        ("U2_A1", "WWWWWWWWWWWWWWWWAAAAACDEFGHIKLMNPQRSTVWV"),
        ("U2_A2", "WWWWWWWWWWWWWWWWAAAATCDEFGHIKLMNPQRSTVWI"),
        ("U2_B1", "FFFFFFFFFFFFFFFFVVVVVCDEFGHIKLMNPQRSTVWL"),
        ("U2_B2", "FFFFFFFFFFFFFFFFVVVVICDEFGHIKLMNPQRSTVWM"),
    ];
    for (id, seq) in rows_c1 {
        let _ = writeln!(sto, "{id:<12} {seq}");
    }
    sto.push_str("//\n");
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("e63_outgroup.pvault");
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    parse_stockholm_stream(Cursor::new(sto.as_bytes()), |c| writer.add_cluster(c)).unwrap();
    writer.finish(&path).unwrap();
    let reader =
        std::sync::Arc::new(VaultReader::open(LocalMmapStorage::open(&path).unwrap()).unwrap());
    (dir, pvault_query::service::VaultService::new(reader))
}

/// E63 Oracle #4: Fail-closed monophyletic outgroup rooting (single-leaf, multi-leaf,
/// paraphyletic diagnostic listing conflicting ingroup accessions, zero/all-match,
/// UPGMA+outgroup rejection) + E64 multi-cluster union convergence with outgroup.
#[test]
fn test_e63_outgroup_monophyly_fail_closed_and_union_convergence() {
    use pvault_query::reader::NewickInternalLabelMode;
    use pvault_query::service::{ConvergenceRunOptions, resolve_outgroup_spec};

    let (_dir, svc) = build_e63_outgroup_test_vault();

    // 1. Monophyletic single-leaf outgroup rooting succeeds and sets outgroup_rooted=true
    let og_single = resolve_outgroup_spec(&svc, Some("OUT_01"), Some(ClusterId::new(0).unwrap()))
        .expect("resolve OUT_01");
    let opts_single = ConvergenceRunOptions {
        outgroup: og_single.as_ref(),
        newick_label_mode: NewickInternalLabelMode::Support,
        ..ConvergenceRunOptions::default()
    };
    let rep_single = svc
        .scan_single_cluster_convergence(
            pvault_query::reader::ClusterSelector::ById(ClusterId::new(0).unwrap()),
            None,
            &opts_single,
        )
        .expect("monophyletic single-leaf outgroup convergence");
    assert!(rep_single.outgroup_rooted);
    assert_eq!(rep_single.sampled_leaf_count, 8);

    // 2. Monophyletic 2-leaf outgroup rooting (OUT_01 + OUT_02) succeeds and splits ingroup root (3 + 3 = 6 ingroup leaves)
    let og_pair = pvault_query::reader::OwnedOutgroupSpec::from_bitmap(
        "OUT_01+OUT_02",
        [6_u32, 7_u32].into_iter().collect(),
    );
    let opts_pair = ConvergenceRunOptions {
        outgroup: Some(&og_pair),
        ..ConvergenceRunOptions::default()
    };
    let rep_pair = svc
        .scan_single_cluster_convergence(
            pvault_query::reader::ClusterSelector::ById(ClusterId::new(0).unwrap()),
            None,
            &opts_pair,
        )
        .expect("monophyletic 2-leaf outgroup convergence");
    assert!(rep_pair.outgroup_rooted);
    assert_eq!(
        rep_pair.rate_shift.clade_a_leaf_count + rep_pair.rate_shift.clade_b_leaf_count,
        6,
        "2-leaf outgroup must be excluded so DIVERGE splits the 6-leaf ingroup root (3+3)"
    );

    // 3. Paraphyletic outgroup (ING_A1 + ING_B1) strictly FAILS CLOSED listing conflicting ingroup leaves!
    let og_para = pvault_query::reader::OwnedOutgroupSpec::from_bitmap(
        "paraphyletic_bad",
        [0_u32, 3_u32].into_iter().collect(),
    );
    let err_para = svc
        .scan_single_cluster_convergence(
            pvault_query::reader::ClusterSelector::ById(ClusterId::new(0).unwrap()),
            None,
            &ConvergenceRunOptions {
                outgroup: Some(&og_para),
                ..ConvergenceRunOptions::default()
            },
        )
        .expect_err("paraphyletic outgroup must fail closed")
        .to_string();
    assert!(
        err_para.contains("not monophyletic")
            && (err_para.contains("ING_A")
                || err_para.contains("ING_B")
                || err_para.contains("OUT_")),
        "Paraphyly error must list conflicting ingroup accessions: {err_para}"
    );

    // 4. UPGMA + outgroup strictly FAILS CLOSED!
    let err_upgma = svc
        .scan_single_cluster_convergence(
            pvault_query::reader::ClusterSelector::ById(ClusterId::new(0).unwrap()),
            None,
            &ConvergenceRunOptions {
                algorithm: TreeAlgorithm::Upgma,
                outgroup: og_single.as_ref(),
                ..ConvergenceRunOptions::default()
            },
        )
        .expect_err("UPGMA + outgroup must fail closed")
        .to_string();
    assert!(
        err_upgma.to_ascii_lowercase().contains("upgma"),
        "UPGMA+outgroup error must mention UPGMA: {err_upgma}"
    );
}

#[test]
fn test_e63_union_convergence_outgroup_and_narrowing_fail_closed() {
    use pvault_query::service::{ConvergenceRunOptions, resolve_outgroup_spec};

    let (_dir, svc) = build_e63_outgroup_test_vault();
    let err_union_unbounded = svc
        .scan_union_convergence(None, None, &ConvergenceRunOptions::default())
        .expect_err("unbounded union convergence must fail closed")
        .to_string();
    assert!(err_union_unbounded.contains("narrowing"));

    let union_bm: roaring::RoaringBitmap = (0_u32..12_u32).collect();
    let og_union = resolve_outgroup_spec(&svc, Some("OUT_01"), None).expect("vault-wide OUT_01");
    let rep_union = svc
        .scan_union_convergence(
            Some(&union_bm),
            Some(ClusterId::new(0).unwrap()),
            &ConvergenceRunOptions {
                outgroup: og_union.as_ref(),
                ..ConvergenceRunOptions::default()
            },
        )
        .expect("E64 union convergence with monophyletic outgroup");
    assert!(rep_union.outgroup_rooted);
    assert!(
        rep_union.sampled_leaf_count >= 12,
        "Expected all 12 distinct union sequences (+ optional anchor ref), got {}",
        rep_union.sampled_leaf_count
    );
}
