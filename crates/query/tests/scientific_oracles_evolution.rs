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
    AsrSubstitutionModel, asr_rate_matrix_and_stationary_probs, build_asr_gamma4_transition_matrix,
    build_asr_transition_matrix,
};
use pvault_query::reader::tree::nj_upgma::{
    assemble_neighbor_joining, assemble_upgma, ladderize_and_populate_distances,
};
use pvault_query::reader::tree::{
    EvolutionaryDistanceMetric, PhylogeneticTree, TreeAlgorithm, TreeLeafMeta, TreeNode,
    TreeNodeId, TreeNodeKind,
};
use pvault_query::reader::{VaultConservationExt, VaultEpistasisExt, VaultReader};
use pvault_query::service::{ConstructAuditQuery, VaultService};
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::writer::VaultWriter;
use pvault_test_utils::parse_stockholm_stream;
use std::io::Cursor;
use std::sync::Arc;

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
    // Completely unobserved states (c_a = 0, c_ab = 0) MUST have a strictly negative log-odds penalty
    // and higher single-site counts (c_a = 1, 2, 10) with c_ab = 0 must be monotonically more negative.
    let e_0 = pairwise_epistatic_log2_bits(0, 0, 50, n_ij);
    let e_1 = pairwise_epistatic_log2_bits(0, 1, 50, n_ij);
    let e_2 = pairwise_epistatic_log2_bits(0, 2, 50, n_ij);
    let e_10 = pairwise_epistatic_log2_bits(0, 10, 50, n_ij);

    assert!(
        e_0 < 0.0,
        "unobserved residue c_a = 0, c_ab = 0 must have negative epistatic log-odds, got {e_0}"
    );
    assert!(
        e_0 > e_1 && e_1 > e_2 && e_2 > e_10,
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

    // EPI-1 & AUD-1: ConstructAuditReport on the identical clone cluster must report low Neff (< 2.0),
    // NOT the old fabricated `1.0 + 1.0 + 200 * 0.35 = 72.0`
    let service = VaultService::new(Arc::new(reader));
    let fasta = format!(">test_chain\n{wt_seq_str}\n");
    let query = ConstructAuditQuery::new(&fasta);
    let report = service.audit_construct(&query).unwrap();
    assert_eq!(report.chains.len(), 1);
    assert!(
        report.chains[0].neff < 2.0,
        "ConstructAuditReport chain neff on 200 identical clones must be < 2.0, got {}",
        report.chains[0].neff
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
        AsrSubstitutionModel::Blosum62Empirical,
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
            let p_single = build_asr_transition_matrix(model, t);
            let p_gamma4 = build_asr_gamma4_transition_matrix(model, t);
            for mat in [&p_single, &p_gamma4] {
                for (a, row) in mat.iter().enumerate() {
                    let s: f32 = row.iter().sum();
                    assert!(
                        (s - 1.0).abs() < 1e-5,
                        "{model:?} transition row {a} sum {s} != 1.0 at t={t}"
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
    // MUL-1 & MUL-2: RefSeq WP_ with .version suffix and arbitrary accession_rank override
    let wp1 = resolve_operon_numeric_id(Some(999_999), "WP_012345678.1");
    let wp2 = resolve_operon_numeric_id(Some(123_456), "WP_012345679.1");
    assert_eq!(wp1, Some(12_345_678));
    assert_eq!(wp2, Some(12_345_679));
    assert_eq!(wp1.unwrap().abs_diff(wp2.unwrap()), 1);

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

    // 6-char Swiss-Prot mixed-radix: P12348 -> P12349 -> P12350
    let sp_48 = extract_accession_numeric_id("sp|P12348|HIS1_ECOLI").unwrap();
    let sp_49 = extract_accession_numeric_id("P12349_ECOLI/1-100").unwrap();
    let sp_50 = extract_accession_numeric_id("UniRef90_P12350").unwrap();
    assert_eq!(sp_49 - sp_48, 1);
    assert_eq!(sp_50 - sp_49, 1);

    // Fallback to accession_rank ONLY when extract_accession_numeric_id returns None
    assert_eq!(
        resolve_operon_numeric_id(Some(42), "UNPARSABLE_LABEL"),
        Some(42)
    );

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
    // Independent double-precision (f64) Felsenstein upward-downward marginal ASR reference
    // on a 3-taxon tree: Root(4) -> L0 (t0 = 0.20) and Internal(3, t3 = 0.15) -> (L1: t1 = 0.10, L2: t2 = 0.12)
    // Column 0: L0 = W, L1 = W, L2 = F; Column 1: L0 = I, L1 = V, L2 = L.
    let tree = build_3taxon_asr_test_tree();

    let model = AsrSubstitutionModel::LgEmpirical;
    let (_, pi) = asr_rate_matrix_and_stationary_probs(model);
    let p_t0 = build_asr_gamma4_transition_matrix(model, 0.20);
    let p_t1 = build_asr_gamma4_transition_matrix(model, 0.10);
    let p_t2 = build_asr_gamma4_transition_matrix(model, 0.12);
    let p_t3 = build_asr_gamma4_transition_matrix(model, 0.15);

    let root_asr = tree
        .reconstruct_ancestral_node(TreeNodeId::new(4).unwrap(), model)
        .unwrap();
    let int_asr = tree
        .reconstruct_ancestral_node(TreeNodeId::new(3).unwrap(), model)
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
        let mut l_node3 = [0.0f64; 20];
        for a in 0..20 {
            l_node3[a] = leaf_reg(p_t1[a][l1_res]) * leaf_reg(p_t2[a][l2_res]);
        }
        let mut post_root = [0.0f64; 20];
        for r in 0..20 {
            let sum_n3: f64 = (0..20).map(|a| f64::from(p_t3[r][a]) * l_node3[a]).sum();
            post_root[r] = pi[r] * leaf_reg(p_t0[r][l0_res]) * sum_n3;
        }
        let root_norm: f64 = post_root.iter().sum();
        for v in &mut post_root {
            *v /= root_norm;
        }
        let (expected_root_idx, &expected_root_prob) = post_root
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap();
        assert_eq!(
            root_asr.columns[col_idx].residue,
            Residue::from_u8(u8::try_from(expected_root_idx).unwrap())
        );
        assert!(
            (f64::from(root_asr.columns[col_idx].posterior_prob) - expected_root_prob).abs() < 1e-5,
            "Root ASR posterior diverged from f64 reference at col {col_idx}: {} vs {expected_root_prob}",
            root_asr.columns[col_idx].posterior_prob
        );

        // Downward message from root to internal node 3
        let mut post_n3 = [0.0f64; 20];
        for a in 0..20 {
            let msg_from_root: f64 = (0..20)
                .map(|r| pi[r] * leaf_reg(p_t0[r][l0_res]) * f64::from(p_t3[r][a]))
                .sum();
            post_n3[a] = msg_from_root * l_node3[a];
        }
        let n3_norm: f64 = post_n3.iter().sum();
        for v in &mut post_n3 {
            *v /= n3_norm;
        }
        let (expected_n3_idx, &expected_n3_prob) = post_n3
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap();
        assert_eq!(
            int_asr.columns[col_idx].residue,
            Residue::from_u8(u8::try_from(expected_n3_idx).unwrap())
        );
        assert!(
            (f64::from(int_asr.columns[col_idx].posterior_prob) - expected_n3_prob).abs() < 1e-5,
            "Internal node 3 ASR posterior diverged from f64 reference at col {col_idx}: {} vs {expected_n3_prob}",
            int_asr.columns[col_idx].posterior_prob
        );
    }
}
