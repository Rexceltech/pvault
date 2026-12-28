//! Iterative Stack-Safe Newick Tree Serializer (`pvault_query::reader::tree::newick`).

use super::{NewickInternalLabelMode, TreeNode, TreeNodeId, TreeNodeKind};

/// Sanitizes an accession or organism token into a Newick-safe unquoted identifier.
#[must_use]
pub fn sanitize_newick_label(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len().min(64));
    for ch in raw.chars().take(64) {
        if ch.is_ascii_alphanumeric() || ch == '_' || ch == '.' || ch == '/' || ch == '-' {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    let trimmed = out.trim_matches('_');
    if trimmed.is_empty() {
        "seq".to_owned()
    } else {
        trimmed.to_owned()
    }
}

#[derive(Clone, Copy)]
enum NewickStep {
    Enter(TreeNodeId),
    Comma,
    ExitInternal(TreeNodeId),
}

/// Formats a rooted binary tree into a standard-compliant Newick string using the requested
/// [`NewickInternalLabelMode`] (`NodeId` emits `N<id>` for Wave 1 / Web UI parity; `Support`
/// emits numeric `aBayes` posterior support formatted to 2 decimal places for FigTree/iTOL).
#[must_use]
pub fn format_newick_tree_with_mode(
    root: TreeNodeId,
    nodes: &[TreeNode],
    mode: NewickInternalLabelMode,
) -> String {
    if nodes.is_empty() {
        return String::new();
    }
    if nodes.len() == 1 {
        let label = match &nodes[0].kind {
            TreeNodeKind::Leaf(meta) => sanitize_newick_label(&meta.accession),
            TreeNodeKind::Internal { .. } => match mode {
                NewickInternalLabelMode::NodeId => format!("N{}", nodes[0].node_id.get()),
                NewickInternalLabelMode::Support => String::new(),
            },
        };
        return format!("{label}:0.0000;");
    }

    let mut out = String::with_capacity(nodes.len() * 28);
    let mut stack = vec![NewickStep::Enter(root)];

    while let Some(step) = stack.pop() {
        match step {
            NewickStep::Enter(nid) => {
                let node = &nodes[nid.as_usize()];
                if let (Some(l), Some(r)) = (node.left_child, node.right_child) {
                    out.push('(');
                    stack.push(NewickStep::ExitInternal(nid));
                    stack.push(NewickStep::Enter(r));
                    stack.push(NewickStep::Comma);
                    stack.push(NewickStep::Enter(l));
                } else if let TreeNodeKind::Leaf(ref meta) = node.kind {
                    let lbl = sanitize_newick_label(&meta.accession);
                    let _ = std::fmt::Write::write_fmt(
                        &mut out,
                        format_args!("{lbl}:{:.4}", node.branch_length),
                    );
                }
            }
            NewickStep::Comma => {
                out.push(',');
            }
            NewickStep::ExitInternal(nid) => {
                let node = &nodes[nid.as_usize()];
                out.push(')');
                match mode {
                    NewickInternalLabelMode::NodeId => {
                        let _ =
                            std::fmt::Write::write_fmt(&mut out, format_args!("N{}", nid.get()));
                    }
                    NewickInternalLabelMode::Support => {
                        if nid != root
                            && let TreeNodeKind::Internal {
                                abayes_support: Some(sup),
                                ..
                            } = node.kind
                            && sup.is_finite()
                        {
                            let clamped = sup.clamp(0.0, 1.0);
                            let _ =
                                std::fmt::Write::write_fmt(&mut out, format_args!("{clamped:.2}"));
                        }
                    }
                }
                if nid != root {
                    let _ = std::fmt::Write::write_fmt(
                        &mut out,
                        format_args!(":{:.4}", node.branch_length),
                    );
                }
            }
        }
    }
    out.push(';');
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reader::tree::TreeLeafMeta;
    use pvault_core::types::Percentage;

    #[test]
    fn newick_emits_standard_alphanumeric_internal_node_labels_and_support_mode() {
        let leaf = |id: u16, acc: &str, parent: u16| TreeNode {
            node_id: TreeNodeId::new(id).expect("nid"),
            parent: TreeNodeId::new(parent),
            left_child: None,
            right_child: None,
            branch_length: 0.125,
            distance_from_root: 0.25,
            leaf_span_start: id,
            leaf_span_len: 1,
            represented_seq_count: 1,
            kind: TreeNodeKind::Leaf(TreeLeafMeta {
                seq_id: None,
                accession: acc.to_owned(),
                description: None,
                tax_id: None,
                taxon_label: "Tax".to_owned(),
                pct_id_to_centroid: Percentage::FULL,
                cov_to_centroid: Percentage::FULL,
                query_pct_id: None,
                seq_len: 10,
                is_centroid: id == 0,
                is_pinned_construct: false,
                selected_col_residue: None,
            }),
        };
        let internal =
            |id: u16, parent: Option<u16>, l: u16, r: u16, bl: f32, sup: Option<f32>| TreeNode {
                node_id: TreeNodeId::new(id).expect("nid"),
                parent: parent.and_then(TreeNodeId::new),
                left_child: TreeNodeId::new(l),
                right_child: TreeNodeId::new(r),
                branch_length: bl,
                distance_from_root: 0.0,
                leaf_span_start: 0,
                leaf_span_len: 2,
                represented_seq_count: 2,
                kind: TreeNodeKind::Internal {
                    dominant_tax_id: None,
                    dominant_taxon_label: "Tax".to_owned(),
                    mean_pct_id: Percentage::FULL,
                    abayes_support: sup,
                    alrt_stat: sup.map(|_| 12.4),
                },
            };
        let nodes = vec![
            leaf(0, "P00001", 3),
            leaf(1, "P00002", 3),
            leaf(2, "P00003", 4),
            internal(3, Some(4), 0, 1, 0.0312, Some(0.98)),
            internal(4, None, 3, 2, 0.0, None),
        ];
        let nwk_id = format_newick_tree_with_mode(
            TreeNodeId::new(4).expect("root"),
            &nodes,
            NewickInternalLabelMode::NodeId,
        );
        assert_eq!(
            nwk_id,
            "((P00001:0.1250,P00002:0.1250)N3:0.0312,P00003:0.1250)N4;"
        );
        let nwk_sup = format_newick_tree_with_mode(
            TreeNodeId::new(4).expect("root"),
            &nodes,
            NewickInternalLabelMode::Support,
        );
        assert_eq!(
            nwk_sup,
            "((P00001:0.1250,P00002:0.1250)0.98:0.0312,P00003:0.1250);"
        );
    }
}
