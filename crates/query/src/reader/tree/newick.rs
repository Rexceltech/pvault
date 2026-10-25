//! Iterative Stack-Safe Newick Tree Serializer (`pvault_query::reader::tree::newick`).

use super::{TreeNode, TreeNodeId, TreeNodeKind};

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

pub(super) fn format_newick_tree(root: TreeNodeId, nodes: &[TreeNode]) -> String {
    if nodes.is_empty() {
        return String::new();
    }
    if nodes.len() == 1 {
        let label = match &nodes[0].kind {
            TreeNodeKind::Leaf(meta) => sanitize_newick_label(&meta.accession),
            TreeNodeKind::Internal { .. } => "root".to_owned(),
        };
        return format!("{label}:0.0000;");
    }

    let mut out = String::with_capacity(nodes.len() * 24);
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
                out.push(')');
                if nid != root {
                    let node = &nodes[nid.as_usize()];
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
