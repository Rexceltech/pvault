//! Single-binary integration tests for `pvault_mcp`.
#![allow(
    clippy::allow_attributes,
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "Integration test assertions"
)]

mod integration {
    mod common;
    mod construct_audit;
    mod inter_tool_consistency;
    mod multi_turn_and_routing;
    mod staged_and_workspace_3d;
    mod structural_3di_and_dms;
}
