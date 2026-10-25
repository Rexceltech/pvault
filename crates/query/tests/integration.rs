//! Single-binary integration tests for `pvault_query`.
#![allow(
    clippy::allow_attributes,
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "Integration test assertions"
)]

#[path = "integration/format_and_query.rs"]
mod format_and_query;

#[path = "integration/ingest_tar_a3m.rs"]
mod ingest_tar_a3m;

#[path = "integration/conservation.rs"]
mod conservation;

#[path = "integration/colabfold_syncmer.rs"]
mod colabfold_syncmer;
