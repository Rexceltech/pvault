//! Single-binary integration tests for `pvault_audit`.
#![allow(
    clippy::allow_attributes,
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "Integration test assertions"
)]

#[path = "integration/audit_oracles.rs"]
mod audit_oracles;

#[path = "integration/wave3_arath_multimer.rs"]
mod wave3_arath_multimer;

#[path = "integration/wave4_arath_polish.rs"]
mod wave4_arath_polish;

#[path = "integration/wave5_public_corpus.rs"]
mod wave5_public_corpus;

#[path = "integration/wave_a2_holdout_polish.rs"]
mod wave_a2_holdout_polish;
