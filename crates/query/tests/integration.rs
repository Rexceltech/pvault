//! Single-binary integration tests for `pvault_query`.
#![allow(
    clippy::allow_attributes,
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "Integration test assertions"
)]

#[path = "integration/format_and_query.rs"]
mod format_and_query;

#[path = "integration/conservation.rs"]
mod conservation;

#[path = "integration/colabfold_syncmer.rs"]
mod colabfold_syncmer;

#[path = "integration/wave3_arath_multimer.rs"]
mod wave3_arath_multimer;

#[path = "integration/wave4_arath_polish.rs"]
mod wave4_arath_polish;

#[path = "integration/wave5_public_corpus.rs"]
mod wave5_public_corpus;

#[path = "integration/full_length_termini_oracle.rs"]
mod full_length_termini_oracle;

#[path = "integration/wave_a2_holdout_polish.rs"]
mod wave_a2_holdout_polish;
