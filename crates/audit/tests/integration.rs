//! Single-binary integration tests for `pvault_audit`.
#![allow(
    clippy::allow_attributes,
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "Integration test assertions"
)]

#[path = "integration/common.rs"]
mod common;

#[path = "integration/audit_oracles.rs"]
mod audit_oracles;

#[path = "integration/biologics_leaders_cbs_canary.rs"]
mod biologics_leaders_cbs_canary;

#[path = "integration/cofactor_hygiene_canary.rs"]
mod cofactor_hygiene_canary;

#[path = "integration/dna_orf_canary.rs"]
mod dna_orf_canary;

#[path = "integration/fitness_batch_canary.rs"]
mod fitness_batch_canary;

#[path = "integration/phase2_audit_core_fixes.rs"]
mod phase2_audit_core_fixes;

#[path = "integration/phase2b_polish_regressions.rs"]
mod phase2b_polish_regressions;

#[path = "integration/realworld_workflow_canary.rs"]
mod realworld_workflow_canary;

#[path = "integration/wave1_foundation_regressions.rs"]
mod wave1_foundation_regressions;

#[path = "integration/wave3_arath_multimer.rs"]
mod wave3_arath_multimer;

#[path = "integration/wave4_arath_polish.rs"]
mod wave4_arath_polish;

#[path = "integration/wave5_adversarial_regression.rs"]
mod wave5_adversarial_regression;

#[path = "integration/wave5_public_corpus.rs"]
mod wave5_public_corpus;

#[path = "integration/wave9_corpus_regressions.rs"]
mod wave9_corpus_regressions;

#[path = "integration/wave_a2_holdout_polish.rs"]
mod wave_a2_holdout_polish;

#[path = "integration/denovo_3d_parent.rs"]
mod denovo_3d_parent;
