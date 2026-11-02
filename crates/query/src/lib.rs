//! `pvault-query`: Two-Stage Homology & Structural Search, Clade Conservation, Phylogenetic Trees & ASR,
//! APC-Corrected Mutual Information ($\text{MI}_{\text{APC}}$), 2D MSA Viewport Tiles, `ColabFold`
//! Multimer Pairing, `.a3m` MSA Export, and Canonical `VaultService<S>` Query Orchestration.

pub mod colabfold;
pub mod dsl;
pub mod prosite;
pub mod reader;
pub mod service;

pub use colabfold::VaultColabFoldExt;
pub use prosite::{
    MAX_MOTIF_BRANCHES, MotifCompositionBounds, MotifQuantifier, MotifSpan, MotifSyntaxDialect,
    PrositeBranch, PrositePattern, TeddyAnchorPair, TerminalAnchorSpec,
    query_prosite_candidate_clusters,
};
pub use pvault_storage::backend;
pub use pvault_storage::config;
pub use pvault_storage::format;
pub use pvault_storage::metadata;
pub use pvault_storage::p3d;
pub use pvault_storage::runtime;
pub use pvault_storage::spool;
pub use pvault_storage::syncmer_index;
pub use pvault_storage::writer;
pub use reader::{
    StructureVaultSearchExt, VaultConservationExt, VaultEpistasisExt, VaultExportExt,
    VaultLookupExt, VaultQueryExt, VaultSearchExt, VaultTreeExt, VaultViewportExt,
};
pub use service::{ColabFoldSynthesisOptions, ResolvedVaultTargets, VaultService};
