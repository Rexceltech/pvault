//! `pvault-query`: Two-Stage Homology & Structural Search, Clade Conservation, Phylogenetic Trees & ASR,
//! APC-Corrected Mutual Information ($\text{MI}_{\text{APC}}$), 2D MSA Viewport Tiles, `ColabFold`
//! Multimer Pairing, `.a3m` MSA Export, and Canonical `VaultService<S>` Query Orchestration.

pub mod colabfold;
pub mod dms_scoring;
pub mod dsl;
pub mod p3d_join;
pub mod prosite;
pub mod reader;
pub mod service;

pub use colabfold::VaultColabFoldExt;
pub use prosite::{
    MAX_MOTIF_BRANCHES, MotifCompositionBounds, MotifQuantifier, MotifSpan, MotifSyntaxDialect,
    PrositeBranch, PrositePattern, TeddyAnchorPair, TerminalAnchorSpec,
    query_prosite_candidate_clusters,
};
pub use reader::{
    StructureVaultSearchExt, VaultConservationExt, VaultEpistasisExt, VaultExportExt,
    VaultLookupExt, VaultQueryExt, VaultSearchExt, VaultTreeExt, VaultViewportExt,
};
pub use service::{ColabFoldSynthesisOptions, ResolvedVaultTargets, VaultService};
