//! `pvault-query`: Two-Stage Homology & Structural Search, Clade Conservation, Phylogenetic Trees & ASR,
//! APC-Corrected Mutual Information ($\text{MI}_{\text{APC}}$), 2D MSA Viewport Tiles, `ColabFold`
//! Multimer Pairing, `.a3m` MSA Export, and Canonical `VaultService<S>` Query Orchestration.

pub mod colabfold;
pub mod dms_scoring;
pub mod dsl;
pub mod math;
pub mod p3d_join;
pub mod prosite;
pub mod reader;
pub mod service;

pub use colabfold::VaultColabFoldExt;
pub use prosite::{
    MAX_MOTIF_BRANCHES, MotifCompositionBounds, MotifQuantifier, MotifSpan, MotifSyntaxDialect,
    PrositeBranch, PrositePattern, TeddyAnchorPair, TerminalAnchorSpec,
};
pub use reader::{
    StructureVaultSearchExt, VaultConservationExt, VaultEpistasisExt, VaultExportExt,
    VaultLookupExt, VaultSearchExt, VaultTreeExt, VaultViewportExt,
};
pub use service::{
    ChainCachePolicy, ChainCacheRequestContext, ChainCacheSummaryDto, ColabFoldChainCache,
    ColabFoldChainCacheConfig, ColabFoldSynthesisOptions, ResolvedVaultTargets, TemplateSeedPolicy,
    TopoInferenceMode, TopoLineageInput, TopoPredictContext, TopoPredictRequestDto,
    TopoPredictResponseDto, TopoVaultSearchPolicy, VaultService, predict_pvtopo_batch,
    predict_pvtopo_records,
};
