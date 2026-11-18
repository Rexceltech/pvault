//! Zero-Copy 64-Byte-Aligned NCBI Taxonomy Side-Table (`tax.pvtax`, `RM-89`).
//!
//! Provides an $O(1)$ Euler-tour interval tree, merged `TaxId` redirector, strain-to-species
//! lineage normalizer, and scientific name CSR dictionary over the full `2.85M`-node NCBI
//! taxonomy tree without inflating `.pvault` Section 4.

mod builder;
mod format;
mod reader;

pub use builder::TaxPvtaxBuilder;
#[cfg(test)]
use format::align_up_64;
pub use format::{
    CladeEvalPlan, CladeNodeIdx, CladeSelector, DfsRank, EulerInterval, PVTAX_MAGIC,
    PVTAX_SECTION0_BYTES, PVTAX_VERSION, RawCladeNode, RawPvtaxHeader, RawPvtaxSkBitmapEntry,
    RawPvtaxVaultSkDirEntry, RawTaxNodeEntry, TaxNodeView, TaxPvtaxBuildStats, TaxRankKind,
    TaxonomyInputSource,
};
pub use reader::TaxPvtaxView;

#[cfg(test)]
mod tests;
