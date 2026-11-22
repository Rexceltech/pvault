//! 3D Structural Resolution & Local `NeRF` Geometry Evaluation (`pvault_query::service::structure3d`).

mod constellation;
mod geometry_export;
mod resolve;
mod search_3di;

#[cfg(test)]
mod tests;

pub(super) use super::p3d_join_builder::P3dSortedProbeSweepConfig;
pub use pvault_storage::p3d::{
    evaluate_3d_geometry_report, evaluate_3d_geometry_report_with_entropy,
};
pub(super) use resolve::slice_chain_gap_runs;
pub use resolve::{
    AfdbDisorderRankKey, StructuralAccuracyTier, TemplateCoverageTier, TemplateIdentityTier,
    TemplateRankKey, order_service_refs_for_accession, order_services_for_accession,
};
pub(crate) use resolve::{CanonicalChainWindow, RawChainWindowInput, filter_biological_cofactors};
pub use search_3di::{Structural3DiQueryServices, execute_3di_search_with_services};
