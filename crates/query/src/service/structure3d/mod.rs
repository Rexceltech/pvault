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
pub(crate) use resolve::filter_biological_cofactors;
pub use resolve::{
    AfdbDisorderRankKey, BidirectionalCompleteTier, MPNN_PARTNER_INTERFACE_CROP_CUTOFF_A,
    Pv3dAsm2OligomerContext, StructuralAccuracyTier, TargetCompletenessTier, TemplateCoverageTier,
    TemplateIdentityTier, TemplateRankKey, compute_pv3dasm2_oligomer_interface_mask,
    optimistic_target_cov_pct, order_service_refs_for_accession, order_services_for_accession,
    resolve_pv3dasm2_oligomer_context,
};
pub use search_3di::{Structural3DiQueryServices, execute_3di_search_with_services};
