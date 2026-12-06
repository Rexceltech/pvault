//! Vault Header/Member Annotations, `.pdom` Domain Projection & Large-N-Fusion Tags
//! (`pvault_audit::linkers_orthologs`).

mod orthologs;
mod pdom_projection;

#[cfg(test)]
pub(crate) use self::orthologs::extract_chain_header_annotations;
pub(crate) use self::orthologs::{
    ChainVaultAnnotations, CompartmentHintClass, IgClassifyInput, VaultAnnotationLookupSpec,
    classify_ig_biology_class, is_pure_cytoplasm_compartment_hint,
    populate_reviewed_compartment_hints,
};
pub(crate) use self::pdom_projection::{
    ChainDomainsAndLinkers, DomainEvalChainContext, LabeledDomainSpan, PdomFamilySummary,
    PdomSpanOrigin, PreDomakPdomResult, extract_pre_domak_pdom_annotations,
    is_binuclear_znf_pfam_domain_label, is_ig_c1_set_pfam_family_name, is_znf_pfam_domain_label,
    resolve_large_n_fusion_tag,
};
#[cfg(test)]
pub(crate) use self::pdom_projection::{
    detect_deterministic_large_n_fusion_tag, evaluate_template_mutations_against_reference,
    is_ig_pfam_family_name, normalize_non_overlapping_labeled_domains,
};
#[cfg(test)]
pub(crate) use pvault_core::biophysics::immunoglobulin::has_imgt_v_domain_framework_triad;
pub(crate) use pvault_core::biophysics::immunoglobulin::is_igg_core_hinge_cys;
#[cfg(test)]
pub(crate) use pvault_core::types::extract_canonical_uniprot_stem;
