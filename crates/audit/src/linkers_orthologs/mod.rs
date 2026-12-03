//! Vault Header/Member Annotations, `.pdom` Domain Projection & Large-N-Fusion Tags,
//! 3D DSSP Inter-Domain Linkers, & Clade $N_{\text{eff}}$ (`pvault_audit::linkers_orthologs`).

mod linkers_3d;
mod orthologs;
mod pdom_projection;

pub(crate) use self::linkers_3d::{
    HydrophobicLinkerOrigin, ProteaseLinkerOrigin, classify_hydrophobic_linker_origin,
    evaluate_3d_anchored_inter_domain_linkers,
};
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
    is_ig_c1_set_pfam_family_name, is_ig_pfam_family_name, is_ig_v_or_c1_pfam_family_name,
    is_ig_v_set_pfam_family_name, resolve_large_n_fusion_tag,
};
#[cfg(test)]
pub(crate) use self::pdom_projection::{
    detect_deterministic_large_n_fusion_tag, evaluate_template_mutations_against_reference,
    normalize_non_overlapping_labeled_domains,
};
pub(crate) use pvault_core::biophysics::immunoglobulin::{
    ImgtVTriadCoord, has_imgt_v_domain_framework_triad, is_igg_core_hinge_cys,
    scan_imgt_v_domain_triad_coords,
};
#[cfg(test)]
pub(crate) use pvault_core::types::extract_canonical_uniprot_stem;
