//! Vault Header Annotation, `.pdom` Inter-Domain Linkers, & Clade $N_{\text{eff}}$
//! (`pvault_audit::linkers_orthologs`).
//!
//! Contains header annotations, `.pdom` + DOMAK domain projection, 3D-anchored inter-domain
//! linkers, Ig-V classification, large N-fusion fallback, and clade $N_{\text{eff}}$.

mod domains_linkers;

pub(crate) use domains_linkers::{
    ChainDomainsAndLinkers, ChainVaultAnnotations, CompartmentHintClass, DomainEvalChainContext,
    IgClassifyInput, LabeledDomainSpan, PdomFamilySummary, PdomSpanOrigin, PreDomakPdomResult,
    VaultAnnotationLookupSpec, classify_ig_biology_class,
    evaluate_3d_anchored_inter_domain_linkers, has_imgt_v_domain_framework_triad,
    is_ig_v_or_c1_pfam_family_name, is_igg_core_hinge_cys, is_pure_cytoplasm_compartment_hint,
    resolve_large_n_fusion_tag,
};
#[cfg(test)]
pub(crate) use domains_linkers::{
    TemplateMutationReference, detect_deterministic_large_n_fusion_tag,
    evaluate_template_mutations_against_reference, extract_canonical_uniprot_stem,
    extract_chain_header_annotations, is_authoritative_ig_domain_chain,
    is_authoritative_ig_domain_chain_with_cues, is_ig_pfam_family_name, is_uniparc_accession,
    normalize_non_overlapping_labeled_domains,
};
