//! Thin audit adapter bridging `PrecomputedCluster3d` / `DomainCompleteness` to `pvault_3d::domak`.
use super::{chain_eval::DomainCompleteness as D, projection::AtomConstructProjection};
use pvault_3d::domak::{self, Domak3dInput, DomakDsspProvider, DomakTemplateCompleteness as C};
use pvault_core::types::{ConstructSpan1, Residue};
use pvault_query::service::discovery::PrecomputedCluster3d;

#[inline]
#[must_use]
pub(crate) fn domak_input_from_precomputed<'a>(
    p3d: &'a PrecomputedCluster3d,
    proj: &'a AtomConstructProjection,
    construct_len: usize,
    construct_residues: Option<&'a [Residue]>,
) -> Domak3dInput<'a> {
    let active = p3d.active_3d_residues();
    Domak3dInput {
        atoms: &p3d.atoms0,
        residues: (active.len() == p3d.atoms0.len()).then_some(active),
        quality: p3d.quality_track(),
        gap_runs: &p3d.resolved_3d.ensemble.state0.gap_runs,
        atom_to_construct: &proj.atom_to_construct,
        construct_len,
        construct_residues,
    }
}

#[must_use]
pub(super) fn segment_construct_domains_domak_3d(
    p3d: &PrecomputedCluster3d,
    proj: &AtomConstructProjection,
    construct_len: usize,
) -> Vec<ConstructSpan1> {
    let inp = domak_input_from_precomputed(p3d, proj, construct_len, None);
    let dssp = || p3d.dssp().states.as_slice();
    domak::segment_domains_domak_3d_with_dssp(&inp, DomakDsspProvider::Lazy(&dssp))
}

#[must_use]
pub(crate) fn evaluate_construct_template_completeness(
    p3d: &PrecomputedCluster3d,
    proj: &AtomConstructProjection,
    construct_residues: &[Residue],
    run_coverage_fallback: bool,
) -> D {
    let inp = domak_input_from_precomputed(
        p3d,
        proj,
        construct_residues.len(),
        Some(construct_residues),
    );
    let dssp = || p3d.dssp().states.as_slice();
    match domak::evaluate_template_completeness(
        &inp,
        DomakDsspProvider::Lazy(&dssp),
        run_coverage_fallback,
    ) {
        C::Complete => D::Complete,
        C::InteriorSseDeletion {
            deleted_ss_aa,
            deleted_run_aa,
        } => D::InteriorSseDeletion {
            deleted_ss_aa,
            deleted_run_aa,
        },
        C::TruncatedTemplateFallback {
            retained_aa,
            domain_aa,
        } => D::TruncatedTemplateFallback {
            retained_aa,
            domain_aa,
        },
        C::NotApplicable => D::NotApplicable,
    }
}
