//! Shared synthetic fixture builders and assertion helpers for `pvault-audit` integration tests.

use pvault_3d::nerf::BackboneResidueAtoms;
use pvault_audit::{AuditIssueSeverity, ConstructAuditReportDto};
use pvault_core::types::{CofactorCode, ConstructPos1};
use pvault_query::service::VaultService;
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::p3d::P3dChainInput;
pub(crate) use pvault_test_utils::{
    LigandContactSpec, StockholmClusterSpec, TestBackboneGeometry, TestP3dChainSpec,
    fill_compact_globular_span, make_lig_contact, mutate_ascii, parse_res, place_atom_with_cb,
    shift_atoms, synthesize_compact_globular_backbone as synthesize_globular_backbone,
    synthesize_cylindrical_globular_backbone as synthesize_compact_globular_backbone,
    write_p3d_vault, write_p3d_vault_with_ligands, write_stockholm_pvault,
};
use std::path::Path;

pub(crate) trait TestP3dChainSpecExt {
    fn build(self) -> P3dChainInput;
}

impl TestP3dChainSpecExt for TestP3dChainSpec {
    fn build(self) -> P3dChainInput {
        self.try_build().expect("valid synthetic p3d chain")
    }
}

pub(crate) fn cpos(v: u16) -> ConstructPos1 {
    ConstructPos1::new(v).expect("valid 1-based construct pos")
}

pub(crate) fn check_report_invariants(rep: &ConstructAuditReportDto) -> Vec<String> {
    let mut errs = Vec::new();
    let err_cnt = rep
        .issues
        .iter()
        .filter(|i| i.severity == AuditIssueSeverity::Error)
        .count();
    let warn_cnt = rep
        .issues
        .iter()
        .filter(|i| i.severity == AuditIssueSeverity::Warning)
        .count();
    let info_cnt = rep
        .issues
        .iter()
        .filter(|i| i.severity == AuditIssueSeverity::Info)
        .count();
    if err_cnt != rep.error_count {
        errs.push(format!("error_count {} != {err_cnt}", rep.error_count));
    }
    if warn_cnt != rep.warning_count {
        errs.push(format!("warning_count {} != {warn_cnt}", rep.warning_count));
    }
    if info_cnt != rep.info_count {
        errs.push(format!("info_count {} != {info_cnt}", rep.info_count));
    }
    for iss in &rep.issues {
        if let (Some(cid), Some(sp)) = (iss.chain_id, iss.span)
            && let Some(ch) = rep.chains.iter().find(|c| c.chain_id == cid)
            && usize::from(sp.end_1based()) > ch.seq_len
        {
            errs.push(format!(
                "issue {} span {:?} exceeds chain #{cid} len {}",
                iss.code.as_str(),
                sp,
                ch.seq_len
            ));
        }
    }
    errs
}

pub(crate) fn assert_coherent(label: &str, rep: &ConstructAuditReportDto) {
    let violations = check_report_invariants(rep);
    assert!(
        violations.is_empty(),
        "{label}: report invariant violations: {violations:?}"
    );
}

pub(crate) fn build_deep_stockholm_cluster(
    fam_id: &str,
    centroid_acc: &str,
    centroid_seq: &str,
    protected_cols0: &[usize],
) -> String {
    StockholmClusterSpec::deep_default(fam_id, centroid_acc, centroid_seq, protected_cols0).build()
}

pub(crate) fn build_deep_stockholm_cluster_cys_preserved(
    fam_id: &str,
    centroid_acc: &str,
    centroid_seq: &str,
    protected_cols0: &[usize],
) -> String {
    StockholmClusterSpec::deep_cys_preserved(fam_id, centroid_acc, centroid_seq, protected_cols0)
        .build()
}

pub(crate) struct ExperimentalP3dChainSpec<'a> {
    pub(crate) accession: &'a str,
    pub(crate) secondary_accession: Option<&'a str>,
    pub(crate) seq: &'a str,
    pub(crate) atoms: &'a [BackboneResidueAtoms],
    pub(crate) resolution_a: f32,
    pub(crate) cofactors: Vec<CofactorCode>,
    pub(crate) cofactor_contacts: Vec<u16>,
}

pub(crate) fn make_experimental_chain_from_atoms(
    spec: ExperimentalP3dChainSpec<'_>,
) -> P3dChainInput {
    TestP3dChainSpec::new(spec.accession, spec.seq)
        .secondary_opt(spec.secondary_accession)
        .description(&format!("Experimental {}", spec.accession))
        .resolution(spec.resolution_a)
        .geometry(TestBackboneGeometry::CustomAtoms(spec.atoms.to_vec()))
        .cofactors(spec.cofactors, spec.cofactor_contacts)
        .build()
}

pub(crate) fn make_experimental_p3d_chain(
    accession: &str,
    secondary_accession: Option<&str>,
    seq: &str,
    resolution_a: f32,
) -> P3dChainInput {
    TestP3dChainSpec::new(accession, seq)
        .secondary_opt(secondary_accession)
        .description(&format!("Experimental {accession}"))
        .resolution(resolution_a)
        .geometry(TestBackboneGeometry::CylindricalGlobular)
        .build()
}

pub(crate) fn build_sto_vault_service(
    dir: &Path,
    name: &str,
    sto: &str,
) -> VaultService<LocalMmapStorage> {
    let reader = write_stockholm_pvault(dir, name, sto).expect("write pvault");
    VaultService::new(reader)
}

pub(crate) fn build_sto_p3d_service(
    dir: &Path,
    sto: &str,
    p3d_chains: Vec<P3dChainInput>,
) -> VaultService<LocalMmapStorage> {
    let svc = build_sto_vault_service(dir, "canary", sto);
    if p3d_chains.is_empty() {
        return svc;
    }
    let p3d = write_p3d_vault(dir, "canary", p3d_chains).expect("write p3d");
    let svc = svc.with_structure_vault(p3d);
    svc.prewarm_p3d_join_index();
    svc
}
