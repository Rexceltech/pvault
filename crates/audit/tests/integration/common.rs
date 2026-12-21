//! Shared synthetic fixture builders and assertion helpers for `pvault-audit` integration tests.

use pvault_3d::nerf::BackboneResidueAtoms;
use pvault_audit::{ConstructAuditReportDto, MAX_FINDING_SPANS};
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

fn check_scope_and_caveat_invariants(rep: &ConstructAuditReportDto, errs: &mut Vec<String>) {
    match rep.audit_scope {
        pvault_audit::AuditScope::SingleConstructFull if rep.chains.len() != 1 => {
            errs.push(format!(
                "SingleConstructFull requires chains.len() == 1, got {}",
                rep.chains.len()
            ));
        }
        pvault_audit::AuditScope::MultimerConstructFull if rep.chains.len() < 2 => {
            errs.push(format!(
                "MultimerConstructFull requires chains.len() >= 2, got {}",
                rep.chains.len()
            ));
        }
        _ => {}
    }
    if rep.audit_checks.quaternary_and_assembly.is_some() != (rep.chains.len() >= 2) {
        errs.push(format!(
            "quaternary_and_assembly presence ({}) != (chains.len() >= 2) ({})",
            rep.audit_checks.quaternary_and_assembly.is_some(),
            rep.chains.len()
        ));
    }
    let has_surface_skip = rep
        .skipped
        .iter()
        .any(|s| s.code == pvault_audit::AuditSkippedCode::Surface3dSkipped);
    let caveat_skip = rep
        .skipped
        .iter()
        .find(|s| s.code == pvault_audit::AuditSkippedCode::TemplateCaveatSkipped);
    if let Some(skip) = caveat_skip {
        let expected_joined = rep
            .template_caveats
            .iter()
            .map(|c| c.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        let expected_reason = format!(
            "3D surface/disulfide evaluation is partial due to construct template caveat(s): {expected_joined}."
        );
        if rep.template_caveats.is_empty() || skip.reason != expected_reason {
            errs.push(format!(
                "TEMPLATE_CAVEAT_SKIPPED '{}' diverged from root template_caveats {:?}",
                skip.reason, rep.template_caveats
            ));
        }
    } else if !rep.template_caveats.is_empty() && !has_surface_skip {
        errs.push(format!(
            "non-empty template_caveats {:?} without Surface3dSkipped or TEMPLATE_CAVEAT_SKIPPED",
            rep.template_caveats
        ));
    }
}

pub(crate) fn check_report_invariants(rep: &ConstructAuditReportDto) -> Vec<String> {
    let mut errs = Vec::new();
    if rep.conflicts.len() != rep.detected_conflicts {
        errs.push(format!(
            "detected_conflicts {} != {}",
            rep.detected_conflicts,
            rep.conflicts.len()
        ));
    }
    if rep.observations.len() != rep.observation_count {
        errs.push(format!(
            "observation_count {} != {}",
            rep.observation_count,
            rep.observations.len()
        ));
    }
    if rep.skipped.len() != rep.skipped_count {
        errs.push(format!(
            "skipped_count {} != {}",
            rep.skipped_count,
            rep.skipped.len()
        ));
    }
    let exp_partial = rep.audit_checks.partial_checks();
    if rep.partial_checks != exp_partial {
        errs.push(format!(
            "partial_checks {} != ledger {}",
            rep.partial_checks, exp_partial
        ));
    }
    let exp_not_eval = rep.audit_checks.not_evaluated_checks();
    if rep.not_evaluated_checks != exp_not_eval {
        errs.push(format!(
            "not_evaluated_checks {} != ledger {}",
            rep.not_evaluated_checks, exp_not_eval
        ));
    }
    check_scope_and_caveat_invariants(rep, &mut errs);
    if rep.chains.len() == 1
        && rep
            .skipped
            .iter()
            .any(|s| s.code == pvault_audit::AuditSkippedCode::MultimerPairingSkipped)
    {
        errs.push("single-chain monomer emitted MULTIMER_PAIRING_SKIPPED".to_owned());
    }
    for conflict in rep
        .conflicts
        .iter()
        .filter(|c| c.code == pvault_audit::AuditConflictCode::ExcisedMetalOrCatalyticSite)
    {
        if rep.skipped.iter().any(|s| {
            s.code == pvault_audit::AuditSkippedCode::CofactorCheckSkipped
                && (s.chain_id.is_none() || s.chain_id == conflict.chain_id)
        }) {
            errs.push(format!(
                "EXCISED_METAL_OR_CATALYTIC_SITE (chain {:?}) contradicts COFACTOR_CHECK_SKIPPED",
                conflict.chain_id
            ));
        }
    }
    if rep.evidence_coverage.structure_3d == pvault_audit::Structure3dCoverageTier::Partial
        && !matches!(
            rep.audit_checks.disulfides_and_surface_3d,
            pvault_audit::AuditCheckStatus::Partial | pvault_audit::AuditCheckStatus::Conflict
        )
    {
        errs.push(format!(
            "structure_3d == Partial requires disulfides_and_surface_3d in {{Partial, Conflict}}, got {:?}",
            rep.audit_checks.disulfides_and_surface_3d
        ));
    }
    for c in &rep.cofactors {
        if c.cofactor_class == pvault_core::types::CofactorClass::SmallMoleculeLigandOrInhibitor
            && (c.tier != pvault_audit::CofactorEvidenceTier::SmallMoleculeOrInhibitor
                || !c.verified_3d
                || c.provenance != pvault_audit::CofactorProvenance::PdbHolo
                || !c.in_primary_template)
        {
            errs.push(format!(
                "SmallMoleculeLigandOrInhibitor '{}' has invalid tier/provenance in report.cofactors: {:?}",
                c.label, c.tier
            ));
        }
        if c.tier == pvault_audit::CofactorEvidenceTier::LowOccupancyOrUnvettedMetal
            && (!c.verified_3d
                || c.provenance != pvault_audit::CofactorProvenance::PdbHolo
                || !c.in_primary_template)
        {
            errs.push(format!(
                "LowOccupancyOrUnvettedMetal '{}' must be verified_3d PdbHolo in_primary_template in report.cofactors",
                c.label
            ));
        }
    }
    check_chain_cys_and_cofactor_invariants(rep, &mut errs);
    check_finding_span_invariants(rep, &mut errs);
    errs
}

fn check_finding_span_invariants(rep: &ConstructAuditReportDto, errs: &mut Vec<String>) {
    let mut check_spans =
        |cid: Option<u32>, spans: &[pvault_core::types::ConstructSpan1], code: &str| {
            if spans.len() > MAX_FINDING_SPANS {
                errs.push(format!(
                    "{code} spans len {} > {MAX_FINDING_SPANS}",
                    spans.len()
                ));
            }
            for w in spans.windows(2) {
                if w[0] >= w[1] {
                    errs.push(format!(
                        "{code} spans not strictly sorted/deduped: {spans:?}"
                    ));
                    break;
                }
            }
            if let Some(cid) = cid
                && let Some(ch) = rep.chains.iter().find(|c| c.chain_id == cid)
            {
                for &sp in spans {
                    if usize::from(sp.end_1based()) > ch.seq_len {
                        errs.push(format!(
                            "finding {code} span {sp:?} exceeds chain #{cid} len {}",
                            ch.seq_len
                        ));
                    }
                }
            }
        };
    for c in &rep.conflicts {
        check_spans(c.chain_id, &c.spans, c.code.as_str());
    }
    for o in &rep.observations {
        check_spans(o.chain_id, &o.spans, o.code.as_str());
    }
}

pub(crate) fn assert_coherent(label: &str, rep: &ConstructAuditReportDto) {
    let violations = check_report_invariants(rep);
    assert!(
        violations.is_empty(),
        "{label}: report invariant violations: {violations:?}"
    );
}

fn check_chain_cys_and_cofactor_invariants(rep: &ConstructAuditReportDto, errs: &mut Vec<String>) {
    for ch in &rep.chains {
        if rep.intent == pvault_core::biophysics::ConstructCompartmentIntent::Cytosolic
            && !ch.nglyc_sequon_spans.is_empty()
        {
            errs.push(format!(
                "Cytosolic chain #{} emitted non-empty nglyc_sequon_spans: {:?}",
                ch.chain_id, ch.nglyc_sequon_spans
            ));
        }
        for c in &ch.cofactors {
            if c.cofactor_class == pvault_core::types::CofactorClass::SmallMoleculeLigandOrInhibitor
                && (c.tier != pvault_audit::CofactorEvidenceTier::SmallMoleculeOrInhibitor
                    || !c.verified_3d
                    || c.provenance != pvault_audit::CofactorProvenance::PdbHolo
                    || !c.in_primary_template)
            {
                errs.push(format!(
                    "SmallMoleculeLigandOrInhibitor '{}' has invalid tier/provenance in chain #{} cofactors: {:?}",
                    c.label, ch.chain_id, c.tier
                ));
            }
            if c.tier == pvault_audit::CofactorEvidenceTier::LowOccupancyOrUnvettedMetal
                && (!c.verified_3d
                    || c.provenance != pvault_audit::CofactorProvenance::PdbHolo
                    || !c.in_primary_template)
            {
                errs.push(format!(
                    "LowOccupancyOrUnvettedMetal '{}' must be verified_3d PdbHolo in_primary_template in chain #{}",
                    c.label, ch.chain_id
                ));
            }
        }
        let Some(ref surf) = ch.surface_audit else {
            continue;
        };
        for sp in &ch.unmodeled_3d_spans {
            let s1 = sp.start_1based();
            let e1 = sp.end_1based();
            for p in &surf.disulfide_pairs {
                if (s1..=e1).contains(&p.res_i_1based.get())
                    || (s1..=e1).contains(&p.res_j_1based.get())
                {
                    errs.push(format!(
                        "chain #{}: disulfide pair {p:?} overlaps unmodeled_3d_span {sp:?}",
                        ch.chain_id
                    ));
                }
            }
            for fc in &surf.exposed_free_cysteines {
                if (s1..=e1).contains(&fc.residue_1based.get()) {
                    errs.push(format!(
                        "chain #{}: exposed free cys {fc:?} overlaps unmodeled_3d_span {sp:?}",
                        ch.chain_id
                    ));
                }
            }
            for mc in &surf.metal_coordinated_residues {
                if (s1..=e1).contains(&mc.get()) {
                    errs.push(format!(
                        "chain #{}: metal cys {mc:?} overlaps unmodeled_3d_span {sp:?}",
                        ch.chain_id
                    ));
                }
            }
        }
    }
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
