//! Wave 3 PR 9 (`RM-128` Phase 2B + `RM-143` / `E36`) Glass-Box Bayesian Posterior & Evidence Ledger Tests.
//!
//! Verifies `INV-AUDIT-BAYESIAN-CALIBRATION-1` (Option 1 Strict Calibration Honesty Gate):
//! - Calibrated models (`SpVsTm1`, 1D `TmHelix`, `PosteriorGatedSpCys`) emit finite
//!   `posterior_probability: Some(p)` in `[0.0, 1.0]` alongside `1..=4` `evidence_terms`.
//! - Abstained models (`SecretedNglyc`, `CofactorFusion`, 3D-composite `TmHelix`) emit
//!   `posterior_probability: None` while STILL surfacing `1..=4` transparent `evidence_terms`.
//! - Deterministic rules (`INTERNAL_STOP_CODON`, `MISSING_INITIATOR_MET`, `Curated` SP,
//!   `CofactorSmallMoleculeLigandNote`) ALWAYS omit both `posterior_probability` and `evidence_terms`.

use super::fixtures::make_minimal_chain_dto;
use crate::chain_eval::{
    ChainAuditExecutionMode, ChainTopologyClass, CropDecision, ResolvedSignalPeptide,
};
use crate::terminal_arch::TerminalArchitecture;
use crate::{
    AuditDetailLevel, AuditDiagnosticCode, AuditPolicyContext, CofactorAnnotationDto,
    CofactorProvenance, ConstructAuditQuery, VaultAuditExt,
};
use pvault_core::biophysics::{
    ApoDonorShellGeometryGrade, CofactorBayesianInput, ConstructCompartmentIntent,
    DecisionCostProfile, ExperimentalApoEvidence, ExpressionHost, MAX_DIAGNOSTIC_EVIDENCE_TERMS,
    PdbHoloHomologEvidence, SignalPeptideProvenance, fuse_cofactor_posterior,
};
use pvault_core::search::HomologSearchPassMode;
use pvault_core::types::{CofactorClass, ConstructPos1, Pos1, Residue, TopologyMode};
use pvault_query::colabfold::ParalogPairingStrategy;
use pvault_query::service::VaultService;
use pvault_storage::backend::LocalMmapStorage;
use pvault_storage::reader::VaultReader;
use pvault_storage::writer::VaultWriter;
use std::sync::Arc;

fn build_tiny_audit_service() -> (tempfile::TempDir, VaultService<LocalMmapStorage>) {
    let tmp = tempfile::tempdir().expect("tempdir");
    let path = tmp.path().join("glassbox_test.pvault");
    let sto = concat!(
        "# STOCKHOLM 1.0\n",
        "#=GF ID TinyFam\n",
        "#=GF AC PF99999.1\n",
        "P99999.1/1-30 ACDEFGHIKLMNPQRSTVWYACDEFGHIKL\n",
        "//\n"
    );
    let mut writer = VaultWriter::new(TopologyMode::Monolithic);
    pvault_ingest::stockholm::parse_stockholm_stream(std::io::Cursor::new(sto.as_bytes()), |c| {
        writer.add_cluster(c)
    })
    .expect("parse stockholm");
    writer.finish(&path).expect("finish vault");
    let storage = LocalMmapStorage::open(&path).expect("open mmap");
    let reader = Arc::new(VaultReader::open(storage).expect("open vault reader"));
    (tmp, VaultService::new(reader))
}

fn default_query(seq: &str, intent: ConstructCompartmentIntent) -> ConstructAuditQuery<'_> {
    ConstructAuditQuery {
        fasta_or_seq: seq,
        vault_name: Some("glassbox_test"),
        cluster_selector: None,
        parent: None,
        candidate_seqs: None,
        intent,
        host: ExpressionHost::Auto,
        pairing_strategy: ParalogPairingStrategy::BestIdentity,
        pass_mode: HomologSearchPassMode::SinglePassFast,
        max_active_cols: 8,
        top_k: 8,
        dms_top_k: None,
        include_epistasis: false,
        include_rescue: false,
        detail: AuditDetailLevel::Standard,
        include_curves: false,
        batch_construct_seqs: None,
        dms_span: None,
        dna_input_mode: pvault_core::dna::DnaInputMode::Off,
        emit_dna: crate::DnaEmitMode::Off,
        avoid_enzymes: None,
    }
}

#[test]
fn predicted_signal_peptide_in_cytosolic_emits_calibrated_posterior_and_evidence_terms() {
    let (_tmp, svc) = build_tiny_audit_service();
    let hsa_prepro = concat!(
        "MKWVTFISLLFLFSSAYSRGVFRRDAHKSEVAHRFKDLGEENFKALVLIAFAQYLQQCPFEDHVKLVNEVTEFAKT",
        "CVADESAENCDKSLHTLFGDKLCTVATLRETYGEMADCCAKQEPERNECFLQHKDDNPNLPRLVRPEVDVMCTAFH",
        "DNEETFLKKYLYEIARRHPYFYAPELLFFAKRYKAAFTECCQAADKAACLLPKLDELRDEGKASSAKQRLKCASLQ"
    );
    let report = svc
        .audit_construct(&default_query(
            hsa_prepro,
            ConstructCompartmentIntent::Cytosolic,
        ))
        .expect("audit hsa_prepro");

    let sp_issue = report
        .issues
        .iter()
        .find(|i| i.code == AuditDiagnosticCode::SignalPeptideInCytosolic)
        .expect("expected SIGNAL_PEPTIDE_IN_CYTOSOLIC on prepro-HSA in cytosolic intent");
    let p = sp_issue
        .posterior_probability
        .expect("SpVsTm1 is calibrated EXPOSED (ECE=0.0088 <= 0.08)");
    assert!(p.is_finite() && (0.50..=1.0).contains(&p), "p={p}");
    assert!(
        (1..=MAX_DIAGNOSTIC_EVIDENCE_TERMS).contains(&sp_issue.evidence_terms.len()),
        "evidence_terms={:?}",
        sp_issue.evidence_terms
    );
    assert!(
        sp_issue
            .evidence_terms
            .iter()
            .any(|t| t.source == "signalp_hmm")
    );
}

#[test]
fn one_d_tm_helix_exposes_calibrated_posterior_while_deterministic_rules_omit_both_fields() {
    let (_tmp, svc) = build_tiny_audit_service();
    // Missing initiator Met ('A' start) + internal stop codon ('*') + strong 1D TM helix
    let seq = concat!(
        "ADKEDKEDKEDKEDKEDKEDKEDKEDKEDKEDKEDKEDKEDKEDKEDKEDKEDKEDKEDKE",
        "LLLLVLLVLLVLLVLLVLLVLL",
        "DKEDKEDKEDK*DKEDKEDKEDKEDKEDKEDKEDKEDKEDKEDKEDKEDKEDKEDKEDKEDKE"
    );
    let report = svc
        .audit_construct(&default_query(seq, ConstructCompartmentIntent::Cytosolic))
        .expect("audit tm + deterministic");

    let tm_issue = report
        .issues
        .iter()
        .find(|i| i.code == AuditDiagnosticCode::TmInCytosolic)
        .expect("expected TM_IN_CYTOSOLIC");
    let p = tm_issue
        .posterior_probability
        .expect("1D TmHelix is calibrated EXPOSED (ECE=0.0348 <= 0.08)");
    assert!(p.is_finite() && (0.50..=1.0).contains(&p), "p={p}");
    assert!((1..=MAX_DIAGNOSTIC_EVIDENCE_TERMS).contains(&tm_issue.evidence_terms.len()));
    assert!(
        tm_issue
            .evidence_terms
            .iter()
            .any(|t| t.source == "hessa_dg_app")
    );

    let stop_issue = report
        .issues
        .iter()
        .find(|i| i.code == AuditDiagnosticCode::InternalStopCodon)
        .expect("expected INTERNAL_STOP_CODON");
    assert!(stop_issue.posterior_probability.is_none());
    assert!(stop_issue.evidence_terms.is_empty());

    let met_issue = report
        .issues
        .iter()
        .find(|i| i.code == AuditDiagnosticCode::MissingInitiatorMet)
        .expect("expected MISSING_INITIATOR_MET");
    assert!(met_issue.posterior_probability.is_none());
    assert!(met_issue.evidence_terms.is_empty());
}

#[test]
fn secreted_nglyc_abstains_posterior_probability_while_surfacing_transparent_evidence_terms() {
    let (_tmp, svc) = build_tiny_audit_service();
    let seq = concat!(
        "MKWVTFISLLFLFSSAYSRGVFRR",
        "ADKEDKEDKENATDKEDKEDKEDKEDKEDKEDKEDKEDKEDKEDKEDKEDKEDKEDKEDKE",
        "DKEDKEDKENLTDKEDKEDKEDKEDKEDKEDKEDKEDKEDKEDKEDKEDKEDKEDKEDKEDKE"
    );
    let report = svc
        .audit_construct(&default_query(seq, ConstructCompartmentIntent::Secreted))
        .expect("audit secreted nglyc");

    let nglyc_issue = report
        .issues
        .iter()
        .find(|i| i.code == AuditDiagnosticCode::SecretedNGlycosylation)
        .expect("expected SECRETED_N_GLYCOSYLATION");
    assert!(
        nglyc_issue.posterior_probability.is_none(),
        "SecretedNglyc MUST abstain posterior_probability under Option 1 (OOF ECE=0.0883 > 0.08)"
    );
    assert!(
        (1..=MAX_DIAGNOSTIC_EVIDENCE_TERMS).contains(&nglyc_issue.evidence_terms.len()),
        "Abstained SecretedNglyc must still surface 1..=4 glass-box evidence terms"
    );
}

#[test]
fn curated_signal_peptide_omits_hmm_posterior_and_evidence_terms() {
    let seq: Vec<Residue> = "ACDEFGHIKLMNPQRSTVWY"
        .repeat(6)
        .bytes()
        .filter_map(Residue::from_ascii)
        .collect();
    let mut chain = make_minimal_chain_dto(&seq);
    chain.has_signal_peptide = true;
    chain.signal_peptide_provenance = Some(SignalPeptideProvenance::Curated);
    chain.signal_peptide_cleavage_pos = Pos1::new(20);
    let sp_post = pvault_core::biophysics::fuse_n_term_sp_vs_tm1(
        pvault_core::biophysics::NTermSpVsTm1Input {
            hmm: pvault_core::biophysics::SignalPeptideHmmPosterior {
                p_sp: 0.95,
                p_tm1_anchor: 0.02,
                map_cleavage_pos: Some(20),
                cleavage_cdf_prefix: [0.0; 65],
            },
            curated_sp: pvault_core::biophysics::CuratedSpPrior::Unannotated,
            hessa_tm1_dg_kcal: None,
            cost_profile: DecisionCostProfile::HighFpCostWarningOrCrop,
        },
    );
    let term_arch = TerminalArchitecture::from_chain(
        &chain,
        AuditPolicyContext::new(
            ConstructCompartmentIntent::Cytosolic,
            ExpressionHost::Auto,
            false,
            false,
        ),
        ChainAuditExecutionMode::FullProtein,
        ChainTopologyClass::Globular,
        ResolvedSignalPeptide::Active {
            provenance: SignalPeptideProvenance::Curated,
            cleavage_pos: ConstructPos1::new(20).expect("20"),
        },
        crate::diagnostics::SliceKind::FullConstruct,
    );
    let mut curated_diags = Vec::new();
    term_arch.append_signal_peptide_diagnostics(
        &chain,
        &CropDecision::NotNeeded,
        Some(&sp_post),
        &mut curated_diags,
    );
    let curated_sp_diag = curated_diags
        .iter()
        .find(|d| d.code == AuditDiagnosticCode::SignalPeptideInCytosolic)
        .expect("curated SP diagnostic");
    assert!(curated_sp_diag.posterior_probability.is_none());
    assert!(curated_sp_diag.evidence_terms.is_empty());
}

#[test]
fn cofactor_fusion_abstains_posterior_while_surfacing_evidence_terms_and_ligand_note_omits_both() {
    let seq: Vec<Residue> = "ACDEFGHIKLMNPQRSTVWY"
        .repeat(6)
        .bytes()
        .filter_map(Residue::from_ascii)
        .collect();
    let post = fuse_cofactor_posterior(CofactorBayesianInput {
        pfam_eb_prior: Some(0.92),
        donor_shell_geometry: ApoDonorShellGeometryGrade::CanonicalVetted,
        pdb_holo: PdbHoloHomologEvidence {
            holo_hit_count: 3,
            max_seq_identity_pct: 95.0,
        },
        experimental_apo: ExperimentalApoEvidence::default(),
        cost_profile: DecisionCostProfile::HighFpCostWarningOrCrop,
    });
    let mut cof_chain = make_minimal_chain_dto(&seq);
    cof_chain.cofactors = vec![CofactorAnnotationDto {
        label: "Zn2+".to_owned(),
        cofactor_class: CofactorClass::ProstheticMetalOrRedox,
        provenance: CofactorProvenance::PdbHolo,
        verified_3d: true,
        binding_span: None,
        chain_ids: vec![1],
        bayesian_posterior: Some(post),
    }];
    let mut cof_diags = Vec::new();
    let cof_summary = super::fixtures::summary_from_test_chain(&cof_chain);
    let report_cofs = crate::AuditSvc::<LocalMmapStorage>::collect_complex_cofactors(
        std::slice::from_ref(&cof_summary),
        &mut cof_diags,
    );
    assert_eq!(report_cofs.len(), 1);
    let cof_diag = cof_diags
        .iter()
        .find(|d| d.code == AuditDiagnosticCode::CofactorSupplementationHint)
        .expect("COFACTOR_SUPPLEMENTATION_HINT");
    assert!(cof_diag.posterior_probability.is_none());
    assert!((1..=MAX_DIAGNOSTIC_EVIDENCE_TERMS).contains(&cof_diag.evidence_terms.len()));

    let mut lig_chain = make_minimal_chain_dto(&seq);
    lig_chain.cofactors = vec![CofactorAnnotationDto {
        label: "STI".to_owned(),
        cofactor_class: CofactorClass::SmallMoleculeLigandOrInhibitor,
        provenance: CofactorProvenance::PdbHolo,
        verified_3d: true,
        binding_span: None,
        chain_ids: vec![1],
        bayesian_posterior: None,
    }];
    let mut lig_diags = Vec::new();
    let lig_summary = super::fixtures::summary_from_test_chain(&lig_chain);
    let _ = crate::AuditSvc::<LocalMmapStorage>::collect_complex_cofactors(
        &[lig_summary],
        &mut lig_diags,
    );
    let lig_diag = lig_diags
        .iter()
        .find(|d| d.code == AuditDiagnosticCode::CofactorSmallMoleculeLigandNote)
        .expect("COFACTOR_SMALL_MOLECULE_LIGAND_NOTE");
    assert!(lig_diag.posterior_probability.is_none());
    assert!(lig_diag.evidence_terms.is_empty());
}
