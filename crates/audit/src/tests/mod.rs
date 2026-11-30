//! Unit tests for `pvault_audit` (`INV-AUDIT-NO-A3M-1`, `INV-AUDIT-DEVELOPABILITY-2`, `INV-AUDIT-PARITY-3`).

mod chimeras_domains_3d;
mod evolution_dms_batch;
mod fixtures;
mod ingress_and_dna;
mod multimer_and_wire;
mod surface_cys_cofactors;
mod tags_cleavage_degron;
mod topology_crop_idr;

use crate::diagnostics::CheckEmission;
use crate::{
    AuditChecksSummaryDto, AuditIssueCode, AuditIssueDto, AuditIssueSeverity, AuditPassCode,
    AuditSkippedCode, ChainViabilityDto, ConstructAuditReportDto, DiagnosticActionKind,
};
use pvault_core::biophysics::{
    ConstructDiagnosticCategory, ConstructDiagnosticSeverity, DiagnosticEvidenceTermDto,
};
use pvault_core::types::ConstructSpan1;

/// Test-only unified wrapper over the 3 disjoint production diagnostic code enums so test helpers
/// (`find_code`, `assert_has_code`, `assert_no_code`, `d.code == AuditIssueCode::...`) accept any
/// of [`AuditIssueCode`], [`AuditPassCode`], or [`AuditSkippedCode`] directly.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum TestDiagCode {
    Issue(AuditIssueCode),
    Pass(AuditPassCode),
    Skipped(AuditSkippedCode),
}

impl TestDiagCode {
    #[inline]
    #[must_use]
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Issue(c) => c.as_str(),
            Self::Pass(c) => c.as_str(),
            Self::Skipped(c) => c.as_str(),
        }
    }
}

impl From<AuditIssueCode> for TestDiagCode {
    #[inline]
    fn from(c: AuditIssueCode) -> Self {
        Self::Issue(c)
    }
}

impl From<AuditPassCode> for TestDiagCode {
    #[inline]
    fn from(c: AuditPassCode) -> Self {
        Self::Pass(c)
    }
}

impl From<AuditSkippedCode> for TestDiagCode {
    #[inline]
    fn from(c: AuditSkippedCode) -> Self {
        Self::Skipped(c)
    }
}

impl PartialEq<AuditIssueCode> for TestDiagCode {
    #[inline]
    fn eq(&self, other: &AuditIssueCode) -> bool {
        matches!(self, Self::Issue(c) if c == other)
    }
}

impl PartialEq<AuditPassCode> for TestDiagCode {
    #[inline]
    fn eq(&self, other: &AuditPassCode) -> bool {
        matches!(self, Self::Pass(c) if c == other)
    }
}

impl PartialEq<AuditSkippedCode> for TestDiagCode {
    #[inline]
    fn eq(&self, other: &AuditSkippedCode) -> bool {
        matches!(self, Self::Skipped(c) if c == other)
    }
}

/// Test-only flattened view of [`CheckEmission`] / `(issues, checks)` used exclusively in unit tests.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct TestDiagnosticItem {
    pub(crate) severity: ConstructDiagnosticSeverity,
    pub(crate) category: ConstructDiagnosticCategory,
    pub(crate) chain_id: Option<u32>,
    pub(crate) chain_ids: Vec<u32>,
    pub(crate) chain_header: Option<String>,
    pub(crate) span: Option<ConstructSpan1>,
    pub(crate) code: TestDiagCode,
    pub(crate) message: String,
    pub(crate) remediation: Option<String>,
    pub(crate) action_kind: Option<DiagnosticActionKind>,
    pub(crate) action_payload: Option<String>,
    pub(crate) posterior_probability: Option<f32>,
    pub(crate) evidence_terms: Vec<DiagnosticEvidenceTermDto>,
}

fn category_for_pass(code: AuditPassCode) -> ConstructDiagnosticCategory {
    use AuditPassCode as P;
    match code {
        P::CladeConservationPass | P::ProssSerpRescueNoneNeeded => {
            ConstructDiagnosticCategory::EvolutionaryEpistasis
        }
        P::SecretedNglycPass => ConstructDiagnosticCategory::ChemicalLiability,
        P::Cysteine1dCountPass | P::Surface3dAndCysPass => {
            ConstructDiagnosticCategory::SurfaceAndDisulfide
        }
        P::BufferSolubilityPh74Pass
        | P::ComplexBufferPhPass
        | P::CytosolicExpressionSolubilityPass => ConstructDiagnosticCategory::BufferAndIsoelectric,
        P::InterDomainLinkerPass
        | P::NTermHalfLifePass
        | P::RetainedAffinityTagDetected
        | P::TerminalBoundaryCapPass => ConstructDiagnosticCategory::CleavageAndTermini,
        P::MultimerSpeciesPairing | P::PdbNovelTargetPass => {
            ConstructDiagnosticCategory::MultimerCoEvolution
        }
        _ => ConstructDiagnosticCategory::TopologyAndIntent,
    }
}

fn category_for_skipped(code: AuditSkippedCode) -> ConstructDiagnosticCategory {
    use AuditSkippedCode as S;
    match code {
        S::BatchRankingSkipped
        | S::CladeConservationSkipped
        | S::DmsSkipped
        | S::EpistasisFitnessSkipped
        | S::ParentMutationsOutsideScoredDomainSkipped
        | S::ProssRescueSkipped
        | S::SerpRescueSkipped
        | S::ShortPeptideHomologySkipped => ConstructDiagnosticCategory::EvolutionaryEpistasis,
        S::CofactorCheckSkipped | S::SecretedNglycSkipped => {
            ConstructDiagnosticCategory::ChemicalLiability
        }
        S::Surface3dSkipped => ConstructDiagnosticCategory::SurfaceAndDisulfide,
        S::CytosolicExpressionSolubilitySkipped => {
            ConstructDiagnosticCategory::BufferAndIsoelectric
        }
        S::InterDomainLinkerSkipped | S::NDegronSkipped | S::TerminalBoundaryCapSkipped => {
            ConstructDiagnosticCategory::CleavageAndTermini
        }
        S::HomomerCoevolutionSkipped | S::MultimerPairingSkipped | S::PdbNoveltySkipped => {
            ConstructDiagnosticCategory::MultimerCoEvolution
        }
        S::OrganelleTargetingCheckSkipped | S::SolubleCoreCropSkipped => {
            ConstructDiagnosticCategory::TopologyAndIntent
        }
    }
}

pub(crate) fn flatten_check_emissions(
    emissions: &[CheckEmission],
    chains: &[ChainViabilityDto],
) -> Vec<TestDiagnosticItem> {
    let header_for = |cid: Option<u32>| -> Option<String> {
        let id = cid?;
        chains
            .iter()
            .find(|c| c.chain_id == id)
            .map(|c| c.header.clone())
    };
    emissions
        .iter()
        .map(|em| {
            if let Some(issue) = em.as_issue() {
                TestDiagnosticItem {
                    severity: match issue.severity {
                        AuditIssueSeverity::Error => ConstructDiagnosticSeverity::Error,
                        AuditIssueSeverity::Warning => ConstructDiagnosticSeverity::Warning,
                        AuditIssueSeverity::Info => ConstructDiagnosticSeverity::Info,
                    },
                    category: issue.category,
                    chain_id: issue.chain_id,
                    chain_ids: issue.chain_ids.clone(),
                    chain_header: header_for(issue.chain_id),
                    span: issue.span,
                    code: TestDiagCode::Issue(issue.code),
                    message: issue.message.clone(),
                    remediation: issue.remediation.clone(),
                    action_kind: issue.action_kind,
                    action_payload: issue.action_payload.clone(),
                    posterior_probability: issue.posterior_probability,
                    evidence_terms: issue.evidence_terms.clone(),
                }
            } else if let Some(pass) = em.as_pass() {
                TestDiagnosticItem {
                    severity: ConstructDiagnosticSeverity::Pass,
                    category: category_for_pass(pass.code),
                    chain_id: pass.chain_id,
                    chain_ids: Vec::new(),
                    chain_header: header_for(pass.chain_id),
                    span: None,
                    code: TestDiagCode::Pass(pass.code),
                    message: format!("Passed: {}", pass.code.as_str()),
                    remediation: None,
                    action_kind: None,
                    action_payload: None,
                    posterior_probability: None,
                    evidence_terms: Vec::new(),
                }
            } else if let Some(skip) = em.as_skipped() {
                TestDiagnosticItem {
                    severity: ConstructDiagnosticSeverity::Skipped,
                    category: category_for_skipped(skip.code),
                    chain_id: skip.chain_id,
                    chain_ids: Vec::new(),
                    chain_header: header_for(skip.chain_id),
                    span: None,
                    code: TestDiagCode::Skipped(skip.code),
                    message: skip.reason.clone(),
                    remediation: None,
                    action_kind: None,
                    action_payload: None,
                    posterior_probability: None,
                    evidence_terms: Vec::new(),
                }
            } else {
                unreachable!("CheckEmission has exactly 3 variants")
            }
        })
        .collect()
}

fn reconstruct_slice_diagnostics(
    issues: &[AuditIssueDto],
    checks: &AuditChecksSummaryDto,
    chains: &[ChainViabilityDto],
) -> Vec<TestDiagnosticItem> {
    let header_for = |cid: Option<u32>| -> Option<String> {
        let id = cid?;
        chains
            .iter()
            .find(|c| c.chain_id == id)
            .map(|c| c.header.clone())
    };
    let passed_count = checks.passed.len()
        + checks
            .chain_passed
            .iter()
            .map(|e| e.codes.len())
            .sum::<usize>();
    let mut out = Vec::with_capacity(issues.len() + passed_count + checks.skipped.len());
    for issue in issues {
        let severity = match issue.severity {
            AuditIssueSeverity::Error => ConstructDiagnosticSeverity::Error,
            AuditIssueSeverity::Warning => ConstructDiagnosticSeverity::Warning,
            AuditIssueSeverity::Info => ConstructDiagnosticSeverity::Info,
        };
        out.push(TestDiagnosticItem {
            severity,
            category: issue.category,
            chain_id: issue.chain_id,
            chain_ids: issue.chain_ids.clone(),
            chain_header: header_for(issue.chain_id),
            span: issue.span,
            code: TestDiagCode::Issue(issue.code),
            message: issue.message.clone(),
            remediation: issue.remediation.clone(),
            action_kind: issue.action_kind,
            action_payload: issue.action_payload.clone(),
            posterior_probability: issue.posterior_probability,
            evidence_terms: issue.evidence_terms.clone(),
        });
    }
    for &code in &checks.passed {
        out.push(TestDiagnosticItem {
            severity: ConstructDiagnosticSeverity::Pass,
            category: category_for_pass(code),
            chain_id: None,
            chain_ids: Vec::new(),
            chain_header: None,
            span: None,
            code: TestDiagCode::Pass(code),
            message: format!("Passed: {}", code.as_str()),
            remediation: None,
            action_kind: None,
            action_payload: None,
            posterior_probability: None,
            evidence_terms: Vec::new(),
        });
    }
    for entry in &checks.chain_passed {
        for &code in &entry.codes {
            out.push(TestDiagnosticItem {
                severity: ConstructDiagnosticSeverity::Pass,
                category: category_for_pass(code),
                chain_id: Some(entry.chain_id),
                chain_ids: Vec::new(),
                chain_header: header_for(Some(entry.chain_id)),
                span: None,
                code: TestDiagCode::Pass(code),
                message: format!("Passed: {}", code.as_str()),
                remediation: None,
                action_kind: None,
                action_payload: None,
                posterior_probability: None,
                evidence_terms: Vec::new(),
            });
        }
    }
    for skip in &checks.skipped {
        out.push(TestDiagnosticItem {
            severity: ConstructDiagnosticSeverity::Skipped,
            category: category_for_skipped(skip.code),
            chain_id: skip.chain_id,
            chain_ids: Vec::new(),
            chain_header: header_for(skip.chain_id),
            span: None,
            code: TestDiagCode::Skipped(skip.code),
            message: skip.reason.clone(),
            remediation: None,
            action_kind: None,
            action_payload: None,
            posterior_probability: None,
            evidence_terms: Vec::new(),
        });
    }
    out
}

impl ConstructAuditReportDto {
    /// Reconstructs a flat diagnostic view from normalized `(issues, checks)` in unit tests.
    #[must_use]
    pub(crate) fn all_diagnostics(&self) -> Vec<TestDiagnosticItem> {
        reconstruct_slice_diagnostics(&self.issues, &self.checks, &self.chains)
    }

    /// Reconstructs a flat post-crop diagnostic view from normalized `post_crop` in unit tests.
    #[must_use]
    pub(crate) fn all_post_crop_diagnostics(&self) -> Vec<TestDiagnosticItem> {
        self.post_crop.as_ref().map_or_else(Vec::new, |pc| {
            reconstruct_slice_diagnostics(&pc.issues, &pc.checks, &self.chains)
        })
    }
}
