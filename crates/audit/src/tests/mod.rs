//! Unit tests for `pvault_audit` (`INV-AUDIT-NO-A3M-1`, `INV-AUDIT-DEVELOPABILITY-2`, `INV-AUDIT-PARITY-3`).

mod chimeras_domains_3d;
mod evolution_dms_batch;
pub(crate) mod fixtures;
mod ingress_and_dna;
mod lane_c_unified_cofactor_ligands;
mod lane_f_audit_vep_coherence;
mod multimer_and_wire;
mod p3d_v7_chemistry_scale;
mod phase1_lane_b_spclamp_rm187;
mod scope_cut_invariants;
mod surface_cys_cofactors;
mod tags_cleavage_degron;
mod topology_crop_idr;
mod variant_epistasis_honesty;
mod wave10_vep_ux_and_guardrails;
mod wave11_ship_blockers_and_polish;
mod wave11b_topo_activesite_gfp;
mod wave12_cofactor_disulfide_vep;
mod wave13_tm_parity_dms_and_hygiene;
mod wave14a_physics_cofactor_template;
mod wave14b_anchoring_leaders_dna_ledger;
mod wave15a_scope_reduction;
mod wave15b_wiring_and_precision_fixes;
mod wave3_templates_and_physics;
mod wave5b_epistemic_invariants;
mod wave6_trust_and_seams;
mod wave7_consistency_and_guardrails;
mod wave8_consistency_and_composite;
mod wave9b_ledger_and_physics;

use crate::diagnostics::CheckEmission;
use crate::{
    AuditConflictCode, AuditConflictDto, AuditObservationCode, AuditObservationDto,
    AuditSkippedCode, ChainViabilityDto, ConstructAuditReportDto, DiagnosticActionKind,
    SkippedCheckDto,
};
use pvault_core::biophysics::{ConstructDiagnosticCategory, DiagnosticEvidenceTermDto};
use pvault_core::types::ConstructSpan1;

/// Test-only finding bucket classification matching the 3 compile-time disjoint production tiers.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum TestFindingKind {
    Conflict,
    Observation,
    Skipped,
}

/// Test-only unified wrapper over the 3 disjoint production finding code enums so test helpers
/// (`find_code`, `assert_has_code`, `assert_no_code`, `d.code == AuditConflictCode::...`) accept
/// any of [`AuditConflictCode`], [`AuditObservationCode`], or [`AuditSkippedCode`] directly.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum TestDiagCode {
    Conflict(AuditConflictCode),
    Observation(AuditObservationCode),
    Skipped(AuditSkippedCode),
}

impl TestDiagCode {
    #[inline]
    #[must_use]
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Conflict(c) => c.as_str(),
            Self::Observation(c) => c.as_str(),
            Self::Skipped(c) => c.as_str(),
        }
    }
}

impl From<AuditConflictCode> for TestDiagCode {
    #[inline]
    fn from(c: AuditConflictCode) -> Self {
        Self::Conflict(c)
    }
}

impl From<AuditObservationCode> for TestDiagCode {
    #[inline]
    fn from(c: AuditObservationCode) -> Self {
        Self::Observation(c)
    }
}

impl From<AuditSkippedCode> for TestDiagCode {
    #[inline]
    fn from(c: AuditSkippedCode) -> Self {
        Self::Skipped(c)
    }
}

impl PartialEq<AuditConflictCode> for TestDiagCode {
    #[inline]
    fn eq(&self, other: &AuditConflictCode) -> bool {
        matches!(self, Self::Conflict(c) if c == other)
    }
}

impl PartialEq<AuditObservationCode> for TestDiagCode {
    #[inline]
    fn eq(&self, other: &AuditObservationCode) -> bool {
        matches!(self, Self::Observation(c) if c == other)
    }
}

impl PartialEq<AuditSkippedCode> for TestDiagCode {
    #[inline]
    fn eq(&self, other: &AuditSkippedCode) -> bool {
        matches!(self, Self::Skipped(c) if c == other)
    }
}

/// Test-only flattened view of [`CheckEmission`] / `(conflicts, observations, skipped)` used
/// exclusively in unit tests.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct TestDiagnosticItem {
    pub(crate) kind: TestFindingKind,
    pub(crate) category: ConstructDiagnosticCategory,
    pub(crate) chain_id: Option<u32>,
    pub(crate) chain_ids: Vec<u32>,
    pub(crate) chain_header: Option<String>,
    pub(crate) span: Option<ConstructSpan1>,
    pub(crate) spans: Vec<ConstructSpan1>,
    pub(crate) code: TestDiagCode,
    pub(crate) message: String,
    pub(crate) action_kind: Option<DiagnosticActionKind>,
    pub(crate) action_payload: Option<String>,
    pub(crate) posterior_probability: Option<f32>,
    pub(crate) evidence_terms: Vec<DiagnosticEvidenceTermDto>,
}

fn category_for_skipped(code: AuditSkippedCode) -> ConstructDiagnosticCategory {
    use AuditSkippedCode as S;
    match code {
        S::BatchRankingSkipped
        | S::DmsSkipped
        | S::EpistasisFitnessSkipped
        | S::VepDisabledByFlagSkipped
        | S::VepLengthLimitSkipped
        | S::ParentMutationsOutsideScoredDomainSkipped
        | S::ShortPeptideHomologySkipped => ConstructDiagnosticCategory::EvolutionaryEpistasis,
        S::CofactorCheckSkipped => ConstructDiagnosticCategory::ChemicalLiability,
        S::BufferCheckSkipped => ConstructDiagnosticCategory::BufferAndIsoelectric,
        S::Surface3dSkipped | S::TemplateCaveatSkipped => {
            ConstructDiagnosticCategory::SurfaceAndDisulfide
        }
        S::NonSecSpiLeaderSkipped
        | S::HostCompatibilitySkipped
        | S::NativeLeaderHostUnmodeled
        | S::CleavageCheckSkipped
        | S::TopoDisabledByFlagSkipped
        | S::TopologyCheckSkipped => ConstructDiagnosticCategory::TopologyAndIntent,
        S::DnaOptimizationSkipped => ConstructDiagnosticCategory::InputValidation,
        S::HomomerCoevolutionSkipped | S::MultimerPairingSkipped | S::PdbNoveltySkipped => {
            ConstructDiagnosticCategory::MultimerCoEvolution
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
            if let Some(c) = em.as_conflict() {
                TestDiagnosticItem {
                    kind: TestFindingKind::Conflict,
                    category: c.category,
                    chain_id: c.chain_id,
                    chain_ids: c.chain_ids.clone(),
                    chain_header: header_for(c.chain_id),
                    span: c.spans.first().copied(),
                    spans: c.spans.clone(),
                    code: TestDiagCode::Conflict(c.code),
                    message: c.message.clone(),
                    action_kind: c.action_kind,
                    action_payload: c.action_payload.clone(),
                    posterior_probability: c.posterior_probability,
                    evidence_terms: c.evidence_terms.clone(),
                }
            } else if let Some(o) = em.as_observation() {
                TestDiagnosticItem {
                    kind: TestFindingKind::Observation,
                    category: o.category,
                    chain_id: o.chain_id,
                    chain_ids: o.chain_ids.clone(),
                    chain_header: header_for(o.chain_id),
                    span: o.spans.first().copied(),
                    spans: o.spans.clone(),
                    code: TestDiagCode::Observation(o.code),
                    message: o.message.clone(),
                    action_kind: o.action_kind,
                    action_payload: o.action_payload.clone(),
                    posterior_probability: o.posterior_probability,
                    evidence_terms: o.evidence_terms.clone(),
                }
            } else if let Some(skip) = em.as_skipped() {
                TestDiagnosticItem {
                    kind: TestFindingKind::Skipped,
                    category: category_for_skipped(skip.code),
                    chain_id: skip.chain_id,
                    chain_ids: Vec::new(),
                    chain_header: header_for(skip.chain_id),
                    span: None,
                    spans: Vec::new(),
                    code: TestDiagCode::Skipped(skip.code),
                    message: skip.reason.clone(),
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
    conflicts: &[AuditConflictDto],
    observations: &[AuditObservationDto],
    skipped: &[SkippedCheckDto],
    chains: &[ChainViabilityDto],
) -> Vec<TestDiagnosticItem> {
    let header_for = |cid: Option<u32>| -> Option<String> {
        let id = cid?;
        chains
            .iter()
            .find(|c| c.chain_id == id)
            .map(|c| c.header.clone())
    };
    let mut out = Vec::with_capacity(conflicts.len() + observations.len() + skipped.len());
    for c in conflicts {
        out.push(TestDiagnosticItem {
            kind: TestFindingKind::Conflict,
            category: c.category,
            chain_id: c.chain_id,
            chain_ids: c.chain_ids.clone(),
            chain_header: header_for(c.chain_id),
            span: c.spans.first().copied(),
            spans: c.spans.clone(),
            code: TestDiagCode::Conflict(c.code),
            message: c.message.clone(),
            action_kind: c.action_kind,
            action_payload: c.action_payload.clone(),
            posterior_probability: c.posterior_probability,
            evidence_terms: c.evidence_terms.clone(),
        });
    }
    for o in observations {
        out.push(TestDiagnosticItem {
            kind: TestFindingKind::Observation,
            category: o.category,
            chain_id: o.chain_id,
            chain_ids: o.chain_ids.clone(),
            chain_header: header_for(o.chain_id),
            span: o.spans.first().copied(),
            spans: o.spans.clone(),
            code: TestDiagCode::Observation(o.code),
            message: o.message.clone(),
            action_kind: o.action_kind,
            action_payload: o.action_payload.clone(),
            posterior_probability: o.posterior_probability,
            evidence_terms: o.evidence_terms.clone(),
        });
    }
    for skip in skipped {
        out.push(TestDiagnosticItem {
            kind: TestFindingKind::Skipped,
            category: category_for_skipped(skip.code),
            chain_id: skip.chain_id,
            chain_ids: skip.chain_ids.clone(),
            chain_header: header_for(skip.chain_id),
            span: None,
            spans: Vec::new(),
            code: TestDiagCode::Skipped(skip.code),
            message: skip.reason.clone(),
            action_kind: None,
            action_payload: None,
            posterior_probability: None,
            evidence_terms: Vec::new(),
        });
    }
    out
}

impl ConstructAuditReportDto {
    /// Reconstructs a flat finding view from `(conflicts, observations, skipped)` in unit tests.
    #[must_use]
    pub(crate) fn all_diagnostics(&self) -> Vec<TestDiagnosticItem> {
        reconstruct_slice_diagnostics(
            &self.conflicts,
            &self.observations,
            &self.skipped,
            &self.chains,
        )
    }
}
