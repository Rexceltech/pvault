//! Unit tests for `pvault_audit` (`INV-AUDIT-NO-A3M-1`, `INV-AUDIT-DEVELOPABILITY-2`, `INV-AUDIT-PARITY-3`).

mod cofactor_ssot;
mod coherence_oracle;
mod composite_3d_tests;
mod consumer_diagnostics_unit;
mod dag1_and_surface;
mod domain_cover_and_evolution;
mod domak_novelty_and_batch;
mod dssp_boundary_tests;
mod fixtures;
mod frames_and_reviewed_hints;
mod homomer_phase_a;
mod hygiene_and_canary_gate;
mod motifs_metals_and_rescue;
mod multidomain_and_cropping;
mod multidomain_chimera_3d_tests;
mod ortholog_ranking_and_polish;
mod pass1_engine_ssot;
mod pass2_normalized_wire;
mod pr1_3d_template_authority;
mod pr3_fitness_anchors_and_parent;
mod pr3_retirement_and_cofactors;
mod pr4_domain_biology_rules;
mod pr4_domain_scoped_evolution;
mod pr5_post_deploy_fixes;
mod preflight_and_dto;
mod rm144_expression_host;
mod rm145_mpnn_wave2;
mod surface_and_rescue_tests;
mod tag_frame_ssot;
mod w1b_ingress_bom_3letter_batch;
mod w2b_retirements_and_policy_hygiene;
mod w3_producer_spine_and_n1_merge;
mod wave0_adts;
mod wave1a_hygiene_and_batch;
mod wave1b_pdom_novelty_and_hygiene;
mod wave1b_topology_cofactors_rescue;
mod wave1c_fitness_epistasis_compaction;
mod wave2_pr4_templates_hygiene;
mod wave2_pr5_tm_3d_lipid_belt;
mod wave2_pr6_rm143_dna_io;
mod wave2_pr7_plmdca_and_m1;
mod wave2a_fusion_cargo_bifurcation;
mod wave2a_multidomain_cover;
mod wave2a_nglyc_tm_corrob;
mod wave2b_dual_track_templates;
mod wave2b_holo_consensus_and_biomt;
mod wave3_adts;
mod wave3_pr8_longseq_dp;
mod wave3_pr9_rm128_glassbox;
mod wave3a_epistasis_dms_batch;
mod wave3b_dssp_truncation_indels;
mod wave4a_verdicts_and_depth;
mod wave4b_crop_topology_hygiene;
mod wave4c_norm_and_templates;
mod wave7_lane1a_frames_variants;
mod wave7_lane1b_adts_tables;
mod wave8_clade_purity_p1_9;
mod wave_c1_quaternary_and_compartments;
mod wave_d1_remediation;
mod wave_d2_biophysics;
mod wave_d3_antibodies_chimeras;
mod wave_s3b_pross_cofactor_topology;
mod wetlab_canaries;

use crate::{
    AuditChecksSummaryDto, AuditIssueDto, ChainViabilityDto, ConstructAuditReportDto,
    ConstructDiagnosticItemDto,
};
use pvault_core::biophysics::{ConstructDiagnosticCategory, ConstructDiagnosticSeverity};

fn category_for_code(code: crate::AuditDiagnosticCode) -> ConstructDiagnosticCategory {
    use crate::AuditDiagnosticCode as C;
    match code {
        C::CladeConservationPass
        | C::CladeConservationSkipped
        | C::ConservedCladeDivergenceInfo
        | C::ConservedColumnViolation
        | C::DmsEpistasisNoActivePairs
        | C::DmsSkipped
        | C::DmsWindowUnaligned
        | C::EpistasisFitnessSkipped
        | C::EvolutionaryFitnessDestabilizing
        | C::BatchHeterogeneousFamiliesWarn
        | C::BatchRankingSkipped
        | C::ParentMutationsOutsideScoredDomain
        | C::ProssRescueNoneNeeded
        | C::ProssRescueSkipped
        | C::ProssSerpRescueNoneNeeded
        | C::SerpRescueSkipped
        | C::ShortPeptideHomologySkipped
        | C::UltraconservedViolation => ConstructDiagnosticCategory::EvolutionaryEpistasis,
        C::CofactorBufferStabilityHint
        | C::CofactorCheckSkipped
        | C::CofactorSmallMoleculeLigandNote
        | C::CofactorSubstrateNote
        | C::CofactorSupplementationHint
        | C::FeSClusterO2LabileWarn
        | C::SecretedNGlycosylation
        | C::SecretedNglycPass
        | C::SecretedNglycSkipped => ConstructDiagnosticCategory::ChemicalLiability,
        C::OrphanUnverifiedNovelFold => ConstructDiagnosticCategory::StructuralNovelty,
        C::Cysteine1dCountPass
        | C::CysteineRedoxRisk
        | C::DisulfideInCytosolic
        | C::ExposedFreeCysteine3d
        | C::OddCysteineCountSecreted
        | C::PutativeConservedDisulfideLowres
        | C::Surface3dAndCysPass
        | C::Surface3dSkipped => ConstructDiagnosticCategory::SurfaceAndDisulfide,
        C::BufferSolubilityPh74Pass
        | C::ComplexBufferPhConflict
        | C::ComplexBufferPhNarrowWindow
        | C::ComplexBufferPhPass
        | C::CytosolicExpressionSolubilityLow
        | C::CytosolicExpressionSolubilityModerate
        | C::CytosolicExpressionSolubilityPass
        | C::CytosolicExpressionSolubilitySkipped
        | C::IsoelectricCrashPh74
        | C::LowNetChargePh74 => ConstructDiagnosticCategory::BufferAndIsoelectric,
        C::BlockedProteaseCleavageSite
        | C::CleavableTagDetected
        | C::EndogenousProteaseCleavageSite
        | C::InterDomainLinkerLiability
        | C::InterDomainLinkerPass
        | C::InterDomainLinkerSkipped
        | C::MisorderedTagBeforeSignalPeptide
        | C::MissingInitiatorMet
        | C::NDegronHalfLifeRisk
        | C::NDegronSkipped
        | C::NTermHalfLifePass
        | C::NeoNtermPyroglutamate
        | C::RetainedAffinityTagDetected
        | C::TerminalBoundaryCap
        | C::TerminalBoundaryCapPass
        | C::TerminalBoundaryCapSkipped => ConstructDiagnosticCategory::CleavageAndTermini,
        C::HomomerCoevolutionSkipped
        | C::MultimerCompartmentConflict
        | C::MultimerPairingSkipped
        | C::MultimerSpeciesPairing
        | C::MultimerZeroPairedSpecies
        | C::ParalogousSubunitCompetition
        | C::PdbAlreadySolved
        | C::PdbHomologTemplateAvailable
        | C::PdbNativeHomooligomerInfo
        | C::PdbNovelTargetPass
        | C::PdbNoveltySkipped => ConstructDiagnosticCategory::MultimerCoEvolution,
        C::AlignmentGapsStripped
        | C::AmbiguousResidueDetected
        | C::AmbiguousResidueSequence
        | C::AuditInputTruncatedWarn
        | C::DnaSynthesisHazardUnresolved
        | C::DuplicateChainHeader
        | C::EmptySequence
        | C::FastaColonSeparatorIgnored
        | C::InternalStopCodon
        | C::InvalidSequenceInput
        | C::NonIupacCharactersStripped
        | C::NucleotideLikeSequence
        | C::PyrrolysineUagRecodingRisk
        | C::SelenocysteineUgaStopRisk
        | C::TooShortPeptide => ConstructDiagnosticCategory::InputValidation,
        _ => ConstructDiagnosticCategory::TopologyAndIntent,
    }
}

fn reconstruct_slice_diagnostics(
    issues: &[AuditIssueDto],
    checks: &AuditChecksSummaryDto,
    chains: &[ChainViabilityDto],
) -> Vec<ConstructDiagnosticItemDto> {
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
            crate::AuditIssueSeverity::Error => ConstructDiagnosticSeverity::Error,
            crate::AuditIssueSeverity::Warning => ConstructDiagnosticSeverity::Warning,
            crate::AuditIssueSeverity::Info => ConstructDiagnosticSeverity::Info,
        };
        out.push(ConstructDiagnosticItemDto {
            severity,
            category: issue.category,
            chain_id: issue.chain_id,
            chain_ids: issue.chain_ids.clone(),
            chain_header: header_for(issue.chain_id),
            span: issue.span,
            code: issue.code,
            message: issue.message.clone(),
            remediation: issue.remediation.clone(),
            action_kind: issue.action_kind,
            action_payload: issue.action_payload.clone(),
            posterior_probability: issue.posterior_probability,
            evidence_terms: issue.evidence_terms.clone(),
        });
    }
    for &code in &checks.passed {
        out.push(ConstructDiagnosticItemDto {
            severity: ConstructDiagnosticSeverity::Pass,
            category: category_for_code(code),
            chain_id: None,
            chain_ids: Vec::new(),
            chain_header: None,
            span: None,
            code,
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
            out.push(ConstructDiagnosticItemDto {
                severity: ConstructDiagnosticSeverity::Pass,
                category: category_for_code(code),
                chain_id: Some(entry.chain_id),
                chain_ids: Vec::new(),
                chain_header: header_for(Some(entry.chain_id)),
                span: None,
                code,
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
        out.push(ConstructDiagnosticItemDto {
            severity: ConstructDiagnosticSeverity::Skipped,
            category: category_for_code(skip.code),
            chain_id: skip.chain_id,
            chain_ids: Vec::new(),
            chain_header: header_for(skip.chain_id),
            span: None,
            code: skip.code,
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
    pub(crate) fn all_diagnostics(&self) -> Vec<ConstructDiagnosticItemDto> {
        reconstruct_slice_diagnostics(&self.issues, &self.checks, &self.chains)
    }

    /// Reconstructs a flat post-crop diagnostic view from normalized `post_crop` in unit tests.
    #[must_use]
    pub(crate) fn all_post_crop_diagnostics(&self) -> Vec<ConstructDiagnosticItemDto> {
        self.post_crop.as_ref().map_or_else(Vec::new, |pc| {
            reconstruct_slice_diagnostics(&pc.issues, &pc.checks, &self.chains)
        })
    }
}
