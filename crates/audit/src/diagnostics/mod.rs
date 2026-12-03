//! Construct Audit Diagnostic Prose Formatting & Write-Only Emission Boundary
//! (`pvault_audit::diagnostics`).
//!
//! Translates Stage 0–3 typed ADTs into opaque [`CheckEmission`] records (`Issue` / `Pass` /
//! `Skipped`) inside write-only [`DiagnosticSink`]s backed by three compile-time disjoint 1-byte
//! code registries: [`AuditIssueCode`], [`AuditPassCode`], and [`AuditSkippedCode`]
//! (`INV-AUDIT-STAGE-SSOT-4`, `INV-AUDIT-WRITEONLY-SINK-1`).

mod codes;
pub(crate) mod complex_buffer;
pub(crate) mod dna;
pub(crate) mod input_and_suite;
pub(crate) mod multimer;
mod one_d_and_topology;
mod sink;
pub(crate) mod surface_and_evolution;

pub use codes::{AuditIssueCode, AuditPassCode, AuditSkippedCode};
#[cfg(test)]
pub(crate) use one_d_and_topology::{
    HostBiologySpContext, append_chain_boundary_cap_diagnostic, append_secreted_nglyc_diagnostics,
    append_signal_peptide_diagnostics,
};
pub(crate) use one_d_and_topology::{
    PreservedLeadingSp, append_chain_pyrrolysine_diagnostic, is_cytosolic_n_degron_skipped,
    resolve_active_idr_window,
};
pub(crate) use sink::{CheckEmission, DiagnosticSink, partition_check_emissions};
pub(crate) use surface_and_evolution::emit_complex_opt_out_skipped_diagnostics;

use super::chain_eval::{
    ChainBiologyClass, CladeEvalOutcome, ClassifiedNglycSite, ComplexStoichiometryKind,
    CropDecision, DomainCompleteness, EvaluatedChainKind, FitnessEvalOutcome, LinkerEvalOutcome,
    OrganelleTargetingAudit, PreparedChainState, RescueTrackOutcome, Structural3dRegime,
    StructuredLiabilityMotif, SurfaceCysEval, TractHazards,
};
use super::dto::{
    AuditIssueDto, AuditIssueSeverity, AuditPolicyContext, ChainResolvedCodesDto,
    ChainViabilityDto, DiagnosticActionKind,
};
use super::rescue::{ProssRescueAbstention, SerpRescueAbstention};
use super::terminal_arch::TerminalArchitecture;
use one_d_and_topology::{
    append_chain_buffer_and_chemical_diagnostics, append_chain_cleavage_tag_diagnostics,
    append_chain_disorder_and_gravy_diagnostics, append_chain_linker_diagnostics,
    append_chain_nterm_and_cap_diagnostics, append_chain_organelle_targeting_diagnostic,
    append_chain_selenocysteine_diagnostic, append_chain_signal_and_tm_diagnostics,
};
use pvault_core::biophysics::{
    CalibratedDiagnosticEvidence, ConstructCompartmentIntent, MembraneNTermTopology,
};
use pvault_core::types::{Construct, ConstructPos1, ConstructSpan1, FrameMaskRef};
use sink::CheckEmissionInner;
use surface_and_evolution::{
    append_chain_evolutionary_diagnostics, append_chain_surface_and_cys_diagnostics,
};

/// Closed 1-byte bitmask of uniform report-level opt-out `Skipped` diagnostics collapsed from
/// per-chain slices into one complex-scoped emission on multi-chain reports (`INV-W1C-7`,
/// `INV-AUDIT-WRITEONLY-SINK-1`).
///
/// Computed once up front from `(prepared, non_dup_count, policy)` and passed identically into
/// BOTH [`SliceKind::FullConstruct`] and [`SliceKind::CroppedCore`] so `dedup_post_crop_against_raw`
/// never leaks per-chain skips into `post_crop.checks.skipped` and zero `diagnostics.retain(...)`
/// mutation is required.
#[repr(transparent)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct ComplexOptOutCollapseMask(u8);

const _: () = assert!(core::mem::size_of::<ComplexOptOutCollapseMask>() == 1);

impl ComplexOptOutCollapseMask {
    const PROSS_RESCUE: u8 = 0x01;
    const SECRETED_NGLYC: u8 = 0x02;
    const CYTOSOLIC_PROTEIN_SOL: u8 = 0x04;
    const N_DEGRON: u8 = 0x08;
    const DEFER_ORGANELLE_SKIP: u8 = 0x10;

    pub(crate) const NONE: Self = Self(0);

    /// Resolves which report-level opt-out skips collapse to complex scope.
    ///
    /// Requires `>= 2` non-duplicate chains AND zero `ShortCircuited` chains (`ShortPeptide1d`
    /// chains do emit all four opt-out skips, so they participate symmetrically; uniform
    /// `ORGANELLE_TARGETING_CHECK_SKIPPED` roll-up is evaluated lazily across unique summaries in
    /// `emit_deferred_organelle_skipped_diagnostics`).
    #[inline]
    #[must_use]
    pub(crate) fn from_prepared_and_policy(
        prepared: &[PreparedChainState],
        non_dup_count: usize,
        policy: AuditPolicyContext,
    ) -> Self {
        if non_dup_count < 2 || prepared.iter().any(PreparedChainState::is_short_circuit) {
            return Self::NONE;
        }
        let mut bits = Self::DEFER_ORGANELLE_SKIP;
        if !policy.include_rescue {
            bits |= Self::PROSS_RESCUE;
        }
        if policy.intent == ConstructCompartmentIntent::Cytosolic
            || !policy.effective_host.has_eukaryotic_er_ost()
        {
            bits |= Self::SECRETED_NGLYC;
        }
        if !policy.runs_ecoli_protein_sol() {
            bits |= Self::CYTOSOLIC_PROTEIN_SOL;
        }
        if policy.intent == ConstructCompartmentIntent::Secreted {
            bits |= Self::N_DEGRON;
        }
        Self(bits)
    }

    #[inline]
    #[must_use]
    pub(crate) const fn collapses_pross_rescue(self) -> bool {
        (self.0 & Self::PROSS_RESCUE) != 0
    }

    #[inline]
    #[must_use]
    pub(crate) const fn collapses_secreted_nglyc(self) -> bool {
        (self.0 & Self::SECRETED_NGLYC) != 0
    }

    #[inline]
    #[must_use]
    pub(crate) const fn collapses_cytosolic_protein_sol(self) -> bool {
        (self.0 & Self::CYTOSOLIC_PROTEIN_SOL) != 0
    }

    #[inline]
    #[must_use]
    pub(crate) const fn collapses_n_degron(self) -> bool {
        (self.0 & Self::N_DEGRON) != 0
    }

    #[inline]
    #[must_use]
    pub(crate) const fn defers_organelle_skip(self) -> bool {
        (self.0 & Self::DEFER_ORGANELLE_SKIP) != 0
    }
}

/// Closed Stage-3 posterior SP-cleaved N-terminal cysteine calibration adjustment passed into
/// `diagnostics::surface_and_evolution` (`INV-S2A-3`, `INV-AUDIT-WRITEONLY-SINK-1`), retiring
/// post-hoc `apply_sp_cys_calibration_to_slice` mutation.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) enum SpCleavedCysAdjustment {
    #[default]
    None,
    /// Odd count of unmodeled N-terminal Cys have `P_cleaved >= 0.50`: suppress
    /// `ODD_CYSTEINE_COUNT_SECRETED` so the slice emits `Surface3dAndCysPass` / `Surface3dSkipped`
    /// or `Cysteine1dCountPass` cleanly in one pass.
    ExcludeOddSpCleaved,
    /// `high_sp_cys == 0 && ambig_sp_cys % 2 == 1`: soften `ODD_CYSTEINE_COUNT_SECRETED` to
    /// `Info`, append the SignalP-HMM uncertainty band note, and attach optional calibrated
    /// evidence (`Some` only when `is_probabilistic_sp`).
    SoftenedAmbiguousSpBand {
        evidence: Option<CalibratedDiagnosticEvidence>,
    },
    /// Keep severity unchanged and attach calibrated SP-retained Cys evidence (`is_probabilistic_sp`).
    AttachEvidence(CalibratedDiagnosticEvidence),
}

/// Closed slice identity replacing raw `(is_cropped_slice: bool, raw_has_native_leading_sp: bool)`
/// pairs across `diagnostics_view`, `diagnostics`, and `TerminalArchitecture` (`INV-W4-1`,
/// `INV-SEAM-4`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub(crate) enum SliceKind {
    /// Full-length expressed/mature construct slice (`MatureRaw`).
    #[default]
    FullConstruct,
    /// Post-crop soluble/membrane core slice (`CroppedCore`) in full-length 1-based coordinates.
    CroppedCore {
        crop_span: ConstructSpan1,
        raw_has_native_leading_sp: bool,
    },
}

impl SliceKind {
    #[inline]
    #[must_use]
    pub(crate) const fn is_cropped(self) -> bool {
        matches!(self, Self::CroppedCore { .. })
    }

    #[inline]
    #[must_use]
    pub(crate) const fn crop_span(self) -> Option<ConstructSpan1> {
        match self {
            Self::FullConstruct => None,
            Self::CroppedCore { crop_span, .. } => Some(crop_span),
        }
    }

    #[inline]
    #[must_use]
    pub(crate) const fn suppresses_missing_sp(self) -> bool {
        matches!(
            self,
            Self::CroppedCore {
                raw_has_native_leading_sp: true,
                ..
            }
        )
    }
}

/// Closed 1-byte outcome ADT separating 3D `SAP-8Å` abstention from folded globular soluble
/// pass vs. extreme-patch warning (`INV-AUDIT-GRAVY-UNMODELED-LONG-6`,
/// `INV-AUDIT-ORTHOLOG-RESCUE-GATE-7`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum HydrophobicSurface3dOutcome {
    /// Non-globular/membrane/severed/unmodeled fold or non-finite `max_sap_8a`: abstain.
    Abstained = 0,
    /// Applicable folded globular soluble 3D surface with finite `max_sap_8a < 1.65`.
    Pass = 1,
    /// Applicable folded globular soluble 3D surface with finite `max_sap_8a >= 1.65`.
    Warning = 2,
}

const _: () = assert!(core::mem::size_of::<HydrophobicSurface3dOutcome>() == 1);
const _: () = assert!(core::mem::size_of::<Option<HydrophobicSurface3dOutcome>>() == 1);

/// Cohesive stack-`Copy` 1D biophysical & complex-buffer context passed from `chain_eval` into
/// `diagnostics::one_d_and_topology` (`INV-W4B-CROP-INTENT-1`, `INV-W4B-HOMOMER-BUFFER-4`,
/// `INV-W4B-SEG-GATE-5`, `INV-AUDIT-STAGE-SSOT-2`).
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub(crate) struct OneDDiagnosticsContext {
    /// Post-SP mature sequence GRAVY evaluated strictly for `Secreted` intent so cleaved
    /// hydrophobic signal peptides never trigger false `POSITIVE_GRAVY_HYDROPHOBIC`.
    pub(crate) mature_post_sp_gravy: Option<f32>,
    /// Post-SP mature sequence length (aa) evaluated on the exact same slice as
    /// `mature_post_sp_gravy` under `Secreted` intent (`INV-AUDIT-GRAVY-UNMODELED-LONG-6`).
    pub(crate) mature_post_sp_len: Option<u16>,
    /// Closed applicability-domain outcome from Hebditch et al. (2017) `Protein-Sol` +
    /// Wootton–Federhen (1993) SEG entropy gate (`INV-W4B-SEG-GATE-5`).
    pub(crate) protein_sol_outcome: Option<pvault_core::biophysics::ProteinSolEvalOutcome>,
    /// Stage-1 homopolymer / aggregation tract hazards (`poly-Gln` and `[FWY]` runs).
    pub(crate) tract_hazards: TractHazards,
}

/// Closed 1-byte classifier of optional suite extensions attached to an audit request
/// (`INV-AUDIT-STAGE-SSOT-1`), replacing `AuditSuiteRequestFlags` booleans.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum AuditSuiteRequest {
    #[default]
    StandardOnly = 0,
    BatchOnly = 1,
    DmsOnly = 2,
    BatchAndDms = 3,
}

const _: () = assert!(core::mem::size_of::<AuditSuiteRequest>() == 1);

impl AuditSuiteRequest {
    #[inline]
    #[must_use]
    pub(crate) const fn from_flags(has_batch: bool, has_dms: bool) -> Self {
        match (has_batch, has_dms) {
            (false, false) => Self::StandardOnly,
            (true, false) => Self::BatchOnly,
            (false, true) => Self::DmsOnly,
            (true, true) => Self::BatchAndDms,
        }
    }

    #[inline]
    #[must_use]
    pub(crate) const fn has_batch(self) -> bool {
        matches!(self, Self::BatchOnly | Self::BatchAndDms)
    }

    #[inline]
    #[must_use]
    pub(crate) const fn has_dms(self) -> bool {
        matches!(self, Self::DmsOnly | Self::BatchAndDms)
    }
}

/// Single cohesive read-only consumer view borrowing slice-scoped metrics and frozen Stage 1/2/3
/// outcomes directly for [`emit_slice_diagnostics`] (`INV-W4-1`, `INV-AUDIT-STAGE-SSOT-4`).
pub(crate) struct AuditedSlice<'a> {
    pub(crate) chain: &'a ChainViabilityDto,
    pub(crate) slice_kind: SliceKind,
    pub(crate) vault_name: Option<&'a str>,
    pub(crate) chain_kind: EvaluatedChainKind,
    pub(crate) policy: AuditPolicyContext,
    pub(crate) stoichiometry: ComplexStoichiometryKind,
    pub(crate) opt_out_collapse_mask: ComplexOptOutCollapseMask,
    pub(crate) sp_cys_adjustment: &'a SpCleavedCysAdjustment,
    pub(crate) suite: AuditSuiteRequest,
    pub(crate) has_explicit_parent: bool,
    pub(crate) biology: ChainBiologyClass,
    pub(crate) preserved_leading_sp: Option<PreservedLeadingSp>,
    pub(crate) one_d_ctx: OneDDiagnosticsContext,
    pub(crate) post_sp_cys_count: u16,
    pub(crate) raw_membrane_n_term_topology: MembraneNTermTopology,
    pub(crate) liability_motifs: &'a [StructuredLiabilityMotif],
    pub(crate) nglyc_sites: &'a [ClassifiedNglycSite],
    pub(crate) selenocysteine_positions: &'a [ConstructPos1],
    pub(crate) pyrrolysine_positions: &'a [ConstructPos1],
    pub(crate) quaternary_interface_mask: FrameMaskRef<'a, Construct>,
    pub(crate) bayesian_evidence: crate::chain_eval::ChainBayesianEvidence,
    pub(crate) organelle_audit: &'a OrganelleTargetingAudit,
    pub(crate) clade_outcome: &'a CladeEvalOutcome,
    pub(crate) fitness_outcome: &'a FitnessEvalOutcome,
    pub(crate) pross_outcome:
        &'a RescueTrackOutcome<pvault_3d::ProssRescueMutationDto, ProssRescueAbstention>,
    pub(crate) serp_outcome: &'a RescueTrackOutcome<pvault_3d::SerpPatchDto, SerpRescueAbstention>,
    pub(crate) surface_cys_eval: &'a SurfaceCysEval,
    pub(crate) structural_regime: Structural3dRegime,
    pub(crate) domain_completeness: DomainCompleteness,
    pub(crate) linker_eval: &'a LinkerEvalOutcome,
    pub(crate) crop_decision: &'a CropDecision,
}

/// Single pure write-only diagnostic emitter consuming an [`AuditedSlice`] for either
/// [`SliceKind::FullConstruct`] or [`SliceKind::CroppedCore`] (`INV-W4-1`, `INV-W4-2`,
/// `INV-AUDIT-WRITEONLY-SINK-1`).
pub(crate) fn emit_slice_diagnostics(slice: &AuditedSlice<'_>) -> DiagnosticSink {
    let term_arch = TerminalArchitecture::from_chain(
        slice.chain,
        slice.policy,
        slice.biology.topology,
        slice.biology.signal_peptide,
        slice.slice_kind,
    );
    let mut sink = DiagnosticSink::new();
    append_chain_selenocysteine_diagnostic(slice.chain, slice.selenocysteine_positions, &mut sink);
    append_chain_pyrrolysine_diagnostic(slice.chain, slice.pyrrolysine_positions, &mut sink);
    append_chain_cleavage_tag_diagnostics(
        slice.chain,
        &term_arch,
        slice.liability_motifs,
        &mut sink,
    );
    append_chain_nterm_and_cap_diagnostics(slice, &term_arch, &mut sink);
    append_chain_linker_diagnostics(slice.chain, slice.linker_eval, &mut sink);
    append_chain_signal_and_tm_diagnostics(slice, &term_arch, &mut sink);
    append_chain_organelle_targeting_diagnostic(
        slice.chain,
        slice.organelle_audit,
        slice.opt_out_collapse_mask,
        &mut sink,
    );
    append_chain_disorder_and_gravy_diagnostics(slice, &mut sink);
    append_chain_buffer_and_chemical_diagnostics(slice, &mut sink);
    append_chain_surface_and_cys_diagnostics(slice, &mut sink);
    append_chain_evolutionary_diagnostics(slice, &mut sink);
    sink
}

/// Typed two-slice diagnostic result for a single construct chain (`INV-W1C-2`,
/// `INV-AUDIT-WRITEONLY-SINK-1`).
///
/// Carries `raw` (`MatureRaw`) alongside the **pre-deduplicated** `full_post_crop` (`CroppedCore`)
/// sink and explicit `has_post_crop` derived directly from `CropDecision::Recommended`.
#[derive(Clone, Debug, Default)]
pub(crate) struct ChainTwoSliceDiagnostics {
    pub(crate) raw: DiagnosticSink,
    pub(crate) full_post_crop: DiagnosticSink,
    pub(crate) has_post_crop: bool,
}

#[cfg(test)]
pub(super) fn test_stub_chain(chain_id: u32, header: &str, seq_len: usize) -> ChainViabilityDto {
    ChainViabilityDto {
        chain_id,
        identical_to_chain_id: None,
        header: header.to_owned(),
        seq_len,
        matched_accession: None,
        matched_seq_id: None,
        cluster_id: None,
        family_name: None,
        neff: None,
        homolog_count: 0,
        has_signal_peptide: false,
        signal_peptide_cleavage_pos: None,
        tm_helices: 0,
        coiled_coils: 0,
        longest_idr: 0,
        max_hydro_19: None,
        gravy: None,
        cys_count: 0,
        aliphatic_index: None,
        net_charge_ph74: None,
        protein_sol_score: None,
        primary_template: None,
        status: pvault_core::biophysics::ConstructPreFlightStatus::Unverified,
        liability_motifs: Vec::new(),
        compartment_hints: Vec::new(),
        cofactors: Vec::new(),
        cleavage_profile: None,
        exact_mass: None,
        buffer_audit: None,
        cropped_buffer_audit: None,
        boundary_cap_audit: None,
        soluble_core_crop: None,
        domains: Vec::new(),
        template_mutations: Vec::new(),
        putative_nglyc_positions: Vec::new(),
        inter_domain_linkers: Vec::new(),
        recommended_variants: Vec::new(),
        violations: Vec::new(),
        construct_fitness: None,
        surface_audit: None,
        construct_rescue: None,
        epistasis_gating_mode: None,
        epistasis: None,
    }
}

/// Cohesive output of [`dedup_post_crop_against_raw`] separating delta-only post-crop emissions
/// from the sorted, deduplicated list of raw [`AuditIssueCode`] values completely resolved on
/// the cropped slice (`INV-PR3-RW19-POST-CROP-DELTA-10`).
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct PostCropDedupResult {
    pub(crate) emissions: Vec<CheckEmission>,
    pub(crate) resolved_codes: Vec<AuditIssueCode>,
}

#[inline]
pub(crate) const fn canonical_f32_bits(v: f32) -> u32 {
    if v.is_nan() {
        u32::MAX
    } else if v == 0.0 {
        0.0_f32.to_bits()
    } else {
        v.to_bits()
    }
}

type EvidenceTermKey<'a> = Option<(&'a str, u32, &'a str)>;

type IssueSemanticKey<'a> = (
    AuditIssueSeverity,
    u8,
    Option<ConstructSpan1>,
    &'a str,
    Option<&'a str>,
    Option<&'static str>,
    Option<&'a str>,
    Option<u32>,
    [EvidenceTermKey<'a>; pvault_core::biophysics::MAX_DIAGNOSTIC_EVIDENCE_TERMS],
);

#[inline]
fn issue_semantic_key(d: &AuditIssueDto) -> IssueSemanticKey<'_> {
    let mut terms_key: [EvidenceTermKey<'_>;
        pvault_core::biophysics::MAX_DIAGNOSTIC_EVIDENCE_TERMS] = [None; 4];
    for (slot, term) in terms_key.iter_mut().zip(d.evidence_terms.iter()) {
        *slot = Some((
            term.source.as_str(),
            canonical_f32_bits(term.delta_log_odds),
            term.detail.as_str(),
        ));
    }
    (
        d.severity,
        d.category as u8,
        d.span,
        d.message.as_str(),
        d.remediation.as_deref(),
        d.action_kind.map(DiagnosticActionKind::as_str),
        d.action_payload.as_deref(),
        d.posterior_probability.map(canonical_f32_bits),
        terms_key,
    )
}

fn issue_multisets_equal(raw_rows: &[&AuditIssueDto], post_rows: &[&AuditIssueDto]) -> bool {
    if raw_rows.len() != post_rows.len() {
        return false;
    }
    if raw_rows.len() == 1 {
        return issue_semantic_key(raw_rows[0]) == issue_semantic_key(post_rows[0]);
    }
    let mut raw_keys: Vec<IssueSemanticKey<'_>> =
        raw_rows.iter().map(|d| issue_semantic_key(d)).collect();
    let mut post_keys: Vec<IssueSemanticKey<'_>> =
        post_rows.iter().map(|d| issue_semantic_key(d)).collect();
    raw_keys.sort_unstable();
    post_keys.sort_unstable();
    raw_keys == post_keys
}

/// Selects one canonical resolution anchor from `full_post_crop` (preferring `Pass` -> `Skipped`,
/// and if falling back to an `Issue` of code `C`, returning ALL active rows for `C` to uphold
/// whole-code completeness under `INV-PR3-RW19-POST-CROP-DELTA-10`).
fn select_canonical_post_crop_anchor_rows(full_post_crop: &[CheckEmission]) -> Vec<CheckEmission> {
    if let Some(pass_row) = full_post_crop
        .iter()
        .find(|d| matches!(d.0, CheckEmissionInner::Pass(_)))
    {
        return vec![pass_row.clone()];
    }
    if let Some(skip_row) = full_post_crop
        .iter()
        .find(|d| matches!(d.0, CheckEmissionInner::Skipped(_)))
    {
        return vec![skip_row.clone()];
    }
    let Some(first_code) = full_post_crop
        .iter()
        .find_map(|d| d.as_issue().map(|i| i.code))
    else {
        return Vec::new();
    };
    full_post_crop
        .iter()
        .filter(|d| d.as_issue().is_some_and(|i| i.code == first_code))
        .cloned()
        .collect()
}

/// Deduplicates `full_post_crop` against `raw` into a lossless delta (`INV-W1C-2`,
/// `INV-PR3-RW19-POST-CROP-DELTA-10`, `INV-AUDIT-STAGE-SSOT-4`).
pub(crate) fn dedup_post_crop_against_raw(
    raw: &[CheckEmission],
    full_post_crop: Vec<CheckEmission>,
) -> PostCropDedupResult {
    let raw_has_error_or_warning = raw.iter().any(|d| {
        d.as_issue().is_some_and(|i| {
            matches!(
                i.severity,
                AuditIssueSeverity::Error | AuditIssueSeverity::Warning
            )
        })
    });
    let anchor_rows = if raw_has_error_or_warning {
        select_canonical_post_crop_anchor_rows(&full_post_crop)
    } else {
        Vec::new()
    };

    let mut all_issue_codes: Vec<AuditIssueCode> = raw
        .iter()
        .chain(full_post_crop.iter())
        .filter_map(|d| d.as_issue().map(|i| i.code))
        .collect();
    all_issue_codes.sort_unstable();
    all_issue_codes.dedup();

    let mut unchanged_issue_codes: Vec<AuditIssueCode> = Vec::new();
    let mut resolved_codes: Vec<AuditIssueCode> = Vec::new();
    for code in all_issue_codes {
        let raw_rows: Vec<&AuditIssueDto> = raw
            .iter()
            .filter_map(|d| d.as_issue().filter(|i| i.code == code))
            .collect();
        let post_rows: Vec<&AuditIssueDto> = full_post_crop
            .iter()
            .filter_map(|d| d.as_issue().filter(|i| i.code == code))
            .collect();
        if !raw_rows.is_empty()
            && post_rows.is_empty()
            && code.post_crop_scope() == codes::PostCropEvalScope::ReEvaluatedOnCrop
        {
            resolved_codes.push(code);
        } else if !raw_rows.is_empty() && issue_multisets_equal(&raw_rows, &post_rows) {
            unchanged_issue_codes.push(code);
        }
    }

    let mut deduped: Vec<CheckEmission> = full_post_crop
        .into_iter()
        .filter(|c| match &c.0 {
            CheckEmissionInner::Issue(issue) => {
                unchanged_issue_codes.binary_search(&issue.code).is_err()
            }
            CheckEmissionInner::Pass(pass) => {
                pass.code.is_presence_only_pass()
                    || !raw.iter().any(
                        |r| matches!(r.0, CheckEmissionInner::Pass(rp) if rp.code == pass.code),
                    )
            }
            CheckEmissionInner::Skipped(skip) => !raw
                .iter()
                .any(|r| matches!(&r.0, CheckEmissionInner::Skipped(rs) if rs.code == skip.code)),
        })
        .collect();
    if deduped.is_empty() && !anchor_rows.is_empty() {
        deduped.extend(anchor_rows);
    }
    PostCropDedupResult {
        emissions: deduped,
        resolved_codes,
    }
}

/// Partitions finalized pre-dedup post-crop diagnostics by `chain_id` and executes
/// [`dedup_post_crop_against_raw`] per chain strictly AFTER deferred multimer buffer + complex
/// co-lysis pH directives have been emitted into both sinks, and strictly BEFORE non-buffer
/// complex/novelty-phase emissions are appended to `raw_sink` (`INV-PR3-RW9-INLINE-COLYSIS-PH-6`,
/// `INV-PR3-RW19-POST-CROP-DELTA-10`, `INV-AUDIT-WRITEONLY-SINK-1`).
pub(crate) fn dedup_all_reconciled_post_crop_diagnostics(
    reconciled_raw: &DiagnosticSink,
    pre_dedup_post_crop: DiagnosticSink,
) -> (Vec<CheckEmission>, Vec<ChainResolvedCodesDto>) {
    let post_emissions = pre_dedup_post_crop.into_emissions();
    if post_emissions.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let raw_slice = reconciled_raw.as_slice();
    let mut complex_rows = Vec::new();
    let mut per_chain: std::collections::BTreeMap<u32, Vec<CheckEmission>> =
        std::collections::BTreeMap::new();
    for diag in post_emissions {
        if let Some(cid) = diag.chain_id() {
            per_chain.entry(cid).or_default().push(diag);
        } else {
            complex_rows.push(diag);
        }
    }
    let mut out_diags = Vec::new();
    let mut resolved_codes = Vec::new();
    for (cid, full_pc) in per_chain {
        let raw_for_chain: Vec<CheckEmission> = raw_slice
            .iter()
            .filter(|d| d.chain_id() == Some(cid))
            .cloned()
            .collect();
        let res = dedup_post_crop_against_raw(&raw_for_chain, full_pc);
        out_diags.extend(res.emissions);
        if !res.resolved_codes.is_empty() {
            resolved_codes.push(ChainResolvedCodesDto {
                chain_id: Some(cid),
                codes: res.resolved_codes,
            });
        }
    }
    let raw_complex: Vec<CheckEmission> = raw_slice
        .iter()
        .filter(|d| d.chain_id().is_none())
        .cloned()
        .collect();
    if !complex_rows.is_empty() || !raw_complex.is_empty() {
        let complex_res = dedup_post_crop_against_raw(&raw_complex, complex_rows);
        out_diags.extend(complex_res.emissions);
        if !complex_res.resolved_codes.is_empty() {
            resolved_codes.push(ChainResolvedCodesDto {
                chain_id: None,
                codes: complex_res.resolved_codes,
            });
        }
    }
    (out_diags, resolved_codes)
}

#[cfg(test)]
mod tier1_post_crop_scope_tests {
    use super::codes::PostCropEvalScope;
    use super::*;
    use crate::dto::{AuditIssueDto, AuditIssueSeverity};
    use pvault_core::biophysics::ConstructDiagnosticCategory;

    #[test]
    fn tier1_post_crop_scope_blocks_raw_only_cofactor_hint_from_resolved_codes() {
        assert_eq!(
            AuditIssueCode::CofactorSupplementationHint.post_crop_scope(),
            PostCropEvalScope::RawOnlyInvariant
        );
        assert_eq!(
            AuditIssueCode::HydrophobicSurfacePatch3d.post_crop_scope(),
            PostCropEvalScope::ReEvaluatedOnCrop
        );
        assert_eq!(
            AuditIssueCode::SignalPeptideInCytosolic.post_crop_scope(),
            PostCropEvalScope::ReEvaluatedOnCrop
        );
        let mut raw_sink = DiagnosticSink::new();
        raw_sink.emit_issue(AuditIssueDto::for_chain(
            1,
            AuditIssueSeverity::Info,
            ConstructDiagnosticCategory::ChemicalLiability,
            None,
            AuditIssueCode::CofactorSupplementationHint,
            "verified 3D prosthetic cofactor".to_owned(),
        ));
        raw_sink.emit_issue(AuditIssueDto::for_chain(
            1,
            AuditIssueSeverity::Warning,
            ConstructDiagnosticCategory::TopologyAndIntent,
            None,
            AuditIssueCode::SignalPeptideInCytosolic,
            "native SP".to_owned(),
        ));
        let mut post_sink = DiagnosticSink::new();
        post_sink.emit_pass_chain(1, AuditPassCode::Surface3dAndCysPass);
        let delta = dedup_post_crop_against_raw(raw_sink.as_slice(), post_sink.into_emissions());
        assert!(
            delta
                .resolved_codes
                .contains(&AuditIssueCode::SignalPeptideInCytosolic)
        );
        assert!(
            !delta
                .resolved_codes
                .contains(&AuditIssueCode::CofactorSupplementationHint),
            "RawOnlyInvariant code must NEVER leak into post_crop.resolved_codes: {:?}",
            delta.resolved_codes
        );
    }

    #[test]
    fn chainsaw_item17_complex_buffer_ph_conflict_records_resolved_none_chain_id() {
        let mut raw_cx = DiagnosticSink::new();
        raw_cx.emit_issue(AuditIssueDto::for_complex(
            AuditIssueSeverity::Warning,
            ConstructDiagnosticCategory::BufferAndIsoelectric,
            AuditIssueCode::ComplexBufferPhConflict,
            "Complex buffer conflict".to_owned(),
        ));
        let mut post_cx = DiagnosticSink::new();
        post_cx.emit_pass_chain(1, AuditPassCode::Surface3dAndCysPass);
        let (_pc_em, resolved_cx) = dedup_all_reconciled_post_crop_diagnostics(&raw_cx, post_cx);
        assert_eq!(resolved_cx.len(), 1);
        assert_eq!(resolved_cx[0].chain_id, None);
        assert_eq!(
            resolved_cx[0].codes,
            vec![AuditIssueCode::ComplexBufferPhConflict]
        );
    }
}
