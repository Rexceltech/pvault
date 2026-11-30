//! Write-Only Stage-4 Diagnostic Sink & Opaque `CheckEmission` Boundary
//! (`pvault_audit::diagnostics::sink`, `INV-AUDIT-WRITEONLY-SINK-1`, `INV-AUDIT-STAGE-SSOT-4`).
//!
//! Enforces at compile time that Stages 0–3 can never construct, index-mutate, `.retain()`, or
//! substring-rewrite wire diagnostics: [`CheckEmission`]'s inner enum is `pub(in crate::diagnostics)`
//! and every `emit*` method on [`DiagnosticSink`] is `pub(in crate::diagnostics)`.

use super::codes::{AuditPassCode, AuditSkippedCode};
use crate::dto::{
    AuditChecksSummaryDto, AuditIssueDto, AuditIssueSeverity, ChainPassedChecksDto,
    DiagnosticActionKind, SkippedCheckDto,
};
use crate::fasta_input::sort_issues_slice;
use pvault_core::biophysics::ConstructPreFlightStatus;
use std::collections::BTreeMap;

/// Zero-allocation 8-byte internal Stage-4 passing check emission (`INV-AUDIT-STAGE-SSOT-4`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct ChainPassEmission {
    pub(crate) chain_id: Option<u32>,
    pub(crate) code: AuditPassCode,
}

const _: () = assert!(core::mem::size_of::<ChainPassEmission>() <= 12);

/// Private inner variant enum ensuring zero production construction outside `crate::diagnostics`
/// (`INV-AUDIT-WRITEONLY-SINK-1`).
#[derive(Clone, Debug, PartialEq)]
pub(in crate::diagnostics) enum CheckEmissionInner {
    Issue(AuditIssueDto),
    Pass(ChainPassEmission),
    Skipped(SkippedCheckDto),
}

/// Opaque internal Stage-4 diagnostic emission record (`INV-AUDIT-WRITEONLY-SINK-1`).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct CheckEmission(pub(in crate::diagnostics) CheckEmissionInner);

impl CheckEmission {
    #[inline]
    #[must_use]
    pub(in crate::diagnostics) const fn issue(issue: AuditIssueDto) -> Self {
        Self(CheckEmissionInner::Issue(issue))
    }

    #[inline]
    #[must_use]
    pub(in crate::diagnostics) const fn pass_chain(chain_id: u32, code: AuditPassCode) -> Self {
        Self(CheckEmissionInner::Pass(ChainPassEmission {
            chain_id: Some(chain_id),
            code,
        }))
    }

    #[inline]
    #[must_use]
    pub(in crate::diagnostics) const fn pass_complex(code: AuditPassCode) -> Self {
        Self(CheckEmissionInner::Pass(ChainPassEmission {
            chain_id: None,
            code,
        }))
    }

    #[inline]
    #[must_use]
    pub(in crate::diagnostics) fn skipped_chain(
        chain_id: u32,
        code: AuditSkippedCode,
        reason: impl Into<String>,
    ) -> Self {
        Self(CheckEmissionInner::Skipped(SkippedCheckDto::for_chain(
            chain_id, code, reason,
        )))
    }

    #[inline]
    #[must_use]
    pub(in crate::diagnostics) fn skipped_complex(
        code: AuditSkippedCode,
        reason: impl Into<String>,
    ) -> Self {
        Self(CheckEmissionInner::Skipped(SkippedCheckDto::for_complex(
            code, reason,
        )))
    }

    #[cfg(test)]
    #[inline]
    #[must_use]
    pub(crate) const fn test_pass_chain(chain_id: u32, code: AuditPassCode) -> Self {
        Self::pass_chain(chain_id, code)
    }

    #[cfg(test)]
    #[inline]
    #[must_use]
    pub(crate) fn test_skipped_chain(
        chain_id: u32,
        code: AuditSkippedCode,
        reason: impl Into<String>,
    ) -> Self {
        Self::skipped_chain(chain_id, code, reason)
    }

    #[inline]
    #[must_use]
    pub(crate) const fn chain_id(&self) -> Option<u32> {
        match &self.0 {
            CheckEmissionInner::Issue(issue) => issue.chain_id,
            CheckEmissionInner::Pass(pass) => pass.chain_id,
            CheckEmissionInner::Skipped(skip) => skip.chain_id,
        }
    }

    #[inline]
    #[must_use]
    pub(crate) const fn as_issue(&self) -> Option<&AuditIssueDto> {
        match &self.0 {
            CheckEmissionInner::Issue(issue) => Some(issue),
            CheckEmissionInner::Pass(_) | CheckEmissionInner::Skipped(_) => None,
        }
    }

    #[cfg(test)]
    #[inline]
    #[must_use]
    pub(crate) const fn from_issue(issue: AuditIssueDto) -> Self {
        Self(CheckEmissionInner::Issue(issue))
    }

    #[cfg(test)]
    #[inline]
    #[must_use]
    pub(crate) const fn test_pass_complex(code: AuditPassCode) -> Self {
        Self::pass_complex(code)
    }

    #[cfg(test)]
    #[inline]
    #[must_use]
    pub(crate) fn test_skipped_complex(code: AuditSkippedCode, reason: impl Into<String>) -> Self {
        Self::skipped_complex(code, reason)
    }

    #[cfg(test)]
    #[inline]
    #[must_use]
    pub(crate) const fn as_pass(&self) -> Option<ChainPassEmission> {
        match &self.0 {
            CheckEmissionInner::Pass(pass) => Some(*pass),
            CheckEmissionInner::Issue(_) | CheckEmissionInner::Skipped(_) => None,
        }
    }

    #[cfg(test)]
    #[inline]
    #[must_use]
    pub(crate) const fn as_skipped(&self) -> Option<&SkippedCheckDto> {
        match &self.0 {
            CheckEmissionInner::Skipped(skip) => Some(skip),
            CheckEmissionInner::Issue(_) | CheckEmissionInner::Pass(_) => None,
        }
    }
}

#[inline]
const fn merge_preflight_status(
    cur: ConstructPreFlightStatus,
    next: ConstructPreFlightStatus,
) -> ConstructPreFlightStatus {
    match (cur, next) {
        (ConstructPreFlightStatus::Error, _) | (_, ConstructPreFlightStatus::Error) => {
            ConstructPreFlightStatus::Error
        }
        (ConstructPreFlightStatus::Warning, _) | (_, ConstructPreFlightStatus::Warning) => {
            ConstructPreFlightStatus::Warning
        }
        (ConstructPreFlightStatus::Pass, ConstructPreFlightStatus::Pass) => {
            ConstructPreFlightStatus::Pass
        }
    }
}

#[inline]
const fn severity_to_preflight_status(sev: AuditIssueSeverity) -> ConstructPreFlightStatus {
    match sev {
        AuditIssueSeverity::Error => ConstructPreFlightStatus::Error,
        AuditIssueSeverity::Warning => ConstructPreFlightStatus::Warning,
        AuditIssueSeverity::Info => ConstructPreFlightStatus::Pass,
    }
}

/// Strictly write-only Stage-4 diagnostic collector with $O(1)$ monotonic pre-flight status
/// tracking (`INV-AUDIT-WRITEONLY-SINK-1`).
///
/// Exposes zero `iter_mut`, `retain`, `as_mut_slice`, or index mutation methods; consumed once at
/// Stage-5 wire projection via [`Self::into_emissions`].
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct DiagnosticSink {
    emissions: Vec<CheckEmission>,
    preflight_status: ConstructPreFlightStatus,
    has_crop_core_action: bool,
}

impl DiagnosticSink {
    #[inline]
    #[must_use]
    pub(crate) const fn new() -> Self {
        Self {
            emissions: Vec::new(),
            preflight_status: ConstructPreFlightStatus::Pass,
            has_crop_core_action: false,
        }
    }

    #[cfg(test)]
    #[inline]
    #[must_use]
    pub(crate) const fn is_empty(&self) -> bool {
        self.emissions.is_empty()
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn push_test_emission(&mut self, emission: CheckEmission) {
        if let Some(issue) = emission.as_issue() {
            self.preflight_status = merge_preflight_status(
                self.preflight_status,
                severity_to_preflight_status(issue.severity),
            );
            if issue.action_kind == Some(DiagnosticActionKind::CropCore) {
                self.has_crop_core_action = true;
            }
        }
        self.emissions.push(emission);
    }

    /// Returns the monotonic worst-case preflight status across all issues emitted into this sink
    /// in $O(1)$ time without scanning emissions (`INV-AUDIT-WRITEONLY-SINK-1`).
    #[inline]
    #[must_use]
    pub(crate) const fn preflight_status(&self) -> ConstructPreFlightStatus {
        self.preflight_status
    }

    /// Returns `true` iff any issue emitted into this sink carried `DiagnosticActionKind::CropCore`
    /// ($O(1)$ monotonic flag inside `crate::diagnostics`).
    #[inline]
    #[must_use]
    pub(in crate::diagnostics) const fn has_crop_core_action(&self) -> bool {
        self.has_crop_core_action
    }

    /// Read-only slice access restricted strictly to `crate::diagnostics` (used by post-crop
    /// deduplication before complex-phase emissions are appended to `raw`).
    #[inline]
    #[must_use]
    pub(in crate::diagnostics) fn as_slice(&self) -> &[CheckEmission] {
        &self.emissions
    }

    #[cfg(test)]
    #[inline]
    #[must_use]
    pub(crate) fn len(&self) -> usize {
        self.emissions.len()
    }

    /// Consuming merge of another write-only [`DiagnosticSink`] preserving monotonic status.
    pub(crate) fn extend_from_sink(&mut self, other: Self) {
        self.preflight_status =
            merge_preflight_status(self.preflight_status, other.preflight_status);
        self.has_crop_core_action |= other.has_crop_core_action;
        self.emissions.extend(other.emissions);
    }

    /// Consumes the sink once at Stage-5 wire projection / post-crop deduplication.
    #[inline]
    #[must_use]
    pub(crate) fn into_emissions(self) -> Vec<CheckEmission> {
        self.emissions
    }

    #[inline]
    pub(in crate::diagnostics) fn emit(&mut self, emission: CheckEmission) {
        if let CheckEmissionInner::Issue(ref issue) = emission.0 {
            self.preflight_status = merge_preflight_status(
                self.preflight_status,
                severity_to_preflight_status(issue.severity),
            );
            if issue.action_kind == Some(DiagnosticActionKind::CropCore) {
                self.has_crop_core_action = true;
            }
        }
        self.emissions.push(emission);
    }

    #[inline]
    pub(in crate::diagnostics) fn emit_issue(&mut self, issue: AuditIssueDto) {
        let is_duplicate = self.emissions.iter().any(|existing| {
            existing.as_issue().is_some_and(|prev| {
                prev.chain_id == issue.chain_id
                    && prev.code == issue.code
                    && prev.span == issue.span
                    && (issue.code == super::codes::AuditIssueCode::UnauditedUnalignedSegment
                        || (issue.span.is_some() && prev.message == issue.message))
            })
        });
        if is_duplicate {
            return;
        }
        self.preflight_status = merge_preflight_status(
            self.preflight_status,
            severity_to_preflight_status(issue.severity),
        );
        if issue.action_kind == Some(DiagnosticActionKind::CropCore) {
            self.has_crop_core_action = true;
        }
        self.emissions
            .push(CheckEmission(CheckEmissionInner::Issue(issue)));
    }

    #[inline]
    pub(in crate::diagnostics) fn emit_pass_chain(&mut self, chain_id: u32, code: AuditPassCode) {
        self.emissions
            .push(CheckEmission::pass_chain(chain_id, code));
    }

    #[inline]
    pub(in crate::diagnostics) fn emit_pass_complex(&mut self, code: AuditPassCode) {
        self.emissions.push(CheckEmission::pass_complex(code));
    }

    #[inline]
    pub(in crate::diagnostics) fn emit_skipped_chain(
        &mut self,
        chain_id: u32,
        code: AuditSkippedCode,
        reason: impl Into<String>,
    ) {
        self.emissions
            .push(CheckEmission::skipped_chain(chain_id, code, reason));
    }

    #[inline]
    pub(in crate::diagnostics) fn emit_skipped_complex(
        &mut self,
        code: AuditSkippedCode,
        reason: impl Into<String>,
    ) {
        self.emissions
            .push(CheckEmission::skipped_complex(code, reason));
    }
}

/// Partitions finalized Stage-4 [`CheckEmission`] records into sorted, deduplicated wire
/// `(issues, AuditChecksSummaryDto)` (`INV-AUDIT-STAGE-SSOT-4`).
#[must_use]
pub(crate) fn partition_check_emissions(
    emissions: Vec<CheckEmission>,
) -> (Vec<AuditIssueDto>, AuditChecksSummaryDto) {
    let mut issues = Vec::new();
    let mut complex_passed: Vec<AuditPassCode> = Vec::new();
    let mut chain_passed_map: BTreeMap<u32, Vec<AuditPassCode>> = BTreeMap::new();
    let mut skipped: Vec<SkippedCheckDto> = Vec::new();

    for emission in emissions {
        match emission.0 {
            CheckEmissionInner::Issue(issue) => issues.push(issue),
            CheckEmissionInner::Pass(pass) => match pass.chain_id {
                Some(cid) => chain_passed_map.entry(cid).or_default().push(pass.code),
                None => complex_passed.push(pass.code),
            },
            CheckEmissionInner::Skipped(skip) => skipped.push(skip),
        }
    }

    sort_issues_slice(&mut issues);
    complex_passed.sort_unstable();
    complex_passed.dedup();
    let chain_passed: Vec<ChainPassedChecksDto> = chain_passed_map
        .into_iter()
        .map(|(chain_id, mut codes)| {
            codes.sort_unstable();
            codes.dedup();
            ChainPassedChecksDto { chain_id, codes }
        })
        .filter(|entry| !entry.codes.is_empty())
        .collect();
    skipped.sort_by(|a, b| {
        a.chain_id
            .cmp(&b.chain_id)
            .then_with(|| a.code.cmp(&b.code))
            .then_with(|| a.reason.cmp(&b.reason))
    });

    (
        issues,
        AuditChecksSummaryDto {
            passed: complex_passed,
            chain_passed,
            skipped,
        },
    )
}
