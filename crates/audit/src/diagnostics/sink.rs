//! Write-Only Stage-4 Diagnostic Sink & Opaque `CheckEmission` Boundary
//! (`pvault_audit::diagnostics::sink`, `INV-AUDIT-WRITEONLY-SINK-1`, `INV-AUDIT-STAGE-SSOT-4`).
//!
//! Enforces at compile time that Stages 0–3 can never construct, index-mutate, `.retain()`, or
//! substring-rewrite wire diagnostics: [`CheckEmission`]'s inner enum is `pub(in crate::diagnostics)`
//! and every `emit*` method on [`DiagnosticSink`] is `pub(in crate::diagnostics)`.

use super::codes::{AuditObservationCode, AuditSkippedCode};
use crate::dto::{AuditConflictDto, AuditObservationDto, SkippedCheckDto};
use crate::fasta_input::{
    sort_and_dedup_skipped_slice, sort_conflicts_slice, sort_observations_slice,
};

/// Private inner variant enum ensuring zero production construction outside `crate::diagnostics`
/// (`INV-AUDIT-WRITEONLY-SINK-1`, `INV-W5B-EPISTEMIC-DISJOINT-1`).
#[derive(Clone, Debug, PartialEq)]
pub(in crate::diagnostics) enum CheckEmissionInner {
    Conflict(AuditConflictDto),
    Observation(AuditObservationDto),
    Skipped(SkippedCheckDto),
}

/// Opaque internal Stage-4 diagnostic emission record (`INV-AUDIT-WRITEONLY-SINK-1`).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct CheckEmission(pub(in crate::diagnostics) CheckEmissionInner);

impl CheckEmission {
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

    #[inline]
    #[must_use]
    pub(crate) const fn as_conflict(&self) -> Option<&AuditConflictDto> {
        match &self.0 {
            CheckEmissionInner::Conflict(conflict) => Some(conflict),
            CheckEmissionInner::Observation(_) | CheckEmissionInner::Skipped(_) => None,
        }
    }

    #[inline]
    #[must_use]
    pub(crate) const fn as_observation(&self) -> Option<&AuditObservationDto> {
        match &self.0 {
            CheckEmissionInner::Observation(obs) => Some(obs),
            CheckEmissionInner::Conflict(_) | CheckEmissionInner::Skipped(_) => None,
        }
    }

    #[cfg(test)]
    #[inline]
    #[must_use]
    pub(crate) const fn from_conflict(conflict: AuditConflictDto) -> Self {
        Self(CheckEmissionInner::Conflict(conflict))
    }

    #[cfg(test)]
    #[inline]
    #[must_use]
    pub(crate) const fn from_observation(obs: AuditObservationDto) -> Self {
        Self(CheckEmissionInner::Observation(obs))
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

    #[cfg(test)]
    #[inline]
    #[must_use]
    pub(crate) fn test_skipped_complex(code: AuditSkippedCode, reason: impl Into<String>) -> Self {
        Self::skipped_complex(code, reason)
    }

    #[cfg(test)]
    #[inline]
    #[must_use]
    pub(crate) const fn as_skipped(&self) -> Option<&SkippedCheckDto> {
        match &self.0 {
            CheckEmissionInner::Skipped(skip) => Some(skip),
            CheckEmissionInner::Conflict(_) | CheckEmissionInner::Observation(_) => None,
        }
    }
}

/// Strictly write-only Stage-4 diagnostic collector (`INV-AUDIT-WRITEONLY-SINK-1`).
///
/// Exposes zero `iter_mut`, `retain`, `as_mut_slice`, or index mutation methods; consumed once at
/// Stage-5 wire projection via [`Self::into_emissions`].
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct DiagnosticSink {
    emissions: Vec<CheckEmission>,
}

impl DiagnosticSink {
    #[inline]
    #[must_use]
    pub(crate) const fn new() -> Self {
        Self {
            emissions: Vec::new(),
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
        self.emissions.push(emission);
    }

    #[cfg(test)]
    #[inline]
    #[must_use]
    pub(crate) fn len(&self) -> usize {
        self.emissions.len()
    }

    /// Consuming merge of another write-only [`DiagnosticSink`].
    pub(crate) fn extend_from_sink(&mut self, other: Self) {
        self.emissions.extend(other.emissions);
    }

    /// Consumes the sink once at Stage-5 wire projection.
    #[inline]
    #[must_use]
    pub(crate) fn into_emissions(self) -> Vec<CheckEmission> {
        self.emissions
    }

    #[inline]
    pub(in crate::diagnostics) fn emit_conflict(&mut self, conflict: AuditConflictDto) {
        let is_duplicate = self.emissions.iter().any(|existing| {
            existing.as_conflict().is_some_and(|prev| {
                prev.chain_id == conflict.chain_id
                    && prev.code == conflict.code
                    && prev.spans == conflict.spans
                    && !conflict.spans.is_empty()
                    && prev.message == conflict.message
            })
        });
        if is_duplicate {
            return;
        }
        self.emissions
            .push(CheckEmission(CheckEmissionInner::Conflict(conflict)));
    }

    #[inline]
    pub(in crate::diagnostics) fn emit_observation(&mut self, obs: AuditObservationDto) {
        let is_duplicate = self.emissions.iter().any(|existing| {
            existing.as_observation().is_some_and(|prev| {
                prev.chain_id == obs.chain_id
                    && prev.code == obs.code
                    && prev.spans == obs.spans
                    && (obs.code == AuditObservationCode::UnauditedUnalignedSegment
                        || (!obs.spans.is_empty() && prev.message == obs.message))
            })
        });
        if is_duplicate {
            return;
        }
        self.emissions
            .push(CheckEmission(CheckEmissionInner::Observation(obs)));
    }

    #[inline]
    pub(crate) fn emit_skipped_chain(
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

    #[inline]
    pub(in crate::diagnostics) fn emit_skipped_dto(&mut self, skipped: SkippedCheckDto) {
        self.emissions
            .push(CheckEmission(CheckEmissionInner::Skipped(skipped)));
    }

    #[inline]
    pub(in crate::diagnostics) fn emit_skipped_scoped(
        &mut self,
        chain_id: Option<u32>,
        code: AuditSkippedCode,
        reason: impl Into<String>,
    ) {
        match chain_id {
            Some(cid) => self.emit_skipped_chain(cid, code, reason),
            None => self.emit_skipped_complex(code, reason),
        }
    }
}

/// Partitions finalized Stage-4 [`CheckEmission`] records into sorted, deduplicated wire
/// `(conflicts, observations, skipped)` (`INV-AUDIT-STAGE-SSOT-4`, `INV-W5B-COUNT-CONSERVATION-3`).
#[must_use]
pub(crate) fn partition_check_emissions(
    emissions: Vec<CheckEmission>,
) -> (
    Vec<AuditConflictDto>,
    Vec<AuditObservationDto>,
    Vec<SkippedCheckDto>,
) {
    let mut conflicts = Vec::new();
    let mut observations = Vec::new();
    let mut skipped = Vec::new();

    for emission in emissions {
        match emission.0 {
            CheckEmissionInner::Conflict(conflict) => conflicts.push(conflict),
            CheckEmissionInner::Observation(obs) => observations.push(obs),
            CheckEmissionInner::Skipped(skip) => skipped.push(skip),
        }
    }

    sort_conflicts_slice(&mut conflicts);
    sort_observations_slice(&mut observations);
    sort_and_dedup_skipped_slice(&mut skipped);
    (conflicts, observations, skipped)
}
