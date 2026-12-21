//! Unified Terminal Architecture ADT (`pvault_audit::terminal_arch`).
//!
//! Pure Stage-1/2 typed model combining affinity/epitope tags, built-in solubility/purification
//! fusion partners, secretory signal peptide ordering, canonical `P1' == Pro` blocked protease
//! cleavage sites, and [`ConstructCompartmentIntent`] (`INV-SEAM-4`, `INV-AUDIT-WRITEONLY-SINK-1`,
//! `INV-AUDIT-CHAIN-OUTCOME-TYPESTATE-2`). All wire diagnostic emission lives exclusively in
//! `crate::diagnostics::one_d_and_topology`.

use crate::chain_eval::ResolvedSignalPeptide;
use crate::dto::{AuditPolicyContext, ChainViabilityDto};
use pvault_core::biophysics::{
    BlockedProteaseSiteDto, ExpressionLeaderKind, SpCleavageBlockSlot, TerminalTagKind,
};
use pvault_core::types::{ConstructPos1, ConstructSpan1, Residue};

/// Closed 1-byte Signal Peptidase I cleavage competence state for an active N-terminal signal
/// peptide (`INV-B1`, `size_of::<SpCleavageCompetence>() == 1`,
/// `size_of::<Option<SpCleavageCompetence>>() == 1`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum SpCleavageCompetence {
    #[default]
    Cleavable = 1,
    Blocked = 2,
}

const _: () = assert!(core::mem::size_of::<SpCleavageCompetence>() == 1);
const _: () = assert!(core::mem::size_of::<Option<SpCleavageCompetence>>() == 1);

/// Closed classification of a chain's secretory signal peptide and its ordering relative to
/// N-terminal engineering tags / built-in fusions (`INV-SEAM-4`,
/// `INV-P3B-HONEST-1D-SP-NO-OVERRIDE-2`, `INV-W7-8`, `INV-B1`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum SignalPeptideOrderStatus {
    Absent,
    NativeLeading {
        span: ConstructSpan1,
        cleavage_competence: SpCleavageCompetence,
    },
    MisorderedBehindTag {
        leading_tag_span: ConstructSpan1,
        sp_span: ConstructSpan1,
        cleavage_competence: SpCleavageCompetence,
    },
    OrganelleTransitConflict {
        raw_span: ConstructSpan1,
    },
    HostIncompatibleLeader {
        leader: ExpressionLeaderKind,
        raw_span: ConstructSpan1,
    },
    CleavageBlocked {
        raw_span: ConstructSpan1,
        blocked_pos: ConstructPos1,
        blocked_residue: Residue,
        cleavage_slot: SpCleavageBlockSlot,
    },
}

/// Single-authority ordered summary of a non-short-circuited chain's terminal engineering
/// architecture (`INV-SEAM-4`, `INV-AUDIT-CHAIN-OUTCOME-TYPESTATE-2`).
#[derive(Clone, Debug)]
pub(crate) struct TerminalArchitecture<'a> {
    pub(crate) policy: AuditPolicyContext,
    pub(crate) blocked_protease_sites: &'a [BlockedProteaseSiteDto],
    pub(crate) signal_peptide: SignalPeptideOrderStatus,
}

impl<'a> TerminalArchitecture<'a> {
    /// Builds a cohesive [`TerminalArchitecture`] view for a valid non-short-circuited `chain`.
    #[must_use]
    pub(crate) fn from_chain(
        chain: &'a ChainViabilityDto,
        policy: AuditPolicyContext,
        resolved_sp: ResolvedSignalPeptide,
    ) -> Self {
        let signal_peptide = resolve_signal_peptide_order_status(chain, resolved_sp);
        let blocked_protease_sites = chain
            .cleavage_profile
            .as_ref()
            .map_or(&[][..], |cp| cp.blocked_protease_sites.as_slice());
        Self {
            policy,
            blocked_protease_sites,
            signal_peptide,
        }
    }
}

fn resolve_signal_peptide_order_status(
    chain: &ChainViabilityDto,
    resolved_sp: ResolvedSignalPeptide,
) -> SignalPeptideOrderStatus {
    match resolved_sp {
        ResolvedSignalPeptide::Absent => SignalPeptideOrderStatus::Absent,
        ResolvedSignalPeptide::OrganelleTransitConflict { raw_span } => {
            SignalPeptideOrderStatus::OrganelleTransitConflict { raw_span }
        }
        ResolvedSignalPeptide::HostIncompatibleLeader { leader, raw_span } => {
            SignalPeptideOrderStatus::HostIncompatibleLeader { leader, raw_span }
        }
        ResolvedSignalPeptide::CleavageBlocked {
            raw_span,
            blocked_pos,
            blocked_residue,
            cleavage_slot,
        } => SignalPeptideOrderStatus::CleavageBlocked {
            raw_span,
            blocked_pos,
            blocked_residue,
            cleavage_slot,
        },
        ResolvedSignalPeptide::Active {
            cleavage_pos,
            cleavage_competence,
        } => {
            let raw_sp_span = chain
                .cleavage_profile
                .as_ref()
                .and_then(|cp| {
                    cp.detected_tags
                        .iter()
                        .find(|t| t.kind == TerminalTagKind::SignalPeptide)
                        .map(|t| t.span)
                })
                .unwrap_or_else(|| ConstructSpan1::prefix_to(cleavage_pos));
            let clamped_end = raw_sp_span.end_1based().min(cleavage_pos.get());
            let sp_span = if raw_sp_span.start_1based() <= clamped_end {
                ConstructSpan1::from_raw_1based(raw_sp_span.start_1based(), clamped_end)
                    .unwrap_or_else(|| ConstructSpan1::prefix_to(cleavage_pos))
            } else {
                ConstructSpan1::prefix_to(cleavage_pos)
            };
            if sp_span.start_1based() > 1 {
                let tag_end = sp_span.start_1based().saturating_sub(1).max(1);
                let leading_tag_span = ConstructSpan1::from_raw_1based(1, tag_end)
                    .unwrap_or_else(|| ConstructSpan1::prefix_to(cleavage_pos));
                SignalPeptideOrderStatus::MisorderedBehindTag {
                    leading_tag_span,
                    sp_span,
                    cleavage_competence,
                }
            } else {
                SignalPeptideOrderStatus::NativeLeading {
                    span: sp_span,
                    cleavage_competence,
                }
            }
        }
    }
}
