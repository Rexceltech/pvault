//! Unified Terminal Architecture ADT (`pvault_audit::terminal_arch`).
//!
//! Pure Stage-1/2 typed model combining affinity/epitope tags, built-in solubility/purification
//! fusion partners, secretory signal peptide ordering, canonical `P1' == Pro` blocked protease
//! cleavage sites, and [`ConstructCompartmentIntent`] (`INV-SEAM-4`, `INV-AUDIT-WRITEONLY-SINK-1`,
//! `INV-AUDIT-CHAIN-OUTCOME-TYPESTATE-2`). All wire diagnostic emission lives exclusively in
//! `crate::diagnostics::one_d_and_topology`.

use crate::chain_eval::{ChainTopologyClass, ResolvedSignalPeptide};
use crate::diagnostics::SliceKind;
use crate::dto::{AuditPolicyContext, ChainViabilityDto};
use pvault_core::biophysics::{
    BlockedProteaseSiteDto, ConstructCompartmentIntent, DetectedTerminalTagDto,
    SignalPeptideProvenance, TerminalTagKind, TopologySpanKind,
};
use pvault_core::types::{ConstructPos1, ConstructSpan1};

/// Closed classification of a chain's secretory signal peptide and its ordering relative to
/// N-terminal engineering tags / built-in fusions (`INV-SEAM-4`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum SignalPeptideOrderStatus {
    Absent,
    NativeLeading {
        span: ConstructSpan1,
        provenance: SignalPeptideProvenance,
    },
    MisorderedBehindTag {
        leading_tag_span: ConstructSpan1,
        sp_span: ConstructSpan1,
        provenance: SignalPeptideProvenance,
    },
    UnlocalizedCurated,
    SuppressedCytoplasmic {
        raw_cleavage_pos: ConstructPos1,
    },
}

/// Single-authority ordered summary of a non-short-circuited chain's terminal engineering
/// architecture (`INV-SEAM-4`, `INV-AUDIT-CHAIN-OUTCOME-TYPESTATE-2`).
#[derive(Clone, Debug)]
pub(crate) struct TerminalArchitecture<'a> {
    pub(crate) policy: AuditPolicyContext,
    pub(crate) topology: ChainTopologyClass,
    pub(crate) detected_tags: &'a [DetectedTerminalTagDto],
    pub(crate) blocked_protease_sites: &'a [BlockedProteaseSiteDto],
    pub(crate) signal_peptide: SignalPeptideOrderStatus,
    pub(crate) slice_kind: SliceKind,
}

impl<'a> TerminalArchitecture<'a> {
    /// Builds a cohesive [`TerminalArchitecture`] view for a valid non-short-circuited `chain`.
    #[must_use]
    pub(crate) fn from_chain(
        chain: &'a ChainViabilityDto,
        policy: AuditPolicyContext,
        topology: ChainTopologyClass,
        resolved_sp: ResolvedSignalPeptide,
        slice_kind: SliceKind,
    ) -> Self {
        let signal_peptide = resolve_signal_peptide_order_status(chain, resolved_sp);
        let (detected_tags, blocked_protease_sites) =
            chain
                .cleavage_profile
                .as_ref()
                .map_or((&[][..], &[][..]), |cp| {
                    (
                        cp.detected_tags.as_slice(),
                        cp.blocked_protease_sites.as_slice(),
                    )
                });
        Self {
            policy,
            topology,
            detected_tags,
            blocked_protease_sites,
            signal_peptide,
            slice_kind,
        }
    }

    /// Returns `true` iff this slice must preserve a native leading secretory signal peptide
    /// (`P0-5`, `INV-SEAM-4`), honoring both localized [`SignalPeptideOrderStatus::NativeLeading`],
    /// unlocalized curated [`SignalPeptideOrderStatus::UnlocalizedCurated`], and raw-parent native
    /// SP provenance carried on [`SliceKind::CroppedCore`].
    #[inline]
    #[must_use]
    pub(crate) const fn preserves_native_leading_sp(&self) -> bool {
        self.slice_kind.suppresses_missing_sp()
            || matches!(
                self.signal_peptide,
                SignalPeptideOrderStatus::NativeLeading { .. }
                    | SignalPeptideOrderStatus::UnlocalizedCurated
            )
    }

    /// Returns `true` iff this chain has an N-terminal tag/fusion preceding a secretory SP.
    #[inline]
    #[must_use]
    pub(crate) const fn is_misordered_behind_tag(&self) -> bool {
        matches!(
            self.signal_peptide,
            SignalPeptideOrderStatus::MisorderedBehindTag { .. }
        )
    }

    /// Returns `true` iff this chain emits `MISORDERED_TAG_BEFORE_SIGNAL_PEPTIDE` under the active
    /// expression intent, suppressing a contradictory `RETAINED_AFFINITY_TAG_DETECTED` pass
    /// (`INV-AUDIT-STAGE-SSOT-4`).
    #[inline]
    #[must_use]
    pub(crate) const fn suppresses_retained_tag_pass(&self) -> bool {
        self.is_misordered_behind_tag()
            && matches!(
                self.policy.intent,
                ConstructCompartmentIntent::Secreted | ConstructCompartmentIntent::Membrane
            )
    }
}

fn resolve_signal_peptide_order_status(
    chain: &ChainViabilityDto,
    resolved_sp: ResolvedSignalPeptide,
) -> SignalPeptideOrderStatus {
    match resolved_sp {
        ResolvedSignalPeptide::None | ResolvedSignalPeptide::Absent(_) => {
            SignalPeptideOrderStatus::Absent
        }
        ResolvedSignalPeptide::ActiveUnlocalizedCurated => {
            SignalPeptideOrderStatus::UnlocalizedCurated
        }
        ResolvedSignalPeptide::SuppressedCytoplasmic { raw_cleavage_pos } => {
            SignalPeptideOrderStatus::SuppressedCytoplasmic { raw_cleavage_pos }
        }
        ResolvedSignalPeptide::Active {
            cleavage_pos,
            provenance,
        } => {
            // INV-S3A-SP-CLAMP-1 / Rule 9: prefer clamped `detected_tags` over raw
            // `crop.topology_spans` and unconditionally clamp the resolved end to `cleavage_pos`
            // so `strip_signal` `action_payload` never overshoots `cleavage_pos + 1` into mature domains.
            let raw_sp_span = chain
                .cleavage_profile
                .as_ref()
                .and_then(|cp| {
                    cp.detected_tags
                        .iter()
                        .find(|t| t.kind == TerminalTagKind::SignalPeptide)
                        .map(|t| t.span)
                })
                .or_else(|| {
                    chain.soluble_core_crop.as_ref().and_then(|crop| {
                        crop.topology_spans
                            .iter()
                            .find(|s| s.kind == TopologySpanKind::SignalPeptide)
                            .map(|s| s.span)
                    })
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
                    provenance,
                }
            } else {
                SignalPeptideOrderStatus::NativeLeading {
                    span: sp_span,
                    provenance,
                }
            }
        }
    }
}
