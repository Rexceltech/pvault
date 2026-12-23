//! Factual 3D Disulfide/Surface & Evolutionary Fitness Diagnostic Builders
//! (`pvault_audit::diagnostics::surface_and_evolution`).

use super::sink::DiagnosticSink;
use super::{
    AuditConflictCode, AuditObservationCode, AuditSkippedCode, AuditedSlice, PreviewOverflow,
    format_capped_preview, format_capped_preview_with_policy,
};
use crate::chain_eval::outcomes::{DisulfideCytosolicActionPolicy, ReferenceAnchor};
use crate::chain_eval::{
    ChainBiologyClass, CladeEvalOutcome, EvaluatedChainKind, FitnessEvalOutcome, FitnessVerdict,
    InterchainDisulfideCoverage, ShallowCladeReason, SpCleavedCysAdjustment, SurfaceCysEval,
    TradeoffStabilitySignal, UnmodeledSecretedCysGuard, VaultDepthClass,
    requires_interchain_disulfide_verification,
};
use crate::dto::{
    AuditConflictDto, AuditObservationDto, ChainSurfaceAuditDto, ChainViabilityDto,
    DiagnosticAction,
};
use crate::structural_model::{LowResGuardScope, SidechainGuardState};
use crate::surface_and_rescue::CLADE_MIN_NEFF;
use pvault_core::biophysics::{ConstructCompartmentIntent, EffectiveExpressionHost};
use pvault_core::types::{ConstructPos1, ConstructSpan1, StructureSource};
use std::fmt::Write as _;

const SP_CYS_UNCERTAINTY_BAND_NOTE_SIGNALP: &str = " [Note: unmodeled N-terminal cysteine lies in the SignalP-HMM cleavage uncertainty band (0.20 < P_cleaved < 0.50).]";
const SP_CYS_UNCERTAINTY_BAND_NOTE_PVTOPO: &str = " [Note: unmodeled N-terminal cysteine lies in the PVTOPO04 CRF cleavage uncertainty band (0.20 < P_cleaved < 0.50).]";

/// Reconciles an `ODD_CYSTEINE_COUNT_SECRETED` observation with [`SpCleavedCysAdjustment`],
/// suppressing the observation when the odd Cys lives inside an uncleaved signal peptide that
/// will be excised upon secretion (`INV-W4B-SP-CYS-ODD-1`, `INV-PVTOPO-NTERM-SSOT`).
pub(crate) fn apply_sp_cys_adjustment_to_odd_obs(
    mut obs: AuditObservationDto,
    adj: &SpCleavedCysAdjustment,
) -> Option<AuditObservationDto> {
    match adj {
        SpCleavedCysAdjustment::None => Some(obs),
        SpCleavedCysAdjustment::ExcludeOddSpCleaved => None,
        SpCleavedCysAdjustment::SoftenedAmbiguousSpBand { evidence } => {
            let source = if evidence.as_ref().is_some_and(|ev| {
                ev.evidence_terms
                    .iter()
                    .any(|t| t.source == pvault_core::biophysics::PVTOPO04_EVIDENCE_SOURCE)
            }) {
                pvault_core::biophysics::NtermEvidenceSource::Pvtopo04
            } else {
                pvault_core::biophysics::NtermEvidenceSource::SignalpHmm
            };
            let note = match source {
                pvault_core::biophysics::NtermEvidenceSource::Pvtopo04 => {
                    SP_CYS_UNCERTAINTY_BAND_NOTE_PVTOPO
                }
                pvault_core::biophysics::NtermEvidenceSource::SignalpHmm => {
                    SP_CYS_UNCERTAINTY_BAND_NOTE_SIGNALP
                }
            };
            obs.message.push_str(note);
            Some(obs.with_opt_calibrated_evidence(evidence.clone()))
        }
        SpCleavedCysAdjustment::AttachEvidence(ev) => {
            Some(obs.with_calibrated_evidence(ev.clone()))
        }
    }
}

struct AuditedSurfaceCysView<'a> {
    structural_disulfide_pairs: &'a [pvault_3d::DisulfideCysPairDto],
    structural_ss: usize,
    catalytic_cxxc_pairs: usize,
    counts: SurfaceCysCounts,
    disulfide_in_cytosolic_actionable: bool,
    unmodeled_secreted_cys_guard: UnmodeledSecretedCysGuard,
    interchain_disulfide_coverage: InterchainDisulfideCoverage,
    sidechain_guard: SidechainGuardState,
    excised_disulfide_partners: &'a [crate::structural_model::ExcisedDisulfidePartnerEntry],
}

#[derive(Copy, Clone)]
struct SurfaceCysCounts {
    disulfide_pairs_total: usize,
    interchain_disulfide_cys: usize,
    metal_coordinated_cys: usize,
    buried_free: usize,
}

pub(super) fn append_chain_surface_and_cys_diagnostics(
    slice: &AuditedSlice<'_>,
    out: &mut DiagnosticSink,
) {
    let chain = slice.chain;
    append_truncated_globular_domain_conflict(
        chain,
        slice.domain_completeness,
        slice.severed_pfam_domain_label,
        out,
    );
    append_excised_metal_or_catalytic_site_conflict(chain, slice.excised_active_sites, out);
    match slice.surface_cys_eval {
        SurfaceCysEval::Audited {
            structural_disulfide_pairs,
            structural_disulfide_pairs_count,
            catalytic_cxxc_pairs_count,
            disulfide_in_cytosolic_actionable,
            unmodeled_secreted_cys_guard,
            interchain_disulfide_coverage,
            sidechain_guard,
            excised_disulfide_partners,
            ..
        } => {
            let surf_opt = chain.surface_audit.as_ref();
            let counts = SurfaceCysCounts {
                disulfide_pairs_total: surf_opt.map_or(0, |s| {
                    usize::from(s.disulfide_pairs_total_count).max(s.disulfide_pairs.len())
                }),
                interchain_disulfide_cys: surf_opt
                    .map_or(0, |s| usize::from(s.interchain_disulfide_cysteines_count)),
                metal_coordinated_cys: surf_opt
                    .map_or(0, |s| usize::from(s.metal_coordinated_cysteines_count)),
                buried_free: surf_opt.map_or(0, |s| usize::from(s.buried_free_cysteines_count)),
            };
            let view = AuditedSurfaceCysView {
                structural_disulfide_pairs,
                structural_ss: usize::from(*structural_disulfide_pairs_count),
                catalytic_cxxc_pairs: usize::from(*catalytic_cxxc_pairs_count),
                counts,
                disulfide_in_cytosolic_actionable: *disulfide_in_cytosolic_actionable,
                unmodeled_secreted_cys_guard: *unmodeled_secreted_cys_guard,
                interchain_disulfide_coverage: *interchain_disulfide_coverage,
                sidechain_guard: *sidechain_guard,
                excised_disulfide_partners,
            };
            append_chain_3d_surface_diagnostics(slice, &view, out);
        }
        SurfaceCysEval::Skipped => {
            out.emit_skipped_chain(
                chain.chain_id,
                AuditSkippedCode::Surface3dSkipped,
                "No linked .p3d 3D structure with sufficient coverage (>= 50% and >= 30 aa, or >= 90% coverage / >= 80% identity / >= 15 aa for experimental PDB templates) resolved for this chain; 3D disulfide and surface audit skipped.",
            );
            append_1d_cysteine_fallback_diagnostics(slice, out);
        }
    }
}

fn append_1d_cysteine_fallback_diagnostics(slice: &AuditedSlice<'_>, out: &mut DiagnosticSink) {
    let chain = slice.chain;
    let intent = slice.policy.intent;
    let post_sp_cys_count = slice
        .post_sp_cys_count
        .saturating_sub(slice.lipobox_cys_status.non_bonded_count_u16());
    if post_sp_cys_count % 2 == 1 && intent == ConstructCompartmentIntent::Secreted {
        let base_obs = AuditObservationDto::for_chain(
            chain.chain_id,
            Vec::new(),
            AuditObservationCode::OddCysteineCountSecreted,
            format!(
                "Odd mature cysteine count ({post_sp_cys_count} Cys) under oxidizing Secreted intent leaves at least 1 unpaired thiol."
            ),
        );
        if let Some(adjusted) =
            apply_sp_cys_adjustment_to_odd_obs(base_obs, slice.sp_cys_adjustment)
        {
            out.emit_observation(adjusted);
        }
    }
}

/// Returns `true` iff `label` identifies a verified Cu/Zn-SOD (`PF00080` / `Sod_Cu`) domain
/// matured by the eukaryotic cytosolic CCS chaperone pathway (`HA-15`).
#[inline]
fn is_cu_zn_sod_domain_label(label: &str) -> bool {
    let trimmed = label.trim();
    if trimmed.is_empty() {
        return false;
    }
    let base = trimmed.split('.').next().unwrap_or(trimmed);
    if base.eq_ignore_ascii_case("PF00080") || base.eq_ignore_ascii_case("Sod_Cu") {
        return true;
    }
    trimmed
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
        .any(|tok| tok.eq_ignore_ascii_case("PF00080") || tok.eq_ignore_ascii_case("Sod_Cu"))
}

fn format_disulfide_pairs_preview(
    structural_pairs: &[pvault_3d::DisulfideCysPairDto],
    structural_ss: usize,
) -> String {
    format_capped_preview_with_policy(
        structural_pairs,
        structural_pairs.len(),
        PreviewOverflow::FromTotal(structural_ss),
        |buf, p| {
            let _ = write!(
                buf,
                "Cys{}-Cys{} ({:.2} Å)",
                p.res_i_1based, p.res_j_1based, p.cb_distance_a
            );
        },
    )
}

fn append_disulfide_in_cytosolic_diagnostic(
    chain: &ChainViabilityDto,
    effective_host: EffectiveExpressionHost,
    biology: ChainBiologyClass,
    structural_pairs: &[pvault_3d::DisulfideCysPairDto],
    (structural_ss, interchain_ss_cys, catalytic_cxxc_pairs): (usize, usize, usize),
    out: &mut DiagnosticSink,
) {
    let spans: Vec<ConstructSpan1> = structural_pairs
        .iter()
        .filter_map(|pair| {
            let pair_lo = pair.res_i_1based.min(pair.res_j_1based);
            let pair_hi = pair.res_i_1based.max(pair.res_j_1based);
            ConstructSpan1::try_new(pair_lo, pair_hi)
        })
        .collect();
    let cyto_env = if effective_host.is_ecoli() {
        "standard E. coli cytoplasm (trxB+/gor+)"
    } else if effective_host.is_eukaryotic() {
        "reducing eukaryotic cytoplasm (GSH/GSSG redox buffer)"
    } else {
        "reducing cytoplasm"
    };
    let has_verified_sod1_ccs_domain = chain
        .domains
        .iter()
        .any(|d| is_cu_zn_sod_domain_label(&d.label));
    let is_eukaryotic_sod1_ccs_cytosolic = effective_host.is_eukaryotic()
        && !chain.has_signal_peptide
        && has_verified_sod1_ccs_domain
        && crate::linkers_orthologs::CompartmentHintClass::from_flags(biology.compartment_flags)
            == crate::linkers_orthologs::CompartmentHintClass::PureCytoplasmic;
    if is_eukaryotic_sod1_ccs_cytosolic {
        let obs_msg = if structural_ss > 0 {
            let pairs_preview = format_disulfide_pairs_preview(structural_pairs, structural_ss);
            format!(
                "{structural_ss} structural disulfide bridge(s) detected in 3D ({pairs_preview}) on a verified Cu/Zn-SOD (PF00080) cytosolic chain under eukaryotic cytosolic expression ({cyto_env}); native CCS chaperone maturation supports intramolecular disulfide formation, though yield may depend on Cu/Zn and CCS availability."
            )
        } else {
            format!(
                "{interchain_ss_cys} inter-chain covalent disulfide-bonded cysteine(s) detected in 3D co-complex on a verified Cu/Zn-SOD (PF00080) cytosolic chain under eukaryotic cytosolic expression ({cyto_env}); native eukaryotic cytosolic CCS maturation may support oxidation."
            )
        };
        out.emit_observation(AuditObservationDto::for_chain(
            chain.chain_id,
            spans,
            AuditObservationCode::NativeCytosolicDisulfide,
            obs_msg,
        ));
        return;
    }
    let message = if structural_ss > 0 {
        let pairs_preview = format_disulfide_pairs_preview(structural_pairs, structural_ss);
        let inter_clause = if interchain_ss_cys > 0 {
            format!(" plus {interchain_ss_cys} inter-chain disulfide-bonded Cys")
        } else {
            String::new()
        };
        let cxxc_clause = if catalytic_cxxc_pairs > 0 {
            format!(", excluding {catalytic_cxxc_pairs} catalytic CXXC redox pair(s)")
        } else {
            String::new()
        };
        format!(
            "{structural_ss} structural disulfide bridge(s) detected in 3D ({pairs_preview}){inter_clause}{cxxc_clause} under reducing Cytosolic intent; native disulfides will not oxidize in {cyto_env}."
        )
    } else {
        format!(
            "{interchain_ss_cys} inter-chain covalent disulfide-bonded cysteine(s) detected in 3D co-complex under reducing Cytosolic intent; inter-chain disulfides will not oxidize in {cyto_env}."
        )
    };
    let action = match DisulfideCytosolicActionPolicy::classify(chain, biology) {
        DisulfideCytosolicActionPolicy::SwitchToMembrane => Some(DiagnosticAction::SwitchIntent(
            ConstructCompartmentIntent::Membrane,
        )),
        DisulfideCytosolicActionPolicy::SuppressActionMembraneOrOmp
        | DisulfideCytosolicActionPolicy::SuppressActionCytosolicAuthority => None,
        DisulfideCytosolicActionPolicy::SwitchToSecreted => Some(DiagnosticAction::SwitchIntent(
            ConstructCompartmentIntent::Secreted,
        )),
    };
    out.emit_conflict(
        AuditConflictDto::for_chain(
            chain.chain_id,
            spans,
            AuditConflictCode::DisulfideInCytosolic,
            message,
        )
        .with_opt_typed_action(action),
    );
}

fn append_multidomain_composite_projection_obs(
    chain: &ChainViabilityDto,
    surf: Option<&ChainSurfaceAuditDto>,
    out: &mut DiagnosticSink,
) {
    let Some(surf) = surf.filter(|s| s.projected_domains.len() >= 2) else {
        return;
    };
    let spans: Vec<ConstructSpan1> = surf
        .projected_domains
        .iter()
        .map(|d| d.query_span)
        .collect();
    let mut summary = String::new();
    for (idx, d) in surf.projected_domains.iter().enumerate() {
        if idx > 0 {
            summary.push_str("; ");
        }
        let _ = write!(
            summary,
            "aa {}..={} -> {} ({}, {}% id)",
            d.query_span.start_1based(),
            d.query_span.end_1based(),
            d.template_accession,
            d.template_source.map_or("unknown", StructureSource::as_str),
            d.identity_pct
        );
    }
    out.emit_observation(AuditObservationDto::for_chain(
        chain.chain_id,
        spans,
        AuditObservationCode::MultidomainComposite3dProjection,
        format!(
            "Composite per-domain 3D projection evaluated {} independent domain templates ({summary}); cross-domain linker orientation and inter-domain 3D contacts are unmodeled.",
            surf.projected_domains.len()
        ),
    ));
}

/// Builds the `ODD_CYSTEINE_COUNT_SECRETED` observation (after `SpCleavedCysAdjustment`),
/// returning `(Some(unmodeled_cys_u16), obs)` for unmodeled parity and `(None, obs)` for
/// fully-modeled unpaired parity (`INV-W8-9`, `INV-W8-10`).
pub(crate) fn build_unmodeled_odd_cys_secreted_observation(
    chain_id: u32,
    intent: ConstructCompartmentIntent,
    post_sp_cys_count: u16,
    surface_cys_eval: &SurfaceCysEval,
    unmodeled_guard: UnmodeledSecretedCysGuard,
    sp_cys_adjustment: &SpCleavedCysAdjustment,
) -> Option<(Option<u16>, AuditObservationDto)> {
    let parity = surface_cys_eval.evaluate_secreted_odd_cys_parity(intent, post_sp_cys_count)?;
    let (unmodeled_cys_opt, message) = match parity {
        crate::chain_eval::outcomes::SecretedOddCysParity::Unmodeled {
            accounted_3d_cys,
            unmodeled_cys,
        } => {
            let msg = match unmodeled_guard {
                UnmodeledSecretedCysGuard::MonomericIgOrUnmodeledLoop => format!(
                    "Odd unmodeled cysteine parity ({post_sp_cys_count} mature Cys total; {accounted_3d_cys} accounted for in 3D, {unmodeled_cys} in unmodeled monomeric loop or Ig-constant/hinge region) under Secreted intent; quaternary partner pairing is not resolved on a monomeric template."
                ),
                UnmodeledSecretedCysGuard::None => format!(
                    "Odd unmodeled cysteine parity ({post_sp_cys_count} mature Cys total; {accounted_3d_cys} accounted for in 3D, {unmodeled_cys} in unmodeled region(s)) under oxidizing Secreted intent leaves at least 1 unpaired thiol."
                ),
            };
            (Some(u16::try_from(unmodeled_cys).unwrap_or(u16::MAX)), msg)
        }
        crate::chain_eval::outcomes::SecretedOddCysParity::FullyModeledUnpaired {
            unaccounted_cys,
            disulfide_pairs_total,
            free_cys_3d,
        } => (
            None,
            format!(
                "Odd mature cysteine parity ({unaccounted_cys} mature Cys; {disulfide_pairs_total} disulfide pair(s), {free_cys_3d} unpaired free Cys modeled in 3D) under oxidizing Secreted intent leaves at least 1 unpaired thiol."
            ),
        ),
    };
    let base_obs = AuditObservationDto::for_chain(
        chain_id,
        Vec::new(),
        AuditObservationCode::OddCysteineCountSecreted,
        message,
    );
    let adjusted = apply_sp_cys_adjustment_to_odd_obs(base_obs, sp_cys_adjustment)?;
    Some((unmodeled_cys_opt, adjusted))
}

fn append_unmodeled_odd_cys_secreted_diagnostic(
    slice: &AuditedSlice<'_>,
    unmodeled_guard: UnmodeledSecretedCysGuard,
    out: &mut DiagnosticSink,
) -> bool {
    let Some((unmodeled_cys_opt, adjusted)) = build_unmodeled_odd_cys_secreted_observation(
        slice.chain.chain_id,
        slice.policy.intent,
        slice.post_sp_cys_count,
        slice.surface_cys_eval,
        unmodeled_guard,
        slice.sp_cys_adjustment,
    ) else {
        return false;
    };
    // INV-W8-9 & INV-AUDIT-WRITEONLY-SINK-1: Under multimer Secreted intent, defer single
    // unmodeled Cys (`unmodeled_cys == 1`) to Stage-4 `diagnostics::multimer` rather than
    // emitting prematurely and mutating/removing from `DiagnosticSink`.
    if slice.stoichiometry.is_multimer() && unmodeled_cys_opt == Some(1) {
        return true;
    }
    out.emit_observation(adjusted);
    true
}

fn append_multimer_interchain_disulfide_skipped(
    slice: &AuditedSlice<'_>,
    counts: SurfaceCysCounts,
    interchain_disulfide_coverage: InterchainDisulfideCoverage,
    out: &mut DiagnosticSink,
) {
    let chain = slice.chain;
    let metal_note = if counts.metal_coordinated_cys > 0 {
        format!(", {} metal-coordinated Cys", counts.metal_coordinated_cys)
    } else {
        String::new()
    };
    if interchain_disulfide_coverage == InterchainDisulfideCoverage::MultimerNoCoComplexTemplate
        && counts.disulfide_pairs_total == 0
        && counts.interchain_disulfide_cys == 0
        && requires_interchain_disulfide_verification(slice.policy.intent)
    {
        out.emit_skipped_chain(
            chain.chain_id,
            AuditSkippedCode::Surface3dSkipped,
            format!(
                "Inter-chain 3D disulfide check skipped: multimer partner chains lack a shared 3D co-complex template (intra-chain 3D check observed 0 intra-chain disulfide pair(s){metal_note}, {} buried free Cys; inter-chain disulfides unverified).",
                counts.buried_free
            ),
        );
    }
}

/// Canonical runtime VEP model citation label SSOT (`INV-W15B-VEP-CITATION-SSOT-7`): returns the
/// active `.pvvep` format (`"PVVEP08"`, `"PVVEP07"`, `"PVVEP01"`) when loaded, or model-agnostic
/// `"PVVEP"` when unloaded/disabled/model-independent.
#[inline]
#[must_use]
pub(crate) fn format_vep_model_label(vep_model_label: Option<&str>) -> &str {
    vep_model_label
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("PVVEP")
}

/// Minimum unmodeled/disordered 3D segment length (`>= 50 aa`) emitting factual
/// `LONG_UNMODELED_OR_DISORDERED_3D` observation (`INV-7`).
const LONG_UNMODELED_3D_MIN_LEN_AA: u16 = 50;

/// Subtracts all `TransmembraneHelix` spans (`tm_spans`) from `unmodeled_spans` in exact 1-based
/// closed coordinates (splitting around interior TM helices with zero magic padding) and retains
/// only non-TM remainder intervals of length `>= min_len` (`INV-W15B-UNMODELED-3D-TM-EXCLUSION-5`).
pub(crate) fn filter_long_non_tm_unmodeled_3d_spans(
    unmodeled_spans: &[ConstructSpan1],
    tm_spans: &[ConstructSpan1],
    min_len: u16,
) -> Vec<ConstructSpan1> {
    if tm_spans.is_empty() {
        return unmodeled_spans
            .iter()
            .copied()
            .filter(|sp| sp.len_u16() >= min_len)
            .collect();
    }
    let mut tm_intervals: Vec<(u16, u16)> = tm_spans
        .iter()
        .map(|sp| (sp.start_1based(), sp.end_1based()))
        .collect();
    tm_intervals.sort_unstable();
    let mut merged_tm: Vec<(u16, u16)> = Vec::with_capacity(tm_intervals.len());
    for (s, e) in tm_intervals {
        if let Some((_, last_e)) = merged_tm.last_mut()
            && s <= last_e.saturating_add(1)
        {
            *last_e = (*last_e).max(e);
        } else {
            merged_tm.push((s, e));
        }
    }
    let mut out = Vec::new();
    for &sp in unmodeled_spans {
        let sp_start = sp.start_1based();
        let sp_end = sp.end_1based();
        let mut cursor = sp_start;
        let mut exhausted = false;
        for &(tm_s, tm_e) in &merged_tm {
            if tm_e < cursor {
                continue;
            }
            if tm_s > sp_end {
                break;
            }
            if tm_s > cursor {
                let left_end = tm_s.saturating_sub(1).min(sp_end);
                if let Some(rem) = ConstructSpan1::from_raw_1based(cursor, left_end)
                    && rem.len_u16() >= min_len
                {
                    out.push(rem);
                }
            }
            if tm_e >= sp_end || tm_e == u16::MAX {
                exhausted = true;
                break;
            }
            cursor = tm_e.saturating_add(1);
        }
        if !exhausted
            && cursor <= sp_end
            && let Some(rem) = ConstructSpan1::from_raw_1based(cursor, sp_end)
            && rem.len_u16() >= min_len
        {
            out.push(rem);
        }
    }
    out
}

fn append_long_unmodeled_3d_spans_obs(
    chain: &ChainViabilityDto,
    tm_spans: &[ConstructSpan1],
    out: &mut DiagnosticSink,
) {
    if chain.surface_audit.is_none() {
        return;
    }
    let long_spans = filter_long_non_tm_unmodeled_3d_spans(
        &chain.unmodeled_3d_spans,
        tm_spans,
        LONG_UNMODELED_3D_MIN_LEN_AA,
    );
    if long_spans.is_empty() {
        return;
    }
    let total_aa: usize = long_spans.iter().map(|sp| usize::from(sp.len_u16())).sum();
    let preview = format_capped_preview(&long_spans, 4, |buf, sp| {
        let _ = write!(
            buf,
            "aa {}..={} ({} aa)",
            sp.start_1based(),
            sp.end_1based(),
            sp.len_u16()
        );
    });
    let count = long_spans.len();
    out.emit_observation(AuditObservationDto::for_chain(
        chain.chain_id,
        long_spans,
        AuditObservationCode::LongUnmodeledOrDisordered3d,
        format!(
            "{count} long unmodeled or disordered 3D segment(s) >= {LONG_UNMODELED_3D_MIN_LEN_AA} aa observed ({total_aa} aa total: {preview}); missing template coordinates or low-pLDDT disordered regions may increase proteolytic susceptibility or reduce crystallization propensity.",
        ),
    ));
}

fn append_nmr_bound_state_afdb_idp_obs(
    chain: &ChainViabilityDto,
    idp: Option<crate::structural_model::NmrBoundStateAfdbIdpSummary>,
    out: &mut DiagnosticSink,
) {
    let Some(summary) = idp else {
        return;
    };
    let tpl = chain
        .surface_audit
        .as_ref()
        .and_then(|s| s.template_accession.as_deref())
        .or(chain.primary_template.as_deref())
        .unwrap_or("NMR template");
    out.emit_observation(AuditObservationDto::for_chain(
        chain.chain_id,
        Vec::new(),
        AuditObservationCode::LongUnmodeledOrDisordered3d,
        format!(
            "Experimental NMR / bound-state template ({tpl}) induces folding on a predicted monomeric intrinsically disordered protein (unbound AFDB model mean pLDDT {}, {}% of {} aligned residues with pLDDT < 70); in solution without micelles/membranes or binding partners the construct is predominantly disordered.",
            summary.mean_plddt, summary.disordered_pct, summary.total_aligned_aa,
        ),
    ));
}

fn append_truncated_globular_domain_conflict(
    chain: &ChainViabilityDto,
    completeness: crate::chain_eval::DomainCompleteness,
    severed_pfam_label: Option<&str>,
    out: &mut DiagnosticSink,
) {
    if !completeness.is_severe_globular_truncation() {
        return;
    }
    let tpl_label = chain
        .surface_audit
        .as_ref()
        .and_then(|s| s.template_accession.as_deref())
        .or(chain.primary_template.as_deref())
        .filter(|s| !s.is_empty());
    let detail = match completeness {
        crate::chain_eval::DomainCompleteness::TruncatedPdom {
            mapped_aa,
            family_p10_aa,
            family_p50_aa,
            ..
        } => {
            let fam = severed_pfam_label
                .or(tpl_label)
                .unwrap_or("canonical globular domain");
            format!(
                "Globular domain '{fam}' is severely truncated ({mapped_aa} aa retained vs. {family_p50_aa} aa family median, p10 = {family_p10_aa} aa); severed globular cores expose hydrophobic interior surfaces and fail to fold autonomously."
            )
        }
        crate::chain_eval::DomainCompleteness::InteriorSseDeletion {
            deleted_ss_aa,
            deleted_run_aa,
        } => {
            let tpl = tpl_label.unwrap_or("structural template");
            format!(
                "Globular domain in template '{tpl}' has an interior secondary-structure deletion ({deleted_ss_aa} helix/strand core residue(s) removed across a {deleted_run_aa}-aa unaligned deletion); internal structural core excisions disrupt fold topology and stability."
            )
        }
        crate::chain_eval::DomainCompleteness::TruncatedTemplateFallback {
            retained_aa,
            domain_aa,
        } => {
            let tpl = tpl_label.unwrap_or("structural template");
            format!(
                "Globular domain in template '{tpl}' is truncated ({retained_aa}/{domain_aa} aa retained); partial globular domains lack a closed hydrophobic core and risk misfolding or aggregation."
            )
        }
        crate::chain_eval::DomainCompleteness::Complete
        | crate::chain_eval::DomainCompleteness::NotApplicable => return,
    };
    let span = ConstructSpan1::from_raw_1based(1, u16::try_from(chain.seq_len).unwrap_or(u16::MAX));
    out.emit_conflict(AuditConflictDto::for_chain_span(
        chain.chain_id,
        span,
        AuditConflictCode::TruncatedGlobularDomain,
        detail,
    ));
}

fn append_excised_disulfide_partner_conflict(
    chain: &ChainViabilityDto,
    excised_partners: &[crate::structural_model::ExcisedDisulfidePartnerEntry],
    out: &mut DiagnosticSink,
) {
    use pvault_3d::BrokenDisulfideCause;

    if excised_partners.is_empty() {
        return;
    }
    let spans: Vec<ConstructSpan1> = excised_partners
        .iter()
        .filter_map(|e| ConstructSpan1::try_new(e.construct_cys_1based, e.construct_cys_1based))
        .collect();
    let has_excised = excised_partners
        .iter()
        .any(|e| e.cause == BrokenDisulfideCause::ExcisedByTruncation);
    let has_mutated = excised_partners
        .iter()
        .any(|e| e.cause == BrokenDisulfideCause::MutatedToNonCys);
    let cause_phrase = match (has_excised, has_mutated) {
        (true, true) => "due to construct truncation/deletion and substitution",
        (false, true) => "via substitution",
        _ => "due to construct truncation/deletion",
    };
    let preview = format_capped_preview(excised_partners, 4, |buf, entry| {
        let mut_clause = match (entry.cause, entry.mutant_residue) {
            (BrokenDisulfideCause::MutatedToNonCys, Some(res)) => {
                format!(" mutated to {}", res.to_char())
            }
            (BrokenDisulfideCause::MutatedToNonCys, None) => " mutated to non-Cys".to_owned(),
            (BrokenDisulfideCause::ExcisedByTruncation, _) => String::new(),
        };
        if entry.cause == BrokenDisulfideCause::MutatedToNonCys
            && let Some(partner_pos1) = entry.construct_partner_pos1
        {
            let tpl_clause = if entry.template_accession.is_empty() {
                format!("template Cys{}", entry.template_partner_atom_1based)
            } else {
                format!(
                    "template Cys{} in {}",
                    entry.template_partner_atom_1based, entry.template_accession
                )
            };
            let _ = write!(
                buf,
                "Cys{} (native partner construct Cys{} [{tpl_clause}]{mut_clause})",
                entry.construct_cys_1based.get(),
                partner_pos1.get(),
            );
        } else {
            let tpl_suffix = if entry.template_accession.is_empty() {
                String::new()
            } else {
                format!(" in {}", entry.template_accession)
            };
            let _ = write!(
                buf,
                "Cys{} (native partner Cys{}{mut_clause}{tpl_suffix})",
                entry.construct_cys_1based.get(),
                entry.template_partner_atom_1based,
            );
        }
    });
    out.emit_conflict(AuditConflictDto::for_chain(
        chain.chain_id,
        spans,
        AuditConflictCode::ExcisedDisulfidePartner,
        format!(
            "{} modeled cysteine(s) lost their covalent native 3D disulfide partner {cause_phrase} ({preview}); orphaned structural thiol(s) risk misfolding and intermolecular disulfide scrambling.",
            excised_partners.len(),
        ),
    ));
}

fn append_excised_metal_or_catalytic_site_conflict(
    chain: &ChainViabilityDto,
    entries: &[crate::chain_eval::excised_active_site::ExcisedActiveSiteEntry],
    out: &mut DiagnosticSink,
) {
    use crate::chain_eval::excised_active_site::ExcisedActiveSiteKind;
    if entries.is_empty() {
        return;
    }
    let hard_entries: Vec<&_> = entries
        .iter()
        .filter(|e| e.kind.is_hard_excision_conflict())
        .collect();
    if !hard_entries.is_empty() {
        let mut spans: Vec<ConstructSpan1> = Vec::new();
        for entry in &hard_entries {
            spans.extend_from_slice(&entry.spans);
        }
        let preview = format_capped_preview(&hard_entries, 4, |buf, entry| match entry.kind {
            ExcisedActiveSiteKind::HoloMetalSite => {
                let _ = write!(
                    buf,
                    "{} metal site in {} ({}/{} template donors retained)",
                    entry.site_label,
                    entry.template_accession,
                    entry.retained_donors,
                    entry.total_donors
                );
            }
            ExcisedActiveSiteKind::HoloProstheticCofactor => {
                let _ = write!(
                    buf,
                    "{} prosthetic cofactor pocket in {} ({}/{} pocket contacts retained)",
                    entry.site_label,
                    entry.template_accession,
                    entry.retained_donors,
                    entry.total_donors
                );
            }
            ExcisedActiveSiteKind::CatalyticMotif => {
                let _ = write!(
                    buf,
                    "catalytic motif {} in {} ({}/{} residues retained)",
                    entry.site_label,
                    entry.template_accession,
                    entry.retained_donors,
                    entry.total_donors
                );
            }
            ExcisedActiveSiteKind::CatalyticLigandContact => {}
        });
        out.emit_conflict(AuditConflictDto::for_chain(
            chain.chain_id,
            spans,
            AuditConflictCode::ExcisedMetalOrCatalyticSite,
            format!(
                "{} 3D-verified metal-coordinating or catalytic active site(s) disrupted/excised relative to the matched experimental template ({preview}); active-site loss abolishes native metal binding or catalysis.",
                hard_entries.len(),
            ),
        ));
    }

    let ligand_entries: Vec<&_> = entries
        .iter()
        .filter(|e| e.kind.is_ligand_contact_disruption())
        .collect();
    if !ligand_entries.is_empty() {
        let mut spans: Vec<ConstructSpan1> = Vec::new();
        for entry in &ligand_entries {
            spans.extend_from_slice(&entry.spans);
        }
        let preview = format_capped_preview(&ligand_entries, 4, |buf, entry| {
            let _ = write!(
                buf,
                "{} ligand pocket in {} ({}/{} template contacts retained)",
                entry.site_label,
                entry.template_accession,
                entry.retained_donors,
                entry.total_donors
            );
        });
        out.emit_observation(AuditObservationDto::for_chain(
            chain.chain_id,
            spans,
            AuditObservationCode::LigandContactDisrupted,
            format!(
                "{} primary-template catalytic ligand/nucleotide contact site(s) mutated or truncated relative to the matched experimental template ({preview}).",
                ligand_entries.len(),
            ),
        ));
    }
}

fn append_chain_3d_surface_diagnostics(
    slice: &AuditedSlice<'_>,
    view: &AuditedSurfaceCysView<'_>,
    out: &mut DiagnosticSink,
) {
    let chain = slice.chain;
    let policy = slice.policy;
    if view.disulfide_in_cytosolic_actionable {
        append_disulfide_in_cytosolic_diagnostic(
            chain,
            policy.effective_host,
            slice.biology,
            view.structural_disulfide_pairs,
            (
                view.structural_ss,
                view.counts.interchain_disulfide_cys,
                view.catalytic_cxxc_pairs,
            ),
            out,
        );
    }
    let has_excised_disulfide_partner = !view.excised_disulfide_partners.is_empty();
    if has_excised_disulfide_partner {
        append_excised_disulfide_partner_conflict(chain, view.excised_disulfide_partners, out);
    }
    let unmodeled_odd_cys =
        append_unmodeled_odd_cys_secreted_diagnostic(slice, view.unmodeled_secreted_cys_guard, out);
    append_long_unmodeled_3d_spans_obs(chain, slice.tm_spans, out);
    append_nmr_bound_state_afdb_idp_obs(chain, slice.nmr_afdb_idp_summary, out);
    append_multidomain_composite_projection_obs(chain, chain.surface_audit.as_ref(), out);
    if view.sidechain_guard.is_guarded() {
        append_low_res_sidechain_surface_skipped(slice, view, out);
    } else if !(view.disulfide_in_cytosolic_actionable
        || has_excised_disulfide_partner
        || unmodeled_odd_cys)
    {
        append_multimer_interchain_disulfide_skipped(
            slice,
            view.counts,
            view.interchain_disulfide_coverage,
            out,
        );
    }
}

fn append_low_res_sidechain_surface_skipped(
    slice: &AuditedSlice<'_>,
    view: &AuditedSurfaceCysView<'_>,
    out: &mut DiagnosticSink,
) {
    let SidechainGuardState::LowResGuarded {
        scope,
        abstained_free_cys,
        worst_res_x100,
    } = view.sidechain_guard
    else {
        return;
    };
    let floor = crate::structural_model::LOW_RESOLUTION_SIDECHAIN_GUARD_A;
    let res_clause = worst_res_x100.map_or_else(
        || format!("> {floor:.2} Å"),
        |rx100| {
            format!(
                "{:.2} Å (> {floor:.2} Å sidechain resolution floor)",
                f32::from(rx100.get()) / 100.0
            )
        },
    );
    let scope_clause = match scope {
        LowResGuardScope::AllDomains => {
            format!("Low-resolution experimental template ({res_clause})")
        }
        LowResGuardScope::PartialComposite => {
            format!(
                "Composite 3D model includes a low-resolution experimental domain ({res_clause})"
            )
        }
    };
    let multimer_clause = if view.interchain_disulfide_coverage
        == InterchainDisulfideCoverage::MultimerNoCoComplexTemplate
        && view.counts.disulfide_pairs_total == 0
        && view.counts.interchain_disulfide_cys == 0
        && requires_interchain_disulfide_verification(slice.policy.intent)
    {
        "; inter-chain 3D disulfides also unverified (multimer partner chains lack a shared 3D co-complex template)"
    } else {
        ""
    };
    out.emit_skipped_chain(
        slice.chain.chain_id,
        AuditSkippedCode::Surface3dSkipped,
        format!(
            "{scope_clause}: sidechain rotamers are unresolved (Pintilie et al. 2020); 3D free-thiol solvent-exposure classification skipped ({abstained_free_cys} modeled free Cys abstained; backbone coordinates and unmodeled spans preserved){multimer_clause}."
        ),
    );
}

fn append_unaudited_segments_obs(
    slice: &AuditedSlice<'_>,
    unaudited_segments: &[ConstructSpan1],
    out: &mut DiagnosticSink,
) {
    for &seg in unaudited_segments {
        out.emit_observation(AuditObservationDto::for_chain_span(
            slice.chain.chain_id,
            Some(seg),
            AuditObservationCode::UnauditedUnalignedSegment,
            format!(
                "Unaligned non-tag segment aa {}..={} ({} aa) was not covered by any homologous clade alignment in the active vault and was not audited for evolutionary fitness.",
                seg.start_1based(),
                seg.end_1based(),
                seg.len_u16(),
            ),
        ));
    }
}

fn append_unrelated_explicit_pin_diagnostics(
    chain_id: u32,
    mismatch: &crate::search_seed::ExplicitClusterPinMismatch,
    out: &mut DiagnosticSink,
) {
    let fam_clause = mismatch
        .family_name
        .as_deref()
        .map_or_else(String::new, |f| format!(" ('{f}')"));
    out.emit_observation(AuditObservationDto::for_chain(
        chain_id,
        Vec::new(),
        AuditObservationCode::ClusterHomologyMismatch,
        format!(
            "Explicitly pinned cluster #{}{fam_clause} has no significant sequence homology to the submitted construct ({} aligned column(s), {}% aligned identity); cluster-scoped epistasis and fitness were abstained.",
            mismatch.cluster_id.get(),
            mismatch.aligned_cols,
            mismatch.aligned_pct_id,
        ),
    ));
}

fn append_no_cluster_and_novel_fold_diagnostics(
    slice: &AuditedSlice<'_>,
    out: &mut DiagnosticSink,
) {
    let chain = slice.chain;
    if slice.chain_kind == EvaluatedChainKind::ShortPeptide1d {
        out.emit_skipped_chain(
            chain.chain_id,
            AuditSkippedCode::ShortPeptideHomologySkipped,
            format!(
                "Short peptide ({} aa < 30 aa): sequence homology search, 3D structural template lookup, and evolutionary epistasis skipped (1D biophysical checks only).",
                chain.seq_len
            ),
        );
        return;
    }
    if matches!(slice.surface_cys_eval, SurfaceCysEval::Skipped) {
        out.emit_observation(AuditObservationDto::for_chain(
            chain.chain_id,
            Vec::new(),
            AuditObservationCode::OrphanUnverifiedNovelFold,
            "Orphan / de novo construct matched neither a 3D structural template nor a homologous evolutionary cluster in the active vault; 3D foldability, cysteine disulfide pairing, and evolutionary fitness are unverified (1D biophysical checks only).".to_owned(),
        ));
    }
}

pub(super) fn append_chain_evolutionary_diagnostics(
    slice: &AuditedSlice<'_>,
    out: &mut DiagnosticSink,
) {
    let chain = slice.chain;
    match slice.clade_outcome {
        CladeEvalOutcome::Audited {
            unaudited_segments, ..
        } => {
            append_unaudited_segments_obs(slice, unaudited_segments, out);
        }
        CladeEvalOutcome::UnrelatedExplicitPin(mismatch) => {
            append_unrelated_explicit_pin_diagnostics(chain.chain_id, mismatch, out);
        }
        CladeEvalOutcome::EmptyWhereFilter => {
            out.emit_observation(AuditObservationDto::for_chain(
                chain.chain_id,
                Vec::new(),
                AuditObservationCode::WhereFilterEmpty,
                "Supplied WHERE / candidate_seqs filter matched 0 sequences in the active vault; homology search and epistasis checks were evaluated against an empty candidate set (Neff = 1.0).".to_owned(),
            ));
        }
        CladeEvalOutcome::NoCluster => {
            append_no_cluster_and_novel_fold_diagnostics(slice, out);
        }
        CladeEvalOutcome::UnalignedMismatch | CladeEvalOutcome::ShallowClade { .. } => {}
    }
    append_chain_fitness_track(slice, out);
    match slice.vep_skip {
        super::VepAuditSkipState::DisabledByFlag => {
            out.emit_skipped_chain(
                chain.chain_id,
                AuditSkippedCode::VepDisabledByFlagSkipped,
                "Neural variant effect prediction (PVVEP) was intentionally disabled via --allow-no-vep (PVAULT_ALLOW_NO_VEP); mutational fitness, batch ranking, and DMS fell back to analytical MSA scoring (3D-only scoring skipped).",
            );
        }
        super::VepAuditSkipState::ExceedsResidueLimit => {
            let vep_label = format_vep_model_label(slice.vep_model_label);
            out.emit_skipped_chain(
                chain.chain_id,
                AuditSkippedCode::VepLengthLimitSkipped,
                format!(
                    "Neural variant effect prediction ({vep_label}) skipped because the construct/template length ({} residues) exceeds the {}-residue PVVEP ceiling (MAX_VEP_SEQ_LEN); fitness and DMS fell back to analytical MSA scoring.",
                    slice.effective_vep_len,
                    pvault_core::biophysics::pvvep::MAX_VEP_SEQ_LEN,
                ),
            );
        }
        super::VepAuditSkipState::ActiveOrNotApplicable => {}
    }
}

fn append_chain_fitness_track(slice: &AuditedSlice<'_>, out: &mut DiagnosticSink) {
    let chain = slice.chain;
    if matches!(slice.fitness_outcome, FitnessEvalOutcome::NotApplicable) {
        if let CladeEvalOutcome::ShallowClade {
            neff,
            aligned_pct_id,
            reason,
            ..
        } = slice.clade_outcome
        {
            append_shallow_clade_fitness_skipped(
                chain,
                CladeEvalOutcome::sanitize_aligned_neff(*neff),
                *aligned_pct_id,
                *reason,
                out,
            );
            return;
        }
        // Plan Section 4: NEVER suppress `EpistasisFitnessSkipped` on 1D/MSA-only orphans,
        // `UnalignedMismatch`, `UnrelatedExplicitPin`, or `EmptyWhereFilter` chains
        // (`!has_resolved_3d_template`); suppress ONLY when `has_resolved_3d_template == true` and
        // `vep_skip != ActiveOrNotApplicable`.
        let suppress_for_3d_vep_skip = slice.has_resolved_3d_template
            && slice.vep_skip != super::VepAuditSkipState::ActiveOrNotApplicable;
        if slice.chain_kind == EvaluatedChainKind::FullProtein
            && matches!(
                slice.clade_outcome,
                CladeEvalOutcome::NoCluster
                    | CladeEvalOutcome::UnalignedMismatch
                    | CladeEvalOutcome::UnrelatedExplicitPin(_)
                    | CladeEvalOutcome::EmptyWhereFilter
            )
            && !suppress_for_3d_vep_skip
        {
            let reason = match slice.clade_outcome {
                CladeEvalOutcome::NoCluster => {
                    "Evolutionary mutational ΔE fitness scoring skipped: no homologous cluster matched in the active vault (orphan/unmatched sequence)."
                }
                CladeEvalOutcome::UnalignedMismatch => {
                    "Evolutionary mutational ΔE fitness scoring skipped: construct sequence did not align onto the matched cluster centroid."
                }
                CladeEvalOutcome::UnrelatedExplicitPin(_) => {
                    "Evolutionary mutational ΔE fitness scoring skipped: explicit cluster pin is unrelated to the construct sequence."
                }
                CladeEvalOutcome::EmptyWhereFilter => {
                    "Evolutionary mutational ΔE fitness scoring skipped: WHERE filter matched 0 candidate sequences."
                }
                CladeEvalOutcome::Audited { .. } | CladeEvalOutcome::ShallowClade { .. } => "",
            };
            if !reason.is_empty() {
                out.emit_skipped_chain(
                    chain.chain_id,
                    AuditSkippedCode::EpistasisFitnessSkipped,
                    reason,
                );
            }
            return;
        }
    }
    append_fitness_outcome_diagnostic(
        chain,
        slice.fitness_outcome,
        slice.vault_depth,
        slice.suite,
        slice.vep_model_label,
        out,
    );
    append_stability_function_tradeoff_diagnostic(
        chain,
        slice.fitness_outcome,
        slice.clade_outcome,
        slice.vep_model_label,
        out,
    );
}

/// Emits `STABILITY_FUNCTION_TRADEOFF` observation whenever apo-backbone 3D structural scoring
/// (`PVVEP` `Struct3dTower`) strongly favors a substitution (`> +0.5`) while Stage 2 internal
/// evolutionary conservation guardrails simultaneously detect an escalated catalytic/ultraconserved
/// defect (`INV-A3-TRADEOFF-DIAG-2`, `INV-DIAG-OFFENDING-SPAN-1`, `INV-W15B-VEP-CITATION-SSOT-7`).
pub(crate) fn append_stability_function_tradeoff_diagnostic(
    chain: &ChainViabilityDto,
    fitness: &FitnessEvalOutcome,
    clade: &CladeEvalOutcome,
    vep_model_label: Option<&str>,
    out: &mut DiagnosticSink,
) {
    let FitnessEvalOutcome::Scored { summary, .. } = fitness else {
        return;
    };
    let Some(signal) = TradeoffStabilitySignal::from_summary(summary) else {
        return;
    };
    let conservation_signal = clade.tradeoff_conservation_signal();
    if !conservation_signal.has_escalated_defect() {
        return;
    }
    let top_span = conservation_signal
        .top_site_1based()
        .and_then(|pos| ConstructSpan1::try_new(pos, pos));
    let vep_label = format_vep_model_label(vep_model_label);
    out.emit_observation(AuditObservationDto::for_chain_span(
        chain.chain_id,
        top_span,
        AuditObservationCode::StabilityFunctionTradeoff,
        format!(
            "3D apo-backbone stability ({vep_label} 3D structural log-odds ΔE_3D = {}) favors this substitution, but evolutionary conservation flags an active-site / conserved-column defect — likely a stability–function tradeoff (catalytic or binding knockout) rather than a beneficial design (Shoichet et al. 1995; Tokuriki & Tawfik 2009).",
            signal.format_ddg()
        ),
    ));
}

fn append_shallow_clade_fitness_skipped(
    chain: &ChainViabilityDto,
    neff: f32,
    aligned_pct_id: f32,
    reason: ShallowCladeReason,
    out: &mut DiagnosticSink,
) {
    let msg = match reason {
        ShallowCladeReason::SingletonOrLowNeff => format!(
            "Mutational ΔE fitness scoring abstained: effective MSA depth Neff = {neff:.1} (<= 1.5 singleton clade threshold; evolutionary epistasis requires homologous sequence depth)."
        ),
        ShallowCladeReason::TwilightZoneShallowClade => format!(
            "Mutational ΔE fitness scoring abstained: low-identity twilight-zone clade match ({aligned_pct_id:.1}% identity < 90.0% parent-reference threshold, aligned Neff = {neff:.1} < {CLADE_MIN_NEFF:.1})."
        ),
        ShallowCladeReason::SyntheticOrEngineeredCluster => {
            "Mutational ΔE evolutionary MSA scoring abstained: matched cluster consists predominantly of synthetic/engineered constructs lacking natural evolutionary clade diversity; routing to 3D PVVEP scoring where available.".to_owned()
        }
    };
    out.emit_skipped_chain(
        chain.chain_id,
        AuditSkippedCode::EpistasisFitnessSkipped,
        msg,
    );
}

fn format_fitness_scope_clause(
    summary: &pvault_core::epistasis::ConstructFitnessSummary,
) -> String {
    let Some(pvault_core::epistasis::FitnessScope::DomainScoped {
        scored_span,
        cargo_coverage_pct,
    }) = summary.fitness_scope
    else {
        return String::new();
    };
    let unscored_note = if summary.unscored_out_of_domain_positions.is_empty() {
        String::new()
    } else {
        let preview =
            format_capped_preview(&summary.unscored_out_of_domain_positions, 4, |buf, p| {
                let _ = write!(buf, "{p}");
            });
        format!(
            "; {} unscored out-of-domain position(s): aa {preview}",
            summary.unscored_out_of_domain_positions.len()
        )
    };
    format!(
        ", domain-scoped aa {}..={} ({cargo_coverage_pct:.1}% cargo{unscored_note})",
        scored_span.start_1based(),
        scored_span.end_1based()
    )
}

fn format_deleterious_fitness_message(
    summary: &pvault_core::epistasis::ConstructFitnessSummary,
    reference: &crate::chain_eval::outcomes::ReferenceAnchor,
    vep_model_label: Option<&str>,
) -> String {
    use crate::chain_eval::outcomes::AnchorAuthority;
    let ref_label = reference.format_score_reference_label();
    let vep_label = format_vep_model_label(vep_model_label);
    let is_3d_only =
        summary.fitness_source == Some(pvault_core::epistasis::FitnessSource::Pvvep3dOnly);
    let (anchor_prefix, method_label, citation) = if is_3d_only {
        let prefix = match reference.authority() {
            AnchorAuthority::ExplicitParent => "Parent-anchored",
            AnchorAuthority::ExplicitCluster | AnchorAuthority::Unanchored => "Template-referenced",
        };
        (prefix, "3D structural fitness", format!("{vep_label} 3D"))
    } else {
        let prefix = match reference.authority() {
            AnchorAuthority::ExplicitParent | AnchorAuthority::ExplicitCluster => "Parent-anchored",
            AnchorAuthority::Unanchored => "Clade-referenced",
        };
        (
            prefix,
            "evolutionary fitness",
            format!("Hopf et al., 2017; {vep_label}"),
        )
    };
    let score_clause = if summary.delta_e_total.is_finite() && summary.delta_e_total < -1.0 {
        format!("ΔE = {:+.2} < -1.00", summary.delta_e_total)
    } else if let Some(struct3d_de) = summary.struct3d_delta_e.filter(|m| {
        m.is_finite()
            && *m < pvault_core::epistasis::MutationalEffectClass::DELETERIOUS_STRUCT3D_BITS
    }) {
        format!(
            "ΔE = {:+.2}, 3D structural log-odds (ΔE_3D = {struct3d_de:+.2} bits) < {:.2}",
            summary.delta_e_total,
            pvault_core::epistasis::MutationalEffectClass::DELETERIOUS_STRUCT3D_BITS
        )
    } else {
        format!(
            "ΔE = {:+.2}, ultraconserved site/deletion defect",
            summary.delta_e_total
        )
    };
    let scope_clause = format_fitness_scope_clause(summary);
    let effect_phrase = match summary.effect_class {
        Some(pvault_core::epistasis::MutationalEffectClass::Destabilizing3d) => {
            "is fold-destabilizing in 3D"
        }
        Some(pvault_core::epistasis::MutationalEffectClass::ActiveSiteDisruption) => {
            "disrupts a catalytic active site or metal-coordinating ligand"
        }
        Some(
            pvault_core::epistasis::MutationalEffectClass::EvolutionarilyIntolerant
            | pvault_core::epistasis::MutationalEffectClass::MsaDisfavoredUnmodeled3d
            | pvault_core::epistasis::MutationalEffectClass::CovalentPtmGap
            | pvault_core::epistasis::MutationalEffectClass::DiscordantMsa3d
            | pvault_core::epistasis::MutationalEffectClass::Unmodeled3d
            | pvault_core::epistasis::MutationalEffectClass::NearlyNeutral
            | pvault_core::epistasis::MutationalEffectClass::Beneficial,
        )
        | None => "is evolutionarily intolerant",
    };
    format!(
        "{anchor_prefix} {method_label} {effect_phrase} ({score_clause}{scope_clause}, {} mutated position(s) vs. {ref_label} at {:.1}% identity; {citation}).",
        summary.mutated_positions, summary.reference_pct_id
    )
}

fn append_destabilizing_fitness_obs(
    chain: &ChainViabilityDto,
    summary: &pvault_core::epistasis::ConstructFitnessSummary,
    reference: &crate::chain_eval::outcomes::ReferenceAnchor,
    vep_model_label: Option<&str>,
    out: &mut DiagnosticSink,
) {
    let msg = format_deleterious_fitness_message(summary, reference, vep_model_label);
    out.emit_observation(AuditObservationDto::for_chain(
        chain.chain_id,
        Vec::new(),
        AuditObservationCode::EvolutionaryFitnessDestabilizing,
        msg,
    ));
}

fn append_active_site_disruption_conflict(
    chain: &ChainViabilityDto,
    summary: &pvault_core::epistasis::ConstructFitnessSummary,
    reference: &crate::chain_eval::outcomes::ReferenceAnchor,
    vep_model_label: Option<&str>,
    out: &mut DiagnosticSink,
) {
    let msg = format_deleterious_fitness_message(summary, reference, vep_model_label);
    out.emit_conflict(AuditConflictDto::for_chain(
        chain.chain_id,
        Vec::new(),
        AuditConflictCode::ActiveSiteDisruption,
        msg,
    ));
}

fn append_parent_mutations_outside_domain_diagnostic(
    chain: &ChainViabilityDto,
    unscored_positions: &[ConstructPos1],
    reference: &crate::chain_eval::outcomes::ReferenceAnchor,
    vault_depth: VaultDepthClass,
    out: &mut DiagnosticSink,
) {
    let ref_label = reference.format_score_reference_label();
    let pos_clause = if unscored_positions.is_empty() {
        "outside the scored domain".to_owned()
    } else {
        let preview = format_capped_preview(unscored_positions, 4, |buf, p| {
            let _ = write!(buf, "{p}");
        });
        format!("aa {preview}")
    };
    let scoring_subject = "Mutational ΔE fitness scoring";
    let scope_note = if vault_depth.is_deep() {
        "Resolved 3D structure template does not cover the mutated site(s)."
    } else {
        "Active vault cluster alignment and 3D template do not cover the mutated site(s)."
    };
    out.emit_skipped_chain(
        chain.chain_id,
        AuditSkippedCode::ParentMutationsOutsideScoredDomainSkipped,
        format!(
            "{scoring_subject} abstained: all {} mutation(s) relative to {ref_label} ({pos_clause}) lie strictly outside the scored alignment/template domain (0 scored in-domain mutations; zero ΔE is omitted rather than reported as nearly neutral). {scope_note}",
            unscored_positions.len()
        ),
    );
}

fn append_unanchored_fitness_skipped(
    chain: &ChainViabilityDto,
    suite: crate::chain_eval::AuditSuiteRequest,
    out: &mut DiagnosticSink,
) {
    let mut hint_opts: Vec<&'static str> = vec!["parent", "cluster_id"];
    if !suite.has_batch() {
        hint_opts.push("construct_seqs");
    }
    if !suite.has_dms() {
        hint_opts.push("scan_mutagenesis_span");
    }
    let last = hint_opts.pop().unwrap_or("cluster_id");
    let hint_list = format!("{}, or {last}", hint_opts.join(", "));
    out.emit_skipped_chain(
        chain.chain_id,
        AuditSkippedCode::EpistasisFitnessSkipped,
        format!(
            "Mutational ΔE fitness scoring abstained: requires an explicit reference parent or cluster_id (unanchored sequences are audited for 1D physics, topology, leaders/tags, cofactors, and structural homolog templates only; differences vs. auto-matched homologs are not scored as mutations; use {hint_list})."
        ),
    );
}

fn format_low_aligned_identity_abstain_message(
    aligned_pct_id: f32,
    reference: &crate::chain_eval::outcomes::ReferenceAnchor,
) -> String {
    let ref_label = reference.format_score_reference_label();
    let parent_hint = match reference {
        ReferenceAnchor::AutoClusterCentroid { .. }
        | ReferenceAnchor::ExactVaultMember { .. }
        | ReferenceAnchor::MatchedClusterMember { .. } => {
            " Pass an explicit `parent` accession or sequence to anchor mutational fitness and 3D template selection onto a known wild-type reference."
        }
        ReferenceAnchor::ExplicitParent { .. }
        | ReferenceAnchor::ExplicitClusterCentroid { .. } => "",
    };
    format!(
        "Mutational ΔE fitness scoring abstained: aligned identity to {ref_label} is {aligned_pct_id:.1}% (< 90.0% parent-reference threshold; natural ortholog divergence is not scored as engineered point mutations).{parent_hint}"
    )
}

fn format_explicit_parent_mismatch_message(
    kind: &crate::chain_eval::outcomes::ExplicitParentMismatchKind,
) -> String {
    use crate::chain_eval::outcomes::ExplicitParentMismatchKind;
    match kind {
        ExplicitParentMismatchKind::LowAlignedIdentity {
            aligned_pct_id,
            reference,
        } => format_low_aligned_identity_abstain_message(*aligned_pct_id, reference),
        ExplicitParentMismatchKind::PairwiseLowIdentity {
            parent_label,
            pct_id,
        } => {
            let trimmed = parent_label.trim();
            let ref_desc = if trimmed.is_empty() {
                "explicit parent".to_owned()
            } else {
                format!("parent '{trimmed}'")
            };
            format!(
                "Mutational ΔE fitness scoring abstained: aligned identity to {ref_desc} is {pct_id:.1}% (< 90.0% parent-reference threshold; explicit parent does not share sufficient homology with the submitted construct)."
            )
        }
        ExplicitParentMismatchKind::PairwiseLowOverlap {
            parent_label,
            aligned,
            min_len,
            min_aligned_cols,
            pct_id,
        } => {
            let trimmed = parent_label.trim();
            let ref_desc = if trimmed.is_empty() {
                "explicit parent".to_owned()
            } else {
                format!("parent '{trimmed}'")
            };
            let cov_pct = if *min_len == 0 {
                0.0
            } else {
                f32::from(u16::try_from(*aligned).unwrap_or(u16::MAX)) * 100.0
                    / f32::from(u16::try_from(*min_len).unwrap_or(u16::MAX))
            };
            format!(
                "Mutational ΔE fitness scoring abstained: homologous alignment overlap to {ref_desc} covers only {aligned}/{min_len} aa ({cov_pct:.1}%, below the 50.0% / {min_aligned_cols}-aa parent-homology overlap floor; aligned identity {pct_id:.1}%)."
            )
        }
    }
}

struct ScoredFitnessDiagCtx<'a> {
    summary: &'a pvault_core::epistasis::ConstructFitnessSummary,
    verdict: FitnessVerdict,
    reference: &'a ReferenceAnchor,
    evo_fallback_skip: Option<&'a crate::chain_eval::outcomes::EvoTo3dFallbackReason>,
    vep_model_label: Option<&'a str>,
}

fn append_scored_fitness_outcome_diagnostic(
    chain: &ChainViabilityDto,
    ctx: &ScoredFitnessDiagCtx<'_>,
    out: &mut DiagnosticSink,
) {
    use crate::chain_eval::outcomes::AnchorAuthority;
    use pvault_core::epistasis::MutationalEffectClass;

    if ctx.verdict == FitnessVerdict::DeleteriousWarning
        && ctx
            .summary
            .effect_class
            .is_some_and(MutationalEffectClass::is_deleterious)
    {
        if ctx.summary.effect_class == Some(MutationalEffectClass::ActiveSiteDisruption)
            && matches!(
                ctx.reference.authority(),
                AnchorAuthority::ExplicitParent | AnchorAuthority::ExplicitCluster
            )
        {
            append_active_site_disruption_conflict(
                chain,
                ctx.summary,
                ctx.reference,
                ctx.vep_model_label,
                out,
            );
        } else {
            append_destabilizing_fitness_obs(
                chain,
                ctx.summary,
                ctx.reference,
                ctx.vep_model_label,
                out,
            );
        }
    } else if ctx.summary.effect_class == Some(MutationalEffectClass::CovalentPtmGap) {
        let ref_label = ctx.reference.format_score_reference_label();
        let vep_label = format_vep_model_label(ctx.vep_model_label);
        out.emit_skipped_chain(
            chain.chain_id,
            AuditSkippedCode::EpistasisFitnessSkipped,
            format!(
                "3D structural fitness ({vep_label}) abstained on mutated covalent PTM chromophore backbone gap relative to {ref_label} (effect_class = covalent_ptm_gap; experimental PDB coordinates omit post-translationally cyclized chromophore backbone atoms, so 3D fold stability at this site cannot be scored without specialized PTM modeling)."
            ),
        );
    }
    if let Some(reason) = ctx.evo_fallback_skip {
        let detail = match reason {
            crate::chain_eval::outcomes::EvoTo3dFallbackReason::LowAlignedIdentity {
                aligned_pct_id,
                ref_label,
            } => format!(
                "Evolutionary MSA ΔE scoring abstained despite deep clade homology (aligned identity to {ref_label} is {aligned_pct_id:.1}% < 90.0%); mutational fitness fell back to 3D-only structural stability (pvvep_3d_only)."
            ),
            crate::chain_eval::outcomes::EvoTo3dFallbackReason::LowAlignedCoverage {
                aligned_cov_pct,
                ref_label,
            } => format!(
                "Evolutionary MSA ΔE scoring abstained despite deep clade homology (aligned mature-cargo coverage to {ref_label} is {aligned_cov_pct:.1}% < 75.0%); mutational fitness fell back to 3D-only structural stability (pvvep_3d_only)."
            ),
        };
        out.emit_skipped_chain(
            chain.chain_id,
            AuditSkippedCode::EpistasisFitnessSkipped,
            detail,
        );
    }
}

pub(crate) fn append_fitness_outcome_diagnostic(
    chain: &ChainViabilityDto,
    fitness: &FitnessEvalOutcome,
    vault_depth: VaultDepthClass,
    suite: crate::chain_eval::AuditSuiteRequest,
    vep_model_label: Option<&str>,
    out: &mut DiagnosticSink,
) {
    match fitness {
        FitnessEvalOutcome::Scored {
            summary,
            verdict,
            reference,
            evo_fallback_skip,
            ..
        } => append_scored_fitness_outcome_diagnostic(
            chain,
            &ScoredFitnessDiagCtx {
                summary,
                verdict: *verdict,
                reference,
                evo_fallback_skip: evo_fallback_skip.as_ref(),
                vep_model_label,
            },
            out,
        ),
        FitnessEvalOutcome::ExplicitParentMismatch(kind) => {
            let msg = format_explicit_parent_mismatch_message(kind);
            out.emit_observation(AuditObservationDto::for_chain(
                chain.chain_id,
                Vec::new(),
                AuditObservationCode::ParentHomologyMismatch,
                msg,
            ));
        }
        FitnessEvalOutcome::NotApplicable => {}
        FitnessEvalOutcome::AbstainedShallowClade {
            neff,
            aligned_pct_id,
            reason,
        } => {
            append_shallow_clade_fitness_skipped(chain, *neff, *aligned_pct_id, *reason, out);
        }
        FitnessEvalOutcome::AbstainedLowIdentity {
            aligned_pct_id,
            reference,
        } => {
            out.emit_skipped_chain(
                chain.chain_id,
                AuditSkippedCode::EpistasisFitnessSkipped,
                format_low_aligned_identity_abstain_message(*aligned_pct_id, reference),
            );
        }
        FitnessEvalOutcome::AbstainedLowCoverage {
            aligned_cov_pct,
            reference,
        } => {
            let ref_label = reference.format_coverage_centroid_label();
            out.emit_skipped_chain(
                chain.chain_id,
                AuditSkippedCode::EpistasisFitnessSkipped,
                format!(
                    "Mutational ΔE fitness scoring abstained: aligned mature-cargo coverage to {ref_label} is {aligned_cov_pct:.1}% (< 75.0% mature-cargo coverage threshold; partial-domain or chimera alignments are not scored as whole-construct ΔE)."
                ),
            );
        }
        FitnessEvalOutcome::AbstainedUnanchored => {
            append_unanchored_fitness_skipped(chain, suite, out);
        }
        FitnessEvalOutcome::AbstainedParentMutationsOutsideDomain {
            unscored_positions,
            reference,
        } => {
            append_parent_mutations_outside_domain_diagnostic(
                chain,
                unscored_positions,
                reference,
                vault_depth,
                out,
            );
        }
        FitnessEvalOutcome::AbstainedTruncatedDomain {
            omitted_n_aa,
            omitted_c_aa,
            severed_globular_domain,
            excised_active_site_count,
            reference,
        } => {
            append_truncated_domain_fitness_skipped(
                chain,
                *omitted_n_aa,
                *omitted_c_aa,
                *severed_globular_domain,
                *excised_active_site_count,
                reference,
                out,
            );
        }
    }
}

fn append_truncated_domain_fitness_skipped(
    chain: &ChainViabilityDto,
    omitted_n_aa: u16,
    omitted_c_aa: u16,
    severed_globular_domain: bool,
    excised_active_site_count: u16,
    reference: &crate::chain_eval::outcomes::ReferenceAnchor,
    out: &mut DiagnosticSink,
) {
    let ref_label = reference.format_score_reference_label();
    let crop_desc = match (omitted_n_aa > 0, omitted_c_aa > 0) {
        (true, true) => format!("{omitted_n_aa} N-terminal and {omitted_c_aa} C-terminal aa"),
        (true, false) => format!("{omitted_n_aa} N-terminal aa"),
        (false, true) => format!("{omitted_c_aa} C-terminal aa"),
        (false, false) => ">= 30 terminal aa".to_owned(),
    };
    let cause_desc = match (severed_globular_domain, excised_active_site_count > 0) {
        (true, true) => format!(
            "severs a globular domain (TRUNCATED_GLOBULAR_DOMAIN) and excises {excised_active_site_count} metal/catalytic active site(s) (EXCISED_METAL_OR_CATALYTIC_SITE)"
        ),
        (true, false) => "severs a globular domain (TRUNCATED_GLOBULAR_DOMAIN)".to_owned(),
        (false, true) => format!(
            "excises {excised_active_site_count} metal/catalytic active site(s) (EXCISED_METAL_OR_CATALYTIC_SITE)"
        ),
        (false, false) => "disrupts native domain integrity".to_owned(),
    };
    out.emit_skipped_chain(
        chain.chain_id,
        AuditSkippedCode::EpistasisFitnessSkipped,
        format!(
            "Mutational ΔE fitness scoring abstained against {ref_label}: construct omits {crop_desc} relative to the parent and {cause_desc}; glocal ΔE scoring over the surviving stub is withheld to avoid a misleading nearly-neutral score on a severely truncated construct."
        ),
    );
}

#[cfg(test)]
mod unit_tests {
    use super::*;
    use crate::chain_eval::TradeoffConservationSignal;
    use crate::chain_eval::outcomes::ReferenceAnchor;
    use crate::dto::{ChainViabilityDto, EvidenceCoverageDto};
    use pvault_core::epistasis::{
        ConstructFitnessSummary, EffectClassStructuralGuards, FitnessSource, MutationalEffectClass,
    };
    use pvault_core::types::ConstructPos1;

    #[test]
    fn struct3d_diagnostics_label_structural_log_odds_never_ddg() {
        let chain = ChainViabilityDto::new_stub(
            1,
            None,
            "test_chain".to_owned(),
            120,
            EvidenceCoverageDto::default(),
        );
        let summary_tradeoff = ConstructFitnessSummary {
            mutated_positions: 1,
            delta_e_total: -0.25,
            struct3d_delta_e: Some(1.57),
            fitness_source: Some(FitnessSource::PvvepDual3dEvo),
            ..ConstructFitnessSummary::default()
        };
        let fitness_tradeoff = FitnessEvalOutcome::Scored {
            summary: Box::new(summary_tradeoff),
            verdict: FitnessVerdict::NeutralOrBeneficial,
            reference: ReferenceAnchor::ExplicitParent {
                label: "WT_REF".to_owned(),
            },
            aligned_cols_in_mature: 120,
            unblended_msa_indep: None,
            unblended_msa_total: None,
            stage2_guards: EffectClassStructuralGuards::EMPTY,
            evo_fallback_skip: None,
        };
        let clade = CladeEvalOutcome::Audited {
            cluster_homologs: 64,
            neff: 32.0,
            aligned_pct_id: 99.0,
            aligned_span: None,
            unaudited_segments: Vec::new(),
            tradeoff_signal: TradeoffConservationSignal::EscalatedDefect {
                top_site_1based: ConstructPos1::new(42),
            },
        };
        let mut sink = DiagnosticSink::new();
        append_stability_function_tradeoff_diagnostic(
            &chain,
            &fitness_tradeoff,
            &clade,
            None,
            &mut sink,
        );
        let emissions = sink.into_emissions();
        let obs = emissions
            .iter()
            .filter_map(|e| e.as_observation())
            .find(|o| o.code == AuditObservationCode::StabilityFunctionTradeoff)
            .expect("STABILITY_FUNCTION_TRADEOFF observation");
        assert!(
            obs.message
                .contains("3D structural log-odds ΔE_3D = +1.57 bits")
                && !obs.message.contains("3D ΔΔG"),
            "unexpected tradeoff message: {}",
            obs.message
        );

        let summary_destab = ConstructFitnessSummary {
            mutated_positions: 1,
            delta_e_total: -0.40,
            struct3d_delta_e: Some(-1.85),
            fitness_source: Some(FitnessSource::PvvepDual3dEvo),
            effect_class: Some(MutationalEffectClass::Destabilizing3d),
            ..ConstructFitnessSummary::default()
        };
        let mut sink2 = DiagnosticSink::new();
        append_destabilizing_fitness_obs(
            &chain,
            &summary_destab,
            &ReferenceAnchor::ExplicitParent {
                label: "WT_REF".to_owned(),
            },
            None,
            &mut sink2,
        );
        let emissions2 = sink2.into_emissions();
        let obs2 = emissions2
            .iter()
            .find_map(|e| e.as_observation())
            .expect("destabilizing fitness observation");
        assert!(
            obs2.message
                .contains("3D structural log-odds (ΔE_3D = -1.85 bits) < -1.44")
                && !obs2.message.contains("3D ΔΔG"),
            "unexpected destabilizing message: {}",
            obs2.message
        );
    }
}
