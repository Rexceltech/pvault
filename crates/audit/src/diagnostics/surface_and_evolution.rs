//! Factual 3D Disulfide/Surface & Evolutionary Fitness Diagnostic Builders
//! (`pvault_audit::diagnostics::surface_and_evolution`).

use super::sink::DiagnosticSink;
use super::{
    AuditIssueCode, AuditPassCode, AuditSkippedCode, AuditedSlice, PreviewOverflow,
    format_capped_preview, format_capped_preview_with_policy,
};
use crate::chain_eval::outcomes::DisulfideCytosolicActionPolicy;
use crate::chain_eval::{
    ChainBiologyClass, CladeEvalOutcome, EvaluatedChainKind, FitnessEvalOutcome, FitnessVerdict,
    InterchainDisulfideCoverage, ShallowCladeReason, SpCleavedCysAdjustment, SurfaceCysEval,
    TradeoffStabilitySignal, UnmodeledSecretedCysGuard, VaultDepthClass,
    requires_interchain_disulfide_verification,
};
use crate::dto::{
    AuditIssueDto, AuditIssueSeverity, ChainSurfaceAuditDto, ChainViabilityDto, DiagnosticAction,
};
use crate::structural_model::{LowResGuardScope, SidechainGuardState};
use crate::surface_and_rescue::CLADE_MIN_NEFF;
use pvault_core::biophysics::{ConstructCompartmentIntent, EffectiveExpressionHost};
use pvault_core::types::{ConstructPos1, ConstructSpan1, StructureSource};
use std::fmt::Write as _;

const EXPLICIT_PARENT_MISMATCH_REMEDIATION: &str = "Supply a homologous wild-type parent matching the submitted construct (>= 90% aligned identity and >= 50% overlap), or omit parent to evaluate against the construct's auto-matched vault cluster.";

const SP_CYS_SOFTENED_NOTE: &str = " [Softened to Info: unmodeled N-terminal cysteine lies in the SignalP-HMM cleavage uncertainty band (0.20 < P_cleaved < 0.50).]";

/// Reconciles an `ODD_CYSTEINE_COUNT_SECRETED` issue with [`SpCleavedCysAdjustment`], downgrading
/// to `Info` or returning `None` (suppressing the issue) when the odd Cys lives inside an
/// uncleaved signal peptide that will be excised upon secretion (`INV-W4B-SP-CYS-ODD-1`).
fn apply_sp_cys_adjustment_to_odd_issue(
    mut issue: AuditIssueDto,
    adj: &SpCleavedCysAdjustment,
) -> Option<AuditIssueDto> {
    match adj {
        SpCleavedCysAdjustment::None => Some(issue),
        SpCleavedCysAdjustment::ExcludeOddSpCleaved => None,
        SpCleavedCysAdjustment::SoftenedAmbiguousSpBand { evidence } => {
            issue.severity = AuditIssueSeverity::Info;
            issue.message.push_str(SP_CYS_SOFTENED_NOTE);
            Some(issue.with_opt_calibrated_evidence(evidence.clone()))
        }
        SpCleavedCysAdjustment::AttachEvidence(ev) => {
            Some(issue.with_calibrated_evidence(ev.clone()))
        }
    }
}

struct AuditedSurfaceCysView<'a> {
    structural_disulfide_pairs: &'a [pvault_3d::DisulfideCysPairDto],
    structural_ss: usize,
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
    match slice.surface_cys_eval {
        SurfaceCysEval::Audited {
            structural_disulfide_pairs,
            structural_disulfide_pairs_count,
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
    let post_sp_cys_count = slice.post_sp_cys_count;
    if post_sp_cys_count % 2 == 1 && intent == ConstructCompartmentIntent::Secreted {
        let base_issue = AuditIssueDto::for_chain(
            chain.chain_id,
            AuditIssueSeverity::Warning,
            None,
            AuditIssueCode::OddCysteineCountSecreted,
            format!(
                "Odd mature cysteine count ({post_sp_cys_count} Cys) under oxidizing Secreted intent leaves at least 1 unpaired thiol."
            ),
        )
        .with_remediation(
            "Odd cysteine count in an oxidizing compartment risks intermolecular disulfide scrambling/dimerization. Verify whether the unpaired Cys is intentional (e.g., interchain partner or site-specific conjugation handle).",
        );
        if let Some(adjusted) =
            apply_sp_cys_adjustment_to_odd_issue(base_issue, slice.sp_cys_adjustment)
        {
            out.emit_issue(adjusted);
        } else if post_sp_cys_count <= 1 && slice.biology.complexity.is_normal() {
            out.emit_pass_chain(chain.chain_id, AuditPassCode::Cysteine1dCountPass);
        }
    } else if post_sp_cys_count <= 1 && slice.biology.complexity.is_normal() {
        out.emit_pass_chain(chain.chain_id, AuditPassCode::Cysteine1dCountPass);
    }
}

fn append_disulfide_in_cytosolic_diagnostic(
    chain: &ChainViabilityDto,
    effective_host: EffectiveExpressionHost,
    biology: ChainBiologyClass,
    structural_pairs: &[pvault_3d::DisulfideCysPairDto],
    (structural_ss, interchain_ss_cys): (usize, usize),
    out: &mut DiagnosticSink,
) {
    let span = structural_pairs.first().and_then(|first_pair| {
        let pair_lo = first_pair.res_i_1based.min(first_pair.res_j_1based);
        let pair_hi = first_pair.res_i_1based.max(first_pair.res_j_1based);
        ConstructSpan1::try_new(pair_lo, pair_hi)
    });
    let cyto_env = if effective_host.is_ecoli() {
        "standard E. coli cytoplasm (trxB+/gor+)"
    } else {
        "reducing eukaryotic cytoplasm (GSH/GSSG redox buffer)"
    };
    let message = if structural_ss > 0 {
        let pairs_preview = format_capped_preview_with_policy(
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
        );
        let inter_clause = if interchain_ss_cys > 0 {
            format!(" plus {interchain_ss_cys} inter-chain disulfide-bonded Cys")
        } else {
            String::new()
        };
        format!(
            "{structural_ss} structural disulfide bridge(s) detected in 3D ({pairs_preview}){inter_clause} under reducing Cytosolic intent; native disulfides will not oxidize in {cyto_env}."
        )
    } else {
        format!(
            "{interchain_ss_cys} inter-chain covalent disulfide-bonded cysteine(s) detected in 3D co-complex under reducing Cytosolic intent; inter-chain disulfides will not oxidize in {cyto_env}."
        )
    };
    let is_ecoli = effective_host.is_ecoli();
    let (remediation, action) = match DisulfideCytosolicActionPolicy::classify(chain, biology) {
        DisulfideCytosolicActionPolicy::SwitchToMembrane => (
            if is_ecoli {
                "Consider switching compartment intent to Membrane (oxidizing membrane expression in detergent/nanodisc) if preserving native disulfides rather than expressing in reducing E. coli cytoplasm."
            } else {
                "Consider switching compartment intent to Membrane (oxidizing eukaryotic membrane expression in detergent/nanodisc) if preserving native disulfides rather than expressing in reducing cytoplasm."
            },
            Some(DiagnosticAction::SwitchIntent(
                ConstructCompartmentIntent::Membrane,
            )),
        ),
        DisulfideCytosolicActionPolicy::SuppressActionMembraneOrOmp => (
            if is_ecoli {
                "Consider an oxidizing cytoplasm strain (SHuffle T7 / Origami trxB-/gor- or CyDisCo) or switching compartment intent to Membrane (detergent/liposome refolding or native membrane expression)."
            } else {
                "Consider switching compartment intent to Membrane (native eukaryotic ER/membrane translocation with detergent/nanodisc solubilization) if native disulfide oxidation is required."
            },
            None,
        ),
        DisulfideCytosolicActionPolicy::SuppressActionCytosolicAuthority => (
            if is_ecoli {
                "Consider an oxidizing cytoplasm strain (SHuffle T7 / Origami trxB-/gor- or CyDisCo co-expression) to form native cytosolic disulfides without mistargeting this intracellular enzyme to the secretory pathway."
            } else {
                "Consider co-expressing a cytosolic sulfhydryl oxidase / isomerase system (e.g., CyDisCo) or oxidizing purified protein in vitro using a controlled GSH/GSSG redox buffer without mistargeting this intracellular enzyme to the secretory pathway."
            },
            None,
        ),
        DisulfideCytosolicActionPolicy::SwitchToSecreted => (
            if is_ecoli {
                "Consider an oxidizing cytoplasm strain (SHuffle / Origami trxB-/gor- or CyDisCo) or periplasmic/Secreted expression if native disulfides are required."
            } else {
                "Consider switching compartment intent to Secreted (oxidizing ER lumen with PDI/Ero1 disulfide catalysis) if native disulfide oxidation is required."
            },
            Some(DiagnosticAction::SwitchIntent(
                ConstructCompartmentIntent::Secreted,
            )),
        ),
    };
    out.emit_issue(
        AuditIssueDto::for_chain(
            chain.chain_id,
            AuditIssueSeverity::Warning,
            span,
            AuditIssueCode::DisulfideInCytosolic,
            message,
        )
        .with_remediation(remediation)
        .with_opt_typed_action(action),
    );
}

fn append_multidomain_composite_projection_info(
    chain: &ChainViabilityDto,
    surf: Option<&ChainSurfaceAuditDto>,
    out: &mut DiagnosticSink,
) {
    let Some(surf) = surf.filter(|s| s.projected_domains.len() >= 2) else {
        return;
    };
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
    out.emit_issue(AuditIssueDto::for_chain(
        chain.chain_id,
        AuditIssueSeverity::Info,
        None,
        AuditIssueCode::MultidomainComposite3dProjection,
        format!(
            "Composite per-domain 3D projection evaluated {} independent domain templates ({summary}); cross-domain linker orientation and inter-domain 3D contacts are unmodeled.",
            surf.projected_domains.len()
        ),
    ));
}

fn append_unmodeled_odd_cys_secreted_diagnostic(
    slice: &AuditedSlice<'_>,
    unmodeled_guard: UnmodeledSecretedCysGuard,
    out: &mut DiagnosticSink,
) -> bool {
    let Some(parity) = slice
        .surface_cys_eval
        .evaluate_unmodeled_odd_cys_parity(slice.policy.intent, slice.post_sp_cys_count)
    else {
        return false;
    };
    let post_sp_cys_count = slice.post_sp_cys_count;
    let accounted_3d_cys = parity.accounted_3d_cys;
    let unmodeled_cys = parity.unmodeled_cys;
    let (severity, message, remediation) = match unmodeled_guard {
        UnmodeledSecretedCysGuard::MonomericIgOrUnmodeledLoop => (
            AuditIssueSeverity::Info,
            format!(
                "Odd unmodeled cysteine parity ({post_sp_cys_count} mature Cys total; {accounted_3d_cys} accounted for in 3D, {unmodeled_cys} in unmodeled monomeric loop or Ig-constant/hinge region) under Secreted intent; quaternary partner pairing is not resolved on a monomeric template."
            ),
            "Verify interchain disulfide pairing or flexible-loop thiol status on a quaternary co-complex model (or non-reducing intact-mass LC-MS).",
        ),
        UnmodeledSecretedCysGuard::None => (
            AuditIssueSeverity::Warning,
            format!(
                "Odd unmodeled cysteine parity ({post_sp_cys_count} mature Cys total; {accounted_3d_cys} accounted for in 3D, {unmodeled_cys} in unmodeled region(s)) under oxidizing Secreted intent leaves at least 1 unpaired thiol."
            ),
            "Verify whether the unpaired cysteine is intentional (e.g., interchain partner or conjugation handle) before expression.",
        ),
    };
    let base_issue = AuditIssueDto::for_chain(
        slice.chain.chain_id,
        severity,
        None,
        AuditIssueCode::OddCysteineCountSecreted,
        message,
    )
    .with_remediation(remediation);
    let Some(adjusted) = apply_sp_cys_adjustment_to_odd_issue(base_issue, slice.sp_cys_adjustment)
    else {
        return false;
    };
    out.emit_issue(adjusted);
    true
}

fn append_surface_3d_pass_or_multimer_skipped(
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
        && requires_interchain_disulfide_verification(slice.policy.intent, slice.biology)
    {
        out.emit_skipped_chain(
            chain.chain_id,
            AuditSkippedCode::Surface3dSkipped,
            format!(
                "Inter-chain 3D disulfide check skipped: multimer partner chains lack a shared 3D co-complex template (intra-chain 3D check observed 0 intra-chain disulfide pair(s){metal_note}, {} buried free Cys; inter-chain disulfides unverified).",
                counts.buried_free
            ),
        );
    } else if slice.structural_regime.is_intact_folded_with_surface() {
        out.emit_pass_chain(chain.chain_id, AuditPassCode::Surface3dAndCysPass);
    }
}

/// Minimum unmodeled/disordered 3D segment length (`>= 50 aa`) emitting factual
/// `Info: LONG_UNMODELED_OR_DISORDERED_3D` (`INV-7`).
const LONG_UNMODELED_3D_MIN_LEN_AA: u16 = 50;

fn append_exposed_free_cysteine_3d_info(
    chain: &ChainViabilityDto,
    counts: SurfaceCysCounts,
    out: &mut DiagnosticSink,
) {
    let Some(surf) = chain.surface_audit.as_ref() else {
        return;
    };
    let total =
        usize::from(surf.exposed_free_cysteines_total_count).max(surf.exposed_free_cysteines.len());
    if total == 0 {
        return;
    }
    let first_span = surf
        .exposed_free_cysteines
        .first()
        .and_then(|c| ConstructSpan1::try_new(c.residue_1based, c.residue_1based));
    let preview = format_capped_preview_with_policy(
        &surf.exposed_free_cysteines,
        6,
        PreviewOverflow::FromTotal(total),
        |buf, c| {
            let _ = write!(buf, "Cys{}", c.residue_1based.get());
        },
    );
    let metal_note = if counts.metal_coordinated_cys > 0 {
        format!(", {} metal-coordinated Cys", counts.metal_coordinated_cys)
    } else {
        String::new()
    };
    out.emit_issue(
        AuditIssueDto::for_chain(
            chain.chain_id,
            AuditIssueSeverity::Info,
            first_span,
            AuditIssueCode::ExposedFreeCysteine3d,
            format!(
                "{total} solvent-exposed free cysteine(s) observed in 3D ({preview}; {} disulfide pair(s){metal_note}, {} buried free Cys); exposed thiols can undergo oxidation, covalent dimerization, or unintended modification depending on redox conditions.",
                counts.disulfide_pairs_total, counts.buried_free,
            ),
        )
        .with_remediation(
            "Verify whether the exposed free thiol(s) are functional, metal/cofactor ligands, or intended conjugation handles, and confirm thiol redox state experimentally (e.g., intact-mass LC-MS or thiol-alkylation assay).",
        ),
    );
}

fn append_long_unmodeled_3d_spans_info(chain: &ChainViabilityDto, out: &mut DiagnosticSink) {
    if chain.surface_audit.is_none() {
        return;
    }
    let long_spans: Vec<ConstructSpan1> = chain
        .unmodeled_3d_spans
        .iter()
        .copied()
        .filter(|sp| sp.len_u16() >= LONG_UNMODELED_3D_MIN_LEN_AA)
        .collect();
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
    out.emit_issue(
        AuditIssueDto::for_chain(
            chain.chain_id,
            AuditIssueSeverity::Info,
            long_spans.first().copied(),
            AuditIssueCode::LongUnmodeledOrDisordered3d,
            format!(
                "{} long unmodeled or disordered 3D segment(s) >= {LONG_UNMODELED_3D_MIN_LEN_AA} aa observed ({total_aa} aa total: {preview}); missing template coordinates or low-pLDDT disordered regions may increase proteolytic susceptibility or reduce crystallization propensity.",
                long_spans.len(),
            ),
        )
        .with_remediation(
            "Verify whether these >= 50 aa unmodeled/disordered regions are functionally required (e.g., regulatory tails, linkers, or binding loops) or consider truncating to folded domain boundaries for structural/biophysical studies.",
        ),
    );
}

fn append_excised_disulfide_partner_warning(
    chain: &ChainViabilityDto,
    excised_partners: &[crate::structural_model::ExcisedDisulfidePartnerEntry],
    out: &mut DiagnosticSink,
) {
    let Some(first) = excised_partners.first() else {
        return;
    };
    let span = ConstructSpan1::try_new(first.construct_cys_1based, first.construct_cys_1based);
    let preview = format_capped_preview(excised_partners, 4, |buf, entry| {
        if entry.template_accession.is_empty() {
            let _ = write!(
                buf,
                "Cys{} (native partner template Cys{})",
                entry.construct_cys_1based.get(),
                entry.template_partner_atom_1based,
            );
        } else {
            let _ = write!(
                buf,
                "Cys{} (native partner template Cys{} in {})",
                entry.construct_cys_1based.get(),
                entry.template_partner_atom_1based,
                entry.template_accession,
            );
        }
    });
    out.emit_issue(
        AuditIssueDto::for_chain(
            chain.chain_id,
            AuditIssueSeverity::Warning,
            span,
            AuditIssueCode::ExcisedDisulfidePartner,
            format!(
                "{} modeled cysteine(s) lost their covalent native 3D disulfide partner due to construct truncation/deletion ({preview}); orphaned structural thiol(s) risk misfolding and intermolecular disulfide scrambling.",
                excised_partners.len(),
            ),
        )
        .with_remediation(
            "Extend the construct to retain the complete disulfide-bonded fold domain, or mutate the orphaned cysteine(s) (e.g., C->S/A) only if structural stability without the native bridge is verified.",
        ),
    );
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
            (view.structural_ss, view.counts.interchain_disulfide_cys),
            out,
        );
    }
    let has_excised_disulfide_partner = !view.excised_disulfide_partners.is_empty();
    if has_excised_disulfide_partner {
        append_excised_disulfide_partner_warning(chain, view.excised_disulfide_partners, out);
    }
    let unmodeled_odd_cys_warn =
        append_unmodeled_odd_cys_secreted_diagnostic(slice, view.unmodeled_secreted_cys_guard, out);
    append_exposed_free_cysteine_3d_info(chain, view.counts, out);
    append_long_unmodeled_3d_spans_info(chain, out);
    append_multidomain_composite_projection_info(chain, chain.surface_audit.as_ref(), out);
    if view.sidechain_guard.is_guarded() {
        append_low_res_sidechain_surface_skipped(slice, view, out);
    } else if !(view.disulfide_in_cytosolic_actionable
        || has_excised_disulfide_partner
        || unmodeled_odd_cys_warn)
    {
        append_surface_3d_pass_or_multimer_skipped(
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
        && requires_interchain_disulfide_verification(slice.policy.intent, slice.biology)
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

fn append_unaudited_segments_info(
    slice: &AuditedSlice<'_>,
    unaudited_segments: &[ConstructSpan1],
    out: &mut DiagnosticSink,
) {
    let deeper_vault_clause = if slice.vault_depth.is_deep() {
        "Submit this segment as an isolated construct if it represents a distinct globular domain."
    } else {
        "Audit this segment against a deeper homologous vault or submit it as an isolated construct if it represents a distinct globular domain."
    };
    for &seg in unaudited_segments {
        out.emit_issue(
            AuditIssueDto::for_chain(
                slice.chain.chain_id,
                AuditIssueSeverity::Info,
                Some(seg),
                AuditIssueCode::UnauditedUnalignedSegment,
                format!(
                    "Unaligned non-tag segment aa {}..={} ({} aa) was not covered by any homologous clade alignment in the active vault and was not audited for evolutionary fitness.",
                    seg.start_1based(),
                    seg.end_1based(),
                    seg.len_u16(),
                ),
            )
            .with_remediation(deeper_vault_clause),
        );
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
    out.emit_issue(
        AuditIssueDto::for_chain(
            chain_id,
            AuditIssueSeverity::Warning,
            None,
            AuditIssueCode::ClusterHomologyMismatch,
            format!(
                "Explicitly pinned cluster #{}{fam_clause} has no significant sequence homology to the submitted construct ({} aligned column(s), {}% aligned identity); cluster-scoped epistasis and fitness were abstained.",
                mismatch.cluster_id.get(),
                mismatch.aligned_cols,
                mismatch.aligned_pct_id,
            ),
        )
        .with_remediation(
            "Omit cluster_id/family to let pvault discover the construct's true homologous cluster automatically, or verify that the pinned cluster belongs to this protein family.",
        ),
    );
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
        let rem = if slice.vault_depth.is_deep() {
            "Predict a 3D structure (e.g., AlphaFold/ESMFold) before wet-lab synthesis."
        } else {
            "Predict a 3D structure (e.g., AlphaFold/ESMFold) or re-audit against a deeper homologous vault before wet-lab synthesis."
        };
        out.emit_issue(
            AuditIssueDto::for_chain(
                chain.chain_id,
                AuditIssueSeverity::Info,
                None,
                AuditIssueCode::OrphanUnverifiedNovelFold,
                "Orphan / de novo construct matched neither a 3D structural template nor a homologous evolutionary cluster in the active vault; 3D foldability, cysteine disulfide pairing, and evolutionary fitness are unverified (1D biophysical checks only).".to_owned(),
            )
            .with_remediation(rem),
        );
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
            append_unaudited_segments_info(slice, unaudited_segments, out);
        }
        CladeEvalOutcome::UnrelatedExplicitPin(mismatch) => {
            append_unrelated_explicit_pin_diagnostics(chain.chain_id, mismatch, out);
        }
        CladeEvalOutcome::EmptyWhereFilter => {
            out.emit_issue(
                AuditIssueDto::for_chain(
                    chain.chain_id,
                    AuditIssueSeverity::Warning,
                    None,
                    AuditIssueCode::WhereFilterEmpty,
                    "Supplied WHERE / candidate_seqs filter matched 0 sequences in the active vault; homology search and epistasis checks were evaluated against an empty candidate set (Neff = 1.0).".to_owned(),
                )
                .with_remediation(
                    "Broaden or remove the WHERE filter predicate so homologous sequences are included in evolutionary epistasis evaluation.",
                ),
            );
        }
        CladeEvalOutcome::NoCluster => {
            append_no_cluster_and_novel_fold_diagnostics(slice, out);
        }
        CladeEvalOutcome::UnalignedMismatch | CladeEvalOutcome::ShallowClade { .. } => {}
    }
    if matches!(
        slice.fitness_outcome,
        FitnessEvalOutcome::ExplicitParentMismatch(_)
    ) || !matches!(slice.clade_outcome, CladeEvalOutcome::EmptyWhereFilter)
    {
        append_chain_fitness_track(slice, out);
    }
    match slice.mpnn_3d_skip {
        super::Mpnn3dAuditSkipState::DisabledByFlagOn3dEval => {
            out.emit_skipped_chain(
                chain.chain_id,
                AuditSkippedCode::Mpnn3dDisabledByFlagSkipped,
                "3D inverse-folding (ProteinMPNN / SolubleMPNN / MembraneMPNN) was intentionally disabled via --allow-no-mpnn (PVAULT_ALLOW_NO_MPNN); 3D fitness and DMS evaluation fell back to 1D/MSA-only scoring.",
            );
        }
        super::Mpnn3dAuditSkipState::ExceedsResidueLimit => {
            out.emit_skipped_chain(
                chain.chain_id,
                AuditSkippedCode::Mpnn3dLengthLimitSkipped,
                format!(
                    "3D inverse-folding (ProteinMPNN / SolubleMPNN / MembraneMPNN) skipped because the resolved 3D template backbone ({} modeled residues) exceeds the {}-residue ProteinMPNN ceiling (MAX_MPNN_RESIDUES); fitness and DMS evaluation fell back to 1D/MSA-only scoring.",
                    slice.primary_3d_atom_len,
                    pvault_3d::mpnn::MAX_MPNN_RESIDUES,
                ),
            );
        }
        super::Mpnn3dAuditSkipState::ActiveOrNotApplicable => {}
    }
}

fn append_chain_fitness_track(slice: &AuditedSlice<'_>, out: &mut DiagnosticSink) {
    let chain = slice.chain;
    if matches!(slice.fitness_outcome, FitnessEvalOutcome::NotApplicable)
        && let CladeEvalOutcome::ShallowClade {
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
    } else {
        append_fitness_outcome_diagnostic(
            chain,
            slice.fitness_outcome,
            slice.clade_outcome.has_confirmed_active_site_defect(),
            slice.vault_depth,
            slice.suite,
            out,
        );
        append_stability_function_tradeoff_diagnostic(
            chain,
            slice.fitness_outcome,
            slice.clade_outcome,
            out,
        );
    }
}

/// Emits `INFO: STABILITY_FUNCTION_TRADEOFF` whenever apo-backbone `ProteinMPNN` strongly favors
/// a substitution (`> +0.5`) while Stage 2 internal evolutionary conservation guardrails
/// simultaneously detect an escalated catalytic/ultraconserved defect (`INV-A3-TRADEOFF-DIAG-2`,
/// `INV-DIAG-OFFENDING-SPAN-1`).
pub(crate) fn append_stability_function_tradeoff_diagnostic(
    chain: &ChainViabilityDto,
    fitness: &FitnessEvalOutcome,
    clade: &CladeEvalOutcome,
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
    out.emit_issue(
        AuditIssueDto::for_chain(
            chain.chain_id,
            AuditIssueSeverity::Info,
            top_span,
            AuditIssueCode::StabilityFunctionTradeoff,
            format!(
                "3D apo-backbone stability (ProteinMPNN ΔΔG = {}) favors this substitution, but evolutionary conservation flags an active-site / conserved-column defect — likely a stability–function tradeoff (catalytic or binding knockout) rather than a beneficial design (Shoichet et al. 1995; Tokuriki & Tawfik 2009).",
                signal.format_ddg()
            ),
        )
        .with_remediation(
            "Verify catalytic or ligand-binding activity experimentally before retaining this substitution, or revert to the conserved wild-type residue.",
        ),
    );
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
            "Mutational ΔE evolutionary MSA scoring abstained: matched cluster consists predominantly of synthetic/engineered constructs lacking natural evolutionary clade diversity; routing to 3D ProteinMPNN scoring where available.".to_owned()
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

fn append_destabilizing_fitness_warning(
    chain: &ChainViabilityDto,
    summary: &pvault_core::epistasis::ConstructFitnessSummary,
    reference: &crate::chain_eval::outcomes::ReferenceAnchor,
    out: &mut DiagnosticSink,
) {
    use crate::chain_eval::outcomes::AnchorAuthority;
    let ref_label = reference.format_score_reference_label();
    let is_mpnn_3d_only = summary.fitness_source
        == Some(pvault_core::epistasis::FitnessSource::Mpnn3dOnly)
        || reference.is_structure_template();
    let (anchor_prefix, method_label, citation, remediation) = if is_mpnn_3d_only {
        let prefix = match reference.authority() {
            AnchorAuthority::ExplicitParent => "Parent-anchored",
            AnchorAuthority::ExplicitCluster | AnchorAuthority::Unanchored => "Template-referenced",
        };
        (
            prefix,
            "3D structural fitness",
            "Dauparas et al., 2022; ProteinMPNN",
            "Revert strongly negative 3D structural substitutions at buried core or active-site positions (run windowed in-silico DMS to identify stabilizing reversions).",
        )
    } else {
        let prefix = match reference.authority() {
            AnchorAuthority::ExplicitParent | AnchorAuthority::ExplicitCluster => "Parent-anchored",
            AnchorAuthority::Unanchored => "Clade-referenced",
        };
        (
            prefix,
            "evolutionary fitness",
            "Hopf et al., 2017",
            "Revert strongly negative evolutionary substitutions at ultraconserved or buried 3D core sites (run windowed in-silico DMS to identify stabilizing reversions).",
        )
    };
    let score_clause = if summary.delta_e_total.is_finite() && summary.delta_e_total < -1.0 {
        format!("ΔE = {:+.2} < -1.00", summary.delta_e_total)
    } else if let Some(mpnn_ddg) = summary
        .mpnn_3d_delta_e
        .filter(|m| m.is_finite() && *m < -1.0)
    {
        format!(
            "ΔE = {:+.2}, 3D MPNN ΔΔG = {mpnn_ddg:+.2} < -1.00",
            summary.delta_e_total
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
        _ => "is evolutionarily intolerant",
    };
    out.emit_issue(
        AuditIssueDto::for_chain(
            chain.chain_id,
            AuditIssueSeverity::Warning,
            None,
            AuditIssueCode::EvolutionaryFitnessDestabilizing,
            format!(
                "{anchor_prefix} {method_label} {effect_phrase} ({score_clause}{scope_clause}, {} mutated position(s) vs. {ref_label} at {:.1}% identity; {citation}).",
                summary.mutated_positions, summary.reference_pct_id
            ),
        )
        .with_remediation(remediation),
    );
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
    let scoring_subject = if reference.is_structure_template() {
        "3D structural ΔE fitness scoring (Dauparas et al., 2022; ProteinMPNN)"
    } else {
        "Mutational ΔE fitness scoring"
    };
    let upgrade_hint = if vault_depth.is_deep() {
        "Provide a full-length 3D structure template covering the mutated site(s)."
    } else {
        "Audit against a deeper homologous vault covering the mutated terminus/domain or provide a full-length 3D structure template covering the mutated site(s)."
    };
    out.emit_skipped_chain(
        chain.chain_id,
        AuditSkippedCode::ParentMutationsOutsideScoredDomainSkipped,
        format!(
            "{scoring_subject} abstained: all {} mutation(s) relative to {ref_label} ({pos_clause}) lie strictly outside the scored alignment/template domain (0 scored in-domain mutations; zero ΔE is omitted rather than falsely reported as nearly neutral). {upgrade_hint}",
            unscored_positions.len()
        ),
    );
}

#[derive(Copy, Clone)]
struct UnanchoredSkipHints {
    has_confirmed_active_site_defect: bool,
    has_batch_construct_seqs: bool,
    has_dms_span: bool,
}

fn append_unanchored_ortholog_fitness_skipped(
    chain: &ChainViabilityDto,
    aligned_pct_id: f32,
    reference: &crate::chain_eval::outcomes::ReferenceAnchor,
    hints: UnanchoredSkipHints,
    out: &mut DiagnosticSink,
) {
    let ref_label = reference.format_score_reference_label();
    let relation = if aligned_pct_id >= 99.95 {
        format!("aligns to auto-matched {ref_label} (100.0% aligned identity)")
    } else {
        format!("differs from auto-matched {ref_label} ({aligned_pct_id:.1}% identity)")
    };
    let mut hint_opts: Vec<&'static str> = if reference.is_structure_template() {
        vec!["parent"]
    } else {
        vec!["parent", "cluster_id"]
    };
    if !hints.has_batch_construct_seqs {
        hint_opts.push("construct_seqs");
    }
    if !hints.has_dms_span {
        hint_opts.push("scan_mutagenesis_span");
    }
    let hint_list = if hint_opts.len() <= 1 {
        hint_opts.first().copied().unwrap_or("parent").to_owned()
    } else {
        let last = hint_opts.pop().unwrap_or("parent");
        format!("{}, or {last}", hint_opts.join(", "))
    };
    let msg = if reference.is_structure_template() {
        format!(
            "3D structural ΔE fitness scoring (Dauparas et al., 2022; ProteinMPNN) abstained: unanchored query {relation}; template differences are not scored as engineered mutations unless an explicit reference parent is supplied (use {hint_list})."
        )
    } else if hints.has_confirmed_active_site_defect {
        format!(
            "Mutational ΔE fitness scoring abstained: unanchored query {relation}; full mutational ΔE requires an explicit reference parent or cluster (use {hint_list})."
        )
    } else {
        format!(
            "Mutational ΔE fitness scoring abstained: unanchored query {relation} without confirmed active-site or buried-core defect; raw ortholog-to-centroid ΔE is omitted unless an explicit reference parent or cluster is supplied (use {hint_list})."
        )
    };
    out.emit_skipped_chain(
        chain.chain_id,
        AuditSkippedCode::EpistasisFitnessSkipped,
        msg,
    );
}

fn format_low_aligned_identity_abstain_message(
    aligned_pct_id: f32,
    reference: &crate::chain_eval::outcomes::ReferenceAnchor,
) -> String {
    let ref_label = reference.format_score_reference_label();
    format!(
        "Mutational ΔE fitness scoring abstained: aligned identity to {ref_label} is {aligned_pct_id:.1}% (< 90.0% parent-reference threshold; natural ortholog divergence is not scored as engineered point mutations)."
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

pub(crate) fn append_fitness_outcome_diagnostic(
    chain: &ChainViabilityDto,
    fitness: &FitnessEvalOutcome,
    has_confirmed_active_site_defect: bool,
    vault_depth: VaultDepthClass,
    suite: crate::chain_eval::AuditSuiteRequest,
    out: &mut DiagnosticSink,
) {
    match fitness {
        FitnessEvalOutcome::Scored {
            summary,
            verdict,
            reference,
            ..
        } => {
            if *verdict == FitnessVerdict::DeleteriousWarning
                && summary
                    .effect_class
                    .is_some_and(pvault_core::epistasis::MutationalEffectClass::is_deleterious)
            {
                append_destabilizing_fitness_warning(chain, summary, reference, out);
            }
        }
        FitnessEvalOutcome::ExplicitParentMismatch(kind) => {
            let msg = format_explicit_parent_mismatch_message(kind);
            out.emit_issue(
                AuditIssueDto::for_chain(
                    chain.chain_id,
                    AuditIssueSeverity::Warning,
                    None,
                    AuditIssueCode::ParentHomologyMismatch,
                    msg,
                )
                .with_remediation(EXPLICIT_PARENT_MISMATCH_REMEDIATION),
            );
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
        FitnessEvalOutcome::AbstainedUnanchoredOrtholog {
            aligned_pct_id,
            reference,
        } => {
            append_unanchored_ortholog_fitness_skipped(
                chain,
                *aligned_pct_id,
                reference,
                UnanchoredSkipHints {
                    has_confirmed_active_site_defect,
                    has_batch_construct_seqs: suite.has_batch(),
                    has_dms_span: suite.has_dms(),
                },
                out,
            );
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
    }
}
