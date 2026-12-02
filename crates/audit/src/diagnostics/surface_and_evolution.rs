//! 3D Surface/Cysteine/Electrostatic, Evolutionary Conservation, & PDB Novelty Diagnostic Builders
//! (`pvault_query::service::audit::diagnostics::surface_and_evolution`).

use super::input_and_suite::EXPLICIT_PARENT_MISMATCH_REMEDIATION;
use super::sink::DiagnosticSink;
use super::{
    AuditIssueCode, AuditPassCode, AuditSkippedCode, AuditedSlice, ComplexOptOutCollapseMask,
    SpCleavedCysAdjustment,
};
use crate::chain_eval::{
    ChainBiologyClass, CladeEvalOutcome, DeepCladeEvidence, DomainCompleteness, EvaluatedChainKind,
    FitnessEvalOutcome, FitnessVerdict, IgBiologyClass, InterchainDisulfideCoverage,
    MonomericSecretedCysGuardReason, ProtectedMonomericSecretedCys, RescueTrackOutcome,
    ShallowCladeReason, SurfaceCysEval, UnmodeledSecretedCysGuard,
};
use crate::dto::{
    AuditIssueDto, AuditIssueSeverity, AuditPolicyContext, ChainSurfaceAuditDto, ChainViabilityDto,
    ConstructColumnViolationDto, ConstructDefectKind, DiagnosticAction,
};
use crate::rescue::{MIN_PROSS_MSA_NEFF, ProssRescueAbstention, SerpRescueAbstention};
use crate::surface_and_rescue::CLADE_MIN_NEFF;
use crate::{DisulfideClass, classify_disulfide_pair};
use pvault_core::biophysics::{
    ConstructCompartmentIntent, ConstructDiagnosticCategory, EffectiveExpressionHost,
};
use pvault_core::types::{ConstructPos1, ConstructSpan1, StructureSource};
use pvault_query::reader::ViolationSeverityTier;

const SP_CYS_SOFTENED_NOTE: &str = " [Softened to Info: unmodeled N-terminal cysteine lies in the SignalP-HMM cleavage uncertainty band (0.20 < P_cleaved < 0.50).]";

fn apply_sp_cys_adjustment_to_odd_issue(
    mut item: AuditIssueDto,
    adj: &SpCleavedCysAdjustment,
) -> Option<AuditIssueDto> {
    match adj {
        SpCleavedCysAdjustment::None => Some(item),
        SpCleavedCysAdjustment::ExcludeOddSpCleaved => None,
        SpCleavedCysAdjustment::SoftenedAmbiguousSpBand { evidence } => {
            item.severity = AuditIssueSeverity::Info;
            item.message.push_str(SP_CYS_SOFTENED_NOTE);
            if let Some(ev) = evidence {
                item = item.with_calibrated_evidence(ev.clone());
            }
            Some(item)
        }
        SpCleavedCysAdjustment::AttachEvidence(ev) => {
            Some(item.with_calibrated_evidence(ev.clone()))
        }
    }
}

fn append_truncated_globular_domain_diagnostic(
    chain: &ChainViabilityDto,
    domain_completeness: DomainCompleteness,
    out: &mut DiagnosticSink,
) {
    let msg = match domain_completeness {
        DomainCompleteness::TruncatedPdom {
            mapped_aa,
            family_p10_aa,
            family_p50_aa,
        } => {
            let pct_p50 = (u32::from(mapped_aa) * 100) / u32::from(family_p50_aa.max(1));
            if mapped_aa < family_p10_aa {
                format!(
                    "Construct truncates a canonical Pfam globular domain ({mapped_aa} aa retained; below canonical family p10 = {family_p10_aa} aa and {pct_p50}% of family median p50 = {family_p50_aa} aa)."
                )
            } else {
                format!(
                    "Construct truncates a canonical Pfam globular domain ({mapped_aa} aa retained; {pct_p50}% of canonical family median p50 = {family_p50_aa} aa, family p10 = {family_p10_aa} aa)."
                )
            }
        }
        DomainCompleteness::InteriorSseDeletion {
            deleted_ss_aa,
            deleted_run_aa,
        } => format!(
            "Construct deletes an interior 3D secondary-structure core element ({deleted_run_aa} aa excised containing {deleted_ss_aa} DSSP Helix/Sheet residues flanked by retained globular core on both sides)."
        ),
        DomainCompleteness::TruncatedTemplateFallback {
            retained_aa,
            domain_aa,
        } => {
            let cov_pct = (u32::from(retained_aa) * 100) / u32::from(domain_aa.max(1));
            format!(
                "Construct truncates a contiguous 3D globular domain ({retained_aa}/{domain_aa} globular residues retained, {cov_pct}% domain coverage < 75% on unannotated template)."
            )
        }
        DomainCompleteness::Complete | DomainCompleteness::NotApplicable => return,
    };
    out.emit_issue(
        AuditIssueDto::for_chain(
            chain.chain_id,
            AuditIssueSeverity::Warning,
            ConstructDiagnosticCategory::SurfaceAndDisulfide,
            None,
            AuditIssueCode::TruncatedGlobularDomain,
            msg,
        )
        .with_remediation(
            "Extend construct termini (or restore excised core secondary-structure elements) to encompass the full intact globular domain boundary rather than bisecting its hydrophobic core.",
        ),
    );
}

pub(super) fn append_chain_surface_and_cys_diagnostics(
    slice: &AuditedSlice<'_>,
    out: &mut DiagnosticSink,
) {
    let chain = slice.chain;
    append_truncated_globular_domain_diagnostic(chain, slice.domain_completeness, out);
    match slice.surface_cys_eval {
        SurfaceCysEval::Audited { .. } => {
            append_chain_3d_surface_diagnostics(slice, out);
            return;
        }
        SurfaceCysEval::Skipped => {}
    }
    out.emit_skipped_chain(
        chain.chain_id,
        AuditSkippedCode::Surface3dSkipped,
        "No linked .p3d 3D structure with sufficient coverage (>= 50% and >= 30 aa, or >= 90% coverage / >= 80% identity / >= 15 aa for experimental PDB templates) resolved for this chain; 3D cysteine redox and disulfide geometry checks skipped.",
    );
    append_1d_cysteine_fallback_diagnostics(slice, out);
}

fn append_1d_cysteine_fallback_diagnostics(slice: &AuditedSlice<'_>, out: &mut DiagnosticSink) {
    let chain = slice.chain;
    let policy = slice.policy;
    let intent = policy.intent;
    let post_sp_cys_count = slice.post_sp_cys_count;
    if chain.cys_count >= 8 && intent == ConstructCompartmentIntent::Cytosolic {
        let (message, remediation) = if chain.cofactors.is_empty() {
            let rem = if policy.effective_host.is_ecoli() {
                "Maintain 1-5 mM TCEP/DTT in purification and storage buffers (use SHuffle/Origami or Secreted pathway only if native structural disulfides are confirmed)."
            } else {
                "Maintain 1-5 mM TCEP/DTT in purification and storage buffers (switch to the oxidizing Secreted pathway only if native structural disulfides are confirmed)."
            };
            (
                format!(
                    "High cysteine count ({} Cys) under reducing Cytosolic intent; maintain reducing thiol buffer hygiene.",
                    chain.cys_count
                ),
                rem.to_owned(),
            )
        } else {
            let labels: Vec<&str> = chain.cofactors.iter().map(|c| c.label.as_str()).collect();
            let rem = if policy.effective_host.is_ecoli() {
                "Intracellular metal/free-thiol cysteines risk mis-oxidation in oxidizing hosts (SHuffle/Origami) or secretory pathways; maintain 1-5 mM TCEP/DTT with appropriate metal/cofactor supplementation if preserving the native reducing state."
            } else {
                "Intracellular metal/free-thiol cysteines risk mis-oxidation in oxidizing secretory pathways; maintain 1-5 mM TCEP/DTT with appropriate metal/cofactor supplementation if preserving the native reducing state."
            };
            (
                format!(
                    "High cysteine count ({} Cys) with cofactor/metal-coordination motif(s) ({}) under reducing Cytosolic intent.",
                    chain.cys_count,
                    labels.join(", ")
                ),
                rem.to_owned(),
            )
        };
        out.emit_issue(
            AuditIssueDto::for_chain(
                chain.chain_id,
                AuditIssueSeverity::Info,
                ConstructDiagnosticCategory::SurfaceAndDisulfide,
                None,
                AuditIssueCode::CysteineRedoxRisk,
                message,
            )
            .with_remediation(remediation),
        );
    } else if post_sp_cys_count % 2 == 1 && intent == ConstructCompartmentIntent::Secreted {
        let base_issue = AuditIssueDto::for_chain(
            chain.chain_id,
            AuditIssueSeverity::Warning,
            ConstructDiagnosticCategory::SurfaceAndDisulfide,
            None,
            AuditIssueCode::OddCysteineCountSecreted,
            format!(
                "Odd mature cysteine count ({post_sp_cys_count} Cys) under oxidizing Secreted intent leaves at least 1 unpaired thiol."
            ),
        )
        .with_remediation(
            "Odd cysteine count in an oxidizing compartment risks intermolecular disulfide scrambling/dimerization. Verify whether the unpaired Cys is intentional (e.g., interchain partner or site-specific conjugation handle); otherwise consider mutating exposed free Cys to Ser/Ala.",
        );
        if let Some(adjusted) =
            apply_sp_cys_adjustment_to_odd_issue(base_issue, slice.sp_cys_adjustment)
        {
            out.emit_issue(adjusted);
        } else if slice.biology.complexity.is_normal() {
            out.emit_pass_chain(chain.chain_id, AuditPassCode::Cysteine1dCountPass);
        }
    } else if slice.biology.complexity.is_normal() {
        out.emit_pass_chain(chain.chain_id, AuditPassCode::Cysteine1dCountPass);
    }
}

fn format_free_cys_preview(
    exposed_free_cys: &[pvault_3d::ExposedFreeCysDto],
    total_free: usize,
) -> String {
    let shown = exposed_free_cys.len().min(4);
    if shown == 0 {
        return String::new();
    }
    let preview = exposed_free_cys
        .iter()
        .take(shown)
        .map(|c| format!("Cys{}", c.residue_1based))
        .collect::<Vec<_>>()
        .join(", ");
    if total_free > shown {
        format!(" [{preview} (+{} more)]", total_free - shown)
    } else {
        format!(" [{preview}]")
    }
}

/// Closed 1-byte one-click action policy for `DISULFIDE_IN_CYTOSOLIC` (`INV-S3A-CYTO-SS-ACTION-7`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum DisulfideCytosolicActionPolicy {
    SwitchToMembrane = 1,
    SuppressActionMembraneOrOmp = 2,
    SuppressActionCytosolicAuthority = 3,
    SwitchToSecreted = 4,
}

const _: () = assert!(core::mem::size_of::<DisulfideCytosolicActionPolicy>() == 1);
const _: () = assert!(core::mem::size_of::<Option<DisulfideCytosolicActionPolicy>>() == 1);

impl DisulfideCytosolicActionPolicy {
    pub(crate) fn classify(chain: &ChainViabilityDto, biology: ChainBiologyClass) -> Self {
        if chain.tm_helices >= 2 {
            return Self::SwitchToMembrane;
        }
        if chain.tm_helices == 1 || biology.topology.is_outer_membrane_beta_barrel() {
            return Self::SuppressActionMembraneOrOmp;
        }
        let has_cytosolic_only_authority = !biology.signal_peptide.is_active()
            && (crate::linkers_orthologs::is_pure_cytoplasm_compartment_hint(
                &chain.compartment_hints,
            ) || matches!(
                crate::multimer::classify_chain_conflict_compartment(chain),
                crate::multimer::ChainConflictCompartment::PureIntracellular
            ));
        if has_cytosolic_only_authority {
            Self::SuppressActionCytosolicAuthority
        } else {
            Self::SwitchToSecreted
        }
    }
}

fn is_flavoprotein_cxxxxc_pair(
    pair: &pvault_3d::DisulfideCysPairDto,
    flavoprotein_cxxxxc_pairs: &[[ConstructPos1; 2]],
) -> bool {
    flavoprotein_cxxxxc_pairs.iter().any(|&[a, b]| {
        (a == pair.res_i_1based && b == pair.res_j_1based)
            || (a == pair.res_j_1based && b == pair.res_i_1based)
    })
}

fn append_disulfide_in_cytosolic_diagnostic(
    chain: &ChainViabilityDto,
    effective_host: EffectiveExpressionHost,
    biology: ChainBiologyClass,
    surf: Option<&ChainSurfaceAuditDto>,
    flavoprotein_cxxxxc_pairs: &[[ConstructPos1; 2]],
    (structural_ss, interchain_ss_cys): (usize, usize),
    out: &mut DiagnosticSink,
) {
    let all_pairs = surf.map_or(&[][..], |s| s.disulfide_pairs.as_slice());
    let structural_pairs: Vec<&pvault_3d::DisulfideCysPairDto> = all_pairs
        .iter()
        .filter(|p| {
            classify_disulfide_pair(p.res_i_1based.get(), p.res_j_1based.get())
                == DisulfideClass::Structural
                && !is_flavoprotein_cxxxxc_pair(p, flavoprotein_cxxxxc_pairs)
        })
        .collect();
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
        let pairs_str = structural_pairs
            .iter()
            .map(|p| {
                format!(
                    "Cys{}-Cys{} ({:.2} Å)",
                    p.res_i_1based, p.res_j_1based, p.cb_distance_a
                )
            })
            .collect::<Vec<_>>()
            .join(", ");
        let extra_clause = if structural_ss > structural_pairs.len() {
            format!(" (+{} more)", structural_ss - structural_pairs.len())
        } else {
            String::new()
        };
        let inter_clause = if interchain_ss_cys > 0 {
            format!(" plus {interchain_ss_cys} inter-chain disulfide-bonded Cys")
        } else {
            String::new()
        };
        format!(
            "{structural_ss} structural disulfide bridge(s) detected in 3D ({pairs_str}{extra_clause}){inter_clause} under reducing Cytosolic intent; native disulfides will not oxidize in {cyto_env}."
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
    let item = AuditIssueDto::for_chain(
        chain.chain_id,
        AuditIssueSeverity::Warning,
        ConstructDiagnosticCategory::SurfaceAndDisulfide,
        span,
        AuditIssueCode::DisulfideInCytosolic,
        message,
    )
    .with_remediation(remediation)
    .with_opt_typed_action(action);
    out.emit_issue(item);
}

fn append_multidomain_composite_projection_info(
    chain: &ChainViabilityDto,
    surf: Option<&ChainSurfaceAuditDto>,
    out: &mut DiagnosticSink,
) {
    let Some(surf) = surf.filter(|s| s.projected_domains.len() >= 2) else {
        return;
    };
    let summary = surf
        .projected_domains
        .iter()
        .map(|d| {
            format!(
                "aa {}..={} -> {} ({}, {}% id)",
                d.query_span.start_1based(),
                d.query_span.end_1based(),
                d.template_accession,
                d.template_source.map_or("unknown", StructureSource::as_str),
                d.identity_pct
            )
        })
        .collect::<Vec<_>>()
        .join("; ");
    out.emit_issue(AuditIssueDto::for_chain(
        chain.chain_id,
        AuditIssueSeverity::Info,
        ConstructDiagnosticCategory::SurfaceAndDisulfide,
        None,
        AuditIssueCode::MultidomainComposite3dProjection,
        format!(
            "Composite per-domain 3D projection evaluated {} independent domain templates ({summary}); cross-domain linker orientation and inter-domain 3D contacts are unmodeled.",
            surf.projected_domains.len()
        ),
    ));
}

#[derive(Copy, Clone)]
struct SurfaceCysCounts {
    disulfide_pairs_total: usize,
    interchain_disulfide_cys: usize,
    metal_coordinated_cys: usize,
    exposed_free_total: usize,
    buried_free: usize,
}

fn append_unmodeled_odd_cys_secreted_diagnostic(
    chain: &ChainViabilityDto,
    counts: SurfaceCysCounts,
    intent: ConstructCompartmentIntent,
    post_sp_cys_count: u16,
    unmodeled_guard: UnmodeledSecretedCysGuard,
    sp_cys_adjustment: &SpCleavedCysAdjustment,
    out: &mut DiagnosticSink,
) -> bool {
    if intent != ConstructCompartmentIntent::Secreted {
        return false;
    }
    // Exact handshake-lemma covalent cysteine parity conservation (`INV-1B-5`):
    // bonded/metal-coordinated cysteines are unavailable for intramolecular disulfide pairing,
    // while modeled free cysteines and unmodeled cysteines share the remaining pairing pool.
    let bonded_3d_cys = counts
        .disulfide_pairs_total
        .saturating_mul(2)
        .saturating_add(counts.interchain_disulfide_cys)
        .saturating_add(counts.metal_coordinated_cys);
    let accounted_3d_cys = bonded_3d_cys
        .saturating_add(counts.exposed_free_total)
        .saturating_add(counts.buried_free);
    let post_sp_total = usize::from(post_sp_cys_count);
    let unmodeled_cys = post_sp_total.saturating_sub(accounted_3d_cys);
    let unpaired_or_unmodeled_cys = post_sp_total.saturating_sub(bonded_3d_cys);
    if unmodeled_cys == 0 || unmodeled_cys % 2 == 0 || unpaired_or_unmodeled_cys % 2 == 0 {
        return false;
    }
    let (severity, message, remediation) = match unmodeled_guard {
        UnmodeledSecretedCysGuard::MonomericIgOrUnmodeledLoop => (
            AuditIssueSeverity::Info,
            format!(
                "Odd unmodeled cysteine parity ({post_sp_cys_count} mature Cys total; {accounted_3d_cys} accounted for in 3D, {unmodeled_cys} in unmodeled monomeric loop or Ig-constant/hinge region) under Secreted intent; quaternary partner pairing is not resolved on a monomeric template."
            ),
            "Verify interchain disulfide pairing or flexible-loop thiol status on a quaternary co-complex model (or non-reducing intact-mass LC-MS) before mutating any unmodeled cysteine.",
        ),
        UnmodeledSecretedCysGuard::None => (
            AuditIssueSeverity::Warning,
            format!(
                "Odd unmodeled cysteine parity ({post_sp_cys_count} mature Cys total; {accounted_3d_cys} accounted for in 3D, {unmodeled_cys} in unmodeled region(s)) under oxidizing Secreted intent leaves at least 1 unpaired thiol."
            ),
            "Identify and mutate the unpaired free cysteine to Ser/Ala to prevent intermolecular dimerization.",
        ),
    };
    let base_issue = AuditIssueDto::for_chain(
        chain.chain_id,
        severity,
        ConstructDiagnosticCategory::SurfaceAndDisulfide,
        None,
        AuditIssueCode::OddCysteineCountSecreted,
        message,
    )
    .with_remediation(remediation);
    let Some(adjusted) = apply_sp_cys_adjustment_to_odd_issue(base_issue, sp_cys_adjustment) else {
        return false;
    };
    out.emit_issue(adjusted);
    true
}

fn format_pos_list_preview(positions: &[ConstructPos1]) -> String {
    positions
        .iter()
        .take(4)
        .map(|p| format!("Cys{p}"))
        .collect::<Vec<_>>()
        .join(", ")
}

fn describe_monomeric_cys_guard_reasons(
    protected: &[ProtectedMonomericSecretedCys],
) -> &'static str {
    let has_ig = protected.iter().any(|p| {
        matches!(
            p.reason,
            MonomericSecretedCysGuardReason::IgGCoreHingeSingleCopy
                | MonomericSecretedCysGuardReason::IgConstantOrHingeMonomeric
        )
    });
    let has_low_plddt = protected
        .iter()
        .any(|p| p.reason == MonomericSecretedCysGuardReason::LowPlddtLoopMonomeric);
    match (has_ig, has_low_plddt) {
        (true, true) => "Ig-constant/hinge and low-pLDDT (< 70) loop",
        (true, false) => "Ig-constant/hinge",
        (false, true) => "low-pLDDT (< 70) loop",
        (false, false) => "monomeric-template",
    }
}

struct ExposedCysCopyCtx<'a> {
    counts: SurfaceCysCounts,
    preview_clause: &'a str,
    metal_clause: &'a str,
    template_scope: &'a str,
    intent: ConstructCompartmentIntent,
}

fn single_template_cys_scope(chain: &ChainViabilityDto) -> String {
    if let Some(surf) = chain.surface_audit.as_ref()
        && surf.projected_domains.len() <= 1
        && let Some(acc) = surf.template_accession.as_deref()
    {
        let trimmed = acc.trim();
        if !trimmed.is_empty() {
            return format!("in template {trimmed}");
        }
    }
    "in 3D structure".to_owned()
}

fn format_protected_only_exposed_cys_copy(
    protected: &[ProtectedMonomericSecretedCys],
    protected_positions: &[ConstructPos1],
    ctx: &ExposedCysCopyCtx<'_>,
) -> (AuditIssueSeverity, String, String) {
    let counts = ctx.counts;
    let metal_clause = ctx.metal_clause;
    let template_scope = ctx.template_scope;
    let protected_preview = format_pos_list_preview(protected_positions);
    let truncated_overflow = counts
        .exposed_free_total
        .saturating_sub(protected_positions.len());
    let overflow_note = if truncated_overflow > 0 {
        format!(
            " (+{truncated_overflow} additional exposed Cys truncated beyond the 16-entry preview on this monomeric template; inspect full quaternary coordinates before mutating)"
        )
    } else {
        String::new()
    };
    let all_single_copy_hinge = protected
        .iter()
        .all(|p| p.reason == MonomericSecretedCysGuardReason::IgGCoreHingeSingleCopy);
    if all_single_copy_hinge {
        let sev = if ctx.intent == ConstructCompartmentIntent::Secreted {
            AuditIssueSeverity::Warning
        } else {
            AuditIssueSeverity::Info
        };
        return (
            sev,
            format!(
                "{} unpaired solvent-exposed IgG heavy-chain core-hinge C-x(2)-C cysteine(s) detected {template_scope} in single-copy stoichiometry [{protected_preview}]{overflow_note} (HSE-up <= 12; {} disulfide pair(s){metal_clause}, {} buried free Cys); these cysteines normally form HC-HC inter-chain disulfides in the physiological H2L2 tetramer.",
                counts.exposed_free_total, counts.disulfide_pairs_total, counts.buried_free
            ),
            "Submit full native IgG H2L2 stoichiometry (2x heavy chain + 2x light chain) to audit physiological HC-HC hinge disulfide pairing rather than mutating native hinge cysteines to Ser/Ala.".to_owned(),
        );
    }
    let reason_desc = describe_monomeric_cys_guard_reasons(protected);
    (
        AuditIssueSeverity::Info,
        format!(
            "{} solvent-exposed {reason_desc} cysteine(s) detected {template_scope} on a monomeric 3D template [{protected_preview}]{overflow_note} (HSE-up <= 12; {} disulfide pair(s){metal_clause}, {} buried free Cys); interchain disulfide partners or flexible loop conformations are unmodeled on a single-chain template.",
            counts.exposed_free_total, counts.disulfide_pairs_total, counts.buried_free
        ),
        "Verify native interchain disulfide pairing (e.g., IgG hinge / CH1-CL quaternary complex) or flexible loop geometry via a multimeric structure model and non-reducing LC-MS; do not mutate protected monomeric Ig-constant, hinge, or low-pLDDT loop cysteines.".to_owned(),
    )
}

fn format_mixed_exposed_cys_copy(
    protected: &[ProtectedMonomericSecretedCys],
    protected_positions: &[ConstructPos1],
    non_protected_visible: &[&pvault_3d::ExposedFreeCysDto],
    ctx: &ExposedCysCopyCtx<'_>,
) -> (AuditIssueSeverity, String, String) {
    let counts = ctx.counts;
    let preview_clause = ctx.preview_clause;
    let metal_clause = ctx.metal_clause;
    let template_scope = ctx.template_scope;
    let intent = ctx.intent;
    let protected_preview = format_pos_list_preview(protected_positions);
    let non_protected_count = counts
        .exposed_free_total
        .saturating_sub(protected_positions.len());
    let non_protected_preview = non_protected_visible
        .iter()
        .take(4)
        .map(|c| format!("Cys{}", c.residue_1based))
        .collect::<Vec<_>>()
        .join(", ");
    let sev = if intent == ConstructCompartmentIntent::Secreted {
        AuditIssueSeverity::Warning
    } else {
        AuditIssueSeverity::Info
    };
    let all_single_copy_hinge = protected
        .iter()
        .all(|p| p.reason == MonomericSecretedCysGuardReason::IgGCoreHingeSingleCopy);
    if all_single_copy_hinge {
        let non_hinge_action = if intent == ConstructCompartmentIntent::Secreted {
            format!(
                "mutate only the {non_protected_count} non-hinge unpaired free Cys ({non_protected_preview}) to Ser/Ala to prevent intermolecular disulfide scrambling"
            )
        } else {
            format!(
                "maintain 1-5 mM TCEP/DTT reducing buffer hygiene for the {non_protected_count} non-hinge free Cys ({non_protected_preview})"
            )
        };
        return (
            sev,
            format!(
                "{} unpaired solvent-exposed free-thiol cysteine(s) detected {template_scope}{preview_clause} (HSE-up <= 12; {} native IgG core-hinge C-x(2)-C Cys [{protected_preview}] unpaired in single-copy stoichiometry plus {non_protected_count} non-hinge free Cys; {} disulfide pair(s){metal_clause}, {} buried free Cys).",
                counts.exposed_free_total,
                protected_positions.len(),
                counts.disulfide_pairs_total,
                counts.buried_free
            ),
            format!(
                "Submit full native IgG H2L2 stoichiometry (2xHC + 2xLC) to pair native hinge cysteines [{protected_preview}] (do not mutate hinge Cys to Ser/Ala), and {non_hinge_action}."
            ),
        );
    }
    let reason_desc = describe_monomeric_cys_guard_reasons(protected);
    let non_prot_action = if intent == ConstructCompartmentIntent::Secreted {
        format!(
            "mutate only the {non_protected_count} verified non-protected free Cys ({non_protected_preview}) to Ser/Ala to prevent intermolecular disulfide scrambling"
        )
    } else {
        format!(
            "maintain 1-5 mM TCEP/DTT reducing buffer hygiene for the {non_protected_count} verified non-protected free Cys ({non_protected_preview})"
        )
    };
    (
        sev,
        format!(
            "{} unpaired solvent-exposed free-thiol cysteine(s) detected {template_scope}{preview_clause} (HSE-up <= 12; {} protected monomeric {reason_desc} Cys [{protected_preview}] plus {non_protected_count} verified non-protected free Cys; {} disulfide pair(s){metal_clause}, {} buried free Cys).",
            counts.exposed_free_total,
            protected_positions.len(),
            counts.disulfide_pairs_total,
            counts.buried_free
        ),
        format!(
            "Retain protected monomeric {reason_desc} cysteine(s) [{protected_preview}] (verify quaternary pairing rather than mutating), and {non_prot_action}."
        ),
    )
}

fn append_exposed_free_cys_diagnostic(
    chain: &ChainViabilityDto,
    exposed_free_cys: &[pvault_3d::ExposedFreeCysDto],
    protected_monomeric_secreted_cys: &[ProtectedMonomericSecretedCys],
    counts: SurfaceCysCounts,
    intent: ConstructCompartmentIntent,
    out: &mut DiagnosticSink,
) -> bool {
    if counts.exposed_free_total == 0 {
        return false;
    }
    let span = exposed_free_cys
        .first()
        .and_then(|first| ConstructSpan1::try_new(first.residue_1based, first.residue_1based));
    let preview_clause = format_free_cys_preview(exposed_free_cys, counts.exposed_free_total);
    let metal_clause = if counts.metal_coordinated_cys > 0 {
        format!(", {} metal-coordinated Cys", counts.metal_coordinated_cys)
    } else {
        String::new()
    };
    let template_scope = single_template_cys_scope(chain);
    let copy_ctx = ExposedCysCopyCtx {
        counts,
        preview_clause: &preview_clause,
        metal_clause: &metal_clause,
        template_scope: &template_scope,
        intent,
    };
    let protected_positions: Vec<ConstructPos1> = protected_monomeric_secreted_cys
        .iter()
        .map(|p| p.pos)
        .collect();
    let non_protected_visible: Vec<&pvault_3d::ExposedFreeCysDto> = exposed_free_cys
        .iter()
        .filter(|c| !protected_positions.contains(&c.residue_1based))
        .collect();
    let (severity, message, remediation) = if !protected_monomeric_secreted_cys.is_empty()
        && non_protected_visible.is_empty()
    {
        format_protected_only_exposed_cys_copy(
            protected_monomeric_secreted_cys,
            &protected_positions,
            &copy_ctx,
        )
    } else if !protected_monomeric_secreted_cys.is_empty() {
        format_mixed_exposed_cys_copy(
            protected_monomeric_secreted_cys,
            &protected_positions,
            &non_protected_visible,
            &copy_ctx,
        )
    } else if intent == ConstructCompartmentIntent::Secreted {
        (
            AuditIssueSeverity::Warning,
            format!(
                "{} unpaired solvent-exposed free-thiol cysteine(s) detected {template_scope}{preview_clause} (HSE-up <= 12; {} disulfide pair(s){metal_clause}, {} buried free Cys).",
                counts.exposed_free_total, counts.disulfide_pairs_total, counts.buried_free
            ),
            "Mutate exposed unpaired free Cys to Ser/Ala to prevent intermolecular disulfide scrambling in the secretory pathway.".to_owned(),
        )
    } else {
        (
            AuditIssueSeverity::Info,
            format!(
                "{} unpaired solvent-exposed free-thiol cysteine(s) detected {template_scope}{preview_clause} (HSE-up <= 12; {} disulfide pair(s){metal_clause}, {} buried free Cys).",
                counts.exposed_free_total, counts.disulfide_pairs_total, counts.buried_free
            ),
            "Maintain 1-5 mM TCEP/DTT reducing buffer hygiene during purification and storage."
                .to_owned(),
        )
    };
    out.emit_issue(
        AuditIssueDto::for_chain(
            chain.chain_id,
            severity,
            ConstructDiagnosticCategory::SurfaceAndDisulfide,
            span,
            AuditIssueCode::ExposedFreeCysteine3d,
            message,
        )
        .with_remediation(remediation),
    );
    true
}

fn append_putative_lowres_conserved_disulfide_diagnostics(
    chain: &ChainViabilityDto,
    putative_pairs: &[crate::surface_and_rescue::PutativeConservedDisulfidePair],
    out: &mut DiagnosticSink,
) -> bool {
    if putative_pairs.is_empty() {
        return false;
    }
    for &pair in putative_pairs {
        let span = ConstructSpan1::try_new(pair.res_i_1based, pair.res_j_1based);
        out.emit_issue(
            AuditIssueDto::for_chain(
                chain.chain_id,
                AuditIssueSeverity::Info,
                ConstructDiagnosticCategory::SurfaceAndDisulfide,
                span,
                AuditIssueCode::PutativeConservedDisulfideLowres,
                format!(
                    "Conserved Cys pair Cys{}-Cys{} sits at disulfide-compatible spacing (Cα–Cα = {:.1} Å, Cβ–Cβ = {:.1} Å) in a lower-resolution/homolog template; likely a native intrachain disulfide (not fabricated into covalent disulfide_pairs).",
                    pair.res_i_1based, pair.res_j_1based, pair.ca_dist_a, pair.cb_dist_a,
                ),
            )
            .with_remediation(format!(
                "Conserved Cys pair (Cys{}-Cys{}) sits at disulfide-compatible spacing (Cα–Cα = {:.1} Å) in a lower-resolution/homolog template; likely a native intrachain disulfide — verify against a higher-resolution structure rather than mutating to Ser/Ala.",
                pair.res_i_1based, pair.res_j_1based, pair.ca_dist_a,
            )),
        );
    }
    true
}

/// Returns `true` iff inter-chain structural disulfide verification is biochemically applicable
/// for a cysteine-bearing multimer chain lacking a shared 3D co-complex template
/// (`INV-W3C-HYGIENE-TOTALITY-3`).
///
/// Oxidizing expression intents (`Secreted` / `Membrane`) and chains carrying native secretory /
/// immunoglobulin / oxidizing-compartment provenance require inter-chain disulfide verification;
/// intracellular chains expressed under reducing `Cytosolic` intent do not form native structural
/// inter-chain disulfides and pass once intra-chain 3D surface checks succeed.
#[inline]
const fn requires_interchain_disulfide_verification(
    intent: ConstructCompartmentIntent,
    biology: ChainBiologyClass,
) -> bool {
    !matches!(intent, ConstructCompartmentIntent::Cytosolic)
        || biology.signal_peptide.cleavage_pos().is_some()
        || !matches!(biology.ig_class, IgBiologyClass::None)
        || biology.compartment_flags.has_oxidizing_or_secretory_hint()
}

fn append_surface_3d_pass_or_multimer_skipped(
    slice: &AuditedSlice<'_>,
    counts: SurfaceCysCounts,
    suppressed_exposed_free_cys_count: u16,
    interchain_disulfide_coverage: InterchainDisulfideCoverage,
    out: &mut DiagnosticSink,
) {
    let chain = slice.chain;
    let metal_note = if counts.metal_coordinated_cys > 0 {
        format!(", {} metal-coordinated Cys", counts.metal_coordinated_cys)
    } else {
        String::new()
    };
    let exposed_summary = if suppressed_exposed_free_cys_count > 0 {
        format!(
            "0 actionable exposed free Cys; {suppressed_exposed_free_cys_count} membrane/intent-suppressed exposed free Cys"
        )
    } else {
        "0 exposed free Cys".to_owned()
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
                "Inter-chain 3D disulfide check skipped: multimer partner chains lack a shared 3D co-complex template (intra-chain 3D check observed {exposed_summary}, 0 intra-chain disulfide pair(s){metal_note}, {} buried free Cys; inter-chain disulfides unverified).",
                counts.buried_free
            ),
        );
    } else if slice.structural_regime.is_intact_folded_with_surface() {
        out.emit_pass_chain(chain.chain_id, AuditPassCode::Surface3dAndCysPass);
    }
}

/// Single-authority 3D `SAP-8Å` hydrophobic surface evaluator (`INV-T1-5`,
/// `INV-AUDIT-GRAVY-UNMODELED-LONG-6`, `INV-AUDIT-ORTHOLOG-RESCUE-GATE-7`): separates
/// `Abstained` (Membrane intent, OMP β-barrel, TM helices, non-globular/severed fold, absent 3D,
/// or non-finite `max_sap_8a`) from `Pass` (`< 1.65`) and `Warning` (`>= 1.65`).
#[inline]
#[must_use]
pub(super) fn evaluate_hydrophobic_surface_3d_outcome(
    chain: &ChainViabilityDto,
    policy: AuditPolicyContext,
    biology: ChainBiologyClass,
    structural_regime: crate::chain_eval::Structural3dRegime,
) -> super::HydrophobicSurface3dOutcome {
    if policy.intent == ConstructCompartmentIntent::Membrane
        || biology.topology.is_outer_membrane_beta_barrel()
        || biology.topology.is_multi_pass_tm()
        || chain.tm_helices > 0
        || !structural_regime.is_intact_folded_with_surface()
    {
        return super::HydrophobicSurface3dOutcome::Abstained;
    }
    let Some(surf) = chain.surface_audit.as_ref() else {
        return super::HydrophobicSurface3dOutcome::Abstained;
    };
    if !surf.max_sap_8a.is_finite() {
        return super::HydrophobicSurface3dOutcome::Abstained;
    }
    if surf.max_sap_8a >= pvault_3d::EXTREME_SAP_8A_WARNING_THRESHOLD {
        super::HydrophobicSurface3dOutcome::Warning
    } else {
        super::HydrophobicSurface3dOutcome::Pass
    }
}

fn append_extreme_hydrophobic_patch_3d_diagnostic(
    slice: &AuditedSlice<'_>,
    out: &mut DiagnosticSink,
) -> bool {
    let chain = slice.chain;
    if evaluate_hydrophobic_surface_3d_outcome(
        chain,
        slice.policy,
        slice.biology,
        slice.structural_regime,
    ) != super::HydrophobicSurface3dOutcome::Warning
    {
        return false;
    }
    let Some(surf) = chain.surface_audit.as_ref() else {
        return false;
    };
    let remediation = match slice.pross_outcome {
        RescueTrackOutcome::Proposed(props) if !props.is_empty() => format!(
            "Review the {} proposed 3D PROSS / SolubleMPNN surface-solubilizing mutation(s) to break up the exposed hydrophobic aggregation patch.",
            props.len()
        ),
        _ => "Re-run with include_rescue=true to generate 3D PROSS / SolubleMPNN surface-solubilizing mutations targeting exposed hydrophobic patch residues (Chennamsetty et al., 2009)."
            .to_owned(),
    };
    out.emit_issue(
        AuditIssueDto::for_chain(
            chain.chain_id,
            AuditIssueSeverity::Warning,
            ConstructDiagnosticCategory::SurfaceAndDisulfide,
            None,
            AuditIssueCode::HydrophobicSurfacePatch3d,
            format!(
                "Extreme 3D solvent-exposed hydrophobic surface patch detected on soluble globular fold (max SAP-8Å = {:.2} >= {:.2}; Chennamsetty et al., 2009 / Lauer et al., 2012 aggregation risk).",
                surf.max_sap_8a,
                pvault_3d::EXTREME_SAP_8A_WARNING_THRESHOLD,
            ),
        )
        .with_remediation(remediation),
    );
    true
}

fn append_chain_3d_surface_diagnostics(slice: &AuditedSlice<'_>, out: &mut DiagnosticSink) {
    let chain = slice.chain;
    let policy = slice.policy;
    let biology = slice.biology;
    let post_sp_cys_count = slice.post_sp_cys_count;
    let sp_cys_adjustment = slice.sp_cys_adjustment;
    let intent = policy.intent;
    let SurfaceCysEval::Audited {
        actionable_exposed_free_cys,
        actionable_exposed_free_cys_total_count,
        suppressed_exposed_free_cys_count,
        putative_disulfide_suppressed_exposed_count,
        putative_lowres_conserved_disulfides,
        protected_monomeric_secreted_cys,
        unmodeled_secreted_cys_guard,
        disulfide_pairs_total_count,
        structural_disulfide_pairs_count,
        flavoprotein_cxxxxc_pairs,
        interchain_disulfide_cys_count,
        metal_coordinated_cys_count,
        buried_free_cys_count,
        disulfide_in_cytosolic_actionable,
        interchain_disulfide_coverage,
        ..
    } = slice.surface_cys_eval
    else {
        return;
    };
    let total_ss = usize::from(*disulfide_pairs_total_count);
    let structural_ss = usize::from(*structural_disulfide_pairs_count);
    let interchain_ss_cys = usize::from(*interchain_disulfide_cys_count);
    let actionable_free_total = usize::from(*actionable_exposed_free_cys_total_count)
        .max(actionable_exposed_free_cys.len());
    let suppressed_free_total = usize::from(*suppressed_exposed_free_cys_count);
    let putative_suppressed_total = usize::from(*putative_disulfide_suppressed_exposed_count);
    let actionable_counts = SurfaceCysCounts {
        disulfide_pairs_total: total_ss,
        interchain_disulfide_cys: interchain_ss_cys,
        metal_coordinated_cys: usize::from(*metal_coordinated_cys_count),
        exposed_free_total: actionable_free_total,
        buried_free: usize::from(*buried_free_cys_count),
    };
    let cys_diag = append_exposed_free_cys_diagnostic(
        chain,
        actionable_exposed_free_cys,
        protected_monomeric_secreted_cys,
        actionable_counts,
        intent,
        out,
    );
    let putative_diag = append_putative_lowres_conserved_disulfide_diagnostics(
        chain,
        putative_lowres_conserved_disulfides,
        out,
    );
    if *disulfide_in_cytosolic_actionable {
        append_disulfide_in_cytosolic_diagnostic(
            chain,
            policy.effective_host,
            biology,
            chain.surface_audit.as_ref(),
            flavoprotein_cxxxxc_pairs,
            (structural_ss, interchain_ss_cys),
            out,
        );
    }
    let unmodeled_odd_cys_warn = append_unmodeled_odd_cys_secreted_diagnostic(
        chain,
        SurfaceCysCounts {
            exposed_free_total: actionable_free_total
                .saturating_add(suppressed_free_total)
                .saturating_add(putative_suppressed_total),
            ..actionable_counts
        },
        intent,
        post_sp_cys_count,
        *unmodeled_secreted_cys_guard,
        sp_cys_adjustment,
        out,
    );
    let extreme_sap_warn = append_extreme_hydrophobic_patch_3d_diagnostic(slice, out);
    append_multidomain_composite_projection_info(chain, chain.surface_audit.as_ref(), out);
    if !(cys_diag
        || putative_diag
        || *disulfide_in_cytosolic_actionable
        || unmodeled_odd_cys_warn
        || extreme_sap_warn)
    {
        append_surface_3d_pass_or_multimer_skipped(
            slice,
            actionable_counts,
            *suppressed_exposed_free_cys_count,
            *interchain_disulfide_coverage,
            out,
        );
    }
}

pub(crate) fn format_top_violation_detail(
    top_v: &ConstructColumnViolationDto,
    total_count: usize,
) -> String {
    let cofactor_tag = if top_v.in_cofactor_contact {
        ", cofactor contact"
    } else {
        ""
    };
    let domain_tag = top_v
        .domain_attribution
        .as_ref()
        .map_or_else(String::new, |d| format!(", domain {}", d.label));
    let cons_ch = top_v.conserved_residue.to_char();
    let lead = match top_v.defect_kind {
        ConstructDefectKind::Substituted => {
            let q_tok = match (top_v.actual_residue, top_v.query_pos_1based) {
                (Some(aa), Some(pos)) => format!("Query {}{pos}", aa.to_char()),
                (_, Some(pos)) => format!("Query aa {pos}"),
                _ => "Query".to_owned(),
            };
            format!(
                "{q_tok} != consensus '{cons_ch}' (MSA col {}, H = {:.2} bits{cofactor_tag}{domain_tag})",
                top_v.centroid_col_1based, top_v.shannon_entropy_bits
            )
        }
        ConstructDefectKind::Deleted => {
            let q_loc = top_v.query_pos_1based.map_or_else(
                || "internal gap".to_owned(),
                |pos| format!("near Query aa {pos}"),
            );
            format!(
                "Deleted consensus '{cons_ch}' {q_loc} (MSA col {}, H = {:.2} bits{cofactor_tag}{domain_tag})",
                top_v.centroid_col_1based, top_v.shannon_entropy_bits
            )
        }
    };
    if total_count > 1 {
        format!("{lead} (+{} more)", total_count - 1)
    } else {
        lead
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum OrthologComplexContext {
    MonomerOrHomomer,
    Heteromer { top_in_paired_species: bool },
}

fn cmp_violation_priority(
    a: &ConstructColumnViolationDto,
    b: &ConstructColumnViolationDto,
) -> std::cmp::Ordering {
    let a_h = if a.shannon_entropy_bits.is_finite() {
        a.shannon_entropy_bits
    } else {
        f32::INFINITY
    };
    let b_h = if b.shannon_entropy_bits.is_finite() {
        b.shannon_entropy_bits
    } else {
        f32::INFINITY
    };
    a.severity_tier
        .cmp(&b.severity_tier)
        .then_with(|| a_h.total_cmp(&b_h))
        .then_with(|| (!a.in_cofactor_contact).cmp(&(!b.in_cofactor_contact)))
        .then_with(|| {
            a.query_pos_1based
                .map_or(u16::MAX, ConstructPos1::get)
                .cmp(&b.query_pos_1based.map_or(u16::MAX, ConstructPos1::get))
        })
        .then_with(|| a.centroid_col_1based.cmp(&b.centroid_col_1based))
        .then_with(|| {
            a.domain_attribution
                .as_ref()
                .map(|d| d.cluster_id.get())
                .cmp(&b.domain_attribution.as_ref().map(|d| d.cluster_id.get()))
        })
}

fn format_clade_violation_subject(
    total: usize,
    sub_count: usize,
    del_count: usize,
    min_tier: ViolationSeverityTier,
) -> String {
    if min_tier == ViolationSeverityTier::CladeDivergenceInfo {
        return format!("{total} clade-divergent conserved column position(s)");
    }
    if del_count > 0 && sub_count == 0 {
        format!("{total} conserved clade column deletion(s)")
    } else if sub_count > 0 && del_count == 0 {
        format!("{total} conserved clade column substitution(s)")
    } else {
        format!(
            "{total} conserved clade column violation(s) ({sub_count} substitution(s), {del_count} deletion(s))"
        )
    }
}

fn append_clade_violations_diagnostic(
    chain: &ChainViabilityDto,
    violations: &[ConstructColumnViolationDto],
    explicit_parent_active: bool,
    out: &mut DiagnosticSink,
) {
    let Some(top_v) = violations
        .iter()
        .min_by(|a, b| cmp_violation_priority(a, b))
    else {
        return;
    };
    let min_tier = top_v.severity_tier;
    let span = top_v
        .query_pos_1based
        .or_else(|| (chain.seq_len > 0).then(|| ConstructPos1::new(1)).flatten())
        .and_then(|pos| ConstructSpan1::try_new(pos, pos));
    let mut sub_count = 0usize;
    let mut del_count = 0usize;
    for v in violations {
        match v.defect_kind {
            ConstructDefectKind::Substituted => sub_count += 1,
            ConstructDefectKind::Deleted => del_count += 1,
        }
    }
    let subject = format_clade_violation_subject(violations.len(), sub_count, del_count, min_tier);
    let (sev, code, rem) = match min_tier {
        ViolationSeverityTier::UltraconservedError => (
            AuditIssueSeverity::Error,
            AuditIssueCode::UltraconservedViolation,
            if explicit_parent_active {
                "Restore wild-type clade consensus residue(s) at ultraconserved / active-site / cofactor-contact positions or repair internal conserved domain deletion."
            } else {
                "Restore wild-type clade consensus residue(s) at ultraconserved / active-site / cofactor-contact positions or repair internal conserved domain deletion (supply an explicit reference parent for full parent-anchored ΔE scoring)."
            },
        ),
        ViolationSeverityTier::ConservativeWarning => {
            let warning_rem = if del_count > 0 && sub_count == 0 {
                "Inspect conserved clade column deletion(s) against the reference parent if structural stability is required."
            } else {
                "Inspect conservative or moderate-entropy clade substitutions/deletions against the reference parent if consensus stability is required."
            };
            (
                AuditIssueSeverity::Warning,
                AuditIssueCode::ConservedColumnViolation,
                warning_rem,
            )
        }
        ViolationSeverityTier::CladeDivergenceInfo => (
            AuditIssueSeverity::Info,
            AuditIssueCode::ConservedCladeDivergenceInfo,
            "Natural ortholog divergence relative to auto-matched homolog cluster consensus; supply an explicit reference parent or cluster pin if auditing engineered point mutants.",
        ),
    };
    let detail = format_top_violation_detail(top_v, violations.len());
    out.emit_issue(
        AuditIssueDto::for_chain(
            chain.chain_id,
            sev,
            ConstructDiagnosticCategory::EvolutionaryEpistasis,
            span,
            code,
            format!("{subject} detected ({detail})."),
        )
        .with_remediation(rem),
    );
}

#[derive(Copy, Clone)]
struct ShallowCladeDiagInfo {
    cluster_homologs: usize,
    aligned_homologs: usize,
    aligned_neff: f32,
    aligned_pct_id: f32,
    reason: ShallowCladeReason,
}

fn append_shallow_clade_diagnostics(
    chain: &ChainViabilityDto,
    vault_name: Option<&str>,
    info: ShallowCladeDiagInfo,
    out: &mut DiagnosticSink,
) {
    let retry_suffix = if is_deep_homolog_vault(vault_name) {
        ""
    } else {
        " (retry against a deeper homologous vault such as 'uniref30_2601')"
    };
    let msg = match info.reason {
        ShallowCladeReason::SingletonOrLowNeff => {
            if info.cluster_homologs > info.aligned_homologs {
                format!(
                    "Primary clade MSA is too shallow for column conservation ({} aligned homolog(s), aligned Neff = {:.1} <= 1.5, out of {} matched cluster/vault homolog(s)); clade column conservation check skipped{retry_suffix}.",
                    info.aligned_homologs, info.aligned_neff, info.cluster_homologs
                )
            } else {
                format!(
                    "Matched cluster is a singleton or shallow clade ({} aligned homolog(s), aligned Neff = {:.1} <= 1.5); clade column conservation check skipped{retry_suffix}.",
                    info.aligned_homologs, info.aligned_neff
                )
            }
        }
        ShallowCladeReason::TwilightZoneShallowClade => {
            let min_rows = DeepCladeEvidence::MIN_SAMPLED_ROWS;
            format!(
                "Low-identity twilight-zone clade match ({:.1}% identity < {:.1}% threshold) lacks deep evolutionary support ({} aligned homolog(s), aligned Neff = {:.1}; requires Neff >= {CLADE_MIN_NEFF:.1} and >= {min_rows} homologs); clade column conservation check skipped{retry_suffix}.",
                info.aligned_pct_id,
                CladeEvalOutcome::TWILIGHT_ZONE_DEEP_CLADE_ID_PCT,
                info.aligned_homologs,
                info.aligned_neff,
            )
        }
    };
    out.emit_skipped_chain(
        chain.chain_id,
        AuditSkippedCode::CladeConservationSkipped,
        msg,
    );
}

fn append_no_cluster_diagnostic(
    chain: &ChainViabilityDto,
    chain_kind: EvaluatedChainKind,
    out: &mut DiagnosticSink,
) {
    if chain_kind == EvaluatedChainKind::ShortPeptide1d && chain.homolog_count == 0 {
        out.emit_skipped_chain(
            chain.chain_id,
            AuditSkippedCode::ShortPeptideHomologySkipped,
            format!(
                "Chain is shorter than the {}-aa syncmer seed threshold ({} aa) on a large unfiltered vault; homology, 3D template, and clade epistasis checks skipped (1D biophysics, cleavage, buffer, and N-degron audits preserved).",
                pvault_core::search::SYNCMER_BYPASS_QUERY_LEN,
                chain.seq_len
            ),
        );
    } else {
        out.emit_skipped_chain(
            chain.chain_id,
            AuditSkippedCode::CladeConservationSkipped,
            "No homologous cluster matched in the active vault (Neff = 1.0); clade column conservation and co-evolutionary epistasis checks skipped.",
        );
    }
}

/// Positive-precondition identity and coverage thresholds for `CLADE_CONSERVATION_PASS`
/// (`INV-AUDIT-STAGE-SSOT-4`).
const CLADE_PASS_MIN_ALIGNED_PCT_ID: f32 = 30.0;
const CLADE_PASS_MIN_CORE_COV_PCT: usize = 60;

fn append_evaluated_clade_diagnostics(
    slice: &AuditedSlice<'_>,
    aligned_cols: u16,
    aligned_pct_id: f32,
    violations: &[ConstructColumnViolationDto],
    unaudited_segments: &[ConstructSpan1],
    out: &mut DiagnosticSink,
) {
    let chain = slice.chain;
    let cat = ConstructDiagnosticCategory::EvolutionaryEpistasis;
    let fitness = slice.fitness_outcome;
    let fitness_destabilizing = matches!(
        fitness,
        FitnessEvalOutcome::Scored {
            verdict: FitnessVerdict::DeleteriousWarning,
            ..
        }
    );
    let fold_truncated = slice.domain_completeness.is_truncated();
    let target_core_len = chain
        .cleavage_profile
        .as_ref()
        .and_then(|cp| cp.target_core_span)
        .map_or(chain.seq_len, |s| usize::from(s.len_u16()));
    let meets_pass_coverage = target_core_len > 0
        && usize::from(aligned_cols).saturating_mul(100)
            >= target_core_len.saturating_mul(CLADE_PASS_MIN_CORE_COV_PCT);
    let meets_pass_identity =
        aligned_pct_id.is_finite() && aligned_pct_id >= CLADE_PASS_MIN_ALIGNED_PCT_ID;
    if violations.is_empty()
        && !fitness_destabilizing
        && !fold_truncated
        && meets_pass_identity
        && meets_pass_coverage
    {
        out.emit_pass_chain(chain.chain_id, AuditPassCode::CladeConservationPass);
    } else if !violations.is_empty() {
        let explicit_parent_active =
            slice.has_explicit_parent || slice.fitness_outcome.is_explicit_parent_anchored();
        append_clade_violations_diagnostic(chain, violations, explicit_parent_active, out);
    } else if !fitness_destabilizing && !fold_truncated {
        // INV-W3C-HYGIENE-TOTALITY-3: total pass/issue/skip accounting for `Audited` clades that
        // had zero violations within the aligned span yet fell below the positive-verification
        // coverage (< 60%) or identity (< 30%) threshold (e.g., short conserved domain flanked by
        // unaligned/disordered regions).
        let cov_pct = usize::from(aligned_cols)
            .saturating_mul(100)
            .checked_div(target_core_len)
            .unwrap_or(0);
        let reason = match (meets_pass_coverage, meets_pass_identity) {
            (false, false) => format!(
                "Clade conservation pass withheld: aligned clade covers {aligned_cols}/{target_core_len} aa ({cov_pct}% < {CLADE_PASS_MIN_CORE_COV_PCT}% target-core threshold) at {aligned_pct_id:.1}% aligned identity (< {CLADE_PASS_MIN_ALIGNED_PCT_ID:.0}% threshold; 0 violations within aligned span)."
            ),
            (false, true) => format!(
                "Clade conservation pass withheld: aligned clade covers only {aligned_cols}/{target_core_len} aa ({cov_pct}% < {CLADE_PASS_MIN_CORE_COV_PCT}% target-core threshold; 0 violations within aligned span)."
            ),
            (true, false) => format!(
                "Clade conservation pass withheld: aligned clade identity {aligned_pct_id:.1}% is below the {CLADE_PASS_MIN_ALIGNED_PCT_ID:.0}% positive-verification threshold (0 violations within aligned span)."
            ),
            (true, true) => return,
        };
        out.emit_skipped_chain(
            chain.chain_id,
            AuditSkippedCode::CladeConservationSkipped,
            reason,
        );
    }
    let deeper_vault_clause = if is_deep_homolog_vault(slice.vault_name) {
        "Submit this segment as an isolated construct if it represents a distinct globular domain."
    } else {
        "Audit this segment against a deeper homologous vault or submit it as an isolated construct if it represents a distinct globular domain."
    };
    for &seg in unaudited_segments {
        out.emit_issue(
            AuditIssueDto::for_chain(
                chain.chain_id,
                AuditIssueSeverity::Info,
                cat,
                Some(seg),
                AuditIssueCode::UnauditedUnalignedSegment,
                format!(
                    "Unaligned non-tag segment aa {}..={} ({} aa) was not covered by any homologous clade alignment in the active vault and was not audited for evolutionary conservation.",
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
            ConstructDiagnosticCategory::EvolutionaryEpistasis,
            None,
            AuditIssueCode::ClusterHomologyMismatch,
            format!(
                "Explicitly pinned cluster #{}{fam_clause} has no significant sequence homology to the submitted construct ({} aligned column(s), {}% aligned identity); cluster-scoped conservation and epistasis were abstained.",
                mismatch.cluster_id.get(),
                mismatch.aligned_cols,
                mismatch.aligned_pct_id,
            ),
        )
        .with_remediation(
            "Omit cluster_id/family to let pvault discover the construct's true homologous cluster automatically, or verify that the pinned cluster belongs to this protein family.",
        ),
    );
    out.emit_skipped_chain(
        chain_id,
        AuditSkippedCode::CladeConservationSkipped,
        format!(
            "Explicitly pinned cluster #{}{fam_clause} has no significant homology to the submitted construct ({} aligned column(s), {}% aligned identity); clade column conservation check skipped.",
            mismatch.cluster_id.get(),
            mismatch.aligned_cols,
            mismatch.aligned_pct_id,
        ),
    );
}

fn append_no_cluster_and_novel_fold_diagnostics(
    slice: &AuditedSlice<'_>,
    out: &mut DiagnosticSink,
) {
    let chain = slice.chain;
    append_no_cluster_diagnostic(chain, slice.chain_kind, out);
    if slice.chain_kind != EvaluatedChainKind::ShortPeptide1d
        && matches!(slice.surface_cys_eval, SurfaceCysEval::Skipped)
    {
        let rem = if is_deep_homolog_vault(slice.vault_name) {
            "Predict a 3D structure (e.g., AlphaFold/ESMFold) before wet-lab synthesis."
        } else {
            "Predict a 3D structure (e.g., AlphaFold/ESMFold) or re-audit against a deeper homologous vault before wet-lab synthesis."
        };
        out.emit_issue(
            AuditIssueDto::for_chain(
                chain.chain_id,
                AuditIssueSeverity::Info,
                ConstructDiagnosticCategory::StructuralNovelty,
                None,
                AuditIssueCode::OrphanUnverifiedNovelFold,
                "Orphan / de novo construct matched neither a 3D structural template nor a homologous evolutionary cluster in the active vault; 3D foldability, cysteine disulfide pairing, and clade conservation are unverified (1D biophysical checks only).".to_owned(),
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
    let cat = ConstructDiagnosticCategory::EvolutionaryEpistasis;
    match slice.clade_outcome {
        CladeEvalOutcome::Audited {
            aligned_cols,
            aligned_pct_id,
            violations,
            unaudited_segments,
            ..
        } => {
            append_evaluated_clade_diagnostics(
                slice,
                *aligned_cols,
                *aligned_pct_id,
                violations,
                unaudited_segments,
                out,
            );
        }
        CladeEvalOutcome::UnalignedMismatch {
            aligned_cols,
            aligned_pct_id,
        } => {
            out.emit_skipped_chain(
                chain.chain_id,
                AuditSkippedCode::CladeConservationSkipped,
                format!(
                    "Construct did not align to target/forced cluster centroid ({aligned_cols} aligned columns, {aligned_pct_id:.1}% identity < {:.1}% threshold); clade column conservation check skipped.",
                    CladeEvalOutcome::MIN_ALIGNED_IDENTITY_PCT
                ),
            );
        }
        CladeEvalOutcome::UnrelatedExplicitPin(mismatch) => {
            append_unrelated_explicit_pin_diagnostics(chain.chain_id, mismatch, out);
        }
        CladeEvalOutcome::ShallowClade {
            cluster_homologs,
            aligned_homologs,
            neff,
            aligned_pct_id,
            reason,
        } => {
            append_shallow_clade_diagnostics(
                chain,
                slice.vault_name,
                ShallowCladeDiagInfo {
                    cluster_homologs: *cluster_homologs,
                    aligned_homologs: *aligned_homologs,
                    aligned_neff: CladeEvalOutcome::sanitize_aligned_neff(*neff),
                    aligned_pct_id: *aligned_pct_id,
                    reason: *reason,
                },
                out,
            );
        }
        CladeEvalOutcome::EmptyWhereFilter => {
            out.emit_issue(
                AuditIssueDto::for_chain(
                    chain.chain_id,
                    AuditIssueSeverity::Warning,
                    cat,
                    None,
                    AuditIssueCode::WhereFilterEmpty,
                    "Supplied WHERE / candidate_seqs filter matched 0 sequences in the active vault; homology search, clade conservation, and epistasis checks were evaluated against an empty candidate set (Neff = 1.0).".to_owned(),
                )
                .with_remediation(
                    "Broaden or remove the WHERE filter predicate so homologous sequences are included in clade conservation and epistasis evaluation.",
                ),
            );
        }
        CladeEvalOutcome::NoCluster => {
            append_no_cluster_and_novel_fold_diagnostics(slice, out);
        }
    }
    if matches!(
        slice.fitness_outcome,
        FitnessEvalOutcome::ExplicitParentMismatch(_)
    ) || !matches!(slice.clade_outcome, CladeEvalOutcome::EmptyWhereFilter)
    {
        append_chain_fitness_track(slice, out);
    }
    append_rescue_track_diagnostics(slice, out);
    append_backup_ortholog_diagnostic(slice, out);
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
            slice.vault_name,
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

/// Minimum positive apo-backbone `ProteinMPNN` ΔΔG threshold (`+0.5`) required to surface
/// `INFO: STABILITY_FUNCTION_TRADEOFF` when an active escalated conservation violation is present
/// (`INV-A3-TRADEOFF-DIAG-2`; Shoichet et al. 1995; Tokuriki & Tawfik 2009).
const STABILITY_FUNCTION_TRADEOFF_MIN_DDG: f32 = 0.5;

/// Closed unit-safe apo-backbone stabilization signal triggering `STABILITY_FUNCTION_TRADEOFF`.
#[derive(Copy, Clone, Debug, PartialEq)]
enum TradeoffStabilitySignal {
    MpnnNats(f32),
    Mpnn3dOnlyBits(f32),
}

impl TradeoffStabilitySignal {
    #[inline]
    fn from_summary(summary: &pvault_core::epistasis::ConstructFitnessSummary) -> Option<Self> {
        if summary.mutated_positions == 0
            || summary.fitness_source == Some(pvault_core::epistasis::FitnessSource::MsaOnly)
        {
            return None;
        }
        if let Some(ddg) = summary
            .mpnn_3d_delta_e
            .filter(|v| v.is_finite() && *v > STABILITY_FUNCTION_TRADEOFF_MIN_DDG)
        {
            return Some(Self::MpnnNats(ddg));
        }
        if summary.fitness_source == Some(pvault_core::epistasis::FitnessSource::Mpnn3dOnly)
            && summary.delta_e_total.is_finite()
            && summary.delta_e_total > STABILITY_FUNCTION_TRADEOFF_MIN_DDG
        {
            return Some(Self::Mpnn3dOnlyBits(summary.delta_e_total));
        }
        None
    }

    fn format_ddg(self) -> String {
        match self {
            Self::MpnnNats(v) => format!("{v:+.2} nats"),
            Self::Mpnn3dOnlyBits(v) => format!("{v:+.2} bits"),
        }
    }
}

/// Emits `INFO: STABILITY_FUNCTION_TRADEOFF` whenever apo-backbone `ProteinMPNN` strongly favors
/// a substitution (`> +0.5`) while evolutionary conservation simultaneously flags an active
/// escalated `UltraconservedError` or `ConservativeWarning` (`INV-A3-TRADEOFF-DIAG-2`).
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
    if !clade.has_escalated_conservation_violation() {
        return;
    }
    let top_span = clade
        .violations()
        .iter()
        .filter(|v| {
            matches!(
                v.severity_tier,
                ViolationSeverityTier::UltraconservedError
                    | ViolationSeverityTier::ConservativeWarning
            )
        })
        .min_by(|a, b| cmp_violation_priority(a, b))
        .and_then(|v| v.query_pos_1based)
        .and_then(|pos| ConstructSpan1::try_new(pos, pos));
    out.emit_issue(
        AuditIssueDto::for_chain(
            chain.chain_id,
            AuditIssueSeverity::Info,
            ConstructDiagnosticCategory::EvolutionaryEpistasis,
            top_span,
            AuditIssueCode::StabilityFunctionTradeoff,
            format!(
                "3D apo-backbone stability (ProteinMPNN ΔΔG = {}) favors this substitution, but evolutionary conservation flags an active-site / conserved-column violation — likely a stability–function tradeoff (catalytic or binding knockout) rather than a beneficial design (Shoichet et al. 1995; Tokuriki & Tawfik 2009).",
                signal.format_ddg()
            ),
        )
        .with_remediation(
            "Verify catalytic or ligand-binding activity experimentally before retaining this substitution, or revert to the conserved wild-type residue.",
        ),
    );
}

/// Returns `true` when `vault_name` already targets a deep homologous/metagenomic vault
/// (e.g. `uniref30*`, `envdb*`, `mgnify*`, `bfd*`) so hints never suggest switching to the
/// already-active vault or to unregistered dataset filenames (`INV-W3B-VAULT-AWARE-HINT-4`,
/// `INV-AUDIT-STAGE-SSOT-4`).
#[inline]
fn is_deep_homolog_vault(vault_name: Option<&str>) -> bool {
    let Some(raw) = vault_name.map(str::trim).filter(|s| !s.is_empty()) else {
        return false;
    };
    let base = raw.rsplit(['/', '\\']).next().unwrap_or(raw);
    let stem = base
        .strip_suffix(".pvault")
        .or_else(|| base.strip_suffix(".PVAULT"))
        .unwrap_or(base)
        .to_ascii_lowercase();
    stem.contains("uniref")
        || stem.contains("envdb")
        || stem.contains("mgnify")
        || stem.contains("bfd")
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
        let preview = summary
            .unscored_out_of_domain_positions
            .iter()
            .take(4)
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        let extra = summary
            .unscored_out_of_domain_positions
            .len()
            .saturating_sub(4);
        if extra > 0 {
            format!(
                "; {} unscored out-of-domain position(s): aa {preview} (+{extra} more)",
                summary.unscored_out_of_domain_positions.len()
            )
        } else {
            format!(
                "; {} unscored out-of-domain position(s): aa {preview}",
                summary.unscored_out_of_domain_positions.len()
            )
        }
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
            "Revert strongly negative 3D structural substitutions at buried core or active-site positions (inspect violations[] or run windowed in-silico DMS to identify stabilizing reversions).",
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
            "Revert strongly negative evolutionary substitutions at ultraconserved or buried 3D core sites (inspect violations[] or run windowed in-silico DMS to identify stabilizing reversions).",
        )
    };
    let score_clause = if summary.delta_e_total.is_finite() && summary.delta_e_total < -1.0 {
        format!("ΔE = {:+.2} < -1.00", summary.delta_e_total)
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
            ConstructDiagnosticCategory::EvolutionaryEpistasis,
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
    vault_name: Option<&str>,
    out: &mut DiagnosticSink,
) {
    let ref_label = reference.format_score_reference_label();
    let preview = unscored_positions
        .iter()
        .take(4)
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    let extra = unscored_positions.len().saturating_sub(4);
    let pos_clause = if extra > 0 {
        format!("aa {preview} (+{extra} more)")
    } else if !preview.is_empty() {
        format!("aa {preview}")
    } else {
        "outside the scored domain".to_owned()
    };
    let scoring_subject = if reference.is_structure_template() {
        "3D structural ΔE fitness scoring (Dauparas et al., 2022; ProteinMPNN)"
    } else {
        "Mutational ΔE fitness scoring"
    };
    let upgrade_hint = if is_deep_homolog_vault(vault_name) {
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
            "Mutational ΔE fitness scoring abstained: unanchored query {relation}; confirmed active-site or cofactor-contact violation(s) are reported separately above, while full mutational ΔE requires an explicit reference parent or cluster (use {hint_list})."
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

fn format_explicit_parent_mismatch_message(
    kind: &crate::chain_eval::outcomes::ExplicitParentMismatchKind,
) -> String {
    use crate::chain_eval::outcomes::ExplicitParentMismatchKind;
    match kind {
        ExplicitParentMismatchKind::LowAlignedIdentity {
            aligned_pct_id,
            reference,
        } => {
            let ref_label = reference.format_score_reference_label();
            format!(
                "Mutational ΔE fitness scoring abstained: aligned identity to {ref_label} is {aligned_pct_id:.1}% (< 90.0% parent-reference threshold; natural ortholog divergence is not scored as engineered point mutations)."
            )
        }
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

fn append_fitness_outcome_diagnostic(
    chain: &ChainViabilityDto,
    fitness: &FitnessEvalOutcome,
    has_confirmed_active_site_defect: bool,
    vault_name: Option<&str>,
    suite: super::AuditSuiteRequest,
    out: &mut DiagnosticSink,
) {
    match fitness {
        FitnessEvalOutcome::Scored {
            summary,
            verdict,
            reference,
            ..
        } => {
            if *verdict == FitnessVerdict::DeleteriousWarning {
                append_destabilizing_fitness_warning(chain, summary, reference, out);
            }
        }
        FitnessEvalOutcome::ExplicitParentMismatch(kind) => {
            let msg = format_explicit_parent_mismatch_message(kind);
            out.emit_issue(
                AuditIssueDto::for_chain(
                    chain.chain_id,
                    AuditIssueSeverity::Warning,
                    ConstructDiagnosticCategory::EvolutionaryEpistasis,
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
            let ref_label = reference.format_score_reference_label();
            out.emit_skipped_chain(
                chain.chain_id,
                AuditSkippedCode::EpistasisFitnessSkipped,
                format!(
                    "Mutational ΔE fitness scoring abstained: aligned identity to {ref_label} is {aligned_pct_id:.1}% (< 90.0% parent-reference threshold; natural ortholog divergence is not scored as engineered point mutations)."
                ),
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
                vault_name,
                out,
            );
        }
    }
}

pub(crate) fn format_pross_skip_message(
    pross_outcome: &RescueTrackOutcome<pvault_3d::ProssRescueMutationDto, ProssRescueAbstention>,
    vault_name: Option<&str>,
    serp_is_skipped: bool,
) -> Option<String> {
    let serp_suffix = if serp_is_skipped {
        ""
    } else {
        " (3D SERp patch screening preserved)"
    };
    let retry_clause = if is_deep_homolog_vault(vault_name) {
        ""
    } else {
        "; retry against a deeper homologous vault (e.g. 'uniref30_2601')"
    };
    match pross_outcome {
        RescueTrackOutcome::NotRequested => Some(
            "Mutagenic 3D PROSS/SERp rescue variants not requested (opt-in via include_rescue=true)."
                .to_owned(),
        ),
        RescueTrackOutcome::Skipped(ProssRescueAbstention::NoLinked3d) => Some(
            "No linked .p3d 3D structure resolved for this chain; 3D PROSS surface solubilization and SERp patch rescue skipped."
                .to_owned(),
        ),
        RescueTrackOutcome::Skipped(ProssRescueAbstention::ShallowClade {
            clade_neff,
            sampled_rows,
        }) => Some(format!(
            "3D PROSS surface solubilization skipped: primary clade evolutionary depth is too shallow (Neff = {clade_neff:.1} < {MIN_PROSS_MSA_NEFF:.1}, {sampled_rows} sampled row(s)){retry_clause}{serp_suffix}."
        )),
        RescueTrackOutcome::Skipped(ProssRescueAbstention::OrphanNoCluster) => Some(format!(
            "3D PROSS surface solubilization skipped: orphan construct has no homologous cluster (Neff = 1.0 < {MIN_PROSS_MSA_NEFF:.1}){retry_clause}{serp_suffix}."
        )),
        RescueTrackOutcome::Skipped(ProssRescueAbstention::ColloidalChargeBlocked) => Some(format!(
            "3D PROSS surface solubilization skipped: all candidate mutations moved the construct deeper into the Bjellqvist pH 7.40 isoelectric precipitation zone (|7.40 - pI| <= 0.50 or |Z| < 1.50){serp_suffix}."
        )),
        RescueTrackOutcome::Skipped(ProssRescueAbstention::AntibodyIgV) => Some(format!(
            "3D PROSS surface solubilization skipped: immunoglobulin variable domain detected (Goldenzweig et al., 2016 — somatic hypermutation inflates CDR entropy, so unconstrained MSA-entropy PROSS abstains to protect antigen-binding loops){serp_suffix}."
        )),
        RescueTrackOutcome::Skipped(ProssRescueAbstention::OuterMembraneBetaBarrel) => Some(format!(
            "3D PROSS surface solubilization skipped: outer-membrane β-barrel detected — lipid-facing transmembrane β-strands require hydrophobic membrane-contact surfaces unsuitable for soluble cytosolic PROSS surface solubilization (Goldenzweig et al., 2016){serp_suffix}."
        )),
        RescueTrackOutcome::Skipped(ProssRescueAbstention::FatalTmTopologyConflict) => Some(
            "3D PROSS/SERp surface solubilization skipped: integral transmembrane helices are retained under Cytosolic intent (soluble surface-solubilizing mutations cannot solubilize an integral membrane fold; switch intent to Membrane or crop to an autonomous 0-TM soluble domain).".to_owned(),
        ),
        RescueTrackOutcome::Skipped(ProssRescueAbstention::MembraneIntent) => Some(format!(
            "3D PROSS surface solubilization skipped under Membrane expression intent (Goldenzweig et al., 2016 PROSS targets soluble aqueous globular surfaces rather than detergent/lipid-embedded membrane proteins){serp_suffix}."
        )),
        RescueTrackOutcome::Skipped(ProssRescueAbstention::NonGlobularFold) => Some(format!(
            "3D PROSS surface solubilization skipped: 3D fold authority classified this chain as non-globular / intrinsically disordered (Goldenzweig et al., 2016 requires a compact folded globular domain){serp_suffix}."
        )),
        RescueTrackOutcome::Skipped(ProssRescueAbstention::AllCandidatesGatedOut {
            gate_rejections,
            max_sap_8a,
        }) => {
            let breakdown = gate_rejections.format_non_zero_breakdown();
            let detail = if breakdown.is_empty() {
                "all exposed hydrophobic patch candidates were gated out".to_owned()
            } else {
                format!("per-gate rejections: {breakdown}")
            };
            Some(format!(
                "3D PROSS surface solubilization returned 0 surviving mutations despite {} qualifying hydrophobic surface site(s) (max SAP-8Å = {max_sap_8a:.2}; {detail}){serp_suffix}.",
                gate_rejections.sap_qualifying_sites
            ))
        }
        RescueTrackOutcome::NoneNeeded => Some(format!(
            "3D PROSS surface solubilization returned 0 mutations: solvent-exposed surface is already hydrophilic (no qualifying hydrophobic surface patches requiring rescue){serp_suffix}."
        )),
        RescueTrackOutcome::Proposed(_) => None,
    }
}

fn format_serp_skip_message(
    serp_outcome: &RescueTrackOutcome<pvault_3d::SerpPatchDto, SerpRescueAbstention>,
    vault_name: Option<&str>,
) -> Option<String> {
    let retry_clause = if is_deep_homolog_vault(vault_name) {
        ""
    } else {
        "; retry against a deeper homologous vault (e.g. 'uniref30_2601')"
    };
    match serp_outcome {
        RescueTrackOutcome::Skipped(SerpRescueAbstention::NonGlobularFold) => Some(
            "3D SERp crystallization patch screening skipped: 3D fold authority classified this chain as non-globular / intrinsically disordered (Goldschmidt et al., 2007 applicability domain requires a compact globular fold with patch pLDDT >= 70).".to_owned(),
        ),
        RescueTrackOutcome::Skipped(SerpRescueAbstention::MembraneIntent) => Some(
            "3D SERp crystallization patch screening skipped under Membrane expression intent (Derewenda SERp targets soluble globular crystal-contact loops).".to_owned(),
        ),
        RescueTrackOutcome::Skipped(SerpRescueAbstention::ColloidalChargeBlocked) => Some(
            "3D SERp crystallization patch screening skipped: all candidate patches moved the construct into or deeper into the Bjellqvist pH 7.40 isoelectric precipitation zone (|7.40 - pI| <= 0.50 or |Z| < 1.50).".to_owned(),
        ),
        RescueTrackOutcome::Skipped(SerpRescueAbstention::ShallowClade {
            clade_neff,
            sampled_rows,
        }) => Some(format!(
            "3D SERp crystallization patch screening skipped: primary clade evolutionary depth is too shallow (Neff = {clade_neff:.1} < {CLADE_MIN_NEFF:.1}, {sampled_rows} sampled row(s); Goldschmidt et al., 2007 requires evolutionary conservation alongside surface entropy{retry_clause})."
        )),
        RescueTrackOutcome::Skipped(SerpRescueAbstention::OrphanNoCluster) => Some(format!(
            "3D SERp crystallization patch screening skipped: orphan construct has no homologous cluster (Neff = 1.0 < {CLADE_MIN_NEFF:.1}; Goldschmidt et al., 2007 requires evolutionary conservation alongside surface entropy{retry_clause})."
        )),
        RescueTrackOutcome::NotRequested
        | RescueTrackOutcome::Skipped(
            SerpRescueAbstention::NoLinked3d | SerpRescueAbstention::FatalTmTopologyConflict,
        )
        | RescueTrackOutcome::NoneNeeded
        | RescueTrackOutcome::Proposed(_) => None,
    }
}

fn append_rescue_track_diagnostics(slice: &AuditedSlice<'_>, out: &mut DiagnosticSink) {
    let chain = slice.chain;
    let collapse_pross_opt_out = matches!(slice.pross_outcome, RescueTrackOutcome::NotRequested)
        && slice.opt_out_collapse_mask.collapses_pross_rescue();
    if !collapse_pross_opt_out
        && let Some(message) = format_pross_skip_message(
            slice.pross_outcome,
            slice.vault_name,
            slice.serp_outcome.is_skipped(),
        )
    {
        out.emit_skipped_chain(
            chain.chain_id,
            AuditSkippedCode::ProssRescueSkipped,
            message,
        );
    }
    if let Some(message) = format_serp_skip_message(slice.serp_outcome, slice.vault_name) {
        out.emit_skipped_chain(chain.chain_id, AuditSkippedCode::SerpRescueSkipped, message);
    }
}

/// Single-source-of-truth policy gate for emitting `SOLUBLE_ORTHOLOG_RESCUE_AVAILABLE`
/// (`INV-6`, `INV-AUDIT-STAGE-SSOT-4`, `INV-AUDIT-ADT-TRUST-7`, `INV-AUDIT-ORTHOLOG-RESCUE-GATE-7`):
/// excludes antibody Ig-V chains, OMP β-barrels, 100%-disordered IDPs (`AllDisordered3d`), and
/// uncroppable integral multi-pass membrane proteins (`Cytosolic` + `MultiPassTm`) uniformly;
/// emits the rescue issue ONLY when `include_rescue` is active on an eligible fold or the
/// construct exhibits an active solubility, croppable single-pass TM, 3D extreme hydrophobic
/// patch (`HYDROPHOBIC_SURFACE_PATCH_3D`), or eligible unmodeled GRAVY defect.
pub(crate) fn chain_warrants_ortholog_rescue(
    chain: &ChainViabilityDto,
    policy: AuditPolicyContext,
    biology: ChainBiologyClass,
    structural_regime: crate::chain_eval::Structural3dRegime,
    one_d_ctx: super::OneDDiagnosticsContext,
) -> bool {
    if biology.ig_class.is_antibody_ig_v()
        || biology.topology.is_outer_membrane_beta_barrel()
        || matches!(
            structural_regime,
            crate::chain_eval::Structural3dRegime::AllDisordered3d
        )
        || (policy.intent == ConstructCompartmentIntent::Cytosolic
            && biology.topology.is_multi_pass_tm())
    {
        return false;
    }
    if policy.include_rescue {
        return true;
    }
    let intent = policy.intent;
    if intent != ConstructCompartmentIntent::Membrane && chain.tm_helices > 0 {
        return true;
    }
    if intent == ConstructCompartmentIntent::Cytosolic
        && policy.effective_host.is_ecoli()
        && chain.protein_sol_score.is_some_and(|s| {
            s.is_finite() && s < pvault_core::biophysics::PROTEIN_SOL_LOW_THRESHOLD
        })
    {
        return true;
    }
    if evaluate_hydrophobic_surface_3d_outcome(chain, policy, biology, structural_regime)
        == super::HydrophobicSurface3dOutcome::Warning
    {
        return true;
    }
    super::one_d_and_topology::is_positive_gravy_hydrophobic_active(chain, policy, one_d_ctx)
        .is_some()
}

fn append_backup_ortholog_diagnostic(slice: &AuditedSlice<'_>, out: &mut DiagnosticSink) {
    let chain = slice.chain;
    let biology = slice.biology;
    let ortholog_ctx = slice.ortholog_ctx;
    if biology.ig_class.is_antibody_ig_v() || biology.topology.is_outer_membrane_beta_barrel() {
        return;
    }
    let Some(top_orth) = chain.backup_orthologs.first() else {
        return;
    };
    if !chain_warrants_ortholog_rescue(
        chain,
        slice.policy,
        biology,
        slice.structural_regime,
        slice.one_d_ctx,
    ) {
        return;
    }
    let id_clause = top_orth
        .pct_id_to_query
        .map_or_else(String::new, |qid| format!(", {qid}% query id"));
    let count = chain.backup_orthologs.len();
    let (message, remediation) = match ortholog_ctx {
        OrthologComplexContext::MonomerOrHomomer => (
            format!(
                "{count} soluble 0-TM backup ortholog(s) available in cluster (top: {} [{}], {} aa{id_clause}, GRAVY {:+.2}, {} Cys).",
                top_orth.accession,
                top_orth.taxon_label,
                top_orth.seq_len,
                top_orth.gravy,
                top_orth.cys_count,
            ),
            format!(
                "Swap construct to soluble ortholog {} if wild-type expression fails.",
                top_orth.accession
            ),
        ),
        OrthologComplexContext::Heteromer {
            top_in_paired_species: true,
        } => (
            format!(
                "{count} soluble 0-TM backup ortholog(s) available in cluster (top: {} [{}], co-evolving paired-species taxon, {} aa{id_clause}, GRAVY {:+.2}, {} Cys); verify heteromer interface compatibility before single-subunit swap.",
                top_orth.accession,
                top_orth.taxon_label,
                top_orth.seq_len,
                top_orth.gravy,
                top_orth.cys_count,
            ),
            format!(
                "Ortholog {} shares a co-evolving paired-species taxon with this complex, but swapping a single heteromer subunit can still disrupt binding interfaces unless partner subunits are co-swapped or conserved interface residues are verified.",
                top_orth.accession
            ),
        ),
        OrthologComplexContext::Heteromer {
            top_in_paired_species: false,
        } => (
            format!(
                "{count} soluble 0-TM backup ortholog(s) available in cluster (top: {} [{}], {} aa{id_clause}, GRAVY {:+.2}, {} Cys); heteromer subunit swap carries interface-compatibility risk.",
                top_orth.accession,
                top_orth.taxon_label,
                top_orth.seq_len,
                top_orth.gravy,
                top_orth.cys_count,
            ),
            format!(
                "Exercise heteromer interface caution before swapping a single subunit to {}: cross-species substitution can disrupt heteromer binding interfaces unless partner subunits are co-swapped or conserved interface residues are verified.",
                top_orth.accession
            ),
        ),
    };
    out.emit_issue(
        AuditIssueDto::for_chain(
            chain.chain_id,
            AuditIssueSeverity::Info,
            ConstructDiagnosticCategory::EvolutionaryEpistasis,
            None,
            AuditIssueCode::SolubleOrthologRescueAvailable,
            message,
        )
        .with_remediation(remediation)
        .with_typed_action(DiagnosticAction::SwapOrtholog(top_orth.accession.clone())),
    );
}

/// Emits single-pass complex-scoped (`chain_id: None`) opt-out `Skipped` diagnostics on
/// multi-chain reports (`>= 2` non-duplicate chains, zero short-circuited chains) corresponding
/// to the per-chain skips suppressed via [`ComplexOptOutCollapseMask`] (`INV-W1C-7`,
/// `INV-AUDIT-WRITEONLY-SINK-1`).
pub(crate) fn emit_complex_opt_out_skipped_diagnostics(
    non_dup_count: usize,
    mask: ComplexOptOutCollapseMask,
    policy: AuditPolicyContext,
    sink: &mut DiagnosticSink,
) {
    if mask.collapses_pross_rescue() {
        sink.emit_skipped_complex(
            AuditSkippedCode::ProssRescueSkipped,
            format!(
                "All {non_dup_count} unique chains: mutagenic 3D PROSS/SERp rescue variants not requested (opt-in via include_rescue=true)."
            ),
        );
    }
    if mask.collapses_secreted_nglyc() {
        let msg = if !policy.effective_host.has_eukaryotic_er_ost()
            && policy.intent != ConstructCompartmentIntent::Cytosolic
        {
            format!(
                "All {non_dup_count} unique chains: expression host is 'E. coli' under '{}' intent; eukaryotic ER/Golgi OST N-linked glycosylation sequon check skipped.",
                policy.intent.as_str()
            )
        } else {
            format!(
                "All {non_dup_count} unique chains: expression intent is '{}' (not Secreted/Membrane); eukaryotic ER/Golgi N-linked glycosylation sequon check skipped.",
                policy.intent.as_str()
            )
        };
        sink.emit_skipped_complex(AuditSkippedCode::SecretedNglycSkipped, msg);
    }
    if mask.collapses_cytosolic_protein_sol() {
        let msg = if policy.intent == ConstructCompartmentIntent::Cytosolic
            && !policy.effective_host.is_ecoli()
        {
            format!(
                "All {non_dup_count} unique chains: expression host is '{}' (not E. coli); E. coli cell-free Protein-Sol solubility prediction skipped.",
                policy.effective_host.display_label()
            )
        } else {
            format!(
                "All {non_dup_count} unique chains: expression intent is '{}' (not Cytosolic); E. coli cell-free Protein-Sol solubility prediction skipped.",
                policy.intent.as_str()
            )
        };
        sink.emit_skipped_complex(AuditSkippedCode::CytosolicExpressionSolubilitySkipped, msg);
    }
    if mask.collapses_n_degron() {
        sink.emit_skipped_complex(
            AuditSkippedCode::NDegronSkipped,
            format!(
                "All {non_dup_count} unique chains: cytosolic Arg/N-end rule check skipped under Secreted intent."
            ),
        );
    }
}
