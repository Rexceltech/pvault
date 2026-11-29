//! 3D Surface/Cysteine/Electrostatic, Evolutionary Conservation, & PDB Novelty Diagnostic Builders
//! (`pvault_query::service::audit::diagnostics::surface_and_evolution`).

use super::{AuditDiagnosticCode, make_chain_pass_diagnostic};
use crate::chain_eval::{
    ChainAuditExecutionMode, ChainBiologyClass, CladeEvalOutcome, DeepCladeEvidence,
    DomainCompleteness, FitnessEvalOutcome, FitnessVerdict, InterchainDisulfideCoverage,
    MonomericSecretedCysGuardReason, ProtectedMonomericSecretedCys, RescueTrackOutcome,
    ShallowCladeReason, SurfaceCysEval, UnmodeledSecretedCysGuard,
};
use crate::dto::{
    AuditPolicyContext, ChainSurfaceAuditDto, ChainViabilityDto, ConstructColumnViolationDto,
    ConstructDefectKind, ConstructDiagnosticItemDto, ConstructNoveltyStatus, DiagnosticActionKind,
    SharedPdbAssemblyDto,
};
use crate::rescue::{MIN_PROSS_MSA_NEFF, ProssRescueAbstention, SerpRescueAbstention};
use crate::surface_and_rescue::CLADE_MIN_NEFF;
use crate::{DisulfideClass, classify_disulfide_pair};
use pvault_core::biophysics::{
    ConstructCompartmentIntent, ConstructDiagnosticCategory, ConstructDiagnosticSeverity,
    EffectiveExpressionHost,
};
use pvault_core::types::{ConstructPos1, ConstructSpan1, StructureSource};
use pvault_query::reader::ViolationSeverityTier;

fn append_truncated_globular_domain_diagnostic(
    chain: &ChainViabilityDto,
    domain_completeness: DomainCompleteness,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    if let DomainCompleteness::TruncatedFold {
        broken_native_contacts,
        native_intra_contacts,
        aligned_domain_cov_pct,
    } = domain_completeness
    {
        out.push(
            ConstructDiagnosticItemDto::for_chain(
                chain,
                ConstructDiagnosticSeverity::Warning,
                ConstructDiagnosticCategory::SurfaceAndDisulfide,
                None,
                AuditDiagnosticCode::TruncatedGlobularDomain,
                format!(
                    "Construct truncates a contiguous 3D globular domain ({aligned_domain_cov_pct}% domain coverage, severing {broken_native_contacts}/{native_intra_contacts} native Cα <= 8.0 Å intra-domain core contacts; Siddiqui & Barton 1995 DOMAK SV < 50.0)."
                ),
            )
            .with_remediation(
                "Extend construct termini to encompass the full intact globular domain boundary rather than bisecting its hydrophobic core.",
            ),
        );
    }
}

/// Cohesive borrowed context for 3D surface and 1D cysteine redox diagnostic formatting.
pub(super) struct SurfaceAndCysDiagCtx<'a> {
    pub(super) surface_cys_eval: &'a SurfaceCysEval,
    pub(super) domain_completeness: DomainCompleteness,
    pub(super) policy: AuditPolicyContext,
    pub(super) biology: ChainBiologyClass,
    pub(super) post_sp_cys_count: u16,
    pub(super) one_d_ctx: super::OneDDiagnosticsContext,
}

pub(super) fn append_chain_surface_and_cys_diagnostics(
    chain: &ChainViabilityDto,
    ctx: &SurfaceAndCysDiagCtx<'_>,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    append_truncated_globular_domain_diagnostic(chain, ctx.domain_completeness, out);
    match ctx.surface_cys_eval {
        SurfaceCysEval::Audited { .. } => {
            append_chain_3d_surface_diagnostics(
                chain,
                ctx.surface_cys_eval,
                ctx.policy,
                ctx.biology,
                ctx.post_sp_cys_count,
                out,
            );
            return;
        }
        SurfaceCysEval::Skipped => {}
    }
    out.push(ConstructDiagnosticItemDto::for_chain(
        chain,
        ConstructDiagnosticSeverity::Skipped,
        ConstructDiagnosticCategory::SurfaceAndDisulfide,
        None,
        AuditDiagnosticCode::Surface3dSkipped,
        "No linked .p3d 3D structure with sufficient coverage (>= 50% and >= 30 aa, or >= 90% coverage / >= 80% identity / >= 15 aa for experimental PDB templates) resolved for this chain; 3D cysteine redox and disulfide geometry checks skipped.".to_owned(),
    ));
    append_1d_cysteine_fallback_diagnostics(chain, ctx, out);
}

fn append_1d_cysteine_fallback_diagnostics(
    chain: &ChainViabilityDto,
    ctx: &SurfaceAndCysDiagCtx<'_>,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    let policy = ctx.policy;
    let intent = policy.intent;
    let post_sp_cys_count = ctx.post_sp_cys_count;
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
                "Maintain 1-5 mM TCEP/DTT reducing buffer hygiene with appropriate metal/cofactor supplementation; do NOT express in oxidizing SHuffle/Origami strains or Secreted pathway."
            } else {
                "Maintain 1-5 mM TCEP/DTT reducing buffer hygiene with appropriate metal/cofactor supplementation; do NOT reroute this intracellular metalloprotein to the oxidizing Secreted pathway."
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
        out.push(
            ConstructDiagnosticItemDto::for_chain(
                chain,
                ConstructDiagnosticSeverity::Info,
                ConstructDiagnosticCategory::SurfaceAndDisulfide,
                None,
                AuditDiagnosticCode::CysteineRedoxRisk,
                message,
            )
            .with_remediation(remediation),
        );
    } else if post_sp_cys_count % 2 == 1 && intent == ConstructCompartmentIntent::Secreted {
        out.push(
            ConstructDiagnosticItemDto::for_chain(
                chain,
                ConstructDiagnosticSeverity::Warning,
                ConstructDiagnosticCategory::SurfaceAndDisulfide,
                None,
                AuditDiagnosticCode::OddCysteineCountSecreted,
                format!(
                    "Odd mature cysteine count ({post_sp_cys_count} Cys) under oxidizing Secreted intent leaves at least 1 unpaired thiol."
                ),
            )
            .with_remediation(
                "Identify and mutate the unpaired free cysteine to Ser/Ala to prevent intermolecular dimerization.",
            ),
        );
    } else if super::LowComplexityEntropyEvidence::resolve(chain, ctx.one_d_ctx).is_none() {
        let effective_cys = if intent == ConstructCompartmentIntent::Secreted {
            post_sp_cys_count
        } else {
            chain.cys_count
        };
        out.push(make_chain_pass_diagnostic(
            chain,
            ConstructDiagnosticCategory::SurfaceAndDisulfide,
            None,
            AuditDiagnosticCode::Cysteine1dCountPass,
            format!(
                "1D cysteine count ({effective_cys} Cys) is compatible with {} expression intent.",
                intent.as_str()
            ),
        ));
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
    out: &mut Vec<ConstructDiagnosticItemDto>,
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
                "Switch compartment intent to Membrane (oxidizing membrane expression in detergent/nanodisc) rather than reducing E. coli cytoplasm."
            } else {
                "Switch compartment intent to Membrane (oxidizing eukaryotic membrane expression in detergent/nanodisc) rather than reducing cytoplasm."
            },
            Some((DiagnosticActionKind::SwitchIntent, "membrane")),
        ),
        DisulfideCytosolicActionPolicy::SuppressActionMembraneOrOmp => (
            if is_ecoli {
                "Express in an oxidizing cytoplasm strain (SHuffle T7 / Origami trxB-/gor- or CyDisCo) or switch compartment intent to Membrane (detergent/liposome refolding or native membrane expression)."
            } else {
                "Switch compartment intent to Membrane (native eukaryotic ER/membrane translocation with detergent/nanodisc solubilization) rather than reducing cytoplasm."
            },
            None,
        ),
        DisulfideCytosolicActionPolicy::SuppressActionCytosolicAuthority => (
            if is_ecoli {
                "Express in an oxidizing cytoplasm strain (SHuffle T7 / Origami trxB-/gor- or CyDisCo co-expression) to form native cytosolic disulfides without mistargeting this intracellular enzyme to the secretory pathway."
            } else {
                "Co-express a cytosolic sulfhydryl oxidase / isomerase system (e.g., CyDisCo) or oxidize purified protein in vitro using a controlled GSH/GSSG redox buffer without mistargeting this intracellular enzyme to the secretory pathway."
            },
            None,
        ),
        DisulfideCytosolicActionPolicy::SwitchToSecreted => (
            if is_ecoli {
                "Express in an oxidizing cytoplasm strain (SHuffle / Origami trxB-/gor-) or switch compartment intent to Secreted."
            } else {
                "Switch compartment intent to Secreted (oxidizing ER lumen with PDI/Ero1 disulfide catalysis) rather than reducing cytoplasm."
            },
            Some((DiagnosticActionKind::SwitchIntent, "secreted")),
        ),
    };
    let mut item = ConstructDiagnosticItemDto::for_chain(
        chain,
        ConstructDiagnosticSeverity::Warning,
        ConstructDiagnosticCategory::SurfaceAndDisulfide,
        span,
        AuditDiagnosticCode::DisulfideInCytosolic,
        message,
    )
    .with_remediation(remediation);
    if let Some((kind, payload)) = action {
        item = item.with_action(kind, payload);
    }
    out.push(item);
}

fn format_catalytic_redox_note(
    surf: Option<&ChainSurfaceAuditDto>,
    catalytic_cxxc_count: u16,
    catalytic_flavoprotein_cxxxxc_count: u16,
    flavoprotein_cxxxxc_pairs: &[[ConstructPos1; 2]],
    policy: AuditPolicyContext,
) -> String {
    if policy.intent != ConstructCompartmentIntent::Cytosolic
        || (catalytic_cxxc_count == 0 && catalytic_flavoprotein_cxxxxc_count == 0)
    {
        return String::new();
    }
    let oxidizing_target = if policy.effective_host.is_ecoli() {
        "periplasm/SHuffle"
    } else {
        "oxidizing ER"
    };
    let mut note = String::new();
    if catalytic_cxxc_count > 0 {
        let pairs_preview = surf
            .map(|s| {
                s.disulfide_pairs
                    .iter()
                    .filter(|p| {
                        classify_disulfide_pair(p.res_i_1based.get(), p.res_j_1based.get())
                            == DisulfideClass::CatalyticVicinalCxxC
                    })
                    .map(|p| format!("Cys{}-Cys{}", p.res_i_1based, p.res_j_1based))
                    .collect::<Vec<_>>()
                    .join(", ")
            })
            .unwrap_or_default();
        let detail = if pairs_preview.is_empty() {
            String::new()
        } else {
            format!(" [{pairs_preview}]")
        };
        let _ = std::fmt::Write::write_fmt(
            &mut note,
            format_args!(
                "; {catalytic_cxxc_count} vicinal catalytic CxxC active-site redox dithiol(s){detail} exempt from cytosolic oxidizing-compartment warning (cycles reversibly in cytosolic redox enzymes without requiring {oxidizing_target})"
            ),
        );
    }
    if catalytic_flavoprotein_cxxxxc_count > 0 {
        let pairs_preview = flavoprotein_cxxxxc_pairs
            .iter()
            .map(|&[i, j]| format!("Cys{i}-Cys{j}"))
            .collect::<Vec<_>>()
            .join(", ");
        let detail = if pairs_preview.is_empty() {
            String::new()
        } else {
            format!(" [{pairs_preview}]")
        };
        let _ = std::fmt::Write::write_fmt(
            &mut note,
            format_args!(
                "; {catalytic_flavoprotein_cxxxxc_count} flavoprotein oxidoreductase catalytic C-x(4)-C active-site redox dithiol(s){detail} exempt from cytosolic oxidizing-compartment warning (cycles reversibly via FAD/NAD(P) in reducing cytoplasm without requiring {oxidizing_target}; Pai & Schulz 1983 / Argyrou & Blanchard 2004)"
            ),
        );
    }
    note
}

fn append_multidomain_composite_projection_info(
    chain: &ChainViabilityDto,
    surf: Option<&ChainSurfaceAuditDto>,
    out: &mut Vec<ConstructDiagnosticItemDto>,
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
    out.push(ConstructDiagnosticItemDto::for_chain(
        chain,
        ConstructDiagnosticSeverity::Info,
        ConstructDiagnosticCategory::SurfaceAndDisulfide,
        None,
        AuditDiagnosticCode::MultidomainComposite3dProjection,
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
    out: &mut Vec<ConstructDiagnosticItemDto>,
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
            ConstructDiagnosticSeverity::Info,
            format!(
                "Odd unmodeled cysteine parity ({post_sp_cys_count} mature Cys total; {accounted_3d_cys} accounted for in 3D, {unmodeled_cys} in unmodeled monomeric loop or Ig-constant/hinge region) under Secreted intent; quaternary partner pairing is not resolved on a monomeric template."
            ),
            "Verify interchain disulfide pairing or flexible-loop thiol status on a quaternary co-complex model (or non-reducing intact-mass LC-MS) before mutating any unmodeled cysteine.",
        ),
        UnmodeledSecretedCysGuard::None => (
            ConstructDiagnosticSeverity::Warning,
            format!(
                "Odd unmodeled cysteine parity ({post_sp_cys_count} mature Cys total; {accounted_3d_cys} accounted for in 3D, {unmodeled_cys} in unmodeled region(s)) under oxidizing Secreted intent leaves at least 1 unpaired thiol."
            ),
            "Identify and mutate the unpaired free cysteine to Ser/Ala to prevent intermolecular dimerization.",
        ),
    };
    out.push(
        ConstructDiagnosticItemDto::for_chain(
            chain,
            severity,
            ConstructDiagnosticCategory::SurfaceAndDisulfide,
            None,
            AuditDiagnosticCode::OddCysteineCountSecreted,
            message,
        )
        .with_remediation(remediation),
    );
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

fn format_protected_only_exposed_cys_copy(
    protected: &[ProtectedMonomericSecretedCys],
    protected_positions: &[ConstructPos1],
    counts: SurfaceCysCounts,
    metal_clause: &str,
    intent: ConstructCompartmentIntent,
) -> (ConstructDiagnosticSeverity, String, String) {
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
        let sev = if intent == ConstructCompartmentIntent::Secreted {
            ConstructDiagnosticSeverity::Warning
        } else {
            ConstructDiagnosticSeverity::Info
        };
        return (
            sev,
            format!(
                "{} unpaired solvent-exposed IgG heavy-chain core-hinge C-x(2)-C cysteine(s) detected in single-copy stoichiometry [{protected_preview}]{overflow_note} (HSE-up <= 12; {} disulfide pair(s){metal_clause}, {} buried free Cys); these cysteines normally form HC-HC inter-chain disulfides in the physiological H2L2 tetramer.",
                counts.exposed_free_total, counts.disulfide_pairs_total, counts.buried_free
            ),
            "Submit full native IgG H2L2 stoichiometry (2x heavy chain + 2x light chain) to audit physiological HC-HC hinge disulfide pairing rather than mutating native hinge cysteines to Ser/Ala.".to_owned(),
        );
    }
    let reason_desc = describe_monomeric_cys_guard_reasons(protected);
    (
        ConstructDiagnosticSeverity::Info,
        format!(
            "{} solvent-exposed {reason_desc} cysteine(s) detected on a monomeric 3D template [{protected_preview}]{overflow_note} (HSE-up <= 12; {} disulfide pair(s){metal_clause}, {} buried free Cys); interchain disulfide partners or flexible loop conformations are unmodeled on a single-chain template.",
            counts.exposed_free_total, counts.disulfide_pairs_total, counts.buried_free
        ),
        "Verify native interchain disulfide pairing (e.g., IgG hinge / CH1-CL quaternary complex) or flexible loop geometry via a multimeric structure model and non-reducing LC-MS; do not mutate protected monomeric Ig-constant, hinge, or low-pLDDT loop cysteines.".to_owned(),
    )
}

fn format_mixed_exposed_cys_copy(
    protected: &[ProtectedMonomericSecretedCys],
    protected_positions: &[ConstructPos1],
    non_protected_visible: &[&pvault_3d::ExposedFreeCysDto],
    counts: SurfaceCysCounts,
    preview_clause: &str,
    metal_clause: &str,
    intent: ConstructCompartmentIntent,
) -> (ConstructDiagnosticSeverity, String, String) {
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
        ConstructDiagnosticSeverity::Warning
    } else {
        ConstructDiagnosticSeverity::Info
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
                "{} unpaired solvent-exposed free-thiol cysteine(s) detected in 3D structure{preview_clause} (HSE-up <= 12; {} native IgG core-hinge C-x(2)-C Cys [{protected_preview}] unpaired in single-copy stoichiometry plus {non_protected_count} non-hinge free Cys; {} disulfide pair(s){metal_clause}, {} buried free Cys).",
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
            "{} unpaired solvent-exposed free-thiol cysteine(s) detected in 3D structure{preview_clause} (HSE-up <= 12; {} protected monomeric {reason_desc} Cys [{protected_preview}] plus {non_protected_count} verified non-protected free Cys; {} disulfide pair(s){metal_clause}, {} buried free Cys).",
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
    out: &mut Vec<ConstructDiagnosticItemDto>,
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
            counts,
            &metal_clause,
            intent,
        )
    } else if !protected_monomeric_secreted_cys.is_empty() {
        format_mixed_exposed_cys_copy(
            protected_monomeric_secreted_cys,
            &protected_positions,
            &non_protected_visible,
            counts,
            &preview_clause,
            &metal_clause,
            intent,
        )
    } else if intent == ConstructCompartmentIntent::Secreted {
        (
            ConstructDiagnosticSeverity::Warning,
            format!(
                "{} unpaired solvent-exposed free-thiol cysteine(s) detected in 3D structure{preview_clause} (HSE-up <= 12; {} disulfide pair(s){metal_clause}, {} buried free Cys).",
                counts.exposed_free_total, counts.disulfide_pairs_total, counts.buried_free
            ),
            "Mutate exposed unpaired free Cys to Ser/Ala to prevent intermolecular disulfide scrambling in the secretory pathway.".to_owned(),
        )
    } else {
        (
            ConstructDiagnosticSeverity::Info,
            format!(
                "{} unpaired solvent-exposed free-thiol cysteine(s) detected in 3D structure{preview_clause} (HSE-up <= 12; {} disulfide pair(s){metal_clause}, {} buried free Cys).",
                counts.exposed_free_total, counts.disulfide_pairs_total, counts.buried_free
            ),
            "Maintain 1-5 mM TCEP/DTT reducing buffer hygiene during purification and storage."
                .to_owned(),
        )
    };
    out.push(
        ConstructDiagnosticItemDto::for_chain(
            chain,
            severity,
            ConstructDiagnosticCategory::SurfaceAndDisulfide,
            span,
            AuditDiagnosticCode::ExposedFreeCysteine3d,
            message,
        )
        .with_remediation(remediation),
    );
    true
}

fn append_putative_lowres_conserved_disulfide_diagnostics(
    chain: &ChainViabilityDto,
    putative_pairs: &[crate::surface_and_rescue::PutativeConservedDisulfidePair],
    out: &mut Vec<ConstructDiagnosticItemDto>,
) -> bool {
    if putative_pairs.is_empty() {
        return false;
    }
    for &pair in putative_pairs {
        let span = ConstructSpan1::try_new(pair.res_i_1based, pair.res_j_1based);
        out.push(
            ConstructDiagnosticItemDto::for_chain(
                chain,
                ConstructDiagnosticSeverity::Info,
                ConstructDiagnosticCategory::SurfaceAndDisulfide,
                span,
                AuditDiagnosticCode::PutativeConservedDisulfideLowres,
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

struct Surface3dPassMeta<'a> {
    catalytic_cxxc_pairs_count: u16,
    catalytic_flavoprotein_cxxxxc_pairs_count: u16,
    flavoprotein_cxxxxc_pairs: &'a [[ConstructPos1; 2]],
    suppressed_exposed_free_cys_count: u16,
    interchain_disulfide_coverage: InterchainDisulfideCoverage,
}

fn append_surface_3d_pass_or_multimer_skipped(
    chain: &ChainViabilityDto,
    counts: SurfaceCysCounts,
    meta: &Surface3dPassMeta<'_>,
    policy: AuditPolicyContext,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    let metal_note = if counts.metal_coordinated_cys > 0 {
        format!(", {} metal-coordinated Cys", counts.metal_coordinated_cys)
    } else {
        String::new()
    };
    let exposed_summary = if meta.suppressed_exposed_free_cys_count > 0 {
        format!(
            "0 actionable exposed free Cys; {} membrane/intent-suppressed exposed free Cys",
            meta.suppressed_exposed_free_cys_count
        )
    } else {
        "0 exposed free Cys".to_owned()
    };
    if meta.interchain_disulfide_coverage
        == InterchainDisulfideCoverage::MultimerNoCoComplexTemplate
        && counts.disulfide_pairs_total == 0
        && counts.interchain_disulfide_cys == 0
    {
        out.push(ConstructDiagnosticItemDto::for_chain(
            chain,
            ConstructDiagnosticSeverity::Skipped,
            ConstructDiagnosticCategory::SurfaceAndDisulfide,
            None,
            AuditDiagnosticCode::Surface3dSkipped,
            format!(
                "Inter-chain 3D disulfide check skipped: multimer partner chains lack a shared 3D co-complex template (intra-chain 3D check observed {exposed_summary}, 0 intra-chain disulfide pair(s){metal_note}, {} buried free Cys; inter-chain disulfides unverified).",
                counts.buried_free
            ),
        ));
    } else {
        let catalytic_note = format_catalytic_redox_note(
            chain.surface_audit.as_ref(),
            meta.catalytic_cxxc_pairs_count,
            meta.catalytic_flavoprotein_cxxxxc_pairs_count,
            meta.flavoprotein_cxxxxc_pairs,
            policy,
        );
        out.push(make_chain_pass_diagnostic(
            chain,
            ConstructDiagnosticCategory::SurfaceAndDisulfide,
            None,
            AuditDiagnosticCode::Surface3dAndCysPass,
            format!(
                "3D cysteine redox and disulfide geometry check passed ({exposed_summary}, {} disulfide pair(s){metal_note}, {} buried free Cys{catalytic_note}).",
                counts.disulfide_pairs_total, counts.buried_free
            ),
        ));
    }
}

fn append_chain_3d_surface_diagnostics(
    chain: &ChainViabilityDto,
    surface_cys_eval: &SurfaceCysEval,
    policy: AuditPolicyContext,
    biology: ChainBiologyClass,
    post_sp_cys_count: u16,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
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
        catalytic_cxxc_pairs_count,
        catalytic_flavoprotein_cxxxxc_pairs_count,
        flavoprotein_cxxxxc_pairs,
        interchain_disulfide_cys_count,
        metal_coordinated_cys_count,
        buried_free_cys_count,
        disulfide_in_cytosolic_actionable,
        interchain_disulfide_coverage,
    } = surface_cys_eval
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
        out,
    );
    append_multidomain_composite_projection_info(chain, chain.surface_audit.as_ref(), out);
    if !(cys_diag || putative_diag || *disulfide_in_cytosolic_actionable || unmodeled_odd_cys_warn)
    {
        append_surface_3d_pass_or_multimer_skipped(
            chain,
            actionable_counts,
            &Surface3dPassMeta {
                catalytic_cxxc_pairs_count: *catalytic_cxxc_pairs_count,
                catalytic_flavoprotein_cxxxxc_pairs_count:
                    *catalytic_flavoprotein_cxxxxc_pairs_count,
                flavoprotein_cxxxxc_pairs,
                suppressed_exposed_free_cys_count: *suppressed_exposed_free_cys_count,
                interchain_disulfide_coverage: *interchain_disulfide_coverage,
            },
            policy,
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
    let lead = match top_v.defect_kind {
        ConstructDefectKind::Substituted => {
            let q_tok = match (&top_v.actual_residue, top_v.query_pos_1based) {
                (Some(aa), Some(pos)) => format!("Query {aa}{pos}"),
                (_, Some(pos)) => format!("Query aa {pos}"),
                _ => "Query".to_owned(),
            };
            format!(
                "{q_tok} != consensus '{}' (MSA col {}, H = {:.2} bits{cofactor_tag}{domain_tag})",
                top_v.conserved_residue, top_v.centroid_col_1based, top_v.shannon_entropy_bits
            )
        }
        ConstructDefectKind::Deleted => {
            let q_loc = top_v.query_pos_1based.map_or_else(
                || "internal gap".to_owned(),
                |pos| format!("near Query aa {pos}"),
            );
            format!(
                "Deleted consensus '{}' {q_loc} (MSA col {}, H = {:.2} bits{cofactor_tag}{domain_tag})",
                top_v.conserved_residue, top_v.centroid_col_1based, top_v.shannon_entropy_bits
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

pub(crate) struct EvolutionaryDiagnosticsCtx<'a> {
    pub(crate) vault_name: Option<&'a str>,
    pub(crate) policy: AuditPolicyContext,
    pub(crate) execution_mode: ChainAuditExecutionMode,
    pub(crate) ortholog_ctx: OrthologComplexContext,
    pub(crate) biology: ChainBiologyClass,
    pub(crate) mature_post_sp_gravy: Option<f32>,
    pub(crate) surface_cys_eval: &'a SurfaceCysEval,
    pub(crate) clade_outcome: &'a CladeEvalOutcome,
    pub(crate) fitness_outcome: &'a FitnessEvalOutcome,
    pub(crate) domain_completeness: DomainCompleteness,
    pub(crate) pross_outcome:
        &'a RescueTrackOutcome<pvault_3d::ProssRescueMutationDto, ProssRescueAbstention>,
    pub(crate) serp_outcome: &'a RescueTrackOutcome<pvault_3d::SerpPatchDto, SerpRescueAbstention>,
    pub(crate) has_batch_construct_seqs: bool,
    pub(crate) has_dms_span: bool,
    pub(crate) has_explicit_parent: bool,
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
    out: &mut Vec<ConstructDiagnosticItemDto>,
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
            ConstructDiagnosticSeverity::Error,
            AuditDiagnosticCode::UltraconservedViolation,
            if explicit_parent_active {
                "Restore wild-type clade consensus residue(s) at ultraconserved / active-site / cofactor-contact positions or repair internal conserved domain deletion."
            } else {
                "Restore wild-type clade consensus residue(s) at ultraconserved / active-site / cofactor-contact positions or repair internal conserved domain deletion (pass --parent for full parent-anchored ΔE scoring)."
            },
        ),
        ViolationSeverityTier::ConservativeWarning => {
            let warning_rem = if del_count > 0 && sub_count == 0 {
                "Inspect conserved clade column deletion(s) against the reference parent if structural stability is required."
            } else {
                "Inspect conservative or moderate-entropy clade substitutions/deletions against the reference parent if consensus stability is required."
            };
            (
                ConstructDiagnosticSeverity::Warning,
                AuditDiagnosticCode::ConservedColumnViolation,
                warning_rem,
            )
        }
        ViolationSeverityTier::CladeDivergenceInfo => (
            ConstructDiagnosticSeverity::Info,
            AuditDiagnosticCode::ConservedCladeDivergenceInfo,
            "Natural ortholog divergence relative to auto-matched homolog cluster consensus; pass an explicit reference parent (--parent) or cluster (--cluster-id) if auditing engineered point mutants.",
        ),
    };
    let detail = format_top_violation_detail(top_v, violations.len());
    out.push(
        ConstructDiagnosticItemDto::for_chain(
            chain,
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
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    let retry_suffix = if is_uniref30_vault(vault_name) {
        ""
    } else {
        " (retry against a deeper vault such as 'uniref30_2601')"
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
    out.push(ConstructDiagnosticItemDto::for_chain(
        chain,
        ConstructDiagnosticSeverity::Skipped,
        ConstructDiagnosticCategory::EvolutionaryEpistasis,
        None,
        AuditDiagnosticCode::CladeConservationSkipped,
        msg,
    ));
}

fn append_no_cluster_diagnostic(
    chain: &ChainViabilityDto,
    execution_mode: ChainAuditExecutionMode,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    let cat = ConstructDiagnosticCategory::EvolutionaryEpistasis;
    if execution_mode == ChainAuditExecutionMode::ShortPeptide1dOnly && chain.homolog_count == 0 {
        out.push(ConstructDiagnosticItemDto::for_chain(
            chain,
            ConstructDiagnosticSeverity::Skipped,
            cat,
            None,
            AuditDiagnosticCode::ShortPeptideHomologySkipped,
            format!(
                "Chain is shorter than the {}-aa syncmer seed threshold ({} aa) on a large unfiltered vault; homology, 3D template, and clade epistasis checks skipped (1D biophysics, cleavage, buffer, and N-degron audits preserved).",
                pvault_core::search::SYNCMER_BYPASS_QUERY_LEN,
                chain.seq_len
            ),
        ));
    } else {
        out.push(ConstructDiagnosticItemDto::for_chain(
            chain,
            ConstructDiagnosticSeverity::Skipped,
            cat,
            None,
            AuditDiagnosticCode::CladeConservationSkipped,
            "No homologous cluster matched in the active vault (Neff = 1.0); clade column conservation and co-evolutionary epistasis checks skipped.".to_owned(),
        ));
    }
}

fn append_evaluated_clade_diagnostics(
    chain: &ChainViabilityDto,
    audited_neff: f32,
    violations: &[ConstructColumnViolationDto],
    aligned_span: Option<ConstructSpan1>,
    unaudited_segments: &[ConstructSpan1],
    ctx: &EvolutionaryDiagnosticsCtx<'_>,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    let cat = ConstructDiagnosticCategory::EvolutionaryEpistasis;
    let fitness = ctx.fitness_outcome;
    let fitness_destabilizing = matches!(
        fitness,
        FitnessEvalOutcome::Scored {
            verdict: FitnessVerdict::DeleteriousWarning,
            ..
        }
    );
    let fold_truncated = matches!(
        ctx.domain_completeness,
        DomainCompleteness::TruncatedFold { .. }
    );
    if violations.is_empty() && !fitness_destabilizing && !fold_truncated {
        let delta_str = match fitness {
            FitnessEvalOutcome::Scored {
                summary,
                verdict: FitnessVerdict::NeutralOrBeneficial,
                ..
            } if summary.delta_e_total.is_finite() && summary.delta_e_total >= -1.0 => {
                let scope_note = format_fitness_scope_clause(summary);
                format!(", ΔE = {:+.2}{scope_note}", summary.delta_e_total)
            }
            _ => String::new(),
        };
        let display_neff = chain
            .neff
            .filter(|n| n.is_finite() && *n >= 1.0)
            .unwrap_or(audited_neff);
        out.push(make_chain_pass_diagnostic(
            chain,
            cat,
            aligned_span,
            AuditDiagnosticCode::CladeConservationPass,
            format!(
                "0 conserved clade or cofactor-contact column violations across {} homologs (Neff = {display_neff:.1}{delta_str}).",
                chain.homolog_count,
            ),
        ));
    } else if !violations.is_empty() {
        let explicit_parent_active =
            ctx.has_explicit_parent || ctx.fitness_outcome.is_explicit_parent_anchored();
        append_clade_violations_diagnostic(chain, violations, explicit_parent_active, out);
    }
    for &seg in unaudited_segments {
        out.push(
            ConstructDiagnosticItemDto::for_chain(
                chain,
                ConstructDiagnosticSeverity::Info,
                cat,
                Some(seg),
                AuditDiagnosticCode::UnauditedUnalignedSegment,
                format!(
                    "Unaligned non-tag segment aa {}..={} ({} aa) was not covered by any homologous clade alignment in the active vault and was not audited for evolutionary conservation.",
                    seg.start_1based(),
                    seg.end_1based(),
                    seg.len_u16(),
                ),
            )
            .with_remediation(
                "Audit this segment against a deeper vault (e.g., uniref30_2601) or submit it as an isolated construct if it represents a distinct globular domain.",
            ),
        );
    }
}

pub(super) fn append_chain_evolutionary_diagnostics(
    chain: &ChainViabilityDto,
    ctx: &EvolutionaryDiagnosticsCtx<'_>,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    let cat = ConstructDiagnosticCategory::EvolutionaryEpistasis;
    match ctx.clade_outcome {
        CladeEvalOutcome::Audited {
            neff,
            violations,
            aligned_span,
            unaudited_segments,
            ..
        } => {
            append_evaluated_clade_diagnostics(
                chain,
                CladeEvalOutcome::sanitize_aligned_neff(*neff),
                violations,
                *aligned_span,
                unaudited_segments,
                ctx,
                out,
            );
        }
        CladeEvalOutcome::UnalignedMismatch {
            aligned_cols,
            aligned_pct_id,
        } => {
            out.push(ConstructDiagnosticItemDto::for_chain(
                chain,
                ConstructDiagnosticSeverity::Skipped,
                cat,
                None,
                AuditDiagnosticCode::CladeConservationSkipped,
                format!(
                    "Construct did not align to target/forced cluster centroid ({aligned_cols} aligned columns, {aligned_pct_id:.1}% identity < {:.1}% threshold); clade column conservation check skipped.",
                    CladeEvalOutcome::MIN_ALIGNED_IDENTITY_PCT
                ),
            ));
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
                ctx.vault_name,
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
            out.push(
                ConstructDiagnosticItemDto::for_chain(
                    chain,
                    ConstructDiagnosticSeverity::Warning,
                    cat,
                    None,
                    AuditDiagnosticCode::WhereFilterEmpty,
                    "Supplied WHERE / candidate_seqs filter matched 0 sequences in the active vault; homology search, clade conservation, and epistasis checks were evaluated against an empty candidate set (Neff = 1.0).".to_owned(),
                )
                .with_remediation(
                    "Broaden or remove the WHERE filter predicate so homologous sequences are included in clade conservation and epistasis evaluation.",
                ),
            );
        }
        CladeEvalOutcome::NoCluster => {
            append_no_cluster_diagnostic(chain, ctx.execution_mode, out);
            if ctx.execution_mode != ChainAuditExecutionMode::ShortPeptide1dOnly
                && matches!(ctx.surface_cys_eval, SurfaceCysEval::Skipped)
            {
                out.push(
                    ConstructDiagnosticItemDto::for_chain(
                        chain,
                        ConstructDiagnosticSeverity::Info,
                        ConstructDiagnosticCategory::StructuralNovelty,
                        None,
                        AuditDiagnosticCode::OrphanUnverifiedNovelFold,
                        "Orphan / de novo construct matched neither a 3D structural template nor a homologous evolutionary cluster in the active vault; 3D foldability, cysteine disulfide pairing, and clade conservation are unverified (1D biophysical checks only).".to_owned(),
                    )
                    .with_remediation(
                        "Predict a 3D structure (e.g., AlphaFold/ESMFold) or re-audit against a deeper homologous vault (e.g., uniref30_2601 or colabfold_envdb_2023) before wet-lab synthesis.",
                    ),
                );
            }
        }
    }
    if !matches!(ctx.clade_outcome, CladeEvalOutcome::EmptyWhereFilter) {
        append_chain_fitness_track(chain, ctx, out);
    }
    append_rescue_track_diagnostics(chain, ctx, out);
    append_backup_ortholog_diagnostic(chain, ctx, out);
}

fn append_chain_fitness_track(
    chain: &ChainViabilityDto,
    ctx: &EvolutionaryDiagnosticsCtx<'_>,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    if matches!(ctx.fitness_outcome, FitnessEvalOutcome::NotApplicable)
        && let CladeEvalOutcome::ShallowClade {
            neff,
            aligned_pct_id,
            reason,
            ..
        } = ctx.clade_outcome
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
            ctx.fitness_outcome,
            ctx.clade_outcome.has_confirmed_active_site_defect(),
            ctx.has_batch_construct_seqs,
            ctx.has_dms_span,
            out,
        );
        append_stability_function_tradeoff_diagnostic(
            chain,
            ctx.fitness_outcome,
            ctx.clade_outcome,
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
    out: &mut Vec<ConstructDiagnosticItemDto>,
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
    out.push(
        ConstructDiagnosticItemDto::for_chain(
            chain,
            ConstructDiagnosticSeverity::Info,
            ConstructDiagnosticCategory::EvolutionaryEpistasis,
            top_span,
            AuditDiagnosticCode::StabilityFunctionTradeoff,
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

/// Returns `true` when `vault_name` already targets `uniref30_2601` (ignoring whitespace,
/// directory prefixes, case, and `.pvault` extension; `INV-W3B-VAULT-AWARE-HINT-4`).
#[inline]
fn is_uniref30_vault(vault_name: Option<&str>) -> bool {
    let Some(raw) = vault_name.map(str::trim).filter(|s| !s.is_empty()) else {
        return false;
    };
    let base = raw.rsplit(['/', '\\']).next().unwrap_or(raw);
    let stem = base
        .strip_suffix(".pvault")
        .or_else(|| base.strip_suffix(".PVAULT"))
        .unwrap_or(base);
    stem.eq_ignore_ascii_case("uniref30_2601")
}

fn append_shallow_clade_fitness_skipped(
    chain: &ChainViabilityDto,
    neff: f32,
    aligned_pct_id: f32,
    reason: ShallowCladeReason,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    let msg = match reason {
        ShallowCladeReason::SingletonOrLowNeff => format!(
            "Mutational ΔE fitness scoring abstained: effective MSA depth Neff = {neff:.1} (<= 1.5 singleton clade threshold; evolutionary epistasis requires homologous sequence depth)."
        ),
        ShallowCladeReason::TwilightZoneShallowClade => format!(
            "Mutational ΔE fitness scoring abstained: low-identity twilight-zone clade match ({aligned_pct_id:.1}% identity < 90.0% parent-reference threshold, aligned Neff = {neff:.1} < {CLADE_MIN_NEFF:.1})."
        ),
    };
    out.push(ConstructDiagnosticItemDto::for_chain(
        chain,
        ConstructDiagnosticSeverity::Skipped,
        ConstructDiagnosticCategory::EvolutionaryEpistasis,
        None,
        AuditDiagnosticCode::EpistasisFitnessSkipped,
        msg,
    ));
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
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    let ref_label = reference.format_score_reference_label();
    let is_mpnn_3d_only = summary.fitness_source
        == Some(pvault_core::epistasis::FitnessSource::Mpnn3dOnly)
        || reference.is_structure_template();
    let (anchor_prefix, method_label, citation, remediation) = if is_mpnn_3d_only {
        let prefix = if reference.is_parent_anchored() {
            "Parent-anchored"
        } else {
            "Template-referenced"
        };
        (
            prefix,
            "3D structural fitness",
            "Dauparas et al., 2022; ProteinMPNN",
            "Revert strongly negative 3D structural substitutions at buried core or active-site positions (inspect violations[] or run windowed in-silico DMS to identify stabilizing reversions).",
        )
    } else {
        let prefix = if reference.is_parent_anchored() {
            "Parent-anchored"
        } else {
            "Clade-referenced"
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
    out.push(
        ConstructDiagnosticItemDto::for_chain(
            chain,
            ConstructDiagnosticSeverity::Warning,
            ConstructDiagnosticCategory::EvolutionaryEpistasis,
            None,
            AuditDiagnosticCode::EvolutionaryFitnessDestabilizing,
            format!(
                "{anchor_prefix} {method_label} is destabilizing ({score_clause}{scope_clause}, {} mutated position(s) vs. {ref_label} at {:.1}% identity; {citation}).",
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
    out: &mut Vec<ConstructDiagnosticItemDto>,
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
    out.push(
        ConstructDiagnosticItemDto::for_chain(
            chain,
            ConstructDiagnosticSeverity::Skipped,
            ConstructDiagnosticCategory::EvolutionaryEpistasis,
            None,
            AuditDiagnosticCode::ParentMutationsOutsideScoredDomain,
            format!(
                "{scoring_subject} abstained: all {} mutation(s) relative to {ref_label} ({pos_clause}) lie strictly outside the scored alignment/template domain (0 scored in-domain mutations; zero ΔE is omitted rather than falsely reported as nearly neutral).",
                unscored_positions.len()
            ),
        )
        .with_remediation(
            "Audit against a deeper sequence vault covering the mutated terminus/domain (e.g., uniref30_2601) or provide a full-length 3D structure template covering the mutated site(s).",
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
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    let ref_label = reference.format_score_reference_label();
    let relation = if aligned_pct_id >= 99.95 {
        format!("aligns to auto-matched {ref_label} (100.0% aligned identity)")
    } else {
        format!("differs from auto-matched {ref_label} ({aligned_pct_id:.1}% identity)")
    };
    let mut hint_opts: Vec<&'static str> = vec!["--parent", "--cluster-id", "--family"];
    if !hints.has_batch_construct_seqs {
        hint_opts.push("construct_seqs");
    }
    if !hints.has_dms_span {
        hint_opts.push("scan_mutagenesis_span");
    }
    let last = hint_opts.pop().unwrap_or("--family");
    let hint_list = format!("{}, or {last}", hint_opts.join(", "));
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
    out.push(ConstructDiagnosticItemDto::for_chain(
        chain,
        ConstructDiagnosticSeverity::Skipped,
        ConstructDiagnosticCategory::EvolutionaryEpistasis,
        None,
        AuditDiagnosticCode::EpistasisFitnessSkipped,
        msg,
    ));
}

fn append_fitness_outcome_diagnostic(
    chain: &ChainViabilityDto,
    fitness: &FitnessEvalOutcome,
    has_confirmed_active_site_defect: bool,
    has_batch_construct_seqs: bool,
    has_dms_span: bool,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    let cat = ConstructDiagnosticCategory::EvolutionaryEpistasis;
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
            out.push(ConstructDiagnosticItemDto::for_chain(
                chain,
                ConstructDiagnosticSeverity::Skipped,
                cat,
                None,
                AuditDiagnosticCode::EpistasisFitnessSkipped,
                format!(
                    "Mutational ΔE fitness scoring abstained: aligned identity to {ref_label} is {aligned_pct_id:.1}% (< 90.0% parent-reference threshold; natural ortholog divergence is not scored as engineered point mutations)."
                ),
            ));
        }
        FitnessEvalOutcome::AbstainedLowCoverage {
            aligned_cov_pct,
            reference,
        } => {
            let ref_label = reference.format_coverage_centroid_label();
            out.push(ConstructDiagnosticItemDto::for_chain(
                chain,
                ConstructDiagnosticSeverity::Skipped,
                cat,
                None,
                AuditDiagnosticCode::EpistasisFitnessSkipped,
                format!(
                    "Mutational ΔE fitness scoring abstained: aligned mature-cargo coverage to {ref_label} is {aligned_cov_pct:.1}% (< 75.0% mature-cargo coverage threshold; partial-domain or chimera alignments are not scored as whole-construct ΔE)."
                ),
            ));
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
                    has_batch_construct_seqs,
                    has_dms_span,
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
    let retry_clause = if is_uniref30_vault(vault_name) {
        ""
    } else {
        "; retry against a deeper vault such as 'uniref30_2601'"
    };
    match pross_outcome {
        RescueTrackOutcome::NotRequested => Some(
            "Mutagenic 3D PROSS/SERp rescue variants not requested (opt-in via include_rescue=true / --include-rescue)."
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
        RescueTrackOutcome::Skipped(ProssRescueAbstention::MembraneIntent) => Some(format!(
            "3D PROSS surface solubilization skipped under Membrane expression intent (Goldenzweig et al., 2016 PROSS targets soluble aqueous globular surfaces rather than detergent/lipid-embedded membrane proteins){serp_suffix}."
        )),
        RescueTrackOutcome::Skipped(ProssRescueAbstention::NonGlobularFold) => Some(format!(
            "3D PROSS surface solubilization skipped: 3D fold authority classified this chain as non-globular / intrinsically disordered (Goldenzweig et al., 2016 requires a compact folded globular domain){serp_suffix}."
        )),
        RescueTrackOutcome::NoneNeeded | RescueTrackOutcome::Proposed(_) => None,
    }
}

fn format_serp_skip_message(
    serp_outcome: &RescueTrackOutcome<pvault_3d::SerpPatchDto, SerpRescueAbstention>,
    vault_name: Option<&str>,
) -> Option<String> {
    let retry_clause = if is_uniref30_vault(vault_name) {
        ""
    } else {
        "; retry against a deeper vault such as 'uniref30_2601'"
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
        | RescueTrackOutcome::Skipped(SerpRescueAbstention::NoLinked3d)
        | RescueTrackOutcome::NoneNeeded
        | RescueTrackOutcome::Proposed(_) => None,
    }
}

fn append_rescue_track_diagnostics(
    chain: &ChainViabilityDto,
    ctx: &EvolutionaryDiagnosticsCtx<'_>,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    let cat = ConstructDiagnosticCategory::EvolutionaryEpistasis;
    if let Some(message) = format_pross_skip_message(
        ctx.pross_outcome,
        ctx.vault_name,
        ctx.serp_outcome.is_skipped(),
    ) {
        out.push(ConstructDiagnosticItemDto::for_chain(
            chain,
            ConstructDiagnosticSeverity::Skipped,
            cat,
            None,
            AuditDiagnosticCode::ProssRescueSkipped,
            message,
        ));
    }
    if let Some(message) = format_serp_skip_message(ctx.serp_outcome, ctx.vault_name) {
        out.push(ConstructDiagnosticItemDto::for_chain(
            chain,
            ConstructDiagnosticSeverity::Skipped,
            cat,
            None,
            AuditDiagnosticCode::SerpRescueSkipped,
            message,
        ));
    }
    match (ctx.pross_outcome, ctx.serp_outcome) {
        (RescueTrackOutcome::NoneNeeded, RescueTrackOutcome::NoneNeeded) => {
            out.push(make_chain_pass_diagnostic(
                chain,
                cat,
                None,
                AuditDiagnosticCode::ProssSerpRescueNoneNeeded,
                "3D PROSS surface solubilization and SERp crystallization-entropy screening completed with 0 qualifying mutations (solvent-exposed surface is already hydrophilic, evolutionarily conserved, or protected by interface/cofactor masks).".to_owned(),
            ));
        }
        (RescueTrackOutcome::NoneNeeded, _) => {
            out.push(ConstructDiagnosticItemDto::for_chain(
                chain,
                ConstructDiagnosticSeverity::Info,
                cat,
                None,
                AuditDiagnosticCode::ProssRescueNoneNeeded,
                "3D PROSS surface solubilization completed with 0 qualifying hydrophobic surface mutations (solvent-exposed surface is already hydrophilic, evolutionarily conserved, or protected by interface/cofactor masks).".to_owned(),
            ));
        }
        _ => {}
    }
}

/// Single-source-of-truth policy gate for emitting `SOLUBLE_ORTHOLOG_RESCUE_AVAILABLE` (`INV-6`):
/// excludes antibody Ig-V chains and OMP β-barrels uniformly, and emits rescue candidates ONLY when
/// `--include-rescue` is explicitly requested OR the construct fails solubility (`Protein-Sol < 0.35`
/// or non-Membrane `GRAVY >= 0.10`) or carries non-Membrane α-helical TM segments.
pub(crate) fn chain_warrants_ortholog_rescue(
    chain: &ChainViabilityDto,
    ctx: &EvolutionaryDiagnosticsCtx<'_>,
) -> bool {
    if ctx.biology.ig_class.is_antibody_ig_v()
        || ctx.biology.topology.is_outer_membrane_beta_barrel()
    {
        return false;
    }
    if ctx.policy.include_rescue {
        return true;
    }
    let intent = ctx.policy.intent;
    if intent != ConstructCompartmentIntent::Membrane && chain.tm_helices > 0 {
        return true;
    }
    if chain
        .protein_sol_score
        .is_some_and(|s| s.is_finite() && s < pvault_core::biophysics::PROTEIN_SOL_LOW_THRESHOLD)
    {
        return true;
    }
    if intent != ConstructCompartmentIntent::Membrane {
        let eval_gravy = if intent == ConstructCompartmentIntent::Secreted {
            ctx.mature_post_sp_gravy.or(chain.gravy)
        } else {
            chain.gravy
        };
        if eval_gravy.is_some_and(|g| g.is_finite() && g >= 0.10) {
            return true;
        }
    }
    false
}

fn append_backup_ortholog_diagnostic(
    chain: &ChainViabilityDto,
    ctx: &EvolutionaryDiagnosticsCtx<'_>,
    out: &mut Vec<ConstructDiagnosticItemDto>,
) {
    let biology = ctx.biology;
    let ortholog_ctx = ctx.ortholog_ctx;
    if biology.ig_class.is_antibody_ig_v() || biology.topology.is_outer_membrane_beta_barrel() {
        return;
    }
    let Some(top_orth) = chain.backup_orthologs.first() else {
        return;
    };
    if !chain_warrants_ortholog_rescue(chain, ctx) {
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
    out.push(
        ConstructDiagnosticItemDto::for_chain(
            chain,
            ConstructDiagnosticSeverity::Info,
            ConstructDiagnosticCategory::EvolutionaryEpistasis,
            None,
            AuditDiagnosticCode::SolubleOrthologRescueAvailable,
            message,
        )
        .with_remediation(remediation)
        .with_action(
            DiagnosticActionKind::SwapOrtholog,
            top_orth.accession.clone(),
        ),
    );
}

pub(crate) fn append_novelty_diagnostics(
    novelty_status: ConstructNoveltyStatus,
    novelty_note: &str,
    shared_pdb_assemblies: &[SharedPdbAssemblyDto],
    diagnostics: &mut Vec<ConstructDiagnosticItemDto>,
) {
    let top_pdb = shared_pdb_assemblies.first().map(|a| a.pdb_id.clone());
    match novelty_status {
        ConstructNoveltyStatus::AlreadySolved => {
            let rem = top_pdb.as_ref().map(|id| {
                format!("Inspect existing experimental PDB structure {id} before de novo folding.")
            });
            let kind = top_pdb.as_ref().map(|_| DiagnosticActionKind::OpenPdb);
            diagnostics.push(
                ConstructDiagnosticItemDto::for_complex(
                    ConstructDiagnosticSeverity::Info,
                    ConstructDiagnosticCategory::StructuralNovelty,
                    AuditDiagnosticCode::PdbAlreadySolved,
                    novelty_note.to_owned(),
                )
                .with_opt_remediation(rem)
                .with_opt_action(kind, top_pdb),
            );
        }
        ConstructNoveltyStatus::HomologComplexKnown => {
            let rem = top_pdb.as_ref().map(|id| {
                format!(
                    "Use homologous experimental PDB template {id} to guide domain boundaries and interface geometry."
                )
            });
            let kind = top_pdb.as_ref().map(|_| DiagnosticActionKind::OpenPdb);
            // RW-14 (`INV-S3A-RW14-POLISH-9`): display `min..max%` query coverage when multi-chain
            // homolog assembly subunits span different coverage fractions (e.g., `CDK2+CCNA2`).
            let message = format_homolog_complex_coverage_range_note(
                novelty_note,
                shared_pdb_assemblies.first(),
            );
            diagnostics.push(
                ConstructDiagnosticItemDto::for_complex(
                    ConstructDiagnosticSeverity::Info,
                    ConstructDiagnosticCategory::StructuralNovelty,
                    AuditDiagnosticCode::PdbHomologTemplateAvailable,
                    message,
                )
                .with_opt_remediation(rem)
                .with_opt_action(kind, top_pdb),
            );
        }
        ConstructNoveltyStatus::NovelMonomer | ConstructNoveltyStatus::NovelComplex => {
            diagnostics.push(ConstructDiagnosticItemDto::for_complex(
                ConstructDiagnosticSeverity::Pass,
                ConstructDiagnosticCategory::StructuralNovelty,
                AuditDiagnosticCode::PdbNovelTargetPass,
                novelty_note.to_owned(),
            ));
        }
        ConstructNoveltyStatus::None => {}
    }
}

pub(crate) fn format_homolog_complex_coverage_range_note(
    novelty_note: &str,
    top_assembly: Option<&SharedPdbAssemblyDto>,
) -> String {
    let Some(top) = top_assembly.filter(|a| a.subunit_mappings.len() >= 2) else {
        return novelty_note.to_owned();
    };
    let min_cov = top
        .subunit_mappings
        .iter()
        .map(|m| m.cov_query)
        .min()
        .unwrap_or(top.max_cov_query);
    let max_cov = top
        .subunit_mappings
        .iter()
        .map(|m| m.cov_query)
        .max()
        .unwrap_or(top.max_cov_query);
    if min_cov >= max_cov {
        return novelty_note.to_owned();
    }
    let needle = format!("{}% query coverage", top.max_cov_query);
    if novelty_note.contains(&needle) {
        novelty_note.replacen(&needle, &format!("{min_cov}..{max_cov}% query coverage"), 1)
    } else {
        novelty_note.to_owned()
    }
}

/// Specification for a report-level uniform opt-out `Skipped` diagnostic eligible for
/// multi-chain collapsing (`INV-W1C-7`).
struct OptOutSkippedCollapseRule {
    code: AuditDiagnosticCode,
    enabled: bool,
    category: ConstructDiagnosticCategory,
    require_no_span: bool,
}

impl OptOutSkippedCollapseRule {
    #[inline]
    fn matches_chain_row(&self, d: &ConstructDiagnosticItemDto, chain_id: u32) -> bool {
        d.chain_id == Some(chain_id)
            && d.severity == ConstructDiagnosticSeverity::Skipped
            && d.code == self.code
            && d.action_kind.is_none()
            && (!self.require_no_span || d.span.is_none())
    }

    fn format_collapsed_message(&self, unique_chains: usize, policy: AuditPolicyContext) -> String {
        match self.code {
            AuditDiagnosticCode::ProssRescueSkipped => format!(
                "All {unique_chains} unique chains: mutagenic 3D PROSS/SERp rescue variants not requested (opt-in via include_rescue=true / --include-rescue)."
            ),
            AuditDiagnosticCode::SecretedNglycSkipped => {
                if !policy.effective_host.has_eukaryotic_er_ost()
                    && policy.intent != ConstructCompartmentIntent::Cytosolic
                {
                    format!(
                        "All {unique_chains} unique chains: expression host is 'E. coli' under '{}' intent; eukaryotic ER/Golgi OST N-linked glycosylation sequon check skipped.",
                        policy.intent.as_str()
                    )
                } else {
                    format!(
                        "All {unique_chains} unique chains: expression intent is '{}' (not Secreted/Membrane); eukaryotic ER/Golgi N-linked glycosylation sequon check skipped.",
                        policy.intent.as_str()
                    )
                }
            }
            AuditDiagnosticCode::CytosolicExpressionSolubilitySkipped => {
                if policy.intent == ConstructCompartmentIntent::Cytosolic
                    && !policy.effective_host.is_ecoli()
                {
                    format!(
                        "All {unique_chains} unique chains: expression host is '{}' (not E. coli); E. coli cell-free Protein-Sol solubility prediction skipped.",
                        policy.effective_host.display_label()
                    )
                } else {
                    format!(
                        "All {unique_chains} unique chains: expression intent is '{}' (not Cytosolic); E. coli cell-free Protein-Sol solubility prediction skipped.",
                        policy.intent.as_str()
                    )
                }
            }
            _ => format!(
                "All {unique_chains} unique chains: cytosolic Arg/N-end rule check skipped under Secreted intent."
            ),
        }
    }
}

/// On multi-chain reports (`>= 2` non-duplicate chains), collapses identical report-level opt-out
/// `Skipped` diagnostics shared by ALL non-duplicate chains into one concise complex-scoped
/// (`chain_id: None`) `Skipped` diagnostic (`INV-W1C-7`).
///
/// Zero-allocation fast exit on single-chain or single-representative homomer reports. Strictly
/// gated by report-level opt-out flags so chain-specific abstentions (e.g., `PROSS_RESCUE_SKIPPED`
/// when `include_rescue == true` due to `NoLinked3d` vs. `ShallowClade`, or
/// `CYTOSOLIC_EXPRESSION_SOLUBILITY_SKIPPED` under `Cytosolic × EColi` due to `< 20 aa`) are never
/// collapsed.
pub(crate) fn collapse_uniform_opt_out_skipped_diagnostics(
    chains: &[ChainViabilityDto],
    policy: AuditPolicyContext,
    diagnostics: &mut Vec<ConstructDiagnosticItemDto>,
) {
    if chains
        .iter()
        .filter(|c| c.identical_to_chain_id.is_none())
        .take(2)
        .count()
        < 2
    {
        return;
    }
    let non_dup_ids: Vec<u32> = chains
        .iter()
        .filter(|c| c.identical_to_chain_id.is_none())
        .map(|c| c.chain_id)
        .collect();
    let n = non_dup_ids.len();
    let rules = [
        OptOutSkippedCollapseRule {
            code: AuditDiagnosticCode::ProssRescueSkipped,
            enabled: !policy.include_rescue,
            category: ConstructDiagnosticCategory::EvolutionaryEpistasis,
            require_no_span: true,
        },
        OptOutSkippedCollapseRule {
            code: AuditDiagnosticCode::SecretedNglycSkipped,
            enabled: policy.intent == ConstructCompartmentIntent::Cytosolic
                || !policy.effective_host.has_eukaryotic_er_ost(),
            category: ConstructDiagnosticCategory::ChemicalLiability,
            require_no_span: true,
        },
        OptOutSkippedCollapseRule {
            code: AuditDiagnosticCode::CytosolicExpressionSolubilitySkipped,
            enabled: !policy.runs_ecoli_protein_sol(),
            category: ConstructDiagnosticCategory::BufferAndIsoelectric,
            require_no_span: true,
        },
        OptOutSkippedCollapseRule {
            code: AuditDiagnosticCode::NDegronSkipped,
            enabled: policy.intent == ConstructCompartmentIntent::Secreted,
            category: ConstructDiagnosticCategory::CleavageAndTermini,
            // Real `N_DEGRON_SKIPPED` rows carry per-chain `nterm_span` (`Some(1..=2)`).
            require_no_span: false,
        },
    ];

    for rule in &rules {
        if !rule.enabled {
            continue;
        }
        let all_chains_present = non_dup_ids
            .iter()
            .all(|&cid| diagnostics.iter().any(|d| rule.matches_chain_row(d, cid)));
        if !all_chains_present {
            continue;
        }
        diagnostics.retain(|d| {
            !d.chain_id
                .is_some_and(|cid| non_dup_ids.contains(&cid) && rule.matches_chain_row(d, cid))
        });
        diagnostics.push(ConstructDiagnosticItemDto::for_complex(
            ConstructDiagnosticSeverity::Skipped,
            rule.category,
            rule.code,
            rule.format_collapsed_message(n, policy),
        ));
    }
}
