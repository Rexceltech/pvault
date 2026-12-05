//! Chain Cleavage/Buffer Audits, Exact Mass & Single-Pass Diagnostic Assembly
//! (`pvault_audit::chain_eval::diagnostics_view`).

use super::ChainViabilityBuildParts;
use super::biology::{ChainBiologyClass, TractHazards};
use super::frames::{ExpressedPolypeptide, MatureCargoView};
use super::motifs::{StructuredLiabilityMotif, is_position_lumenal_extracellular};
use super::outcomes::{
    AuditSuiteRequest, OneDDiagnosticsContext, SpCleavedCysAdjustment, SurfaceCysEval,
    SurfaceCysEvalContext, UnmodeledSecretedCysGuard,
};
use crate::ChainEvaluatedSummary;
use crate::diagnostics::{
    AuditedSlice, DiagnosticSink, Mpnn3dAuditSkipState, emit_slice_diagnostics,
};
use crate::dto::{AuditCleavageProfileDto, ChainSurfaceAuditDto, ChainViabilityDto};
use crate::multimer::count_oxidizing_3d_disulfides;
use crate::structural_model::ChainStructuralModel;
use pvault_core::biophysics::{
    AaComposition, BiophysicsSummaryDto, BuiltInFusionTagHit, CleavageEvalOptions,
    CleavageMatureProfileDto, ConstructCompartmentIntent, ConstructPreFlightStatus,
    DetectedTerminalTagDto, ExtremeCTagPolicy, FusionTagTerminus, IsoelectricBufferAuditDto,
    MIN_MATURE_CORE_LEN, MembraneNTermTopology, TagTerminus, TopologySpanDto, TopologySpanKind,
    evaluate_cleavage_and_mature_profile_with_options,
    evaluate_isoelectric_buffer_audit_with_masked_cys, evaluate_n_degron_audit,
    find_longest_poly_gln_tract,
};
use pvault_core::types::{ConstructPos1, ConstructSpan1, PolypeptideSlice, Residue};

#[inline]
fn round_2dp(v: f32) -> f32 {
    (v * 100.0).round() / 100.0
}

/// Recovers N-terminal cleavage bounds when a short-cargo C-terminal fusion (`cargo_end <= 64`)
/// caused `pvault-core`'s N-terminal cassette scan (`0..64`) to claim the C-junction protease.
fn recover_upstream_n_cleavage_for_short_c_fusion(
    cp: &mut CleavageMatureProfileDto,
    slice_poly: PolypeptideSlice<'_>,
    intent: ConstructCompartmentIntent,
    cleavage_opts: CleavageEvalOptions,
    cargo_end0: usize,
) -> (usize, usize) {
    let seq_len = slice_poly.len().min(usize::from(u16::MAX));
    let mut mature_start0 = cp
        .mature_span
        .map_or(0, |s| usize::from(s.start_1based() - 1))
        .min(seq_len);
    let mut core_start0 = cp
        .target_core_span
        .map_or(mature_start0, |s| usize::from(s.start_1based() - 1))
        .max(mature_start0)
        .min(seq_len);
    let collided = cp
        .cleavage_pos
        .is_some_and(|p| usize::from(p.get()) > cargo_end0)
        || mature_start0 >= cargo_end0;
    if !collided {
        return (mature_start0, core_start0);
    }
    let Some(prefix_poly) = slice_poly.subslice(0..cargo_end0.min(seq_len)) else {
        cp.cleavage_pos = None;
        cp.n_protease_site = None;
        cp.n_cleavage_mechanism = pvault_core::biophysics::CleavageMechanism::None;
        return (0, 0);
    };
    let prefix_cp = evaluate_cleavage_and_mature_profile_with_options(
        prefix_poly,
        intent,
        CleavageEvalOptions {
            sp_override: cleavage_opts.sp_override,
            non_titratable_cys_masked: 0,
            disulfide_redox: pvault_core::biophysics::CleavageDisulfideRedoxPolicy::DefaultByIntent,
            c_tag_policy: ExtremeCTagPolicy::SuppressExactWildType,
            large_n_fusion_tag: None,
            predicted_sp_clamp: cleavage_opts.predicted_sp_clamp,
        },
    );
    cp.cleavage_pos = prefix_cp.cleavage_pos;
    cp.n_cleavage_mechanism = prefix_cp.n_cleavage_mechanism;
    cp.n_protease_site = prefix_cp.cleavage_pos.and(prefix_cp.n_protease_site);
    for tag in prefix_cp.detected_tags {
        if tag.terminus == TagTerminus::NTerm
            && !cp
                .detected_tags
                .iter()
                .any(|existing| existing.terminus == tag.terminus && existing.kind == tag.kind)
        {
            let insert_idx = cp
                .detected_tags
                .iter()
                .take_while(|t| t.terminus == TagTerminus::NTerm)
                .count();
            cp.detected_tags.insert(insert_idx, tag);
        }
    }
    mature_start0 = prefix_cp
        .mature_span
        .map_or(0, |s| usize::from(s.start_1based() - 1))
        .min(seq_len);
    core_start0 = prefix_cp
        .target_core_span
        .map_or(mature_start0, |s| usize::from(s.start_1based() - 1))
        .max(mature_start0)
        .min(seq_len);
    (mature_start0, core_start0)
}

/// Applies a verified C-terminal built-in solubility/purification fusion tag
/// (`FusionTagTerminus::CTerm`) onto `cp` **strictly before**
/// `evaluate_isoelectric_buffer_audit_with_masked_cys` executes
/// (`INV-W2A-THREE-PHASE-BIFURCATION-2`, `INV-PI-BINARY-CYS-MASK-1`).
#[expect(
    clippy::cast_possible_truncation,
    reason = "seq_len and mature indices are clamped to <= u16::MAX and bounded polypeptide charge fits IEEE-754 f32"
)]
fn apply_builtin_c_term_fusion_to_cleavage_profile(
    cp: &mut CleavageMatureProfileDto,
    slice_poly: PolypeptideSlice<'_>,
    intent: ConstructCompartmentIntent,
    cleavage_opts: CleavageEvalOptions,
    hit: BuiltInFusionTagHit,
) {
    if hit.terminus != FusionTagTerminus::CTerm {
        return;
    }
    let expressed_residues = slice_poly.residues();
    let seq_len = expressed_residues.len().min(usize::from(u16::MAX));
    let cargo_end0 = usize::from(hit.cargo_span_1based.end_1based()).min(seq_len);
    let (mature_start0, raw_core_start0) = recover_upstream_n_cleavage_for_short_c_fusion(
        cp,
        slice_poly,
        intent,
        cleavage_opts,
        cargo_end0,
    );
    let mature_end0 = hit.scissile_cut_0based.min(seq_len);
    if mature_end0 < mature_start0.saturating_add(MIN_MATURE_CORE_LEN) {
        return;
    }
    let c_tag_dto = DetectedTerminalTagDto {
        kind: hit.kind.into(),
        terminus: TagTerminus::CTerm,
        span: hit.tag_span_1based,
    };
    if !cp
        .detected_tags
        .iter()
        .any(|t| t.terminus == c_tag_dto.terminus && t.kind == c_tag_dto.kind)
    {
        cp.detected_tags.push(c_tag_dto);
    }
    cp.c_protease_site = Some(hit.protease_label.to_owned());
    cp.c_cleavage_pos = ConstructPos1::new(mature_end0 as u16);
    cp.mature_span =
        ConstructSpan1::from_raw_1based((mature_start0 + 1) as u16, mature_end0 as u16);

    let core_start0 = raw_core_start0.max(mature_start0).min(mature_end0);
    let raw_core_end0 = cargo_end0.min(mature_end0);
    let (core_s0, core_e0) = if raw_core_end0 >= core_start0.saturating_add(MIN_MATURE_CORE_LEN) {
        (core_start0, raw_core_end0)
    } else {
        (mature_start0, mature_end0)
    };
    cp.target_core_span = ConstructSpan1::from_raw_1based((core_s0 + 1) as u16, core_e0 as u16);

    let mature_slice = &expressed_residues[mature_start0..mature_end0];
    let mature_comp = AaComposition::from_residues(mature_slice);
    let (mature_pi, mature_charge_ph74) =
        mature_comp.masked_ph74_pi_and_charge(cleavage_opts.non_titratable_cys_masked);
    let mature_proven_pairs = match cleavage_opts.disulfide_redox {
        pvault_core::biophysics::CleavageDisulfideRedoxPolicy::DefaultByIntent => None,
        pvault_core::biophysics::CleavageDisulfideRedoxPolicy::Proven3d {
            mature_pairs, ..
        } => Some(mature_pairs),
    };
    cp.mature_len = mature_slice.len() as u16;
    cp.mature_mw_da = round_2dp(
        pvault_core::biophysics::compute_molecular_weight_da_with_disulfides(
            &mature_comp,
            intent,
            mature_proven_pairs,
        ),
    );
    cp.mature_pi = mature_pi;
    cp.mature_charge_ph74 = mature_charge_ph74;
    cp.mature_a280_molar = pvault_core::biophysics::compute_molar_extinction_280_with_disulfides(
        &mature_comp,
        intent,
        mature_proven_pairs,
    );
    cp.mature_a280_molar_reduced =
        pvault_core::biophysics::compute_optional_reduced_molar_extinction_280_with_disulfides(
            &mature_comp,
            intent,
            mature_proven_pairs,
        );
    cp.neo_n_terminus = mature_slice.first().map_or('-', |r| r.to_char());
    cp.nt_pyroglutamate_risk = (cp.cleavage_pos.is_some()
        && matches!(cp.neo_n_terminus, 'Q' | 'E'))
        || (cp.cleavage_pos.is_none()
            && slice_poly.termini().has_intact_n_term()
            && cp.neo_n_terminus == 'Q');
    // Retained solely internally for MAP Met1 excision exact-mass calculation; never exposed on wire.
    cp.mature_n_degron = Some(evaluate_n_degron_audit(mature_slice));
}

fn build_one_d_diagnostics_context(
    mature_view: Option<MatureCargoView<'_>>,
    signal_peptide: super::biology::ResolvedSignalPeptide,
    intent: ConstructCompartmentIntent,
) -> OneDDiagnosticsContext {
    let (mature_post_sp_gravy, mature_post_sp_len) =
        if intent == ConstructCompartmentIntent::Secreted {
            mature_view.map_or((None, None), |view| {
                let post_sp = view.post_sp_residues(signal_peptide);
                if post_sp.is_empty() {
                    (None, None)
                } else {
                    let gravy =
                        BiophysicsSummaryDto::from_polypeptide(PolypeptideSlice::cropped(post_sp))
                            .gravy;
                    let len = u16::try_from(post_sp.len()).unwrap_or(u16::MAX);
                    (Some(gravy), Some(len))
                }
            })
        } else {
            (None, None)
        };
    let poly_gln_span = mature_view.and_then(|view| {
        let local_span = find_longest_poly_gln_tract(view.residues())?;
        let offset = view.expressed_span().start_1based().saturating_sub(1);
        local_span.checked_shift(offset)
    });
    let aromatic_run_span = mature_view.and_then(|view| {
        let local_span = find_extreme_aromatic_homopolymer_tract(view.residues())?;
        let offset = view.expressed_span().start_1based().saturating_sub(1);
        local_span.checked_shift(offset)
    });
    OneDDiagnosticsContext {
        mature_post_sp_gravy,
        mature_post_sp_len,
        protein_sol_outcome: None,
        tract_hazards: TractHazards {
            poly_gln_span,
            aromatic_run_span,
        },
    }
}

/// Minimum contiguous identical aromatic (`W`/`F`/`Y`) homopolymer run length (`>= 12 aa`).
const EXTREME_IDENTICAL_AROMATIC_RUN_MIN: usize = 12;
/// Minimum contiguous mixed `[FWY]`-only aromatic tract length (`>= 15 aa`).
const EXTREME_MIXED_AROMATIC_RUN_MIN: usize = 15;

/// Single-pass $O(L)$ scanner for extreme contiguous aromatic (`W`/`F`/`Y`) homopolymer or
/// `[FWY]`-only tracts inside mature cargo (`>= 12` identical `W`/`F`/`Y` or `>= 15` mixed `[FWY]`).
fn find_extreme_aromatic_homopolymer_tract(residues: &[Residue]) -> Option<ConstructSpan1> {
    let mut best: Option<(usize, usize)> = None;
    let mut mixed_start = 0usize;
    let mut mixed_len = 0usize;
    let mut same_res: Option<Residue> = None;
    let mut same_start = 0usize;
    let mut same_len = 0usize;

    let mut consider = |start0: usize, len: usize| {
        if best.is_none_or(|(bs, bl)| len > bl || (len == bl && start0 < bs)) {
            best = Some((start0, len));
        }
    };

    for (idx, &res) in residues.iter().enumerate() {
        if matches!(res, Residue::W | Residue::F | Residue::Y) {
            if mixed_len == 0 {
                mixed_start = idx;
            }
            mixed_len += 1;
            if mixed_len >= EXTREME_MIXED_AROMATIC_RUN_MIN {
                consider(mixed_start, mixed_len);
            }
            if same_res == Some(res) {
                same_len += 1;
            } else {
                same_res = Some(res);
                same_start = idx;
                same_len = 1;
            }
            if same_len >= EXTREME_IDENTICAL_AROMATIC_RUN_MIN {
                consider(same_start, same_len);
            }
        } else {
            mixed_len = 0;
            same_res = None;
            same_len = 0;
        }
    }

    let (start0, len) = best?;
    let s1 = u16::try_from(start0.saturating_add(1)).ok()?;
    let e1 = u16::try_from(start0.saturating_add(len)).ok()?;
    ConstructSpan1::from_raw_1based(s1, e1)
}

#[inline]
fn count_cysteines_u16(residues: &[Residue]) -> u16 {
    u16::try_from(residues.iter().filter(|&&r| r == Residue::C).count()).unwrap_or(u16::MAX)
}

struct ActiveMatureSpanCys<'a> {
    mature_slice: Option<&'a [Residue]>,
    active_span_1based: Option<(u16, u16)>,
    active_cys_count: u16,
}

/// Resolves the mature residue slice, optional active 1-based span (when cleavage occurred), and
/// active cysteine count for `cleavage_profile` in expressed-chain coordinates.
fn resolve_active_mature_span_and_cys<'a>(
    expressed_residues: &'a [Residue],
    expressed_cys_count: u16,
    cleavage_profile: &CleavageMatureProfileDto,
) -> ActiveMatureSpanCys<'a> {
    let has_cleavage =
        cleavage_profile.cleavage_pos.is_some() || cleavage_profile.c_cleavage_pos.is_some();
    let mature_span = has_cleavage
        .then_some(cleavage_profile.mature_span)
        .flatten();
    match mature_span {
        Some(span) => {
            let s0 =
                usize::from(span.start_1based().saturating_sub(1)).min(expressed_residues.len());
            let e0 = usize::from(span.end_1based()).min(expressed_residues.len());
            if e0 > s0 && (s0 > 0 || e0 < expressed_residues.len()) {
                let slice = &expressed_residues[s0..e0];
                ActiveMatureSpanCys {
                    mature_slice: Some(slice),
                    active_span_1based: Some((span.start_1based(), span.end_1based())),
                    active_cys_count: count_cysteines_u16(slice),
                }
            } else {
                ActiveMatureSpanCys {
                    mature_slice: None,
                    active_span_1based: None,
                    active_cys_count: expressed_cys_count,
                }
            }
        }
        None => ActiveMatureSpanCys {
            mature_slice: None,
            active_span_1based: None,
            active_cys_count: expressed_cys_count,
        },
    }
}

/// Single authoritative 3D span-reconciled mature disulfide count shared identically by BOTH
/// `cleavage_profile.mature_*` (`evaluate_chain_mature_buffer_and_cleavage`) AND
/// `exact_mass.mature_oxidized` (`compute_chain_exact_mass_profile`), eliminating any MW/A280
/// redox contradiction whenever a 3D template (`surface_audit`) is present.
fn resolve_authoritative_mature_disulfide_bonds(
    surface_audit: &ChainSurfaceAuditDto,
    active_span_1based: Option<(u16, u16)>,
    expressed_cys_count: u16,
    active_cys_count: u16,
) -> u16 {
    let pairs: Vec<(u16, u16)> = surface_audit
        .disulfide_pairs
        .iter()
        .map(|p| (p.res_i_1based.get(), p.res_j_1based.get()))
        .collect();
    pvault_core::biophysics::reconcile_active_span_disulfide_bonds(
        &pairs,
        surface_audit.disulfide_pairs_total_count,
        active_span_1based,
        expressed_cys_count,
        active_cys_count,
    )
}

fn compute_chain_exact_mass_profile(
    expressed_residues: &[Residue],
    expressed_cys_count: u16,
    cleavage_profile: &CleavageMatureProfileDto,
    surface_audit: Option<&ChainSurfaceAuditDto>,
) -> Option<pvault_core::biophysics::ConstructExactMassProfileDto> {
    let ActiveMatureSpanCys {
        mature_slice: mature_residues,
        active_span_1based,
        active_cys_count,
    } = resolve_active_mature_span_and_cys(
        expressed_residues,
        expressed_cys_count,
        cleavage_profile,
    );
    let active_disulfide_bonds = surface_audit.map_or(0u16, |surf| {
        resolve_authoritative_mature_disulfide_bonds(
            surf,
            active_span_1based,
            expressed_cys_count,
            active_cys_count,
        )
    });
    let interchain_disulfide_cysteines_count =
        surface_audit.map_or(0u16, |surf| surf.interchain_disulfide_cysteines_count);
    let map_outcome = cleavage_profile
        .mature_n_degron
        .as_ref()
        .map(|nd| nd.map_outcome);
    pvault_core::biophysics::compute_construct_exact_mass_profile(
        pvault_core::biophysics::ConstructExactMassInput {
            expressed_residues,
            mature_residues,
            has_n_cleavage: cleavage_profile.cleavage_pos.is_some(),
            active_disulfide_bonds,
            interchain_disulfide_cysteines_count,
            map_outcome,
            nt_pyroglutamate_risk: cleavage_profile.nt_pyroglutamate_risk,
        },
    )
}

fn build_initial_chain_viability_dto(
    parts: &mut ChainViabilityBuildParts<'_>,
    liability_motif_strings: Vec<String>,
    nglyc_sequon_spans: Vec<ConstructSpan1>,
) -> ChainViabilityDto {
    let input = parts.input;
    let chain = input.expressed_chain;
    let bio = &parts.bio;
    let exact_mass = compute_chain_exact_mass_profile(
        &chain.residues,
        bio.cys_count,
        &parts.cleavage_profile,
        parts.stage3.structural_model.surface_audit.as_ref(),
    );
    let unmodeled_3d_spans = parts
        .stage3
        .structural_model
        .compute_unmodeled_3d_spans(chain.residues.len());
    let target_core_len = parts
        .cleavage_profile
        .target_core_span
        .or(parts.cleavage_profile.mature_span)
        .map_or(chain.residues.len(), |sp| usize::from(sp.len_u16()));
    let clade_verification = parts
        .stage2
        .anchor
        .clade_outcome()
        .verification_state(target_core_len);
    let expressed_charge_ph74 = parts.cleavage_profile.expressed_charge_ph74;
    let wire_cleavage = AuditCleavageProfileDto::from(std::mem::take(&mut parts.cleavage_profile));
    ChainViabilityDto {
        chain_id: u32::try_from(input.idx + 1).unwrap_or(1),
        identical_to_chain_id: None,
        header: chain.header.clone(),
        seq_len: chain.residues.len(),
        matched_accession: parts.annotations.matched_accession.take(),
        matched_seq_id: parts.annotations.matched_seq_id,
        cluster_id: parts.annotations.cluster_id,
        family_name: parts.annotations.family_name.take(),
        neff: Some(parts.neff),
        homolog_count: parts.homolog_count,
        has_signal_peptide: parts.biology.signal_peptide.is_active(),
        signal_peptide_cleavage_pos: parts.biology.signal_peptide.cleavage_pos(),
        tm_helices: bio.tm_helices,
        coiled_coils: bio.coiled_coils,
        max_hydro_19: Some(bio.max_hydro_19),
        gravy: Some(bio.gravy),
        cys_count: bio.cys_count,
        aliphatic_index: Some(bio.aliphatic_index),
        net_charge_ph74: Some(expressed_charge_ph74),
        primary_template: None,
        status: ConstructPreFlightStatus::Unverified,
        liability_motifs: liability_motif_strings,
        compartment_hints: std::mem::take(&mut parts.annotations.compartment_hints),
        cofactors: std::mem::take(&mut parts.cofactors),
        cleavage_profile: Some(wire_cleavage),
        exact_mass,
        buffer_audit: Some(std::mem::take(&mut parts.buffer_audit)),
        domains: std::mem::take(&mut parts.domains),
        template_mutations: std::mem::take(&mut parts.template_mutations),
        unmodeled_3d_spans,
        nglyc_sequon_spans,
        construct_fitness: parts.stage2.fitness_outcome.scored().cloned(),
        surface_audit: parts.stage3.structural_model.surface_audit.take(),
        epistasis_gating_mode: parts.epistasis_gating_mode,
        epistasis: parts.epistasis.take(),
        clade_verification,
    }
}

fn build_chain_evaluated_summary(parts: &ChainViabilityBuildParts<'_>) -> ChainEvaluatedSummary {
    let chain_id = u32::try_from(parts.input.idx + 1).unwrap_or(1);
    let surf = parts.stage3.structural_model.surface_audit.as_ref();
    let (primary_template_source, primary_template_accession) = surf.map_or((None, None), |s| {
        (s.template_source, s.template_accession.clone())
    });
    ChainEvaluatedSummary {
        chain_id,
        identical_to_chain_id: None,
        seq_len: parts.input.expressed_chain.residues.len(),
        has_homologous_cluster: parts.annotations.cluster_id.is_some(),
        biology: parts.biology,
        cleavage_mechanism: parts.cleavage_profile.n_cleavage_mechanism,
        primary_template_source,
        primary_template_accession,
        has_truncated_globular_domain: parts
            .stage3
            .structural_model
            .domain_completeness
            .is_truncated(),
        compartment_hints: parts.annotations.compartment_hints.clone(),
        oxidizing_3d_disulfides: count_oxidizing_3d_disulfides(surf),
        cofactors: parts.cofactors.clone(),
        buffer_audit: parts.buffer_audit,
    }
}

fn compute_unmodeled_secreted_cys_guard(
    parts: &ChainViabilityBuildParts<'_>,
    dto: &ChainViabilityDto,
    expressed_residues: &[Residue],
) -> UnmodeledSecretedCysGuard {
    if parts.input.query.intent != ConstructCompartmentIntent::Secreted {
        return UnmodeledSecretedCysGuard::None;
    }
    let Some(surf) = dto.surface_audit.as_ref() else {
        return UnmodeledSecretedCysGuard::None;
    };
    let model = &parts.stage3.structural_model;
    let has_shared = parts.input.spine.has_shared_3d_co_complex;
    let interchain_cov = parts.interchain_disulfide_coverage;
    let surf_is_exp = model.primary_template.as_ref().map_or_else(
        || {
            surf.template_source
                .is_some_and(pvault_core::types::StructureSource::is_experimental)
        },
        |t| {
            t.resolved_3d
                .structure_source
                .is_some_and(pvault_core::types::StructureSource::is_experimental)
        },
    );
    let fallback_monomeric = !has_shared
        || !surf_is_exp
        || interchain_cov != super::InterchainDisulfideCoverage::CoComplexEvaluated;
    let iface_mask = parts.input.spine.quaternary_interface_mask.as_ref();
    let chain_has_monomeric_template = if model.domains.is_empty() {
        fallback_monomeric
    } else {
        !has_shared
            || interchain_cov != super::InterchainDisulfideCoverage::CoComplexEvaluated
            || model.domains.iter().any(|dom| {
                let is_exp = dom
                    .template
                    .resolved_3d
                    .structure_source
                    .is_some_and(pvault_core::types::StructureSource::is_experimental);
                if !is_exp {
                    return true;
                }
                model.is_composite()
                    && !dom.residue_map.segments().iter().any(|seg| {
                        (0..seg.len).any(|rel| {
                            iface_mask
                                .as_bool_slice()
                                .get(seg.construct_start0 + rel)
                                .copied()
                                .unwrap_or(false)
                        })
                    })
            })
    };
    if !chain_has_monomeric_template {
        return UnmodeledSecretedCysGuard::None;
    }
    let has_unmodeled_cys = if model.domains.is_empty() {
        let has_ig_c1 = dto
            .domains
            .iter()
            .any(|dom| super::is_ig_c1_set_domain_label(&dom.label));
        has_ig_c1
            || parts.biology.ig_class.is_canonical_antibody_format()
            || !surf_is_exp
            || expressed_residues.iter().enumerate().any(|(q0, &r)| {
                r == Residue::C
                    && ConstructPos1::try_from_usize(q0 + 1).is_some_and(|p| {
                        crate::linkers_orthologs::is_igg_core_hinge_cys(expressed_residues, p)
                    })
            })
    } else {
        expressed_residues.iter().enumerate().any(|(q0, &r)| {
            r == Residue::C
                && model
                    .resolve_domain_at_construct0(q0)
                    .and_then(|(dom, local_q0)| {
                        dom.projection
                            .construct_to_atom
                            .get(local_q0)
                            .copied()
                            .flatten()
                    })
                    .is_none()
        })
    };
    if has_unmodeled_cys {
        UnmodeledSecretedCysGuard::MonomericIgOrUnmodeledLoop
    } else {
        UnmodeledSecretedCysGuard::None
    }
}

#[inline]
fn update_best_sp_cys_candidate(slot: &mut Option<(u16, f32)>, pos1: u16, p_cleaved: f32) {
    let replace = match *slot {
        None => true,
        Some((cur_pos, cur_p)) => {
            p_cleaved.total_cmp(&cur_p).is_gt()
                || (p_cleaved.total_cmp(&cur_p).is_eq() && pos1 < cur_pos)
        }
    };
    if replace {
        *slot = Some((pos1, p_cleaved));
    }
}

fn compute_sp_cleaved_cys_adjustment(
    parts: &ChainViabilityBuildParts<'_>,
    dto: &ChainViabilityDto,
    expressed_poly: ExpressedPolypeptide<'_>,
    surface_cys_eval: &SurfaceCysEval,
    post_sp_cys_count: u16,
    raw_membrane_n_term_topology: MembraneNTermTopology,
) -> SpCleavedCysAdjustment {
    let intent = parts.input.query.intent;
    if intent != ConstructCompartmentIntent::Secreted {
        return SpCleavedCysAdjustment::None;
    }
    let would_emit_odd = match surface_cys_eval {
        SurfaceCysEval::Skipped => post_sp_cys_count % 2 == 1,
        SurfaceCysEval::Audited { .. } => surface_cys_eval
            .evaluate_unmodeled_odd_cys_parity(intent, post_sp_cys_count)
            .is_some(),
    };
    if !would_emit_odd {
        return SpCleavedCysAdjustment::None;
    }
    let residues = expressed_poly.residues();
    let active_sp_end1 = parts
        .biology
        .signal_peptide
        .cleavage_pos()
        .map_or(0u16, pvault_core::types::Pos1::get);
    let mature_span = dto.cleavage_profile.as_ref().and_then(|cp| cp.mature_span);
    let eff_start1 = mature_span
        .map_or(1u16, |sp| sp.start_1based())
        .max(active_sp_end1.saturating_add(1));
    let eff_end1 = mature_span.map_or(u16::try_from(residues.len()).unwrap_or(u16::MAX), |sp| {
        sp.end_1based()
    });
    if eff_start1 > eff_end1 {
        return SpCleavedCysAdjustment::None;
    }
    let sp_bundle = pvault_core::biophysics::resolve_signal_peptide_posterior_residues(
        expressed_poly.as_slice(),
        pvault_core::biophysics::SignalPeptideOverride::Predicted,
    );
    let tm_spans = super::motifs::sorted_tm_spans_from_topology(&parts.topology_spans);
    let resolved_3d_mask = parts
        .stage3
        .structural_model
        .resolved_3d_mask
        .as_bool_slice();
    let mut high_sp_cys = 0u16;
    let mut ambig_sp_cys = 0u16;
    let mut best_ambig: Option<(u16, f32)> = None;
    let mut best_low_pos: Option<(u16, f32)> = None;
    for pos1 in eff_start1..=eff_end1 {
        let idx0 = usize::from(pos1 - 1);
        if residues.get(idx0).copied() != Some(Residue::C) {
            continue;
        }
        if !tm_spans.is_empty()
            && raw_membrane_n_term_topology != MembraneNTermTopology::Indeterminate
            && !is_position_lumenal_extracellular(pos1, &tm_spans, raw_membrane_n_term_topology)
        {
            continue;
        }
        if resolved_3d_mask.get(idx0).copied().unwrap_or(false) {
            continue;
        }
        let p_cleaved = super::fused_sp_cys_cleavage_posterior(
            pos1,
            parts.biology.signal_peptide,
            sp_bundle.resolved,
            &sp_bundle.hmm,
            &sp_bundle.posterior,
        );
        if p_cleaved >= pvault_core::biophysics::CHOW_LOW_COST_INFO_POSITIVE_MIN {
            high_sp_cys += 1;
        } else if p_cleaved > pvault_core::biophysics::CHOW_CONFIDENT_NEGATIVE_MAX {
            ambig_sp_cys += 1;
            if pos1 <= 64 {
                update_best_sp_cys_candidate(&mut best_ambig, pos1, p_cleaved);
            }
        } else if p_cleaved > 0.0 && pos1 <= 64 {
            update_best_sp_cys_candidate(&mut best_low_pos, pos1, p_cleaved);
        }
    }
    if high_sp_cys % 2 == 1 {
        return SpCleavedCysAdjustment::ExcludeOddSpCleaved;
    }
    if high_sp_cys == 0 && ambig_sp_cys % 2 == 1 {
        let evidence = best_ambig.map(|(pos1, p)| {
            pvault_core::biophysics::project_sp_cys_retained_diagnostic_evidence(
                &sp_bundle.posterior,
                p,
                pos1,
            )
        });
        return SpCleavedCysAdjustment::SoftenedAmbiguousSpBand { evidence };
    }
    if let Some((pos1, p_cleaved)) = best_ambig.or(best_low_pos) {
        return SpCleavedCysAdjustment::AttachEvidence(
            pvault_core::biophysics::project_sp_cys_retained_diagnostic_evidence(
                &sp_bundle.posterior,
                p_cleaved,
                pos1,
            ),
        );
    }
    SpCleavedCysAdjustment::None
}

pub(super) fn assemble_and_finalize_chain_viability(
    mut parts: ChainViabilityBuildParts<'_>,
    nglyc_sequon_spans: Vec<ConstructSpan1>,
    raw_membrane_n_term_topology: MembraneNTermTopology,
) -> (ChainViabilityDto, ChainEvaluatedSummary, DiagnosticSink) {
    let chain = parts.input.expressed_chain;
    let eval_offset0 = parts.input.builtin_fusion.map_or(0usize, |hit| {
        usize::from(hit.cargo_span_1based.start_1based().saturating_sub(1))
    });
    super::motifs::append_secreted_synthetic_linker_furin_motifs(
        &super::motifs::SecretedFurinScanCtx {
            expressed_residues: &chain.residues,
            intent: parts.input.query.intent,
            domains: &parts.domains,
            projected_domains_3d: &parts.stage3.structural_model.domains,
            stage2_aligned_query_cols: parts.stage2.anchor.aligned_query_cols(),
            eval_offset0,
        },
        &mut parts.liability_motifs,
    );
    let liability_motif_strings = parts
        .liability_motifs
        .iter()
        .map(|m| m.display.clone())
        .collect();
    let expressed_poly = ExpressedPolypeptide::from_parsed_chain(chain);
    let raw_mature_view =
        MatureCargoView::from_cleavage_profile(expressed_poly, &parts.cleavage_profile);
    // Materialize Stage 3->4 `ChainEvaluatedSummary` directly from frozen Stage 1/2/3 producer
    // state BEFORE moving fields into the wire `ChainViabilityDto` (`INV-W4-3`).
    let summary = build_chain_evaluated_summary(&parts);
    let mut dto =
        build_initial_chain_viability_dto(&mut parts, liability_motif_strings, nglyc_sequon_spans);
    let unmodeled_secreted_cys_guard =
        compute_unmodeled_secreted_cys_guard(&parts, &dto, expressed_poly.residues());
    let surface_cys_eval = SurfaceCysEval::from_surface_audit_with_context(
        dto.surface_audit.as_ref(),
        &SurfaceCysEvalContext {
            intent: parts.input.query.intent,
            cofactors: &dto.cofactors,
            interchain_disulfide_coverage: parts.interchain_disulfide_coverage,
            expressed_residues: expressed_poly.residues(),
            unmodeled_secreted_cys_guard,
        },
    );
    let raw_sec = collect_special_residue_positions(expressed_poly.residues(), Residue::U, 0);
    let raw_pyl = collect_special_residue_positions(expressed_poly.residues(), Residue::O, 0);
    let raw_post_sp_cys_count = count_secreted_lumenal_cysteines(
        raw_mature_view,
        parts.biology.signal_peptide,
        &parts.topology_spans,
        parts.input.query.intent,
        raw_membrane_n_term_topology,
    );
    let sp_cys_adjustment = compute_sp_cleaved_cys_adjustment(
        &parts,
        &dto,
        expressed_poly,
        &surface_cys_eval,
        raw_post_sp_cys_count,
        raw_membrane_n_term_topology,
    );
    let primary_tm_span = parts
        .topology_spans
        .iter()
        .find(|ts| ts.kind == TopologySpanKind::TransmembraneHelix)
        .map(|ts| ts.span);
    let sink = emit_slice_for_parts(
        &parts,
        &SliceEmissionSpec {
            chain: &dto,
            biology: parts.biology,
            mature_view: raw_mature_view,
            post_sp_cys_count: raw_post_sp_cys_count,
            sp_cys_adjustment: &sp_cys_adjustment,
            primary_tm_span,
            liability_motifs: &parts.liability_motifs,
            selenocysteine_positions: &raw_sec,
            pyrrolysine_positions: &raw_pyl,
            bayesian_evidence: parts.bayesian_evidence,
            clade_outcome: parts.stage2.anchor.clade_outcome(),
            fitness_outcome: &parts.stage2.fitness_outcome,
            surface_cys_eval: &surface_cys_eval,
        },
    );
    dto.status = sink.preflight_status();
    (dto, summary, sink)
}

pub(crate) fn evaluate_slice_post_cleavage_buffer_audit_with_fusion(
    slice_poly: PolypeptideSlice<'_>,
    intent: ConstructCompartmentIntent,
    cleavage_opts: CleavageEvalOptions,
    builtin_fusion: Option<BuiltInFusionTagHit>,
) -> (CleavageMatureProfileDto, IsoelectricBufferAuditDto) {
    let mut cleavage_profile =
        evaluate_cleavage_and_mature_profile_with_options(slice_poly, intent, cleavage_opts);
    if let Some(hit) = builtin_fusion
        && hit.terminus == FusionTagTerminus::CTerm
    {
        apply_builtin_c_term_fusion_to_cleavage_profile(
            &mut cleavage_profile,
            slice_poly,
            intent,
            cleavage_opts,
            hit,
        );
    }
    let mature_slice = MatureCargoView::from_cleavage_profile(
        ExpressedPolypeptide::new(slice_poly),
        &cleavage_profile,
    )
    .map_or(&[][..], MatureCargoView::residues);
    let buffer_audit = evaluate_isoelectric_buffer_audit_with_masked_cys(
        mature_slice,
        cleavage_opts.non_titratable_cys_masked,
    );
    (cleavage_profile, buffer_audit)
}

pub(super) fn evaluate_chain_mature_buffer_and_cleavage(
    (construct_slice, expressed_cys_count): (PolypeptideSlice<'_>, u16),
    intent: ConstructCompartmentIntent,
    cleavage_opts: CleavageEvalOptions,
    builtin_fusion: Option<BuiltInFusionTagHit>,
    structural_model: &ChainStructuralModel,
) -> (CleavageMatureProfileDto, IsoelectricBufferAuditDto) {
    // Single authoritative mature disulfide count: whenever `surface_audit` is present (under
    // oxidizing intents `Secreted`/`Membrane`, regardless of `has_untrusted_disulfide_register`
    // or template coverage) or on `Membrane` intent without 3D, NEVER fall back to
    // `DefaultByIntent` (`floor(total_cys / 2)`), keeping `cleavage_profile.mature_*` and
    // `exact_mass.mature_oxidized` bit-consistent while preserving reduced `expressed_*`
    // (`INV-CORE-EXPRESSED-REDUCED-6`).
    let proven_3d_surface = (intent != ConstructCompartmentIntent::Cytosolic)
        .then_some(structural_model.surface_audit.as_ref())
        .flatten();
    let expressed_residues = construct_slice.residues();
    let initial_expressed_pairs = proven_3d_surface.map(|surf| {
        resolve_authoritative_mature_disulfide_bonds(
            surf,
            None,
            expressed_cys_count,
            expressed_cys_count,
        )
    });
    let disulfide_redox = if let Some(expressed_pairs) = initial_expressed_pairs {
        pvault_core::biophysics::CleavageDisulfideRedoxPolicy::Proven3d {
            expressed_pairs,
            mature_pairs: expressed_pairs,
        }
    } else if intent == ConstructCompartmentIntent::Membrane
        || structural_model.has_untrusted_disulfide_register
    {
        pvault_core::biophysics::CleavageDisulfideRedoxPolicy::Proven3d {
            expressed_pairs: 0,
            mature_pairs: 0,
        }
    } else {
        pvault_core::biophysics::CleavageDisulfideRedoxPolicy::DefaultByIntent
    };
    let raw_opts = CleavageEvalOptions {
        non_titratable_cys_masked: structural_model.raw_non_titratable_cys_masked,
        disulfide_redox,
        ..cleavage_opts
    };
    let (mut cleavage_profile, buffer_audit) =
        evaluate_slice_post_cleavage_buffer_audit_with_fusion(
            construct_slice,
            intent,
            raw_opts,
            builtin_fusion,
        );
    if let (Some(surf), Some(expressed_pairs)) = (proven_3d_surface, initial_expressed_pairs) {
        let ActiveMatureSpanCys {
            mature_slice: mature_slice_opt,
            active_span_1based,
            active_cys_count,
        } = resolve_active_mature_span_and_cys(
            expressed_residues,
            expressed_cys_count,
            &cleavage_profile,
        );
        if let Some(mature_slice) = mature_slice_opt {
            let mature_pairs = resolve_authoritative_mature_disulfide_bonds(
                surf,
                active_span_1based,
                expressed_cys_count,
                active_cys_count,
            );
            if mature_pairs != expressed_pairs {
                cleavage_profile.reconcile_proven_3d_mature_a280(
                    mature_slice,
                    intent,
                    mature_pairs,
                );
            }
        }
    }
    (cleavage_profile, buffer_audit)
}

fn collect_special_residue_positions(
    residues: &[Residue],
    target: Residue,
    offset: u16,
) -> Vec<ConstructPos1> {
    residues
        .iter()
        .enumerate()
        .filter_map(|(i, &r)| {
            if r != target {
                return None;
            }
            let pos = u16::try_from(i + 1).ok()?.saturating_add(offset);
            ConstructPos1::new(pos)
        })
        .collect()
}

pub(crate) fn count_post_sp_mature_cysteines(
    mature_view: Option<MatureCargoView<'_>>,
    signal_peptide: super::biology::ResolvedSignalPeptide,
) -> u16 {
    let Some(view) = mature_view else {
        return 0;
    };
    count_cysteines_u16(view.post_sp_residues(signal_peptide))
}

fn count_secreted_lumenal_cysteines(
    mature_view: Option<MatureCargoView<'_>>,
    signal_peptide: super::biology::ResolvedSignalPeptide,
    full_topology_spans: &[TopologySpanDto],
    intent: ConstructCompartmentIntent,
    raw_membrane_n_term_topology: MembraneNTermTopology,
) -> u16 {
    let Some(view) = mature_view else {
        return 0;
    };
    if intent != ConstructCompartmentIntent::Secreted
        || raw_membrane_n_term_topology == MembraneNTermTopology::Indeterminate
    {
        return count_post_sp_mature_cysteines(Some(view), signal_peptide);
    }
    let tm_spans = super::motifs::sorted_tm_spans_from_topology(full_topology_spans);
    if tm_spans.is_empty() {
        return count_post_sp_mature_cysteines(Some(view), signal_peptide);
    }
    let sp_end1 = signal_peptide
        .cleavage_pos()
        .map_or(0u16, ConstructPos1::get);
    let view_start1 = view.expressed_span().start_1based();
    let count = view
        .residues()
        .iter()
        .enumerate()
        .filter(|&(rel_idx, &res)| {
            if res != Residue::C {
                return false;
            }
            let Ok(offset) = u16::try_from(rel_idx) else {
                return false;
            };
            let pos1 = view_start1.saturating_add(offset);
            pos1 > sp_end1
                && is_position_lumenal_extracellular(pos1, &tm_spans, raw_membrane_n_term_topology)
        })
        .count();
    u16::try_from(count).unwrap_or(u16::MAX)
}

#[derive(Copy, Clone)]
struct SliceEmissionSpec<'a> {
    chain: &'a ChainViabilityDto,
    biology: ChainBiologyClass,
    mature_view: Option<MatureCargoView<'a>>,
    post_sp_cys_count: u16,
    sp_cys_adjustment: &'a SpCleavedCysAdjustment,
    primary_tm_span: Option<ConstructSpan1>,
    liability_motifs: &'a [StructuredLiabilityMotif],
    selenocysteine_positions: &'a [ConstructPos1],
    pyrrolysine_positions: &'a [ConstructPos1],
    bayesian_evidence: super::ChainBayesianEvidence,
    clade_outcome: &'a super::outcomes::CladeEvalOutcome,
    fitness_outcome: &'a super::outcomes::FitnessEvalOutcome,
    surface_cys_eval: &'a SurfaceCysEval,
}

/// Pure single-pass diagnostic emitter (`INV-W4-1`, `INV-AUDIT-WRITEONLY-SINK-1`).
fn emit_slice_for_parts(
    parts: &ChainViabilityBuildParts<'_>,
    spec: &SliceEmissionSpec<'_>,
) -> DiagnosticSink {
    let query = parts.input.query;
    let policy = query.policy();
    let one_d_ctx = build_one_d_diagnostics_context(
        spec.mature_view,
        spec.biology.signal_peptide,
        query.intent,
    );
    let has_resolved_3d_template = spec.chain.surface_audit.is_some()
        || spec.chain.primary_template.is_some()
        || !matches!(spec.surface_cys_eval, SurfaceCysEval::Skipped);
    // Single-chain construct audits now run `FullAdaptive` + ProteinMPNN 3D unconditionally
    // whenever a 3D template is resolved (`INV-CORE-UNIFIED-PIPELINE-7`).
    let requests_mpnn_eval = true;
    let mpnn_3d_skip = if parts.input.mpnn_status.is_disabled_by_flag()
        && has_resolved_3d_template
        && requests_mpnn_eval
    {
        Mpnn3dAuditSkipState::DisabledByFlagOn3dEval
    } else {
        Mpnn3dAuditSkipState::ActiveOrNotApplicable
    };
    emit_slice_diagnostics(&AuditedSlice {
        chain: spec.chain,
        vault_depth: parts.input.vault_depth,
        chain_kind: parts.input.chain_kind,
        policy,
        stoichiometry: parts.input.stoichiometry,
        sp_cys_adjustment: spec.sp_cys_adjustment,
        suite: AuditSuiteRequest::from_flags(
            query.batch_construct_seqs.is_some(),
            query.dms_span.is_some(),
        ),
        biology: spec.biology,
        one_d_ctx,
        post_sp_cys_count: spec.post_sp_cys_count,
        primary_tm_span: spec.primary_tm_span,
        liability_motifs: spec.liability_motifs,
        selenocysteine_positions: spec.selenocysteine_positions,
        pyrrolysine_positions: spec.pyrrolysine_positions,
        bayesian_evidence: spec.bayesian_evidence,
        clade_outcome: spec.clade_outcome,
        fitness_outcome: spec.fitness_outcome,
        surface_cys_eval: spec.surface_cys_eval,
        structural_regime: parts.stage3.structural_model.structural_regime,
        mpnn_3d_skip,
    })
}
