//! Chain Cleavage/Buffer Audits, Exact Mass & Single-Pass Diagnostic Assembly
//! (`pvault_audit::chain_eval::diagnostics_view`).

use super::ChainViabilityBuildParts;
use super::biology::{ChainBiologyClass, TractHazards};
use super::frames::{ExpressedPolypeptide, MatureCargoView};
use super::motifs::{StructuredLiabilityMotif, is_position_lumenal_extracellular};
use super::outcomes::{
    AuditSuiteRequest, MembraneZeroTmPolicy, OneDDiagnosticsContext, PendingMultimerOddCysSecreted,
    ResolvedDisulfideState, SpCleavedCysAdjustment, SurfaceCysEval, SurfaceCysEvalContext,
    UnmodeledSecretedCysGuard,
};
use crate::ChainEvaluatedSummary;
use crate::diagnostics::{
    AuditedSlice, DiagnosticSink, TopoAuditSkipState, VepAuditSkipState, emit_slice_diagnostics,
};
use crate::dto::{
    ChainEvidenceCoverageInput, ChainViabilityDto, EvidenceCoverageDto,
    Structure3dCoverageConstraint,
};
use crate::structural_model::ChainStructuralModel;
use pvault_core::biophysics::{
    BiophysicsSummaryDto, BuiltInFusionTagHit, CleavageEvalOptions, CleavageMatureProfileDto,
    ConstructCompartmentIntent, DetectedTerminalTagDto, ExtremeCTagPolicy, FusionTagTerminus,
    IsoelectricBufferAuditDto, MIN_MATURE_CORE_LEN, MembraneNTermTopology, ResolvedCleavageBounds,
    TagTerminus, TopologySpanDto, TopologySpanKind, evaluate_isoelectric_buffer_audit,
    evaluate_n_degron_audit, find_longest_poly_gln_tract, materialize_cleavage_profile_from_bounds,
    resolve_cleavage_bounds_with_options,
};
use pvault_core::types::{
    ConstructPos1, ConstructSpan0, ConstructSpan1, PolypeptideSlice, Residue,
};

/// Recovers N-terminal cleavage bounds when a short-cargo C-terminal fusion (`cargo_end <= 64`)
/// caused `pvault-core`'s N-terminal cassette scan (`0..64`) to claim the C-junction protease.
fn recover_upstream_n_cleavage_for_short_c_fusion(
    bounds: &mut ResolvedCleavageBounds,
    slice_poly: PolypeptideSlice<'_>,
    intent: ConstructCompartmentIntent,
    cleavage_opts: CleavageEvalOptions,
    cargo_end0: usize,
) {
    let seq_len = slice_poly.len().min(usize::from(u16::MAX));
    let mature_start0 = bounds.mature_start.min(seq_len);
    let collided = bounds
        .cleavage_pos_1based
        .is_some_and(|p| usize::from(p) > cargo_end0)
        || mature_start0 >= cargo_end0;
    if !collided {
        return;
    }
    let Some(prefix_poly) = slice_poly.subslice(0..cargo_end0.min(seq_len)) else {
        bounds.cleavage_pos_1based = None;
        bounds.n_protease_site = None;
        bounds.n_cleavage_mechanism = pvault_core::biophysics::CleavageMechanism::None;
        bounds.mature_start = 0;
        bounds.core_s0 = 0;
        return;
    };
    let Some(prefix_bounds) = resolve_cleavage_bounds_with_options(
        prefix_poly,
        intent,
        CleavageEvalOptions {
            sp_override: cleavage_opts.sp_override,
            c_tag_policy: ExtremeCTagPolicy::SuppressExactWildType,
            large_n_fusion_tag: None,
            predicted_sp_clamp: cleavage_opts.predicted_sp_clamp,
            host: cleavage_opts.host,
        },
    ) else {
        bounds.cleavage_pos_1based = None;
        bounds.n_protease_site = None;
        bounds.n_cleavage_mechanism = pvault_core::biophysics::CleavageMechanism::None;
        bounds.mature_start = 0;
        bounds.core_s0 = 0;
        return;
    };
    bounds.cleavage_pos_1based = prefix_bounds.cleavage_pos_1based;
    bounds.n_cleavage_mechanism = prefix_bounds.n_cleavage_mechanism;
    bounds.n_protease_site = prefix_bounds
        .cleavage_pos_1based
        .and(prefix_bounds.n_protease_site);
    for tag in prefix_bounds.detected_tags {
        if tag.terminus == TagTerminus::NTerm
            && !bounds
                .detected_tags
                .iter()
                .any(|existing| existing.terminus == tag.terminus && existing.kind == tag.kind)
        {
            let insert_idx = bounds
                .detected_tags
                .iter()
                .take_while(|t| t.terminus == TagTerminus::NTerm)
                .count();
            bounds.detected_tags.insert(insert_idx, tag);
        }
    }
    bounds.mature_start = prefix_bounds.mature_start.min(seq_len);
    bounds.core_s0 = prefix_bounds.core_s0.max(bounds.mature_start).min(seq_len);
}

/// Applies a verified C-terminal built-in solubility/purification fusion tag
/// (`FusionTagTerminus::CTerm`) directly onto [`ResolvedCleavageBounds`] **strictly before**
/// single-pass MW/pI/A280 materialization and `ResolvedDisulfideState` resolution
/// (`INV-W2A-THREE-PHASE-BIFURCATION-2`, `INV-W1-REDOX-SSOT-1`).
fn apply_builtin_c_term_fusion_to_bounds(
    bounds: &mut ResolvedCleavageBounds,
    slice_poly: PolypeptideSlice<'_>,
    intent: ConstructCompartmentIntent,
    cleavage_opts: CleavageEvalOptions,
    hit: BuiltInFusionTagHit,
) {
    if hit.terminus != FusionTagTerminus::CTerm {
        return;
    }
    let seq_len = slice_poly.len().min(usize::from(u16::MAX));
    let cargo_end0 = usize::from(hit.cargo_span_1based.end_1based()).min(seq_len);
    recover_upstream_n_cleavage_for_short_c_fusion(
        bounds,
        slice_poly,
        intent,
        cleavage_opts,
        cargo_end0,
    );
    let mature_start0 = bounds.mature_start.min(seq_len);
    let mature_end0 = hit.scissile_cut_0based.min(seq_len);
    if mature_end0 < mature_start0.saturating_add(MIN_MATURE_CORE_LEN) {
        return;
    }
    let c_tag_dto = DetectedTerminalTagDto {
        kind: hit.kind.into(),
        terminus: TagTerminus::CTerm,
        span: hit.tag_span_1based,
    };
    if !bounds
        .detected_tags
        .iter()
        .any(|t| t.terminus == c_tag_dto.terminus && t.kind == c_tag_dto.kind)
    {
        bounds.detected_tags.push(c_tag_dto);
    }
    bounds.c_protease_site = Some(hit.protease_label.to_owned());
    bounds.c_cleavage_pos_1based = u16::try_from(mature_end0).ok().filter(|&p| p > 0);
    bounds.mature_start = mature_start0;
    bounds.mature_end = mature_end0;

    let core_start0 = bounds.core_s0.max(mature_start0).min(mature_end0);
    let raw_core_end0 = cargo_end0.min(mature_end0);
    let (core_s0, core_e0) = if raw_core_end0 >= core_start0.saturating_add(MIN_MATURE_CORE_LEN) {
        (core_start0, raw_core_end0)
    } else {
        (mature_start0, mature_end0)
    };
    bounds.core_s0 = core_s0;
    bounds.core_e0 = core_e0;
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
    let mut best: Option<ConstructSpan0> = None;
    let mut mixed_start = 0usize;
    let mut mixed_len = 0usize;
    let mut same_res: Option<Residue> = None;
    let mut same_start = 0usize;
    let mut same_len = 0usize;

    let mut consider = |start0: usize, len: usize| {
        if let Some(cand) = ConstructSpan0::from_half_open_usize(start0, start0.saturating_add(len))
            && best.is_none_or(|b| {
                cand.len() > b.len()
                    || (cand.len() == b.len() && cand.start_usize() < b.start_usize())
            })
        {
            best = Some(cand);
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

    best.map(ConstructSpan0::to_span1)
}

#[inline]
fn count_cysteines_u16(residues: &[Residue]) -> u16 {
    u16::try_from(residues.iter().filter(|&&r| r == Residue::C).count()).unwrap_or(u16::MAX)
}

/// Resolves the post-cleavage mature residue slice strictly when cleavage occurred and produced a
/// strict subslice of `expressed_residues`.
fn resolve_cleaved_mature_slice<'a>(
    expressed_residues: &'a [Residue],
    cleavage_profile: &CleavageMatureProfileDto,
) -> Option<&'a [Residue]> {
    let has_cleavage =
        cleavage_profile.cleavage_pos.is_some() || cleavage_profile.c_cleavage_pos.is_some();
    let mature_span = has_cleavage
        .then_some(cleavage_profile.mature_span)
        .flatten()?;
    let range = mature_span
        .to_span0()
        .clamp_to_len(expressed_residues.len());
    (range.end > range.start && (range.start > 0 || range.end < expressed_residues.len()))
        .then(|| &expressed_residues[range])
}

fn compute_chain_exact_mass_profile(
    expressed_residues: &[Residue],
    cleavage_profile: &CleavageMatureProfileDto,
) -> Option<pvault_core::biophysics::ConstructExactMassProfileDto> {
    let mature_residues = resolve_cleaved_mature_slice(expressed_residues, cleavage_profile);
    let active_slice = mature_residues.unwrap_or(expressed_residues);
    let map_outcome = Some(evaluate_n_degron_audit(active_slice).map_outcome);
    pvault_core::biophysics::compute_construct_exact_mass_profile(
        pvault_core::biophysics::ConstructExactMassInput {
            expressed_residues,
            mature_residues,
            has_n_cleavage: cleavage_profile.cleavage_pos.is_some(),
            map_outcome,
            nt_pyroglutamate_risk: cleavage_profile.nt_pyroglutamate_risk,
        },
    )
}

/// Single post-cleavage 1D biophysical summary SSOT for `ChainViabilityDto` (`INV-W8-10`).
#[derive(Copy, Clone, Debug)]
struct MatureBioSummary {
    gravy: Option<f32>,
    aliphatic_index: Option<f32>,
    cys_count: u16,
    max_hydro_19: Option<f32>,
}

impl MatureBioSummary {
    #[must_use]
    fn from_chain(
        expressed_residues: &[Residue],
        cleavage_profile: &CleavageMatureProfileDto,
        expressed_bio: &BiophysicsSummaryDto,
    ) -> Self {
        let active_slice = resolve_cleaved_mature_slice(expressed_residues, cleavage_profile);
        let target_slice = active_slice.unwrap_or(expressed_residues);
        let has_ambiguous_iupac = target_slice
            .iter()
            .any(|r| matches!(r, Residue::B | Residue::Z | Residue::J | Residue::X));
        if let Some(mature_slice) = active_slice {
            let comp = pvault_core::biophysics::AaComposition::from_residues(mature_slice);
            let max_hydro = pvault_core::biophysics::max_hydropathy_window_19(mature_slice);
            Self {
                gravy: (!has_ambiguous_iupac).then_some((comp.gravy() * 1000.0).round() / 1000.0),
                aliphatic_index: (!has_ambiguous_iupac)
                    .then_some((comp.aliphatic_index() * 100.0).round() / 100.0),
                cys_count: comp.cys_count(),
                max_hydro_19: (!has_ambiguous_iupac)
                    .then_some((max_hydro * 1000.0).round() / 1000.0),
            }
        } else {
            Self {
                gravy: (!has_ambiguous_iupac).then_some(expressed_bio.gravy),
                aliphatic_index: (!has_ambiguous_iupac).then_some(expressed_bio.aliphatic_index),
                cys_count: expressed_bio.cys_count,
                max_hydro_19: (!has_ambiguous_iupac).then_some(expressed_bio.max_hydro_19),
            }
        }
    }
}

fn resolve_chain_epistasis_wire_fields(
    parts: &mut ChainViabilityBuildParts<'_>,
    construct_fitness: Option<&pvault_core::epistasis::ConstructFitnessSummary>,
) -> (
    Option<pvault_core::epistasis::ColumnEpistasisReport>,
    Option<pvault_core::epistasis::EpistasisGatingMode>,
    Option<crate::dto::EpistasisContactSource>,
    Option<String>,
) {
    let epistasis = parts.epistasis.take();
    // INV-MCP-FID-2: emit `epistasis_gating_mode` strictly when `ColumnEpistasisReport` is present
    // or when `construct_fitness` uses `AnalyticalMsaFallback` (never mislabel un-gated PVVEP08
    // global Hopfield epistasis as `contact3d_gated`).
    let is_analytical_msa_fitness = construct_fitness.is_some_and(|f| {
        f.fitness_source == Some(pvault_core::epistasis::FitnessSource::AnalyticalMsaFallback)
    });
    let epistasis_gating_mode = if epistasis.is_some() || is_analytical_msa_fitness {
        parts.epistasis_gating_mode
    } else {
        None
    };
    let (epistasis_contact_source, epistasis_contact_template) = if epistasis_gating_mode
        == Some(pvault_core::epistasis::EpistasisGatingMode::Contact3dGated)
    {
        (
            parts.epistasis_contact_source,
            parts.epistasis_contact_template.take(),
        )
    } else {
        (None, None)
    };
    (
        epistasis,
        epistasis_gating_mode,
        epistasis_contact_source,
        epistasis_contact_template,
    )
}

fn resolve_chain_evidence_coverage(
    parts: &ChainViabilityBuildParts<'_>,
    domain_count: usize,
    surface_audit: Option<&crate::dto::ChainSurfaceAuditDto>,
) -> EvidenceCoverageDto {
    let structure_3d_constraint = if parts
        .stage3
        .structural_model
        .domain_completeness
        .is_severe_globular_truncation()
    {
        Structure3dCoverageConstraint::SevereTruncation
    } else if surface_audit.is_some_and(|s| s.projected_domains.len() >= 2) {
        Structure3dCoverageConstraint::MultidomainComposite
    } else {
        Structure3dCoverageConstraint::Unconstrained
    };
    EvidenceCoverageDto::from_input(ChainEvidenceCoverageInput {
        homolog_count: parts.homolog_count,
        neff: Some(parts.neff),
        domain_count,
        template_coverage_pct: surface_audit.and_then(|s| s.template_coverage_pct),
        template_target_coverage_pct: surface_audit.and_then(|s| s.template_target_coverage_pct),
        structure_3d_constraint,
    })
}

fn build_initial_chain_viability_dto(
    parts: &mut ChainViabilityBuildParts<'_>,
    liability_motif_strings: Vec<String>,
    nglyc_sequon_spans: Vec<ConstructSpan1>,
    raw_membrane_n_term_topology: MembraneNTermTopology,
) -> ChainViabilityDto {
    let input = parts.input;
    let chain = input.expressed_chain;
    let bio = parts.bio;
    let mature_bridge_span = parts.cleavage_profile.mature_span;
    let cargo_span_opt = parts
        .cleavage_profile
        .target_core_span
        .or(mature_bridge_span);
    parts
        .stage3
        .structural_model
        .reconcile_surface_template_coverage_for_spans(
            chain.residues.len(),
            cargo_span_opt,
            mature_bridge_span,
        );
    let exact_mass = compute_chain_exact_mass_profile(&chain.residues, &parts.cleavage_profile);
    let unmodeled_3d_spans = parts.stage3.structural_model.compute_unmodeled_3d_spans(
        chain.residues.len(),
        cargo_span_opt,
        mature_bridge_span,
    );
    let mature_bio = MatureBioSummary::from_chain(&chain.residues, &parts.cleavage_profile, bio);
    let wire_cleavage = std::mem::take(&mut parts.cleavage_profile);
    let domains = std::mem::take(&mut parts.domains);
    let surface_audit = parts.stage3.structural_model.surface_audit.take();
    let evidence_coverage =
        resolve_chain_evidence_coverage(parts, domains.len(), surface_audit.as_ref());
    let construct_fitness = parts.stage2.fitness_outcome.scored().cloned();
    let (epistasis, epistasis_gating_mode, epistasis_contact_source, epistasis_contact_template) =
        resolve_chain_epistasis_wire_fields(parts, construct_fitness.as_ref());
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
        cluster_neff: parts.cluster_neff,
        msa_neff: parts.msa_neff,
        msa_source: parts.msa_source,
        homolog_count: parts.homolog_count,
        has_signal_peptide: parts.biology.signal_peptide.is_sequence_intrinsic_present(),
        signal_peptide_cleavage_pos: parts
            .biology
            .signal_peptide
            .sequence_intrinsic_cleavage_pos(),
        tm_helices: bio.tm_helices,
        tm_orientation: (bio.tm_helices > 0).then(|| {
            pvault_core::biophysics::TmOrientation::from_n_term_topology(
                raw_membrane_n_term_topology,
            )
        }),
        coiled_coils: bio.coiled_coils,
        max_hydro_19: mature_bio.max_hydro_19,
        gravy: mature_bio.gravy,
        cys_count: mature_bio.cys_count,
        aliphatic_index: mature_bio.aliphatic_index,
        primary_template: None,
        evidence_coverage,
        liability_motifs: liability_motif_strings,
        compartment_hints: std::mem::take(&mut parts.annotations.compartment_hints),
        cofactors: std::mem::take(&mut parts.cofactors),
        cleavage_profile: Some(wire_cleavage),
        exact_mass,
        buffer_audit: Some(std::mem::take(&mut parts.buffer_audit)),
        domains,
        unmodeled_3d_spans,
        nglyc_sequon_spans,
        construct_fitness,
        surface_audit,
        epistasis_gating_mode,
        epistasis_contact_source,
        epistasis_contact_template,
        epistasis,
    }
}

fn compute_composite_high_id_exp_pdb_coverage(
    surf: Option<&crate::dto::ChainSurfaceAuditDto>,
    seq_len: usize,
    cargo_span_opt: Option<ConstructSpan1>,
) -> (u8, u8) {
    let Some(s) = surf else {
        return (0, 0);
    };
    if seq_len == 0 || s.projected_domains.len() < 2 {
        return (0, 0);
    }
    let (denom_s1, denom_e1) = cargo_span_opt
        .map_or((1u16, u16::try_from(seq_len).unwrap_or(u16::MAX)), |sp| {
            (sp.start_1based(), sp.end_1based())
        });
    let denom_len = usize::from(denom_e1.saturating_sub(denom_s1)).saturating_add(1);
    if denom_len == 0 {
        return (0, 0);
    }
    let mut intervals: Vec<(u16, u16)> = s
        .projected_domains
        .iter()
        .filter(|d| {
            d.template_source
                .is_some_and(pvault_core::types::StructureSource::is_experimental)
                && d.identity_pct >= 85
        })
        .filter_map(|d| {
            let lo = d.query_span.start_1based().max(denom_s1);
            let hi = d.query_span.end_1based().min(denom_e1);
            (lo <= hi).then_some((lo, hi))
        })
        .collect();
    let count = u8::try_from(intervals.len()).unwrap_or(u8::MAX);
    if count < 2 {
        return (count, 0);
    }
    intervals.sort_unstable();
    let mut covered_aa = 0usize;
    let mut cur_s = intervals[0].0;
    let mut cur_e = intervals[0].1;
    for &(s1, e1) in &intervals[1..] {
        if s1 <= cur_e.saturating_add(1) {
            cur_e = cur_e.max(e1);
        } else {
            covered_aa += usize::from(cur_e.saturating_sub(cur_s)) + 1;
            cur_s = s1;
            cur_e = e1;
        }
    }
    covered_aa += usize::from(cur_e.saturating_sub(cur_s)) + 1;
    let cov_pct = u8::try_from(
        covered_aa
            .min(denom_len)
            .saturating_mul(100)
            .saturating_add(denom_len / 2)
            / denom_len,
    )
    .unwrap_or(100)
    .min(100);
    (count, cov_pct)
}

fn resolve_truncated_pfam_label(
    parts: &ChainViabilityBuildParts<'_>,
) -> Option<crate::TruncatedPfamLabel> {
    if !parts
        .stage3
        .structural_model
        .domain_completeness
        .is_severe_globular_truncation()
    {
        return None;
    }
    let tr = parts.stage3.final_pdom.truncated_domain.as_ref()?;
    let label = tr
        .family_label
        .clone()
        .unwrap_or_else(|| "Pfam domain".to_owned());
    let denom = tr.family_p50_aa.max(tr.canon_len_aa);
    if denom > 0 && usize::from(tr.mapped_aa).saturating_mul(2) < usize::from(denom) {
        Some(crate::TruncatedPfamLabel::SevereBelowHalf(label))
    } else {
        Some(crate::TruncatedPfamLabel::SevereAboveHalf(label))
    }
}

fn collect_chain_template_caveats(
    domains: &[crate::structural_model::ProjectedDomain3d],
    partner_present: bool,
    ambiguous_cryoem_disulfide_cys_count: u16,
) -> Vec<crate::audit_ledger::TemplateCaveatKind> {
    let mut caveats = Vec::new();
    for dom in domains {
        dom.modality
            .push_template_caveats(partner_present, &mut caveats);
    }
    if domains.len() >= 2 {
        caveats.push(crate::audit_ledger::TemplateCaveatKind::Partial3dCoverage);
    }
    if ambiguous_cryoem_disulfide_cys_count > 0 {
        caveats.push(crate::audit_ledger::TemplateCaveatKind::CryoEmDisulfideTwilightAmbiguous);
    }
    caveats.sort_unstable();
    caveats.dedup();
    caveats
}

fn classify_severe_globular_truncation(
    parts: &ChainViabilityBuildParts<'_>,
    surf: Option<&crate::dto::ChainSurfaceAuditDto>,
) -> crate::SevereGlobularTruncationSummary {
    match parts.stage3.structural_model.domain_completeness {
        super::outcomes::DomainCompleteness::InteriorSseDeletion { .. } => {
            crate::SevereGlobularTruncationSummary::InteriorSseDeletion
        }
        super::outcomes::DomainCompleteness::TruncatedTemplateFallback { .. } => {
            crate::SevereGlobularTruncationSummary::LengthShortenedFullLengthTemplate
        }
        dc @ super::outcomes::DomainCompleteness::TruncatedPdom { family_p50_aa, .. }
            if dc.is_severe_globular_truncation() =>
        {
            let high_target_cov = surf
                .and_then(|s| s.template_target_coverage_pct)
                .is_some_and(|cov| cov >= 85);
            let short_primary_polymer = parts
                .stage3
                .structural_model
                .primary_template()
                .is_some_and(|p3d| {
                    let len = crate::surface_and_rescue::experimental_pdb_polymer_len(p3d.as_ref());
                    len > 0 && len < usize::from(family_p50_aa)
                });
            if high_target_cov || short_primary_polymer {
                crate::SevereGlobularTruncationSummary::LengthShortenedCleavedTemplate
            } else {
                crate::SevereGlobularTruncationSummary::LengthShortenedFullLengthTemplate
            }
        }
        _ => crate::SevereGlobularTruncationSummary::None,
    }
}

fn resolve_chain_cofactor_audit_state(
    parts: &ChainViabilityBuildParts<'_>,
) -> crate::diagnostics::multimer::ChainCofactorAuditState {
    let model = &parts.stage3.structural_model;
    let excised = &model.excised_active_sites;
    crate::diagnostics::multimer::ChainCofactorAuditState::from_evidence(
        crate::diagnostics::multimer::ChainCofactorEvidenceInput {
            has_annotations: parts
                .cofactors
                .iter()
                .any(|c| c.tier.is_biological_cofactor()),
            has_excised_active_sites: excised.iter().any(|e| e.kind.is_hard_excision_conflict()),
            has_ligand_contact_disruptions: excised
                .iter()
                .any(|e| e.kind.is_ligand_contact_disruption()),
            holo_overlap: model.evidence.holo_overlap,
            template_authority:
                crate::diagnostics::multimer::CofactorTemplateAuthority::from_authority_and_template(
                    model.evidence.exp_pdb_authority,
                    model.has_experimental_pdb_template(),
                ),
        },
    )
}

fn build_chain_novelty_reconcile_state(
    parts: &ChainViabilityBuildParts<'_>,
    surf: Option<&crate::dto::ChainSurfaceAuditDto>,
) -> crate::ChainNoveltyReconcileState {
    let downgrade_reason = if parts.input.spine.is_parent_anchored_3d {
        Some(crate::AlreadySolvedDowngradeReason::MutatedExplicitParent)
    } else if parts
        .cleavage_profile
        .canonical_leader
        .is_some_and(|l| l.is_incompatible_with_host(parts.input.query.host))
    {
        Some(crate::AlreadySolvedDowngradeReason::HostIncompatibleLeader)
    } else if parts
        .input
        .expressed_chain
        .residues
        .iter()
        .any(|r| matches!(r, Residue::B | Residue::Z | Residue::J | Residue::X))
    {
        Some(crate::AlreadySolvedDowngradeReason::AmbiguousResidues)
    } else {
        None
    };
    let withheld_optimistic_sp = (parts.input.spine.optimistic_novelty_sp_stripped
        && parts.cleavage_profile.n_cleavage_mechanism
            != pvault_core::biophysics::CleavageMechanism::EndogenousSignalPeptidase)
        .then(|| crate::WithheldOptimisticSpReconcile {
            primary_exp_surface_cov_pct: surf
                .filter(|s| {
                    s.template_source
                        .is_some_and(pvault_core::types::StructureSource::is_experimental)
                })
                .and_then(|s| s.template_coverage_pct),
        });
    crate::ChainNoveltyReconcileState {
        downgrade_reason,
        withheld_optimistic_sp,
    }
}

fn resolve_primary_template_p3d_chain_id(
    parts: &ChainViabilityBuildParts<'_>,
) -> Option<pvault_core::types::P3dChainId> {
    parts
        .stage3
        .structural_model
        .primary_template
        .as_ref()
        .and_then(|p3d| match p3d.resolved_3d.source {
            pvault_storage::p3d::EnsembleResolutionSource::LinkedStructureVault { chain_id } => {
                Some(chain_id)
            }
            pvault_storage::p3d::EnsembleResolutionSource::InlineStructure => None,
        })
}

fn build_chain_evaluated_summary(
    parts: &ChainViabilityBuildParts<'_>,
    mature_residues: Option<&[Residue]>,
) -> ChainEvaluatedSummary {
    let chain_id = u32::try_from(parts.input.idx + 1).unwrap_or(1);
    let surf = parts.stage3.structural_model.surface_audit.as_ref();
    let (primary_template_source, primary_template_accession) = surf.map_or((None, None), |s| {
        (s.template_source, s.template_accession.clone())
    });
    let primary_template_p3d_chain_id = resolve_primary_template_p3d_chain_id(parts);
    let seq_len = parts.input.expressed_chain.residues.len();
    let cargo_span_opt = parts
        .cleavage_profile
        .target_core_span
        .or(parts.cleavage_profile.mature_span);
    let (composite_pdb_domain_count, composite_pdb_coverage_pct) =
        compute_composite_high_id_exp_pdb_coverage(surf, seq_len, cargo_span_opt);
    let truncated_pfam_label = resolve_truncated_pfam_label(parts);
    let covalent_charge_input = mature_residues
        .and_then(pvault_core::biophysics::CovalentChainChargeInput::from_mature_residues);
    let has_verified_3d_disulfides = surf.is_some_and(|s| {
        s.disulfide_pairs_total_count > 0
            || !s.disulfide_pairs.is_empty()
            || s.interchain_disulfide_cysteines_count > 0
    });
    let pvtopo_sec_spii = parts
        .input
        .spine
        .pvtopo
        .as_ref()
        .is_some_and(super::pvtopo::PvTopoSpineCache::has_sec_spii);
    let membrane_zero_tm_policy = MembraneZeroTmPolicy::classify(
        parts.biology.taxonomic_kingdom,
        &parts.input.expressed_chain.residues,
        parts.biology.signal_peptide.is_active(),
        has_verified_3d_disulfides,
        parts.biology.compartment_flags,
        pvtopo_sec_spii,
    );
    let interchain_disulfide_cys_count =
        surf.map_or(0u16, |s| s.interchain_disulfide_cysteines_count);
    let template_caveats = collect_chain_template_caveats(
        &parts.stage3.structural_model.domains,
        parts.input.spine.has_shared_3d_co_complex,
        parts
            .stage3
            .structural_model
            .evidence
            .ambiguous_cryoem_disulfide_cys_count,
    );
    let has_excised_active_sites = parts
        .stage3
        .structural_model
        .excised_active_sites
        .iter()
        .any(|e| e.kind.is_hard_excision_conflict());
    let cofactor_audit_state = resolve_chain_cofactor_audit_state(parts);
    let severe_globular_truncation = classify_severe_globular_truncation(parts, surf);
    let novelty_reconcile = build_chain_novelty_reconcile_state(parts, surf);
    ChainEvaluatedSummary {
        chain_id,
        identical_to_chain_id: None,
        seq_len,
        has_homologous_cluster: parts.annotations.cluster_id.is_some(),
        biology: parts.biology,
        cleavage_mechanism: parts.cleavage_profile.n_cleavage_mechanism,
        primary_template_source,
        primary_template_accession,
        primary_template_p3d_chain_id,
        severe_globular_truncation,
        has_excised_active_site_or_disulfide: has_excised_active_sites
            || !parts
                .stage3
                .structural_model
                .excised_disulfide_partners
                .is_empty(),
        novelty_reconcile,
        truncated_pfam_label,
        composite_pdb_domain_count,
        composite_pdb_coverage_pct,
        compartment_hints: parts.annotations.compartment_hints.clone(),
        oxidizing_3d_disulfides: parts.disulfide_state.oxidizing_3d_disulfides,
        cofactors: parts.cofactors.clone(),
        buffer_audit: parts.buffer_audit,
        covalent_charge_input,
        membrane_zero_tm_policy,
        topology_predictor_source: if parts.input.spine.pvtopo.is_some() {
            pvault_core::biophysics::NtermEvidenceSource::Pvtopo04
        } else {
            pvault_core::biophysics::NtermEvidenceSource::SignalpHmm
        },
        mature_non_metal_non_lipobox_cys_count: 0,
        interchain_disulfide_cys_count,
        pending_unmodeled_odd_cys_secreted: None,
        template_caveats,
        cofactor_audit_state,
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
    let sp_end0 = parts
        .biology
        .signal_peptide
        .cleavage_pos()
        .map_or(0usize, |p| usize::from(p.get()));
    let has_unmodeled_cys = if model.domains.is_empty() {
        let has_ig_c1 = dto
            .domains
            .iter()
            .any(|dom| super::is_ig_c1_set_domain_label(&dom.label));
        has_ig_c1
            || parts.biology.ig_class.is_canonical_antibody_format()
            || !surf_is_exp
            || expressed_residues
                .iter()
                .enumerate()
                .skip(sp_end0)
                .any(|(q0, &r)| {
                    r == Residue::C
                        && ConstructPos1::try_from_usize(q0 + 1).is_some_and(|p| {
                            crate::linkers_orthologs::is_igg_core_hinge_cys(expressed_residues, p)
                        })
                })
    } else {
        expressed_residues
            .iter()
            .enumerate()
            .skip(sp_end0)
            .any(|(q0, &r)| {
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

fn compute_sp_cys_cleavage_prob_at(
    pos1: u16,
    signal_peptide: super::biology::ResolvedSignalPeptide,
    pvtopo_opt: Option<&super::pvtopo::PvTopoSpineCache>,
    pvtopo_posterior: Option<&pvault_core::biophysics::NTermSpVsTm1Posterior>,
    use_expressed_pvtopo: bool,
    sp_bundle: Option<&pvault_core::biophysics::SignalPeptidePosteriorBundle>,
) -> f32 {
    if let (Some(pvtopo), Some(post)) = (pvtopo_opt, pvtopo_posterior) {
        let sp_retracted_or_blocked = !signal_peptide.is_active()
            && (pvtopo.has_sec_spi()
                || post.p_sp >= pvault_core::biophysics::CHOW_LOW_COST_INFO_POSITIVE_MIN);
        if sp_retracted_or_blocked {
            0.0_f32
        } else {
            pvtopo.p_cleaved_before(pos1, use_expressed_pvtopo)
        }
    } else if let Some(bundle) = sp_bundle {
        super::fused_sp_cys_cleavage_posterior(
            pos1,
            signal_peptide,
            bundle.resolved,
            &bundle.hmm,
            &bundle.posterior,
        )
    } else {
        0.0_f32
    }
}

fn compute_sp_cleaved_cys_adjustment(
    parts: &ChainViabilityBuildParts<'_>,
    dto: &ChainViabilityDto,
    expressed_poly: ExpressedPolypeptide<'_>,
    surface_cys_eval: &SurfaceCysEval,
    post_sp_cys_count: u16,
    lipobox_cys_status: super::outcomes::LipoboxMatureCysStatus,
    raw_membrane_n_term_topology: MembraneNTermTopology,
) -> SpCleavedCysAdjustment {
    let intent = parts.input.query.intent;
    if intent != ConstructCompartmentIntent::Secreted {
        return SpCleavedCysAdjustment::None;
    }
    let would_emit_odd = match surface_cys_eval {
        SurfaceCysEval::Skipped => {
            post_sp_cys_count.saturating_sub(lipobox_cys_status.non_bonded_count_u16()) % 2 == 1
        }
        SurfaceCysEval::Audited { .. } => surface_cys_eval
            .evaluate_secreted_odd_cys_parity(intent, post_sp_cys_count)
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
    let pvtopo_opt = parts.input.spine.pvtopo.as_ref();
    let use_expressed_pvtopo = parts.input.expressed_chain.residues != parts.input.chain.residues;
    let lipobox_guard =
        super::pvtopo::lipobox_guard_mode_for_kingdom(parts.biology.taxonomic_kingdom);
    let sp_source = super::pvtopo::resolve_pvtopo_or_hmm_sp_posterior(
        pvtopo_opt,
        use_expressed_pvtopo,
        expressed_poly.as_slice(),
        pvault_core::biophysics::SignalPeptideOverride::Predicted,
        lipobox_guard,
    );
    let pvtopo_posterior = sp_source.pvtopo_posterior();
    let sp_bundle = sp_source.hmm_bundle();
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
        if residues.get(idx0).copied() != Some(Residue::C)
            || resolved_3d_mask.get(idx0).copied().unwrap_or(false)
            || (!tm_spans.is_empty()
                && raw_membrane_n_term_topology != MembraneNTermTopology::Indeterminate
                && !is_position_lumenal_extracellular(
                    pos1,
                    &tm_spans,
                    raw_membrane_n_term_topology,
                ))
        {
            continue;
        }
        let p_cleaved = compute_sp_cys_cleavage_prob_at(
            pos1,
            parts.biology.signal_peptide,
            pvtopo_opt,
            pvtopo_posterior,
            use_expressed_pvtopo,
            sp_bundle,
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
    let active_sp_posterior = pvtopo_posterior.or_else(|| sp_bundle.map(|b| &b.posterior));
    finalize_sp_cleaved_cys_adjustment(
        high_sp_cys,
        ambig_sp_cys,
        best_ambig,
        best_low_pos,
        active_sp_posterior,
    )
}

fn finalize_sp_cleaved_cys_adjustment(
    high_sp_cys: u16,
    ambig_sp_cys: u16,
    best_ambig: Option<(u16, f32)>,
    best_low_pos: Option<(u16, f32)>,
    active_sp_posterior: Option<&pvault_core::biophysics::NTermSpVsTm1Posterior>,
) -> SpCleavedCysAdjustment {
    if high_sp_cys % 2 == 1 {
        return SpCleavedCysAdjustment::ExcludeOddSpCleaved;
    }
    if high_sp_cys == 0 && ambig_sp_cys % 2 == 1 {
        let evidence = best_ambig
            .zip(active_sp_posterior)
            .map(|((pos1, p), post)| {
                pvault_core::biophysics::project_sp_cys_retained_diagnostic_evidence(post, p, pos1)
            });
        return SpCleavedCysAdjustment::SoftenedAmbiguousSpBand { evidence };
    }
    if let Some(((pos1, p_cleaved), post)) = best_ambig.or(best_low_pos).zip(active_sp_posterior) {
        return SpCleavedCysAdjustment::AttachEvidence(
            pvault_core::biophysics::project_sp_cys_retained_diagnostic_evidence(
                post, p_cleaved, pos1,
            ),
        );
    }
    SpCleavedCysAdjustment::None
}

/// Zero-allocation SSOT predicate identifying catalytic / PROSITE active-site motifs shared by
/// VEP active-site stamping, parent-frame mutational guards, and Source-B excised catalytic-motif
/// detection (`INV-W15B-ACTIVE-SITE-EXCISION-SSOT-1`).
#[inline]
#[must_use]
pub(crate) fn is_catalytic_or_prosite_active_site_motif(
    m: &pvault_query::prosite::MatchedCatalogMotifDto,
) -> bool {
    const NEEDLE: &[u8] = b"active site";
    match m.category {
        pvault_query::prosite::MotifCategory::Catalytic => true,
        pvault_query::prosite::MotifCategory::PrositeOfficial => m
            .name
            .as_bytes()
            .windows(NEEDLE.len())
            .any(|w| w.eq_ignore_ascii_case(NEEDLE)),
        _ => false,
    }
}

/// Stamps `Site1dFlags::ACTIVE_SITE` onto `site_track` for all catalytic / PROSITE active-site
/// motif spans in `matched_motifs` (shifted by `shift_u16` into expressed coordinates), while
/// excluding long-range structural disulfides swept up by wide consensus patterns (e.g. TEM-1
/// `PS00146` `C75-C121`, where `disulfide_partner_pos1` lies outside `exp_sp`;
/// `INV-W11-PRECURSOR-MW-AND-ACTIVE-SITE-9`). Preserves free catalytic Cys (Caspase `C34`),
/// catalytic Ser/Lys/Glu (TEM-1 `S68`/`K71`/`E164`), and intra-motif redox `CXXC` catalytic
/// disulfides (Thioredoxin `C32-C35`).
pub(crate) fn stamp_active_site_flags_on_site_track(
    matched_motifs: &[pvault_query::prosite::MatchedCatalogMotifDto],
    shift_u16: u16,
    site_track: &mut pvault_core::epistasis::PerResidue3dSiteTrack,
) -> Vec<(ConstructSpan1, String)> {
    let mut active_spans: Vec<(ConstructSpan1, String)> = Vec::new();
    for m in matched_motifs {
        if !is_catalytic_or_prosite_active_site_motif(m) {
            continue;
        }
        let label = if let Some(sec) = m.secondary_id.as_deref() {
            format!("{} {}", m.id, sec)
        } else {
            m.id.clone()
        };
        for &sp in &m.spans {
            let Some(exp_sp) = sp.checked_shift(shift_u16) else {
                continue;
            };
            let s0 = usize::from(exp_sp.start_1based().saturating_sub(1));
            let e0 = usize::from(exp_sp.end_1based()).min(site_track.entries.len());
            if let Some(entries) = site_track.entries.get_mut(s0..e0) {
                for entry in entries {
                    let is_structural_disulfide_outside_motif = entry
                        .flags
                        .contains(pvault_core::epistasis::Site1dFlags::DISULFIDE)
                        && entry.disulfide_partner_pos1.is_some_and(|partner| {
                            partner.get() < exp_sp.start_1based()
                                || partner.get() > exp_sp.end_1based()
                        });
                    if !is_structural_disulfide_outside_motif {
                        entry.flags = entry
                            .flags
                            .union(pvault_core::epistasis::Site1dFlags::ACTIVE_SITE);
                    }
                }
            }
            active_spans.push((exp_sp, label.clone()));
        }
    }
    active_spans
}

fn stamp_active_sites_on_site_track_for_parts(parts: &mut ChainViabilityBuildParts<'_>) {
    let shift0 = if parts.input.chain.residues.len() < parts.input.expressed_chain.residues.len() {
        super::frames::CargoToExpressedFrame::from_fusion(
            parts.input.builtin_fusion,
            parts.input.expressed_chain.residues.len(),
        )
        .cargo_offset0()
    } else {
        0
    };
    let shift_u16 = u16::try_from(shift0).unwrap_or(0);
    let _ = stamp_active_site_flags_on_site_track(
        &parts.input.spine.matched_motifs,
        shift_u16,
        &mut parts.stage3.structural_model.site_track,
    );
}

fn compute_lipobox_mature_cys_status(
    parts: &ChainViabilityBuildParts<'_>,
    dto: &ChainViabilityDto,
    expressed_residues: &[Residue],
    raw_mature_view: Option<MatureCargoView<'_>>,
) -> super::outcomes::LipoboxMatureCysStatus {
    use super::outcomes::LipoboxMatureCysStatus;
    let lipobox_guard =
        super::pvtopo::lipobox_guard_mode_for_kingdom(parts.biology.taxonomic_kingdom);
    let Some(lipo_cys) =
        pvault_core::biophysics::detect_prokaryotic_lipobox_cys_pos1_residues_with_guard(
            expressed_residues,
            lipobox_guard,
        )
        .and_then(ConstructPos1::try_from_usize)
    else {
        return LipoboxMatureCysStatus::AbsentOrAlreadyBonded;
    };
    let sp_end = parts
        .biology
        .signal_peptide
        .cleavage_pos()
        .map_or(0, ConstructPos1::get);
    let in_mature = raw_mature_view.is_none_or(|mv| {
        let sp = mv.expressed_span();
        lipo_cys.get() >= sp.start_1based() && lipo_cys.get() <= sp.end_1based()
    });
    if !in_mature || lipo_cys.get() <= sp_end {
        return LipoboxMatureCysStatus::AbsentOrAlreadyBonded;
    }
    let already_metal = dto
        .surface_audit
        .as_ref()
        .is_some_and(|s| s.metal_coordinated_residues.contains(&lipo_cys));
    let lipo_idx0 = usize::from(lipo_cys.get().saturating_sub(1));
    let already_interchain = parts
        .input
        .spine
        .interchain_disulfide_mask
        .as_bool_slice()
        .get(lipo_idx0)
        .copied()
        .unwrap_or(false);
    let already_disulfide = parts
        .stage3
        .structural_model
        .disulfide_bonded_cys_1based
        .contains(&lipo_cys)
        || dto.surface_audit.as_ref().is_some_and(|s| {
            s.disulfide_pairs
                .iter()
                .any(|p| p.res_i_1based == lipo_cys || p.res_j_1based == lipo_cys)
        });
    if already_metal || already_interchain || already_disulfide {
        return LipoboxMatureCysStatus::AbsentOrAlreadyBonded;
    }
    let Some(surf) = dto.surface_audit.as_ref() else {
        return LipoboxMatureCysStatus::UnmodeledIn3d;
    };
    let modeled_free = surf
        .exposed_free_cysteines
        .iter()
        .any(|c| c.residue_1based == lipo_cys)
        || parts
            .stage3
            .structural_model
            .is_construct_residue_audited_in_3d(lipo_idx0);
    if modeled_free {
        LipoboxMatureCysStatus::ModeledFreeIn3d
    } else {
        LipoboxMatureCysStatus::UnmodeledIn3d
    }
}

fn append_chain_secreted_furin_motifs(parts: &mut ChainViabilityBuildParts<'_>) {
    let chain = parts.input.expressed_chain;
    super::motifs::append_secreted_synthetic_linker_furin_motifs(
        &super::motifs::SecretedFurinScanCtx {
            expressed_residues: &chain.residues,
            intent: parts.input.query.intent,
            effective_host: parts.input.query.policy().effective_host,
            domains: &parts.domains,
            projected_domains_3d: &parts.stage3.structural_model.domains,
            stage2_aligned_query_cols: parts.stage2.anchor.aligned_query_cols(),
            detected_tags: &parts.cleavage_profile.detected_tags,
            target_core_span: parts.cleavage_profile.target_core_span,
            sp_cleavage_pos: parts.biology.signal_peptide.cleavage_pos(),
            has_canonical_leader: parts.cleavage_profile.canonical_leader.is_some(),
        },
        &mut parts.liability_motifs,
    );
}

fn resolve_pending_multimer_odd_cys_secreted(
    parts: &ChainViabilityBuildParts<'_>,
    chain_id: u32,
    raw_post_sp_cys_count: u16,
    surface_cys_eval: &SurfaceCysEval,
    unmodeled_secreted_cys_guard: UnmodeledSecretedCysGuard,
    sp_cys_adjustment: &SpCleavedCysAdjustment,
) -> Option<PendingMultimerOddCysSecreted> {
    if !parts.input.stoichiometry.is_multimer()
        || parts.input.query.intent != ConstructCompartmentIntent::Secreted
    {
        return None;
    }
    let (Some(1), observation) =
        crate::diagnostics::surface_and_evolution::build_unmodeled_odd_cys_secreted_observation(
            chain_id,
            parts.input.query.intent,
            raw_post_sp_cys_count,
            surface_cys_eval,
            unmodeled_secreted_cys_guard,
            sp_cys_adjustment,
        )?
    else {
        return None;
    };
    Some(PendingMultimerOddCysSecreted {
        unmodeled_cys_count: 1,
        observation,
    })
}

fn collect_tm_spans_from_topology(topology_spans: &[TopologySpanDto]) -> Vec<ConstructSpan1> {
    topology_spans
        .iter()
        .filter(|ts| ts.kind == TopologySpanKind::TransmembraneHelix)
        .map(|ts| ts.span)
        .collect()
}

pub(super) fn assemble_and_finalize_chain_viability(
    mut parts: ChainViabilityBuildParts<'_>,
    nglyc_sequon_spans: Vec<ConstructSpan1>,
    raw_membrane_n_term_topology: MembraneNTermTopology,
) -> (
    ChainViabilityDto,
    ChainEvaluatedSummary,
    DiagnosticSink,
    pvault_core::epistasis::PerResidue3dSiteTrack,
) {
    append_chain_secreted_furin_motifs(&mut parts);
    let chain = parts.input.expressed_chain;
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
    let mut summary =
        build_chain_evaluated_summary(&parts, raw_mature_view.map(MatureCargoView::residues));
    let dto = build_initial_chain_viability_dto(
        &mut parts,
        liability_motif_strings,
        nglyc_sequon_spans,
        raw_membrane_n_term_topology,
    );
    stamp_active_sites_on_site_track_for_parts(&mut parts);
    let raw_post_sp_cys_count = count_secreted_lumenal_cysteines(
        raw_mature_view,
        parts.biology.signal_peptide,
        &parts.topology_spans,
        parts.input.query.intent,
        raw_membrane_n_term_topology,
    );
    let lipobox_cys_status =
        compute_lipobox_mature_cys_status(&parts, &dto, expressed_poly.residues(), raw_mature_view);
    let unmodeled_secreted_cys_guard =
        compute_unmodeled_secreted_cys_guard(&parts, &dto, expressed_poly.residues());
    let surface_cys_eval = build_surface_cys_eval_for_parts(
        &parts,
        &dto,
        lipobox_cys_status,
        unmodeled_secreted_cys_guard,
    );
    let raw_sec = collect_special_residue_positions(expressed_poly.residues(), Residue::U, 0);
    let raw_pyl = collect_special_residue_positions(expressed_poly.residues(), Residue::O, 0);
    let sp_cys_adjustment = compute_sp_cleaved_cys_adjustment(
        &parts,
        &dto,
        expressed_poly,
        &surface_cys_eval,
        raw_post_sp_cys_count,
        lipobox_cys_status,
        raw_membrane_n_term_topology,
    );
    let metal_cys_count = dto
        .surface_audit
        .as_ref()
        .map_or(0u16, |s| s.metal_coordinated_cysteines_count);
    summary.mature_non_metal_non_lipobox_cys_count = raw_post_sp_cys_count
        .saturating_sub(metal_cys_count)
        .saturating_sub(lipobox_cys_status.non_bonded_count_u16());
    summary.pending_unmodeled_odd_cys_secreted = resolve_pending_multimer_odd_cys_secreted(
        &parts,
        dto.chain_id,
        raw_post_sp_cys_count,
        &surface_cys_eval,
        unmodeled_secreted_cys_guard,
        &sp_cys_adjustment,
    );
    let tm_spans = collect_tm_spans_from_topology(&parts.topology_spans);
    let sink = emit_slice_for_parts(
        &parts,
        &SliceEmissionSpec {
            chain: &dto,
            biology: parts.biology,
            mature_view: raw_mature_view,
            post_sp_cys_count: raw_post_sp_cys_count,
            lipobox_cys_status,
            sp_cys_adjustment: &sp_cys_adjustment,
            tm_spans: &tm_spans,
            liability_motifs: &parts.liability_motifs,
            selenocysteine_positions: &raw_sec,
            pyrrolysine_positions: &raw_pyl,
            bayesian_evidence: parts.bayesian_evidence,
            clade_outcome: parts.stage2.anchor.clade_outcome(),
            fitness_outcome: &parts.stage2.fitness_outcome,
            surface_cys_eval: &surface_cys_eval,
            severed_pfam_domain_label: summary
                .truncated_pfam_label
                .as_ref()
                .map(crate::TruncatedPfamLabel::display_label),
            membrane_zero_tm_policy: summary.membrane_zero_tm_policy,
        },
    );
    let site_track = std::mem::take(&mut parts.stage3.structural_model.site_track);
    (dto, summary, sink, site_track)
}

fn build_surface_cys_eval_for_parts(
    parts: &ChainViabilityBuildParts<'_>,
    dto: &ChainViabilityDto,
    lipobox_cys_status: super::outcomes::LipoboxMatureCysStatus,
    unmodeled_secreted_cys_guard: UnmodeledSecretedCysGuard,
) -> SurfaceCysEval {
    SurfaceCysEval::from_resolved_disulfide_state(
        dto.surface_audit.as_ref(),
        parts.disulfide_state,
        &SurfaceCysEvalContext {
            intent: parts.input.query.intent,
            interchain_disulfide_coverage: parts.interchain_disulfide_coverage,
            unmodeled_secreted_cys_guard,
            sidechain_guard: parts.stage3.structural_model.evidence.sidechain_guard,
            excised_disulfide_partners: &parts.stage3.structural_model.excised_disulfide_partners,
            lipobox_cys_status,
            redox_scope: &parts.redox_scope,
            ambiguous_cryoem_disulfide_cys_count: parts
                .stage3
                .structural_model
                .evidence
                .ambiguous_cryoem_disulfide_cys_count,
        },
    )
}

pub(super) fn evaluate_chain_mature_buffer_and_cleavage(
    construct_slice: PolypeptideSlice<'_>,
    intent: ConstructCompartmentIntent,
    cleavage_opts: CleavageEvalOptions,
    builtin_fusion: Option<BuiltInFusionTagHit>,
    structural_model: &ChainStructuralModel,
) -> (
    CleavageMatureProfileDto,
    IsoelectricBufferAuditDto,
    ResolvedDisulfideState,
) {
    let disulfide_state =
        ResolvedDisulfideState::from_surface(structural_model.surface_audit.as_ref());
    let Some(mut bounds) =
        resolve_cleavage_bounds_with_options(construct_slice, intent, cleavage_opts)
    else {
        let cp = CleavageMatureProfileDto {
            neo_n_terminus: '-',
            ..CleavageMatureProfileDto::default()
        };
        let buf = evaluate_isoelectric_buffer_audit(&[]);
        return (cp, buf, disulfide_state);
    };
    if let Some(hit) = builtin_fusion
        && hit.terminus == FusionTagTerminus::CTerm
    {
        apply_builtin_c_term_fusion_to_bounds(
            &mut bounds,
            construct_slice,
            intent,
            cleavage_opts,
            hit,
        );
    }
    // Single-pass strictly reduced Tier-1 physics (`INV-W15A-REDUCED-TIER1-PHYSICS-1`):
    // `cleavage_profile`, `exact_mass`, and `buffer_audit` reflect reduced sequence physics only.
    let cleavage_profile = materialize_cleavage_profile_from_bounds(construct_slice, bounds);
    let mature_slice = MatureCargoView::from_cleavage_profile(
        ExpressedPolypeptide::new(construct_slice),
        &cleavage_profile,
    )
    .map_or(&[][..], MatureCargoView::residues);
    let buffer_audit = evaluate_isoelectric_buffer_audit(mature_slice);
    (cleavage_profile, buffer_audit, disulfide_state)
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
    lipobox_cys_status: super::outcomes::LipoboxMatureCysStatus,
    sp_cys_adjustment: &'a SpCleavedCysAdjustment,
    tm_spans: &'a [ConstructSpan1],
    liability_motifs: &'a [StructuredLiabilityMotif],
    selenocysteine_positions: &'a [ConstructPos1],
    pyrrolysine_positions: &'a [ConstructPos1],
    bayesian_evidence: super::ChainBayesianEvidence,
    clade_outcome: &'a super::outcomes::CladeEvalOutcome,
    fitness_outcome: &'a super::outcomes::FitnessEvalOutcome,
    surface_cys_eval: &'a SurfaceCysEval,
    severed_pfam_domain_label: Option<&'a str>,
    membrane_zero_tm_policy: MembraneZeroTmPolicy,
}

/// Pure single-pass diagnostic emitter (`INV-W4-1`, `INV-AUDIT-WRITEONLY-SINK-1`).
fn resolve_pvtopo_leader_evidence(
    parts: &ChainViabilityBuildParts<'_>,
) -> crate::diagnostics::PvTopoLeaderEvidence {
    use crate::diagnostics::PvTopoLeaderEvidence;
    use pvault_core::biophysics::pvtopo::TopoSortingKind;

    let Some(pvtopo) = parts.input.spine.pvtopo.as_ref() else {
        return PvTopoLeaderEvidence::Unavailable;
    };
    match pvtopo.sorting_signal {
        Some(signal) if matches!(signal.kind, TopoSortingKind::Mtp | TopoSortingKind::Ctp) => {
            if parts.organelle_transit_verdict.accepted_span().is_some() {
                PvTopoLeaderEvidence::EvaluatedNonSecSpiLeader {
                    signal,
                    posterior: pvtopo.sorting_signal_posterior,
                }
            } else {
                PvTopoLeaderEvidence::EvaluatedNoNonSecSpiLeader
            }
        }
        Some(signal) if signal.kind != TopoSortingKind::SecSpi => {
            PvTopoLeaderEvidence::EvaluatedNonSecSpiLeader {
                signal,
                posterior: pvtopo.sorting_signal_posterior,
            }
        }
        _ => PvTopoLeaderEvidence::EvaluatedNoNonSecSpiLeader,
    }
}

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
    let primary_3d_atom_len_usize = parts
        .stage3
        .structural_model
        .primary_template()
        .map_or(0usize, |p3d| p3d.atoms0.len());
    let effective_vep_len_usize = primary_3d_atom_len_usize.max(spec.chain.seq_len);
    let effective_vep_len = u16::try_from(effective_vep_len_usize).unwrap_or(u16::MAX);
    // Plan Section 4: 3D-independent `AuditSkippedCode` gating on every `FullProtein` chain
    // (including 1D/MSA-only vaults and exact-WT constructs).
    let is_full_protein = parts.input.chain_kind == super::EvaluatedChainKind::FullProtein;
    let vep_skip = if !is_full_protein {
        VepAuditSkipState::ActiveOrNotApplicable
    } else if parts.input.vep_status.is_disabled_by_flag() {
        VepAuditSkipState::DisabledByFlag
    } else if parts.input.vep_status.is_loaded()
        && (spec.chain.seq_len > pvault_core::biophysics::pvvep::MAX_VEP_SEQ_LEN
            || (has_resolved_3d_template
                && primary_3d_atom_len_usize > pvault_core::biophysics::pvvep::MAX_VEP_SEQ_LEN))
    {
        VepAuditSkipState::ExceedsResidueLimit
    } else {
        VepAuditSkipState::ActiveOrNotApplicable
    };
    let topo_skip = if is_full_protein && parts.input.topo_status.is_disabled_by_flag() {
        TopoAuditSkipState::DisabledByFlag
    } else {
        TopoAuditSkipState::ActiveOrNotApplicable
    };
    let pvtopo_leader_evidence = resolve_pvtopo_leader_evidence(parts);
    let vep_model_label = match &parts.input.vep_status {
        pvault_query::service::VepRuntimeStatus::Loaded(desc) => Some(desc.format.as_str()),
        pvault_query::service::VepRuntimeStatus::DisabledByFlag { .. }
        | pvault_query::service::VepRuntimeStatus::Missing { .. } => None,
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
        lipobox_cys_status: spec.lipobox_cys_status,
        tm_spans: spec.tm_spans,
        liability_motifs: spec.liability_motifs,
        selenocysteine_positions: spec.selenocysteine_positions,
        pyrrolysine_positions: spec.pyrrolysine_positions,
        coord_map: parts.input.coord_map,
        parent_domain_slice_span: parts
            .input
            .explicit_parent
            .and_then(|p| p.domain_slice_span),
        bayesian_evidence: spec.bayesian_evidence,
        clade_outcome: spec.clade_outcome,
        fitness_outcome: spec.fitness_outcome,
        surface_cys_eval: spec.surface_cys_eval,
        excised_active_sites: &parts.stage3.structural_model.excised_active_sites,
        domain_completeness: parts.stage3.structural_model.domain_completeness,
        severed_pfam_domain_label: spec.severed_pfam_domain_label,
        membrane_zero_tm_policy: spec.membrane_zero_tm_policy,
        has_resolved_3d_template,
        vep_skip,
        topo_skip,
        pvtopo_leader_evidence,
        effective_vep_len,
        vep_model_label,
        nmr_afdb_idp_summary: parts.stage3.structural_model.evidence.nmr_afdb_idp_summary,
    })
}
