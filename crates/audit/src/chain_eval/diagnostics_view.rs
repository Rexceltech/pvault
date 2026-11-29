//! Chain Buffer Audits, 3D Surface/Rescue Finalization, and Cropped-Core Diagnostic Views.

use super::biology::ChainBiologyClass;
use super::frames::{ExpressedPolypeptide, MatureCargoView};
use super::motifs::{
    ClassifiedNglycSite, StructuredLiabilityMotif, is_position_lumenal_extracellular,
};
use super::outcomes::{
    CladeEvalOutcome, DomainCompleteness, LinkerEvalOutcome, RescueReportMeta, RescueTrackOutcome,
    SurfaceCysEval, UnmodeledSecretedCysGuard, materialize_construct_rescue_dto,
};
use super::{
    ChainAuditExecutionMode, ChainEvolutionaryAnd3dExtras, ChainViabilityBuildParts,
    ComplexStoichiometryKind, PrecomputedChainSpine,
};
use crate::diagnostics::{
    ChainDiagnosticsInput, ChainSupplementalDiagInputs, ChainTwoSliceDiagnostics,
    OneDDiagnosticsContext, OrthologComplexContext, build_single_chain_diagnostics_with_extras,
    is_cytosolic_n_degron_skipped, resolve_active_idr_window,
};
use crate::dto::{
    ChainSurfaceAuditDto, ChainViabilityDto, ConstructAuditQuery, ConstructDiagnosticItemDto,
};
use crate::rescue::{
    ProssRescueAbstention, RescueEval3dContext, SerpRescueAbstention, StandaloneRescueInput,
    evaluate_standalone_3d_rescue_without_cluster_with_abstention,
};
use crate::surface_and_rescue::Chain3dSurfaceAndContacts;
use crate::variants::{
    VariantProtectedCys, VariantSynthesisContext, synthesize_variant_panel_with_protected_cys,
};
use pvault_3d::dssp::{DsspAssignment, compute_dssp_secondary_structure_with_gaps};
use pvault_3d::nerf::{BackboneResidueAtoms, PEPTIDE_BREAK_C_N_DIST_SQ_MAX};
use pvault_3d::state3di::{CA_BLOCK_LEN, CaBlockAabb};
use pvault_3d::{PerResidue3dQuality, compute_experimental_bfactor_z_scores};
use pvault_core::biophysics::{
    AaComposition, BiophysicsSummaryDto, BuiltInFusionTagHit, CleavageEvalOptions,
    CleavageMatureProfileDto, ConstructCompartmentIntent, ConstructDiagnosticSeverity,
    ConstructPreFlightStatus, DetectedTerminalTagDto, DsspTerminalCutEvidence, DsspTerminusCut,
    ExtremeCTagPolicy, FusionTagTerminus, IsoelectricBufferAuditDto, MIN_MATURE_CORE_LEN,
    MembraneNTermTopology, ProteinSolEvalOutcome, SignalPeptideProvenance, SolubleCoreCropDto,
    TagTerminus, TerminalBoundaryCapAuditDto, TopologySpanDto, TopologySpanKind,
    evaluate_cleavage_and_mature_profile_with_options,
    evaluate_isoelectric_buffer_audit_with_masked_cys, evaluate_n_degron_audit,
    evaluate_protein_sol_with_seg_gate,
    evaluate_target_core_boundary_caps_with_reference_and_sp_clamp, find_longest_poly_gln_tract,
};
use pvault_core::epistasis::HoistedClusterEpistasisTable;
use pvault_core::types::{
    CentroidCol0, Construct, ConstructPos1, ConstructSpan1, FrameMaskRef, PolymerGapRun,
    PolypeptideSlice, Residue, SecondaryStructure, canonicalize_polymer_gap_runs,
    has_gap_run_at_slice, polymer_sep_slice,
};
use pvault_query::reader::CladeConservationProfile;
use pvault_query::service::discovery::PrecomputedCluster3d;
use pvault_storage::backend::VaultStorage;
use std::borrow::Cow;

#[inline]
fn round_2dp(v: f32) -> f32 {
    (v * 100.0).round() / 100.0
}

#[inline]
fn compute_molar_extinction_280(comp: &AaComposition, intent: ConstructCompartmentIntent) -> u32 {
    if intent == ConstructCompartmentIntent::Cytosolic {
        comp.extinction_coeff_280_reduced()
    } else {
        comp.extinction_coeff_280_oxidized()
    }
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
        cp.protease_site = None;
        cp.n_cleavage_mechanism = pvault_core::biophysics::CleavageMechanism::None;
        return (0, 0);
    };
    let prefix_cp = evaluate_cleavage_and_mature_profile_with_options(
        prefix_poly,
        intent,
        CleavageEvalOptions {
            sp_override: cleavage_opts.sp_override,
            non_titratable_cys_masked: 0,
            c_tag_policy: ExtremeCTagPolicy::SuppressExactWildType,
            large_n_fusion_tag: None,
            predicted_sp_clamp: cleavage_opts.predicted_sp_clamp,
        },
    );
    cp.cleavage_pos = prefix_cp.cleavage_pos;
    cp.n_cleavage_mechanism = prefix_cp.n_cleavage_mechanism;
    cp.protease_site = prefix_cp.cleavage_pos.and_then(|_| {
        prefix_cp
            .protease_site
            .as_deref()
            .map(|s| s.split_once(" + C-term ").map_or(s, |(n, _)| n).to_owned())
    });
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

/// Applies a verified C-terminal built-in solubility/purification fusion tag (`FusionTagTerminus::CTerm`)
/// onto `cp` **strictly before** `evaluate_isoelectric_buffer_audit_with_masked_cys` and
/// `evaluate_target_core_boundary_caps_with_reference_and_sp` execute (`INV-W2A-THREE-PHASE-BIFURCATION-2`,
/// `INV-PI-BINARY-CYS-MASK-1`).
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
    cp.protease_site = if cp.cleavage_pos.is_some() {
        let n_prefix = cp
            .protease_site
            .as_deref()
            .map(|s| s.split_once(" + C-term ").map_or(s, |(n, _)| n));
        match n_prefix {
            Some(n) if !n.is_empty() => Some(format!("{n} + C-term {}", hit.protease_label)),
            _ => Some(format!("C-term {}", hit.protease_label)),
        }
    } else {
        Some(format!("C-term {}", hit.protease_label))
    };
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
    let (mature_titratable, _) =
        mature_comp.without_titratable_cys(cleavage_opts.non_titratable_cys_masked);
    cp.mature_len = mature_slice.len() as u16;
    cp.mature_mw_da = round_2dp(mature_comp.molecular_weight_da());
    cp.mature_pi = round_2dp(mature_titratable.isoelectric_point());
    cp.mature_charge_ph74 = round_2dp(mature_titratable.net_charge_at_ph_f64(7.40) as f32);
    cp.mature_a280_molar = compute_molar_extinction_280(&mature_comp, intent);
    cp.neo_n_terminus = mature_slice.first().map_or('-', |r| r.to_char());
    cp.nt_pyroglutamate_risk = (cp.cleavage_pos.is_some()
        && matches!(cp.neo_n_terminus, 'Q' | 'E'))
        || (cp.cleavage_pos.is_none()
            && slice_poly.termini().has_intact_n_term()
            && cp.neo_n_terminus == 'Q');
    cp.mature_n_degron = Some(evaluate_n_degron_audit(mature_slice));
}

struct ChainEvoFinalizeMeta<'a> {
    execution_mode: ChainAuditExecutionMode,
    cleavage_opts: CleavageEvalOptions,
    builtin_fusion: Option<BuiltInFusionTagHit>,
    structural_model: &'a crate::structural_model::ChainStructuralModel,
    cofactor_pocket_mask: &'a [bool],
    stoichiometry: ComplexStoichiometryKind,
    has_shared_3d_co_complex: bool,
    ortholog_ctx: OrthologComplexContext,
    crop_abstention_reason: Option<&'a str>,
    centroid_residues: Option<&'a [Residue]>,
    clade_profile: Option<&'a CladeConservationProfile>,
    aligned_query_cols: Option<&'a [Option<CentroidCol0>]>,
    clade_outcome: &'a CladeEvalOutcome,
    fitness_outcome: &'a super::outcomes::FitnessEvalOutcome,
    pross_outcome: &'a RescueTrackOutcome<pvault_3d::ProssRescueMutationDto, ProssRescueAbstention>,
    serp_outcome: &'a RescueTrackOutcome<pvault_3d::SerpPatchDto, SerpRescueAbstention>,
    domain_completeness: DomainCompleteness,
    linker_eval: &'a LinkerEvalOutcome,
    raw_non_titratable_cys_masked: u16,
    cropped_non_titratable_cys_masked: u16,
    raw_tail_exposed_free_cysteines: &'a [pvault_3d::ExposedFreeCysDto],
    raw_tail_buried_free_cysteines_count: u16,
    putative_lowres_conserved_disulfides:
        &'a [crate::surface_and_rescue::PutativeConservedDisulfidePair],
    liability_motifs: &'a [StructuredLiabilityMotif],
    biology: ChainBiologyClass,
    copy_stoichiometry: super::ChainCopyStoichiometry,
    bayesian_evidence: super::ChainBayesianEvidence,
    organelle_outcome: super::OrganelleTargetingOutcome,
}

/// Evaluates the Hebditch et al. (2017) `Protein-Sol` cytosolic *E. coli* solubility score
/// (`0.0..=1.0`, rounded to 3 decimal places) strictly under `Cytosolic × EColi`
/// (`policy.runs_ecoli_protein_sol()`) with canonical-length (`>= 20 aa`) and Wootton–Federhen
/// (1993) SEG Shannon entropy (`H >= 0.50 bits`) applicability gating (`INV-6`,
/// `INV-W4B-SEG-GATE-5`, `INV-HOST-SCI-1`).
///
/// Returns `(protein_sol_score, protein_sol_eval_outcome_opt)`.
#[inline]
fn evaluate_cytosolic_protein_sol_for_mature_slice(
    mature: Option<MatureCargoView<'_>>,
    policy: crate::dto::AuditPolicyContext,
) -> (Option<f32>, Option<ProteinSolEvalOutcome>) {
    if !policy.runs_ecoli_protein_sol() {
        return (None, None);
    }
    let Some(view) = mature else {
        return (None, None);
    };
    let outcome = evaluate_protein_sol_with_seg_gate(view.residues());
    let score = match outcome {
        ProteinSolEvalOutcome::Scored(score) => Some(score),
        ProteinSolEvalOutcome::SkippedTooShort { .. }
        | ProteinSolEvalOutcome::SkippedLowComplexity { .. } => None,
    };
    (score, Some(outcome))
}

fn build_one_d_diagnostics_context(
    mature_view: Option<MatureCargoView<'_>>,
    signal_peptide: super::biology::ResolvedSignalPeptide,
    intent: ConstructCompartmentIntent,
    protein_sol_outcome: Option<ProteinSolEvalOutcome>,
) -> OneDDiagnosticsContext {
    let mature_post_sp_gravy = if intent == ConstructCompartmentIntent::Secreted {
        mature_view.and_then(|view| {
            let post_sp = view.post_sp_residues(signal_peptide);
            (!post_sp.is_empty()).then(|| {
                BiophysicsSummaryDto::from_polypeptide(PolypeptideSlice::cropped(post_sp)).gravy
            })
        })
    } else {
        None
    };
    let poly_gln_amyloid_span = mature_view.and_then(|view| {
        let local_span = find_longest_poly_gln_tract(view.residues())?;
        let offset = view.expressed_span().start_1based().saturating_sub(1);
        local_span.checked_shift(offset)
    });
    let shannon_entropy_bits = mature_view.and_then(|view| {
        if view.residues().is_empty() {
            return None;
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "Shannon entropy over 26 residues is in [0.0, log2(26) ~= 4.70], exact in f32 within 1e-6"
        )]
        let h = super::frames::shannon_sequence_entropy_bits(view.residues()) as f32;
        Some(h)
    });
    let aromatic_homopolymer_span = mature_view.and_then(|view| {
        let local_span = find_extreme_aromatic_homopolymer_tract(view.residues())?;
        let offset = view.expressed_span().start_1based().saturating_sub(1);
        local_span.checked_shift(offset)
    });
    OneDDiagnosticsContext {
        mature_post_sp_gravy,
        protein_sol_outcome,
        poly_gln_amyloid_span,
        complex_buffer_directive: None,
        shannon_entropy_bits,
        aromatic_homopolymer_span,
    }
}

/// Minimum contiguous identical aromatic (`W`/`F`/`Y`) homopolymer run length triggering the
/// aromatic insolubility guard (`>= 12 aa`; immune to negative Kyte–Doolittle GRAVY on Trp/Tyr).
const EXTREME_IDENTICAL_AROMATIC_RUN_MIN: usize = 12;
/// Minimum contiguous mixed `[FWY]`-only aromatic tract length triggering the aromatic insolubility
/// guard (`>= 15 aa`).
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

/// Minimum aligned residue pairs (`30`) and `>= 40%` 1D identity required before trusting a
/// 3D template for Kabsch-Sander DSSP terminal boundary cut detection (`INV-W3B-DSSP-TERMINAL-CUT-1`).
const MIN_DSSP_CUT_ALIGNED_PAIRS: usize = 30;
/// Post-snap DOMAK $N_{AB}(\text{ref\_snap})$ tertiary $C_\alpha$ contact count cap (`10`),
/// squared distance cutoff (`8.0^2 = 64.0 Å²`), and gap-aware polymer separation (`>= 6`)
/// (`INV-W3B-DSSP-NO-HALF-FOLD-SNAP-2`).
const SEVERED_FOLD_TERTIARY_CONTACT_CAP: usize = 10;
const SEVERED_FOLD_CA_CUTOFF_SQ_A2: f32 = 8.0 * 8.0;
const SEVERED_FOLD_MIN_POLYMER_SEP: usize = 6;
const MAX_DSSP_INWARD_STUB_SNAP_AA: usize = 4;

#[inline]
fn is_finite_xyz(p: [f32; 3]) -> bool {
    p[0].is_finite() && p[1].is_finite() && p[2].is_finite()
}

#[inline]
fn xyz_dist_sq(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    dx * dx + dy * dy + dz * dz
}

#[inline]
const fn same_structured_dssp_element(
    a: SecondaryStructure,
    b: SecondaryStructure,
) -> Option<SecondaryStructure> {
    match (a, b) {
        (SecondaryStructure::Helix, SecondaryStructure::Helix) => Some(SecondaryStructure::Helix),
        (SecondaryStructure::Sheet, SecondaryStructure::Sheet) => Some(SecondaryStructure::Sheet),
        _ => None,
    }
}

#[inline]
fn has_backbone_peptide_continuity(
    atoms: &[BackboneResidueAtoms],
    canon_gaps: &[PolymerGapRun],
    right_idx: usize,
) -> bool {
    if right_idx == 0 || right_idx >= atoms.len() || has_gap_run_at_slice(canon_gaps, right_idx) {
        return false;
    }
    let prev = &atoms[right_idx - 1];
    let curr = &atoms[right_idx];
    is_finite_xyz(prev.c)
        && is_finite_xyz(curr.n)
        && xyz_dist_sq(prev.c, curr.n) <= PEPTIDE_BREAK_C_N_DIST_SQ_MAX
}

fn resolve_target_core_bounds_0based(
    seq_len: usize,
    cleavage: &CleavageMatureProfileDto,
) -> (usize, usize) {
    let clamped_len = seq_len.min(usize::from(u16::MAX));
    let has_tags = !cleavage.detected_tags.is_empty() || cleavage.protease_site.is_some();
    if !has_tags {
        return (0, clamped_len);
    }
    let full_end = u16::try_from(clamped_len).unwrap_or(u16::MAX);
    let (cs1, ce1) = cleavage
        .target_core_span
        .map_or((1, full_end), |s| (s.start_1based(), s.end_1based()));
    let s0 = usize::from(cs1.saturating_sub(1)).min(clamped_len);
    let e0 = usize::from(ce1).min(clamped_len).max(s0);
    (s0, e0)
}

fn has_post_snap_tertiary_packing(
    atoms: &[BackboneResidueAtoms],
    canon_gaps: &[PolymerGapRun],
    excised_range: core::ops::Range<usize>,
    core_range: core::ops::Range<usize>,
) -> bool {
    let exc_lo = excised_range.start.min(atoms.len());
    let exc_hi = excised_range.end.min(atoms.len());
    let core_lo = core_range.start.min(atoms.len());
    let core_hi = core_range.end.min(atoms.len());
    if exc_lo >= exc_hi || core_lo >= core_hi {
        return false;
    }
    let core_blocks = CaBlockAabb::from_points_with(&atoms[core_lo..core_hi], |a| a.ca);
    let mut contacts = 0usize;
    for (i, atom_i) in atoms.iter().enumerate().take(exc_hi).skip(exc_lo) {
        if !is_finite_xyz(atom_i.ca) {
            continue;
        }
        for (b_idx, block) in core_blocks.iter().enumerate() {
            if block.min_dist_sq_to_point(atom_i.ca) >= SEVERED_FOLD_CA_CUTOFF_SQ_A2 {
                continue;
            }
            let j_lo = core_lo + b_idx * CA_BLOCK_LEN;
            let j_hi = (j_lo + CA_BLOCK_LEN).min(core_hi);
            for (j, atom_j) in atoms.iter().enumerate().take(j_hi).skip(j_lo) {
                if !is_finite_xyz(atom_j.ca) {
                    continue;
                }
                if polymer_sep_slice(canon_gaps, i, j) >= SEVERED_FOLD_MIN_POLYMER_SEP
                    && xyz_dist_sq(atom_i.ca, atom_j.ca) < SEVERED_FOLD_CA_CUTOFF_SQ_A2
                {
                    contacts += 1;
                    if contacts >= SEVERED_FOLD_TERTIARY_CONTACT_CAP {
                        return true;
                    }
                }
            }
        }
    }
    false
}

/// Closed 1-byte classification of a candidate 3D DSSP terminal boundary cut relative to
/// chimeric `PV3DREF1` segments and verified intact biological termini (`INV-P1-3-TERMINUS-RELATION`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum TemplateTerminusRelation {
    /// Template continues within the same canonical protein past the query terminus (genuine
    /// intra-domain truncation candidate).
    IntraDomainTruncation = 1,
    /// Adjacent template atom (or terminus atom itself) exits the query-aligned `PV3DREF1`
    /// `ref_accession` into a heterologous fusion partner or unannotated linker/chaperone overhang.
    HeterologousFusionSegment = 2,
    /// Query terminus aligns flush (`<= 2` residues remaining, `>= 80%` terminal 8-aa anchor
    /// identity) to a verified intact native terminus (`afdb_disorder_3d` or `PVSOA21` intact vault
    /// reference), confirming the template overhang is an engineered/chaperone extension.
    FullLengthWildTypeTerminus = 3,
}

const _: () = assert!(core::mem::size_of::<TemplateTerminusRelation>() == 1);
const _: () = assert!(core::mem::size_of::<Option<TemplateTerminusRelation>>() == 1);

/// Classifies a chimeric `PV3DREF1` template boundary (`INV-P1-3-TERMINUS-RELATION`).
/// Returns `None` on linear templates (`ref_segments.is_empty()`).
fn classify_chimeric_terminus_relation(
    ref_segments: &[pvault_core::types::RawRefSeqSegment],
    term_atom: usize,
    adj_atom: usize,
) -> Option<TemplateTerminusRelation> {
    if ref_segments.is_empty() {
        return None;
    }
    let find_seg = |atom_idx: usize| {
        ref_segments.iter().find(|seg| {
            atom_idx >= usize::from(seg.chain_atom_start)
                && atom_idx < usize::from(seg.chain_atom_end)
        })
    };
    let Some(term_seg) = find_seg(term_atom) else {
        return Some(TemplateTerminusRelation::HeterologousFusionSegment);
    };
    let Some(adj_seg) = find_seg(adj_atom) else {
        return Some(TemplateTerminusRelation::HeterologousFusionSegment);
    };
    if adj_seg.ref_accession == term_seg.ref_accession {
        Some(TemplateTerminusRelation::IntraDomainTruncation)
    } else {
        Some(TemplateTerminusRelation::HeterologousFusionSegment)
    }
}

/// Checks whether a query core's N- or C-terminus aligns flush (`0..=2` residues from the native
/// terminus, `>= 80%` identity over the terminal 8-residue anchor window) against a verified
/// intact full-length native reference sequence (`INV-P1-3-TERMINUS-RELATION`).
fn query_terminus_matches_intact_native_ref(
    query_core: &[Residue],
    ref_seq: &[Residue],
    is_c_term: bool,
) -> bool {
    const ANCHOR_WIN: usize = 8;
    const MAX_TERMINAL_SLACK: usize = 2;
    if query_core.len() < ANCHOR_WIN || ref_seq.len() < ANCHOR_WIN {
        return false;
    }
    let q_win = if is_c_term {
        &query_core[query_core.len() - ANCHOR_WIN..]
    } else {
        &query_core[..ANCHOR_WIN]
    };
    for slack in 0..=MAX_TERMINAL_SLACK {
        if ref_seq.len() < ANCHOR_WIN + slack {
            break;
        }
        let r_win = if is_c_term {
            let end = ref_seq.len() - slack;
            &ref_seq[end - ANCHOR_WIN..end]
        } else {
            &ref_seq[slack..slack + ANCHOR_WIN]
        };
        let exact = q_win
            .iter()
            .zip(r_win.iter())
            .filter(|&(a, b)| a == b)
            .count();
        if exact.saturating_mul(5) >= ANCHOR_WIN.saturating_mul(4) {
            return true;
        }
    }
    false
}

/// Hoisted per-chain 3D Kabsch-Sander DSSP terminal boundary cut context shared across raw and
/// `CroppedCore` slices (`INV-W3B-DSSP-TERMINAL-CUT-1`, `INV-W3B-DSSP-NO-HALF-FOLD-SNAP-2`,
/// `INV-P1-3-TERMINUS-RELATION`).
pub(crate) struct DsspChainBoundaryCtx<'a> {
    p3d: &'a PrecomputedCluster3d,
    proj: &'a crate::projection::AtomConstructProjection,
    afdb_ref: Option<&'a PrecomputedCluster3d>,
    vault_ref: Option<(&'a [Residue], pvault_core::types::SequenceTermini)>,
    cargo_offset0: usize,
    cargo_len: usize,
    is_exact_member: bool,
    raw_core_s0: usize,
    raw_core_e0: usize,
    canon_gaps: Cow<'a, [PolymerGapRun]>,
    quality: PerResidue3dQuality<'a>,
    exp_z: Option<Vec<f32>>,
    dssp_cache: Option<DsspAssignment>,
}

struct DsspSliceBoundarySpec<'a> {
    raw_slice: PolypeptideSlice<'a>,
    slice_offset0: usize,
    slice_len: usize,
    slice_cleavage: &'a CleavageMatureProfileDto,
}

#[derive(Copy, Clone)]
enum SingleTerminusSnapCandidate {
    NTerminus {
        core_n_cargo0: usize,
        core_c_cargo0: usize,
        ref_n0: usize,
        local_eval_s1: u16,
        core_len: usize,
    },
    CTerminus {
        core_n_cargo0: usize,
        core_c_cargo0: usize,
        ref_c0: usize,
        local_eval_e1: u16,
        core_len: usize,
    },
}

impl<'a> DsspChainBoundaryCtx<'a> {
    fn try_build(
        input: &'a super::SingleChainAuditInput<'a>,
        raw_core_bounds: (usize, usize),
        vault_ref: Option<(&'a [Residue], pvault_core::types::SequenceTermini)>,
    ) -> Option<Self> {
        let p3d = input.spine.pre_resolved_3d.as_deref()?;
        let proj = input.spine.core.projection.as_ref()?;
        let atoms0 = &p3d.atoms0;
        let active_res = p3d.active_3d_residues();
        if atoms0.len() < MIN_MATURE_CORE_LEN || active_res.len() != atoms0.len() {
            return None;
        }
        let cargo_residues = &input.chain.residues;
        let cov = proj.projected_identity_and_coverage(active_res, cargo_residues, 0);
        if cov.aligned_pairs < MIN_DSSP_CUT_ALIGNED_PAIRS
            || cov.exact_matches.saturating_mul(5) < cov.aligned_pairs.saturating_mul(2)
        {
            return None;
        }
        let cargo_offset0 = input.builtin_fusion.map_or(0, |h| {
            usize::from(h.cargo_span_1based.start_1based().saturating_sub(1))
        });
        let canon_gaps =
            canonicalize_polymer_gap_runs(&p3d.resolved_3d.ensemble.state0.gap_runs, atoms0.len());
        let quality = p3d.quality_track();
        let exp_z = match quality {
            PerResidue3dQuality::ExperimentalHalfBFactor(qs) => {
                Some(compute_experimental_bfactor_z_scores(qs, atoms0.len()))
            }
            PerResidue3dQuality::Unannotated | PerResidue3dQuality::PredictedPlddt(_) => None,
        };
        let afdb_ref = input
            .spine
            .core
            .afdb_disorder_track
            .as_ref()
            .map(|t| t.p3d.as_ref());
        Some(Self {
            p3d,
            proj,
            afdb_ref,
            vault_ref,
            cargo_offset0,
            cargo_len: cargo_residues.len(),
            is_exact_member: input.exact_member_anchor.is_some(),
            raw_core_s0: raw_core_bounds.0,
            raw_core_e0: raw_core_bounds.1,
            canon_gaps,
            quality,
            exp_z,
            dssp_cache: None,
        })
    }

    fn classify_terminus_relation(
        &self,
        is_c_term: bool,
        bio_uncropped: bool,
        query_core: &[Residue],
        term_atom: usize,
        adj_atom: usize,
    ) -> TemplateTerminusRelation {
        if let Some(TemplateTerminusRelation::HeterologousFusionSegment) =
            classify_chimeric_terminus_relation(
                &self.p3d.resolved_3d.ref_segments,
                term_atom,
                adj_atom,
            )
        {
            return TemplateTerminusRelation::HeterologousFusionSegment;
        }
        if bio_uncropped {
            if let Some(afdb) = self.afdb_ref {
                let intact_flag = if is_c_term {
                    afdb.resolved_3d.termini.has_intact_c_term()
                } else {
                    afdb.resolved_3d.termini.has_intact_n_term()
                };
                let span_intact = match (afdb.resolved_3d.span, afdb.resolved_3d.full_chain_len) {
                    (Some(sp), Some(full_len)) if full_len > 0 => {
                        if is_c_term {
                            sp.start().get().saturating_add(sp.len_u16()) == full_len
                        } else {
                            sp.start().get() == 0
                        }
                    }
                    _ => false,
                };
                if intact_flag
                    && span_intact
                    && query_terminus_matches_intact_native_ref(
                        query_core,
                        afdb.active_3d_residues(),
                        is_c_term,
                    )
                {
                    return TemplateTerminusRelation::FullLengthWildTypeTerminus;
                }
            }
            if let Some((ref_seq, termini)) = self.vault_ref {
                let intact_flag = if is_c_term {
                    termini.has_intact_c_term()
                } else {
                    termini.has_intact_n_term()
                };
                if intact_flag
                    && query_terminus_matches_intact_native_ref(query_core, ref_seq, is_c_term)
                {
                    return TemplateTerminusRelation::FullLengthWildTypeTerminus;
                }
            }
        }
        TemplateTerminusRelation::IntraDomainTruncation
    }

    fn candidate_n_cut_atom(&self, core_n_cargo0: usize) -> Option<usize> {
        let ref_n0 = self.proj.construct_to_atom_usize(core_n_cargo0)?;
        if ref_n0 == 0 || ref_n0 >= self.p3d.atoms0.len() {
            return None;
        }
        let next_mapped = self
            .proj
            .construct_to_atom_usize(core_n_cargo0.checked_add(1)?)?;
        if next_mapped != ref_n0 + 1 {
            return None;
        }
        if !has_backbone_peptide_continuity(&self.p3d.atoms0, self.canon_gaps.as_ref(), ref_n0) {
            return None;
        }
        let ez = self.exp_z.as_deref();
        (self.quality.is_globular_structured_at(ez, ref_n0 - 1)
            && self.quality.is_globular_structured_at(ez, ref_n0))
        .then_some(ref_n0)
    }

    fn candidate_c_cut_atom(&self, core_c_cargo0: usize) -> Option<usize> {
        let ref_c0 = self.proj.construct_to_atom_usize(core_c_cargo0)?;
        if ref_c0 + 1 >= self.p3d.atoms0.len() {
            return None;
        }
        let prev_mapped = self
            .proj
            .construct_to_atom_usize(core_c_cargo0.checked_sub(1)?)?;
        if prev_mapped + 1 != ref_c0 {
            return None;
        }
        if !has_backbone_peptide_continuity(&self.p3d.atoms0, self.canon_gaps.as_ref(), ref_c0 + 1)
        {
            return None;
        }
        let ez = self.exp_z.as_deref();
        (self.quality.is_globular_structured_at(ez, ref_c0)
            && self.quality.is_globular_structured_at(ez, ref_c0 + 1))
        .then_some(ref_c0)
    }

    fn mapped_core_atom_extrema(
        &self,
        core_n_cargo0: usize,
        core_c_cargo0: usize,
    ) -> Option<(usize, usize)> {
        let mut min_a = usize::MAX;
        let mut max_a = 0usize;
        let mut found = false;
        for q_idx in core_n_cargo0..=core_c_cargo0 {
            if let Some(a_idx) = self.proj.construct_to_atom_usize(q_idx)
                && a_idx < self.p3d.atoms0.len()
            {
                min_a = min_a.min(a_idx);
                max_a = max_a.max(a_idx);
                found = true;
            }
        }
        found.then_some((min_a, max_a))
    }

    fn find_single_terminus_inward_snap(
        &self,
        dssp: &DsspAssignment,
        cand: SingleTerminusSnapCandidate,
    ) -> Option<u16> {
        let atoms = &self.p3d.atoms0;
        let gaps = self.canon_gaps.as_ref();
        match cand {
            SingleTerminusSnapCandidate::NTerminus {
                core_n_cargo0,
                core_c_cargo0,
                ref_n0,
                local_eval_s1,
                core_len,
            } => {
                let (_, max_mapped) =
                    self.mapped_core_atom_extrema(core_n_cargo0, core_c_cargo0)?;
                for delta in 1..=MAX_DSSP_INWARD_STUB_SNAP_AA {
                    if core_len.saturating_sub(delta) < MIN_MATURE_CORE_LEN {
                        break;
                    }
                    let q_next = core_n_cargo0.checked_add(delta)?;
                    let a_next = ref_n0.checked_add(delta)?;
                    if self.proj.construct_to_atom_usize(q_next) != Some(a_next)
                        || !has_backbone_peptide_continuity(atoms, gaps, a_next)
                    {
                        break;
                    }
                    if matches!(
                        dssp.states.get(a_next),
                        Some(SecondaryStructure::Turn | SecondaryStructure::Loop)
                    ) {
                        if a_next > max_mapped {
                            return None;
                        }
                        let packed = has_post_snap_tertiary_packing(
                            atoms,
                            gaps,
                            0..a_next,
                            a_next..(max_mapped + 1),
                        );
                        return (!packed).then(|| {
                            local_eval_s1.saturating_add(u16::try_from(delta).unwrap_or(0))
                        });
                    }
                }
                None
            }
            SingleTerminusSnapCandidate::CTerminus {
                core_n_cargo0,
                core_c_cargo0,
                ref_c0,
                local_eval_e1,
                core_len,
            } => {
                let (min_mapped, _) =
                    self.mapped_core_atom_extrema(core_n_cargo0, core_c_cargo0)?;
                for delta in 1..=MAX_DSSP_INWARD_STUB_SNAP_AA {
                    if core_len.saturating_sub(delta) < MIN_MATURE_CORE_LEN {
                        break;
                    }
                    let q_prev = core_c_cargo0.checked_sub(delta)?;
                    let a_prev = ref_c0.checked_sub(delta)?;
                    if self.proj.construct_to_atom_usize(q_prev) != Some(a_prev)
                        || !has_backbone_peptide_continuity(atoms, gaps, a_prev + 1)
                    {
                        break;
                    }
                    if matches!(
                        dssp.states.get(a_prev),
                        Some(SecondaryStructure::Turn | SecondaryStructure::Loop)
                    ) {
                        if a_prev < min_mapped {
                            return None;
                        }
                        let packed = has_post_snap_tertiary_packing(
                            atoms,
                            gaps,
                            (a_prev + 1)..atoms.len(),
                            min_mapped..(a_prev + 1),
                        );
                        return (!packed).then(|| {
                            local_eval_e1.saturating_sub(u16::try_from(delta).unwrap_or(0))
                        });
                    }
                }
                None
            }
        }
    }

    fn resolve_slice_single_terminus_snaps(
        &self,
        dssp: &DsspAssignment,
        n_elem: Option<(usize, SecondaryStructure)>,
        c_elem: Option<(usize, SecondaryStructure)>,
        cargo_bounds: (Option<usize>, Option<usize>),
        local_bounds: (u16, u16, usize),
    ) -> (Option<u16>, Option<u16>) {
        let (local_eval_s1, local_eval_e1, core_len) = local_bounds;
        match (n_elem, c_elem, cargo_bounds.0, cargo_bounds.1) {
            (Some((ref_n0, _)), None, Some(cn0), Some(cc0)) if cn0 <= cc0 => (
                self.find_single_terminus_inward_snap(
                    dssp,
                    SingleTerminusSnapCandidate::NTerminus {
                        core_n_cargo0: cn0,
                        core_c_cargo0: cc0,
                        ref_n0,
                        local_eval_s1,
                        core_len,
                    },
                ),
                None,
            ),
            (None, Some((ref_c0, _)), Some(cn0), Some(cc0)) if cn0 <= cc0 => (
                None,
                self.find_single_terminus_inward_snap(
                    dssp,
                    SingleTerminusSnapCandidate::CTerminus {
                        core_n_cargo0: cn0,
                        core_c_cargo0: cc0,
                        ref_c0,
                        local_eval_e1,
                        core_len,
                    },
                ),
            ),
            _ => (None, None),
        }
    }

    fn resolve_slice_cut_candidates(
        &self,
        spec: &DsspSliceBoundarySpec<'_>,
        eval_core_bounds: (usize, usize),
    ) -> (Option<usize>, Option<usize>, Option<usize>, Option<usize>) {
        let (eval_core_s0, eval_core_e0) = eval_core_bounds;
        let bio_n_uncropped =
            spec.raw_slice.termini().has_intact_n_term() && eval_core_s0 <= self.raw_core_s0;
        let bio_c_uncropped =
            spec.raw_slice.termini().has_intact_c_term() && eval_core_e0 >= self.raw_core_e0;
        let is_native_met1_initiator =
            bio_n_uncropped && spec.raw_slice.residues().get(eval_core_s0) == Some(&Residue::M);
        let local_core_s0 = eval_core_s0.saturating_sub(spec.slice_offset0);
        let is_native_sp_junction = bio_n_uncropped
            && pvault_core::biophysics::is_native_secreted_sp_junction(
                spec.slice_cleavage,
                local_core_s0,
            );
        let n_exempt = is_native_met1_initiator
            || is_native_sp_junction
            || (self.is_exact_member && bio_n_uncropped);
        let c_exempt = self.is_exact_member && bio_c_uncropped;

        let core_n_cargo0 = eval_core_s0
            .checked_sub(self.cargo_offset0)
            .filter(|&i| i < self.cargo_len);
        let core_c_cargo0 = eval_core_e0
            .checked_sub(1)
            .and_then(|e| e.checked_sub(self.cargo_offset0))
            .filter(|&i| i < self.cargo_len);
        let eval_core_slice = spec
            .raw_slice
            .residues()
            .get(eval_core_s0..eval_core_e0)
            .unwrap_or(&[]);
        let n_cand = (!n_exempt)
            .then(|| core_n_cargo0.and_then(|n0| self.candidate_n_cut_atom(n0)))
            .flatten()
            .filter(|&ref_n0| {
                self.classify_terminus_relation(
                    false,
                    bio_n_uncropped,
                    eval_core_slice,
                    ref_n0,
                    ref_n0 - 1,
                ) == TemplateTerminusRelation::IntraDomainTruncation
            });
        let c_cand = (!c_exempt)
            .then(|| core_c_cargo0.and_then(|c0| self.candidate_c_cut_atom(c0)))
            .flatten()
            .filter(|&ref_c0| {
                self.classify_terminus_relation(
                    true,
                    bio_c_uncropped,
                    eval_core_slice,
                    ref_c0,
                    ref_c0 + 1,
                ) == TemplateTerminusRelation::IntraDomainTruncation
            });
        (core_n_cargo0, core_c_cargo0, n_cand, c_cand)
    }

    fn evaluate_slice_cuts(&mut self, spec: &DsspSliceBoundarySpec<'_>) -> DsspTerminalCutEvidence {
        let (local_core_s0, local_core_e0) =
            resolve_target_core_bounds_0based(spec.slice_len, spec.slice_cleavage);
        let core_len = local_core_e0.saturating_sub(local_core_s0);
        if core_len < MIN_MATURE_CORE_LEN {
            return DsspTerminalCutEvidence::default();
        }
        let eval_core_s0 = spec.slice_offset0.saturating_add(local_core_s0);
        let eval_core_e0 = spec.slice_offset0.saturating_add(local_core_e0);
        let (core_n_cargo0, core_c_cargo0, n_cand, c_cand) =
            self.resolve_slice_cut_candidates(spec, (eval_core_s0, eval_core_e0));
        if n_cand.is_none() && c_cand.is_none() {
            return DsspTerminalCutEvidence::default();
        }

        if self.dssp_cache.is_none() {
            let active_res = self.p3d.active_3d_residues();
            self.dssp_cache = Some(compute_dssp_secondary_structure_with_gaps(
                &self.p3d.atoms0,
                Some(active_res),
                self.canon_gaps.as_ref(),
            ));
        }
        let Some(dssp) = self.dssp_cache.as_ref() else {
            return DsspTerminalCutEvidence::default();
        };
        let n_elem = n_cand.and_then(|ref_n0| {
            let prev = dssp.states.get(ref_n0 - 1).copied()?;
            let curr = dssp.states.get(ref_n0).copied()?;
            same_structured_dssp_element(prev, curr).map(|el| (ref_n0, el))
        });
        let c_elem = c_cand.and_then(|ref_c0| {
            let curr = dssp.states.get(ref_c0).copied()?;
            let next = dssp.states.get(ref_c0 + 1).copied()?;
            same_structured_dssp_element(curr, next).map(|el| (ref_c0, el))
        });
        if n_elem.is_none() && c_elem.is_none() {
            return DsspTerminalCutEvidence::default();
        }

        let local_eval_s1 = u16::try_from(local_core_s0.saturating_add(1)).unwrap_or(u16::MAX);
        let local_eval_e1 = u16::try_from(local_core_e0).unwrap_or(u16::MAX);
        let (n_snap, c_snap) = self.resolve_slice_single_terminus_snaps(
            dssp,
            n_elem,
            c_elem,
            (core_n_cargo0, core_c_cargo0),
            (local_eval_s1, local_eval_e1, core_len),
        );
        DsspTerminalCutEvidence {
            n_cut: n_elem.map(|(_, element)| DsspTerminusCut {
                element,
                construct_pos_1based: local_eval_s1,
                inward_loop_snap_1based: n_snap,
            }),
            c_cut: c_elem.map(|(_, element)| DsspTerminusCut {
                element,
                construct_pos_1based: local_eval_e1,
                inward_loop_snap_1based: c_snap,
            }),
            eval_start_1based: local_eval_s1,
            eval_end_1based: local_eval_e1,
            full_seq_len: u16::try_from(spec.slice_len).unwrap_or(u16::MAX),
        }
    }
}

fn build_dssp_ctx_and_upgrade_raw_boundary_caps<'a>(
    input: &'a super::SingleChainAuditInput<'a>,
    raw_slice: PolypeptideSlice<'_>,
    cleavage_profile: &CleavageMatureProfileDto,
    vault_ref: Option<(&'a [Residue], pvault_core::types::SequenceTermini)>,
    boundary_cap_audit: &mut TerminalBoundaryCapAuditDto,
) -> Option<DsspChainBoundaryCtx<'a>> {
    let raw_core_bounds = resolve_target_core_bounds_0based(raw_slice.len(), cleavage_profile);
    let mut ctx = DsspChainBoundaryCtx::try_build(input, raw_core_bounds, vault_ref)?;
    let evidence = ctx.evaluate_slice_cuts(&DsspSliceBoundarySpec {
        raw_slice,
        slice_offset0: 0,
        slice_len: raw_slice.len(),
        slice_cleavage: cleavage_profile,
    });
    boundary_cap_audit.apply_dssp_3d_terminal_cuts(evidence);
    Some(ctx)
}

fn build_initial_chain_viability_dto(
    parts: &mut ChainViabilityBuildParts<'_>,
    boundary_cap_audit: TerminalBoundaryCapAuditDto,
    protein_sol_score: Option<f32>,
    liability_motif_strings: Vec<String>,
    nglyc_sites: &[ClassifiedNglycSite],
) -> ChainViabilityDto {
    let input = parts.input;
    let chain = input.expressed_chain;
    let bio = &parts.bio;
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
        signal_peptide_provenance: parts.biology.signal_peptide.provenance(),
        signal_peptide_cleavage_pos: parts.biology.signal_peptide.cleavage_pos(),
        tm_helices: bio.tm_helices,
        coiled_coils: bio.coiled_coils,
        longest_idr: bio.longest_idr,
        max_hydro_19: Some(bio.max_hydro_19),
        gravy: Some(bio.gravy),
        cys_count: bio.cys_count,
        aliphatic_index: Some(bio.aliphatic_index),
        net_charge_ph74: Some(parts.cleavage_profile.expressed_charge_ph74),
        protein_sol_score,
        primary_template: None,
        status: ConstructPreFlightStatus::Pass,
        liability_motifs: liability_motif_strings,
        compartment_hints: std::mem::take(&mut parts.annotations.compartment_hints),
        cofactors: std::mem::take(&mut parts.cofactors),
        backup_orthologs: std::mem::take(&mut parts.backup_orthologs),
        cleavage_profile: Some(std::mem::take(&mut parts.cleavage_profile)),
        buffer_audit: Some(std::mem::take(&mut parts.buffer_audit)),
        cropped_buffer_audit: parts.cropped_buffer_audit.take(),
        boundary_cap_audit: Some(boundary_cap_audit),
        soluble_core_crop: Some(parts.soluble_core_crop.clone()),
        domains: std::mem::take(&mut parts.domains),
        template_mutations: std::mem::take(&mut parts.template_mutations),
        putative_nglyc_positions: nglyc_sites.iter().map(|s| s.span.start()).collect(),
        inter_domain_linkers: match &parts.linker_eval {
            LinkerEvalOutcome::Audited(linkers) => linkers.clone(),
            _ => Vec::new(),
        },
        recommended_variants: Vec::new(),
        violations: parts.evo_3d.clade_outcome.violations().to_vec(),
        construct_fitness: parts.evo_3d.resolved_fitness_outcome().scored().cloned(),
        surface_audit: parts.evo_3d.structural_model.surface_audit.take(),
        construct_rescue: materialize_construct_rescue_dto(
            &parts.evo_3d.pross_outcome,
            &parts.evo_3d.serp_outcome,
            parts.evo_3d.rescue_meta.as_ref(),
        ),
        epistasis_gating_mode: parts.epistasis_gating_mode,
        epistasis: parts.epistasis.take(),
    }
}

pub(super) fn assemble_and_finalize_chain_viability(
    mut parts: ChainViabilityBuildParts<'_>,
    nglyc_sites: &[ClassifiedNglycSite],
    raw_membrane_n_term_topology: MembraneNTermTopology,
) -> (ChainViabilityDto, ChainTwoSliceDiagnostics) {
    let input = parts.input;
    let chain = input.expressed_chain;
    let liability_motif_strings = parts
        .liability_motifs
        .iter()
        .map(|m| m.display.clone())
        .collect();
    let expressed_poly = ExpressedPolypeptide::from_parsed_chain(chain);
    let raw_slice = expressed_poly.as_slice();
    let mut boundary_cap_audit = std::mem::take(&mut parts.boundary_cap_audit);
    let mut dssp_boundary_ctx = build_dssp_ctx_and_upgrade_raw_boundary_caps(
        input,
        raw_slice,
        &parts.cleavage_profile,
        parts.intact_vault_ref,
        &mut boundary_cap_audit,
    );
    let mature_view =
        MatureCargoView::from_cleavage_profile(expressed_poly, &parts.cleavage_profile);
    let (protein_sol_score, raw_protein_sol_outcome) =
        evaluate_cytosolic_protein_sol_for_mature_slice(mature_view, input.query.policy());
    let mut dto = build_initial_chain_viability_dto(
        &mut parts,
        boundary_cap_audit,
        protein_sol_score,
        liability_motif_strings,
        nglyc_sites,
    );
    let evo_3d = &parts.evo_3d;
    let model = &evo_3d.structural_model;
    let model_pocket_slice = model.cofactor_pocket_mask.as_bool_slice();
    let cofactor_pocket_mask = if model_pocket_slice.is_empty() {
        parts.cofactor_pocket_mask.as_ref()
    } else {
        model_pocket_slice
    };
    let finalize_meta = ChainEvoFinalizeMeta {
        execution_mode: input.execution_mode,
        cleavage_opts: parts.cleavage_opts,
        builtin_fusion: input.builtin_fusion,
        cofactor_pocket_mask,
        stoichiometry: input.stoichiometry,
        has_shared_3d_co_complex: input.spine.has_shared_3d_co_complex,
        ortholog_ctx: parts.ortholog_ctx,
        crop_abstention_reason: parts.crop_abstention_reason.as_deref(),
        centroid_residues: parts.centroid_residues,
        clade_profile: evo_3d.clade_profile.as_ref(),
        aligned_query_cols: evo_3d.aligned_query_cols.as_deref(),
        clade_outcome: &evo_3d.clade_outcome,
        fitness_outcome: &evo_3d.fitness_outcome,
        pross_outcome: &evo_3d.pross_outcome,
        serp_outcome: &evo_3d.serp_outcome,
        domain_completeness: model.domain_completeness,
        linker_eval: &parts.linker_eval,
        raw_non_titratable_cys_masked: model.raw_non_titratable_cys_masked,
        cropped_non_titratable_cys_masked: model.cropped_non_titratable_cys_masked,
        raw_tail_exposed_free_cysteines: &model.raw_tail_exposed_free_cysteines,
        raw_tail_buried_free_cysteines_count: model.raw_tail_buried_free_cysteines_count,
        putative_lowres_conserved_disulfides: &model.putative_lowres_conserved_disulfides,
        structural_model: model,
        liability_motifs: &parts.liability_motifs,
        biology: parts.biology,
        copy_stoichiometry: super::ChainCopyStoichiometry::from_is_multi_copy(
            input.is_multi_copy_expressed_class,
        ),
        bayesian_evidence: parts.bayesian_evidence,
        organelle_outcome: parts.organelle_outcome,
    };
    let diags = attach_variants_and_finalize_diagnostics(
        &mut dto,
        expressed_poly,
        query_with_protein_sol(input.query, raw_protein_sol_outcome),
        &finalize_meta,
        dssp_boundary_ctx.as_mut(),
        (
            nglyc_sites,
            parts.quaternary_interface_mask.as_ref(),
            raw_membrane_n_term_topology,
        ),
    );
    (dto, diags)
}

#[derive(Copy, Clone)]
struct FinalizeQueryCtx<'a> {
    query: &'a ConstructAuditQuery<'a>,
    raw_protein_sol_outcome: Option<ProteinSolEvalOutcome>,
}

#[inline]
const fn query_with_protein_sol<'a>(
    query: &'a ConstructAuditQuery<'a>,
    raw_protein_sol_outcome: Option<ProteinSolEvalOutcome>,
) -> FinalizeQueryCtx<'a> {
    FinalizeQueryCtx {
        query,
        raw_protein_sol_outcome,
    }
}

#[cfg(test)]
pub(crate) fn evaluate_mature_buffer_and_boundary_caps_with_crop(
    construct_slice: PolypeptideSlice<'_>,
    intent: ConstructCompartmentIntent,
    non_titratable_cys_masked: u16,
    soluble_core_crop: &SolubleCoreCropDto,
    reference_residues: Option<&[Residue]>,
) -> (
    CleavageMatureProfileDto,
    IsoelectricBufferAuditDto,
    TerminalBoundaryCapAuditDto,
) {
    evaluate_mature_buffer_and_boundary_caps_with_crop_and_options(
        construct_slice,
        intent,
        CleavageEvalOptions {
            sp_override: pvault_core::biophysics::SignalPeptideOverride::Predicted,
            non_titratable_cys_masked,
            ..CleavageEvalOptions::default()
        },
        soluble_core_crop,
        reference_residues,
    )
}

#[cfg(test)]
pub(crate) fn evaluate_mature_buffer_and_boundary_caps_with_crop_and_options(
    construct_slice: PolypeptideSlice<'_>,
    intent: ConstructCompartmentIntent,
    cleavage_opts: CleavageEvalOptions,
    _soluble_core_crop: &SolubleCoreCropDto,
    reference_residues: Option<&[Residue]>,
) -> (
    CleavageMatureProfileDto,
    IsoelectricBufferAuditDto,
    TerminalBoundaryCapAuditDto,
) {
    evaluate_mature_buffer_and_boundary_caps_with_fusion(
        construct_slice,
        intent,
        cleavage_opts,
        None,
        reference_residues,
    )
}

fn evaluate_mature_buffer_and_boundary_caps_with_fusion(
    construct_slice: PolypeptideSlice<'_>,
    intent: ConstructCompartmentIntent,
    cleavage_opts: CleavageEvalOptions,
    builtin_fusion: Option<BuiltInFusionTagHit>,
    reference_residues: Option<&[Residue]>,
) -> (
    CleavageMatureProfileDto,
    IsoelectricBufferAuditDto,
    TerminalBoundaryCapAuditDto,
) {
    let (cleavage_profile, buffer_audit) = evaluate_slice_post_cleavage_buffer_audit_with_fusion(
        construct_slice,
        intent,
        cleavage_opts,
        builtin_fusion,
    );
    let boundary_cap_audit = evaluate_target_core_boundary_caps_with_reference_and_sp_clamp(
        construct_slice,
        &cleavage_profile,
        reference_residues,
        cleavage_opts.sp_override,
        cleavage_opts.predicted_sp_clamp,
    );
    (cleavage_profile, buffer_audit, boundary_cap_audit)
}

fn evaluate_slice_post_cleavage_buffer_audit_with_fusion(
    slice_poly: pvault_core::types::PolypeptideSlice<'_>,
    intent: ConstructCompartmentIntent,
    cleavage_opts: CleavageEvalOptions,
    builtin_fusion: Option<BuiltInFusionTagHit>,
) -> (CleavageMatureProfileDto, IsoelectricBufferAuditDto) {
    let slice_residues = slice_poly.residues();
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
    .map_or_else(
        || {
            if cleavage_profile.mature_span.is_none() || cleavage_profile.mature_len == 0 {
                &[][..]
            } else {
                slice_residues
            }
        },
        MatureCargoView::residues,
    );
    let buffer_audit = evaluate_isoelectric_buffer_audit_with_masked_cys(
        mature_slice,
        cleavage_opts.non_titratable_cys_masked,
    );
    (cleavage_profile, buffer_audit)
}

pub(super) fn evaluate_chain_mature_and_cropped_buffers(
    construct_slice: PolypeptideSlice<'_>,
    intent: ConstructCompartmentIntent,
    cleavage_opts: CleavageEvalOptions,
    builtin_fusion: Option<BuiltInFusionTagHit>,
    evo_3d: &ChainEvolutionaryAnd3dExtras,
    soluble_core_crop: &SolubleCoreCropDto,
    centroid_residues: Option<&[Residue]>,
) -> (
    CleavageMatureProfileDto,
    IsoelectricBufferAuditDto,
    TerminalBoundaryCapAuditDto,
    Option<IsoelectricBufferAuditDto>,
) {
    let raw_opts = CleavageEvalOptions {
        non_titratable_cys_masked: evo_3d.structural_model.raw_non_titratable_cys_masked,
        ..cleavage_opts
    };
    let (cleavage_profile, buffer_audit, boundary_cap_audit) =
        evaluate_mature_buffer_and_boundary_caps_with_fusion(
            construct_slice,
            intent,
            raw_opts,
            builtin_fusion,
            centroid_residues,
        );
    let cropped_buffer_audit = evaluate_cropped_core_buffer_audit(
        construct_slice,
        intent,
        cleavage_opts,
        builtin_fusion,
        soluble_core_crop,
        evo_3d.structural_model.cropped_non_titratable_cys_masked,
    );
    (
        cleavage_profile,
        buffer_audit,
        boundary_cap_audit,
        cropped_buffer_audit,
    )
}

fn rebase_builtin_c_fusion_for_cropped_slice(
    builtin_fusion: Option<BuiltInFusionTagHit>,
    crop_s0: usize,
    crop_e0: usize,
    raw_len: usize,
) -> Option<BuiltInFusionTagHit> {
    let hit = builtin_fusion?;
    if hit.terminus != FusionTagTerminus::CTerm
        || crop_e0 != raw_len
        || crop_s0 >= hit.scissile_cut_0based
    {
        return None;
    }
    let offset = u16::try_from(crop_s0).ok()?;
    let new_tag_s1 = hit.tag_span_1based.start_1based().checked_sub(offset)?;
    let new_tag_e1 = hit.tag_span_1based.end_1based().checked_sub(offset)?;
    let new_tag_span = ConstructSpan1::from_raw_1based(new_tag_s1, new_tag_e1)?;
    let new_cargo_s1 = hit
        .cargo_span_1based
        .start_1based()
        .saturating_sub(offset)
        .max(1);
    let new_cargo_e1 = hit.cargo_span_1based.end_1based().checked_sub(offset)?;
    let new_cargo_span = ConstructSpan1::from_raw_1based(new_cargo_s1, new_cargo_e1)?;
    Some(BuiltInFusionTagHit {
        tag_span_1based: new_tag_span,
        scissile_cut_0based: hit.scissile_cut_0based.checked_sub(crop_s0)?,
        motif_recognition_end_0based: hit.motif_recognition_end_0based.checked_sub(crop_s0)?,
        cargo_span_1based: new_cargo_span,
        ..hit
    })
}

fn evaluate_cropped_core_buffer_audit(
    construct_slice: PolypeptideSlice<'_>,
    intent: ConstructCompartmentIntent,
    cleavage_opts: CleavageEvalOptions,
    builtin_fusion: Option<BuiltInFusionTagHit>,
    soluble_core_crop: &SolubleCoreCropDto,
    cropped_non_titratable_cys_masked: u16,
) -> Option<IsoelectricBufferAuditDto> {
    if !soluble_core_crop.crop_applied {
        return None;
    }
    let rec_span = soluble_core_crop.recommended_span?;
    let residues = construct_slice.residues();
    let s0 = usize::from(rec_span.start_1based() - 1).min(residues.len());
    let e0 = usize::from(rec_span.end_1based())
        .min(residues.len())
        .max(s0);
    let cropped_opts =
        cleavage_opts.for_cropped_slice(s0, e0, residues.len(), cropped_non_titratable_cys_masked);
    let cropped_c_fusion =
        rebase_builtin_c_fusion_for_cropped_slice(builtin_fusion, s0, e0, residues.len());
    let (_, buf) = evaluate_slice_post_cleavage_buffer_audit_with_fusion(
        construct_slice.subslice(s0..e0)?,
        intent,
        cropped_opts,
        cropped_c_fusion,
    );
    Some(buf)
}

pub(super) struct SingleTemplateRescueInput<'a> {
    pub(super) surf_ctx: Chain3dSurfaceAndContacts,
    pub(super) fold_authority: Option<crate::crop_3d::GlobularFoldAuthority>,
    pub(super) antibody_ig_v: bool,
    pub(super) topology_class: super::ChainTopologyClass,
    pub(super) hoisted_opt: Option<&'a HoistedClusterEpistasisTable>,
    pub(super) construct_slice: PolypeptideSlice<'a>,
    pub(super) query: &'a ConstructAuditQuery<'a>,
    pub(super) spine: &'a PrecomputedChainSpine,
    pub(super) mpnn_models: Option<&'a pvault_query::service::MpnnModelSet>,
}

pub(super) fn finalize_chain_evo_3d_surface_and_rescue<S: VaultStorage>(
    evo_3d: &mut ChainEvolutionaryAnd3dExtras,
    inp: SingleTemplateRescueInput<'_>,
    mpnn_cache: &mut super::mpnn::ChainMpnnCache,
) {
    let SingleTemplateRescueInput {
        surf_ctx,
        fold_authority,
        antibody_ig_v,
        topology_class,
        hoisted_opt,
        construct_slice,
        query,
        spine,
        mpnn_models,
    } = inp;
    let effective_3d = surf_ctx
        .surface_audit
        .is_some()
        .then_some(spine.pre_resolved_3d.as_deref())
        .flatten();
    let quaternary_interface_mask = spine.quaternary_interface_mask.as_ref();
    let cofactor_pocket_mask = spine.cofactor_pocket_mask.as_ref();
    let (pross_outcome, serp_outcome, rescue_meta) = if query.include_rescue {
        let (rep, pross_abs, serp_abs) = if let (Some(clade_profile), Some(hoisted)) =
            (evo_3d.clade_profile.as_ref(), hoisted_opt)
        {
            crate::AuditSvc::<S>::evaluate_construct_rescue_report_with_3d_and_cache(
                construct_slice,
                clade_profile,
                hoisted,
                &RescueEval3dContext {
                    precomputed_3d: effective_3d,
                    cached_active_hse: surf_ctx.cached_active_hse.as_deref(),
                    projection: surf_ctx.projection.as_ref(),
                    quaternary_interface_mask: Some(quaternary_interface_mask),
                    cofactor_pocket_mask: Some(cofactor_pocket_mask),
                    construct_topology_exclude_mask: Some(surf_ctx.construct_topo_mask.as_ref()),
                    atom_topology_exclude_mask: Some(surf_ctx.atom_topo_mask.as_ref()),
                    metal_coordinated_construct_positions: surf_ctx
                        .surface_audit
                        .as_ref()
                        .map(|s| s.metal_coordinated_residues.as_slice()),
                    intent: query.intent,
                    fold_authority,
                    raw_non_titratable_cys_masked: surf_ctx.raw_non_titratable_cys_masked,
                    antibody_ig_v,
                    topology_class,
                    active_vault_name: query.vault_name,
                    mpnn_models,
                },
                (8, 4),
                mpnn_cache,
            )
        } else {
            evaluate_standalone_3d_rescue_without_cluster_with_abstention(
                &StandaloneRescueInput {
                    construct_residues: construct_slice.residues(),
                    intent: query.intent,
                    fold_authority,
                    antibody_ig_v,
                    topology_class,
                    precomputed_3d: effective_3d,
                    surf_ctx: &surf_ctx,
                    quaternary_interface_mask: quaternary_interface_mask.as_bool_slice(),
                    cofactor_pocket_mask: cofactor_pocket_mask.as_bool_slice(),
                    mpnn_models,
                },
                mpnn_cache,
            )
        };
        (
            RescueTrackOutcome::from_optional_abstention(rep.pross_rescue_mutations, pross_abs),
            RescueTrackOutcome::from_optional_abstention(rep.serp_patches, serp_abs),
            Some(RescueReportMeta {
                pross_rescue_source: rep.pross_rescue_source,
                rescue_note: rep.rescue_note,
            }),
        )
    } else {
        (
            RescueTrackOutcome::NotRequested,
            RescueTrackOutcome::NotRequested,
            None,
        )
    };
    evo_3d.pross_outcome = pross_outcome;
    evo_3d.serp_outcome = serp_outcome;
    evo_3d.rescue_meta = rescue_meta;

    evo_3d.structural_model = build_single_template_structural_model(
        construct_slice.len(),
        surf_ctx,
        fold_authority,
        spine,
    );
}

fn collect_single_template_disulfide_cys_1based(
    surf_ctx: &crate::surface_and_rescue::Chain3dSurfaceAndContacts,
    spine: &PrecomputedChainSpine,
) -> Vec<ConstructPos1> {
    let mut out = surf_ctx.disulfide_bonded_cys_1based.clone();
    for anchor in &spine.core.anchors {
        if anchor.kind == pvault_core::biophysics::CoreAnchorKind::DisulfideBridge {
            if let Some(p1) = ConstructPos1::new(anchor.core_start_pos()) {
                out.push(p1);
            }
            if let Some(p2) = ConstructPos1::new(anchor.core_end_pos()) {
                out.push(p2);
            }
        }
    }
    for (idx, &is_ss) in spine
        .interchain_disulfide_mask
        .as_bool_slice()
        .iter()
        .enumerate()
    {
        if is_ss && let Some(pos1) = idx.checked_add(1).and_then(ConstructPos1::try_from_usize) {
            out.push(pos1);
        }
    }
    if let Some(s) = surf_ctx.surface_audit.as_ref() {
        for p in &s.disulfide_pairs {
            out.push(p.res_i_1based);
            out.push(p.res_j_1based);
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

fn build_single_template_structural_model(
    seq_len: usize,
    surf_ctx: crate::surface_and_rescue::Chain3dSurfaceAndContacts,
    fold_authority: Option<crate::crop_3d::GlobularFoldAuthority>,
    spine: &PrecomputedChainSpine,
) -> crate::structural_model::ChainStructuralModel {
    let disulfide_bonded_cys_1based =
        collect_single_template_disulfide_cys_1based(&surf_ctx, spine);

    let redox_occupied_cys_1based = super::collect_chain_redox_occupied_cys_1based(
        &surf_ctx.redox_occupied_cys_1based,
        spine,
        surf_ctx.surface_audit.as_ref(),
    );

    let mut domains = Vec::new();
    if let Some(p3d_arc) = spine.pre_resolved_3d.as_ref()
        && let Some(proj) = surf_ctx.projection
    {
        let residue_map = crate::structural_model::DomainResidueMap::identity(seq_len);
        if let Some(topology) = residue_map.to_topology_span(seq_len) {
            domains.push(crate::structural_model::ProjectedDomain3d {
                topology,
                residue_map,
                template: std::sync::Arc::clone(p3d_arc),
                projection: proj,
                vetted_cofactor_contacts: spine.vetted_cofactor_contacts.clone(),
                verified_cofactor_spans: spine.verified_3d_cofactor_spans.clone(),
                propagated_metal_cys_construct_indices: spine
                    .propagated_metal_cys_construct_indices
                    .clone(),
                provenance_segments: Vec::new(),
                per_res_hse: surf_ctx.cached_active_hse.unwrap_or_default(),
                atom_topo_mask: surf_ctx.atom_topo_mask,
                fold_authority: fold_authority
                    .unwrap_or(crate::crop_3d::GlobularFoldAuthority::NonGlobularExtended),
            });
        }
    }
    let (has_full_cov_exp_pdb, has_full_cov_resolved_exp_pdb) = if !domains.is_empty() {
        crate::structural_model::ChainStructuralModel::compute_experimental_coverage_flags(
            &domains, seq_len,
        )
    } else if let Some(p3d) = spine.pre_resolved_3d.as_deref()
        && p3d
            .resolved_3d
            .structure_source
            .is_some_and(pvault_core::types::StructureSource::is_experimental)
        && seq_len > 0
    {
        let mapped = if let Some(p) = spine.core.projection.as_ref() {
            p.construct_to_atom
                .iter()
                .filter(|slot| slot.is_some())
                .count()
        } else {
            p3d.atoms0.len().min(seq_len)
        };
        let full_cov = mapped.saturating_mul(10) >= seq_len.saturating_mul(7);
        (
            full_cov,
            full_cov && p3d.resolved_3d.resolution_angstroms.is_some(),
        )
    } else {
        (false, false)
    };

    crate::structural_model::ChainStructuralModel {
        primary_template: spine.pre_resolved_3d.clone(),
        domains,
        surface_audit: surf_ctx.surface_audit,
        cofactor_pocket_mask: spine.cofactor_pocket_mask.clone(),
        verified_3d_cofactors: spine.verified_3d_cofactors.clone(),
        verified_3d_cofactor_spans: spine.verified_3d_cofactor_spans.clone(),
        vetted_cofactor_contacts: spine.vetted_cofactor_contacts.clone(),
        disulfide_bonded_cys_1based,
        redox_occupied_cys_1based,
        putative_lowres_conserved_disulfides: surf_ctx.putative_lowres_conserved_disulfides,
        has_full_cov_exp_pdb,
        has_full_cov_resolved_exp_pdb,
        domain_completeness: surf_ctx.domain_completeness,
        raw_non_titratable_cys_masked: surf_ctx.raw_non_titratable_cys_masked,
        cropped_non_titratable_cys_masked: surf_ctx.cropped_non_titratable_cys_masked,
        raw_tail_exposed_free_cysteines: surf_ctx.raw_tail_exposed_free_cysteines,
        raw_tail_buried_free_cysteines_count: surf_ctx.raw_tail_buried_free_cysteines_count,
    }
}

/// Permanently merges raw-tail free cysteines onto `surface_audit` so `ChainViabilityDto::surface_audit`
/// aligns with `MatureRaw` (`INV-SURFACE-RAW-SLICE-PARITY-1`), returning the unmerged cropped-core
/// snapshot for cropped-slice diagnostic evaluation when tail cysteines were merged.
fn merge_raw_tail_cysteines_and_snapshot_core(
    surface_audit: &mut Option<ChainSurfaceAuditDto>,
    raw_tail_exposed_free_cysteines: &[pvault_3d::ExposedFreeCysDto],
    raw_tail_buried_free_cysteines_count: u16,
) -> Option<ChainSurfaceAuditDto> {
    if raw_tail_exposed_free_cysteines.is_empty() && raw_tail_buried_free_cysteines_count == 0 {
        return None;
    }
    let core_surf = surface_audit.as_ref()?;
    let cropped_core_snapshot = core_surf.clone();
    let mut merged_surf = core_surf.clone();
    merged_surf
        .exposed_free_cysteines
        .extend_from_slice(raw_tail_exposed_free_cysteines);
    merged_surf
        .exposed_free_cysteines
        .sort_unstable_by_key(|c| c.residue_1based);
    let tail_exp_u16 = u16::try_from(raw_tail_exposed_free_cysteines.len()).unwrap_or(u16::MAX);
    merged_surf.exposed_free_cysteines_total_count = merged_surf
        .exposed_free_cysteines_total_count
        .max(u16::try_from(core_surf.exposed_free_cysteines.len()).unwrap_or(u16::MAX))
        .saturating_add(tail_exp_u16);
    merged_surf.exposed_free_cysteines.truncate(16);
    merged_surf.buried_free_cysteines_count = merged_surf
        .buried_free_cysteines_count
        .saturating_add(raw_tail_buried_free_cysteines_count);
    *surface_audit = Some(merged_surf);
    Some(cropped_core_snapshot)
}

fn apply_raw_dto_protein_sol_and_ndegron_gates(
    chain_dto: &mut ChainViabilityDto,
    policy: crate::dto::AuditPolicyContext,
    biology: ChainBiologyClass,
    is_unpartitionable_multipass: bool,
    raw_membrane_n_term_topology: MembraneNTermTopology,
) {
    // INV-W2A-MULTIPASS-HINT-HYGIENE-5, INV-PR3-RW15-CYTOSOLIC-MEMBRANE-RECONCILE-7 & INV-HOST-SCI-1:
    // lockstep DTO/diagnostic parity when skipping Protein-Sol on non-(Cytosolic × EColi) pairs,
    // cytosolic OMP β-barrels, or constructs with active α-helical TM spans.
    if !policy.runs_ecoli_protein_sol()
        || biology.topology.is_outer_membrane_beta_barrel()
        || chain_dto.tm_helices >= 1
        || is_unpartitionable_multipass
    {
        chain_dto.protein_sol_score = None;
    }
    // INV-PR3-RW16-NDEGRON-CLEAR-8: clear cytosolic N-degron DTO payloads on sequestered
    // Secreted / Membrane N_out / SP-bearing chains so scary cytosolic advice never leaks.
    if is_cytosolic_n_degron_skipped(policy.intent, biology, raw_membrane_n_term_topology)
        && let Some(ref mut cp) = chain_dto.cleavage_profile
    {
        cp.mature_n_degron = None;
        cp.n_degron_summary = None;
    }
}

struct MonomericSecretedCysInputs {
    monomeric_exposed_cys_1based: Vec<ConstructPos1>,
    low_plddt_exposed_cys_1based: Vec<ConstructPos1>,
    ig_constant_spans: Vec<ConstructSpan1>,
    unmodeled_secreted_cys_guard: UnmodeledSecretedCysGuard,
}

fn domain_has_quaternary_interface_overlap(
    dom: &crate::structural_model::ProjectedDomain3d,
    iface_mask: FrameMaskRef<'_, Construct>,
) -> bool {
    let slice = iface_mask.as_bool_slice();
    if slice.is_empty() {
        return false;
    }
    dom.topology.segments().iter().any(|sp| {
        let s0 = usize::from(sp.start_1based().saturating_sub(1));
        let e0 = usize::from(sp.end_1based()).min(slice.len());
        (s0..e0).any(|q0| slice[q0])
    })
}

fn is_projected_domain_monomeric(
    dom: &crate::structural_model::ProjectedDomain3d,
    is_composite: bool,
    has_shared_3d_co_complex: bool,
    interchain_cov: super::InterchainDisulfideCoverage,
    iface_mask: FrameMaskRef<'_, Construct>,
) -> bool {
    if !has_shared_3d_co_complex
        || interchain_cov != super::InterchainDisulfideCoverage::CoComplexEvaluated
    {
        return true;
    }
    let is_exp = dom
        .template
        .resolved_3d
        .structure_source
        .is_some_and(pvault_core::types::StructureSource::is_experimental);
    if !is_exp {
        return true;
    }
    if is_composite {
        !domain_has_quaternary_interface_overlap(dom, iface_mask)
    } else {
        false
    }
}

fn collect_ig_constant_spans(chain_dto: &ChainViabilityDto) -> Vec<ConstructSpan1> {
    let mut spans: Vec<ConstructSpan1> = chain_dto
        .domains
        .iter()
        .filter(|dom| super::is_ig_c1_set_domain_label(&dom.label))
        .map(|dom| dom.span)
        .collect();
    spans.sort_unstable_by_key(|sp| (sp.start_1based(), sp.end_1based()));
    spans.dedup();
    spans
}

fn has_unmodeled_cys_in_slice(
    structural_model: &crate::structural_model::ChainStructuralModel,
    expressed_residues: &[Residue],
    active_slice_span: Option<ConstructSpan1>,
    ig_class: super::IgBiologyClass,
    ig_constant_spans: &[ConstructSpan1],
    surf_is_exp: bool,
) -> bool {
    let (s0, e0) = active_slice_span.map_or((0, expressed_residues.len()), |sp| {
        (
            usize::from(sp.start_1based().saturating_sub(1)).min(expressed_residues.len()),
            usize::from(sp.end_1based()).min(expressed_residues.len()),
        )
    });
    if structural_model.domains.is_empty() {
        if !ig_constant_spans.is_empty() || ig_class.is_canonical_antibody_format() || !surf_is_exp
        {
            return true;
        }
        return (s0..e0).any(|q0| {
            expressed_residues[q0] == Residue::C
                && ConstructPos1::try_from_usize(q0 + 1)
                    .is_some_and(|p| super::is_cppcp_or_igg_hinge_cys(expressed_residues, p))
        });
    }
    (s0..e0).any(|q0| {
        if expressed_residues[q0] != Residue::C {
            return false;
        }
        structural_model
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
}

struct MonomericSecretedCysSliceCtx<'a> {
    chain_dto: &'a ChainViabilityDto,
    expressed_residues: &'a [Residue],
    intent: ConstructCompartmentIntent,
    evo_meta: &'a ChainEvoFinalizeMeta<'a>,
    ig_class: super::IgBiologyClass,
    iface_mask: FrameMaskRef<'a, Construct>,
    active_slice_span: Option<ConstructSpan1>,
}

fn build_monomeric_secreted_cys_inputs(
    ctx: &MonomericSecretedCysSliceCtx<'_>,
    interchain_cov: super::InterchainDisulfideCoverage,
) -> MonomericSecretedCysInputs {
    let ig_constant_spans = collect_ig_constant_spans(ctx.chain_dto);
    let Some(surf) = ctx.chain_dto.surface_audit.as_ref() else {
        return MonomericSecretedCysInputs {
            monomeric_exposed_cys_1based: Vec::new(),
            low_plddt_exposed_cys_1based: Vec::new(),
            ig_constant_spans,
            unmodeled_secreted_cys_guard: UnmodeledSecretedCysGuard::None,
        };
    };
    let model = ctx.evo_meta.structural_model;
    let is_composite = model.is_composite();
    let has_shared = ctx.evo_meta.has_shared_3d_co_complex;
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

    let mut monomeric_exposed = Vec::new();
    let mut low_plddt_exposed = Vec::new();
    for c in &surf.exposed_free_cysteines {
        let pos = c.residue_1based;
        let q0 = pos.to_0based().as_usize();
        if let Some((dom, local_q0)) = model.resolve_domain_at_construct0(q0) {
            if is_projected_domain_monomeric(
                dom,
                is_composite,
                has_shared,
                interchain_cov,
                ctx.iface_mask,
            ) {
                monomeric_exposed.push(pos);
            }
            if let PerResidue3dQuality::PredictedPlddt(qs) = dom.template.quality_track()
                && let Some(atom_idx) = dom
                    .projection
                    .construct_to_atom
                    .get(local_q0)
                    .copied()
                    .flatten()
                && let Some(plddt) = qs
                    .get(atom_idx.as_usize())
                    .copied()
                    .and_then(pvault_core::types::decode_predicted_plddt_q)
                && plddt < 70
            {
                low_plddt_exposed.push(pos);
            }
        } else if !model.domains.is_empty() || fallback_monomeric {
            monomeric_exposed.push(pos);
        }
    }
    monomeric_exposed.sort_unstable();
    monomeric_exposed.dedup();
    low_plddt_exposed.sort_unstable();
    low_plddt_exposed.dedup();

    let chain_has_monomeric_template = if model.domains.is_empty() {
        fallback_monomeric
    } else {
        !has_shared
            || interchain_cov != super::InterchainDisulfideCoverage::CoComplexEvaluated
            || model.domains.iter().any(|dom| {
                is_projected_domain_monomeric(
                    dom,
                    is_composite,
                    has_shared,
                    interchain_cov,
                    ctx.iface_mask,
                )
            })
    };
    let unmodeled_secreted_cys_guard = if ctx.intent == ConstructCompartmentIntent::Secreted
        && chain_has_monomeric_template
        && has_unmodeled_cys_in_slice(
            model,
            ctx.expressed_residues,
            ctx.active_slice_span,
            ctx.ig_class,
            &ig_constant_spans,
            surf_is_exp,
        ) {
        UnmodeledSecretedCysGuard::MonomericIgOrUnmodeledLoop
    } else {
        UnmodeledSecretedCysGuard::None
    };

    MonomericSecretedCysInputs {
        monomeric_exposed_cys_1based: monomeric_exposed,
        low_plddt_exposed_cys_1based: low_plddt_exposed,
        ig_constant_spans,
        unmodeled_secreted_cys_guard,
    }
}

fn evaluate_surface_cys_for_slice(ctx: &MonomericSecretedCysSliceCtx<'_>) -> SurfaceCysEval {
    let interchain_disulfide_coverage = super::InterchainDisulfideCoverage::resolve(
        ctx.evo_meta.stoichiometry,
        ctx.chain_dto.cys_count,
        ctx.evo_meta.has_shared_3d_co_complex,
    );
    let monomeric = build_monomeric_secreted_cys_inputs(ctx, interchain_disulfide_coverage);
    SurfaceCysEval::from_surface_audit_with_context(
        ctx.chain_dto.surface_audit.as_ref(),
        &super::SurfaceCysEvalContext {
            intent: ctx.intent,
            cofactors: &ctx.chain_dto.cofactors,
            interchain_disulfide_coverage,
            ig_class: ctx.ig_class,
            copy_stoichiometry: ctx.evo_meta.copy_stoichiometry,
            expressed_residues: ctx.expressed_residues,
            putative_lowres_conserved_disulfides: ctx.evo_meta.putative_lowres_conserved_disulfides,
            active_slice_span: ctx.active_slice_span,
            monomeric_exposed_cys_1based: &monomeric.monomeric_exposed_cys_1based,
            low_plddt_exposed_cys_1based: &monomeric.low_plddt_exposed_cys_1based,
            ig_constant_spans: &monomeric.ig_constant_spans,
            unmodeled_secreted_cys_guard: monomeric.unmodeled_secreted_cys_guard,
        },
    )
}

fn monomeric_protected_cys_positions(eval: &SurfaceCysEval) -> Vec<ConstructPos1> {
    let SurfaceCysEval::Audited {
        protected_monomeric_secreted_cys,
        ..
    } = eval
    else {
        return Vec::new();
    };
    let mut positions: Vec<ConstructPos1> = protected_monomeric_secreted_cys
        .iter()
        .map(|entry| entry.pos)
        .collect();
    positions.sort_unstable();
    positions.dedup();
    positions
}

struct RawCropAndVariants {
    crop_decision: super::CropDecision,
    is_unpartitionable_multipass: bool,
    has_native_leading_sp: bool,
    recommended_variants: Vec<crate::SynthesizedConstructVariantDto>,
}

fn resolve_raw_crop_and_variants(
    chain_dto: &ChainViabilityDto,
    expressed_poly: ExpressedPolypeptide<'_>,
    query: &ConstructAuditQuery,
    evo_meta: &ChainEvoFinalizeMeta<'_>,
    iface_mask_ref: FrameMaskRef<'_, Construct>,
    pocket_mask_ref: FrameMaskRef<'_, Construct>,
    monomeric_secreted_protected_cys: &[ConstructPos1],
) -> Option<RawCropAndVariants> {
    let raw_active_bio_window = resolve_active_idr_window(chain_dto, false);
    let raw_crop = chain_dto.soluble_core_crop.as_ref()?;
    let crop_decision = crate::crop_3d::resolve_intent_crop_decision(
        raw_crop,
        query.intent,
        evo_meta.crop_abstention_reason,
        raw_active_bio_window,
    );
    let is_unpartitionable_multipass = crate::crop_3d::is_unpartitionable_multipass_tm_in_cytosolic(
        query.intent,
        chain_dto.tm_helices,
        raw_crop,
        &crop_decision,
    );
    let has_native_leading_sp = chain_dto.has_signal_peptide
        && raw_crop
            .topology_spans
            .iter()
            .find(|s| s.kind == TopologySpanKind::SignalPeptide)
            .is_none_or(|s| s.span.start_1based() == 1);
    let authoritative_baseline_verdict = chain_dto
        .cropped_buffer_audit
        .as_ref()
        .or(chain_dto.buffer_audit.as_ref())
        .map(IsoelectricBufferAuditDto::buffer_zone_verdict);
    let cleaved_mature_span = chain_dto.cleavage_profile.as_ref().and_then(|cp| {
        (cp.cleavage_pos.is_some() || cp.c_cleavage_pos.is_some())
            .then_some(cp.mature_span)
            .flatten()
    });
    let recommended_variants = synthesize_variant_panel_with_protected_cys(
        &VariantSynthesisContext {
            header: &chain_dto.header,
            raw_residues: expressed_poly.residues(),
            raw_termini: expressed_poly.termini(),
            intent: query.intent,
            soluble_core_crop: raw_crop,
            crop_decision: &crop_decision,
            surface_audit: chain_dto.surface_audit.as_ref(),
            construct_rescue: chain_dto.construct_rescue.as_ref(),
            clade_profile: evo_meta.clade_profile,
            aligned_query_cols: evo_meta.aligned_query_cols,
            quaternary_interface_mask: iface_mask_ref,
            cofactor_pocket_mask: pocket_mask_ref,
            include_mutagenic_rescue: query.include_rescue,
            raw_non_titratable_cys_masked: evo_meta.raw_non_titratable_cys_masked,
            cropped_non_titratable_cys_masked: evo_meta.cropped_non_titratable_cys_masked,
            authoritative_baseline_verdict,
            cleaved_mature_span,
        },
        VariantProtectedCys {
            ig_class: evo_meta.biology.ig_class,
            putative_lowres_conserved_disulfides: evo_meta.putative_lowres_conserved_disulfides,
            monomeric_secreted_protected_cys,
        },
    );
    Some(RawCropAndVariants {
        crop_decision,
        is_unpartitionable_multipass,
        has_native_leading_sp,
        recommended_variants,
    })
}

fn attach_variants_and_finalize_diagnostics(
    chain_dto: &mut ChainViabilityDto,
    expressed_poly: ExpressedPolypeptide<'_>,
    query_ctx: FinalizeQueryCtx<'_>,
    evo_meta: &ChainEvoFinalizeMeta<'_>,
    dssp_boundary_ctx: Option<&mut DsspChainBoundaryCtx<'_>>,
    (nglyc_sites, quaternary_interface_mask, raw_membrane_n_term_topology): (
        &[ClassifiedNglycSite],
        &[bool],
        MembraneNTermTopology,
    ),
) -> ChainTwoSliceDiagnostics {
    let query = query_ctx.query;
    let cropped_core_surface = merge_raw_tail_cysteines_and_snapshot_core(
        &mut chain_dto.surface_audit,
        evo_meta.raw_tail_exposed_free_cysteines,
        evo_meta.raw_tail_buried_free_cysteines_count,
    );
    let iface_mask_ref = FrameMaskRef::<Construct>::new(quaternary_interface_mask);
    let pocket_mask_ref = FrameMaskRef::<Construct>::new(evo_meta.cofactor_pocket_mask);
    let raw_surface_cys_eval = evaluate_surface_cys_for_slice(&MonomericSecretedCysSliceCtx {
        chain_dto,
        expressed_residues: expressed_poly.residues(),
        intent: query.intent,
        evo_meta,
        ig_class: evo_meta.biology.ig_class,
        iface_mask: iface_mask_ref,
        active_slice_span: None,
    });
    let monomeric_protected_cys = monomeric_protected_cys_positions(&raw_surface_cys_eval);
    let Some(resolved) = resolve_raw_crop_and_variants(
        chain_dto,
        expressed_poly,
        query,
        evo_meta,
        iface_mask_ref,
        pocket_mask_ref,
        &monomeric_protected_cys,
    ) else {
        return ChainTwoSliceDiagnostics::default();
    };
    let raw_crop_decision = resolved.crop_decision;
    let raw_has_native_leading_sp = resolved.has_native_leading_sp;
    chain_dto.recommended_variants = resolved.recommended_variants;
    apply_raw_dto_protein_sol_and_ndegron_gates(
        chain_dto,
        query.policy(),
        evo_meta.biology,
        resolved.is_unpartitionable_multipass,
        raw_membrane_n_term_topology,
    );

    let raw_diags = build_mature_raw_chain_diagnostics(
        chain_dto,
        expressed_poly,
        query_ctx,
        evo_meta,
        (&raw_crop_decision, &raw_surface_cys_eval),
        (
            nglyc_sites,
            iface_mask_ref,
            raw_membrane_n_term_topology,
            raw_has_native_leading_sp,
        ),
    );
    let full_post_crop = build_cropped_core_chain_diagnostics(
        chain_dto,
        cropped_core_surface.as_ref(),
        expressed_poly,
        query,
        evo_meta,
        dssp_boundary_ctx,
        (
            nglyc_sites,
            iface_mask_ref,
            raw_membrane_n_term_topology,
            raw_has_native_leading_sp,
        ),
    )
    .unwrap_or_default();

    let c_err = raw_diags
        .iter()
        .filter(|d| d.severity == ConstructDiagnosticSeverity::Error)
        .count();
    let c_warn = raw_diags
        .iter()
        .filter(|d| d.severity == ConstructDiagnosticSeverity::Warning)
        .count();
    chain_dto.status = ConstructPreFlightStatus::from_counts(c_err, c_warn);
    ChainTwoSliceDiagnostics {
        raw: raw_diags,
        full_post_crop,
    }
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

fn collect_selenocysteine_positions(residues: &[Residue], offset: u16) -> Vec<ConstructPos1> {
    collect_special_residue_positions(residues, Residue::U, offset)
}

fn collect_pyrrolysine_positions(residues: &[Residue], offset: u16) -> Vec<ConstructPos1> {
    collect_special_residue_positions(residues, Residue::O, offset)
}

pub(crate) fn count_post_sp_mature_cysteines(
    mature_view: Option<MatureCargoView<'_>>,
    signal_peptide: super::biology::ResolvedSignalPeptide,
) -> u16 {
    let Some(view) = mature_view else {
        return 0;
    };
    let slice = view.post_sp_residues(signal_peptide);
    u16::try_from(slice.iter().filter(|&&r| r == Residue::C).count()).unwrap_or(u16::MAX)
}

/// Counts mature post-SP oxidizing-compartment cysteines strictly on extracellular/lumenal
/// segments when a `Secreted` chain has oriented transmembrane helix span(s)
/// (`INV-W4B-SECRETED-SIDEDNESS-3`).
///
/// Always evaluates full-length expressed 1-based positions (`MatureCargoView::expressed_span()`)
/// against full-length `full_topology_spans` paired with `raw_membrane_n_term_topology` so
/// `CroppedCore` slices never invert lumenal vs. cytoplasmic parity when N-terminal TM helices
/// are excised.
pub(crate) fn count_secreted_lumenal_cysteines(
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
    let mut tm_spans: Vec<(u16, u16)> = full_topology_spans
        .iter()
        .filter(|sp| sp.kind == TopologySpanKind::TransmembraneHelix)
        .map(|sp| (sp.span.start_1based(), sp.span.end_1based()))
        .collect();
    if tm_spans.is_empty() {
        return count_post_sp_mature_cysteines(Some(view), signal_peptide);
    }
    tm_spans.sort_unstable();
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

fn build_mature_raw_chain_diagnostics(
    chain_dto: &ChainViabilityDto,
    expressed_poly: ExpressedPolypeptide<'_>,
    query_ctx: FinalizeQueryCtx<'_>,
    evo_meta: &ChainEvoFinalizeMeta<'_>,
    (raw_crop_decision, surface_cys_eval): (&super::CropDecision, &SurfaceCysEval),
    (
        nglyc_sites,
        quaternary_interface_mask,
        raw_membrane_n_term_topology,
        raw_has_native_leading_sp,
    ): (
        &[ClassifiedNglycSite],
        FrameMaskRef<'_, Construct>,
        MembraneNTermTopology,
        bool,
    ),
) -> Vec<ConstructDiagnosticItemDto> {
    let query = query_ctx.query;
    let mature_view = chain_dto
        .cleavage_profile
        .as_ref()
        .and_then(|cp| MatureCargoView::from_cleavage_profile(expressed_poly, cp));
    let topo_spans = chain_dto
        .soluble_core_crop
        .as_ref()
        .map_or(&[][..], |c| c.topology_spans.as_slice());
    let post_sp_cys_count = count_secreted_lumenal_cysteines(
        mature_view,
        evo_meta.biology.signal_peptide,
        topo_spans,
        query.intent,
        raw_membrane_n_term_topology,
    );
    let one_d_ctx = build_one_d_diagnostics_context(
        mature_view,
        evo_meta.biology.signal_peptide,
        query.intent,
        query_ctx.raw_protein_sol_outcome,
    );
    let selenocysteine_positions = collect_selenocysteine_positions(expressed_poly.residues(), 0);
    let pyrrolysine_positions = collect_pyrrolysine_positions(expressed_poly.residues(), 0);

    build_single_chain_diagnostics_with_extras(
        &ChainDiagnosticsInput {
            chain: chain_dto,
            vault_name: query.vault_name,
            execution_mode: evo_meta.execution_mode,
            policy: query.policy(),
            stoichiometry: evo_meta.stoichiometry,
            ortholog_ctx: evo_meta.ortholog_ctx,
            biology: evo_meta.biology,
            liability_motifs: evo_meta.liability_motifs,
            nglyc_sites,
            selenocysteine_positions: &selenocysteine_positions,
            raw_membrane_n_term_topology,
            quaternary_interface_mask,
            post_sp_cys_count,
            clade_outcome: evo_meta.clade_outcome,
            fitness_outcome: evo_meta.fitness_outcome,
            pross_outcome: evo_meta.pross_outcome,
            serp_outcome: evo_meta.serp_outcome,
            surface_cys_eval,
            domain_completeness: evo_meta.domain_completeness,
            linker_eval: evo_meta.linker_eval,
            crop_decision: raw_crop_decision,
            one_d_ctx,
            is_cropped_slice: false,
            raw_has_native_leading_sp,
            suite_flags: crate::diagnostics::AuditSuiteRequestFlags {
                has_batch_construct_seqs: query.batch_construct_seqs.is_some(),
                has_dms_span: query.dms_span.is_some(),
                has_explicit_parent: query.parent.is_some(),
            },
        },
        &ChainSupplementalDiagInputs {
            pyrrolysine_positions: &pyrrolysine_positions,
            bayesian_evidence: evo_meta.bayesian_evidence,
            organelle_outcome: evo_meta.organelle_outcome,
        },
    )
}

fn evaluate_cropped_cleavage_and_dssp_cap(
    raw_slice: PolypeptideSlice<'_>,
    cropped_poly: PolypeptideSlice<'_>,
    crop_bounds: (usize, usize),
    intent: ConstructCompartmentIntent,
    evo_meta: &ChainEvoFinalizeMeta<'_>,
    non_titratable_cys_masked: u16,
    dssp_boundary_ctx: Option<&mut DsspChainBoundaryCtx<'_>>,
) -> (CleavageMatureProfileDto, TerminalBoundaryCapAuditDto) {
    let (crop_s0, crop_e0) = crop_bounds;
    let cropped_opts = evo_meta.cleavage_opts.for_cropped_slice(
        crop_s0,
        crop_e0,
        raw_slice.len(),
        non_titratable_cys_masked,
    );
    let mut cropped_cp =
        evaluate_cleavage_and_mature_profile_with_options(cropped_poly, intent, cropped_opts);
    if let Some(c_hit) = rebase_builtin_c_fusion_for_cropped_slice(
        evo_meta.builtin_fusion,
        crop_s0,
        crop_e0,
        raw_slice.len(),
    ) {
        apply_builtin_c_term_fusion_to_cleavage_profile(
            &mut cropped_cp,
            cropped_poly,
            intent,
            cropped_opts,
            c_hit,
        );
    }
    // INV-AUDIT-CLOSED-LOOP-1 & INV-POLYPEPTIDE-SLICE-TOTALITY-1: evaluate cropped boundary caps
    // with `PolypeptideSlice::full_length` so Met1-initiated cropped cores match standalone re-audit
    // while keeping SP provenance strictly lockstep with `cropped_cp`/`cropped_view` (`crop_s0 > 0`
    // retracts SP re-detection on N-cropped subslices).
    let cropped_cap_poly = PolypeptideSlice::full_length(cropped_poly.residues());
    let (cap_sp_override, cap_sp_clamp) = if crop_s0 == 0 {
        (cropped_opts.sp_override, cropped_opts.predicted_sp_clamp)
    } else {
        (
            pvault_core::biophysics::SignalPeptideOverride::curated_flag(false),
            pvault_core::biophysics::PredictedSpClampPolicy::Retracted,
        )
    };
    let mut cropped_cap = evaluate_target_core_boundary_caps_with_reference_and_sp_clamp(
        cropped_cap_poly,
        &cropped_cp,
        evo_meta.centroid_residues,
        cap_sp_override,
        cap_sp_clamp,
    );
    if let Some(dssp_ctx) = dssp_boundary_ctx {
        let evidence = dssp_ctx.evaluate_slice_cuts(&DsspSliceBoundarySpec {
            raw_slice,
            slice_offset0: crop_s0,
            slice_len: cropped_poly.len(),
            slice_cleavage: &cropped_cp,
        });
        cropped_cap.apply_dssp_3d_terminal_cuts(evidence);
    }
    let crop_offset = u16::try_from(crop_s0).unwrap_or(u16::MAX);
    rebase_cropped_cleavage_and_cap(&mut cropped_cp, &mut cropped_cap, crop_offset);
    (cropped_cp, cropped_cap)
}

fn filter_nglyc_sites_to_mature(
    nglyc_sites: &[ClassifiedNglycSite],
    mature_span: Option<ConstructSpan1>,
) -> Vec<ClassifiedNglycSite> {
    nglyc_sites
        .iter()
        .copied()
        .filter(|site| {
            mature_span.is_some_and(|ms| {
                site.span.start_1based() >= ms.start_1based()
                    && site.span.end_1based() <= ms.end_1based()
            })
        })
        .collect()
}

fn resolve_cropped_polypeptide<'a>(
    chain_dto: &ChainViabilityDto,
    raw_slice: PolypeptideSlice<'a>,
) -> Option<(ConstructSpan1, usize, PolypeptideSlice<'a>)> {
    let crop = chain_dto.soluble_core_crop.as_ref()?;
    let rec_span = crop
        .crop_applied
        .then_some(crop.recommended_span)
        .flatten()?;
    let raw_len = raw_slice.residues().len();
    let crop_s0 = usize::from(rec_span.start_1based() - 1).min(raw_len);
    let crop_e0 = usize::from(rec_span.end_1based()).min(raw_len).max(crop_s0);
    let cropped_poly = (crop_e0 > crop_s0)
        .then(|| raw_slice.subslice(crop_s0..crop_e0))
        .flatten()?;
    Some((rec_span, crop_s0, cropped_poly))
}

fn resolve_cropped_crop_decision_and_apply_protein_sol_gate(
    cropped_view: &mut ChainViabilityDto,
    policy: crate::dto::AuditPolicyContext,
    cropped_biology: ChainBiologyClass,
) -> crate::CropDecision {
    let active_idr_window = resolve_active_idr_window(cropped_view, true);
    let Some(crop) = cropped_view.soluble_core_crop.as_ref() else {
        if !policy.runs_ecoli_protein_sol()
            || cropped_biology.topology.is_outer_membrane_beta_barrel()
            || cropped_view.tm_helices >= 1
        {
            cropped_view.protein_sol_score = None;
        }
        return crate::CropDecision::NotNeeded;
    };
    let decision =
        crate::crop_3d::resolve_intent_crop_decision(crop, policy.intent, None, active_idr_window);
    if !policy.runs_ecoli_protein_sol()
        || cropped_biology.topology.is_outer_membrane_beta_barrel()
        || cropped_view.tm_helices >= 1
        || crate::crop_3d::is_unpartitionable_multipass_tm_in_cytosolic(
            policy.intent,
            cropped_view.tm_helices,
            crop,
            &decision,
        )
    {
        cropped_view.protein_sol_score = None;
    }
    decision
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "crop_s0 <= raw_residues.len() <= MAX_AUDIT_RESIDUES (16,384 <= u16::MAX)"
)]
fn build_cropped_core_chain_diagnostics(
    chain_dto: &ChainViabilityDto,
    cropped_core_surface: Option<&ChainSurfaceAuditDto>,
    expressed_poly: ExpressedPolypeptide<'_>,
    query: &ConstructAuditQuery<'_>,
    evo_meta: &ChainEvoFinalizeMeta<'_>,
    dssp_boundary_ctx: Option<&mut DsspChainBoundaryCtx<'_>>,
    (
        nglyc_sites,
        quaternary_interface_mask,
        raw_membrane_n_term_topology,
        raw_has_native_leading_sp,
    ): (
        &[ClassifiedNglycSite],
        FrameMaskRef<'_, Construct>,
        MembraneNTermTopology,
        bool,
    ),
) -> Option<Vec<ConstructDiagnosticItemDto>> {
    let raw_slice = expressed_poly.as_slice();
    let cropped_buf = chain_dto.cropped_buffer_audit?;
    let (rec_span, crop_s0, cropped_poly) = resolve_cropped_polypeptide(chain_dto, raw_slice)?;
    let cropped_slice = cropped_poly.residues();
    let crop_e0 = crop_s0 + cropped_slice.len();
    let cropped_bio = BiophysicsSummaryDto::from_polypeptide_with_sp_override(
        cropped_poly,
        evo_meta.cleavage_opts.sp_override,
    );
    let (cropped_cp, cropped_cap) = evaluate_cropped_cleavage_and_dssp_cap(
        raw_slice,
        cropped_poly,
        (crop_s0, crop_e0),
        query.intent,
        evo_meta,
        cropped_buf.non_titratable_cys_masked,
        dssp_boundary_ctx,
    );
    let cropped_nglyc = filter_nglyc_sites_to_mature(nglyc_sites, cropped_cp.mature_span);
    let cropped_motifs =
        filter_liability_motifs_to_bounds(evo_meta.liability_motifs, cropped_cp.target_core_span);
    let cropped_mature_view = MatureCargoView::from_cleavage_profile(expressed_poly, &cropped_cp);
    let (cropped_protein_sol, cropped_protein_sol_outcome) =
        evaluate_cytosolic_protein_sol_for_mature_slice(cropped_mature_view, query.policy());
    let mut cropped_view = build_cropped_chain_viability_view(
        chain_dto,
        CroppedChainViewArgs {
            len: cropped_slice.len(),
            bio: &cropped_bio,
            protein_sol_score: cropped_protein_sol,
            cleavage: cropped_cp,
            buffer: cropped_buf,
            boundary_cap: cropped_cap,
            motifs: &cropped_motifs,
            surface_audit: cropped_core_surface,
        },
    );
    let cropped_biology = evo_meta
        .biology
        .for_cropped_slice(cropped_view.tm_helices, rec_span);
    let cropped_crop_decision = resolve_cropped_crop_decision_and_apply_protein_sol_gate(
        &mut cropped_view,
        query.policy(),
        cropped_biology,
    );
    if is_cytosolic_n_degron_skipped(query.intent, cropped_biology, raw_membrane_n_term_topology)
        && let Some(ref mut cp) = cropped_view.cleavage_profile
    {
        cp.mature_n_degron = None;
        cp.n_degron_summary = None;
    }
    let raw_topo_spans = chain_dto
        .soluble_core_crop
        .as_ref()
        .map_or(&[][..], |c| c.topology_spans.as_slice());
    let cropped_sec_positions = collect_selenocysteine_positions(cropped_slice, crop_s0 as u16);
    let cropped_pyl_positions = collect_pyrrolysine_positions(cropped_slice, crop_s0 as u16);
    Some(emit_cropped_core_diagnostics(
        &cropped_view,
        &cropped_crop_decision,
        cropped_biology,
        cropped_mature_view,
        cropped_protein_sol_outcome,
        CroppedDiagEmitContext {
            rec_span,
            query,
            evo_meta,
            raw_topo_spans,
            cropped_motifs: &cropped_motifs,
            cropped_nglyc: &cropped_nglyc,
            cropped_sec_positions: &cropped_sec_positions,
            cropped_pyl_positions: &cropped_pyl_positions,
            quaternary_interface_mask,
            raw_membrane_n_term_topology,
            raw_has_native_leading_sp,
            expressed_residues: expressed_poly.residues(),
        },
    ))
}

#[derive(Copy, Clone)]
struct CroppedDiagEmitContext<'a> {
    rec_span: ConstructSpan1,
    query: &'a ConstructAuditQuery<'a>,
    evo_meta: &'a ChainEvoFinalizeMeta<'a>,
    raw_topo_spans: &'a [pvault_core::biophysics::TopologySpanDto],
    cropped_motifs: &'a [StructuredLiabilityMotif],
    cropped_nglyc: &'a [ClassifiedNglycSite],
    cropped_sec_positions: &'a [ConstructPos1],
    cropped_pyl_positions: &'a [ConstructPos1],
    quaternary_interface_mask: FrameMaskRef<'a, Construct>,
    raw_membrane_n_term_topology: MembraneNTermTopology,
    raw_has_native_leading_sp: bool,
    expressed_residues: &'a [Residue],
}

fn emit_cropped_core_diagnostics(
    cropped_view: &ChainViabilityDto,
    cropped_crop_decision: &super::CropDecision,
    cropped_biology: ChainBiologyClass,
    cropped_mature_view: Option<MatureCargoView<'_>>,
    cropped_protein_sol_outcome: Option<pvault_core::biophysics::ProteinSolEvalOutcome>,
    ctx: CroppedDiagEmitContext<'_>,
) -> Vec<ConstructDiagnosticItemDto> {
    let post_sp_cys = count_secreted_lumenal_cysteines(
        cropped_mature_view,
        cropped_biology.signal_peptide,
        ctx.raw_topo_spans,
        ctx.query.intent,
        ctx.raw_membrane_n_term_topology,
    );
    let cropped_one_d_ctx = build_one_d_diagnostics_context(
        cropped_mature_view,
        cropped_biology.signal_peptide,
        ctx.query.intent,
        cropped_protein_sol_outcome,
    );
    let cropped_clade_outcome = ctx.evo_meta.clade_outcome.for_cropped_span(ctx.rec_span);
    let cropped_fitness_outcome = ctx
        .evo_meta
        .fitness_outcome
        .for_cropped_span_with_clade(ctx.rec_span, &cropped_clade_outcome);
    let cropped_surface_cys_eval = evaluate_surface_cys_for_slice(&MonomericSecretedCysSliceCtx {
        chain_dto: cropped_view,
        expressed_residues: ctx.expressed_residues,
        intent: ctx.query.intent,
        evo_meta: ctx.evo_meta,
        ig_class: cropped_biology.ig_class,
        iface_mask: ctx.quaternary_interface_mask,
        active_slice_span: Some(ctx.rec_span),
    });
    let cropped_linker_eval = LinkerEvalOutcome::from_domains_and_linkers(
        &cropped_view.domains,
        cropped_view.inter_domain_linkers.clone(),
    );
    build_single_chain_diagnostics_with_extras(
        &ChainDiagnosticsInput {
            chain: cropped_view,
            vault_name: ctx.query.vault_name,
            execution_mode: ctx.evo_meta.execution_mode,
            policy: ctx.query.policy(),
            stoichiometry: ctx.evo_meta.stoichiometry,
            ortholog_ctx: ctx.evo_meta.ortholog_ctx,
            biology: cropped_biology,
            liability_motifs: ctx.cropped_motifs,
            nglyc_sites: ctx.cropped_nglyc,
            selenocysteine_positions: ctx.cropped_sec_positions,
            raw_membrane_n_term_topology: ctx.raw_membrane_n_term_topology,
            quaternary_interface_mask: FrameMaskRef::empty(),
            post_sp_cys_count: post_sp_cys,
            clade_outcome: &cropped_clade_outcome,
            fitness_outcome: &cropped_fitness_outcome,
            pross_outcome: ctx.evo_meta.pross_outcome,
            serp_outcome: ctx.evo_meta.serp_outcome,
            surface_cys_eval: &cropped_surface_cys_eval,
            domain_completeness: ctx.evo_meta.domain_completeness,
            linker_eval: &cropped_linker_eval,
            crop_decision: cropped_crop_decision,
            one_d_ctx: cropped_one_d_ctx,
            is_cropped_slice: true,
            raw_has_native_leading_sp: ctx.raw_has_native_leading_sp,
            suite_flags: crate::diagnostics::AuditSuiteRequestFlags {
                has_batch_construct_seqs: ctx.query.batch_construct_seqs.is_some(),
                has_dms_span: ctx.query.dms_span.is_some(),
                has_explicit_parent: ctx.query.parent.is_some(),
            },
        },
        &ChainSupplementalDiagInputs {
            pyrrolysine_positions: ctx.cropped_pyl_positions,
            bayesian_evidence: super::ChainBayesianEvidence {
                sp_vs_tm1: if ctx.rec_span.start_1based() == 1 {
                    ctx.evo_meta.bayesian_evidence.sp_vs_tm1
                } else {
                    None
                },
                strongest_tm_helix: if cropped_view.tm_helices > 0 {
                    ctx.evo_meta.bayesian_evidence.strongest_tm_helix
                } else {
                    None
                },
            },
            organelle_outcome: ctx
                .evo_meta
                .organelle_outcome
                .for_cropped_span(ctx.rec_span),
        },
    )
}

fn rebase_cropped_cleavage_and_cap(
    cp: &mut CleavageMatureProfileDto,
    cap: &mut TerminalBoundaryCapAuditDto,
    offset: u16,
) {
    if offset == 0 {
        return;
    }
    let shift_span = |opt: Option<ConstructSpan1>| -> Option<ConstructSpan1> {
        opt.and_then(|s| {
            ConstructSpan1::from_raw_1based(
                s.start_1based().saturating_add(offset),
                s.end_1based().saturating_add(offset),
            )
        })
    };
    let shift_pos = |opt: Option<ConstructPos1>| -> Option<ConstructPos1> {
        opt.and_then(|p| ConstructPos1::new(p.get().saturating_add(offset)))
    };
    cp.cleavage_pos = shift_pos(cp.cleavage_pos);
    cp.c_cleavage_pos = shift_pos(cp.c_cleavage_pos);
    cp.mature_span = shift_span(cp.mature_span);
    cp.target_core_span = shift_span(cp.target_core_span);
    for tag in &mut cp.detected_tags {
        if let Some(shifted) = tag.span.checked_shift(offset) {
            tag.span = shifted;
        }
    }
    for site in &mut cp.blocked_protease_sites {
        if let Some(shifted) = site.motif_span.checked_shift(offset) {
            site.motif_span = shifted;
        }
    }
    cap.rebase_by_offset(offset);
}

pub(crate) fn filter_liability_motifs_to_bounds(
    motifs: &[StructuredLiabilityMotif],
    bounds: Option<ConstructSpan1>,
) -> Vec<StructuredLiabilityMotif> {
    let Some(core) = bounds else {
        return motifs.to_vec();
    };
    let lo = core.start_1based();
    let hi = core.end_1based();
    motifs
        .iter()
        .filter(|m| {
            m.span
                .is_none_or(|sp| sp.start_1based() >= lo && sp.end_1based() <= hi)
        })
        .cloned()
        .collect()
}

struct CroppedChainViewArgs<'a> {
    len: usize,
    bio: &'a BiophysicsSummaryDto,
    protein_sol_score: Option<f32>,
    cleavage: CleavageMatureProfileDto,
    buffer: IsoelectricBufferAuditDto,
    boundary_cap: TerminalBoundaryCapAuditDto,
    motifs: &'a [StructuredLiabilityMotif],
    surface_audit: Option<&'a ChainSurfaceAuditDto>,
}

fn build_cropped_chain_viability_view(
    base: &ChainViabilityDto,
    args: CroppedChainViewArgs<'_>,
) -> ChainViabilityDto {
    let CroppedChainViewArgs {
        len: cropped_len,
        bio: cropped_bio,
        protein_sol_score: cropped_protein_sol,
        cleavage: cropped_cp,
        buffer: cropped_buf,
        boundary_cap: cropped_cap,
        motifs: cropped_motifs,
        surface_audit: cropped_surface_audit,
    } = args;
    let Some(crop) = base.soluble_core_crop.as_ref() else {
        return base.clone();
    };
    let rec_span = crop.recommended_span;
    let (cs, ce) = rec_span.map_or((1, u16::MAX), |s| (s.start_1based(), s.end_1based()));
    let cropped_spans: Vec<TopologySpanDto> = crop
        .topology_spans
        .iter()
        .filter_map(|sp| {
            let s = sp.span.start_1based().max(cs);
            let e = sp.span.end_1based().min(ce);
            let clamped = ConstructSpan1::from_raw_1based(s, e)?;
            Some(TopologySpanDto {
                kind: sp.kind,
                span: clamped,
                peak_score: sp.peak_score,
                heptad_stutters: sp.heptad_stutters,
                oligomer_state: sp.oligomer_state,
                provenance: sp.provenance,
            })
        })
        .collect();
    let cropped_sp = base
        .signal_peptide_cleavage_pos
        .filter(|&sp| cs == 1 && sp.get() <= ce);
    let tm_cnt = cropped_spans
        .iter()
        .filter(|sp| sp.kind == TopologySpanKind::TransmembraneHelix && sp.span.len_u16() >= 15)
        .count();
    let cropped_crop_dto = SolubleCoreCropDto {
        recommended_span: rec_span,
        crop_applied: false,
        trimmed_n_term_residues: 0,
        trimmed_c_term_residues: 0,
        signal_peptide_cleavage_pos: cropped_sp,
        topology_spans: cropped_spans,
        rationale: Vec::new(),
        removed_functional_motifs: crop.removed_functional_motifs.clone(),
    };
    let cropped_longest_idr = cropped_crop_dto.max_idr_span_len();
    let mut view = base.clone();
    view.seq_len = cropped_len;
    let keep_unlocalized_curated_sp = cs == 1
        && base.has_signal_peptide
        && base.signal_peptide_provenance == Some(SignalPeptideProvenance::Curated);
    view.has_signal_peptide = cropped_sp.is_some() || keep_unlocalized_curated_sp;
    view.signal_peptide_cleavage_pos = cropped_sp;
    view.tm_helices = u8::try_from(tm_cnt).unwrap_or(u8::MAX);
    view.coiled_coils = cropped_bio.coiled_coils;
    view.longest_idr = cropped_longest_idr;
    view.max_hydro_19 = Some(cropped_bio.max_hydro_19);
    view.gravy = Some(cropped_bio.gravy);
    view.cys_count = cropped_bio.cys_count;
    view.aliphatic_index = Some(cropped_bio.aliphatic_index);
    view.net_charge_ph74 = Some(cropped_cp.expressed_charge_ph74);
    view.protein_sol_score = cropped_protein_sol;
    view.liability_motifs = cropped_motifs.iter().map(|m| m.display.clone()).collect();
    view.cleavage_profile = Some(cropped_cp);
    view.buffer_audit = Some(cropped_buf);
    view.boundary_cap_audit = Some(cropped_cap);
    view.soluble_core_crop = Some(cropped_crop_dto);
    if let Some(surf) = cropped_surface_audit {
        view.surface_audit = Some(surf.clone());
    }
    // P1-5: Domain-scoped cofactor filtering on cropped views — drop cofactors whose 3D binding
    // pocket lies completely outside `cs..=ce` (e.g., EGFR kinase `MG` on ectodomain `1..=649`).
    view.cofactors.retain(|cof| {
        cof.binding_span
            .is_none_or(|sp| sp.start_1based() <= ce && sp.end_1based() >= cs)
    });
    view.domains = view
        .domains
        .into_iter()
        .filter_map(|mut dom| {
            let s = dom.span.start_1based().max(cs);
            let e = dom.span.end_1based().min(ce);
            dom.span = ConstructSpan1::from_raw_1based(s, e)?;
            Some(dom)
        })
        .collect();
    view.template_mutations
        .retain(|m| m.pos_1based.get() >= cs && m.pos_1based.get() <= ce);
    view.putative_nglyc_positions
        .retain(|&p| p.get() >= cs && p.get() <= ce);
    view.inter_domain_linkers
        .retain(|lnk| lnk.span.start_1based() >= cs && lnk.span.end_1based() <= ce);
    view.violations.retain(|v| {
        v.query_pos_1based
            .is_none_or(|p| p.get() >= cs && p.get() <= ce)
    });
    view
}

#[cfg(test)]
mod wave3b_dssp_boundary_tests {
    use super::*;
    use crate::chain_eval::PrecomputedChainSpine;
    use crate::projection::AtomConstructProjection;
    use crate::surface_and_rescue::PrecomputedChainSpineCore;
    use pvault_core::biophysics::{BuiltInFusionTagHit, BuiltInFusionTagKind, FusionTagTerminus};
    use pvault_core::types::{CanonicalSpan0, P3dChainId, PolymerGapRun, SequenceTermini};
    use pvault_query::colabfold::ParsedFastaChain;
    use std::f32::consts::PI;
    use std::sync::Arc;

    fn parse_res(s: &str) -> Vec<Residue> {
        s.bytes().filter_map(Residue::from_ascii).collect()
    }

    fn make_polar_helix_backbone(len: usize) -> (Vec<Residue>, Vec<BackboneResidueAtoms>) {
        // Non-periodic polar/turn sequence defeats 1D `is_structured_helix_or_sheet_former` while
        // keeping Kabsch-Sander H-bond donors (no Prolines) and guaranteeing unique SW alignment.
        const ALPHABET: &[u8] = b"STDNKERQ";
        let mut state: u32 = 0x5EED_CAFE;
        let seq: Vec<Residue> = (0..len)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let idx = ((state >> 24) as usize) % ALPHABET.len();
                Residue::from_ascii(ALPHABET[idx]).expect("valid aa")
            })
            .collect();
        let deg = PI / 180.0;
        let angles = vec![(-57.0 * deg, -47.0 * deg, PI); len];
        let atoms = pvault_3d::nerf::synthesize_ideal_backbone(&seq, &angles);
        (seq, atoms)
    }

    fn make_p3d_with_quality_and_gaps(
        seq: &[Residue],
        atoms: Vec<BackboneResidueAtoms>,
        plddt: Vec<u8>,
        gap_runs: Vec<PolymerGapRun>,
    ) -> PrecomputedCluster3d {
        let mut frame0 = pvault_3d::nerf::AnchoredTorsionFrame::from_cartesian(seq, &atoms, None)
            .expect("cartesian frame");
        frame0.quality_q = plddt;
        frame0.gap_runs = gap_runs;
        PrecomputedCluster3d {
            rep_residues: seq.to_vec(),
            resolved_3d: pvault_storage::p3d::ResolvedSequenceEnsemble3D {
                source: pvault_storage::p3d::EnsembleResolutionSource::LinkedStructureVault {
                    chain_id: P3dChainId::new(0).expect("cid"),
                },
                structure_source: Some(pvault_core::types::StructureSource::AlphaFold3),
                license: None,
                chain_residues: seq.to_vec(),
                ensemble: pvault_storage::p3d::StoredEnsemble3D {
                    state0: frame0,
                    variant_deltas: Vec::new(),
                },
                states_3di: None,
                span: CanonicalSpan0::from_raw(0, u16::try_from(seq.len()).unwrap_or(u16::MAX)),
                full_chain_len: u16::try_from(seq.len()).ok(),
                termini: SequenceTermini::BOTH_INTACT,
                ref_segments: Vec::new(),
                seqres_n_lead: 0,
                seqres_c_tail: 0,
                mean_plddt: Some(90),
                mean_b_factor: None,
                resolution_angstroms: None,
                primary_accession: Some("AF-SYNTH-F1".to_owned()),
                secondary_accession: None,
                bound_cofactors: Vec::new(),
                cofactor_contact_positions: Vec::new(),
            },
            atoms0: atoms,
        }
    }

    fn make_parsed_chain(residues: Vec<Residue>) -> ParsedFastaChain {
        ParsedFastaChain {
            chain_id: 1,
            header: "TEST".to_owned(),
            raw_header: "TEST".to_owned(),
            residues,
            termini: SequenceTermini::BOTH_INTACT,
        }
    }

    fn make_spine_with_p3d(
        p3d: PrecomputedCluster3d,
        cargo_residues: &[Residue],
    ) -> PrecomputedChainSpine {
        let proj = AtomConstructProjection::build(&p3d, cargo_residues);
        let mut spine = PrecomputedChainSpine::empty_short_circuit(cargo_residues.len());
        spine.pre_resolved_3d = Some(Arc::new(p3d));
        spine.core = PrecomputedChainSpineCore {
            projection: Some(proj),
            ..PrecomputedChainSpineCore::empty_short_circuit()
        };
        spine
    }

    fn build_two_helix_domains_with_coil_linker() -> (Vec<Residue>, Vec<BackboneResidueAtoms>) {
        // Domain 1: 0..32 (polar α-helix), Coil linker: 32..40 (extended), Domain 2: 40..72 (polar α-helix).
        let (mut seq, _) = make_polar_helix_backbone(72);
        let deg = PI / 180.0;
        let mut angles = vec![(-57.0 * deg, -47.0 * deg, PI); 72];
        for a in &mut angles[32..40] {
            *a = (-140.0 * deg, 145.0 * deg, PI);
        }
        seq[32] = Residue::G;
        seq[33] = Residue::S;
        seq[34] = Residue::G;
        seq[35] = Residue::S;
        seq[36] = Residue::G;
        seq[37] = Residue::S;
        seq[38] = Residue::G;
        seq[39] = Residue::S;
        let atoms = pvault_3d::nerf::synthesize_ideal_backbone(&seq, &angles);
        (seq, atoms)
    }

    fn make_monomer_audit_input<'a>(
        expressed_chain: &'a ParsedFastaChain,
        chain: &'a ParsedFastaChain,
        query: &'a ConstructAuditQuery<'a>,
        spine: &'a PrecomputedChainSpine,
    ) -> super::super::SingleChainAuditInput<'a> {
        super::super::SingleChainAuditInput {
            idx: 0,
            execution_mode: ChainAuditExecutionMode::FullProtein,
            stoichiometry: super::super::ComplexStoichiometryKind::Monomer,
            paired_tax_ids: &[],
            expressed_chain,
            chain,
            builtin_fusion: None,
            cluster_hits: &[],
            exact_member_anchor: None,
            bundle_opt: None,
            query,
            cluster_pin: crate::ClusterPin::None,
            seeded_unique_member_sid: None,
            spine,
            is_multi_copy_expressed_class: false,
            explicit_parent: None,
        }
    }

    #[test]
    fn wave3b_dssp_detects_polar_both_termini_cut_where_1d_heuristic_misses() {
        let (tpl_seq, tpl_atoms) = make_polar_helix_backbone(60);
        let p3d = make_p3d_with_quality_and_gaps(&tpl_seq, tpl_atoms, vec![92u8; 60], Vec::new());
        let trunc_seq = tpl_seq[10..50].to_vec();
        let trunc_chain = make_parsed_chain(trunc_seq.clone());
        let spine = make_spine_with_p3d(p3d, &trunc_seq);
        let q = ConstructAuditQuery::new("");
        let input = make_monomer_audit_input(&trunc_chain, &trunc_chain, &q, &spine);
        let cp = evaluate_cleavage_and_mature_profile_with_options(
            trunc_chain.as_polypeptide_slice(),
            ConstructCompartmentIntent::Cytosolic,
            CleavageEvalOptions::default(),
        );
        let mut cap = evaluate_target_core_boundary_caps_with_reference_and_sp_clamp(
            trunc_chain.as_polypeptide_slice(),
            &cp,
            Some(&tpl_seq),
            pvault_core::biophysics::SignalPeptideOverride::Predicted,
            pvault_core::biophysics::PredictedSpClampPolicy::Unclamped,
        );
        assert!(
            !cap.cuts_structured_element,
            "1D propensity heuristic misses polar helix cut"
        );
        let mut ctx = DsspChainBoundaryCtx::try_build(&input, (0, trunc_seq.len()), None)
            .expect("valid DSSP boundary ctx");
        let ev = ctx.evaluate_slice_cuts(&DsspSliceBoundarySpec {
            raw_slice: trunc_chain.as_polypeptide_slice(),
            slice_offset0: 0,
            slice_len: trunc_seq.len(),
            slice_cleavage: &cp,
        });
        assert!(ev.n_cut.is_some() && ev.c_cut.is_some());
        assert_eq!(ev.n_cut.expect("n_cut").element, SecondaryStructure::Helix);
        assert_eq!(ev.n_cut.expect("n_cut").inward_loop_snap_1based, None);
        assert_eq!(ev.c_cut.expect("c_cut").inward_loop_snap_1based, None);
        cap.apply_dssp_3d_terminal_cuts(ev);
        assert!(cap.cuts_structured_element);
        assert!(!cap.has_actionable_snap(1, 40));
    }

    #[test]
    fn wave3b_dssp_abstains_on_low_plddt_polymer_gaps_partial_bijection_and_remote_template() {
        let (tpl_seq, tpl_atoms) = make_polar_helix_backbone(60);
        let trunc_seq = tpl_seq[10..50].to_vec();
        let trunc_chain = make_parsed_chain(trunc_seq.clone());
        let q = ConstructAuditQuery::new("");
        let cp = evaluate_cleavage_and_mature_profile_with_options(
            trunc_chain.as_polypeptide_slice(),
            ConstructCompartmentIntent::Cytosolic,
            CleavageEvalOptions::default(),
        );

        let p3d_low =
            make_p3d_with_quality_and_gaps(&tpl_seq, tpl_atoms.clone(), vec![55u8; 60], Vec::new());
        let spine_low = make_spine_with_p3d(p3d_low, &trunc_seq);
        let input_low = make_monomer_audit_input(&trunc_chain, &trunc_chain, &q, &spine_low);
        let mut ctx_low =
            DsspChainBoundaryCtx::try_build(&input_low, (0, trunc_seq.len()), None).expect("ctx");
        let ev_low = ctx_low.evaluate_slice_cuts(&DsspSliceBoundarySpec {
            raw_slice: trunc_chain.as_polypeptide_slice(),
            slice_offset0: 0,
            slice_len: trunc_seq.len(),
            slice_cleavage: &cp,
        });
        assert!(ev_low.n_cut.is_none() && ev_low.c_cut.is_none());

        let p3d_gap = make_p3d_with_quality_and_gaps(
            &tpl_seq,
            tpl_atoms.clone(),
            vec![92u8; 60],
            vec![PolymerGapRun::new(10, 2), PolymerGapRun::new(50, 2)],
        );
        let spine_gap = make_spine_with_p3d(p3d_gap, &trunc_seq);
        let input_gap = make_monomer_audit_input(&trunc_chain, &trunc_chain, &q, &spine_gap);
        let mut ctx_gap =
            DsspChainBoundaryCtx::try_build(&input_gap, (0, trunc_seq.len()), None).expect("ctx");
        let ev_gap = ctx_gap.evaluate_slice_cuts(&DsspSliceBoundarySpec {
            raw_slice: trunc_chain.as_polypeptide_slice(),
            slice_offset0: 0,
            slice_len: trunc_seq.len(),
            slice_cleavage: &cp,
        });
        assert!(ev_gap.n_cut.is_none() && ev_gap.c_cut.is_none());

        let mut p3d_mismatch =
            make_p3d_with_quality_and_gaps(&tpl_seq, tpl_atoms.clone(), vec![92u8; 60], Vec::new());
        p3d_mismatch.resolved_3d.chain_residues.clear();
        p3d_mismatch.rep_residues.extend_from_slice(&tpl_seq[..15]);
        let spine_mm = make_spine_with_p3d(p3d_mismatch, &trunc_seq);
        let input_mm = make_monomer_audit_input(&trunc_chain, &trunc_chain, &q, &spine_mm);
        assert!(
            DsspChainBoundaryCtx::try_build(&input_mm, (0, trunc_seq.len()), None).is_none(),
            "active_3d_residues.len() != atoms0.len() must fail closed"
        );

        let unrelated_chain = make_parsed_chain(vec![Residue::A; 40]);
        let p3d_rel =
            make_p3d_with_quality_and_gaps(&tpl_seq, tpl_atoms, vec![92u8; 60], Vec::new());
        let spine_rel = make_spine_with_p3d(p3d_rel, &unrelated_chain.residues);
        let input_rel =
            make_monomer_audit_input(&unrelated_chain, &unrelated_chain, &q, &spine_rel);
        assert!(
            DsspChainBoundaryCtx::try_build(&input_rel, (0, 40), None).is_none(),
            "< 40% identity template must abstain cleanly"
        );
    }

    #[test]
    fn wave3b_dssp_coil_crop_and_mbp_tev_wt_cropped_core_tag_invariance() {
        let (tpl_seq, tpl_atoms) = build_two_helix_domains_with_coil_linker();
        let p3d = make_p3d_with_quality_and_gaps(
            &tpl_seq,
            tpl_atoms.clone(),
            vec![92u8; tpl_seq.len()],
            Vec::new(),
        );
        let dom1_crop = tpl_seq[..36].to_vec();
        let dom1_chain = make_parsed_chain(dom1_crop.clone());
        let spine = make_spine_with_p3d(p3d, &dom1_crop);
        let q = ConstructAuditQuery::new("");
        let input = make_monomer_audit_input(&dom1_chain, &dom1_chain, &q, &spine);
        let cp = evaluate_cleavage_and_mature_profile_with_options(
            dom1_chain.as_polypeptide_slice(),
            ConstructCompartmentIntent::Cytosolic,
            CleavageEvalOptions::default(),
        );
        let mut ctx =
            DsspChainBoundaryCtx::try_build(&input, (0, dom1_crop.len()), None).expect("ctx");
        let ev = ctx.evaluate_slice_cuts(&DsspSliceBoundarySpec {
            raw_slice: dom1_chain.as_polypeptide_slice(),
            slice_offset0: 0,
            slice_len: dom1_crop.len(),
            slice_cleavage: &cp,
        });
        assert!(ev.n_cut.is_none() && ev.c_cut.is_none());

        let mut wt_tpl_seq = tpl_seq;
        wt_tpl_seq[10] = Residue::M;
        let p3d_wt = make_p3d_with_quality_and_gaps(
            &wt_tpl_seq,
            tpl_atoms,
            vec![92u8; wt_tpl_seq.len()],
            Vec::new(),
        );
        let mut cargo_wt = wt_tpl_seq[10..50].to_vec();
        cargo_wt.extend_from_slice(&parse_res("GGGGGGGGGG"));
        let mut expressed_wt = parse_res("MGSSHHHHHHSSGENLYFQG");
        expressed_wt.extend_from_slice(&cargo_wt);
        let exp_chain = make_parsed_chain(expressed_wt.clone());
        let cargo_chain = make_parsed_chain(cargo_wt.clone());
        let spine_wt = make_spine_with_p3d(p3d_wt, &cargo_wt);
        let mut input_wt = make_monomer_audit_input(&exp_chain, &cargo_chain, &q, &spine_wt);
        input_wt.builtin_fusion = Some(BuiltInFusionTagHit {
            kind: BuiltInFusionTagKind::Mbp,
            tag_label: "N-term MBP fusion",
            protease_label: "TEV",
            terminus: FusionTagTerminus::NTerm,
            tag_span_1based: ConstructSpan1::from_raw_1based(1, 20).expect("tag span"),
            scissile_cut_0based: 20,
            motif_recognition_end_0based: 20,
            cargo_span_1based: ConstructSpan1::from_raw_1based(
                21,
                u16::try_from(expressed_wt.len()).expect("len"),
            )
            .expect("span"),
            identity_pct: 100,
        });
        input_wt.exact_member_anchor = Some(crate::ExactMemberAnchor {
            seq_id: pvault_core::types::SeqId::new(1).expect("sid"),
            match_frame: crate::ExactMemberMatchFrame::NTermCassetteShifted,
            scope: crate::ExactAnchorClusterScope::InPrimaryCluster,
        });
        let mut ctx_wt = DsspChainBoundaryCtx::try_build(&input_wt, (20, expressed_wt.len()), None)
            .expect("wt ctx");
        let cropped_cp = CleavageMatureProfileDto {
            target_core_span: ConstructSpan1::from_raw_1based(1, 40),
            ..CleavageMatureProfileDto::default()
        };
        let ev_cropped = ctx_wt.evaluate_slice_cuts(&DsspSliceBoundarySpec {
            raw_slice: exp_chain.as_polypeptide_slice(),
            slice_offset0: 20,
            slice_len: 40,
            slice_cleavage: &cropped_cp,
        });
        assert!(ev_cropped.n_cut.is_none());
        assert!(ev_cropped.c_cut.is_some());
    }

    #[test]
    fn wave3b_dssp_wt_tev_mbp_c_fusion_cropped_core_keeps_untrimmed_c_term_exempt() {
        let (mut wt_tpl_seq, tpl_atoms) = build_two_helix_domains_with_coil_linker();
        wt_tpl_seq[10] = Residue::M;
        let mut c_fused_exp = wt_tpl_seq[10..50].to_vec();
        c_fused_exp.extend_from_slice(&parse_res("ENLYFQGGGGGGGGGG"));
        let c_exp_chain = make_parsed_chain(c_fused_exp);
        let c_cargo_chain = make_parsed_chain(wt_tpl_seq[10..50].to_vec());
        let p3d_cf = make_p3d_with_quality_and_gaps(
            &wt_tpl_seq,
            tpl_atoms,
            vec![92u8; wt_tpl_seq.len()],
            Vec::new(),
        );
        let spine_cf = make_spine_with_p3d(p3d_cf, &c_cargo_chain.residues);
        let q = ConstructAuditQuery::new("");
        let mut input_cf = make_monomer_audit_input(&c_exp_chain, &c_cargo_chain, &q, &spine_cf);
        input_cf.builtin_fusion = Some(BuiltInFusionTagHit {
            kind: BuiltInFusionTagKind::Mbp,
            tag_label: "C-term MBP fusion",
            protease_label: "TEV",
            terminus: FusionTagTerminus::CTerm,
            tag_span_1based: ConstructSpan1::from_raw_1based(41, 56).expect("tag span"),
            scissile_cut_0based: 40,
            motif_recognition_end_0based: 46,
            cargo_span_1based: ConstructSpan1::from_raw_1based(1, 40).expect("span"),
            identity_pct: 100,
        });
        input_cf.exact_member_anchor = Some(crate::ExactMemberAnchor {
            seq_id: pvault_core::types::SeqId::new(1).expect("sid"),
            match_frame: crate::ExactMemberMatchFrame::CTermCassetteStripped,
            scope: crate::ExactAnchorClusterScope::InPrimaryCluster,
        });
        let mut ctx_cf = DsspChainBoundaryCtx::try_build(&input_cf, (0, 40), None).expect("cf ctx");
        let cropped_cf_cp = CleavageMatureProfileDto {
            target_core_span: ConstructSpan1::from_raw_1based(1, 35),
            ..CleavageMatureProfileDto::default()
        };
        let ev_cf = ctx_cf.evaluate_slice_cuts(&DsspSliceBoundarySpec {
            raw_slice: c_exp_chain.as_polypeptide_slice(),
            slice_offset0: 5,
            slice_len: 35,
            slice_cleavage: &cropped_cf_cp,
        });
        assert!(ev_cf.c_cut.is_none());
        assert!(ev_cf.n_cut.is_some());
    }

    #[test]
    fn wave3b_post_snap_domak_partition_allows_adjacent_stub_and_blocks_packed_partial_crystal() {
        let (tpl_seq, mut tpl_atoms) = build_two_helix_domains_with_coil_linker();
        let dssp = compute_dssp_secondary_structure_with_gaps(&tpl_atoms, Some(&tpl_seq), &[]);
        let dom2_h_start = (32..68)
            .find(|&i| {
                dssp.states[i] == SecondaryStructure::Helix
                    && dssp.states[i + 1] == SecondaryStructure::Helix
            })
            .expect("domain 2 helix start");
        assert!(!has_post_snap_tertiary_packing(
            &tpl_atoms,
            &[],
            dom2_h_start..tpl_atoms.len(),
            0..dom2_h_start,
        ));
        let stub_seq = tpl_seq[..(dom2_h_start + 3)].to_vec();
        let p3d_stub = make_p3d_with_quality_and_gaps(
            &tpl_seq,
            tpl_atoms.clone(),
            vec![92u8; tpl_seq.len()],
            Vec::new(),
        );
        let stub_chain = make_parsed_chain(stub_seq.clone());
        let spine_stub = make_spine_with_p3d(p3d_stub, &stub_seq);
        let q = ConstructAuditQuery::new("");
        let input_stub = make_monomer_audit_input(&stub_chain, &stub_chain, &q, &spine_stub);
        let cp_stub = evaluate_cleavage_and_mature_profile_with_options(
            stub_chain.as_polypeptide_slice(),
            ConstructCompartmentIntent::Cytosolic,
            CleavageEvalOptions::default(),
        );
        let mut ctx_stub = DsspChainBoundaryCtx::try_build(&input_stub, (0, stub_seq.len()), None)
            .expect("stub ctx");
        let ev_stub = ctx_stub.evaluate_slice_cuts(&DsspSliceBoundarySpec {
            raw_slice: stub_chain.as_polypeptide_slice(),
            slice_offset0: 0,
            slice_len: stub_seq.len(),
            slice_cleavage: &cp_stub,
        });
        assert_eq!(
            ev_stub.c_cut.expect("stub C-cut").inward_loop_snap_1based,
            Some(u16::try_from(dom2_h_start).expect("pos"))
        );

        for k in 0..16 {
            let src = tpl_atoms[4 + k].ca;
            let dst_idx = dom2_h_start + 5 + k;
            if dst_idx < tpl_atoms.len() {
                let shift = [
                    src[0] + 5.0 - tpl_atoms[dst_idx].ca[0],
                    src[1] - tpl_atoms[dst_idx].ca[1],
                    src[2] - tpl_atoms[dst_idx].ca[2],
                ];
                let a = &mut tpl_atoms[dst_idx];
                for pt in [&mut a.n, &mut a.ca, &mut a.c, &mut a.o, &mut a.cb] {
                    pt[0] += shift[0];
                    pt[1] += shift[1];
                    pt[2] += shift[2];
                }
            }
        }
        assert!(has_post_snap_tertiary_packing(
            &tpl_atoms,
            &[],
            dom2_h_start..tpl_atoms.len(),
            0..dom2_h_start,
        ));
        let mut partial_seq = parse_res("GGG");
        partial_seq.extend_from_slice(&stub_seq);
        let p3d_packed = make_p3d_with_quality_and_gaps(
            &tpl_seq,
            tpl_atoms,
            vec![92u8; tpl_seq.len()],
            Vec::new(),
        );
        let partial_chain = make_parsed_chain(partial_seq.clone());
        let spine_packed = make_spine_with_p3d(p3d_packed, &partial_seq);
        let input_packed =
            make_monomer_audit_input(&partial_chain, &partial_chain, &q, &spine_packed);
        let cp_packed = evaluate_cleavage_and_mature_profile_with_options(
            partial_chain.as_polypeptide_slice(),
            ConstructCompartmentIntent::Cytosolic,
            CleavageEvalOptions::default(),
        );
        let mut ctx_packed =
            DsspChainBoundaryCtx::try_build(&input_packed, (0, partial_seq.len()), None)
                .expect("ctx");
        let ev_packed = ctx_packed.evaluate_slice_cuts(&DsspSliceBoundarySpec {
            raw_slice: partial_chain.as_polypeptide_slice(),
            slice_offset0: 0,
            slice_len: partial_seq.len(),
            slice_cleavage: &cp_packed,
        });
        assert_eq!(
            ev_packed
                .c_cut
                .expect("packed C-cut")
                .inward_loop_snap_1based,
            None
        );
    }

    fn make_finalize_meta_with_ref<'a>(
        centroid_residues: Option<&'a [Residue]>,
        clade_outcome: &'a CladeEvalOutcome,
        pross_outcome: &'a RescueTrackOutcome<
            pvault_3d::ProssRescueMutationDto,
            ProssRescueAbstention,
        >,
        serp_outcome: &'a RescueTrackOutcome<pvault_3d::SerpPatchDto, SerpRescueAbstention>,
        linker_eval: &'a LinkerEvalOutcome,
        structural_model: &'a crate::structural_model::ChainStructuralModel,
    ) -> ChainEvoFinalizeMeta<'a> {
        ChainEvoFinalizeMeta {
            execution_mode: ChainAuditExecutionMode::FullProtein,
            cleavage_opts: CleavageEvalOptions {
                sp_override: pvault_core::biophysics::SignalPeptideOverride::curated_with_end(
                    true, 25,
                ),
                ..CleavageEvalOptions::default()
            },
            builtin_fusion: None,
            cofactor_pocket_mask: &[],
            stoichiometry: ComplexStoichiometryKind::Monomer,
            has_shared_3d_co_complex: false,
            ortholog_ctx: OrthologComplexContext::MonomerOrHomomer,
            crop_abstention_reason: None,
            centroid_residues,
            clade_profile: None,
            aligned_query_cols: None,
            clade_outcome,
            fitness_outcome: &crate::chain_eval::FitnessEvalOutcome::NotApplicable,
            pross_outcome,
            serp_outcome,
            domain_completeness: DomainCompleteness::NotApplicable,
            linker_eval,
            raw_non_titratable_cys_masked: 0,
            cropped_non_titratable_cys_masked: 0,
            raw_tail_exposed_free_cysteines: &[],
            raw_tail_buried_free_cysteines_count: 0,
            putative_lowres_conserved_disulfides: &[],
            structural_model,
            liability_motifs: &[],
            biology: ChainBiologyClass::default(),
            copy_stoichiometry: crate::chain_eval::ChainCopyStoichiometry::SingleCopy,
            bayesian_evidence: crate::chain_eval::ChainBayesianEvidence::default(),
            organelle_outcome: crate::chain_eval::OrganelleTargetingOutcome::NotApplicable,
        }
    }

    #[test]
    fn post_crop_cap_parity_matches_standalone_full_length_audit_on_gpx4_and_met1_crop() {
        // Human GPX4 (P36969, 197 aa): N-term 1..=25 (SP/MTS) + mature/cytosolic 26..=197 ending `...HYF`.
        let gpx4_full = parse_res(concat!(
            "MSLGRLCRLLKPALLCGALAAPGLAGTMCASRDDWRCARSMHEFSAKDIDGHMVNLDKYR",
            "GFVCIVTNVASQCGKTEVNYTQLVDLHARYAECGLRILAFPCNQFGKQEPGSNEEIKEFA",
            "AGYNVKFDMFSKICVNGDDAHPLWKWMKIQPKGKGILGNAIKWNFTKFLIDKNGCVVKRY",
            "GPMEEPLVIEKDLPHYF"
        ));
        assert_eq!(gpx4_full.len(), 197);
        let raw_slice = PolypeptideSlice::full_length(&gpx4_full);
        let clade = CladeEvalOutcome::NoCluster;
        let pross = RescueTrackOutcome::NotRequested;
        let serp = RescueTrackOutcome::NotRequested;
        let linker = LinkerEvalOutcome::Unannotated;
        let empty_model = crate::structural_model::ChainStructuralModel::default();
        let meta = make_finalize_meta_with_ref(
            Some(&gpx4_full),
            &clade,
            &pross,
            &serp,
            &linker,
            &empty_model,
        );
        let (_, post_crop_cap) = evaluate_cropped_cleavage_and_dssp_cap(
            raw_slice,
            raw_slice.subslice(25..197).expect("26..=197"),
            (25, 197),
            ConstructCompartmentIntent::Cytosolic,
            &meta,
            0,
            None,
        );
        let standalone_poly = PolypeptideSlice::full_length(&gpx4_full[25..197]);
        let standalone_cp = evaluate_cleavage_and_mature_profile_with_options(
            standalone_poly,
            ConstructCompartmentIntent::Cytosolic,
            CleavageEvalOptions::default(),
        );
        let standalone_cap = evaluate_target_core_boundary_caps_with_reference_and_sp_clamp(
            standalone_poly,
            &standalone_cp,
            Some(&gpx4_full),
            pvault_core::biophysics::SignalPeptideOverride::Predicted,
            pvault_core::biophysics::PredictedSpClampPolicy::Unclamped,
        );
        assert!(!post_crop_cap.has_cap_defect() && !standalone_cap.has_cap_defect());

        // Met1-initiated cropped core (`27..=197`, starting `MCAS...`) against an N-extended
        // reference (`L*26` before `MCAS`): `is_native_met1_initiator` parity prevents false N-cut.
        let mut ext_ref = parse_res("LLLLLLLLLLLLLLLLLLLLLLLLLL");
        ext_ref.extend_from_slice(&gpx4_full[26..197]);
        let met_meta = make_finalize_meta_with_ref(
            Some(&ext_ref),
            &clade,
            &pross,
            &serp,
            &linker,
            &empty_model,
        );
        let (_, post_met_cap) = evaluate_cropped_cleavage_and_dssp_cap(
            raw_slice,
            raw_slice.subslice(26..197).expect("27..=197"),
            (26, 197),
            ConstructCompartmentIntent::Cytosolic,
            &met_meta,
            0,
            None,
        );
        let standalone_met_poly = PolypeptideSlice::full_length(&gpx4_full[26..197]);
        let standalone_met_cp = evaluate_cleavage_and_mature_profile_with_options(
            standalone_met_poly,
            ConstructCompartmentIntent::Cytosolic,
            CleavageEvalOptions::default(),
        );
        let standalone_met_cap = evaluate_target_core_boundary_caps_with_reference_and_sp_clamp(
            standalone_met_poly,
            &standalone_met_cp,
            Some(&ext_ref),
            pvault_core::biophysics::SignalPeptideOverride::Predicted,
            pvault_core::biophysics::PredictedSpClampPolicy::Unclamped,
        );
        assert!(!post_met_cap.has_cap_defect() && !standalone_met_cap.has_cap_defect());
    }
}
