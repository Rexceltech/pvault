//! Chain Buffer Audits, 3D Surface/Rescue Finalization, and Cropped-Core Diagnostic Views.

use super::ChainViabilityBuildParts;
use super::biology::{ChainBiologyClass, TractHazards};
use super::frames::{ExpressedPolypeptide, MatureCargoView};
use super::motifs::{
    ClassifiedNglycSite, StructuredLiabilityMotif, is_position_lumenal_extracellular,
};
use super::outcomes::{
    LinkerEvalOutcome, SurfaceCysEval, UnmodeledSecretedCysGuard, materialize_construct_rescue_dto,
};
use crate::ChainEvaluatedSummary;
use crate::diagnostics::{
    AuditedSlice, ChainTwoSliceDiagnostics, DiagnosticSink, OneDDiagnosticsContext, SliceKind,
    SpCleavedCysAdjustment, emit_slice_diagnostics, is_cytosolic_n_degron_skipped,
    resolve_active_idr_window,
};
use crate::dto::{ChainSurfaceAuditDto, ChainViabilityDto};
use crate::multimer::count_oxidizing_3d_disulfides;
use crate::structural_model::ChainStructuralModel;
use crate::variants::{
    VariantProtectedCys, VariantSynthesisContext, synthesize_variant_panel_with_protected_cys,
};
use pvault_3d::dssp::{DsspAssignment, compute_dssp_secondary_structure_with_gaps};
use pvault_3d::nerf::{BackboneResidueAtoms, PEPTIDE_BREAK_C_N_DIST_SQ_MAX};
use pvault_3d::state3di::{CA_BLOCK_LEN, CaBlockAabb};
use pvault_3d::{PerResidue3dQuality, compute_experimental_bfactor_z_scores};
use pvault_core::biophysics::{
    AaComposition, BiophysicsSummaryDto, BuiltInFusionTagHit, CleavageEvalOptions,
    CleavageMatureProfileDto, ConstructCompartmentIntent, ConstructPreFlightStatus,
    DetectedTerminalTagDto, DsspTerminalCutEvidence, DsspTerminusCut, ExtremeCTagPolicy,
    FusionTagTerminus, IsoelectricBufferAuditDto, MIN_MATURE_CORE_LEN, MembraneNTermTopology,
    ProteinSolEvalOutcome, SolubleCoreCropDto, TagTerminus, TerminalBoundaryCapAuditDto,
    TopologySpanDto, TopologySpanKind, evaluate_cleavage_and_mature_profile_with_options,
    evaluate_isoelectric_buffer_audit_with_masked_cys, evaluate_n_degron_audit,
    evaluate_protein_sol_with_seg_gate,
    evaluate_target_core_boundary_caps_with_reference_and_sp_clamp, find_longest_poly_gln_tract,
};
use pvault_core::types::{
    Construct, ConstructPos1, ConstructSpan1, FrameMaskRef, PolymerGapRun, PolypeptideSlice,
    Residue, SecondaryStructure, canonicalize_polymer_gap_runs, has_gap_run_at_slice,
    polymer_sep_slice,
};
use pvault_query::service::discovery::PrecomputedCluster3d;
use std::borrow::Cow;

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
    let (mature_titratable, _) =
        mature_comp.without_titratable_cys(cleavage_opts.non_titratable_cys_masked);
    cp.mature_len = mature_slice.len() as u16;
    cp.mature_mw_da = round_2dp(mature_comp.molecular_weight_da());
    cp.mature_pi = round_2dp(mature_titratable.isoelectric_point());
    cp.mature_charge_ph74 = round_2dp(mature_titratable.net_charge_at_ph_f64(7.40) as f32);
    let mature_proven_pairs = match cleavage_opts.disulfide_redox {
        pvault_core::biophysics::CleavageDisulfideRedoxPolicy::DefaultByIntent => None,
        pvault_core::biophysics::CleavageDisulfideRedoxPolicy::Proven3d {
            mature_pairs, ..
        } => Some(mature_pairs),
    };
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
    cp.mature_n_degron = Some(evaluate_n_degron_audit(mature_slice));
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
    let poly_gln_amyloid_span = mature_view.and_then(|view| {
        let local_span = find_longest_poly_gln_tract(view.residues())?;
        let offset = view.expressed_span().start_1based().saturating_sub(1);
        local_span.checked_shift(offset)
    });
    let aromatic_homopolymer_span = mature_view.and_then(|view| {
        let local_span = find_extreme_aromatic_homopolymer_tract(view.residues())?;
        let offset = view.expressed_span().start_1based().saturating_sub(1);
        local_span.checked_shift(offset)
    });
    OneDDiagnosticsContext {
        mature_post_sp_gravy,
        mature_post_sp_len,
        protein_sol_outcome,
        tract_hazards: TractHazards {
            poly_gln_span: poly_gln_amyloid_span,
            aromatic_run_span: aromatic_homopolymer_span,
        },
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
/// High-identity template floor (`>= 85%`) required for `ExcisedPackedTerminalSse` detection (`INV-3`).
const EXCISED_TERMINAL_SSE_MIN_TEMPLATE_ID_PCT: usize = 85;
/// Maximum outward atom walk (`<= 30 aa`) and consecutive non-SSE loop gap (`<= 10 aa`) for
/// `ExcisedPackedTerminalSse` (`INV-3`).
const MAX_EXCISED_TERMINAL_SSE_WINDOW: usize = 30;
const MAX_EXCISED_SSE_LOOP_GAP_AA: usize = 10;
const EXCISED_TERMINAL_SSE_MIN_ELEMENT_LEN: usize = 4;
const EXCISED_TERMINAL_SSE_MIN_SS_RESIDUES: usize = 6;
/// Siddiqui & Barton (1995) minimum autonomous domain size (`40` globular atoms) for the
/// partition-homogeneous `N_AB(E, B) > N_AA(E, E)` guard (`INV-3`).
const MIN_AUTONOMOUS_FLANK_GLOBULE_ATOMS: usize = 40;
/// Minimum genuinely aligned residues (`>= 15`) inside a chimeric `PV3DREF1` segment (`INV-3`).
const CHIMERIC_REF_SEG_MIN_ALIGNED_AA: usize = 15;
/// Post-snap DOMAK $N_{AB}(\text{ref\_snap})$ tertiary $C_\alpha$ contact count cap (`10`),
/// squared distance cutoff (`8.0^2 = 64.0 Å²`), and gap-aware polymer separation (`>= 6`)
/// (`INV-W3B-DSSP-NO-HALF-FOLD-SNAP-2`).
const SEVERED_FOLD_TERTIARY_CONTACT_CAP: usize = 10;
const SEVERED_FOLD_CA_CUTOFF_SQ_A2: f32 = 8.0 * 8.0;
const SEVERED_FOLD_MIN_POLYMER_SEP: usize = 6;
const MAX_DSSP_INWARD_STUB_SNAP_AA: usize = 4;

/// Closed 1-byte classification of N-terminal boundary anchor resolution (`INV-3`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
enum TerminusAnchorKind {
    DirectBoundary = 1,
    SyntheticInitiatorMetOffset = 2,
}

impl TerminusAnchorKind {
    #[inline]
    const fn residue_offset(self) -> usize {
        match self {
            Self::DirectBoundary => 0,
            Self::SyntheticInitiatorMetOffset => 1,
        }
    }
}

const _: () = assert!(core::mem::size_of::<TerminusAnchorKind>() == 1);
const _: () = assert!(core::mem::size_of::<Option<TerminusAnchorKind>>() == 1);

/// Closed 1-byte classification of 3D Kabsch–Sander DSSP terminal severance (`INV-3`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
enum TerminalDsspCutKind {
    MidElementCut = 1,
    ExcisedPackedTerminalSse = 2,
}

const _: () = assert!(core::mem::size_of::<TerminalDsspCutKind>() == 1);
const _: () = assert!(core::mem::size_of::<Option<TerminalDsspCutKind>>() == 1);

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
    let has_tags = !cleavage.detected_tags.is_empty() || cleavage.has_any_protease_site();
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

pub(crate) fn has_post_snap_tertiary_packing(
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

/// Counts unordered non-local $C_\alpha$ contacts (`<= 8.0 Å`, `polymer_sep >= 6`) between atom
/// indices `left_indices` and `core_range`, accelerated by [`CaBlockAabb`] (`INV-3`).
fn count_unordered_contacts_to_core_range(
    atoms: &[BackboneResidueAtoms],
    canon_gaps: &[PolymerGapRun],
    left_indices: &[usize],
    core_range: core::ops::Range<usize>,
) -> usize {
    let core_lo = core_range.start.min(atoms.len());
    let core_hi = core_range.end.min(atoms.len());
    if left_indices.is_empty() || core_lo >= core_hi {
        return 0;
    }
    let core_blocks = CaBlockAabb::from_points_with(&atoms[core_lo..core_hi], |a| a.ca);
    let mut contacts = 0usize;
    for &i in left_indices {
        let Some(atom_i) = atoms.get(i) else {
            continue;
        };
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
                }
            }
        }
    }
    contacts
}

/// Counts canonical Siddiqui & Barton (1995) unordered internal non-local $C_\alpha$ pairs
/// (`i < j` strictly inside `flank_indices`, `<= 8.0 Å`, `polymer_sep >= 6`) with `CaBlockAabb`
/// pruning and immediate early exit as soon as `contacts >= stop_at` (`INV-3`).
fn count_unordered_internal_contacts_capped(
    atoms: &[BackboneResidueAtoms],
    canon_gaps: &[PolymerGapRun],
    flank_indices: &[usize],
    stop_at: usize,
) -> usize {
    if stop_at == 0 || flank_indices.len() < 2 {
        return 0;
    }
    let flank_blocks = CaBlockAabb::from_points_with(flank_indices, |&idx| atoms[idx].ca);
    let mut contacts = 0usize;
    for (pos_a, &idx_a) in flank_indices.iter().enumerate() {
        let ca_a = atoms[idx_a].ca;
        if !is_finite_xyz(ca_a) {
            continue;
        }
        let start_block = (pos_a + 1) / CA_BLOCK_LEN;
        for (b_idx, block) in flank_blocks.iter().enumerate().skip(start_block) {
            if block.min_dist_sq_to_point(ca_a) >= SEVERED_FOLD_CA_CUTOFF_SQ_A2 {
                continue;
            }
            let b_lo = (b_idx * CA_BLOCK_LEN).max(pos_a + 1);
            let b_hi = ((b_idx + 1) * CA_BLOCK_LEN).min(flank_indices.len());
            for &idx_b in &flank_indices[b_lo..b_hi] {
                let ca_b = atoms[idx_b].ca;
                if !is_finite_xyz(ca_b) {
                    continue;
                }
                if polymer_sep_slice(canon_gaps, idx_a, idx_b) >= SEVERED_FOLD_MIN_POLYMER_SEP
                    && xyz_dist_sq(ca_a, ca_b) < SEVERED_FOLD_CA_CUTOFF_SQ_A2
                {
                    contacts += 1;
                    if contacts >= stop_at {
                        return contacts;
                    }
                }
            }
        }
    }
    contacts
}

/// Classifies a chimeric `PV3DREF1` template boundary (`INV-P1-3-TERMINUS-RELATION`, `INV-3`),
/// requiring BOTH shared `ref_accession` across `(term_atom, adj_atom)` AND genuine query alignment
/// (`>= 15` mapped residues, `>= 40%` exact identity) inside that `ref_accession` so `1..=14 aa`
/// terminal alignment spillover into a foreign fusion chaperone (`8G3S_A`, `3OSQ_A`, `5H7N_A`) is
/// classified as `HeterologousFusionSegment`. Returns `None` on linear templates.
fn classify_chimeric_terminus_relation(
    ref_segments: &[pvault_core::types::RawRefSeqSegment],
    proj: &crate::projection::AtomConstructProjection,
    active_res: &[Residue],
    cargo_residues: &[Residue],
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
    if adj_seg.ref_accession != term_seg.ref_accession {
        return Some(TemplateTerminusRelation::HeterologousFusionSegment);
    }
    let mut mapped_in_acc = 0usize;
    let mut exact_in_acc = 0usize;
    for seg in ref_segments {
        if seg.ref_accession != term_seg.ref_accession {
            continue;
        }
        let s = usize::from(seg.chain_atom_start).min(active_res.len());
        let e = usize::from(seg.chain_atom_end).min(active_res.len());
        for (a_idx, &a_res) in active_res.iter().enumerate().take(e).skip(s) {
            if let Some(q0) = proj.atom_to_construct_usize(a_idx)
                && let Some(&q_res) = cargo_residues.get(q0)
            {
                mapped_in_acc += 1;
                if a_res == q_res {
                    exact_in_acc += 1;
                }
            }
        }
    }
    if mapped_in_acc >= CHIMERIC_REF_SEG_MIN_ALIGNED_AA
        && exact_in_acc.saturating_mul(5) >= mapped_in_acc.saturating_mul(2)
    {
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
    cargo_residues: &'a [Residue],
    cargo_offset0: usize,
    is_exact_member: bool,
    is_high_identity_template: bool,
    raw_core_s0: usize,
    raw_core_e0: usize,
    canon_gaps: Cow<'a, [PolymerGapRun]>,
    quality: PerResidue3dQuality<'a>,
    exp_z: Option<Vec<f32>>,
    dssp_cache: Option<DsspAssignment>,
}

pub(crate) struct DsspSliceBoundarySpec<'a> {
    pub(crate) raw_slice: PolypeptideSlice<'a>,
    pub(crate) slice_offset0: usize,
    pub(crate) slice_len: usize,
    pub(crate) slice_cleavage: &'a CleavageMatureProfileDto,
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
    pub(crate) fn try_build(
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
        let is_high_identity_template = cov.exact_matches.saturating_mul(100)
            >= cov
                .aligned_pairs
                .saturating_mul(EXCISED_TERMINAL_SSE_MIN_TEMPLATE_ID_PCT);
        Some(Self {
            p3d,
            proj,
            afdb_ref,
            vault_ref,
            cargo_residues,
            cargo_offset0,
            is_exact_member: input.exact_member_anchor.is_some(),
            is_high_identity_template,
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
                self.proj,
                self.p3d.active_3d_residues(),
                self.cargo_residues,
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

    /// Resolves the N-terminal aligned template anchor, tolerating a 1-residue synthetic initiator
    /// `Met` offset when `cargo[core_n_cargo0] == M` is unaligned or mismatches the template (`INV-3`).
    fn resolve_n_boundary_anchor(
        &self,
        core_n_cargo0: usize,
    ) -> Option<(usize, usize, TerminusAnchorKind)> {
        let active_res = self.p3d.active_3d_residues();
        let atoms_len = self.p3d.atoms0.len();
        let direct = self.proj.construct_to_atom_usize(core_n_cargo0);
        let needs_met_offset = self.cargo_residues.get(core_n_cargo0) == Some(&Residue::M)
            && direct.is_none_or(|a| active_res.get(a) != Some(&Residue::M));
        if needs_met_offset
            && let Some(next_c0) = core_n_cargo0.checked_add(1)
            && let Some(ref_n0) = self.proj.construct_to_atom_usize(next_c0)
            && ref_n0 > 0
            && ref_n0 < atoms_len
            && self.proj.construct_to_atom_usize(next_c0.checked_add(1)?) == Some(ref_n0 + 1)
        {
            return Some((
                next_c0,
                ref_n0,
                TerminusAnchorKind::SyntheticInitiatorMetOffset,
            ));
        }
        let ref_n0 = direct?;
        if ref_n0 == 0 || ref_n0 >= atoms_len {
            return None;
        }
        let next_mapped = self
            .proj
            .construct_to_atom_usize(core_n_cargo0.checked_add(1)?)?;
        (next_mapped == ref_n0 + 1).then_some((
            core_n_cargo0,
            ref_n0,
            TerminusAnchorKind::DirectBoundary,
        ))
    }

    fn resolve_c_boundary_anchor(&self, core_c_cargo0: usize) -> Option<usize> {
        let ref_c0 = self.proj.construct_to_atom_usize(core_c_cargo0)?;
        if ref_c0 + 1 >= self.p3d.atoms0.len() {
            return None;
        }
        let prev_mapped = self
            .proj
            .construct_to_atom_usize(core_c_cargo0.checked_sub(1)?)?;
        (prev_mapped + 1 == ref_c0).then_some(ref_c0)
    }

    fn is_mid_element_n_eligible(&self, ref_n0: usize) -> bool {
        if !has_backbone_peptide_continuity(&self.p3d.atoms0, self.canon_gaps.as_ref(), ref_n0) {
            return false;
        }
        let ez = self.exp_z.as_deref();
        self.quality.is_globular_structured_at(ez, ref_n0 - 1)
            && self.quality.is_globular_structured_at(ez, ref_n0)
    }

    fn is_mid_element_c_eligible(&self, ref_c0: usize) -> bool {
        if !has_backbone_peptide_continuity(&self.p3d.atoms0, self.canon_gaps.as_ref(), ref_c0 + 1)
        {
            return false;
        }
        let ez = self.exp_z.as_deref();
        self.quality.is_globular_structured_at(ez, ref_c0)
            && self.quality.is_globular_structured_at(ez, ref_c0 + 1)
    }

    fn ref_accession_at_atom(&self, atom_idx: usize) -> Option<[u8; 16]> {
        self.p3d
            .resolved_3d
            .ref_segments
            .iter()
            .find(|seg| {
                atom_idx >= usize::from(seg.chain_atom_start)
                    && atom_idx < usize::from(seg.chain_atom_end)
            })
            .map(|seg| seg.ref_accession)
    }

    /// Detects an excised packed terminal DSSP `Helix`/`Sheet` element outside `ref_bound` on a
    /// high-identity template using decoupled loop-boundary continuity and the partition-homogeneous
    /// Siddiqui–Barton autonomous-domain guard (`INV-3`, `INV-P1-5-TERMINAL-EXCISED-SSE`).
    fn detect_excised_packed_terminal_sse(
        &self,
        dssp: &DsspAssignment,
        is_c_term: bool,
        ref_bound: usize,
        core_atom_bounds: (usize, usize),
    ) -> Option<SecondaryStructure> {
        if !self.is_high_identity_template {
            return None;
        }
        let atoms = &self.p3d.atoms0;
        let gaps = self.canon_gaps.as_ref();
        let ez = self.exp_z.as_deref();
        let has_ref_segs = !self.p3d.resolved_3d.ref_segments.is_empty();
        let anchor_acc = has_ref_segs
            .then(|| self.ref_accession_at_atom(ref_bound))
            .flatten();
        if has_ref_segs && anchor_acc.is_none() {
            return None;
        }
        let same_ref_seg = |atom_idx: usize| -> bool {
            !has_ref_segs || self.ref_accession_at_atom(atom_idx) == anchor_acc
        };

        // Step 1: Outward <= 30-atom walk S collecting contiguous globular DSSP Helix/Sheet atoms.
        let mut sse_atoms: Vec<usize> = Vec::with_capacity(MAX_EXCISED_TERMINAL_SSE_WINDOW);
        let mut cur_run = 0usize;
        let mut max_run = 0usize;
        let mut consec_non_sse = 0usize;
        let mut helix_cnt = 0usize;
        let mut sheet_cnt = 0usize;
        for step in 1..=MAX_EXCISED_TERMINAL_SSE_WINDOW {
            let (atom_idx, right_peptide_idx) = if is_c_term {
                let idx = ref_bound.checked_add(step)?;
                if idx >= atoms.len() {
                    break;
                }
                (idx, idx)
            } else {
                let Some(idx) = ref_bound.checked_sub(step) else {
                    break;
                };
                (idx, idx + 1)
            };
            if !has_backbone_peptide_continuity(atoms, gaps, right_peptide_idx)
                || !same_ref_seg(atom_idx)
            {
                break;
            }
            let ss = dssp
                .states
                .get(atom_idx)
                .copied()
                .unwrap_or(SecondaryStructure::Loop);
            if self.quality.is_globular_structured_at(ez, atom_idx)
                && matches!(ss, SecondaryStructure::Helix | SecondaryStructure::Sheet)
            {
                sse_atoms.push(atom_idx);
                cur_run += 1;
                max_run = max_run.max(cur_run);
                consec_non_sse = 0;
                if ss == SecondaryStructure::Helix {
                    helix_cnt += 1;
                } else {
                    sheet_cnt += 1;
                }
            } else {
                cur_run = 0;
                consec_non_sse += 1;
                if consec_non_sse > MAX_EXCISED_SSE_LOOP_GAP_AA {
                    break;
                }
            }
        }
        if max_run < EXCISED_TERMINAL_SSE_MIN_ELEMENT_LEN
            || sse_atoms.len() < EXCISED_TERMINAL_SSE_MIN_SS_RESIDUES
        {
            return None;
        }
        let core_range = if is_c_term {
            core_atom_bounds.0..(ref_bound + 1)
        } else {
            ref_bound..(core_atom_bounds.1 + 1)
        };
        let local_sse_ext_contacts =
            count_unordered_contacts_to_core_range(atoms, gaps, &sse_atoms, core_range.clone());
        if local_sse_ext_contacts < SEVERED_FOLD_TERTIARY_CONTACT_CAP {
            return None;
        }

        if !self.excised_flank_passes_siddiqui_barton_guard(
            is_c_term, ref_bound, anchor_acc, core_range,
        ) {
            return None;
        }

        Some(if sheet_cnt >= helix_cnt {
            SecondaryStructure::Sheet
        } else {
            SecondaryStructure::Helix
        })
    }

    /// Step 2 of `INV-P1-5-TERMINAL-EXCISED-SSE`: partition-homogeneous Siddiqui–Barton (1995)
    /// autonomous-domain guard on the full same-`PV3DREF1`-segment excised flank `E`.
    /// Short-circuits immediately (`true`) when `excised_globular_count(E) < 40`, and otherwise
    /// requires `N_AB(E, B) > N_AA(E, E)` using canonical unordered internal pairs (`i < j`).
    fn excised_flank_passes_siddiqui_barton_guard(
        &self,
        is_c_term: bool,
        ref_bound: usize,
        anchor_acc: Option<[u8; 16]>,
        core_range: std::ops::Range<usize>,
    ) -> bool {
        let atoms = &self.p3d.atoms0;
        let gaps = self.canon_gaps.as_ref();
        let ez = self.exp_z.as_deref();
        let has_ref_segs = !self.p3d.resolved_3d.ref_segments.is_empty();
        let same_ref_seg = |atom_idx: usize| -> bool {
            !has_ref_segs || self.ref_accession_at_atom(atom_idx) == anchor_acc
        };
        let mut flank_glob: Vec<usize> = Vec::new();
        if is_c_term {
            for atom_idx in (ref_bound + 1)..atoms.len() {
                if !same_ref_seg(atom_idx) {
                    break;
                }
                if self.quality.is_globular_structured_at(ez, atom_idx) {
                    flank_glob.push(atom_idx);
                }
            }
        } else {
            for atom_idx in (0..ref_bound).rev() {
                if !same_ref_seg(atom_idx) {
                    break;
                }
                if self.quality.is_globular_structured_at(ez, atom_idx) {
                    flank_glob.push(atom_idx);
                }
            }
            flank_glob.reverse();
        }
        if flank_glob.len() < MIN_AUTONOMOUS_FLANK_GLOBULE_ATOMS {
            return true;
        }
        let flank_ext_contacts =
            count_unordered_contacts_to_core_range(atoms, gaps, &flank_glob, core_range);
        let flank_int_contacts =
            count_unordered_internal_contacts_capped(atoms, gaps, &flank_glob, flank_ext_contacts);
        flank_ext_contacts > flank_int_contacts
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
        n_elem: Option<(usize, SecondaryStructure, TerminusAnchorKind)>,
        c_elem: Option<(usize, SecondaryStructure)>,
        cargo_bounds: (Option<usize>, Option<usize>),
        local_bounds: (u16, u16, usize),
    ) -> (Option<u16>, Option<u16>) {
        let (local_eval_s1, local_eval_e1, core_len) = local_bounds;
        match (n_elem, c_elem, cargo_bounds.0, cargo_bounds.1) {
            (Some((ref_n0, _, anchor_kind)), None, Some(cn0), Some(cc0)) if cn0 <= cc0 => {
                let met_offset = anchor_kind.residue_offset();
                let snap_anchor_s1 =
                    local_eval_s1.saturating_add(u16::try_from(met_offset).unwrap_or(0));
                let snap_core_len = core_len.saturating_sub(met_offset);
                (
                    self.find_single_terminus_inward_snap(
                        dssp,
                        SingleTerminusSnapCandidate::NTerminus {
                            core_n_cargo0: cn0,
                            core_c_cargo0: cc0,
                            ref_n0,
                            local_eval_s1: snap_anchor_s1,
                            core_len: snap_core_len,
                        },
                    ),
                    None,
                )
            }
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
    ) -> SliceCutAnchors {
        let (eval_core_s0, eval_core_e0) = eval_core_bounds;
        let bio_n_uncropped =
            spec.raw_slice.termini().has_intact_n_term() && eval_core_s0 <= self.raw_core_s0;
        let bio_c_uncropped =
            spec.raw_slice.termini().has_intact_c_term() && eval_core_e0 >= self.raw_core_e0;
        let local_core_s0 = eval_core_s0.saturating_sub(spec.slice_offset0);
        let is_native_sp_junction = bio_n_uncropped
            && pvault_core::biophysics::is_native_secreted_sp_junction(
                spec.slice_cleavage,
                local_core_s0,
            );
        let n_exempt = is_native_sp_junction || (self.is_exact_member && bio_n_uncropped);
        let c_exempt = self.is_exact_member && bio_c_uncropped;

        let cargo_len = self.cargo_residues.len();
        let core_n_cargo0 = eval_core_s0
            .checked_sub(self.cargo_offset0)
            .filter(|&i| i < cargo_len);
        let core_c_cargo0 = eval_core_e0
            .checked_sub(1)
            .and_then(|e| e.checked_sub(self.cargo_offset0))
            .filter(|&i| i < cargo_len);
        let eval_core_slice = spec
            .raw_slice
            .residues()
            .get(eval_core_s0..eval_core_e0)
            .unwrap_or(&[]);
        let n_resolved = (!n_exempt)
            .then(|| core_n_cargo0.and_then(|n0| self.resolve_n_boundary_anchor(n0)))
            .flatten()
            .filter(|&(_, ref_n0, _)| {
                self.classify_terminus_relation(
                    false,
                    bio_n_uncropped,
                    eval_core_slice,
                    ref_n0,
                    ref_n0 - 1,
                ) == TemplateTerminusRelation::IntraDomainTruncation
            });
        let c_cand = (!c_exempt)
            .then(|| core_c_cargo0.and_then(|c0| self.resolve_c_boundary_anchor(c0)))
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
        SliceCutAnchors {
            core_n_cargo0: n_resolved.map(|(c0, _, _)| c0).or(core_n_cargo0),
            core_c_cargo0,
            n_cand: n_resolved.map(|(_, ref_n0, kind)| (ref_n0, kind)),
            c_cand,
        }
    }

    pub(crate) fn evaluate_slice_cuts(
        &mut self,
        spec: &DsspSliceBoundarySpec<'_>,
    ) -> DsspTerminalCutEvidence {
        let (local_core_s0, local_core_e0) =
            resolve_target_core_bounds_0based(spec.slice_len, spec.slice_cleavage);
        let core_len = local_core_e0.saturating_sub(local_core_s0);
        if core_len < MIN_MATURE_CORE_LEN {
            return DsspTerminalCutEvidence::default();
        }
        let eval_core_s0 = spec.slice_offset0.saturating_add(local_core_s0);
        let eval_core_e0 = spec.slice_offset0.saturating_add(local_core_e0);
        let anchors = self.resolve_slice_cut_candidates(spec, (eval_core_s0, eval_core_e0));
        if anchors.n_cand.is_none() && anchors.c_cand.is_none() {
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
        let core_atom_bounds = anchors
            .core_n_cargo0
            .zip(anchors.core_c_cargo0)
            .filter(|&(n0, c0)| n0 <= c0)
            .and_then(|(n0, c0)| self.mapped_core_atom_extrema(n0, c0));

        let n_cut = anchors.n_cand.and_then(|(ref_n0, anchor_kind)| {
            if self.is_mid_element_n_eligible(ref_n0)
                && let (Some(prev), Some(curr)) = (
                    dssp.states.get(ref_n0 - 1).copied(),
                    dssp.states.get(ref_n0).copied(),
                )
                && let Some(el) = same_structured_dssp_element(prev, curr)
            {
                return Some((ref_n0, el, TerminalDsspCutKind::MidElementCut, anchor_kind));
            }
            let bounds = core_atom_bounds?;
            self.detect_excised_packed_terminal_sse(dssp, false, ref_n0, bounds)
                .map(|el| {
                    (
                        ref_n0,
                        el,
                        TerminalDsspCutKind::ExcisedPackedTerminalSse,
                        anchor_kind,
                    )
                })
        });
        let c_cut = anchors.c_cand.and_then(|ref_c0| {
            if self.is_mid_element_c_eligible(ref_c0)
                && let (Some(curr), Some(next)) = (
                    dssp.states.get(ref_c0).copied(),
                    dssp.states.get(ref_c0 + 1).copied(),
                )
                && let Some(el) = same_structured_dssp_element(curr, next)
            {
                return Some((ref_c0, el, TerminalDsspCutKind::MidElementCut));
            }
            let bounds = core_atom_bounds?;
            self.detect_excised_packed_terminal_sse(dssp, true, ref_c0, bounds)
                .map(|el| (ref_c0, el, TerminalDsspCutKind::ExcisedPackedTerminalSse))
        });
        if n_cut.is_none() && c_cut.is_none() {
            return DsspTerminalCutEvidence::default();
        }

        let local_eval_s1 = u16::try_from(local_core_s0.saturating_add(1)).unwrap_or(u16::MAX);
        let local_eval_e1 = u16::try_from(local_core_e0).unwrap_or(u16::MAX);
        // Only single-terminus `MidElementCut` defects are eligible for inward loop snapping;
        // `ExcisedPackedTerminalSse` has already lost an entire packed element and always recommends
        // outward extension (`inward_loop_snap_1based: None`, `INV-3`).
        let n_mid = n_cut.and_then(|(a, el, kind, anchor_kind)| {
            (kind == TerminalDsspCutKind::MidElementCut).then_some((a, el, anchor_kind))
        });
        let c_mid = c_cut.and_then(|(a, el, kind)| {
            (kind == TerminalDsspCutKind::MidElementCut).then_some((a, el))
        });
        let (n_snap, c_snap) = if n_cut.is_some() && c_cut.is_some() {
            (None, None)
        } else {
            self.resolve_slice_single_terminus_snaps(
                dssp,
                n_mid,
                c_mid,
                (anchors.core_n_cargo0, anchors.core_c_cargo0),
                (local_eval_s1, local_eval_e1, core_len),
            )
        };
        DsspTerminalCutEvidence {
            n_cut: n_cut.map(|(_, element, _, _)| DsspTerminusCut {
                element,
                construct_pos_1based: local_eval_s1,
                inward_loop_snap_1based: n_snap,
            }),
            c_cut: c_cut.map(|(_, element, _)| DsspTerminusCut {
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

#[derive(Copy, Clone)]
struct SliceCutAnchors {
    core_n_cargo0: Option<usize>,
    core_c_cargo0: Option<usize>,
    n_cand: Option<(usize, TerminusAnchorKind)>,
    c_cand: Option<usize>,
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

fn compute_chain_exact_mass_profile(
    expressed_residues: &[Residue],
    expressed_cys_count: u16,
    cleavage_profile: &CleavageMatureProfileDto,
    surface_audit: Option<&ChainSurfaceAuditDto>,
) -> Option<pvault_core::biophysics::ConstructExactMassProfileDto> {
    let has_cleavage =
        cleavage_profile.cleavage_pos.is_some() || cleavage_profile.c_cleavage_pos.is_some();
    let mature_span = has_cleavage
        .then_some(cleavage_profile.mature_span)
        .flatten();
    let (mature_residues, active_span_1based, active_cys_count) = match mature_span {
        Some(span) => {
            let s0 =
                usize::from(span.start_1based().saturating_sub(1)).min(expressed_residues.len());
            let e0 = usize::from(span.end_1based()).min(expressed_residues.len());
            if e0 > s0 && (s0 > 0 || e0 < expressed_residues.len()) {
                let slice = &expressed_residues[s0..e0];
                let cys = u16::try_from(slice.iter().filter(|&&r| r == Residue::C).count())
                    .unwrap_or(u16::MAX);
                (
                    Some(slice),
                    Some((span.start_1based(), span.end_1based())),
                    cys,
                )
            } else {
                (None, None, expressed_cys_count)
            }
        }
        None => (None, None, expressed_cys_count),
    };
    let active_disulfide_bonds = surface_audit.map_or(0u16, |surf| {
        let pairs: Vec<(u16, u16)> = surf
            .disulfide_pairs
            .iter()
            .map(|p| (p.res_i_1based.get(), p.res_j_1based.get()))
            .collect();
        pvault_core::biophysics::reconcile_active_span_disulfide_bonds(
            &pairs,
            surf.disulfide_pairs_total_count,
            active_span_1based,
            expressed_cys_count,
            active_cys_count,
        )
    });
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
            map_outcome,
            nt_pyroglutamate_risk: cleavage_profile.nt_pyroglutamate_risk,
        },
    )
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
    let exact_mass = compute_chain_exact_mass_profile(
        &chain.residues,
        bio.cys_count,
        &parts.cleavage_profile,
        parts.stage3.structural_model.surface_audit.as_ref(),
    );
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
        longest_idr: bio.longest_idr,
        max_hydro_19: Some(bio.max_hydro_19),
        gravy: Some(bio.gravy),
        cys_count: bio.cys_count,
        aliphatic_index: Some(bio.aliphatic_index),
        net_charge_ph74: Some(parts.cleavage_profile.expressed_charge_ph74),
        protein_sol_score,
        primary_template: None,
        status: ConstructPreFlightStatus::Unverified,
        liability_motifs: liability_motif_strings,
        compartment_hints: std::mem::take(&mut parts.annotations.compartment_hints),
        cofactors: std::mem::take(&mut parts.cofactors),
        cleavage_profile: Some(std::mem::take(&mut parts.cleavage_profile)),
        exact_mass,
        buffer_audit: Some(std::mem::take(&mut parts.buffer_audit)),
        cropped_buffer_audit: parts.cropped_buffer_audit.take(),
        boundary_cap_audit: Some(boundary_cap_audit),
        soluble_core_crop: Some(parts.stage3.soluble_core_crop.clone()),
        domains: std::mem::take(&mut parts.domains),
        template_mutations: std::mem::take(&mut parts.template_mutations),
        putative_nglyc_positions: nglyc_sites.iter().map(|s| s.span.start()).collect(),
        inter_domain_linkers: match &parts.linker_eval {
            LinkerEvalOutcome::Audited(linkers) => linkers.clone(),
            _ => Vec::new(),
        },
        recommended_variants: Vec::new(),
        violations: parts.stage2.clade_outcome().violations().to_vec(),
        construct_fitness: parts.stage2.fitness_outcome.scored().cloned(),
        surface_audit: parts.stage3.structural_model.surface_audit.take(),
        construct_rescue: materialize_construct_rescue_dto(
            &parts.stage3.pross_outcome,
            &parts.stage3.serp_outcome,
            parts.stage3.rescue_meta.as_ref(),
        ),
        epistasis_gating_mode: parts.epistasis_gating_mode,
        epistasis: parts.epistasis.take(),
    }
}

fn build_chain_evaluated_summary(parts: &ChainViabilityBuildParts<'_>) -> ChainEvaluatedSummary {
    let chain_id = u32::try_from(parts.input.idx + 1).unwrap_or(1);
    let surf = parts.stage3.structural_model.surface_audit.as_ref();
    let (primary_template_source, primary_template_accession) = surf.map_or((None, None), |s| {
        (s.template_source, s.template_accession.clone())
    });
    let raw_organelle_skipped = parts.organelle_audit.emits_no_experimental_ref_skip();
    ChainEvaluatedSummary {
        chain_id,
        identical_to_chain_id: None,
        seq_len: parts.input.expressed_chain.residues.len(),
        has_homologous_cluster: parts.annotations.cluster_id.is_some(),
        biology: parts.biology,
        cleavage_mechanism: parts.cleavage_profile.n_cleavage_mechanism,
        primary_template_source,
        primary_template_accession,
        buffer_audit: Some(parts.buffer_audit),
        cropped_buffer_audit: parts.cropped_buffer_audit,
        has_truncated_globular_domain: parts
            .stage3
            .structural_model
            .domain_completeness
            .is_truncated(),
        organelle_skip: super::organelle::OrganelleSkipFlags::from_slices(
            raw_organelle_skipped,
            false,
        ),
        compartment_hints: parts.annotations.compartment_hints.clone(),
        oxidizing_3d_disulfides: count_oxidizing_3d_disulfides(surf),
        cofactors: parts.cofactors.clone(),
    }
}

pub(super) fn assemble_and_finalize_chain_viability(
    mut parts: ChainViabilityBuildParts<'_>,
    nglyc_sites: &[ClassifiedNglycSite],
    raw_membrane_n_term_topology: MembraneNTermTopology,
) -> (
    ChainViabilityDto,
    ChainEvaluatedSummary,
    ChainTwoSliceDiagnostics,
) {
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
    // Materialize Stage 3->4 `ChainEvaluatedSummary` directly from frozen Stage 1/2/3 producer
    // state BEFORE moving fields into the wire `ChainViabilityDto` (`INV-W4-3`).
    let mut summary = build_chain_evaluated_summary(&parts);
    let mut dto = build_initial_chain_viability_dto(
        &mut parts,
        boundary_cap_audit,
        protein_sol_score,
        liability_motif_strings,
        nglyc_sites,
    );
    let (diags, cropped_organelle_skipped) = attach_variants_and_finalize_diagnostics(
        &mut dto,
        expressed_poly,
        &parts,
        raw_protein_sol_outcome,
        dssp_boundary_ctx.as_mut(),
        nglyc_sites,
        raw_membrane_n_term_topology,
    );
    summary.organelle_skip = super::organelle::OrganelleSkipFlags::from_slices(
        summary.organelle_skip.raw_skipped(),
        cropped_organelle_skipped,
    );
    (dto, summary, diags)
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

fn resolve_proven_3d_expressed_disulfide_pairs(
    expressed_residues: &[Residue],
    surface_audit: &ChainSurfaceAuditDto,
) -> (Vec<(u16, u16)>, u16, u16) {
    let expressed_cys_count = u16::try_from(
        expressed_residues
            .iter()
            .filter(|&&r| r == Residue::C)
            .count(),
    )
    .unwrap_or(u16::MAX);
    let pairs: Vec<(u16, u16)> = surface_audit
        .disulfide_pairs
        .iter()
        .map(|p| (p.res_i_1based.get(), p.res_j_1based.get()))
        .collect();
    let expressed_pairs = pvault_core::biophysics::reconcile_active_span_disulfide_bonds(
        &pairs,
        surface_audit.disulfide_pairs_total_count,
        None,
        expressed_cys_count,
        expressed_cys_count,
    );
    (pairs, expressed_cys_count, expressed_pairs)
}

fn reconcile_proven_3d_mature_span_a280(
    cleavage_profile: &mut CleavageMatureProfileDto,
    expressed_residues: &[Residue],
    intent: ConstructCompartmentIntent,
    surface_audit: &ChainSurfaceAuditDto,
    pairs: &[(u16, u16)],
    expressed_cys_count: u16,
    expressed_pairs: u16,
) {
    let Some(span) = cleavage_profile.mature_span else {
        return;
    };
    let s0 = usize::from(span.start_1based().saturating_sub(1)).min(expressed_residues.len());
    let e0 = usize::from(span.end_1based()).min(expressed_residues.len());
    if e0 <= s0 || (s0 == 0 && e0 == expressed_residues.len()) {
        return;
    }
    let mature_slice = &expressed_residues[s0..e0];
    let mature_cys = u16::try_from(mature_slice.iter().filter(|&&r| r == Residue::C).count())
        .unwrap_or(u16::MAX);
    let mature_pairs = pvault_core::biophysics::reconcile_active_span_disulfide_bonds(
        pairs,
        surface_audit.disulfide_pairs_total_count,
        Some((span.start_1based(), span.end_1based())),
        expressed_cys_count,
        mature_cys,
    );
    if mature_pairs != expressed_pairs {
        cleavage_profile.reconcile_proven_3d_mature_a280(mature_slice, intent, mature_pairs);
    }
}

pub(super) fn evaluate_chain_mature_and_cropped_buffers(
    construct_slice: PolypeptideSlice<'_>,
    intent: ConstructCompartmentIntent,
    cleavage_opts: CleavageEvalOptions,
    builtin_fusion: Option<BuiltInFusionTagHit>,
    structural_model: &ChainStructuralModel,
    soluble_core_crop: &SolubleCoreCropDto,
    centroid_residues: Option<&[Residue]>,
) -> (
    CleavageMatureProfileDto,
    IsoelectricBufferAuditDto,
    TerminalBoundaryCapAuditDto,
    Option<IsoelectricBufferAuditDto>,
) {
    let proven_3d_surface = (intent != ConstructCompartmentIntent::Cytosolic)
        .then(|| {
            structural_model
                .surface_audit
                .as_ref()
                .filter(|sa| sa.template_coverage_pct.unwrap_or(100) >= 70)
        })
        .flatten();
    let expressed_residues = construct_slice.residues();
    let proven_3d_state = proven_3d_surface
        .map(|surf| resolve_proven_3d_expressed_disulfide_pairs(expressed_residues, surf));
    let disulfide_redox = proven_3d_state.as_ref().map_or(
        pvault_core::biophysics::CleavageDisulfideRedoxPolicy::DefaultByIntent,
        |&(_, _, expressed_pairs)| {
            pvault_core::biophysics::CleavageDisulfideRedoxPolicy::Proven3d {
                expressed_pairs,
                mature_pairs: expressed_pairs,
            }
        },
    );
    let raw_opts = CleavageEvalOptions {
        non_titratable_cys_masked: structural_model.raw_non_titratable_cys_masked,
        disulfide_redox,
        ..cleavage_opts
    };
    let (mut cleavage_profile, buffer_audit, boundary_cap_audit) =
        evaluate_mature_buffer_and_boundary_caps_with_fusion(
            construct_slice,
            intent,
            raw_opts,
            builtin_fusion,
            centroid_residues,
        );
    if let (Some(surf), Some((pairs, expressed_cys_count, expressed_pairs))) =
        (proven_3d_surface, proven_3d_state.as_ref())
    {
        reconcile_proven_3d_mature_span_a280(
            &mut cleavage_profile,
            expressed_residues,
            intent,
            surf,
            pairs,
            *expressed_cys_count,
            *expressed_pairs,
        );
    }
    let cropped_buffer_audit = evaluate_cropped_core_buffer_audit(
        construct_slice,
        intent,
        cleavage_opts,
        builtin_fusion,
        soluble_core_crop,
        structural_model.cropped_non_titratable_cys_masked,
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
        || !biology.complexity.is_normal()
        || biology.topology.is_outer_membrane_beta_barrel()
        || chain_dto.tm_helices >= 1
        || is_unpartitionable_multipass
    {
        chain_dto.protein_sol_score = None;
    }
    // INV-PR3-RW16-NDEGRON-CLEAR-8 & INV-AUDIT-NDEGRON-CLEAVED-ONLY-5: clear cytosolic N-degron
    // DTO payloads on sequestered Secreted / Membrane N_out / SP-bearing chains AND on uncleaved
    // intact native N-termini (`cp.cleavage_pos.is_none()`) in lockstep with `N_DEGRON_SKIPPED`.
    if let Some(ref mut cp) = chain_dto.cleavage_profile
        && (is_cytosolic_n_degron_skipped(policy.intent, biology, raw_membrane_n_term_topology)
            || cp.cleavage_pos.is_none())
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
    parts: &'a ChainViabilityBuildParts<'a>,
    ig_class: super::IgBiologyClass,
    iface_mask: FrameMaskRef<'a, Construct>,
    active_slice_span: Option<ConstructSpan1>,
}

fn collect_monomeric_and_low_plddt_exposed_cys(
    surf: &ChainSurfaceAuditDto,
    model: &ChainStructuralModel,
    ctx: &MonomericSecretedCysSliceCtx<'_>,
    interchain_cov: super::InterchainDisulfideCoverage,
    fallback_monomeric: bool,
) -> (Vec<ConstructPos1>, Vec<ConstructPos1>) {
    let is_composite = model.is_composite();
    let has_shared = ctx.parts.input.spine.has_shared_3d_co_complex;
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
    (monomeric_exposed, low_plddt_exposed)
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
    let model = &ctx.parts.stage3.structural_model;
    let is_composite = model.is_composite();
    let has_shared = ctx.parts.input.spine.has_shared_3d_co_complex;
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
    let (monomeric_exposed, low_plddt_exposed) = collect_monomeric_and_low_plddt_exposed_cys(
        surf,
        model,
        ctx,
        interchain_cov,
        fallback_monomeric,
    );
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
    let unmodeled_secreted_cys_guard = if ctx.parts.input.query.intent
        == ConstructCompartmentIntent::Secreted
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
    let input = ctx.parts.input;
    let model = &ctx.parts.stage3.structural_model;
    let interchain_disulfide_coverage = super::InterchainDisulfideCoverage::resolve(
        input.stoichiometry,
        ctx.chain_dto.cys_count,
        input.spine.has_shared_3d_co_complex,
    );
    let monomeric = build_monomeric_secreted_cys_inputs(ctx, interchain_disulfide_coverage);
    SurfaceCysEval::from_surface_audit_with_context(
        ctx.chain_dto.surface_audit.as_ref(),
        &super::SurfaceCysEvalContext {
            intent: input.query.intent,
            cofactors: &ctx.chain_dto.cofactors,
            interchain_disulfide_coverage,
            ig_class: ctx.ig_class,
            copy_stoichiometry: super::ChainCopyStoichiometry::from_is_multi_copy(
                input.is_multi_copy_expressed_class,
            ),
            expressed_residues: ctx.expressed_residues,
            putative_lowres_conserved_disulfides: &model.putative_lowres_conserved_disulfides,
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
    parts: &ChainViabilityBuildParts<'_>,
    iface_mask_ref: FrameMaskRef<'_, Construct>,
    pocket_mask_ref: FrameMaskRef<'_, Construct>,
    monomeric_secreted_protected_cys: &[ConstructPos1],
) -> Option<RawCropAndVariants> {
    let query = parts.input.query;
    let stage2 = &parts.stage2;
    let stage3 = &parts.stage3;
    let model = &stage3.structural_model;
    let raw_active_bio_window = resolve_active_idr_window(chain_dto, SliceKind::FullConstruct);
    let raw_crop = chain_dto.soluble_core_crop.as_ref()?;
    let crop_decision = crate::crop_3d::resolve_intent_crop_decision(
        raw_crop,
        query.intent,
        stage3
            .crop_abstention_reason
            .as_ref()
            .map(|(k, r)| (*k, r.as_ref())),
        raw_active_bio_window,
    );
    let is_unpartitionable_multipass = crop_decision.is_multipass_unpartitionable();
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
            clade_profile: stage2.clade_profile(),
            aligned_query_cols: stage2.aligned_query_cols(),
            quaternary_interface_mask: iface_mask_ref,
            cofactor_pocket_mask: pocket_mask_ref,
            include_mutagenic_rescue: crate::rescue::RescueEligibility::resolve(
                query.include_rescue,
                query.intent,
                parts.biology.topology,
                raw_crop,
            )
            .is_eligible(),
            raw_non_titratable_cys_masked: model.raw_non_titratable_cys_masked,
            cropped_non_titratable_cys_masked: model.cropped_non_titratable_cys_masked,
            authoritative_baseline_verdict,
            cleaved_mature_span,
        },
        VariantProtectedCys {
            ig_class: parts.biology.ig_class,
            putative_lowres_conserved_disulfides: &model.putative_lowres_conserved_disulfides,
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

#[derive(Copy, Clone, Default)]
struct SpCysSliceCounts {
    high_sp_cys: usize,
    ambig_sp_cys: usize,
    best_ambig: Option<(u16, f32)>,
    best_low_pos: Option<(u16, f32)>,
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

/// Returns `true` iff this slice will evaluate `ODD_CYSTEINE_COUNT_SECRETED`, guarding lazy
/// `SignalPeptideHmmPosterior` resolution so non-odd / non-secreted chains pay zero overhead.
fn slice_would_emit_odd_secreted_cys(
    intent: ConstructCompartmentIntent,
    surface_cys_eval: &SurfaceCysEval,
    post_sp_cys_count: u16,
) -> bool {
    if intent != ConstructCompartmentIntent::Secreted {
        return false;
    }
    match surface_cys_eval {
        SurfaceCysEval::Skipped => post_sp_cys_count % 2 == 1,
        SurfaceCysEval::Audited {
            actionable_exposed_free_cys,
            actionable_exposed_free_cys_total_count,
            suppressed_exposed_free_cys_count,
            putative_disulfide_suppressed_exposed_count,
            disulfide_pairs_total_count,
            interchain_disulfide_cys_count,
            metal_coordinated_cys_count,
            buried_free_cys_count,
            ..
        } => {
            let bonded_3d_cys = usize::from(*disulfide_pairs_total_count)
                .saturating_mul(2)
                .saturating_add(usize::from(*interchain_disulfide_cys_count))
                .saturating_add(usize::from(*metal_coordinated_cys_count));
            let exposed_free_total = usize::from(*actionable_exposed_free_cys_total_count)
                .max(actionable_exposed_free_cys.len())
                .saturating_add(usize::from(*suppressed_exposed_free_cys_count))
                .saturating_add(usize::from(*putative_disulfide_suppressed_exposed_count));
            let accounted_3d_cys = bonded_3d_cys
                .saturating_add(exposed_free_total)
                .saturating_add(usize::from(*buried_free_cys_count));
            let post_sp_total = usize::from(post_sp_cys_count);
            let unmodeled_cys = post_sp_total.saturating_sub(accounted_3d_cys);
            let unpaired_or_unmodeled_cys = post_sp_total.saturating_sub(bonded_3d_cys);
            unmodeled_cys > 0 && unmodeled_cys % 2 == 1 && unpaired_or_unmodeled_cys % 2 == 1
        }
    }
}

struct CachedSpPosterior {
    hmm_resolved: pvault_core::biophysics::ResolvedSignalPeptide,
    hmm: pvault_core::biophysics::SignalPeptideHmmPosterior,
    sp_post: pvault_core::biophysics::NTermSpVsTm1Posterior,
    tm_spans: Vec<(u16, u16)>,
}

/// Lazy per-chain posterior SP-cleaved N-terminal Cys resolver (`INV-S2A-3`,
/// `INV-AUDIT-WRITEONLY-SINK-1`), invoked strictly when a `Secreted` slice would emit
/// `ODD_CYSTEINE_COUNT_SECRETED`.
struct LazySpCysCalibrator<'a> {
    expressed_poly: ExpressedPolypeptide<'a>,
    resolved_3d_mask: &'a [bool],
    resolved_sp: super::biology::ResolvedSignalPeptide,
    raw_membrane_n_term_topology: MembraneNTermTopology,
    raw_mature_span: Option<ConstructSpan1>,
    raw_topo_spans: &'a [TopologySpanDto],
    cached: Option<CachedSpPosterior>,
}

impl<'a> LazySpCysCalibrator<'a> {
    fn new(
        expressed_poly: ExpressedPolypeptide<'a>,
        chain_dto: &'a ChainViabilityDto,
        parts: &'a ChainViabilityBuildParts<'a>,
        raw_membrane_n_term_topology: MembraneNTermTopology,
    ) -> Self {
        let raw_mature_span = chain_dto
            .cleavage_profile
            .as_ref()
            .and_then(|cp| cp.mature_span);
        let raw_topo_spans = chain_dto
            .soluble_core_crop
            .as_ref()
            .map_or(&[][..], |c| c.topology_spans.as_slice());
        Self {
            expressed_poly,
            resolved_3d_mask: parts
                .stage3
                .structural_model
                .resolved_3d_mask
                .as_bool_slice(),
            resolved_sp: parts.biology.signal_peptide,
            raw_membrane_n_term_topology,
            raw_mature_span,
            raw_topo_spans,
            cached: None,
        }
    }

    fn ensure_cached(&mut self) -> &CachedSpPosterior {
        if self.cached.is_none() {
            let (hmm_resolved, hmm, sp_post) =
                pvault_core::biophysics::resolve_signal_peptide_posterior_residues(
                    self.expressed_poly.as_slice(),
                    pvault_core::biophysics::SignalPeptideOverride::Predicted,
                );
            let mut tm_spans: Vec<(u16, u16)> = self
                .raw_topo_spans
                .iter()
                .filter(|sp| sp.kind == TopologySpanKind::TransmembraneHelix)
                .map(|sp| (sp.span.start_1based(), sp.span.end_1based()))
                .collect();
            tm_spans.sort_unstable();
            self.cached = Some(CachedSpPosterior {
                hmm_resolved,
                hmm,
                sp_post,
                tm_spans,
            });
        }
        match self.cached.as_ref() {
            Some(c) => c,
            None => unreachable!("cached initialized immediately above"),
        }
    }

    fn compute_adjustment_for_slice(
        &mut self,
        intent: ConstructCompartmentIntent,
        surface_cys_eval: &SurfaceCysEval,
        post_sp_cys_count: u16,
        slice_bounds: (u16, u16),
    ) -> SpCleavedCysAdjustment {
        if !slice_would_emit_odd_secreted_cys(intent, surface_cys_eval, post_sp_cys_count) {
            return SpCleavedCysAdjustment::None;
        }
        let (slice_start1, slice_end1) = slice_bounds;
        let residues = self.expressed_poly.residues();
        let active_sp_end1 = self
            .resolved_sp
            .cleavage_pos()
            .map_or(0u16, pvault_core::types::Pos1::get);
        let mature_start1 = self.raw_mature_span.map_or(1u16, |sp| sp.start_1based());
        let mature_end1 = self
            .raw_mature_span
            .map_or(u16::try_from(residues.len()).unwrap_or(u16::MAX), |sp| {
                sp.end_1based()
            });
        let eff_start1 = slice_start1
            .max(mature_start1)
            .max(active_sp_end1.saturating_add(1));
        let eff_end1 = slice_end1.min(mature_end1);
        if eff_start1 > eff_end1 {
            return SpCleavedCysAdjustment::None;
        }
        let resolved_sp = self.resolved_sp;
        let resolved_3d_mask = self.resolved_3d_mask;
        let raw_topo = self.raw_membrane_n_term_topology;
        let cached = self.ensure_cached();
        let mut counts = SpCysSliceCounts::default();
        for pos1 in eff_start1..=eff_end1 {
            let idx0 = usize::from(pos1 - 1);
            if residues.get(idx0).copied() != Some(Residue::C) {
                continue;
            }
            if !cached.tm_spans.is_empty()
                && raw_topo != MembraneNTermTopology::Indeterminate
                && !is_position_lumenal_extracellular(pos1, &cached.tm_spans, raw_topo)
            {
                continue;
            }
            if resolved_3d_mask.get(idx0).copied().unwrap_or(false) {
                continue;
            }
            let p_cleaved = super::fused_sp_cys_cleavage_posterior(
                pos1,
                resolved_sp,
                cached.hmm_resolved,
                &cached.hmm,
                &cached.sp_post,
            );
            if p_cleaved >= pvault_core::biophysics::CHOW_LOW_COST_INFO_POSITIVE_MIN {
                counts.high_sp_cys += 1;
            } else if p_cleaved > pvault_core::biophysics::CHOW_CONFIDENT_NEGATIVE_MAX {
                counts.ambig_sp_cys += 1;
                if pos1 <= 64 {
                    update_best_sp_cys_candidate(&mut counts.best_ambig, pos1, p_cleaved);
                }
            } else if p_cleaved > 0.0 && pos1 <= 64 {
                update_best_sp_cys_candidate(&mut counts.best_low_pos, pos1, p_cleaved);
            }
        }
        if counts.high_sp_cys % 2 == 1 {
            return SpCleavedCysAdjustment::ExcludeOddSpCleaved;
        }
        if counts.high_sp_cys == 0 && counts.ambig_sp_cys % 2 == 1 {
            let evidence = counts.best_ambig.map(|(pos1, p)| {
                pvault_core::biophysics::project_sp_cys_retained_diagnostic_evidence(
                    &cached.sp_post,
                    p,
                    pos1,
                )
            });
            return SpCleavedCysAdjustment::SoftenedAmbiguousSpBand { evidence };
        }
        if let Some((pos1, p_cleaved)) = counts.best_ambig.or(counts.best_low_pos) {
            return SpCleavedCysAdjustment::AttachEvidence(
                pvault_core::biophysics::project_sp_cys_retained_diagnostic_evidence(
                    &cached.sp_post,
                    p_cleaved,
                    pos1,
                ),
            );
        }
        SpCleavedCysAdjustment::None
    }
}

struct RawSliceEmitInputs<'a> {
    chain_dto: &'a ChainViabilityDto,
    expressed_poly: ExpressedPolypeptide<'a>,
    parts: &'a ChainViabilityBuildParts<'a>,
    raw_protein_sol_outcome: Option<ProteinSolEvalOutcome>,
    nglyc_sites: &'a [ClassifiedNglycSite],
    raw_membrane_n_term_topology: MembraneNTermTopology,
    iface_mask_ref: FrameMaskRef<'a, Construct>,
    raw_surface_cys_eval: &'a super::SurfaceCysEval,
    crop_decision: &'a super::CropDecision,
}

fn emit_raw_slice_for_chain(
    inputs: &RawSliceEmitInputs<'_>,
    sp_calibrator: &mut LazySpCysCalibrator<'_>,
) -> DiagnosticSink {
    let raw_topo_spans = inputs
        .chain_dto
        .soluble_core_crop
        .as_ref()
        .map_or(&[][..], |c| c.topology_spans.as_slice());
    let raw_mature_view = inputs
        .chain_dto
        .cleavage_profile
        .as_ref()
        .and_then(|cp| MatureCargoView::from_cleavage_profile(inputs.expressed_poly, cp));
    let raw_sec = collect_selenocysteine_positions(inputs.expressed_poly.residues(), 0);
    let raw_pyl = collect_pyrrolysine_positions(inputs.expressed_poly.residues(), 0);
    let raw_post_sp_cys_count = count_secreted_lumenal_cysteines(
        raw_mature_view,
        inputs.parts.biology.signal_peptide,
        raw_topo_spans,
        inputs.parts.input.query.intent,
        inputs.raw_membrane_n_term_topology,
    );
    let seq_len_u16 = u16::try_from(inputs.expressed_poly.residues().len()).unwrap_or(u16::MAX);
    let raw_sp_cys_adjustment = sp_calibrator.compute_adjustment_for_slice(
        inputs.parts.input.query.intent,
        inputs.raw_surface_cys_eval,
        raw_post_sp_cys_count,
        (1, seq_len_u16),
    );
    emit_slice_for_parts(
        inputs.parts,
        &SliceEmissionSpec {
            chain: inputs.chain_dto,
            slice_kind: SliceKind::FullConstruct,
            biology: inputs.parts.biology,
            preserved_leading_sp: None,
            mature_view: raw_mature_view,
            post_sp_cys_count: raw_post_sp_cys_count,
            sp_cys_adjustment: &raw_sp_cys_adjustment,
            protein_sol_outcome: inputs.raw_protein_sol_outcome,
            raw_membrane_n_term_topology: inputs.raw_membrane_n_term_topology,
            liability_motifs: &inputs.parts.liability_motifs,
            nglyc_sites: inputs.nglyc_sites,
            selenocysteine_positions: &raw_sec,
            pyrrolysine_positions: &raw_pyl,
            quaternary_interface_mask: inputs.iface_mask_ref,
            bayesian_evidence: inputs.parts.bayesian_evidence,
            organelle_audit: &inputs.parts.organelle_audit,
            clade_outcome: inputs.parts.stage2.clade_outcome(),
            fitness_outcome: &inputs.parts.stage2.fitness_outcome,
            surface_cys_eval: inputs.raw_surface_cys_eval,
            linker_eval: &inputs.parts.linker_eval,
            crop_decision: inputs.crop_decision,
        },
    )
}

fn attach_variants_and_finalize_diagnostics(
    chain_dto: &mut ChainViabilityDto,
    expressed_poly: ExpressedPolypeptide<'_>,
    parts: &ChainViabilityBuildParts<'_>,
    raw_protein_sol_outcome: Option<ProteinSolEvalOutcome>,
    dssp_boundary_ctx: Option<&mut DsspChainBoundaryCtx<'_>>,
    nglyc_sites: &[ClassifiedNglycSite],
    raw_membrane_n_term_topology: MembraneNTermTopology,
) -> (ChainTwoSliceDiagnostics, bool) {
    let model = &parts.stage3.structural_model;
    let cropped_core_surface = merge_raw_tail_cysteines_and_snapshot_core(
        &mut chain_dto.surface_audit,
        &model.raw_tail_exposed_free_cysteines,
        model.raw_tail_buried_free_cysteines_count,
    );
    let iface_mask_ref = FrameMaskRef::<Construct>::new(parts.quaternary_interface_mask.as_ref());
    let model_pocket = model.cofactor_pocket_mask.as_bool_slice();
    let pocket_mask_ref = FrameMaskRef::<Construct>::new(if model_pocket.is_empty() {
        parts.cofactor_pocket_mask.as_ref()
    } else {
        model_pocket
    });
    let raw_surface_cys_eval = evaluate_surface_cys_for_slice(&MonomericSecretedCysSliceCtx {
        chain_dto,
        expressed_residues: expressed_poly.residues(),
        parts,
        ig_class: parts.biology.ig_class,
        iface_mask: iface_mask_ref,
        active_slice_span: None,
    });
    let monomeric_protected_cys = monomeric_protected_cys_positions(&raw_surface_cys_eval);
    let Some(resolved) = resolve_raw_crop_and_variants(
        chain_dto,
        expressed_poly,
        parts,
        iface_mask_ref,
        pocket_mask_ref,
        &monomeric_protected_cys,
    ) else {
        return (ChainTwoSliceDiagnostics::default(), false);
    };
    chain_dto.recommended_variants = resolved.recommended_variants;
    apply_raw_dto_protein_sol_and_ndegron_gates(
        chain_dto,
        parts.input.query.policy(),
        parts.biology,
        resolved.is_unpartitionable_multipass,
        raw_membrane_n_term_topology,
    );

    let mut sp_calibrator = LazySpCysCalibrator::new(
        expressed_poly,
        chain_dto,
        parts,
        raw_membrane_n_term_topology,
    );
    let raw_sink = emit_raw_slice_for_chain(
        &RawSliceEmitInputs {
            chain_dto,
            expressed_poly,
            parts,
            raw_protein_sol_outcome,
            nglyc_sites,
            raw_membrane_n_term_topology,
            iface_mask_ref,
            raw_surface_cys_eval: &raw_surface_cys_eval,
            crop_decision: &resolved.crop_decision,
        },
        &mut sp_calibrator,
    );
    let (full_post_crop, has_post_crop, cropped_organelle_skipped) =
        match build_cropped_core_chain_diagnostics(
            chain_dto,
            cropped_core_surface.as_ref(),
            parts,
            &resolved.crop_decision,
            CroppedCoreAuxInputs {
                dssp_boundary_ctx,
                nglyc_sites,
                raw_membrane_n_term_topology,
                raw_has_native_leading_sp: resolved.has_native_leading_sp,
                sp_calibrator: &mut sp_calibrator,
            },
        ) {
            Some((sink, cropped_org_skip)) => (sink, true, cropped_org_skip),
            None => (DiagnosticSink::new(), false, false),
        };
    chain_dto.status = raw_sink.preflight_status();
    (
        ChainTwoSliceDiagnostics {
            raw: raw_sink,
            full_post_crop,
            has_post_crop,
        },
        cropped_organelle_skipped,
    )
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

#[derive(Copy, Clone)]
struct SliceEmissionSpec<'a> {
    chain: &'a ChainViabilityDto,
    slice_kind: SliceKind,
    biology: ChainBiologyClass,
    preserved_leading_sp: Option<crate::diagnostics::PreservedLeadingSp>,
    mature_view: Option<MatureCargoView<'a>>,
    post_sp_cys_count: u16,
    sp_cys_adjustment: &'a SpCleavedCysAdjustment,
    protein_sol_outcome: Option<ProteinSolEvalOutcome>,
    raw_membrane_n_term_topology: MembraneNTermTopology,
    liability_motifs: &'a [StructuredLiabilityMotif],
    nglyc_sites: &'a [ClassifiedNglycSite],
    selenocysteine_positions: &'a [ConstructPos1],
    pyrrolysine_positions: &'a [ConstructPos1],
    quaternary_interface_mask: FrameMaskRef<'a, Construct>,
    bayesian_evidence: super::ChainBayesianEvidence,
    organelle_audit: &'a super::OrganelleTargetingAudit,
    clade_outcome: &'a super::outcomes::CladeEvalOutcome,
    fitness_outcome: &'a super::outcomes::FitnessEvalOutcome,
    surface_cys_eval: &'a SurfaceCysEval,
    linker_eval: &'a LinkerEvalOutcome,
    crop_decision: &'a super::CropDecision,
}

/// Unified pure slice emitter used identically for both [`SliceKind::FullConstruct`] and
/// [`SliceKind::CroppedCore`] (`INV-W4-1`, `INV-W4-2`, `INV-AUDIT-WRITEONLY-SINK-1`).
fn emit_slice_for_parts(
    parts: &ChainViabilityBuildParts<'_>,
    spec: &SliceEmissionSpec<'_>,
) -> DiagnosticSink {
    let query = parts.input.query;
    let one_d_ctx = build_one_d_diagnostics_context(
        spec.mature_view,
        spec.biology.signal_peptide,
        query.intent,
        spec.protein_sol_outcome,
    );
    emit_slice_diagnostics(&AuditedSlice {
        chain: spec.chain,
        slice_kind: spec.slice_kind,
        vault_name: query.vault_name,
        chain_kind: parts.input.chain_kind,
        policy: query.policy(),
        stoichiometry: parts.input.stoichiometry,
        opt_out_collapse_mask: parts.input.opt_out_collapse_mask,
        sp_cys_adjustment: spec.sp_cys_adjustment,
        suite: crate::diagnostics::AuditSuiteRequest::from_flags(
            query.batch_construct_seqs.is_some(),
            query.dms_span.is_some(),
        ),
        has_explicit_parent: query.parent.is_some(),
        biology: spec.biology,
        preserved_leading_sp: spec.preserved_leading_sp,
        one_d_ctx,
        post_sp_cys_count: spec.post_sp_cys_count,
        raw_membrane_n_term_topology: spec.raw_membrane_n_term_topology,
        liability_motifs: spec.liability_motifs,
        nglyc_sites: spec.nglyc_sites,
        selenocysteine_positions: spec.selenocysteine_positions,
        pyrrolysine_positions: spec.pyrrolysine_positions,
        quaternary_interface_mask: spec.quaternary_interface_mask,
        bayesian_evidence: spec.bayesian_evidence,
        organelle_audit: spec.organelle_audit,
        clade_outcome: spec.clade_outcome,
        fitness_outcome: spec.fitness_outcome,
        pross_outcome: &parts.stage3.pross_outcome,
        serp_outcome: &parts.stage3.serp_outcome,
        surface_cys_eval: spec.surface_cys_eval,
        domain_completeness: parts.stage3.structural_model.domain_completeness,
        structural_regime: parts.stage3.structural_model.structural_regime,
        linker_eval: spec.linker_eval,
        crop_decision: spec.crop_decision,
    })
}

pub(crate) fn evaluate_cropped_cleavage_and_dssp_cap(
    raw_slice: PolypeptideSlice<'_>,
    cropped_poly: PolypeptideSlice<'_>,
    crop_bounds: (usize, usize),
    intent: ConstructCompartmentIntent,
    (cleavage_opts, builtin_fusion, centroid_residues): (
        CleavageEvalOptions,
        Option<BuiltInFusionTagHit>,
        Option<&[Residue]>,
    ),
    non_titratable_cys_masked: u16,
    dssp_boundary_ctx: Option<&mut DsspChainBoundaryCtx<'_>>,
) -> (CleavageMatureProfileDto, TerminalBoundaryCapAuditDto) {
    let (crop_s0, crop_e0) = crop_bounds;
    let cropped_opts = cleavage_opts.for_cropped_slice(
        crop_s0,
        crop_e0,
        raw_slice.len(),
        non_titratable_cys_masked,
    );
    let mut cropped_cp =
        evaluate_cleavage_and_mature_profile_with_options(cropped_poly, intent, cropped_opts);
    if let Some(c_hit) =
        rebase_builtin_c_fusion_for_cropped_slice(builtin_fusion, crop_s0, crop_e0, raw_slice.len())
    {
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
        centroid_residues,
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
    crop_decision: &super::CropDecision,
    raw_slice: PolypeptideSlice<'a>,
) -> Option<(ConstructSpan1, usize, PolypeptideSlice<'a>)> {
    let super::CropDecision::Recommended { span: rec_span, .. } = *crop_decision else {
        return None;
    };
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
    slice_kind: SliceKind,
) -> crate::CropDecision {
    let active_idr_window = resolve_active_idr_window(cropped_view, slice_kind);
    let Some(crop) = cropped_view.soluble_core_crop.as_ref() else {
        if !policy.runs_ecoli_protein_sol()
            || !cropped_biology.complexity.is_normal()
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
        || !cropped_biology.complexity.is_normal()
        || cropped_biology.topology.is_outer_membrane_beta_barrel()
        || cropped_view.tm_helices >= 1
        || decision.is_multipass_unpartitionable()
    {
        cropped_view.protein_sol_score = None;
    }
    decision
}

fn prepare_cropped_view_and_gates(
    chain_dto: &ChainViabilityDto,
    cropped_len: usize,
    cropped_bio: &BiophysicsSummaryDto,
    cropped_protein_sol: Option<f32>,
    cleavage_buf_cap: (
        CleavageMatureProfileDto,
        IsoelectricBufferAuditDto,
        TerminalBoundaryCapAuditDto,
    ),
    cropped_motifs: &[StructuredLiabilityMotif],
    (cropped_core_surface, parts, slice_kind, rec_span, raw_membrane_n_term_topology): (
        Option<&ChainSurfaceAuditDto>,
        &ChainViabilityBuildParts<'_>,
        SliceKind,
        ConstructSpan1,
        MembraneNTermTopology,
    ),
) -> (ChainViabilityDto, ChainBiologyClass, crate::CropDecision) {
    let policy = parts.input.query.policy();
    let mut cropped_view = build_cropped_chain_viability_view(
        chain_dto,
        cropped_len,
        cropped_bio,
        cropped_protein_sol,
        cleavage_buf_cap,
        cropped_motifs,
        cropped_core_surface,
    );
    let cropped_complexity = super::biology::SequenceComplexityClass::classify(
        cropped_len,
        cropped_bio.cys_count,
        None,
        None,
    );
    let cropped_biology = parts.biology.for_cropped_slice(
        cropped_view.tm_helices,
        rec_span,
        if parts.biology.complexity.is_normal() {
            cropped_complexity
        } else {
            parts.biology.complexity
        },
    );
    let cropped_crop_decision = resolve_cropped_crop_decision_and_apply_protein_sol_gate(
        &mut cropped_view,
        policy,
        cropped_biology,
        slice_kind,
    );
    if let Some(ref mut cp) = cropped_view.cleavage_profile
        && (is_cytosolic_n_degron_skipped(
            policy.intent,
            cropped_biology,
            raw_membrane_n_term_topology,
        ) || cp.cleavage_pos.is_none())
    {
        cp.mature_n_degron = None;
        cp.n_degron_summary = None;
    }
    (cropped_view, cropped_biology, cropped_crop_decision)
}

fn cropped_bayesian_evidence(
    raw: super::ChainBayesianEvidence,
    rec_span: ConstructSpan1,
    cropped_tm_helices: u8,
) -> super::ChainBayesianEvidence {
    super::ChainBayesianEvidence {
        sp_vs_tm1: (rec_span.start_1based() == 1)
            .then_some(raw.sp_vs_tm1)
            .flatten(),
        strongest_tm_helix: (cropped_tm_helices > 0)
            .then_some(raw.strongest_tm_helix)
            .flatten(),
    }
}

struct CroppedCoreAuxInputs<'a, 'b, 'c> {
    dssp_boundary_ctx: Option<&'a mut DsspChainBoundaryCtx<'b>>,
    nglyc_sites: &'a [ClassifiedNglycSite],
    raw_membrane_n_term_topology: MembraneNTermTopology,
    raw_has_native_leading_sp: bool,
    sp_calibrator: &'a mut LazySpCysCalibrator<'c>,
}

fn compute_cropped_sp_cys_adjustment(
    parts: &ChainViabilityBuildParts<'_>,
    rec_span: ConstructSpan1,
    cropped_surface_cys: &super::SurfaceCysEval,
    cropped_post_sp_cys_count: u16,
    sp_calibrator: &mut LazySpCysCalibrator<'_>,
) -> SpCleavedCysAdjustment {
    let active_sp_pos = parts
        .biology
        .signal_peptide
        .cleavage_pos()
        .map_or(0u16, pvault_core::types::Pos1::get);
    if rec_span.start_1based() == 1
        || (active_sp_pos > 0 && rec_span.start_1based() == active_sp_pos + 1)
    {
        sp_calibrator.compute_adjustment_for_slice(
            parts.input.query.intent,
            cropped_surface_cys,
            cropped_post_sp_cys_count,
            (rec_span.start_1based(), rec_span.end_1based()),
        )
    } else {
        SpCleavedCysAdjustment::None
    }
}

struct CroppedPreparedSlice<'a> {
    cropped_view: ChainViabilityDto,
    cropped_biology: ChainBiologyClass,
    cropped_crop_decision: super::CropDecision,
    cropped_mature_view: Option<MatureCargoView<'a>>,
    cropped_protein_sol_outcome: Option<ProteinSolEvalOutcome>,
    cropped_motifs: Vec<StructuredLiabilityMotif>,
    cropped_nglyc: Vec<ClassifiedNglycSite>,
    cropped_sec: Vec<ConstructPos1>,
    cropped_pyl: Vec<ConstructPos1>,
    slice_kind: SliceKind,
    rec_span: ConstructSpan1,
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "crop_s0 <= raw_residues.len() <= MAX_AUDIT_RESIDUES (16,384 <= u16::MAX)"
)]
fn prepare_cropped_slice_data<'a>(
    chain_dto: &ChainViabilityDto,
    cropped_core_surface: Option<&ChainSurfaceAuditDto>,
    parts: &'a ChainViabilityBuildParts<'a>,
    crop_decision: &super::CropDecision,
    aux: &mut CroppedCoreAuxInputs<'_, '_, '_>,
) -> Option<CroppedPreparedSlice<'a>> {
    let query = parts.input.query;
    let expressed_poly = ExpressedPolypeptide::from_parsed_chain(parts.input.expressed_chain);
    let raw_slice = expressed_poly.as_slice();
    let cropped_buf = chain_dto.cropped_buffer_audit?;
    let (rec_span, crop_s0, cropped_poly) = resolve_cropped_polypeptide(crop_decision, raw_slice)?;
    let cropped_slice = cropped_poly.residues();
    let cropped_bio = BiophysicsSummaryDto::from_polypeptide_with_sp_override(
        cropped_poly,
        parts.cleavage_opts.sp_override,
    );
    let (cropped_cp, cropped_cap) = evaluate_cropped_cleavage_and_dssp_cap(
        raw_slice,
        cropped_poly,
        (crop_s0, crop_s0 + cropped_slice.len()),
        query.intent,
        (
            parts.cleavage_opts,
            parts.input.builtin_fusion,
            parts.centroid_residues,
        ),
        cropped_buf.non_titratable_cys_masked,
        aux.dssp_boundary_ctx.as_deref_mut(),
    );
    let cropped_nglyc = filter_nglyc_sites_to_mature(aux.nglyc_sites, cropped_cp.mature_span);
    let cropped_motifs =
        filter_liability_motifs_to_bounds(&parts.liability_motifs, cropped_cp.target_core_span);
    let cropped_mature_view = MatureCargoView::from_cleavage_profile(expressed_poly, &cropped_cp);
    let (cropped_protein_sol, cropped_protein_sol_outcome) =
        evaluate_cytosolic_protein_sol_for_mature_slice(cropped_mature_view, query.policy());
    let slice_kind = SliceKind::CroppedCore {
        crop_span: rec_span,
        raw_has_native_leading_sp: aux.raw_has_native_leading_sp,
    };
    let (cropped_view, cropped_biology, cropped_crop_decision) = prepare_cropped_view_and_gates(
        chain_dto,
        cropped_slice.len(),
        &cropped_bio,
        cropped_protein_sol,
        (cropped_cp, cropped_buf, cropped_cap),
        &cropped_motifs,
        (
            cropped_core_surface,
            parts,
            slice_kind,
            rec_span,
            aux.raw_membrane_n_term_topology,
        ),
    );
    Some(CroppedPreparedSlice {
        cropped_view,
        cropped_biology,
        cropped_crop_decision,
        cropped_mature_view,
        cropped_protein_sol_outcome,
        cropped_motifs,
        cropped_nglyc,
        cropped_sec: collect_selenocysteine_positions(cropped_slice, crop_s0 as u16),
        cropped_pyl: collect_pyrrolysine_positions(cropped_slice, crop_s0 as u16),
        slice_kind,
        rec_span,
    })
}

fn resolve_preserved_leading_sp(
    crop_decision: &super::CropDecision,
    raw_has_native_leading_sp: bool,
    signal_peptide: super::biology::ResolvedSignalPeptide,
    chain_dto: &ChainViabilityDto,
) -> Option<crate::diagnostics::PreservedLeadingSp> {
    if !raw_has_native_leading_sp
        || !matches!(
            crop_decision,
            super::CropDecision::Recommended {
                preserve_native_sp_in_variant: true,
                ..
            }
        )
    {
        return None;
    }
    let sp_end = signal_peptide.cleavage_pos()?;
    let span = ConstructSpan1::from_raw_1based(1, sp_end.get())?;
    let canonical_leader = chain_dto
        .cleavage_profile
        .as_ref()
        .and_then(|cp| cp.canonical_leader);
    Some(crate::diagnostics::PreservedLeadingSp {
        span,
        canonical_leader,
    })
}

fn build_cropped_core_chain_diagnostics(
    chain_dto: &ChainViabilityDto,
    cropped_core_surface: Option<&ChainSurfaceAuditDto>,
    parts: &ChainViabilityBuildParts<'_>,
    crop_decision: &super::CropDecision,
    mut aux: CroppedCoreAuxInputs<'_, '_, '_>,
) -> Option<(DiagnosticSink, bool)> {
    let prep = prepare_cropped_slice_data(
        chain_dto,
        cropped_core_surface,
        parts,
        crop_decision,
        &mut aux,
    )?;
    let expressed_poly = ExpressedPolypeptide::from_parsed_chain(parts.input.expressed_chain);
    let cropped_clade = parts.stage2.clade_outcome().for_cropped_span(prep.rec_span);
    let cropped_fitness = parts
        .stage2
        .fitness_outcome
        .for_cropped_span_with_clade(prep.rec_span, &cropped_clade);
    let cropped_surface_cys = evaluate_surface_cys_for_slice(&MonomericSecretedCysSliceCtx {
        chain_dto: &prep.cropped_view,
        expressed_residues: expressed_poly.residues(),
        parts,
        ig_class: prep.cropped_biology.ig_class,
        iface_mask: FrameMaskRef::new(parts.quaternary_interface_mask.as_ref()),
        active_slice_span: Some(prep.rec_span),
    });
    let cropped_linker = LinkerEvalOutcome::from_domains_and_linkers(
        &prep.cropped_view.domains,
        prep.cropped_view.inter_domain_linkers.clone(),
    );
    let raw_topo_spans = chain_dto
        .soluble_core_crop
        .as_ref()
        .map_or(&[][..], |c| c.topology_spans.as_slice());
    let cropped_post_sp_cys_count = count_secreted_lumenal_cysteines(
        prep.cropped_mature_view,
        prep.cropped_biology.signal_peptide,
        raw_topo_spans,
        parts.input.query.intent,
        aux.raw_membrane_n_term_topology,
    );
    let cropped_sp_cys_adjustment = compute_cropped_sp_cys_adjustment(
        parts,
        prep.rec_span,
        &cropped_surface_cys,
        cropped_post_sp_cys_count,
        aux.sp_calibrator,
    );
    let bayesian_evidence = cropped_bayesian_evidence(
        parts.bayesian_evidence,
        prep.rec_span,
        prep.cropped_view.tm_helices,
    );
    let cropped_organelle = parts.organelle_audit.for_cropped_span(
        expressed_poly.residues(),
        prep.rec_span,
        parts.input.query.intent,
        parts.input.query.policy().effective_host,
    );
    let preserved_leading_sp = resolve_preserved_leading_sp(
        crop_decision,
        aux.raw_has_native_leading_sp,
        parts.biology.signal_peptide,
        chain_dto,
    );
    let spec = SliceEmissionSpec {
        chain: &prep.cropped_view,
        slice_kind: prep.slice_kind,
        biology: prep.cropped_biology,
        preserved_leading_sp,
        mature_view: prep.cropped_mature_view,
        post_sp_cys_count: cropped_post_sp_cys_count,
        sp_cys_adjustment: &cropped_sp_cys_adjustment,
        protein_sol_outcome: prep.cropped_protein_sol_outcome,
        raw_membrane_n_term_topology: aux.raw_membrane_n_term_topology,
        liability_motifs: &prep.cropped_motifs,
        nglyc_sites: &prep.cropped_nglyc,
        selenocysteine_positions: &prep.cropped_sec,
        pyrrolysine_positions: &prep.cropped_pyl,
        quaternary_interface_mask: FrameMaskRef::empty(),
        bayesian_evidence,
        organelle_audit: &cropped_organelle,
        clade_outcome: &cropped_clade,
        fitness_outcome: &cropped_fitness,
        surface_cys_eval: &cropped_surface_cys,
        linker_eval: &cropped_linker,
        crop_decision: &prep.cropped_crop_decision,
    };
    Some((
        emit_slice_for_parts(parts, &spec),
        cropped_organelle.emits_no_experimental_ref_skip(),
    ))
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

fn build_cropped_chain_viability_view(
    base: &ChainViabilityDto,
    cropped_len: usize,
    cropped_bio: &BiophysicsSummaryDto,
    cropped_protein_sol: Option<f32>,
    (cropped_cp, cropped_buf, cropped_cap): (
        CleavageMatureProfileDto,
        IsoelectricBufferAuditDto,
        TerminalBoundaryCapAuditDto,
    ),
    cropped_motifs: &[StructuredLiabilityMotif],
    cropped_surface_audit: Option<&ChainSurfaceAuditDto>,
) -> ChainViabilityDto {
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
    view.has_signal_peptide = cropped_sp.is_some();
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
mod p1_5_excised_sse_and_chaperone_tests {
    use super::*;
    use pvault_3d::nerf::BackboneResidueAtoms;
    use pvault_core::types::{Construct, ModelAtom, Pos0, RawRefSeqSegment, StructureSource};

    fn make_synthetic_p3d(
        residues: Vec<Residue>,
        atoms0: Vec<BackboneResidueAtoms>,
        ref_segments: Vec<RawRefSeqSegment>,
    ) -> PrecomputedCluster3d {
        let len = residues.len();
        let len_u16 = u16::try_from(len).expect("u16");
        let mut frame =
            pvault_3d::nerf::AnchoredTorsionFrame::from_cartesian(&residues, &atoms0, None)
                .expect("valid frame");
        frame.quality_q = vec![20u8; len];
        let resolved = pvault_storage::p3d::ResolvedSequenceEnsemble3D {
            source: pvault_storage::p3d::EnsembleResolutionSource::LinkedStructureVault {
                chain_id: pvault_core::types::P3dChainId::new(0).expect("cid"),
            },
            structure_source: Some(StructureSource::WwPdb),
            license: None,
            chain_residues: residues.clone(),
            ensemble: pvault_storage::p3d::StoredEnsemble3D {
                state0: frame,
                variant_deltas: Vec::new(),
            },
            states_3di: Some(pvault_3d::state3di::extract_3di_sequence(&atoms0)),
            span: pvault_core::types::CanonicalSpan0::from_raw(0, len_u16),
            full_chain_len: Some(len_u16),
            termini: pvault_core::types::SequenceTermini::BOTH_INTACT,
            ref_segments,
            seqres_n_lead: 0,
            seqres_c_tail: 0,
            mean_plddt: None,
            mean_b_factor: Some(20.0),
            resolution_angstroms: Some(1.5),
            primary_accession: Some("2QLE_B".to_owned()),
            secondary_accession: Some("P42212".to_owned()),
            bound_cofactors: Vec::new(),
            cofactor_contact_positions: Vec::new(),
        };
        PrecomputedCluster3d {
            rep_residues: residues,
            resolved_3d: resolved,
            atoms0,
        }
    }

    fn make_dssp(states: Vec<SecondaryStructure>) -> DsspAssignment {
        DsspAssignment {
            states,
            helix_pct: 0.0,
            sheet_pct: 0.0,
            coil_pct: 0.0,
        }
    }

    fn make_atom(n: [f32; 3], ca: [f32; 3], c: [f32; 3], o: [f32; 3]) -> BackboneResidueAtoms {
        BackboneResidueAtoms {
            n,
            ca,
            c,
            o,
            cb: [ca[0], ca[1], ca[2] + 1.5],
        }
    }

    fn make_packed_hairpin_atoms(n_len: usize, core_len: usize) -> Vec<BackboneResidueAtoms> {
        let total = n_len + core_len;
        let mut atoms = Vec::with_capacity(total);
        // Build two closely packed antiparallel chains (5.0 Å apart, 3.8 Å step along x)
        // with a tight hairpin turn at the junction so N-part packs tightly against core.
        for i in 0..n_len {
            let x = (n_len - 1 - i) as f32 * 3.8;
            atoms.push(make_atom(
                [x + 1.3, 0.0, 0.0],
                [x, 0.0, 0.0],
                [x - 1.3, 0.0, 0.0],
                [x - 1.3, 1.2, 0.0],
            ));
        }
        for j in 0..core_len {
            let x = (j as f32) * 3.8;
            let y = 5.0;
            atoms.push(make_atom(
                [x - 1.3, y, 0.0],
                [x, y, 0.0],
                [x + 1.3, y, 0.0],
                [x + 1.3, y + 1.2, 0.0],
            ));
        }
        if n_len > 0 && core_len > 0 {
            let b = n_len - 1;
            atoms[b].c = [0.0, 2.0, 0.0];
            atoms[n_len].n = [0.0, 3.3, 0.0];
        }
        atoms
    }

    fn make_two_autonomous_globules_atoms(
        dom_a_len: usize,
        dom_b_len: usize,
    ) -> Vec<BackboneResidueAtoms> {
        let mut atoms = Vec::with_capacity(dom_a_len + dom_b_len);
        for i in 0..dom_a_len {
            let x = ((i % 4) as f32) * 3.5;
            let y = (((i / 4) % 4) as f32) * 3.5;
            let z = ((i / 16) as f32) * 3.5;
            atoms.push(make_atom(
                [x - 0.6, y, z],
                [x, y, z],
                [x + 0.6, y, z],
                [x + 0.6, y + 1.2, z],
            ));
        }
        for j in 0..dom_b_len {
            let x = 14.0 + ((j % 4) as f32) * 3.5;
            let y = (((j / 4) % 4) as f32) * 3.5;
            let z = ((j / 16) as f32) * 3.5;
            atoms.push(make_atom(
                [x - 0.6, y, z],
                [x, y, z],
                [x + 0.6, y, z],
                [x + 0.6, y + 1.2, z],
            ));
        }
        atoms
    }

    #[test]
    fn inv3_chimeric_ref_segment_spillover_returns_heterologous_fusion() {
        let mut acc_mbp = [0u8; 16];
        acc_mbp[..6].copy_from_slice(b"P0AEX9");
        let mut acc_mcl1 = [0u8; 16];
        acc_mcl1[..6].copy_from_slice(b"Q07820");
        let segs = vec![
            RawRefSeqSegment {
                chain_atom_start: 0,
                chain_atom_end: 40,
                ref_start_1based: 1,
                ref_end_1based: 40,
                ref_accession: acc_mbp,
                flags: 0,
                reserved: [0; 7],
            },
            RawRefSeqSegment {
                chain_atom_start: 40,
                chain_atom_end: 80,
                ref_start_1based: 1,
                ref_end_1based: 40,
                ref_accession: acc_mcl1,
                flags: 0,
                reserved: [0; 7],
            },
        ];
        // Construct matches MBP (0..40) plus 4-aa C-terminal spillover into MCL1 (40..44)
        let active_res: Vec<Residue> = (0..80)
            .map(|i| if i < 40 { Residue::A } else { Residue::L })
            .collect();
        let cargo_res: Vec<Residue> = (0..44)
            .map(|i| if i < 40 { Residue::A } else { Residue::K })
            .collect();
        let mut a2c: Vec<Option<Pos0<Construct>>> = vec![None; 80];
        let mut c2a: Vec<Option<Pos0<ModelAtom>>> = vec![None; 44];
        for i in 0..44 {
            a2c[i] = Pos0::new(u16::try_from(i).expect("u16"));
            c2a[i] = Pos0::new(u16::try_from(i).expect("u16"));
        }
        let proj = crate::projection::AtomConstructProjection {
            atom_to_construct: a2c,
            construct_to_atom: c2a,
            is_identity: false,
        };
        assert_eq!(
            classify_chimeric_terminus_relation(&segs, &proj, &active_res, &cargo_res, 43, 44),
            Some(TemplateTerminusRelation::HeterologousFusionSegment),
            "4-aa fusion-chaperone spillover must NOT trigger IntraDomainTruncation"
        );
        assert_eq!(
            classify_chimeric_terminus_relation(&segs, &proj, &active_res, &cargo_res, 30, 31),
            Some(TemplateTerminusRelation::IntraDomainTruncation)
        );
    }

    #[test]
    fn inv3_excised_packed_terminal_sse_fires_on_gfp_n20_and_abstains_on_coil() {
        let n_excised = 16usize;
        let core_len = 40usize;
        let total = n_excised + core_len;
        let res = vec![Residue::V; total];
        let atoms = make_packed_hairpin_atoms(n_excised, core_len);
        let p3d = make_synthetic_p3d(res.clone(), atoms, Vec::new());
        let mut a2c: Vec<Option<Pos0<Construct>>> = vec![None; total];
        let mut c2a: Vec<Option<Pos0<ModelAtom>>> = vec![None; core_len + 1];
        let mut cargo = vec![Residue::M];
        cargo.extend_from_slice(&res[n_excised..]);
        for j in 0..core_len {
            a2c[n_excised + j] = Pos0::new(u16::try_from(j + 1).expect("u16"));
            c2a[j + 1] = Pos0::new(u16::try_from(n_excised + j).expect("u16"));
        }
        let proj = crate::projection::AtomConstructProjection {
            atom_to_construct: a2c,
            construct_to_atom: c2a,
            is_identity: false,
        };
        let mut states = vec![SecondaryStructure::Loop; total];
        for s in &mut states[5..14] {
            *s = SecondaryStructure::Sheet;
        }
        for s in &mut states[n_excised + 2..total - 2] {
            *s = SecondaryStructure::Sheet;
        }
        let dssp = make_dssp(states);
        let ctx = DsspChainBoundaryCtx {
            p3d: &p3d,
            proj: &proj,
            afdb_ref: None,
            vault_ref: None,
            cargo_residues: &cargo,
            cargo_offset0: 0,
            is_exact_member: false,
            is_high_identity_template: true,
            raw_core_s0: 0,
            raw_core_e0: cargo.len() - 1,
            canon_gaps: Cow::Borrowed(&[]),
            quality: p3d.quality_track(),
            exp_z: None,
            dssp_cache: None,
        };
        assert_eq!(
            ctx.resolve_n_boundary_anchor(0),
            Some((
                1,
                n_excised,
                TerminusAnchorKind::SyntheticInitiatorMetOffset,
            )),
            "synthetic initiator Met must step to cargo[1] -> ref_n0=16"
        );
        assert_eq!(
            ctx.detect_excised_packed_terminal_sse(
                &dssp,
                false,
                n_excised,
                (n_excised, total - 1),
            ),
            Some(SecondaryStructure::Sheet),
            "excised packed β-strand with turn boundary must fire"
        );
        let dssp_coil = make_dssp(vec![SecondaryStructure::Loop; total]);
        assert_eq!(
            ctx.detect_excised_packed_terminal_sse(
                &dssp_coil,
                false,
                n_excised,
                (n_excised, total - 1),
            ),
            None
        );
    }

    #[test]
    fn inv3_siddiqui_barton_guard_separates_autonomous_domain_from_excised_half_domain() {
        let dom_a_len = 48usize;
        let dom_b_len = 48usize;
        let two_atoms = make_two_autonomous_globules_atoms(dom_a_len, dom_b_len);
        let two_res = vec![Residue::A; dom_a_len + dom_b_len];
        let two_p3d = make_synthetic_p3d(two_res.clone(), two_atoms, Vec::new());
        let two_proj = crate::projection::AtomConstructProjection {
            atom_to_construct: vec![None; dom_a_len + dom_b_len],
            construct_to_atom: vec![None; dom_b_len],
            is_identity: false,
        };
        let two_ctx = DsspChainBoundaryCtx {
            p3d: &two_p3d,
            proj: &two_proj,
            afdb_ref: None,
            vault_ref: None,
            cargo_residues: &two_res[dom_a_len..],
            cargo_offset0: 0,
            is_exact_member: false,
            is_high_identity_template: true,
            raw_core_s0: 0,
            raw_core_e0: dom_b_len - 1,
            canon_gaps: Cow::Borrowed(&[]),
            quality: two_p3d.quality_track(),
            exp_z: None,
            dssp_cache: None,
        };
        assert!(
            !two_ctx.excised_flank_passes_siddiqui_barton_guard(
                false,
                dom_a_len,
                None,
                dom_a_len..(dom_a_len + dom_b_len),
            ),
            "autonomous excised domain (>= 40 aa, N_AA >= N_AB) must be protected by Siddiqui-Barton guard"
        );

        let n_exc = 44usize;
        let n_core = 44usize;
        let atoms = make_packed_hairpin_atoms(n_exc, n_core);
        let res = vec![Residue::V; n_exc + n_core];
        let p3d = make_synthetic_p3d(res.clone(), atoms, Vec::new());
        let proj = crate::projection::AtomConstructProjection {
            atom_to_construct: vec![None; n_exc + n_core],
            construct_to_atom: vec![None; n_core],
            is_identity: false,
        };
        let ctx = DsspChainBoundaryCtx {
            p3d: &p3d,
            proj: &proj,
            afdb_ref: None,
            vault_ref: None,
            cargo_residues: &res[n_exc..],
            cargo_offset0: 0,
            is_exact_member: false,
            is_high_identity_template: true,
            raw_core_s0: 0,
            raw_core_e0: n_core - 1,
            canon_gaps: Cow::Borrowed(&[]),
            quality: p3d.quality_track(),
            exp_z: None,
            dssp_cache: None,
        };
        assert!(
            ctx.excised_flank_passes_siddiqui_barton_guard(
                false,
                n_exc,
                None,
                n_exc..(n_exc + n_core),
            ),
            "genuinely excised half-domain (N_AB > N_AA) must trigger ExcisedPackedTerminalSse"
        );
    }

    fn eval_n_mid_element_snap_case(
        with_synthetic_met: bool,
        core_len: usize,
        delta_to_loop: usize,
    ) -> DsspTerminalCutEvidence {
        let ref_n0 = 4usize;
        let met_off = usize::from(with_synthetic_met);
        let mapped_len = core_len - met_off;
        let total = ref_n0 + mapped_len;
        let res = vec![Residue::A; total];
        let atoms: Vec<BackboneResidueAtoms> = (0..total)
            .map(|i| {
                let x = (i as f32) * 3.8;
                make_atom(
                    [x - 1.3, 0.0, 0.0],
                    [x, 0.0, 0.0],
                    [x + 1.3, 0.0, 0.0],
                    [x + 1.3, 1.2, 0.0],
                )
            })
            .collect();
        let p3d = make_synthetic_p3d(res.clone(), atoms, Vec::new());
        let mut cargo = Vec::with_capacity(core_len);
        if with_synthetic_met {
            cargo.push(Residue::M);
        }
        cargo.extend_from_slice(&res[ref_n0..total]);
        let mut a2c: Vec<Option<Pos0<Construct>>> = vec![None; total];
        let mut c2a: Vec<Option<Pos0<ModelAtom>>> = vec![None; core_len];
        for j in 0..mapped_len {
            let q = j + met_off;
            let a = ref_n0 + j;
            a2c[a] = Pos0::new(u16::try_from(q).expect("u16"));
            c2a[q] = Pos0::new(u16::try_from(a).expect("u16"));
        }
        let proj = crate::projection::AtomConstructProjection {
            atom_to_construct: a2c,
            construct_to_atom: c2a,
            is_identity: false,
        };
        let mut states = vec![SecondaryStructure::Loop; total];
        for s in &mut states[0..(ref_n0 + delta_to_loop)] {
            *s = SecondaryStructure::Helix;
        }
        let cleavage = CleavageMatureProfileDto::default();
        let mut ctx = DsspChainBoundaryCtx {
            p3d: &p3d,
            proj: &proj,
            afdb_ref: None,
            vault_ref: None,
            cargo_residues: &cargo,
            cargo_offset0: 0,
            is_exact_member: false,
            is_high_identity_template: true,
            raw_core_s0: 0,
            raw_core_e0: cargo.len(),
            canon_gaps: Cow::Borrowed(&[]),
            quality: p3d.quality_track(),
            exp_z: None,
            dssp_cache: Some(make_dssp(states)),
        };
        let spec = DsspSliceBoundarySpec {
            raw_slice: PolypeptideSlice::full_length(&cargo),
            slice_offset0: 0,
            slice_len: cargo.len(),
            slice_cleavage: &cleavage,
        };
        ctx.evaluate_slice_cuts(&spec)
    }

    #[test]
    fn inv3_synthetic_met_mid_element_snap_accounts_for_met_offset_and_min_core_len() {
        let ev_d1 = eval_n_mid_element_snap_case(true, MIN_MATURE_CORE_LEN + 10, 1);
        let n_d1 = ev_d1.n_cut.expect("MidElementCut must fire for delta=1");
        assert_eq!(n_d1.construct_pos_1based, 1);
        assert_eq!(
            n_d1.inward_loop_snap_1based,
            Some(3),
            "SyntheticInitiatorMetOffset delta=1 must snap to 1 + 1 + 1 = 3 (first Loop residue)"
        );

        let ev_d2 = eval_n_mid_element_snap_case(true, MIN_MATURE_CORE_LEN + 10, 2);
        let n_d2 = ev_d2.n_cut.expect("MidElementCut must fire for delta=2");
        assert_eq!(
            n_d2.inward_loop_snap_1based,
            Some(4),
            "SyntheticInitiatorMetOffset delta=2 must snap to 1 + 1 + 2 = 4"
        );

        let ev_too_short = eval_n_mid_element_snap_case(true, MIN_MATURE_CORE_LEN + 1, 1);
        assert_eq!(
            ev_too_short
                .n_cut
                .expect("cut fires")
                .inward_loop_snap_1based,
            None,
            "snapping Met + 1 severed SSE residue from MIN_MATURE_CORE_LEN + 1 violates MIN_MATURE_CORE_LEN"
        );

        let ev_exact_min = eval_n_mid_element_snap_case(true, MIN_MATURE_CORE_LEN + 2, 1);
        assert_eq!(
            ev_exact_min
                .n_cut
                .expect("cut fires")
                .inward_loop_snap_1based,
            Some(3),
            "exact MIN_MATURE_CORE_LEN remaining after Met + 1 snap must succeed"
        );

        let ev_direct_ok = eval_n_mid_element_snap_case(false, MIN_MATURE_CORE_LEN + 1, 1);
        assert_eq!(
            ev_direct_ok
                .n_cut
                .expect("cut fires")
                .inward_loop_snap_1based,
            Some(2),
            "DirectBoundary delta=1 snaps to 1 + 0 + 1 = 2"
        );

        let ev_direct_short = eval_n_mid_element_snap_case(false, MIN_MATURE_CORE_LEN, 1);
        assert_eq!(
            ev_direct_short
                .n_cut
                .expect("cut fires")
                .inward_loop_snap_1based,
            None,
            "DirectBoundary delta=1 from MIN_MATURE_CORE_LEN must not snap below MIN_MATURE_CORE_LEN"
        );
    }
}
