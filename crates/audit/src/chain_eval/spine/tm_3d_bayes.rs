//! 3D TM-Helix Slab / Globular-Fold / Domain-Context Classification, Bayesian TM Filtering, & Loop-Sidedness BP.

use crate::chain_eval::PrecomputedChainSpine;
use pvault_core::biophysics::{
    BiophysicsSummaryDto, ConstructCompartmentIntent, SignalPeptideOverride, SolubleCoreCropDto,
    SolubleCoreCropRequest, TmSpanOverride, TopologySpanKind,
    compute_soluble_core_crop_with_request,
};
use pvault_core::types::{PolypeptideSlice, Residue};

#[inline]
fn raw_span_overlaps(a: [u16; 2], b: [u16; 2]) -> bool {
    a[0] <= b[1] && b[0] <= a[1]
}

/// Returns `true` iff a polymer chain break (`PolymerGapRun::atom_idx`, the 0-based `ModelAtomIdx0`
/// immediately following the break per `raw_p3d/mod.rs`) lies strictly between `prev` and `a_idx`.
#[inline]
fn span_transition_crosses_gap(
    prev: usize,
    a_idx: usize,
    gap_runs: &[pvault_3d::PolymerGapRun],
) -> bool {
    let (lo, hi) = if prev <= a_idx {
        (prev, a_idx)
    } else {
        (a_idx, prev)
    };
    gap_runs.iter().any(|g| {
        let gs = usize::from(g.atom_idx);
        lo < gs && gs <= hi
    })
}

fn collect_modeled_ca_atoms_in_span(
    track: crate::crop_3d::Tm3dTemplateTrack<'_>,
    span: [u16; 2],
) -> (Vec<[f32; 3]>, usize, bool) {
    let s0 = usize::from(span[0].saturating_sub(1));
    let e0 = usize::from(span[1]);
    let atoms0 = &track.p3d_ctx.atoms0;
    let gap_runs = &track.p3d_ctx.resolved_3d.ensemble.state0.gap_runs;
    let mut coords = Vec::new();
    let mut prev_atom: Option<usize> = None;
    let mut crosses_gap = false;
    for q0 in s0..e0 {
        if let Some(a_idx) = track.proj.construct_to_atom_usize(q0)
            && let Some(atom) = atoms0.get(a_idx)
            && atom.ca.iter().all(|c| c.is_finite())
        {
            if let Some(prev) = prev_atom
                && span_transition_crosses_gap(prev, a_idx, gap_runs)
            {
                crosses_gap = true;
            }
            prev_atom = Some(a_idx);
            coords.push(atom.ca);
        }
    }
    let span_len = e0.saturating_sub(s0).max(1);
    (coords, span_len, crosses_gap)
}

fn count_inter_helix_ca_contacts(a: &[[f32; 3]], b: &[[f32; 3]], cutoff_sq: f32) -> usize {
    let mut contacts = 0usize;
    for ca_i in a {
        for ca_j in b {
            let dx = ca_i[0] - ca_j[0];
            let dy = ca_i[1] - ca_j[1];
            let dz = ca_i[2] - ca_j[2];
            if dx * dx + dy * dy + dz * dz <= cutoff_sq {
                contacts += 1;
            }
        }
    }
    contacts
}

fn primary_tracks_span_as_beta_sheet_majority(
    primary: crate::crop_3d::Tm3dTemplateTrack<'_>,
    span: [u16; 2],
    dssp_cache: &mut Option<Vec<pvault_core::types::SecondaryStructure>>,
) -> bool {
    let atoms0 = &primary.p3d_ctx.atoms0;
    let states = dssp_cache.get_or_insert_with(|| {
        let gap_runs = &primary.p3d_ctx.resolved_3d.ensemble.state0.gap_runs;
        pvault_3d::dssp::compute_dssp_secondary_structure_with_gaps(atoms0, None, gap_runs).states
    });
    let s0 = usize::from(span[0].saturating_sub(1));
    let e0 = usize::from(span[1]);
    let mut modeled = 0usize;
    let mut sheet = 0usize;
    for q0 in s0..e0 {
        if let Some(a_idx) = primary.proj.construct_to_atom_usize(q0)
            && let Some(&ss) = states.get(a_idx)
        {
            modeled += 1;
            if ss == pvault_core::types::SecondaryStructure::Sheet {
                sheet += 1;
            }
        }
    }
    modeled > 0 && sheet.saturating_mul(2) >= modeled
}

/// Experimental-first dual-track AFDB rescue merger (`INV-W2A-TM-COOP-DSSP-3`): merges strictly
/// newly rescued AFDB spans (disjoint from both `initial_tms` and `primary_spans`) when `primary`
/// either leaves `< 50%` modeled / crosses a polymer gap, OR models `>= 50%` without β-sheet
/// contradiction while packing (`>= 3` Cα–Cα contacts `<= 12.0 Å`) against the primary TM bundle
/// (rescuing cryo-EM kinked `NPxxY` TM7 on `7DHI_R`).
fn merge_afdb_rescued_spans_into_primary(
    initial_tms: &[[u16; 2]],
    primary_spans: &mut Vec<pvault_core::biophysics::TopologySpanDto>,
    afdb_spans: &[pvault_core::biophysics::TopologySpanDto],
    primary: crate::crop_3d::Tm3dTemplateTrack<'_>,
    rescued_spans_out: &mut Vec<[u16; 2]>,
) -> bool {
    let primary_tm_coords: Vec<Vec<[f32; 3]>> = primary_spans
        .iter()
        .map(|s| {
            collect_modeled_ca_atoms_in_span(primary, [s.span.start_1based(), s.span.end_1based()])
                .0
        })
        .collect();
    let mut dssp_cache = None;
    let mut added = false;
    for cand in afdb_spans {
        let cand_raw = [cand.span.start_1based(), cand.span.end_1based()];
        if initial_tms
            .iter()
            .any(|&init| raw_span_overlaps(cand_raw, init))
            || primary_spans
                .iter()
                .any(|p| raw_span_overlaps(cand_raw, [p.span.start_1based(), p.span.end_1based()]))
        {
            continue;
        }
        let (cand_coords, span_len, crosses_gap) =
            collect_modeled_ca_atoms_in_span(primary, cand_raw);
        let sparse_or_gapped = crosses_gap || cand_coords.len().saturating_mul(2) < span_len;
        let packs_against_bundle = !sparse_or_gapped
            && !primary_tracks_span_as_beta_sheet_majority(primary, cand_raw, &mut dssp_cache)
            && primary_tm_coords
                .iter()
                .any(|other| count_inter_helix_ca_contacts(&cand_coords, other, 144.0) >= 3);
        if sparse_or_gapped || packs_against_bundle {
            primary_spans.push(*cand);
            rescued_spans_out.push(cand_raw);
            added = true;
        }
    }
    if added {
        primary_spans.sort_by_key(|s| (s.span.start_1based(), s.span.end_1based()));
    }
    added
}

fn corroborate_crop_tm_spans_with_spine_3d(
    construct_slice: PolypeptideSlice<'_>,
    intent: ConstructCompartmentIntent,
    effective_sp_override: SignalPeptideOverride,
    has_signal_peptide: bool,
    spine: &PrecomputedChainSpine,
    crop: &mut SolubleCoreCropDto,
) -> (bool, Vec<[u16; 2]>) {
    let primary = spine
        .pre_resolved_3d
        .as_deref()
        .zip(spine.core.projection.as_ref())
        .map(|(p3d_ctx, proj)| crate::crop_3d::Tm3dTemplateTrack { p3d_ctx, proj });
    let afdb_fallback =
        spine
            .core
            .afdb_disorder_track
            .as_ref()
            .map(|t| crate::crop_3d::Tm3dTemplateTrack {
                p3d_ctx: t.p3d.as_ref(),
                proj: &t.projection,
            });
    let initial_tms: Vec<[u16; 2]> = crop
        .topology_spans
        .iter()
        .filter(|s| s.kind == TopologySpanKind::TransmembraneHelix)
        .map(|s| [s.span.start_1based(), s.span.end_1based()])
        .collect();
    let mut outcome = crate::crop_3d::corroborate_tm_spans_with_3d(
        construct_slice.residues(),
        crop,
        has_signal_peptide,
        primary,
        afdb_fallback,
    );
    let mut rescued_spans: Vec<[u16; 2]> = outcome
        .tm_spans
        .iter()
        .map(|s| [s.span.start_1based(), s.span.end_1based()])
        .filter(|&raw| !initial_tms.iter().any(|&init| raw_span_overlaps(raw, init)))
        .collect();
    let mut merged_afdb = false;
    if let (Some(prim_track), Some(afdb_track)) = (primary, afdb_fallback)
        && outcome.tm_spans.len() >= 2
    {
        let outcome_afdb = crate::crop_3d::corroborate_tm_spans_with_3d(
            construct_slice.residues(),
            crop,
            has_signal_peptide,
            Some(afdb_track),
            None,
        );
        if outcome_afdb.rescued_multipass_count > 0 {
            merged_afdb = merge_afdb_rescued_spans_into_primary(
                &initial_tms,
                &mut outcome.tm_spans,
                &outcome_afdb.tm_spans,
                prim_track,
                &mut rescued_spans,
            );
        }
    }
    if !outcome.modified() && !merged_afdb {
        return (false, rescued_spans);
    }
    *crop = compute_soluble_core_crop_with_request(&SolubleCoreCropRequest {
        slice: construct_slice,
        explicit_anchors: &spine.core.anchors,
        sp_override: effective_sp_override,
        intent,
        tm_override: TmSpanOverride::Corroborated3d(&outcome.tm_spans),
    });
    if let Some(track) = spine.disorder_track() {
        crate::crop_3d::subtract_3d_modeled_structured_from_idr_spans(
            crop,
            construct_slice.len(),
            track,
            &spine.core.anchors,
            None,
        );
    }
    (true, rescued_spans)
}

fn span_ca_end_to_end_vec_and_sq(coords: &[[f32; 3]]) -> Option<([f32; 3], f32)> {
    let first = *coords.first()?;
    let last = *coords.last()?;
    let dx = last[0] - first[0];
    let dy = last[1] - first[1];
    let dz = last[2] - first[2];
    Some(([dx, dy, dz], dx * dx + dy * dy + dz * dz))
}

fn helix_axes_bilayer_aligned(v1: [f32; 3], sq1: f32, v2: [f32; 3], sq2: f32) -> bool {
    const MIN_ABS_COS: f32 = 0.45;
    if sq1 <= 0.0 || sq2 <= 0.0 {
        return false;
    }
    let dot = v1[0] * v2[0] + v1[1] * v2[1] + v1[2] * v2[2];
    (dot * dot) >= (MIN_ABS_COS * MIN_ABS_COS) * sq1 * sq2
}

pub(super) fn classify_tm_helix_3d_slab_evidence(
    tm_idx: usize,
    tm_spans: &[pvault_core::biophysics::TopologySpanDto],
    rescued_spans: &[[u16; 2]],
    spine: &PrecomputedChainSpine,
) -> pvault_core::biophysics::Tm3dSlabEvidence {
    use pvault_core::biophysics::Tm3dSlabEvidence;

    // White & Wimley (1999) / Hessa (2007): hydrocarbon bilayer core (~30 A); genuine spanning
    // TM helices (including proline-kinked GPCR TM7 >= 22 A) exceed 18.0 A end-to-end Ca span,
    // whereas folded globular/surface hairpin loops (< 16.0 A, e.g. CYP3A4 F-G loop ~11.9 A)
    // physically cannot traverse the lipid bilayer.
    const MIN_BILAYER_SPAN_SQ: f32 = 18.0 * 18.0;
    const MAX_NON_SPANNING_LOOP_SQ: f32 = 16.0 * 16.0;

    let raw = [
        tm_spans[tm_idx].span.start_1based(),
        tm_spans[tm_idx].span.end_1based(),
    ];
    if rescued_spans.iter().any(|&r| raw_span_overlaps(raw, r)) {
        return Tm3dSlabEvidence::CorroboratedByBundleSlab;
    }
    let primary = spine
        .pre_resolved_3d
        .as_deref()
        .zip(spine.core.projection.as_ref())
        .map(|(p3d_ctx, proj)| crate::crop_3d::Tm3dTemplateTrack { p3d_ctx, proj });
    let afdb = spine
        .core
        .afdb_disorder_track
        .as_ref()
        .map(|t| crate::crop_3d::Tm3dTemplateTrack {
            p3d_ctx: t.p3d.as_ref(),
            proj: &t.projection,
        });
    for track in [primary, afdb].into_iter().flatten() {
        let (coords_i, len_i, crosses_gap_i) = collect_modeled_ca_atoms_in_span(track, raw);
        if coords_i.len().saturating_mul(10) < len_i.saturating_mul(7) {
            continue;
        }
        let Some((vec_i, sq_i)) = span_ca_end_to_end_vec_and_sq(&coords_i) else {
            continue;
        };
        if !crosses_gap_i && coords_i.len() >= 15 && sq_i < MAX_NON_SPANNING_LOOP_SQ {
            return Tm3dSlabEvidence::DisprovedSolubleNonSlab;
        }
        if tm_spans.len() < 2 || sq_i < MIN_BILAYER_SPAN_SQ {
            continue;
        }
        for (j, other) in tm_spans.iter().enumerate() {
            if j == tm_idx {
                continue;
            }
            // Isolated 2-helix pairs in soluble α-solenoids (e.g. Huntingtin HEAT repeats with
            // Hessa ΔG_app = +1.56 & -0.20 kcal/mol) pack antiparallel at ~28 Å without forming a
            // membrane bundle; require at least one genuinely hydrophobic helix (ΔG_app <= -0.50)
            // before stamping a 2-span-only pair as `CorroboratedByBundleSlab`.
            if tm_spans.len() == 2 && tm_spans[tm_idx].peak_score.max(other.peak_score) < 0.50 {
                continue;
            }
            let (coords_j, len_j, _) = collect_modeled_ca_atoms_in_span(
                track,
                [other.span.start_1based(), other.span.end_1based()],
            );
            if coords_j.len().saturating_mul(10) < len_j.saturating_mul(7) {
                continue;
            }
            let Some((vec_j, sq_j)) = span_ca_end_to_end_vec_and_sq(&coords_j) else {
                continue;
            };
            if sq_j >= MIN_BILAYER_SPAN_SQ
                && helix_axes_bilayer_aligned(vec_i, sq_i, vec_j, sq_j)
                && count_inter_helix_ca_contacts(&coords_i, &coords_j, 196.0) >= 3
            {
                return Tm3dSlabEvidence::CorroboratedByBundleSlab;
            }
        }
    }
    Tm3dSlabEvidence::Unmodeled
}

fn pdom_span_is_modeled_globular_3d(
    pdom_span: [u16; 2],
    tm_span: [u16; 2],
    spine: &PrecomputedChainSpine,
) -> bool {
    let primary = spine
        .pre_resolved_3d
        .as_deref()
        .zip(spine.core.projection.as_ref())
        .map(|(p3d_ctx, proj)| crate::crop_3d::Tm3dTemplateTrack { p3d_ctx, proj });
    let afdb = spine
        .core
        .afdb_disorder_track
        .as_ref()
        .map(|t| crate::crop_3d::Tm3dTemplateTrack {
            p3d_ctx: t.p3d.as_ref(),
            proj: &t.projection,
        });
    let s0 = usize::from(pdom_span[0].saturating_sub(1));
    let e0 = usize::from(pdom_span[1]);
    let tm_s0 = usize::from(tm_span[0].saturating_sub(1));
    let tm_e0 = usize::from(tm_span[1]);
    let dom_len = e0.saturating_sub(s0).max(1);
    for track in [primary, afdb].into_iter().flatten() {
        let mut modeled = 0usize;
        let mut n_flank_modeled = 0usize;
        let mut c_flank_modeled = 0usize;
        for q0 in s0..e0 {
            if track.proj.construct_to_atom_usize(q0).is_some() {
                modeled += 1;
                if q0 < tm_s0 {
                    n_flank_modeled += 1;
                } else if q0 >= tm_e0 {
                    c_flank_modeled += 1;
                }
            }
        }
        if modeled >= 100
            && modeled.saturating_mul(10) >= dom_len.saturating_mul(7)
            && n_flank_modeled >= 15
            && c_flank_modeled >= 15
        {
            return true;
        }
    }
    false
}

fn tm_span_is_embedded_in_3d_globular_fold(
    tm_span: [u16; 2],
    all_tms: &[pvault_core::biophysics::TopologySpanDto],
    spine: &PrecomputedChainSpine,
) -> bool {
    const MIN_TOTAL_STRUCTURED_AA: usize = 200;
    const MIN_FLANK_STRUCTURED_AA: usize = 60;
    const JUXTAMEMBRANE_TIP_TRIM_AA: usize = 4;
    const MIN_CORE_TM_ATOMS: usize = 9;
    const NON_TM_CONTACT_DIST_SQ_A2: f32 = 8.0 * 8.0;
    const NON_TM_SEQ_EXCLUSION_AA: u16 = 8;
    const MIN_NON_TM_PACKING_CONTACTS: usize = 10;

    let primary = spine
        .pre_resolved_3d
        .as_deref()
        .zip(spine.core.projection.as_ref())
        .map(|(p3d_ctx, proj)| crate::crop_3d::Tm3dTemplateTrack { p3d_ctx, proj });
    let afdb = spine
        .core
        .afdb_disorder_track
        .as_ref()
        .map(|t| crate::crop_3d::Tm3dTemplateTrack {
            p3d_ctx: t.p3d.as_ref(),
            proj: &t.projection,
        });
    let tm_s0 = usize::from(tm_span[0].saturating_sub(1));
    let tm_e0 = usize::from(tm_span[1]);
    for track in [primary, afdb].into_iter().flatten() {
        let (tm_coords, tm_len, _) = collect_modeled_ca_atoms_in_span(track, tm_span);
        if tm_coords.len() < JUXTAMEMBRANE_TIP_TRIM_AA * 2 + MIN_CORE_TM_ATOMS
            || tm_coords.len().saturating_mul(10) < tm_len.saturating_mul(7)
        {
            continue;
        }
        // Measure packing strictly against the mid-bilayer central core (trimming N/C tips) so
        // real single-pass 1-TM helices cannot accumulate contacts from juxtamembrane/ectodomain
        // interfaces or vacuum helix-end geometry.
        let core_tm_coords =
            &tm_coords[JUXTAMEMBRANE_TIP_TRIM_AA..(tm_coords.len() - JUXTAMEMBRANE_TIP_TRIM_AA)];
        let quality = track.p3d_ctx.quality_track();
        let exp_z = match quality {
            pvault_3d::PerResidue3dQuality::ExperimentalHalfBFactor(qs) => Some(
                pvault_3d::compute_experimental_bfactor_z_scores(qs, track.p3d_ctx.atoms0.len()),
            ),
            pvault_3d::PerResidue3dQuality::Unannotated
            | pvault_3d::PerResidue3dQuality::PredictedPlddt(_) => None,
        };
        let n_construct = track.proj.construct_to_atom.len();
        let mut total_structured = 0usize;
        let mut n_flank_structured = 0usize;
        let mut c_flank_structured = 0usize;
        let mut non_tm_contacts = 0usize;
        for q0 in 0..n_construct {
            let Some(a_idx) = track.proj.construct_to_atom_usize(q0) else {
                continue;
            };
            let Some(atom) = track.p3d_ctx.atoms0.get(a_idx) else {
                continue;
            };
            if !atom.ca.iter().all(|c| c.is_finite())
                || !quality.is_globular_structured_at(exp_z.as_deref(), a_idx)
            {
                continue;
            }
            total_structured += 1;
            if q0 < tm_s0 {
                n_flank_structured += 1;
            } else if q0 >= tm_e0 {
                c_flank_structured += 1;
            }
            if non_tm_contacts >= MIN_NON_TM_PACKING_CONTACTS {
                continue;
            }
            let q1 = u16::try_from(q0 + 1).unwrap_or(u16::MAX);
            let near_any_tm = all_tms.iter().any(|t| {
                q1 >= t
                    .span
                    .start_1based()
                    .saturating_sub(NON_TM_SEQ_EXCLUSION_AA)
                    && q1 <= t.span.end_1based().saturating_add(NON_TM_SEQ_EXCLUSION_AA)
            });
            if !near_any_tm
                && core_tm_coords.iter().any(|&c| {
                    let dx = atom.ca[0] - c[0];
                    let dy = atom.ca[1] - c[1];
                    let dz = atom.ca[2] - c[2];
                    dx * dx + dy * dy + dz * dz <= NON_TM_CONTACT_DIST_SQ_A2
                })
            {
                non_tm_contacts += 1;
            }
        }
        if total_structured >= MIN_TOTAL_STRUCTURED_AA
            && n_flank_structured >= MIN_FLANK_STRUCTURED_AA
            && c_flank_structured >= MIN_FLANK_STRUCTURED_AA
            && non_tm_contacts >= MIN_NON_TM_PACKING_CONTACTS
        {
            return true;
        }
    }
    false
}

fn classify_tm_helix_domain_context(
    tm_span: [u16; 2],
    all_tms: &[pvault_core::biophysics::TopologySpanDto],
    slab_3d: pvault_core::biophysics::Tm3dSlabEvidence,
    pre_domak_pdom: &crate::linkers_orthologs::PreDomakPdomResult,
    spine: &PrecomputedChainSpine,
) -> pvault_core::biophysics::TmHelixDomainContext {
    use pvault_core::biophysics::{Tm3dSlabEvidence, TmHelixDomainContext};

    if slab_3d == Tm3dSlabEvidence::CorroboratedByBundleSlab
        || pre_domak_pdom
            .family_summary
            .has_outer_membrane_beta_barrel()
    {
        return TmHelixDomainContext::None;
    }
    for dom in &pre_domak_pdom.spans {
        let [p_s, p_e] = dom.span;
        let p_len = p_e.saturating_sub(p_s).saturating_add(1);
        if p_len < 120 || tm_span[0] < p_s.saturating_add(25) || tm_span[1].saturating_add(25) > p_e
        {
            continue;
        }
        let strong_tms_in_pdom = all_tms
            .iter()
            .filter(|t| {
                let ts = t.span.start_1based();
                let te = t.span.end_1based();
                let dg = -t.peak_score;
                ts >= p_s && te <= p_e && dg <= -1.0
            })
            .count();
        if strong_tms_in_pdom < 2 {
            return if pdom_span_is_modeled_globular_3d(dom.span, tm_span, spine) {
                TmHelixDomainContext::InsidePfamAnd3dGlobular
            } else {
                TmHelixDomainContext::InsideGlobularPfam
            };
        }
    }
    // 3D-modeled soluble fold/solenoid context (e.g. Huntingtin HEAT repeats where Pfam ends 1 aa
    // before the buried hydrophobic helix, yet the continuous cryo-EM fold packs the helix against
    // >= 10 non-TM residues with >= 60 modeled flank residues on both sides).
    let strong_tms_on_chain = all_tms.iter().filter(|t| -t.peak_score <= -1.0).count();
    if strong_tms_on_chain < 2 && tm_span_is_embedded_in_3d_globular_fold(tm_span, all_tms, spine) {
        return TmHelixDomainContext::Inside3dGlobularFold;
    }
    TmHelixDomainContext::None
}

/// Prunes candidate TM helices carrying negative globular-domain or 3D-soluble disproof evidence
/// whose `fuse_single_tm_helix_posterior` classifies as `ConfidentNegative` (`p_tm <= 0.20`),
/// while preserving 1D Hessa Fig. 4 cooperative multi-pass helices (`domain_context == None`) and
/// 3D-rescued polar helices (`CorroboratedByBundleSlab`) (`CYP3A4 PF00067` fix).
fn filter_globular_false_tm_spans_bayesian(
    construct_slice: PolypeptideSlice<'_>,
    intent: ConstructCompartmentIntent,
    effective_sp_override: SignalPeptideOverride,
    pre_domak_pdom: &crate::linkers_orthologs::PreDomakPdomResult,
    rescued_spans: &[[u16; 2]],
    spine: &PrecomputedChainSpine,
    crop: &mut SolubleCoreCropDto,
) -> bool {
    use pvault_core::biophysics::{
        BayesianDecisionTier, DecisionCostProfile, Tm3dSlabEvidence, TmHelixDomainContext,
        TmHelixEvidenceInput, TmInsertionContext, fuse_single_tm_helix_posterior,
    };

    let tm_spans: Vec<pvault_core::biophysics::TopologySpanDto> = crop
        .topology_spans
        .iter()
        .copied()
        .filter(|s| s.kind == TopologySpanKind::TransmembraneHelix)
        .collect();
    if tm_spans.is_empty()
        || (pre_domak_pdom.spans.is_empty()
            && spine.pre_resolved_3d.is_none()
            && spine.core.afdb_disorder_track.is_none())
    {
        return false;
    }
    let slabs: Vec<Tm3dSlabEvidence> = (0..tm_spans.len())
        .map(|i| classify_tm_helix_3d_slab_evidence(i, &tm_spans, rescued_spans, spine))
        .collect();
    let domains: Vec<TmHelixDomainContext> = tm_spans
        .iter()
        .enumerate()
        .map(|(i, s)| {
            classify_tm_helix_domain_context(
                [s.span.start_1based(), s.span.end_1based()],
                &tm_spans,
                slabs[i],
                pre_domak_pdom,
                spine,
            )
        })
        .collect();
    let corroborated_or_strong = tm_spans
        .iter()
        .enumerate()
        .filter(|&(i, s)| {
            slabs[i] == Tm3dSlabEvidence::CorroboratedByBundleSlab
                || (domains[i] == TmHelixDomainContext::None && -s.peak_score <= -0.5)
        })
        .count();
    let insertion_context = if corroborated_or_strong >= 2 {
        TmInsertionContext::MultiPassCooperative
    } else {
        TmInsertionContext::Standalone
    };
    let mut kept: Vec<pvault_core::biophysics::TopologySpanDto> =
        Vec::with_capacity(tm_spans.len());
    for (i, &span) in tm_spans.iter().enumerate() {
        let has_negative_disproof = domains[i] != TmHelixDomainContext::None
            || slabs[i] == Tm3dSlabEvidence::DisprovedSolubleNonSlab;
        if has_negative_disproof && slabs[i] != Tm3dSlabEvidence::CorroboratedByBundleSlab {
            let post = fuse_single_tm_helix_posterior(
                TmHelixEvidenceInput {
                    hessa_dg_kcal: -span.peak_score,
                    domain_context: domains[i],
                    slab_3d: slabs[i],
                    insertion_context,
                },
                DecisionCostProfile::HighFpCostWarningOrCrop,
            );
            if post.tier == BayesianDecisionTier::ConfidentNegative {
                continue;
            }
        }
        kept.push(span);
    }
    if kept.len() == tm_spans.len() {
        return false;
    }
    // Hessa (2007) Fig. 4 cooperative-only helices (`peak_score < 0.0`, ΔG_app > 0 kcal/mol)
    // cannot stand alone once every primary hydrophobic TM anchor (`peak_score >= 0.0`) has been
    // pruned by 3D/Pfam globular disproof (e.g., Huntingtin HEAT repeat 284..302 at ΔG = +1.56).
    if kept.iter().all(|s| s.peak_score < 0.0) {
        kept.clear();
    }
    *crop = compute_soluble_core_crop_with_request(&SolubleCoreCropRequest {
        slice: construct_slice,
        explicit_anchors: &spine.core.anchors,
        sp_override: effective_sp_override,
        intent,
        tm_override: TmSpanOverride::Corroborated3d(&kept),
    });
    if let Some(track) = spine.disorder_track() {
        crate::crop_3d::subtract_3d_modeled_structured_from_idr_spans(
            crop,
            construct_slice.len(),
            track,
            &spine.core.anchors,
            None,
        );
    }
    true
}

fn collect_loop_kr_evidence_inputs(
    residues: &[Residue],
    tm_spans: &[pvault_core::biophysics::TopologySpanDto],
    sp_end0: usize,
) -> Vec<pvault_core::biophysics::LoopEvidenceInput> {
    use pvault_core::biophysics::LoopEvidenceInput;

    const KR_FLANK_WINDOW: usize = 15;
    let m = tm_spans.len();
    let mut loops = Vec::with_capacity(m + 1);
    for k in 0..=m {
        let seg_start0 = if k == 0 {
            sp_end0
        } else {
            usize::from(tm_spans[k - 1].span.end_1based()).min(residues.len())
        };
        let seg_end0 = if k == m {
            residues.len()
        } else {
            usize::from(tm_spans[k].span.start_1based().saturating_sub(1)).min(residues.len())
        };
        let loop_ev = if m == 0 || seg_end0 <= seg_start0 {
            LoopEvidenceInput::default()
        } else {
            let (kr, win_len) = if k == 0 {
                let w_s = seg_end0.saturating_sub(KR_FLANK_WINDOW).max(seg_start0);
                let kr_cnt = residues[w_s..seg_end0]
                    .iter()
                    .filter(|&&r| matches!(r, Residue::K | Residue::R))
                    .count();
                (kr_cnt, seg_end0 - w_s)
            } else if k == m {
                let w_e = seg_start0.saturating_add(KR_FLANK_WINDOW).min(seg_end0);
                let kr_cnt = residues[seg_start0..w_e]
                    .iter()
                    .filter(|&&r| matches!(r, Residue::K | Residue::R))
                    .count();
                (kr_cnt, w_e - seg_start0)
            } else {
                let left_e = seg_start0.saturating_add(KR_FLANK_WINDOW).min(seg_end0);
                let right_s = seg_end0.saturating_sub(KR_FLANK_WINDOW).max(left_e);
                let kr_cnt = residues[seg_start0..left_e]
                    .iter()
                    .chain(residues[right_s..seg_end0].iter())
                    .filter(|&&r| matches!(r, Residue::K | Residue::R))
                    .count();
                (kr_cnt, (left_e - seg_start0) + (seg_end0 - right_s))
            };
            LoopEvidenceInput {
                flanking_kr_count: u16::try_from(kr).unwrap_or(u16::MAX),
                flanking_window_len: u16::try_from(win_len).unwrap_or(u16::MAX),
            }
        };
        loops.push(loop_ev);
    }
    loops
}

/// Cohesive input descriptor for [`evaluate_chain_tm_loop_sidedness_posteriors`], keeping
/// expressed-frame SP evaluation strictly separate from cargo-frame TM/loop coordinates on
/// bifurcated fusion constructs (`INV-S2A-3`, `INV-W2A-THREE-PHASE-BIFURCATION-2`).
pub(in crate::chain_eval) struct ChainLoopSidednessInput<'a> {
    pub(in crate::chain_eval) cargo_slice: PolypeptideSlice<'a>,
    pub(in crate::chain_eval) expressed_slice: PolypeptideSlice<'a>,
    pub(in crate::chain_eval) topology_spans: &'a [pvault_core::biophysics::TopologySpanDto],
    pub(in crate::chain_eval) rescued_tm_spans: &'a [[u16; 2]],
    pub(in crate::chain_eval) resolved_sp: crate::chain_eval::biology::ResolvedSignalPeptide,
    pub(in crate::chain_eval) expressed_sp_override: SignalPeptideOverride,
    pub(in crate::chain_eval) cargo_sp_end0: usize,
    pub(in crate::chain_eval) spine: &'a PrecomputedChainSpine,
}

fn resolve_loop_bp_sp_posterior(input: &ChainLoopSidednessInput<'_>) -> f32 {
    use pvault_core::biophysics::{
        CHOW_LOW_COST_INFO_POSITIVE_MIN, SignalPeptideProvenance,
        resolve_signal_peptide_posterior_residues,
    };

    let has_sp = input.resolved_sp.is_active();
    if input.resolved_sp.provenance() == Some(SignalPeptideProvenance::Curated) {
        return if has_sp { 1.0_f32 } else { 0.0_f32 };
    }
    if matches!(
        input.resolved_sp,
        crate::chain_eval::biology::ResolvedSignalPeptide::SuppressedCytoplasmic { .. }
    ) {
        return 0.0_f32;
    }
    let (_, _, post) = resolve_signal_peptide_posterior_residues(
        input.expressed_slice,
        input.expressed_sp_override,
    );
    if has_sp {
        post.p_sp.max(0.80)
    } else if post.p_sp >= CHOW_LOW_COST_INFO_POSITIVE_MIN {
        // Predicted SP was explicitly retracted upstream (e.g. `.pdom`/disulfide clamp):
        // inject exact `0.0` rather than a residual `0.20` lumenal anchor bias.
        0.0_f32
    } else {
        post.p_sp.min(0.20)
    }
}

/// Evaluates exact log-domain 2-state Belief Propagation loop-sidedness posteriors and reconciles
/// `MembraneNTermTopology` on the retained TM topology spans (`INV-S2A-3`).
pub(in crate::chain_eval) fn evaluate_chain_tm_loop_sidedness_posteriors(
    input: &ChainLoopSidednessInput<'_>,
) -> (
    Vec<pvault_core::biophysics::LoopSidednessPosterior>,
    pvault_core::biophysics::MembraneNTermTopology,
) {
    use pvault_core::biophysics::{
        BayesianDecisionTier, DecisionCostProfile, MembraneNTermTopology, TailAnchoredPrior,
        Tm3dSlabEvidence, TmHelixDomainContext, TmHelixEvidenceInput, TmInsertionContext,
        TmTopologyFusionInput, fuse_tm_helix_and_loop_sidedness,
    };

    let residues = input.cargo_slice.residues();
    let mut tm_spans: Vec<pvault_core::biophysics::TopologySpanDto> = input
        .topology_spans
        .iter()
        .copied()
        .filter(|s| s.kind == TopologySpanKind::TransmembraneHelix)
        .collect();
    tm_spans.sort_by_key(|s| (s.span.start_1based(), s.span.end_1based()));

    let has_sp = input.resolved_sp.is_active();
    let sp_posterior = resolve_loop_bp_sp_posterior(input);

    let m = tm_spans.len();
    let insertion_context = if m >= 2 {
        TmInsertionContext::MultiPassCooperative
    } else {
        TmInsertionContext::Standalone
    };
    let helices: Vec<TmHelixEvidenceInput> = tm_spans
        .iter()
        .enumerate()
        .map(|(i, &span)| {
            // Retained TM helices MUST satisfy `l_tm >= 0.0` (`q >= 0.50`) so `propagate_flip_log_odds`
            // never inverts compartment parity across a retained helix: clamp `DisprovedSolubleNonSlab`
            // (`-2.20` nats) to neutral `Unmodeled` here after per-helix pruning has completed.
            let slab_3d = match classify_tm_helix_3d_slab_evidence(
                i,
                &tm_spans,
                input.rescued_tm_spans,
                input.spine,
            ) {
                Tm3dSlabEvidence::CorroboratedByBundleSlab => {
                    Tm3dSlabEvidence::CorroboratedByBundleSlab
                }
                Tm3dSlabEvidence::Unmodeled | Tm3dSlabEvidence::DisprovedSolubleNonSlab => {
                    Tm3dSlabEvidence::Unmodeled
                }
            };
            let raw_dg = -span.peak_score;
            let eff_dg = if slab_3d == Tm3dSlabEvidence::CorroboratedByBundleSlab {
                raw_dg.min(0.0)
            } else if insertion_context == TmInsertionContext::MultiPassCooperative {
                raw_dg.min(0.98)
            } else {
                raw_dg.min(0.0)
            };
            TmHelixEvidenceInput {
                hessa_dg_kcal: eff_dg,
                domain_context: TmHelixDomainContext::None,
                slab_3d,
                insertion_context,
            }
        })
        .collect();

    let sp_end0 = input.cargo_sp_end0.min(residues.len());
    let loops = collect_loop_kr_evidence_inputs(residues, &tm_spans, sp_end0);

    let tail_anchored_prior = if m == 1 && !has_sp {
        let n_flank_len = usize::from(tm_spans[0].span.start_1based().saturating_sub(1));
        let c_tail_len = residues
            .len()
            .saturating_sub(usize::from(tm_spans[0].span.end_1based()));
        if c_tail_len <= 30 && n_flank_len > c_tail_len && n_flank_len >= 30 {
            TailAnchoredPrior::TypeIvTailAnchor
        } else {
            TailAnchoredPrior::None
        }
    } else {
        TailAnchoredPrior::None
    };

    let fusion = fuse_tm_helix_and_loop_sidedness(&TmTopologyFusionInput {
        helices: &helices,
        loops: &loops,
        sp_posterior,
        tail_anchored_prior,
        cost_profile: DecisionCostProfile::HighFpCostWarningOrCrop,
    });
    let n_term_topo = if m == 0 {
        if has_sp
            || fusion
                .loops
                .first()
                .is_some_and(|l| l.tier == BayesianDecisionTier::ConfidentPositive)
        {
            MembraneNTermTopology::LumenalOrPeriplasmicOutside
        } else {
            MembraneNTermTopology::Indeterminate
        }
    } else {
        match fusion.loops.first().map(|l| l.tier) {
            Some(BayesianDecisionTier::ConfidentPositive) => {
                MembraneNTermTopology::LumenalOrPeriplasmicOutside
            }
            Some(BayesianDecisionTier::ConfidentNegative) => MembraneNTermTopology::CytosolicInside,
            _ => MembraneNTermTopology::Indeterminate,
        }
    };
    (fusion.loops, n_term_topo)
}

pub(super) fn apply_3d_tm_corroboration_and_globular_filter(
    construct_slice: PolypeptideSlice<'_>,
    intent: ConstructCompartmentIntent,
    effective_sp_override: SignalPeptideOverride,
    pre_domak_pdom: &crate::linkers_orthologs::PreDomakPdomResult,
    spine: &PrecomputedChainSpine,
    crop: &mut SolubleCoreCropDto,
    bio: &mut BiophysicsSummaryDto,
) -> Vec<[u16; 2]> {
    let (corroborated_3d, rescued_spans) = corroborate_crop_tm_spans_with_spine_3d(
        construct_slice,
        intent,
        effective_sp_override,
        bio.has_signal_peptide,
        spine,
        crop,
    );
    let pruned_globular = filter_globular_false_tm_spans_bayesian(
        construct_slice,
        intent,
        effective_sp_override,
        pre_domak_pdom,
        &rescued_spans,
        spine,
        crop,
    );
    if !corroborated_3d
        && !pruned_globular
        && let Some(stored_tm) = spine.core.curated_stored_tm_helices
        && bio.has_signal_peptide
        && crop.signal_peptide_cleavage_pos.is_none()
    {
        bio.tm_helices = stored_tm;
    } else {
        let tm_count = crop
            .topology_spans
            .iter()
            .filter(|s| s.kind == TopologySpanKind::TransmembraneHelix)
            .count();
        bio.tm_helices = u8::try_from(tm_count).unwrap_or(u8::MAX);
    }
    rescued_spans
}

#[cfg(test)]
mod commit6_bayesian_tm_tests {
    use super::*;
    use crate::linkers_orthologs::{LabeledDomainSpan, PreDomakPdomResult};
    use pvault_core::biophysics::{
        BayesianDecisionTier, DecisionCostProfile, Tm3dSlabEvidence, TmHelixDomainContext,
        TmHelixEvidenceInput, TmInsertionContext, TopologySpanDto, fuse_single_tm_helix_posterior,
    };

    fn mk_tm(start: u16, end: u16, peak_score: f32) -> TopologySpanDto {
        TopologySpanDto {
            kind: TopologySpanKind::TransmembraneHelix,
            span: pvault_core::types::ConstructSpan1::from_raw_1based(start, end)
                .expect("valid span"),
            peak_score,
            provenance: None,
            oligomer_state: None,
            heptad_stutters: None,
        }
    }

    #[test]
    fn bilayer_span_geometry_distinguishes_tm_helix_from_surface_hairpin() {
        // Straight 28.5 A TM helix along Z vs 11.5 A folded surface U-turn loop (CYP3A4 F-G loop)
        let straight_tm = [[0.0_f32, 0.0, 0.0], [0.0, 0.0, 14.25], [0.0, 0.0, 28.5]];
        let antiparallel_tm = [[8.0_f32, 0.0, 28.0], [8.0, 0.0, 14.0], [8.0, 0.0, 0.0]];
        let surface_loop = [[0.0_f32, 0.0, 0.0], [6.0, 4.0, 8.0], [11.5, 0.0, 0.0]];

        let (v1, sq1) = span_ca_end_to_end_vec_and_sq(&straight_tm).expect("v1");
        let (v2, sq2) = span_ca_end_to_end_vec_and_sq(&antiparallel_tm).expect("v2");
        let (_v3, sq3) = span_ca_end_to_end_vec_and_sq(&surface_loop).expect("v3");

        assert!(sq1 >= 18.0 * 18.0);
        assert!(sq2 >= 18.0 * 18.0);
        assert!(sq3 < 16.0 * 16.0);
        assert!(helix_axes_bilayer_aligned(v1, sq1, v2, sq2));
    }

    #[test]
    fn cyp3a4_marginal_internal_helix_inside_pf00067_pruned_while_n_anchor_and_gpcr_preserved() {
        let pdom_cyp = PreDomakPdomResult {
            spans: vec![LabeledDomainSpan {
                span: [38, 493],
                family_name: Some("PF00067".to_owned()),
            }],
            sea_spans: Vec::new(),
            cofactors: Vec::new(),
            family_summary: crate::linkers_orthologs::PdomFamilySummary::default(),
        };
        let cyp_tms = [mk_tm(7, 27, 2.11), mk_tm(219, 241, -0.48)];
        let empty_spine = PrecomputedChainSpine::empty_short_circuit(503);

        let ctx_n_anchor = classify_tm_helix_domain_context(
            [7, 27],
            &cyp_tms,
            Tm3dSlabEvidence::Unmodeled,
            &pdom_cyp,
            &empty_spine,
        );
        let ctx_internal = classify_tm_helix_domain_context(
            [219, 241],
            &cyp_tms,
            Tm3dSlabEvidence::DisprovedSolubleNonSlab,
            &pdom_cyp,
            &empty_spine,
        );
        assert_eq!(ctx_n_anchor, TmHelixDomainContext::None);
        assert_eq!(ctx_internal, TmHelixDomainContext::InsideGlobularPfam);

        let post_internal = fuse_single_tm_helix_posterior(
            TmHelixEvidenceInput {
                hessa_dg_kcal: 0.48,
                domain_context: ctx_internal,
                slab_3d: Tm3dSlabEvidence::DisprovedSolubleNonSlab,
                insertion_context: TmInsertionContext::Standalone,
            },
            DecisionCostProfile::HighFpCostWarningOrCrop,
        );
        assert_eq!(post_internal.tier, BayesianDecisionTier::ConfidentNegative);

        // Multi-pass 7TM GPCR Pfam (`PF00001` with >=2 strong TMs inside) MUST NOT be labeled globular
        let pdom_gpcr = PreDomakPdomResult {
            spans: vec![LabeledDomainSpan {
                span: [35, 340],
                family_name: Some("PF00001".to_owned()),
            }],
            sea_spans: Vec::new(),
            cofactors: Vec::new(),
            family_summary: crate::linkers_orthologs::PdomFamilySummary::default(),
        };
        let gpcr_tms = [
            mk_tm(39, 61, 1.80),
            mk_tm(70, 92, 1.50),
            mk_tm(108, 129, 1.40),
            mk_tm(307, 328, -4.01),
        ];
        let ctx_gpcr = classify_tm_helix_domain_context(
            [307, 328],
            &gpcr_tms,
            Tm3dSlabEvidence::Unmodeled,
            &pdom_gpcr,
            &empty_spine,
        );
        assert_eq!(ctx_gpcr, TmHelixDomainContext::None);
    }

    #[test]
    fn loop_kr_windows_extract_15aa_flanks_for_positive_inside_bp() {
        let mut seq = vec![Residue::A; 120];
        // Cytosolic-like K/R enrichment flanking TM1 on the C-side (aa 61..75)
        for slot in &mut seq[60..70] {
            *slot = Residue::K;
        }
        let tms = [mk_tm(40, 60, 2.0)];
        let loops = collect_loop_kr_evidence_inputs(&seq, &tms, 0);
        assert_eq!(loops.len(), 2);
        assert_eq!(loops[0].flanking_kr_count, 0);
        assert_eq!(loops[0].flanking_window_len, 15);
        assert_eq!(loops[1].flanking_kr_count, 10);
        assert_eq!(loops[1].flanking_window_len, 15);
    }

    #[test]
    fn loop_sidedness_bp_rescues_polar_tm7_and_avoids_suppressed_sp_lumenal_bias() {
        use crate::chain_eval::biology::ResolvedSignalPeptide;
        use pvault_core::biophysics::{MembraneNTermTopology, SignalPeptideProvenance};

        // 7-TM GPCR with polar 3D-rescued TM7 (`peak_score = -4.01`, `dg = +4.01`): passing
        // `rescued_tm_spans = &[[307, 328]]` promotes TM7 to `CorroboratedByBundleSlab` so
        // loop-7 flips cleanly to cytosolic (`p_lumenal < 0.20`) instead of attenuating to 0.50.
        let mut gpcr = vec![Residue::A; 380];
        // Positive-inside K/R enrichment on intracellular loops 2, 4, 6 (cytosolic)
        for &(s, e) in &[(62usize, 69usize), (130, 145), (225, 250), (330, 342)] {
            for slot in &mut gpcr[s..e] {
                *slot = Residue::K;
            }
        }
        let gpcr_tms = [
            mk_tm(39, 61, 1.80),
            mk_tm(70, 92, 1.50),
            mk_tm(108, 129, 1.40),
            mk_tm(149, 167, 0.80),
            mk_tm(205, 223, 0.90),
            mk_tm(271, 292, 1.10),
            mk_tm(307, 328, -4.01),
        ];
        let empty_spine = PrecomputedChainSpine::empty_short_circuit(gpcr.len());
        let (loops, n_topo) =
            evaluate_chain_tm_loop_sidedness_posteriors(&ChainLoopSidednessInput {
                cargo_slice: PolypeptideSlice::full_length(&gpcr),
                expressed_slice: PolypeptideSlice::full_length(&gpcr),
                topology_spans: &gpcr_tms,
                rescued_tm_spans: &[[307, 328]],
                resolved_sp: ResolvedSignalPeptide::Absent(SignalPeptideProvenance::Predicted),
                expressed_sp_override: SignalPeptideOverride::Predicted,
                cargo_sp_end0: 0,
                spine: &empty_spine,
            });
        assert_eq!(n_topo, MembraneNTermTopology::LumenalOrPeriplasmicOutside);
        assert_eq!(loops.len(), 8);
        assert_eq!(loops[0].tier, BayesianDecisionTier::ConfidentPositive);
        assert_eq!(loops[7].tier, BayesianDecisionTier::ConfidentNegative);

        // SuppressedCytoplasmic SP with 0 TMs must inject exact `sp_posterior = 0.0` (not `0.20`)
        let igk_like: Vec<Residue> =
            "METDTLLLWVLLLWVPGSTGDIVLTQSPASLAVSLGQRATISCRASESVDSYGNSFMHWYQQKPGQPPKLLIYLASN"
                .bytes()
                .map(|b| Residue::from_ascii(b).expect("res"))
                .collect();
        let sp_spine = PrecomputedChainSpine::empty_short_circuit(igk_like.len());
        let (suppressed_loops, suppressed_topo) =
            evaluate_chain_tm_loop_sidedness_posteriors(&ChainLoopSidednessInput {
                cargo_slice: PolypeptideSlice::full_length(&igk_like),
                expressed_slice: PolypeptideSlice::full_length(&igk_like),
                topology_spans: &[],
                rescued_tm_spans: &[],
                resolved_sp: ResolvedSignalPeptide::SuppressedCytoplasmic {
                    raw_cleavage_pos: pvault_core::types::ConstructPos1::new(21).expect("pos"),
                },
                expressed_sp_override: SignalPeptideOverride::Predicted,
                cargo_sp_end0: 0,
                spine: &sp_spine,
            });
        assert_eq!(suppressed_topo, MembraneNTermTopology::Indeterminate);
        assert_eq!(suppressed_loops.len(), 1);
        assert!(
            suppressed_loops[0].p_lumenal < 0.01,
            "SuppressedCytoplasmic SP must inject sp_posterior=0.0, got {}",
            suppressed_loops[0].p_lumenal
        );
    }

    #[test]
    fn polymer_gap_run_boundary_semantics_avoid_leading_fp_and_catch_trailing_break() {
        // Per `raw_p3d/mod.rs`, `PolymerGapRun::atom_idx` is the 0-based atom immediately
        // AFTER the break (between `atom_idx - 1` and `atom_idx`).
        let leading_gap = [pvault_3d::PolymerGapRun {
            atom_idx: 10,
            missing_residues: 5,
        }];
        // Span covering modeled atoms 10..=20: gap immediately BEFORE atom 10 must NOT cross span
        for a in 11..=20 {
            assert!(!span_transition_crosses_gap(a - 1, a, &leading_gap));
        }
        // Gap immediately BEFORE final atom 20 (`atom_idx == 20`) MUST be detected at (19 -> 20)
        let trailing_gap = [pvault_3d::PolymerGapRun {
            atom_idx: 20,
            missing_residues: 4,
        }];
        assert!(!span_transition_crosses_gap(18, 19, &trailing_gap));
        assert!(span_transition_crosses_gap(19, 20, &trailing_gap));
    }
}
