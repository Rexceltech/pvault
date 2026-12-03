//! 3D TM-Helix Slab / Globular-Fold / Domain-Context Classification, Bayesian TM Filtering, & Loop-Sidedness BP.

use crate::chain_eval::PrecomputedChainSpine;
use pvault_3d::math::{dist_sq, dot, sub};
use pvault_core::biophysics::{
    BiophysicsSummaryDto, ConstructCompartmentIntent, KYTE_DOOLITTLE_TENTHS, SignalPeptideOverride,
    SolubleCoreCropDto, SolubleCoreCropRequest, TmSpanOverride, TopologySpanDto, TopologySpanKind,
    compute_soluble_core_crop_with_request,
};
use pvault_core::types::{ConstructSpan1, PolypeptideSlice, Residue};
use std::borrow::Cow;

/// Rebuilds a `SolubleCoreCropDto` with `TmSpanOverride::Corroborated3d(tm_spans)` and applies
/// 3D structured-region subtraction to IDR spans when a disorder track is available.
pub(super) fn rebuild_crop_with_3d_tms_and_idr(
    construct_slice: PolypeptideSlice<'_>,
    anchors: &[pvault_core::biophysics::ProtectedCoreAnchor],
    effective_sp_override: SignalPeptideOverride,
    intent: ConstructCompartmentIntent,
    tm_spans: &[TopologySpanDto],
    spine: &PrecomputedChainSpine,
) -> SolubleCoreCropDto {
    let mut crop = compute_soluble_core_crop_with_request(&SolubleCoreCropRequest {
        slice: construct_slice,
        explicit_anchors: anchors,
        sp_override: effective_sp_override,
        intent,
        tm_override: TmSpanOverride::Corroborated3d(tm_spans),
    });
    if let Some(track) = spine.disorder_track() {
        crate::crop_3d::subtract_3d_modeled_structured_from_idr_spans(
            &mut crop,
            construct_slice.len(),
            track,
            anchors,
            None,
        );
    }
    crop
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

fn corroborate_crop_tm_spans_with_spine_3d(
    construct_slice: PolypeptideSlice<'_>,
    intent: ConstructCompartmentIntent,
    effective_sp_override: SignalPeptideOverride,
    has_signal_peptide: bool,
    spine: &PrecomputedChainSpine,
    crop: &mut SolubleCoreCropDto,
) -> (bool, Vec<ConstructSpan1>) {
    let (primary, afdb_fallback) = spine.tm_3d_tracks();
    let initial_tms: Vec<ConstructSpan1> = crop
        .topology_spans
        .iter()
        .filter(|s| s.kind == TopologySpanKind::TransmembraneHelix)
        .map(|s| s.span)
        .collect();
    let outcome = crate::crop_3d::corroborate_tm_spans_with_cached_slabs(
        construct_slice.residues(),
        crop,
        has_signal_peptide,
        &spine.core.membrane_slabs_3d,
        primary,
        afdb_fallback,
    );
    let rescued_spans: Vec<ConstructSpan1> = outcome
        .tm_spans
        .iter()
        .map(|s| s.span)
        .filter(|&sp| !initial_tms.iter().any(|&init| sp.overlaps(init)))
        .collect();
    if !outcome.modified() {
        return (false, rescued_spans);
    }
    *crop = rebuild_crop_with_3d_tms_and_idr(
        construct_slice,
        &spine.core.anchors,
        effective_sp_override,
        intent,
        &outcome.tm_spans,
        spine,
    );
    (true, rescued_spans)
}

#[inline]
fn span_ca_end_to_end_sq(coords: &[TmCoreAtom]) -> f32 {
    let (Some(first), Some(last)) = (coords.first(), coords.last()) else {
        return 0.0;
    };
    dist_sq(last.ca, first.ca)
}

/// Folded globular/surface hairpin loops (`< 16.0 Å`, e.g. CYP3A4 F-G loop `~11.9 Å`) physically
/// cannot traverse the ~30 Å hydrocarbon bilayer core (`White & Wimley 1999`).
const MAX_NON_SPANNING_LOOP_SQ: f32 = 16.0 * 16.0;
const MIN_NON_SPANNING_LOOP_ATOMS: usize = 15;
const JUXTAMEMBRANE_TIP_TRIM_AA: usize = 4;
const MIN_CORE_TM_ATOMS: usize = 9;
const MIN_BURIAL_MODELED_ATOMS: usize = JUXTAMEMBRANE_TIP_TRIM_AA * 2 + MIN_CORE_TM_ATOMS;
const MIN_TOTAL_STRUCTURED_AA: usize = 200;
const MIN_FLANK_STRUCTURED_AA: usize = 60;
const NON_TM_SEQ_EXCLUSION_AA: u16 = 8;
const PACKING_CONTACT_DIST_SQ_A2: f32 = 8.0 * 8.0;
const HSE_CUTOFF_SQ_A2: f32 = 10.0 * 10.0;
const SHELL_RADIUS_A: f32 = 12.0;
const SHELL_RADIUS_SQ_A2: f32 = SHELL_RADIUS_A * SHELL_RADIUS_A;
/// Triangle-inequality-exact local pool padding (`12.0 Å` shell + `10.0 Å` Hamelryck HSE radius).
const LOCAL_POOL_PAD_A: f32 = 22.0;
/// Hamelryck (2005) upper-hemisphere solvent-exposure ceiling (`HSE-up <= 10` = exposed).
const EXPOSED_HSE_UP_MAX: usize = 10;
const MIN_NON_TM_PACKING_CONTACTS: usize = 10;
const MIN_DEEP_BURIED_NON_TM_CONTACTS: usize = 14;
/// Lomize et al. (2012) OPM / Ulmschneider et al. (2005): exposed mid-bilayer lipid belt requires
/// `>= 4` exposed core residues with mean Kyte-Doolittle hydropathy `>= +1.20` (`+12` tenths).
const MIN_EXPOSED_LIPID_BELT_RESIDUES: usize = 4;
const MIN_EXPOSED_LIPID_BELT_KD_TENTHS: i64 = 12;
/// Hydrophilic non-TM 3D exterior shell ceiling (`< -0.20` KD = `-2` tenths) and deep-buried
/// shell ceiling (`< +0.50` KD = `+5` tenths) distinguishing soluble globules/solenoids from
/// uncalled hydrophobic TM neighbors.
const MIN_SHELL_EXT_ATOMS: usize = 8;
const MAX_HYDROPHILIC_SHELL_EXT_KD_TENTHS: i64 = -2;
const MAX_DEEP_SHELL_ALL_KD_TENTHS: i64 = 5;
const NON_TM_EXACT_IDX: u16 = u16::MAX;

/// Closed 1-byte 3D lipid-belt vs. buried-globular-core environment classification for a
/// candidate transmembrane span (`INV-TM-3D-LIPID-BELT-1`, `Option<Self>` is 1 byte).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum TmSpan3dEnvironment {
    /// `< 70%` modeled finite Cα coverage or `< 17` modeled atoms (after `NonSpanningLoop` check).
    #[default]
    Unmodeled = 1,
    /// Contiguous non-gapped modeled span (`>= 15` atoms) with end-to-end Cα span `< 16.0 Å`.
    NonSpanningLoop = 2,
    /// Mid-bilayer central core (`[4..len-4]`) packed inside a hydrophilic-surfaced non-TM
    /// globular/solenoid shell without an exposed hydrophobic lipid belt.
    BuriedInHydrophilicGlobularShell = 3,
    /// Modeled non-loop span exposing a hydrophobic lipid belt, packing inside a TM bundle,
    /// lacking a hydrophilic non-TM enclosing shell, or sitting near a sequence terminus.
    ExposedLipidBeltOrTmBundle = 4,
    /// Partial 3D fragment modeling the span (`>= 70%`, `>= 17` atoms) while missing `>= 60 aa`
    /// sequence flanks modeled in full-length fallback tracks (e.g. AFDB).
    InsufficientFlankContext = 5,
}

const _: () = assert!(core::mem::size_of::<TmSpan3dEnvironment>() == 1);
const _: () = assert!(core::mem::size_of::<Option<TmSpan3dEnvironment>>() == 1);

impl TmSpan3dEnvironment {
    #[inline]
    pub(crate) const fn is_definitive(self) -> bool {
        matches!(
            self,
            Self::NonSpanningLoop
                | Self::BuriedInHydrophilicGlobularShell
                | Self::ExposedLipidBeltOrTmBundle
        )
    }

    #[inline]
    const fn blocks_bundle_corroboration(self) -> bool {
        matches!(
            self,
            Self::BuriedInHydrophilicGlobularShell | Self::NonSpanningLoop
        )
    }
}

#[derive(Copy, Clone, Debug)]
struct StructuredTrackAtom {
    q0: u16,
    ca: [f32; 3],
    sc_dir: [f32; 3],
    kd_tenths: i16,
    exact_tm_idx: u16,
    has_sc_dir: bool,
    is_any_tm_or_flank: bool,
}

#[derive(Copy, Clone, Debug)]
struct TmCoreAtom {
    q0: u16,
    ca: [f32; 3],
    sc_dir: [f32; 3],
    kd_tenths: i16,
    has_sc_dir: bool,
}

/// Hoisted per-chain 3D TM slab & lipid-belt evaluation cache (`INV-TM-3D-BOUNDED-LOCAL-AABB-2`,
/// `INV-AUDIT-3D-SLAB-SSOT-3`).
///
/// Built once per chain before iterating `0..M` candidate TM spans across
/// `filter_globular_false_tm_spans_bayesian`, `evaluate_chain_tm_loop_sidedness_posteriors`, and
/// `refute_internal_tm_spans_by_homologs` (`0 B` / `0 ns` on 0-TM chains).
pub(crate) struct Tm3dChainEvalCache<'a> {
    tm_spans: Cow<'a, [TopologySpanDto]>,
    membrane_slabs: &'a crate::crop_3d::DualTrackMembraneSlabs3d,
    primary_track: Option<crate::crop_3d::Tm3dTemplateTrack<'a>>,
    resolved_envs: Vec<TmSpan3dEnvironment>,
}

#[inline]
fn kd_tenths_for_residue(res: Residue) -> i16 {
    let idx = res.as_usize();
    if idx < 20 {
        KYTE_DOOLITTLE_TENTHS[idx]
    } else {
        0
    }
}

/// Computes the $SE(3)$-equivariant unit sidechain direction (`Cα -> Cβ`, or Hamelryck 2005
/// `Cα`-bisector fallback for Glycine / degenerate `Cβ` when contiguous non-gap neighbors exist).
fn unit_sidechain_dir(
    atoms0: &[pvault_3d::nerf::BackboneResidueAtoms],
    a_idx: usize,
    gap_runs: &[pvault_3d::PolymerGapRun],
    is_gly: bool,
) -> ([f32; 3], bool) {
    let atom = &atoms0[a_idx];
    if !is_gly && pvault_3d::math::is_finite_xyz(atom.cb) {
        let d = [
            atom.cb[0] - atom.ca[0],
            atom.cb[1] - atom.ca[1],
            atom.cb[2] - atom.ca[2],
        ];
        let sq = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        if sq.is_finite() && sq > 1.0e-8 {
            let inv = sq.sqrt().recip();
            return ([d[0] * inv, d[1] * inv, d[2] * inv], true);
        }
    }
    if a_idx > 0
        && a_idx + 1 < atoms0.len()
        && !span_transition_crosses_gap(a_idx - 1, a_idx, gap_runs)
        && !span_transition_crosses_gap(a_idx, a_idx + 1, gap_runs)
    {
        let p_prev = atoms0[a_idx - 1].ca;
        let p_cur = atom.ca;
        let p_next = atoms0[a_idx + 1].ca;
        if pvault_3d::math::is_finite_xyz(p_prev)
            && pvault_3d::math::is_finite_xyz(p_next)
            && dist_sq(p_prev, p_cur) <= 25.0
            && dist_sq(p_cur, p_next) <= 25.0
        {
            let b = [
                (p_cur[0] - p_prev[0]) + (p_cur[0] - p_next[0]),
                (p_cur[1] - p_prev[1]) + (p_cur[1] - p_next[1]),
                (p_cur[2] - p_prev[2]) + (p_cur[2] - p_next[2]),
            ];
            let sq = b[0] * b[0] + b[1] * b[1] + b[2] * b[2];
            if sq.is_finite() && sq > 1.0e-8 {
                let inv = sq.sqrt().recip();
                return ([b[0] * inv, b[1] * inv, b[2] * inv], true);
            }
        }
    }
    ([0.0; 3], false)
}

fn collect_structured_track_atoms(
    track: crate::crop_3d::Tm3dTemplateTrack<'_>,
    residues: &[Residue],
    tm_spans: &[pvault_core::biophysics::TopologySpanDto],
) -> Vec<StructuredTrackAtom> {
    let atoms0 = &track.p3d_ctx.atoms0;
    let gap_runs = &track.p3d_ctx.resolved_3d.ensemble.state0.gap_runs;
    let quality = track.p3d_ctx.quality_track();
    let exp_z = match quality {
        pvault_3d::PerResidue3dQuality::ExperimentalHalfBFactor(qs) => Some(
            pvault_3d::compute_experimental_bfactor_z_scores(qs, atoms0.len()),
        ),
        pvault_3d::PerResidue3dQuality::Unannotated
        | pvault_3d::PerResidue3dQuality::PredictedPlddt(_) => None,
    };
    let n_construct = track.proj.construct_to_atom.len().min(residues.len());
    let mut out = Vec::with_capacity(n_construct);
    for (q0, &res) in residues.iter().enumerate().take(n_construct) {
        let Some(a_idx) = track.proj.construct_to_atom_usize(q0) else {
            continue;
        };
        let Some(atom) = atoms0.get(a_idx) else {
            continue;
        };
        if !pvault_3d::math::is_finite_xyz(atom.ca)
            || !quality.is_globular_structured_at(exp_z.as_deref(), a_idx)
        {
            continue;
        }
        let Ok(q0_u16) = u16::try_from(q0) else {
            continue;
        };
        let q1 = q0_u16.saturating_add(1);
        let mut exact_tm_idx = NON_TM_EXACT_IDX;
        let mut is_any_tm_or_flank = false;
        for (tm_i, t) in tm_spans.iter().enumerate() {
            let ts = t.span.start_1based();
            let te = t.span.end_1based();
            if exact_tm_idx == NON_TM_EXACT_IDX
                && q1 >= ts
                && q1 <= te
                && let Ok(idx_u16) = u16::try_from(tm_i)
                && idx_u16 < NON_TM_EXACT_IDX
            {
                exact_tm_idx = idx_u16;
            }
            if q1 >= ts.saturating_sub(NON_TM_SEQ_EXCLUSION_AA)
                && q1 <= te.saturating_add(NON_TM_SEQ_EXCLUSION_AA)
            {
                is_any_tm_or_flank = true;
            }
        }
        let (sc_dir, has_sc_dir) = unit_sidechain_dir(atoms0, a_idx, gap_runs, res == Residue::G);
        out.push(StructuredTrackAtom {
            q0: q0_u16,
            ca: atom.ca,
            sc_dir,
            kd_tenths: kd_tenths_for_residue(res),
            exact_tm_idx,
            has_sc_dir,
            is_any_tm_or_flank,
        });
    }
    out
}

fn collect_span_modeled_core_atoms(
    track: crate::crop_3d::Tm3dTemplateTrack<'_>,
    residues: &[Residue],
    span: ConstructSpan1,
) -> (Vec<TmCoreAtom>, usize, bool) {
    let s0 = usize::from(span.start_1based().saturating_sub(1));
    let e0 = usize::from(span.end_1based()).min(residues.len());
    let atoms0 = &track.p3d_ctx.atoms0;
    let gap_runs = &track.p3d_ctx.resolved_3d.ensemble.state0.gap_runs;
    let mut out = Vec::with_capacity(e0.saturating_sub(s0));
    let mut prev_atom: Option<usize> = None;
    let mut crosses_gap = false;
    for (q0, &res) in residues.iter().enumerate().take(e0).skip(s0) {
        let Some(a_idx) = track.proj.construct_to_atom_usize(q0) else {
            continue;
        };
        let Some(atom) = atoms0.get(a_idx) else {
            continue;
        };
        if !pvault_3d::math::is_finite_xyz(atom.ca) {
            continue;
        }
        let Ok(q0_u16) = u16::try_from(q0) else {
            continue;
        };
        if let Some(prev) = prev_atom
            && span_transition_crosses_gap(prev, a_idx, gap_runs)
        {
            crosses_gap = true;
        }
        prev_atom = Some(a_idx);
        let (sc_dir, has_sc_dir) = unit_sidechain_dir(atoms0, a_idx, gap_runs, res == Residue::G);
        out.push(TmCoreAtom {
            q0: q0_u16,
            ca: atom.ca,
            sc_dir,
            kd_tenths: kd_tenths_for_residue(res),
            has_sc_dir,
        });
    }
    let span_len = usize::from(span.end_1based()).saturating_sub(s0).max(1);
    (out, span_len, crosses_gap)
}

#[inline]
fn point_in_padded_aabb(p: [f32; 3], lo: [f32; 3], hi: [f32; 3], pad: f32) -> bool {
    p[0] >= lo[0] - pad
        && p[0] <= hi[0] + pad
        && p[1] >= lo[1] - pad
        && p[1] <= hi[1] + pad
        && p[2] >= lo[2] - pad
        && p[2] <= hi[2] + pad
}

#[inline]
fn is_exposed_hse_up_in_pool(
    q0: u16,
    ca: [f32; 3],
    sc_dir: [f32; 3],
    has_sc_dir: bool,
    local_pool: &[StructuredTrackAtom],
) -> bool {
    let mut count = 0usize;
    let limit = if has_sc_dir {
        EXPOSED_HSE_UP_MAX
    } else {
        EXPOSED_HSE_UP_MAX.saturating_mul(2).saturating_add(1)
    };
    for nbr in local_pool {
        if nbr.q0 == q0 {
            continue;
        }
        let d = sub(nbr.ca, ca);
        let d_sq = dot(d, d);
        if d_sq <= 1.0e-8 || d_sq > HSE_CUTOFF_SQ_A2 {
            continue;
        }
        if !has_sc_dir || dot(d, sc_dir) > 0.0 {
            count += 1;
            if count > limit {
                return false;
            }
        }
    }
    true
}

fn compute_core_aabb(core_atoms: &[TmCoreAtom]) -> ([f32; 3], [f32; 3]) {
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for c in core_atoms {
        for d in 0..3 {
            lo[d] = lo[d].min(c.ca[d]);
            hi[d] = hi[d].max(c.ca[d]);
        }
    }
    (lo, hi)
}

fn classify_core_lipid_belt_vs_globular_shell(
    tm_idx: usize,
    core_atoms: &[TmCoreAtom],
    structured_atoms: &[StructuredTrackAtom],
) -> TmSpan3dEnvironment {
    let (aabb_lo, aabb_hi) = compute_core_aabb(core_atoms);
    let local_pool: Vec<StructuredTrackAtom> = structured_atoms
        .iter()
        .copied()
        .filter(|a| point_in_padded_aabb(a.ca, aabb_lo, aabb_hi, LOCAL_POOL_PAD_A))
        .collect();

    let mut exposed_core_count = 0usize;
    let mut exposed_core_kd_sum = 0i64;
    for c in core_atoms {
        if is_exposed_hse_up_in_pool(c.q0, c.ca, c.sc_dir, c.has_sc_dir, &local_pool) {
            exposed_core_count += 1;
            exposed_core_kd_sum += i64::from(c.kd_tenths);
        }
    }

    let mut non_tm_packing_contacts = 0usize;
    let mut other_tm_packing_contacts = 0usize;
    let mut shell_12a_indices: Vec<usize> = Vec::new();
    let mut shell_all_count = 0usize;
    let mut shell_all_kd_sum = 0i64;

    for (local_i, nbr) in local_pool.iter().enumerate() {
        if !point_in_padded_aabb(nbr.ca, aabb_lo, aabb_hi, SHELL_RADIUS_A) {
            continue;
        }
        let mut min_sq = f32::INFINITY;
        for c in core_atoms {
            let d_sq = dist_sq(nbr.ca, c.ca);
            if d_sq < min_sq {
                min_sq = d_sq;
            }
        }
        if min_sq <= PACKING_CONTACT_DIST_SQ_A2 {
            if !nbr.is_any_tm_or_flank {
                non_tm_packing_contacts += 1;
            } else if nbr.exact_tm_idx != NON_TM_EXACT_IDX
                && usize::from(nbr.exact_tm_idx) != tm_idx
            {
                other_tm_packing_contacts += 1;
            }
        }
        if !nbr.is_any_tm_or_flank && min_sq <= SHELL_RADIUS_SQ_A2 {
            shell_12a_indices.push(local_i);
            shell_all_count += 1;
            shell_all_kd_sum += i64::from(nbr.kd_tenths);
        }
    }

    let enough_non_tm_packing = non_tm_packing_contacts >= MIN_NON_TM_PACKING_CONTACTS
        && other_tm_packing_contacts < non_tm_packing_contacts.saturating_mul(2);
    let lacks_hydrophobic_lipid_belt = exposed_core_count < MIN_EXPOSED_LIPID_BELT_RESIDUES
        || exposed_core_kd_sum
            < MIN_EXPOSED_LIPID_BELT_KD_TENTHS
                * i64::try_from(exposed_core_count).unwrap_or(i64::MAX);
    if !enough_non_tm_packing || !lacks_hydrophobic_lipid_belt {
        return TmSpan3dEnvironment::ExposedLipidBeltOrTmBundle;
    }

    let mut shell_ext_count = 0usize;
    let mut shell_ext_kd_sum = 0i64;
    for &local_i in &shell_12a_indices {
        let s = local_pool[local_i];
        if is_exposed_hse_up_in_pool(s.q0, s.ca, s.sc_dir, s.has_sc_dir, &local_pool) {
            shell_ext_count += 1;
            shell_ext_kd_sum += i64::from(s.kd_tenths);
        }
    }

    let hydrophilic_enclosing_shell = if shell_ext_count >= MIN_SHELL_EXT_ATOMS {
        shell_ext_kd_sum
            < MAX_HYDROPHILIC_SHELL_EXT_KD_TENTHS
                * i64::try_from(shell_ext_count).unwrap_or(i64::MAX)
    } else {
        exposed_core_count <= 1
            && non_tm_packing_contacts >= MIN_DEEP_BURIED_NON_TM_CONTACTS
            && shell_all_count > 0
            && shell_all_kd_sum
                < MAX_DEEP_SHELL_ALL_KD_TENTHS * i64::try_from(shell_all_count).unwrap_or(i64::MAX)
    };
    if hydrophilic_enclosing_shell {
        TmSpan3dEnvironment::BuriedInHydrophilicGlobularShell
    } else {
        TmSpan3dEnvironment::ExposedLipidBeltOrTmBundle
    }
}

fn evaluate_span_env_on_track(
    tm_idx: usize,
    span_raw: ConstructSpan1,
    modeled_atoms: &[TmCoreAtom],
    crosses_gap: bool,
    end_to_end_sq: f32,
    residues_len: usize,
    structured_atoms: &[StructuredTrackAtom],
) -> TmSpan3dEnvironment {
    if !crosses_gap
        && modeled_atoms.len() >= MIN_NON_SPANNING_LOOP_ATOMS
        && end_to_end_sq < MAX_NON_SPANNING_LOOP_SQ
    {
        return TmSpan3dEnvironment::NonSpanningLoop;
    }
    if modeled_atoms.len() < MIN_BURIAL_MODELED_ATOMS {
        return TmSpan3dEnvironment::Unmodeled;
    }
    let tm_s0 = usize::from(span_raw.start_1based().saturating_sub(1));
    let tm_e0 = usize::from(span_raw.end_1based());
    let total_structured = structured_atoms.len();
    let n_flank_structured = structured_atoms.partition_point(|a| usize::from(a.q0) < tm_s0);
    let c_flank_start = structured_atoms.partition_point(|a| usize::from(a.q0) < tm_e0);
    let c_flank_structured = total_structured.saturating_sub(c_flank_start);
    if total_structured < MIN_TOTAL_STRUCTURED_AA
        || n_flank_structured < MIN_FLANK_STRUCTURED_AA
        || c_flank_structured < MIN_FLANK_STRUCTURED_AA
    {
        let seq_has_globular_flanks = residues_len >= MIN_TOTAL_STRUCTURED_AA
            && tm_s0 >= MIN_FLANK_STRUCTURED_AA
            && residues_len.saturating_sub(tm_e0) >= MIN_FLANK_STRUCTURED_AA;
        return if seq_has_globular_flanks {
            TmSpan3dEnvironment::InsufficientFlankContext
        } else {
            TmSpan3dEnvironment::ExposedLipidBeltOrTmBundle
        };
    }
    let core_atoms = &modeled_atoms
        [JUXTAMEMBRANE_TIP_TRIM_AA..(modeled_atoms.len() - JUXTAMEMBRANE_TIP_TRIM_AA)];
    classify_core_lipid_belt_vs_globular_shell(tm_idx, core_atoms, structured_atoms)
}

fn evaluate_track_span_envs(
    track: crate::crop_3d::Tm3dTemplateTrack<'_>,
    residues: &[Residue],
    tm_spans: &[pvault_core::biophysics::TopologySpanDto],
) -> Vec<TmSpan3dEnvironment> {
    let structured_atoms = collect_structured_track_atoms(track, residues, tm_spans);
    let mut envs = Vec::with_capacity(tm_spans.len());
    for (tm_idx, span) in tm_spans.iter().enumerate() {
        let (modeled_atoms, span_len, crosses_gap) =
            collect_span_modeled_core_atoms(track, residues, span.span);
        let modeled_meets_70pct = modeled_atoms.len() >= 2
            && modeled_atoms.len().saturating_mul(10) >= span_len.saturating_mul(7);
        let end_to_end_sq = span_ca_end_to_end_sq(&modeled_atoms);
        let env = if modeled_meets_70pct {
            evaluate_span_env_on_track(
                tm_idx,
                span.span,
                &modeled_atoms,
                crosses_gap,
                end_to_end_sq,
                residues.len(),
                &structured_atoms,
            )
        } else {
            TmSpan3dEnvironment::Unmodeled
        };
        envs.push(env);
    }
    envs
}

impl<'a> Tm3dChainEvalCache<'a> {
    fn build_from_cow(
        residues: &[Residue],
        tm_spans: Cow<'a, [TopologySpanDto]>,
        spine: &'a PrecomputedChainSpine,
    ) -> Self {
        let (primary, afdb) = spine.tm_3d_tracks();
        if tm_spans.is_empty() || residues.is_empty() {
            let n = tm_spans.len();
            return Self {
                tm_spans,
                membrane_slabs: &spine.core.membrane_slabs_3d,
                primary_track: primary,
                resolved_envs: vec![TmSpan3dEnvironment::Unmodeled; n],
            };
        }
        let primary_envs = primary.map(|t| evaluate_track_span_envs(t, residues, &tm_spans));
        let afdb_envs = afdb.map(|t| evaluate_track_span_envs(t, residues, &tm_spans));
        let mut resolved_envs = Vec::with_capacity(tm_spans.len());
        for i in 0..tm_spans.len() {
            let p_env = primary_envs
                .as_ref()
                .map_or(TmSpan3dEnvironment::Unmodeled, |e| e[i]);
            let a_env = afdb_envs
                .as_ref()
                .map_or(TmSpan3dEnvironment::Unmodeled, |e| e[i]);
            let resolved = if p_env.is_definitive() {
                p_env
            } else if a_env.is_definitive() {
                a_env
            } else if p_env != TmSpan3dEnvironment::Unmodeled {
                p_env
            } else {
                a_env
            };
            resolved_envs.push(resolved);
        }
        Self {
            tm_spans,
            membrane_slabs: &spine.core.membrane_slabs_3d,
            primary_track: primary,
            resolved_envs,
        }
    }

    /// Builds the hoisted per-chain 3D TM evaluation cache once across `primary` and `afdb`
    /// tracks (`0 B` / `0 ns` on 0-TM chains or chains lacking 3D templates).
    #[cfg(test)]
    pub(crate) fn build(
        residues: &[Residue],
        tm_spans: &'a [TopologySpanDto],
        spine: &'a PrecomputedChainSpine,
    ) -> Self {
        Self::build_from_cow(residues, Cow::Borrowed(tm_spans), spine)
    }

    /// Builds an owned-span [`Tm3dChainEvalCache`] suitable for hoisting across Stage 1 and Stage 4.
    pub(crate) fn build_owned(
        residues: &[Residue],
        tm_spans: Vec<TopologySpanDto>,
        spine: &'a PrecomputedChainSpine,
    ) -> Self {
        Self::build_from_cow(residues, Cow::Owned(tm_spans), spine)
    }

    /// Returns `true` iff this cached evaluation matches `spans` in exact order, span bounds, and
    /// `peak_score` bits (used by `classify_tm_helix_domain_context`).
    #[inline]
    pub(crate) fn matches_spans(&self, spans: &[TopologySpanDto]) -> bool {
        self.tm_spans.len() == spans.len()
            && self
                .tm_spans
                .iter()
                .zip(spans)
                .all(|(a, b)| a.span == b.span && a.peak_score.to_bits() == b.peak_score.to_bits())
    }

    /// Reuses an existing cached evaluation in `slot` when `matches_spans(tm_spans)` holds, or
    /// rebuilds and stores a fresh owned cache otherwise.
    pub(crate) fn ensure_for_spans<'c>(
        slot: &'c mut Option<Self>,
        residues: &[Residue],
        tm_spans: &[TopologySpanDto],
        spine: &'a PrecomputedChainSpine,
    ) -> &'c Self {
        if slot.as_ref().is_some_and(|c| !c.matches_spans(tm_spans)) {
            *slot = None;
        }
        slot.get_or_insert_with(|| Self::build_owned(residues, tm_spans.to_vec(), spine))
    }

    #[inline]
    pub(crate) fn resolved_env(&self, tm_idx: usize) -> TmSpan3dEnvironment {
        self.resolved_envs
            .get(tm_idx)
            .copied()
            .unwrap_or(TmSpan3dEnvironment::Unmodeled)
    }
}

pub(crate) fn classify_tm_helix_3d_slab_evidence(
    tm_idx: usize,
    rescued_spans: &[ConstructSpan1],
    cache: &Tm3dChainEvalCache<'_>,
) -> pvault_core::biophysics::Tm3dSlabEvidence {
    use pvault_core::biophysics::Tm3dSlabEvidence;

    let env_i = cache.resolved_env(tm_idx);
    if env_i == TmSpan3dEnvironment::NonSpanningLoop {
        return Tm3dSlabEvidence::DisprovedSolubleNonSlab;
    }
    let Some(span_i) = cache.tm_spans.get(tm_idx) else {
        return Tm3dSlabEvidence::Unmodeled;
    };
    if cache
        .membrane_slabs
        .span_contradicted_by_beta_barrel(span_i.span)
    {
        return Tm3dSlabEvidence::DisprovedSolubleNonSlab;
    }
    if env_i.blocks_bundle_corroboration() {
        return Tm3dSlabEvidence::Unmodeled;
    }
    if rescued_spans.iter().any(|&r| span_i.span.overlaps(r)) {
        return Tm3dSlabEvidence::CorroboratedByBundleSlab;
    }
    if cache
        .membrane_slabs
        .span_corroborated_by_alpha_slab(span_i.span, cache.primary_track)
    {
        return Tm3dSlabEvidence::CorroboratedByBundleSlab;
    }
    Tm3dSlabEvidence::Unmodeled
}

fn pdom_span_is_modeled_globular_3d(
    pdom_span: ConstructSpan1,
    tm_span: ConstructSpan1,
    spine: &PrecomputedChainSpine,
) -> bool {
    let (primary, afdb) = spine.tm_3d_tracks();
    let s0 = usize::from(pdom_span.start_1based().saturating_sub(1));
    let e0 = usize::from(pdom_span.end_1based());
    let tm_s0 = usize::from(tm_span.start_1based().saturating_sub(1));
    let tm_e0 = usize::from(tm_span.end_1based());
    let dom_len = e0.saturating_sub(s0).max(1);
    for track in [primary, afdb].into_iter().flatten() {
        let atoms0 = &track.p3d_ctx.atoms0;
        let mut modeled = 0usize;
        let mut n_flank_modeled = 0usize;
        let mut c_flank_modeled = 0usize;
        for q0 in s0..e0 {
            if let Some(a_idx) = track.proj.construct_to_atom_usize(q0)
                && let Some(atom) = atoms0.get(a_idx)
                && pvault_3d::math::is_finite_xyz(atom.ca)
            {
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

fn classify_tm_helix_domain_context(
    tm_idx: usize,
    slab_3d: pvault_core::biophysics::Tm3dSlabEvidence,
    pre_domak_pdom: &crate::linkers_orthologs::PreDomakPdomResult,
    spine: &PrecomputedChainSpine,
    cache: &Tm3dChainEvalCache<'_>,
) -> pvault_core::biophysics::TmHelixDomainContext {
    use pvault_core::biophysics::{Tm3dSlabEvidence, TmHelixDomainContext};

    if slab_3d == Tm3dSlabEvidence::CorroboratedByBundleSlab
        || pre_domak_pdom
            .family_summary
            .has_outer_membrane_beta_barrel()
    {
        return TmHelixDomainContext::None;
    }
    let Some(span_i) = cache.tm_spans.get(tm_idx) else {
        return TmHelixDomainContext::None;
    };
    let tm_span = span_i.span;
    let is_buried_3d =
        cache.resolved_env(tm_idx) == TmSpan3dEnvironment::BuriedInHydrophilicGlobularShell;
    for dom in &pre_domak_pdom.spans {
        let p_s = dom.span.start_1based();
        let p_e = dom.span.end_1based();
        let p_len = dom.span.len_u16();
        if p_len < 120
            || tm_span.start_1based() < p_s.saturating_add(25)
            || tm_span.end_1based().saturating_add(25) > p_e
        {
            continue;
        }
        let strong_tms_in_pdom = cache
            .tm_spans
            .iter()
            .filter(|t| {
                let ts = t.span.start_1based();
                let te = t.span.end_1based();
                let dg = -t.peak_score;
                ts >= p_s && te <= p_e && dg <= -1.0
            })
            .count();
        if strong_tms_in_pdom < 2 {
            return if is_buried_3d || pdom_span_is_modeled_globular_3d(dom.span, tm_span, spine) {
                TmHelixDomainContext::InsidePfamAnd3dGlobular
            } else {
                TmHelixDomainContext::InsideGlobularPfam
            };
        }
    }
    if is_buried_3d {
        return TmHelixDomainContext::Inside3dGlobularFold;
    }
    TmHelixDomainContext::None
}

/// Prunes candidate TM helices carrying negative globular-domain or 3D-soluble disproof evidence
/// whose `fuse_single_tm_helix_posterior` classifies as `ConfidentNegative` (`p_tm <= 0.20`),
/// while preserving 1D Hessa Fig. 4 cooperative multi-pass helices (`domain_context == None`) and
/// 3D-rescued polar helices (`CorroboratedByBundleSlab`) (`INV-TM-3D-LIPID-BELT-1`).
///
/// Returns `Some(tm_3d_cache)` strictly when no TM span was pruned so downstream Stage-1/Stage-4
/// evaluators can reuse the exact pre-evaluated 3D lipid-belt/slab cache without rebuilding it.
fn filter_globular_false_tm_spans_bayesian<'a>(
    construct_slice: PolypeptideSlice<'_>,
    intent: ConstructCompartmentIntent,
    effective_sp_override: SignalPeptideOverride,
    pre_domak_pdom: &crate::linkers_orthologs::PreDomakPdomResult,
    rescued_spans: &[ConstructSpan1],
    spine: &'a PrecomputedChainSpine,
    crop: &mut SolubleCoreCropDto,
) -> Option<Tm3dChainEvalCache<'a>> {
    use pvault_core::biophysics::{
        BayesianDecisionTier, DecisionCostProfile, Tm3dSlabEvidence, TmHelixDomainContext,
        TmHelixEvidenceInput, TmInsertionContext, fuse_single_tm_helix_posterior,
    };

    let mut tm_spans: Vec<TopologySpanDto> = crop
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
        return None;
    }
    tm_spans.sort_by_key(|s| (s.span.start_1based(), s.span.end_1based()));
    let tm_3d_cache = Tm3dChainEvalCache::build_owned(construct_slice.residues(), tm_spans, spine);
    let span_slice = tm_3d_cache.tm_spans.as_ref();
    let slabs: Vec<Tm3dSlabEvidence> = (0..span_slice.len())
        .map(|i| classify_tm_helix_3d_slab_evidence(i, rescued_spans, &tm_3d_cache))
        .collect();
    let domains: Vec<TmHelixDomainContext> = (0..span_slice.len())
        .map(|i| classify_tm_helix_domain_context(i, slabs[i], pre_domak_pdom, spine, &tm_3d_cache))
        .collect();
    let corroborated_or_strong = span_slice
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
    let mut kept: Vec<TopologySpanDto> = Vec::with_capacity(span_slice.len());
    for (i, &span) in span_slice.iter().enumerate() {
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
    if kept.len() == span_slice.len() {
        return Some(tm_3d_cache);
    }
    // Hessa (2007) Fig. 4 cooperative-only helices (`peak_score < 0.0`, ΔG_app > 0 kcal/mol)
    // cannot stand alone once every primary hydrophobic TM anchor (`peak_score >= 0.0`) has been
    // pruned by 3D/Pfam globular disproof (e.g., Huntingtin HEAT repeat 284..302 at ΔG = +1.56).
    if kept.iter().all(|s| s.peak_score < 0.0) {
        kept.clear();
    }
    *crop = rebuild_crop_with_3d_tms_and_idr(
        construct_slice,
        &spine.core.anchors,
        effective_sp_override,
        intent,
        &kept,
        spine,
    );
    None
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
pub(in crate::chain_eval) struct ChainLoopSidednessInput<'a, 's> {
    pub(in crate::chain_eval) cargo_slice: PolypeptideSlice<'a>,
    pub(in crate::chain_eval) expressed_slice: PolypeptideSlice<'a>,
    pub(in crate::chain_eval) topology_spans: &'a [TopologySpanDto],
    pub(in crate::chain_eval) rescued_tm_spans: &'a [ConstructSpan1],
    pub(in crate::chain_eval) resolved_sp: crate::chain_eval::biology::ResolvedSignalPeptide,
    pub(in crate::chain_eval) expressed_sp_override: SignalPeptideOverride,
    pub(in crate::chain_eval) cargo_sp_end0: usize,
    pub(in crate::chain_eval) spine: &'s PrecomputedChainSpine,
}

fn resolve_loop_bp_sp_posterior(input: &ChainLoopSidednessInput<'_, '_>) -> f32 {
    use pvault_core::biophysics::{
        CHOW_LOW_COST_INFO_POSITIVE_MIN, resolve_signal_peptide_posterior_residues,
    };

    let has_sp = input.resolved_sp.is_active();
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
pub(in crate::chain_eval) fn evaluate_chain_tm_loop_sidedness_posteriors<'s>(
    input: &ChainLoopSidednessInput<'_, 's>,
    tm_3d_cache: &mut Option<Tm3dChainEvalCache<'s>>,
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
    let mut tm_spans: Vec<TopologySpanDto> = input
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
    let helices: Vec<TmHelixEvidenceInput> = if tm_spans.is_empty() {
        Vec::new()
    } else {
        let cache =
            Tm3dChainEvalCache::ensure_for_spans(tm_3d_cache, residues, &tm_spans, input.spine);
        tm_spans
            .iter()
            .enumerate()
            .map(|(i, &span)| {
                // Retained TM helices MUST satisfy `l_tm >= 0.0` (`q >= 0.50`) so `propagate_flip_log_odds`
                // never inverts compartment parity across a retained helix: clamp `DisprovedSolubleNonSlab`
                // (`-2.20` nats) to neutral `Unmodeled` here after per-helix pruning has completed.
                let slab_3d =
                    match classify_tm_helix_3d_slab_evidence(i, input.rescued_tm_spans, cache) {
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
            .collect()
    };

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

/// Evaluates the strongest retained [`pvault_core::biophysics::TmHelixPosterior`] across active
/// `TransmembraneHelix` spans in `topology_spans` (using unclamped Hessa `ΔG_app`, actual 3D
/// lipid-belt/slab evidence, and globular domain context) for glass-box diagnostic attribution
/// (`RM-128` Phase 2B, `INV-AUDIT-BAYESIAN-CALIBRATION-1`).
#[must_use]
pub(in crate::chain_eval) fn evaluate_strongest_retained_tm_helix_posterior<'s>(
    residues: &[Residue],
    topology_spans: &[TopologySpanDto],
    rescued_tm_spans: &[ConstructSpan1],
    pre_domak_pdom: &crate::linkers_orthologs::PreDomakPdomResult,
    spine: &'s PrecomputedChainSpine,
    tm_3d_cache: &mut Option<Tm3dChainEvalCache<'s>>,
) -> Option<pvault_core::biophysics::TmHelixPosterior> {
    use pvault_core::biophysics::{
        DecisionCostProfile, TmHelixEvidenceInput, TmInsertionContext,
        fuse_single_tm_helix_posterior,
    };

    let mut tm_spans: Vec<TopologySpanDto> = topology_spans
        .iter()
        .copied()
        .filter(|s| s.kind == TopologySpanKind::TransmembraneHelix)
        .collect();
    if tm_spans.is_empty() {
        return None;
    }
    tm_spans.sort_by_key(|s| (s.span.start_1based(), s.span.end_1based()));
    let insertion_context = if tm_spans.len() >= 2 {
        TmInsertionContext::MultiPassCooperative
    } else {
        TmInsertionContext::Standalone
    };
    let cache = Tm3dChainEvalCache::ensure_for_spans(tm_3d_cache, residues, &tm_spans, spine);
    let mut best: Option<pvault_core::biophysics::TmHelixPosterior> = None;
    for (i, &span) in tm_spans.iter().enumerate() {
        let slab_3d = classify_tm_helix_3d_slab_evidence(i, rescued_tm_spans, cache);
        let domain_context =
            classify_tm_helix_domain_context(i, slab_3d, pre_domak_pdom, spine, cache);
        let post = fuse_single_tm_helix_posterior(
            TmHelixEvidenceInput {
                hessa_dg_kcal: -span.peak_score,
                domain_context,
                slab_3d,
                insertion_context,
            },
            DecisionCostProfile::HighFpCostWarningOrCrop,
        );
        if best
            .as_ref()
            .is_none_or(|cur| post.p_tm.total_cmp(&cur.p_tm).is_gt())
        {
            best = Some(post);
        }
    }
    best
}

pub(crate) fn apply_3d_tm_corroboration_and_globular_filter<'a>(
    construct_slice: PolypeptideSlice<'_>,
    intent: ConstructCompartmentIntent,
    effective_sp_override: SignalPeptideOverride,
    pre_domak_pdom: &crate::linkers_orthologs::PreDomakPdomResult,
    spine: &'a PrecomputedChainSpine,
    crop: &mut SolubleCoreCropDto,
    bio: &mut BiophysicsSummaryDto,
) -> (Vec<ConstructSpan1>, Option<Tm3dChainEvalCache<'a>>) {
    let (_, rescued_spans) = corroborate_crop_tm_spans_with_spine_3d(
        construct_slice,
        intent,
        effective_sp_override,
        bio.has_signal_peptide,
        spine,
        crop,
    );
    let tm_3d_cache = filter_globular_false_tm_spans_bayesian(
        construct_slice,
        intent,
        effective_sp_override,
        pre_domak_pdom,
        &rescued_spans,
        spine,
        crop,
    );
    let tm_count = crop
        .topology_spans
        .iter()
        .filter(|s| s.kind == TopologySpanKind::TransmembraneHelix)
        .count();
    bio.tm_helices = u8::try_from(tm_count).unwrap_or(u8::MAX);
    (rescued_spans, tm_3d_cache)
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
        let mk_atom = |ca: [f32; 3]| TmCoreAtom {
            q0: 0,
            ca,
            sc_dir: [0.0; 3],
            kd_tenths: 0,
            has_sc_dir: false,
        };
        let straight_tm = [
            mk_atom([0.0, 0.0, 0.0]),
            mk_atom([0.0, 0.0, 14.25]),
            mk_atom([0.0, 0.0, 28.5]),
        ];
        let surface_loop = [
            mk_atom([0.0, 0.0, 0.0]),
            mk_atom([6.0, 4.0, 8.0]),
            mk_atom([11.5, 0.0, 0.0]),
        ];
        assert!(span_ca_end_to_end_sq(&straight_tm) >= MAX_NON_SPANNING_LOOP_SQ);
        assert!(span_ca_end_to_end_sq(&surface_loop) < MAX_NON_SPANNING_LOOP_SQ);
    }

    #[test]
    fn cyp3a4_marginal_internal_helix_inside_pf00067_pruned_while_n_anchor_and_gpcr_preserved() {
        let pdom_cyp = PreDomakPdomResult {
            spans: vec![LabeledDomainSpan {
                span: ConstructSpan1::from_raw_1based(38, 493).expect("span"),
                family_name: Some("PF00067".to_owned()),
                canonical_len_bounds: None,
            }],
            ..PreDomakPdomResult::default()
        };
        let cyp_tms = [mk_tm(7, 27, 2.11), mk_tm(219, 241, -0.48)];
        let empty_spine = PrecomputedChainSpine::empty_short_circuit(503);
        let cyp_seq = vec![Residue::A; 503];
        let cyp_cache = Tm3dChainEvalCache::build(&cyp_seq, &cyp_tms, &empty_spine);

        let ctx_n_anchor = classify_tm_helix_domain_context(
            0,
            Tm3dSlabEvidence::Unmodeled,
            &pdom_cyp,
            &empty_spine,
            &cyp_cache,
        );
        let ctx_internal = classify_tm_helix_domain_context(
            1,
            Tm3dSlabEvidence::DisprovedSolubleNonSlab,
            &pdom_cyp,
            &empty_spine,
            &cyp_cache,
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
                span: ConstructSpan1::from_raw_1based(35, 340).expect("span"),
                family_name: Some("PF00001".to_owned()),
                canonical_len_bounds: None,
            }],
            ..PreDomakPdomResult::default()
        };
        let gpcr_tms = [
            mk_tm(39, 61, 1.80),
            mk_tm(70, 92, 1.50),
            mk_tm(108, 129, 1.40),
            mk_tm(307, 328, -4.01),
        ];
        let gpcr_cache = Tm3dChainEvalCache::build(&cyp_seq, &gpcr_tms, &empty_spine);
        let ctx_gpcr = classify_tm_helix_domain_context(
            3,
            Tm3dSlabEvidence::Unmodeled,
            &pdom_gpcr,
            &empty_spine,
            &gpcr_cache,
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
        use pvault_core::biophysics::MembraneNTermTopology;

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
        let (loops, n_topo) = evaluate_chain_tm_loop_sidedness_posteriors(
            &ChainLoopSidednessInput {
                cargo_slice: PolypeptideSlice::full_length(&gpcr),
                expressed_slice: PolypeptideSlice::full_length(&gpcr),
                topology_spans: &gpcr_tms,
                rescued_tm_spans: &[ConstructSpan1::from_raw_1based(307, 328).expect("span")],
                resolved_sp: ResolvedSignalPeptide::Absent,
                expressed_sp_override: SignalPeptideOverride::Predicted,
                cargo_sp_end0: 0,
                spine: &empty_spine,
            },
            &mut None,
        );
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
        let (retracted_loops, retracted_topo) = evaluate_chain_tm_loop_sidedness_posteriors(
            &ChainLoopSidednessInput {
                cargo_slice: PolypeptideSlice::full_length(&igk_like),
                expressed_slice: PolypeptideSlice::full_length(&igk_like),
                topology_spans: &[],
                rescued_tm_spans: &[],
                resolved_sp: ResolvedSignalPeptide::Absent,
                expressed_sp_override: SignalPeptideOverride::curated_flag(false),
                cargo_sp_end0: 0,
                spine: &sp_spine,
            },
            &mut None,
        );
        assert_eq!(retracted_topo, MembraneNTermTopology::Indeterminate);
        assert_eq!(retracted_loops.len(), 1);
        assert!(
            retracted_loops[0].p_lumenal < 0.01,
            "Retracted SP must inject sp_posterior=0.0, got {}",
            retracted_loops[0].p_lumenal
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

    #[test]
    fn cached_slab_ssot_corroborates_alpha_and_disproves_beta_barrel_collision() {
        use crate::crop_3d::{
            DualTrackMembraneSlabs3d, ProjectedMembraneSlab3d, ProjectedSlabSpan,
        };
        use pvault_3d::MembraneSlabClass;

        let seq = vec![Residue::A; 160];
        let tms = [mk_tm(20, 42, 1.8), mk_tm(90, 112, 1.5)];

        let mut alpha_spine = PrecomputedChainSpine::empty_short_circuit(seq.len());
        alpha_spine.core.membrane_slabs_3d = DualTrackMembraneSlabs3d {
            primary: Some(ProjectedMembraneSlab3d {
                class: MembraneSlabClass::AlphaTm,
                spans: vec![ProjectedSlabSpan {
                    span: ConstructSpan1::from_raw_1based(21, 41).expect("s"),
                    tilt_deg: 12.0,
                    has_internal_polymer_gap: false,
                }],
            }),
            afdb: None,
            has_omp_beta_barrel_3d: false,
        };
        let alpha_cache = Tm3dChainEvalCache::build(&seq, &tms, &alpha_spine);
        assert_eq!(
            classify_tm_helix_3d_slab_evidence(0, &[], &alpha_cache),
            Tm3dSlabEvidence::CorroboratedByBundleSlab
        );
        assert_eq!(
            classify_tm_helix_3d_slab_evidence(1, &[], &alpha_cache),
            Tm3dSlabEvidence::Unmodeled
        );

        let mut beta_spine = PrecomputedChainSpine::empty_short_circuit(seq.len());
        beta_spine.core.membrane_slabs_3d = DualTrackMembraneSlabs3d {
            primary: Some(ProjectedMembraneSlab3d {
                class: MembraneSlabClass::BetaOmp,
                spans: vec![
                    ProjectedSlabSpan {
                        span: ConstructSpan1::from_raw_1based(18, 30).expect("s1"),
                        tilt_deg: 32.0,
                        has_internal_polymer_gap: false,
                    },
                    ProjectedSlabSpan {
                        span: ConstructSpan1::from_raw_1based(110, 125).expect("s2"),
                        tilt_deg: 32.0,
                        has_internal_polymer_gap: false,
                    },
                ],
            }),
            afdb: None,
            has_omp_beta_barrel_3d: true,
        };
        let beta_cache = Tm3dChainEvalCache::build(&seq, &tms, &beta_spine);
        assert_eq!(
            classify_tm_helix_3d_slab_evidence(0, &[], &beta_cache),
            Tm3dSlabEvidence::DisprovedSolubleNonSlab
        );
        assert_eq!(
            classify_tm_helix_3d_slab_evidence(1, &[], &beta_cache),
            Tm3dSlabEvidence::DisprovedSolubleNonSlab
        );
    }

    #[test]
    fn pdom_span_is_modeled_globular_3d_rejects_nan_ca_coordinates() {
        use crate::projection::AtomConstructProjection;
        use pvault_3d::nerf::{AnchoredTorsionFrame, BackboneResidueAtoms};
        use pvault_core::types::{ConstructPos0, ModelAtomIdx0, P3dChainId, SequenceTermini};
        use pvault_query::service::discovery::PrecomputedCluster3d;
        use pvault_storage::p3d::{
            EnsembleResolutionSource, ResolvedSequenceEnsemble3D, StoredEnsemble3D,
        };
        use std::sync::Arc;

        let len = 220usize;
        let seq = vec![Residue::A; len];
        let valid_atoms: Vec<BackboneResidueAtoms> = (0..len)
            .map(|i| {
                #[expect(clippy::cast_precision_loss, reason = "i < 220 exact in f32")]
                let x = (i as f32) * 3.8;
                BackboneResidueAtoms {
                    n: [x - 1.2, 0.0, 0.0],
                    ca: [x, 0.0, 0.0],
                    c: [x + 1.2, 0.0, 0.0],
                    o: [x + 1.2, 1.2, 0.0],
                    cb: [x, 1.5, 0.0],
                }
            })
            .collect();
        let mut frame0 = AnchoredTorsionFrame::from_cartesian(&seq, &valid_atoms, None)
            .expect("valid cartesian frame");
        frame0.quality_q = vec![88u8; len];
        let mut nan_atoms = valid_atoms;
        for atom in &mut nan_atoms {
            atom.ca = [f32::NAN; 3];
        }
        let p3d = PrecomputedCluster3d::new(
            seq.clone(),
            ResolvedSequenceEnsemble3D {
                source: EnsembleResolutionSource::LinkedStructureVault {
                    chain_id: P3dChainId::new(0).expect("chain_id"),
                },
                structure_source: Some(pvault_core::types::StructureSource::AlphaFold3),
                license: None,
                chain_residues: seq.clone(),
                ensemble: StoredEnsemble3D {
                    state0: frame0,
                    variant_deltas: Vec::new(),
                },
                states_3di: None,
                span: None,
                full_chain_len: u16::try_from(len).ok(),
                termini: SequenceTermini::BOTH_INTACT,
                ref_segments: Vec::new(),
                seqres_n_lead: 0,
                seqres_c_tail: 0,
                mean_plddt: Some(88),
                mean_b_factor: None,
                resolution_angstroms: None,
                primary_accession: None,
                secondary_accession: None,
                bound_cofactors: Vec::new(),
                cofactor_contact_positions: Vec::new(),
            },
            nan_atoms,
        );
        let proj = AtomConstructProjection {
            construct_to_atom: (0..len)
                .map(|i| Some(ModelAtomIdx0::try_from_usize(i).expect("atom")))
                .collect(),
            atom_to_construct: (0..len)
                .map(|i| Some(ConstructPos0::try_from_usize(i).expect("pos")))
                .collect(),
            is_identity: true,
        };
        let mut spine = PrecomputedChainSpine::empty_short_circuit(len);
        spine.pre_resolved_3d = Some(Arc::new(p3d));
        spine.core.projection = Some(proj);

        let sp_dom = ConstructSpan1::from_raw_1based(10, 210).expect("span");
        let sp_tm = ConstructSpan1::from_raw_1based(80, 100).expect("span");
        assert!(
            !pdom_span_is_modeled_globular_3d(sp_dom, sp_tm, &spine),
            "NaN Cα template must never count as modeled 3D globular context"
        );
        let pdom = PreDomakPdomResult {
            spans: vec![LabeledDomainSpan {
                span: sp_dom,
                family_name: Some("PF99999".to_owned()),
                canonical_len_bounds: None,
            }],
            ..PreDomakPdomResult::default()
        };
        let tm = [mk_tm(80, 100, 1.0)];
        let cache = Tm3dChainEvalCache::build(&seq, &tm, &spine);
        assert_eq!(
            classify_tm_helix_domain_context(0, Tm3dSlabEvidence::Unmodeled, &pdom, &spine, &cache),
            TmHelixDomainContext::InsideGlobularPfam,
            "NaN Cα template must stay InsideGlobularPfam, never InsidePfamAnd3dGlobular"
        );
    }

    #[test]
    fn tm_3d_cache_matches_spans_reuses_unchanged_and_invalidates_changed() {
        let seq = vec![Residue::A; 180];
        let spine = PrecomputedChainSpine::empty_short_circuit(seq.len());
        let spans_v1 = vec![mk_tm(20, 42, 1.8), mk_tm(90, 112, 1.5)];
        let spans_same = vec![mk_tm(20, 42, 1.8), mk_tm(90, 112, 1.5)];
        let spans_peak_changed = vec![mk_tm(20, 42, 1.8), mk_tm(90, 112, 1.4)];
        let spans_pruned = vec![mk_tm(20, 42, 1.8)];

        let mut slot: Option<Tm3dChainEvalCache<'_>> = None;
        let ptr_first = std::ptr::from_ref(
            Tm3dChainEvalCache::ensure_for_spans(&mut slot, &seq, &spans_v1, &spine)
                .tm_spans
                .as_ref(),
        );
        assert!(slot.as_ref().is_some_and(|c| c.matches_spans(&spans_same)));
        assert!(
            !slot
                .as_ref()
                .is_some_and(|c| c.matches_spans(&spans_peak_changed))
        );
        assert!(
            !slot
                .as_ref()
                .is_some_and(|c| c.matches_spans(&spans_pruned))
        );

        // Unchanged spans reuse the existing allocation without rebuilding.
        let ptr_reused = std::ptr::from_ref(
            Tm3dChainEvalCache::ensure_for_spans(&mut slot, &seq, &spans_same, &spine)
                .tm_spans
                .as_ref(),
        );
        assert_eq!(ptr_first, ptr_reused);

        // Pruned spans invalidate and rebuild cleanly.
        let rebuilt = Tm3dChainEvalCache::ensure_for_spans(&mut slot, &seq, &spans_pruned, &spine);
        assert_eq!(rebuilt.tm_spans.len(), 1);
        assert!(rebuilt.matches_spans(&spans_pruned));
    }
}
