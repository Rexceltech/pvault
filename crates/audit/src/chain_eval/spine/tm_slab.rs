//! Dual-Track 3D Bilayer Membrane-Slab Projection, TM Corroboration, & Multipass Rescue
//! (`INV-AUDIT-3D-SLAB-SSOT-3`, `INV-W2A-TM-COOP-DSSP-3`, `INV-W2A-TM-BUNDLE-RESCUE-4`).
//!
//! Co-located with its primary consumers [`super::crop_tm`] and [`super::tm_3d_bayes`], consuming
//! the single `pvault_3d::detect_membrane_slab` SSOT once per chain spine with zero redundant
//! bilayer-slab recomputation.

use crate::projection::AtomConstructProjection;
use pvault_3d::math::dist_sq;
use pvault_3d::{MembraneSlabClass, MembraneSlabInput, MembraneSlabResult, detect_membrane_slab};
use pvault_core::biophysics::{
    MembraneNTermTopology, SignalPeptideOverride, SolubleCoreCropDto, TopologySpanDto,
    TopologySpanKind, best_hessa_window_dg_kcal_overlapping,
    evaluate_membrane_n_term_topology_evidence,
};
use pvault_core::types::{
    ConstructSpan1, Residue, SecondaryStructure, canonicalize_polymer_gap_runs,
};

/// Borrowed 3D coordinate & projection track for 3D-template transmembrane corroboration
/// (`INV-W2A-TM-COOP-DSSP-3`, `INV-W2A-TM-BUNDLE-RESCUE-4`).
#[derive(Copy, Clone)]
pub(crate) struct Tm3dTemplateTrack<'a> {
    pub(crate) p3d_ctx: &'a pvault_query::service::discovery::PrecomputedCluster3d,
    pub(crate) proj: &'a AtomConstructProjection,
}

/// Output of 3D-template transmembrane helix corroboration (`INV-W2A-TM-COOP-DSSP-3`,
/// `INV-W2A-TM-BUNDLE-RESCUE-4`).
#[derive(Clone, Debug)]
pub(crate) struct Tm3dCorroborationOutcome {
    pub(crate) tm_spans: Vec<TopologySpanDto>,
    pub(crate) refuted_cooperative_count: u8,
    pub(crate) rescued_multipass_count: u8,
}

impl Tm3dCorroborationOutcome {
    #[inline]
    #[must_use]
    pub(crate) const fn modified(&self) -> bool {
        self.refuted_cooperative_count > 0 || self.rescued_multipass_count > 0
    }
}

const TM_3D_RESCUE_MIN_HELIX_AA: usize = 15;
const TM_3D_RESCUE_MAX_HESSA_DG_KCAL: f32 = 5.0;
const TM_3D_SLAB_OVERLAP_MIN_AA: u16 = 5;
const TM_3D_BUNDLE_PACK_CUTOFF_SQ_A2: f32 = 12.0 * 12.0;
const TM_3D_BUNDLE_PACK_MIN_CONTACTS: usize = 3;
/// Spherical triangle-inequality coherence ceiling (`42.0 deg < 45.0 deg`) for multi-pass rescue:
/// two mutually orthogonal helices satisfy `theta_1 + theta_2 >= 90 deg => max(theta_1, theta_2) >= 45 deg`
/// under every $SO(3)$ rotation, guaranteeing orthogonal pairs can never anchor a rescue slab.
const TM_3D_RESCUE_MAX_ANCHOR_TILT_DEG: f32 = 42.0;

/// Construct-projected 3D bilayer slab span produced once from [`pvault_3d::detect_membrane_slab`]
/// (`INV-AUDIT-3D-SLAB-SSOT-3`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) struct ProjectedSlabSpan {
    pub(crate) span: ConstructSpan1,
    pub(crate) tilt_deg: f32,
    pub(crate) has_internal_polymer_gap: bool,
}

/// Construct-projected 3D bilayer slab result cached on [`crate::surface_and_rescue::PrecomputedChainSpineCore`]
/// (`INV-AUDIT-3D-SLAB-SSOT-3`).
#[derive(Clone, Debug, Default)]
pub(crate) struct ProjectedMembraneSlab3d {
    pub(crate) class: MembraneSlabClass,
    pub(crate) spans: Vec<ProjectedSlabSpan>,
}

/// Closed 1-byte provenance of 3D `AlphaTm` bilayer-slab corroboration (`A9 #1`, `INV-W9B-2`):
/// distinguishes primary-template lipid-belt support (`"3d_lipid_belt"`) from auxiliary AFDB
/// support outside an experimental template (`"afdb_3d_lipid_belt"`, e.g. `CYP3A4 P08684` `1TQN_A`
/// unmodeled `1..27`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum AlphaSlabCorroboration {
    #[default]
    None = 1,
    PrimaryTemplate = 2,
    AuxiliaryAfdb = 3,
}

const _: () = assert!(core::mem::size_of::<AlphaSlabCorroboration>() == 1);
const _: () = assert!(core::mem::size_of::<Option<AlphaSlabCorroboration>>() == 1);

impl AlphaSlabCorroboration {
    #[inline]
    #[must_use]
    pub(crate) const fn is_corroborated(self) -> bool {
        matches!(self, Self::PrimaryTemplate | Self::AuxiliaryAfdb)
    }

    #[inline]
    #[must_use]
    pub(crate) const fn to_tm_3d_slab_evidence(self) -> pvault_core::biophysics::Tm3dSlabEvidence {
        match self {
            Self::None => pvault_core::biophysics::Tm3dSlabEvidence::Unmodeled,
            Self::PrimaryTemplate => {
                pvault_core::biophysics::Tm3dSlabEvidence::CorroboratedByBundleSlab
            }
            Self::AuxiliaryAfdb => {
                pvault_core::biophysics::Tm3dSlabEvidence::CorroboratedByAfdbBundleSlab
            }
        }
    }
}

/// Dual-track (`primary` experimental/resolved + `afdb` full-length fallback) cached 3D bilayer
/// slab authority (`INV-AUDIT-3D-SLAB-SSOT-3`). Computed once per chain spine and reused across
/// all `pvault-audit` stages with zero parallel 3D bilayer-bundle estimators.
#[derive(Clone, Debug, Default)]
pub(crate) struct DualTrackMembraneSlabs3d {
    pub(crate) primary: Option<ProjectedMembraneSlab3d>,
    pub(crate) afdb: Option<ProjectedMembraneSlab3d>,
    pub(crate) has_omp_beta_barrel_3d: bool,
}

#[inline]
fn mapped_finite_atom(track: Tm3dTemplateTrack<'_>, q0: usize) -> Option<usize> {
    let a_idx = track.proj.construct_to_atom_usize(q0)?;
    let atom = track.p3d_ctx.atoms0.get(a_idx)?;
    pvault_3d::math::is_finite_xyz(atom.ca).then_some(a_idx)
}

#[inline]
fn atom_step_crosses_polymer_gap(
    atoms0: &[pvault_3d::nerf::BackboneResidueAtoms],
    canon_gaps: &[pvault_core::types::PolymerGapRun],
    prev_a: usize,
    next_a: usize,
) -> bool {
    let (lo, hi) = if prev_a <= next_a {
        (prev_a, next_a)
    } else {
        (next_a, prev_a)
    };
    if canon_gaps.iter().any(|g| {
        let gs = usize::from(g.atom_idx);
        lo < gs && gs <= hi
    }) {
        return true;
    }
    if next_a == prev_a + 1 {
        return !pvault_3d::nerf::has_peptide_bond_continuity(&atoms0[prev_a], &atoms0[next_a]);
    }
    false
}

/// Returns `true` iff `track` models `>= 70%` of `span` with finite $C_\alpha$ coordinates and
/// zero internal `PolymerGapRun` transitions.
fn track_models_span_70pct_ungapped(track: Tm3dTemplateTrack<'_>, span: ConstructSpan1) -> bool {
    let s0 = usize::from(span.start_1based().saturating_sub(1));
    let e0 = usize::from(span.end_1based());
    let span_len = e0.saturating_sub(s0);
    if span_len == 0 {
        return false;
    }
    let atoms0 = &track.p3d_ctx.atoms0;
    let canon_gaps = canonicalize_polymer_gap_runs(
        &track.p3d_ctx.resolved_3d.ensemble.state0.gap_runs,
        atoms0.len(),
    );
    let mut modeled = 0usize;
    let mut prev_a: Option<usize> = None;
    for q0 in s0..e0 {
        if let Some(a_idx) = mapped_finite_atom(track, q0) {
            if let Some(prev) = prev_a
                && atom_step_crosses_polymer_gap(atoms0, canon_gaps.as_ref(), prev, a_idx)
            {
                return false;
            }
            prev_a = Some(a_idx);
            modeled += 1;
        }
    }
    modeled.saturating_mul(10) >= span_len.saturating_mul(7)
}

/// Returns `true` iff `primary` models `< 70%` of the finite $C_\alpha$ residues across `afdb`'s
/// `BetaOmp` strand `spans` (strand-aware & loop-gap tolerant per `INV-AUDIT-3D-SLAB-SSOT-3`).
fn primary_leaves_afdb_beta_strands_unmodeled(
    primary: Tm3dTemplateTrack<'_>,
    afdb_beta_spans: &[ProjectedSlabSpan],
) -> bool {
    let mut total_strand_res = 0usize;
    let mut modeled_in_primary = 0usize;
    for sp in afdb_beta_spans {
        let s0 = usize::from(sp.span.start_1based().saturating_sub(1));
        let e0 = usize::from(sp.span.end_1based());
        for q0 in s0..e0 {
            total_strand_res += 1;
            if mapped_finite_atom(primary, q0).is_some() {
                modeled_in_primary += 1;
            }
        }
    }
    total_strand_res > 0
        && modeled_in_primary.saturating_mul(10) < total_strand_res.saturating_mul(7)
}

fn project_slab_result(
    raw: &MembraneSlabResult,
    track: Tm3dTemplateTrack<'_>,
) -> ProjectedMembraneSlab3d {
    if raw.class == MembraneSlabClass::Soluble {
        return ProjectedMembraneSlab3d::default();
    }
    let atoms0 = &track.p3d_ctx.atoms0;
    let canon_gaps = canonicalize_polymer_gap_runs(
        &track.p3d_ctx.resolved_3d.ensemble.state0.gap_runs,
        atoms0.len(),
    );
    let mut spans = Vec::with_capacity(raw.spans.len());
    for sp in &raw.spans {
        let a_start0 = usize::from(sp.start_1based.saturating_sub(1));
        let a_end0 = usize::from(sp.end_1based).min(atoms0.len());
        let mut min_q0 = usize::MAX;
        let mut max_q0 = 0usize;
        let mut mapped_cnt = 0usize;
        let mut prev_a: Option<usize> = None;
        let mut has_gap = false;
        for a0 in a_start0..a_end0 {
            if let Some(q0) = track.proj.atom_to_construct_usize(a0) {
                min_q0 = min_q0.min(q0);
                max_q0 = max_q0.max(q0);
                mapped_cnt += 1;
                if let Some(pa) = prev_a
                    && atom_step_crosses_polymer_gap(atoms0, canon_gaps.as_ref(), pa, a0)
                {
                    has_gap = true;
                }
                prev_a = Some(a0);
            }
        }
        if mapped_cnt < usize::from(TM_3D_SLAB_OVERLAP_MIN_AA) || min_q0 > max_q0 {
            continue;
        }
        let (Ok(s1), Ok(e1)) = (u16::try_from(min_q0 + 1), u16::try_from(max_q0 + 1)) else {
            continue;
        };
        if let Some(cspan) = ConstructSpan1::from_raw_1based(s1, e1) {
            spans.push(ProjectedSlabSpan {
                span: cspan,
                tilt_deg: sp.tilt_deg,
                has_internal_polymer_gap: has_gap,
            });
        }
    }
    spans.sort_by_key(|s| (s.span.start_1based(), s.span.end_1based()));
    if spans.is_empty() {
        return ProjectedMembraneSlab3d::default();
    }
    ProjectedMembraneSlab3d {
        class: raw.class,
        spans,
    }
}

/// Guards an unmapped full-length precursor prefix (`0..first_mapped_atom0`) on a template whose
/// canonical span starts at `1` (`span.start_1based() == 1`) when construct-level `PVTOPO05` or
/// curated SP projection produced no construct-mapped SP atoms (e.g., mature Type-I receptor
/// constructs or heterologous-leader constructs aligned onto a full-length AFDB precursor).
///
/// Monotonically clamps any template-native 1D `SignalP-HMM` cleavage end to `first_mapped_atom0`
/// (`Some(end.min(first_a))`) so zero construct-mapped atoms (`>= first_a`) are ever masked while
/// preventing an unmapped native precursor SP helix from hijacking `detect_membrane_slab` (`D5-H4`).
fn resolve_unmapped_precursor_sp_end0(track: Tm3dTemplateTrack<'_>) -> Option<usize> {
    if track
        .p3d_ctx
        .resolved_3d
        .span
        .is_none_or(|s| s.start_1based() != 1)
    {
        return None;
    }
    let first_mapped_atom0 = track
        .proj
        .atom_to_construct
        .iter()
        .position(Option::is_some)?;
    if first_mapped_atom0 == 0 {
        return None;
    }
    let active_res = track.p3d_ctx.active_3d_residues();
    let end = pvault_core::biophysics::signal_peptide_cleavage_pos(
        pvault_core::types::PolypeptideSlice::full_length(active_res),
    )
    .map(usize::from)?;
    let clamped = end.min(first_mapped_atom0).min(track.p3d_ctx.atoms0.len());
    (clamped > 0).then_some(clamped)
}

/// Resolves the 0-based exclusive signal-peptide cleavage end in `track`'s atom coordinates from
/// authoritative `sp_override` (`PVTOPO05` `NeuralPredicted` / `Curated`, falling back to legacy
/// 1D `SignalP-HMM` strictly under `SignalPeptideOverride::Predicted` [`--allow-no-topo`] or
/// unlocalized `Curated { has_signal_peptide: true, cleavage_end: None }`, `D5-H4`).
fn resolve_track_sp_cleavage_end0(
    track: Tm3dTemplateTrack<'_>,
    residues: &[Residue],
    sp_override: SignalPeptideOverride,
) -> Option<usize> {
    let atoms_len = track.p3d_ctx.atoms0.len();
    match sp_override {
        SignalPeptideOverride::NeuralPredicted {
            cleavage_end: Some(end1),
        }
        | SignalPeptideOverride::Curated {
            has_signal_peptide: true,
            cleavage_end: Some(end1),
        } => {
            let sp_end_q = usize::from(end1.get()).min(track.proj.construct_to_atom.len());
            let max_mapped_atom0 = (0..sp_end_q)
                .filter_map(|q0| track.proj.construct_to_atom_usize(q0))
                .max();
            if let Some(max_a0) = max_mapped_atom0 {
                Some(max_a0.saturating_add(1).min(atoms_len))
            } else {
                resolve_unmapped_precursor_sp_end0(track)
            }
        }
        SignalPeptideOverride::NeuralPredicted { cleavage_end: None }
        | SignalPeptideOverride::Curated {
            has_signal_peptide: false,
            ..
        } => resolve_unmapped_precursor_sp_end0(track),
        SignalPeptideOverride::Predicted
        | SignalPeptideOverride::Curated {
            has_signal_peptide: true,
            cleavage_end: None,
        } => track
            .p3d_ctx
            .resolved_3d
            .span
            .is_some_and(|s| s.start_1based() == 1)
            .then(|| {
                pvault_core::biophysics::signal_peptide_cleavage_pos(
                    pvault_core::types::PolypeptideSlice::full_length(residues),
                )
                .map(usize::from)
            })
            .flatten(),
    }
}

fn detect_and_project_track_slab(
    track: Tm3dTemplateTrack<'_>,
    overlaid_residues: Option<&[Residue]>,
    sp_override: SignalPeptideOverride,
) -> ProjectedMembraneSlab3d {
    let atoms0 = &track.p3d_ctx.atoms0;
    let active_res = track.p3d_ctx.active_3d_residues();
    let residues = overlaid_residues.unwrap_or(active_res);
    let gap_runs = &track.p3d_ctx.resolved_3d.ensemble.state0.gap_runs;
    let dssp_states = (atoms0.len() >= 18
        && residues.len() == atoms0.len()
        && (overlaid_residues.is_none() || residues == active_res))
        .then(|| track.p3d_ctx.dssp().states.as_slice());
    let sp_cleavage_end0 = resolve_track_sp_cleavage_end0(track, residues, sp_override);
    let raw = detect_membrane_slab(&MembraneSlabInput {
        atoms: atoms0,
        residues,
        gap_runs,
        quality: track.p3d_ctx.quality_track(),
        dssp_states,
        hse_up: None,
        sp_cleavage_end0,
    });
    project_slab_result(&raw, track)
}

fn track_span_has_beta_sheet_majority(track: Tm3dTemplateTrack<'_>, span: ConstructSpan1) -> bool {
    let dssp = track.p3d_ctx.dssp();
    let s0 = usize::from(span.start_1based().saturating_sub(1));
    let e0 = usize::from(span.end_1based());
    let mut modeled = 0usize;
    let mut sheet = 0usize;
    for q0 in s0..e0 {
        if let Some(a_idx) = mapped_finite_atom(track, q0)
            && let Some(&ss) = dssp.states.get(a_idx)
        {
            modeled += 1;
            if ss == SecondaryStructure::Sheet {
                sheet += 1;
            }
        }
    }
    modeled > 0 && sheet.saturating_mul(2) >= modeled
}

const MAX_STACK_SLAB_SPAN_CA: usize = 64;

#[inline]
fn collect_span_ca_into_stack(
    track: Tm3dTemplateTrack<'_>,
    sp: ConstructSpan1,
    buf: &mut [[f32; 3]; MAX_STACK_SLAB_SPAN_CA],
) -> Option<usize> {
    let s0 = usize::from(sp.start_1based().saturating_sub(1));
    let e0 = usize::from(sp.end_1based());
    if e0.saturating_sub(s0) > MAX_STACK_SLAB_SPAN_CA {
        return None;
    }
    let mut len = 0usize;
    for q0 in s0..e0 {
        if let Some(a_idx) = mapped_finite_atom(track, q0) {
            buf[len] = track.p3d_ctx.atoms0[a_idx].ca;
            len += 1;
        }
    }
    Some(len)
}

fn span_packs_against_bundle_direct(
    track: Tm3dTemplateTrack<'_>,
    cand: ConstructSpan1,
    bundle: ConstructSpan1,
) -> bool {
    let cs0 = usize::from(cand.start_1based().saturating_sub(1));
    let ce0 = usize::from(cand.end_1based());
    let bs0 = usize::from(bundle.start_1based().saturating_sub(1));
    let be0 = usize::from(bundle.end_1based());
    let mut contacts = 0usize;
    for q_c in cs0..ce0 {
        let Some(a_c) = mapped_finite_atom(track, q_c) else {
            continue;
        };
        let p = track.p3d_ctx.atoms0[a_c].ca;
        for q_b in bs0..be0 {
            let Some(a_b) = mapped_finite_atom(track, q_b) else {
                continue;
            };
            if dist_sq(p, track.p3d_ctx.atoms0[a_b].ca) <= TM_3D_BUNDLE_PACK_CUTOFF_SQ_A2 {
                contacts += 1;
                if contacts >= TM_3D_BUNDLE_PACK_MIN_CONTACTS {
                    return true;
                }
            }
        }
    }
    false
}

fn span_packs_against_track_spans(
    track: Tm3dTemplateTrack<'_>,
    cand: ConstructSpan1,
    bundle_spans: &[ProjectedSlabSpan],
) -> bool {
    let mut cand_buf = [[0.0f32; 3]; MAX_STACK_SLAB_SPAN_CA];
    let cand_len = collect_span_ca_into_stack(track, cand, &mut cand_buf);
    if cand_len == Some(0) {
        return false;
    }
    let mut bundle_buf = [[0.0f32; 3]; MAX_STACK_SLAB_SPAN_CA];
    for b in bundle_spans {
        if let Some(c_len) = cand_len
            && let Some(b_len) = collect_span_ca_into_stack(track, b.span, &mut bundle_buf)
        {
            let mut contacts = 0usize;
            for &p in &cand_buf[..c_len] {
                for &q in &bundle_buf[..b_len] {
                    if dist_sq(p, q) <= TM_3D_BUNDLE_PACK_CUTOFF_SQ_A2 {
                        contacts += 1;
                        if contacts >= TM_3D_BUNDLE_PACK_MIN_CONTACTS {
                            return true;
                        }
                    }
                }
            }
        } else if span_packs_against_bundle_direct(track, cand, b.span) {
            return true;
        }
    }
    false
}

impl DualTrackMembraneSlabs3d {
    /// Evaluates and caches 3D bilayer slabs once across `primary` and optional `afdb` tracks
    /// with strand-aware experimental-first `BetaOmp` precedence (`INV-AUDIT-3D-SLAB-SSOT-3`).
    #[must_use]
    pub(crate) fn build(
        primary: Option<(Tm3dTemplateTrack<'_>, Option<&[Residue]>)>,
        afdb: Option<(Tm3dTemplateTrack<'_>, Option<&[Residue]>)>,
        sp_override: SignalPeptideOverride,
    ) -> Self {
        let primary_slab =
            primary.map(|(t, seq)| detect_and_project_track_slab(t, seq, sp_override));
        let afdb_slab = afdb.map(|(t, seq)| detect_and_project_track_slab(t, seq, sp_override));
        let primary_is_beta = primary_slab
            .as_ref()
            .is_some_and(|s| s.class == MembraneSlabClass::BetaOmp);
        let afdb_beta_admitted = afdb_slab
            .as_ref()
            .filter(|s| s.class == MembraneSlabClass::BetaOmp)
            .is_some_and(|af_s| match primary {
                None => true,
                Some((prim_track, _)) => {
                    primary_leaves_afdb_beta_strands_unmodeled(prim_track, &af_s.spans)
                }
            });
        Self {
            primary: primary_slab,
            afdb: afdb_slab,
            has_omp_beta_barrel_3d: primary_is_beta || afdb_beta_admitted,
        }
    }

    /// Returns the active projected `BetaOmp` slab (primary-first) when `has_omp_beta_barrel_3d`.
    #[must_use]
    fn active_beta_omp_slab(&self) -> Option<&ProjectedMembraneSlab3d> {
        if !self.has_omp_beta_barrel_3d {
            return None;
        }
        self.primary
            .as_ref()
            .filter(|s| s.class == MembraneSlabClass::BetaOmp)
            .or_else(|| {
                self.afdb
                    .as_ref()
                    .filter(|s| s.class == MembraneSlabClass::BetaOmp)
            })
    }

    /// Classifies `AlphaTm` bilayer-slab corroboration provenance for `span` under experimental-first
    /// coverage-gated dual-track precedence (`INV-AUDIT-3D-SLAB-SSOT-3`, `A9 #1`).
    #[must_use]
    pub(crate) fn span_corroborated_by_alpha_slab(
        &self,
        span: ConstructSpan1,
        primary_track: Option<Tm3dTemplateTrack<'_>>,
    ) -> AlphaSlabCorroboration {
        if let Some(ref p) = self.primary
            && p.class == MembraneSlabClass::AlphaTm
            && p.spans.iter().any(|s| {
                s.span
                    .overlaps_min_residues(span, TM_3D_SLAB_OVERLAP_MIN_AA)
            })
        {
            return AlphaSlabCorroboration::PrimaryTemplate;
        }
        let Some(ref a) = self.afdb else {
            return AlphaSlabCorroboration::None;
        };
        if a.class != MembraneSlabClass::AlphaTm
            || !a.spans.iter().any(|s| {
                s.span
                    .overlaps_min_residues(span, TM_3D_SLAB_OVERLAP_MIN_AA)
            })
        {
            return AlphaSlabCorroboration::None;
        }
        let Some(prim_t) = primary_track else {
            return AlphaSlabCorroboration::AuxiliaryAfdb;
        };
        if !track_models_span_70pct_ungapped(prim_t, span) {
            return AlphaSlabCorroboration::AuxiliaryAfdb;
        }
        // Cryo-EM kinked NPxxY TM7 rescue exception (`7DHI_R`): allow AFDB corroboration when
        // primary is already `AlphaTm`, has no β-sheet contradiction on `span`, and `span` packs
        // against the primary TM bundle.
        if self.primary.as_ref().is_some_and(|p| {
            p.class == MembraneSlabClass::AlphaTm
                && !track_span_has_beta_sheet_majority(prim_t, span)
                && span_packs_against_track_spans(prim_t, span, &p.spans)
        }) {
            AlphaSlabCorroboration::AuxiliaryAfdb
        } else {
            AlphaSlabCorroboration::None
        }
    }

    /// Returns `true` iff `span` collides with a confirmed 3D `BetaOmp` β-barrel (either
    /// directly overlapping a β-barrel strand or enclosed inside the β-barrel domain envelope).
    #[must_use]
    pub(crate) fn span_contradicted_by_beta_barrel(&self, span: ConstructSpan1) -> bool {
        let Some(beta) = self.active_beta_omp_slab() else {
            return false;
        };
        span_contradicted_by_beta_barrel_iter(span, beta.spans.iter().map(|s| s.span))
    }
}

/// Permutation-invariant β-barrel contradiction check (`INV-AUDIT-3D-SLAB-SSOT-3`): returns `true`
/// iff `span` either overlaps any β-barrel strand by `>= 5 aa` or has `>= 50%` of its length
/// enclosed within the `[min(start), max(end)]` β-barrel domain envelope.
#[must_use]
pub fn span_contradicted_by_beta_barrel_spans(
    span: ConstructSpan1,
    beta_spans: &[ConstructSpan1],
) -> bool {
    span_contradicted_by_beta_barrel_iter(span, beta_spans.iter().copied())
}

fn span_contradicted_by_beta_barrel_iter(
    span: ConstructSpan1,
    beta_spans: impl IntoIterator<Item = ConstructSpan1>,
) -> bool {
    let mut min_start = u16::MAX;
    let mut max_end = 0u16;
    let mut any = false;
    for b in beta_spans {
        if b.overlaps_min_residues(span, TM_3D_SLAB_OVERLAP_MIN_AA) {
            return true;
        }
        min_start = min_start.min(b.start_1based());
        max_end = max_end.max(b.end_1based());
        any = true;
    }
    if any && let Some(env) = ConstructSpan1::from_raw_1based(min_start, max_end) {
        let lo = span.start_1based().max(env.start_1based());
        let hi = span.end_1based().min(env.end_1based());
        if hi >= lo {
            let ov = usize::from(hi - lo) + 1;
            return ov.saturating_mul(2) >= usize::from(span.len_u16());
        }
    }
    false
}

fn refute_uncorroborated_1d_tm_spans(
    initial_tms: &[TopologySpanDto],
    slabs: &DualTrackMembraneSlabs3d,
    primary: Option<Tm3dTemplateTrack<'_>>,
    afdb: Option<Tm3dTemplateTrack<'_>>,
) -> (Vec<TopologySpanDto>, u8) {
    let mut kept = Vec::with_capacity(initial_tms.len());
    let mut refuted = 0u8;
    for &tm in initial_tms {
        if slabs.span_contradicted_by_beta_barrel(tm.span) {
            refuted = refuted.saturating_add(1);
            continue;
        }
        if tm.peak_score < 0.0 {
            let corroborated = slabs
                .span_corroborated_by_alpha_slab(tm.span, primary)
                .is_corroborated();
            let modeled_authoritative = primary
                .is_some_and(|t| track_models_span_70pct_ungapped(t, tm.span))
                || afdb.is_some_and(|t| track_models_span_70pct_ungapped(t, tm.span));
            if modeled_authoritative && !corroborated {
                refuted = refuted.saturating_add(1);
                continue;
            }
        }
        kept.push(tm);
    }
    (kept, refuted)
}

fn collect_authoritative_rescue_slab_spans(
    kept: &[TopologySpanDto],
    slabs: &DualTrackMembraneSlabs3d,
    primary: Option<Tm3dTemplateTrack<'_>>,
) -> Vec<ProjectedSlabSpan> {
    let mut out = Vec::new();
    let count_confirmed_overlap = |slab: &ProjectedMembraneSlab3d| -> usize {
        kept.iter()
            .filter(|tm| {
                slab.spans.iter().any(|s| {
                    s.tilt_deg <= TM_3D_RESCUE_MAX_ANCHOR_TILT_DEG
                        && s.span
                            .overlaps_min_residues(tm.span, TM_3D_SLAB_OVERLAP_MIN_AA)
                })
            })
            .count()
    };
    if let Some(ref p) = slabs.primary
        && p.class == MembraneSlabClass::AlphaTm
        && count_confirmed_overlap(p) >= 2
    {
        out.extend(
            p.spans
                .iter()
                .copied()
                .filter(|s| !s.has_internal_polymer_gap),
        );
        if let Some(ref a) = slabs.afdb
            && a.class == MembraneSlabClass::AlphaTm
            && let Some(prim_t) = primary
        {
            for &af_sp in &a.spans {
                if af_sp.has_internal_polymer_gap
                    || out.iter().any(|s| {
                        s.span
                            .overlaps_min_residues(af_sp.span, TM_3D_SLAB_OVERLAP_MIN_AA)
                    })
                {
                    continue;
                }
                let unmodeled_in_prim = !track_models_span_70pct_ungapped(prim_t, af_sp.span);
                let packs_in_prim = !unmodeled_in_prim
                    && !track_span_has_beta_sheet_majority(prim_t, af_sp.span)
                    && span_packs_against_track_spans(prim_t, af_sp.span, &p.spans);
                if unmodeled_in_prim || packs_in_prim {
                    out.push(af_sp);
                }
            }
        }
        return out;
    }
    if let Some(ref a) = slabs.afdb
        && a.class == MembraneSlabClass::AlphaTm
        && count_confirmed_overlap(a) >= 2
    {
        for &af_sp in &a.spans {
            if af_sp.has_internal_polymer_gap {
                continue;
            }
            if primary.is_some_and(|pt| track_models_span_70pct_ungapped(pt, af_sp.span)) {
                continue;
            }
            out.push(af_sp);
        }
    }
    out
}

fn rescue_slab_multipass_tm_spans(
    residues: &[Residue],
    sp_span: Option<ConstructSpan1>,
    has_signal_peptide: bool,
    kept: &mut Vec<TopologySpanDto>,
    slabs: &DualTrackMembraneSlabs3d,
    primary: Option<Tm3dTemplateTrack<'_>>,
) -> u8 {
    let slab_spans = collect_authoritative_rescue_slab_spans(kept, slabs, primary);
    if slab_spans.is_empty() {
        return 0;
    }
    let seq_len = residues.len();
    let mut occupied = vec![false; seq_len];
    if let Some(sp) = sp_span {
        let s0 = usize::from(sp.start_1based().saturating_sub(1)).min(seq_len);
        let e0 = usize::from(sp.end_1based()).min(seq_len);
        occupied[s0..e0].fill(true);
    }
    for tm in kept.iter() {
        let s0 = usize::from(tm.span.start_1based().saturating_sub(1)).min(seq_len);
        let e0 = usize::from(tm.span.end_1based()).min(seq_len);
        occupied[s0..e0].fill(true);
    }

    let mut candidates = Vec::new();
    for s in slab_spans {
        if kept.iter().any(|tm| tm.span.overlaps(s.span))
            || sp_span.is_some_and(|sp| sp.overlaps(s.span))
            || candidates
                .iter()
                .any(|c: &TopologySpanDto| c.span.overlaps(s.span))
        {
            continue;
        }
        let r_s0 = usize::from(s.span.start_1based().saturating_sub(1)).min(seq_len);
        let r_e0 = usize::from(s.span.end_1based()).min(seq_len);
        if r_e0 <= r_s0 {
            continue;
        }
        let mut allow_s0 = r_s0;
        while allow_s0 > 0 && !occupied[allow_s0 - 1] {
            allow_s0 -= 1;
        }
        let mut allow_e0 = r_e0;
        while allow_e0 < seq_len && !occupied[allow_e0] {
            allow_e0 += 1;
        }
        let (Ok(as1), Ok(ae1)) = (u16::try_from(allow_s0 + 1), u16::try_from(allow_e0)) else {
            continue;
        };
        let Some(allow_span) = ConstructSpan1::from_raw_1based(as1, ae1) else {
            continue;
        };
        let Some((best_span, dg_kcal)) = best_hessa_window_dg_kcal_overlapping(
            residues,
            s.span,
            allow_span,
            TM_3D_RESCUE_MIN_HELIX_AA,
        ) else {
            continue;
        };
        if dg_kcal > TM_3D_RESCUE_MAX_HESSA_DG_KCAL {
            continue;
        }
        if candidates
            .iter()
            .any(|c: &TopologySpanDto| c.span.overlaps(best_span))
        {
            continue;
        }
        let bs0 = usize::from(best_span.start_1based().saturating_sub(1)).min(seq_len);
        let be0 = usize::from(best_span.end_1based()).min(seq_len);
        occupied[bs0..be0].fill(true);
        let stability_kcal = ((-dg_kcal) * 100.0).round() / 100.0;
        candidates.push(TopologySpanDto {
            kind: TopologySpanKind::TransmembraneHelix,
            span: best_span,
            peak_score: stability_kcal,
            provenance: None,
            heptad_stutters: None,
        });
    }
    if candidates.is_empty() {
        return 0;
    }

    // von Heijne (1992) positive-inside SSOT guard (`INV-W2A-TM-BUNDLE-RESCUE-4`)
    let mut merged = kept.clone();
    merged.extend_from_slice(&candidates);
    merged.sort_by_key(|s| (s.span.start_1based(), s.span.end_1based()));
    if !has_signal_peptide && sp_span.is_none() {
        let before = evaluate_membrane_n_term_topology_evidence(residues, kept, false);
        let after = evaluate_membrane_n_term_topology_evidence(residues, &merged, false);
        let degraded_to_indeterminate = before.topology != MembraneNTermTopology::Indeterminate
            && after.topology == MembraneNTermTopology::Indeterminate;
        let weakened_flip = before.topology != MembraneNTermTopology::Indeterminate
            && after.topology != before.topology
            && after.kr_contrast() < before.kr_contrast();
        if degraded_to_indeterminate || weakened_flip {
            return 0;
        }
    }

    let rescued_n = u8::try_from(candidates.len()).unwrap_or(u8::MAX);
    *kept = merged;
    rescued_n
}

/// Corroborates 1D Hessa transmembrane spans against cached [`DualTrackMembraneSlabs3d`]
/// (`INV-AUDIT-3D-SLAB-SSOT-3`), consuming the single `pvault-3d::membrane_slab` SSOT with zero
/// redundant slab recomputation.
#[must_use]
pub(crate) fn corroborate_tm_spans_with_cached_slabs(
    residues: &[Residue],
    crop: &SolubleCoreCropDto,
    has_signal_peptide: bool,
    slabs: &DualTrackMembraneSlabs3d,
    primary: Option<Tm3dTemplateTrack<'_>>,
    afdb_fallback: Option<Tm3dTemplateTrack<'_>>,
) -> Tm3dCorroborationOutcome {
    let initial_tms: Vec<TopologySpanDto> = crop
        .topology_spans
        .iter()
        .copied()
        .filter(|s| s.kind == TopologySpanKind::TransmembraneHelix)
        .collect();
    if initial_tms.is_empty() || (slabs.primary.is_none() && slabs.afdb.is_none()) {
        return Tm3dCorroborationOutcome {
            tm_spans: initial_tms,
            refuted_cooperative_count: 0,
            rescued_multipass_count: 0,
        };
    }

    let (mut kept, refuted_cooperative_count) =
        refute_uncorroborated_1d_tm_spans(&initial_tms, slabs, primary, afdb_fallback);
    let sp_span = crop
        .topology_spans
        .iter()
        .find(|s| s.kind == TopologySpanKind::SignalPeptide)
        .map(|s| s.span);
    let rescued_multipass_count = rescue_slab_multipass_tm_spans(
        residues,
        sp_span,
        has_signal_peptide,
        &mut kept,
        slabs,
        primary,
    );
    Tm3dCorroborationOutcome {
        tm_spans: kept,
        refuted_cooperative_count,
        rescued_multipass_count,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn span_packs_against_track_spans_handles_per_helix_isolation_and_over_64aa_fallback() {
        let n = 160usize;
        let seq = vec![Residue::L; n];
        let mut atoms: Vec<pvault_3d::nerf::BackboneResidueAtoms> = (0..n)
            .map(|i| {
                // Place all atoms far from the origin and far from each other by default.
                let ca = [((i + 1) as f32) * 20.0 + 100.0, 0.0, 0.0];
                pvault_3d::nerf::BackboneResidueAtoms {
                    n: [ca[0] - 1.0, 0.0, 0.0],
                    ca,
                    c: [ca[0] + 1.0, 0.0, 0.0],
                    o: [ca[0] + 1.0, 1.0, 0.0],
                    cb: [ca[0], 1.5, 0.0],
                }
            })
            .collect();
        // Candidate span 1..=70 (> 64 aa -> triggers direct zero-alloc fallback).
        // Put atom 68 (index 67, beyond the 64-element stack cap) near two distant bundle helices:
        // bundle1 (80..=95): only 2 contacts (below TM_3D_BUNDLE_PACK_MIN_CONTACTS = 3),
        // bundle2 (100..=115): only 2 contacts -> must NOT sum to 4 across distinct helices!
        atoms[67].ca = [0.0, 0.0, 0.0];
        atoms[80].ca = [5.0, 0.0, 0.0];
        atoms[81].ca = [6.0, 0.0, 0.0];
        atoms[100].ca = [0.0, 5.0, 0.0];
        atoms[101].ca = [0.0, 6.0, 0.0];
        let p3d = crate::tests::fixtures::build_synthetic_precomputed_3d(&seq, atoms.clone(), None);
        let proj = AtomConstructProjection::identity(n);
        let track = Tm3dTemplateTrack {
            p3d_ctx: &p3d,
            proj: &proj,
        };
        let mk_slab = |s: u16, e: u16| ProjectedSlabSpan {
            span: ConstructSpan1::from_raw_1based(s, e).expect("span"),
            tilt_deg: 15.0,
            has_internal_polymer_gap: false,
        };
        let cand_long = ConstructSpan1::from_raw_1based(1, 70).expect("cand_long");
        let bundles = [mk_slab(81, 95), mk_slab(101, 115)];
        assert!(
            !span_packs_against_track_spans(track, cand_long, &bundles),
            "2 + 2 contacts split across two helices must NOT sum across bundle spans"
        );
        // Adding a 3rd contact in bundle2 at atom 67 (index 67 > 64) must pack with zero truncation!
        atoms[102].ca = [0.0, 0.0, 5.0];
        let p3d_pack = crate::tests::fixtures::build_synthetic_precomputed_3d(&seq, atoms, None);
        let track_pack = Tm3dTemplateTrack {
            p3d_ctx: &p3d_pack,
            proj: &proj,
        };
        assert!(
            span_packs_against_track_spans(track_pack, cand_long, &bundles),
            ">64 aa span must pack via direct zero-alloc fallback without truncating residue 68"
        );
    }

    fn build_protruding_nterm_helix_atoms(n: usize) -> Vec<pvault_3d::nerf::BackboneResidueAtoms> {
        (0..n)
            .map(|i| {
                if i < 25 {
                    let theta = (i as f32) * 100.0_f32.to_radians();
                    let r = 2.3_f32;
                    let ca = [r * theta.cos(), r * theta.sin(), (i as f32) * 1.5];
                    let out = [theta.cos(), theta.sin(), 0.0];
                    pvault_3d::nerf::BackboneResidueAtoms {
                        n: [ca[0] - 0.5 * out[1], ca[1] + 0.5 * out[0], ca[2] - 0.7],
                        ca,
                        c: [ca[0] + 0.5 * out[1], ca[1] - 0.5 * out[0], ca[2] + 0.7],
                        o: [ca[0] + 0.5 * out[1], ca[1] - 0.5 * out[0], ca[2] + 1.9],
                        cb: [ca[0] + 1.5 * out[0], ca[1] + 1.5 * out[1], ca[2]],
                    }
                } else {
                    let k = (i - 25) as f32;
                    let ca = [40.0 + (k % 10.0) * 3.8, (k / 10.0).floor() * 4.5, 0.0];
                    pvault_3d::nerf::BackboneResidueAtoms {
                        n: [ca[0] - 1.2, ca[1], ca[2]],
                        ca,
                        c: [ca[0] + 1.2, ca[1], ca[2]],
                        o: [ca[0] + 1.2, ca[1] + 1.2, ca[2]],
                        cb: [ca[0], ca[1] + 1.5, ca[2]],
                    }
                }
            })
            .collect()
    }

    #[test]
    fn d5_h4_pvtopo_sp_cleavage_masks_rm177_and_blocks_legacy_signalp_fallback() {
        use core::num::NonZeroU16;

        let n = 120usize;
        let n_u16 = u16::try_from(n).expect("n fits u16");
        let mut seq = vec![Residue::E; n];
        seq[0] = Residue::M;
        seq[1] = Residue::K;
        seq[2..22].fill(Residue::L);
        seq[22..25].fill(Residue::P);
        assert!(
            pvault_core::biophysics::signal_peptide_cleavage_pos(
                pvault_core::types::PolypeptideSlice::full_length(&seq)
            )
            .is_none(),
            "legacy SignalP-HMM must miss Pro-terminated SP fixture"
        );

        let atoms = build_protruding_nterm_helix_atoms(n);
        let p3d = crate::tests::fixtures::build_synthetic_precomputed_3d(
            &seq,
            atoms.clone(),
            pvault_core::types::CanonicalSpan0::from_raw(0, n_u16),
        );
        let proj = AtomConstructProjection::identity(n);
        let track = Tm3dTemplateTrack {
            p3d_ctx: &p3d,
            proj: &proj,
        };
        let pvtopo_sp = SignalPeptideOverride::NeuralPredicted {
            cleavage_end: NonZeroU16::new(25),
        };
        assert_eq!(
            resolve_track_sp_cleavage_end0(track, &seq, pvtopo_sp),
            Some(25)
        );
        let slab_with_pvtopo =
            DualTrackMembraneSlabs3d::build(Some((track, Some(&seq))), None, pvtopo_sp);
        assert!(
            slab_with_pvtopo
                .primary
                .as_ref()
                .is_none_or(|p| p.class == MembraneSlabClass::Soluble),
            "PVTOPO05 SP cleavage end=25 must prevent RM-177 from promoting N-terminal SP to AlphaTm: {:?}",
            slab_with_pvtopo.primary
        );

        // N-terminal signal-anchor (atom 0 mapped & PVTOPO05 says no SP): must NOT invoke legacy SignalP-HMM.
        let mut sp_seq: Vec<Residue> = "MKLLLLLLLLLLLLLLVSAQA"
            .bytes()
            .map(|b| Residue::from_ascii(b).expect("ascii residue"))
            .collect();
        sp_seq.extend(std::iter::repeat_n(Residue::E, n - sp_seq.len()));
        let p3d_sp = crate::tests::fixtures::build_synthetic_precomputed_3d(
            &sp_seq,
            atoms,
            pvault_core::types::CanonicalSpan0::from_raw(0, n_u16),
        );
        let track_full = Tm3dTemplateTrack {
            p3d_ctx: &p3d_sp,
            proj: &proj,
        };
        assert_eq!(
            resolve_track_sp_cleavage_end0(
                track_full,
                &sp_seq,
                SignalPeptideOverride::NeuralPredicted { cleavage_end: None }
            ),
            None
        );
    }

    #[test]
    fn d5_h4_unmapped_precursor_sp_guard_clamps_monotonically_and_protects_mature_crystals() {
        use core::num::NonZeroU16;
        use pvault_core::types::{ModelAtomIdx0, Pos0};

        let n = 120usize;
        let n_u16 = u16::try_from(n).expect("n fits u16");
        let mut sp_seq: Vec<Residue> = "MKLLLLLLLLLLLLLLVSAQA"
            .bytes()
            .map(|b| Residue::from_ascii(b).expect("ascii residue"))
            .collect();
        sp_seq.extend(std::iter::repeat_n(Residue::E, n - sp_seq.len()));
        let sp_legacy_end = pvault_core::biophysics::signal_peptide_cleavage_pos(
            pvault_core::types::PolypeptideSlice::full_length(&sp_seq),
        )
        .expect("canonical Sec/SPI must trigger legacy SignalP-HMM")
            as usize;
        assert!(sp_legacy_end >= 18);

        let atoms = build_protruding_nterm_helix_atoms(n);
        // 1. Mature crystal (`span.start_1based() == 30 > 1`) with unmapped construct SP 1..=24 -> None.
        let p3d_mature = crate::tests::fixtures::build_synthetic_precomputed_3d(
            &sp_seq,
            atoms.clone(),
            pvault_core::types::CanonicalSpan0::from_raw(29, n_u16),
        );
        let unmapped_sp_proj = AtomConstructProjection {
            atom_to_construct: (0..n)
                .map(|a| Some(Pos0::try_from_usize(a + 29).expect("q")))
                .collect(),
            construct_to_atom: (0..29)
                .map(|_| None)
                .chain((0..n).map(|a| Some(ModelAtomIdx0::try_from_usize(a).expect("a"))))
                .collect(),
            is_identity: false,
            template_gap_runs: Vec::new(),
        };
        let track_mature = Tm3dTemplateTrack {
            p3d_ctx: &p3d_mature,
            proj: &unmapped_sp_proj,
        };
        assert_eq!(
            resolve_track_sp_cleavage_end0(
                track_mature,
                &sp_seq,
                SignalPeptideOverride::NeuralPredicted {
                    cleavage_end: NonZeroU16::new(24)
                }
            ),
            None
        );

        // 2. Mature construct (`first_a = sp_legacy_end - 2`) mapped onto full-length AFDB precursor
        //    (`span.start_1based() == 1`): clamps monotonically to `Some(first_a)`.
        let p3d_precursor = crate::tests::fixtures::build_synthetic_precomputed_3d(
            &sp_seq,
            atoms,
            pvault_core::types::CanonicalSpan0::from_raw(0, n_u16),
        );
        let first_a = sp_legacy_end - 2;
        let mature_on_afdb_proj = AtomConstructProjection {
            atom_to_construct: (0..first_a)
                .map(|_| None)
                .chain((0..(n - first_a)).map(|q| Some(Pos0::try_from_usize(q).expect("q"))))
                .collect(),
            construct_to_atom: (first_a..n)
                .map(|a| Some(ModelAtomIdx0::try_from_usize(a).expect("a")))
                .collect(),
            is_identity: false,
            template_gap_runs: Vec::new(),
        };
        let track_afdb_precursor = Tm3dTemplateTrack {
            p3d_ctx: &p3d_precursor,
            proj: &mature_on_afdb_proj,
        };
        assert_eq!(
            resolve_track_sp_cleavage_end0(
                track_afdb_precursor,
                &sp_seq,
                SignalPeptideOverride::NeuralPredicted { cleavage_end: None }
            ),
            Some(first_a),
            "unmapped full-length precursor SP with +2 aa SignalP-HMM overestimate must clamp to Some(first_a)"
        );
    }
}
