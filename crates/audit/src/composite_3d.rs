//! Multi-Domain Chimera Composite Per-Domain `.p3d` Projection (`INV-D3-MULTIDOMAIN-3D-PROJECTION-4`,
//! `INV-STAGE23-DOMAIN-MAP-TOTALITY`).
//!
//! When a construct spans `>= 2` non-overlapping homologous domains (`segments.len() >= 2`,
//! including both tandem fusions like `GFP-(GGGGS)3-KRAS` and discontinuous insertion chimeras
//! like `ADRB2-T4L`) and the primary template fails the Stage A high-identity full-cover fast skip,
//! resolves each domain independently on its own `.p3d` template via `DomainResidueMap` totality,
//! applies Stage B non-circular dominance checking (with reflexivity and full-construct
//! dimensional homogeneity), gates 3D disulfides on pre-pairing local-register confidence, and
//! emits a unified [`ChainStructuralModel`].

use crate::chain_eval::{
    CachedDomainEvoEntry, DeepCladeEvidence, DomainCompleteness, DomainCoverSegment,
    PrecomputedChainSpine, RescueReportMeta, RescueTrackOutcome,
};
use crate::crop_3d::{GlobularFoldAuthority, classify_effective_3d_fold_authority};
use crate::dto::{ChainSurfaceAuditDto, ConstructAuditQuery, ProjectedDomainTemplateDto};
use crate::projection::{
    AtomConstructProjection, AtomEvolutionaryPriorInput, build_atom_evolutionary_priors_with_input,
};
use crate::rescue::{
    GlobularRescueEligibility, MIN_PROSS_MSA_NEFF, ProssRescueAbstention, SerpRescueAbstention,
    build_single_sequence_clade_and_hoisted, filter_pross_proposals_colloidal_safe,
    filter_serp_patches_colloidal_safe,
};
use crate::structural_model::{
    ChainStructuralModel, DomainResidueMap, DomainTopologySpan, ProjectedDomain3d,
};
use crate::surface_and_rescue::{
    AfdbDisorderTrack, DualTrackTemplateResolveSpec, MsaAtomConservationCtx,
    build_window_3d_metal_masks_and_atom_seq, collect_untruncated_3d_disulfide_bonded_cys_with_map,
    collect_untruncated_3d_redox_occupied_cys_with_map, project_msa_cys_his_freq_to_atoms,
};
use pvault_core::biophysics::{
    CleavageEvalOptions, ConstructCompartmentIntent, SignalPeptideOverride, SolubleCoreCropDto,
    evaluate_cleavage_and_mature_profile_with_options,
};
use pvault_core::types::{
    CofactorCode, Construct, ConstructPos1, ConstructSpan1, FrameMask, FrameMaskRef, ModelAtom,
    PolypeptideSlice, Residue, StructureSource,
};
use pvault_query::service::ConstructRescueReportDto;
use pvault_query::service::discovery::PrecomputedCluster3d;
use pvault_storage::backend::VaultStorage;
use std::sync::Arc;

const MIN_COMPOSITE_DOMAIN_LEN: usize = 30;
const MIN_COMPOSITE_DOMAIN_IDENTITY_PCT: u8 = 40;
/// Stage A fast-skip per-domain identity floor (`>= 85%`): intact multi-domain templates covering
/// every `>= 30 aa` domain at `>= 50%` coverage AND `>= 85%` 1D identity skip composite 3D with
/// zero overhead.
const STAGE_A_PRIMARY_SKIP_MIN_ID_PCT: usize = 85;
/// Minimum experimental identity percentage below which multi-domain composite 3D runs a bounded
/// `.p3d.p1d` sequence search fallback alongside the cluster-linked `.p3djoin` template
/// (`INV-S1B-COMPOSITE-HOLO-TIER-6`).
const COMPOSITE_P1D_FALLBACK_IDENTITY_FLOOR_PCT: u8 = 85;

/// Unified output of multi-domain chimera composite per-domain `.p3d` evaluation (`Phase 3B`).
pub(crate) struct CompositeDomain3dOutcome {
    pub(crate) structural_model: ChainStructuralModel,
    pub(crate) pross_outcome:
        RescueTrackOutcome<pvault_3d::ProssRescueMutationDto, ProssRescueAbstention>,
    pub(crate) serp_outcome: RescueTrackOutcome<pvault_3d::SerpPatchDto, SerpRescueAbstention>,
    pub(crate) rescue_meta: Option<RescueReportMeta>,
}

/// Phase 3A input for resolving and gating composite multi-domain `.p3d` templates strictly BEFORE
/// `.pdom` backfill and Phase 3B rescue.
pub(crate) struct CompositeDomain3dAdmitInput<'a, 'evo> {
    pub(crate) construct_slice: PolypeptideSlice<'a>,
    pub(crate) segments: &'a [DomainCoverSegment<'a>],
    pub(crate) domain_evo_cache: &'evo [CachedDomainEvoEntry],
    pub(crate) query: &'a ConstructAuditQuery<'a>,
    pub(crate) spine: &'a PrecomputedChainSpine,
}

/// Phase 3B input for evaluating surface, holo-cofactors, and PROSS/SERp rescue on admitted
/// composite domains AFTER Phase 3A `.pdom` backfill has refreshed `topology_class` and
/// `antibody_ig_v`.
pub(crate) struct CompositeDomain3dEvalInput<'a> {
    pub(crate) construct_slice: PolypeptideSlice<'a>,
    pub(crate) query: &'a ConstructAuditQuery<'a>,
    pub(crate) spine: &'a PrecomputedChainSpine,
    pub(crate) active_crop: &'a SolubleCoreCropDto,
    pub(crate) cleavage_opts: CleavageEvalOptions,
    pub(crate) antibody_ig_v: bool,
    pub(crate) topology_class: crate::chain_eval::ChainTopologyClass,
    pub(crate) labeled_domains: &'a [crate::linkers_orthologs::LabeledDomainSpan],
}

pub(crate) struct AdmittedDomainTemplate<'a> {
    pub(crate) topology: DomainTopologySpan,
    pub(crate) residue_map: DomainResidueMap,
    pub(crate) p3d: Arc<PrecomputedCluster3d>,
    pub(crate) afdb_disorder_track: Option<AfdbDisorderTrack>,
    pub(crate) proj: AtomConstructProjection,
    pub(crate) provenance_segments: Vec<ProjectedDomainTemplateDto>,
    pub(crate) cached_evo: Option<&'a CachedDomainEvoEntry>,
}

impl AdmittedDomainTemplate<'_> {
    fn total_mapped_residues(&self) -> usize {
        self.provenance_segments
            .iter()
            .map(|s| usize::from(s.mapped_residues))
            .sum()
    }
}

#[inline]
fn is_poly_unknown_template(p3d: &PrecomputedCluster3d) -> bool {
    let active = p3d.active_3d_residues();
    let n = active.len().min(p3d.atoms0.len());
    if n == 0 {
        return true;
    }
    let x_count = active[..n].iter().filter(|&&r| r == Residue::X).count();
    x_count.saturating_mul(5) > n
}

#[inline]
fn is_same_p3d_template(a: &Arc<PrecomputedCluster3d>, b: &Arc<PrecomputedCluster3d>) -> bool {
    Arc::ptr_eq(a, b)
        || (a.resolved_3d.primary_accession.is_some()
            && a.resolved_3d.primary_accession == b.resolved_3d.primary_accession
            && a.resolved_3d.structure_source == b.resolved_3d.structure_source
            && a.atoms0.len() == b.atoms0.len())
}

fn validate_window_fallback_afdb_disorder(
    track: &AfdbDisorderTrack,
    win_slice: &[Residue],
) -> Option<AfdbDisorderTrack> {
    let afdb = track.p3d.as_ref();
    if is_poly_unknown_template(afdb)
        || afdb
            .resolved_3d
            .structure_source
            .is_some_and(StructureSource::is_experimental)
        || !matches!(
            afdb.quality_track(),
            pvault_3d::PerResidue3dQuality::PredictedPlddt(_)
        )
    {
        return None;
    }
    let proj = AtomConstructProjection::<pvault_core::types::Construct>::build(afdb, win_slice);
    let cov = proj.projected_identity_and_coverage(afdb.active_3d_residues(), win_slice, 0);
    cov.meets_afdb_disorder_gate(win_slice.len())
        .then(|| AfdbDisorderTrack {
            p3d: Arc::clone(&track.p3d),
            projection: proj,
        })
}

#[derive(Copy, Clone)]
struct ChainSpanBounds {
    mature_raw: (usize, usize),
    mature_cropped: Option<(usize, usize)>,
    target_core: (usize, usize),
    crop_span: Option<(usize, usize)>,
}

fn span_to_0based_bounds(span: Option<ConstructSpan1>, seq_len: usize) -> (usize, usize) {
    let Some(sp) = span else {
        return (0, seq_len);
    };
    let s0 = usize::from(sp.start_1based().saturating_sub(1)).min(seq_len);
    let e0 = usize::from(sp.end_1based()).min(seq_len).max(s0);
    if e0 > s0 { (s0, e0) } else { (0, seq_len) }
}

fn resolve_chain_span_bounds(
    construct_slice: PolypeptideSlice<'_>,
    active_crop: &SolubleCoreCropDto,
    intent: ConstructCompartmentIntent,
    cleavage_opts: CleavageEvalOptions,
) -> ChainSpanBounds {
    let seq_len = construct_slice.len();
    let raw_clv =
        evaluate_cleavage_and_mature_profile_with_options(construct_slice, intent, cleavage_opts);
    let mature_raw = span_to_0based_bounds(raw_clv.mature_span, seq_len);
    let target_core = span_to_0based_bounds(raw_clv.target_core_span, seq_len);

    let (crop_span, mature_cropped) = if active_crop.crop_applied
        && let Some(rec) = active_crop.recommended_span
    {
        let c_s0 = usize::from(rec.start_1based().saturating_sub(1)).min(seq_len);
        let c_e0 = usize::from(rec.end_1based()).min(seq_len).max(c_s0);
        if c_e0 > c_s0
            && let Some(sub_poly) = construct_slice.subslice(c_s0..c_e0)
        {
            let sub_opts = cleavage_opts.for_cropped_slice(c_s0, c_e0, seq_len, 0);
            let sub_clv =
                evaluate_cleavage_and_mature_profile_with_options(sub_poly, intent, sub_opts);
            let (rel_s, rel_e) = span_to_0based_bounds(sub_clv.mature_span, c_e0 - c_s0);
            (Some((c_s0, c_e0)), Some((c_s0 + rel_s, c_s0 + rel_e)))
        } else {
            (None, None)
        }
    } else {
        (None, None)
    };

    ChainSpanBounds {
        mature_raw,
        mature_cropped,
        target_core,
        crop_span,
    }
}

#[derive(Copy, Clone)]
struct PrimaryDomainCoverage {
    mapped: usize,
    exact: usize,
    dom_len: usize,
}

impl PrimaryDomainCoverage {
    fn compute(
        primary: &PrecomputedCluster3d,
        proj: &AtomConstructProjection,
        construct_residues: &[Residue],
        residue_map: &DomainResidueMap,
    ) -> Self {
        let template_res = primary.active_3d_residues();
        let mut mapped = 0usize;
        let mut exact = 0usize;
        for seg in residue_map.segments() {
            for rel in 0..seg.len {
                let q0 = seg.construct_start0 + rel;
                if let Some(a_idx) = proj.construct_to_atom_usize(q0)
                    && let Some(&t_res) = template_res.get(a_idx)
                    && let Some(&q_res) = construct_residues.get(q0)
                {
                    mapped += 1;
                    if t_res == q_res {
                        exact += 1;
                    }
                }
            }
        }
        Self {
            mapped,
            exact,
            dom_len: residue_map.domain_len(),
        }
    }

    #[inline]
    fn meets_coverage_and_identity(self, min_id_pct: usize) -> bool {
        self.mapped >= MIN_COMPOSITE_DOMAIN_LEN
            && self.mapped.saturating_mul(2) >= self.dom_len
            && self.exact.saturating_mul(100) >= self.mapped.saturating_mul(min_id_pct)
    }

    #[inline]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "percentages are bounded in 0..=100 fitting losslessly in u8"
    )]
    fn pct_id_1d(self) -> u8 {
        self.exact
            .saturating_mul(100)
            .checked_div(self.mapped)
            .map_or(0, |v| v.min(100) as u8)
    }

    #[inline]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "percentages are bounded in 0..=100 fitting losslessly in u8"
    )]
    fn effective_cov_pct(self) -> u8 {
        self.mapped
            .saturating_mul(100)
            .checked_div(self.dom_len)
            .map_or(0, |v| v.min(100) as u8)
    }
}

/// Stage A fast-skip predicate (`Plan §2`): returns `true` iff `spine.pre_resolved_3d` validly
/// covers EVERY eligible (`>= 30 aa`) domain at `>= 50%` mapped coverage (`>= 30 aa`) AND
/// `>= 85%` per-domain 1D identity.
fn primary_template_covers_all_domains_with_min_id(
    spine: &PrecomputedChainSpine,
    construct_residues: &[Residue],
    segments: &[DomainCoverSegment<'_>],
    min_id_pct: usize,
) -> bool {
    let (Some(primary), Some(proj)) = (
        spine.pre_resolved_3d.as_deref(),
        spine.core.projection.as_ref(),
    ) else {
        return false;
    };
    let mut eligible = 0usize;
    for seg in segments {
        if seg.residue_map.domain_len() < MIN_COMPOSITE_DOMAIN_LEN {
            continue;
        }
        eligible += 1;
        let cov =
            PrimaryDomainCoverage::compute(primary, proj, construct_residues, &seg.residue_map);
        if !cov.meets_coverage_and_identity(min_id_pct) {
            return false;
        }
    }
    eligible > 0
}

/// Stage B non-circular dominance check (`Plan §2`): when `spine.pre_resolved_3d` already covers
/// all eligible domains at `>= 40%` id and `>= 50%` coverage (but failed Stage A's `>= 85%` fast
/// skip on at least one domain), admit composite 3D iff it strictly improves `TemplateRankKey` on
/// at least one domain with ZERO `TemplateRankKey` regression on any other domain.
///
/// Enforces:
/// - **Reflexivity**: when an admitted composite domain template is the same `.p3d` chain as
///   `primary`, it compares as `Ordering::Equal` (tie, zero regression).
/// - **Dimensional homogeneity**: `primary`'s baseline `TemplateRankKey` uses its full-construct
///   `cov_target_pct = primary_total_mapped / primary.atoms0.len()` paired with window-local
///   `(pct_id_1d(W), effective_cov_pct(W))`.
fn composite_dominates_primary_40_to_84(
    spine: &PrecomputedChainSpine,
    construct_residues: &[Residue],
    admitted: &[AdmittedDomainTemplate<'_>],
) -> bool {
    let (Some(primary_arc), Some(primary_proj)) = (
        spine.pre_resolved_3d.as_ref(),
        spine.core.projection.as_ref(),
    ) else {
        return true;
    };
    let primary = primary_arc.as_ref();
    let primary_total_mapped = (0..construct_residues.len())
        .filter(|&q0| primary_proj.construct_to_atom_usize(q0).is_some())
        .count();
    let primary_cov_target_pct = if primary.atoms0.is_empty() {
        0
    } else {
        u8::try_from((primary_total_mapped.saturating_mul(100) / primary.atoms0.len()).min(100))
            .unwrap_or(100)
    };

    let mut strictly_better = false;
    for dom in admitted {
        if is_same_p3d_template(&dom.p3d, primary_arc) {
            continue;
        }
        let win_res = dom.residue_map.extract_residues(construct_residues);
        let cand_key = template_rank_key_for_domain(&dom.p3d, &dom.proj, &win_res);
        let prim_cov = PrimaryDomainCoverage::compute(
            primary,
            primary_proj,
            construct_residues,
            &dom.residue_map,
        );
        let prim_key = pvault_query::service::structure3d::TemplateRankKey::from_precomputed_3d(
            primary,
            prim_cov.pct_id_1d(),
            prim_cov.effective_cov_pct(),
            primary_cov_target_pct,
        );
        match cand_key.cmp(&prim_key) {
            std::cmp::Ordering::Greater => return false,
            std::cmp::Ordering::Less => strictly_better = true,
            std::cmp::Ordering::Equal => {}
        }
    }
    strictly_better
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "identity_pct is bounded to 0..=100 and mapped_residues <= MAX_AUDIT_RESIDUES (16,384 <= u16::MAX)"
)]
fn evaluate_window_template_admission(
    p3d: &PrecomputedCluster3d,
    win_slice: &[Residue],
    residue_map: &DomainResidueMap,
) -> Option<(AtomConstructProjection, Vec<ProjectedDomainTemplateDto>)> {
    let win_len = win_slice.len();
    if win_len < MIN_COMPOSITE_DOMAIN_LEN || residue_map.domain_len() != win_len {
        return None;
    }
    let proj = AtomConstructProjection::build(p3d, win_slice);
    let template_res = p3d.active_3d_residues();
    let mut total_mapped = 0usize;
    let mut total_exact = 0usize;
    for (q_idx, &q_res) in win_slice.iter().enumerate() {
        if let Some(a_idx) = proj.construct_to_atom_usize(q_idx)
            && let Some(&t_res) = template_res.get(a_idx)
        {
            total_mapped += 1;
            if t_res == q_res {
                total_exact += 1;
            }
        }
    }
    if total_mapped < MIN_COMPOSITE_DOMAIN_LEN || total_mapped * 2 < win_len {
        return None;
    }
    let overall_identity_pct = ((total_exact * 100) / total_mapped).min(100) as u8;
    if overall_identity_pct < MIN_COMPOSITE_DOMAIN_IDENTITY_PCT {
        return None;
    }

    let template_accession = p3d
        .resolved_3d
        .primary_accession
        .clone()
        .unwrap_or_else(|| "unknown".to_owned());
    let template_source = p3d.resolved_3d.structure_source;
    let mut provenance_segments = Vec::with_capacity(residue_map.segments().len());

    // Tight 3D-mapped construct bounds per constituent segment (`INV-W4A-9`, `RW-4`): excludes
    // `±4 aa` window flank slack AND keeps discontinuous domain segments strictly non-overlapping.
    for seg in residue_map.segments() {
        let mut seg_mapped = 0usize;
        let mut seg_exact = 0usize;
        let mut first_rel: Option<usize> = None;
        let mut last_rel: usize = 0;
        for rel in 0..seg.len {
            let local_q = seg.local_start0 + rel;
            if let Some(a_idx) = proj.construct_to_atom_usize(local_q)
                && let Some(&t_res) = template_res.get(a_idx)
                && let Some(&q_res) = win_slice.get(local_q)
            {
                seg_mapped += 1;
                if t_res == q_res {
                    seg_exact += 1;
                }
                first_rel.get_or_insert(rel);
                last_rel = rel;
            }
        }
        let Some(f_rel) = first_rel else {
            continue;
        };
        let span_s1 =
            u16::try_from(seg.construct_start0.saturating_add(f_rel).saturating_add(1)).ok()?;
        let span_e1 = u16::try_from(
            seg.construct_start0
                .saturating_add(last_rel)
                .saturating_add(1),
        )
        .ok()?;
        let Some(query_span) = ConstructSpan1::from_raw_1based(span_s1, span_e1) else {
            continue;
        };
        let seg_identity_pct = ((seg_exact * 100) / seg_mapped).min(100) as u8;
        provenance_segments.push(ProjectedDomainTemplateDto {
            query_span,
            template_accession: template_accession.clone(),
            template_source,
            identity_pct: seg_identity_pct,
            mapped_residues: seg_mapped.min(usize::from(u16::MAX)) as u16,
        });
    }
    if provenance_segments.is_empty() {
        return None;
    }
    Some((proj, provenance_segments))
}

fn count_window_non_titratable_cys_in_bounds(
    construct_residues: &[Residue],
    residue_map: &DomainResidueMap,
    bounds: (usize, usize),
    proj: &AtomConstructProjection,
    per_res: &[pvault_3d::ResidueSpatialHotspot],
) -> u16 {
    let mut masked = 0u16;
    for seg in residue_map.segments() {
        let lo = seg.construct_start0.max(bounds.0);
        let hi = seg.construct_end0().min(bounds.1);
        if hi <= lo {
            continue;
        }
        for (full_q, &res) in construct_residues.iter().enumerate().take(hi).skip(lo) {
            if res != Residue::C {
                continue;
            }
            let local_q = seg.local_start0 + (full_q - seg.construct_start0);
            if let Some(a_idx) = proj.construct_to_atom_usize(local_q)
                && let Some(spot) = per_res.get(a_idx)
                && matches!(
                    spot.cys_redox_state,
                    Some(
                        pvault_3d::CysRedoxState::DisulfideBridged
                            | pvault_3d::CysRedoxState::MetalCoordinated
                    )
                )
            {
                masked = masked.saturating_add(1);
            }
        }
    }
    masked
}

struct WindowRawTailCysCtx<'a> {
    construct_residues: &'a [Residue],
    residue_map: &'a DomainResidueMap,
    bounds: ChainSpanBounds,
    sp_tm_mask: &'a [bool],
    quaternary_interface_mask: &'a [bool],
    proj: &'a AtomConstructProjection,
    per_res: &'a [pvault_3d::ResidueSpatialHotspot],
    disulfide_untrusted_mask: Option<&'a [bool]>,
}

fn collect_window_raw_tail_free_cysteines(
    ctx: &WindowRawTailCysCtx<'_>,
    out_exposed: &mut Vec<pvault_3d::ExposedFreeCysDto>,
    out_buried: &mut u16,
) {
    let Some((crop_s0, crop_e0)) = ctx.bounds.crop_span else {
        return;
    };
    for seg in ctx.residue_map.segments() {
        let lo = seg.construct_start0.max(ctx.bounds.target_core.0);
        let hi = seg.construct_end0().min(ctx.bounds.target_core.1);
        if hi <= lo {
            continue;
        }
        for (full_q, &res) in ctx.construct_residues.iter().enumerate().take(hi).skip(lo) {
            if (crop_s0..crop_e0).contains(&full_q)
                || res != Residue::C
                || ctx.sp_tm_mask.get(full_q).copied().unwrap_or(false)
            {
                continue;
            }
            let local_q = seg.local_start0 + (full_q - seg.construct_start0);
            let Some(a_idx) = ctx.proj.construct_to_atom_usize(local_q) else {
                continue;
            };
            if ctx
                .disulfide_untrusted_mask
                .is_some_and(|m| m.get(a_idx).copied().unwrap_or(false))
            {
                continue;
            }
            let Some(spot) = ctx.per_res.get(a_idx) else {
                continue;
            };
            if matches!(
                spot.cys_redox_state,
                Some(
                    pvault_3d::CysRedoxState::DisulfideBridged
                        | pvault_3d::CysRedoxState::MetalCoordinated
                )
            ) {
                continue;
            }
            let in_iface = ctx
                .quaternary_interface_mask
                .get(full_q)
                .copied()
                .unwrap_or(false);
            if !in_iface
                && spot.hse_up <= pvault_3d::SURFACE_LIABILITY_HSE_UP_MAX
                && let Some(residue_1based) = ConstructPos1::try_from_usize(full_q + 1)
            {
                out_exposed.push(pvault_3d::ExposedFreeCysDto {
                    residue_1based,
                    hse_up: spot.hse_up,
                    coord_8a: spot.coord_8a,
                });
            } else {
                *out_buried = out_buried.saturating_add(1);
            }
        }
    }
}

#[derive(Default)]
pub(crate) struct CompositeSurfaceAccumulator {
    max_sap_8a: f32,
    folded_surface_residues_count: u16,
    disulfide_pairs: Vec<pvault_3d::DisulfideCysPairDto>,
    disulfide_pairs_total_count: u16,
    interchain_disulfide_cysteines_count: u16,
    exposed_free_cysteines: Vec<pvault_3d::ExposedFreeCysDto>,
    exposed_free_cysteines_total_count: u16,
    buried_free_cysteines_count: u16,
    metal_coordinated_cysteines_count: u16,
    metal_coordinated_residues: Vec<ConstructPos1>,
    protected_interface_residues_count: u16,
    projected_domains: Vec<ProjectedDomainTemplateDto>,
}

impl CompositeSurfaceAccumulator {
    pub(crate) fn push_window_surface(
        &mut self,
        win_surf: ChainSurfaceAuditDto,
        residue_map: &DomainResidueMap,
        provenance_segments: &[ProjectedDomainTemplateDto],
    ) {
        self.max_sap_8a = self.max_sap_8a.max(win_surf.max_sap_8a);
        self.folded_surface_residues_count = self
            .folded_surface_residues_count
            .saturating_add(win_surf.folded_surface_residues_count);
        self.disulfide_pairs_total_count = self
            .disulfide_pairs_total_count
            .saturating_add(win_surf.disulfide_pairs_total_count);
        self.interchain_disulfide_cysteines_count = self
            .interchain_disulfide_cysteines_count
            .saturating_add(win_surf.interchain_disulfide_cysteines_count);
        self.exposed_free_cysteines_total_count = self
            .exposed_free_cysteines_total_count
            .saturating_add(win_surf.exposed_free_cysteines_total_count);
        self.buried_free_cysteines_count = self
            .buried_free_cysteines_count
            .saturating_add(win_surf.buried_free_cysteines_count);
        self.metal_coordinated_cysteines_count = self
            .metal_coordinated_cysteines_count
            .saturating_add(win_surf.metal_coordinated_cysteines_count);
        self.protected_interface_residues_count = self
            .protected_interface_residues_count
            .saturating_add(win_surf.protected_interface_residues_count);

        for d in win_surf.disulfide_pairs {
            if let (Some(ri), Some(rj)) = (
                residue_map.local1_to_construct1(d.res_i_1based),
                residue_map.local1_to_construct1(d.res_j_1based),
            ) {
                self.disulfide_pairs.push(pvault_3d::DisulfideCysPairDto {
                    res_i_1based: ri.min(rj),
                    res_j_1based: ri.max(rj),
                    cb_distance_a: d.cb_distance_a,
                    ca_distance_a: d.ca_distance_a,
                });
            }
        }
        for c in win_surf.exposed_free_cysteines {
            if let Some(pos) = residue_map.local1_to_construct1(c.residue_1based) {
                self.exposed_free_cysteines
                    .push(pvault_3d::ExposedFreeCysDto {
                        residue_1based: pos,
                        hse_up: c.hse_up,
                        coord_8a: c.coord_8a,
                    });
            }
        }
        for p in win_surf.metal_coordinated_residues {
            if let Some(pos) = residue_map.local1_to_construct1(p) {
                self.metal_coordinated_residues.push(pos);
            }
        }
        self.projected_domains
            .extend_from_slice(provenance_segments);
    }

    pub(crate) fn finalize(mut self) -> ChainSurfaceAuditDto {
        self.disulfide_pairs
            .sort_unstable_by_key(|p| (p.res_i_1based, p.res_j_1based));
        self.disulfide_pairs
            .truncate(pvault_3d::MAX_REPORTED_CYS_AUDIT_ENTRIES);
        self.exposed_free_cysteines
            .sort_unstable_by_key(|c| c.residue_1based);
        self.exposed_free_cysteines
            .truncate(pvault_3d::MAX_REPORTED_CYS_AUDIT_ENTRIES);
        self.metal_coordinated_residues.sort_unstable();
        self.metal_coordinated_residues.dedup();
        self.projected_domains
            .sort_unstable_by_key(|d| d.query_span.start_1based());
        let primary_domain = self.projected_domains.iter().max_by_key(|d| {
            (
                d.mapped_residues,
                d.identity_pct,
                std::cmp::Reverse(d.query_span.start_1based()),
            )
        });
        let template_accession = primary_domain.and_then(|d| {
            (d.template_accession != "unknown").then(|| d.template_accession.clone())
        });
        let template_source = primary_domain.and_then(|d| d.template_source);
        ChainSurfaceAuditDto {
            max_sap_8a: self.max_sap_8a,
            folded_surface_residues_count: self.folded_surface_residues_count,
            disulfide_pairs: self.disulfide_pairs,
            disulfide_pairs_total_count: self.disulfide_pairs_total_count,
            interchain_disulfide_cysteines_count: self.interchain_disulfide_cysteines_count,
            exposed_free_cysteines: self.exposed_free_cysteines,
            exposed_free_cysteines_total_count: self.exposed_free_cysteines_total_count,
            buried_free_cysteines_count: self.buried_free_cysteines_count,
            metal_coordinated_cysteines_count: self.metal_coordinated_cysteines_count,
            metal_coordinated_residues: self.metal_coordinated_residues,
            protected_interface_residues_count: self.protected_interface_residues_count,
            template_accession,
            template_source,
            template_coverage_pct: None,
            projected_domains: self.projected_domains,
        }
    }
}

struct CompositeRescueMergeInput<'a> {
    construct_residues: &'a [Residue],
    evaluated_domains: &'a [(ProjectedDomain3d, Option<&'a CachedDomainEvoEntry>)],
    quaternary_interface_mask: FrameMaskRef<'a, Construct>,
    merged_cofactor_pocket_mask: FrameMaskRef<'a, Construct>,
    full_topo_mask: FrameMaskRef<'a, Construct>,
    merged_metal_positions: &'a [ConstructPos1],
    raw_non_titratable_cys_masked: u16,
    intent: ConstructCompartmentIntent,
    antibody_ig_v: bool,
    topology_class: crate::chain_eval::ChainTopologyClass,
    max_mutations: usize,
    max_patches: usize,
    mpnn_models: Option<&'a pvault_query::service::MpnnModelSet>,
}

#[derive(Copy, Clone)]
struct CompositeSerpDepthSummary {
    any_globular_domain: bool,
    any_globular_deep_clade: bool,
    any_real_clade: bool,
    max_shallow_neff: f32,
    max_shallow_rows: u16,
}

fn merge_composite_serp_patches(
    mut all_scored_serp: Vec<(f32, pvault_3d::SerpPatchDto)>,
    depth: CompositeSerpDepthSummary,
    inp: &CompositeRescueMergeInput<'_>,
) -> (Vec<pvault_3d::SerpPatchDto>, Option<SerpRescueAbstention>) {
    if inp.intent == ConstructCompartmentIntent::Membrane {
        return (Vec::new(), Some(SerpRescueAbstention::MembraneIntent));
    }
    if !depth.any_globular_domain {
        return (Vec::new(), Some(SerpRescueAbstention::NonGlobularFold));
    }
    if !depth.any_globular_deep_clade {
        let abstention = if depth.any_real_clade {
            SerpRescueAbstention::ShallowClade {
                clade_neff: depth.max_shallow_neff.max(1.0),
                sampled_rows: depth.max_shallow_rows,
            }
        } else {
            SerpRescueAbstention::OrphanNoCluster
        };
        return (Vec::new(), Some(abstention));
    }
    all_scored_serp.sort_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then_with(|| a.1.span.start_1based().cmp(&b.1.span.start_1based()))
    });
    let mut non_overlapping: Vec<pvault_3d::SerpPatchDto> =
        Vec::with_capacity(all_scored_serp.len());
    for (_, patch) in all_scored_serp {
        if non_overlapping.iter().all(|c| !c.span.overlaps(patch.span)) {
            non_overlapping.push(patch);
        }
    }
    let (mut chosen, all_blocked) = filter_serp_patches_colloidal_safe(
        inp.construct_residues,
        inp.raw_non_titratable_cys_masked,
        &non_overlapping,
        inp.max_patches,
    );
    if all_blocked {
        return (
            Vec::new(),
            Some(SerpRescueAbstention::ColloidalChargeBlocked),
        );
    }
    chosen.sort_by_key(|p| p.span.start_1based());
    (chosen, None)
}

fn check_composite_pross_abstention(
    any_pross_qualified: bool,
    max_shallow_neff: f32,
    max_shallow_rows: u16,
    serp_abstention: Option<SerpRescueAbstention>,
    inp: &CompositeRescueMergeInput<'_>,
) -> Option<(ProssRescueAbstention, String)> {
    if inp.topology_class.is_outer_membrane_beta_barrel() {
        return Some((
            ProssRescueAbstention::OuterMembraneBetaBarrel,
            "Outer-membrane β-barrel detected (Goldenzweig et al., 2016): lipid-facing transmembrane β-strands require hydrophobic membrane-contact surfaces unsuitable for soluble cytosolic PROSS surface solubilization."
                .to_owned(),
        ));
    }
    if inp.intent == ConstructCompartmentIntent::Membrane {
        return Some((
            ProssRescueAbstention::MembraneIntent,
            "Membrane compartment intent active: 3D PROSS soluble-surface solubilization and SERp crystallization patch screening skipped to preserve lipid-facing transmembrane helices."
                .to_owned(),
        ));
    }
    if serp_abstention == Some(SerpRescueAbstention::NonGlobularFold) {
        return Some((
            ProssRescueAbstention::NonGlobularFold,
            "Non-globular / extended fold authority detected across projected domains: 3D PROSS surface solubilization and SERp crystallization patch screening skipped."
                .to_owned(),
        ));
    }
    if inp.antibody_ig_v {
        return Some((
            ProssRescueAbstention::AntibodyIgV,
            "Immunoglobulin variable domain detected (Goldenzweig et al., 2016): somatic hypermutation inflates CDR entropy, so unconstrained MSA-entropy PROSS mutagenesis is skipped to protect antigen-binding loops."
                .to_owned(),
        ));
    }
    if !any_pross_qualified {
        return Some((
            ProssRescueAbstention::ShallowClade {
                clade_neff: max_shallow_neff.max(1.0),
                sampled_rows: max_shallow_rows,
            },
            format!(
                "Clade evolutionary depth across projected domains is too shallow for PROSS PSSM rescue (max Neff = {:.1} < {MIN_PROSS_MSA_NEFF:.1}); PROSS mutations skipped.",
                max_shallow_neff.max(1.0)
            ),
        ));
    }
    None
}

#[derive(Copy, Clone)]
struct TaggedProssCandidate {
    dto: pvault_3d::ProssRescueMutationDto,
    source: pvault_3d::ProssRescueSource,
}

fn resolve_composite_pross_source(
    filtered: &[pvault_3d::ProssRescueMutationDto],
    tagged: &[TaggedProssCandidate],
) -> Option<pvault_3d::ProssRescueSource> {
    if filtered.is_empty() {
        return None;
    }
    let mut has_mode_a_msa = false;
    let mut has_mode_a_mpnn = false;
    let mut has_mode_b = false;
    for m in filtered {
        if let Some(t) = tagged
            .iter()
            .find(|t| t.dto.position_1based == m.position_1based)
        {
            match t.source {
                pvault_3d::ProssRescueSource::MsaOnly => has_mode_a_msa = true,
                pvault_3d::ProssRescueSource::MsaPlusSolubleMpnn => has_mode_a_mpnn = true,
                pvault_3d::ProssRescueSource::SolubleMpnn3dOnly => has_mode_b = true,
                pvault_3d::ProssRescueSource::MixedMsaAndSolubleMpnn3d => {
                    has_mode_a_mpnn = true;
                    has_mode_b = true;
                }
            }
        }
    }
    match (has_mode_a_msa || has_mode_a_mpnn, has_mode_b) {
        (true, true) => Some(pvault_3d::ProssRescueSource::MixedMsaAndSolubleMpnn3d),
        (false, true) => Some(pvault_3d::ProssRescueSource::SolubleMpnn3dOnly),
        (true, false) if has_mode_a_mpnn => Some(pvault_3d::ProssRescueSource::MsaPlusSolubleMpnn),
        (true, false) => Some(pvault_3d::ProssRescueSource::MsaOnly),
        (false, false) => None,
    }
}

fn merge_composite_pross_mutations(
    mut all_ranked_pross: Vec<TaggedProssCandidate>,
    any_pross_qualified: bool,
    max_shallow_neff: f32,
    max_shallow_rows: u16,
    serp_abstention: Option<SerpRescueAbstention>,
    inp: &CompositeRescueMergeInput<'_>,
) -> (
    Vec<pvault_3d::ProssRescueMutationDto>,
    Option<pvault_3d::ProssRescueSource>,
    Option<ProssRescueAbstention>,
    Option<String>,
) {
    if let Some((abs, note)) = check_composite_pross_abstention(
        any_pross_qualified,
        max_shallow_neff,
        max_shallow_rows,
        serp_abstention,
        inp,
    ) {
        return (Vec::new(), None, Some(abs), Some(note));
    }
    all_ranked_pross.sort_by(|a, b| {
        a.dto
            .predicted_delta_sap_8a
            .total_cmp(&b.dto.predicted_delta_sap_8a)
            .then_with(|| {
                b.dto
                    .combined_favorability_bits()
                    .total_cmp(&a.dto.combined_favorability_bits())
            })
            .then_with(|| a.dto.position_1based.cmp(&b.dto.position_1based))
    });
    let mut deduped_tagged: Vec<TaggedProssCandidate> = Vec::with_capacity(all_ranked_pross.len());
    for cand in all_ranked_pross {
        if !deduped_tagged
            .iter()
            .any(|d| d.dto.position_1based == cand.dto.position_1based)
        {
            deduped_tagged.push(cand);
        }
    }
    let deduped: Vec<pvault_3d::ProssRescueMutationDto> =
        deduped_tagged.iter().map(|t| t.dto).collect();
    if deduped.is_empty() {
        return (
            Vec::new(),
            None,
            None,
            Some(
                "3D PROSS surface solubilization completed across projected domains with 0 qualifying hydrophobic surface mutations."
                    .to_owned(),
            ),
        );
    }
    let filtered = filter_pross_proposals_colloidal_safe(
        inp.construct_residues,
        inp.raw_non_titratable_cys_masked,
        &deduped,
        inp.max_mutations,
    );
    if filtered.is_empty() {
        (
            Vec::new(),
            None,
            Some(ProssRescueAbstention::ColloidalChargeBlocked),
            Some(format!(
                "All {} ranked composite PROSS candidate mutation(s) moved the construct deeper into the Bjellqvist pH 7.40 isoelectric precipitation zone; PROSS rescue skipped to preserve colloidal stability.",
                deduped.len()
            )),
        )
    } else {
        let source = resolve_composite_pross_source(&filtered, &deduped_tagged);
        let note = (serp_abstention == Some(SerpRescueAbstention::ColloidalChargeBlocked))
            .then(|| {
                "All candidate composite 3D SERp crystallization patches moved the construct into the Bjellqvist pH 7.40 isoelectric precipitation zone; SERp skipped to preserve colloidal stability."
                    .to_owned()
            });
        (filtered, source, None, note)
    }
}

struct CompositeDomainRescueAccumulator {
    all_scored_serp: Vec<(f32, pvault_3d::SerpPatchDto)>,
    all_ranked_pross: Vec<TaggedProssCandidate>,
    serp_depth: CompositeSerpDepthSummary,
    any_pross_qualified: bool,
    max_shallow_pross_neff: f32,
    max_shallow_pross_rows: u16,
}

impl Default for CompositeDomainRescueAccumulator {
    fn default() -> Self {
        Self {
            all_scored_serp: Vec::new(),
            all_ranked_pross: Vec::new(),
            serp_depth: CompositeSerpDepthSummary {
                any_globular_domain: false,
                any_globular_deep_clade: false,
                any_real_clade: false,
                max_shallow_neff: 0.0,
                max_shallow_rows: 0,
            },
            any_pross_qualified: false,
            max_shallow_pross_neff: 0.0,
            max_shallow_pross_rows: 0,
        }
    }
}

fn update_max_shallow_depth(max_neff: &mut f32, max_rows: &mut u16, neff: f32, sampled_rows: u16) {
    let is_deeper = match neff.total_cmp(max_neff) {
        std::cmp::Ordering::Greater => true,
        std::cmp::Ordering::Equal => sampled_rows > *max_rows,
        std::cmp::Ordering::Less => false,
    };
    if is_deeper {
        *max_neff = neff;
        *max_rows = sampled_rows;
    }
}

struct DomainProssDepth {
    has_real_clade: bool,
    deep_pross: bool,
    clade_neff: f32,
    sampled_rows: u16,
}

fn accumulate_single_domain_pross_candidates(
    dom: &ProjectedDomain3d,
    inp: &CompositeRescueMergeInput<'_>,
    mut effective_priors: Vec<pvault_3d::ResidueEvolutionaryPrior>,
    depth: &DomainProssDepth,
    acc: &mut CompositeDomainRescueAccumulator,
) {
    let p3d = dom.template.as_ref();
    let atoms0 = &p3d.atoms0;
    if !depth.has_real_clade {
        for p in &mut effective_priors {
            p.has_msa_coverage = false;
        }
    }
    let backbone_filter = pvault_3d::ProssBackboneFilter::BackboneAtoms {
        atoms: atoms0,
        gap_runs: &p3d.resolved_3d.ensemble.state0.gap_runs,
    };
    let quality_track = p3d.quality_track();
    let mpnn_out = if atoms0.len() <= pvault_3d::mpnn::MAX_MPNN_RESIDUES
        && let Some(models) = inp.mpnn_models
        && models.rescue_weights().is_some()
        && let Some(overlaid_q) =
            crate::chain_eval::mpnn::overlay_priors_onto_p3d_template(p3d, &effective_priors)
    {
        let mut local_cache = crate::chain_eval::mpnn::ChainMpnnCache::default();
        local_cache
            .eval_rescue_mpnn(Some(models), p3d, &overlaid_q)
            .map(|(out, _)| out)
    } else {
        None
    };

    if depth.deep_pross {
        acc.any_pross_qualified = true;
        let (guidance, source) = match mpnn_out.as_deref() {
            Some(out) => (
                Some(pvault_3d::ProssMpnnGuidance::MsaPlusMpnn {
                    ddg_log_odds: &out.ddg_log_odds,
                }),
                pvault_3d::ProssRescueSource::MsaPlusSolubleMpnn,
            ),
            None => (None, pvault_3d::ProssRescueSource::MsaOnly),
        };
        acc.all_ranked_pross.extend(
            pvault_3d::propose_pross_surface_rescue_ranked_with_options(
                &dom.per_res_hse,
                &effective_priors,
                pvault_3d::ProssRescueOptions {
                    backbone_filter,
                    quality_track,
                    mpnn_guidance: guidance,
                },
            )
            .into_iter()
            .map(|dto| TaggedProssCandidate { dto, source }),
        );
    } else if let Some(out) = mpnn_out.as_deref() {
        acc.any_pross_qualified = true;
        let eff_neff = if depth.has_real_clade {
            depth.clade_neff
        } else {
            1.0
        };
        acc.all_ranked_pross.extend(
            pvault_3d::propose_pross_surface_rescue_ranked_with_options(
                &dom.per_res_hse,
                &effective_priors,
                pvault_3d::ProssRescueOptions {
                    backbone_filter,
                    quality_track,
                    mpnn_guidance: Some(pvault_3d::ProssMpnnGuidance::Mpnn3dOnly {
                        ddg_log_odds: &out.ddg_log_odds,
                        clade_neff: eff_neff,
                    }),
                },
            )
            .into_iter()
            .map(|dto| TaggedProssCandidate {
                dto,
                source: pvault_3d::ProssRescueSource::SolubleMpnn3dOnly,
            }),
        );
    } else if depth.has_real_clade {
        update_max_shallow_depth(
            &mut acc.max_shallow_pross_neff,
            &mut acc.max_shallow_pross_rows,
            depth.clade_neff,
            depth.sampled_rows,
        );
    }
}

fn accumulate_single_domain_rescue_tracks(
    dom: &ProjectedDomain3d,
    cached_evo: Option<&CachedDomainEvoEntry>,
    inp: &CompositeRescueMergeInput<'_>,
    acc: &mut CompositeDomainRescueAccumulator,
) {
    let win_residues = dom.residue_map.extract_residues(inp.construct_residues);
    let win_slice: &[Residue] = &win_residues;
    let p3d = dom.template.as_ref();
    let active_3d = p3d.active_3d_residues();
    let atoms0 = &p3d.atoms0;

    let fallback_evo;
    let (clade_profile, hoisted, has_real_clade) = if let Some(evo) = cached_evo {
        acc.serp_depth.any_real_clade = true;
        (&evo.clade_profile, &evo.hoisted, true)
    } else {
        fallback_evo = build_single_sequence_clade_and_hoisted(win_slice);
        (&fallback_evo.0, &fallback_evo.1, false)
    };
    let deep_clade = has_real_clade
        && DeepCladeEvidence::try_new(clade_profile.neff, usize::from(hoisted.sampled_rows))
            .is_some();
    let deep_pross = has_real_clade
        && crate::chain_eval::ProssDeepCladeEvidence::try_new(
            clade_profile.neff,
            usize::from(hoisted.sampled_rows),
        )
        .is_some();

    let mut priors = build_atom_evolutionary_priors_with_input(&AtomEvolutionaryPriorInput {
        active_3d_residues: &active_3d[..atoms0.len().min(active_3d.len())],
        construct_residues: win_slice,
        residue_map: Some(&dom.residue_map),
        clade_profile,
        hoisted,
        resolved_3d: &p3d.resolved_3d,
        projection: Some(&dom.projection),
        quaternary_interface_mask: Some(inp.quaternary_interface_mask),
        cofactor_pocket_mask: Some(inp.merged_cofactor_pocket_mask),
        construct_topology_exclude_mask: Some(inp.full_topo_mask),
        atom_topology_exclude_mask: Some(dom.atom_topo_mask.as_ref()),
        metal_coordinated_construct_positions: Some(inp.merged_metal_positions),
    });
    if has_real_clade {
        pvault_3d::mark_conserved_surface_patch_protected_priors(
            atoms0,
            &dom.per_res_hse,
            &mut priors,
            clade_profile.neff,
            hoisted.sampled_rows,
        );
    }

    if dom.fold_authority != GlobularFoldAuthority::NonGlobularExtended {
        acc.serp_depth.any_globular_domain = true;
        if deep_clade {
            acc.serp_depth.any_globular_deep_clade = true;
            if inp.intent != ConstructCompartmentIntent::Membrane {
                acc.all_scored_serp
                    .extend(pvault_3d::detect_serp_crystallization_patches_scored(
                        atoms0,
                        &dom.per_res_hse,
                        &priors,
                        p3d.quality_track(),
                        &p3d.resolved_3d.ensemble.state0.gap_runs,
                    ));
            }
        }
    }
    if !deep_clade && has_real_clade {
        update_max_shallow_depth(
            &mut acc.serp_depth.max_shallow_neff,
            &mut acc.serp_depth.max_shallow_rows,
            clade_profile.neff,
            hoisted.sampled_rows,
        );
    }

    if !inp.topology_class.is_outer_membrane_beta_barrel()
        && !inp.antibody_ig_v
        && GlobularRescueEligibility::evaluate(inp.intent, Some(dom.fold_authority))
            == GlobularRescueEligibility::Eligible
    {
        accumulate_single_domain_pross_candidates(
            dom,
            inp,
            priors,
            &DomainProssDepth {
                has_real_clade,
                deep_pross,
                clade_neff: clade_profile.neff,
                sampled_rows: hoisted.sampled_rows,
            },
            acc,
        );
    }
}

fn evaluate_composite_multidomain_rescue(
    inp: &CompositeRescueMergeInput<'_>,
) -> (
    ConstructRescueReportDto,
    Option<ProssRescueAbstention>,
    Option<SerpRescueAbstention>,
) {
    let mut acc = CompositeDomainRescueAccumulator::default();
    for (dom, cached_evo) in inp.evaluated_domains {
        accumulate_single_domain_rescue_tracks(dom, *cached_evo, inp, &mut acc);
    }

    let (serp_patches, serp_abstention) =
        merge_composite_serp_patches(acc.all_scored_serp, acc.serp_depth, inp);
    let (pross_rescue_mutations, pross_rescue_source, pross_abstention, rescue_note) =
        merge_composite_pross_mutations(
            acc.all_ranked_pross,
            acc.any_pross_qualified,
            acc.max_shallow_pross_neff,
            acc.max_shallow_pross_rows,
            serp_abstention,
            inp,
        );

    (
        ConstructRescueReportDto {
            pross_rescue_mutations,
            pross_rescue_source,
            serp_patches,
            rescue_note,
        },
        pross_abstention,
        serp_abstention,
    )
}

struct CompositeWindowEvalShared<'a> {
    construct_residues: &'a [Residue],
    spine: &'a PrecomputedChainSpine,
    full_topo_mask: &'a [bool],
    full_dipole_mask: &'a [bool],
    full_sp_tm_mask: &'a [bool],
    labeled_domains: &'a [crate::linkers_orthologs::LabeledDomainSpan],
    bounds: ChainSpanBounds,
    intent: ConstructCompartmentIntent,
    parent_has_signal_peptide: bool,
    parent_redox_ctx: crate::chain_eval::holo_propagate::SecretoryRedoxContext,
    collect_raw_tail: bool,
}

#[derive(Default)]
pub(crate) struct CompositeWindowAccumulators {
    pub(crate) verified_3d_cofactors: Vec<CofactorCode>,
    pub(crate) verified_3d_cofactor_spans:
        Vec<crate::chain_eval::holo_propagate::VerifiedHoloCofactor>,
    pub(crate) vetted_cofactor_contacts:
        crate::chain_eval::holo_propagate::VettedCofactorContactsBuf,
    pub(crate) cofactor_pocket_mask: Vec<bool>,
    pub(crate) surf_acc: CompositeSurfaceAccumulator,
    pub(crate) domain_completeness: DomainCompleteness,
    pub(crate) raw_non_titratable_cys_masked: u16,
    pub(crate) cropped_non_titratable_cys_masked: u16,
    pub(crate) raw_tail_exposed_free_cysteines: Vec<pvault_3d::ExposedFreeCysDto>,
    pub(crate) raw_tail_buried_free_cysteines_count: u16,
    pub(crate) disulfide_bonded_cys_1based: Vec<ConstructPos1>,
    pub(crate) redox_occupied_cys_1based: Vec<ConstructPos1>,
    pub(crate) putative_lowres_conserved_disulfides:
        Vec<crate::surface_and_rescue::PutativeConservedDisulfidePair>,
}

fn merge_domain_completeness(
    cur: DomainCompleteness,
    incoming: DomainCompleteness,
) -> DomainCompleteness {
    match (cur, incoming) {
        (
            DomainCompleteness::TruncatedFold {
                broken_native_contacts: cb,
                aligned_domain_cov_pct: cc,
                ..
            },
            DomainCompleteness::TruncatedFold {
                broken_native_contacts: ib,
                aligned_domain_cov_pct: ic,
                ..
            },
        ) => {
            if ib > cb || (ib == cb && ic < cc) {
                incoming
            } else {
                cur
            }
        }
        (trunc @ DomainCompleteness::TruncatedFold { .. }, _)
        | (_, trunc @ DomainCompleteness::TruncatedFold { .. }) => trunc,
        (DomainCompleteness::Complete, _) | (_, DomainCompleteness::Complete) => {
            DomainCompleteness::Complete
        }
        (DomainCompleteness::NotApplicable, DomainCompleteness::NotApplicable) => {
            DomainCompleteness::NotApplicable
        }
    }
}

fn accumulate_window_cys_and_tail(
    dom: &AdmittedDomainTemplate<'_>,
    shared: &CompositeWindowEvalShared<'_>,
    per_res: &[pvault_3d::ResidueSpatialHotspot],
    disulfide_untrusted_mask: Option<&[bool]>,
    acc: &mut CompositeWindowAccumulators,
) {
    acc.raw_non_titratable_cys_masked = acc.raw_non_titratable_cys_masked.saturating_add(
        count_window_non_titratable_cys_in_bounds(
            shared.construct_residues,
            &dom.residue_map,
            shared.bounds.mature_raw,
            &dom.proj,
            per_res,
        ),
    );
    if let Some(c_bounds) = shared.bounds.mature_cropped {
        acc.cropped_non_titratable_cys_masked = acc
            .cropped_non_titratable_cys_masked
            .saturating_add(count_window_non_titratable_cys_in_bounds(
                shared.construct_residues,
                &dom.residue_map,
                c_bounds,
                &dom.proj,
                per_res,
            ));
    }
    if shared.collect_raw_tail {
        collect_window_raw_tail_free_cysteines(
            &WindowRawTailCysCtx {
                construct_residues: shared.construct_residues,
                residue_map: &dom.residue_map,
                bounds: shared.bounds,
                sp_tm_mask: shared.full_sp_tm_mask,
                quaternary_interface_mask: shared.spine.quaternary_interface_mask.as_bool_slice(),
                proj: &dom.proj,
                per_res,
                disulfide_untrusted_mask,
            },
            &mut acc.raw_tail_exposed_free_cysteines,
            &mut acc.raw_tail_buried_free_cysteines_count,
        );
    }
}

fn evaluate_window_domain_completeness(
    p3d: &PrecomputedCluster3d,
    afdb_disorder: Option<&PrecomputedCluster3d>,
    proj: &AtomConstructProjection,
    win_slice: &[Residue],
) -> DomainCompleteness {
    let mut win_comp =
        crate::domak_3d::evaluate_construct_domain_completeness_domak_3d(p3d, proj, win_slice);
    if !matches!(win_comp, DomainCompleteness::TruncatedFold { .. })
        && let Some(afdb) = afdb_disorder
    {
        let afdb_proj = AtomConstructProjection::build(afdb, win_slice);
        let afdb_comp = crate::domak_3d::evaluate_construct_domain_completeness_domak_3d(
            afdb, &afdb_proj, win_slice,
        );
        win_comp = merge_domain_completeness(win_comp, afdb_comp);
    }
    win_comp
}

pub(crate) type AdmittedWindowMatch = (
    Arc<PrecomputedCluster3d>,
    Option<AfdbDisorderTrack>,
    AtomConstructProjection,
    Vec<ProjectedDomainTemplateDto>,
);

#[inline]
fn needs_composite_p1d_fallback(admitted: Option<&AdmittedWindowMatch>) -> bool {
    match admitted {
        None => true,
        Some((_, _, _, segs)) => {
            let Some(first) = segs.first() else {
                return true;
            };
            let is_exp = first
                .template_source
                .is_some_and(StructureSource::is_experimental);
            let total_mapped: usize = segs.iter().map(|s| usize::from(s.mapped_residues)).sum();
            let weighted_sum: usize = segs
                .iter()
                .map(|s| usize::from(s.identity_pct) * usize::from(s.mapped_residues))
                .sum();
            let weighted_id = weighted_sum.checked_div(total_mapped).unwrap_or(0);
            !is_exp || weighted_id < usize::from(COMPOSITE_P1D_FALLBACK_IDENTITY_FLOOR_PCT)
        }
    }
}

fn template_rank_key_for_domain(
    p3d: &PrecomputedCluster3d,
    proj: &AtomConstructProjection,
    win_slice: &[Residue],
) -> pvault_query::service::structure3d::TemplateRankKey {
    let cov = proj.projected_identity_and_coverage(p3d.active_3d_residues(), win_slice, 0);
    let is_exp = p3d
        .resolved_3d
        .structure_source
        .is_some_and(StructureSource::is_experimental);
    let cov_target_pct = if p3d.atoms0.is_empty() {
        0
    } else {
        u8::try_from((cov.aligned_pairs.saturating_mul(100) / p3d.atoms0.len()).min(100))
            .unwrap_or(100)
    };
    pvault_query::service::structure3d::TemplateRankKey::from_precomputed_3d(
        p3d,
        cov.pct_id_1d,
        cov.effective_cov_pct(is_exp),
        cov_target_pct,
    )
}

fn window_match_rank_key(
    matched: &AdmittedWindowMatch,
    win_slice: &[Residue],
) -> pvault_query::service::structure3d::TemplateRankKey {
    template_rank_key_for_domain(&matched.0, &matched.2, win_slice)
}

/// Promotes a validated AFDB disorder track from a superseded cluster-linked candidate when the
/// winning `.p3d.p1d` experimental PDB candidate lacks its own parallel AFDB track
/// (`INV-3D-DUAL-TRACK-DISORDER-2`), reusing `cluster.2` (`AtomConstructProjection`) with zero
/// duplicate Gotoh alignments.
fn promote_cluster_afdb_disorder_track(
    cluster: AdmittedWindowMatch,
    win_slice: &[Residue],
) -> Option<AfdbDisorderTrack> {
    if let Some(afdb) = cluster.1 {
        return Some(afdb);
    }
    let p3d = cluster.0.as_ref();
    if crate::chain_eval::frames::is_unmodeled_or_low_complexity_p3d_template(p3d)
        || p3d
            .resolved_3d
            .structure_source
            .is_some_and(StructureSource::is_experimental)
        || !matches!(
            p3d.quality_track(),
            pvault_3d::PerResidue3dQuality::PredictedPlddt(_)
        )
    {
        return None;
    }
    let cov = cluster
        .2
        .projected_identity_and_coverage(p3d.active_3d_residues(), win_slice, 0);
    cov.meets_afdb_disorder_gate(win_slice.len())
        .then_some(AfdbDisorderTrack {
            p3d: cluster.0,
            projection: cluster.2,
        })
}

fn select_better_window_match(
    cluster: Option<AdmittedWindowMatch>,
    p1d: Option<AdmittedWindowMatch>,
    win_slice: &[Residue],
) -> Option<AdmittedWindowMatch> {
    match (cluster, p1d) {
        (None, rhs) => rhs,
        (lhs, None) => lhs,
        (Some(c), Some(mut p)) => {
            if window_match_rank_key(&p, win_slice) < window_match_rank_key(&c, win_slice) {
                if p.1.is_none()
                    && p.0
                        .resolved_3d
                        .structure_source
                        .is_some_and(StructureSource::is_experimental)
                {
                    p.1 = promote_cluster_afdb_disorder_track(c, win_slice);
                }
                Some(p)
            } else {
                Some(c)
            }
        }
    }
}

pub(crate) struct WindowHoloVetting {
    pub(crate) local_propagated_metal_cys: Vec<usize>,
    pub(crate) construct_propagated_metal_cys: Vec<usize>,
    pub(crate) construct_vetted_contacts:
        crate::chain_eval::holo_propagate::VettedCofactorContactsBuf,
    pub(crate) vetted_primary_atom_contacts:
        crate::chain_eval::holo_propagate::VettedPrimaryAtomContactsBuf,
    pub(crate) direct_primary_verified_cofactors: Vec<CofactorCode>,
    pub(crate) construct_verified_cofactor_spans:
        Vec<crate::chain_eval::holo_propagate::VerifiedHoloCofactor>,
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    fn resolve_window_dual_track_match(
        self,
        win_slice: &[Residue],
        residue_map: &DomainResidueMap,
        target_cid: Option<pvault_core::types::ClusterId>,
        structural_hits: &[pvault_storage::p3d::P3dStructuralSearchHitDto],
    ) -> Option<AdmittedWindowMatch> {
        let resolved =
            self.resolve_primary_and_disorder_3d_templates(&DualTrackTemplateResolveSpec {
                header: "",
                construct_slice: PolypeptideSlice::cropped(win_slice),
                sp_override: SignalPeptideOverride::curated_flag(false),
                target_cid,
                exact_member_anchor: None,
                structural_hits,
            });
        let arc_p3d = resolved.primary_3d?;
        let (proj, provenance_segments) =
            evaluate_window_template_admission(&arc_p3d, win_slice, residue_map)?;
        Some((
            arc_p3d,
            resolved.afdb_disorder_track,
            proj,
            provenance_segments,
        ))
    }

    pub(crate) fn merge_window_holo_cofactors(
        self,
        p3d: &PrecomputedCluster3d,
        afdb_disorder_3d: Option<&PrecomputedCluster3d>,
        win_slice: &[Residue],
        residue_map: &DomainResidueMap,
        parent_redox_ctx: crate::chain_eval::holo_propagate::SecretoryRedoxContext,
        acc: &mut CompositeWindowAccumulators,
    ) -> WindowHoloVetting {
        let holo = self.resolve_validated_chain_holo_cofactors(
            win_slice,
            Some(p3d),
            afdb_disorder_3d,
            &[],
            parent_redox_ctx,
        );
        for &code in &holo.verified_cofactors {
            if !acc.verified_3d_cofactors.contains(&code) {
                acc.verified_3d_cofactors.push(code);
            }
        }
        let full_len = acc.cofactor_pocket_mask.len();
        let mut construct_verified_cofactor_spans =
            Vec::with_capacity(holo.verified_cofactor_spans.len());
        for entry in holo.verified_cofactor_spans {
            for projected in entry.project_with_map(residue_map, full_len) {
                crate::chain_eval::holo_propagate::upsert_verified_holo_cofactor_span(
                    &mut construct_verified_cofactor_spans,
                    projected,
                );
                crate::chain_eval::holo_propagate::upsert_verified_holo_cofactor_span(
                    &mut acc.verified_3d_cofactor_spans,
                    projected,
                );
            }
        }
        residue_map.scatter_local_mask_to_construct(
            &holo.cofactor_pocket_mask,
            &mut acc.cofactor_pocket_mask,
        );
        let construct_vetted_contacts = holo
            .vetted_construct_contacts
            .project_with_map(residue_map, full_len);
        acc.vetted_cofactor_contacts
            .merge_from(&construct_vetted_contacts);

        let mut construct_propagated_metal_cys =
            Vec::with_capacity(holo.propagated_metal_cys_construct_indices.len());
        for &local_q in &holo.propagated_metal_cys_construct_indices {
            if let Some(q0) = residue_map.local_to_construct0(local_q) {
                construct_propagated_metal_cys.push(q0);
                if let Some(pos1) = q0.checked_add(1).and_then(ConstructPos1::try_from_usize) {
                    acc.redox_occupied_cys_1based.push(pos1);
                }
            }
        }
        construct_propagated_metal_cys.sort_unstable();
        construct_propagated_metal_cys.dedup();

        WindowHoloVetting {
            local_propagated_metal_cys: holo.propagated_metal_cys_construct_indices,
            construct_propagated_metal_cys,
            construct_vetted_contacts,
            vetted_primary_atom_contacts: holo.vetted_primary_atom_contacts,
            direct_primary_verified_cofactors: holo.direct_primary_verified_cofactors,
            construct_verified_cofactor_spans,
        }
    }
}

struct ProjectedWindowAtomMasks {
    iface: FrameMask<ModelAtom>,
    ic_ss: FrameMask<ModelAtom>,
    topo: FrameMask<ModelAtom>,
    dipole: FrameMask<ModelAtom>,
}

fn project_window_atom_masks(
    proj: &AtomConstructProjection,
    shared: &CompositeWindowEvalShared<'_>,
    residue_map: &DomainResidueMap,
) -> ProjectedWindowAtomMasks {
    let local_iface = residue_map
        .gather_construct_mask_to_local(shared.spine.quaternary_interface_mask.as_bool_slice());
    let local_ic_ss = residue_map
        .gather_construct_mask_to_local(shared.spine.interchain_disulfide_mask.as_bool_slice());
    let local_topo = residue_map.gather_construct_mask_to_local(shared.full_topo_mask);
    let local_dipole = residue_map.gather_construct_mask_to_local(shared.full_dipole_mask);
    ProjectedWindowAtomMasks {
        iface: proj.project_construct_mask_to_atoms(FrameMaskRef::new(&local_iface), false),
        ic_ss: proj.project_construct_mask_to_atoms(FrameMaskRef::new(&local_ic_ss), false),
        topo: proj.project_construct_mask_to_atoms(FrameMaskRef::new(&local_topo), true),
        dipole: proj.project_construct_mask_to_atoms(FrameMaskRef::new(&local_dipole), true),
    }
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    fn evaluate_single_composite_domain_window<'a>(
        self,
        dom: AdmittedDomainTemplate<'a>,
        shared: &CompositeWindowEvalShared<'_>,
        acc: &mut CompositeWindowAccumulators,
    ) -> (ProjectedDomain3d, Option<&'a CachedDomainEvoEntry>) {
        let win_residues = dom.residue_map.extract_residues(shared.construct_residues);
        let win_slice: &[Residue] = &win_residues;
        let p3d = dom.p3d.as_ref();
        let afdb_disorder = dom.afdb_disorder_track.as_ref().map(|t| t.p3d.as_ref());

        let win_holo = self.merge_window_holo_cofactors(
            p3d,
            afdb_disorder,
            win_slice,
            &dom.residue_map,
            shared.parent_redox_ctx,
            acc,
        );

        let CompositeWindowHseOutput {
            per_res,
            summary,
            atom_topo_mask,
            atom_iface_mask,
            disulfide_untrusted_mask,
        } = run_composite_window_hse_sap(&dom, win_slice, shared, &win_holo);

        accumulate_window_cys_and_tail(
            &dom,
            shared,
            &per_res,
            disulfide_untrusted_mask.as_deref(),
            acc,
        );
        let win_msa_ctx = dom.cached_evo.and_then(|evo| {
            evo.aligned_win_cols
                .as_deref()
                .map(|cols| MsaAtomConservationCtx {
                    clade_profile: &evo.clade_profile,
                    aligned_query_cols: cols,
                })
        });
        acc.putative_lowres_conserved_disulfides.extend(
            crate::surface_and_rescue::detect_putative_lowres_conserved_disulfides(
                &crate::surface_and_rescue::PutativeLowResDisulfideInput {
                    p3d_ctx: p3d,
                    local_residues: win_slice,
                    proj: &dom.proj,
                    per_res: &per_res,
                    atom_topo_mask: atom_topo_mask.as_bool_slice(),
                    atom_interface_mask: atom_iface_mask.as_bool_slice(),
                    disulfide_register_untrusted_mask: disulfide_untrusted_mask.as_deref(),
                    msa_conservation: win_msa_ctx,
                    labeled_domains: shared.labeled_domains,
                    residue_map: Some(&dom.residue_map),
                    intent: shared.intent,
                    has_signal_peptide: shared.parent_has_signal_peptide,
                },
            ),
        );
        acc.disulfide_bonded_cys_1based.extend(
            collect_untruncated_3d_disulfide_bonded_cys_with_map(
                win_slice,
                &dom.proj,
                &per_res,
                Some(&dom.residue_map),
            ),
        );
        acc.redox_occupied_cys_1based
            .extend(collect_untruncated_3d_redox_occupied_cys_with_map(
                win_slice,
                &dom.proj,
                &per_res,
                Some(&dom.residue_map),
            ));
        let win_comp =
            evaluate_window_domain_completeness(p3d, afdb_disorder, &dom.proj, win_slice);
        acc.domain_completeness = merge_domain_completeness(acc.domain_completeness, win_comp);
        let win_surf = dom.proj.project_surface_summary(summary, win_slice);
        let fold_authority = classify_effective_3d_fold_authority(p3d, afdb_disorder);
        acc.surf_acc
            .push_window_surface(win_surf, &dom.residue_map, &dom.provenance_segments);

        let cached_evo = dom.cached_evo;
        let projected = ProjectedDomain3d {
            topology: dom.topology,
            residue_map: dom.residue_map,
            template: dom.p3d,
            projection: dom.proj,
            vetted_cofactor_contacts: win_holo.construct_vetted_contacts,
            verified_cofactor_spans: win_holo.construct_verified_cofactor_spans,
            propagated_metal_cys_construct_indices: win_holo.construct_propagated_metal_cys,
            provenance_segments: dom.provenance_segments,
            per_res_hse: per_res,
            atom_topo_mask,
            fold_authority,
        };
        (projected, cached_evo)
    }

    pub(crate) fn resolve_window_best_match(
        self,
        win_slice: &[Residue],
        residue_map: &DomainResidueMap,
        cluster_id: pvault_core::types::ClusterId,
        spine: &PrecomputedChainSpine,
    ) -> Option<AdmittedWindowMatch> {
        let mut admitted_match =
            self.resolve_window_dual_track_match(win_slice, residue_map, Some(cluster_id), &[]);
        if needs_composite_p1d_fallback(admitted_match.as_ref())
            && self.structure_vault().is_some()
            && let Ok(p1d_hits) = self.search_3di_homologs(
                pvault_storage::p3d::P3dStructuralQueryInput::BySequenceOnly {
                    residues: win_slice,
                },
                0,
                std::num::NonZeroU32::MIN.saturating_add(7),
            )
            && !p1d_hits.is_empty()
        {
            let p1d_match =
                self.resolve_window_dual_track_match(win_slice, residue_map, None, &p1d_hits);
            admitted_match = select_better_window_match(admitted_match, p1d_match, win_slice);
        }
        if admitted_match.is_none()
            && let Some(primary) = spine.pre_resolved_3d.as_ref()
            && !is_poly_unknown_template(primary)
            && let Some((proj, provenance_segments)) =
                evaluate_window_template_admission(primary, win_slice, residue_map)
        {
            let afdb_disorder_track = spine
                .core
                .afdb_disorder_track
                .as_ref()
                .and_then(|t| validate_window_fallback_afdb_disorder(t, win_slice));
            admitted_match = Some((
                Arc::clone(primary),
                afdb_disorder_track,
                proj,
                provenance_segments,
            ));
        }
        admitted_match
    }

    fn resolve_admitted_composite_domains<'evo>(
        self,
        inp: &CompositeDomain3dAdmitInput<'_, 'evo>,
    ) -> Vec<AdmittedDomainTemplate<'evo>> {
        let residues = inp.construct_slice.residues();
        let mut admitted = Vec::with_capacity(inp.segments.len());
        for seg in inp.segments {
            if seg.residue_map.domain_len() < MIN_COMPOSITE_DOMAIN_LEN {
                continue;
            }
            let win_res = seg.residue_map.extract_residues(residues);
            let Some((p3d, afdb_disorder_track, proj, provenance_segments)) = self
                .resolve_window_best_match(
                    &win_res,
                    &seg.residue_map,
                    seg.hit.cluster_id,
                    inp.spine,
                )
            else {
                continue;
            };
            let cached_evo = inp
                .domain_evo_cache
                .iter()
                .find(|e| e.residue_map == seg.residue_map && e.cluster_id == seg.hit.cluster_id);
            admitted.push(AdmittedDomainTemplate {
                topology: seg.topology.clone(),
                residue_map: seg.residue_map.clone(),
                p3d,
                afdb_disorder_track,
                proj,
                provenance_segments,
                cached_evo,
            });
        }
        admitted
    }

    /// **Phase 3A**: Resolves and admits composite multi-domain `.p3d` templates under the
    /// two-stage non-circular admission gate (`Plan §2`), strictly BEFORE Phase 3A `.pdom`
    /// backfill and Phase 3B surface/rescue evaluation.
    pub(crate) fn admit_multidomain_composite_domains<'evo>(
        self,
        inp: &CompositeDomain3dAdmitInput<'_, 'evo>,
    ) -> Option<Vec<AdmittedDomainTemplate<'evo>>> {
        if inp.segments.len() < 2 || inp.query.cluster_selector.is_some() {
            return None;
        }
        let construct_residues = inp.construct_slice.residues();
        let construct_len = construct_residues.len();
        // Stage A fast skip: zero composite work when primary covers all >= 30 aa domains at
        // >= 50% coverage and >= 85% per-domain 1D identity.
        if primary_template_covers_all_domains_with_min_id(
            inp.spine,
            construct_residues,
            inp.segments,
            STAGE_A_PRIMARY_SKIP_MIN_ID_PCT,
        ) {
            return None;
        }

        let admitted = self.resolve_admitted_composite_domains(inp);
        if admitted.len() < 2 {
            return None;
        }
        let total_mapped: usize = admitted
            .iter()
            .map(AdmittedDomainTemplate::total_mapped_residues)
            .sum();
        if total_mapped < MIN_COMPOSITE_DOMAIN_LEN || total_mapped * 2 < construct_len {
            return None;
        }

        // Stage B dominance check when primary already covered all eligible domains at >= 40% id
        // and >= 50% coverage (failed only Stage A's 85% identity floor on >= 1 domain).
        let primary_validly_covers_40 = primary_template_covers_all_domains_with_min_id(
            inp.spine,
            construct_residues,
            inp.segments,
            usize::from(MIN_COMPOSITE_DOMAIN_IDENTITY_PCT),
        );
        if primary_validly_covers_40
            && !composite_dominates_primary_40_to_84(inp.spine, construct_residues, &admitted)
        {
            return None;
        }
        Some(admitted)
    }

    /// **Phase 3B**: Evaluates single-pass surface/cysteine auditing, holo-cofactor projection,
    /// and PROSS/SERp rescue over Phase-3A-admitted composite domains, returning a unified
    /// [`ChainStructuralModel`] strictly free of superseded primary-spine leaks.
    pub(crate) fn evaluate_admitted_composite_domains(
        self,
        admitted: Vec<AdmittedDomainTemplate<'_>>,
        inp: &CompositeDomain3dEvalInput<'_>,
    ) -> CompositeDomain3dOutcome {
        let construct_residues = inp.construct_slice.residues();
        let construct_len = construct_residues.len();

        let (full_topo_mask, full_dipole_mask) = inp
            .active_crop
            .build_compartment_surface_and_dipole_masks(construct_len, inp.query.intent);
        let (full_sp_tm_mask, _) = inp
            .active_crop
            .build_surface_and_dipole_exclusion_masks(construct_len);
        let bounds = resolve_chain_span_bounds(
            inp.construct_slice,
            inp.active_crop,
            inp.query.intent,
            inp.cleavage_opts,
        );
        let parent_has_sp = inp.active_crop.signal_peptide_cleavage_pos.is_some()
            || matches!(
                inp.cleavage_opts.sp_override,
                SignalPeptideOverride::Curated {
                    has_signal_peptide: true,
                    ..
                }
            );
        let shared = CompositeWindowEvalShared {
            construct_residues,
            spine: inp.spine,
            full_topo_mask: &full_topo_mask,
            full_dipole_mask: &full_dipole_mask,
            full_sp_tm_mask: &full_sp_tm_mask,
            labeled_domains: inp.labeled_domains,
            bounds,
            intent: inp.query.intent,
            parent_has_signal_peptide: parent_has_sp,
            parent_redox_ctx:
                crate::chain_eval::holo_propagate::SecretoryRedoxContext::from_has_signal_peptide(
                    parent_has_sp,
                ),
            collect_raw_tail: inp.active_crop.crop_applied
                && inp.query.intent != ConstructCompartmentIntent::Membrane
                && !inp.active_crop.has_any_transmembrane_span(),
        };

        // Initialize cofactor/pocket/redox accumulators strictly empty so superseded full-construct
        // spine templates never leak into composite outcomes (`INV-W2A-COMPOSITE-3D-DUALTRACK-3`).
        let mut acc = CompositeWindowAccumulators {
            cofactor_pocket_mask: vec![false; construct_len],
            ..CompositeWindowAccumulators::default()
        };

        let evaluated_pairs: Vec<(ProjectedDomain3d, Option<&CachedDomainEvoEntry>)> = admitted
            .into_iter()
            .map(|dom| self.evaluate_single_composite_domain_window(dom, &shared, &mut acc))
            .collect();

        finalize_composite_domain_accumulators(inp.spine, &mut acc);
        let surface_audit = acc.surf_acc.finalize();

        let (pross_outcome, serp_outcome, rescue_meta) =
            evaluate_composite_rescue_tracks(&CompositeRescueEvalCtx {
                inp,
                construct_residues,
                evaluated_domains: &evaluated_pairs,
                merged_cofactor_pocket_mask: &acc.cofactor_pocket_mask,
                raw_non_titratable_cys_masked: acc.raw_non_titratable_cys_masked,
                full_topo_mask: &full_topo_mask,
                surface_audit: &surface_audit,
                mpnn_models: self.mpnn_models(),
            });

        let domains: Vec<ProjectedDomain3d> = evaluated_pairs.into_iter().map(|(d, _)| d).collect();
        let primary_template = domains
            .iter()
            .max_by_key(|d| d.mapped_residue_count())
            .map(|d| Arc::clone(&d.template));
        let (has_full_cov_exp_pdb, has_full_cov_resolved_exp_pdb) =
            ChainStructuralModel::compute_experimental_coverage_flags(&domains, construct_len);

        let structural_model = ChainStructuralModel {
            primary_template,
            domains,
            surface_audit: Some(surface_audit),
            cofactor_pocket_mask: FrameMask::from_vec(acc.cofactor_pocket_mask),
            verified_3d_cofactors: acc.verified_3d_cofactors,
            verified_3d_cofactor_spans: acc.verified_3d_cofactor_spans,
            vetted_cofactor_contacts: acc.vetted_cofactor_contacts,
            disulfide_bonded_cys_1based: acc.disulfide_bonded_cys_1based,
            redox_occupied_cys_1based: acc.redox_occupied_cys_1based,
            putative_lowres_conserved_disulfides: acc.putative_lowres_conserved_disulfides,
            has_full_cov_exp_pdb,
            has_full_cov_resolved_exp_pdb,
            domain_completeness: acc.domain_completeness,
            raw_non_titratable_cys_masked: acc.raw_non_titratable_cys_masked,
            cropped_non_titratable_cys_masked: acc.cropped_non_titratable_cys_masked,
            raw_tail_exposed_free_cysteines: acc.raw_tail_exposed_free_cysteines,
            raw_tail_buried_free_cysteines_count: acc.raw_tail_buried_free_cysteines_count,
        };

        CompositeDomain3dOutcome {
            structural_model,
            pross_outcome,
            serp_outcome,
            rescue_meta,
        }
    }
}

fn finalize_composite_domain_accumulators(
    spine: &PrecomputedChainSpine,
    acc: &mut CompositeWindowAccumulators,
) {
    // Include interchain disulfides (which originate from shared multimer assembly geometry,
    // never from a superseded monomeric template) while explicitly EXCLUDING superseded
    // `spine.core.anchors` and `spine.propagated_metal_cys_construct_indices`.
    for (idx, &is_ss) in spine
        .interchain_disulfide_mask
        .as_bool_slice()
        .iter()
        .enumerate()
    {
        if is_ss && let Some(pos1) = idx.checked_add(1).and_then(ConstructPos1::try_from_usize) {
            acc.disulfide_bonded_cys_1based.push(pos1);
            acc.redox_occupied_cys_1based.push(pos1);
        }
    }
    acc.verified_3d_cofactors.sort_unstable();
    acc.verified_3d_cofactors.dedup();
    crate::chain_eval::holo_propagate::sort_and_dedup_verified_holo_cofactors(
        &mut acc.verified_3d_cofactor_spans,
    );
    acc.raw_tail_exposed_free_cysteines
        .sort_unstable_by_key(|c| c.residue_1based);
    acc.disulfide_bonded_cys_1based.sort_unstable();
    acc.disulfide_bonded_cys_1based.dedup();
    acc.redox_occupied_cys_1based.sort_unstable();
    acc.redox_occupied_cys_1based.dedup();
    crate::surface_and_rescue::dedup_putative_lowres_conserved_disulfides(
        &mut acc.putative_lowres_conserved_disulfides,
    );
}

struct CompositeWindowHseOutput {
    per_res: Vec<pvault_3d::ResidueSpatialHotspot>,
    summary: pvault_3d::SpatialConservationSummaryDto<ModelAtom>,
    atom_topo_mask: FrameMask<ModelAtom>,
    atom_iface_mask: FrameMask<ModelAtom>,
    disulfide_untrusted_mask: Option<Vec<bool>>,
}

fn run_composite_window_hse_sap(
    dom: &AdmittedDomainTemplate<'_>,
    win_slice: &[Residue],
    shared: &CompositeWindowEvalShared<'_>,
    win_holo: &WindowHoloVetting,
) -> CompositeWindowHseOutput {
    let p3d = dom.p3d.as_ref();
    let disulfide_untrusted_mask = dom.proj.build_disulfide_register_untrusted_atom_mask(
        p3d,
        win_slice,
        Some(&dom.residue_map),
    );
    let win_metal_prep = build_window_3d_metal_masks_and_atom_seq(
        &crate::surface_and_rescue::Window3dMetalMasksInput {
            p3d_ctx: p3d,
            win_residues: win_slice,
            proj: &dom.proj,
            propagated_metal_cys_construct_indices: &win_holo.local_propagated_metal_cys,
            vetted_primary_atom_contacts: win_holo.vetted_primary_atom_contacts.as_ref(),
            direct_primary_verified_cofactors: &win_holo.direct_primary_verified_cofactors,
            disulfide_register_untrusted_mask: disulfide_untrusted_mask.as_deref(),
        },
    );
    let seq_for_audit = win_metal_prep
        .owned_atom_seq
        .as_deref()
        .unwrap_or(win_slice);
    let atom_masks = project_window_atom_masks(&dom.proj, shared, &dom.residue_map);
    let (atom_iface_mask, atom_ic_ss_mask, atom_topo_mask, atom_dipole_mask) = (
        atom_masks.iface,
        atom_masks.ic_ss,
        atom_masks.topo,
        atom_masks.dipole,
    );
    let msa_ctx = dom.cached_evo.and_then(|evo| {
        evo.aligned_win_cols
            .as_deref()
            .map(|cols| MsaAtomConservationCtx {
                clade_profile: &evo.clade_profile,
                aligned_query_cols: cols,
            })
    });
    let msa_freqs = msa_ctx.and_then(|msa| {
        project_msa_cys_his_freq_to_atoms(msa, &dom.proj, seq_for_audit, p3d.atoms0.len())
    });
    let msa_metal_ligand_conservation = msa_freqs.as_deref().and_then(|freqs| {
        msa_ctx.map(|msa| pvault_3d::hse::MsaMetalLigandConservation {
            neff: msa.clade_profile.neff,
            cys_his_freq_per_atom: freqs,
        })
    });
    let apo_mode = pvault_3d::hse::ApoMetalTrilaterationMode::from_experimental_and_cofactors(
        p3d.resolved_3d
            .structure_source
            .is_some_and(StructureSource::is_experimental),
        &p3d.resolved_3d.bound_cofactors,
    );
    let (per_res, summary) =
        pvault_3d::compute_spatial_conservation_hse_sap_in::<ModelAtom>(&pvault_3d::HseSapInput {
            atoms: &p3d.atoms0,
            residues: Some(seq_for_audit),
            col_entropies: None,
            quality_track: p3d.quality_track(),
            quaternary_interface_mask: Some(atom_iface_mask.as_bool_slice()),
            topology_exclude_mask: Some(atom_topo_mask.as_bool_slice()),
            dipole_exclude_mask: Some(atom_dipole_mask.as_bool_slice()),
            motif_metal_ligand_mask: (!win_metal_prep.motif_metal_ligand_mask.is_empty())
                .then_some(win_metal_prep.motif_metal_ligand_mask.as_slice()),
            motif_binuclear_ligand_mask: (!win_metal_prep.motif_binuclear_ligand_mask.is_empty())
                .then_some(win_metal_prep.motif_binuclear_ligand_mask.as_slice()),
            polymer_gap_runs: p3d.resolved_3d.ensemble.state0.gap_runs.as_slice(),
            coord_mode: pvault_3d::HseCoordinateMode::DenseModelAtom1Based,
            chi_frame: Some(&p3d.resolved_3d.ensemble.state0),
            native_residues: (!dom.proj.is_identity).then_some(p3d.active_3d_residues()),
            msa_metal_ligand_conservation,
            interchain_disulfide_mask: Some(atom_ic_ss_mask.as_bool_slice()),
            apo_metal_trilateration_mode: apo_mode,
            disulfide_register_untrusted_mask: disulfide_untrusted_mask.as_deref(),
        });
    CompositeWindowHseOutput {
        per_res,
        summary,
        atom_topo_mask,
        atom_iface_mask,
        disulfide_untrusted_mask,
    }
}

type CompositeRescueTrackTriple = (
    RescueTrackOutcome<pvault_3d::ProssRescueMutationDto, ProssRescueAbstention>,
    RescueTrackOutcome<pvault_3d::SerpPatchDto, SerpRescueAbstention>,
    Option<RescueReportMeta>,
);

struct CompositeRescueEvalCtx<'a> {
    inp: &'a CompositeDomain3dEvalInput<'a>,
    construct_residues: &'a [Residue],
    evaluated_domains: &'a [(ProjectedDomain3d, Option<&'a CachedDomainEvoEntry>)],
    merged_cofactor_pocket_mask: &'a [bool],
    raw_non_titratable_cys_masked: u16,
    full_topo_mask: &'a [bool],
    surface_audit: &'a ChainSurfaceAuditDto,
    mpnn_models: Option<&'a pvault_query::service::MpnnModelSet>,
}

fn evaluate_composite_rescue_tracks(
    ctx: &CompositeRescueEvalCtx<'_>,
) -> CompositeRescueTrackTriple {
    let inp = ctx.inp;
    if !inp.query.include_rescue {
        return (
            RescueTrackOutcome::NotRequested,
            RescueTrackOutcome::NotRequested,
            None,
        );
    }
    let (rep, p_abs, s_abs) = evaluate_composite_multidomain_rescue(&CompositeRescueMergeInput {
        construct_residues: ctx.construct_residues,
        evaluated_domains: ctx.evaluated_domains,
        quaternary_interface_mask: inp.spine.quaternary_interface_mask.as_ref(),
        merged_cofactor_pocket_mask: FrameMaskRef::new(ctx.merged_cofactor_pocket_mask),
        full_topo_mask: FrameMaskRef::new(ctx.full_topo_mask),
        merged_metal_positions: &ctx.surface_audit.metal_coordinated_residues,
        raw_non_titratable_cys_masked: ctx.raw_non_titratable_cys_masked,
        intent: inp.query.intent,
        antibody_ig_v: inp.antibody_ig_v,
        topology_class: inp.topology_class,
        max_mutations: 8,
        max_patches: 4,
        mpnn_models: ctx.mpnn_models,
    });
    (
        RescueTrackOutcome::from_optional_abstention(rep.pross_rescue_mutations, p_abs),
        RescueTrackOutcome::from_optional_abstention(rep.serp_patches, s_abs),
        Some(RescueReportMeta {
            rescue_note: rep.rescue_note,
            pross_rescue_source: rep.pross_rescue_source,
        }),
    )
}
