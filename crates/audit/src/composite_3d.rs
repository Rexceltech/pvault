//! Multi-Domain Chimera Composite Per-Domain `.p3d` Projection (`INV-D3-MULTIDOMAIN-3D-PROJECTION-4`).
//!
//! When a construct spans `>= 2` non-overlapping homologous domain windows (`domain_cover.len() > 1`,
//! e.g., `T4L-GGGGS3-GFP`, `MBP-TEV-GFP`, tandem binders) and no single template covers all
//! `>= 30 aa` windows at `>= 50%` mapped coverage, evaluates each domain independently on its own
//! `.p3d` template using that template's own quality track, validated holo-cofactors (`INV-5` /
//! `INV-D2-PDB-HOLO-COORDINATION-4`), and domain-local MSA conservation (`INV-A2-4`) — never
//! fabricating cross-domain 3D contacts across unmodeled linkers.

use crate::chain_eval::{
    CachedDomainEvoEntry, DeepCladeEvidence, DomainCompleteness, PrecomputedChainSpine,
    RescueReportMeta, RescueTrackOutcome, compute_domain_cover_windows,
};
use crate::crop_3d::{GlobularFoldAuthority, classify_effective_3d_fold_authority};
use crate::dto::{ChainSurfaceAuditDto, ConstructAuditQuery, ProjectedDomainTemplateDto};
use crate::projection::{
    AtomConstructProjection, AtomEvolutionaryPriorInput, build_atom_evolutionary_priors_with_input,
};
use crate::surface_and_rescue::{
    AfdbDisorderTrack, DualTrackTemplateResolveSpec, MIN_PROSS_MSA_NEFF, MsaAtomConservationCtx,
    ProssRescueAbstention, SerpRescueAbstention, build_single_sequence_clade_and_hoisted,
    build_window_3d_metal_masks_and_atom_seq, filter_pross_proposals_colloidal_safe,
    filter_serp_patches_colloidal_safe, project_msa_cys_his_freq_to_atoms,
};
use pvault_core::biophysics::{
    CleavageEvalOptions, ConstructCompartmentIntent, SignalPeptideOverride, SolubleCoreCropDto,
    evaluate_cleavage_and_mature_profile_with_options,
};
use pvault_core::types::{
    CofactorCode, Construct, ConstructPos1, ConstructSpan1, FrameMask, FrameMaskRef, ModelAtom,
    PolypeptideSlice, Residue, StructureSource,
};
use pvault_query::reader::search::TransitiveClusterHit;
use pvault_query::service::ConstructRescueReportDto;
use pvault_query::service::discovery::PrecomputedCluster3d;
use pvault_storage::backend::VaultStorage;

const MIN_COMPOSITE_DOMAIN_LEN: usize = 30;
const MIN_COMPOSITE_DOMAIN_IDENTITY_PCT: u8 = 40;

/// Unified output of multi-domain chimera composite per-domain `.p3d` projection.
pub(crate) struct CompositeDomain3dOutcome {
    pub(crate) surface_audit: ChainSurfaceAuditDto,
    pub(crate) domain_completeness: DomainCompleteness,
    pub(crate) raw_non_titratable_cys_masked: u16,
    pub(crate) cropped_non_titratable_cys_masked: u16,
    pub(crate) raw_tail_exposed_free_cysteines: Vec<pvault_3d::ExposedFreeCysDto>,
    pub(crate) raw_tail_buried_free_cysteines_count: u16,
    pub(crate) verified_3d_cofactors: Vec<CofactorCode>,
    pub(crate) verified_3d_cofactor_spans:
        Vec<crate::chain_eval::holo_propagate::VerifiedHoloCofactor>,
    pub(crate) cofactor_pocket_mask: FrameMask<Construct>,
    pub(crate) pross_outcome:
        RescueTrackOutcome<pvault_3d::ProssRescueMutationDto, ProssRescueAbstention>,
    pub(crate) serp_outcome: RescueTrackOutcome<pvault_3d::SerpPatchDto, SerpRescueAbstention>,
    pub(crate) rescue_meta: Option<RescueReportMeta>,
}

pub(crate) struct CompositeDomain3dInput<'a> {
    pub(crate) construct_slice: PolypeptideSlice<'a>,
    pub(crate) domain_cover: &'a [&'a TransitiveClusterHit],
    pub(crate) domain_evo_cache: &'a [CachedDomainEvoEntry],
    pub(crate) query: &'a ConstructAuditQuery<'a>,
    pub(crate) spine: &'a PrecomputedChainSpine,
    pub(crate) active_crop: &'a SolubleCoreCropDto,
    pub(crate) cleavage_opts: CleavageEvalOptions,
    pub(crate) antibody_ig_v: bool,
    pub(crate) topology_class: crate::chain_eval::ChainTopologyClass,
}

enum Domain3dRef<'a> {
    Borrowed(&'a PrecomputedCluster3d),
    Shared(std::sync::Arc<PrecomputedCluster3d>),
}

impl Domain3dRef<'_> {
    #[inline]
    fn as_ref(&self) -> &PrecomputedCluster3d {
        match self {
            Self::Borrowed(r) => r,
            Self::Shared(arc) => arc.as_ref(),
        }
    }
}

struct AdmittedDomainTemplate<'a> {
    win_s0: usize,
    win_e0: usize,
    p3d: Domain3dRef<'a>,
    afdb_disorder_3d: Option<Domain3dRef<'a>>,
    proj: AtomConstructProjection,
    provenance: ProjectedDomainTemplateDto,
    cached_evo: Option<&'a CachedDomainEvoEntry>,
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

fn validate_window_fallback_afdb_disorder<'a>(
    track: &'a AfdbDisorderTrack,
    win_slice: &[Residue],
) -> Option<Domain3dRef<'a>> {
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
        .then_some(Domain3dRef::Borrowed(afdb))
}

struct EvaluatedDomainWindow<'a> {
    admitted: AdmittedDomainTemplate<'a>,
    per_res: Vec<pvault_3d::ResidueSpatialHotspot>,
    atom_topo_mask: FrameMask<ModelAtom>,
    fold_authority: GlobularFoldAuthority,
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

fn primary_template_covers_all_windows(
    spine: &PrecomputedChainSpine,
    windows: &[(usize, usize)],
) -> bool {
    let Some(proj) = spine.core.projection.as_ref() else {
        return false;
    };
    if spine.pre_resolved_3d.is_none() {
        return false;
    }
    let mut eligible_windows = 0usize;
    for &(win_s0, win_e0) in windows {
        let win_len = win_e0.saturating_sub(win_s0);
        if win_len < MIN_COMPOSITE_DOMAIN_LEN {
            continue;
        }
        eligible_windows += 1;
        let mapped = (win_s0..win_e0)
            .filter(|&q| proj.construct_to_atom_usize(q).is_some())
            .count();
        if mapped < MIN_COMPOSITE_DOMAIN_LEN || mapped * 2 < win_len {
            return false;
        }
    }
    eligible_windows > 0
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "identity_pct is bounded to 0..=100 and mapped_residues <= MAX_AUDIT_RESIDUES (16,384 <= u16::MAX)"
)]
fn evaluate_window_template_admission(
    p3d: &PrecomputedCluster3d,
    win_slice: &[Residue],
    win_s0: usize,
    win_e0: usize,
) -> Option<(AtomConstructProjection, ProjectedDomainTemplateDto)> {
    let win_len = win_slice.len();
    if win_len < MIN_COMPOSITE_DOMAIN_LEN {
        return None;
    }
    let proj = AtomConstructProjection::build(p3d, win_slice);
    let template_res = p3d.active_3d_residues();
    let mut mapped = 0usize;
    let mut exact = 0usize;
    let mut first_mapped_q: Option<usize> = None;
    let mut last_mapped_q: Option<usize> = None;
    for (q_idx, &q_res) in win_slice.iter().enumerate() {
        if let Some(a_idx) = proj.construct_to_atom_usize(q_idx)
            && let Some(&t_res) = template_res.get(a_idx)
        {
            mapped += 1;
            if t_res == q_res {
                exact += 1;
            }
            first_mapped_q.get_or_insert(q_idx);
            last_mapped_q = Some(q_idx);
        }
    }
    if mapped < MIN_COMPOSITE_DOMAIN_LEN || mapped * 2 < win_len {
        return None;
    }
    let identity_pct = ((exact * 100) / mapped).min(100) as u8;
    if identity_pct < MIN_COMPOSITE_DOMAIN_IDENTITY_PCT {
        return None;
    }
    // Tight 3D-mapped construct residue bounds (`INV-W4A-9`): exclude `±4 aa` window flank slack
    // so inter-domain `(G4S)n` linkers are never truncated or erased.
    let (span_s1, span_e1) = match first_mapped_q.zip(last_mapped_q) {
        Some((fq, lq)) => (
            u16::try_from(win_s0.saturating_add(fq).saturating_add(1)).ok()?,
            u16::try_from(win_s0.saturating_add(lq).saturating_add(1)).ok()?,
        ),
        None => (
            u16::try_from(win_s0.saturating_add(1)).ok()?,
            u16::try_from(win_e0).ok()?,
        ),
    };
    let query_span = ConstructSpan1::from_raw_1based(span_s1, span_e1)?;
    let template_accession = p3d
        .resolved_3d
        .primary_accession
        .clone()
        .unwrap_or_else(|| "unknown".to_owned());
    let template_source = p3d.resolved_3d.structure_source;
    let provenance = ProjectedDomainTemplateDto {
        query_span,
        template_accession,
        template_source,
        identity_pct,
        mapped_residues: mapped.min(usize::from(u16::MAX)) as u16,
    };
    Some((proj, provenance))
}

#[inline]
fn rebase_pos1(pos: ConstructPos1, offset0: usize) -> Option<ConstructPos1> {
    ConstructPos1::try_from_usize(usize::from(pos.get()).checked_add(offset0)?)
}

fn count_window_non_titratable_cys_in_bounds(
    construct_residues: &[Residue],
    win_s0: usize,
    win_e0: usize,
    bounds: (usize, usize),
    proj: &AtomConstructProjection,
    per_res: &[pvault_3d::ResidueSpatialHotspot],
) -> u16 {
    let lo = win_s0.max(bounds.0);
    let hi = win_e0.min(bounds.1);
    if hi <= lo {
        return 0;
    }
    let mut masked = 0u16;
    for (full_q, &res) in construct_residues.iter().enumerate().take(hi).skip(lo) {
        if res != Residue::C {
            continue;
        }
        let local_q = full_q - win_s0;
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
    masked
}

struct WindowRawTailCysCtx<'a> {
    construct_residues: &'a [Residue],
    win_s0: usize,
    win_e0: usize,
    bounds: ChainSpanBounds,
    sp_tm_mask: &'a [bool],
    quaternary_interface_mask: &'a [bool],
    proj: &'a AtomConstructProjection,
    per_res: &'a [pvault_3d::ResidueSpatialHotspot],
}

fn collect_window_raw_tail_free_cysteines(
    ctx: &WindowRawTailCysCtx<'_>,
    out_exposed: &mut Vec<pvault_3d::ExposedFreeCysDto>,
    out_buried: &mut u16,
) {
    let Some((crop_s0, crop_e0)) = ctx.bounds.crop_span else {
        return;
    };
    let lo = ctx.win_s0.max(ctx.bounds.target_core.0);
    let hi = ctx.win_e0.min(ctx.bounds.target_core.1);
    if hi <= lo {
        return;
    }
    for (full_q, &res) in ctx.construct_residues.iter().enumerate().take(hi).skip(lo) {
        if (crop_s0..crop_e0).contains(&full_q)
            || res != Residue::C
            || ctx.sp_tm_mask.get(full_q).copied().unwrap_or(false)
        {
            continue;
        }
        let local_q = full_q - ctx.win_s0;
        let Some(a_idx) = ctx.proj.construct_to_atom_usize(local_q) else {
            continue;
        };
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

#[derive(Default)]
struct CompositeSurfaceAccumulator {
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
    fn push_window_surface(
        &mut self,
        win_surf: ChainSurfaceAuditDto,
        win_s0: usize,
        provenance: ProjectedDomainTemplateDto,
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
                rebase_pos1(d.res_i_1based, win_s0),
                rebase_pos1(d.res_j_1based, win_s0),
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
            if let Some(pos) = rebase_pos1(c.residue_1based, win_s0) {
                self.exposed_free_cysteines
                    .push(pvault_3d::ExposedFreeCysDto {
                        residue_1based: pos,
                        hse_up: c.hse_up,
                        coord_8a: c.coord_8a,
                    });
            }
        }
        for p in win_surf.metal_coordinated_residues {
            if let Some(pos) = rebase_pos1(p, win_s0) {
                self.metal_coordinated_residues.push(pos);
            }
        }
        self.projected_domains.push(provenance);
    }

    fn finalize(mut self) -> ChainSurfaceAuditDto {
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
    evaluated_domains: &'a [EvaluatedDomainWindow<'a>],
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
    dom: &EvaluatedDomainWindow<'_>,
    inp: &CompositeRescueMergeInput<'_>,
    mut effective_priors: Vec<pvault_3d::ResidueEvolutionaryPrior>,
    depth: &DomainProssDepth,
    acc: &mut CompositeDomainRescueAccumulator,
) {
    let p3d = dom.admitted.p3d.as_ref();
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
                &dom.per_res,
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
                &dom.per_res,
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
    dom: &EvaluatedDomainWindow<'_>,
    inp: &CompositeRescueMergeInput<'_>,
    acc: &mut CompositeDomainRescueAccumulator,
) {
    let win_slice = &inp.construct_residues[dom.admitted.win_s0..dom.admitted.win_e0];
    let p3d = dom.admitted.p3d.as_ref();
    let active_3d = p3d.active_3d_residues();
    let atoms0 = &p3d.atoms0;

    let fallback_evo;
    let (clade_profile, hoisted, has_real_clade) = if let Some(evo) = dom.admitted.cached_evo {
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

    let priors = build_atom_evolutionary_priors_with_input(&AtomEvolutionaryPriorInput {
        active_3d_residues: &active_3d[..atoms0.len().min(active_3d.len())],
        construct_residues: win_slice,
        construct_offset0: dom.admitted.win_s0,
        clade_profile,
        hoisted,
        resolved_3d: &p3d.resolved_3d,
        projection: Some(&dom.admitted.proj),
        quaternary_interface_mask: Some(inp.quaternary_interface_mask),
        cofactor_pocket_mask: Some(inp.merged_cofactor_pocket_mask),
        construct_topology_exclude_mask: Some(inp.full_topo_mask),
        atom_topology_exclude_mask: Some(dom.atom_topo_mask.as_ref()),
        metal_coordinated_construct_positions: Some(inp.merged_metal_positions),
    });

    if dom.fold_authority != GlobularFoldAuthority::NonGlobularExtended {
        acc.serp_depth.any_globular_domain = true;
        if deep_clade {
            acc.serp_depth.any_globular_deep_clade = true;
            if inp.intent != ConstructCompartmentIntent::Membrane {
                acc.all_scored_serp
                    .extend(pvault_3d::detect_serp_crystallization_patches_scored(
                        atoms0,
                        &dom.per_res,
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
        && crate::surface_and_rescue::GlobularRescueEligibility::evaluate(
            inp.intent,
            Some(dom.fold_authority),
        ) == crate::surface_and_rescue::GlobularRescueEligibility::Eligible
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
    for dom in inp.evaluated_domains {
        accumulate_single_domain_rescue_tracks(dom, inp, &mut acc);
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
    bounds: ChainSpanBounds,
    parent_redox_ctx: crate::chain_eval::holo_propagate::SecretoryRedoxContext,
    collect_raw_tail: bool,
}

#[derive(Default)]
struct CompositeWindowAccumulators {
    verified_3d_cofactors: Vec<CofactorCode>,
    verified_3d_cofactor_spans: Vec<crate::chain_eval::holo_propagate::VerifiedHoloCofactor>,
    cofactor_pocket_mask: Vec<bool>,
    surf_acc: CompositeSurfaceAccumulator,
    domain_completeness: DomainCompleteness,
    raw_non_titratable_cys_masked: u16,
    cropped_non_titratable_cys_masked: u16,
    raw_tail_exposed_free_cysteines: Vec<pvault_3d::ExposedFreeCysDto>,
    raw_tail_buried_free_cysteines_count: u16,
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
    acc: &mut CompositeWindowAccumulators,
) {
    let win_s0 = dom.win_s0;
    let win_e0 = dom.win_e0;
    acc.raw_non_titratable_cys_masked = acc.raw_non_titratable_cys_masked.saturating_add(
        count_window_non_titratable_cys_in_bounds(
            shared.construct_residues,
            win_s0,
            win_e0,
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
                win_s0,
                win_e0,
                c_bounds,
                &dom.proj,
                per_res,
            ));
    }
    if shared.collect_raw_tail {
        collect_window_raw_tail_free_cysteines(
            &WindowRawTailCysCtx {
                construct_residues: shared.construct_residues,
                win_s0,
                win_e0,
                bounds: shared.bounds,
                sp_tm_mask: shared.full_sp_tm_mask,
                quaternary_interface_mask: shared.spine.quaternary_interface_mask.as_bool_slice(),
                proj: &dom.proj,
                per_res,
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
    let mut win_comp = crate::domak_3d::evaluate_construct_domain_completeness_domak_3d(
        p3d,
        proj,
        win_slice.len(),
    );
    if !matches!(win_comp, DomainCompleteness::TruncatedFold { .. })
        && let Some(afdb) = afdb_disorder
    {
        let afdb_proj = AtomConstructProjection::build(afdb, win_slice);
        let afdb_comp = crate::domak_3d::evaluate_construct_domain_completeness_domak_3d(
            afdb,
            &afdb_proj,
            win_slice.len(),
        );
        win_comp = merge_domain_completeness(win_comp, afdb_comp);
    }
    win_comp
}

type AdmittedWindowMatch<'a> = (
    Domain3dRef<'a>,
    Option<Domain3dRef<'a>>,
    AtomConstructProjection,
    ProjectedDomainTemplateDto,
);

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    fn resolve_window_dual_track_match<'a>(
        self,
        win_slice: &[Residue],
        win_s0: usize,
        win_e0: usize,
        target_cid: Option<pvault_core::types::ClusterId>,
        structural_hits: &[pvault_storage::p3d::P3dStructuralSearchHitDto],
    ) -> Option<AdmittedWindowMatch<'a>> {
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
        let (proj, provenance) =
            evaluate_window_template_admission(&arc_p3d, win_slice, win_s0, win_e0)?;
        let afdb_disorder_3d = resolved
            .afdb_disorder_track
            .map(|t| Domain3dRef::Shared(t.p3d));
        Some((
            Domain3dRef::Shared(arc_p3d),
            afdb_disorder_3d,
            proj,
            provenance,
        ))
    }

    fn merge_window_holo_cofactors(
        self,
        p3d: &PrecomputedCluster3d,
        afdb_disorder_3d: Option<&PrecomputedCluster3d>,
        win_slice: &[Residue],
        win_s0: usize,
        parent_redox_ctx: crate::chain_eval::holo_propagate::SecretoryRedoxContext,
        acc: &mut CompositeWindowAccumulators,
    ) -> Vec<usize> {
        let holo = self.resolve_validated_chain_holo_cofactors(
            win_slice,
            Some(p3d),
            afdb_disorder_3d,
            &[],
            parent_redox_ctx,
        );
        for code in holo.verified_cofactors {
            if !acc.verified_3d_cofactors.contains(&code) {
                acc.verified_3d_cofactors.push(code);
            }
        }
        let full_len = acc.cofactor_pocket_mask.len();
        for entry in holo.verified_cofactor_spans {
            let shifted = entry.shift_by(win_s0, full_len);
            if !acc.verified_3d_cofactor_spans.contains(&shifted) {
                acc.verified_3d_cofactor_spans.push(shifted);
            }
        }
        for (local_q, &in_pocket) in holo.cofactor_pocket_mask.iter().enumerate() {
            if in_pocket && let Some(slot) = acc.cofactor_pocket_mask.get_mut(win_s0 + local_q) {
                *slot = true;
            }
        }
        holo.propagated_metal_cys_construct_indices
    }
}

struct ProjectedWindowAtomMasks {
    iface: FrameMask<pvault_core::types::ModelAtom>,
    ic_ss: FrameMask<pvault_core::types::ModelAtom>,
    topo: FrameMask<pvault_core::types::ModelAtom>,
    dipole: FrameMask<pvault_core::types::ModelAtom>,
}

fn project_window_atom_masks(
    proj: &AtomConstructProjection,
    shared: &CompositeWindowEvalShared<'_>,
    win_s0: usize,
    win_e0: usize,
) -> ProjectedWindowAtomMasks {
    let iface_slice = shared
        .spine
        .quaternary_interface_mask
        .as_bool_slice()
        .get(win_s0..win_e0)
        .unwrap_or(&[]);
    let ic_ss_slice = shared
        .spine
        .interchain_disulfide_mask
        .as_bool_slice()
        .get(win_s0..win_e0)
        .unwrap_or(&[]);
    ProjectedWindowAtomMasks {
        iface: proj.project_construct_mask_to_atoms(FrameMaskRef::new(iface_slice), false),
        ic_ss: proj.project_construct_mask_to_atoms(FrameMaskRef::new(ic_ss_slice), false),
        topo: proj.project_construct_mask_to_atoms(
            FrameMaskRef::new(&shared.full_topo_mask[win_s0..win_e0]),
            true,
        ),
        dipole: proj.project_construct_mask_to_atoms(
            FrameMaskRef::new(&shared.full_dipole_mask[win_s0..win_e0]),
            true,
        ),
    }
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    fn evaluate_single_composite_domain_window<'a>(
        self,
        dom: AdmittedDomainTemplate<'a>,
        shared: &CompositeWindowEvalShared<'_>,
        acc: &mut CompositeWindowAccumulators,
    ) -> EvaluatedDomainWindow<'a> {
        let win_s0 = dom.win_s0;
        let win_e0 = dom.win_e0;
        let win_slice = &shared.construct_residues[win_s0..win_e0];
        let p3d = dom.p3d.as_ref();
        let afdb_disorder = dom.afdb_disorder_3d.as_ref().map(Domain3dRef::as_ref);

        let propagated_metal_cys = self.merge_window_holo_cofactors(
            p3d,
            afdb_disorder,
            win_slice,
            win_s0,
            shared.parent_redox_ctx,
            acc,
        );

        let win_metal_prep = build_window_3d_metal_masks_and_atom_seq(
            p3d,
            win_slice,
            &dom.proj,
            &propagated_metal_cys,
        );
        let seq_for_audit = win_metal_prep
            .owned_atom_seq
            .as_deref()
            .unwrap_or(win_slice);
        let atom_masks = project_window_atom_masks(&dom.proj, shared, win_s0, win_e0);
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
                .is_some_and(pvault_core::types::StructureSource::is_experimental),
            &p3d.resolved_3d.bound_cofactors,
        );
        let (per_res, summary) = pvault_3d::compute_spatial_conservation_hse_sap_in::<
            pvault_core::types::ModelAtom,
        >(&pvault_3d::HseSapInput {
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
        });

        accumulate_window_cys_and_tail(&dom, shared, &per_res, acc);
        let win_comp =
            evaluate_window_domain_completeness(p3d, afdb_disorder, &dom.proj, win_slice);
        acc.domain_completeness = merge_domain_completeness(acc.domain_completeness, win_comp);
        let win_surf = dom.proj.project_surface_summary(summary, win_slice);
        let fold_authority = classify_effective_3d_fold_authority(p3d, afdb_disorder);
        acc.surf_acc
            .push_window_surface(win_surf, win_s0, dom.provenance.clone());
        EvaluatedDomainWindow {
            admitted: dom,
            per_res,
            atom_topo_mask,
            fold_authority,
        }
    }

    fn resolve_admitted_composite_domains<'a>(
        self,
        inp: &'a CompositeDomain3dInput<'a>,
        windows: &[(usize, usize)],
    ) -> Vec<AdmittedDomainTemplate<'a>> {
        let residues = inp.construct_slice.residues();
        let mut admitted = Vec::with_capacity(windows.len());
        for (&hit, &(win_s0, win_e0)) in inp.domain_cover.iter().zip(windows) {
            let win_len = win_e0.saturating_sub(win_s0);
            if win_len < MIN_COMPOSITE_DOMAIN_LEN {
                continue;
            }
            let win_slice = &residues[win_s0..win_e0];
            // Uniform domain-frame dual-track resolution across all `k >= 0` windows ensures
            // exact `A-linker-B` vs. `B-linker-A` permutation invariance, domain-frame
            // `INV-3D-TEMPLATE-TIER-RANK-1` tiering, and `INV-3D-DUAL-TRACK-DISORDER-2`
            // parallel AFDB disorder authority (`INV-W2A-COMPOSITE-3D-DUALTRACK-3`).
            let mut admitted_match = self.resolve_window_dual_track_match(
                win_slice,
                win_s0,
                win_e0,
                Some(hit.cluster_id),
                &[],
            );
            // Bounded `.p3d.p1d` structural fallback (`INV-W4A-9`): when a Pass-2 domain cluster
            // lacks a direct `.p3djoin` link or fails admission (e.g., polyubiquitin tandem-repeat
            // centroid vs. 76-aa Ubq), query `.p3d` sequence search once for this window.
            if admitted_match.is_none()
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
                admitted_match = self
                    .resolve_window_dual_track_match(win_slice, win_s0, win_e0, None, &p1d_hits);
            }
            if admitted_match.is_none()
                && let Some(primary) = inp.spine.pre_resolved_3d.as_deref()
                && !is_poly_unknown_template(primary)
                && let Some((proj, provenance)) =
                    evaluate_window_template_admission(primary, win_slice, win_s0, win_e0)
            {
                let afdb_disorder_3d = inp
                    .spine
                    .core
                    .afdb_disorder_track
                    .as_ref()
                    .and_then(|t| validate_window_fallback_afdb_disorder(t, win_slice));
                admitted_match = Some((
                    Domain3dRef::Borrowed(primary),
                    afdb_disorder_3d,
                    proj,
                    provenance,
                ));
            }
            let Some((p3d, afdb_disorder_3d, proj, provenance)) = admitted_match else {
                continue;
            };
            let cached_evo = inp
                .domain_evo_cache
                .iter()
                .find(|e| e.window == (win_s0, win_e0) && e.cluster_id == hit.cluster_id);
            admitted.push(AdmittedDomainTemplate {
                win_s0,
                win_e0,
                p3d,
                afdb_disorder_3d,
                proj,
                provenance,
                cached_evo,
            });
        }
        admitted
    }

    /// Evaluates composite per-domain `.p3d` projection when `domain_cover.len() > 1` and the
    /// primary template does not cover all `>= 30 aa` domain windows (`INV-D3-MULTIDOMAIN-3D-PROJECTION-4`).
    ///
    /// Returns `None` when single-template evaluation should proceed (single domain, explicit
    /// cluster selector, primary template covers all domains, `< 2` admitted templates, or
    /// combined mapped coverage `< 50%` / `< 30 aa`).
    pub(crate) fn try_evaluate_multidomain_composite_3d(
        self,
        inp: &CompositeDomain3dInput<'_>,
    ) -> Option<CompositeDomain3dOutcome> {
        if inp.domain_cover.len() < 2 || inp.query.cluster_selector.is_some() {
            return None;
        }
        let construct_residues = inp.construct_slice.residues();
        let construct_len = construct_residues.len();
        let windows = compute_domain_cover_windows(inp.domain_cover, construct_len);
        if primary_template_covers_all_windows(inp.spine, &windows) {
            return None;
        }

        let admitted = self.resolve_admitted_composite_domains(inp, &windows);
        if admitted.len() < 2 {
            return None;
        }
        let total_mapped: usize = admitted
            .iter()
            .map(|d| usize::from(d.provenance.mapped_residues))
            .sum();
        if total_mapped < MIN_COMPOSITE_DOMAIN_LEN || total_mapped * 2 < construct_len {
            return None;
        }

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
            bounds,
            parent_redox_ctx:
                crate::chain_eval::holo_propagate::SecretoryRedoxContext::from_has_signal_peptide(
                    parent_has_sp,
                ),
            collect_raw_tail: inp.active_crop.crop_applied
                && inp.query.intent != ConstructCompartmentIntent::Membrane
                && !inp.active_crop.has_any_transmembrane_span(),
        };

        // Initialize cofactor/pocket accumulators strictly empty so superseded full-construct
        // spine templates never leak into composite outcomes (`INV-W2A-COMPOSITE-3D-DUALTRACK-3`).
        let mut acc = CompositeWindowAccumulators {
            cofactor_pocket_mask: vec![false; construct_len],
            ..CompositeWindowAccumulators::default()
        };

        let evaluated_domains: Vec<EvaluatedDomainWindow<'_>> = admitted
            .into_iter()
            .map(|dom| self.evaluate_single_composite_domain_window(dom, &shared, &mut acc))
            .collect();

        acc.verified_3d_cofactors.sort_unstable();
        acc.verified_3d_cofactors.dedup();
        acc.verified_3d_cofactor_spans.sort_unstable();
        acc.verified_3d_cofactor_spans.dedup();
        let surface_audit = acc.surf_acc.finalize();
        acc.raw_tail_exposed_free_cysteines
            .sort_unstable_by_key(|c| c.residue_1based);

        let (pross_outcome, serp_outcome, rescue_meta) =
            evaluate_composite_rescue_tracks(&CompositeRescueEvalCtx {
                inp,
                construct_residues,
                evaluated_domains: &evaluated_domains,
                merged_cofactor_pocket_mask: &acc.cofactor_pocket_mask,
                raw_non_titratable_cys_masked: acc.raw_non_titratable_cys_masked,
                full_topo_mask: &full_topo_mask,
                surface_audit: &surface_audit,
                mpnn_models: self.mpnn_models(),
            });

        Some(CompositeDomain3dOutcome {
            surface_audit,
            domain_completeness: acc.domain_completeness,
            raw_non_titratable_cys_masked: acc.raw_non_titratable_cys_masked,
            cropped_non_titratable_cys_masked: acc.cropped_non_titratable_cys_masked,
            raw_tail_exposed_free_cysteines: acc.raw_tail_exposed_free_cysteines,
            raw_tail_buried_free_cysteines_count: acc.raw_tail_buried_free_cysteines_count,
            verified_3d_cofactors: acc.verified_3d_cofactors,
            verified_3d_cofactor_spans: acc.verified_3d_cofactor_spans,
            cofactor_pocket_mask: FrameMask::from_vec(acc.cofactor_pocket_mask),
            pross_outcome,
            serp_outcome,
            rescue_meta,
        })
    }
}

type CompositeRescueTrackTriple = (
    RescueTrackOutcome<pvault_3d::ProssRescueMutationDto, ProssRescueAbstention>,
    RescueTrackOutcome<pvault_3d::SerpPatchDto, SerpRescueAbstention>,
    Option<RescueReportMeta>,
);

struct CompositeRescueEvalCtx<'a> {
    inp: &'a CompositeDomain3dInput<'a>,
    construct_residues: &'a [Residue],
    evaluated_domains: &'a [EvaluatedDomainWindow<'a>],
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

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_domain(
        start: u16,
        end: u16,
        acc: &str,
        src: Option<StructureSource>,
        id_pct: u8,
        mapped: u16,
    ) -> ProjectedDomainTemplateDto {
        ProjectedDomainTemplateDto {
            query_span: ConstructSpan1::from_raw_1based(start, end).expect("span"),
            template_accession: acc.to_owned(),
            template_source: src,
            identity_pct: id_pct,
            mapped_residues: mapped,
        }
    }

    #[test]
    fn composite_surface_accumulator_selects_primary_template_deterministically() {
        // Larger mapped_residues wins; tie breaks by higher identity_pct, then lower start_1based.
        let dom_a = mk_domain(1, 120, "2LZM_A", Some(StructureSource::WwPdb), 92, 110);
        let dom_b = mk_domain(130, 260, "1EMA_A", Some(StructureSource::WwPdb), 98, 110);
        let dom_c = mk_domain(
            270,
            340,
            "AF_DOM3",
            Some(StructureSource::AfdbSwissProt),
            99,
            65,
        );

        let mut acc1 = CompositeSurfaceAccumulator::default();
        acc1.push_window_surface(ChainSurfaceAuditDto::default(), 0, dom_a.clone());
        acc1.push_window_surface(ChainSurfaceAuditDto::default(), 129, dom_b.clone());
        acc1.push_window_surface(ChainSurfaceAuditDto::default(), 269, dom_c.clone());
        let surf1 = acc1.finalize();

        let mut acc2 = CompositeSurfaceAccumulator::default();
        acc2.push_window_surface(ChainSurfaceAuditDto::default(), 269, dom_c);
        acc2.push_window_surface(ChainSurfaceAuditDto::default(), 129, dom_b);
        acc2.push_window_surface(ChainSurfaceAuditDto::default(), 0, dom_a);
        let surf2 = acc2.finalize();

        assert_eq!(surf1.template_accession.as_deref(), Some("1EMA_A"));
        assert_eq!(surf1.template_source, Some(StructureSource::WwPdb));
        assert_eq!(surf2.template_accession, surf1.template_accession);
        assert_eq!(surf2.template_source, surf1.template_source);

        // Unknown sentinels map cleanly to None (0 B omitted on wire).
        let mut acc_unk = CompositeSurfaceAccumulator::default();
        acc_unk.push_window_surface(
            ChainSurfaceAuditDto::default(),
            0,
            mk_domain(1, 80, "unknown", None, 80, 75),
        );
        let surf_unk = acc_unk.finalize();
        assert_eq!(surf_unk.template_accession, None);
        assert_eq!(surf_unk.template_source, None);
    }
}
