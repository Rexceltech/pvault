//! Effective-SP 3D TM Corroboration & Homolog TM Refutation (`pvault_audit::chain_eval::spine::tm_homolog`).
//!
//! Uses `pvault_core::biophysics::compute_soluble_core_crop_with_request` strictly as an internal
//! read-only 1D `topology_spans` (Hessa/Kyte-Doolittle TM, SP, coiled-coil) extractor so 1D TM
//! segmentation stays in SSOT lockstep with `pvault-core`, while NEVER applying crop cuts or
//! emitting `SolubleCoreCropDto` / `post_crop` / `oligomer_state` on any wire surface.

use super::tm_3d_bayes::{
    Tm3dChainEvalCache, apply_3d_tm_corroboration_and_globular_filter,
    classify_tm_helix_3d_slab_evidence, rebuild_topology_with_3d_tms,
};
use crate::chain_eval::PrecomputedChainSpine;
use crate::surface_and_rescue::{Tm3dRefutationOutcome, collect_non_signal_tm_spans};
use pvault_core::biophysics::{
    BiophysicsSummaryDto, ConstructCompartmentIntent, SignalPeptideOverride, SolubleCoreCropDto,
    SolubleCoreCropRequest, TopologySpanDto, TopologySpanKind,
    compute_soluble_core_crop_with_request, count_tm_helices_19_with_sp,
};
use pvault_core::types::{
    PolypeptideSlice, Residue, SeqId, TOPOLOGY_TM_SENTINEL, unpack_topology_sp, unpack_topology_tm,
};
use pvault_query::reader::search::TransitiveClusterHit;
use pvault_storage::backend::VaultStorage;

fn rebuild_spine_topology_for_effective_sp(
    construct_slice: PolypeptideSlice<'_>,
    spine: &PrecomputedChainSpine,
    effective_sp_override: SignalPeptideOverride,
) -> (SolubleCoreCropDto, Tm3dRefutationOutcome) {
    if let (Some(primary_track), _) = spine.tm_3d_tracks() {
        let p3d_ctx = primary_track.p3d_ctx;
        let gap_runs = p3d_ctx.resolved_3d.ensemble.state0.gap_runs.as_slice();
        return crate::surface_and_rescue::build_spine_crop_with_3d_tm_guard(
            construct_slice,
            &spine.core.anchors,
            (&p3d_ctx.atoms0, gap_runs),
            primary_track.proj,
            (&spine.core.membrane_slabs_3d, Some(primary_track)),
            effective_sp_override,
        );
    }
    let mut req = SolubleCoreCropRequest::new(construct_slice)
        .with_anchors(&spine.core.anchors)
        .with_sp_override(effective_sp_override);
    if spine.core.tm_refutation == Tm3dRefutationOutcome::All {
        req = req.ignoring_tm();
    }
    let topo = compute_soluble_core_crop_with_request(&req);
    (topo, spine.core.tm_refutation)
}

pub(in crate::chain_eval) struct InitialTopologyTmSpec<'a, 's> {
    pub(in crate::chain_eval) construct_slice: PolypeptideSlice<'a>,
    pub(in crate::chain_eval) intent: ConstructCompartmentIntent,
    pub(in crate::chain_eval) effective_sp_override: SignalPeptideOverride,
    pub(in crate::chain_eval) top_hit: Option<&'a TransitiveClusterHit>,
    pub(in crate::chain_eval) pre_domak_pdom: &'a crate::linkers_orthologs::PreDomakPdomResult,
    pub(in crate::chain_eval) compartment_hints: &'a [String],
    pub(in crate::chain_eval) spine: &'s PrecomputedChainSpine,
}

pub(in crate::chain_eval) struct InitialTopologyTmResolution<'s> {
    /// Internal read-only 1D/3D-corroborated or `PVTOPO01 v2 + RM-177` hybrid topology carrier.
    pub(in crate::chain_eval) topology: SolubleCoreCropDto,
    pub(in crate::chain_eval) rescued_tm_spans: Vec<pvault_core::types::ConstructSpan1>,
    pub(in crate::chain_eval) tm_3d_cache: Option<Tm3dChainEvalCache<'s>>,
    /// Hybrid β-barrel OMP authority (`true` whenever `RM-177` 3D slab OR unrefuted `PVTOPO01 v2`
    /// `BetaOmp` detects an outer-membrane β-barrel, including 0-3D proteins).
    pub(in crate::chain_eval) has_omp_beta_barrel: bool,
}

struct HomologTmRefuteSpec<'a, 's> {
    residues: &'a [Residue],
    tm_spans: &'a [TopologySpanDto],
    rescued_tm_spans: &'a [pvault_core::types::ConstructSpan1],
    top_hit: &'a TransitiveClusterHit,
    compartment_hints: &'a [String],
    spine: &'s PrecomputedChainSpine,
}

#[inline]
fn tm_span_covered_by_hit(
    tm_span: TopologySpanDto,
    hit_span: pvault_core::types::ConstructSpan1,
) -> bool {
    let ts = tm_span.span.start_1based();
    let te = tm_span.span.end_1based();
    let hs = hit_span.start_1based();
    let he = hit_span.end_1based();
    let ov_s = ts.max(hs);
    let ov_e = te.min(he);
    if ov_e < ov_s {
        return false;
    }
    let overlap = usize::from(ov_e - ov_s) + 1;
    let span_len = usize::from(te.saturating_sub(ts)) + 1;
    overlap.saturating_mul(10) >= span_len.saturating_mul(7)
}

fn resolve_pvtopo_initial_topology<'s>(
    spec: &InitialTopologyTmSpec<'_, 's>,
    pvtopo: &crate::chain_eval::pvtopo::PvTopoSpineCache,
    bio: &mut BiophysicsSummaryDto,
) -> InitialTopologyTmResolution<'s> {
    let mut topology = compute_soluble_core_crop_with_request(
        &SolubleCoreCropRequest::new(spec.construct_slice)
            .with_anchors(&spec.spine.core.anchors)
            .with_sp_override(spec.effective_sp_override)
            .with_intent(spec.intent),
    );
    if topology.signal_peptide_cleavage_pos.is_some() {
        bio.has_signal_peptide = true;
    }
    let hybrid = crate::chain_eval::pvtopo::evaluate_pvtopo_rm177_hybrid(
        spec.construct_slice.residues(),
        pvtopo,
        spec.pre_domak_pdom,
        spec.spine,
    );
    crate::chain_eval::pvtopo::apply_pvtopo_hybrid_to_topology(&hybrid, &mut topology, bio);
    InitialTopologyTmResolution {
        topology,
        rescued_tm_spans: hybrid.rescued_3d_tm_spans,
        tm_3d_cache: hybrid.tm_3d_cache,
        has_omp_beta_barrel: hybrid.has_omp_beta_barrel,
    }
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    pub(in crate::chain_eval) fn resolve_initial_topology_and_tm_refutation<'s>(
        self,
        spec: &InitialTopologyTmSpec<'_, 's>,
        bio: &mut BiophysicsSummaryDto,
    ) -> InitialTopologyTmResolution<'s> {
        let construct_slice = spec.construct_slice;
        let intent = spec.intent;
        let effective_sp_override = spec.effective_sp_override;
        let spine = spec.spine;

        // INV-TOPO-SINGLE-PASS-SPINE-1: Whenever `PVTOPO01 v2` ran on the spine, bypass the legacy
        // 1D `Tm3dRefutationOutcome::All` short-circuit and govern TM/OMP spans directly via the
        // interval-scoped `PVTOPO01 v2 + RM-177` 3D slab hybrid (including 0-3D β-barrel OMPs).
        if let Some(pvtopo) = spine.pvtopo.as_ref() {
            return resolve_pvtopo_initial_topology(spec, pvtopo, bio);
        }

        let has_omp_beta_barrel = spine.core.membrane_slabs_3d.has_omp_beta_barrel_3d;
        if intent == ConstructCompartmentIntent::Membrane {
            let mut topology = compute_soluble_core_crop_with_request(
                &SolubleCoreCropRequest::new(construct_slice)
                    .with_anchors(&spine.core.anchors)
                    .with_sp_override(effective_sp_override)
                    .with_intent(intent),
            );
            if topology.signal_peptide_cleavage_pos.is_some() {
                bio.has_signal_peptide = true;
            }
            let (rescued_tm_spans, tm_3d_cache) = apply_3d_tm_corroboration_and_globular_filter(
                construct_slice,
                intent,
                effective_sp_override,
                spec.pre_domak_pdom,
                spine,
                &mut topology,
                bio,
            );
            return InitialTopologyTmResolution {
                topology,
                rescued_tm_spans,
                tm_3d_cache,
                has_omp_beta_barrel,
            };
        }
        let (mut topology, base_tm_refutation) = if effective_sp_override == spine.core.sp_override
        {
            (
                spine.core.soluble_core_crop.clone(),
                spine.core.tm_refutation,
            )
        } else {
            rebuild_spine_topology_for_effective_sp(construct_slice, spine, effective_sp_override)
        };
        if topology.signal_peptide_cleavage_pos.is_some() {
            bio.has_signal_peptide = true;
        }
        match base_tm_refutation {
            Tm3dRefutationOutcome::All => {
                bio.tm_helices = 0;
                return InitialTopologyTmResolution {
                    topology,
                    rescued_tm_spans: Vec::new(),
                    tm_3d_cache: None,
                    has_omp_beta_barrel,
                };
            }
            Tm3dRefutationOutcome::Partial => {
                let tm_count = topology
                    .topology_spans
                    .iter()
                    .filter(|s| s.kind == TopologySpanKind::TransmembraneHelix)
                    .count();
                bio.tm_helices = u8::try_from(tm_count).unwrap_or(u8::MAX);
            }
            Tm3dRefutationOutcome::None => {}
        }
        let (rescued_tm_spans, mut tm_3d_cache) = apply_3d_tm_corroboration_and_globular_filter(
            construct_slice,
            intent,
            effective_sp_override,
            spec.pre_domak_pdom,
            spine,
            &mut topology,
            bio,
        );
        if self.apply_homolog_tm_refutation_to_topology(
            spec,
            &rescued_tm_spans,
            &mut tm_3d_cache,
            &mut topology,
            bio,
        ) {
            return InitialTopologyTmResolution {
                topology,
                rescued_tm_spans: Vec::new(),
                tm_3d_cache: None,
                has_omp_beta_barrel,
            };
        }
        InitialTopologyTmResolution {
            topology,
            rescued_tm_spans,
            tm_3d_cache,
            has_omp_beta_barrel,
        }
    }

    fn apply_homolog_tm_refutation_to_topology<'s>(
        self,
        spec: &InitialTopologyTmSpec<'_, 's>,
        rescued_tm_spans: &[pvault_core::types::ConstructSpan1],
        tm_3d_cache: &mut Option<Tm3dChainEvalCache<'s>>,
        topology: &mut SolubleCoreCropDto,
        bio: &mut BiophysicsSummaryDto,
    ) -> bool {
        let mut candidate_tms = collect_non_signal_tm_spans(topology);
        let Some(hit) = (!candidate_tms.is_empty() && !bio.has_signal_peptide)
            .then_some(spec.top_hit)
            .flatten()
        else {
            return false;
        };
        candidate_tms.sort_by_key(|s| (s.span.start_1based(), s.span.end_1based()));
        let Some(kept) = self.refute_internal_tm_spans_by_homologs(
            &HomologTmRefuteSpec {
                residues: spec.construct_slice.residues(),
                tm_spans: &candidate_tms,
                rescued_tm_spans,
                top_hit: hit,
                compartment_hints: spec.compartment_hints,
                spine: spec.spine,
            },
            tm_3d_cache,
        ) else {
            return false;
        };
        *tm_3d_cache = None;
        if kept.is_empty() {
            *topology = compute_soluble_core_crop_with_request(
                &SolubleCoreCropRequest::new(spec.construct_slice)
                    .with_anchors(&spec.spine.core.anchors)
                    .with_sp_override(spec.effective_sp_override)
                    .ignoring_tm(),
            );
            bio.tm_helices = 0;
            return true;
        }
        *topology = rebuild_topology_with_3d_tms(
            spec.construct_slice,
            &spec.spine.core.anchors,
            spec.effective_sp_override,
            spec.intent,
            &kept,
        );
        bio.tm_helices = u8::try_from(kept.len()).unwrap_or(u8::MAX);
        false
    }

    fn cluster_has_zero_tm_homolog_consensus(
        self,
        residues: &[Residue],
        hit: &TransitiveClusterHit,
        compartment_hints: &[String],
    ) -> bool {
        let curated_sp = self.reader().has_curated_signal_peptide();
        let view = self.reader().index_view();
        let soa_opt = view.soa_biophys();
        let range = view.cluster_seq_id_range(hit.cluster_id);
        let mut cluster_cache = None;
        let mut scratch = Vec::new();
        let mut decoded = 0usize;
        let mut zero_tm = 0usize;
        let mut curated_zero_tm = 0usize;
        for raw_sid in range.take(24) {
            let Some(sid) = SeqId::new(raw_sid) else {
                continue;
            };
            if self
                .reader()
                .decode_sequence_with_cluster_cache(sid, &mut cluster_cache, &mut scratch)
                .is_err()
                || scratch == residues
                || scratch.len().saturating_mul(10) < residues.len().saturating_mul(7)
            {
                continue;
            }
            decoded += 1;
            let (tm_helices, is_curated_tm) = if curated_sp && let Some(ref soa) = soa_opt {
                let raw = soa.raw_seq_biophys(raw_sid as usize);
                let stored_tm = unpack_topology_tm(raw.topology_q);
                if stored_tm < TOPOLOGY_TM_SENTINEL {
                    (stored_tm, true)
                } else {
                    let termini = self.reader().seq_termini_at(sid);
                    (
                        count_tm_helices_19_with_sp(
                            PolypeptideSlice::with_termini(&scratch, termini),
                            SignalPeptideOverride::curated_flag(unpack_topology_sp(raw.topology_q)),
                        ),
                        false,
                    )
                }
            } else {
                let termini = self.reader().seq_termini_at(sid);
                (
                    count_tm_helices_19_with_sp(
                        PolypeptideSlice::with_termini(&scratch, termini),
                        SignalPeptideOverride::Predicted,
                    ),
                    false,
                )
            };
            if tm_helices == 0 {
                zero_tm += 1;
                if is_curated_tm {
                    curated_zero_tm += 1;
                }
            }
            if decoded >= 8 {
                break;
            }
        }
        if decoded >= 3 && zero_tm.saturating_mul(4) >= decoded.saturating_mul(3) {
            return true;
        }
        curated_sp
            && decoded >= 1
            && curated_zero_tm == decoded
            && matches!(
                crate::linkers_orthologs::CompartmentHintClass::classify(compartment_hints),
                crate::linkers_orthologs::CompartmentHintClass::PureCytoplasmic
                    | crate::linkers_orthologs::CompartmentHintClass::PureIntracellularOrganelle
            )
    }

    fn refute_internal_tm_spans_by_homologs<'s>(
        self,
        spec: &HomologTmRefuteSpec<'_, 's>,
        tm_3d_cache: &mut Option<Tm3dChainEvalCache<'s>>,
    ) -> Option<Vec<TopologySpanDto>> {
        if spec.top_hit.pct_id_aligned < 35 || spec.top_hit.cov_query < 70 {
            return None;
        }
        let seq_len = spec.residues.len();
        let mut eligible = Vec::with_capacity(spec.tm_spans.len());
        let mut eligible_count = 0usize;
        for (i, &span) in spec.tm_spans.iter().enumerate() {
            let tm_s = span.span.start_1based();
            let tm_e = span.span.end_1based();
            let is_internal = tm_s > 35 && usize::from(tm_e).saturating_add(15) < seq_len;
            let is_borderline = span.peak_score < 2.50;
            let is_covered = tm_span_covered_by_hit(span, spec.top_hit.query_span);
            let can_refute = if is_internal && is_borderline && is_covered {
                let cache = Tm3dChainEvalCache::ensure_for_spans(
                    tm_3d_cache,
                    spec.residues,
                    spec.tm_spans,
                    spec.spine,
                );
                !classify_tm_helix_3d_slab_evidence(i, spec.rescued_tm_spans, cache)
                    .is_corroborated()
            } else {
                false
            };
            eligible.push(can_refute);
            if can_refute {
                eligible_count += 1;
            }
        }
        if eligible_count == 0 {
            return None;
        }
        let ineligible_count = spec.tm_spans.len().saturating_sub(eligible_count);
        if spec.tm_spans.len() >= 3 && ineligible_count >= 2 {
            return None;
        }
        if !self.cluster_has_zero_tm_homolog_consensus(
            spec.residues,
            spec.top_hit,
            spec.compartment_hints,
        ) {
            return None;
        }
        let kept: Vec<TopologySpanDto> = spec
            .tm_spans
            .iter()
            .zip(eligible)
            .filter_map(|(&span, refuted)| (!refuted).then_some(span))
            .collect();
        Some(kept)
    }
}
