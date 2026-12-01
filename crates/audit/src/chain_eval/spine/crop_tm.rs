//! Type-I Intent-Oriented Soluble Core Cropping, Effective-SP Crop Rebuild, & Homolog TM Refutation.

use super::tm_3d_bayes::{
    Tm3dChainEvalCache, apply_3d_tm_corroboration_and_globular_filter,
    classify_tm_helix_3d_slab_evidence,
};
use crate::chain_eval::PrecomputedChainSpine;
use crate::surface_and_rescue::{Tm3dRefutationOutcome, collect_non_signal_tm_spans};
use pvault_core::biophysics::{
    BiophysicsSummaryDto, ConstructCompartmentIntent, SignalPeptideOverride, SolubleCoreCropDto,
    SolubleCoreCropRequest, TmSpanOverride, TopologySpanDto, TopologySpanKind,
    compute_soluble_core_crop_ignoring_tm_with_sp,
    compute_soluble_core_crop_with_anchors_sp_and_intent, compute_soluble_core_crop_with_request,
    count_tm_helices_19_with_sp,
};
use pvault_core::types::{
    PolypeptideSlice, Residue, SeqId, TOPOLOGY_TM_SENTINEL, unpack_topology_sp, unpack_topology_tm,
};
use pvault_query::reader::search::TransitiveClusterHit;
use pvault_storage::backend::VaultStorage;

/// Applies intent-oriented Type-I (`SP + 1 TM`) soluble core cropping
/// (`INV-D2-TYPE1-CROP-ORIENTATION-9`, `INV-S3B-COMPARTMENT-TOPOLOGY-3`):
/// - Strictly gated on an active `SignalPeptide` span in `crop.topology_spans` so retracted
///   predicted-SP single-TM chains (e.g., Type-IV tail-anchored proteins) never enter Type-I logic.
/// - `Secreted` targets the pre-TM1 ectodomain.
/// - `Cytosolic` targets the post-TM1 intracellular domain when folded (`>= 40 aa`), anchoring
///   3D-confirmed folded intracellular cores (`CoreAnchorKind::Folded3dCore`) against false 1D IDR
///   overlap, and deterministically abstaining (`SolubleCropAbstentionReason::NoFoldedCytosolicCore`,
///   uncropped full-length `recommended_span`) instead of leaking the pre-TM1 ectodomain when the
///   intracellular tail is short or disordered (e.g., `DAG1_HUMAN`).
fn apply_type1_intent_oriented_crop(
    construct_slice: PolypeptideSlice<'_>,
    intent: ConstructCompartmentIntent,
    effective_sp_override: SignalPeptideOverride,
    spine: &PrecomputedChainSpine,
    crop: &mut SolubleCoreCropDto,
) -> Option<crate::chain_eval::SolubleCropAbstentionReason> {
    let has_active_sp = matches!(
        effective_sp_override,
        SignalPeptideOverride::Curated {
            has_signal_peptide: true,
            ..
        }
    ) || crop
        .topology_spans
        .iter()
        .any(|s| s.kind == TopologySpanKind::SignalPeptide);
    if !has_active_sp {
        return None;
    }
    let tm1_span = crop
        .topology_spans
        .iter()
        .find(|s| s.kind == TopologySpanKind::TransmembraneHelix)
        .map(|s| s.span)?;
    let seq_len_u16 = u16::try_from(construct_slice.len()).unwrap_or(u16::MAX);
    let mut anchors_with_3d_ic: Option<Vec<pvault_core::biophysics::ProtectedCoreAnchor>> = None;
    match intent {
        ConstructCompartmentIntent::Secreted => {}
        ConstructCompartmentIntent::Cytosolic => {
            let intra_start_1b = tm1_span.end_1based().saturating_add(1);
            let fold_3d = spine.disorder_track().map_or(
                crate::crop_3d::Type1Intracellular3dFold::Insufficient3dCoverage,
                |track| {
                    crate::crop_3d::resolve_folded_3d_intracellular_core_span(
                        track,
                        construct_slice.len(),
                        intra_start_1b,
                        &spine.core.anchors,
                    )
                },
            );
            match fold_3d {
                crate::crop_3d::Type1Intracellular3dFold::DisorderedOrShortTail => {
                    crop.recommended_span =
                        pvault_core::types::ConstructSpan1::from_raw_1based(1, seq_len_u16);
                    crop.crop_applied = false;
                    crop.trimmed_n_term_residues = 0;
                    crop.trimmed_c_term_residues = 0;
                    crop.rationale.clear();
                    crop.rationale.push(
                        "Type I single-pass transmembrane receptor post-TM1 intracellular tail is disordered or < 40 aa in 3D; cytosolic cropping abstained (use Secreted intent for ectodomain or Membrane intent)".to_owned(),
                    );
                    return Some(
                        crate::chain_eval::SolubleCropAbstentionReason::NoFoldedCytosolicCore,
                    );
                }
                crate::crop_3d::Type1Intracellular3dFold::FoldedCore(ic_span) => {
                    let mut v = spine.core.anchors.clone();
                    v.push(
                        pvault_core::biophysics::ProtectedCoreAnchor::folded_3d_core(
                            ic_span.start_1based(),
                            ic_span.end_1based(),
                            seq_len_u16,
                        ),
                    );
                    anchors_with_3d_ic = Some(v);
                }
                crate::crop_3d::Type1Intracellular3dFold::Insufficient3dCoverage => {}
            }
        }
        ConstructCompartmentIntent::Membrane => return None,
    }
    let existing_tms: Vec<TopologySpanDto> = crop
        .topology_spans
        .iter()
        .copied()
        .filter(|s| s.kind == TopologySpanKind::TransmembraneHelix)
        .collect();
    let anchors_ref = anchors_with_3d_ic.as_deref().unwrap_or(&spine.core.anchors);
    *crop = compute_soluble_core_crop_with_request(&SolubleCoreCropRequest {
        slice: construct_slice,
        explicit_anchors: anchors_ref,
        sp_override: effective_sp_override,
        intent,
        tm_override: TmSpanOverride::Corroborated3d(&existing_tms),
    });
    if let Some(track) = spine.disorder_track() {
        crate::crop_3d::subtract_3d_modeled_structured_from_idr_spans(
            crop,
            construct_slice.len(),
            track,
            anchors_ref,
            None,
        );
    }
    if intent == ConstructCompartmentIntent::Cytosolic && !crop.crop_applied {
        Some(crate::chain_eval::SolubleCropAbstentionReason::NoFoldedCytosolicCore)
    } else {
        None
    }
}

fn rebuild_spine_crop_for_effective_sp(
    construct_slice: PolypeptideSlice<'_>,
    spine: &PrecomputedChainSpine,
    effective_sp_override: SignalPeptideOverride,
) -> (SolubleCoreCropDto, Tm3dRefutationOutcome) {
    if let (Some(p3d_ctx), Some(proj)) = (
        spine.pre_resolved_3d.as_deref(),
        spine.core.projection.as_ref(),
    ) {
        let gap_runs = p3d_ctx.resolved_3d.ensemble.state0.gap_runs.as_slice();
        let primary_track = crate::crop_3d::Tm3dTemplateTrack { p3d_ctx, proj };
        let (mut crop, tm_refutation) =
            crate::surface_and_rescue::build_spine_crop_with_3d_tm_guard(
                construct_slice,
                &spine.core.anchors,
                (&p3d_ctx.atoms0, gap_runs),
                proj,
                (&spine.core.membrane_slabs_3d, Some(primary_track)),
                effective_sp_override,
            );
        if let Some(track) = spine.disorder_track() {
            crate::crop_3d::subtract_3d_modeled_structured_from_idr_spans(
                &mut crop,
                construct_slice.len(),
                track,
                &spine.core.anchors,
                None,
            );
        }
        return (crop, tm_refutation);
    }
    let crop = if spine.core.tm_refutation == Tm3dRefutationOutcome::All {
        compute_soluble_core_crop_ignoring_tm_with_sp(
            construct_slice,
            &spine.core.anchors,
            effective_sp_override,
        )
    } else {
        pvault_core::biophysics::compute_soluble_core_crop_with_anchors_and_sp(
            construct_slice,
            &spine.core.anchors,
            effective_sp_override,
        )
    };
    (crop, spine.core.tm_refutation)
}

pub(in crate::chain_eval) struct InitialCropTmSpec<'a> {
    pub(in crate::chain_eval) construct_slice: PolypeptideSlice<'a>,
    pub(in crate::chain_eval) intent: ConstructCompartmentIntent,
    pub(in crate::chain_eval) effective_sp_override: SignalPeptideOverride,
    pub(in crate::chain_eval) top_hit: Option<&'a TransitiveClusterHit>,
    pub(in crate::chain_eval) pre_domak_pdom: &'a crate::linkers_orthologs::PreDomakPdomResult,
    pub(in crate::chain_eval) compartment_hints: &'a [String],
    pub(in crate::chain_eval) spine: &'a PrecomputedChainSpine,
}

pub(in crate::chain_eval) struct InitialCropTmResolution {
    pub(in crate::chain_eval) crop: SolubleCoreCropDto,
    pub(in crate::chain_eval) pre_abstention_reason:
        Option<crate::chain_eval::SolubleCropAbstentionReason>,
    pub(in crate::chain_eval) rescued_tm_spans: Vec<pvault_core::types::ConstructSpan1>,
}

struct HomologTmRefuteSpec<'a> {
    residues: &'a [Residue],
    tm_spans: &'a [pvault_core::biophysics::TopologySpanDto],
    rescued_tm_spans: &'a [pvault_core::types::ConstructSpan1],
    top_hit: &'a TransitiveClusterHit,
    compartment_hints: &'a [String],
    spine: &'a PrecomputedChainSpine,
}

#[inline]
fn tm_span_covered_by_hit(
    tm_span: pvault_core::biophysics::TopologySpanDto,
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

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    pub(in crate::chain_eval) fn resolve_initial_crop_and_tm_refutation(
        self,
        spec: &InitialCropTmSpec<'_>,
        bio: &mut BiophysicsSummaryDto,
    ) -> InitialCropTmResolution {
        let construct_slice = spec.construct_slice;
        let intent = spec.intent;
        let effective_sp_override = spec.effective_sp_override;
        let spine = spec.spine;
        if intent == ConstructCompartmentIntent::Membrane {
            let mut crop = compute_soluble_core_crop_with_anchors_sp_and_intent(
                construct_slice,
                &spine.core.anchors,
                effective_sp_override,
                intent,
            );
            if crop.signal_peptide_cleavage_pos.is_some() {
                bio.has_signal_peptide = true;
            }
            let rescued_tm_spans = apply_3d_tm_corroboration_and_globular_filter(
                construct_slice,
                intent,
                effective_sp_override,
                spec.pre_domak_pdom,
                spine,
                &mut crop,
                bio,
            );
            return InitialCropTmResolution {
                crop,
                pre_abstention_reason: None,
                rescued_tm_spans,
            };
        }
        // INV-W0-2: when upstream `.pdom`/3D SP retraction overrides `spine.core.sp_override`,
        // rebuild with full 3D TM-guard and 3D structured-IDR subtraction parity.
        let (mut crop, base_tm_refutation) = if effective_sp_override == spine.core.sp_override {
            (
                spine.core.soluble_core_crop.clone(),
                spine.core.tm_refutation,
            )
        } else {
            rebuild_spine_crop_for_effective_sp(construct_slice, spine, effective_sp_override)
        };
        if crop.signal_peptide_cleavage_pos.is_some() {
            bio.has_signal_peptide = true;
        }
        match base_tm_refutation {
            Tm3dRefutationOutcome::All => {
                bio.tm_helices = 0;
                return InitialCropTmResolution {
                    crop,
                    pre_abstention_reason: None,
                    rescued_tm_spans: Vec::new(),
                };
            }
            Tm3dRefutationOutcome::Partial => {
                let tm_count = crop
                    .topology_spans
                    .iter()
                    .filter(|s| s.kind == TopologySpanKind::TransmembraneHelix)
                    .count();
                bio.tm_helices = u8::try_from(tm_count).unwrap_or(u8::MAX);
            }
            Tm3dRefutationOutcome::None => {}
        }
        let rescued_tm_spans = apply_3d_tm_corroboration_and_globular_filter(
            construct_slice,
            intent,
            effective_sp_override,
            spec.pre_domak_pdom,
            spine,
            &mut crop,
            bio,
        );
        let mut pre_abstention = None;
        if bio.has_signal_peptide && bio.tm_helices == 1 {
            pre_abstention = apply_type1_intent_oriented_crop(
                construct_slice,
                intent,
                effective_sp_override,
                spine,
                &mut crop,
            );
        }
        if self.apply_homolog_tm_refutation_to_crop(spec, &rescued_tm_spans, &mut crop, bio) {
            return InitialCropTmResolution {
                crop,
                pre_abstention_reason: None,
                rescued_tm_spans: Vec::new(),
            };
        }
        InitialCropTmResolution {
            crop,
            pre_abstention_reason: pre_abstention,
            rescued_tm_spans,
        }
    }

    /// Applies per-span homolog TM refutation to `crop` and synchronizes `bio.tm_helices`.
    /// Returns `true` iff all candidate TM spans were refuted (`bio.tm_helices == 0`).
    fn apply_homolog_tm_refutation_to_crop(
        self,
        spec: &InitialCropTmSpec<'_>,
        rescued_tm_spans: &[pvault_core::types::ConstructSpan1],
        crop: &mut SolubleCoreCropDto,
        bio: &mut BiophysicsSummaryDto,
    ) -> bool {
        let candidate_tms = collect_non_signal_tm_spans(crop);
        let Some(hit) = (!candidate_tms.is_empty() && !bio.has_signal_peptide)
            .then_some(spec.top_hit)
            .flatten()
        else {
            return false;
        };
        let Some(kept) = self.refute_internal_tm_spans_by_homologs(&HomologTmRefuteSpec {
            residues: spec.construct_slice.residues(),
            tm_spans: &candidate_tms,
            rescued_tm_spans,
            top_hit: hit,
            compartment_hints: spec.compartment_hints,
            spine: spec.spine,
        }) else {
            return false;
        };
        if kept.is_empty() {
            *crop = compute_soluble_core_crop_ignoring_tm_with_sp(
                spec.construct_slice,
                &spec.spine.core.anchors,
                spec.effective_sp_override,
            );
            bio.tm_helices = 0;
            return true;
        }
        *crop = compute_soluble_core_crop_with_request(&SolubleCoreCropRequest {
            slice: spec.construct_slice,
            explicit_anchors: &spec.spine.core.anchors,
            sp_override: spec.effective_sp_override,
            intent: spec.intent,
            tm_override: TmSpanOverride::Corroborated3d(&kept),
        });
        if let Some(track) = spec.spine.disorder_track() {
            crate::crop_3d::subtract_3d_modeled_structured_from_idr_spans(
                crop,
                spec.construct_slice.len(),
                track,
                &spec.spine.core.anchors,
                None,
            );
        }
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
        // Curated Swiss-Prot pure-intracellular ortholog corroboration (e.g. Huntingtin P42858
        // backed by 0-TM Takifugu ortholog P51112 in a small curated cluster).
        curated_sp
            && decoded >= 1
            && curated_zero_tm == decoded
            && matches!(
                crate::linkers_orthologs::CompartmentHintClass::classify(compartment_hints),
                crate::linkers_orthologs::CompartmentHintClass::PureCytoplasmic
                    | crate::linkers_orthologs::CompartmentHintClass::PureIntracellularOrganelle
            )
    }

    fn refute_internal_tm_spans_by_homologs(
        self,
        spec: &HomologTmRefuteSpec<'_>,
    ) -> Option<Vec<pvault_core::biophysics::TopologySpanDto>> {
        use pvault_core::biophysics::Tm3dSlabEvidence;

        if spec.top_hit.pct_id_aligned < 35 || spec.top_hit.cov_query < 70 {
            return None;
        }
        let seq_len = spec.residues.len();
        let tm_3d_cache = Tm3dChainEvalCache::build(spec.residues, spec.tm_spans, spec.spine);
        let mut eligible = Vec::with_capacity(spec.tm_spans.len());
        let mut eligible_count = 0usize;
        for (i, &span) in spec.tm_spans.iter().enumerate() {
            let tm_s = span.span.start_1based();
            let tm_e = span.span.end_1based();
            let is_internal = tm_s > 35 && usize::from(tm_e).saturating_add(15) < seq_len;
            let is_borderline = span.peak_score < 2.50;
            let is_covered = tm_span_covered_by_hit(span, spec.top_hit.query_span);
            let is_bundle_corroborated =
                classify_tm_helix_3d_slab_evidence(i, spec.rescued_tm_spans, &tm_3d_cache)
                    == Tm3dSlabEvidence::CorroboratedByBundleSlab;
            let can_refute = is_internal && is_borderline && is_covered && !is_bundle_corroborated;
            eligible.push(can_refute);
            if can_refute {
                eligible_count += 1;
            }
        }
        if eligible_count == 0 {
            return None;
        }
        let ineligible_count = spec.tm_spans.len().saturating_sub(eligible_count);
        // Multi-pass membrane safety cap: abstain when >= 3 TM spans include >= 2 strong/terminal/3D-bundle helices.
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
        let kept: Vec<pvault_core::biophysics::TopologySpanDto> = spec
            .tm_spans
            .iter()
            .zip(eligible)
            .filter_map(|(&span, refuted)| (!refuted).then_some(span))
            .collect();
        Some(kept)
    }
}
