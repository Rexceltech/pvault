//! Conditioning-Keyed Per-Chain `ProteinMPNN` / `SolubleMPNN` Inference Cache & Audit Helpers
//! (`pvault_audit::chain_eval::mpnn`, `INV-MPNN-WAVE2-BOUNDED-MEM-3`,
//! `INV-MPNN-WAVE2-ENSEMBLE-MATH-4`).

use super::outcomes::{FitnessEvalOutcome, ReferenceAnchor};
use pvault_3d::dssp::compute_dssp_secondary_structure_with_gaps;
use pvault_3d::hse::{
    SiteFusionTrackInput, build_site_fusion_reliability_track,
    overlay_conserved_surface_patch_onto_reliability,
};
use pvault_3d::mpnn::{
    MAX_MPNN_RESIDUES, MpnnBackboneInput, MpnnEncodedBackbone, MpnnModelKind, MpnnScratch,
    MpnnTiedDdgOutput, encode_backbone_with_scratch, score_single_mutants_tied_ddg_from_encoded,
};
use pvault_3d::{
    PerResidue3dQuality, ResidueEvolutionaryPrior, SURFACE_LIABILITY_HSE_UP_MAX,
    compute_experimental_bfactor_z_scores, compute_spatial_conservation_and_hse,
};
use pvault_core::epistasis::{
    ConstructFitnessSummary, FitnessSource, HoistedClusterEpistasisTable,
    MPNN_3D_UNANCHORED_CORE_SITE_BITS, MpnnEnsembleScale, MpnnScaleInput, MsaMpnnConstructInput,
    MutationalEffectClass, SiteFusionReliability, SiteMembraneContext,
    apply_msa_plus_mpnn_to_construct_fitness, build_tm_helix_mask, evaluate_mpnn_3d_only_construct,
    project_seq_mask_to_atoms, project_table_patch_conservation_to_atoms,
};
use pvault_core::types::{Construct, FrameProjection, ModelAtom, Residue};
use pvault_query::service::discovery::PrecomputedCluster3d;
use pvault_query::service::{MappedMpnnWeights, MpnnModelSet};
use std::sync::Arc;

/// Minimum aligned identity (`90.0%`) required for single-construct `Mpnn3dOnly` scoring.
const MIN_MPNN_3D_ONLY_IDENTITY_PCT: f32 = 90.0;

/// Minimum mature-cargo coverage (`75.0%`) required for single-construct `Mpnn3dOnly` scoring.
const MIN_MPNN_3D_ONLY_COVERAGE_FRAC: f32 = 0.75;

#[derive(Default)]
struct ModelBackboneCache {
    p3d_ptr: usize,
    encoded: Option<Arc<MpnnEncodedBackbone>>,
    ddg_by_seq: Vec<(Vec<Residue>, Arc<MpnnTiedDdgOutput>)>,
}

/// Per-chain, per-model MPNN inference cache (`INV-MPNN-WAVE2-BOUNDED-MEM-3`).
///
/// Encodes each `(model_kind, PrecomputedCluster3d)` backbone at most once and caches Dutton
/// (2024) single-mutant `tied_ddg` outputs keyed by exact conditioning sequence (`P_overlaid` for
/// single-construct fitness vs. `Q_overlaid` for batch, DMS, and PROSS), sharing `ProteinMPNN`
/// entries automatically when `SolubleMPNN` falls back to `ProteinMPNN`.
#[derive(Default)]
pub(crate) struct ChainMpnnCache {
    protein: ModelBackboneCache,
    soluble: ModelBackboneCache,
    scratch: MpnnScratch,
    base_rel_p3d_ptr: usize,
    base_atom_reliability: Vec<SiteFusionReliability>,
}

impl ChainMpnnCache {
    /// Returns cached `(hse_up, circular_variance, SiteStructuralConfidence)` per-atom base
    /// reliability for `p3d` (`SiteMembraneContext::Soluble`), recomputing fused `HSE-up`/`CV_i`
    /// and experimental native-template DSSP coil runs at most once per `p3d`.
    pub(crate) fn base_atom_reliability(
        &mut self,
        p3d: &PrecomputedCluster3d,
    ) -> &[SiteFusionReliability] {
        let ptr = std::ptr::from_ref(p3d) as usize;
        if self.base_rel_p3d_ptr != ptr || self.base_atom_reliability.len() != p3d.atoms0.len() {
            self.base_rel_p3d_ptr = ptr;
            self.base_atom_reliability =
                build_site_fusion_reliability_track(&SiteFusionTrackInput {
                    atoms: &p3d.atoms0,
                    residues: Some(p3d.active_3d_residues()),
                    gap_runs: &p3d.resolved_3d.ensemble.state0.gap_runs,
                    quality: p3d.quality_track(),
                    tm_atom_mask: None,
                    atom_conservation: None,
                });
        }
        &self.base_atom_reliability
    }

    /// Builds a per-atom [`SiteFusionReliability`] track for `(p3d, ref_residues, ref_to_atom)`,
    /// reusing cached `(hse_up, circular_variance, confidence)` and overlaying any Hessa et al.
    /// (2007) TM helix mask plus $8.0\text{ \AA}$ `PC_i` conserved surface patch scores.
    pub(crate) fn build_atom_reliability_for_ref(
        &mut self,
        p3d: &PrecomputedCluster3d,
        ref_residues: &[Residue],
        ref_to_atom: &[Option<usize>],
        msa_patch: Option<(&HoistedClusterEpistasisTable, &[Option<usize>])>,
    ) -> Vec<SiteFusionReliability> {
        let mut rel = self.base_atom_reliability(p3d).to_vec();
        let ref_tm = build_tm_helix_mask(ref_residues);
        if let Some(atom_tm) = project_seq_mask_to_atoms(ref_tm.as_deref(), ref_to_atom, rel.len())
        {
            for (slot, is_tm) in rel.iter_mut().zip(atom_tm) {
                if is_tm {
                    slot.membrane = SiteMembraneContext::TransmembraneHelix;
                }
            }
        }
        if let Some((table, ref_to_col)) = msa_patch
            && let Some(atom_cons) =
                project_table_patch_conservation_to_atoms(table, ref_to_col, ref_to_atom, rel.len())
        {
            overlay_conserved_surface_patch_onto_reliability(&p3d.atoms0, &atom_cons, &mut rel);
        }
        rel
    }

    fn slot_mut(&mut self, kind: MpnnModelKind) -> &mut ModelBackboneCache {
        match kind {
            MpnnModelKind::SolubleMpnn => &mut self.soluble,
            MpnnModelKind::ProteinMpnn | MpnnModelKind::ThermoDdgHead => &mut self.protein,
        }
    }

    /// Evaluates or fetches cached Dutton (2024) `score_single_mutants_tied_ddg` conditioned on
    /// `conditioning_residues` (`len == p3d.atoms0.len()`) over `p3d` using `weights`.
    ///
    /// Fails closed to `None` when `p3d.atoms0.is_empty()`, `p3d.atoms0.len() > MAX_MPNN_RESIDUES`,
    /// `conditioning_residues.len() != p3d.atoms0.len()`, or inference returns an error.
    pub(crate) fn get_or_eval_tied_ddg(
        &mut self,
        weights: &MappedMpnnWeights,
        p3d: &PrecomputedCluster3d,
        conditioning_residues: &[Residue],
    ) -> Option<Arc<MpnnTiedDdgOutput>> {
        let atoms = &p3d.atoms0;
        if atoms.is_empty()
            || atoms.len() > MAX_MPNN_RESIDUES
            || conditioning_residues.len() != atoms.len()
        {
            return None;
        }
        let kind = weights.model_kind();
        let p3d_ptr = std::ptr::from_ref(p3d) as usize;

        {
            let slot = self.slot_mut(kind);
            if slot.p3d_ptr != p3d_ptr {
                slot.p3d_ptr = p3d_ptr;
                slot.encoded = None;
                slot.ddg_by_seq.clear();
            } else if let Some((_, cached)) = slot
                .ddg_by_seq
                .iter()
                .find(|(seq, _)| seq.as_slice() == conditioning_residues)
            {
                return Some(Arc::clone(cached));
            }
        }

        let view = weights.view().ok()?;
        let encoded = {
            let slot_encoded = self.slot_mut(kind).encoded.as_ref().map(Arc::clone);
            if let Some(enc) = slot_encoded {
                enc
            } else {
                let bb = MpnnBackboneInput::single_chain(atoms)
                    .with_gap_runs(&p3d.resolved_3d.ensemble.state0.gap_runs);
                let enc =
                    Arc::new(encode_backbone_with_scratch(&view, &bb, &mut self.scratch).ok()?);
                self.slot_mut(kind).encoded = Some(Arc::clone(&enc));
                enc
            }
        };

        let out = Arc::new(
            score_single_mutants_tied_ddg_from_encoded(
                &view,
                &encoded,
                conditioning_residues,
                &mut self.scratch,
            )
            .ok()?,
        );
        self.slot_mut(kind)
            .ddg_by_seq
            .push((conditioning_residues.to_vec(), Arc::clone(&out)));
        Some(out)
    }

    /// Convenience wrapper running `ProteinMPNN` from `models` if installed.
    pub(crate) fn eval_protein_mpnn(
        &mut self,
        models: Option<&MpnnModelSet>,
        p3d: &PrecomputedCluster3d,
        conditioning_residues: &[Residue],
    ) -> Option<Arc<MpnnTiedDdgOutput>> {
        let weights = models?.protein_mpnn()?;
        self.get_or_eval_tied_ddg(weights, p3d, conditioning_residues)
    }

    /// Convenience wrapper running `SolubleMPNN` (falling back to `ProteinMPNN`) for `PROSS` rescue.
    pub(crate) fn eval_rescue_mpnn(
        &mut self,
        models: Option<&MpnnModelSet>,
        p3d: &PrecomputedCluster3d,
        conditioning_residues: &[Residue],
    ) -> Option<(Arc<MpnnTiedDdgOutput>, MpnnModelKind)> {
        let (weights, kind) = models?.rescue_weights()?;
        let out = self.get_or_eval_tied_ddg(weights, p3d, conditioning_residues)?;
        Some((out, kind))
    }
}

/// Primary-chain 3D + MPNN cache handoff from `evaluate_all_audit_chains` into
/// `finalize_optional_primary_batch_and_dms` (`INV-MPNN-WAVE2-BOUNDED-MEM-3`).
pub(crate) struct PrimaryChainMpnnHandoff {
    pub(crate) mpnn_cache: ChainMpnnCache,
    pub(crate) primary_3d: Option<Arc<PrecomputedCluster3d>>,
    pub(crate) cargo_residues: Vec<Residue>,
}

/// Overlays `ref_residues` onto `p3d.active_3d_residues()` via `FrameProjection<Construct, ModelAtom>`,
/// returning `(overlaid_template_residues, ref_to_atom)` where `overlaid.len() == p3d.atoms0.len()`.
#[must_use]
pub(crate) fn overlay_reference_onto_p3d_template(
    p3d: &PrecomputedCluster3d,
    ref_residues: &[Residue],
) -> Option<(Vec<Residue>, Vec<Option<usize>>)> {
    let n_atoms = p3d.atoms0.len();
    let active_3d = p3d.active_3d_residues();
    if n_atoms == 0 || active_3d.len() != n_atoms || ref_residues.is_empty() {
        return None;
    }
    let proj = FrameProjection::<Construct, ModelAtom>::build(ref_residues, active_3d);
    let mut overlaid = active_3d.to_vec();
    let mut ref_to_atom = vec![None; ref_residues.len()];
    for (r_idx, &aa) in ref_residues.iter().enumerate() {
        if let Some(atom_pos0) = proj.project_raw_0based(r_idx) {
            let a_idx = atom_pos0.as_usize();
            if a_idx < n_atoms {
                overlaid[a_idx] = aa;
                ref_to_atom[r_idx] = Some(a_idx);
            }
        }
    }
    Some((overlaid, ref_to_atom))
}

/// Overlays construct wild-type residues from `priors` onto `p3d.active_3d_residues()` for
/// `PROSS` conditioning (`Q_overlaid`) without repeating sequence alignment.
#[must_use]
pub(crate) fn overlay_priors_onto_p3d_template(
    p3d: &PrecomputedCluster3d,
    priors: &[ResidueEvolutionaryPrior],
) -> Option<Vec<Residue>> {
    let n_atoms = p3d.atoms0.len();
    let active_3d = p3d.active_3d_residues();
    if n_atoms == 0 || active_3d.len() != n_atoms {
        return None;
    }
    let mut overlaid = active_3d.to_vec();
    for (idx, prior) in priors.iter().enumerate().take(n_atoms) {
        if prior.construct_pos.is_some() {
            overlaid[idx] = prior.wt_residue;
        }
    }
    Some(overlaid)
}

/// Computes per-atom buried folded-core mask (`HSE-up > 12`, DSSP `Helix`/`Sheet`,
/// `quality_track.is_globular_structured_at`, i.e., `pLDDT >= 70` or non-mobile experimental B).
#[must_use]
pub(crate) fn build_buried_core_atom_mask(p3d: &PrecomputedCluster3d) -> Vec<bool> {
    let atoms0 = &p3d.atoms0;
    let active_res = p3d.active_3d_residues();
    if atoms0.is_empty() || active_res.len() != atoms0.len() {
        return Vec::new();
    }
    let gap_runs = p3d.resolved_3d.ensemble.state0.gap_runs.as_slice();
    let dssp = compute_dssp_secondary_structure_with_gaps(atoms0, Some(active_res), gap_runs);
    let (hotspots, _) = compute_spatial_conservation_and_hse(atoms0, None);
    let quality = p3d.quality_track();
    let exp_z = match quality {
        PerResidue3dQuality::ExperimentalHalfBFactor(qs) => {
            Some(compute_experimental_bfactor_z_scores(qs, atoms0.len()))
        }
        PerResidue3dQuality::Unannotated | PerResidue3dQuality::PredictedPlddt(_) => None,
    };
    (0..atoms0.len())
        .map(|a_idx| {
            dssp.is_core(a_idx)
                && quality.is_globular_structured_at(exp_z.as_deref(), a_idx)
                && hotspots
                    .get(a_idx)
                    .is_some_and(|h| h.hse_up > SURFACE_LIABILITY_HSE_UP_MAX)
        })
        .collect()
}

/// Builds a `0..ref_residues.len()` -> `Option<centroid_col0>` mapping against `table.centroid_residues`.
#[must_use]
pub(crate) fn project_ref_to_centroid_cols(
    ref_residues: &[Residue],
    centroid_residues: &[Residue],
) -> Vec<Option<usize>> {
    if ref_residues.is_empty() || centroid_residues.is_empty() {
        return Vec::new();
    }
    if ref_residues == centroid_residues {
        return (0..ref_residues.len()).map(Some).collect();
    }
    let proj = FrameProjection::<Construct, pvault_core::types::CentroidCol>::build(
        ref_residues,
        centroid_residues,
    );
    (0..ref_residues.len())
        .map(|r_idx| {
            proj.project_raw_0based(r_idx)
                .map(pvault_core::types::Pos0::as_usize)
        })
        .collect()
}

/// Cohesive inputs for Mode 1 (`MsaPlusMpnn3d`) single-construct fitness ensembling.
pub(crate) struct MsaPlusMpnnSingleInput<'a> {
    pub(crate) table: &'a HoistedClusterEpistasisTable,
    pub(crate) msa_summary: &'a ConstructFitnessSummary,
    pub(crate) query_residues: &'a [Residue],
    pub(crate) ref_residues: &'a [Residue],
    pub(crate) p3d: &'a PrecomputedCluster3d,
    pub(crate) mpnn_models: &'a MpnnModelSet,
}

/// Evaluates Mode 1 (`MsaPlusMpnn3d`) scale-equalized single-construct fitness conditioned on
/// `P_overlaid` (`ref_residues`), returning `None` cleanly if `p3d` exceeds `MAX_MPNN_RESIDUES`,
/// coverage `< 50%`, or ensemble scale abstains.
pub(crate) fn try_apply_msa_plus_mpnn_single_fitness(
    inp: &MsaPlusMpnnSingleInput<'_>,
    cache: &mut ChainMpnnCache,
) -> Option<ConstructFitnessSummary> {
    if inp.p3d.atoms0.len() > MAX_MPNN_RESIDUES {
        return None;
    }
    let (overlaid_ref, ref_to_atom) =
        overlay_reference_onto_p3d_template(inp.p3d, inp.ref_residues)?;
    let ddg_out = cache.eval_protein_mpnn(Some(inp.mpnn_models), inp.p3d, &overlaid_ref)?;
    let ref_to_col = project_ref_to_centroid_cols(inp.ref_residues, &inp.table.centroid_residues);
    let atom_reliability = cache.build_atom_reliability_for_ref(
        inp.p3d,
        inp.ref_residues,
        &ref_to_atom,
        Some((inp.table, &ref_to_col)),
    );
    let scale = MpnnEnsembleScale::compute_from_input(&MpnnScaleInput {
        table: inp.table,
        ref_residues: inp.ref_residues,
        ref_to_col: &ref_to_col,
        ref_to_mpnn_atom: &ref_to_atom,
        mpnn_ddg_nats: &ddg_out.ddg_log_odds,
        atom_reliability: Some(&atom_reliability),
    })?;
    Some(apply_msa_plus_mpnn_to_construct_fitness(
        &MsaMpnnConstructInput {
            table: inp.table,
            scale,
            msa_summary: inp.msa_summary,
            query_residues: inp.query_residues,
            ref_residues: inp.ref_residues,
            ref_to_col: &ref_to_col,
            ref_to_mpnn_atom: &ref_to_atom,
            mpnn_ddg_nats: &ddg_out.ddg_log_odds,
            atom_reliability: Some(&atom_reliability),
        },
    ))
}

/// Evaluates Mode 2 (`Mpnn3dOnly`) single-construct fitness when MSA abstained
/// (`NoCluster` / `ShallowClade` / `UnalignedMismatch` / `Abstained*`), enforcing `>= 90%` ID,
/// `>= 75%` mature coverage, exact 100% WT zero-point, and the buried-core unanchored escalation
/// rule (`INV-MPNN-WAVE2-ENSEMBLE-MATH-4`).
pub(crate) fn try_evaluate_mpnn_3d_only_fitness_outcome(
    mature_residues: &[Residue],
    p3d: &PrecomputedCluster3d,
    mpnn_models: &MpnnModelSet,
    explicit_cluster_selector: bool,
    cache: &mut ChainMpnnCache,
) -> Option<FitnessEvalOutcome> {
    let active_3d = p3d.active_3d_residues();
    if mature_residues.is_empty()
        || active_3d.is_empty()
        || active_3d.len() != p3d.atoms0.len()
        || p3d.atoms0.len() > MAX_MPNN_RESIDUES
    {
        return None;
    }
    let ddg_out = cache.eval_protein_mpnn(Some(mpnn_models), p3d, active_3d)?;
    let ref_to_atom: Vec<Option<usize>> = (0..active_3d.len()).map(Some).collect();
    let buried_core_mask = build_buried_core_atom_mask(p3d);
    let template_acc = p3d.resolved_3d.primary_accession.clone();
    let mut res = evaluate_mpnn_3d_only_construct(
        mature_residues,
        active_3d,
        &ref_to_atom,
        &ddg_out.ddg_log_odds,
        Some(&buried_core_mask),
        template_acc.clone(),
    );
    if res.aligned_positions == 0
        || res.summary.reference_pct_id < MIN_MPNN_3D_ONLY_IDENTITY_PCT
        || res.template_coverage_frac < MIN_MPNN_3D_ONLY_COVERAGE_FRAC
    {
        return None;
    }
    let anchor = if explicit_cluster_selector {
        ReferenceAnchor::ExplicitClusterCentroid {
            centroid_acc: template_acc,
        }
    } else {
        ReferenceAnchor::AutoClusterCentroid {
            centroid_acc: template_acc,
        }
    };

    res.summary.fitness_scope = Some(pvault_core::epistasis::FitnessScope::WholeCargo);
    // 1. Exact 100% identity to `.p3d` template (with zero terminal truncation penalty) -> NearlyNeutral zero-point.
    if res.summary.mutated_positions == 0
        && res.summary.reference_pct_id >= 99.95
        && res.summary.delta_e_total >= -0.05
    {
        res.summary.effect_class = Some(MutationalEffectClass::NearlyNeutral);
        res.summary.fitness_source = Some(FitnessSource::Mpnn3dOnly);
        return Some(FitnessEvalOutcome::scored_with_aligned_cols(
            res.summary,
            anchor,
            res.aligned_positions,
        ));
    }

    // 2. Explicit reference anchor -> full bit-calibrated classification.
    if explicit_cluster_selector {
        return Some(FitnessEvalOutcome::scored_with_aligned_cols(
            res.summary,
            anchor,
            res.aligned_positions,
        ));
    }

    // 3. Unanchored 90%..100%-ID `.p3d` match: abstain UNLESS buried folded core sabotage
    // (`delta_e_total < -1.0` AND single-site buried DSSP-core `ddg_nats / LN_2 <= -3.5` bits).
    let buried_core_sabotage = res.summary.delta_e_total < -1.0
        && res
            .worst_buried_core_site_bits
            .is_some_and(|bits| bits <= MPNN_3D_UNANCHORED_CORE_SITE_BITS);
    if buried_core_sabotage {
        res.summary.effect_class = Some(MutationalEffectClass::Destabilizing);
        Some(FitnessEvalOutcome::scored_with_aligned_cols(
            res.summary,
            anchor,
            res.aligned_positions,
        ))
    } else {
        Some(FitnessEvalOutcome::AbstainedUnanchoredOrtholog {
            aligned_pct_id: res.summary.reference_pct_id,
            reference: anchor,
        })
    }
}

/// Owned bundle backing [`pvault_core::epistasis::BatchMpnnContext`] for Mode 1 (`MsaPlusMpnn3d`)
/// hoisted batch leaderboard and windowed DMS scoring conditioned on `Q_overlaid`.
pub(crate) struct PreparedBatchMpnnBundle {
    pub(crate) scale: MpnnEnsembleScale,
    pub(crate) col_to_mpnn_atom: Vec<Option<usize>>,
    pub(crate) ddg_out: Arc<MpnnTiedDdgOutput>,
    pub(crate) atom_reliability: Vec<SiteFusionReliability>,
}

impl PreparedBatchMpnnBundle {
    #[inline]
    pub(crate) fn as_batch_context(&self) -> pvault_core::epistasis::BatchMpnnContext<'_> {
        pvault_core::epistasis::BatchMpnnContext {
            scale: self.scale,
            col_to_mpnn_atom: &self.col_to_mpnn_atom,
            ddg_log_odds: &self.ddg_out.ddg_log_odds,
            atom_reliability: Some(&self.atom_reliability),
        }
    }
}

/// Prepares scale-equalized `MsaPlusMpnn3d` batch/DMS context conditioned on `ref_residues`
/// (`Q_overlaid`, or `table.centroid_residues` when cluster-only).
pub(crate) fn prepare_batch_mpnn_bundle(
    table: &HoistedClusterEpistasisTable,
    ref_residues: &[Residue],
    p3d: &PrecomputedCluster3d,
    mpnn_models: &MpnnModelSet,
    cache: &mut ChainMpnnCache,
) -> Option<PreparedBatchMpnnBundle> {
    if p3d.atoms0.len() > MAX_MPNN_RESIDUES || ref_residues.is_empty() {
        return None;
    }
    let (overlaid_q, ref_to_atom) = overlay_reference_onto_p3d_template(p3d, ref_residues)?;
    let ddg_out = cache.eval_protein_mpnn(Some(mpnn_models), p3d, &overlaid_q)?;
    let ref_to_col = project_ref_to_centroid_cols(ref_residues, &table.centroid_residues);
    let atom_reliability = cache.build_atom_reliability_for_ref(
        p3d,
        ref_residues,
        &ref_to_atom,
        Some((table, &ref_to_col)),
    );
    let scale = MpnnEnsembleScale::compute_from_input(&MpnnScaleInput {
        table,
        ref_residues,
        ref_to_col: &ref_to_col,
        ref_to_mpnn_atom: &ref_to_atom,
        mpnn_ddg_nats: &ddg_out.ddg_log_odds,
        atom_reliability: Some(&atom_reliability),
    })?;
    let mut col_to_mpnn_atom = vec![None; table.centroid_residues.len()];
    for (r_idx, &opt_col) in ref_to_col.iter().enumerate() {
        if let (Some(col_idx), Some(atom_idx)) = (opt_col, ref_to_atom[r_idx])
            && col_idx < col_to_mpnn_atom.len()
            && col_to_mpnn_atom[col_idx].is_none()
        {
            col_to_mpnn_atom[col_idx] = Some(atom_idx);
        }
    }
    Some(PreparedBatchMpnnBundle {
        scale,
        col_to_mpnn_atom,
        ddg_out,
        atom_reliability,
    })
}
