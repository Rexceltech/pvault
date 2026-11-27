//! Conditioning-Keyed Per-Chain `ProteinMPNN` / `SolubleMPNN` Inference Cache & Audit Helpers
//! (`pvault_audit::chain_eval::mpnn`, `INV-MPNN-WAVE2-BOUNDED-MEM-3`,
//! `INV-MPNN-WAVE2-ENSEMBLE-MATH-4`).

use super::outcomes::{FitnessEvalOutcome, ReferenceAnchor};
use pvault_3d::dssp::compute_dssp_secondary_structure_with_gaps;
use pvault_3d::hse::{
    SiteFusionTrackInput, build_site_fusion_reliability_track,
    overlay_conserved_surface_patch_onto_reliability,
};
use pvault_3d::indel_3d::{
    BaseIndel3dAtomGeom, build_base_indel_3d_geom, finalize_indel_3d_atom_sites,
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
    ConstructFitnessSummary, FitnessSource, HoistedClusterEpistasisTable, Indel3dAtomSite,
    Indel3dContext, Mpnn3dOnlyOptions, MpnnEnsembleScale, MpnnScaleInput, MsaFusionContext,
    MsaMpnnConstructInput, MutationalEffectClass, SiteFusionReliability, SiteMembraneContext,
    apply_msa_plus_mpnn_to_construct_fitness, build_tm_helix_mask,
    evaluate_mpnn_3d_only_construct_with_options, project_seq_mask_to_atoms,
    project_table_patch_conservation_to_atoms,
};
use pvault_core::types::{Construct, ConstructSpan1, FrameProjection, ModelAtom, Residue};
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
    base_indel_geom_p3d_ptr: usize,
    base_indel_3d_geom: Vec<BaseIndel3dAtomGeom>,
}

impl ChainMpnnCache {
    /// Returns cached template-invariant [`BaseIndel3dAtomGeom`] (`ca_xyz`, `u32` `chain_seg_id`,
    /// break-aware Kabsch–Sander DSSP `IndelSsClass`) for `p3d`, computed at most once per `p3d`.
    pub(crate) fn base_indel_3d_geom(
        &mut self,
        p3d: &PrecomputedCluster3d,
    ) -> &[BaseIndel3dAtomGeom] {
        let ptr = std::ptr::from_ref(p3d) as usize;
        if self.base_indel_geom_p3d_ptr != ptr || self.base_indel_3d_geom.len() != p3d.atoms0.len()
        {
            self.base_indel_geom_p3d_ptr = ptr;
            self.base_indel_3d_geom = build_base_indel_3d_geom(
                &p3d.atoms0,
                Some(p3d.active_3d_residues()),
                &p3d.resolved_3d.ensemble.state0.gap_runs,
            );
        }
        &self.base_indel_3d_geom
    }

    /// Finalizes a per-reference [`Indel3dAtomSite`] vector from cached template-invariant
    /// geometry plus freshly overlaid per-ref `reliability` and optional `mpnn_ddg_nats`,
    /// preventing cross-reference cache poisoning between single-construct and batch paths.
    pub(crate) fn finalize_indel_3d_sites(
        &mut self,
        p3d: &PrecomputedCluster3d,
        reliability: &[SiteFusionReliability],
        mpnn_ddg_nats: Option<&[[f32; 20]]>,
    ) -> Vec<Indel3dAtomSite> {
        let base_geom = self.base_indel_3d_geom(p3d).to_vec();
        finalize_indel_3d_atom_sites(&base_geom, reliability, mpnn_ddg_nats)
    }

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

/// Minimum aligned overlap (`30 aa`) and aligned-span identity (`50%`) required before an
/// explicit `parent` sequence activates `Mpnn3dOnly` scoring (`INV-PR3-MPNN-EXPLICIT-PARENT-GLOCAL-3`).
const MIN_EXPLICIT_PARENT_HOMOLOGY_COLS: usize = 30;
const MIN_EXPLICIT_PARENT_HOMOLOGY_PCT_ID: f32 = 50.0;
/// Terminal overhang length (`>= 30 aa`) trimmed symmetrically during explicit-parent glocal
/// `Mpnn3dOnly` sub-slicing (`INV-PR3-MPNN-EXPLICIT-PARENT-GLOCAL-3`).
const GLOCAL_OVERHANG_TRIM_LEN: usize = 30;

/// Cohesive inputs for standalone Mode 2 (`Mpnn3dOnly`) single-construct fitness evaluation.
pub(crate) struct Mpnn3dOnlyEvalInput<'a> {
    pub(crate) mature_residues: &'a [Residue],
    pub(crate) mature_start_offset0: usize,
    pub(crate) p3d: &'a PrecomputedCluster3d,
    pub(crate) mpnn_models: &'a MpnnModelSet,
    pub(crate) explicit_cluster_selector: bool,
    pub(crate) explicit_parent: Option<&'a crate::dto::ResolvedParentChain>,
}

/// Returns `true` iff at least one query-vs-parent substitution, deletion (internal or `< 30 aa`
/// modeled terminal truncation), or internal-insertion flanking residue maps onto a modeled `.p3d`
/// atom (`ref_to_atom[p_idx].is_some()`; `INV-PR3-MPNN-EXPLICIT-PARENT-GLOCAL-3`).
fn has_modeled_3d_parent_mutation(
    mature_sub: &[Residue],
    parent_sub: &[Residue],
    ref_to_atom: &[Option<usize>],
) -> bool {
    let proj = FrameProjection::<Construct, Construct>::build(mature_sub, parent_sub);
    let mut parent_mapped = vec![false; parent_sub.len()];
    let mut prev_pair: Option<(usize, usize)> = None;
    for (qi, &q_aa) in mature_sub.iter().enumerate() {
        let Some(p0) = proj.project_raw_0based(qi) else {
            continue;
        };
        let pi = p0.as_usize();
        if pi >= parent_sub.len() {
            continue;
        }
        parent_mapped[pi] = true;
        if q_aa != parent_sub[pi] && ref_to_atom.get(pi).copied().flatten().is_some() {
            return true;
        }
        if let Some((prev_q, prev_p)) = prev_pair
            && qi > prev_q + 1
            && (ref_to_atom.get(prev_p).copied().flatten().is_some()
                || ref_to_atom.get(pi).copied().flatten().is_some())
        {
            return true;
        }
        prev_pair = Some((qi, pi));
    }
    for (pi, &mapped) in parent_mapped.iter().enumerate() {
        if !mapped && ref_to_atom.get(pi).copied().flatten().is_some() {
            return true;
        }
    }
    false
}

struct GlocalMpnnParentSlice<'a> {
    q_lo: usize,
    q_hi: usize,
    mature_sub: &'a [Residue],
    parent_sub: &'a [Residue],
    overlaid_parent: Vec<Residue>,
    ref_to_atom: Vec<Option<usize>>,
    initiator_m1_exemption: super::domain_cover::InitiatorMet1Exemption,
}

#[expect(
    clippy::cast_precision_loss,
    reason = "Protein chain lengths <= 16,384 fit losslessly in f32 mantissa"
)]
fn p3d_parent_overlay_stats(
    parent_sub: &[Residue],
    ref_to_atom: &[Option<usize>],
    active_3d: &[Residue],
) -> (usize, usize, f32) {
    let mut mapped_parent_atoms = 0usize;
    let mut p3d_parent_exact = 0usize;
    for (r_idx, &atom_opt) in ref_to_atom.iter().enumerate() {
        if let Some(a_idx) = atom_opt
            && let Some(&t_aa) = active_3d.get(a_idx)
        {
            mapped_parent_atoms += 1;
            if parent_sub[r_idx] == t_aa {
                p3d_parent_exact += 1;
            }
        }
    }
    let parent_cov_frac = (mapped_parent_atoms as f32) / (parent_sub.len().max(1) as f32);
    (mapped_parent_atoms, p3d_parent_exact, parent_cov_frac)
}

/// When a full-length explicit parent + query span exceeds a single crystallized 3D domain
/// (`parent_cov_frac < MIN_MPNN_3D_ONLY_COVERAGE_FRAC`), narrows `(q_lo..=q_hi, p_lo..=p_hi)` to
/// the contiguous 3D-modeled domain span so `DomainScoped` MPNN scoring still evaluates modeled
/// mutations while tracking out-of-domain query mutations in `unscored_out_of_domain_positions`.
fn restrict_parent_slice_to_3d_domain<'a>(
    mature: &'a [Residue],
    p_res: &'a [Residue],
    proj: &FrameProjection<Construct, Construct>,
    p3d: &PrecomputedCluster3d,
    active_3d: &[Residue],
    bounds: (usize, usize, usize),
    ref_to_atom: &[Option<usize>],
) -> Option<GlocalMpnnParentSlice<'a>> {
    let (q_lo, q_hi, p_lo) = bounds;
    let first_m = ref_to_atom.iter().position(Option::is_some)?;
    let last_m = ref_to_atom.iter().rposition(Option::is_some)?;
    if first_m == 0 && last_m + 1 >= ref_to_atom.len() {
        return None;
    }
    let new_p_lo = p_lo + first_m;
    let new_p_hi = p_lo + last_m;
    if new_p_hi.saturating_sub(new_p_lo).saturating_add(1) < MIN_EXPLICIT_PARENT_HOMOLOGY_COLS {
        return None;
    }
    let (mut fq_m, mut lq_m, mut mapped_q_cols) = (None, 0usize, 0usize);
    for qi in q_lo..=q_hi {
        if let Some(p0) = proj.project_raw_0based(qi) {
            let pi = p0.as_usize();
            if (new_p_lo..=new_p_hi).contains(&pi) {
                fq_m.get_or_insert(qi);
                lq_m = qi;
                mapped_q_cols += 1;
            }
        }
    }
    let new_q_lo = fq_m?;
    if mapped_q_cols < MIN_EXPLICIT_PARENT_HOMOLOGY_COLS {
        return None;
    }
    let parent_sub = &p_res[new_p_lo..=new_p_hi];
    let (overlaid_parent, narrowed_ref_to_atom) =
        overlay_reference_onto_p3d_template(p3d, parent_sub)?;
    let (mapped, exact, cov_frac) =
        p3d_parent_overlay_stats(parent_sub, &narrowed_ref_to_atom, active_3d);
    if mapped == 0 || cov_frac < MIN_MPNN_3D_ONLY_COVERAGE_FRAC || exact.saturating_mul(2) < mapped
    {
        return None;
    }
    Some(GlocalMpnnParentSlice {
        q_lo: new_q_lo,
        q_hi: lq_m,
        mature_sub: &mature[new_q_lo..=lq_m],
        parent_sub,
        overlaid_parent,
        ref_to_atom: narrowed_ref_to_atom,
        initiator_m1_exemption: super::domain_cover::InitiatorMet1Exemption::None,
    })
}

struct GlocalParentBounds {
    first_q: usize,
    last_q: usize,
    first_p: usize,
    last_p: usize,
    aligned_cols: usize,
    exact_matches: usize,
}

fn scan_glocal_explicit_parent_bounds(
    mature: &[Residue],
    p_res: &[Residue],
    proj: &FrameProjection<Construct, Construct>,
    start_qi: usize,
) -> Option<GlocalParentBounds> {
    let (mut aligned_cols, mut exact_matches) = (0usize, 0usize);
    let (mut first_q, mut last_q, mut first_p, mut last_p) = (None, 0usize, None, 0usize);
    for (qi, &q_aa) in mature.iter().enumerate().skip(start_qi) {
        if let Some(p0) = proj.project_raw_0based(qi) {
            let pi = p0.as_usize();
            if let Some(&p_aa) = p_res.get(pi) {
                aligned_cols += 1;
                if q_aa == p_aa {
                    exact_matches += 1;
                }
                first_q.get_or_insert(qi);
                last_q = qi;
                first_p.get_or_insert(pi);
                last_p = pi;
            }
        }
    }
    Some(GlocalParentBounds {
        first_q: first_q?,
        last_q,
        first_p: first_p?,
        last_p,
        aligned_cols,
        exact_matches,
    })
}

#[expect(
    clippy::cast_precision_loss,
    reason = "Protein chain lengths <= 16,384 fit losslessly in f32 mantissa"
)]
fn extract_glocal_mpnn_explicit_parent_slice<'a>(
    mature: &'a [Residue],
    p_res: &'a [Residue],
    p3d: &PrecomputedCluster3d,
    active_3d: &[Residue],
    mature_start_offset0: usize,
) -> Option<GlocalMpnnParentSlice<'a>> {
    if mature.is_empty() || p_res.is_empty() {
        return None;
    }
    let proj = FrameProjection::<Construct, Construct>::build(mature, p_res);
    let initiator_m1_exemption = super::domain_cover::detect_synthetic_initiator_m1_from_projection(
        mature,
        p_res,
        &proj,
        mature_start_offset0 == 0,
    );
    let bounds = scan_glocal_explicit_parent_bounds(
        mature,
        p_res,
        &proj,
        usize::from(initiator_m1_exemption.is_exempt()),
    )?;
    let aligned_pct_id = (bounds.exact_matches as f32) * 100.0 / (bounds.aligned_cols as f32);
    if bounds.aligned_cols < MIN_EXPLICIT_PARENT_HOMOLOGY_COLS
        || aligned_pct_id < MIN_EXPLICIT_PARENT_HOMOLOGY_PCT_ID
    {
        return None;
    }
    let (fq, last_q, fp, last_p) = (bounds.first_q, bounds.last_q, bounds.first_p, bounds.last_p);
    let q_lo = if initiator_m1_exemption.is_exempt() || fq >= GLOCAL_OVERHANG_TRIM_LEN {
        fq
    } else {
        0
    };
    let q_hi = if mature.len().saturating_sub(1).saturating_sub(last_q) >= GLOCAL_OVERHANG_TRIM_LEN
    {
        last_q
    } else {
        mature.len() - 1
    };
    let p_lo_pre = if initiator_m1_exemption.is_exempt() || fp >= GLOCAL_OVERHANG_TRIM_LEN {
        fp
    } else {
        0
    };
    let p_hi_pre =
        if p_res.len().saturating_sub(1).saturating_sub(last_p) >= GLOCAL_OVERHANG_TRIM_LEN {
            last_p
        } else {
            p_res.len() - 1
        };
    let (pre_overlaid, pre_ref_to_atom) =
        overlay_reference_onto_p3d_template(p3d, &p_res[p_lo_pre..=p_hi_pre])?;
    let mut p_lo = p_lo_pre;
    while p_lo < fp && pre_ref_to_atom[p_lo - p_lo_pre].is_none() {
        p_lo += 1;
    }
    let mut p_hi = p_hi_pre;
    while p_hi > last_p && pre_ref_to_atom[p_hi - p_lo_pre].is_none() {
        p_hi -= 1;
    }
    let mature_sub = &mature[q_lo..=q_hi];
    let parent_sub = &p_res[p_lo..=p_hi];
    let (overlaid_parent, ref_to_atom) = if p_lo == p_lo_pre && p_hi == p_hi_pre {
        (pre_overlaid, pre_ref_to_atom)
    } else {
        overlay_reference_onto_p3d_template(p3d, parent_sub)?
    };
    let (mapped_parent_atoms, p3d_parent_exact, parent_cov_frac) =
        p3d_parent_overlay_stats(parent_sub, &ref_to_atom, active_3d);
    if mapped_parent_atoms == 0
        || parent_cov_frac < MIN_MPNN_3D_ONLY_COVERAGE_FRAC
        || p3d_parent_exact.saturating_mul(2) < mapped_parent_atoms
    {
        return restrict_parent_slice_to_3d_domain(
            mature,
            p_res,
            &proj,
            p3d,
            active_3d,
            (q_lo, q_hi, p_lo),
            &ref_to_atom,
        )
        .map(|mut s| {
            s.initiator_m1_exemption = initiator_m1_exemption;
            s
        });
    }
    Some(GlocalMpnnParentSlice {
        q_lo,
        q_hi,
        mature_sub,
        parent_sub,
        overlaid_parent,
        ref_to_atom,
        initiator_m1_exemption,
    })
}

#[expect(
    clippy::cast_precision_loss,
    reason = "Protein chain lengths <= 16,384 fit losslessly in f32 mantissa"
)]
fn evaluate_mpnn_3d_only_with_explicit_parent(
    inp: &Mpnn3dOnlyEvalInput<'_>,
    parent: &crate::dto::ResolvedParentChain,
    active_3d: &[Residue],
    cache: &mut ChainMpnnCache,
) -> Option<FitnessEvalOutcome> {
    let slice = extract_glocal_mpnn_explicit_parent_slice(
        inp.mature_residues,
        &parent.residues,
        inp.p3d,
        active_3d,
        inp.mature_start_offset0,
    )?;
    let ddg_out =
        cache.eval_protein_mpnn(Some(inp.mpnn_models), inp.p3d, &slice.overlaid_parent)?;
    let buried_core_mask = build_buried_core_atom_mask(inp.p3d);
    let atom_reliability =
        cache.build_atom_reliability_for_ref(inp.p3d, slice.parent_sub, &slice.ref_to_atom, None);
    let indel_3d_sites =
        cache.finalize_indel_3d_sites(inp.p3d, &atom_reliability, Some(&ddg_out.ddg_log_odds));
    let mut res = evaluate_mpnn_3d_only_construct_with_options(
        slice.mature_sub,
        slice.parent_sub,
        &slice.ref_to_atom,
        &ddg_out.ddg_log_odds,
        Mpnn3dOnlyOptions {
            buried_core_atom_mask: Some(&buried_core_mask),
            parent_folded_core_span: None,
            indel_3d_sites: Some(&indel_3d_sites),
        },
        Some(parent.label.clone()),
    );
    let anchor = ReferenceAnchor::ExplicitParent {
        label: parent.label.clone(),
    };
    if res.aligned_positions == 0 || res.summary.reference_pct_id < MIN_MPNN_3D_ONLY_IDENTITY_PCT {
        return None;
    }
    if res.summary.mutated_positions > 0
        && !has_modeled_3d_parent_mutation(slice.mature_sub, slice.parent_sub, &slice.ref_to_atom)
    {
        return None;
    }
    let span_s1 = u16::try_from(
        inp.mature_start_offset0
            .saturating_add(slice.q_lo)
            .saturating_add(1),
    )
    .unwrap_or(u16::MAX);
    let span_e1 = u16::try_from(
        inp.mature_start_offset0
            .saturating_add(slice.q_hi)
            .saturating_add(1),
    )
    .unwrap_or(u16::MAX);
    let scored_span = ConstructSpan1::from_raw_1based(span_s1, span_e1);
    let parent_scored_cols = usize::from(res.aligned_positions).min(slice.mature_sub.len());
    let Some(fitness_scope) = super::domain_cover::resolve_explicit_parent_fitness_scope(
        inp.mature_residues.len(),
        parent_scored_cols,
        scored_span,
    ) else {
        let aligned_cov_pct = ((parent_scored_cols as f32) * 100.0
            / (inp.mature_residues.len().max(1) as f32))
            .clamp(0.0, 100.0);
        return Some(FitnessEvalOutcome::AbstainedLowCoverage {
            aligned_cov_pct,
            reference: anchor,
        });
    };
    res.summary.fitness_scope = Some(fitness_scope);
    res.summary.unscored_out_of_domain_positions = match fitness_scope {
        pvault_core::epistasis::FitnessScope::DomainScoped { scored_span, .. } => {
            let mut unscored = super::domain_cover::collect_unscored_out_of_domain_positions_raw(
                inp.mature_residues,
                inp.mature_start_offset0,
                &parent.residues,
                scored_span,
            );
            if slice.initiator_m1_exemption.is_exempt() {
                unscored.retain(|p| p.get() != 1);
            }
            unscored
        }
        pvault_core::epistasis::FitnessScope::WholeCargo => Vec::new(),
    };
    if res.summary.mutated_positions == 0
        && !res.summary.unscored_out_of_domain_positions.is_empty()
    {
        return None;
    }
    res.summary.fitness_source = Some(FitnessSource::Mpnn3dOnly);
    if res.summary.mutated_positions == 0
        && res.summary.reference_pct_id >= 99.95
        && res.summary.delta_e_total >= -0.05
    {
        res.summary.effect_class = Some(MutationalEffectClass::NearlyNeutral);
    }
    Some(FitnessEvalOutcome::scored_with_aligned_cols(
        res.summary,
        anchor,
        res.aligned_positions,
    ))
}

/// Evaluates Mode 2 (`Mpnn3dOnly`) single-construct fitness when MSA abstained
/// (`NoCluster` / `ShallowClade` / `UnalignedMismatch` / `Abstained*`), enforcing
/// `INV-PR3-ANCHOR-COMPILE-TIME-1` (`ReferenceAnchor::StructureTemplate` or `ExplicitParent`),
/// `INV-PR3-WT-MPNN-ZERO-FPR-2` (zero unanchored WT false positives on engineered crystals), and
/// `INV-PR3-MPNN-EXPLICIT-PARENT-GLOCAL-3` (glocal explicit-parent conditioning).
pub(crate) fn try_evaluate_mpnn_3d_only_fitness_outcome(
    inp: &Mpnn3dOnlyEvalInput<'_>,
    cache: &mut ChainMpnnCache,
) -> Option<FitnessEvalOutcome> {
    let active_3d = inp.p3d.active_3d_residues();
    if inp.mature_residues.is_empty()
        || active_3d.is_empty()
        || active_3d.len() != inp.p3d.atoms0.len()
        || inp.p3d.atoms0.len() > MAX_MPNN_RESIDUES
    {
        return None;
    }
    if let Some(parent) = inp.explicit_parent {
        return evaluate_mpnn_3d_only_with_explicit_parent(inp, parent, active_3d, cache);
    }
    let ddg_out = cache.eval_protein_mpnn(Some(inp.mpnn_models), inp.p3d, active_3d)?;
    let ref_to_atom: Vec<Option<usize>> = (0..active_3d.len()).map(Some).collect();
    let buried_core_mask = build_buried_core_atom_mask(inp.p3d);
    let atom_reliability =
        cache.build_atom_reliability_for_ref(inp.p3d, active_3d, &ref_to_atom, None);
    let indel_3d_sites =
        cache.finalize_indel_3d_sites(inp.p3d, &atom_reliability, Some(&ddg_out.ddg_log_odds));
    let template_acc = inp.p3d.resolved_3d.primary_accession.clone();
    let mut res = evaluate_mpnn_3d_only_construct_with_options(
        inp.mature_residues,
        active_3d,
        &ref_to_atom,
        &ddg_out.ddg_log_odds,
        Mpnn3dOnlyOptions {
            buried_core_atom_mask: Some(&buried_core_mask),
            parent_folded_core_span: None,
            indel_3d_sites: Some(&indel_3d_sites),
        },
        template_acc.clone(),
    );
    if res.aligned_positions == 0
        || res.summary.reference_pct_id < MIN_MPNN_3D_ONLY_IDENTITY_PCT
        || res.template_coverage_frac < MIN_MPNN_3D_ONLY_COVERAGE_FRAC
    {
        return None;
    }
    // INV-PR3-ANCHOR-COMPILE-TIME-1: standalone 3D scoring without explicit `parent` ALWAYS emits
    // `ReferenceAnchor::StructureTemplate` — making "cluster centroid" / "Hopf et al., 2017"
    // unrepresentable at compile time.
    let anchor = ReferenceAnchor::StructureTemplate {
        template_acc,
        explicit_cluster: inp.explicit_cluster_selector,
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

    // 2. Explicit `--cluster-id` / `--family` reference anchor -> full bit-calibrated classification.
    if inp.explicit_cluster_selector {
        return Some(FitnessEvalOutcome::scored_with_aligned_cols(
            res.summary,
            anchor,
            res.aligned_positions,
        ));
    }

    // 3. INV-PR3-WT-MPNN-ZERO-FPR-2: Unanchored non-exact `.p3d` template comparisons NEVER
    // escalate into `EVOLUTIONARY_FITNESS_DESTABILIZING` (protecting intact WT proteins such as
    // WT eGFP against engineered mutant crystals like `6L27_A`; `wt_destabilizing_fpr == 0.0000`).
    Some(FitnessEvalOutcome::AbstainedUnanchoredOrtholog {
        aligned_pct_id: res.summary.reference_pct_id,
        reference: anchor,
    })
}

/// Owned 3D indel physics bundle backing [`Indel3dContext`] for single-construct and batch scoring
/// both with and without installed `ProteinMPNN` weights (`INV-INDEL-3D-PHYSICS-1`).
pub(crate) struct PreparedIndel3dBundle {
    pub(crate) sites: Vec<Indel3dAtomSite>,
    pub(crate) col_to_atom: Vec<Option<usize>>,
    pub(crate) msa_context: MsaFusionContext,
}

impl PreparedIndel3dBundle {
    #[inline]
    pub(crate) fn as_context(&self) -> Indel3dContext<'_> {
        Indel3dContext {
            sites: &self.sites,
            col_to_atom: &self.col_to_atom,
            msa_context: self.msa_context,
        }
    }
}

/// Computes `MsaFusionContext` (`eff_neff`, `wt_id_frac`) from `ref_residues` aligned to `table`.
#[expect(
    clippy::cast_precision_loss,
    reason = "Protein lengths <= 16384 fit losslessly in f32"
)]
fn compute_msa_fusion_context(
    table: &HoistedClusterEpistasisTable,
    ref_residues: &[Residue],
    ref_to_col: &[Option<usize>],
) -> MsaFusionContext {
    let mut aligned = 0usize;
    let mut identical = 0usize;
    for (r_idx, &opt_col) in ref_to_col.iter().enumerate().take(ref_residues.len()) {
        if let Some(col_idx) = opt_col
            && let Some(&cent_aa) = table.centroid_residues.get(col_idx)
        {
            aligned += 1;
            if cent_aa == ref_residues[r_idx] {
                identical += 1;
            }
        }
    }
    let wt_id_frac = if aligned == 0 {
        0.0
    } else {
        (identical as f32) / (aligned as f32)
    };
    MsaFusionContext::new_sanitized(table.effective_neff, wt_id_frac)
}

/// Prepares a per-reference [`PreparedIndel3dBundle`] for `(table, ref_residues, p3d)`.
///
/// Works for any chain length (including `> MAX_MPNN_RESIDUES`) and when `mpnn_models` is `None`
/// or `allow_mpnn == false`, degrading cleanly to geometry-only `Indel3dAtomSite` scoring with
/// `mpnn_info_unit = OptionalUnitQ8::NONE` (`INV-INDEL-3D-PHYSICS-1`).
pub(crate) fn prepare_indel_3d_bundle(
    table: &HoistedClusterEpistasisTable,
    ref_residues: &[Residue],
    p3d: &PrecomputedCluster3d,
    mpnn_models: Option<&MpnnModelSet>,
    allow_mpnn: bool,
    cache: &mut ChainMpnnCache,
) -> Option<PreparedIndel3dBundle> {
    if p3d.atoms0.is_empty() || ref_residues.is_empty() || table.centroid_residues.is_empty() {
        return None;
    }
    let (overlaid_ref, ref_to_atom) = overlay_reference_onto_p3d_template(p3d, ref_residues)?;
    let ref_to_col = project_ref_to_centroid_cols(ref_residues, &table.centroid_residues);
    let atom_reliability = cache.build_atom_reliability_for_ref(
        p3d,
        ref_residues,
        &ref_to_atom,
        Some((table, &ref_to_col)),
    );
    let ddg_out = if allow_mpnn && p3d.atoms0.len() <= MAX_MPNN_RESIDUES {
        cache.eval_protein_mpnn(mpnn_models, p3d, &overlaid_ref)
    } else {
        None
    };
    let sites = cache.finalize_indel_3d_sites(
        p3d,
        &atom_reliability,
        ddg_out.as_deref().map(|o| o.ddg_log_odds.as_slice()),
    );
    let mut col_to_atom = vec![None; table.centroid_residues.len()];
    for (r_idx, &opt_col) in ref_to_col.iter().enumerate() {
        if let (Some(col_idx), Some(atom_idx)) = (opt_col, ref_to_atom[r_idx])
            && col_idx < col_to_atom.len()
            && col_to_atom[col_idx].is_none()
        {
            col_to_atom[col_idx] = Some(atom_idx);
        }
    }
    let msa_context = compute_msa_fusion_context(table, ref_residues, &ref_to_col);
    Some(PreparedIndel3dBundle {
        sites,
        col_to_atom,
        msa_context,
    })
}

/// Owned bundle backing [`pvault_core::epistasis::BatchMpnnContext`] and [`Indel3dContext`] for
/// Mode 1 (`MsaPlusMpnn3d`) hoisted batch leaderboard and windowed DMS scoring conditioned on
/// `Q_overlaid`.
pub(crate) struct PreparedBatchMpnnBundle {
    pub(crate) scale: MpnnEnsembleScale,
    pub(crate) col_to_mpnn_atom: Vec<Option<usize>>,
    pub(crate) ddg_out: Arc<MpnnTiedDdgOutput>,
    pub(crate) atom_reliability: Vec<SiteFusionReliability>,
    pub(crate) indel_3d_sites: Vec<Indel3dAtomSite>,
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

    #[inline]
    pub(crate) fn as_indel_3d_context(&self) -> Indel3dContext<'_> {
        Indel3dContext {
            sites: &self.indel_3d_sites,
            col_to_atom: &self.col_to_mpnn_atom,
            msa_context: self.scale.msa_context,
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
    let indel_3d_sites =
        cache.finalize_indel_3d_sites(p3d, &atom_reliability, Some(&ddg_out.ddg_log_odds));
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
        indel_3d_sites,
    })
}
