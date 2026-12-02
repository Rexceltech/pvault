//! 3D `PROSS` / `SolubleMPNN` Surface Solubilization & `SERp` Crystallization Rescue Engine
//! (`pvault_audit::rescue`).
//!
//! Extracted from `surface_and_rescue.rs` to isolate rescue abstention ADTs, Bjellqvist (1993)
//! colloidal pH 7.40 charge guards, VHH FR2 hallmark protection, depth-gated `PROSS` +
//! `SolubleMPNN` orchestration, and standalone orphan 3D rescue into a cohesive module.

use crate::chain_eval::{
    ChainTopologyClass, DeepCladeEvidence, ProssDeepCladeEvidence, RescueReportMeta,
    RescueTrackOutcome,
};
use crate::crop_3d::GlobularFoldAuthority;
use crate::projection::{AtomEvolutionaryPriorInput, build_atom_evolutionary_priors_with_input};
use crate::structural_model::{DomainEvoView, ProjectedDomain3d};
#[cfg(test)]
use crate::surface_and_rescue::Chain3dSurfaceAndContacts;
use crate::surface_and_rescue::Cluster3dConstructEvalRequest;
use pvault_core::biophysics::{ConstructCompartmentIntent, SolubleCoreCropDto};
use pvault_core::types::{
    CentroidCol0, ClusterId, Construct, ConstructPos1, FrameMaskRef, Residue,
};
#[cfg(test)]
use pvault_core::types::{ModelAtom, PolypeptideSlice};
use pvault_query::reader::{CladeConservationProfile, HoistedClusterEpistasisTable};
use pvault_query::service::ConstructRescueReportDto;
#[cfg(test)]
use pvault_query::service::discovery::PrecomputedCluster3d;
use pvault_storage::backend::VaultStorage;

/// Request descriptor for [`crate::VaultAuditExt::evaluate_construct_rescue_report_for_intent`].
pub struct ClusterRescueEvalSpec<'a> {
    pub cluster_id: ClusterId,
    pub construct_residues: &'a [Residue],
    pub intent: ConstructCompartmentIntent,
    pub clade_profile: &'a CladeConservationProfile,
    pub hoisted: &'a HoistedClusterEpistasisTable,
    pub max_mutations: usize,
    pub max_patches: usize,
}

/// Minimum effective MSA depth (`Neff >= 20.0`) required to emit Goldenzweig et al. (2016)
/// *Mol. Cell* 63:337–346 PROSS surface-solubilizing point mutations without synthetic 3Di
/// pseudocount priors (`INV-S3B-PROSS-DEPTH-AND-REBASE-1`).
pub(crate) const MIN_PROSS_MSA_NEFF: f32 = 20.0;

/// Single-source-of-truth abstention state recorded by the 3D PROSS rescue evaluator so
/// `PROSS_RESCUE_SKIPPED` diagnostics match actual mutation gating across multi-cluster sums,
/// multidomain chains, rounding boundaries, colloidal charge filtering, immunoglobulin variable
/// domains, and standalone orphan fallback (`INV-SCI-EXTERNAL-ORACLE-1`,
/// `INV-D2-PROSS-COLLOIDAL-GUARD-6`, `INV-W1B-IGV-PROSS-5`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum ProssRescueAbstention {
    NoLinked3d,
    ShallowClade {
        clade_neff: f32,
        sampled_rows: u16,
    },
    OrphanNoCluster,
    ColloidalChargeBlocked,
    AntibodyIgV,
    /// Outer-membrane $\beta$-barrel (OMP) carrying lipid-facing transmembrane $\beta$-strands
    /// incompatible with Goldenzweig et al. (2016) soluble cytosolic PROSS surface solubilization.
    OuterMembraneBetaBarrel,
    /// Integral transmembrane helices retained under Cytosolic intent (`MultiPassTm` or uncropped
    /// TM-retaining `SinglePassTm`); soluble PROSS/SERp/Cys-scrubbing abstained (`INV-AUDIT-ADT-TRUST-7`).
    FatalTmTopologyConflict,
    /// Integral membrane intent (`P1-2`): shared `ChainEligibility` abstention across PROSS & `SERp`.
    MembraneIntent,
    /// Non-globular / extended fold authority (`P1-2`): shared `ChainEligibility` abstention across PROSS & `SERp`.
    NonGlobularFold,
    /// Exposed `SAP-8Å` hydrophobic patch sites existed (`sap_qualifying_sites > 0` or `max_sap_8a >= 0.85`),
    /// yet every candidate was gated out by conservation, protection, backbone, redox, or MPNN vetoes;
    /// reports per-gate rejection counts via `PROSS_RESCUE_SKIPPED` (`INV-T1-4`, `INV-AUDIT-RETIRE-PROSS-NONE-NEEDED-3`).
    AllCandidatesGatedOut {
        gate_rejections: pvault_3d::ProssGateRejectionCounts,
        max_sap_8a: f32,
    },
}

/// Closed 1-byte post-crop-aware mutagenic rescue eligibility ADT governing `PROSS`, `SERp`, and
/// `cys_scrubbed` synthesis (`size_of == 1`, `Option == 1`, `INV-AUDIT-ADT-TRUST-7`, `AUDIT-KI-01`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum RescueEligibility {
    Eligible = 1,
    AbstainedNotRequested = 2,
    AbstainedFatalTopologyConflict = 3,
    AbstainedMembraneIntent = 4,
}

const _: () = assert!(core::mem::size_of::<RescueEligibility>() == 1);
const _: () = assert!(core::mem::size_of::<Option<RescueEligibility>>() == 1);

impl RescueEligibility {
    /// Resolves post-crop mutagenic rescue eligibility from `(include_rescue, intent, topology,
    /// active_crop)`:
    /// - Under `Membrane` intent, abstains across `PROSS`, `SERp`, and `cys_scrubbed` to protect
    ///   lipid-facing transmembrane helices and native extracellular disulfides (`AUDIT-KI-01`).
    /// - Under `Cytosolic` intent, vetoes `OuterMembraneBetaBarrel`, `MultiPassTm`, and any
    ///   `SinglePassTm` whose crop still retains a transmembrane helix.
    /// - Preserves eligibility when a `SinglePassTm` chain crops cleanly to a 0-TM soluble core.
    #[inline]
    #[must_use]
    pub(crate) fn resolve(
        include_rescue: bool,
        intent: ConstructCompartmentIntent,
        topology: ChainTopologyClass,
        active_crop: &SolubleCoreCropDto,
    ) -> Self {
        if !include_rescue {
            return Self::AbstainedNotRequested;
        }
        if intent == ConstructCompartmentIntent::Membrane {
            return Self::AbstainedMembraneIntent;
        }
        if intent == ConstructCompartmentIntent::Cytosolic {
            let fatal_tm_conflict = match topology {
                ChainTopologyClass::OuterMembraneBetaBarrel | ChainTopologyClass::MultiPassTm => {
                    true
                }
                ChainTopologyClass::SinglePassTm => {
                    !active_crop.crop_applied || active_crop.contains_transmembrane_helix()
                }
                ChainTopologyClass::Globular => false,
            };
            if fatal_tm_conflict {
                return Self::AbstainedFatalTopologyConflict;
            }
        }
        Self::Eligible
    }

    #[inline]
    #[must_use]
    pub(crate) const fn is_eligible(self) -> bool {
        matches!(self, Self::Eligible)
    }
}

/// Shared single-source-of-truth globular rescue eligibility gate governing BOTH `PROSS` and
/// `SERp` across `rescue.rs` and `composite_3d.rs` (`P1-2`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum GlobularRescueEligibility {
    Eligible,
    MembraneIntent,
    NonGlobularFold,
}

impl GlobularRescueEligibility {
    #[inline]
    #[must_use]
    pub(crate) fn evaluate(
        intent: ConstructCompartmentIntent,
        fold_authority: Option<crate::crop_3d::GlobularFoldAuthority>,
    ) -> Self {
        if intent == ConstructCompartmentIntent::Membrane {
            Self::MembraneIntent
        } else if fold_authority == Some(crate::crop_3d::GlobularFoldAuthority::NonGlobularExtended)
        {
            Self::NonGlobularFold
        } else {
            Self::Eligible
        }
    }
}

/// Single-source-of-truth abstention state recorded by the 3D `SERp` crystallization patch evaluator
/// (`INV-D2-SERP-APPLICABILITY-5`, `INV-W1B-COLLOIDAL-SHARED-6`, `INV-W4A-7`, Goldschmidt et al. 2007).
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) enum SerpRescueAbstention {
    NonGlobularFold,
    MembraneIntent,
    FatalTmTopologyConflict,
    NoLinked3d,
    ColloidalChargeBlocked,
    ShallowClade { clade_neff: f32, sampled_rows: u16 },
    OrphanNoCluster,
}

#[cfg(test)]
pub(crate) struct RescueEval3dContext<'a> {
    pub(crate) precomputed_3d: Option<&'a PrecomputedCluster3d>,
    pub(crate) cached_active_hse: Option<&'a [pvault_3d::ResidueSpatialHotspot]>,
    pub(crate) projection: Option<&'a crate::projection::AtomConstructProjection>,
    pub(crate) quaternary_interface_mask: Option<FrameMaskRef<'a, Construct>>,
    pub(crate) cofactor_pocket_mask: Option<FrameMaskRef<'a, Construct>>,
    pub(crate) construct_topology_exclude_mask: Option<FrameMaskRef<'a, Construct>>,
    pub(crate) atom_topology_exclude_mask: Option<FrameMaskRef<'a, ModelAtom>>,
    pub(crate) metal_coordinated_construct_positions: Option<&'a [ConstructPos1]>,
    pub(crate) intent: ConstructCompartmentIntent,
    pub(crate) fold_authority: Option<GlobularFoldAuthority>,
    pub(crate) raw_non_titratable_cys_masked: u16,
    pub(crate) antibody_ig_v: bool,
    pub(crate) topology_class: ChainTopologyClass,
    pub(crate) active_vault_name: Option<&'a str>,
    pub(crate) mpnn_models: Option<&'a pvault_query::service::MpnnModelSet>,
}

impl<S: VaultStorage> crate::AuditSvc<'_, S> {
    /// Evaluates the unified wet-lab construct rescue & expression advisor report (`E16` PROSS/SolubleMPNN
    /// surface solubilization, `E18` `SERp` crystallization patch advisor, and `E19` multi-branch
    /// N-Degron & `MAP` half-life audit).
    #[must_use]
    pub(crate) fn evaluate_construct_rescue_report(
        self,
        cluster_id: ClusterId,
        construct_residues: &[Residue],
        clade_profile: &CladeConservationProfile,
        hoisted: &HoistedClusterEpistasisTable,
        max_mutations: usize,
        max_patches: usize,
    ) -> ConstructRescueReportDto {
        self.evaluate_construct_rescue_report_for_intent(&ClusterRescueEvalSpec {
            cluster_id,
            construct_residues,
            intent: ConstructCompartmentIntent::Cytosolic,
            clade_profile,
            hoisted,
            max_mutations,
            max_patches,
        })
    }

    /// Evaluates 3D PROSS/SERp rescue for `spec` with explicit [`ConstructCompartmentIntent`]
    /// compartment isolation (`INV-3D-COMPARTMENT-AND-DOMAIN-DIPOLE-1`).
    #[must_use]
    pub(crate) fn evaluate_construct_rescue_report_for_intent(
        self,
        spec: &ClusterRescueEvalSpec<'_>,
    ) -> ConstructRescueReportDto {
        self.evaluate_cluster_3d_surface_and_rescue(&Cluster3dConstructEvalRequest {
            cluster_id: spec.cluster_id,
            construct_residues: spec.construct_residues,
            intent: spec.intent,
            rescue_spec: Some((
                spec.clade_profile,
                spec.hoisted,
                spec.max_mutations,
                spec.max_patches,
            )),
        })
        .construct_rescue
        .unwrap_or_else(no_3d_rescue_report)
    }

    #[cfg(test)]
    pub(crate) fn evaluate_construct_rescue_report_with_3d(
        construct_slice: PolypeptideSlice<'_>,
        clade_profile: &CladeConservationProfile,
        hoisted: &HoistedClusterEpistasisTable,
        ctx_3d: &RescueEval3dContext<'_>,
        caps: (usize, usize),
    ) -> ConstructRescueReportDto {
        Self::evaluate_construct_rescue_report_with_3d_and_abstention(
            construct_slice,
            clade_profile,
            hoisted,
            ctx_3d,
            caps,
        )
        .0
    }

    #[cfg(test)]
    pub(crate) fn evaluate_construct_rescue_report_with_3d_and_abstention(
        construct_slice: PolypeptideSlice<'_>,
        clade_profile: &CladeConservationProfile,
        hoisted: &HoistedClusterEpistasisTable,
        ctx_3d: &RescueEval3dContext<'_>,
        caps: (usize, usize),
    ) -> (
        ConstructRescueReportDto,
        Option<ProssRescueAbstention>,
        Option<SerpRescueAbstention>,
    ) {
        let mut mpnn_cache = crate::chain_eval::mpnn::ChainMpnnCache::default();
        evaluate_single_domain_rescue_for_test(
            construct_slice,
            Some((clade_profile, hoisted)),
            ctx_3d,
            caps,
            &mut mpnn_cache,
        )
    }
}

/// Converts unified [`RescueTrackOutcome`] pairs + [`RescueReportMeta`] into a wire
/// [`ConstructRescueReportDto`] (shared by cluster-scoped rescue and tests).
#[must_use]
pub(crate) fn rescue_outcomes_to_report_dto(
    pross_outcome: RescueTrackOutcome<pvault_3d::ProssRescueMutationDto, ProssRescueAbstention>,
    serp_outcome: RescueTrackOutcome<pvault_3d::SerpPatchDto, SerpRescueAbstention>,
    rescue_meta: Option<RescueReportMeta>,
) -> ConstructRescueReportDto {
    let pross_rescue_mutations = match pross_outcome {
        RescueTrackOutcome::Proposed(v) => v,
        RescueTrackOutcome::NotRequested
        | RescueTrackOutcome::NoneNeeded
        | RescueTrackOutcome::Skipped(_) => Vec::new(),
    };
    let serp_patches = match serp_outcome {
        RescueTrackOutcome::Proposed(v) => v,
        RescueTrackOutcome::NotRequested
        | RescueTrackOutcome::NoneNeeded
        | RescueTrackOutcome::Skipped(_) => Vec::new(),
    };
    let (pross_rescue_source, rescue_note) = match rescue_meta {
        Some(m) => (m.pross_rescue_source, m.rescue_note),
        None => (None, None),
    };
    ConstructRescueReportDto {
        pross_rescue_mutations,
        pross_rescue_source,
        serp_patches,
        rescue_note,
    }
}

/// Marks every Muyldermans (2013) camelid VHH FR2 hydrophilic hallmark tetrad
/// (`F/Y/V37, E/Q44, R45, F/G/L/W47` anchored on conserved `Trp36` motif
/// `W[FYV]RQ.PG[KQ][EQ]R.[FGLW]`) as `is_protected_site = true` across `priors`
/// (`INV-S3A-VHH-FR2-2`), preventing `SERp`/`PROSS` from mutating solubilizing FR2 residues.
pub(crate) fn protect_camelid_vhh_fr2_hallmark_priors(
    construct_residues: &[Residue],
    priors: &mut [pvault_3d::ResidueEvolutionaryPrior],
) {
    const VHH_FR2_MOTIF_LEN: usize = 12;
    const VHH_FR2_HALLMARK_OFFSETS: [usize; 4] = [1, 8, 9, 11];
    if construct_residues.len() < VHH_FR2_MOTIF_LEN || priors.is_empty() {
        return;
    }
    let mut protected_positions: Vec<pvault_core::types::ConstructPos1> = Vec::new();
    for i in 0..=(construct_residues.len() - VHH_FR2_MOTIF_LEN) {
        let w = &construct_residues[i..i + VHH_FR2_MOTIF_LEN];
        let is_vhh_fr2 = w[0] == Residue::W
            && matches!(w[1], Residue::F | Residue::Y | Residue::V)
            && w[2] == Residue::R
            && w[3] == Residue::Q
            && w[5] == Residue::P
            && w[6] == Residue::G
            && matches!(w[7], Residue::K | Residue::Q)
            && matches!(w[8], Residue::E | Residue::Q)
            && w[9] == Residue::R
            && matches!(w[11], Residue::F | Residue::G | Residue::L | Residue::W);
        if !is_vhh_fr2 {
            continue;
        }
        for off in VHH_FR2_HALLMARK_OFFSETS {
            if let Some(pos1) = pvault_core::types::ConstructPos1::try_from_usize(i + off + 1) {
                protected_positions.push(pos1);
            }
        }
    }
    if protected_positions.is_empty() {
        return;
    }
    protected_positions.sort_unstable();
    protected_positions.dedup();
    for prior in priors {
        if let Some(cpos) = prior.construct_pos
            && protected_positions.binary_search(&cpos).is_ok()
        {
            prior.is_protected_site = true;
        }
    }
}

pub(crate) fn build_single_sequence_clade_and_hoisted(
    residues: &[Residue],
) -> (
    pvault_query::reader::CladeConservationProfile,
    pvault_core::epistasis::HoistedClusterEpistasisTable,
) {
    let cid = ClusterId::new(1).unwrap_or(ClusterId::ZERO);
    let single_clade = pvault_query::reader::CladeConservationProfile {
        cluster_id: cid,
        matched_seq_count: 1,
        total_cluster_seqs: 1,
        neff: 1.0,
        neff_per_sqrt_len: 1.0,
        foldability_tier: pvault_query::reader::FoldabilityTier::InsufficientShallow,
        centroid_residues: residues.to_vec(),
        columns: residues
            .iter()
            .enumerate()
            .filter_map(|(idx, &r)| {
                let col_idx = CentroidCol0::try_from_usize(idx)?;
                let mut counts = [0u32; Residue::COUNT];
                counts[r.as_usize()] = 1;
                Some(pvault_query::reader::ColumnConservationStats::from_counts(
                    col_idx, &counts, 1, r,
                ))
            })
            .collect(),
    };
    let single_hoisted = pvault_core::epistasis::HoistedClusterEpistasisTable::from_input(
        pvault_core::epistasis::HoistedEpistasisBuildInput {
            centroid_residues: residues.to_vec(),
            sampled_rows: 1,
            effective_neff: 1.0,
            col_residue_masks: Vec::new(),
            dms_delta_e: vec![[0.0; 20]; residues.len()],
            ultraconserved_flags: vec![false; residues.len()],
            dominant_residues: residues.to_vec(),
            epistasis_report: pvault_core::epistasis::ColumnEpistasisReport {
                cluster_id: cid,
                evaluated_seqs: 1,
                active_columns: 0,
                coordinate_frame: pvault_core::epistasis::EpistasisCoordinateFrame::Centroid,
                top_couplings: Vec::new(),
            },
            apc_init: pvault_core::epistasis::ApcMiInitMode::ComputeIfDeep,
        },
    );
    (single_clade, single_hoisted)
}

pub(crate) fn no_3d_rescue_report() -> ConstructRescueReportDto {
    ConstructRescueReportDto {
        pross_rescue_mutations: Vec::new(),
        pross_rescue_source: None,
        serp_patches: Vec::new(),
        rescue_note: Some(
            "No linked .p3d 3D structure for cluster; 3D PROSS/SERp rescue omitted.".to_owned(),
        ),
    }
}

#[inline]
#[expect(
    clippy::cast_possible_truncation,
    reason = "Bounded polypeptide net charge at pH 7.40 fits finite IEEE-754 f32"
)]
fn evaluate_bjellqvist_ph74_state(
    comp: pvault_core::biophysics::AaComposition,
    masked_cys: u16,
) -> (bool, f32, f32) {
    let (masked, _) = comp.without_titratable_cys(masked_cys);
    let pi = (masked.isoelectric_point() * 100.0).round() / 100.0;
    let crashes = pvault_core::biophysics::is_in_ph74_isoelectric_zone(pi);
    let z74 = ((masked.net_charge_at_ph_f64(7.40) as f32) * 100.0).round() / 100.0;
    (crashes, pi, z74)
}

/// Cohesive slice-plus-origin frame enabling position-aware terminal `pKa` updates in
/// [`ColloidalChargeGuard`] (`BjellqvistPi-v2`).
#[derive(Copy, Clone, Debug)]
pub(crate) struct ColloidalSliceFrame<'a> {
    pub(crate) residues: &'a [Residue],
    pub(crate) start_1based: u16,
}

impl<'a> ColloidalSliceFrame<'a> {
    #[inline]
    #[must_use]
    pub(crate) const fn full(residues: &'a [Residue]) -> Self {
        Self {
            residues,
            start_1based: 1,
        }
    }

    #[inline]
    #[must_use]
    pub(crate) const fn at(residues: &'a [Residue], start_1based: u16) -> Self {
        Self {
            residues,
            start_1based,
        }
    }
}

/// Optional-position substitution entry evaluated by [`ColloidalChargeGuard`].
#[derive(Copy, Clone, Debug)]
pub(crate) struct PositionedSub {
    pub(crate) pos_1based: Option<u16>,
    pub(crate) wt: Residue,
    pub(crate) target: Residue,
}

/// Shared stack-allocated Bjellqvist (1993, 1994) pH 7.40 colloidal charge guard applied cumulatively
/// across both `PROSS` point mutations and `SERp` crystallization patches (`Derewenda 2004`,
/// `Goldschmidt 2007`, `Trevino 2007`; `INV-D2-PROSS-COLLOIDAL-GUARD-6`, `INV-W1B-COLLOIDAL-SHARED-6`).
#[derive(Copy, Clone, Debug)]
pub(crate) struct ColloidalChargeGuard {
    cur_comp: pvault_core::biophysics::AaComposition,
    slice_start_1based: u16,
    slice_len: usize,
    masked_cys: u16,
    wt_crashes: bool,
    wt_verdict: pvault_core::biophysics::BufferZoneVerdict,
    wt_abs_z: f32,
    wt_pi_dist: f32,
}

impl ColloidalChargeGuard {
    /// Initializes a guard from wild-type `wt_slice` (starting at 1-based position `1`) and
    /// verified `masked_cys` count, returning `None` on empty slices.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn new(wt_slice: &[Residue], masked_cys: u16) -> Option<Self> {
        Self::new_in_frame(ColloidalSliceFrame::full(wt_slice), masked_cys)
    }

    /// Initializes a position-aware guard from [`ColloidalSliceFrame`] and verified `masked_cys`,
    /// returning `None` on empty slices.
    #[must_use]
    pub(crate) fn new_in_frame(frame: ColloidalSliceFrame<'_>, masked_cys: u16) -> Option<Self> {
        if frame.residues.is_empty() {
            return None;
        }
        let cur_comp = pvault_core::biophysics::AaComposition::from_residues(frame.residues);
        let (wt_crashes, wt_pi, wt_z74) = evaluate_bjellqvist_ph74_state(cur_comp, masked_cys);
        let wt_verdict = pvault_core::biophysics::classify_buffer_zone_ph74(wt_pi);
        Some(Self {
            cur_comp,
            slice_start_1based: frame.start_1based,
            slice_len: frame.residues.len(),
            masked_cys,
            wt_crashes,
            wt_verdict,
            wt_abs_z: wt_z74.abs(),
            wt_pi_dist: (wt_pi - 7.40).abs(),
        })
    }

    /// Tentatively evaluates the combined effect of `subs` on a stack copy of `cur_comp` without
    /// mutating state, updating N/C-terminal `pKa` via `with_substitution_at_pos` whenever
    /// a mutation targets position `0` or `slice_len - 1`.
    #[must_use]
    pub(crate) fn can_accept_positioned_substitutions(
        &self,
        subs: &[PositionedSub],
    ) -> Option<pvault_core::biophysics::AaComposition> {
        if subs.is_empty() {
            return None;
        }
        let next_comp = subs.iter().fold(self.cur_comp, |c, sub| {
            if let Some(pos1) = sub.pos_1based
                && let Some(rel0) = pos1.checked_sub(self.slice_start_1based)
            {
                let idx0 = usize::from(rel0);
                if idx0 < self.slice_len {
                    return c.with_substitution_at_pos(idx0, self.slice_len, sub.wt, sub.target);
                }
            }
            c.with_substitution(sub.wt, sub.target)
        });
        let (cand_crashes, cand_pi, cand_z74) =
            evaluate_bjellqvist_ph74_state(next_comp, self.masked_cys);
        let cand_verdict = pvault_core::biophysics::classify_buffer_zone_ph74(cand_pi);
        let crosses_into_crash = self.wt_verdict
            != pvault_core::biophysics::BufferZoneVerdict::IsoelectricCrash
            && cand_verdict == pvault_core::biophysics::BufferZoneVerdict::IsoelectricCrash;
        let regresses = crosses_into_crash
            || (cand_crashes
                && (!self.wt_crashes
                    || cand_z74.abs() + 0.01 < self.wt_abs_z
                    || (cand_pi - 7.40).abs() + 0.01 < self.wt_pi_dist));
        (!regresses).then_some(next_comp)
    }

    #[inline]
    pub(crate) fn commit_composition(&mut self, next_comp: pvault_core::biophysics::AaComposition) {
        self.cur_comp = next_comp;
    }

    /// Derives the Bjellqvist pH 7.40 charge-sign exclusion policy for per-site `PROSS` target
    /// selection by probing virtual neutral-to-acidic (`+D`) and neutral-to-basic (`+K`) single
    /// substitutions against [`Self::can_accept_positioned_substitutions`] (zero formula
    /// duplication; `INV-PROSS-COLLOIDAL-TARGET-FALLBACK-1`).
    #[must_use]
    pub(crate) fn derive_pross_charge_sign_policy(
        &self,
    ) -> pvault_3d::ProssColloidalChargeSignPolicy {
        const NEUTRAL_PROBES: [Residue; 13] = [
            Residue::A,
            Residue::G,
            Residue::V,
            Residue::L,
            Residue::I,
            Residue::W,
            Residue::F,
            Residue::M,
            Residue::P,
            Residue::S,
            Residue::T,
            Residue::N,
            Residue::Q,
        ];
        let counts = self.cur_comp.canonical_counts();
        let Some(probe_wt) = NEUTRAL_PROBES
            .into_iter()
            .find(|&r| counts.get(r.as_usize()).copied().unwrap_or(0) > 0)
        else {
            return pvault_3d::ProssColloidalChargeSignPolicy::AllowAll;
        };
        let acidic_ok = self
            .can_accept_positioned_substitutions(&[PositionedSub {
                pos_1based: None,
                wt: probe_wt,
                target: Residue::D,
            }])
            .is_some();
        let basic_ok = self
            .can_accept_positioned_substitutions(&[PositionedSub {
                pos_1based: None,
                wt: probe_wt,
                target: Residue::K,
            }])
            .is_some();
        match (acidic_ok, basic_ok) {
            (true, true) => pvault_3d::ProssColloidalChargeSignPolicy::AllowAll,
            (false, true) => pvault_3d::ProssColloidalChargeSignPolicy::ExcludeAcidic,
            (true, false) => pvault_3d::ProssColloidalChargeSignPolicy::ExcludeBasic,
            (false, false) => pvault_3d::ProssColloidalChargeSignPolicy::ExcludeAllCharged,
        }
    }

    /// Atomically evaluates and commits positionless `subs` on `cur_comp`.
    #[cfg(test)]
    pub(crate) fn try_accept_substitutions(&mut self, subs: &[(Residue, Residue)]) -> bool {
        let positioned: Vec<PositionedSub> = subs
            .iter()
            .map(|&(wt, target)| PositionedSub {
                pos_1based: None,
                wt,
                target,
            })
            .collect();
        if let Some(next_comp) = self.can_accept_positioned_substitutions(&positioned) {
            self.commit_composition(next_comp);
            true
        } else {
            false
        }
    }
}

#[inline]
pub(crate) fn classify_crop_tm_topology(
    crop: &SolubleCoreCropDto,
    has_omp_beta_barrel_3d: bool,
) -> ChainTopologyClass {
    let tm_count = u8::try_from(
        crop.topology_spans
            .iter()
            .filter(|s| s.kind == pvault_core::biophysics::TopologySpanKind::TransmembraneHelix)
            .count(),
    )
    .unwrap_or(u8::MAX);
    crate::chain_eval::ChainTopologyClass::classify(
        &crate::chain_eval::biology::ChainTopologyClassifyInput {
            tm_helices: tm_count,
            coiled_coils: 0,
            residues: &[],
            has_omp_beta_barrel_pdom: false,
            has_omp_beta_barrel_3d,
            compartment_flags: crate::chain_eval::biology::CompartmentHintFlags::NONE,
        },
    )
}

/// Stack-allocated lockstep colloidal charge guard enforcing Bjellqvist pH 7.40 stability
/// simultaneously across both a primary synthesized sequence frame (`base.span`) and an optional
/// distinct cleaved mature core frame (`mature_biophys_span`) in $O(1)$ per candidate.
#[derive(Copy, Clone, Debug)]
pub(crate) struct DualSpanColloidalGuard {
    primary: ColloidalChargeGuard,
    secondary: Option<ColloidalChargeGuard>,
}

impl DualSpanColloidalGuard {
    #[must_use]
    pub(crate) fn new(
        primary: ColloidalSliceFrame<'_>,
        secondary: Option<ColloidalSliceFrame<'_>>,
        masked_cys: u16,
    ) -> Option<Self> {
        let primary_guard = ColloidalChargeGuard::new_in_frame(primary, masked_cys)?;
        let secondary_guard = match secondary {
            Some(sec) => Some(ColloidalChargeGuard::new_in_frame(sec, masked_cys)?),
            None => None,
        };
        Some(Self {
            primary: primary_guard,
            secondary: secondary_guard,
        })
    }

    /// Commits `subs` to all active frame guards if and only if EVERY active guard accepts them.
    pub(crate) fn try_accept_positioned_substitutions(&mut self, subs: &[PositionedSub]) -> bool {
        let Some(next_primary) = self.primary.can_accept_positioned_substitutions(subs) else {
            return false;
        };
        let next_secondary = match self.secondary.as_ref() {
            Some(sec) => {
                let Some(next_sec) = sec.can_accept_positioned_substitutions(subs) else {
                    return false;
                };
                Some(next_sec)
            }
            None => None,
        };
        self.primary.commit_composition(next_primary);
        if let (Some(sec), Some(next_sec)) = (self.secondary.as_mut(), next_secondary) {
            sec.commit_composition(next_sec);
        }
        true
    }
}

/// Cumulatively filters ranked `PROSS` mutation candidates against Bjellqvist (1993, 1994) colloidal
/// pH 7.40 precipitation/net-charge safety across `primary` and optional `secondary` frames
/// in lockstep ($O(1)$ per candidate, terminal-position aware).
pub(crate) fn filter_pross_proposals_colloidal_safe_dual(
    primary: ColloidalSliceFrame<'_>,
    secondary: Option<ColloidalSliceFrame<'_>>,
    masked_cys: u16,
    ranked_proposals: &[pvault_3d::ProssRescueMutationDto],
    max_mutations: usize,
) -> Vec<pvault_3d::ProssRescueMutationDto> {
    if ranked_proposals.is_empty() || max_mutations == 0 {
        return Vec::new();
    }
    let Some(mut guard) = DualSpanColloidalGuard::new(primary, secondary, masked_cys) else {
        return Vec::new();
    };
    let mut accepted = Vec::with_capacity(max_mutations.min(ranked_proposals.len()));
    for prop in ranked_proposals {
        if accepted.len() >= max_mutations {
            break;
        }
        let (Ok(wt_b), Ok(tgt_b)) = (u8::try_from(prop.wt_aa), u8::try_from(prop.target_aa)) else {
            continue;
        };
        let (Some(wt_res), Some(tgt_res)) = (Residue::from_ascii(wt_b), Residue::from_ascii(tgt_b))
        else {
            continue;
        };
        if guard.try_accept_positioned_substitutions(&[PositionedSub {
            pos_1based: Some(prop.position_1based.get()),
            wt: wt_res,
            target: tgt_res,
        }]) {
            accepted.push(*prop);
        }
    }
    accepted
}

/// Cumulatively filters ranked `PROSS` mutation candidates against Bjellqvist (1993, 1994) colloidal
/// pH 7.40 precipitation/net-charge safety (`INV-D2-PROSS-COLLOIDAL-GUARD-6`,
/// `INV-W1B-COLLOIDAL-SHARED-6`, `INV-PI-BINARY-CYS-MASK-1`) in $O(1)$ per candidate.
pub(crate) fn filter_pross_proposals_colloidal_safe(
    wt_slice: &[Residue],
    masked_cys: u16,
    ranked_proposals: &[pvault_3d::ProssRescueMutationDto],
    max_mutations: usize,
) -> Vec<pvault_3d::ProssRescueMutationDto> {
    filter_pross_proposals_colloidal_safe_dual(
        ColloidalSliceFrame::full(wt_slice),
        None,
        masked_cys,
        ranked_proposals,
        max_mutations,
    )
}

fn parse_serp_patch_substitutions(
    patch: &pvault_3d::SerpPatchDto,
) -> Option<([PositionedSub; 8], usize)> {
    let mut subs = [PositionedSub {
        pos_1based: None,
        wt: Residue::A,
        target: Residue::A,
    }; 8];
    let mut count = 0usize;
    for raw in &patch.suggested_substitutions {
        let bytes = raw.as_bytes();
        if bytes.len() < 3 || count >= subs.len() {
            return None;
        }
        if !bytes[1..bytes.len() - 1].iter().all(u8::is_ascii_digit) {
            return None;
        }
        let wt_res = Residue::from_ascii(bytes[0])?;
        let tgt_res = Residue::from_ascii(bytes[bytes.len() - 1])?;
        let pos_1based = raw[1..raw.len() - 1].parse::<u16>().ok();
        subs[count] = PositionedSub {
            pos_1based,
            wt: wt_res,
            target: tgt_res,
        };
        count += 1;
    }
    (count > 0).then_some((subs, count))
}

/// Cumulatively filters ranked `SERp` crystallization patches through lockstep
/// [`DualSpanColloidalGuard`] across `primary` and optional `secondary` frames.
pub(crate) fn filter_serp_patches_colloidal_safe_dual(
    primary: ColloidalSliceFrame<'_>,
    secondary: Option<ColloidalSliceFrame<'_>>,
    masked_cys: u16,
    ranked_patches: &[pvault_3d::SerpPatchDto],
    max_patches: usize,
) -> (Vec<pvault_3d::SerpPatchDto>, bool) {
    if ranked_patches.is_empty() || max_patches == 0 {
        return (Vec::new(), false);
    }
    let Some(mut guard) = DualSpanColloidalGuard::new(primary, secondary, masked_cys) else {
        return (Vec::new(), false);
    };
    let mut accepted = Vec::with_capacity(max_patches.min(ranked_patches.len()));
    for patch in ranked_patches {
        if accepted.len() >= max_patches {
            break;
        }
        if let Some((subs, n)) = parse_serp_patch_substitutions(patch)
            && guard.try_accept_positioned_substitutions(&subs[..n])
        {
            accepted.push(patch.clone());
        }
    }
    let all_blocked = accepted.is_empty();
    (accepted, all_blocked)
}

/// Cumulatively filters ranked `SERp` crystallization patches through the shared
/// [`ColloidalChargeGuard`] (`INV-W1B-COLLOIDAL-SHARED-6`), returning `(accepted, all_blocked)`
/// where `all_blocked == true` iff `ranked_patches` was non-empty and every candidate patch was
/// rejected for violating pH 7.40 colloidal stability.
pub(crate) fn filter_serp_patches_colloidal_safe(
    wt_slice: &[Residue],
    masked_cys: u16,
    ranked_patches: &[pvault_3d::SerpPatchDto],
    max_patches: usize,
) -> (Vec<pvault_3d::SerpPatchDto>, bool) {
    filter_serp_patches_colloidal_safe_dual(
        ColloidalSliceFrame::full(wt_slice),
        None,
        masked_cys,
        ranked_patches,
        max_patches,
    )
}

#[derive(Copy, Clone)]
struct TaggedProssCandidate {
    dto: pvault_3d::ProssRescueMutationDto,
    source: pvault_3d::ProssRescueSource,
}

#[derive(Copy, Clone, Default)]
struct UnifiedSerpDepthSummary {
    any_globular_domain: bool,
    any_globular_deep_clade: bool,
    any_real_clade: bool,
    max_shallow_neff: f32,
    max_shallow_rows: u16,
}

#[derive(Default)]
struct UnifiedDomainRescueAccumulator {
    all_scored_serp: Vec<(f32, pvault_3d::SerpPatchDto)>,
    all_ranked_pross: Vec<TaggedProssCandidate>,
    pross_gate_rejections: pvault_3d::ProssGateRejectionCounts,
    max_domain_sap_8a: f32,
    serp_depth: UnifiedSerpDepthSummary,
    any_pross_qualified: bool,
    max_shallow_pross_neff: f32,
    max_shallow_pross_rows: u16,
    max_atoms_len: usize,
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

/// Unified `1..=N` rescue context shared across `audit_construct` (`N = 1` & `N >= 2`),
/// `evaluate_cluster_3d_surface_and_rescue`, and unit tests (`INV-W3-UNIFIED-N1-NGE2-5`).
pub(crate) struct UnifiedRescueCtx<'a> {
    pub(crate) rescue_eligibility: RescueEligibility,
    pub(crate) intent: ConstructCompartmentIntent,
    pub(crate) vault_name: Option<&'a str>,
    pub(crate) rescue_caps: (usize, usize),
    pub(crate) antibody_ig_v: bool,
    pub(crate) topology_class: ChainTopologyClass,
    pub(crate) construct_residues: &'a [Residue],
    pub(crate) evaluated_domains: &'a [(ProjectedDomain3d, Option<DomainEvoView<'a>>)],
    pub(crate) quaternary_interface_mask: FrameMaskRef<'a, Construct>,
    pub(crate) merged_cofactor_pocket_mask: FrameMaskRef<'a, Construct>,
    pub(crate) full_topo_mask: FrameMaskRef<'a, Construct>,
    pub(crate) merged_metal_positions: &'a [ConstructPos1],
    pub(crate) raw_non_titratable_cys_masked: u16,
    pub(crate) mpnn_models: Option<&'a pvault_query::service::MpnnModelSet>,
}

fn accumulate_domain_pross_candidates(
    dom: &ProjectedDomain3d,
    ctx: &UnifiedRescueCtx<'_>,
    mut effective_priors: Vec<pvault_3d::ResidueEvolutionaryPrior>,
    (has_real_clade, deep_pross, clade_neff, sampled_rows): (bool, bool, f32, u16),
    colloidal_charge_policy: pvault_3d::ProssColloidalChargeSignPolicy,
    acc: &mut UnifiedDomainRescueAccumulator,
    mpnn_cache: &mut crate::chain_eval::mpnn::ChainMpnnCache,
) {
    let p3d = dom.template.as_ref();
    let atoms0 = &p3d.atoms0;
    acc.max_atoms_len = acc.max_atoms_len.max(atoms0.len());
    if !has_real_clade {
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
        && let Some(models) = ctx.mpnn_models
        && models.rescue_weights().is_some()
        && let Some(overlaid_q) =
            crate::chain_eval::mpnn::overlay_priors_onto_p3d_template(p3d, &effective_priors)
    {
        mpnn_cache
            .eval_rescue_mpnn(Some(models), p3d, &overlaid_q)
            .map(|(out, _)| out)
    } else {
        None
    };

    if dom.max_sap_8a.is_finite() && dom.max_sap_8a > acc.max_domain_sap_8a {
        acc.max_domain_sap_8a = dom.max_sap_8a;
    }
    if deep_pross {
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
        let outcome = pvault_3d::propose_pross_surface_rescue_ranked_with_options(
            &dom.per_res_hse,
            &effective_priors,
            pvault_3d::ProssRescueOptions {
                backbone_filter,
                quality_track,
                mpnn_guidance: guidance,
                colloidal_charge_policy,
            },
        );
        acc.pross_gate_rejections
            .saturating_add_assign(outcome.gate_rejections);
        acc.all_ranked_pross.extend(
            outcome
                .proposals
                .into_iter()
                .map(|dto| TaggedProssCandidate { dto, source }),
        );
    } else if let Some(out) = mpnn_out.as_deref() {
        acc.any_pross_qualified = true;
        let eff_neff = if has_real_clade { clade_neff } else { 1.0 };
        let outcome = pvault_3d::propose_pross_surface_rescue_ranked_with_options(
            &dom.per_res_hse,
            &effective_priors,
            pvault_3d::ProssRescueOptions {
                backbone_filter,
                quality_track,
                mpnn_guidance: Some(pvault_3d::ProssMpnnGuidance::Mpnn3dOnly {
                    ddg_log_odds: &out.ddg_log_odds,
                    clade_neff: eff_neff,
                }),
                colloidal_charge_policy,
            },
        );
        acc.pross_gate_rejections
            .saturating_add_assign(outcome.gate_rejections);
        acc.all_ranked_pross
            .extend(
                outcome
                    .proposals
                    .into_iter()
                    .map(|dto| TaggedProssCandidate {
                        dto,
                        source: pvault_3d::ProssRescueSource::SolubleMpnn3dOnly,
                    }),
            );
    } else if has_real_clade {
        update_max_shallow_depth(
            &mut acc.max_shallow_pross_neff,
            &mut acc.max_shallow_pross_rows,
            clade_neff,
            sampled_rows,
        );
    }
}

fn accumulate_domain_rescue_tracks(
    dom: &ProjectedDomain3d,
    evo_opt: Option<DomainEvoView<'_>>,
    ctx: &UnifiedRescueCtx<'_>,
    colloidal_charge_policy: pvault_3d::ProssColloidalChargeSignPolicy,
    acc: &mut UnifiedDomainRescueAccumulator,
    mpnn_cache: &mut crate::chain_eval::mpnn::ChainMpnnCache,
) {
    let win_residues = dom.residue_map.extract_residues(ctx.construct_residues);
    let win_slice: &[Residue] = &win_residues;
    let p3d = dom.template.as_ref();
    let active_3d = p3d.active_3d_residues();
    let atoms0 = &p3d.atoms0;

    let fallback_evo;
    let (clade_profile, hoisted, has_real_clade) = if let Some(evo) = evo_opt {
        acc.serp_depth.any_real_clade = true;
        (evo.clade_profile, evo.hoisted, true)
    } else {
        fallback_evo = build_single_sequence_clade_and_hoisted(win_slice);
        (&fallback_evo.0, &fallback_evo.1, false)
    };
    let deep_clade = has_real_clade
        && DeepCladeEvidence::try_new(clade_profile.neff, usize::from(hoisted.sampled_rows))
            .is_some();
    let deep_pross = has_real_clade
        && ProssDeepCladeEvidence::try_new(clade_profile.neff, usize::from(hoisted.sampled_rows))
            .is_some();

    let mut priors = build_atom_evolutionary_priors_with_input(&AtomEvolutionaryPriorInput {
        active_3d_residues: &active_3d[..atoms0.len().min(active_3d.len())],
        construct_residues: win_slice,
        residue_map: Some(&dom.residue_map),
        clade_profile,
        hoisted,
        resolved_3d: &p3d.resolved_3d,
        projection: Some(&dom.projection),
        quaternary_interface_mask: Some(ctx.quaternary_interface_mask),
        cofactor_pocket_mask: Some(ctx.merged_cofactor_pocket_mask),
        construct_topology_exclude_mask: Some(ctx.full_topo_mask),
        atom_topology_exclude_mask: Some(dom.atom_topo_mask.as_ref()),
        metal_coordinated_construct_positions: Some(ctx.merged_metal_positions),
    });
    // INV-S3A-VHH-FR2-2: unconditionally protect camelid VHH FR2 hydrophilic hallmark tetrad
    // across both `N = 1` nanobodies and `N >= 2` tandem/bispecific VHH fusions.
    protect_camelid_vhh_fr2_hallmark_priors(ctx.construct_residues, &mut priors);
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
            if ctx.intent != ConstructCompartmentIntent::Membrane {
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

    if !ctx.topology_class.is_outer_membrane_beta_barrel()
        && !ctx.antibody_ig_v
        && GlobularRescueEligibility::evaluate(ctx.intent, Some(dom.fold_authority))
            == GlobularRescueEligibility::Eligible
    {
        accumulate_domain_pross_candidates(
            dom,
            ctx,
            priors,
            (
                has_real_clade,
                deep_pross,
                clade_profile.neff,
                hoisted.sampled_rows,
            ),
            colloidal_charge_policy,
            acc,
            mpnn_cache,
        );
    }
}

fn resolve_unified_pross_source(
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

fn merge_unified_serp_patches(
    mut all_scored_serp: Vec<(f32, pvault_3d::SerpPatchDto)>,
    depth: UnifiedSerpDepthSummary,
    intent: ConstructCompartmentIntent,
    construct_residues: &[Residue],
    raw_non_titratable_cys_masked: u16,
    max_patches: usize,
) -> (Vec<pvault_3d::SerpPatchDto>, Option<SerpRescueAbstention>) {
    if intent == ConstructCompartmentIntent::Membrane {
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
        construct_residues,
        raw_non_titratable_cys_masked,
        &non_overlapping,
        max_patches,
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

fn finalize_unified_pross_proposals(
    mut all_ranked_pross: Vec<TaggedProssCandidate>,
    mut gate_rejections: pvault_3d::ProssGateRejectionCounts,
    max_domain_sap_8a: f32,
    serp_abstention: Option<SerpRescueAbstention>,
    ctx: &UnifiedRescueCtx<'_>,
) -> (
    Vec<pvault_3d::ProssRescueMutationDto>,
    Option<pvault_3d::ProssRescueSource>,
    Option<ProssRescueAbstention>,
    Option<String>,
) {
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
        let surface_is_clean = gate_rejections.sap_qualifying_sites == 0
            && max_domain_sap_8a < pvault_3d::SAP_8A_PATCH_THRESHOLD;
        if surface_is_clean {
            return (
                Vec::new(),
                None,
                None,
                Some(
                    "3D PROSS surface solubilization completed with 0 qualifying hydrophobic surface patches (solvent-exposed surface is already hydrophilic)."
                        .to_owned(),
                ),
            );
        }
        // INV-PROSS-COLLOIDAL-TARGET-FALLBACK-1: preserve canonical `ColloidalChargeBlocked`
        // abstention semantics when per-site colloidal charge-sign exclusion vetoed every
        // otherwise-passing qualifying hydrophobic site.
        if gate_rejections.colloidal_charge_blocked > 0 {
            return (
                Vec::new(),
                None,
                Some(ProssRescueAbstention::ColloidalChargeBlocked),
                Some(format!(
                    "All {} colloidally-blocked PROSS candidate site(s) moved the construct deeper into the Bjellqvist pH 7.40 isoelectric precipitation zone; PROSS rescue skipped to preserve colloidal stability.",
                    gate_rejections.colloidal_charge_blocked
                )),
            );
        }
        let breakdown = gate_rejections.format_non_zero_breakdown();
        let detail = if breakdown.is_empty() {
            "all exposed hydrophobic patch candidates were gated out".to_owned()
        } else {
            format!("per-gate rejections: {breakdown}")
        };
        return (
            Vec::new(),
            None,
            Some(ProssRescueAbstention::AllCandidatesGatedOut {
                gate_rejections,
                max_sap_8a: max_domain_sap_8a,
            }),
            Some(format!(
                "3D PROSS surface solubilization found {} qualifying hydrophobic site(s) (max SAP-8Å = {max_domain_sap_8a:.2}), but 0 mutations survived evolutionary/structural/protection gates ({detail}).",
                gate_rejections.sap_qualifying_sites
            )),
        );
    }
    let filtered = filter_pross_proposals_colloidal_safe(
        ctx.construct_residues,
        ctx.raw_non_titratable_cys_masked,
        &deduped,
        ctx.rescue_caps.0,
    );
    if filtered.is_empty() {
        return (
            Vec::new(),
            None,
            Some(ProssRescueAbstention::ColloidalChargeBlocked),
            Some(format!(
                "All {} ranked PROSS candidate mutation(s) moved the construct deeper into the Bjellqvist pH 7.40 isoelectric precipitation zone; PROSS rescue skipped to preserve colloidal stability.",
                deduped.len()
            )),
        );
    }
    if filtered.len() < ctx.rescue_caps.0 && filtered.len() < deduped.len() {
        let post_hoc_blocked = u16::try_from(deduped.len() - filtered.len()).unwrap_or(u16::MAX);
        gate_rejections.colloidal_charge_blocked = gate_rejections
            .colloidal_charge_blocked
            .saturating_add(post_hoc_blocked);
    }
    let source = resolve_unified_pross_source(&filtered, &deduped_tagged);
    let note = format_partial_pross_and_serp_rescue_note(
        filtered.len(),
        gate_rejections,
        max_domain_sap_8a,
        serp_abstention,
    );
    (filtered, source, None, note)
}

fn format_partial_pross_and_serp_rescue_note(
    selected_count: usize,
    gate_rejections: pvault_3d::ProssGateRejectionCounts,
    max_domain_sap_8a: f32,
    serp_abstention: Option<SerpRescueAbstention>,
) -> Option<String> {
    let mut notes: Vec<String> = Vec::with_capacity(2);
    if max_domain_sap_8a >= pvault_3d::SAP_8A_PATCH_THRESHOLD {
        let breakdown = gate_rejections.format_non_zero_breakdown();
        if !breakdown.is_empty() {
            let total_qualifying = gate_rejections
                .sap_qualifying_sites
                .max(u16::try_from(selected_count).unwrap_or(u16::MAX));
            notes.push(format!(
                "3D PROSS surface solubilization selected {selected_count} of {total_qualifying} qualifying hydrophobic site(s) (max SAP-8Å = {max_domain_sap_8a:.2}); remaining gated-out sites: {breakdown}."
            ));
        }
    }
    if serp_abstention == Some(SerpRescueAbstention::ColloidalChargeBlocked) {
        notes.push(
            "All candidate 3D SERp crystallization patches moved the construct into the Bjellqvist pH 7.40 isoelectric precipitation zone; SERp skipped to preserve colloidal stability."
                .to_owned(),
        );
    }
    (!notes.is_empty()).then(|| notes.join(" "))
}

fn check_unified_pross_abstention(
    acc: &UnifiedDomainRescueAccumulator,
    serp_abstention: Option<SerpRescueAbstention>,
    ctx: &UnifiedRescueCtx<'_>,
) -> Option<(ProssRescueAbstention, String)> {
    if ctx.topology_class.is_outer_membrane_beta_barrel() {
        return Some((
            ProssRescueAbstention::OuterMembraneBetaBarrel,
            "Outer-membrane β-barrel detected (Goldenzweig et al., 2016): lipid-facing transmembrane β-strands require hydrophobic membrane-contact surfaces unsuitable for soluble cytosolic PROSS surface solubilization."
                .to_owned(),
        ));
    }
    if ctx.intent == ConstructCompartmentIntent::Membrane {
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
    if ctx.antibody_ig_v {
        return Some((
            ProssRescueAbstention::AntibodyIgV,
            "Immunoglobulin variable domain detected (Goldenzweig et al., 2016): somatic hypermutation inflates CDR entropy, so unconstrained MSA-entropy PROSS mutagenesis is skipped to protect antigen-binding loops."
                .to_owned(),
        ));
    }
    if !acc.any_pross_qualified {
        if !acc.serp_depth.any_real_clade {
            return Some((
                ProssRescueAbstention::OrphanNoCluster,
                "No homologous sequence clade resolved for PROSS PSSM rescue and standalone 3D SolubleMPNN rescue unavailable; PROSS mutations skipped."
                    .to_owned(),
            ));
        }
        let vault_hint = if ctx
            .vault_name
            .unwrap_or("")
            .to_ascii_lowercase()
            .contains("uniref30")
        {
            "try a broader environmental/metagenomic alignment such as 'colabfold_envdb_2023'"
        } else {
            "retry with a deeper vault such as 'uniref30_2601'"
        };
        let size_clause = if ctx.mpnn_models.and_then(|m| m.rescue_weights()).is_some()
            && acc.max_atoms_len > pvault_3d::mpnn::MAX_MPNN_RESIDUES
        {
            format!(
                "; 3D SolubleMPNN skipped because chain length ({} aa) exceeds the {}-residue ceiling",
                acc.max_atoms_len,
                pvault_3d::mpnn::MAX_MPNN_RESIDUES
            )
        } else {
            String::new()
        };
        let neff = acc.max_shallow_pross_neff.max(1.0);
        return Some((
            ProssRescueAbstention::ShallowClade {
                clade_neff: neff,
                sampled_rows: acc.max_shallow_pross_rows,
            },
            format!(
                "Clade evolutionary depth is too shallow for PROSS PSSM rescue (Neff = {neff:.1} < {MIN_PROSS_MSA_NEFF:.1}, {} sampled row(s)); PROSS mutations skipped (Goldenzweig et al., 2016 requires real evolutionary conservation; {vault_hint}{size_clause}).",
                acc.max_shallow_pross_rows
            ),
        ));
    }
    None
}

fn abstained_fatal_topology_tracks(
    topology_class: ChainTopologyClass,
) -> (
    RescueTrackOutcome<pvault_3d::ProssRescueMutationDto, ProssRescueAbstention>,
    RescueTrackOutcome<pvault_3d::SerpPatchDto, SerpRescueAbstention>,
    Option<RescueReportMeta>,
) {
    let (pross_abs, note) = if topology_class.is_outer_membrane_beta_barrel() {
        (
            ProssRescueAbstention::OuterMembraneBetaBarrel,
            "Outer-membrane beta-barrel topology under Cytosolic intent; soluble PROSS/SERp surface solubilization abstained.",
        )
    } else {
        (
            ProssRescueAbstention::FatalTmTopologyConflict,
            "Integral transmembrane helices retained under Cytosolic intent; soluble PROSS/SERp surface solubilization abstained.",
        )
    };
    (
        RescueTrackOutcome::Skipped(pross_abs),
        RescueTrackOutcome::Skipped(SerpRescueAbstention::FatalTmTopologyConflict),
        Some(RescueReportMeta {
            rescue_note: Some(note.to_owned()),
            pross_rescue_source: None,
        }),
    )
}

fn abstained_membrane_intent_tracks(
    topology_class: ChainTopologyClass,
) -> (
    RescueTrackOutcome<pvault_3d::ProssRescueMutationDto, ProssRescueAbstention>,
    RescueTrackOutcome<pvault_3d::SerpPatchDto, SerpRescueAbstention>,
    Option<RescueReportMeta>,
) {
    let (pross_abs, note) = if topology_class.is_outer_membrane_beta_barrel() {
        (
            ProssRescueAbstention::OuterMembraneBetaBarrel,
            "Outer-membrane β-barrel detected (Goldenzweig et al., 2016): lipid-facing transmembrane β-strands require hydrophobic membrane-contact surfaces unsuitable for soluble cytosolic PROSS surface solubilization.",
        )
    } else {
        (
            ProssRescueAbstention::MembraneIntent,
            "Membrane compartment intent active: 3D PROSS soluble-surface solubilization, SERp crystallization patch screening, and automated free-Cys scrubbing skipped to preserve lipid-facing transmembrane helices and native extracellular disulfides.",
        )
    };
    (
        RescueTrackOutcome::Skipped(pross_abs),
        RescueTrackOutcome::Skipped(SerpRescueAbstention::MembraneIntent),
        Some(RescueReportMeta {
            rescue_note: Some(note.to_owned()),
            pross_rescue_source: None,
        }),
    )
}

/// Canonical single-source-of-truth `1..=N` 3D `PROSS`/`SolubleMPNN` and `SERp` rescue evaluator
/// (`INV-W3-UNIFIED-N1-NGE2-5`, `INV-S3A-VHH-FR2-2`, `INV-D2-PROSS-COLLOIDAL-GUARD-6`).
pub(crate) fn evaluate_unified_domains_rescue_tracks(
    ctx: &UnifiedRescueCtx<'_>,
    mpnn_cache: &mut crate::chain_eval::mpnn::ChainMpnnCache,
) -> (
    RescueTrackOutcome<pvault_3d::ProssRescueMutationDto, ProssRescueAbstention>,
    RescueTrackOutcome<pvault_3d::SerpPatchDto, SerpRescueAbstention>,
    Option<RescueReportMeta>,
) {
    match ctx.rescue_eligibility {
        RescueEligibility::AbstainedNotRequested => {
            return (
                RescueTrackOutcome::NotRequested,
                RescueTrackOutcome::NotRequested,
                None,
            );
        }
        RescueEligibility::AbstainedFatalTopologyConflict => {
            return abstained_fatal_topology_tracks(ctx.topology_class);
        }
        RescueEligibility::AbstainedMembraneIntent => {
            return abstained_membrane_intent_tracks(ctx.topology_class);
        }
        RescueEligibility::Eligible => {}
    }
    let colloidal_charge_policy = ColloidalChargeGuard::new_in_frame(
        ColloidalSliceFrame::full(ctx.construct_residues),
        ctx.raw_non_titratable_cys_masked,
    )
    .map_or(
        pvault_3d::ProssColloidalChargeSignPolicy::AllowAll,
        |guard| guard.derive_pross_charge_sign_policy(),
    );
    let mut acc = UnifiedDomainRescueAccumulator::default();
    for (dom, evo) in ctx.evaluated_domains {
        accumulate_domain_rescue_tracks(
            dom,
            *evo,
            ctx,
            colloidal_charge_policy,
            &mut acc,
            mpnn_cache,
        );
    }
    let (serp_patches, serp_abstention) = merge_unified_serp_patches(
        std::mem::take(&mut acc.all_scored_serp),
        acc.serp_depth,
        ctx.intent,
        ctx.construct_residues,
        ctx.raw_non_titratable_cys_masked,
        ctx.rescue_caps.1,
    );
    let (pross_mutations, pross_source, pross_abstention, rescue_note) =
        if let Some((abs, note)) = check_unified_pross_abstention(&acc, serp_abstention, ctx) {
            (Vec::new(), None, Some(abs), Some(note))
        } else {
            finalize_unified_pross_proposals(
                acc.all_ranked_pross,
                acc.pross_gate_rejections,
                acc.max_domain_sap_8a,
                serp_abstention,
                ctx,
            )
        };
    (
        RescueTrackOutcome::from_optional_abstention(pross_mutations, pross_abstention),
        RescueTrackOutcome::from_optional_abstention(serp_patches, serp_abstention),
        Some(RescueReportMeta {
            rescue_note,
            pross_rescue_source: pross_source,
        }),
    )
}

#[cfg(test)]
pub(crate) struct StandaloneRescueInput<'a> {
    pub(crate) construct_residues: &'a [Residue],
    pub(crate) intent: ConstructCompartmentIntent,
    pub(crate) fold_authority: Option<GlobularFoldAuthority>,
    pub(crate) antibody_ig_v: bool,
    pub(crate) topology_class: ChainTopologyClass,
    pub(crate) precomputed_3d: Option<&'a PrecomputedCluster3d>,
    pub(crate) surf_ctx: &'a Chain3dSurfaceAndContacts,
    pub(crate) quaternary_interface_mask: &'a [bool],
    pub(crate) cofactor_pocket_mask: &'a [bool],
    pub(crate) mpnn_models: Option<&'a pvault_query::service::MpnnModelSet>,
}

#[cfg(test)]
struct TestRescueSurfaceInputs<'a> {
    per_res_hse: Vec<pvault_3d::ResidueSpatialHotspot>,
    proj: crate::projection::AtomConstructProjection,
    construct_topo: FrameMaskRef<'a, Construct>,
    atom_topo: pvault_core::types::FrameMask<ModelAtom>,
    metal_pos: &'a [ConstructPos1],
    masked_cys: u16,
}

#[cfg(test)]
fn resolve_test_rescue_surface_inputs<'a>(
    p3d_ctx: &PrecomputedCluster3d,
    construct_residues: &[Residue],
    ctx_3d: &'a RescueEval3dContext<'a>,
    fallback_surf: Option<&'a Chain3dSurfaceAndContacts>,
) -> TestRescueSurfaceInputs<'a> {
    if let Some(fb) = fallback_surf {
        TestRescueSurfaceInputs {
            per_res_hse: fb.cached_active_hse.clone().unwrap_or_default(),
            proj: fb.projection.clone().unwrap_or_else(|| {
                crate::projection::AtomConstructProjection::build(p3d_ctx, construct_residues)
            }),
            construct_topo: fb.construct_topo_mask.as_ref(),
            atom_topo: fb.atom_topo_mask.clone(),
            metal_pos: fb
                .surface_audit
                .as_ref()
                .map_or(&[][..], |s| s.metal_coordinated_residues.as_slice()),
            masked_cys: fb.raw_non_titratable_cys_masked,
        }
    } else {
        TestRescueSurfaceInputs {
            per_res_hse: ctx_3d.cached_active_hse.unwrap_or(&[]).to_vec(),
            proj: ctx_3d.projection.cloned().unwrap_or_else(|| {
                crate::projection::AtomConstructProjection::build(p3d_ctx, construct_residues)
            }),
            construct_topo: ctx_3d
                .construct_topology_exclude_mask
                .unwrap_or(FrameMaskRef::new(&[])),
            atom_topo: pvault_core::types::FrameMask::from_vec(
                ctx_3d
                    .atom_topology_exclude_mask
                    .map_or(&[][..], FrameMaskRef::as_bool_slice)
                    .to_vec(),
            ),
            metal_pos: ctx_3d.metal_coordinated_construct_positions.unwrap_or(&[]),
            masked_cys: ctx_3d.raw_non_titratable_cys_masked,
        }
    }
}

#[cfg(test)]
fn evaluate_single_domain_rescue_for_test(
    construct_slice: PolypeptideSlice<'_>,
    evo: Option<(&CladeConservationProfile, &HoistedClusterEpistasisTable)>,
    ctx_3d: &RescueEval3dContext<'_>,
    caps: (usize, usize),
    mpnn_cache: &mut crate::chain_eval::mpnn::ChainMpnnCache,
) -> (
    ConstructRescueReportDto,
    Option<ProssRescueAbstention>,
    Option<SerpRescueAbstention>,
) {
    let Some(p3d_ctx) = ctx_3d.precomputed_3d else {
        return (
            no_3d_rescue_report(),
            Some(ProssRescueAbstention::NoLinked3d),
            Some(SerpRescueAbstention::NoLinked3d),
        );
    };
    let construct_residues = construct_slice.residues();
    let fallback_surf = (ctx_3d.cached_active_hse.is_none()
        || ctx_3d.projection.is_none()
        || ctx_3d.construct_topology_exclude_mask.is_none()
        || ctx_3d.atom_topology_exclude_mask.is_none())
    .then(|| {
        crate::AuditSvc::<pvault_storage::backend::LocalMmapStorage>::compute_chain_3d_surface_and_contacts(
            Some(p3d_ctx),
            construct_slice,
            ctx_3d.intent,
            ctx_3d
                .quaternary_interface_mask
                .map_or(&[], FrameMaskRef::as_bool_slice),
        )
    });
    let surf = resolve_test_rescue_surface_inputs(
        p3d_ctx,
        construct_residues,
        ctx_3d,
        fallback_surf.as_ref(),
    );
    let topology = crate::structural_model::DomainTopologySpan::from_segments_0based(
        &[(0, construct_residues.len())],
        construct_residues.len(),
    )
    .unwrap_or_else(|| {
        crate::structural_model::DomainTopologySpan::Contiguous(
            pvault_core::types::ConstructSpan1::from_raw_1based(1, 1)
                .unwrap_or_else(|| unreachable!()),
        )
    });
    let domain = ProjectedDomain3d {
        topology,
        residue_map: crate::structural_model::DomainResidueMap::identity(construct_residues.len()),
        template: crate::surface_and_rescue::clone_p3d_for_test(p3d_ctx),
        projection: surf.proj,
        vetted_cofactor_contacts:
            crate::chain_eval::holo_propagate::VettedCofactorContactsBuf::empty(),
        verified_cofactor_spans: Vec::new(),
        propagated_metal_cys_construct_indices: Vec::new(),
        provenance_segments: Vec::new(),
        per_res_hse: surf.per_res_hse,
        max_sap_8a: fallback_surf
            .as_ref()
            .and_then(|fb| fb.surface_audit.as_ref())
            .map_or(0.0, |s| s.max_sap_8a),
        atom_topo_mask: surf.atom_topo,
        fold_authority: ctx_3d
            .fold_authority
            .unwrap_or(GlobularFoldAuthority::GlobularCompact),
    };
    let evo_view = evo.map(|(clade_profile, hoisted)| DomainEvoView {
        clade_profile,
        hoisted,
        aligned_cols: None,
    });
    let evaluated = [(domain, evo_view)];
    let (pross_out, serp_out, meta) = evaluate_unified_domains_rescue_tracks(
        &UnifiedRescueCtx {
            rescue_eligibility: RescueEligibility::Eligible,
            intent: ctx_3d.intent,
            vault_name: ctx_3d.active_vault_name,
            rescue_caps: caps,
            antibody_ig_v: ctx_3d.antibody_ig_v,
            topology_class: ctx_3d.topology_class,
            construct_residues,
            evaluated_domains: &evaluated,
            quaternary_interface_mask: ctx_3d
                .quaternary_interface_mask
                .unwrap_or(FrameMaskRef::new(&[])),
            merged_cofactor_pocket_mask: ctx_3d
                .cofactor_pocket_mask
                .unwrap_or(FrameMaskRef::new(&[])),
            full_topo_mask: surf.construct_topo,
            merged_metal_positions: surf.metal_pos,
            raw_non_titratable_cys_masked: surf.masked_cys,
            mpnn_models: ctx_3d.mpnn_models,
        },
        mpnn_cache,
    );
    let pross_abs = match &pross_out {
        RescueTrackOutcome::Skipped(a) => Some(*a),
        _ => None,
    };
    let serp_abs = match &serp_out {
        RescueTrackOutcome::Skipped(a) => Some(*a),
        _ => None,
    };
    (
        rescue_outcomes_to_report_dto(pross_out, serp_out, meta),
        pross_abs,
        serp_abs,
    )
}

#[cfg(test)]
pub(crate) fn evaluate_standalone_3d_rescue_without_cluster(
    construct_residues: &[Residue],
    intent: ConstructCompartmentIntent,
    precomputed_3d: Option<&PrecomputedCluster3d>,
    surf_ctx: &Chain3dSurfaceAndContacts,
    quaternary_interface_mask: &[bool],
    cofactor_pocket_mask: &[bool],
) -> ConstructRescueReportDto {
    let mut mpnn_cache = crate::chain_eval::mpnn::ChainMpnnCache::default();
    evaluate_standalone_3d_rescue_without_cluster_with_abstention(
        &StandaloneRescueInput {
            construct_residues,
            intent,
            fold_authority: None,
            antibody_ig_v: false,
            topology_class: ChainTopologyClass::Globular,
            precomputed_3d,
            surf_ctx,
            quaternary_interface_mask,
            cofactor_pocket_mask,
            mpnn_models: None,
        },
        &mut mpnn_cache,
    )
    .0
}

#[cfg(test)]
pub(crate) fn evaluate_standalone_3d_rescue_without_cluster_with_abstention(
    inp: &StandaloneRescueInput<'_>,
    mpnn_cache: &mut crate::chain_eval::mpnn::ChainMpnnCache,
) -> (
    ConstructRescueReportDto,
    Option<ProssRescueAbstention>,
    Option<SerpRescueAbstention>,
) {
    let (Some(p3d_ctx), Some(hse_slice)) = (
        inp.precomputed_3d,
        inp.surf_ctx.cached_active_hse.as_deref(),
    ) else {
        return (
            no_3d_rescue_report(),
            Some(ProssRescueAbstention::NoLinked3d),
            Some(SerpRescueAbstention::NoLinked3d),
        );
    };
    evaluate_single_domain_rescue_for_test(
        PolypeptideSlice::full_length(inp.construct_residues),
        None,
        &RescueEval3dContext {
            precomputed_3d: Some(p3d_ctx),
            cached_active_hse: Some(hse_slice),
            projection: inp.surf_ctx.projection.as_ref(),
            quaternary_interface_mask: Some(FrameMaskRef::new(inp.quaternary_interface_mask)),
            cofactor_pocket_mask: Some(FrameMaskRef::new(inp.cofactor_pocket_mask)),
            construct_topology_exclude_mask: Some(inp.surf_ctx.construct_topo_mask.as_ref()),
            atom_topology_exclude_mask: Some(inp.surf_ctx.atom_topo_mask.as_ref()),
            metal_coordinated_construct_positions: inp
                .surf_ctx
                .surface_audit
                .as_ref()
                .map(|s| s.metal_coordinated_residues.as_slice()),
            intent: inp.intent,
            fold_authority: inp.fold_authority,
            raw_non_titratable_cys_masked: inp.surf_ctx.raw_non_titratable_cys_masked,
            antibody_ig_v: inp.antibody_ig_v,
            topology_class: inp.topology_class,
            active_vault_name: None,
            mpnn_models: inp.mpnn_models,
        },
        (8, 4),
        mpnn_cache,
    )
}

#[cfg(test)]
mod serp_colloidal_order_tests {
    use super::*;

    #[test]
    fn serp_colloidal_filtering_runs_before_max_patches_truncation() {
        // Construct a chain with:
        // - 4 higher-scoring 3-residue `EEE` patches (removing 3 negative charges collapses net
        //   charge from -4 toward ~-1 right into the pH 7.4 pI crash zone -> colloidal-blocked!)
        // - 1 lower-scoring 2-residue neutral `QQA` patch (5th by Derewenda score, zero charge
        //   change -> colloidal-safe!).
        // Also add 9 buried/spacer K + 3 buried H residues so initial state is Safe (pI ~ 5.57)
        // and neutralizing ANY single EEE patch lands at pI ~ 7.08 inside [6.90, 7.90]
        // -> colloidal-blocked under canonical Bjellqvist SSOT!
        let seq_str = "AAKAAEEEAAKAAEEEAAKAAEEEAAKAAEEEAAKAAKAAKAAKAAKAAHHHAAQQA";
        let construct_residues: Vec<Residue> = seq_str
            .bytes()
            .map(|b| Residue::from_ascii(b).expect("canonical residue"))
            .collect();
        let n = construct_residues.len();
        let atoms0: Vec<pvault_3d::nerf::BackboneResidueAtoms> = (0..n)
            .map(|i| {
                #[expect(clippy::cast_precision_loss, reason = "n < 100 fits exactly in f32")]
                let x = (i as f32) * 3.8;
                pvault_3d::nerf::BackboneResidueAtoms {
                    n: [x - 1.2, 0.0, 0.0],
                    ca: [x, 0.0, 0.0],
                    c: [x + 1.2, 0.0, 0.0],
                    o: [x + 1.2, 1.2, 0.0],
                    cb: [x, -1.5, 0.0],
                }
            })
            .collect();
        let hse_sap_slice: Vec<pvault_3d::ResidueSpatialHotspot> = (0..n)
            .map(|i| pvault_3d::ResidueSpatialHotspot {
                residue_idx: u16::try_from(i).expect("idx"),
                hse_up: if matches!(construct_residues[i], Residue::K | Residue::H) {
                    14 // buried spacer K/H so neither is picked as a SERp residue
                } else {
                    3
                },
                hse_down: 3,
                coord_8a: 3,
                coord_10a: 6,
                shannon_entropy_bits: 2.2,
                contact_entropy_8a: 2.2,
                quadrant: pvault_3d::HotspotQuadrant::SurfaceMutable,
                sap_8a: 0.10,
                cys_redox_state: None,
            })
            .collect();
        let priors: Vec<pvault_3d::ResidueEvolutionaryPrior> = construct_residues
            .iter()
            .enumerate()
            .map(|(i, &wt)| pvault_3d::ResidueEvolutionaryPrior {
                construct_pos: pvault_core::types::ConstructPos1::try_from_usize(i + 1),
                wt_residue: wt,
                shannon_entropy_bits: 2.2,
                occupancy: 0.95,
                has_msa_coverage: true,
                ..pvault_3d::ResidueEvolutionaryPrior::default()
            })
            .collect();

        // Confirm raw untruncated scored pool has 5 patches with the 4 `EEE` patches ranked #1..#4
        // and the neutral `QQA` patch ranked #5.
        let scored = pvault_3d::detect_serp_crystallization_patches_scored(
            &atoms0,
            &hse_sap_slice,
            &priors,
            pvault_3d::PerResidue3dQuality::Unannotated,
            &[],
        );
        assert_eq!(
            scored.len(),
            5,
            "Expected 4 EEE + 1 QQA patches: {scored:?}"
        );
        assert!(
            scored[..4].iter().all(|(_, p)| p.motif.contains("EEE")),
            "Top 4 ranked patches must be the 3-mutation EEE patches: {scored:?}"
        );
        assert!(
            scored[4].1.motif.contains("QQ"),
            "5th ranked patch must be the neutral QQ patch: {scored:?}"
        );

        let (filtered, abstention) = merge_unified_serp_patches(
            scored,
            UnifiedSerpDepthSummary {
                any_globular_domain: true,
                any_globular_deep_clade: true,
                any_real_clade: true,
                max_shallow_neff: 0.0,
                max_shallow_rows: 0,
            },
            ConstructCompartmentIntent::Cytosolic,
            &construct_residues,
            0,
            pvault_3d::MAX_REPORTED_SERP_PATCHES,
        );
        assert!(
            abstention.is_none(),
            "5th-ranked colloidal-safe QQ patch must survive instead of abstaining as ColloidalChargeBlocked"
        );
        assert!(
            filtered.iter().any(|p| p.motif.contains("QQ")),
            "Colloidal-safe 5th-ranked QQ patch must survive after top-4 EEE patches are blocked: {filtered:?}"
        );
    }

    #[test]
    fn colloidal_charge_guard_updates_terminal_pka_on_position_0_and_last_edits() {
        // Construct starting at 1-based position 10 (cropped core slice) with Met at N-term and Leu at C-term.
        let wt: Vec<Residue> = b"MKKKDDDDAAAAL"
            .iter()
            .map(|&b| Residue::from_ascii(b).unwrap())
            .collect();
        let guard = ColloidalChargeGuard::new_in_frame(ColloidalSliceFrame::at(&wt, 10), 0)
            .expect("non-empty frame");
        // Mutating pos 10 (N-term M -> P) and pos 22 (C-term L -> E) must yield exact AaComposition::from_residues parity.
        let next = guard
            .can_accept_positioned_substitutions(&[
                PositionedSub {
                    pos_1based: Some(10),
                    wt: Residue::M,
                    target: Residue::P,
                },
                PositionedSub {
                    pos_1based: Some(22),
                    wt: Residue::L,
                    target: Residue::E,
                },
            ])
            .expect("safe terminal edit");
        let mut expected_seq = wt;
        expected_seq[0] = Residue::P;
        *expected_seq.last_mut().unwrap() = Residue::E;
        let expected_comp = pvault_core::biophysics::AaComposition::from_residues(&expected_seq);
        assert_eq!(next, expected_comp);
        assert_eq!(next.n_term(), Some(Residue::P));
        assert_eq!(next.c_term(), Some(Residue::E));
    }

    #[test]
    fn tier1_clean_surface_with_buried_raw_sap_returns_none_needed_not_all_gated_out() {
        // Regression for INV-SAP-MAX-PATCH-PARITY-1 / INV-T1-4:
        // When a domain's canonical `max_sap_8a < 0.85` (e.g. 0.42) and `sap_qualifying_sites == 0`,
        // an `hse_up == 13` buried atom in `dom.per_res_hse` carrying raw `sap_8a = 1.85` must NOT
        // pollute `acc.max_domain_sap_8a` or trigger a self-contradictory `AllCandidatesGatedOut`.
        let wt: Vec<Residue> = b"MKKKDDDDAAAALKKKDDDD"
            .iter()
            .map(|&b| Residue::from_ascii(b).unwrap())
            .collect();
        let atoms: Vec<pvault_3d::nerf::BackboneResidueAtoms> = (0..wt.len())
            .map(|i| {
                let x = (i as f32) * 3.8;
                pvault_3d::nerf::BackboneResidueAtoms {
                    n: [x - 1.2, 0.0, 0.0],
                    ca: [x, 0.0, 0.0],
                    c: [x + 1.2, 0.0, 0.0],
                    o: [x + 1.2, 1.2, 0.0],
                    cb: [x, -1.4, 0.0],
                }
            })
            .collect();
        let p3d = std::sync::Arc::new(crate::tests::fixtures::build_synthetic_precomputed_3d(
            &wt, atoms, None,
        ));
        let (mut per_res_hse, _) = pvault_3d::compute_spatial_conservation_hse_sap_with_input(
            &pvault_3d::HseSapInput::new(&p3d.atoms0),
        );
        // Simulate a buried (`hse_up == 13`) residue whose unfiltered raw `sap_8a` exceeds 0.85.
        per_res_hse[5].hse_up = 13;
        per_res_hse[5].sap_8a = 1.85;
        let dom = ProjectedDomain3d {
            topology: crate::structural_model::DomainTopologySpan::Contiguous(
                pvault_core::types::ConstructSpan1::from_raw_1based(
                    1,
                    u16::try_from(wt.len()).expect("len"),
                )
                .expect("span"),
            ),
            residue_map: crate::structural_model::DomainResidueMap::identity(wt.len()),
            template: p3d,
            projection: crate::projection::AtomConstructProjection::identity(wt.len()),
            vetted_cofactor_contacts:
                crate::chain_eval::holo_propagate::VettedCofactorContactsBuf::empty(),
            verified_cofactor_spans: Vec::new(),
            propagated_metal_cys_construct_indices: Vec::new(),
            provenance_segments: Vec::new(),
            per_res_hse,
            max_sap_8a: 0.42, // canonical `win_surf.max_sap_8a` (< 0.85)
            atom_topo_mask: pvault_core::types::FrameMask::falses(wt.len()),
            fold_authority: GlobularFoldAuthority::GlobularCompact,
        };
        let evaluated = [(dom, None)];
        let ctx = UnifiedRescueCtx {
            rescue_eligibility: RescueEligibility::Eligible,
            intent: ConstructCompartmentIntent::Cytosolic,
            vault_name: Some("sprot2503"),
            rescue_caps: (5, 4),
            antibody_ig_v: false,
            topology_class: ChainTopologyClass::Globular,
            construct_residues: &wt,
            evaluated_domains: &evaluated,
            quaternary_interface_mask: FrameMaskRef::new(&[]),
            merged_cofactor_pocket_mask: FrameMaskRef::new(&[]),
            full_topo_mask: FrameMaskRef::new(&[]),
            merged_metal_positions: &[],
            raw_non_titratable_cys_masked: 0,
            mpnn_models: None,
        };
        let mut acc = UnifiedDomainRescueAccumulator::default();
        let mut mpnn_cache = crate::chain_eval::mpnn::ChainMpnnCache::default();
        accumulate_domain_pross_candidates(
            &evaluated[0].0,
            &ctx,
            vec![pvault_3d::ResidueEvolutionaryPrior::default(); wt.len()],
            (true, true, 80.0, 80),
            pvault_3d::ProssColloidalChargeSignPolicy::AllowAll,
            &mut acc,
            &mut mpnn_cache,
        );
        assert!(
            acc.max_domain_sap_8a < pvault_3d::SAP_8A_PATCH_THRESHOLD,
            "Buried raw per_res_hse.sap_8a=1.85 must NOT pollute acc.max_domain_sap_8a (got {})",
            acc.max_domain_sap_8a
        );
        let (props, _src, abstention, _note) = finalize_unified_pross_proposals(
            acc.all_ranked_pross,
            acc.pross_gate_rejections,
            acc.max_domain_sap_8a,
            None,
            &ctx,
        );
        assert!(props.is_empty());
        assert!(
            abstention.is_none(),
            "Clean surface with canonical max_sap_8a=0.42 and 0 qualifying sites must yield NoneNeeded (abstention=None), got {abstention:?}"
        );
    }

    #[test]
    fn nit4_colloidal_charge_sign_policy_derivation() {
        let parse =
            |s: &str| -> Vec<Residue> { s.bytes().filter_map(Residue::from_ascii).collect() };
        let pos_near_pi = parse(&format!(
            "{}{}{}{}",
            "A".repeat(40),
            "H".repeat(6),
            "K".repeat(6),
            "D".repeat(5)
        ));
        let neg_near_pi = parse(&format!(
            "{}{}{}{}",
            "A".repeat(40),
            "H".repeat(6),
            "K".repeat(5),
            "D".repeat(6)
        ));
        let acidic_safe = parse(&format!("{}{}", "A".repeat(40), "D".repeat(12)));
        assert_eq!(
            ColloidalChargeGuard::new(&pos_near_pi, 0)
                .expect("pos")
                .derive_pross_charge_sign_policy(),
            pvault_3d::ProssColloidalChargeSignPolicy::ExcludeAcidic
        );
        assert_eq!(
            ColloidalChargeGuard::new(&neg_near_pi, 0)
                .expect("neg")
                .derive_pross_charge_sign_policy(),
            pvault_3d::ProssColloidalChargeSignPolicy::ExcludeBasic
        );
        assert_eq!(
            ColloidalChargeGuard::new(&acidic_safe, 0)
                .expect("safe")
                .derive_pross_charge_sign_policy(),
            pvault_3d::ProssColloidalChargeSignPolicy::AllowAll
        );
    }

    #[test]
    fn nit4_colloidal_abstention_preservation_and_high_sap_telemetry() {
        let acidic_safe: Vec<Residue> = format!("{}{}", "A".repeat(40), "D".repeat(12))
            .bytes()
            .filter_map(Residue::from_ascii)
            .collect();
        let ctx = UnifiedRescueCtx {
            rescue_eligibility: RescueEligibility::Eligible,
            intent: ConstructCompartmentIntent::Cytosolic,
            vault_name: Some("uniref30_2601"),
            rescue_caps: (8, 4),
            antibody_ig_v: false,
            topology_class: ChainTopologyClass::Globular,
            construct_residues: &acidic_safe,
            evaluated_domains: &[],
            quaternary_interface_mask: FrameMaskRef::new(&[]),
            merged_cofactor_pocket_mask: FrameMaskRef::new(&[]),
            full_topo_mask: FrameMaskRef::new(&[]),
            merged_metal_positions: &[],
            raw_non_titratable_cys_masked: 0,
            mpnn_models: None,
        };

        // 1. Empty deduped + colloidal_charge_blocked > 0 preserves ColloidalChargeBlocked.
        let (props_blocked, _, abs_blocked, note_blocked) = finalize_unified_pross_proposals(
            Vec::new(),
            pvault_3d::ProssGateRejectionCounts {
                sap_qualifying_sites: 3,
                colloidal_charge_blocked: 2,
                mpnn_vetoed: 1,
                ..pvault_3d::ProssGateRejectionCounts::default()
            },
            1.45,
            None,
            &ctx,
        );
        assert!(props_blocked.is_empty());
        assert_eq!(
            abs_blocked,
            Some(ProssRescueAbstention::ColloidalChargeBlocked)
        );
        assert!(
            note_blocked
                .as_deref()
                .is_some_and(|n| n.contains("colloidally-blocked"))
        );

        // 2. High-SAP partial rescue emits concise rejected-site telemetry in rescue_note.
        let survivor = TaggedProssCandidate {
            dto: pvault_3d::ProssRescueMutationDto {
                position_1based: ConstructPos1::new(5).expect("pos"),
                wt_aa: 'A',
                target_aa: 'N',
                wt_sap_8a: 1.60,
                predicted_delta_sap_8a: -0.55,
                pssm_log2_odds: Some(1.2),
                homolog_freq_pct: Some(15),
                shannon_entropy_bits: Some(1.50),
                mpnn_ddg_log_odds: Some(0.6),
            },
            source: pvault_3d::ProssRescueSource::MsaPlusSolubleMpnn,
        };
        let (props_partial, _, abs_partial, note_partial) = finalize_unified_pross_proposals(
            vec![survivor],
            pvault_3d::ProssGateRejectionCounts {
                sap_qualifying_sites: 6,
                mpnn_vetoed: 3,
                colloidal_charge_blocked: 2,
                ..pvault_3d::ProssGateRejectionCounts::default()
            },
            1.60,
            None,
            &ctx,
        );
        assert_eq!(props_partial.len(), 1);
        assert!(abs_partial.is_none());
        let note_str = note_partial.expect("high-SAP partial rescue telemetry note");
        assert!(
            note_str.contains("selected 1 of 6")
                && note_str.contains("mpnn_vetoed=3")
                && note_str.contains("colloidal_charge_blocked=2"),
            "unexpected partial rescue note: {note_str}"
        );
    }
}
