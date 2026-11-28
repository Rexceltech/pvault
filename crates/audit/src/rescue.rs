//! 3D `PROSS` / `SolubleMPNN` Surface Solubilization & `SERp` Crystallization Rescue Engine
//! (`pvault_audit::rescue`).
//!
//! Extracted from `surface_and_rescue.rs` to isolate rescue abstention ADTs, Bjellqvist (1993)
//! colloidal pH 7.40 charge guards, VHH FR2 hallmark protection, depth-gated `PROSS` +
//! `SolubleMPNN` orchestration, and standalone orphan 3D rescue into a cohesive module.

use crate::projection::{
    AtomConstructProjection, AtomEvolutionaryPriorInput, build_atom_evolutionary_priors_with_input,
};
use crate::surface_and_rescue::{
    CLADE_MIN_NEFF, Chain3dSurfaceAndContacts, Cluster3dConstructEvalRequest,
    PrecomputedChainSpineCore,
};
use pvault_core::biophysics::{ConstructCompartmentIntent, SolubleCoreCropDto};
use pvault_core::types::{
    CentroidCol0, ClusterId, Construct, FrameMaskRef, ModelAtom, PolypeptideSlice, Residue,
};
use pvault_query::reader::{CladeConservationProfile, HoistedClusterEpistasisTable};
use pvault_query::service::ConstructRescueReportDto;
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
    /// Integral membrane intent (`P1-2`): shared `ChainEligibility` abstention across PROSS & `SERp`.
    MembraneIntent,
    /// Non-globular / extended fold authority (`P1-2`): shared `ChainEligibility` abstention across PROSS & `SERp`.
    NonGlobularFold,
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

    #[inline]
    #[must_use]
    pub(crate) const fn to_pross_abstention(self) -> Option<ProssRescueAbstention> {
        match self {
            Self::Eligible => None,
            Self::MembraneIntent => Some(ProssRescueAbstention::MembraneIntent),
            Self::NonGlobularFold => Some(ProssRescueAbstention::NonGlobularFold),
        }
    }

    #[inline]
    #[must_use]
    pub(crate) const fn to_serp_abstention(self) -> Option<SerpRescueAbstention> {
        match self {
            Self::Eligible => None,
            Self::MembraneIntent => Some(SerpRescueAbstention::MembraneIntent),
            Self::NonGlobularFold => Some(SerpRescueAbstention::NonGlobularFold),
        }
    }
}

/// Single-source-of-truth abstention state recorded by the 3D `SERp` crystallization patch evaluator
/// (`INV-D2-SERP-APPLICABILITY-5`, `INV-W1B-COLLOIDAL-SHARED-6`, `INV-W4A-7`, Goldschmidt et al. 2007).
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) enum SerpRescueAbstention {
    NonGlobularFold,
    MembraneIntent,
    NoLinked3d,
    ColloidalChargeBlocked,
    ShallowClade { clade_neff: f32, sampled_rows: u16 },
    OrphanNoCluster,
}

pub(crate) struct RescueEval3dContext<'a> {
    pub(crate) precomputed_3d: Option<&'a PrecomputedCluster3d>,
    pub(crate) cached_active_hse: Option<&'a [pvault_3d::ResidueSpatialHotspot]>,
    pub(crate) projection: Option<&'a AtomConstructProjection>,
    pub(crate) quaternary_interface_mask: Option<FrameMaskRef<'a, Construct>>,
    pub(crate) cofactor_pocket_mask: Option<FrameMaskRef<'a, Construct>>,
    pub(crate) construct_topology_exclude_mask: Option<FrameMaskRef<'a, Construct>>,
    pub(crate) atom_topology_exclude_mask: Option<FrameMaskRef<'a, ModelAtom>>,
    pub(crate) metal_coordinated_construct_positions:
        Option<&'a [pvault_core::types::ConstructPos1]>,
    pub(crate) intent: ConstructCompartmentIntent,
    pub(crate) fold_authority: Option<crate::crop_3d::GlobularFoldAuthority>,
    pub(crate) raw_non_titratable_cys_masked: u16,
    pub(crate) antibody_ig_v: bool,
    pub(crate) topology_class: crate::chain_eval::ChainTopologyClass,
    pub(crate) active_vault_name: Option<&'a str>,
    pub(crate) mpnn_models: Option<&'a pvault_query::service::MpnnModelSet>,
}

pub(crate) struct Cluster3dRescueArgs<'a> {
    pub(crate) req: &'a Cluster3dConstructEvalRequest<'a>,
    pub(crate) construct_slice: PolypeptideSlice<'a>,
    pub(crate) p3d_ctx: &'a PrecomputedCluster3d,
    pub(crate) spine_core: &'a PrecomputedChainSpineCore,
    pub(crate) surf_ctx: &'a Chain3dSurfaceAndContacts,
    pub(crate) soluble_core_crop: &'a SolubleCoreCropDto,
    pub(crate) cc_mask: &'a [bool],
    pub(crate) cofactor_pocket_mask: &'a [bool],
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

    pub(crate) fn evaluate_cluster_3d_rescue_if_requested(
        self,
        args: &Cluster3dRescueArgs<'_>,
    ) -> Option<ConstructRescueReportDto> {
        let disorder_override = args
            .spine_core
            .afdb_disorder_track
            .as_ref()
            .map(|t| t.p3d.as_ref());
        args.req
            .rescue_spec
            .map(|(clade_profile, hoisted, max_mutations, max_patches)| {
                let effective_3d = args
                    .surf_ctx
                    .surface_audit
                    .is_some()
                    .then_some(args.p3d_ctx);
                Self::evaluate_construct_rescue_report_with_3d(
                    args.construct_slice,
                    clade_profile,
                    hoisted,
                    &RescueEval3dContext {
                        precomputed_3d: effective_3d,
                        cached_active_hse: args.surf_ctx.cached_active_hse.as_deref(),
                        projection: args.surf_ctx.projection.as_ref(),
                        quaternary_interface_mask: Some(FrameMaskRef::new(args.cc_mask)),
                        cofactor_pocket_mask: Some(FrameMaskRef::new(args.cofactor_pocket_mask)),
                        construct_topology_exclude_mask: Some(
                            args.surf_ctx.construct_topo_mask.as_ref(),
                        ),
                        atom_topology_exclude_mask: Some(args.surf_ctx.atom_topo_mask.as_ref()),
                        metal_coordinated_construct_positions: args
                            .surf_ctx
                            .surface_audit
                            .as_ref()
                            .map(|s| s.metal_coordinated_residues.as_slice()),
                        intent: args.req.intent,
                        fold_authority: effective_3d.map(|p| {
                            crate::crop_3d::classify_effective_3d_fold_authority(
                                p,
                                disorder_override,
                            )
                        }),
                        raw_non_titratable_cys_masked: args.surf_ctx.raw_non_titratable_cys_masked,
                        antibody_ig_v: crate::linkers_orthologs::has_imgt_v_domain_framework_triad(
                            args.req.construct_residues,
                        ),
                        topology_class: classify_crop_tm_topology(args.soluble_core_crop),
                        active_vault_name: None,
                        mpnn_models: self.mpnn_models(),
                    },
                    (max_mutations, max_patches),
                )
            })
    }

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
        Self::evaluate_construct_rescue_report_with_3d_and_cache(
            construct_slice,
            clade_profile,
            hoisted,
            ctx_3d,
            caps,
            None,
        )
    }

    pub(crate) fn evaluate_construct_rescue_report_with_3d_and_cache(
        construct_slice: PolypeptideSlice<'_>,
        clade_profile: &CladeConservationProfile,
        hoisted: &HoistedClusterEpistasisTable,
        ctx_3d: &RescueEval3dContext<'_>,
        caps: (usize, usize),
        mpnn_cache: Option<&mut crate::chain_eval::mpnn::ChainMpnnCache>,
    ) -> (
        ConstructRescueReportDto,
        Option<ProssRescueAbstention>,
        Option<SerpRescueAbstention>,
    ) {
        let construct_residues = construct_slice.residues();
        let (max_mutations, max_patches) = caps;
        let Some(p3d_ctx) = ctx_3d.precomputed_3d else {
            return (
                no_3d_rescue_report(),
                Some(ProssRescueAbstention::NoLinked3d),
                Some(SerpRescueAbstention::NoLinked3d),
            );
        };
        let fallback_surf = (ctx_3d.cached_active_hse.is_none()
            || ctx_3d.projection.is_none()
            || ctx_3d.construct_topology_exclude_mask.is_none()
            || ctx_3d.atom_topology_exclude_mask.is_none())
        .then(|| {
            Self::compute_chain_3d_surface_and_contacts(
                Some(p3d_ctx),
                construct_slice,
                ctx_3d.intent,
                ctx_3d
                    .quaternary_interface_mask
                    .map_or(&[], FrameMaskRef::as_bool_slice),
            )
        });
        let (hse_sap_slice, priors, masked_cys) = build_rescue_priors_with_fallback(
            p3d_ctx,
            construct_residues,
            clade_profile,
            hoisted,
            ctx_3d,
            fallback_surf.as_ref(),
        );

        let (serp_patches, serp_abstention) =
            evaluate_serp_with_applicability_guard(&SerpGuardEvalInput {
                atoms0: &p3d_ctx.atoms0,
                hse_sap_slice,
                priors: &priors,
                quality_track: p3d_ctx.quality_track(),
                gap_runs: &p3d_ctx.resolved_3d.ensemble.state0.gap_runs,
                construct_residues,
                raw_non_titratable_cys_masked: masked_cys,
                clade_neff: clade_profile.neff,
                sampled_rows: hoisted.sampled_rows,
                intent: ctx_3d.intent,
                fold_authority: ctx_3d.fold_authority,
                max_patches,
            });
        let (pross_rescue_mutations, pross_rescue_source, pross_abstention, rescue_note) =
            evaluate_pross_with_depth_gate(
                &ProssDepthGateInput {
                    p3d_ctx,
                    hse_sap_slice,
                    priors: &priors,
                    clade_neff: clade_profile.neff,
                    sampled_rows: hoisted.sampled_rows,
                    construct_residues,
                    raw_non_titratable_cys_masked: masked_cys,
                    intent: ctx_3d.intent,
                    fold_authority: ctx_3d.fold_authority,
                    antibody_ig_v: ctx_3d.antibody_ig_v,
                    topology_class: ctx_3d.topology_class,
                    serp_abstention,
                    max_mutations,
                    active_vault_name: ctx_3d.active_vault_name.unwrap_or(""),
                    mpnn_models: ctx_3d.mpnn_models,
                },
                mpnn_cache,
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
}

fn build_rescue_priors_with_fallback<'a>(
    p3d_ctx: &'a PrecomputedCluster3d,
    construct_residues: &[Residue],
    clade_profile: &CladeConservationProfile,
    hoisted: &HoistedClusterEpistasisTable,
    ctx_3d: &'a RescueEval3dContext<'a>,
    fallback_surf: Option<&'a Chain3dSurfaceAndContacts>,
) -> (
    &'a [pvault_3d::ResidueSpatialHotspot],
    Vec<pvault_3d::ResidueEvolutionaryPrior>,
    u16,
) {
    let active_3d_residues = p3d_ctx.active_3d_residues();
    let atoms0 = &p3d_ctx.atoms0;
    let (hse_sap_slice, proj_opt, construct_topo_opt, atom_topo_opt, metal_pos_opt, masked_cys) =
        if let Some(fb) = fallback_surf {
            (
                fb.cached_active_hse.as_deref().unwrap_or(&[]),
                fb.projection.as_ref(),
                Some(fb.construct_topo_mask.as_ref()),
                Some(fb.atom_topo_mask.as_ref()),
                fb.surface_audit
                    .as_ref()
                    .map(|s| s.metal_coordinated_residues.as_slice()),
                fb.raw_non_titratable_cys_masked,
            )
        } else {
            (
                ctx_3d.cached_active_hse.unwrap_or(&[]),
                ctx_3d.projection,
                ctx_3d.construct_topology_exclude_mask,
                ctx_3d.atom_topology_exclude_mask,
                ctx_3d.metal_coordinated_construct_positions,
                ctx_3d.raw_non_titratable_cys_masked,
            )
        };
    let mut priors = build_atom_evolutionary_priors_with_input(&AtomEvolutionaryPriorInput {
        active_3d_residues: &active_3d_residues[..atoms0.len().min(active_3d_residues.len())],
        construct_residues,
        residue_map: None,
        clade_profile,
        hoisted,
        resolved_3d: &p3d_ctx.resolved_3d,
        projection: proj_opt,
        quaternary_interface_mask: ctx_3d.quaternary_interface_mask,
        cofactor_pocket_mask: ctx_3d.cofactor_pocket_mask,
        construct_topology_exclude_mask: construct_topo_opt,
        atom_topology_exclude_mask: atom_topo_opt,
        metal_coordinated_construct_positions: metal_pos_opt,
    });
    protect_camelid_vhh_fr2_hallmark_priors(construct_residues, &mut priors);
    pvault_3d::mark_conserved_surface_patch_protected_priors(
        atoms0,
        hse_sap_slice,
        &mut priors,
        clade_profile.neff,
        hoisted.sampled_rows,
    );
    (hse_sap_slice, priors, masked_cys)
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
    let curve = masked.compute_charge_curve_ph55_95();
    let z_hat = pvault_core::biophysics::interpolate_charge_curve_at_grid(
        &curve,
        pvault_core::biophysics::PH_GRID_IDX_HEPES_74,
    );
    let crashes = (7.40_f64 - f64::from(pi)).abs()
        <= pvault_core::biophysics::ISOELECTRIC_CRASH_PI_MARGIN
        || z_hat.abs() < pvault_core::biophysics::ISOELECTRIC_CRASH_ABS_Z_FLOOR;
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
        let wt_verdict = pvault_core::biophysics::classify_buffer_zone_ph74(wt_pi, wt_z74);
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
        let cand_verdict = pvault_core::biophysics::classify_buffer_zone_ph74(cand_pi, cand_z74);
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
fn classify_crop_tm_topology(crop: &SolubleCoreCropDto) -> crate::chain_eval::ChainTopologyClass {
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
            compartment_hints: &[],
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

struct SerpGuardEvalInput<'a> {
    atoms0: &'a [pvault_3d::nerf::BackboneResidueAtoms],
    hse_sap_slice: &'a [pvault_3d::ResidueSpatialHotspot],
    priors: &'a [pvault_3d::ResidueEvolutionaryPrior],
    quality_track: pvault_3d::PerResidue3dQuality<'a>,
    gap_runs: &'a [pvault_3d::PolymerGapRun],
    construct_residues: &'a [Residue],
    raw_non_titratable_cys_masked: u16,
    clade_neff: f32,
    sampled_rows: u16,
    intent: ConstructCompartmentIntent,
    fold_authority: Option<crate::crop_3d::GlobularFoldAuthority>,
    max_patches: usize,
}

fn evaluate_serp_with_applicability_guard(
    inp: &SerpGuardEvalInput<'_>,
) -> (Vec<pvault_3d::SerpPatchDto>, Option<SerpRescueAbstention>) {
    if let Some(abstain) =
        GlobularRescueEligibility::evaluate(inp.intent, inp.fold_authority).to_serp_abstention()
    {
        return (Vec::new(), Some(abstain));
    }
    if crate::chain_eval::DeepCladeEvidence::try_new(inp.clade_neff, usize::from(inp.sampled_rows))
        .is_none()
    {
        return (
            Vec::new(),
            Some(SerpRescueAbstention::ShallowClade {
                clade_neff: inp.clade_neff,
                sampled_rows: inp.sampled_rows,
            }),
        );
    }
    let raw_patches: Vec<pvault_3d::SerpPatchDto> =
        pvault_3d::detect_serp_crystallization_patches_scored(
            inp.atoms0,
            inp.hse_sap_slice,
            inp.priors,
            inp.quality_track,
            inp.gap_runs,
        )
        .into_iter()
        .map(|(_, patch)| patch)
        .collect();
    let (mut filtered, all_blocked) = filter_serp_patches_colloidal_safe(
        inp.construct_residues,
        inp.raw_non_titratable_cys_masked,
        &raw_patches,
        inp.max_patches,
    );
    filtered.sort_by_key(|p| p.span.start_1based());
    if all_blocked {
        (
            Vec::new(),
            Some(SerpRescueAbstention::ColloidalChargeBlocked),
        )
    } else {
        (filtered, None)
    }
}

struct ProssDepthGateInput<'a> {
    p3d_ctx: &'a PrecomputedCluster3d,
    hse_sap_slice: &'a [pvault_3d::ResidueSpatialHotspot],
    priors: &'a [pvault_3d::ResidueEvolutionaryPrior],
    clade_neff: f32,
    sampled_rows: u16,
    construct_residues: &'a [Residue],
    raw_non_titratable_cys_masked: u16,
    intent: ConstructCompartmentIntent,
    fold_authority: Option<crate::crop_3d::GlobularFoldAuthority>,
    antibody_ig_v: bool,
    topology_class: crate::chain_eval::ChainTopologyClass,
    serp_abstention: Option<SerpRescueAbstention>,
    max_mutations: usize,
    active_vault_name: &'a str,
    mpnn_models: Option<&'a pvault_query::service::MpnnModelSet>,
}

fn eval_rescue_mpnn_ddg_for_priors(
    p3d_ctx: &PrecomputedCluster3d,
    priors: &[pvault_3d::ResidueEvolutionaryPrior],
    mpnn_models: Option<&pvault_query::service::MpnnModelSet>,
    mpnn_cache: Option<&mut crate::chain_eval::mpnn::ChainMpnnCache>,
) -> Option<std::sync::Arc<pvault_3d::mpnn::MpnnTiedDdgOutput>> {
    let models = mpnn_models?;
    if p3d_ctx.atoms0.len() > pvault_3d::mpnn::MAX_MPNN_RESIDUES {
        return None;
    }
    let overlaid_q = crate::chain_eval::mpnn::overlay_priors_onto_p3d_template(p3d_ctx, priors)?;
    if let Some(cache) = mpnn_cache {
        cache
            .eval_rescue_mpnn(Some(models), p3d_ctx, &overlaid_q)
            .map(|(out, _)| out)
    } else {
        let mut local_cache = crate::chain_eval::mpnn::ChainMpnnCache::default();
        local_cache
            .eval_rescue_mpnn(Some(models), p3d_ctx, &overlaid_q)
            .map(|(out, _)| out)
    }
}

fn finalize_pross_colloidal_candidates(
    ranked: &[pvault_3d::ProssRescueMutationDto],
    source: pvault_3d::ProssRescueSource,
    inp: &ProssDepthGateInput<'_>,
    serp_note: &str,
) -> (
    Vec<pvault_3d::ProssRescueMutationDto>,
    Option<pvault_3d::ProssRescueSource>,
    Option<ProssRescueAbstention>,
    Option<String>,
) {
    if ranked.is_empty() {
        let note = format!(
            "3D PROSS surface solubilization completed with 0 qualifying hydrophobic surface mutations (solvent-exposed surface is already hydrophilic, evolutionarily conserved, or protected by interface/cofactor masks){serp_note}."
        );
        return (Vec::new(), None, None, Some(note));
    }
    let filtered = filter_pross_proposals_colloidal_safe(
        inp.construct_residues,
        inp.raw_non_titratable_cys_masked,
        ranked,
        inp.max_mutations,
    );
    if filtered.is_empty() {
        let note = format!(
            "All {} ranked PROSS candidate mutation(s) moved the construct deeper into the Bjellqvist pH 7.40 isoelectric precipitation zone; PROSS rescue skipped to preserve colloidal stability{serp_note}.",
            ranked.len()
        );
        (
            Vec::new(),
            None,
            Some(ProssRescueAbstention::ColloidalChargeBlocked),
            Some(note),
        )
    } else {
        let note = (inp.serp_abstention == Some(SerpRescueAbstention::ColloidalChargeBlocked))
            .then(|| {
                "All candidate 3D SERp crystallization patches moved the construct into the Bjellqvist pH 7.40 isoelectric precipitation zone; SERp skipped to preserve colloidal stability."
                    .to_owned()
            });
        (filtered, Some(source), None, note)
    }
}

fn format_serp_companion_clause(serp_abstention: Option<SerpRescueAbstention>) -> &'static str {
    match serp_abstention {
        None => "; 3D SERp patch screening preserved",
        Some(SerpRescueAbstention::ColloidalChargeBlocked) => {
            "; 3D SERp patches also skipped to preserve pH 7.40 colloidal stability"
        }
        Some(
            SerpRescueAbstention::NonGlobularFold
            | SerpRescueAbstention::MembraneIntent
            | SerpRescueAbstention::NoLinked3d
            | SerpRescueAbstention::ShallowClade { .. }
            | SerpRescueAbstention::OrphanNoCluster,
        ) => "",
    }
}

fn check_pross_applicability_abstention(
    inp: &ProssDepthGateInput<'_>,
    serp_note: &str,
) -> Option<(ProssRescueAbstention, String)> {
    if inp.topology_class.is_outer_membrane_beta_barrel() {
        return Some((
            ProssRescueAbstention::OuterMembraneBetaBarrel,
            format!(
                "Outer-membrane β-barrel detected (Goldenzweig et al., 2016): lipid-facing transmembrane β-strands require hydrophobic membrane-contact surfaces unsuitable for soluble cytosolic PROSS surface solubilization{serp_note}."
            ),
        ));
    }
    if let Some(abstain) =
        GlobularRescueEligibility::evaluate(inp.intent, inp.fold_authority).to_pross_abstention()
    {
        let note = match abstain {
            ProssRescueAbstention::MembraneIntent => {
                "Membrane compartment intent active: 3D PROSS soluble-surface solubilization and SERp crystallization patch screening skipped to preserve lipid-facing transmembrane helices."
                    .to_owned()
            }
            ProssRescueAbstention::NonGlobularFold => {
                "Non-globular / extended fold authority detected: 3D PROSS surface solubilization and SERp crystallization patch screening skipped."
                    .to_owned()
            }
            _ => String::new(),
        };
        return Some((abstain, note));
    }
    if inp.antibody_ig_v {
        return Some((
            ProssRescueAbstention::AntibodyIgV,
            format!(
                "Immunoglobulin variable domain detected (Goldenzweig et al., 2016): somatic hypermutation inflates CDR entropy, so unconstrained MSA-entropy PROSS mutagenesis is skipped to protect antigen-binding loops{serp_note}."
            ),
        ));
    }
    None
}

fn evaluate_pross_with_depth_gate(
    inp: &ProssDepthGateInput<'_>,
    mpnn_cache: Option<&mut crate::chain_eval::mpnn::ChainMpnnCache>,
) -> (
    Vec<pvault_3d::ProssRescueMutationDto>,
    Option<pvault_3d::ProssRescueSource>,
    Option<ProssRescueAbstention>,
    Option<String>,
) {
    let serp_note = format_serp_companion_clause(inp.serp_abstention);
    if let Some((abstain, note)) = check_pross_applicability_abstention(inp, serp_note) {
        return (Vec::new(), None, Some(abstain), Some(note));
    }
    let backbone_filter = pvault_3d::ProssBackboneFilter::BackboneAtoms {
        atoms: &inp.p3d_ctx.atoms0,
        gap_runs: &inp.p3d_ctx.resolved_3d.ensemble.state0.gap_runs,
    };
    let quality_track = inp.p3d_ctx.quality_track();
    let mpnn_ddg =
        eval_rescue_mpnn_ddg_for_priors(inp.p3d_ctx, inp.priors, inp.mpnn_models, mpnn_cache);

    if crate::chain_eval::ProssDeepCladeEvidence::try_new(
        inp.clade_neff,
        usize::from(inp.sampled_rows),
    )
    .is_some()
    {
        let (guidance, source) = match mpnn_ddg.as_deref() {
            Some(out) => (
                Some(pvault_3d::ProssMpnnGuidance::MsaPlusMpnn {
                    ddg_log_odds: &out.ddg_log_odds,
                }),
                pvault_3d::ProssRescueSource::MsaPlusSolubleMpnn,
            ),
            None => (None, pvault_3d::ProssRescueSource::MsaOnly),
        };
        let ranked = pvault_3d::propose_pross_surface_rescue_ranked_with_options(
            inp.hse_sap_slice,
            inp.priors,
            pvault_3d::ProssRescueOptions {
                backbone_filter,
                quality_track,
                mpnn_guidance: guidance,
            },
        );
        return finalize_pross_colloidal_candidates(&ranked, source, inp, serp_note);
    }

    if let Some(out) = mpnn_ddg.as_deref() {
        let ranked = pvault_3d::propose_pross_surface_rescue_ranked_with_options(
            inp.hse_sap_slice,
            inp.priors,
            pvault_3d::ProssRescueOptions {
                backbone_filter,
                quality_track,
                mpnn_guidance: Some(pvault_3d::ProssMpnnGuidance::Mpnn3dOnly {
                    ddg_log_odds: &out.ddg_log_odds,
                    clade_neff: inp.clade_neff,
                }),
            },
        );
        return finalize_pross_colloidal_candidates(
            &ranked,
            pvault_3d::ProssRescueSource::SolubleMpnn3dOnly,
            inp,
            serp_note,
        );
    }

    let vault_hint = if inp
        .active_vault_name
        .to_ascii_lowercase()
        .contains("uniref30")
    {
        "try a broader environmental/metagenomic alignment such as 'colabfold_envdb_2023'"
    } else {
        "retry with a deeper vault such as 'uniref30_2601'"
    };
    let size_clause = if inp.mpnn_models.and_then(|m| m.rescue_weights()).is_some()
        && inp.p3d_ctx.atoms0.len() > pvault_3d::mpnn::MAX_MPNN_RESIDUES
    {
        format!(
            "; 3D SolubleMPNN skipped because chain length ({} aa) exceeds the {}-residue ceiling",
            inp.p3d_ctx.atoms0.len(),
            pvault_3d::mpnn::MAX_MPNN_RESIDUES
        )
    } else {
        String::new()
    };
    let note = format!(
        "Clade evolutionary depth is too shallow for PROSS PSSM rescue (Neff = {:.1} < {MIN_PROSS_MSA_NEFF:.1}, {} sampled row(s)); PROSS mutations skipped (Goldenzweig et al., 2016 requires real evolutionary conservation; {vault_hint}{size_clause}{serp_note}).",
        inp.clade_neff, inp.sampled_rows
    );
    (
        Vec::new(),
        None,
        Some(ProssRescueAbstention::ShallowClade {
            clade_neff: inp.clade_neff,
            sampled_rows: inp.sampled_rows,
        }),
        Some(note),
    )
}

pub(crate) struct StandaloneRescueInput<'a> {
    pub(crate) construct_residues: &'a [Residue],
    pub(crate) intent: ConstructCompartmentIntent,
    pub(crate) fold_authority: Option<crate::crop_3d::GlobularFoldAuthority>,
    pub(crate) antibody_ig_v: bool,
    pub(crate) topology_class: crate::chain_eval::ChainTopologyClass,
    pub(crate) precomputed_3d: Option<&'a PrecomputedCluster3d>,
    pub(crate) surf_ctx: &'a Chain3dSurfaceAndContacts,
    pub(crate) quaternary_interface_mask: &'a [bool],
    pub(crate) cofactor_pocket_mask: &'a [bool],
    pub(crate) mpnn_models: Option<&'a pvault_query::service::MpnnModelSet>,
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
    evaluate_standalone_3d_rescue_without_cluster_with_abstention(
        &StandaloneRescueInput {
            construct_residues,
            intent,
            fold_authority: None,
            antibody_ig_v: false,
            topology_class: crate::chain_eval::ChainTopologyClass::Globular,
            precomputed_3d,
            surf_ctx,
            quaternary_interface_mask,
            cofactor_pocket_mask,
            mpnn_models: None,
        },
        None,
    )
    .0
}

fn build_orphan_3d_priors(
    p3d_ctx: &PrecomputedCluster3d,
    inp: &StandaloneRescueInput<'_>,
) -> Vec<pvault_3d::ResidueEvolutionaryPrior> {
    let active_3d = p3d_ctx.active_3d_residues();
    let n = p3d_ctx.atoms0.len().min(active_3d.len());
    let (single_clade, single_hoisted) =
        build_single_sequence_clade_and_hoisted(inp.construct_residues);
    let mut priors = build_atom_evolutionary_priors_with_input(&AtomEvolutionaryPriorInput {
        active_3d_residues: &active_3d[..n],
        construct_residues: inp.construct_residues,
        residue_map: None,
        clade_profile: &single_clade,
        hoisted: &single_hoisted,
        resolved_3d: &p3d_ctx.resolved_3d,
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
    });
    for p in &mut priors {
        p.has_msa_coverage = false;
    }
    priors
}

type ProssDepthGateOutcome = (
    Vec<pvault_3d::ProssRescueMutationDto>,
    Option<pvault_3d::ProssRescueSource>,
    Option<ProssRescueAbstention>,
    Option<String>,
);

fn try_evaluate_orphan_mpnn_pross(
    p3d_ctx: &PrecomputedCluster3d,
    hse_sap_slice: &[pvault_3d::ResidueSpatialHotspot],
    inp: &StandaloneRescueInput<'_>,
    serp_abstention: Option<SerpRescueAbstention>,
    serp_clause: &str,
    mpnn_cache: Option<&mut crate::chain_eval::mpnn::ChainMpnnCache>,
) -> Option<ProssDepthGateOutcome> {
    if inp.topology_class.is_outer_membrane_beta_barrel()
        || inp.antibody_ig_v
        || inp.mpnn_models.and_then(|m| m.rescue_weights()).is_none()
        || p3d_ctx.atoms0.len() > pvault_3d::mpnn::MAX_MPNN_RESIDUES
    {
        return None;
    }
    let priors = build_orphan_3d_priors(p3d_ctx, inp);
    let mpnn_out = eval_rescue_mpnn_ddg_for_priors(p3d_ctx, &priors, inp.mpnn_models, mpnn_cache)?;
    let ranked = pvault_3d::propose_pross_surface_rescue_ranked_with_options(
        hse_sap_slice,
        &priors,
        pvault_3d::ProssRescueOptions {
            backbone_filter: pvault_3d::ProssBackboneFilter::BackboneAtoms {
                atoms: &p3d_ctx.atoms0,
                gap_runs: &p3d_ctx.resolved_3d.ensemble.state0.gap_runs,
            },
            quality_track: p3d_ctx.quality_track(),
            mpnn_guidance: Some(pvault_3d::ProssMpnnGuidance::Mpnn3dOnly {
                ddg_log_odds: &mpnn_out.ddg_log_odds,
                clade_neff: 1.0,
            }),
        },
    );
    let depth_inp = ProssDepthGateInput {
        p3d_ctx,
        hse_sap_slice,
        priors: &priors,
        clade_neff: 1.0,
        sampled_rows: 1,
        construct_residues: inp.construct_residues,
        raw_non_titratable_cys_masked: inp.surf_ctx.raw_non_titratable_cys_masked,
        intent: inp.intent,
        fold_authority: inp.fold_authority,
        antibody_ig_v: inp.antibody_ig_v,
        topology_class: inp.topology_class,
        serp_abstention,
        max_mutations: 8,
        active_vault_name: "",
        mpnn_models: inp.mpnn_models,
    };
    Some(finalize_pross_colloidal_candidates(
        &ranked,
        pvault_3d::ProssRescueSource::SolubleMpnn3dOnly,
        &depth_inp,
        serp_clause,
    ))
}

pub(crate) fn evaluate_standalone_3d_rescue_without_cluster_with_abstention(
    inp: &StandaloneRescueInput<'_>,
    mpnn_cache: Option<&mut crate::chain_eval::mpnn::ChainMpnnCache>,
) -> (
    ConstructRescueReportDto,
    Option<ProssRescueAbstention>,
    Option<SerpRescueAbstention>,
) {
    let (Some(p3d_ctx), Some(hse_sap_slice)) = (
        inp.precomputed_3d,
        inp.surf_ctx.cached_active_hse.as_deref(),
    ) else {
        return (
            ConstructRescueReportDto {
                pross_rescue_mutations: Vec::new(),
                pross_rescue_source: None,
                serp_patches: Vec::new(),
                rescue_note: Some(
                    "No matched homologous cluster or linked .p3d structure in active vault; 3D PROSS/SERp rescue omitted."
                        .to_owned(),
                ),
            },
            Some(ProssRescueAbstention::NoLinked3d),
            Some(SerpRescueAbstention::NoLinked3d),
        );
    };
    let eligibility = GlobularRescueEligibility::evaluate(inp.intent, inp.fold_authority);
    let (serp_patches, serp_abstention) = match eligibility.to_serp_abstention() {
        Some(abstain) => (Vec::new(), Some(abstain)),
        None => (Vec::new(), Some(SerpRescueAbstention::OrphanNoCluster)),
    };
    let serp_clause = format_serp_companion_clause(serp_abstention);

    if eligibility == GlobularRescueEligibility::Eligible
        && let Some((pross_rescue_mutations, pross_rescue_source, pross_abstention, rescue_note)) =
            try_evaluate_orphan_mpnn_pross(
                p3d_ctx,
                hse_sap_slice,
                inp,
                serp_abstention,
                serp_clause,
                mpnn_cache,
            )
    {
        return (
            ConstructRescueReportDto {
                pross_rescue_mutations,
                pross_rescue_source,
                serp_patches,
                rescue_note,
            },
            pross_abstention,
            serp_abstention,
        );
    }

    let pross_abstention = if inp.topology_class.is_outer_membrane_beta_barrel() {
        ProssRescueAbstention::OuterMembraneBetaBarrel
    } else if let Some(abstain) = eligibility.to_pross_abstention() {
        abstain
    } else if inp.antibody_ig_v {
        ProssRescueAbstention::AntibodyIgV
    } else {
        ProssRescueAbstention::OrphanNoCluster
    };
    let rescue_note = if inp.topology_class.is_outer_membrane_beta_barrel() {
        format!(
            "Outer-membrane β-barrel detected (Goldenzweig et al., 2016): lipid-facing transmembrane β-strands require hydrophobic membrane-contact surfaces unsuitable for soluble cytosolic PROSS surface solubilization{serp_clause}."
        )
    } else if inp.antibody_ig_v {
        format!(
            "Immunoglobulin variable domain detected (Goldenzweig et al., 2016): unconstrained PROSS mutagenesis skipped to protect CDR antigen-binding loops{serp_clause}."
        )
    } else if inp.intent == ConstructCompartmentIntent::Membrane {
        "De novo / orphan membrane target (Neff = 1.0): 3D PROSS and SERp rescue suppressed under Membrane intent.".to_owned()
    } else if serp_abstention == Some(SerpRescueAbstention::NonGlobularFold) {
        format!(
            "De novo / orphan non-globular target (Neff = 1.0 < {MIN_PROSS_MSA_NEFF:.1} PROSS / {CLADE_MIN_NEFF:.1} SERp): 3D PROSS and SERp rescue skipped (non-globular fold authority)."
        )
    } else {
        format!(
            "De novo / orphan target (Neff = 1.0 < {MIN_PROSS_MSA_NEFF:.1} PROSS / {CLADE_MIN_NEFF:.1} SERp): 3D PROSS surface solubilization and SERp patch screening skipped (requires homologous MSA depth; retry against 'uniref30_2601')."
        )
    };
    (
        ConstructRescueReportDto {
            pross_rescue_mutations: Vec::new(),
            pross_rescue_source: None,
            serp_patches,
            rescue_note: Some(rescue_note),
        },
        Some(pross_abstention),
        serp_abstention,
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
        // Also add 8 buried/spacer K residues so initial net charge is ~ -4 (12 E vs 8 K).
        let seq_str = "AAKAAEEEAAKAAEEEAAKAAEEEAAKAAEEEAAKAAKAAKAAKAAQQA";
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
                hse_up: if construct_residues[i] == Residue::K {
                    14 // buried spacer K so K is not picked as a SERp residue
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

        let (filtered, abstention) = evaluate_serp_with_applicability_guard(&SerpGuardEvalInput {
            atoms0: &atoms0,
            hse_sap_slice: &hse_sap_slice,
            priors: &priors,
            quality_track: pvault_3d::PerResidue3dQuality::Unannotated,
            gap_runs: &[],
            construct_residues: &construct_residues,
            raw_non_titratable_cys_masked: 0,
            clade_neff: 50.0,
            sampled_rows: 100,
            intent: ConstructCompartmentIntent::Cytosolic,
            fold_authority: None,
            max_patches: pvault_3d::MAX_REPORTED_SERP_PATCHES,
        });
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
}
